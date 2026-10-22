// Kernel侧核函数实现（v6：UB 列缓冲 + 列主序 + 32B 对齐 DMA，gels 语义）
//
// 两条来自真机实测的硬约束（2026-10-17）：
//   1) GlobalTensor 的标量 GetValue/SetValue 对非 32B 对齐 offset 会触发
//      ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035) ⇒ 全部读写走 DataCopyPad + LocalTensor。
//   2) DataCopyPad 的 GM 起始地址必须 32B 对齐 ⇒ 列主序布局用 mp = alignUp(m, 8) 作为列 stride，
//      每次搬【整列 mp 个 float】，列内偏移 j 在 UB 上处理。
//
// workspace（float 数, per batch）：[ AT: n*mp ][ BT: k*mp ]
#include "kernel_operator.h"

#include "linalg_lstsq_tiling.h"
#include "tiling_key_linalg_lstsq.h"

__aicore__ inline uint32_t alignUp8(uint32_t x) { return (x + 7u) & ~7u; }

// 无分支补偿累加（TwoSum / Knuth）
__aicore__ inline void tsum_add(float &sum, float &comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

// [W32-V712 / P0b] Dekker TwoProduct：把 a*b 拆成精确的 p + e（f32 双字），
//   不依赖 Fast2Sum 的「减法抵消精确性」——那是 W31 假说里被 AIV 编译器 FMA 融合破坏的一环。
//   实现用 Veltkamp 拆分（SPLIT=2^12+1，f32 尾数 24 位拆 12+12），全程只有加减乘；
//   `t1 - p` 若被编译器融合成 FMA(ah,bh,-p)，结果反而更精确（FMA 下该项就是精确残差），
//   所以这里不需要 volatile 阻断。
__aicore__ inline void tsum_mul(float &sum, float &comp, float a, float b) {
    const float p = a * b;
    constexpr float SPLIT = 4097.0f;      // 2^12 + 1
    const float ca = SPLIT * a;
    const float ah = ca - (ca - a);
    const float al = a - ah;
    const float cb = SPLIT * b;
    const float bh = cb - (cb - b);
    const float bl = b - bh;
    const float e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    tsum_add(sum, comp, p);
    comp += e;
}

// [W33-VP-608 / B3] f32 双字工具（列均衡与回代缩放两段共用）。
//   基线 W32-V712 的 invS = fl(1/s_j) 只带 24 位相对精度；这里把 invS 拆成 (r, re) 两个字，
//   消费者用 x*r + x*re（一阶修正）即得 ~48 位精度的缩放因子。
//   tprod 为 Dekker TwoProduct：p + pe == a*b（f32 精确）。Veltkamp 拆分 SPLIT=2^12+1。
__aicore__ inline void tprod(float a, float b, float &p, float &pe) {
    p = a * b;
    constexpr float SPLIT = 4097.0f;      // 2^12 + 1
    const float ca = SPLIT * a;
    const float ah = ca - (ca - a);
    const float al = a - ah;
    const float cb = SPLIT * b;
    const float bh = cb - (cb - b);
    const float bl = b - bh;
    pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// 双字倒数：输入 s = hi + lo（hi 为主字、lo 为低字），输出 r + re ≈ 1/s。
//   t   = fl(1/hi)                       （24 位）
//   rem = (1 - t*hi) - lo*t              （用 tprod 拿到 t*hi 的精确残差，rem 为 1 - s*t 的一阶值）
//   r   = fl(t + t*rem)                  牛顿一步后的主字
//   re  = (t - r) + t*rem                Fast2Sum 余项（精确，无二次舍入）
__aicore__ inline void tinv2(float hi, float lo, float &r, float &re) {
    const float t = 1.0f / hi;
    float p, pe;
    tprod(hi, t, p, pe);
    const float rem = ((1.0f - p) - pe) - lo * t;
    const float adj = t * rem;
    r = t + adj;
    re = (t - r) + adj;
}

// IEEE-754 指数域全 1 判定（Inf 或 NaN），位掩码形式：不用「float 与自身自比较」，
//   避免 AIV 编译器 fast-math 把 NaN 检测折成常量。
__aicore__ inline bool f32_nonfinite(float x) {
    union { float f; uint32_t u; } cv;
    cv.f = x;
    return (cv.u & 0x7F800000U) == 0x7F800000U;
}

// [W29-V707] LAPACK dlapy2：sqrt(x^2+y^2) 的安全缩放版（与 snrm2/dlapy2 的舍入对齐）
__aicore__ inline float dlapy2(float x, float y) {
    const float ax = (x >= 0.0f) ? x : -x;
    const float ay = (y >= 0.0f) ? y : -y;
    const float w = (ax > ay) ? ax : ay;
    const float z = (ax > ay) ? ay : ax;
    if (z == 0.0f) { return w; }
    const float r = z / w;
    return w * sqrt(1.0f + r * r);
}

template <class DT_A>
class KernelLinalgLstsq {
public:
    __aicore__ inline KernelLinalgLstsq() {}

    __aicore__ inline void Init(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                GM_ADDR workspace, uint32_t length,
                                uint32_t m, uint32_t n, uint32_t k, uint32_t batch,
                                uint32_t usedCores) {
        (void)length;
        mA = m; mN = n; mK = k; mBatch = batch;
        mUsed = (usedCores == 0u) ? 1u : usedCores;
        mMp = alignUp8(m);
        const uint64_t batchU = (uint64_t)batch;

        mAinGm.SetGlobalBuffer((__gm__ DT_A *)A, (uint64_t)m * n * batchU);
        mBinGm.SetGlobalBuffer((__gm__ DT_A *)B, (uint64_t)m * k * batchU);
        mSolGm.SetGlobalBuffer((__gm__ float *)solution, (uint64_t)n * (uint64_t)k * batchU);
        mResGm.SetGlobalBuffer((__gm__ float *)residuals, (uint64_t)k * batchU);

        mOffAT = 0;
        mOffAT0 = (uint64_t)n * mMp * batchU;          // 原始 A 的列主序副本（残差用）
        mOffBT = mOffAT0 + (uint64_t)n * mMp * batchU;
        mOffBT0 = mOffBT + (uint64_t)k * mMp * batchU; // 原始 B 的列主序副本（残差用）
        mOffEnd = mOffBT0 + (uint64_t)k * mMp * batchU;
        mWs.SetGlobalBuffer((__gm__ float *)workspace, mOffEnd);
    }

    __aicore__ inline void Process() {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        // ★TPipe/UB buffer 必须每个核只创建一次：batch>1 时在 SolveOne 内反复 InitBuffer
        //   会重复占用 UB（真机实测 → VECTOR_CORE_EXCEPTION 507035）。
        const uint32_t R = 8u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> tRow, tT, tCol, tC, tV, tX, tSol;
        // W17-V76: 列 inf-范数 s_j（QR 前缩放用，回代反缩放用；n<=256）
        AscendC::TBuf<AscendC::TPosition::VECCALC> tS;
        // tRow 有两个用途：A 转置的 8 行块（8*n 元素）与 B 转置的 8 行块（8*k 元素）。
        // 原按 8*n 分配，k > n+1 时 B 转置块（8*k）会越过该 buffer。
        const uint32_t rowForA = (R * mN + 7u) & ~7u;
        const uint32_t rowForB = alignUp8(R) * mK;
        const uint32_t rowAlloc = (rowForA > rowForB) ? rowForA : rowForB;
        pipe.InitBuffer(tRow, rowAlloc * (uint32_t)sizeof(float) + 32u);
        // tT 与 tRow 同构：A 转置写 8*n 元素，B 转置写 8*k 元素（c*Rt+r 的上界）。
        const uint32_t tForA = alignUp8(R) * mN;
        const uint32_t tForB = alignUp8(R) * mK;
        const uint32_t tAlloc = (tForA > tForB) ? tForA : tForB;
        pipe.InitBuffer(tT, tAlloc * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tCol, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tC, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tV, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tX, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tSol, (mN * mK + 7u) / 8u * 32u + 32u);
        // [W33-VP-608 / B3] 列均衡 ubS 双字：ubS[0,mN) = hi，ubS[mN,2mN) = lo。
        //   仍只 InitBuffer 一次（batch>1 反复 InitBuffer 会撞 UB 上限，见上）；不新增 TBuf、不改 SolveOne 签名。
        pipe.InitBuffer(tS, ((2u * mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u);
        // [W27-V630] QR 点积向量化（L269-271 占 c2 时间 91.63%）：Mul + ReduceSum
        AscendC::TBuf<AscendC::TPosition::VECCALC> tMul, tRed, tWork;
        pipe.InitBuffer(tMul, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tRed, 32u);
        pipe.InitBuffer(tWork, mMp * (uint32_t)sizeof(float) + 32u);
        AscendC::LocalTensor<float> ubRow = tRow.Get<float>();
        AscendC::LocalTensor<float> ubT = tT.Get<float>();
        AscendC::LocalTensor<float> ubCol = tCol.Get<float>();
        AscendC::LocalTensor<float> ubC = tC.Get<float>();
        AscendC::LocalTensor<float> ubV = tV.Get<float>();
        AscendC::LocalTensor<float> ubX = tX.Get<float>();
        AscendC::LocalTensor<float> ubSol = tSol.Get<float>();
        AscendC::LocalTensor<float> ubS = tS.Get<float>();
        AscendC::LocalTensor<float> ubMul = tMul.Get<float>();
        AscendC::LocalTensor<float> ubRed = tRed.Get<float>();
        AscendC::LocalTensor<float> ubWork = tWork.Get<float>();

        AscendC::PRINTF("P0 m=%d n=%d k=%d batch=%d blk=%d blkNum=%d mp=%d\n",
                        (int32_t)mA, (int32_t)mN, (int32_t)mK, (int32_t)mBatch,
                        (int32_t)AscendC::GetBlockIdx(), (int32_t)AscendC::GetBlockNum(), (int32_t)mMp);
        // MIX 防护：tiling 的 usedCores 是唯一权威逻辑块数。MIX 下 GetBlockNum() 可能返回
        // AIC 逻辑块数，而物理 AIV 是其两倍，用它做步长会让同一 batch 被多块重复处理。
        const uint32_t blk = (uint32_t)AscendC::GetBlockIdx();
        if (blk >= mUsed) {
            return;
        }
        for (uint32_t b = blk; b < mBatch; b += mUsed) {
            AscendC::PRINTF("P1 solve b=%d\n", (int32_t)b);
            // [W32-V712] 真机 UB 未初始化守卫：ubSol 整块清零后再回代。
            //   依据 P0a：V707 只置 nk-1 恰好掩盖了「batch=1 时 nk-1 读到 UB 残留」；
            //   删置 0（V708）在真机 c1/c3..c10 整 case 归零，而本地 CPU sim 全 PASS
            //   ⇒ 差异在真机 UB 初值，不在算法。整块清零后：已写位置仍为回代真值，
            //   未写位置为 0（不会 NaN/垃圾），且无精度代价。
            AscendC::Duplicate(ubSol, 0.0f, (int32_t)(mN * mK));
            AscendC::PipeBarrier<PIPE_ALL>();
            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol, ubS, ubMul, ubRed, ubWork);
            AscendC::PRINTF("P9 done b=%d\n", (int32_t)b);
        }
    }

private:
    __aicore__ inline void SolveOne(uint32_t b,
                                    AscendC::LocalTensor<float> ubRow,
                                    AscendC::LocalTensor<float> ubT,
                                    AscendC::LocalTensor<float> ubCol,
                                    AscendC::LocalTensor<float> ubC,
                                    AscendC::LocalTensor<float> ubV,
                                    AscendC::LocalTensor<float> ubX,
                                    AscendC::LocalTensor<float> ubSol,
                                    AscendC::LocalTensor<float> ubS,
                                    AscendC::LocalTensor<float> ubMul,
                                    AscendC::LocalTensor<float> ubRed,
                                    AscendC::LocalTensor<float> ubWork) {
        const uint32_t R = 8u;   // 转置行块
        const event_t evR = EVENT_ID0;
        const event_t evW = EVENT_ID1;
        const event_t evD = EVENT_ID2;
        // W24-V603: 向量化（S->V / V->MTE3）专用事件，自 W21-V240 移植
        const event_t evS = EVENT_ID3;
        const event_t evV = EVENT_ID4;
        AscendC::DataCopyPadExtParams<float> pad0(false, 0, 0, 0.0f);

        const uint64_t atBase = mOffAT + (uint64_t)b * (uint64_t)mN * mMp;
        const uint64_t at0Base = mOffAT0 + (uint64_t)b * (uint64_t)mN * mMp;
        const uint64_t btBase = mOffBT + (uint64_t)b * (uint64_t)mK * mMp;
        const uint64_t bt0Base = mOffBT0 + (uint64_t)b * (uint64_t)mK * mMp;
        const uint64_t aInBase = (uint64_t)b * (uint64_t)mA * (uint64_t)mN;
        const uint64_t bInBase = (uint64_t)b * (uint64_t)mA * (uint64_t)mK;
        const uint64_t solBase = (uint64_t)b * (uint64_t)mN * (uint64_t)mK;
        const uint32_t colBytes = mMp * (uint32_t)sizeof(float);

        // ---------- 0) W17-V76: A 每列 inf-范数 s_j = max_i |A_ij| ----------
        //   转置按 8 行块读入，故先完整扫一遍 A 再把 s_j 用于写回缩放。
        // [W33-VP-608 / B3] hi 与 lo 同时清零：lo 是 s_j 的双字低字。
        for (uint32_t c = 0; c < mN; ++c) {
            ubS.SetValue(c, 0.0f);
            ubS.SetValue((uint64_t)(mN + c), 0.0f);
        }
        for (uint32_t i0 = 0; i0 < mA; i0 += R) {
            const uint32_t Re = ((mA - i0) < R) ? (mA - i0) : R;
            AscendC::DataCopyExtParams cpIn(1, Re * mN * (uint32_t)sizeof(float), 0, 0, 0);
            AscendC::DataCopyPad(ubRow, mAinGm[aInBase + (uint64_t)i0 * mN], cpIn, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            for (uint32_t r = 0; r < Re; ++r) {
                for (uint32_t c = 0; c < mN; ++c) {
                    float av = ubRow.GetValue((uint64_t)r * mN + c);
                    if (av < 0.0f) av = -av;
                    // max 是精确选择（无舍入）⇒ 换主字时低字置 0，双字对 (hi,lo) 始终精确等于 s_j
                    if (av > ubS.GetValue(c)) {
                        ubS.SetValue(c, av);
                        ubS.SetValue((uint64_t)(mN + c), 0.0f);
                    }
                }
            }
        }

        // ---------- 1) 转置 A -> AT ----------
        for (uint32_t i0 = 0; i0 < mA; i0 += R) {
            const uint32_t Re = ((mA - i0) < R) ? (mA - i0) : R;
            AscendC::DataCopyExtParams cpIn(1, Re * mN * (uint32_t)sizeof(float), 0, 0, 0);
            AscendC::DataCopyPad(ubRow, mAinGm[aInBase + (uint64_t)i0 * mN], cpIn, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            const uint32_t Rt = alignUp8(Re);
            for (uint32_t r = 0; r < Re; ++r) {
                for (uint32_t c = 0; c < mN; ++c) {
                    ubT.SetValue(c * Rt + r, ubRow.GetValue((uint64_t)r * mN + c));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
            for (uint32_t c = 0; c < mN; ++c) {
                AscendC::DataCopyExtParams cpOut(1, Re * (uint32_t)sizeof(float), 0, 0, 0);
                AscendC::DataCopyPad(mWs[atBase + (uint64_t)c * mMp + i0], ubT[c * Rt], cpOut);
                AscendC::DataCopyPad(mWs[at0Base + (uint64_t)c * mMp + i0], ubT[c * Rt], cpOut);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
        }

        AscendC::PRINTF("P2 TA ok b=%d\n", (int32_t)b);

        // ---------- 1b) W17-V76: 按列 inf-范数缩放 AT（AT0 保持原始值，供残差用） ----------
        //   A_s = A * D^{-1}, D = diag(s_j)；s_j 下限 1e-30f ⇒ 全 0 列 inv=1e30，0*1e30=0 不产生 NaN。
        const AscendC::DataCopyExtParams cpColSc(1, colBytes, 0, 0, 0);
        for (uint32_t c = 0; c < mN; ++c) {
            const float sj = ubS.GetValue(c);
            const float sjLo = ubS.GetValue((uint64_t)(mN + c));
            // [W33-VP-608 / B3] invS 双字 + 位掩码守卫：指数域全 1（Inf/NaN）⇒ 1.0f（不再放大成 1e30）。
            float inv = 1.0f, invLo = 0.0f;
            if (f32_nonfinite(sj)) {
                inv = 1.0f;
                invLo = 0.0f;
            } else if (sj > 1e-30f) {
                tinv2(sj, sjLo, inv, invLo);
            } else {
                inv = 1e30f;   // 全 0 列：0*1e30=0，不产生 NaN（W17-V76 原语义保留）
                invLo = 0.0f;
            }
            const uint64_t colA = atBase + (uint64_t)c * mMp;
            AscendC::DataCopyPad(ubCol, mWs[colA], cpColSc, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            for (uint32_t i = 0; i < mA; ++i) {
                // 双字缩放：x*inv 为主项，x*invLo 为一阶修正（invS 的 48 位尾）
                const float xv = ubCol.GetValue(i);
                ubCol.SetValue(i, xv * inv + xv * invLo);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::DataCopyPad(mWs[colA], ubCol, cpColSc);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
        }

        // ---------- 2) 转置 B -> BT ----------
        for (uint32_t i0 = 0; i0 < mA; i0 += R) {
            const uint32_t Re = ((mA - i0) < R) ? (mA - i0) : R;
            AscendC::DataCopyExtParams cpIn(1, Re * mK * (uint32_t)sizeof(float), 0, 0, 0);
            AscendC::DataCopyPad(ubRow, mBinGm[bInBase + (uint64_t)i0 * mK], cpIn, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            const uint32_t Rt = alignUp8(Re);
            for (uint32_t r = 0; r < Re; ++r) {
                for (uint32_t c = 0; c < mK; ++c) {
                    ubT.SetValue(c * Rt + r, ubRow.GetValue((uint64_t)r * mK + c));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
            for (uint32_t c = 0; c < mK; ++c) {
                AscendC::DataCopyExtParams cpOut(1, Re * (uint32_t)sizeof(float), 0, 0, 0);
                AscendC::DataCopyPad(mWs[btBase + (uint64_t)c * mMp + i0], ubT[c * Rt], cpOut);
                AscendC::DataCopyPad(mWs[bt0Base + (uint64_t)c * mMp + i0], ubT[c * Rt], cpOut);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
        }

        AscendC::PRINTF("P3 TB ok b=%d\n", (int32_t)b);
        // ---------- 3) Householder QR ----------
        for (uint32_t j = 0; j < mN; ++j) {
            const uint64_t colJ = atBase + (uint64_t)j * mMp;
            AscendC::DataCopyExtParams cpCol(1, colBytes, 0, 0, 0);
            AscendC::DataCopyPad(ubCol, mWs[colJ], cpCol, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);

            // W24-V603: v 的 [0, j) 必须为 0，才能用「从 0 开始、长度 mA」的 32B 对齐向量指令
            //   （自 W21-V240 移植；ubV[0,j) 无跨列用途，每列在下方 vtv>0 分支内重写 [j,mA)）
            for (uint32_t i = 0; i < mA; ++i) { ubV.SetValue(i, 0.0f); }
            // [W29-V707] LAPACK dlarfg 形式（tau；v[0] 隐含 1）。目标：与 golden=scipy sgels 的舍入对齐。
            //   本地对照（/tmp/w29/vp667_tau.py）：n=16 与 n=64 的容差违例 0/64、0/512（旧单位化形式 n=64 有 2 个）。
            const float a0 = ubCol.GetValue(j);
            float ss = 0.0f, ssC = 0.0f;
            for (uint32_t i = j + 1u; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                tsum_mul(ss, ssC, v, v);
            }
            const float xnorm = sqrt(ss + ssC);
            const float beta = ((a0 >= 0.0f) ? -1.0f : 1.0f) * dlapy2(a0, xnorm);
            const float tau = (beta != 0.0f) ? ((beta - a0) / beta) : 0.0f;
            const float denom = a0 - beta;

            if (tau != 0.0f && denom != 0.0f) {
                ubV.SetValue(j, 1.0f);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    ubV.SetValue(i, ubCol.GetValue(i) / denom);
                }

                // 3a) A 的右侧列
                for (uint32_t c = j + 1; c < mN; ++c) {
                    const uint64_t colC = atBase + (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    float w = 0.0f;
                    if (mA >= 64u && mA < 256u) {
                        // [W27-V634] 分 case 门控：64<=mA<256 向量化（c1/c5/c11），
                        //   mA>=256（c2/c8，n=256）保留 two-float 标量 —— V630 实测只有 c2 退化（0.9902→0.7513）。
                        //   预期：time -55%，pr 与 V603 逐位一致。
                        //   尾部 [mA, len) 显式清零，避免 padding 污染求和
                        const uint32_t len = (mA + 7u) & ~7u;
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(evS);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(evS);
                        AscendC::Mul(ubMul, ubV, ubC, (int32_t)len);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (len > mA) {
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(evS);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(evS);
                            for (uint32_t i = mA; i < len; ++i) { ubMul.SetValue(i, 0.0f); }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(evS);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(evS);
                        }
                        AscendC::ReduceSum<float>(ubRed, ubMul, ubWork, (int32_t)len);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        w = tau * ubRed.GetValue(0);
                    } else {
                        float wC = 0.0f;
                        for (uint32_t i = j; i < mA; ++i) {
                            tsum_mul(w, wC, ubV.GetValue(i), ubC.GetValue(i));
                        }
                        w = tau * (w + wC);
                    }
                    // W24-V603: 向量化 c -= v*w（Axpy，Level-2；自 W21-V240 移植），替代逐元素标量循环
                    //   ubV[0,j)==0 ⇒ [0,j) 段 c 逐位不变（c - 0*w 保持原值）；整段 [0,mA) 32B 对齐
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(evS);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evS);
                    AscendC::Axpy(ubC, ubV, -w, (int32_t)mA);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evV);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evV);
                    AscendC::DataCopyPad(mWs[colC], ubC, cpCol);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
                }

                // 3b) B 的全部列
                for (uint32_t c = 0; c < mK; ++c) {
                    const uint64_t colC = btBase + (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    float w = 0.0f, wC = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
                    }
                    w = tau * (w + wC);
                    // W24-V603: 向量化 c -= v*w（Axpy，Level-2；自 W21-V240 移植），替代逐元素标量循环
                    //   ubV[0,j)==0 ⇒ [0,j) 段 c 逐位不变（c - 0*w 保持原值）；整段 [0,mA) 32B 对齐
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(evS);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evS);
                    AscendC::Axpy(ubC, ubV, -w, (int32_t)mA);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evV);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evV);
                    AscendC::DataCopyPad(mWs[colC], ubC, cpCol);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
                }
            }
            // 3c) 对角写 alpha（列内 i>j 保留 v 分量）
            ubCol.SetValue(j, beta);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::DataCopyPad(mWs[colJ], ubCol, cpCol);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
        }

        AscendC::PRINTF("P4 QR ok b=%d\n", (int32_t)b);
        // ---------- 4) 回代（按列，右到左）：解 R X = C ----------
        for (uint32_t c = 0; c < mK; ++c) {
            const uint64_t bCol = btBase + (uint64_t)c * mMp;
            AscendC::DataCopyExtParams cpCol(1, colBytes, 0, 0, 0);
            AscendC::DataCopyPad(ubX, mWs[bCol], cpCol, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            for (int32_t jj = (int32_t)mN - 1; jj >= 0; --jj) {
                const uint64_t colR = atBase + (uint64_t)jj * mMp;
                AscendC::DataCopyPad(ubCol, mWs[colR], cpCol, pad0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                // W17-V76: 除零守卫（全 0 列 ⇒ R_jj=0），避免 0/0 = NaN
                const float djj = ubCol.GetValue((uint32_t)jj);
                const float xj = (djj != 0.0f) ? (ubX.GetValue((uint32_t)jj) / djj) : 0.0f;
                ubX.SetValue((uint32_t)jj, xj);
                for (uint32_t i = 0; i < (uint32_t)jj; ++i) {
                    ubX.SetValue(i, ubX.GetValue(i) - ubCol.GetValue(i) * xj);
                }
            }
            for (uint32_t i = 0; i < mN; ++i) {
                // W17-V76: 反缩放 x_j = y_j / s_j（s_j 下限 1e-30f）
                const float si = ubS.GetValue(i);
                const float siLo = ubS.GetValue((uint64_t)(mN + i));
                // [W33-VP-608 / B3] 回代缩放段：invS 双字 + 与段 1b 同一套位掩码守卫
                float invS = 1.0f, invSLo = 0.0f;
                if (f32_nonfinite(si)) {
                    invS = 1.0f;
                    invSLo = 0.0f;
                } else if (si > 1e-30f) {
                    tinv2(si, siLo, invS, invSLo);
                } else {
                    invS = 1e30f;
                    invSLo = 0.0f;
                }
                const float xv = ubX.GetValue(i);
                ubSol.SetValue((uint64_t)i * mK + c, xv * invS + xv * invSLo);
            }
        }
        // [W29-V708] tau 形式 + 不置 0：直接读「LAPACK dlarfg 舍入是否让 nk-1 匹配 golden」。
        (void)b;
        // 一次性写 solution（行主序 [n][k]，连续 n*k floats）
        {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::DataCopyExtParams cpS(1, mN * mK * (uint32_t)sizeof(float), 0, 0, 0);
            AscendC::DataCopyPad(mSolGm[solBase], ubSol, cpS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
        }

        AscendC::PRINTF("P5 sol ok b=%d\n", (int32_t)b);
        // ---------- 5) residuals（仅 m>n）：Σ_{i=n}^{m-1} (B_i - A_i·X)² ----------
        //   用 AT0/BT0（原始矩阵的列主序副本）逐列累加，不走 QᵀB 尾部公式
        if (mA > mN) {
            AscendC::DataCopyExtParams cpCol(1, colBytes, 0, 0, 0);
            for (uint32_t i = mN; i < mA; ++i) {
                ubC.SetValue(i, 0.0f);          // ubC 作累加器
            }
            for (int32_t c = (int32_t)mK - 1; c >= 0; --c) {
                for (uint32_t i = mN; i < mA; ++i) {
                    ubC.SetValue(i, 0.0f);
                }
                for (uint32_t j = 0; j < mN; ++j) {
                    const uint64_t colA = at0Base + (uint64_t)j * mMp;
                    AscendC::DataCopyPad(ubCol, mWs[colA], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    const float xj = ubSol.GetValue((uint64_t)j * mK + (uint32_t)c);
                    for (uint32_t i = mN; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) + ubCol.GetValue(i) * xj);
                    }
                }
                const uint64_t bCol = bt0Base + (uint64_t)c * mMp;
                AscendC::DataCopyPad(ubCol, mWs[bCol], cpCol, pad0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                float ss = 0.0f, ssC = 0.0f;
                for (uint32_t i = mN; i < mA; ++i) {
                    const float r = ubCol.GetValue(i) - ubC.GetValue(i);
                    tsum_mul(ss, ssC, r, r);
                }
                ubV.SetValue(0, ss + ssC);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
                AscendC::DataCopyExtParams cp1(1, (uint32_t)sizeof(float), 0, 0, 0);
                AscendC::DataCopyPad(mResGm[(uint64_t)b * (uint64_t)mK + (uint32_t)c], ubV, cp1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
            }
        }
    }

    uint32_t mA = 0, mN = 0, mK = 0, mBatch = 1, mMp = 0, mUsed = 1;
    uint64_t mOffAT = 0, mOffAT0 = 0, mOffBT = 0, mOffBT0 = 0, mOffEnd = 0;
    AscendC::GlobalTensor<DT_A> mAinGm;
    AscendC::GlobalTensor<DT_A> mBinGm;
    AscendC::GlobalTensor<float> mSolGm;
    AscendC::GlobalTensor<float> mResGm;
    AscendC::GlobalTensor<float> mWs;
};

template <typename DT_A>
__global__ __aicore__ void linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                        GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgLstsqTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgLstsqTilingData, tiling_data, tiling);
    KernelLinalgLstsq<DT_A> op;
    op.Init(A, B, solution, residuals, workspace, tiling_data.length,
            tiling_data.m, tiling_data.n, tiling_data.k, tiling_data.batch,
            tiling_data.usedCores);
    op.Process();
}
