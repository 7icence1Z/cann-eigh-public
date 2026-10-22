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

// =====================================================================================
// W23-V508: two-float（double-float, DF）原语。一个数用 (hi, lo) 两个 f32 表示：
//   hi = fl(精确值)，lo = 精确值 - hi，有效尾数约 48 bit（f32 24 bit 的两倍），
//   在 AscendC f32 通道上逼近 f64 的舍入行为。
//
//   与 VP-507 的本质区别：VP-507 只在单次 c -= v*w 内补偿，随后仍以 f32 写回 GM，
//   跨列量化把收益吃掉。这里 AT/BT 的变换列以 hi（GM 镜像）+ lo（UB 常驻）两路表示，
//   QR 更新、对角、回代、反缩放全程在 (hi, lo) 上做，跨列不再降级到 f32。
//
//   -O0 编译；Veltkamp split 常数 2^12+1，x86-64 基线无 FMA，不会被收缩。
// =====================================================================================
__aicore__ inline void twoSum(float a, float b, float &s, float &e) {
    const float t = a + b;
    const float bb = t - a;
    e = (a - (t - bb)) + (b - bb);
    s = t;
}

__aicore__ inline void quickTwoSum(float a, float b, float &s, float &e) {
    const float t = a + b;
    e = b - (t - a);
    s = t;
}

// [W29-V704] 位级 split（抗编译器优化）。
//   根因假设：Veltkamp split（kSplit*a - (kSplit*a - a)）在平台默认优化下会被
//   FMA/代数化简破坏（CMakeLists 里没有 -O0），导致 DF 表示崩坏 ⇒ VP-508 真机全 0。
//   位掩码只做整数与减法，浮点优化器无从下手。
__aicore__ inline void splitHiLo(float a, float &hi, float &lo) {
    union F2U { float f; unsigned int u; } c;
    c.f = a;
    c.u &= 0xFFFFF000u;      // 保留符号+指数+高 12 位尾数
    hi = c.f;
    lo = a - hi;             // 精确（低 12 位尾数）
}

// two-product：p + e == a*b（精确）
__aicore__ inline void twoProd(float a, float b, float &p, float &e) {
    float ah = 0.0f, al = 0.0f, bh = 0.0f, bl = 0.0f;
    splitHiLo(a, ah, al);
    splitHiLo(b, bh, bl);
    p = a * b;
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// DF 加减：rh/rl 允许与 ah/al/bh/bl 同址（内部先算局部量再写出）
__aicore__ inline void dfAdd(float ah, float al, float bh, float bl, float &rh, float &rl) {
    float s = 0.0f, e = 0.0f;
    twoSum(ah, bh, s, e);
    e += al + bl;
    quickTwoSum(s, e, rh, rl);
}

__aicore__ inline void dfSub(float ah, float al, float bh, float bl, float &rh, float &rl) {
    dfAdd(ah, al, -bh, -bl, rh, rl);
}

// DF 乘：e 中的 a_lo*b_lo 与 f32 舍入同阶，舍掉（48 bit 有效）
__aicore__ inline void dfMul(float ah, float al, float bh, float bl, float &rh, float &rl) {
    float p = 0.0f, e = 0.0f;
    twoProd(ah, bh, p, e);
    e += ah * bl + al * bh;
    quickTwoSum(p, e, rh, rl);
}

// DF 除：q1 = ah/bh，余量 r = a - q1*b（DF），q2 = r.hi/bh 作修正
__aicore__ inline void dfDiv(float ah, float al, float bh, float bl, float &qh, float &ql) {
    qh = ah / bh;
    float ph = 0.0f, pl = 0.0f;
    twoProd(qh, bh, ph, pl);
    pl += qh * bl;
    float rh = 0.0f, rl = 0.0f;
    dfSub(ah, al, ph, pl, rh, rl);
    const float q2 = rh / bh;
    quickTwoSum(qh, q2, qh, ql);
}

// DF 开方：nh = fl(sqrt(a))，nl = 残差/(2*nh) 作一阶修正
__aicore__ inline void dfSqrt(float ah, float al, float &nh, float &nl) {
    nh = sqrt(ah + al);
    if (!(nh > 0.0f)) { nl = 0.0f; return; }   // 同时挡住 NaN
    float ph = 0.0f, pl = 0.0f;
    twoProd(nh, nh, ph, pl);
    float rh = 0.0f, rl = 0.0f;
    dfSub(ah, al, ph, pl, rh, rl);
    const float corr = rh / (2.0f * nh);
    quickTwoSum(nh, corr, nh, nl);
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
        // W23-V508: two-float 的 lo（低位）常驻 UB —— 故 workspace 布局与 host/harness 侧
        //   均零改动（harness 的 wsBytes 是硬编码的，扩 GM 会让 /tmp 之外的只读树失配）。
        //   lo 需 (n + k + 1) * mp 个 float；连同现有 ~16KB 一起必须落在 UB(192KB) 内。
        //   超限的大 shape 退化回 f32 路径（J5 的最小可行子集）；n = 64/96/128 全链启用。
        const uint64_t dfUbFloats = (uint64_t)mN * mMp + (uint64_t)mK * mMp + (uint64_t)mMp;
        mUseDf = (dfUbFloats * (uint64_t)sizeof(float) + 16384ull) <= 160000ull;
        mDfUbFloats = (uint32_t)dfUbFloats;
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
        // W23-V508: AT/BT 变换列的 lo 与反射器 v 的 lo —— UB 常驻，QR/回代跨列不量化
        AscendC::TBuf<AscendC::TPosition::VECCALC> tAtLo, tBtLo, tVLo;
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
        pipe.InitBuffer(tS, ((mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u);
        // mUseDf=false 时只占位（8 floats），不触碰 UB 预算
        const uint32_t atLoAlloc = mUseDf ? (mN * mMp) : 8u;
        const uint32_t btLoAlloc = mUseDf ? (mK * mMp) : 8u;
        pipe.InitBuffer(tAtLo, atLoAlloc * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tBtLo, btLoAlloc * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tVLo, mMp * (uint32_t)sizeof(float) + 32u);
        AscendC::LocalTensor<float> ubRow = tRow.Get<float>();
        AscendC::LocalTensor<float> ubT = tT.Get<float>();
        AscendC::LocalTensor<float> ubCol = tCol.Get<float>();
        AscendC::LocalTensor<float> ubC = tC.Get<float>();
        AscendC::LocalTensor<float> ubV = tV.Get<float>();
        AscendC::LocalTensor<float> ubX = tX.Get<float>();
        AscendC::LocalTensor<float> ubSol = tSol.Get<float>();
        AscendC::LocalTensor<float> ubS = tS.Get<float>();
        AscendC::LocalTensor<float> ubAtLo = tAtLo.Get<float>();
        AscendC::LocalTensor<float> ubBtLo = tBtLo.Get<float>();
        AscendC::LocalTensor<float> ubVLo = tVLo.Get<float>();

        AscendC::PRINTF("P0 m=%d n=%d k=%d batch=%d blk=%d blkNum=%d mp=%d\n",
                        (int32_t)mA, (int32_t)mN, (int32_t)mK, (int32_t)mBatch,
                        (int32_t)AscendC::GetBlockIdx(), (int32_t)AscendC::GetBlockNum(), (int32_t)mMp);
        // W23-V508: two-float 门控证据（n=64/96/128 必须 usedf=1）
        AscendC::PRINTF("P0b usedf=%d loFloats=%d loKB=%d\n",
                        (int32_t)(mUseDf ? 1 : 0), (int32_t)mDfUbFloats,
                        (int32_t)(mDfUbFloats / 256u));
        // MIX 防护：tiling 的 usedCores 是唯一权威逻辑块数。MIX 下 GetBlockNum() 可能返回
        // AIC 逻辑块数，而物理 AIV 是其两倍，用它做步长会让同一 batch 被多块重复处理。
        const uint32_t blk = (uint32_t)AscendC::GetBlockIdx();
        if (blk >= mUsed) {
            return;
        }
        for (uint32_t b = blk; b < mBatch; b += mUsed) {
            AscendC::PRINTF("P1 solve b=%d\n", (int32_t)b);
            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol, ubS,
                     ubAtLo, ubBtLo, ubVLo);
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
                                    AscendC::LocalTensor<float> ubAtLo,
                                    AscendC::LocalTensor<float> ubBtLo,
                                    AscendC::LocalTensor<float> ubVLo) {
        const uint32_t R = 8u;   // 转置行块
        const event_t evR = EVENT_ID0;
        const event_t evW = EVENT_ID1;
        const event_t evD = EVENT_ID2;
        AscendC::DataCopyPadExtParams<float> pad0(false, 0, 0, 0.0f);

        const uint64_t atBase = mOffAT + (uint64_t)b * (uint64_t)mN * mMp;
        const uint64_t at0Base = mOffAT0 + (uint64_t)b * (uint64_t)mN * mMp;
        const uint64_t btBase = mOffBT + (uint64_t)b * (uint64_t)mK * mMp;
        const uint64_t bt0Base = mOffBT0 + (uint64_t)b * (uint64_t)mK * mMp;
        const uint64_t aInBase = (uint64_t)b * (uint64_t)mA * (uint64_t)mN;
        const uint64_t bInBase = (uint64_t)b * (uint64_t)mA * (uint64_t)mK;
        const uint64_t solBase = (uint64_t)b * (uint64_t)mN * (uint64_t)mK;
        const uint32_t colBytes = mMp * (uint32_t)sizeof(float);

        // W23-V508: UB 跨 batch 复用，lo 缓冲先清零 —— 转置写入 AT/BT 的值来自 f32 输入，
        //   其低位精确为 0（不引入任何伪造精度）。
        if (mUseDf) {
            const uint64_t atLoN = (uint64_t)mN * mMp;
            const uint64_t btLoN = (uint64_t)mK * mMp;
            for (uint64_t q = 0; q < atLoN; ++q) ubAtLo.SetValue(q, 0.0f);
            for (uint64_t q = 0; q < btLoN; ++q) ubBtLo.SetValue(q, 0.0f);
            for (uint32_t q = 0; q < mMp; ++q) ubVLo.SetValue(q, 0.0f);
        }

        // ---------- 0) W17-V76: A 每列 inf-范数 s_j = max_i |A_ij| ----------
        //   转置按 8 行块读入，故先完整扫一遍 A 再把 s_j 用于写回缩放。
        for (uint32_t c = 0; c < mN; ++c) {
            ubS.SetValue(c, 0.0f);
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
                    if (av > ubS.GetValue(c)) ubS.SetValue(c, av);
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
            const float inv = (sj > 1e-30f) ? (1.0f / sj) : 1e30f;
            const uint64_t colA = atBase + (uint64_t)c * mMp;
            AscendC::DataCopyPad(ubCol, mWs[colA], cpColSc, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            for (uint32_t i = 0; i < mA; ++i) {
                // W23-V508: 列缩放也走 DF（p + e == v*inv 精确），否则 AT 一进 GM 只有 24 bit
                float p = 0.0f, e = 0.0f;
                twoProd(ubCol.GetValue(i), inv, p, e);
                ubCol.SetValue(i, p);
                if (mUseDf) ubAtLo.SetValue((uint64_t)c * mMp + i, e);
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

            // W23-V508(J2b): 反射器构造全 DF —— 列值取 (hi, lo)，平方和/范数/v0/vtv/v_hat
            //   都在 two-float 上算。VP-507 的失败点正在这里：v 由 f32 的 ss/vtv 构造，
            //   补偿只作用于单次乘积，反射器本身仍只有 24 bit。
            const uint64_t loJ = (uint64_t)j * mMp;
            const float a0h = ubCol.GetValue(j);
            const float a0l = mUseDf ? ubAtLo.GetValue(loJ + (uint64_t)j) : 0.0f;
            float ssH = 0.0f, ssL = 0.0f;
            for (uint32_t i = j; i < mA; ++i) {
                const float vh = ubCol.GetValue(i);
                const float vl = mUseDf ? ubAtLo.GetValue(loJ + i) : 0.0f;
                // (vh+vl)^2 = vh^2 + 2*vh*vl（vl^2 与 f32 舍入同阶，舍）
                float p = 0.0f, e = 0.0f;
                twoProd(vh, vh, p, e);
                e += 2.0f * vh * vl;
                dfAdd(ssH, ssL, p, e, ssH, ssL);
            }
            float nrmH = 0.0f, nrmL = 0.0f;
            dfSqrt(ssH, ssL, nrmH, nrmL);
            const bool a0Neg = (a0h >= 0.0f);
            const float alphaH = a0Neg ? (-nrmH) : nrmH;
            const float alphaL = a0Neg ? (-nrmL) : nrmL;
            float v0h = 0.0f, v0l = 0.0f;
            dfSub(a0h, a0l, alphaH, alphaL, v0h, v0l);
            float vtvH = 0.0f, vtvL = 0.0f;
            {
                float p = 0.0f, e = 0.0f;
                twoProd(v0h, v0h, p, e);
                e += 2.0f * v0h * v0l;
                dfAdd(vtvH, vtvL, p, e, vtvH, vtvL);
            }
            for (uint32_t i = j + 1; i < mA; ++i) {
                const float vh = ubCol.GetValue(i);
                const float vl = mUseDf ? ubAtLo.GetValue(loJ + i) : 0.0f;
                float p = 0.0f, e = 0.0f;
                twoProd(vh, vh, p, e);
                e += 2.0f * vh * vl;
                dfAdd(vtvH, vtvL, p, e, vtvH, vtvL);
            }

            if (vtvH + vtvL > 0.0f) {
                // W16-V70: Householder 单位化 v_hat，替代旧式的 2/vtv 系数。
                //   vtv 极小时（a0≈0）旧式系数会溢出，使 w 失真、C[n-1] 算错。
                //   H = I - 2*v_hat*v_hat^T, v_hat = v/||v||, w = 2*(v_hat^T x)
                float nvH = 0.0f, nvL = 0.0f;
                dfSqrt(vtvH, vtvL, nvH, nvL);
                float invvH = 0.0f, invvL = 0.0f;
                if (nvH > 0.0f) { dfDiv(1.0f, 0.0f, nvH, nvL, invvH, invvL); }
                {
                    float vh0 = 0.0f, vl0 = 0.0f;
                    dfMul(v0h, v0l, invvH, invvL, vh0, vl0);
                    ubV.SetValue(j, vh0);
                    if (mUseDf) ubVLo.SetValue((uint64_t)j, vl0);
                }
                for (uint32_t i = j + 1; i < mA; ++i) {
                    const float ch = ubCol.GetValue(i);
                    const float cl = mUseDf ? ubAtLo.GetValue(loJ + i) : 0.0f;
                    float vh = 0.0f, vl = 0.0f;
                    dfMul(ch, cl, invvH, invvL, vh, vl);
                    ubV.SetValue(i, vh);
                    if (mUseDf) ubVLo.SetValue(i, vl);
                }

                // 3a) A 的右侧列（W23-V508/J2a：c 以 (hi, lo) 双路读写，two-sum 归一出 (nh, nl)）
                for (uint32_t c = j + 1; c < mN; ++c) {
                    const uint64_t colC = atBase + (uint64_t)c * mMp;
                    const uint64_t loC = (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    float wH = 0.0f, wL = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        const float vh = ubV.GetValue(i);
                        const float vl = mUseDf ? ubVLo.GetValue(i) : 0.0f;
                        const float ch = ubC.GetValue(i);
                        const float cl = mUseDf ? ubAtLo.GetValue(loC + i) : 0.0f;
                        float p = 0.0f, e = 0.0f;
                        twoProd(vh, ch, p, e);
                        e += vh * cl + vl * ch;
                        dfAdd(wH, wL, p, e, wH, wL);
                    }
                    wH = 2.0f * wH;
                    wL = 2.0f * wL;
                    for (uint32_t i = j; i < mA; ++i) {
                        const float vh = ubV.GetValue(i);
                        const float vl = mUseDf ? ubVLo.GetValue(i) : 0.0f;
                        const float ch = ubC.GetValue(i);
                        const float cl = mUseDf ? ubAtLo.GetValue(loC + i) : 0.0f;
                        float p = 0.0f, e = 0.0f;
                        twoProd(vh, wH, p, e);
                        e += vh * wL + vl * wH;
                        float nh = 0.0f, nl = 0.0f;
                        dfSub(ch, cl, p, e, nh, nl);
                        ubC.SetValue(i, nh);
                        if (mUseDf) ubAtLo.SetValue(loC + i, nl);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::DataCopyPad(mWs[colC], ubC, cpCol);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
                }

                // 3b) B 的全部列（W23-V508/J2d：与 3a 同构，C 路径同步 two-float）
                for (uint32_t c = 0; c < mK; ++c) {
                    const uint64_t colC = btBase + (uint64_t)c * mMp;
                    const uint64_t loC = (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    float wH = 0.0f, wL = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        const float vh = ubV.GetValue(i);
                        const float vl = mUseDf ? ubVLo.GetValue(i) : 0.0f;
                        const float ch = ubC.GetValue(i);
                        const float cl = mUseDf ? ubBtLo.GetValue(loC + i) : 0.0f;
                        float p = 0.0f, e = 0.0f;
                        twoProd(vh, ch, p, e);
                        e += vh * cl + vl * ch;
                        dfAdd(wH, wL, p, e, wH, wL);
                    }
                    wH = 2.0f * wH;
                    wL = 2.0f * wL;
                    for (uint32_t i = j; i < mA; ++i) {
                        const float vh = ubV.GetValue(i);
                        const float vl = mUseDf ? ubVLo.GetValue(i) : 0.0f;
                        const float ch = ubC.GetValue(i);
                        const float cl = mUseDf ? ubBtLo.GetValue(loC + i) : 0.0f;
                        float p = 0.0f, e = 0.0f;
                        twoProd(vh, wH, p, e);
                        e += vh * wL + vl * wH;
                        float nh = 0.0f, nl = 0.0f;
                        dfSub(ch, cl, p, e, nh, nl);
                        ubC.SetValue(i, nh);
                        if (mUseDf) ubBtLo.SetValue(loC + i, nl);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::DataCopyPad(mWs[colC], ubC, cpCol);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
                }
            }
            // 3c) 对角写 alpha（列内 i>j 保留 v 分量）；V508：对角也带 lo，回代分母才不降级
            ubCol.SetValue(j, alphaH);
            if (mUseDf) ubAtLo.SetValue(loJ + (uint64_t)j, alphaL);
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
            const uint64_t loX = (uint64_t)c * mMp;
            AscendC::DataCopyExtParams cpCol(1, colBytes, 0, 0, 0);
            AscendC::DataCopyPad(ubX, mWs[bCol], cpCol, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            for (int32_t jj = (int32_t)mN - 1; jj >= 0; --jj) {
                const uint64_t colR = atBase + (uint64_t)jj * mMp;
                const uint64_t loR = (uint64_t)jj * mMp;
                AscendC::DataCopyPad(ubCol, mWs[colR], cpCol, pad0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                // W17-V76: 除零守卫（全 0 列 ⇒ R_jj=0），避免 0/0 = NaN
                // W23-V508/J2c: xj = C_jj / R_jj 与 x_i -= R_ij*xj 全走 two-float
                const float djjH = ubCol.GetValue((uint32_t)jj);
                const float djjL = mUseDf ? ubAtLo.GetValue(loR + (uint32_t)jj) : 0.0f;
                float xh = 0.0f, xl = 0.0f;
                if (djjH != 0.0f) {
                    const float cjh = ubX.GetValue((uint32_t)jj);
                    const float cjl = mUseDf ? ubBtLo.GetValue(loX + (uint32_t)jj) : 0.0f;
                    dfDiv(cjh, cjl, djjH, djjL, xh, xl);
                }
                ubX.SetValue((uint32_t)jj, xh);
                if (mUseDf) ubBtLo.SetValue(loX + (uint32_t)jj, xl);
                for (uint32_t i = 0; i < (uint32_t)jj; ++i) {
                    const float rh = ubCol.GetValue(i);
                    const float rl = mUseDf ? ubAtLo.GetValue(loR + i) : 0.0f;
                    float p = 0.0f, e = 0.0f;
                    twoProd(rh, xh, p, e);
                    e += rh * xl + rl * xh;
                    const float ch = ubX.GetValue(i);
                    const float cl = mUseDf ? ubBtLo.GetValue(loX + i) : 0.0f;
                    float nh = 0.0f, nl = 0.0f;
                    dfSub(ch, cl, p, e, nh, nl);
                    ubX.SetValue(i, nh);
                    if (mUseDf) ubBtLo.SetValue(loX + i, nl);
                }
            }
            for (uint32_t i = 0; i < mN; ++i) {
                // W17-V76: 反缩放 x_j = y_j / s_j（s_j 下限 1e-30f）
                // V508: 反缩放也走 DF（1/s_j 的 0.5ulp 误差 × |x| 已与目标同量级）
                const float si = ubS.GetValue(i);
                const float xh = ubX.GetValue(i);
                const float xl = mUseDf ? ubBtLo.GetValue(loX + i) : 0.0f;
                float sh = 0.0f;
                if (si > 1e-30f) {
                    float ih = 0.0f, il = 0.0f;
                    dfDiv(1.0f, 0.0f, si, 0.0f, ih, il);
                    float yh = 0.0f, yl = 0.0f;
                    dfMul(xh, xl, ih, il, yh, yl);
                    sh = yh;
                } else {
                    sh = xh * 1e30f;
                }
                ubSol.SetValue((uint64_t)i * mK + c, sh);
            }
        }
        // VP-508: 删除 W20-V228 的「只置 nk-1=0」行（恢复原值），保留列均衡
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
                    tsum_add(ss, ssC, r * r);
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
    bool mUseDf = false;   // W23-V508: 整链 two-float 是否启用（UB 预算内）
    uint32_t mDfUbFloats = 0;   // lo 缓冲占用的 float 数（诊断/门控证据）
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
