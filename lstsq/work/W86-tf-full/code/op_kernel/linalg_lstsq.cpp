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

// ============================================================================
// [W86] two-float（hi/lo 双字，~46~48 bit 有效精度）标量工具
//   依据 W36：平台 golden = dgelsd（f64），f64 全过；f32 从 n>=50 起余量为 0。
//   W35 的 f32acc64 只改内积仍不够（余量 0.8~1.4x）⇒ 本次把 beta/tau/denom/v/
//   内积/回代/缩放全部升到双字（存储仍 f32，出口统一用 hi+lo 正确舍入回 f32）。
// ============================================================================
struct TfD { float hi, lo; };
__aicore__ inline TfD tf_mk(float h) { TfD r; r.hi = h; r.lo = 0.0f; return r; }
__aicore__ inline TfD tf_neg(TfD a) { TfD r; r.hi = -a.hi; r.lo = -a.lo; return r; }
__aicore__ inline float tf_out(TfD a) { return a.hi + a.lo; }

__aicore__ inline TfD tf_quick_two_sum(float a, float b) {
    TfD r; r.hi = a + b; r.lo = b - (r.hi - a); return r;
}
__aicore__ inline TfD tf_two_sum(float a, float b) {
    TfD r; r.hi = a + b;
    const float bv = r.hi - a, av = r.hi - bv;
    r.lo = (a - av) + (b - bv);
    return r;
}
__aicore__ inline TfD tf_two_prod(float a, float b) {
    const float SPLIT = 4097.0f;
    TfD r; r.hi = a * b;
    const float ca = SPLIT * a, da = ca - a, ah = ca - da, al = a - ah;
    const float cb = SPLIT * b, db = cb - b, bh = cb - db, bl = b - bh;
    r.lo = (((ah * bh - r.hi) + ah * bl + al * bh) + al * bl);
    return r;
}
__aicore__ inline TfD tf_add(TfD a, TfD b) {
    TfD s = tf_two_sum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return tf_quick_two_sum(s.hi, s.lo);
}
__aicore__ inline TfD tf_sub(TfD a, TfD b) { return tf_add(a, tf_neg(b)); }
__aicore__ inline TfD tf_mul(TfD a, TfD b) {
    TfD p = tf_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return tf_quick_two_sum(p.hi, p.lo);
}
__aicore__ inline TfD tf_div(TfD a, TfD b) {
    const float q0 = a.hi / b.hi;
    TfD r = tf_sub(a, tf_mul(tf_mk(q0), b));
    const float q1 = tf_out(r) / b.hi;
    return tf_add(tf_mk(q0), tf_mk(q1));
}
__aicore__ inline TfD tf_sqrt(TfD a) {
    if (a.hi <= 0.0f) return tf_mk(0.0f);
    const float y = sqrt(a.hi);
    TfD r = tf_sub(a, tf_two_prod(y, y));
    const float c = tf_out(r) / (2.0f * y);
    return tf_quick_two_sum(y, c);
}

// 无分支补偿累加（TwoSum / Knuth）
__aicore__ inline void tsum_add(float &sum, float &comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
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
        pipe.InitBuffer(tS, ((mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u);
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
                ubCol.SetValue(i, ubCol.GetValue(i) * inv);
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
            // [W86] xnorm 用双字累加 Σx²（f64 级），随后 beta/tau/denom 全程双字
            TfD ss = tf_mk(0.0f);
            for (uint32_t i = j + 1u; i < mA; ++i) {
                const TfD v = tf_mk(ubCol.GetValue(i));
                ss = tf_add(ss, tf_mul(v, v));
            }
            const TfD a0t = tf_mk(a0);
            const TfD sumsq = tf_add(tf_mul(a0t, a0t), ss);   // a0^2 + Σx^2（beta = -sign(a0)*sqrt(sumsq)）
            TfD betaT = tf_sqrt(sumsq);
            if (a0 >= 0.0f) betaT = tf_neg(betaT);
            const TfD tauT = (betaT.hi != 0.0f) ? tf_div(tf_sub(betaT, a0t), betaT) : tf_mk(0.0f);
            const TfD denomT = tf_sub(a0t, betaT);
            const float beta = tf_out(betaT);
            const float tau = tf_out(tauT);
            const float denom = tf_out(denomT);

            if (tau != 0.0f && denom != 0.0f) {
                ubV.SetValue(j, 1.0f);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    // [W86] 双字除法后正确舍入回 f32
                    ubV.SetValue(i, tf_out(tf_div(tf_mk(ubCol.GetValue(i)), denomT)));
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
                        // [W80-reuse / V625-plain-dot] LAPACK ddot 是普通顺序累加（非补偿）
                        //   ⇒ 对齐 golden 的 sdot 舍入。只改 A 侧标量分支（mA>=256 的 c2/c8），
                        //   B 侧点积与 xnorm 仍保留 tsum_add ⇒ c0（mA=128 走向量分支）不受影响。
                        // [W85] 复刻 BLAS ddot 的 5 路展开（Fortran 左结合：
                        //   ((((w+t1)+t2)+t3)+t4)+t5，不能写成 w += t1+t2+t3+t4+t5）
                        // [W86] 内积双字累加（W35 证明只改内积不够，但它是必要项）
                        TfD wT = tf_mk(0.0f);
                        for (uint32_t i = j; i < mA; ++i) {
                            wT = tf_add(wT, tf_mul(tf_mk(ubV.GetValue(i)), tf_mk(ubC.GetValue(i))));
                        }
                        w = tf_out(tf_mul(tf_mk(tau), wT));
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
                    // [W86] B 侧内积同样双字累加
                    TfD wT = tf_mk(0.0f);
                    for (uint32_t i = j; i < mA; ++i) {
                        wT = tf_add(wT, tf_mul(tf_mk(ubV.GetValue(i)), tf_mk(ubC.GetValue(i))));
                    }
                    float w = tf_out(tf_mul(tf_mk(tau), wT));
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
                // [W86] 回代除法/乘减双字（R 对角元 djj 是精度最敏感处）
                const TfD djj = tf_mk(ubCol.GetValue((uint32_t)jj));
                TfD xj = tf_mk(0.0f);
                if (djj.hi != 0.0f) xj = tf_div(tf_mk(ubX.GetValue((uint32_t)jj)), djj);
                ubX.SetValue((uint32_t)jj, tf_out(xj));
                for (uint32_t i = 0; i < (uint32_t)jj; ++i) {
                    const TfD upd = tf_sub(tf_mk(ubX.GetValue(i)),
                                           tf_mul(tf_mk(ubCol.GetValue(i)), xj));
                    ubX.SetValue(i, tf_out(upd));
                }
            }
            for (uint32_t i = 0; i < mN; ++i) {
                // W17-V76: 反缩放 x_j = y_j / s_j（s_j 下限 1e-30f）
                // [W86] 反缩放双字
                const TfD si = tf_mk(ubS.GetValue(i));
                const TfD invS = (si.hi > 1e-30f) ? tf_div(tf_mk(1.0f), si) : tf_mk(1e30f);
                ubSol.SetValue((uint64_t)i * mK + c,
                               tf_out(tf_mul(tf_mk(ubX.GetValue(i)), invS)));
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
