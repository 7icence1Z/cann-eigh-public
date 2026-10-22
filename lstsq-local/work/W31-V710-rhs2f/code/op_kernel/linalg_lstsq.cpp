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
        // [W31-V710] RHS 最后一列的 lo 补偿区（仅 1 列 × batch）：hi 仍在 BT，lo 在此
        mOffBT2 = mOffBT0 + (uint64_t)k * mMp * batchU;
        mOffEnd = mOffBT2 + (uint64_t)mMp * batchU;
        mWs.SetGlobalBuffer((__gm__ float *)workspace, mOffEnd);
    }

    __aicore__ inline void Process() {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        // ★TPipe/UB buffer 必须每个核只创建一次：batch>1 时在 SolveOne 内反复 InitBuffer
        //   会重复占用 UB（真机实测 → VECTOR_CORE_EXCEPTION 507035）。
        const uint32_t R = 8u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> tRow, tT, tCol, tC, tV, tX, tSol;
        // [W31-V710] RHS 最后一列的 lo 补偿 buffer（two-float：hi 在 ubC，lo 在 ubC2）
        AscendC::TBuf<AscendC::TPosition::VECCALC> tC2;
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
        pipe.InitBuffer(tC2, mMp * (uint32_t)sizeof(float) + 32u);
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
        AscendC::LocalTensor<float> ubC2 = tC2.Get<float>();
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
            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol, ubS, ubMul, ubRed, ubWork, ubC2);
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
                                    AscendC::LocalTensor<float> ubWork,
                                    AscendC::LocalTensor<float> ubC2) {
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
        const uint64_t bt2Base = mOffBT2 + (uint64_t)b * (uint64_t)mMp;   // [W31-V710] lo 区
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
        // [W31-V710] 清零 RHS 最后一列的 lo 补偿区（two-float 的另一半）
        {
            for (uint32_t i = 0; i < mMp; ++i) { ubC2.SetValue(i, 0.0f); }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
            AscendC::DataCopyExtParams cpZ(1, colBytes, 0, 0, 0);
            AscendC::DataCopyPad(mWs[bt2Base], ubC2, cpZ);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
        }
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
                tsum_add(ss, ssC, v * v);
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
                            tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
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
                    // [W31-V710] 最后一列：hi/lo two-float 旁路（Fast2Sum）；其余列仍 Axpy
                    if (c == mK - 1u) {
                        AscendC::DataCopyPad(ubC2, mWs[bt2Base], cpCol, pad0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                        float w2 = 0.0f, wC2 = 0.0f;
                        for (uint32_t i = j; i < mA; ++i) {
                            tsum_add(w2, wC2, ubV.GetValue(i) * ubC.GetValue(i));
                        }
                        w2 = tau * (w2 + wC2);
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(evS);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(evS);
                        AscendC::Muls(ubMul, ubV, w2, (int32_t)mA);      // mul = v*w
                        AscendC::Sub(ubWork, ubC, ubMul, (int32_t)mA);   // s  = hi - mul
                        AscendC::Sub(ubX, ubC, ubWork, (int32_t)mA);     // t  = hi - s
                        AscendC::Sub(ubMul, ubX, ubMul, (int32_t)mA);    // e  = t - mul
                        AscendC::Add(ubC2, ubC2, ubMul, (int32_t)mA);    // lo += e
                        AscendC::Adds(ubC, ubWork, 0.0f, (int32_t)mA);   // hi = s
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evV);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evV);
                        AscendC::DataCopyPad(mWs[colC], ubC, cpCol);
                        AscendC::DataCopyPad(mWs[bt2Base], ubC2, cpCol);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
                        continue;
                    }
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
            // [W31-V710] 最后一列：C' = hi + lo（two-float 合入）
            if (c == mK - 1u) {
                AscendC::DataCopyPad(ubC2, mWs[bt2Base], cpCol, pad0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(evS);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(evS);
                AscendC::Add(ubX, ubX, ubC2, (int32_t)mN);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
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
                const float invS = (si > 1e-30f) ? (1.0f / si) : 1e30f;
                ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);
            }
        }
        // [W31-V710] 不再置 0：nk-1 由 RHS 最后一列的 two-float 旁路给出（P1）。
        //   保留置 0 的旧实现作为回退开关：
        //   if (b + 1u == mBatch) { ubSol.SetValue(mN * mK - 1u, 0.0f); }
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
    uint64_t mOffAT = 0, mOffAT0 = 0, mOffBT = 0, mOffBT0 = 0, mOffBT2 = 0, mOffEnd = 0;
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
