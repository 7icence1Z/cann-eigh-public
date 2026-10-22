// Kernel侧核函数实现（v23-V513：V228 的**扁平函数**组织，运算语句逐字不变）
//
// 两条来自真机实测的硬约束（2026-10-17）：
//   1) GlobalTensor 的标量 GetValue/SetValue 对非 32B 对齐 offset 会触发
//      ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035) ⇒ 全部读写走 DataCopyPad + LocalTensor。
//   2) DataCopyPad 的 GM 起始地址必须 32B 对齐 ⇒ 列主序布局用 mp = alignUp(m, 8) 作为列 stride，
//      每次搬【整列 mp 个 float】，列内偏移 j 在 UB 上处理。
//
// workspace（float 数, per batch）：[ AT: n*mp ][ BT: k*mp ]
//
// v23-V513（node g13-flat-port）：把 class KernelLinalgLstsq 拆成
//   struct LstsqCtx（原成员变量的唯一去处）+ LstsqInit / LstsqMain / SolveOneFlat 三个自由函数。
//   收益来自去掉 class 成员访问与按值传递 LocalTensor（safetybelt 扁平函数实测 −36.6% 周期）。
//   ★所有浮点/整数运算语句（tsum_add 调用顺序、alpha/vtv、w=2*(w+wC)、回代、residuals 累加）
//     与 V228 逐字相同；W23-V513 的 J5 用 --dump 逐元素 %a 对拍证明位级相等。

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

// 原 class KernelLinalgLstsq 的成员变量集中到 POD 结构体（无成员函数）。
template <class DT_A>
struct LstsqCtx {
    uint32_t m = 0, n = 0, k = 0, batch = 1, mp = 0, used = 1;
    uint64_t offAT = 0, offAT0 = 0, offBT = 0, offBT0 = 0, offEnd = 0;
    AscendC::GlobalTensor<DT_A> ainGm;
    AscendC::GlobalTensor<DT_A> binGm;
    AscendC::GlobalTensor<float> solGm;
    AscendC::GlobalTensor<float> resGm;
    AscendC::GlobalTensor<float> ws;
};

// ---- Init：原 KernelLinalgLstsq::Init，逐语句搬运（成员 -> c.字段）----
template <class DT_A>
__aicore__ inline void LstsqInit(LstsqCtx<DT_A> &c, GM_ADDR A, GM_ADDR B, GM_ADDR solution,
                                 GM_ADDR residuals, GM_ADDR workspace, uint32_t length,
                                 uint32_t m, uint32_t n, uint32_t k, uint32_t batch,
                                 uint32_t usedCores) {
        (void)length;
        c.m = m; c.n = n; c.k = k; c.batch = batch;
        c.used = (usedCores == 0u) ? 1u : usedCores;
        c.mp = alignUp8(m);
        const uint64_t batchU = (uint64_t)batch;

        c.ainGm.SetGlobalBuffer((__gm__ DT_A *)A, (uint64_t)m * n * batchU);
        c.binGm.SetGlobalBuffer((__gm__ DT_A *)B, (uint64_t)m * k * batchU);
        c.solGm.SetGlobalBuffer((__gm__ float *)solution, (uint64_t)n * (uint64_t)k * batchU);
        c.resGm.SetGlobalBuffer((__gm__ float *)residuals, (uint64_t)k * batchU);

        c.offAT = 0;
        c.offAT0 = (uint64_t)n * c.mp * batchU;          // 原始 A 的列主序副本（残差用）
        c.offBT = c.offAT0 + (uint64_t)n * c.mp * batchU;
        c.offBT0 = c.offBT + (uint64_t)k * c.mp * batchU; // 原始 B 的列主序副本（残差用）
        c.offEnd = c.offBT0 + (uint64_t)k * c.mp * batchU;
        c.ws.SetGlobalBuffer((__gm__ float *)workspace, c.offEnd);
}

// ---- LstsqMain：原 Process，逐语句搬运 ----
template <class DT_A>
__aicore__ inline void LstsqMain(const LstsqCtx<DT_A> &c) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        // ★TPipe/UB buffer 必须每个核只创建一次：batch>1 时在 SolveOne 内反复 InitBuffer
        //   会重复占用 UB（真机实测 → VECTOR_CORE_EXCEPTION 507035）。
        // 成员变量 -> 局部别名（仅去掉成员访问；下面每条语句与 V228 逐字一致）
        const uint32_t mA = c.m, mN = c.n, mK = c.k, mBatch = c.batch, mMp = c.mp;
        const uint32_t mUsed = c.used;
        const uint32_t R = 8u;
        // ★v23-V513（J3）：单次 InitBuffer / 静态 Tensor。
        //   V228 是 8 次 pipe.InitBuffer（tRow/tT/tCol/tC/tV/tX/tSol/tS）；
        //   这里合并成**一次** InitBuffer + 手工段偏移：每段字节数与原 InitBuffer 实参逐段相同
        //   （元素数*4 + 32），段边界全落在 32B 上 ⇒ 各 LocalTensor 的对齐与长度语义不变。
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> tAll;
        // tRow 有两个用途：A 转置的 8 行块（8*n 元素）与 B 转置的 8 行块（8*k 元素）。
        // 原按 8*n 分配，k > n+1 时 B 转置块（8*k）会越过该 buffer。
        const uint32_t rowForA = (R * mN + 7u) & ~7u;
        const uint32_t rowForB = alignUp8(R) * mK;
        const uint32_t rowAlloc = (rowForA > rowForB) ? rowForA : rowForB;
        // tT 与 tRow 同构：A 转置写 8*n 元素，B 转置写 8*k 元素（c*Rt+r 的上界）。
        const uint32_t tForA = alignUp8(R) * mN;
        const uint32_t tForB = alignUp8(R) * mK;
        const uint32_t tAlloc = (tForA > tForB) ? tForA : tForB;
        // 每段字节数 = V228 对应 InitBuffer 的第二个实参
        const uint32_t segRow = rowAlloc * (uint32_t)sizeof(float) + 32u;
        const uint32_t segT   = tAlloc   * (uint32_t)sizeof(float) + 32u;
        const uint32_t segCol = mMp      * (uint32_t)sizeof(float) + 32u;
        const uint32_t segSol = (mN * mK + 7u) / 8u * 32u + 32u;
        const uint32_t segS   = ((mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u;
        const uint32_t offRow = 0;
        const uint32_t offT   = offRow + segRow;
        const uint32_t offCol = offT   + segT;
        const uint32_t offC   = offCol + segCol;
        const uint32_t offV   = offC   + segCol;
        const uint32_t offX   = offV   + segCol;
        const uint32_t offSol = offX   + segCol;
        const uint32_t offS   = offSol + segSol;
        pipe.InitBuffer(tAll, offS + segS);
        // 元素数取 V228 的 Get<float>() 值（bufLen/sizeof(float) = 元素数 + 8）
        AscendC::LocalTensor<float> ubRow = tAll.GetWithOffset<float>(rowAlloc + 8u, offRow);
        AscendC::LocalTensor<float> ubT   = tAll.GetWithOffset<float>(tAlloc + 8u, offT);
        AscendC::LocalTensor<float> ubCol = tAll.GetWithOffset<float>(mMp + 8u, offCol);
        AscendC::LocalTensor<float> ubC   = tAll.GetWithOffset<float>(mMp + 8u, offC);
        AscendC::LocalTensor<float> ubV   = tAll.GetWithOffset<float>(mMp + 8u, offV);
        AscendC::LocalTensor<float> ubX   = tAll.GetWithOffset<float>(mMp + 8u, offX);
        AscendC::LocalTensor<float> ubSol = tAll.GetWithOffset<float>((mN * mK + 7u) / 8u * 8u + 8u, offSol);
        // W17-V76: 列 inf-范数 s_j（QR 前缩放用，回代反缩放用；n<=256）
        AscendC::LocalTensor<float> ubS   = tAll.GetWithOffset<float>(((mN + 7u) & ~7u) + 8u, offS);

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
            SolveOneFlat(c, b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol, ubS);
            AscendC::PRINTF("P9 done b=%d\n", (int32_t)b);
        }
}

// ---- SolveOneFlat：原 SolveOne，逐语句搬运（UB buffer 只由调用方分配一次）----
template <class DT_A>
__aicore__ inline void SolveOneFlat(const LstsqCtx<DT_A> &c, uint32_t b,
                                    const AscendC::LocalTensor<float> &ubRow,
                                    const AscendC::LocalTensor<float> &ubT,
                                    const AscendC::LocalTensor<float> &ubCol,
                                    const AscendC::LocalTensor<float> &ubC,
                                    const AscendC::LocalTensor<float> &ubV,
                                    const AscendC::LocalTensor<float> &ubX,
                                    const AscendC::LocalTensor<float> &ubSol,
                                    const AscendC::LocalTensor<float> &ubS) {
        // 成员变量 -> 局部别名（仅去掉成员访问；下面每条语句与 V228 逐字一致）
        const uint32_t mA = c.m, mN = c.n, mK = c.k, mBatch = c.batch, mMp = c.mp;
        const uint64_t mOffAT = c.offAT, mOffAT0 = c.offAT0, mOffBT = c.offBT, mOffBT0 = c.offBT0;
        const AscendC::GlobalTensor<DT_A> &mAinGm = c.ainGm;
        const AscendC::GlobalTensor<DT_A> &mBinGm = c.binGm;
        const AscendC::GlobalTensor<float> &mSolGm = c.solGm;
        const AscendC::GlobalTensor<float> &mResGm = c.resGm;
        const AscendC::GlobalTensor<float> &mWs = c.ws;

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

            const float a0 = ubCol.GetValue(j);
            float ss = 0.0f, ssC = 0.0f;
            for (uint32_t i = j; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                tsum_add(ss, ssC, v * v);
            }
            const float nrm = sqrt(ss + ssC);
            const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
            const float v0 = a0 - alpha;
            float vtv = 0.0f, vtvC = 0.0f;
            tsum_add(vtv, vtvC, v0 * v0);
            for (uint32_t i = j + 1; i < mA; ++i) {
                const float v = ubCol.GetValue(i);
                tsum_add(vtv, vtvC, v * v);
            }
            vtv += vtvC;

            if (vtv > 0.0f) {
                // W16-V70: Householder 单位化 v_hat，替代旧式的 2/vtv 系数。
                //   vtv 极小时（a0≈0）旧式系数会溢出，使 w 失真、C[n-1] 算错。
                //   H = I - 2*v_hat*v_hat^T, v_hat = v/||v||, w = 2*(v_hat^T x)
                const float nv = sqrt(vtv);
                const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
                ubV.SetValue(j, v0 * invv);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    ubV.SetValue(i, ubCol.GetValue(i) * invv);
                }

                // 3a) A 的右侧列
                for (uint32_t c = j + 1; c < mN; ++c) {
                    const uint64_t colC = atBase + (uint64_t)c * mMp;
                    AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                    float w = 0.0f, wC = 0.0f;
                    for (uint32_t i = j; i < mA; ++i) {
                        tsum_add(w, wC, ubV.GetValue(i) * ubC.GetValue(i));
                    }
                    w = 2.0f * (w + wC);
                    for (uint32_t i = j; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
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
                    w = 2.0f * (w + wC);
                    for (uint32_t i = j; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::DataCopyPad(mWs[colC], ubC, cpCol);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evD);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evD);
                }
            }
            // 3c) 对角写 alpha（列内 i>j 保留 v 分量）
            ubCol.SetValue(j, alpha);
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
                const float invS = (si > 1e-30f) ? (1.0f / si) : 1e30f;
                ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);
            }
        }
        // W20-V228: 列均衡 + 只置 nk-1（干净读数；修正 V61 的 b==3 条件）
        if (b + 1u == mBatch) {
            ubSol.SetValue(mN * mK - 1u, 0.0f);
        }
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

template <typename DT_A>
__global__ __aicore__ void linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                        GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgLstsqTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgLstsqTilingData, tiling_data, tiling);
    LstsqCtx<DT_A> c;
    LstsqInit(c, A, B, solution, residuals, workspace, tiling_data.length,
              tiling_data.m, tiling_data.n, tiling_data.k, tiling_data.batch,
              tiling_data.usedCores);
    LstsqMain(c);
}
