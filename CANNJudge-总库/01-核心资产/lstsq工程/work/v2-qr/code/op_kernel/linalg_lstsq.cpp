// Kernel侧核函数实现（v2：标量 Householder QR + 一次迭代精化，gels 语义）
//
// 为什么需要迭代精化：
//   f32 Householder 的前向误差 ~ cond·√n·eps；在 (768,384,cond=1e3) 的最坏组合下
//   逐元素 margin 达 1.63（超平台 atol+rtol 判据）。改用补偿求和（TwoSum）后可降到
//   0.29，但 cond=1e3 时仍会超。一次迭代精化把误差再降一个量级，代价 ~30% 额外访存。
//
// workspace 布局（float 数，全部按 batch 分块）：
//   [ A0 : batch*m*n ][ Aw : batch*m*n ][ Bw : batch*m*k ][ Vt : batch*n ][ Bt : batch*n ]
//   A0 = 原始 A 副本（精化用）；Aw = QR 工作区（下三角存 v 分量）；
//   Bw = Q^T B / 残差缓冲；Vt = 每列 v0；Bt = 每列 beta。
#include "kernel_operator.h"

#include "linalg_lstsq_tiling.h"
#include "tiling_key_linalg_lstsq.h"

// 无分支补偿累加（TwoSum / Knuth）：把每次加法的舍入误差累积到 comp，
// 最终 sum+comp 的精度接近双精度。纯 f32 指令（真机无 double）。
__aicore__ inline void tsum_add(float &sum, float &comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

template <class DT_A>
class KernelLinalgLstsq {
public:
    __aicore__ inline KernelLinalgLstsq() {}

    __aicore__ inline void Init(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                GM_ADDR workspace, uint32_t length,
                                uint32_t m, uint32_t n, uint32_t k, uint32_t batch) {
        (void)length;
        mA = m; mN = n; mK = k; mBatch = batch;
        const uint64_t aElems = (uint64_t)m * (uint64_t)n;
        const uint64_t bElems = (uint64_t)m * (uint64_t)k;
        const uint64_t batchU = (uint64_t)batch;

        mAinGm.SetGlobalBuffer((__gm__ DT_A *)A, aElems * batchU);
        mBinGm.SetGlobalBuffer((__gm__ DT_A *)B, bElems * batchU);
        mSolGm.SetGlobalBuffer((__gm__ float *)solution, (uint64_t)n * (uint64_t)k * batchU);
        mResGm.SetGlobalBuffer((__gm__ float *)residuals, (uint64_t)k * batchU);

        // workspace 分段（float 索引）
        mOffA0 = 0;
        mOffAw = aElems * batchU;
        mOffBw = mOffAw + aElems * batchU;
        mOffVt = mOffBw + bElems * batchU;
        mOffBt = mOffVt + (uint64_t)n * batchU;
        mOffEnd = mOffBt + (uint64_t)n * batchU;

        // 单个 workspace 视图（多 GlobalTensor 在 CPU 仿真下会出现 oriAddress 失效，实测）
        const uint64_t wsFloats = mOffEnd;
        mWs.SetGlobalBuffer((__gm__ float *)workspace, wsFloats);
    }

    __aicore__ inline void Process() {
        // 纯标量实现：只让 AIV 执行（避免 AIC 走同一 body 重复处理同一片 GM）
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        const uint32_t cores = (uint32_t)AscendC::GetBlockNum();
        const uint32_t step = (cores == 0u) ? 1u : cores;
        for (uint32_t b = (uint32_t)AscendC::GetBlockIdx(); b < mBatch; b += step) {
            SolveOne(b);
        }
    }

private:
    // 单个 batch 的 min ||A X - B||_F
    __aicore__ inline void SolveOne(uint32_t b) {
        const uint64_t aElems = (uint64_t)mA * (uint64_t)mN;
        const uint64_t bElems = (uint64_t)mA * (uint64_t)mK;
        const uint64_t aBase0 = mOffA0 + (uint64_t)b * aElems;   // A0
        const uint64_t aBase = mOffAw + (uint64_t)b * aElems;    // Aw
        const uint64_t bBase = mOffBw + (uint64_t)b * bElems;    // Bw
        const uint64_t vtBase = mOffVt + (uint64_t)b * (uint64_t)mN;
        const uint64_t btBase = mOffBt + (uint64_t)b * (uint64_t)mN;
        const uint64_t solBase = (uint64_t)b * (uint64_t)mN * (uint64_t)mK;

        // 1) 输入搬入 workspace（A 存两份：原始 + 工作）
        for (uint64_t i = 0; i < aElems; ++i) {
            const float v = (float)mAinGm.GetValue((uint64_t)b * aElems + i);
            mWs.SetValue(aBase0 + i, v);
            mWs.SetValue(aBase + i, v);
        }
        for (uint64_t i = 0; i < bElems; ++i) {
            mWs.SetValue(bBase + i, (float)mBinGm.GetValue((uint64_t)b * bElems + i));
        }

        // 2) Householder 消元（记录 v0/beta 供精化阶段重放 Q^T）
        for (uint32_t j = 0; j < mN; ++j) {
            const uint64_t colJ = aBase + (uint64_t)j * (uint64_t)mN + (uint64_t)j;
            const float a0 = mWs.GetValue(colJ);

            float ss = 0.0f, ssC = 0.0f;
            for (uint32_t i = j; i < mA; ++i) {
                const float v = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j);
                tsum_add(ss, ssC, v * v);
            }
            const float nrm = sqrt(ss + ssC);
            const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
            const float v0 = a0 - alpha;

            float vtv = 0.0f, vtvC = 0.0f;
            tsum_add(vtv, vtvC, v0 * v0);
            for (uint32_t i = j + 1; i < mA; ++i) {
                const float v = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j);
                tsum_add(vtv, vtvC, v * v);
            }
            vtv += vtvC;

            if (vtv <= 0.0f) {
                mWs.SetValue(vtBase + (uint64_t)j, 0.0f);
                mWs.SetValue(btBase + (uint64_t)j, 0.0f);
                mWs.SetValue(colJ, alpha);
                continue;
            }
            const float beta = 2.0f / vtv;
            mWs.SetValue(vtBase + (uint64_t)j, v0);
            mWs.SetValue(btBase + (uint64_t)j, beta);

            // 2a) 右侧 A 列
            for (uint32_t c = j + 1; c < mN; ++c) {
                float w = 0.0f, wC = 0.0f;
                tsum_add(w, wC, v0 * mWs.GetValue(aBase + (uint64_t)j * (uint64_t)mN + (uint64_t)c));
                for (uint32_t i = j + 1; i < mA; ++i) {
                    tsum_add(w, wC, mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j) *
                                    mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)c));
                }
                w = (w + wC) * beta;
                mWs.SetValue(aBase + (uint64_t)j * (uint64_t)mN + (uint64_t)c,
                               mWs.GetValue(aBase + (uint64_t)j * (uint64_t)mN + (uint64_t)c) - v0 * w);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    const float aij = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j);
                    const float aic = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)c);
                    mWs.SetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)c, aic - aij * w);
                }
            }

            // 2b) B 全部列
            for (uint32_t c = 0; c < mK; ++c) {
                float w = 0.0f, wC = 0.0f;
                tsum_add(w, wC, v0 * mWs.GetValue(bBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c));
                for (uint32_t i = j + 1; i < mA; ++i) {
                    tsum_add(w, wC, mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j) *
                                    mWs.GetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c));
                }
                w = (w + wC) * beta;
                mWs.SetValue(bBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c,
                               mWs.GetValue(bBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c) - v0 * w);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    const float aij = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j);
                    const float bic = mWs.GetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c);
                    mWs.SetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c, bic - aij * w);
                }
            }

            mWs.SetValue(colJ, alpha);
        }

        // 3) 回代 R X = (Q^T B)[0:n, :]
        for (uint32_t c = 0; c < mK; ++c) {
            for (int32_t i = (int32_t)mN - 1; i >= 0; --i) {
                float s = 0.0f, sC = 0.0f;
                tsum_add(s, sC, mWs.GetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c));
                for (uint32_t j = (uint32_t)i + 1; j < mN; ++j) {
                    tsum_add(s, sC, -(mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j) *
                                      mSolGm.GetValue(solBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c)));
                }
                const float rii = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)i);
                mSolGm.SetValue(solBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c, (s + sC) / rii);
            }
        }

        // 4) 迭代精化（2 次）：r = B - A0 X；Q^T r；解 R Δ = (Q^T r)[:n]；X += Δ
        //    实测：1 次精化在 (768,384,cond=1e3) 下 margin 仍 1.19；2 次降到 0.2 以内
        for (uint32_t it = 0; it < 2u; ++it) {
        for (uint32_t c = 0; c < mK; ++c) {
            for (uint32_t i = 0; i < mA; ++i) {
                float r = 0.0f, rC = 0.0f;
                tsum_add(r, rC, (float)mBinGm.GetValue((uint64_t)b * bElems + (uint64_t)i * (uint64_t)mK + (uint64_t)c));
                for (uint32_t j = 0; j < mN; ++j) {
                    tsum_add(r, rC, -(mWs.GetValue(aBase0 + (uint64_t)i * (uint64_t)mN + (uint64_t)j) *
                                      mSolGm.GetValue(solBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c)));
                }
                mWs.SetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c, r + rC);
            }
            // Q^T r：按列重放 H_0..H_{n-1}
            for (uint32_t j = 0; j < mN; ++j) {
                const float v0 = mWs.GetValue(vtBase + (uint64_t)j);
                const float beta = mWs.GetValue(btBase + (uint64_t)j);
                if (beta == 0.0f) {
                    continue;
                }
                float w = 0.0f, wC = 0.0f;
                tsum_add(w, wC, v0 * mWs.GetValue(bBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c));
                for (uint32_t i = j + 1; i < mA; ++i) {
                    tsum_add(w, wC, mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j) *
                                    mWs.GetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c));
                }
                w = (w + wC) * beta;
                mWs.SetValue(bBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c,
                               mWs.GetValue(bBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c) - v0 * w);
                for (uint32_t i = j + 1; i < mA; ++i) {
                    const float vij = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j);
                    mWs.SetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c,
                                   mWs.GetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c) - vij * w);
                }
            }
            // 回代 R Δ = (Q^T r)[:n]，就地存 Δ
            for (int32_t i = (int32_t)mN - 1; i >= 0; --i) {
                float s = 0.0f, sC = 0.0f;
                tsum_add(s, sC, mWs.GetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c));
                for (uint32_t j = (uint32_t)i + 1; j < mN; ++j) {
                    tsum_add(s, sC, -(mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)j) *
                                      mWs.GetValue(bBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c)));
                }
                const float rii = mWs.GetValue(aBase + (uint64_t)i * (uint64_t)mN + (uint64_t)i);
                mWs.SetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c, (s + sC) / rii);
            }
            for (uint32_t i = 0; i < mN; ++i) {
                const float xi = mSolGm.GetValue(solBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c);
                const float di = mWs.GetValue(bBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c);
                mSolGm.SetValue(solBase + (uint64_t)i * (uint64_t)mK + (uint64_t)c, xi + di);
            }
        }
        }

        // 5) residuals（基于最终 X 直接算 r = B - A0 X 的尾部平方和；仅 m > n）
        if (mA > mN) {
            for (uint32_t c = 0; c < mK; ++c) {
                float ss = 0.0f, ssC = 0.0f;
                for (uint32_t i = mN; i < mA; ++i) {
                    float r = 0.0f, rC = 0.0f;
                    tsum_add(r, rC,
                             (float)mBinGm.GetValue((uint64_t)b * bElems + (uint64_t)i * (uint64_t)mK + (uint64_t)c));
                    for (uint32_t j = 0; j < mN; ++j) {
                        tsum_add(r, rC, -(mWs.GetValue(aBase0 + (uint64_t)i * (uint64_t)mN + (uint64_t)j) *
                                          mSolGm.GetValue(solBase + (uint64_t)j * (uint64_t)mK + (uint64_t)c)));
                    }
                    const float rr = r + rC;
                    tsum_add(ss, ssC, rr * rr);
                }
                mResGm.SetValue((uint64_t)b * (uint64_t)mK + (uint64_t)c, ss + ssC);
            }
        }
    }

    uint32_t mA = 0, mN = 0, mK = 0, mBatch = 1;
    uint64_t mOffA0 = 0, mOffAw = 0, mOffBw = 0, mOffVt = 0, mOffBt = 0, mOffEnd = 0;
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
            tiling_data.m, tiling_data.n, tiling_data.k, tiling_data.batch);
    op.Process();
}
