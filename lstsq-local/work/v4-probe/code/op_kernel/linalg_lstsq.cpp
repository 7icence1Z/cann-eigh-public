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
    // 【探针 v4】只验证 GlobalTensor 标量 GetValue/SetValue 在真机上是否可用
    // （含非 32B 对齐 offset）；不做任何算法。判据：若 status != Runtime Error 即通过。
    __aicore__ inline void SolveOne(uint32_t b) {
        const uint64_t base = (uint64_t)b * (uint64_t)mN * (uint64_t)mK;
        mSolGm.SetValue(base, 1.0f);
        if (mK > 1u) {
            mSolGm.SetValue(base + 1u, 2.0f);            // 非对齐 offset
        }
        if (mN > 1u && mK > 1u) {
            mSolGm.SetValue(base + (uint64_t)mN * (uint64_t)mK - 1u, 3.0f);
        }
        // workspace 也是一样：offset 0 与 offset 1
        mWs.SetValue(mOffAw, 4.0f);
        mWs.SetValue(mOffAw + 1u, 5.0f);
        const float v = mWs.GetValue(mOffAw + 1u);
        mSolGm.SetValue(base, v);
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
