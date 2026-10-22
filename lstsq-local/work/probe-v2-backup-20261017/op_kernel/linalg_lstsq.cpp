// Kernel侧核函数实现（PROBE v1：time 标定，shape 由 host 传入）
#include "kernel_operator.h"

#include "linalg_lstsq_tiling.h"
#include "tiling_key_linalg_lstsq.h"

template <class DT_A>
class KernelLinalgLstsq {
public:
    __aicore__ inline KernelLinalgLstsq() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                uint32_t length, uint32_t m, uint32_t n, uint32_t k, uint32_t batch) {
        mA = m; mN = n; mK = k; mBatch = batch;
        mSolGm.SetGlobalBuffer((__gm__ float *)solution, 1);
    }
    __aicore__ inline void Process() {
        // 只让 0 号核做一份 O(m*n*batch) 的标量工作，用于 time 标定
        if (AscendC::GetBlockIdx() != 0) { return; }
        float acc = 1.0f;
        const uint64_t work = (uint64_t)mA * (uint64_t)mN * (uint64_t)mBatch;
        for (uint64_t i = 0; i < work; ++i) {
            acc = acc * 1.0000001f + 1.0f;
        }
        mSolGm.SetValue(0, acc);
    }
private:
    uint32_t mA = 0, mN = 0, mK = 0, mBatch = 1;
    AscendC::GlobalTensor<float> mSolGm;
};

template <typename DT_A>
 __global__ __aicore__ void linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgLstsqTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgLstsqTilingData, tiling_data, tiling);
    KernelLinalgLstsq<DT_A> op;
    op.Init(A, B, solution, residuals, tiling_data.length,
            tiling_data.m, tiling_data.n, tiling_data.k, tiling_data.batch);
    op.Process();
}
