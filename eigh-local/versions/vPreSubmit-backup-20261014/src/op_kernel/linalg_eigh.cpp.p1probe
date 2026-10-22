//
// linalg_eigh kernel (probe build)
//

#include "kernel_operator.h"
#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"

#ifndef GET_TILING_DATA
#define GET_TILING_DATA(tilingData, tiling)                       \
    LinalgEighTilingData tilingData;                              \
    do {                                                          \
        const LinalgEighTilingData* __tp =                        \
            reinterpret_cast<const LinalgEighTilingData*>(tiling);\
        tilingData = *__tp;                                       \
    } while (0)
#endif

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(STRUCT, name, tiling)         \
    STRUCT name;                                                  \
    do {                                                          \
        const STRUCT* __tp =                                      \
            reinterpret_cast<const STRUCT*>(tiling);              \
        name = *__tp;                                             \
    } while (0)
#endif

#ifndef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(STRUCT) do {} while (0)
#endif

using namespace AscendC;

namespace {
constexpr uint32_t EIGH_MAX_AIV = 64;
}

template <typename DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}

    __aicore__ inline void Init(GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                uint32_t lenW, uint32_t lenV, uint32_t nIn,
                                uint32_t batchIn) {
        gW.SetGlobalBuffer((__gm__ float *)eigenvalues);
        gV.SetGlobalBuffer((__gm__ float *)eigenvectors);
        n = nIn;
        batch = batchIn;
        this->lenW = lenW;
        this->lenV = lenV;
    }

    __aicore__ inline void Process() {
        uint32_t blk = GetBlockIdx();
        uint32_t total = GetBlockNum();
        if (total == 0) total = 1;

        uint32_t perW = (lenW + total - 1) / total;
        uint32_t begW = blk * perW;
        if (begW > lenW) begW = lenW;
        uint32_t endW = begW + perW;
        if (endW > lenW) endW = lenW;
        for (uint32_t i = begW; i < endW; ++i) {
            gW.SetValue(i, 0.0f);
        }

        uint32_t perV = (lenV + total - 1) / total;
        uint32_t begV = blk * perV;
        if (begV > lenV) begV = lenV;
        uint32_t endV = begV + perV;
        if (endV > lenV) endV = lenV;
        for (uint32_t i = begV; i < endV; ++i) {
            gV.SetValue(i, 0.0f);
        }
    }

private:
    GlobalTensor<float> gW;
    GlobalTensor<float> gV;
    uint32_t lenW;
    uint32_t lenV;
    uint32_t n;
    uint32_t batch;
};

template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues,
                                       GM_ADDR eigenvectors, GM_ADDR workspace,
                                       GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    const uint32_t n = (tiling_data.n > 0) ? tiling_data.n : 1;
    const uint32_t batch = (tiling_data.batch > 0) ? tiling_data.batch : 1;
    KernelLinalgEigh<DT_A> op;
    op.Init(eigenvalues, eigenvectors, n * batch, n * n * batch, n, batch);
    op.Process();
}
