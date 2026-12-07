// Kernel侧核函数实现
#include "kernel_operator.h"

#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"

template <class DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, uint32_t length) {

    }
    __aicore__ inline void Process() {

    }
private:

};

template <typename DT_A>
 __global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, tiling_data.length);
    op.Process();
}
