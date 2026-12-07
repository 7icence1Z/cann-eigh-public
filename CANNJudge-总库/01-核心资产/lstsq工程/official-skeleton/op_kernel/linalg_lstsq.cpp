// Kernel侧核函数实现
#include "kernel_operator.h"

#include "linalg_lstsq_tiling.h"
#include "tiling_key_linalg_lstsq.h"

template <class DT_A>
class KernelLinalgLstsq {
public:
    __aicore__ inline KernelLinalgLstsq() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals, uint32_t length) {

    }
    __aicore__ inline void Process() {

    }
private:

};

template <typename DT_A>
 __global__ __aicore__ void linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgLstsqTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgLstsqTilingData, tiling_data, tiling);
    KernelLinalgLstsq<DT_A> op;
    op.Init(A, B, solution, residuals, tiling_data.length);
    op.Process();
}
