#include "kernel_operator.h"
#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"
using namespace AscendC;
template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                      GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() == 0) reinterpret_cast<volatile __gm__ uint32_t*>(workspace + EIGH_WS_PAD_BYTES)[0] = 0x2801u;
}
