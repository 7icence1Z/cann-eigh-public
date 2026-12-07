// Kernel侧核函数实现
#include "kernel_operator.h"

#include "swi_glu_tiling.h"
#include "tiling_key_swi_glu.h"

template <class DT_INPUT_X>
class KernelSwiGlu {
public:
    __aicore__ inline KernelSwiGlu() {}
    __aicore__ inline void Init(GM_ADDR input_x, GM_ADDR weight_1, GM_ADDR bias_1, GM_ADDR weight_2, GM_ADDR bias_2, GM_ADDR output, uint32_t length) {

    }
    __aicore__ inline void Process() {

    }
private:

};

template <typename DT_INPUT_X>
 __global__ __aicore__ void swi_glu(GM_ADDR input_x, GM_ADDR weight_1, GM_ADDR bias_1, GM_ADDR weight_2, GM_ADDR bias_2, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(SwiGluTilingData);
    GET_TILING_DATA_WITH_STRUCT(SwiGluTilingData, tiling_data, tiling);
    KernelSwiGlu<DT_INPUT_X> op;
    op.Init(input_x, weight_1, bias_1, weight_2, bias_2, output, tiling_data.length);
    op.Process();
}
