// instantiate.cpp —— CPU 仿真专用：显式实例化 kernel 模板
//
// 真机构建时，`ASCENDC_TPL_SEL` + tiling_key 机制由 ASC code-gen 生成模板实例化；
// 本机 CPU 仿真无 code-gen，故在此显式实例化。**此文件不属于提交件**（提交面仅 4 文件）。
//
// 通过 #include kernel 源码获得定义，避免修改 proto/op_kernel/linalg_eigh.cpp。
#include "../op_kernel/linalg_eigh.cpp"

template __global__ __aicore__ void linalg_eigh<float>(
    GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, GM_ADDR workspace, GM_ADDR tiling);
