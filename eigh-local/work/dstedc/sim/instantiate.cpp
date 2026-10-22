// instantiate.cpp —— CPU 仿真专用：显式实例化 submit kernel 模板（非提交件）
//
// 真机构建由 ASC code-gen 生成实例化；CPU 仿真无 code-gen，故在此显式实例化。
// [2026-10-17] 支持在 CPU 仿真里切换到「分阶段计时变体」（只影响仿真，不影响提交件）
//   EXTRA_DEF='-DEIGH_KERNEL_PATH="../../../work/.../variants/stage-tridiag/op_kernel/linalg_eigh.cpp"'
#ifdef EIGH_KERNEL_PATH
#include EIGH_KERNEL_PATH
#else
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"
#endif

template __global__ __aicore__ void linalg_eigh<float>(
    GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, GM_ADDR workspace, GM_ADDR tiling);
