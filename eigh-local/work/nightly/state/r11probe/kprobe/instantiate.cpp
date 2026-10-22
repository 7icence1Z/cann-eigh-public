// instantiate.cpp —— CPU 仿真专用：显式实例化 submit kernel 模板（非提交件）
//
// 真机构建由 ASC code-gen 生成实例化；CPU 仿真无 code-gen，故在此显式实例化。
#include "/home/wzh/go/cannjudge/eigh/work/nightly/state/r11probe/kprobe/linalg_eigh.cpp"

template __global__ __aicore__ void linalg_eigh<float>(
    GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, GM_ADDR workspace, GM_ADDR tiling);
