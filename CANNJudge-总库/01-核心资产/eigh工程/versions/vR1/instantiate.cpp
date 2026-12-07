// vR1 twin 专用：显式实例化（非提交件；复刻 10-10 文档的实例化姿势）
#include "linalg_eigh.cpp"
template __global__ __aicore__ void linalg_eigh<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);
