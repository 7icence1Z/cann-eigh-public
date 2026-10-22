// (b) 前提验证（AscendC 真环境）：asm 屏障 + __builtin_fmaf 在 kernel 编译域是否可用
#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline float p_force(float x) { asm volatile("" : "+r"(x)); return x; }

__aicore__ inline void p_twosum(float a, float b, float* s_out, float* e_out) {
    float s = a + b; s = p_force(s);
    float bv = s - a; bv = p_force(bv);
    float av = s - bv; av = p_force(av);
    float e = (a - av) + (b - bv); e = p_force(e);
    *s_out = s; *e_out = e;
}

__aicore__ inline void p_twoprod_fma(float a, float b, float* p_out, float* e_out) {
    float p = a * b; p = p_force(p);
    float e = __builtin_fmaf(a, b, -p); e = p_force(e);
    *p_out = p; *e_out = e;
}

extern "C" __global__ __aicore__ void probe_cann_kernel(GM_ADDR out, GM_ADDR tiling) {
    float s, e, p, pe;
    p_twosum(1.0f, 5.9604645e-8f, &s, &e);       // 1 + 2^-24
    p_twoprod_fma(1.0f + 1.1920929e-7f, 1.0f - 5.9604645e-8f, &p, &pe);
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float*)out, 4);
    g.SetValue(0, s); g.SetValue(1, e); g.SetValue(2, p); g.SetValue(3, pe);
}
