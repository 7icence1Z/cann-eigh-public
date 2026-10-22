// (b) 前提验证：asm volatile 屏障 + __builtin_fmaf 在 AscendC kernel 编译环境是否可用
#include <cstdint>
#include <cmath>

__attribute__((noinline)) float force_no_opt(float x) {
    asm volatile("" : "+r"(x));
    return x;
}

// TwoSum with compiler barrier on every intermediate
__attribute__((noinline)) float twosum_err(float a, float b, float* s_out) {
    float s = a + b;
    s = force_no_opt(s);
    float v = s - a;
    v = force_no_opt(v);
    float e = (a - (s - v)) + (b - v);
    e = force_no_opt(e);
    *s_out = s;
    return e;
}

// TwoProd via hardware FMA: err = fma(a,b,-p) is EXACT low part
__attribute__((noinline)) float twoprod_err(float a, float b, float* p_out) {
    float p = a * b;
    p = force_no_opt(p);
    float e = __builtin_fmaf(a, b, -p);
    e = force_no_opt(e);
    *p_out = p;
    return e;
}
