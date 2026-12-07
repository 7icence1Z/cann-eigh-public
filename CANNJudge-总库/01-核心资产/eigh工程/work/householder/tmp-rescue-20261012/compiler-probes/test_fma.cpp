#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline float T1(float a, float b, float c) { return fmaf(a, b, c); }
__aicore__ inline float T2(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__aicore__ inline float T3(float a, float b, float c) { return __builtin_cce_fmaf(a, b, c); }
__aicore__ inline float T4(float a, float b, float c) { return a * b + c; }
