// probe_ubcap.cpp —— 探测 CPU sim 的 UB 容量上限
#include <cstdio>
#include "kernel_operator.h"
#include "tikicpulib.h"
#include "kern_fwk.h"
using namespace AscendC;

__global__ __aicore__ void probe_kernel(GM_ADDR g) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> a, b, c, d, e, f, h, k;
    pipe.InitBuffer(a, 1024);
    pipe.InitBuffer(b, 1024);
    pipe.InitBuffer(c, 1024);
    pipe.InitBuffer(d, 32);
    pipe.InitBuffer(e, 6336);
    pipe.InitBuffer(f, 25216);
    pipe.InitBuffer(h, 8192);
    LocalTensor<float> fa = a.Get<float>(); fa.SetValue(0, 1.0f);
    LocalTensor<float> fh = h.Get<float>(); fh.SetValue(0, 7.0f);
    printf("PROBE_UBCAP base7 ok fa0=%g fh0=%g\n", fa.GetValue(0), fh.GetValue(0));
    pipe.InitBuffer(k, 188416);
    LocalTensor<float> fk = k.Get<float>(); fk.SetValue(0, 9.0f);
    printf("PROBE_UBCAP +188416 ok fk0=%g\n", fk.GetValue(0));
}
int main(){ ICPU_RUN_KF(probe_kernel, 1u, (GM_ADDR)AscendC::GmAlloc(64)); return 0; }
