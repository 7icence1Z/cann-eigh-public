// 黑盒实验：测 tikicpulib 的 DataCopyPad(UB->GM) 在 blockLen 非 32B 倍数时的实际写入范围
// 用法：canary_app <blockLen_bytes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include "tikicpulib.h"
#include "kernel_operator.h"

constexpr uint32_t GM_LEN = 256;   // floats
constexpr float CANARY = 12345.0f;
constexpr uint32_t UB_LEN = 64;    // floats

__global__ __aicore__ void canary_kernel(GM_ADDR dst, GM_ADDR out, uint32_t blockLen)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> t;
    pipe.InitBuffer(t, UB_LEN * sizeof(float) + 32);
    auto ub = t.Get<float>();
    for (uint32_t i = 0; i < UB_LEN; ++i) ub.SetValue(i, 0.0f);   // 与修法一致：UB 端补零
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float*)dst, GM_LEN);
    AscendC::DataCopyExtParams cp(1, blockLen, 0, 0, 0);
    AscendC::DataCopyPad(g, ub, cp);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    AscendC::GlobalTensor<float> o;
    o.SetGlobalBuffer((__gm__ float*)out, 16);
    for (uint32_t i = 0; i < 16; ++i) o.SetValue(i, g.GetValue(i));
}

int main(int argc, char** argv)
{
    uint32_t blockLen = (argc > 1) ? (uint32_t)atoi(argv[1]) : 4;
    std::vector<float> h(GM_LEN, CANARY);
    GM_ADDR dst = (GM_ADDR)AscendC::GmAlloc(GM_LEN * sizeof(float));
    GM_ADDR out = (GM_ADDR)AscendC::GmAlloc(64);
    std::memcpy(dst, h.data(), GM_LEN * sizeof(float));
    std::memset(out, 0, 64);
    AscendC::SetKernelMode(::KernelMode::AIV_MODE);
    ICPU_RUN_KF(canary_kernel, 1, dst, out, blockLen);
    float* d = (float*)dst;
    printf("[blockLen=%u bytes] GM[0..15]: ", blockLen);
    for (uint32_t i = 0; i < 16; ++i) printf("%.0f ", d[i]);
    printf("\n");
    int last = -1, lastB = 0;
    for (uint32_t i = 0; i < GM_LEN; ++i) {
        if (d[i] != CANARY) { last = (int)i; lastB = (int)((i + 1) * 4); }
    }
    printf("[result] last_non_canary_float_idx=%d => wrote_bytes=%d overhead_vs_blockLen=%d\n",
           last, lastB, lastB - (int)blockLen);
    AscendC::GmFree(dst); AscendC::GmFree(out);
    return 0;
}
