// probe_overlap.cpp —— 验证"UB 与 GM 共用同一块 shm arena，且跨 fork 进程地址完全相同"
// 若成立：多个并发核的 UB 初始化/写入可以**落到父进程的 GM 结果缓冲上**，
//        从而在"所有核都 exit success"的前提下把结果清零 —— 正是实测症状。
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "kernel_operator.h"
#include "tikicpulib.h"
#include "kern_fwk.h"

static const int UB_FLOATS = 46080;   // 180KB，贴近真机 UB 上限

extern "C" __global__ __aicore__ void k_overlap(GM_ADDR out, GM_ADDR tiling) {
    (void)tiling;
    __gm__ float* o = (__gm__ float*)out;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, UB_FLOATS * sizeof(float));
    AscendC::LocalTensor<float> t = buf.Get<float>();
    const uintptr_t ub = (uintptr_t)t.GetPhyAddr();
    printf("[ov] pid=%d coreType=%d bi=%ld gm=%llx ub=%llx ub_end=%llx delta=%lld\n",
           (int)getpid(), (int)::g_coreType, (long)AscendC::GetBlockIdx(),
           (unsigned long long)(uintptr_t)out, (unsigned long long)ub,
           (unsigned long long)(ub + (uintptr_t)UB_FLOATS * 4),
           (long long)((long long)ub - (long long)(uintptr_t)out));
    // UB 灌零（真 kernel 的常规第一步）
    for (int i = 0; i < UB_FLOATS; ++i) t.SetValue(i, 0.0f);
    // 再往 GM 写"结果"
    o[0] = 333.0f; o[1] = 444.0f;
}

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? atoi(argv[1]) : 10;
    GM_ADDR outGM = (GM_ADDR)AscendC::GmAlloc(64 * sizeof(float));   // 小缓冲：更易被 UB 覆盖
    GM_ADDR tGM = (GM_ADDR)AscendC::GmAlloc(64);
    std::printf("[ov-host] outGM=%p..%p (256B)\n", (void*)outGM, (void*)((char*)outGM + 256));
    int bad = 0;
    for (int r = 0; r < runs; ++r) {
        std::memset(outGM, 0, 64 * sizeof(float));
        std::memset(tGM, 0, 64);
        AscendC::SetKernelMode(::KernelMode::AIV_MODE); ICPU_RUN_KF(k_overlap, 1, outGM, tGM);
        const float* o = (const float*)outGM;
        const bool ok = (o[0] == 333.0f && o[1] == 444.0f);
        if (!ok) ++bad;
        std::printf("[ov-host] run=%d o0=%.1f o1=%.1f %s\n", r + 1, o[0], o[1], ok ? "OK" : "*** CLOBBERED ***");
    }
    std::printf("[ov-host] SUMMARY bad=%d/%d\n", bad, runs);
    AscendC::GmFree((void*)outGM); AscendC::GmFree((void*)tGM);
    return 0;
}
