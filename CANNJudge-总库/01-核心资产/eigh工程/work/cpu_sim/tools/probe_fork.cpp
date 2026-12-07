// probe_fork.cpp —— 探针：量化 tikicpulib 的 fork/COW 进程模型与 GM 回读丢失率
// 目的：为 harness 的重试策略提供**实测依据**（不是猜的）。
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include "tikicpulib.h"
#include "kern_fwk.h"

extern "C" __global__ __aicore__ void probe_kernel(GM_ADDR out, GM_ADDR tiling) {
    (void)tiling;
    const int64_t bi = AscendC::GetBlockIdx();
    // 每个进程写自己的身份（4 个 float：magic, coreType, blockIdx, pid）
    __gm__ float* o = (__gm__ float*)out;
    const int64_t slot = bi * 4;
    o[slot + 0] = 12345.0f;                 // magic
    o[slot + 1] = (float)::g_coreType;
    o[slot + 2] = (float)bi;
    o[slot + 3] = (float)getpid();
    printf("[probe-kernel] pid=%d coreType=%d blockIdx=%ld blockNum=%ld\n",
           (int)getpid(), (int)::g_coreType, (long)bi, (long)AscendC::GetBlockNum());
}

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? atoi(argv[1]) : 8;
    const int numBlocks = (argc > 2) ? atoi(argv[2]) : 1;
    const size_t slots = 64 * 4;
    GM_ADDR outGM = (GM_ADDR)AscendC::GmAlloc(slots * sizeof(float));
    GM_ADDR tGM = (GM_ADDR)AscendC::GmAlloc(64);
    int lost = 0;
    for (int r = 0; r < runs; ++r) {
        std::memset(outGM, 0, slots * sizeof(float));
        std::memset(tGM, 0, 64);
        ICPU_RUN_KF(probe_kernel, numBlocks, outGM, tGM);
        const float* o = (const float*)outGM;
        int magicHits = 0;
        for (size_t i = 0; i < slots; i += 4) if (o[i] == 12345.0f) ++magicHits;
        if (magicHits == 0) ++lost;
        printf("[probe-host] run=%d numBlocks=%d  readback_slots=%d  %s\n",
               r + 1, numBlocks, magicHits, magicHits ? "OK" : "LOST(all-zero)");
        fflush(stdout);
    }
    printf("[probe-host] SUMMARY: runs=%d lost=%d (%.0f%%)\n", runs, lost, 100.0 * lost / runs);
    AscendC::GmFree((void*)outGM); AscendC::GmFree((void*)tGM);
    return 0;
}
