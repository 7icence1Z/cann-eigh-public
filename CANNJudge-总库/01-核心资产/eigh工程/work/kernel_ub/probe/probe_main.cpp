// probe_main.cpp —— 探针 host 入口（CPU 域孪生 tikicpulib）
//
// 编译（无 cmake）：bash work/kernel_ub/probe/build.sh
// 运行：            cd /tmp/w1_probe_build && ./app_cpu [testId ...]
//
// 设计：**每个 testId 单独跑一次 ICPU_RUN_KF**。
//   原因：ASCENDC_CPU_DEBUG=1 下 assert 会 abort 子进程；一次跑一个 test，
//   某个 API 崩掉不会连累其它 API 的结论。
//   因为 tikicpulib 有已知的 GM 回读抖动（eigh 项目实测 ~1/4 全零），
//   这里对每个 test 最多重试 4 次，并打印真实尝试次数。
//
// 输出格式（每行一条，便于 grep）：
//   [probe] test=<id> attempt=<n> n=<写入元素数> vals=<v0 v1 ...>
//   若子进程死了，槽位保持 0 -> n=0，打印 KERNEL-DIED-OR-NO-OUTPUT。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tikicpulib.h"
#include "kern_fwk.h"

extern "C" __global__ __aicore__ void probe(GM_ADDR out, GM_ADDR ctrl, GM_ADDR tiling);

namespace {
constexpr int64_t SLOT = 512;      // must match probe_kernel.cpp
constexpr float DONE_SENTINEL = 777.0f;  // must match probe_kernel.cpp
constexpr int64_t MAXTEST = 256;   // slot count in the GM output buffer (test ids go up to 82)
constexpr int MAXVALS = 32;        // how many values to print per test

void RunOne(GM_ADDR out, GM_ADDR ctrl, int testId) {
    __gm__ float* slot = ((__gm__ float*)out) + (int64_t)testId * SLOT;
    std::vector<float> got(SLOT, 0.0f);
    int attempt = 0;
    for (; attempt < 4; ++attempt) {
        std::memset((void*)slot, 0, SLOT * sizeof(float));
        ((int32_t*)ctrl)[0] = (int32_t)testId;
        ICPU_RUN_KF(probe, 1, out, ctrl, (GM_ADDR)nullptr);
        std::memcpy(got.data(), (void*)slot, SLOT * sizeof(float));
        // 「整槽写完」判定：末格 sentinel + 首格 count 标记（count 恒 >= 1）
        if (got[SLOT - 1] == DONE_SENTINEL && got[0] != 0.0f) break;
    }
    std::printf("[probe] test=%d attempt=%d ", testId, attempt + 1);
    if (got[SLOT - 1] != DONE_SENTINEL || got[0] == 0.0f) {
        std::printf("n=0 -> KERNEL-DIED-OR-NO-OUTPUT\n");
        std::fflush(stdout);
        return;
    }
    const int n = (int)got[0];
    std::printf("n=%d vals=", n);
    const int show = n < MAXVALS ? n : MAXVALS;
    for (int i = 0; i < show; ++i) std::printf("%g ", got[1 + i]);
    if (show < n) std::printf("... (showing %d/%d)", show, n);
    // 顺带做「逆序/斜坡」类 test 的整体校验摘要
    std::printf("\n");
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> tests;
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) tests.push_back(std::atoi(argv[i]));
    } else {
        // 默认顺序：elementwise -> reduce -> gather(元素/字节判别) -> 跨步 gather
        //           -> count 上限 -> src 尺寸检查探针
        const int def[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                           20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
                           30, 31, 32, 33,
                           40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
                           60, 61, 62, 63, 64, 65, 66,
                           70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82};
        for (int t : def) tests.push_back(t);
    }

    GM_ADDR outGM = (GM_ADDR)AscendC::GmAlloc((size_t)MAXTEST * SLOT * sizeof(float));
    GM_ADDR ctrlGM = (GM_ADDR)AscendC::GmAlloc(64);
    std::memset((void*)outGM, 0, (size_t)MAXTEST * SLOT * sizeof(float));
    std::memset((void*)ctrlGM, 0, 64);

    for (int t : tests) RunOne(outGM, ctrlGM, t);

    AscendC::GmFree((void*)outGM);
    AscendC::GmFree((void*)ctrlGM);
    std::printf("[probe] done\n");
    return 0;
}
