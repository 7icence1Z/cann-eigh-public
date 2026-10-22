// probe_fork2.cpp —— 探针 2：定位 GM 回读丢失的**真因**，并验证 SetKernelMode 是否可消除
//
// 假设 H1（UB 竞争）：ICPU_RUN_KF 下 numBlocks=1 会 fork 出 AIC_0 与 AIV_0 两个进程，
//   二者**并发**执行同一 kernel。若 kernel 使用 UB（TBuf/VECCALC），而 UB 在 CPU 仿真是
//   固定基址的共享映射，则两个进程会在**同一块 UB** 上互相踩踏 → 结果随机损坏/全零。
// 假设 H2（kernel 模式）：SetKernelMode(AIV_MODE) 应只 fork AIV 进程 → 竞争消失。
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "kernel_operator.h"
#include "tikicpulib.h"
#include "kern_fwk.h"

// ---- kernel A：纯 GM，无 UB（对照） ----
extern "C" __global__ __aicore__ void k_gm_only(GM_ADDR out, GM_ADDR tiling) {
    (void)tiling;
    __gm__ float* o = (__gm__ float*)out;
    const int64_t bi = AscendC::GetBlockIdx();
    for (int i = 0; i < 64; ++i) o[bi * 64 + i] = 1.0f + (float)i;
}

// ---- kernel B：用 UB（TBuf VECCALC）后再写 GM（复现丢失场景） ----
extern "C" __global__ __aicore__ void k_with_ub(GM_ADDR out, GM_ADDR tiling) {
    (void)tiling;
    const int64_t bi = AscendC::GetBlockIdx();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 256 * sizeof(float));
    AscendC::LocalTensor<float> t = buf.Get<float>();
    // 累加式写 UB：两进程并发会互相污染
    for (int i = 0; i < 256; ++i) t.SetValue(i, 0.0f);
    for (int r = 0; r < 200; ++r)
        for (int i = 0; i < 256; ++i) t.SetValue(i, t.GetValue(i) + 1.0f);
    __gm__ float* o = (__gm__ float*)out;
    for (int i = 0; i < 64; ++i) o[bi * 64 + i] = t.GetValue(i);
}

// ---- kernel E：同 B，但显式排除 AIC 核（in-kernel 守卫，可移植到真机写法） ----
extern "C" __global__ __aicore__ void k_with_ub_guard(GM_ADDR out, GM_ADDR tiling) {
    (void)tiling;
    if (::g_coreType != 2) return;   // 2 = AIV（探针实测值）；1 = AIC
    const int64_t bi = AscendC::GetBlockIdx();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 256 * sizeof(float));
    AscendC::LocalTensor<float> t = buf.Get<float>();
    for (int i = 0; i < 256; ++i) t.SetValue(i, 0.0f);
    for (int r = 0; r < 200; ++r)
        for (int i = 0; i < 256; ++i) t.SetValue(i, t.GetValue(i) + 1.0f);
    __gm__ float* o = (__gm__ float*)out;
    for (int i = 0; i < 64; ++i) o[bi * 64 + i] = t.GetValue(i);
}

typedef void (*KFn)(GM_ADDR, GM_ADDR);

static int run_case(const char* tag, KFn fn, ::KernelMode mode, bool setMode, int runs) {
    const int onlyCase = getenv("PROBE_ONLY") ? atoi(getenv("PROBE_ONLY")) : -1;
    (void)onlyCase;
    const size_t slots = 64 * 64;
    GM_ADDR outGM = (GM_ADDR)AscendC::GmAlloc(slots * sizeof(float));
    GM_ADDR tGM = (GM_ADDR)AscendC::GmAlloc(64);
    int lost = 0;
    if (const char* only = getenv("PROBE_ONLY")) {
        // 选择模式：只在 tag 首字母匹配时执行
        if (tag[0] != only[0]) { AscendC::GmFree((void*)outGM); AscendC::GmFree((void*)tGM); return -1; }
    }
    std::printf("--- case: %s (setKernelMode=%d, runs=%d) ---\n", tag, (int)setMode, runs);
    for (int r = 0; r < runs; ++r) {
        std::memset(outGM, 0, slots * sizeof(float));
        std::memset(tGM, 0, 64);
        if (setMode) AscendC::SetKernelMode(mode);
        ICPU_RUN_KF(fn, 1, outGM, tGM);
        const float* o = (const float*)outGM;
        int nonzero = 0; float first = 0.f;
        for (int i = 0; i < 64; ++i) if (o[i] != 0.0f) { ++nonzero; if (nonzero == 1) first = o[i]; }
        // 期望：kernel A 第 0..63 项 = 1+i（i<64）；kernel B = 200
        bool ok = false;
        if (strstr(tag, "gm_only")) ok = (nonzero == 64 && o[0] == 1.0f && o[63] == 64.0f);
        else                       ok = (nonzero == 64 && o[0] == 200.0f && o[63] == 200.0f);
        if (!ok) ++lost;
        if (r < 3 || !ok) std::printf("  run=%d nonzero=%d first=%.3f  %s\n", r + 1, nonzero, first, ok ? "OK" : "*** BAD ***");
        fflush(stdout);
    }
    std::printf("  => %s: bad=%d/%d\n", tag, lost, runs);
    AscendC::GmFree((void*)outGM); AscendC::GmFree((void*)tGM);
    return lost;
}

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? atoi(argv[1]) : 10;
    run_case("A_gm_only_default", (KFn)k_gm_only, ::KernelMode::MIX_MODE, false, runs);
    run_case("B_with_ub_default", (KFn)k_with_ub, ::KernelMode::MIX_MODE, false, runs);
    run_case("C_with_ub_AIVMODE", (KFn)k_with_ub, ::KernelMode::AIV_MODE, true, runs);
    run_case("D_gm_only_AIVMODE", (KFn)k_gm_only, ::KernelMode::AIV_MODE, true, runs);
    run_case("E_with_ub_coreguard", (KFn)k_with_ub_guard, ::KernelMode::MIX_MODE, false, runs);
    return 0;
}
