// probe_where.cpp —— 决定性实验：UB 使用后 GM 写入"消失"，到底写到哪去了？
// 设计：kernel 先写 GM 哨兵 A(111)，再做 UB 工作，最后写 GM 值 B(222)。
//   父进程分别读 slot0 与 slot63，即可判定"UB 之前/之后"哪一段写丢了，
//   同时打印 GM 指针与 UB tensor 地址，看二者关系。
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "kernel_operator.h"
#include "tikicpulib.h"
#include "kern_fwk.h"

extern "C" __global__ __aicore__ void k_where(GM_ADDR out, GM_ADDR tiling) {
    (void)tiling;
    const int64_t bi = AscendC::GetBlockIdx();
    __gm__ float* o = (__gm__ float*)out;
    const int base = (int)(bi * 64);
    o[base + 0] = 111.0f;                                   // (1) UB 之前的 GM 写
    printf("[where] pid=%d coreType=%d bi=%ld  out=%llx ubBase=%llx\n",
           (int)getpid(), (int)::g_coreType, (long)bi,
           (unsigned long long)(uintptr_t)out, (unsigned long long)(uintptr_t)::g_ubBase);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 256 * sizeof(float));
    AscendC::LocalTensor<float> t = buf.Get<float>();
    for (int i = 0; i < 256; ++i) t.SetValue(i, 0.0f);
    for (int r = 0; r < 200; ++r)
        for (int i = 0; i < 256; ++i) t.SetValue(i, t.GetValue(i) + 1.0f);
    printf("[where] pid=%d ubTensorAddr=%llx\n", (int)getpid(),
           (unsigned long long)(uintptr_t)t.GetPhyAddr());
    o[base + 1] = 222.0f;                                   // (2) UB 之后的 GM 写
    o[base + 2] = t.GetValue(0);                            // (3) UB 计算结果回写 GM
}

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? atoi(argv[1]) : 10;
    const size_t slots = 64 * 64;
    GM_ADDR outGM = (GM_ADDR)AscendC::GmAlloc(slots * sizeof(float));
    GM_ADDR tGM = (GM_ADDR)AscendC::GmAlloc(64);
    std::printf("[where-host] outGM=%p\n", (void*)outGM);
    int lostPre = 0, lostPost = 0, lostUb = 0;
    for (int r = 0; r < runs; ++r) {
        std::memset(outGM, 0, slots * sizeof(float));
        std::memset(tGM, 0, 64);
        ICPU_RUN_KF(k_where, 1, outGM, tGM);
        const float* o = (const float*)outGM;
        const bool pre = (o[0] == 111.0f), post = (o[1] == 222.0f), ubv = (o[2] == 200.0f);
        if (!pre) ++lostPre; if (!post) ++lostPost; if (!ubv) ++lostUb;
        std::printf("[where-host] run=%d  pre111=%d post222=%d ubval=%d  -> %s\n",
                    r + 1, (int)pre, (int)post, (int)ubv,
                    (pre && post && ubv) ? "OK" : "LOST");
        fflush(stdout);
    }
    std::printf("[where-host] SUMMARY lost: pre=%d post=%d ubval=%d / %d runs\n", lostPre, lostPost, lostUb, runs);
    AscendC::GmFree((void*)outGM); AscendC::GmFree((void*)tGM);
    return 0;
}
