#include <cstdio>
#include <cstring>
#include <cstdint>
#include <map>
#include <vector>
#include <algorithm>
#include "tikicpulib.h"
#include "kern_fwk.h"

__global__ __aicore__ void collide(GM_ADDR rec, uint32_t numBlocks, uint32_t n);

int main(int argc, char** argv) {
    uint32_t hostSlices = (argc > 1) ? (uint32_t)atoi(argv[1]) : 48u; // host 申请片数 = GetCoreNumAiv()
    uint32_t blockDim   = (argc > 2) ? (uint32_t)atoi(argv[2]) : hostSlices; // SetBlockDim
    uint32_t n          = (argc > 3) ? (uint32_t)atoi(argv[3]) : 128u;
    int64_t buf[128*8];
    memset(buf, -1, sizeof(buf));
    GM_ADDR o = (GM_ADDR)AscendC::GmAlloc(sizeof(buf));
    std::memcpy(o, buf, sizeof(buf));
    ICPU_RUN_KF(collide, blockDim, o, blockDim, n);
    int64_t r[128*8];
    std::memcpy(r, o, sizeof(buf));

    printf("hostSlices(=%u) blockDim(=%u) n=%u  wsSlots=%lld\n",
           hostSlices, blockDim, n, (long long)(6LL*n*n+12LL*n+128));
    printf("%-5s %-6s %-6s %-8s %-8s %-14s %-10s\n",
           "slot","core","pass","blkIdx","blkNum","sliceOffFloats","OOB?");
    std::map<long long, std::vector<long long>> byOffset;
    for (int i = 0; i < 128; ++i) {
        if (r[i*8+0] < 0) continue;
        long long core=r[i*8+0], pass=r[i*8+1], bi=r[i*8+2], bn=r[i*8+3],
                  off=r[i*8+4], ws=r[i*8+5];
        bool oob = pass && (bi >= (long long)hostSlices);
        printf("%-5d %-6lld %-6lld %-8lld %-8lld %-14lld %-10s\n",
               i, core, pass, bi, bn, off, oob ? "YES <== 越界" : "no");
        if (pass) byOffset[off].push_back(i);
    }
    printf("\n--- 切片冲突检测 ---\n");
    bool any=false;
    for (auto& kv : byOffset)
        if (kv.second.size() > 1) { any=true; printf("偏移 %lld 被 %zu 个执行体共用!\n", kv.first, kv.second.size()); }
    if (!any) printf("无两执行体共用同一切片。\n");
    int over=0; for (auto& kv: byOffset) if (kv.first >= 0 && (kv.first/ (2*(6LL*n*n+12LL*n+128))) >= (long long)hostSlices) over++;
    printf("进入 body 的切片数 = %zu, 其中越界片数 = %d (host 只申请了 %u 片)\n",
           byOffset.size(), over, hostSlices);
    return 0;
}
