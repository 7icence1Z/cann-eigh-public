#include <cstdio>
#include <cstring>
#include <cstdint>
#include "tikicpulib.h"
#include "kern_fwk.h"

__global__ __aicore__ void probe(GM_ADDR out, uint32_t numBlocks);

int main(int argc, char** argv) {
    uint32_t nb = (argc > 1) ? (uint32_t)atoi(argv[1]) : 1u;
    int64_t buf[32*8];
    memset(buf, -1, sizeof(buf));
    GM_ADDR o = (GM_ADDR)AscendC::GmAlloc(sizeof(buf));
    std::memcpy(o, buf, sizeof(buf));
    ICPU_RUN_KF(probe, nb, o, nb);
    int64_t res[32*8];
    std::memcpy(res, o, sizeof(buf));
    printf("numBlocks(arg)=%u\n", nb);
    printf("%-6s %-6s %-6s %-8s %-8s %-6s %-6s %-6s %-6s\n",
           "slot","core","rawsub","blkIdx","blkNum","sbn","sbi","taskRat","rawbi");
    for (int i = 0; i < 32; ++i) {
        if (res[i*8+0] < 0) continue;
        printf("%-6d %-6lld %-6lld %-8lld %-8lld %-6lld %-6lld %-6lld %-6lld\n",
               i, (long long)res[i*8+0], (long long)res[i*8+7], (long long)res[i*8+1],
               (long long)res[i*8+2], (long long)res[i*8+3], (long long)res[i*8+4],
               (long long)res[i*8+5], (long long)res[i*8+6]);
    }
    return 0;
}
