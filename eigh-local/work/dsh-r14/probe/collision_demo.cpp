// collision_demo.cpp —— 复现「同一片 GM 被两个执行体写」的最小数例
//
// 模拟 A2 kernel 的索引方式：
//   ws 切片 = workspace + GetBlockIdx()*wsSlots*2
//   host 只按 GetCoreNumAiv() 片数申请
// 用 sim 的 blockDim(=numBlocks) 驱动，观察：
//   1) 有几个执行体真正进入 body（经 A2 的两道守卫后）
//   2) 每个执行体算出的切片下标是否唯一 / 是否越界
#include "kernel_operator.h"
using namespace AscendC;
extern int64_t block_idx;

// 取值与 kernel 一致
static __aicore__ inline bool a2_guards_pass(int64_t n, int64_t blkIdx, int64_t blkNum) {
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    if (n > 50 && GetSubBlockNum() <= 1) return false;
    if (n > 50 && blkIdx >= blkNum) return false;
#endif
    return true;
}

__global__ __aicore__ void collide(GM_ADDR rec, uint32_t numBlocks, uint32_t n) {
    const int64_t blkIdx = GetBlockIdx();
    const int64_t blkNum = GetBlockNum();
    const int64_t wsSlots = (n > 50) ? (6LL*n*n + 12LL*n + 128) : 0;

    __gm__ int64_t* o = reinterpret_cast<__gm__ int64_t*>(rec);
    const int64_t core  = (int64_t)g_coreType;
    const int64_t rawsub= sub_block_idx;
    // 以 raw block_idx 为键，保证每个 block 独占槽位（core/sub 在 block 间会重复）
    const int64_t slot  = block_idx * 3 + (core == 1 ? 0 : (rawsub == 0 ? 1 : 2));
    if (slot < 0 || slot >= 128) return;

    // 记录：是否通过 A2 守卫、切片下标、切片字节偏移
    const bool pass = a2_guards_pass((int64_t)n, blkIdx, blkNum);
    o[slot*8+0] = core;
    o[slot*8+1] = pass ? 1 : 0;
    o[slot*8+2] = blkIdx;
    o[slot*8+3] = blkNum;
    o[slot*8+4] = pass ? (blkIdx * wsSlots * 2) : -1;   // 字节偏移（float 数）
    o[slot*8+5] = wsSlots;
    o[slot*8+6] = rawsub;
    o[slot*8+7] = block_idx;                            // host 申请的片数
}
