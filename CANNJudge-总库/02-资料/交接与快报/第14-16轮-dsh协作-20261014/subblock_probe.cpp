// subblock_probe.cpp —— 观测 CPU 仿真桩下 Process() body 被几个执行体各跑一次
// 目的：验证 A2 的假设「真机只调度 AIV 执行本 body」，以及 GetSubBlockNum/TaskRation 的
//      仿真取值是否与真机 dav_c220 语义一致。
#include "kernel_operator.h"
using namespace AscendC;

extern int32_t g_taskRation;
extern int64_t block_idx;
extern int32_t sub_block_idx;

__global__ __aicore__ void probe(GM_ADDR out, uint32_t numBlocks) {
    const int64_t bi   = GetBlockIdx();
    const int64_t bn   = GetBlockNum();
    const int64_t sbn  = GetSubBlockNum();
    const int64_t sbi  = GetSubBlockIdx();
    const int64_t tr   = GetTaskRation();
    const int64_t core = (int64_t)g_coreType;
    const int64_t raw  = block_idx;
    const int64_t rawsub = sub_block_idx;

    // 每观测到一个执行体，往 out 数组里存一条记录；用原子/位置编码避免竞争
    __gm__ int64_t* o = reinterpret_cast<__gm__ int64_t*>(out);
    // 槽位 = core*4 + rawsub  (core: 0=AIC?,1=AIV? 见下方枚举)
    const int64_t slot = core * 4 + rawsub;
    if (slot >= 0 && slot < 32) {
        o[slot * 8 + 0] = core;
        o[slot * 8 + 1] = bi;
        o[slot * 8 + 2] = bn;
        o[slot * 8 + 3] = sbn;
        o[slot * 8 + 4] = sbi;
        o[slot * 8 + 5] = tr;
        o[slot * 8 + 6] = raw;
        o[slot * 8 + 7] = rawsub;
    }
}

