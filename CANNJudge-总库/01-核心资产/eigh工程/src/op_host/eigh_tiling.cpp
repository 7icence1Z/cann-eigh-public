// eigh_tiling.cpp —— tiling 计算
// 常量出处：docs/技术选型-v1.md §3.2 / docs/调研-AscendC工程范式.md §5.5
#include "eigh_tiling.h"   // 唯一真源：op_kernel/eigh_tiling.h（-Iop_kernel）
#include <algorithm>

inline uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// 计算 tiling。返回 false 表示参数非法。
bool EighTilingCompute(uint32_t batch, uint32_t n, uint32_t uplo,
                       EighTilingData* td) {
    if (n == 0 || n > 512 || batch == 0 || batch > 64) return false;
    td->batch = batch;
    td->n = n;
    td->uplo = uplo;                    // 0='L', 1='U'
    td->strideN = CeilDiv(n, 128) * 128;   // 128B 对齐（strideN = ceil(n,128)*128）
    td->aN = CeilDiv(n, 8);                // C0 对齐（float C0_size = 8）
    td->numBlocks = 0;                     // 由 runtime 填 GetCoreNumAic()
    td->maxSweeps = 100;                   // 对齐 cuSOLVER syevj 默认 / 官方 Cheevj ≤100
    td->tol = 1e-6f;                       // 内部相对收敛阈值（对 1e-4 门槛留 ~100x）
    td->reorthEps = 1e-4f;                 // Q 重正交触发阈值（见 docs/验证-正交性漂移与缓解.md）
    return true;
}
