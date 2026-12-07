// eigh_tiling.h —— kernel 侧 tiling 常量（与 op_host/eigh_tiling.h 保持同布局）
#ifndef EIGH_TILING_H
#define EIGH_TILING_H

#include <cstdint>

// 910B(dav-2201) UB 实测：TOTAL_UB_SIZE=196608(192KB)，TOTAL_VEC_LOCAL_SIZE=188416(184KB)
// 出处：docs/调研-AscendC工程范式.md §3.6（本机 CPU 域 kernel 打印常量实测）
constexpr int32_t EIGH_UB_SIZE   = 196608;   // 物理
constexpr int32_t EIGH_UB_USABLE = 188416;   // Vector 可用
constexpr int32_t EIGH_ONE_BLK   = 32;       // 32B 对齐粒度

struct EighTilingData {
    uint32_t batch;        // 前导维乘积（[*, n, n] 展平）
    uint32_t n;            // 矩阵阶数 n ∈ [1,512]
    uint32_t uplo;         // 0='L', 1='U'
    uint32_t strideN;      // ceil(n,128)*128 —— DataCopy 行 stride（128B 对齐）
    uint32_t aN;           // ceil(n,8) —— C0 对齐后的行宽
    uint32_t numBlocks;    // GetCoreNumAic()
    uint32_t maxSweeps;    // 最大 sweep 数（默认 100）
    uint32_t reserve0;
    float    tol;          // 相对收敛阈值（默认 1e-6）
    float    reorthEps;    // 重正交触发阈值（默认 1e-4，见 docs/验证-正交性漂移与缓解.md）
    float    reserve1;
};
#endif
