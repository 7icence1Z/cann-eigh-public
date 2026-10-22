// Tiling结构体定义的头文件
//
// ★ 官方骨架仅有 `length` 一个字段。本工程在其后**追加**字段：
//   - `length` 保持**首位且语义不变**（= A 的元素总数 = batch*n*n），以兼容官方契约；
//   - 新增字段一律追加在后，host / kernel 两侧共用本头文件（共享 ABI）。
//   依据：docs/架构契约-官方原型.md §3.1
#pragma once

#include <cstdint>

struct LinalgEighTilingData {
    uint32_t length;        // [官方] A 的元素总数 = batch*n*n
    uint32_t n;             // 矩阵阶（A 的最后两维）
    uint32_t batch;         // 批数（其余维乘积），∈ [1,64]
    uint32_t uplo;          // 0 = 'L'（默认），1 = 'U'
    uint32_t aivCores;      // 实际使用 AIV 核数（= SetBlockDim 的值）
    uint32_t batchPerCore;  // 每核处理批数 = ceil(batch / aivCores)  ← 分核维度 = batch（无跨核通信）
    uint32_t maxSweeps;     // Jacobi 最大扫描轮数（默认 100）
    uint32_t ubMode;        // 0 = UB 全驻（n <= UB_N_MAX）；1 = GM 分块
    uint32_t ubRows;        // 分块模式行条带（ubMode=1 时有效）
    float    tol;           // 内部收敛阈值（默认 1e-6）
    float    reserve[3];    // 预留，保持 8 字节对齐
};
