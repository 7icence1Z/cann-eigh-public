// linalg_eigh_tiling.h —— 契约 §3.1 的 tiling 结构（harness 自证桩 kernel 用）
//
// 规则（docs/架构契约-官方原型.md §3.1，冻结）：
//   - 官方字段 `length` 必须保持在**首位且语义不变**（= A 的总元素数 = batch*n*n）
//   - 新字段一律**追加在后**
//   - sizeof(LinalgEighTilingData) 是 host/kernel 共享契约，两侧必须用**同一份**头文件
//
// 【替换 W1/W2 kernel 时】不要让 harness 用本文件：把 `-I` 指向 W1/W2 的 op_kernel 目录，
//   让他们的 linalg_eigh_tiling.h 成为唯一真源（见 build_and_run.sh 的 --tiling-dir）。

#pragma once

#include <cstdint>

struct LinalgEighTilingData {
    uint32_t length;        // [官方] A 的元素总数 = batch*n*n
    uint32_t n;             // 矩阵阶
    uint32_t batch;         // 批数
    uint32_t uplo;          // 0='L', 1='U'
    uint32_t aivCores;      // 实际使用 AIV 核数（= SetBlockDim 值）
    uint32_t batchPerCore;  // 每核处理批数 = ceil(batch/aivCores)
    uint32_t maxSweeps;     // Jacobi 最大扫描轮数（内部默认 100）
    uint32_t ubMode;        // 0 = UB 全驻（n<=UB_N_MAX）；1 = GM 分块
    uint32_t ubRows;        // 分块模式行条带（ubMode=1 时有效）
    float    tol;           // 内部收敛阈值（默认 1e-6）
    float    reserve[3];    // 预留，保持 8 字节对齐
};
