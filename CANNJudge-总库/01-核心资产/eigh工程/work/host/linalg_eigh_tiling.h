// Tiling结构体定义的头文件
// ============================================================================
// W3 / host 侧交付副本
//
// ★真源与集成说明（契约 §3.1）
//   本结构是 host / kernel **共享 ABI**，两侧必须用同一份头文件。
//   集成到官方形态时，本文件应落在 `op_kernel/linalg_eigh_tiling.h`
//   （即 proto/op_kernel/linalg_eigh_tiling.h），host 侧通过
//   `#include "../op_kernel/linalg_eigh_tiling.h"` 引用（官方模板已如此写）。
//   work/host/ 下的这一份是 **逐字同内容的副本**，仅为 W3 在自身写域内
//   独立通过语法门而存在；任何字段差异都是 bug。
//
// ★字段冻结（契约 §3.1）
//   规则：官方字段 `length` 必须保持在首位且语义不变（= batch*n*n），
//         新字段一律追加在后。下方字段清单与契约 §3.1 **逐字一致**，不得增删改序。
// ============================================================================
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

// ---------------------------------------------------------------------------
// ★ABI 自检（W3 新增，纯静态断言，不影响布局）
//   契约 §3.1 字段清单 = 10 × 4B + reserve[3] × 4B = 52 字节。
//   host / kernel 共享该常量；任何单侧字段增删都会在此处**立即编译失败**，
//   避免 host 与 kernel 对 sizeof 理解不一致导致 tiling 数据错位。
//
//   注意（详见 README「未解问题」）：52 不是 8 的倍数，即 `reserve[3]` 的
//   注释「保持 8 字节对齐」**并未真正达成**（实际对齐 = 4 字节）。
//   W3 按契约「逐字照抄」不动它，仅上报。
// ---------------------------------------------------------------------------
static_assert(sizeof(LinalgEighTilingData) == 52u,
              "LinalgEighTilingData 的布局与契约 §3.1 不一致："
              "该结构是 host/kernel 共享 ABI，禁止单侧增删字段或改序。");
