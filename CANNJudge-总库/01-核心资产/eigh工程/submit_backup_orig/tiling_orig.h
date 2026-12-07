// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

// 910B(dav-2201) UB 实测：物理 196608B(192KB)，Vector 可用 188416B(184KB)
// 出处：docs/调研-AscendC工程范式.md §3.6（本机 CPU 域实测）
constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;      // 32B 对齐粒度

// ★ 相对官方骨架的扩展（官方仅 { uint32_t length; }）：
//   官方 length = tensor_A->GetShapeSize() = batch*n*n（元素总数）
//   此处拆成 batch/n/uplo 等，便于 kernel 侧免 sqrt、免重复解析。host 侧同步填充。
struct LinalgEighTilingData {
    uint32_t length;      // 兼容官方字段：元素总数 = batch*n*n
    uint32_t batch;       // 前导维乘积
    uint32_t n;           // 矩阵阶数 n ∈ [1,512]
    uint32_t uplo;        // 0='L', 1='U'
    uint32_t strideN;     // ceil(n,128)*128 —— DataCopy 行 stride（128B 对齐）
    uint32_t numBlocks;   // 启动核数（host SetBlockDim 同值）
    uint32_t maxSweeps;   // 最大 sweep 数（默认 100）
    float    tol;         // 相对收敛阈值（默认 1e-6）
    float    reorthEps;   // 重正交触发阈值（默认 1e-4）
    float    reserve0;
};
