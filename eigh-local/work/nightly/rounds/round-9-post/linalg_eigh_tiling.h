
#pragma once

#include <cstdint>

constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;

// [R9-20261015] GM 后端规模上界：host 与 kernel 共用同一常量，避免两侧判据漂移。
//   kernel 侧规模守卫与 host 侧 workspaceSize 计算都以此为界，超界时两侧一致拒绝。
constexpr int64_t EIGH_GM_BUDGET = 64LL * 1024 * 1024;

// [R9-20261015] 每核 GM 切片字节数（host/kernel 共用的唯一口径）。
//   base：TfCtx 段槽数 6n²+12n+128，每槽 2 个 float（TwoFloat 的 hi/lo）；
//   large（n>128）：再加 A、Q 各 n² 个 float（此时 A/Q 不驻 UB）；
//   末尾按 512B 对齐，保证每核私有切片互不重叠。
//   本头文件同时被 kernel 与 host 包含，故不标注 __aicore__（host 域无此宏）。
inline int64_t EighGmSliceBytes(int64_t n, bool large) {
    int64_t floats = 2 * (6 * n * n + 12 * n + 128);
    if (large) floats += 2 * n * n;
    const int64_t bytes = floats * 4;
    return ((bytes + 511) / 512) * 512;
}

struct LinalgEighTilingData {
    uint32_t length;
    uint32_t batch;
    uint32_t n;
    uint32_t uplo;        // 0='L', 1='U'
    uint32_t strideN;
    uint32_t numBlocks;
    uint32_t maxSweeps;
    float    tol;
    float    reorthEps;
    float    reserve0;
};
