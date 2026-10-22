
#pragma once

#include <cstdint>

constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;

constexpr int64_t EighGmTfSlots(int64_t n) { return 6 * n * n + 12 * n + 128; }
constexpr int64_t EighGmSliceFloats(int64_t n) { return ((2 * EighGmTfSlots(n) + n * n + 127) / 128) * 128; }
static_assert(EighGmSliceFloats(256) * sizeof(float) < 4 * 1024 * 1024, "slice < 4MB");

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
