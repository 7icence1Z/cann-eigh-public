
#pragma once

#include <cstdint>

constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;



constexpr int64_t EIGH_WS_PAD_BYTES = 16LL * 1024 * 1024;



constexpr int64_t EIGH_GM_RED_PAIRS = 128;
constexpr int64_t EIGH_GM_RED_FLOATS = 2 * EIGH_GM_RED_PAIRS;

#define EighGmTfSlots(n)     (6LL * static_cast<int64_t>(n) * static_cast<int64_t>(n) + 12LL * static_cast<int64_t>(n) + 128LL + (((n) > 50 && (n) <= 128) ? (static_cast<int64_t>(n) * (n) + 2LL * ((n) + 2)) : 0LL))
#define EighGmSliceFloats(n) (((2LL * EighGmTfSlots(n) + static_cast<int64_t>(n) * static_cast<int64_t>(n) + 127LL + EIGH_GM_RED_FLOATS) / 128LL) * 128LL)
static_assert(EighGmSliceFloats(256) * sizeof(float) < 4 * 1024 * 1024, "slice < 4MB");

struct LinalgEighTilingData {
    uint32_t length;
    uint32_t batch;
    uint32_t n;
    uint32_t uplo;
    uint32_t strideN;
    uint32_t numBlocks;
    uint32_t maxSweeps;
    float    tol;
    float    reorthEps;
    float    reserve0;
    uint32_t wsPadBytes;
};
