
#pragma once

#include <cstdint>

constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;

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
                                        