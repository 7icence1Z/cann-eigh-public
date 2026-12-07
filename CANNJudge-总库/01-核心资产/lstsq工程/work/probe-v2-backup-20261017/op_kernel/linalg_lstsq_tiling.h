// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct LinalgLstsqTilingData {
    uint32_t length;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t batch;
};
