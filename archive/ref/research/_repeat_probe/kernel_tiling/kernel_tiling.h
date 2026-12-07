// [w477] hostsim 替身：kernel 侧 Matmul TilingData 结构（AscendC::tiling::TCubeTiling）。
// 真机上由 CANN 9.0 的 kernel_tiling.h / tiling_api.h 提供（host 与 kernel 同一份布局）。
// 这里只声明 POD 字段：kernel 只读 usedCoreNum 用于"是否动手"的保守判据。
#pragma once

#include <cstdint>

namespace AscendC {
namespace tiling {

struct TCubeTiling {
    int32_t usedCoreNum = 0;

    int32_t M = 0;
    int32_t N = 0;
    int32_t Ka = 0;
    int32_t Kb = 0;

    int32_t singleCoreM = 0;
    int32_t singleCoreN = 0;
    int32_t singleCoreK = 0;

    int32_t baseM = 0;
    int32_t baseN = 0;
    int32_t baseK = 0;

    int32_t stepM = 0;
    int32_t stepN = 0;
    int32_t stepKa = 0;
    int32_t stepKb = 0;

    int32_t depthA1 = 0;
    int32_t depthB1 = 0;
    int32_t stepMda = 0;
    int32_t stepNdb = 0;
    int32_t stepKaKa = 0;
    int32_t stepKbKb = 0;

    int32_t isBias = 0;
    int32_t transLength = 0;
    int32_t iterateOrder = 0;
    int32_t shareMode = 0;
    int32_t shareL1Size = 0;
    int32_t shareL0CSize = 0;
    int32_t shareUbSize = 0;
    int32_t batchM = 0;
    int32_t batchN = 0;
    int32_t singleBatchM = 0;
    int32_t singleBatchN = 0;
    int32_t mBaseTail = 0;
    int32_t nBaseTail = 0;
    int32_t kAligned = 0;
};

}  // namespace tiling
}  // namespace AscendC
