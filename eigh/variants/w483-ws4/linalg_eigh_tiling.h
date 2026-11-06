
#pragma once

#include <cstdint>

constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;
// workspace 额外预留：真机实测，只申请"用户大小"（n=64 时 220KB 级）时 AIV 标量访问
// workspace 直接 [vector core exception]；申请量放大到 16MB+ 后，同一份代码访问起点
// 完全正常。这里只是把申请量撑大，kernel 侧不做任何偏移。
// [W483-ws4] 探针：16MB 前缀本身从不被读写（它只是把用户区起点抬高），
//   真机旧观测是「只申请用户大小(220KB 级) ⇒ AIV 标量访问 vector core exception」。
//   这里把前缀压到 4MB：申请量 2*4MB + 切片 ≈ 10MB（原 34MB）。
constexpr int64_t EIGH_WS_PAD_BYTES = 4LL * 1024 * 1024;

// [w51-par] 跨核归约缓冲：每个核一个 TwoFloat 槽（hi/lo 两 float），最多 128 核。
//   host 的 perSlice 与 kernel 的切片布局共用这两个宏，保证两边尺寸一致。
constexpr int64_t EIGH_GM_RED_PAIRS = 128;
constexpr int64_t EIGH_GM_RED_FLOATS = 2 * EIGH_GM_RED_PAIRS;

#define EighGmTfSlots(n)     (6LL * static_cast<int64_t>(n) * static_cast<int64_t>(n) + 12LL * static_cast<int64_t>(n) + 128LL + (((n) > 50 && (n) <= 128) ? (static_cast<int64_t>(n) * (n) + 2LL * ((n) + 2)) : 0LL))
#define EighGmSliceFloats(n) (((2LL * EighGmTfSlots(n) + static_cast<int64_t>(n) * static_cast<int64_t>(n) + 127LL + EIGH_GM_RED_FLOATS) / 128LL) * 128LL)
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
    uint32_t wsPadBytes;  // workspace 额外预留字节数（host 申请量 = 该值 + 用户区）；kernel 不使用
};
