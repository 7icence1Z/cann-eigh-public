
#pragma once

#include <cstdint>

constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;
// workspace 额外预留：真机实测，只申请"用户大小"（n=64 时 220KB 级）时 AIV 标量访问
// workspace 直接 [vector core exception]；申请量放大到 16MB+ 后，同一份代码访问起点
// 完全正常。这里只是把申请量撑大，kernel 侧不做任何偏移。
constexpr int64_t EIGH_WS_PAD_BYTES = 16LL * 1024 * 1024;

// [w51-par] 跨核归约缓冲：每个核一个 TwoFloat 槽（hi/lo 两 float），最多 128 核。
//   host 的 perSlice 与 kernel 的切片布局共用这两个宏，保证两边尺寸一致。
constexpr int64_t EIGH_GM_RED_PAIRS = 128;
constexpr int64_t EIGH_GM_RED_FLOATS = 2 * EIGH_GM_RED_PAIRS;

// [w387-par-canary] 跨核屏障区：**40 个核共用同一块**（切片 0 的尾部），布局
//   bar[0 .. nSub-1]                  每核 epoch（每核只写自己那格）
//   bar[EIGH_PAR_ABORT_SLOT]          放弃槽/用例令牌（== 本用例令牌 ⇒ 本用例已放弃）
//   bar[EIGH_PAR_COOKIE_BASE + sub]   每核身份 cookie（抽查"屏障之后别人的 GM 写可见"）
// W80 的 aicore page fault 就是屏障区没落在映射窗口里/尺寸不够；这里把它并入
// EighGmSliceFloats ⇒ host 申请量与 kernel 寻址由同一个宏算，不可能错位。
constexpr int64_t EIGH_PAR_MAX_BLOCKS  = 64;
constexpr int64_t EIGH_PAR_ABORT_SLOT  = EIGH_PAR_MAX_BLOCKS;
constexpr int64_t EIGH_PAR_COOKIE_BASE = EIGH_PAR_MAX_BLOCKS + 1;
constexpr int64_t EIGH_PAR_BAR_FLOATS  = 192;   // 必需 129，留余量并保 128B 对齐
static_assert(EIGH_PAR_COOKIE_BASE + EIGH_PAR_MAX_BLOCKS <= EIGH_PAR_BAR_FLOATS,
              "barrier area must hold epochs + abort slot + cookies");
// 每核 epoch 上限（runaway 守卫；计数只由 n 决定，正常 ≤ 5*(n-2)+4）与单次屏障自旋上限
// （只可能在等"晚到的核"时自旋，量级 µs–ms；30000 次 ≈ 数十 ms，超了就是真不收敛）
constexpr int64_t EIGH_PAR_EPOCH_CAP  = 200000;
constexpr int64_t EIGH_PAR_SPIN_MAX   = 30000;

#define EighGmTfSlots(n)     (6LL * static_cast<int64_t>(n) * static_cast<int64_t>(n) + 12LL * static_cast<int64_t>(n) + 128LL + (((n) > 50 && (n) <= 128) ? (static_cast<int64_t>(n) * (n) + 2LL * ((n) + 2)) : 0LL))
#define EighGmSliceFloats(n) (((2LL * EighGmTfSlots(n) + static_cast<int64_t>(n) * static_cast<int64_t>(n) + 127LL + EIGH_GM_RED_FLOATS + EIGH_PAR_BAR_FLOATS) / 128LL) * 128LL)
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
