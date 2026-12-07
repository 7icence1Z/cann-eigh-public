
#pragma once

#include <cstdint>

// [w540] cube 接线开关 kCubeProbe 就地内联。
//   ★ 判题机只上传 4 个文件（op_kernel/*_tiling.h、op_kernel/tiling_key_*.h、
//     op_host/*.cpp、op_kernel/*.cpp）⇒ 任何独立头（如原 eigh_cube_switch.h）
//     都**不会**被上传，include 它必然真机 fatal error（SID 6ae6ddd9 实测）。
//   ⇒ 默认值只能内联；本项目恒为 0（真机形态为 1，需三处同时改）。
#ifndef kCubeProbe
#define kCubeProbe 0
#endif

// [w533-S0] n <= 64 走 MIX 后，框架会对 currentWorkspace[0] 调 matmul::clearWorkspace，
//   **申报量不能是 0**（CUBE_GLUE §13；w477 的 n=50 Wrong Answer 就是这么来的：
//   它把 workspace 的追加写在 needGmWs（n>50）里面，n<=64 落到 0）。
//   1 MB 是 pkg4/pkg6 真机实测跑通过的档位（+55~65 µs，CUBE_GLUE §13.3「给 1 MB 就够」，
//   胶水区实测 A 160KB + V/Y/W 3x12.8KB + Ctmp 135KB + 小缓冲 16KB ≈ 400KB）。
//   ★ 故意**不**加 platform.GetLibApiWorkSpaceSize() ★：64^3 的 nd2nz 中转只要 ~64 KB，
//   而那个系统区在 910B 上是 16 MB 级，加起来会把清整税从 +60 µs 抬到 +850 µs。
constexpr int64_t EIGH_WS_CUBE_SMALL_BYTES = 1LL * 1024 * 1024;

constexpr int32_t EIGH_UB_SIZE   = 196608;
constexpr int32_t EIGH_UB_USABLE = 188416;
constexpr int32_t EIGH_ONE_BLK   = 32;
// workspace 额外预留：真机实测，只申请"用户大小"（n=64 时 220KB 级）时 AIV 标量访问
// workspace 直接 [vector core exception]；申请量放大到 16MB+ 后，同一份代码访问起点
// 完全正常。这里只是把申请量撑大，kernel 侧不做任何偏移。
constexpr int64_t EIGH_WS_PAD_BYTES = 16LL * 1024 * 1024;

// [W517] MIX 的最小 workspace 门槛。真机实测（CUBE_GLUE §13）：只要声明了 MIX 任务类型，
//   框架就会生成 `matmul::clearWorkspace(workspace)`，currentWorkspace[0] == 0 时它往
//   地址 0 写 => 内存被踩 => Wrong Answer（n=15/16 因为落在 slack 里侥幸能过）。
//   收费表非单调：64KB +44µs / **256KB +22µs（最好，几乎与 n 无关）** / 1MB +55~65µs /
//   4MB +264µs / 16MB +824µs。所以小 n 用 256KB，n>64 维持原来的 32MB 配置（那一档更快）。
constexpr int64_t EIGH_WS_MIX_MIN_BYTES = 256LL * 1024;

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
#if kCubeProbe
    // [w533-S0] 64x64x64 f32 GEMM 的 cube tiling，host 用 matmul_tiling::MatmulApiTiling 填。
    //   放在结构体**末尾**：现有字段偏移一个字节都不动，n>256 早退分支读到的 td_ 仍逐位相同。
    //   类型以 AscendC::tiling::TCubeTiling 为准（定义在 kernel_tiling/kernel_tiling.h，
    //   由 kernel_operator.h 带入 —— w480\_st481 就是用这个顺序在真机上编过的）。
    AscendC::tiling::TCubeTiling cubeTilingSmall;
#endif
};
