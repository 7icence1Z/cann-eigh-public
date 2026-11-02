
#pragma once

#include <cstdint>

// [w521-big] cube 的 tiling 结构。host 侧用 matmul_tiling::MatmulApiTiling 求解后写进来，
//   kernel 侧只读。真机/框架提供 kernel_tiling/kernel_tiling.h；hostsim 没有就在
//   本地定义一个同名最小结构（两边都用这个 fallback，布局自洽，不可能与设备混用）。
#if __has_include("kernel_tiling/kernel_tiling.h")
#include "kernel_tiling/kernel_tiling.h"
#elif __has_include("kernel_tiling.h")
#include "kernel_tiling.h"
#else
#pragma message("eigh: kernel_tiling.h not found, using local TCubeTiling stub (hostsim only)")
// [w521] 真机/hostsim 的同名结构都在 AscendC::tiling 命名空间里（tools/hostsim/
//   kernel_tiling/kernel_tiling.h 也是），占位期的这个 stub 漏了命名空间，
//   导致 `TCubeTiling does not name a type` —— 编译期抓到的第二个笔误。
namespace AscendC {
namespace tiling {
struct TCubeTiling {
    int32_t usedCoreNum;
    int32_t singleCoreM, singleCoreN, singleCoreK;
    int32_t baseM, baseN, baseK;
    int32_t depthA1, depthB1;
    int32_t stepM, stepN, stepKa, stepKb;
    int32_t isBias;
    int32_t transLength;
    int32_t iterateOrder;
    int32_t shareMode;
    int32_t shareL1Size, shareL0CSize, shareUbSize;
    int32_t batchM, batchN, batchK;
    int32_t singleBatchM, singleBatchN;
};
}  // namespace tiling
}  // namespace AscendC
#endif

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
constexpr int64_t EIGH_WS_MIX_MIN_BYTES = 256LL * 1024;

// [w51-par] 跨核归约缓冲：每个核一个 TwoFloat 槽（hi/lo 两 float），最多 128 核。
constexpr int64_t EIGH_GM_RED_PAIRS = 128;
constexpr int64_t EIGH_GM_RED_FLOATS = 2 * EIGH_GM_RED_PAIRS;

#define EighGmTfSlots(n)     (6LL * static_cast<int64_t>(n) * static_cast<int64_t>(n) + 12LL * static_cast<int64_t>(n) + 128LL + (((n) > 50 && (n) <= 128) ? (static_cast<int64_t>(n) * (n) + 2LL * ((n) + 2)) : 0LL))
#define EighGmSliceFloats(n) (((2LL * EighGmTfSlots(n) + static_cast<int64_t>(n) * static_cast<int64_t>(n) + 127LL + EIGH_GM_RED_FLOATS) / 128LL) * 128LL)
static_assert(EighGmSliceFloats(256) * sizeof(float) < 4 * 1024 * 1024, "slice < 4MB");

// ============================================================================
// [w521-big] 大 n 新路径（sytrd 分块 + Cuppen D&C + 分块回代）
//   门限：129 <= n <= 256 且 n % 8 == 0（见 EighBigPathOn）。n <= 128 完全不受影响。
//   [W523-big1] 本节所有数字都改成**可编译期核对**的 constexpr，与 eigh_big.h 的
//   BigLayout::Init / work\w522\c 两个模块的 *WsFloats() 用 static_assert 锁死
//   （断言在 op_kernel\eigh_big_wire.h，只有 kernel TU 同时看得见双方）。
// ============================================================================
// GEMM 后端开关：0 = matmul::MatmulImpl（真机 12/12 背书，首发用），
//                 1 = 手写 cube GEMM（省 lib workspace 费 + IterateAll 调用地板）。
//   两个后端共用 EighGemm() 单一入口，替换只改这一个宏。
#define EIGH_GEMM_BACKEND 0

// 后端 0 必须给 matmul 库的系统区（省掉 => cube 写 L1 溢出区 => [vector core exception]，
//   CUBE_GLUE.md:312-325 真机实测）。
constexpr int64_t EIGH_WS_BIG_PAD_BYTES =
    (EIGH_GEMM_BACKEND == 0) ? EIGH_WS_PAD_BYTES : 0LL;

// 面板宽度：必须等于 eighb::kBS（SytrdBlocked 里有 EIGH_CHECK(bs == kBS)）。
constexpr int64_t EIGH_BIG_BS = 32;
// D&C 的内部工作区 = ceil(sizeof(sec::SecWork<sec::Dd>) / sizeof(float))
//   [W523-big1] 实测（g++ 打印 sizeof(SecWork<Dd>) = 20480 B）⇒ 5120 floats。
//   它写死在 host 侧的本头里（host 不含设备头文件），wire 头里有一条 static_assert
//   把它和 eighb::dc::kDcWorkFloats 绑在一起，任何一边漂了都编不过。
constexpr int64_t EIGH_BIG_DC_WORK_FLOATS = 5120;

constexpr inline int64_t EighBigPanelCnt(int64_t n) {
    return (n + EIGH_BIG_BS - 1) / EIGH_BIG_BS;
}
// = eighb::SmallFloats(n)：L/P/GQ/Pq/(Y/G/Acc) 等小矩阵
constexpr inline int64_t EighBigSmallFloats(int64_t n) {
    return 4 * EIGH_BIG_BS * n + n * EIGH_BIG_BS + EIGH_BIG_BS * EIGH_BIG_BS + n * n + 64;
}
// 阶段 1（sytrd）单 slice 需求 = eighb::BigSliceFloats(n) + eighb::kBS*n
//   A/Mcols/V/I 各 n²、Vp/AV 各 32n、Tp+TpN 各 P·32²、d/e/tau 各 n、small
//   ★ 2026-10-31 19:22 模块侧 BigLayout::Init 新增了一个尾部槽 `offVpan`（kBS*n，
//     "Vp^T 的紧凑落点"），但 eighb::BigSliceFloats(n) 没跟着改 ⇒ 真需求比 BigSliceFloats
//     多 kBS*n。实测 n=136：lay.total=139 032 = BigSliceFloats(136)=134 680 + 4 352。
//     这里逐项照抄 Init 并在 wire 头里对 129..256 全范围做编译期比对，另有一条
//     **运行时** EIGH_CHECK(lay.total <= EighBigSytrdFloats(n)) —— 模块再加槽就当场炸，
//     不会静默踩掉阶段 2/3 的复用段。
constexpr inline int64_t EighBigSytrdFloats(int64_t n) {
    return 4 * n * n + 2 * EIGH_BIG_BS * n + 2 * EighBigPanelCnt(n) * EIGH_BIG_BS * EIGH_BIG_BS +
           3 * n + EighBigSmallFloats(n) + EIGH_BIG_BS * n;
}
// 阶段 2（D&C）= eighb::EighDcWsFloats(n)
constexpr inline int64_t EighBigDcFloats(int64_t n) {
    return 4 * n * n + 9 * n + EIGH_BIG_DC_WORK_FLOATS;
}
// 阶段 3（回代）= eighb::EighBackTrWsFloats(n)，逐项照抄 BtWs::Init（循环 -> 不可能抄错）
constexpr inline int64_t EighBigBtBpad(int64_t ncols, int64_t p) {
    int64_t b = ncols - p * EIGH_BIG_BS;
    if (b > EIGH_BIG_BS) b = EIGH_BIG_BS;
    if (b < 0) b = 0;
    return (b + 3) / 4 * 4;
}
constexpr inline int64_t EighBigBtFloats(int64_t n) {
    const int64_t ncols = (n > 2) ? (n - 2) : 1;
    const int64_t npan = (ncols + EIGH_BIG_BS - 1) / EIGH_BIG_BS;
    int64_t pan = 0, tneg = 0;
    for (int64_t p = 0; p < npan; ++p) {
        const int64_t bp = EighBigBtBpad(ncols, p);
        pan += n * bp;
        tneg += bp * bp;
    }
    return pan + n * n + 2 * EIGH_BIG_BS * n + tneg + EIGH_BIG_BS * EIGH_BIG_BS +
           3 * n + 32 * n + 2 * EIGH_BIG_BS * EIGH_BIG_BS + EIGH_BIG_BS;
}
// ---------------------------------------------------------------------------
// 单 slice arena 布局（**生命周期合同，改任何一条都要重新想一遍**）
//
//   [0,                       offShare)          阶段 1 sytrd 独占
//   [offShare, offShare+max2)                  阶段 2 D&C 与阶段 3 回代**分时复用**
//
//   offShare = EighBigSytrdFloats(n)，max2 = max(Dc, Bt)。
//   三个阶段在同一个 block 内**严格串行**（无并发、无跨 block 协作，SyncAll 在真机上
//   实测会让 12 个用例全挂 —— 本项目绝不允许）。
//
//   跨阶段**必须全程存活**的只有（都在阶段 1 段内，天然与复用段不重叠）：
//       V   (offV   = 2n²)         sytrd 出，回代吃
//       tau (offTau)               sytrd 出，回代吃
//       Tp  (offTp  = 4n² + 64n)   sytrd 出，回代吃（useTp）
//   **禁止**把上表任何一项搬进复用段，也禁止把 D&C / 回代的 scratch 搬进 [0, offShare)。
//
//   ★ n×n 特征向量：**零拷贝**。D&C 的 QG 与回代的 QG 是同一块 —— 直接落在
//     **用户输出 V 的第 b 片**（`VG + b*n²`）上，回代就地把它变成 X。
//     依据：EighBackTransform/Tp/Ext 三个入口都只收一个 `__gm__ float* QG` 且就地
//     （输入 Qt == 输出 X）。于是完全没有 GM→GM 的 n² 拷贝，也不再需要 A/I/Mcols
//     那三个 n² 槽当 Z/X（它们现在只是"sytrd 结束后可自由复用"的余量）。
//     唯一残留的拷贝是 d → w：n 个标量（n=256 时 256×14.39 ns ≈ 3.7 µs）。
//     为什么不能把 d 直接指到 w：SytrdBuffers::BindAll 把 d 绑在 arena 里，dc 要读它、
//     就地排序后写出；把用户 w 交给 sytrd 当中间量会让"新路径失败"污染输出缓冲。
// // ---------------------------------------------------------------------------
constexpr inline int64_t EighBigOffA(int64_t /*n*/)  { return 0; }
constexpr inline int64_t EighBigOffMcols(int64_t n)  { return n * n; }
constexpr inline int64_t EighBigOffV(int64_t n)      { return 2 * n * n; }
constexpr inline int64_t EighBigOffI(int64_t n)      { return 3 * n * n; }
constexpr inline int64_t EighBigOffVp(int64_t n)     { return 4 * n * n; }
constexpr inline int64_t EighBigOffAV(int64_t n)     { return EighBigOffVp(n) + EIGH_BIG_BS * n; }
constexpr inline int64_t EighBigOffTp(int64_t n)     { return EighBigOffAV(n) + EIGH_BIG_BS * n; }
constexpr inline int64_t EighBigOffD(int64_t n) {
    return EighBigOffTp(n) + EighBigPanelCnt(n) * EIGH_BIG_BS * EIGH_BIG_BS;
}
constexpr inline int64_t EighBigOffE(int64_t n)      { return EighBigOffD(n) + n; }
constexpr inline int64_t EighBigOffTau(int64_t n)    { return EighBigOffE(n) + n; }
constexpr inline int64_t EighBigOffSmall(int64_t n)  { return EighBigOffTau(n) + n; }
constexpr inline int64_t EighBigOffTpN(int64_t n) {
    return EighBigOffSmall(n) + EighBigSmallFloats(n);
}
constexpr inline int64_t EighBigOffVpan(int64_t n) { return EighBigOffTpN(n) + EighBigPanelCnt(n) * EIGH_BIG_BS * EIGH_BIG_BS; }
constexpr inline int64_t EighBigShareOff(int64_t n) { return EighBigSytrdFloats(n); }
constexpr inline int64_t EighBigPhase23Floats(int64_t n) {
    const int64_t d = EighBigDcFloats(n);
    const int64_t b = EighBigBtFloats(n);
    return (d > b) ? d : b;
}
constexpr inline int64_t EighBigArenaFloats(int64_t n) {
    return EighBigSytrdFloats(n) + EighBigPhase23Floats(n);
}
// SytrdFloats 必须等于最后一个槽的末端（Init 的 total）
static_assert(EighBigOffVpan(129) + EIGH_BIG_BS * 129 == EighBigSytrdFloats(129),
              "EighBigSytrdFloats != BigLayout::total (n=129)");
// 旧名（host 侧 per-slice 字节数用它）：语义 = 每 slice 的 arena 总量，单位 float。
constexpr inline int64_t EighBigSliceFloats(int64_t n) { return EighBigArenaFloats(n); }

// 新路径开关：host 写 bigMode（0/1 = 新路径，2 = 老路径），kernel 侧同一个谓词。
//   ★ hostsim 的 host_main.cpp 把 tiling 零初始化 ⇒ bigMode == 0 ⇒ **默认就是新路径**。
constexpr inline bool EighBigPathOn(int64_t n, uint32_t bigMode) {
    return (bigMode != 2u) && (n >= 129) && (n <= 256) && ((n % 8) == 0);
}

// 每片 arena 的字节上限（host 申请量 = 2*EIGH_WS_BIG_PAD_BYTES + numSlices*slice + lib）。
//   [W523-big1] 原值 2 MB 是 w521 占位期的估值：真值 n=256 要 672832 float = 2 691 328 B
//   （+29%），2 MB 装不下 —— 抬到 4 MB，断言继续守着，绝不删。
constexpr int64_t EIGH_WS_BIG_SLOT_BYTES = 4LL * 1024 * 1024;
static_assert(EighBigSliceFloats(200) * 4 <= EIGH_WS_BIG_SLOT_BYTES,
              "big arena (n=200) must fit EIGH_WS_BIG_SLOT_BYTES");
static_assert(EighBigSliceFloats(256) * 4 <= EIGH_WS_BIG_SLOT_BYTES,
              "big arena (n=256) must fit EIGH_WS_BIG_SLOT_BYTES");
// ★ hostsim 的共享 host_main.cpp（不许改）按 EighGmSliceFloats(n) * batch 精确开用户区，
//   超出就会踩它后面的哨兵带。这两条断言保证"arena 一定装得进老路径的 slice 跨度"。
static_assert(EighBigArenaFloats(200) <= EighGmSliceFloats(200),
              "hostsim slice too small for the big arena (n=200)");
static_assert(EighBigArenaFloats(256) <= EighGmSliceFloats(256),
              "hostsim slice too small for the big arena (n=256)");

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
    uint32_t bigIters;    // [w521] 割线方程 Newton 迭代次数（M1 交付时附 3/5/8 对比）
    uint32_t bigPasses;   // [w521] 割线方程右端修正（passes）次数
    uint32_t bigPanel;    // [w521] sytrd 面板宽度 bs
    // [W523-big1] 大 n 路径开关（**取代原来的 reserve1 占位**，布局不变）：
    //   0 / 1 = 新路径（sytrd + D&C + 分块回代），2 = 老路径（基线算法）
    //   0 也算新路径是**故意**的：hostsim 的共享 host_main.cpp 把整个 tiling 零初始化、
    //   只填 length/batch/n/uplo/strideN/numBlocks/maxSweeps/tol/reorthEps，
    //   默认值必须落在新路径上，这样本地套件跑的就是新路径。
    //   判定见 EighBigPathOn(n, bigMode)（还要过 n 门限，小 n 永远走老路径）。
    uint32_t bigMode;
    AscendC::tiling::TCubeTiling cubeTiling;  // [w521] 后端 0 的 matmul tiling
};
