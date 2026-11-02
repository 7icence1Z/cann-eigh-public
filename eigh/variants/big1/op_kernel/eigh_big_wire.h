// =============================================================================
// eigh_big_wire.h -- [W523-big1] 大 n 新路径的**接线层**（唯一的新增文件）
//
// 任务边界（主控裁决，逐字）：
//   "把已经写好的几个算法模块接进一个 kernel 变体，让它能编译、能跑、走新路径。
//    算法的正确性不是你的责任（各有专人验证过），接线、数据流、workspace 布局、
//    cube/AIV 角色划分、编译是你的责任。"
//
// 所以本文件**只做四件事**，一行算法都不实现：
//   1) 把用户输入的第 b 片矩阵按 uplo 规则铺成满对称阵，搬进 sytrd 的工作区 lay.offA
//   2) 按固定顺序调三个模块：eighb::SytrdBlocked -> eighb::EighTridiagEig -> EighBackTransformTp
//   3) 定死 workspace 分区（三段 + 分时复用），并在编译期/首次运行时刻核对三份真源
//   4) 给出 AIC / AIV 的角色分支骨架
//
// 三个模块的文件（**都不是我的，只读**）在本包里是 op_kernel/ 下的拷贝，
//   来源与 sha256 记在 NOTE.md。它们的内部改动由各自所有者负责，我不改。
//     eigh_big.h          <- variants\big1\op_kernel\eigh_big.h      (sytrd 所有者)
//     eigh_big_sec.h      <- work\w522\b\eigh_big_sec.h              (世俗方程所有者)
//     eigh_big_dc.h       <- work\w522\c\eigh_big_dc.h               (D&C 驱动所有者)
//     eigh_big_backtr.h   <- work\w522\c\eigh_big_backtr.h           (回代所有者)
//
// ---------------------------------------------------------------------------
// workspace 分区（数字全部来自 linalg_eigh_tiling.h，host 与 kernel 同一份常量）
//
//   用户区起点 = workspace + EIGH_WS_PAD_BYTES（16 MB，真机 507035 的保命垫片）
//   per-slice 跨度 = EighBigSliceFloats(n) = 427 744 (n=200) / 672 832 (n=256) floats
//   block 的 slice 编号 = b % blkNum（与老路径 EighGmSliceFloats 的取法一致）
//
//     [0,                 offShare)            阶段 1 sytrd（= lay.total）
//     [offShare,          offShare + max23)    阶段 2 D&C / 阶段 3 回代  **分时复用**
//
//   跨阶段全程存活、绝不能被复用段覆盖的：V(offV) / tau(offTau) / Tp(offTp)
//   n×n 特征向量**零拷贝**（见 tiling.h 的布局合同）：D&C 的 QG 与回代的 QG 是同一块，
//   直接落在用户输出 V 的第 b 片（Vgm + b*n²）上，回代就地把它变成 X。
//   ⇒ 阶段 1 段内的 n² 槽（offA/offMcols/offI）在本期只是余量，不再分给 Z/X。
// =============================================================================
#pragma once

#include "linalg_eigh_tiling.h"     // LinalgEighTilingData + 所有具名常量（host/kernel 唯一真源）

// ★ hostsim 心法（踩过一次，代价是"12 分钟没回来"）：eigh_big.h 的 EIGH_CHECK 在
//   **没有** EIGH_BIG_HOSTSIM 的构建里失败时走 `for(volatile int;;++_spin){}` 无限自旋，
//   日志里一行都不留 ⇒ 看起来像"死循环"，实际只是某条断言没过。
//   **不要**在这里补 `#define EIGH_BIG_HOSTSIM 1` 去换 abort 出口：work\w514\hostsim_chk
//   的 kernel_operator.h 没有 AscendC::EighHostFail（tools\hostsim 那份才有），补了直接编不过。
//   本地遇到"跑几分钟不返回"的正确处置：读 GM 布局断言（本文件 section 4 的那一串
//   EIGH_CHECK(lay.* == EighBig*)），逐条对 eigh_big.h 的 BigLayout::Init 核。
//   真机上 EIGH_BIG_ASSERT 恒为 0（__DAV_C220_VEC__ 已定义）⇒ 这些断言一行都不进设备代码。

// 三个模块的头文件。eigh_big_dc.h 默认按 "../b/eigh_big_sec.h" 找世俗方程头（那是
// work\w522 的目录结构），本包里三个头是平铺的 ⇒ 用模块自己提供的覆盖开关改成平铺路径。
#ifndef EIGH_DC_SEC_HEADER
#define EIGH_DC_SEC_HEADER "eigh_big_sec.h"
#endif
#include "eigh_big.h"               // eighb::BigLayout / SytrdBuffers / SytrdBlocked / EighGemm
#include "eigh_big_dc.h"            // eighb::EighTridiagEig / EighDcWsFloats
#include "eigh_big_backtr.h"        // eighb::EighBackTransformTp / EighBackTrWsFloats

namespace eighbigwire {

using namespace AscendC;   // 设备上 AscendC::，hostsim 替身里这些名字本来就在全局

// ---------------------------------------------------------------------------
// 0. GEMM 句柄
// ---------------------------------------------------------------------------
// 设备：真 matmul::MatmulImpl（与 host 侧 matmul_tiling::MatmulApiTiling 的
//       SetAType/SetBType/SetCType 逐个对应；CUBE_GLUE §3.1）。
//   ★ 必须写 `::matmul::`：真机的 namespace matmul 在全局（lib/matmul_intf.h），
//     而手工替身里还额外在 AscendC::matmul 给了一份别名 ⇒ 本作用域有
//     `using namespace AscendC;` 时裸写 matmul:: 会二义。`::` 两边都对。
typedef ::matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false> BigMatA;
typedef ::matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false> BigMatB;
typedef ::matmul::MatmulType<TPosition::GM, CubeFormat::ND, float> BigMatC;

// GEMM 后端：设备与 hostsim **共用同一个 MatmulImpl**（一份语义，不搞两套）。
//   2026-10-31 19:08 替身被第三方修好：4 参 SetOrgShape(M,N,Ka,Kb) + 真 trA/trB + 真 acc
//   （控制实验：翻 trB ⇒ max|Δd| 145%、trA ⇒ 550%、acc ⇒ 129%，标志确实生效）。
//   ⇒ 之前那版"替身丢弃转置、必须自写 HostsimGemmV2"的权宜后端已删除。
using BigMm = ::matmul::MatmulImpl<BigMatA, BigMatB, BigMatC>;

using BigGemm = eighb::EighGemm<BigMm>;

// ---------------------------------------------------------------------------
// 1. 编译期核对：本文件所在包的常量 vs 三个模块各自的真源（漂了就编不过）
// ---------------------------------------------------------------------------
// 面板宽度必须等于 eighb::kBS（SytrdBlocked 里有 EIGH_CHECK(bs == kBS)）。
static_assert(EIGH_BIG_BS == eighb::kBS, "EIGH_BIG_BS != eighb::kBS");
// 单 slice 的阶段 1 需求：**逐项照抄 BigLayout::Init**（2026-10-31 19:22 版含尾部 offVpan）。
//   模块里 Init 不是 constexpr，编译期只能比这两条等价的 constexpr 表达式，运行期还有一条
//   EIGH_CHECK(lay.total == EighBigSytrdFloats(n)) 兜底。129..256 全范围都放开比。
constexpr inline bool EighBigLayoutMirrors(int64_t n) {
    return EighBigSytrdFloats(n) == eighb::BigSliceFloats(n) + eighb::kBS * n;
}
static_assert(EighBigLayoutMirrors(129), "EighBigSytrdFloats != BigLayout::total (n=129)");
static_assert(EighBigLayoutMirrors(136), "EighBigSytrdFloats != BigLayout::total (n=136)");
static_assert(EighBigLayoutMirrors(200), "EighBigSytrdFloats != BigLayout::total (n=200)");
static_assert(EighBigLayoutMirrors(256), "EighBigSytrdFloats != BigLayout::total (n=256)");
// D&C 的内部工作区（常数是从 g++ 实测 sizeof 来的）。
static_assert(EIGH_BIG_DC_WORK_FLOATS == eighb::dc::kDcWorkFloats,
              "EIGH_BIG_DC_WORK_FLOATS != eighb::dc::kDcWorkFloats");
// arena 与依赖关系（分区合法性）
static_assert(EighBigShareOff(256) + EighBigDcFloats(256) <= EighBigArenaFloats(256),
              "arena too small for D&C (n=256)");
static_assert(EighBigShareOff(256) + EighBigBtFloats(256) <= EighBigArenaFloats(256),
              "arena too small for back-transform (n=256)");
static_assert(EighBigShareOff(200) + EighBigDcFloats(200) <= EighBigArenaFloats(200),
              "arena too small for D&C (n=200)");
static_assert(EighBigShareOff(200) + EighBigBtFloats(200) <= EighBigArenaFloats(200),
              "arena too small for back-transform (n=200)");

// ---------------------------------------------------------------------------
// 2. 零拷贝：**没有** GM->GM 拷贝（详见 tiling.h 的布局合同）
// ---------------------------------------------------------------------------
//   D&C 的 QG 与回代的 QG 是同一块缓冲，直接落在用户输出 V 的第 b 片（VG + b*n²）上，
//   回代就地把它变成 X。所以本文件不需要任何 UB 舞台，也就不占一丝 UB 预算
//   （sytrd 104 448 B + 回代 91 648 B = 196 096 B / 196 608 B，只剩 512 B —— 一个字节都加不起）。
//   唯一残留的拷贝是 d -> w：n 个标量（n=256 时 ≈3.7 µs），理由见 tiling.h。
//   （历史：v1 曾经用一块 8 KB 的 UB tile 做 Z->X 与 X->V 的 DMA 中转，被 UB 预算否掉。）

// ---------------------------------------------------------------------------
// 3. 输入 -> sytrd 工作矩阵（uplo 规则与基线 M1DSmSolve L3466-3481 逐字一致：
//      (i >= j) 取 stored 三角的 (i,j)，再镜像到 (j,i)）
//    这里是本文件唯一的"非 DMA"数据流（O(n²) GM 标量，n=200 ≈ 4e4 次 ≈ 0.6 ms）：
//    镜像写是转置形的散点写，DMA 表达不了。真机上它是可测量的 0.6~0.95 ms 固定开销，
//    已经报给主控（A7 规则的唯一污点在接线层，不在模块）。
// ---------------------------------------------------------------------------
__aicore__ inline void FillSymFromTriangle(const GlobalTensor<float>& src,
                                           __gm__ float* dstBase, int64_t dstOff, int64_t n,
                                           uint32_t uplo) {
    eighb::GmF D;
    D.Bind(dstBase, dstOff, n * n);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            const float v = (uplo == 0u) ? src.GetValue(i * n + j) : src.GetValue(j * n + i);
            D.Set(i * n + j, v);
            D.Set(j * n + i, v);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 单 slice 全流程
// ---------------------------------------------------------------------------
template <typename TilingT>
__aicore__ inline void RunBigSlices(const TilingT& td, GM_ADDR Agm, GM_ADDR wGm, GM_ADDR Vgm,
                                    GM_ADDR wsGm) {
    const int64_t n        = td.n;
    const int64_t batch    = td.batch;
    const uint32_t uplo    = td.uplo;
    const int64_t blkIdx   = static_cast<int64_t>(GetBlockIdx());
    const int64_t blkNum   = static_cast<int64_t>(GetBlockNum());

    __gm__ float* const Aall = reinterpret_cast<__gm__ float*>(Agm);
    __gm__ float* const Wall = reinterpret_cast<__gm__ float*>(wGm);
    __gm__ float* const Vall = reinterpret_cast<__gm__ float*>(Vgm);
    // 用户区起点：老路径同款（EIGH_WS_PAD_BYTES 只是把申请量撑大，kernel 侧不做偏移）
    __gm__ float* const wsUser =
        reinterpret_cast<__gm__ float*>(wsGm) + (EIGH_WS_PAD_BYTES / static_cast<int64_t>(sizeof(float)));

    // --- 常量一致性的一次性运行期核对（模块里有非 constexpr 的尺寸函数，只能跑一次比一次）---
    eighb::BigLayout lay;
    lay.Init(n);
    EIGH_CHECK(lay.total == EighBigSytrdFloats(n) && "BigLayout::total != EighBigSytrdFloats");
    EIGH_CHECK(lay.offA == EighBigOffA(n) && "BigLayout::offA != EighBigOffA");
    EIGH_CHECK(lay.offMcols == EighBigOffMcols(n) && "BigLayout::offMcols != EighBigOffMcols");
    EIGH_CHECK(lay.offV == EighBigOffV(n) && "BigLayout::offV != EighBigOffV");
    EIGH_CHECK(lay.offI == EighBigOffI(n) && "BigLayout::offI != EighBigOffI");
    EIGH_CHECK(lay.offVp == EighBigOffVp(n) && "BigLayout::offVp != EighBigOffVp");
    EIGH_CHECK(lay.offAV == EighBigOffAV(n) && "BigLayout::offAV != EighBigOffAV");
    EIGH_CHECK(lay.offTp == EighBigOffTp(n) && "BigLayout::offTp != EighBigOffTp");
    EIGH_CHECK(lay.offD == EighBigOffD(n) && "BigLayout::offD != EighBigOffD");
    EIGH_CHECK(lay.offE == EighBigOffE(n) && "BigLayout::offE != EighBigOffE");
    EIGH_CHECK(lay.offTau == EighBigOffTau(n) && "BigLayout::offTau != EighBigOffTau");
    EIGH_CHECK(lay.offSmall == EighBigOffSmall(n) && "BigLayout::offSmall != EighBigOffSmall");
    EIGH_CHECK(lay.offTpN == EighBigOffTpN(n) && "BigLayout::offTpN != EighBigOffTpN");
    EIGH_CHECK(lay.offVpan == EighBigOffVpan(n) && "BigLayout::offVpan != EighBigOffVpan");
    EIGH_CHECK(eighb::EighBackTrWsFloats(n) == EighBigBtFloats(n) &&
               "EighBackTrWsFloats != EighBigBtFloats");
    EIGH_CHECK(eighb::EighDcWsFloats(n) == EighBigDcFloats(n) && "EighDcWsFloats != EighBigDcFloats");

    // --- UB：**本文件不申请任何 UB**（预算只剩 512 B，见 section 2 的说明）---
    TPipe pipe;

    // --- GEMM 句柄：Init 只调一次（CUBE_GLUE §3.2）---
    //   cubeTiling 兜底：真机由 host 的 matmul_tiling::MatmulApiTiling 填满；hostsim 的共享
    //   host_main.cpp（不许改）不做这一步 ⇒ cubeTiling 全 0 ⇒ EighGemm::Init 判定
    //   "没拿到可用 tiling"、ready=false、**每次 Mul 都直接 return 不计算**。
    //   所以这里补一份"形状正确"的最小 tiling（只填 Init 检查的字段与行列规模）。
    //   真机上 singleCoreM>0 ⇒ 不进这个分支，真机数字完全不受影响。
    AscendC::tiling::TCubeTiling ctFix = td.cubeTiling;
    if (ctFix.singleCoreM <= 0 || ctFix.singleCoreN <= 0 || ctFix.singleCoreK <= 0) {
        ctFix.singleCoreM = static_cast<int32_t>(n);
        ctFix.singleCoreN = static_cast<int32_t>(n);
        ctFix.singleCoreK = static_cast<int32_t>(n);
        ctFix.usedCoreNum = 1;
    }
    BigGemm gemm;
    gemm.Init(&ctFix, &pipe);

    const int64_t sliceFloats = EighBigSliceFloats(n);
    const int64_t shareOff    = EighBigShareOff(n);
    const int64_t dcFloats    = EighBigDcFloats(n);
    const int64_t btFloats    = EighBigBtFloats(n);

    for (int64_t b = blkIdx; b < batch; b += blkNum) {
        __gm__ float* const arena = wsUser + (b % blkNum) * sliceFloats;
        // ★ 零拷贝：D&C 输出 Qt 与回代输入输出 X 是同一块 = 用户输出 V 的第 b 片。
        __gm__ float* const Qg = Vall + b * n * n;

        // ---- 阶段 0：输入片 -> 满对称阵（sytrd 的工作矩阵）----
        {
            GlobalTensor<float> gSrc;
            gSrc.SetGlobalBuffer(Aall + b * n * n, n * n);
            FillSymFromTriangle(gSrc, arena, lay.offA, n, uplo);
            PipeBarrier<PIPE_ALL>();      // 标量写完 -> 后面的 DMA/cube 才看得见
        }

        // ---- 阶段 1/2/3：sytrd -> D&C -> 回代（严格串行，同 block 内无并发）----
        __gm__ float* dG = arena + lay.offD;      // [out] 升序 λ（D&C 就地覆盖）
        {
            eighb::SytrdBuffers bf;
            bf.BindAll(arena, lay);
            eighb::SytrdBlocked(gemm, bf, n, EIGH_BIG_BS, /*doC8=*/true);

            // 阶段 2：Cuppen D&C，入 d/e，出升序 λ（就地）与 Qt（直接落进用户 V 片）
            eighb::EighTridiagEig(gemm, bf.d.base, bf.e.base, Qg,
                                  arena + shareOff, dcFloats, n, /*m0=*/2);

            // 阶段 3：X = Qsytrd @ Qt（就地，Qt 被 X 覆盖）；Tp 直接从 sytrd 的 offTp 吃
            eighb::EighBackTransformTp</*BtAcc=*/false>(gemm, bf.V.base, bf.tau.base,
                                                        arena + lay.offTp, Qg,
                                                        arena + shareOff, btFloats, n,
                                                        /*canonSign=*/true);
        }

        // ---- 输出 λ：唯一残留的标量 GM（n 个读 + n 个写；n=256 ≈ 7.4 µs）----
        {
            GlobalTensor<float> gS;
            GlobalTensor<float> gDin;
            gS.SetGlobalBuffer(Wall + b * n, n);
            gDin.SetGlobalBuffer(dG, n);
            for (int64_t i = 0; i < n; ++i) { gS.SetValue(i, gDin.GetValue(i)); }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 5. 角色划分：AIC / AIV
// ---------------------------------------------------------------------------
// 现状（如实记在 NOTE.md 里，不要当它已经做好了）：
//   * 三个模块的 gemm.Mul 目前**没有任何跨核握手**（EighGemm::Mul 只做
//     SetSingleShape/SetOrgShape/SetTensorA/B/IterateAll）。契约 §1 说握手应该封装在
//     EighGemm 里 —— 那件事属于 sytrd 所有者，不在接线层。
//   * ★ 本文件**故意不引入任何跨核原语**（不用 CrossCoreSetFlag/WaitFlag、更不用 SyncAll）。
//     实测教训：SyncAll 在真机让 12 个用例全挂；而 12/12 的上云基线（w517 impl_kind2）
//     的 AIC 分支只有一句 `if ASCEND_IS_AIC { return; }`，一个 flag 都没有。
//     ⇒ 新路径与基线**逐字同形**：AIC 立即早退，全部工作（含 cube 的 gemm.Mul）都在 AIV。
//     这不会新增任何设备侧行为，也保证本地 hostsim 把这唯一的角色分支真的编译/执行到
//     （ASCEND_IS_AIC 在替身里恒 false ⇒ 跑的是 AIV 支）。
//   * 未验证项（必须报给主控，不许当成已完成）：**真机是否允许由 AIV 侧发起 cube 的
//     MatmulImpl**。若不允许，需要 EighGemm 内部逐次握手（所有者的事），本层只负责在
//     那一刻把上面这句换成同一句 RunBigSlices(...)（2 行改动）。
// 注意：ASCEND_IS_AIC / ASCEND_IS_AIV 不是表达式，只能写 `if <MACRO> { ... }`（CUBE_GLUE §10.1）。
template <typename TilingT>
__aicore__ inline void RunBigPath(const TilingT& td, GM_ADDR Agm, GM_ADDR wGm, GM_ADDR Vgm,
                                  GM_ADDR wsGm) {
    if ASCEND_IS_AIC {
        return;                       // 与 12/12 基线逐字同形：AIC 什么都不做
    }
    RunBigSlices<TilingT>(td, Agm, wGm, Vgm, wsGm);
}

}  // namespace eighbigwire
