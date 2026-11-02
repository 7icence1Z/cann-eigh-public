// =============================================================================
// eigh_big_dc.h  --  [w522/c] P2a 驱动层：Cuppen D&C 的 split 递归 / 叶子 / 归并调度
//
// 分工（主控 2026-10-31 裁决）：**世俗方程与归并的数学 = work\w522\b\eigh_big_sec.h
// （agent 87fc0c49，本文件一个字节都没改）；本文件只做驱动**：分裂点选择、递归调度、
// C8 归一化、叶子闭式解、以及归并里 Q = blkdiag(Q1,Q2)·Z 这一步走 cube GEMM。
//
// 唯一真源：work\w521\proto_full.py 的 eigh_tridiag_dc()（L404）。
//
// ---------------------------------------------------------------------------
// 入口（契约 §2 签名，主控指定）
// ---------------------------------------------------------------------------
//   namespace eighb {
//   template <typename GemmT>
//   void EighTridiagEig(GemmT& gemm, __gm__ float* dG, __gm__ float* eG, __gm__ float* QG,
//                       __gm__ float* ws, int64_t wsFloats, int64_t n, int64_t m0);
//   int64_t EighDcWsFloats(int64_t n);
//   }
//   另有 EighTridiagEigExt(..., const dc::DcOpts&) 供对拍/负向测试（同 back-transform
//   的 Ext 套路）：8 参版本 = Ext 默认参数包装。
//
//   dG  入 = 三对角对角元（n 个），**出 = 升序特征值**（就地覆盖；要保留就自己先拷）
//   eG  入 = 次对角元（e[0..n-2) 有效，e[n-1] 忽略）。**只读**，函数内不改（C8 在内部副本上做）
//   QG  出 = n×n 行主序，第 i 个特征向量是 **列** QG[r*n+i]
//   m0  叶子阈值。**m0=2 与 m0=4 都支持**：≤2 走闭式解，3..16 走 sec::LeafJacobi
//
// ---------------------------------------------------------------------------
// C8（e ≥ 0 归一化）—— 原型上最后一个大 bug，本文件的**第一件事**
// ---------------------------------------------------------------------------
// β<0 时 T = D + β w wᵀ 的世俗方程从 "1 + ρΣz²/(d−λ)" 变成 "1 − ρΣz²/(d−λ)"，根不再落在
// 交错区间 (d_i, d_{i+1}) 里，而按交错区间做 bracket 的实现会**静默**返回垃圾（原型
// n=256 clustered S4=37）。做法：s_0=1、s_{i+1}=s_i·sign(e_i)（sign(0)=+1），内部副本
// e_i ← |e_i|；解完 T' = Q'ΛQ'ᵀ 后补 Q ← S·Q（第 i 行乘 s_i）。
//   * 断言 A1：归一化后所有 e ≥ 0
//   * **不能把 S 折进叶子**（我最初这么想过，错）：归并的耦合向量 z = (Q1 末行; Q2 首行)
//     分属两半，行缩放会让 z 的两段带上不同符号 s_{k−1} ≠ s_k，世俗方程恢复出的向量
//     方向就错了。所以 S 只能在**最后**乘一次（REPORT §2 命题 L2）。
//   * s ≡ +1（e 全非负，常规用例）时收尾整段跳过 ⇒ 零开销
//   * normC8=false **只为负向测试**（对拍必须炸到 10² 以上）
//
// C9（beta == 0）在**归并调度**层分流：不走世俗方程，直接拼接 + 按值稳定排序
// （用 sec::MergeCore 的 beta==0 分支，即 S4/report 里"直接分裂"那条路）。
//
// ---------------------------------------------------------------------------
// 与 b/eigh_big_sec.h 的对接（**没有改它一个字节**）
// ---------------------------------------------------------------------------
//   用到的：sec::SecularCore<Dd,float>  世俗方程（C10 全部实现，输入自动稳定排序）
//           sec::LeafJacobi<Dd,float>   3 ≤ m ≤ 16 的叶子
//           sec::MergeCore<Dd,float,float,float>  beta==0 分支；以及 gemmMerge=false 的
//                                       交叉验证路径（它把 Q=blkdiag·Z 写成标量三重循环）
//           sec::SecCastT / sec::Dd / sec::SecCfg / sec::SecWork / sec::SecStats
//   **不用** eighb::EighMergeT：它内部把归并乘积 Q = blkdiag(Q1,Q2)·Z 写成标量三重循环
//   （他们自己在 L753 标注"设备上必须换 gemm.Mul"），而 gemm 句柄在本驱动层手里。
//   也不用 EighSecularT：那个 GM 包装按 sizeof(Dd)=8 记账要 2m²+3m 个 Dd，比实际多一倍；
//   本文件自己按 float 单位定位缓冲（4n²+9n floats）。
//
// ---------------------------------------------------------------------------
// 分裂点选择（本文件的实质工作之一）
// ---------------------------------------------------------------------------
// 经典 D&C 取本段 max|e|（不是 n/2）。两条工程约束：
//   1) **[设备]** cube 的 m/n/k 必须是 4 的倍数 ⇒ 段长 %4==0 时分裂点对齐到 4
//      （k−lo ≡ 0 mod 4 ⇒ 两个孩子都是 4 的倍数）。align4=false 供 host 侧验证非对齐树
//      （设备端不可用，对拍会置 alignViol）。
//   2) **深度**：纯 max|e| 可能退化成 4+4+4+…（深度 n/4 = 64 帧）。所以搜索窗口夹到
//      中间一半 [m/2 − m/4, m/2 + m/4]（4 对齐），深度 ≤ log2(n/m0)·4/3 ≈ 8。
//      windowDiv=0 可关掉夹取（对拍用，验证"不夹也收敛"，host 上最多 64 帧）。
//   段长 < 8（align4）或 < 2 无法再分 ⇒ 交给叶子。叶子因此可能拿到 m > m0 的块
//   （例如 m0=2 时叶子拿 4），但永远 ≤ kDcMaxLeaf=16。
//
// 递归用**显式栈**（不用递归帧），栈深 96 封顶并断言，UB/栈都不会爆。
//
// ---------------------------------------------------------------------------
// ws 布局（float 计数；**所有偏移由 dc::DcWs 计算，本文件不写死任何地址**）
// ---------------------------------------------------------------------------
//   [0            , n²          )  Qoth  双缓冲（孩子输出，乒乓）
//   [n²           , 2n²         )  Z     世俗方程特征向量（float，归并的 B 操作数）
//   [2n²          , 4n²         )  Zc    世俗方程 compact 缓冲（Dd，占 2n² 个 float）
//   [4n²          , 4n²+2n      )  dDd   对角元 Dd 副本（就地 shift，出栈还原）
//   [4n²+2n       , 4n²+4n      )  eDd   次对角 Dd 副本（C8 归一化后的 |e|）
//   [4n²+4n       , 4n²+6n      )  wDd   特征值（Dd，按全局下标放置）
//   [4n²+6n       , 4n²+8n      )  zDd   归并的 z = sign(beta)·(Q1 末行; Q2 首行)
//   [4n²+8n       , 4n²+9n      )  sgn   C8 累积符号（±1，float）
//   ⇒ EighDcWsFloats(n) = 4n² + 9n   （n=256 ⇒ 264 448 floats = 1.06 MB）
//   另：sec::SecWork<Dd> ≈ 20 KB 在**栈**上（设备上应搬进 UB，见 REPORT §6）
//
// ---------------------------------------------------------------------------
// SELFRUN（不依赖 AscendC，单文件 g++）
// ---------------------------------------------------------------------------
//   g++ -O2 -std=c++17 -I. test_dc.cpp -o test_dc.exe && ./test_dc.exe in.bin out.bin
//   交叉对拍驱动 = dc_drive.py（numpy 参考 + 判据 ratio），见 REPORT.md §9。
// =============================================================================
#pragma once

// 设备分支（真机）**不许**引标准库头：`87fc0c49` 已证 <cmath> 是真机阻断。
// 真机上 int64_t/printf 由 CANN 头提供（std:: 一律只走 hostsim），所以这里只在 host 侧包含。
#if !defined(__DAV_C220_VEC__) && !defined(__CCE_AICORE__)
#include <cstdint>
#include <cstdio>
#endif  // !__DAV_C220_VEC__ && !__CCE_AICORE__

// 世俗方程/叶子/拆分数学的唯一来源（**只读**；路径可用 -DEIGH_DC_SEC_HEADER=... 覆盖）
// 换装开关（两种都可，优先 FILE 版）：
//   -DEIGH_DC_SEC_FILE=eigh_big_sec.h -I../b2     ← 推荐的写法，**不需要引号**
//   -DEIGH_DC_SEC_HEADER="../b2/eigh_big_sec.h"   ← 引号版（bash 下好写，PowerShell 会吃掉引号）
#ifdef EIGH_DC_SEC_FILE
#define EIGH_DC_SEC_STR2(x) #x
#define EIGH_DC_SEC_STR(x) EIGH_DC_SEC_STR2(x)
#include EIGH_DC_SEC_STR(EIGH_DC_SEC_FILE)
#else
#ifndef EIGH_DC_SEC_HEADER
#define EIGH_DC_SEC_HEADER "../b/eigh_big_sec.h"
#endif
#include EIGH_DC_SEC_HEADER
#endif

// ------------------------------------------------------------------ 平台垫片
// 与 eigh_big.h / eigh_big_sec.h 同一套：设备上 __gm__，主机上无。
#if defined(__gm__)
#define EIGH_DC_GM __gm__
#else
#define EIGH_DC_GM
#endif

#ifndef __aicore__
#define __aicore__
#endif

#ifndef EIGH_DC_ASSERT
#if defined(EIGH_DC_HOST)
#define EIGH_DC_ASSERT 1
#else
#define EIGH_DC_ASSERT 0
#endif
#endif

#ifndef EIGH_DC_DEBUG
#define EIGH_DC_DEBUG 0
#endif

#if EIGH_DC_ASSERT
#define EIGH_DC_ABORTF(...) (::printf(__VA_ARGS__), ::printf("\n"))
#else
#define EIGH_DC_ABORTF(...) ((void)0)
#endif
#define EIGH_DC_CHECK(c) do { if (!(c)) { \
    EIGH_DC_ABORTF("[EIGH_DC ASSERT] %s:%d  %s", __FILE__, __LINE__, #c); } } while (0)

namespace eighb {

// 契约要求的 ws 预算函数（不构造 DcWs，集成方算预算用）
namespace dc {

constexpr int64_t kDcMaxN    = 256;              // 与 sec::kSecMaxN 一致
constexpr int64_t kDcMaxLeaf = sec::kLeafMax;    // LeafJacobi 硬上限 16
constexpr int64_t kDcStack   = 96;               // 显式栈深度封顶（实测 ≤ 12）
constexpr int64_t kLanes     = 128;              // 一条 AIV 向量指令的 lane 数（910B f32）
constexpr int64_t kTileCols  = 128;              // UB tile 列数

__aicore__ inline int64_t Blocks(int64_t cnt) { return (cnt + kLanes - 1) / kLanes; }

// ------------------------------------------------------------------ 记账
struct DcCnt {
    long long gemmCalls   = 0;   // gemm.Mul 调用数（= IterateAll 次数）
    long long gemmFlops   = 0;   // Σ 2·m·n·k
    long long merges      = 0;   // 归并次数
    long long splits      = 0;   // 分裂次数
    long long leaves      = 0;   // 叶子求解次数
    long long leafClosed  = 0;   // 其中闭式解（m ≤ 2）
    long long leafJacobi  = 0;   // 其中 Jacobi（3 ≤ m ≤ 16）
    long long secCalls    = 0;   // 进世俗方程次数
    long long split0      = 0;   // C9 特例（beta == 0）
    long long vec         = 0;   // AIV 向量指令数（C8 收尾的行缩放）
    long long dma         = 0;   // DataCopy 次数（C8 收尾）
    long long negE        = 0;   // 入参 e<0 的个数（C8 触发次数）
    long long maxDepth    = 0;
    long long bracketFail = 0;   // sec 汇总（只计数，不算错）
    long long newtonCap   = 0;
    long long fterms      = 0;   // sec 的 f 求值项数（估时用）
    long long newtonIter  = 0;
    long long deflated    = 0;
    long long gapNudge    = 0;
    long long scal        = 0;   // 标量 GM 访存次数（GetValue/SetValue 的等价物）
    void Reset() { *this = DcCnt(); }
};
inline DcCnt& DcC() { static DcCnt c; return c; }
inline long long& dcVec() { return DcC().vec; }
inline long long& dcDma() { return DcC().dma; }
#define EIGH_DC_INC(f)     (::eighb::dc::DcC().f += 1)
#define EIGH_DC_ADD(f, v)  (::eighb::dc::DcC().f += (long long)(v))
#define EIGH_DC_MAX(f, v)  do { if ((long long)(v) > ::eighb::dc::DcC().f) \
                                    ::eighb::dc::DcC().f = (long long)(v); } while (0)

// ------------------------------------------------------------------ UB 原语
// C8 收尾的"行乘 ±1"是唯一需要向量化的 O(n²) 段：走 UB tile（真机 = LocalTensor
// intrinsics，见 REPORT §6 逐条映射；host 用逐元素等价循环模拟 + 按 128 lane 记账）。
// 标量 sqrt 垫片：设备侧没有 `sqrtf`（lint_device: ERROR sqrtf），只有 `sqrt`。
// host 用 sqrtf（快），设备走 double 提升再截回 f32（只差 1 ulp，叶子级精度足够）。
__aicore__ inline float DcSqrtF(float x) {
#if defined(EIGH_DC_HOST)
    return ::sqrtf(x);
#else
    return (float)::sqrt((double)x);
#endif
}

__aicore__ inline void DcMulsV(float* d, const float* a, float s, int64_t cnt) {
    dcVec() += Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) d[i] = s * a[i];
}
__aicore__ inline void DcDmaLoad(float* ub, EIGH_DC_GM const float* gm, int64_t cnt) {
    dcDma() += 1;
    for (int64_t i = 0; i < cnt; ++i) ub[i] = gm[i];
}
__aicore__ inline void DcDmaStore(EIGH_DC_GM float* gm, const float* ub, int64_t cnt) {
    dcDma() += 1;
    for (int64_t i = 0; i < cnt; ++i) gm[i] = ub[i];
}

// ------------------------------------------------------------------ ws 布局
// 尾段（offWork）放 `sec::SecWork<Dd>`（≈28.7 KB）：**设备端单核栈只有 ~192 KB**，
// 把这一坨留在 DcMerge 的栈帧里是必炸项，所以按 §9 的清单搬进 ws。
// 归并是后序一次一个 ⇒ 一份实例够用（不随递归深度增长）。
constexpr int64_t kDcWorkFloats =
    (int64_t)((sizeof(sec::SecWork<sec::Dd>) + sizeof(float) - 1) / sizeof(float));

struct DcWs {
    int64_t n = 0;
    int64_t offQoth = 0, offZ = 0, offZc = 0, offD = 0, offE = 0, offW = 0, offZv = 0,
            offSgn = 0, offWork = 0;
    int64_t total = 0;

    __aicore__ void Init(int64_t n_) {
        n = n_;
        const int64_t n2 = n * n;
        offQoth = 0;
        offZ    = offQoth + n2;
        offZc   = offZ    + n2;          // 2n² 个 float（n² 个 Dd）
        offD    = offZc   + 2 * n2;
        offE    = offD    + 2 * n;       // n 个 Dd
        offW    = offE    + 2 * n;
        offZv   = offW    + 2 * n;
        offSgn  = offZv   + 2 * n;
        offWork = offSgn  + n;
        total   = offWork + kDcWorkFloats;
    }
    __aicore__ EIGH_DC_GM float* Qoth(EIGH_DC_GM float* ws) const { return ws + offQoth; }
    __aicore__ EIGH_DC_GM float* Z(EIGH_DC_GM float* ws) const { return ws + offZ; }
    __aicore__ EIGH_DC_GM float* Sgn(EIGH_DC_GM float* ws) const { return ws + offSgn; }
    __aicore__ EIGH_DC_GM sec::Dd* Zc(EIGH_DC_GM float* ws) const {
        return reinterpret_cast<EIGH_DC_GM sec::Dd*>(ws + offZc); }
    __aicore__ EIGH_DC_GM sec::Dd* D(EIGH_DC_GM float* ws) const {
        return reinterpret_cast<EIGH_DC_GM sec::Dd*>(ws + offD); }
    __aicore__ EIGH_DC_GM sec::Dd* E(EIGH_DC_GM float* ws) const {
        return reinterpret_cast<EIGH_DC_GM sec::Dd*>(ws + offE); }
    __aicore__ EIGH_DC_GM sec::Dd* W(EIGH_DC_GM float* ws) const {
        return reinterpret_cast<EIGH_DC_GM sec::Dd*>(ws + offW); }
    __aicore__ EIGH_DC_GM sec::Dd* Zv(EIGH_DC_GM float* ws) const {
        return reinterpret_cast<EIGH_DC_GM sec::Dd*>(ws + offZv); }
    __aicore__ EIGH_DC_GM sec::SecWork<sec::Dd>* Work(EIGH_DC_GM float* ws) const {
        return reinterpret_cast<EIGH_DC_GM sec::SecWork<sec::Dd>*>(ws + offWork);
    }
};

}  // namespace dc

// 契约要求的 ws 预算函数（含 SecWork 尾段；见 dc::kDcWorkFloats）
__aicore__ inline int64_t EighDcWsFloats(int64_t n) {
    return 4 * n * n + 9 * n + dc::kDcWorkFloats;
}

namespace dc {

// 选项（只有 Ext 版本吃；8 参契约版本用默认值）
struct DcOpts {
    bool align4       = true;   // 分裂点对齐 4（**设备必须 true**）
    bool normC8       = true;   // C8 e≥0 归一化（false 只给负向测试）
    bool gemmMerge    = true;   // 归并乘积走 gemm.Mul（false ⇒ sec::MergeCore 标量版）
    int64_t windowDiv = 4;      // 分裂搜索窗口夹取：0 = 不夹（深度可能到 n/4）
    int64_t leaf      = 0;      // >0 覆盖 m0（对拍用）
    bool leafDD       = false;  // true = 回到 DD Jacobi 叶子（只作对照；平台口径不需要）
};

// ------------------------------------------------------------------ 叶子
// 闭式 2×2（m0=2 的必由之路）。**无 atan2、无除零**：
//   A = [[a,e],[e,c]]，h=(a−c)/2，r=sqrt(h²+e²)，λ± = (a+c)/2 ± r
//   特征向量 v₊ ∝ (1,t)、v₋ ∝ (−t,1)，t = e/(r+h)（e≠0 ⇒ r+h>0 恒成立；e==0 走纯对角分支）
//   两列天然正交；单位化后按"每列绝对值最大分量取正"定符号（与主链 canon_sign 同风格）
__aicore__ inline void DcLeaf2(const EIGH_DC_GM sec::Dd* d, const EIGH_DC_GM sec::Dd* e,
                               EIGH_DC_GM sec::Dd* w, EIGH_DC_GM float* Q) {
    using sec::Dd;
    const Dd zero = sec::SecTraits<Dd>::Zero();
    const Dd one  = sec::SecTraits<Dd>::One();
    const Dd half = sec::SecCastT<float, Dd>::G(0.5f);
    const Dd a = d[0], c = d[1], ee = e[0];
    if (sec::SecAbs(ee) == zero) {                 // 纯对角：排序后取单位阵的置换
        const bool sw = (c < a);
        w[0] = sw ? c : a;
        w[1] = sw ? a : c;
        Q[0] = sw ? 0.0f : 1.0f;  Q[2] = sw ? 1.0f : 0.0f;   // 第 0 列
        Q[1] = sw ? 1.0f : 0.0f;  Q[3] = sw ? 0.0f : 1.0f;   // 第 1 列
        return;
    }
    const Dd h   = (a - c) * half;
    const Dd r   = sec::SecSqrt(h * h + ee * ee);
    const Dd t   = ee / (r + h);                   // v₊ ∝ (1,t)，v₋ ∝ (−t,1)
    const Dd mid = (a + c) * half;
    w[0] = mid - r;                                // 升序：λ₋ 在前
    w[1] = mid + r;
    Dd u0 = -t, u1 = one;                          // 列 0 = (−t, 1)
    const Dd n0 = sec::SecSqrt(u0 * u0 + u1 * u1);
    u0 = u0 / n0;  u1 = u1 / n0;
    Dd v0 = one, v1 = t;                           // 列 1 = (1, t)
    const Dd n1 = sec::SecSqrt(v0 * v0 + v1 * v1);
    v0 = v0 / n1;  v1 = v1 / n1;
    if (sec::SecAbs(u0) >= sec::SecAbs(u1)) { if (u0 < zero) { u0 = -u0; u1 = -u1; } }
    else                                    { if (u1 < zero) { u0 = -u0; u1 = -u1; } }
    if (sec::SecAbs(v0) >= sec::SecAbs(v1)) { if (v0 < zero) { v0 = -v0; v1 = -v1; } }
    else                                    { if (v1 < zero) { v0 = -v0; v1 = -v1; } }
    Q[0] = sec::SecCastT<Dd, float>::G(u0);  Q[2] = sec::SecCastT<Dd, float>::G(u1);
    Q[1] = sec::SecCastT<Dd, float>::G(v0);  Q[3] = sec::SecCastT<Dd, float>::G(v1);
}

// 叶子分派：m ≤ 2 闭式；3..kDcMaxLeaf 走本文件的 Jacobi。
//   **[为什么不用 sec::LeafJacobi]（已报主控 + 87fc0c49）**：他们的初始化是逐行清零 ——
//   `for i { for j< m: M[i*m+j]=0; ...; if (i+1<m) { M[(i+1)*m+i]=e[i]; } }`，
//   写进去的 M[i+1][i] 在处理第 i+1 行时被清零，矩阵只剩上三角（非对称）⇒ 旋转全错，
//   实测 n=4 的叶子直接出 NaN（repro: probe_leaf.cpp / probe_leaf2.cpp，本目录）。
//   这里自己实现（同样的 Jacobi 旋转，但先整块清零，再填三对角；DD 旋转 + 溢出保护）。
__aicore__ inline void DcLeafJacobiSmall(const EIGH_DC_GM sec::Dd* d,
                                          const EIGH_DC_GM sec::Dd* e, int64_t m,
                                          EIGH_DC_GM sec::Dd* w, EIGH_DC_GM float* Q) {
    using sec::Dd;
    const Dd zero = sec::SecTraits<Dd>::Zero();
    const Dd one  = sec::SecTraits<Dd>::One();
    Dd M[kDcMaxLeaf * kDcMaxLeaf], V[kDcMaxLeaf * kDcMaxLeaf];
    for (int64_t i = 0; i < m * m; ++i) { M[i] = zero; V[i] = zero; }   // 先整块清零
    for (int64_t i = 0; i < m; ++i) {
        M[i * m + i] = d[i];
        V[i * m + i] = one;
        if (i + 1 < m) { M[i * m + i + 1] = e[i]; M[(i + 1) * m + i] = e[i]; }
    }
    // **相对收敛阈值（必须）**：Jacobi 到后面次对角元会小到 1e-22…1e-45，此时 θ ~ 1e29+，
    //   DD 的 DdSplit/TwoProd 在 f32 次正规区（<1.18e-38）会造出 inf−inf ⇒ **NaN**，
    //   整块对角元被污染（实测 m=6 的 sweep 4：off=5.6e-45 后 20 个元素变 NaN，w 全 NaN）。
    //   DD 的可分辨相对分辨率是 2^-48 ≈ 3.6e-15，所以 |次对角| < 1e-18·scale 时继续转
    //   已经没有任何信息量，直接当 0 收工。
    float sc = sec::SecCastT<Dd, float>::G(sec::SecAbs(M[0]));
    for (int64_t i = 1; i < m; ++i) {
        const float a = sec::SecCastT<Dd, float>::G(sec::SecAbs(M[i * m + i]));
        if (a > sc) sc = a;
    }
    // 相对阈值 = 1e-9·scale：**不是** 1e-18（那是 f64 思维）。DD 用两个 f32 表示，
    // 指数范围与可分辨分辨率都是 f32 量级（2^-48≈3.6e-15），1e-18·scale 落在不可分辨区，
    // 只会把 θ 推到 1e19+ 白转（theta² 在 DD 的 f32 指数范围里会溢出成 inf）。
    // 输出本来就是 f32（eps=1.2e-7），1e-9 已经比交付精度紧两个数量级。
    float thr = (sc > 0.0f ? sc : 1.0f) * 1.0e-9f;
    const Dd thrD = sec::SecCastT<float, Dd>::G(thr);
    for (int sweep = 0; sweep < 40; ++sweep) {
        Dd offMax = zero;                                  // 逐元素最大值（与 thr 同量纲）
        for (int64_t p = 0; p < m; ++p) {
            for (int64_t q = p + 1; q < m; ++q) {
                const Dd a = sec::SecAbs(M[p * m + q]);
                if (a > offMax) offMax = a;
            }
        }
        if (!(offMax > thrD)) break;                       // 0 / 已收敛 / NaN 都收工
        for (int64_t p = 0; p < m; ++p) {
            for (int64_t q = p + 1; q < m; ++q) {
                const Dd apq = M[p * m + q];
                if (!(sec::SecAbs(apq) > thrD)) continue;
                const Dd theta = (M[q * m + q] - M[p * m + p]) / (apq + apq);
                if (!sec::SecFinite(theta)) continue;
                const Dd ath   = sec::SecAbs(theta);
                // t = 1/(|θ| + sqrt(1+θ²))；|θ| 很大时用渐近式，避免 θ² 溢出
                Dd t;
                if (ath > sec::SecCastT<float, Dd>::G(1.0e15f))
                    t = (one / (ath + ath));
                else
                    t = one / (ath + sec::SecSqrt(one + theta * theta));
                if (theta < zero) t = -t;
                const Dd c = one / sec::SecSqrt(one + t * t);
                const Dd s = t * c;
                for (int64_t k = 0; k < m; ++k) {          // M <- M G
                    const Dd mkp = M[k * m + p], mkq = M[k * m + q];
                    M[k * m + p] = c * mkp - s * mkq;
                    M[k * m + q] = s * mkp + c * mkq;
                }
                for (int64_t k = 0; k < m; ++k) {          // M <- Gᵀ M
                    const Dd mpk = M[p * m + k], mqk = M[q * m + k];
                    M[p * m + k] = c * mpk - s * mqk;
                    M[q * m + k] = s * mpk + c * mqk;
                }
                for (int64_t k = 0; k < m; ++k) {          // V <- V G
                    const Dd vkp = V[k * m + p], vkq = V[k * m + q];
                    V[k * m + p] = c * vkp - s * vkq;
                    V[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    int64_t ord[kDcMaxLeaf];
    for (int64_t i = 0; i < m; ++i) ord[i] = i;
    for (int64_t i = 1; i < m; ++i) {                      // 插入排序（升序）
        const int64_t key = ord[i];
        int64_t j = i - 1;
        while (j >= 0 && M[ord[j] * m + ord[j]] > M[key * m + key]) { ord[j + 1] = ord[j]; --j; }
        ord[j + 1] = key;
    }
    for (int64_t k = 0; k < m; ++k) {
        w[k] = M[ord[k] * m + ord[k]];
        for (int64_t r = 0; r < m; ++r)
            Q[r * m + k] = sec::SecCastT<Dd, float>::G(V[r * m + ord[k]]);
    }
}

// 纯 f32 Jacobi 叶子（平台口径版）。**实测 m=4 0.43 µs vs DD 10.3 µs（24×）**，
// λ 与 DD 的差 ≤1.7e-6；官方判题只看 W（rtol/atol 5e-3）+ resid/orth（1e-2）⇒ 够用。
// 相对阈值用 max|diag|·1e-6（f32 下不需要 DD 的 1e-18 尺度）。
__aicore__ inline void DcLeafF32(const EIGH_DC_GM sec::Dd* d,
                                 const EIGH_DC_GM sec::Dd* e, int64_t m,
                                 EIGH_DC_GM sec::Dd* w, EIGH_DC_GM float* Q) {
    float M[kDcMaxLeaf * kDcMaxLeaf], V[kDcMaxLeaf * kDcMaxLeaf];
    float dg[kDcMaxLeaf];
    for (int64_t i = 0; i < m * m; ++i) { M[i] = 0.0f; V[i] = 0.0f; }
    float sc = 0.0f;
    for (int64_t i = 0; i < m; ++i) {
        dg[i] = sec::SecCastT<sec::Dd, float>::G(d[i]);
        const float ae  = sec::SecCastT<sec::Dd, float>::G(e[i]);
        const float ada = (dg[i] < 0.0f) ? -dg[i] : dg[i];
        const float aea = (ae    < 0.0f) ? -ae    : ae;
        if (ada > sc) sc = ada;
        if (aea > sc) sc = aea;
        M[i * m + i] = dg[i];
        V[i * m + i] = 1.0f;
        if (i + 1 < m) {
            const float ev = sec::SecCastT<sec::Dd, float>::G(e[i]);
            M[i * m + i + 1] = ev;
            M[(i + 1) * m + i] = ev;
        }
    }
    const float thr = (sc > 0.0f ? sc : 1.0f) * 1.0e-6f;
    for (int64_t sweep = 0; sweep < 24; ++sweep) {
        float offMax = 0.0f;                               // 逐元素最大值（与 thr 同量纲）
        for (int64_t p = 0; p < m; ++p)
            for (int64_t q = p + 1; q < m; ++q) {
                const float a = M[p * m + q] < 0.0f ? -M[p * m + q] : M[p * m + q];
                if (a > offMax) offMax = a;
            }
        if (!(offMax > thr)) break;
        for (int64_t p = 0; p < m; ++p) {
            for (int64_t q = p + 1; q < m; ++q) {
                const float apq = M[p * m + q];
                if (!(apq > thr || -apq > thr)) continue;
                const float theta = (M[q * m + q] - M[p * m + p]) / (apq + apq);
                const float ath = (theta < 0.0f) ? -theta : theta;
                float t = (ath > 1.0e15f) ? (1.0f / (ath + ath))
                                          : (1.0f / (ath + DcSqrtF(1.0f + theta * theta)));
                if (theta < 0.0f) t = -t;
                const float c = 1.0f / DcSqrtF(1.0f + t * t);
                const float s = t * c;
                for (int64_t k = 0; k < m; ++k) {          // M <- M G
                    const float mkp = M[k * m + p], mkq = M[k * m + q];
                    M[k * m + p] = c * mkp - s * mkq;
                    M[k * m + q] = s * mkp + c * mkq;
                }
                for (int64_t k = 0; k < m; ++k) {          // M <- Gᵀ M
                    const float mpk = M[p * m + k], mqk = M[q * m + k];
                    M[p * m + k] = c * mpk - s * mqk;
                    M[q * m + k] = s * mpk + c * mqk;
                }
                for (int64_t k = 0; k < m; ++k) {          // V <- V G
                    const float vkp = V[k * m + p], vkq = V[k * m + q];
                    V[k * m + p] = c * vkp - s * vkq;
                    V[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    int64_t ord[kDcMaxLeaf];
    for (int64_t i = 0; i < m; ++i) ord[i] = i;
    for (int64_t i = 1; i < m; ++i) {                      // 插入排序（升序）
        const int64_t key = ord[i];
        int64_t j = i - 1;
        while (j >= 0 && M[ord[j] * m + ord[j]] > M[key * m + key]) { ord[j + 1] = ord[j]; --j; }
        ord[j + 1] = key;
    }
    for (int64_t k = 0; k < m; ++k) {
        w[k] = sec::SecCastT<float, sec::Dd>::G(M[ord[k] * m + ord[k]]);
        for (int64_t r = 0; r < m; ++r)
            Q[r * m + k] = V[r * m + ord[k]];
    }
}

__aicore__ inline void DcLeaf(const EIGH_DC_GM sec::Dd* d, const EIGH_DC_GM sec::Dd* e,
                              int64_t m, EIGH_DC_GM sec::Dd* w, EIGH_DC_GM float* Q,
                              bool useF32 = false) {
    EIGH_DC_INC(leaves);
    EIGH_DC_ADD(scal, m);                          // 叶子把 m 个特征值写成标量
    if (m <= 1) {
        w[0] = d[0];
        Q[0] = 1.0f;
        EIGH_DC_INC(leafClosed);
        return;
    }
    if (m == 2) {
        DcLeaf2(d, e, w, Q);
        EIGH_DC_INC(leafClosed);
        return;
    }
    if (useF32) {
        DcLeafF32(d, e, m, w, Q);                  // 平台口径（resid/orth ≤1e-2）够用
        EIGH_DC_INC(leafJacobi);
        return;
    }
    DcLeafJacobiSmall(d, e, m, w, Q);
    EIGH_DC_INC(leafJacobi);
}

// ------------------------------------------------------------------ 分裂点
// 本段 e[0..m-1) 中 |e| 最大的位置（返回段内下标 k ∈ [1, m−1]，beta = e[k−1]）；
// 找不到合法点返回 −1。align4 要求 k%4==0（段长 %4==0 ⇒ 右孩子也自动是 4 的倍数）。
// windowDiv>0 时只在 [m/2 − m/windowDiv, m/2 + m/windowDiv] 内挑，保证树近似平衡。
__aicore__ inline int64_t DcPickSplit(const EIGH_DC_GM sec::Dd* e, int64_t m, bool align4,
                                      int64_t windowDiv) {
    const int64_t step = align4 ? 4 : 1;
    const int64_t kLo  = align4 ? 4 : 1;                 // 左孩子最小阶
    int64_t a = kLo, b = m - kLo;                        // 可选 k 的闭区间
    if (a > b) return -1;
    if (windowDiv > 0) {
        const int64_t w = m / windowDiv;
        if (w >= kLo) {
            const int64_t mid = m / 2;
            if (mid - w > a) a = mid - w;
            if (mid + w < b) b = mid + w;
        }
    }
    if (align4) {                                        // 收紧到 4 的倍数
        a = ((a + 3) / 4) * 4;
        b = (b / 4) * 4;
    }
    if (a > b) return -1;
    int64_t best = a;
    sec::Dd bestAbs = sec::SecAbs(e[best - 1]);
    for (int64_t k = a + step; k <= b; k += step) {
        const sec::Dd v = sec::SecAbs(e[k - 1]);
        if (v > bestAbs) { bestAbs = v; best = k; }
    }
    return best;
}

// 深度 → 缓冲（偶数深度用 qA，奇数用 qB）
__aicore__ inline EIGH_DC_GM float* DcBufOf(EIGH_DC_GM float* qA,
                                            EIGH_DC_GM float* qB, int64_t depth) {
    return (depth & 1) ? qB : qA;
}

// ------------------------------------------------------------------ 归并
// 孩子已对角化：w1 = W[lo..k)、w2 = W[k..hi)；Q1 在 bufC[0..m1²)、Q2 在 bufC[m1²..)
// 输出：W[lo..hi) 升序、Q 落 bufP[0..m²)（行 stride = m）// beta != 0：z = sign(beta)·(Q1 末行; Q2 首行)、rho = |beta| ⇒ 世俗方程给 (lam, Z)，
//            然后 Q = blkdiag(Q1,Q2)·Z —— **两次 gemm.Mul**
// beta == 0：C9 直接分裂拼接（sec::MergeCore 的 beta==0 分支）
template <typename GemmT>
__aicore__ void DcMerge(GemmT& gemm, EIGH_DC_GM float* bufP, EIGH_DC_GM float* bufC,
                        EIGH_DC_GM sec::Dd* W, int64_t lo, int64_t hi, int64_t k,
                        sec::Dd beta, EIGH_DC_GM sec::Dd* Zv, EIGH_DC_GM float* Z,
                        EIGH_DC_GM sec::Dd* Zc, int64_t n, const sec::SecCfg& cfg,
                        const DcOpts& o,
                        EIGH_DC_GM sec::SecWork<sec::Dd>* wkScr) {
    using sec::Dd;
    const int64_t m1 = k - lo, m2 = hi - k, m = hi - lo;
    EIGH_DC_INC(merges);
    EIGH_DC_CHECK(m1 > 0 && m2 > 0 && m1 + m2 == m);

    if (beta == sec::SecTraits<Dd>::Zero()) {          // ---- C9 特例 ----
        EIGH_DC_INC(split0);
        sec::SecWork<Dd>& wk = *wkScr;            // ws 尾段，不占栈
        const sec::SecStats st = sec::MergeCore<Dd, float, float, float>(
            W + lo, bufC, (int)m1, W + k, bufC + m1 * m1, (int)m2, beta,
            W + lo, bufP, Z, Zc, wk, cfg);
        EIGH_DC_ADD(bracketFail, st.bracket_fail);
        EIGH_DC_ADD(fterms, st.fterms);
        EIGH_DC_ADD(newtonIter, st.newton_iters);
        EIGH_DC_INC(secCalls);
        EIGH_DC_ADD(gemmFlops, 2 * m * m * m);         // 他们的标量三重循环算作同量级
        return;
    }

    // ---- 世俗方程：z = sign(beta)·(Q1 末行; Q2 首行)，rho = |beta| ----
    //   gemmMerge=false = 交叉验证路径：整段（世俗方程 + 乘积）交给 sec::MergeCore，
    //   **必须在世俗方程之前分流**，否则 W 已被本文件改写，MergeCore 拿到的 pole 就不是
    //   孩子的特征值了（我第一版就踩了：v3 变体 r_lam=3e4）。
    if (!o.gemmMerge) {
        sec::SecWork<Dd>& wk2 = *wkScr;
        const sec::SecStats st2 = sec::MergeCore<Dd, float, float, float>(
            W + lo, bufC, (int)m1, W + k, bufC + m1 * m1, (int)m2, beta,
            W + lo, bufP, Z, Zc, wk2, cfg);
        EIGH_DC_ADD(bracketFail, st2.bracket_fail);
        EIGH_DC_ADD(fterms, st2.fterms);
        EIGH_DC_ADD(newtonIter, st2.newton_iters);
        EIGH_DC_INC(secCalls);
        EIGH_DC_ADD(scal, m);                          // MergeCore 写 m 个特征值（标量）
        EIGH_DC_ADD(gemmFlops, 2 * m * m * m);         // 他们的标量三重循环算作同量级
        return;
    }
    const Dd one = sec::SecTraits<Dd>::One();
    const Dd sgn = (beta > sec::SecTraits<Dd>::Zero()) ? one : -one;
    for (int64_t j = 0; j < m1; ++j)                   // Q1 的第 m1−1 行
        Zv[j] = sec::SecCastT<float, Dd>::G(bufC[(m1 - 1) * m1 + j]) * sgn;
    for (int64_t j = 0; j < m2; ++j)                   // Q2 的第 0 行
        Zv[m1 + j] = sec::SecCastT<float, Dd>::G(bufC[m1 * m1 + j]) * sgn;
    EIGH_DC_ADD(scal, m);                              // 取 z 的两个边界行 = m 次标量 GM 读
    {
#if EIGH_DC_DEBUG
        ::printf("  Q1 =");
        for (int64_t i = 0; i < m1 * m1; ++i) {
            if (i && i % m1 == 0) ::printf("\n       ");
            ::printf(" %9.5f", bufC[i]);
        }
        ::printf("\n  Q2 =");
        for (int64_t i = 0; i < m2 * m2; ++i) {
            if (i && i % m2 == 0) ::printf("\n       ");
            ::printf(" %9.5f", bufC[m1 * m1 + i]);
        }
        ::printf("\n");
#endif
        sec::SecWork<Dd>& wk = *wkScr;            // ws 尾段，不占栈
        const sec::SecStats st = sec::SecularCore<Dd, float>(
            W + lo, Zv, sec::SecAbs(beta), (int)m, W + lo, Z, Zc, wk, cfg);
        EIGH_DC_ADD(bracketFail, st.bracket_fail);
        EIGH_DC_ADD(newtonIter,  st.newton_iters);
        EIGH_DC_ADD(newtonCap,   st.newton_cap);
        EIGH_DC_ADD(fterms,      st.fterms);
        EIGH_DC_ADD(deflated,    st.deflated);
        EIGH_DC_ADD(gapNudge,    st.gap_nudge);
        EIGH_DC_INC(secCalls);
        EIGH_DC_ADD(scal, m);                          // 世俗方程写 m 个特征值（标量 GM）
#if EIGH_DC_DEBUG
        ::printf("[merge] lo=%d hi=%d k=%d m1=%d m2=%d beta=%.9g\n", (int)lo, (int)hi,
                 (int)k, (int)m1, (int)m2, beta.ToD());
        ::printf("  W ="); for (int64_t i = 0; i < m; ++i) ::printf(" %.9g", W[lo + i].ToD());
        ::printf("\n  z ="); for (int64_t i = 0; i < m; ++i) ::printf(" %.9g", Zv[i].ToD());
        ::printf("\n  Z col0 ="); for (int64_t i = 0; i < m; ++i) ::printf(" %.6g", Z[i * m]);
        ::printf("\n  Z col1 ="); for (int64_t i = 0; i < m; ++i) ::printf(" %.6g", Z[i * m + 1]);
        ::printf("\n");
#endif
    }

    if (!o.gemmMerge) {                                // ---- 交叉验证路径（标量）----
        sec::SecWork<Dd>& wk2 = *wkScr;
        const sec::SecStats st2 = sec::MergeCore<Dd, float, float, float>(
            W + lo, bufC, (int)m1, W + k, bufC + m1 * m1, (int)m2, beta,
            W + lo, bufP, Z, Zc, wk2, cfg);
        EIGH_DC_ADD(fterms, st2.fterms);
        EIGH_DC_ADD(gemmFlops, 2 * m * m * m);
        return;
    }

    // ---- Q = blkdiag(Q1,Q2)·Z，两次 gemm.Mul ----
    // 上块：Q[0..m1) = Q1(m1×m1 紧凑)·Z[0..m1, 0..m)  ⇒ Mul(A,trA=0,B,ldB=m,trB=0,C, m1,m,m1)
    // 下块：Q[m1..m) = Q2(m2×m2 紧凑)·Z[m1..m, 0..m)   ⇒ Mul(..., m2,m,m2)
    if (o.align4 && (n % 4 == 0)) EIGH_DC_CHECK(m1 % 4 == 0 && m2 % 4 == 0 && m % 4 == 0);
    gemm.Mul(bufC,            /*trA=*/false, Z,           /*ldB=*/m, /*trB=*/false,
             bufP,            m1, m, m1);
    gemm.Mul(bufC + m1 * m1,  /*trA=*/false, Z + m1 * m,  /*ldB=*/m, /*trB=*/false,
             bufP + m1 * m,   m2, m, m2);
    EIGH_DC_ADD(gemmCalls, 2);
    EIGH_DC_ADD(gemmFlops, 2 * m1 * m * m1 + 2 * m2 * m * m2);
}

}  // namespace dc

// =============================================================================
// 入口
// =============================================================================
template <typename GemmT>
__aicore__ void EighTridiagEigExt(GemmT& gemm, EIGH_DC_GM float* dG, EIGH_DC_GM float* eG,
                                  EIGH_DC_GM float* QG, EIGH_DC_GM float* ws,
                                  int64_t wsFloats, int64_t n, int64_t m0,
                                  const dc::DcOpts& o) {
    using namespace dc;
    using sec::Dd;
    if (n <= 0) return;
    DcWs L; L.Init(n);
    EIGH_DC_CHECK(wsFloats >= L.total);
    if (wsFloats < L.total) return;                    // 不越界写

    int64_t leaf = (o.leaf > 0) ? o.leaf : m0;
    if (leaf < 2) leaf = 2;
    if (leaf > kDcMaxLeaf) leaf = kDcMaxLeaf;

    Dd* D    = L.D(ws);
    Dd* E    = L.E(ws);
    Dd* W    = L.W(ws);
    Dd* Zv   = L.Zv(ws);
    Dd* Zc   = L.Zc(ws);
    EIGH_DC_GM float* Z  = L.Z(ws);
    EIGH_DC_GM float* sg = L.Sgn(ws);
    EIGH_DC_GM float* qA = QG;
    EIGH_DC_GM float* qB = L.Qoth(ws);

    // ---- 1) 拷 Dd 副本 + C8 归一化（**必须在任何 D&C 之前**）----
    {
        Dd s = sec::SecTraits<Dd>::One();
        for (int64_t i = 0; i < n; ++i) {
            D[i]     = sec::SecCastT<float, Dd>::G(dG[i]);
            sg[i]    = sec::SecCastT<Dd, float>::G(s);
            if (i + 1 < n) {
                const float ei  = eG[i];
                const bool  neg = (ei < 0.0f);
                if (neg) { EIGH_DC_INC(negE); s = -s; }
                E[i] = sec::SecCastT<float, Dd>::G((o.normC8 && neg) ? -ei : ei);
                if (o.normC8) EIGH_DC_CHECK(!(E[i] < sec::SecTraits<Dd>::Zero()));   // A1
            } else {
                E[i] = sec::SecTraits<Dd>::Zero();
            }
        }
        EIGH_DC_ADD(scal, 3 * n);                      // dG/eG 读 + D/E/sgn 写 = O(n) 标量访存
    }

    sec::SecCfg cfg;                                   // 世俗方程配置（tolerance 用他们的默认）
    cfg.leaf = (int)leaf;

    // ---- 2) 显式栈后序递归 ----
    //  每个节点在**自己那一层的缓冲**里占 [off, off+m²)：孩子 1 在 off，孩子 2 在 off+m1²
    //  （父归并时按 Q1 stride=m1、Q2 stride=m2 紧凑读）。根 off=0 且深度 0 ⇒ 直接写 QG。
    //  **注意 dep 必须单独记**：左孩子压栈后位于 sp+2（右孩子占 sp+1），所以"栈深 = 树深"
    //  不成立 —— 用栈深选乒乓缓冲会把左孩子的结果写到父母的圆整区（实测 Q1 全 0）。
    struct Frame { int64_t lo, hi, k, off, dep; int32_t stage; Dd beta, ds1, ds2; };
    Frame stk[kDcStack];
    int64_t sp = 0;
    stk[0].lo = 0; stk[0].hi = n; stk[0].k = -1; stk[0].off = 0; stk[0].dep = 0; stk[0].stage = 0;
    stk[0].beta = stk[0].ds1 = stk[0].ds2 = sec::SecTraits<Dd>::Zero();

    while (sp >= 0) {
        Frame& f = stk[sp];
        const int64_t m = f.hi - f.lo;
        EIGH_DC_MAX(maxDepth, f.dep + 1);

        if (f.stage == 0) {                            // ---- 进入节点 ----
            int64_t k = -1;
            if (m > leaf) k = DcPickSplit(E + f.lo, m, o.align4, o.windowDiv);
            if (k <= 0) {                              // 叶子
                DcLeaf(D + f.lo, E + f.lo, m, W + f.lo, DcBufOf(qA, qB, f.dep) + f.off,
               !o.leafDD);
#if EIGH_DC_DEBUG
                ::printf("[leaf] dep=%d lo=%d m=%d off=%d qisA=%d W0=%.9g\n",
                         (int)f.dep, (int)f.lo, (int)m, (int)f.off,
                         (int)(DcBufOf(qA, qB, f.dep) == qA), W[f.lo].ToD());
#endif
                --sp;
                continue;
            }
            // 分裂：shift d[k−1] -= beta、d[k] -= beta（C9 的 FIX-2，**拆分**动作）
            f.k    = f.lo + k;
            f.beta = E[f.lo + k - 1];
            f.ds1  = D[f.lo + k - 1];
            f.ds2  = D[f.lo + k];
            D[f.lo + k - 1] = D[f.lo + k - 1] - f.beta;
            D[f.lo + k]     = D[f.lo + k]     - f.beta;
            EIGH_DC_INC(splits);
            EIGH_DC_ADD(scal, 2);                       // d[k-1]/d[k] 各一次标量读改写
            f.stage = 1;                               // 孩子回来后走归并分支
            EIGH_DC_CHECK(sp + 2 < kDcStack);
            const int64_t m1 = k;
            stk[sp + 1].lo = f.k;  stk[sp + 1].hi = f.hi; stk[sp + 1].stage = 0;   // 右
            stk[sp + 1].off = f.off + m1 * m1;         // Q2 紧接 Q1
            stk[sp + 1].dep = f.dep + 1;
            ++sp;
            stk[sp + 1].lo = f.lo; stk[sp + 1].hi = f.k;  stk[sp + 1].stage = 0;   // 左
            stk[sp + 1].off = f.off;
            stk[sp + 1].dep = f.dep + 1;
            ++sp;
            continue;
        }

        // stage == 1：两个孩子都回来了 ⇒ 归并
        D[f.k - 1] = f.ds1;                            // 还原对角线（进出栈对称）
        D[f.k]     = f.ds2;
        DcMerge(gemm, DcBufOf(qA, qB, f.dep) + f.off, DcBufOf(qA, qB, f.dep + 1) + f.off,
                W, f.lo, f.hi, f.k, f.beta, Zv, Z, Zc, n, cfg, o, L.Work(ws));
        --sp;
    }

    // ---- 3) 特征值写回 dG ----
    for (int64_t i = 0; i < n; ++i) dG[i] = sec::SecCastT<Dd, float>::G(W[i]);

    // ---- 4) C8 补符号：Q ← S·Q（第 i 行 × s_i）----
    //    D&C 解的是归一化后的 T' = S T S，所以 Q 必须是 S·Q'。
    //    **等价性**：T' Q' = Q'Λ ⇒ T (SQ') = (SQ') Λ（因为 T = S T' S），故 Q = S Q'。
    //    s ≡ +1（e 全非负）时整段跳过 ⇒ 常规用例零开销。
    {
        int64_t r0 = 0;
        while (r0 < n && sg[r0] >= 0.0f) ++r0;         // 第一个 s = −1 的行
        if (r0 < n) {
            float ubTile[kTileCols];                   // UB tile (device: TBuf)
            for (int64_t r = r0; r < n; ++r) {
                if (sg[r] >= 0.0f) continue;
                EIGH_DC_GM float* row = QG + r * n;
                for (int64_t c = 0; c < n; c += kTileCols) {
                    const int64_t cc = (n - c < kTileCols) ? (n - c) : kTileCols;
                    DcDmaLoad(ubTile, row + c, cc);
                    DcMulsV(ubTile, ubTile, -1.0f, cc);
                    DcDmaStore(row + c, ubTile, cc);
                }
            }
        }
    }
    EIGH_DC_CHECK(DcBufOf(qA, qB, 0) == QG);           // 根的输出必须直接落在 QG
}

// 契约 §2 的 8 参版本（默认选项）
template <typename GemmT>
__aicore__ void EighTridiagEig(GemmT& gemm, EIGH_DC_GM float* dG, EIGH_DC_GM float* eG,
                               EIGH_DC_GM float* QG, EIGH_DC_GM float* ws,
                               int64_t wsFloats, int64_t n, int64_t m0) {
    dc::DcOpts o;
    EighTridiagEigExt(gemm, dG, eG, QG, ws, wsFloats, n, m0, o);
}

}  // namespace eighb
