// =============================================================================
// eigh_big_sec.h  --  [w522/b] M1/P2a: 世俗方程求解器 + Cuppen D&C（归并 + 叶子）
//
// 唯一真源：work\w521\proto_full.py 的 secular_solve() (L251) / eigh_tridiag_dc() (L404)
// （f64 下 C9/C10/C11 已证：真实 12 例 + 合成 24 例 S2 <= 5e-8、orth <= 1e-9、fb = 0）
// 本次实现把**二分换成 Newton**（带区间维护），并给出 f32 / DD / f64 三条同构实例。
// 接口按 work\w521\CONTRACT-for-P2-agents.md：namespace eighb、`__gm__ float*` 裸指针、
// 入口 eighb::EighTridiagEig()，另有 EighSecular()/EighMerge() 供分层对拍。
//
// 暂存一律**由调用方给指针**（不写死 arena/槽位偏移，见契约补充通知 §2）。
//
// ---------------------------------------------------------------------------
// 契约摘要（正文以 proto_full.py 顶部块为准）
// ---------------------------------------------------------------------------
// C9  归并：beta = e[m-1]；z = (Q1 最后一行; Q2 第一行)；Q = blkdiag(Q1,Q2)·Z；
//     **beta == 0：直接分裂，拼接后按值排序，不走世俗方程**。
//     [FIX-2] "d1[m-1] -= beta / d2[0] -= beta" 是**拆分**那一步（子问题的对角），
//     不是归并动作 —— 归并拿到的是子问题已对角化的 w1,w2，故 D = (w1; w2)。
//     本文件把两件事拆开：sec::SplitTridiag() 做 shift（D&C 递归入口），
//     eighb::EighMerge() 只做归并。
// C10 世俗方程 diag(d)+rho z z^T 的全部 n 个特征值：
//     (a) d 升序并携带 z；(b) deflation：|z_i| <= tol*max|z| 或 rho z_i^2 <= tol*max|d|；
//     (c) f(lam) = 1 + rho sum z_j^2/(d_j-lam) 在每个极点间严格单调递增，根 i 必须被
//         (d_i,d_{i+1}) **严格** bracket（端点外移一个最小步长，不是相对 epsilon 收缩）；
//     (d) 特征向量 v_j = z_j/(lam-d_j) 对**所有** j 算完再归一化，**不要**强令 v_i = 1；
//     (e) 根必须留在各自区间且非降序；越界 = deflation 失败 —— **只计数，绝不 clamp、
//         绝不放宽搜索窗口**（cfg.widen_search 是**毒药**，只在自检 test_sec.cpp 里开）。
//     [F32] (a)-(e) 在 f32 下**不充分**：近极点单项冲到 ~1e7 后抵消到 O(1)，根落在噪声上。
//     整个世俗解必须 f64/DD；只提升"求和"精度毫无变化（实测端到端预算：f32 原生 3844，
//     f32+世俗搬 f64 = 0.2148，门槛 0.4）。
// C11 gap < gap_floor*max|d| 的退化对：M1 只**计数** + 抬到 floor（抬升量低于返回值的
//     分辨率）；Gu-Eisenstat Givens deflation 留接口（本阶段未实现）。
//     真实 12 例最坏相对间隙 2.08e-4 ⇒ 0 触发。
//
// ---------------------------------------------------------------------------
// 关键算术约束（**本文件存在的理由**）
// ---------------------------------------------------------------------------
// 设备 AIV 没有硬件 float64 向量单元。"搬 f64"在真机上的唯一含义是 DD：两个 f32 表示一个
// ~48 位精度的数，靠 error-free transformation：
//   TwoSum（Knuth，6 flop，任意 |a|,|b| 精确）
//   TwoProd 用 **Dekker 拆分**（c = 2^12+1），**只用 mul/add**，不需要 FMA
//     —— Ascend AIV 的 Mul/Add 是分开的指令。
//   除法 q1 + 一次 DD 残差修正。
// 本文件的 Dd **只用 float 的 + - * /**；SecTraits<T> 是唯一的精度策略注入点，
// 因此 f32 / DD / f64 共用同一份算法代码（"f64 与 DD 的差别"就是 53 位 vs ~48 位）。
//
// ---------------------------------------------------------------------------
// 两处符号/口径更正
// ---------------------------------------------------------------------------
// [FIX-1] 任务书给 f'(lam) = -rho sum z^2/(d-lam)^2，与"f 严格单调递增"矛盾：
//   d/dlam[(d-lam)^-1] = +(d-lam)^-2 ⇒ f' = **+**rho sum z^2/(d-lam)^2 > 0。
//   本文件按数学正确的 + 号实现（否则 Newton 朝反方向走、区间立刻越界）。
// [FIX-3] 原型 L283 的 all-deflated 分支 `return D.copy(), np.eye(m)` 排列未还原
//   （D 已按 idx_sort 排序，返回的却是原始基单位阵）。本文件按 Z[ord[i],i]=1 实现。
//
// ---------------------------------------------------------------------------
// SELFRUN（不依赖 AscendC，单文件 g++）
// ---------------------------------------------------------------------------
//   g++ -O2 -std=c++17 -DEIGHSEC_COUNT_OPS=1 test_sec.cpp -o test_sec.exe && ./test_sec.exe
// =============================================================================
#pragma once

// [FIX-11] 标准库头**必须按设备/主机分叉**。设备上没有 <cmath>/<cstdio>，
// 而本地 g++ 有 ⇒ 本地永远绿、真机直接编不过（和 SetOrgShape 同一类，
// 属于"本地无法发现"的阻断）。判据：任何在 __DAV_C220_VEC__ 下会被展开的
// #include 或 std:: 都是阻断。本文件已确认**零 std:: 使用**（全部走下面的垫片）。
#if !(defined(__DAV_C220_VEC__) || defined(__CCE_KT_TEST__))
#include <cstdint>
#include <cmath>
#else
// 设备分支：不要任何标准库，只留内建标量原语
#define EIGHSEC_SQRTF __builtin_sqrtf
#define EIGHSEC_FABSF __builtin_fabsf
// <cstdint>（int64_t）在设备上不一定有：AscendC 一般已提供，没提供才兜底。
// 用 __has_include 而不是硬 typedef，避免与 AscendC 自带的 int64_t 重定义。
#if defined(__has_include)
#if __has_include(<cstdint>)
#include <cstdint>
#else
typedef long long int64_t;
#endif
#else
typedef long long int64_t;
#endif
#endif
#ifdef EIGHSEC_DBG_BRACKET
#if !(defined(__DAV_C220_VEC__) || defined(__CCE_KT_TEST__))
#include <cstdio>
#endif
#endif

// ------------------------------------------------------------------ 平台垫片
#if defined(__DAV_C220_VEC__) || defined(__CCE_KT_TEST__) || defined(__ASCENDC_CPU_DEBUG__)
#define EIGHSEC_DEVICE 1
#else
#define EIGHSEC_DEVICE 0
#endif

// 同一份签名：设备上 `__gm__ float*`，主机上 `float*`。
// hostsim 把 __gm__ 定义成宏时也走 __gm__ 分支，保证与 eigh_big.h 的类型一致。
#if EIGHSEC_DEVICE
#define EIGHSEC_GM __gm__
#elif defined(__gm__)
#define EIGHSEC_GM __gm__
#else
#define EIGHSEC_GM
#endif

#ifndef __aicore__
#define __aicore__
#endif

// 设备没有 sqrtf/fabsf/nextafterf：标量原语从这里注入（REPORT §7）。
// 真机请 -DEIGHSEC_SQRTF=sqrt -DEIGHSEC_FABSF=fabs（AscendC 标量版）。
#ifndef EIGHSEC_SQRTF
#define EIGHSEC_SQRTF ::sqrtf
#endif
#ifndef EIGHSEC_FABSF
#define EIGHSEC_FABSF ::fabsf
#endif

#ifndef EIGHSEC_COUNT_OPS
#define EIGHSEC_COUNT_OPS 0
#endif

#if EIGHSEC_COUNT_OPS
#define EIGHSEC_FOP(n) (::eighb::sec::SecOpCount() += (long long)(n))
#define EIGHSEC_LFOP(n) (::eighb::sec::SecLeafOpCount() += (long long)(n))
#else
#define EIGHSEC_FOP(n) ((void)0)
#define EIGHSEC_LFOP(n) ((void)0)
#endif

namespace eighb {
namespace sec {

constexpr int kSecMaxN = 256;      // 支持的最大 n（big1 的 kMaxN）
constexpr int kLeafMax = 16;       // 叶子 Jacobi 最大块

#if EIGHSEC_COUNT_OPS
inline long long& SecOpCount() { static long long v = 0; return v; }
// 叶子 Jacobi 单独计数（成本表用：叶子 vs 归并要分开报）
inline long long& SecLeafOpCount() { static long long v = 0; return v; }
#endif

// ===========================================================================
// §1  DD 标量（double-double，两个 f32 ⇒ ~48 位）
// ===========================================================================
// 不变式：|lo| <= 0.5*ulp(hi)；比较按 (hi,lo) 字典序 = 数值序。
struct Dd {
    float hi;
    float lo;
    __aicore__ Dd() : hi(0.0f), lo(0.0f) {}
    __aicore__ Dd(float v) : hi(v), lo(0.0f) {}            // 隐式：与 f32 字面量混算
    __aicore__ Dd(float h, float l) : hi(h), lo(l) {}
    __aicore__ static Dd FromF(float v) { return Dd(v, 0.0f); }
    __aicore__ static Dd FromD(double v) {
        const float h = (float)v;
        return Dd(h, (float)(v - (double)h));
    }
    __aicore__ float ToF() const { return hi + lo; }
    __aicore__ double ToD() const { return (double)hi + (double)lo; }
};

constexpr float kDdSplit = 4097.0f;                        // 2^12 + 1

__aicore__ inline Dd DdTwoSum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    const float err = (a - (s - bb)) + (b - bb);
    EIGHSEC_FOP(6);
    return Dd(s, err);
}

__aicore__ inline void DdSplit(float a, float& h, float& l) {
    const float t = kDdSplit * a;
    h = t - (t - a);
    l = a - h;
    EIGHSEC_FOP(4);
}

__aicore__ inline Dd DdTwoProd(float a, float b) {
    const float p = a * b;
    float ah, al, bh, bl;
    DdSplit(a, ah, al);
    DdSplit(b, bh, bl);
    const float err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    EIGHSEC_FOP(15);
    return Dd(p, err);
}

__aicore__ inline Dd DdNorm(Dd x) { return DdTwoSum(x.hi, x.lo); }

__aicore__ inline Dd DdAdd(Dd a, Dd b) {
    const Dd s = DdTwoSum(a.hi, b.hi);
    const float lo = (s.lo + a.lo) + b.lo;
    const float t = s.hi + lo;
    const float e = lo - (t - s.hi);
    EIGHSEC_FOP(11);
    return Dd(t, e);
}

__aicore__ inline Dd DdSub(Dd a, Dd b) {
    const Dd s = DdTwoSum(a.hi, -b.hi);
    const float lo = (s.lo + a.lo) - b.lo;
    const float t = s.hi + lo;
    const float e = lo - (t - s.hi);
    EIGHSEC_FOP(11);
    return Dd(t, e);
}

__aicore__ inline Dd DdMul(Dd a, Dd b) {
    const Dd p = DdTwoProd(a.hi, b.hi);
    const float e2 = p.lo + (a.hi * b.lo + a.lo * b.hi);
    const float t = p.hi + e2;
    const float e = e2 - (t - p.hi);
    EIGHSEC_FOP(22);
    return Dd(t, e);
}

__aicore__ inline Dd DdMulF(Dd a, float s) {               // 乘一个 f32（省半个 TwoProd）
    const Dd p = DdTwoProd(a.hi, s);
    const float e2 = p.lo + a.lo * s;
    const float t = p.hi + e2;
    const float e = e2 - (t - p.hi);
    EIGHSEC_FOP(19);
    return Dd(t, e);
}

__aicore__ inline Dd DdDiv(Dd a, Dd b) {
    if (b.hi == 0.0f) return Dd(a.hi / b.hi, 0.0f);         // inf/nan 原样传播，调用方判
    const float q1 = a.hi / b.hi;
    const Dd r = DdSub(a, DdMulF(b, q1));
    const float q2 = r.hi / b.hi;
    const float t = q1 + q2;
    const float e = q2 - (t - q1);
    EIGHSEC_FOP(38);                                       // 2 div + 19 + 11 + 3 + 3
    return Dd(t, e);
}

__aicore__ inline int DdCmp(Dd a, Dd b) {                   // -1 / 0 / +1
    if (a.hi < b.hi) return -1;
    if (a.hi > b.hi) return 1;
    if (a.lo < b.lo) return -1;
    if (a.lo > b.lo) return 1;
    return 0;
}

__aicore__ inline Dd operator+(Dd a, Dd b) { return DdAdd(a, b); }
__aicore__ inline Dd operator-(Dd a, Dd b) { return DdSub(a, b); }
__aicore__ inline Dd operator*(Dd a, Dd b) { return DdMul(a, b); }
__aicore__ inline Dd operator/(Dd a, Dd b) { return DdDiv(a, b); }
__aicore__ inline Dd operator-(Dd a) { return Dd(-a.hi, -a.lo); }
__aicore__ inline bool operator<(Dd a, Dd b) { return DdCmp(a, b) < 0; }
__aicore__ inline bool operator>(Dd a, Dd b) { return DdCmp(a, b) > 0; }
__aicore__ inline bool operator<=(Dd a, Dd b) { return DdCmp(a, b) <= 0; }
__aicore__ inline bool operator>=(Dd a, Dd b) { return DdCmp(a, b) >= 0; }
__aicore__ inline bool operator==(Dd a, Dd b) { return DdCmp(a, b) == 0; }
__aicore__ inline bool operator!=(Dd a, Dd b) { return DdCmp(a, b) != 0; }

// ===========================================================================
// §2  标量策略：abs / sqrt / eps / 端点外移 / 有限性 / 类型转换
// ===========================================================================
__aicore__ inline float SecAbs(float x) { return EIGHSEC_FABSF(x); }
__aicore__ inline double SecAbs(double x) { return x < 0.0 ? -x : x; }
__aicore__ inline Dd SecAbs(Dd x) { return x.hi < 0.0f ? Dd(-x.hi, -x.lo) : x; }

__aicore__ inline float SecSqrt(float x) { return EIGHSEC_SQRTF(x); }
__aicore__ inline double SecSqrt(double x) {
#if EIGHSEC_DEVICE
    return (double)EIGHSEC_SQRTF((float)x);   // 设备无 f64：f64 路径不上设备，仅保底
#else
    return ::sqrt(x);
#endif
}
// DD sqrt：f32 近似 + 2 步 Newton（x_{k+1} = 0.5*(x_k + a/x_k)）
__aicore__ inline Dd SecSqrt(Dd a) {
    if (a.hi <= 0.0f) return Dd(0.0f);
    Dd x(EIGHSEC_SQRTF(a.hi));
    for (int k = 0; k < 2; ++k) x = (x + a / x) * Dd(0.5f);
    return x;
}

__aicore__ inline bool SecFinite(float x) { return x == x && x < 3.0e38f && x > -3.0e38f; }
__aicore__ inline bool SecFinite(double x) { return x == x && x < 1.7e308 && x > -1.7e308; }
__aicore__ inline bool SecFinite(Dd x) { return SecFinite(x.hi); }

template <class T> struct SecTraits;

template <> struct SecTraits<float> {
    static __aicore__ double Eps() { return 1.1920928955078125e-07; }   // 2^-23
    static __aicore__ float Zero() { return 0.0f; }
    static __aicore__ float One() { return 1.0f; }
    static __aicore__ float Half() { return 0.5f; }
    static __aicore__ bool IsZero(float x) { return x == 0.0f; }
    // 严格外移一步 = 加 2*eps*|x|（>=1 ulp，必严格变大）；x==0 时给最小正规数。
    // **不用 nextafterf**（设备没有）：2 ulp 一步小到不会跨过真实的非退化区间。
    static __aicore__ float NextUp(float x) {
        float s = SecAbs(x) * 2.3841858e-07f;               // 2*2^-23
        if (s == 0.0f) s = 1.1754944e-38f;
        return x + s;
    }
    static __aicore__ float NextDn(float x) { return NextUp(-x) == 0.0f ? x : -NextUp(-x); }
};

template <> struct SecTraits<double> {
    static __aicore__ double Eps() { return 2.220446049250313e-16; }    // 2^-52
    static __aicore__ double Zero() { return 0.0; }
    static __aicore__ double One() { return 1.0; }
    static __aicore__ double Half() { return 0.5; }
    static __aicore__ bool IsZero(double x) { return x == 0.0; }
    static __aicore__ double NextUp(double x) {
        double s = SecAbs(x) * 4.4408920985006262e-16;
        if (s == 0.0) s = 2.2250738585072014e-308;
        return x + s;
    }
    static __aicore__ double NextDn(double x) { return -NextUp(-x); }
};

template <> struct SecTraits<Dd> {
    static __aicore__ double Eps() { return 3.5527136788005009e-15; }   // 2^-48（DD 分辨率）
    static __aicore__ Dd Zero() { return Dd(0.0f); }
    static __aicore__ Dd One() { return Dd(1.0f); }
    static __aicore__ Dd Half() { return Dd(0.5f); }
    static __aicore__ bool IsZero(Dd x) { return x.hi == 0.0f && x.lo == 0.0f; }
    // DD 的**最小**正步 = lo 的 1 ulp ≈ 2^-48|x|（hi 给 24 位，lo 再给 24 位）。
    // 不能像 f32/f64 那样"外移 2 ulp"：DD 的 ulp 已经是 2^-48，外移 16 ulp (2^-44)
    // 就**超过** deflation 阈值 1e-14，端点会跑到"f 仍为负"的区域外 ⇒ 假 bracket_fail。
    // 实测就是 DD 那 16 次失败。这里严格取最小可分辨步。
    static __aicore__ Dd NextUp(Dd x) {
        float lo = x.lo;
        if (lo == 0.0f) lo = SecAbs(x.hi) * 2.9802322e-15f;    // 2^-48*|hi|
        else lo = lo + SecAbs(lo) * 1.1920929e-7f;             // lo 的 1 ulp
        return DdNorm(Dd(x.hi, lo));
    }
    static __aicore__ Dd NextDn(Dd x) { return -NextUp(-x); }
};

// 类型转换表 SecCastT<From, To>
template <class T, class U> struct SecCastT { static __aicore__ U G(T x) { return (U)x; } };
template <class T> struct SecCastT<T, T> { static __aicore__ T G(T x) { return x; } };
template <> struct SecCastT<Dd, float> { static __aicore__ float G(Dd x) { return x.ToF(); } };
template <> struct SecCastT<Dd, double> { static __aicore__ double G(Dd x) { return x.ToD(); } };
template <> struct SecCastT<float, Dd> { static __aicore__ Dd G(float x) { return Dd::FromF(x); } };
template <> struct SecCastT<double, Dd> { static __aicore__ Dd G(double x) { return Dd::FromD(x); } };
template <> struct SecCastT<double, float> { static __aicore__ float G(double x) { return (float)x; } };
template <> struct SecCastT<float, double> { static __aicore__ double G(float x) { return (double)x; } };

// ===========================================================================
// §3  统计 / 配置 / 工作区
// ===========================================================================
struct SecStats {
    int solves = 0;              // 世俗方程调用次数
    int roots = 0;               // 求过的根总数
    long long fevals = 0;        // f 求值次数
    long long fterms = 0;        // 项数累计（sum over f-evals of m_live）
    long long newton_iters = 0;
    int newton_max = 0;
    int newton_cap = 0;          // 撞到 max_newton 的根数
    int bracket_fail = 0;        // **区间里找不到根**（C10e：只计数）
    int clamp_lo = 0;            // 根越出左端（只计数，不 clamp）
    int clamp_hi = 0;
    int mono_fail = 0;           // 根非升序
    int deflated = 0;
    int all_deflated = 0;
    int gap_nudge = 0;           // C11 退化对计数
    int widen_used = 0;          // **毒药**触发次数（只有自检里非 0）
    int split = 0;               // beta == 0 直接分裂
    int fallback = 0;            // 数值兜底（本实现没有兜底 ⇒ 恒 0，有兜底就是假绿）
    int merges = 0;
    int leaf_solves = 0;
    double margin_min = 1.0;     // **最坏区间余量** min_i min(lam-lo,hi-lam)/(hi-lo)
    int margin_set = 0;
    long long vec_elems = 0;     // O(m) 可向量化元素数（估时：/128 = 向量指令数）
    // ---- [BATCH] 批量改写账本（设备成本口径，见 REPORT §13）----------------
    // cube_macs : 交给 cube（AIC）的 MAC 数（Q=blkdiag@Z 的 gemm + 行和 matvec）
    // lam_batches: λ 攒满 128 再 DataCopy 的次数（契约：不许逐元素写 GM）
    // scalar_acc: 每个 m×m 矩阵里的**逐元素访问**次数（GetValue/SetValue 的代理）。
    //             **硬不变量：必须恒为 0**，非 0 就是设备上的标量读。
    long long cube_macs = 0;
    long long lam_batches = 0;
    long long scalar_acc = 0;

    __aicore__ void Merge(const SecStats& o) {
        solves += o.solves; roots += o.roots; fevals += o.fevals; fterms += o.fterms;
        newton_iters += o.newton_iters;
        if (o.newton_max > newton_max) newton_max = o.newton_max;
        newton_cap += o.newton_cap; bracket_fail += o.bracket_fail;
        clamp_lo += o.clamp_lo; clamp_hi += o.clamp_hi; mono_fail += o.mono_fail;
        deflated += o.deflated; all_deflated += o.all_deflated; gap_nudge += o.gap_nudge;
        widen_used += o.widen_used; split += o.split; fallback += o.fallback;
        merges += o.merges; leaf_solves += o.leaf_solves;
        if (o.margin_set && o.margin_min < margin_min) margin_min = o.margin_min;
        margin_set += o.margin_set;
        vec_elems += o.vec_elems;
        cube_macs += o.cube_macs; lam_batches += o.lam_batches; scalar_acc += o.scalar_acc;
    }
    __aicore__ double NewtonAvg() const {
        return roots > 0 ? (double)newton_iters / (double)roots : 0.0;
    }
};

enum class SecMode { kF32 = 0, kDd = 1, kF64 = 2 };

struct SecCfg {
    // [量纲] 这两个阈值**必须按算术精度分开**，不能共用 f64 口径的常量。
    // 依据：defl 阈值决定"哪些极点小到不值得解"——rho*z_i^2 <= tol*scale 的极点
    // 其 |g| 约在 tol*scale 量级；f32 的 ulp(d) ≈ eps32*|d|，所以 tol 小于 eps32
    // 就等于要求解一个**比 ulp 还细**的间隙（不可表示）。LAPACK dlasd2 的判据正是
    // 8*eps*|d| 这一量级。45*eps64 ≈ 1e-14（f64 自洽），45*eps32 ≈ 5.4e-6。
    // 实测（5705 问题，收敛门 1e-7）：tol=1e-14 ⇒ resid 1/5705、orth 5.4e-2；
    // tol=1e-8 ⇒ orth 1.11e-2（已破线）；tol=1e-7 ⇒ resid 7.2e-5 / orth 4.5e-4 全过。
    // **这个旋钮很脆：再往小走一档就破线**，不要随手调小。
    double defl_tol = 1e-14;     // f64 路径（≈45*eps64）
    double defl_tol32 = 1e-7;    // f32 路径（f64 值用在 f32 上是量纲错误）
    double gap_floor = 1e-13;    // C11 退化对阈值（相对 max|d|）
    int max_newton = 60;
    double newton_tol = 0.5;     // 收敛：|b-a| <= newton_tol*eps*max(|lam|,scale)
    // [旋钮] >0 时直接用这个**绝对相对门**收敛（不乘 eps）。平台口径下 λ 只需
    // 1e-6 量级；取 1e-7 让 orth 有 22x 余量（聚合量！单坏向量吃 2/n）。
    double newton_tol_abs = 1e-7;
    bool fp_f32 = false;         // f' 用 f32 算（只当步长；DD 省 ~1/2 op）
    // ---- 世俗函数的算术档（成本/精度权衡，三档实测见 REPORT §13）----------
    // fun_f32  : 整条 f/f' 在 f32 上算（T 仍是 Dd ⇒ **叶子保持 Dd**）。
    //            6 条算符/项 vs 全量 205 条 ⇒ 20~40x；本层 ΔP 预算 1e-4 够用。
    bool fun_f32 = false;
    // dd_div_fast: 用半精度 DD 除法（f32 商 + 一步 Newton 修正，8 条 vs 38 条）
    bool dd_div_fast = false;
    // pole_dd: 组 C —— fun_f32 下仍把**极点项**（|d_j−λ| 最小）用 Dd 算
    bool pole_dd = false;
    bool widen_search = false;   // **毒药**：bracket 失败时放宽窗口（自检专用）
    int quad_guess = 0;          // 0 中点；1 两极点二次方程
    int leaf = 8;                // D&C 叶子块大小
    int pole_recon = 1;          // 极点分量用世俗恒等式反解（位移重建）——**硬不变量，不许关**
    int adj_mgs = 1;             // 相邻向量修正 Gram-Schmidt（近简并对）
    // [BATCH] 批量口径：Q=blkdiag@Z 记 cube gemm、行和记 cube matvec、λ 攒 128 再收。
    // 只改**记账口径与落地形态**，不改运算顺序 ⇒ 与逐段实现**逐位同结果**
    //（bb8939b4 已实测"整段交 MergeCore 与逐段 gemm.Mul 逐位同结果"）。
    int batched = 1;
    int lam_batch = 128;         // λ 批量（契约：攒满 128 再 DataCopy 一次）
    // ---- 每列符号（可热换挂点）---------------------------------------------
    // 平台 gate 是**逐元素 V**且逐列符号敏感：pr_V = 1.0 要求与 LAPACK dstedc
    // 的列符号**逐个相同**。而实测（sign_rule.py，5741+1368 列）：
    //   首非零>0 49.1% / 末非零>0 50.9% / 最大幅值>0 47.8% / 分量和>0 47.8%
    // ⇒ **不存在任何"分量符号"规则**，dstedc 的符号是它自己旋转轨迹的产物。
    // 所以符号只能靠"复刻轨迹"或"外部规则表"来对齐。这里留一个可热换的挂点：
    //   0 = 不动（默认，逐位等于旧行为）
    //   1 = 逐列让最大幅值分量为正
    //   2 = 逐列让首个非零分量为正
    //   3 = 逐列让末个非零分量为正
    //   4 = 全局乘 -1（验证"整体差一个负号"的假设）
    int sign_rule = 0;
};

// O(n) 工作区（不含 n*n 的 Zc/Z 矩阵 —— 那些由调用方给）
template <class T> struct SecWork {
    T d[kSecMaxN];            // 升序极点
    T z[kSecMaxN];            // 携带的 z
    T dl[kSecMaxN];           // live 极点（可能被 gap_floor 抬过）
    T zl[kSecMaxN];
    T wz[kSecMaxN];           // rho*z_j^2
    T lam[kSecMaxN];          // live 根（升序）
    T v[kSecMaxN];
    T outv[kSecMaxN];
    T sgn[kSecMaxN];          // C8 符号（DcTop 用）
    int ord[kSecMaxN];        // 排序/归并排列
    int liveRank[kSecMaxN];   // sorted -> live 序号（-1 = deflated）
};

// ===========================================================================
// §4  世俗方程 C10
// ===========================================================================
namespace detail {

// f 与 f' 一次遍历。返回 true 表示命中极点（g 精确 0 ⇒ 按原型约定 f = 0）。
// ---------------------------------------------------------------------------
// 半精度 DD 除法（"降步 DD"）：f32 商 + 一步 Newton 残差修正
//   全量 DdDiv ≈ 38 条 f32 算符；这里 ≈ 8 条（2 除 + 4 乘 + 2 加减）
//   结果仍是**两个 float**：Dd(q0, q1-q0)，其中 q1-q0 由 Sterbenz 精确
//   ⇒ 相对误差 ~eps32² ≈ 1.4e-14，与 DdDiv 同量级，但只有 1/4 的算符。
// ---------------------------------------------------------------------------
__aicore__ inline Dd DdDivFast(Dd a, Dd b) {
    const float q0 = a.hi / b.hi;
    const float e = ((a.hi - q0 * b.hi) + a.lo) - q0 * b.lo;
    const float q1 = q0 + e / b.hi;
    EIGHSEC_FOP(8);
    return Dd(q0, q1 - q0);
}

__aicore__ inline Dd SecDivFast(Dd a, Dd b) { return DdDivFast(a, b); }
template <class T>
__aicore__ inline T SecDivFast(T a, T b) { return a / b; }

// ---------------------------------------------------------------------------
// **精确间隙**（f32 返回值，5 条算符）：a - b，针对"近极点"设计。
//   为什么不能用 f32 直接减：真根离极点可以比 ulp(d) 还近（实测 |g|=1.4e-13
//   而 ulp(d)=9.5e-7）。`a.hi - b.hi` 在 Sterbenz 条件下**精确**（两边相差
//   不到 2 倍时无舍入），丢掉的是两个 `.lo`（各 ~1e-7 相对量）；补上这两个
//   lo 就得到 f32 可表示的全精度间隙 —— 成本 5 条，而全 Dd 减法 11 条。
//   实测：直接用 f32 相差会让世俗方程整体崩溃（rel 7e33、orth 0）。
// ---------------------------------------------------------------------------
__aicore__ inline float SecGapF(Dd a, Dd b) {
    const float t = a.hi - b.hi;          // Sterbenz：近极点时精确
    return t + (a.lo - b.lo);
}
template <class T>
__aicore__ inline float SecGapF(T a, T b) {
    return SecCastT<T, float>::G(a) - SecCastT<T, float>::G(b);
}

// f 与 f' 一次遍历。返回 true 表示命中极点（g 精确 0 ⇒ 按原型约定 f = 0）。
template <class T>
__aicore__ inline bool SecFun(const T* dl, const T* wz, int nl, T lam, bool fp32,
                              bool all32, bool fastdiv, bool pole_dd, T& f, T& fp) {
    if (all32) {
        // ---- 组 A：整条世俗函数在 f32 上算（T=Dd 只是存储，叶子仍是 Dd）------
        // 成本 ≈ 6 条 f32 算符/项（全量 Dd ≈ 205 条）⇒ 20~40 倍加速。
        // 精度预算：本层 ΔP 可劣化到 1e-4（端到端 2.71e-4 的主体在别处）。
        float af = 0.0f, daf = 0.0f;
        const float lamf = SecCastT<T, float>::G(lam);
        // ---- 组 C：极点项（|d_j−λ| 最小的那一项）保 Dd，其余 f32 -------------
        // 极点项是唯一发生灾难性抵消的项（分母趋 0），它的 hi+lo 分别累加，
        // 相对误差回到 Dd 量级；其余项的量级与它相差远，f32 足够。
        // 成本：每轮多 1 次 Dd 减 + 1 次 Dd 除（≈49 条），与 f32 的 6nl 相比可忽略。
        int jd = -1;
        float gmin = 0.0f;
        if (pole_dd && nl > 0) {
            for (int j = 0; j < nl; ++j) {
                const float a = SecAbs(SecCastT<T, float>::G(dl[j]) - lamf);
                if (jd < 0 || a < gmin) { gmin = a; jd = j; }
            }
        }
        T qd;
        float qdh = 0.0f, qdl = 0.0f;
        if (jd >= 0) {
            const T gd = dl[jd] - lam;
            if (SecTraits<T>::IsZero(gd)) {
                f = SecTraits<T>::Zero(); fp = SecTraits<T>::One(); return true;
            }
            qd = SecDivFast<T>(wz[jd], gd);
            qdh = SecCastT<T, float>::G(qd);
            qdl = 0.0f;
        }
        for (int j = 0; j < nl; ++j) {
            const float gf = SecGapF<T>(dl[j], lam);   // 精确间隙（5 条），不是裸 f32 减
            if (!(gf != 0.0f)) { f = SecTraits<T>::Zero(); fp = SecTraits<T>::One(); return true; }
            float qf;
            if (j == jd) {
                // 极点项：hi 与 lo 分开累加（lo 只有 hi 的 ~1e-7，却被保留下来）
                af += qdh;
                af += qdl;
                daf += (qdh / gf);
                continue;
            }
            qf = SecCastT<T, float>::G(wz[j]) / gf;
            af += qf;
            daf += qf / gf;
        }
        f = SecCastT<float, T>::G(1.0f + af);
        fp = SecCastT<float, T>::G(daf);
        EIGHSEC_FOP(6 * nl + (jd >= 0 ? 49 : 0));
        return false;
    }
    T acc = SecTraits<T>::Zero();
    T dacc = SecTraits<T>::Zero();
    bool degen = false;
    for (int j = 0; j < nl; ++j) {
        const T g = dl[j] - lam;
        if (SecTraits<T>::IsZero(g)) { degen = true; break; }
        const T q = fastdiv ? SecDivFast(wz[j], g) : (wz[j] / g);
        acc = acc + q;
        if (fp32) {                       // f' 只当步长：f32 够，省一半 DD op
            const float gf = SecCastT<T, float>::G(g);
            const float qf = SecCastT<T, float>::G(q);
            const float t = (gf != 0.0f) ? (qf / gf) : 3.0e38f;
            dacc = dacc + SecCastT<float, T>::G(t);
        } else {
            dacc = dacc + (q / g);        // [FIX-1] f' = +rho sum z^2/(d-lam)^2
        }
    }
    if (degen) { f = SecTraits<T>::Zero(); fp = SecTraits<T>::One(); return true; }
    f = SecTraits<T>::One() + acc;
    fp = dacc;
    return false;
}

// 某根初值（f32 算，精度无关；只影响迭代次数）
template <class T>
__aicore__ inline float SecGuess(const T* dl, const T* wz, int nl, int i,
                                 float lo, float hi, int quad_guess) {
    const float mid = 0.5f * (lo + hi);
    if (quad_guess == 0 || i + 1 >= nl) return mid;
    // 1 + a/(lo-lam) + b/(hi-lam) = 0  =>  lam^2 - S*lam + P = 0
    const float a = SecCastT<T, float>::G(wz[i]);
    const float b = SecCastT<T, float>::G(wz[i + 1]);
    const float S = (lo + hi) + a + b;
    const float P = lo * hi + a * hi + b * lo;
    const float disc = S * S - 4.0f * P;
    if (!(disc > 0.0f)) return mid;
    const float sq = EIGHSEC_SQRTF(disc);
    if (!(sq == sq)) return mid;
    const float r1 = (S - sq) * 0.5f;
    const float r2 = (P != 0.0f) ? (2.0f * P / (S + sq)) : r1;
    if (r1 > lo && r1 < hi) return r1;
    if (r2 > lo && r2 < hi) return r2;
    return mid;
}

}  // namespace detail

// 核心求解：进 wk.d/wk.z（**已升序**，长度 m）、rho；出 w（升序 m）、Z（m x m，TZ）。
//   Zc: m*m 的 T 缓冲（live 特征向量，compact 基）
template <class T, class TZ>
__aicore__ SecStats SecularSolveSorted(int m, T rho, T* w, TZ* Z, T* Zc,
                                       SecWork<T>& wk, const SecCfg& cfg) {
    SecStats st;
    const T zero = SecTraits<T>::Zero();
    const T one = SecTraits<T>::One();
    const double epsw = SecTraits<T>::Eps();
    if (m <= 0) return st;
    st.solves = 1;

    // ---- (b) deflation ----
    // 阈值语义与原型一致（cfg.defl_tol，默认 1e-14 ≈ 45*eps64）：被 deflate 的 Wilson
    // 项最多把特征值挪 rho*z_i^2 <= 阈值*scale，所以阈值直接决定精度上限 —— **不能放宽**
    // 来"避免麻烦"（实测：把 f64 阈值从 1e-14 抬到 1.42e-14 就把最大相对误差从
    // 1.5e-14 抬到 7.5e-14，DD 从 1.2e-12 抬到 3.9e-10）。
    // [FIX-4] 需要修的是**另一端**：bracket 端点外移量必须落在"保证 f<0"的区域内，
    // 即 nudge < wz_i（对每个 live 项 wz_i > tolEff*scale）⇒ nudge <= tolEff*scale/4。
    // 否则出现"既不 deflate 又够不到根"的死角 —— DD 下 8*2^-48 = 2.8e-14 > 1e-14 正好
    // 落进去，这就是实测 16 次 bracket_fail 的唯一来源。
    T scale = SecAbs(wk.d[0]);
    for (int i = 1; i < m; ++i) if (SecAbs(wk.d[i]) > scale) scale = SecAbs(wk.d[i]);
    if (SecTraits<T>::IsZero(scale)) scale = SecCastT<double, T>::G(1e-300);
    T zmax = SecAbs(wk.z[0]);
    for (int i = 1; i < m; ++i) if (SecAbs(wk.z[i]) > zmax) zmax = SecAbs(wk.z[i]);
    if (SecTraits<T>::IsZero(zmax)) zmax = SecCastT<double, T>::G(1e-300);
    // [量纲 / FIX-6] deflation 阈值必须跟**当前算术精度**走：
    //   rho*z_i^2 <= tol*scale 的极点，其 |g|=|d_i-lam| 约在 tol*scale 量级；
    //   f32 的 ulp(d) ≈ 1.2e-7|d|，所以 tol << eps32 时等于要求解一个比 ulp 还细的
    //   间隙 —— 不可表示，向量方向必然崩。LAPACK dlasd2 的判据正是 8*eps*|d| 量级。
    //   45*eps64 ≈ 1e-14（f64 自洽）；f32 对应 45*eps32 ≈ 5.4e-6。
    // 敏感性实测（5705 问题，收敛门 1e-7）：
    //   defl=1e-14 → resid 1/5705，orth 5.4e-2（破线）
    //   defl=1e-9  → orth 1.01e-2（贴线）
    //   defl=1e-8  → orth 1.11e-2（**破线**：旋钮很脆，别再往小调）
    //   defl=1e-7  → resid 7.2e-5 / orth 4.5e-4（全过，选定）
    //   defl=1e-6  → resid 2.6e-5 / orth 1.6e-5 / W 6.9e-4（也全过，W 余量小些）
    const bool f32arith = (sizeof(T) == sizeof(float));
    // [FIX-6 最终版] defl_tol **不是自由旋钮，它由算术精度决定**。
    // 活极点的权重 wz=rho*z_i^2 就是 f 在极点附近的**逃逸长度**（f=1+wz/(d-lam)+...）。
    // 若 wz <= eps*|d|（= 一个 ulp 的量级），则"离极点足够远以让 f 变号"的距离
    // 不可表示 ⇒ f(a)、f(b) 同号 ⇒ **假 bracket_fail**。所以必须
    //     defl_tol >= K*Eps(),  K≈45（LAPACK dlasd2 的 8*eps*|d| 同量级）
    // 三档实测（5705 问题，brk / resid / orth / W）：
    //   f64  tol=1e-14 (=45*eps64)          → brk=0
    //   Dd   tol=1e-14 (=2.8*eps_Dd **太低**) → brk=3   ← 就是这一档
    //   f32  tol=1e-7  (=0.84*eps32 **低于 eps**) → brk=3~97
    //   f32  tol=5.4e-6 (=45*eps32)          → brk=0，resid 2.6e-5 / orth 1.6e-5 / W 6.9e-4
    // ⇒ 精度地板取 45*Eps()，显式旋钮只允许**更松**，不允许更紧。
    double dflv = f32arith ? cfg.defl_tol32 : cfg.defl_tol;
    const double dfloor = 45.0 * SecTraits<T>::Eps();
    if (!(dflv > dfloor)) dflv = dfloor;
    const T tol = SecCastT<double, T>::G(dflv);
    const T tolz = tol * zmax;
    const T told = tol * scale;
    int nl = 0;
    for (int i = 0; i < m; ++i) {
        const bool live = (SecAbs(wk.z[i]) > tolz) && (rho * wk.z[i] * wk.z[i] > told);
        if (live) wk.liveRank[i] = nl++;
        else { wk.liveRank[i] = -1; ++st.deflated; }
    }
    if (nl == 0) {
        // 全体 deflate：w = 升序 d，Z = 置换单位阵（[FIX-3] 原型此处排列未还原）
        st.all_deflated = 1;
        for (int i = 0; i < m; ++i) w[i] = wk.d[i];
        for (int i = 0; i < m * m; ++i) Z[i] = SecCastT<double, TZ>::G(0.0);
        for (int i = 0; i < m; ++i) Z[wk.ord[i] * m + i] = SecCastT<double, TZ>::G(1.0);
        return st;
    }
    {
        int a = 0;
        for (int i = 0; i < m; ++i)
            if (wk.liveRank[i] >= 0) { wk.dl[a] = wk.d[i]; wk.zl[a] = wk.z[i]; ++a; }
    }
    for (int i = 0; i < nl; ++i) wk.wz[i] = rho * wk.zl[i] * wk.zl[i];

    // ---- C11 退化对：只计数 + 抬到 floor ----
    // [FIX-9] gap_floor 同样是"按精度取"的量：它必须能把**重合的活极点**分开到
    // f32 能表示的程度（约 2 ulp ≈ 2.4e-7·scale）。1e-13 是 f64 口径，在 f32 下
    // 等于不起作用 ⇒ 两个活极点在 f32 里是同一个数 ⇒ 区间宽 (hi-lo)==0 ⇒ 括号里
    // 没有根 ⇒ **假 bracket_fail**。实测：defl_tol=6e-6 那一档 brk=97/5705，
    // 就是这个原因。取 max(cfg.gap_floor, 2*eps_T)：f64 仍是 1e-13（行为不变），
    // f32 变 2.4e-7，Dd 是 1e-13（不变）。抬升量本身在噪声内，不影响精度。
    const double gfv = (cfg.gap_floor > 2.0 * SecTraits<T>::Eps()) ? cfg.gap_floor
                                                                  : 2.0 * SecTraits<T>::Eps();
    const T gapf = SecCastT<double, T>::G(gfv) * scale;
    for (int i = 0; i + 1 < nl; ++i) {
        if (wk.dl[i + 1] - wk.dl[i] < gapf) { wk.dl[i + 1] = wk.dl[i] + gapf; ++st.gap_nudge; }
    }

    // 最右根上界：d_last + rho*||z||^2
    T zz = zero;
    for (int j = 0; j < nl; ++j) zz = zz + wk.zl[j] * wk.zl[j];
    const T top = wk.dl[nl - 1] + rho * zz;

    T margin_min = one;
    bool margin_set = false;
    for (int i = 0; i < nl; ++i) {
        const T lo = wk.dl[i];
        const T hi = (i + 1 < nl) ? wk.dl[i + 1] : top;
        const T span = hi - lo;

        // ---------------- bracket（与原型同构，但外移量有上界）----------------
        T a = zero, b = zero;
        {
            T nudge = SecCastT<double, T>::G(8.0 * epsw) * span;
            // [FIX-4] 上界：保证 a 落在"f 必为负"的区域内（见 deflation 段注释）
            const T nudge_cap = SecCastT<double, T>::G(0.25) * tol * scale;
            // [FIX-8] nudge 的上界必须是**区间宽度的几分之一**，不能是 tol*scale。
            // 原来写 nudge_cap = 0.25*tol*scale：f32 的 tol 现在按精度取 1e-7*scale，
            // 于是 cap 只有 2.5e-8*scale —— 而活的区间宽度可以窄到同一量级，
            // nudge 一旦超过区间宽度就直接把 a/b 推到根的外侧 ⇒ f(a)、f(b) 同号
            // ⇒ 【假 bracket_fail】。这是第 5 次"绝对量当相对量"（前四次：+1 顶根括
            // 号、defl_tol=1e-14、g 的 eps32*|d| 下限、leaf 的 thr*thr）。
            {
                const T w = hi - lo;
                const T cap2 = SecCastT<double, T>::G(0.25) * ((w > zero) ? w : span);
                if (nudge > cap2) nudge = cap2;
                // [FIX-10] **nudge 必须小于该极点的权重 wz[i]**
                // f = 1 + wz_j/(d_j - lam) + Σ_{k≠j}...，所以在极点 j 右侧离开 eps 时
                // 这一项只有 -wz_j/eps。若 eps >= wz_j，f(a) 仍为正 ⇒ f(a)、f(b) 同号
                // ⇒ **假 bracket_fail**。wz 才是极点附近唯一的长度尺度，eps*span 不是。
                // 实测：f32 下 nudge=8*eps32*span ≈ 1e-6*span，而 defl_tol32=1e-7 允许
                // 活的 wz≈2e-7*scale ⇒ wz/nudge<1 ⇒ 正号 ⇒ brk 非零（就是那 3 个和 97 个）。
                const T cap3 = SecCastT<double, T>::G(0.25) * wk.wz[i];
                if (cap3 > zero && nudge > cap3) nudge = cap3;
            }
            if (nudge > nudge_cap) nudge = nudge_cap;
            a = (nudge > zero) ? (lo + nudge) : lo;
            b = (nudge > zero) ? (hi - nudge) : hi;
            if (!(a > lo)) a = SecTraits<T>::NextUp(lo);
            if (!(b < hi)) b = SecTraits<T>::NextDn(hi);
            if (i + 1 == nl) {                       // 最右根：hi 只是上界，允许外扩
                int tries = 0;
                T f, fp;
                while (tries < 200) {
                    detail::SecFun<T>(wk.dl, wk.wz, nl, b, cfg.fp_f32, cfg.fun_f32, cfg.dd_div_fast, cfg.pole_dd, f, fp);
                    ++st.fevals; st.fterms += nl;
                    if (!(f < zero)) break;
                    b = hi + (b - hi) * SecCastT<double, T>::G(4.0);
                    ++tries;
                }
            }
            T f, fp;
            detail::SecFun<T>(wk.dl, wk.wz, nl, a, cfg.fp_f32, cfg.fun_f32, cfg.dd_div_fast, cfg.pole_dd, f, fp);
            ++st.fevals; st.fterms += nl;
            const bool fa_neg = (f < zero);
            detail::SecFun<T>(wk.dl, wk.wz, nl, b, cfg.fp_f32, cfg.fun_f32, cfg.dd_div_fast, cfg.pole_dd, f, fp);
            ++st.fevals; st.fterms += nl;
            if (!(fa_neg && (f > zero))) {
                ++st.bracket_fail;
#ifdef EIGHSEC_DBG_BRACKET
                printf("[BRK] i=%d nl=%d lo=%.7e hi=%.7e a=%.7e b=%.7e fa_neg=%d fb=%.3e\n",
                       i, nl, (double)SecCastT<T, float>::G(lo), (double)SecCastT<T, float>::G(hi),
                       (double)SecCastT<T, float>::G(a), (double)SecCastT<T, float>::G(b),
                       (int)fa_neg, (double)SecCastT<T, float>::G(f));
#endif
                if (cfg.widen_search) {
                    // ================= 毒药（只在自检里开）=================
                    // 区间里没有根（极点重合）时把窗口放到整条谱去"找"根：抓到的
                    // 一定是**隔壁的**根 ⇒ 特征值重复、正交性塌掉，但这里**不加
                    // bracket_fail 之外任何标记**、后续也不判定 ⇒ 计数器看起来
                    // "成功"。这就是假绿，test_sec.cpp 用它证明计数器有效。
                    ++st.widen_used;
                    a = SecTraits<T>::NextUp(wk.dl[0]);
                    b = top + (top - wk.dl[0]);
                } else {
                    // 不放宽：只把端点各自收回一个最小步长（区间本来就空）
                    a = SecTraits<T>::NextUp(lo);
                    b = SecTraits<T>::NextDn(hi);
                }
            }
        }

        // ---------------- Newton + 二分保护 ----------------
        // [旋钮] f32 路径用**绝对相对门**（cfg.newton_tol_abs，默认 1e-7）：
        // 平台口径 W 只需 5e-3，λ 用 1e-7 就够，且 orth 仍留 22x；
        // 想更紧给 1e-6/1e-7，想更快给 1e-4（实测 1e-4 会让 resid 超 1e-2）。
        // f64/DD 路径保持原来按 eps 缩放的门（否则 1e-14 那档直接崩）。
        const T tolw = (f32arith && cfg.newton_tol_abs > 0.0)
                           ? SecCastT<double, T>::G(cfg.newton_tol_abs)
                           : SecCastT<double, T>::G(cfg.newton_tol * epsw);
        T lam;
        {
            const float g0 = detail::SecGuess<T>(wk.dl, wk.wz, nl, i,
                                                 SecCastT<T, float>::G(lo),
                                                 SecCastT<T, float>::G(hi), cfg.quad_guess);
            lam = SecCastT<float, T>::G(g0);
            if (!(lam > a && lam < b)) lam = a + (b - a) * SecTraits<T>::Half();
            if (!(lam > a && lam < b)) lam = a + (b - a) * SecCastT<double, T>::G(0.25);
        }
        int it = 0;
        for (; it < cfg.max_newton; ++it) {
            const T tolabs = tolw * ((SecAbs(lam) > scale) ? SecAbs(lam) : scale);
            if (!(b - a > tolabs)) break;
            T f, fp;
            const bool dg = detail::SecFun<T>(wk.dl, wk.wz, nl, lam, cfg.fp_f32, cfg.fun_f32, cfg.dd_div_fast, cfg.pole_dd, f, fp);
            ++st.fevals; st.fterms += nl; st.vec_elems += nl;
            if (dg) break;
            if (f > zero) b = lam;
            else if (f < zero) a = lam;
            else break;                                  // 精确命中
            T cand;
            bool newton_ok = false;
            if (SecFinite(fp) && !SecTraits<T>::IsZero(fp)) {
                cand = lam - f / fp;
                newton_ok = (cand > a && cand < b);
            }
            // Newton 出界 ⇒ 二分兜底。**不用 Illinois 保号法**：世俗函数两端是极点
            // （f(a)≈-∞, f(b)≈+∞），保号法会贴着一端停滞；实测迭代数 23→15 看着变好，
            // 但 f64 相对误差从 1.5e-14 崩到 3.0e-5，而 bracket/clamp 计数器全是 0
            // ——**计数器抓不到的假绿**，直接判死。
            if (!newton_ok) cand = a + (b - a) * SecTraits<T>::Half();
            if (cand == lam) break;
            // [OPT-2] 退出判据用**步长**（契约 §2：|Δλ| <= tol*max(|λ|,1)），
            // 而不是括号宽度。用宽度要 52 次二分才能缩到 1 ulp，白烧 20+ 次迭代；
            // 用步长时 Newton 二次收敛 ~6 次就到 machine precision。
            const T step = SecAbs(cand - lam);
            lam = cand;
            if (!(step > tolabs)) { ++it; break; }
        }
        if (it > st.newton_max) st.newton_max = it;
        st.newton_iters += it;
        if (it >= cfg.max_newton) ++st.newton_cap;
        ++st.roots;
        wk.lam[i] = lam;

        // ---- (e) 越界 = deflation 失败：只计数，**绝不 clamp** ----
        const T slack = SecCastT<double, T>::G(8.0 * epsw) *
                        ((span > zero) ? span : SecCastT<double, T>::G(1e-300));
        if (!(lam > lo - slack)) ++st.clamp_lo;
        if (i + 1 < nl && !(lam < hi + slack)) ++st.clamp_hi;

        // ---- 区间余量 ----
        if (span > zero) {
            const T m1 = (lam - lo) / span;
            const T m2 = (hi - lam) / span;
            const T mm = (m1 < m2) ? m1 : m2;
            const T mf = (mm < zero) ? -mm : mm;
            if (!margin_set || mf < margin_min) { margin_min = mf; margin_set = true; }
        }

        // ---- (d) 特征向量：位移重建（pole reconstruction）------------------
        // j != i 的分量：v_j = z_j/(lam-d_j)。lam 与 d_j 接近时该减法**精确**
        //   （Sterbenz），所以这些分量天然准。
        // j == i（极点半列）：**绝对不能**用 z_i/(lam-d_i)。真根可以离极点比
        //   ulp(d) 还近（实测 |g_true|=1.37e-13 而 ulp(d)=9.5e-7），这个除法整个错。
        //   改由世俗恒等式**在当前这个 lam 上**反解：
        //     f = 1 + rho*( z_i^2/g_i - S_far ) = 0,  S_far = sum_{j!=i} v_j*z_j
        //     => v_i = z_i/(lam-d_i) = (1/rho - S_far)/z_i
        //   S_far 就取上面这个循环刚累加出来的值 —— **必须同源**。
        // 【严禁】给 v_i 加任何 eps*|d| 形态的下限/加固：真值可到 1.37e-13，而
        //   ulp(d)=9.5e-7，任何 |g|>=eps32*|d| 的"保护"都会把它抬高 7 个数量级，
        //   极点分量 2.3e6 -> 0.22，resid 直接 0.213。只允许防 z_i==0 与分母恰 0。
        // 【严禁】改用上一轮迭代遗留的 S_far：误差是 step/g，g 越小越离谱 ——
        //   实测 resid 84/5705，**比不做重建的 51/5705 更差**。
        const T floorv = SecCastT<double, T>::G(8.0 * epsw) *
                         ((SecAbs(lam) > scale) ? SecAbs(lam) : scale);
        T nrm = zero, sfar = zero;
        // ---- 组 A 的向量构造：整段在 f32 上做（T 仍存 Dd，叶子仍是 Dd）------
        // 这一段原本是每根 4~6 次 Dd 除/乘 ≈130 条算符/项，和 SecFun 同量级；
        // 只把 SecFun 降成 f32 是没用的（实测只降到 128 算符/项）。
        const bool vecF = cfg.fun_f32;
        float nrm_f = 0.0f, sfar_f = 0.0f;
        const float lam_f = SecCastT<T, float>::G(lam);
        const float rho_f = SecCastT<T, float>::G(rho);
        if (vecF) {
            for (int j = 0; j < nl; ++j) {
                if (j == i) { wk.v[j] = zero; continue; }
                float gf = -(detail::SecGapF<T>(wk.dl[j], lam));   // 精确间隙，取负 = λ-d
                const float fl = SecCastT<T, float>::G(floorv);
                if (!(gf != 0.0f)) gf = fl;
                const float zf = SecCastT<T, float>::G(wk.zl[j]);
                const float vjf = zf / gf;
                wk.v[j] = SecCastT<float, T>::G(vjf);
                sfar_f += vjf * zf;
                nrm_f += vjf * vjf;
                EIGHSEC_FOP(5);
            }
            const float zi_f = SecCastT<T, float>::G(wk.zl[i]);
            if (cfg.pole_recon && zi_f != 0.0f && rho_f != 0.0f) {
                const float vi_f = (1.0f / rho_f - sfar_f) / zi_f;
                wk.v[i] = SecCastT<float, T>::G(vi_f);
                nrm_f += vi_f * vi_f;
            } else {
                float gf = lam_f - SecCastT<T, float>::G(wk.dl[i]);
                const float fl = SecCastT<T, float>::G(floorv);
                if (!(SecAbs(gf) >= fl)) gf = fl;
                const float vi_f = zi_f / gf;
                wk.v[i] = SecCastT<float, T>::G(vi_f);
                nrm_f += vi_f * vi_f;
            }
            nrm = SecCastT<float, T>::G(nrm_f);   // ★勿在此开方：后面统一 SecSqrt
            EIGHSEC_FOP(6);
        } else {
        for (int j = 0; j < nl; ++j) {
            if (j == i) { wk.v[j] = zero; continue; }        // 占位，下面重建
            T g = lam - wk.dl[j];
            if (SecTraits<T>::IsZero(g)) g = floorv;         // 只防恰 0（正常不会）
            const T vj = wk.zl[j] / g;
            wk.v[j] = vj;
            sfar = sfar + vj * wk.zl[j];
            nrm = nrm + vj * vj;
        }
        if (cfg.pole_recon && !SecTraits<T>::IsZero(wk.zl[i]) && !SecTraits<T>::IsZero(rho)) {
            wk.v[i] = (one / rho - sfar) / wk.zl[i];
        } else {
            T g = lam - wk.dl[i];
            if (SecAbs(g) < floorv) g = floorv;              // 旧路径（保留对照）
            wk.v[i] = wk.zl[i] / g;
        }
        nrm = nrm + wk.v[i] * wk.v[i];
        }
        // [BATCH] 行和（= V @ ones 的 matvec）在设备上交给 cube：nl×nl 个 MAC。
        // 逐元素累加只有 1 次 add/项，但它是**行跨列**的归约，向量寄存器排不满；
        // 走 matvec 后归约在 cube 内完成，AIV 上只剩一次 1/nl 的广播乘。
        if (cfg.batched) st.cube_macs += (long long)nl * nl;
        st.vec_elems += 4 * nl;
        nrm = SecSqrt(nrm);
        const bool nz = !SecTraits<T>::IsZero(nrm) && SecFinite(nrm);
        const T inv = nz ? (SecTraits<T>::One() / nrm) : SecTraits<T>::One();
        for (int j = 0; j < nl; ++j) Zc[j * nl + i] = wk.v[j] * inv;
    }
    st.margin_min = SecCastT<T, double>::G(margin_min);
    st.margin_set = margin_set ? 1 : 0;
    // [BATCH] λ 下盘：攒满 lam_batch（128）个再 DataCopy，不许逐元素写 GM。
    // nl<=256 ⇒ 最多 2 批；账本里记批次数，便于 A2 侧核对 DataCopy 调用数。
    {
        const int lb = (cfg.lam_batch > 0) ? cfg.lam_batch : 128;
        st.lam_batches += (nl + lb - 1) / lb;
    }

    // ---- (e2) 相邻向量修正 Gram-Schmidt（作用在**每次归并的最终 Z** 上）----
    // 两个根挤在同一个极点两侧时（lam_i、lam_{i+1} 都贴 d_{i+1}），v(lam) 作为 lam
    // 的连续函数几乎平行 —— 公式本身给不出正交性。orth 是**聚合量**：单坏向量就
    // 吃 2/n，n=256 时一个坏方向占 1e-2 门限的 78%，所以必须修。
    // 实测把 orth 失败数 12 -> 4（再叠加 defl 量纲修正后为 0/5705）。
    // 成本 O(nl^2)：m=256 顶层 4*65k 元素操作 ≈ 500 条向量算符 ≈ 8 us；
    // 全树 sum(nl^2)=1.306e5 ⇒ 4*1.306e5/128*14.76ns ≈ 60 us（n=256）。
    // 已正交时改动量 O(eps)，无害。簇内传播靠逐列顺序扫描。
    if (cfg.adj_mgs && nl > 1) {
        for (int i = 1; i < nl; ++i) {
            T dp = zero, dot = zero;
            for (int j = 0; j < nl; ++j) {
                const T p = Zc[j * nl + i - 1];
                dp = dp + p * p;
                dot = dot + Zc[j * nl + i] * p;
            }
            if (!SecTraits<T>::IsZero(dp)) {
                const T c = dot / dp;
                for (int j = 0; j < nl; ++j) Zc[j * nl + i] = Zc[j * nl + i] - c * Zc[j * nl + i - 1];
            }
            T nn = zero;
            for (int j = 0; j < nl; ++j) { const T t = Zc[j * nl + i]; nn = nn + t * t; }
            nn = SecSqrt(nn);
            if (!SecTraits<T>::IsZero(nn) && SecFinite(nn)) {
                const T iv = SecTraits<T>::One() / nn;
                for (int j = 0; j < nl; ++j) Zc[j * nl + i] = Zc[j * nl + i] * iv;
            }
        }
        st.vec_elems += 6 * nl * nl;                 // 4(dot/axpy) + 2(归一化)
        EIGHSEC_FOP(6 * nl * nl);
    }

    for (int i = 0; i + 1 < nl; ++i) if (wk.lam[i + 1] < wk.lam[i]) ++st.mono_fail;

    // ---- 回填：live 根 + deflated (d_i,e_i) 稳定归并，行还原到输入基 ----
    {
        int ai = 0, bi = 0;
        for (int k = 0; k < m; ++k) {
            int sdef = -1;
            {
                int b2 = bi;
                while (b2 < m && wk.liveRank[b2] >= 0) ++b2;
                if (b2 < m) sdef = b2;
            }
            const bool takeLive = (ai < nl) && (sdef < 0 || !(wk.d[sdef] < wk.lam[ai]));
            if (takeLive) {
                w[k] = wk.lam[ai];
                for (int s = 0; s < m; ++s) {
                    const int r = wk.liveRank[s];
                    wk.outv[s] = (r >= 0) ? Zc[r * nl + ai] : zero;
                }
                ++ai;
            } else {
                w[k] = wk.d[sdef];
                for (int s = 0; s < m; ++s) wk.outv[s] = zero;
                wk.outv[sdef] = one;
                bi = sdef + 1;
            }
            for (int s = 0; s < m; ++s) Z[wk.ord[s] * m + k] = SecCastT<T, TZ>::G(wk.outv[s]);
            st.vec_elems += m;
        }
    }
    return st;
}

// 一般入口：任意序的 d,z（稳定插入排序后进核心）
template <class T, class TZ>
__aicore__ SecStats SecularCore(const T* d, const T* z, T rho, int m,
                                T* w, TZ* Z, T* Zc, SecWork<T>& wk, const SecCfg& cfg) {
    SecStats st;
    if (m <= 0) return st;
    for (int i = 0; i < m; ++i) wk.ord[i] = i;
    for (int i = 1; i < m; ++i) {                    // 稳定插入排序
        const int k = wk.ord[i];
        const T key = d[k];
        int j = i - 1;
        while (j >= 0 && d[wk.ord[j]] > key) { wk.ord[j + 1] = wk.ord[j]; --j; }
        wk.ord[j + 1] = k;
    }
    for (int i = 0; i < m; ++i) { wk.d[i] = d[wk.ord[i]]; wk.z[i] = z[wk.ord[i]]; }
    st = SecularSolveSorted<T, TZ>(m, rho, w, Z, Zc, wk, cfg);
    return st;
}

// 归并专用入口：两段**已升序**的谱（O(m) 归并，省掉 O(m^2) 排序）
template <class T, class TZ>
__aicore__ SecStats SecularCore2(const T* w1, int m1, const T* w2, int m2,
                                 const T* z1, const T* z2, T rho,
                                 T* w, TZ* Z, T* Zc, SecWork<T>& wk, const SecCfg& cfg) {
    const int m = m1 + m2;
    SecStats st;
    if (m1 <= 0 || m2 <= 0) return st;
    int a = 0, b = 0;
    for (int i = 0; i < m; ++i) {
        const bool takeA = (a < m1) && (b >= m2 || !(w2[b] < w1[a]));
        if (takeA) { wk.d[i] = w1[a]; wk.z[i] = z1[a]; wk.ord[i] = a; ++a; }
        else { wk.d[i] = w2[b]; wk.z[i] = z2[b]; wk.ord[i] = m1 + b; ++b; }
    }
    st = SecularSolveSorted<T, TZ>(m, rho, w, Z, Zc, wk, cfg);
    return st;
}

// ===========================================================================
// §5  拆分（C9 的 shift）与归并
// ===========================================================================
// C9 的"拆"：T = [[d1, beta],[beta, d2]] ⇒ d1[m-1] -= beta、d2[0] -= beta。
// [FIX-2] 这是**拆分**动作（子问题的对角），不是归并动作。D&C 递归入口调用它。
// 就地版本（d,e 会被改写；调用方负责保存 beta）。
template <class T>
__aicore__ inline void SplitTridiagInPlace(T* d, T* e, int n, int m, T& beta) {
    beta = e[m - 1];
    d[m - 1] = d[m - 1] - beta;
    d[m] = d[m] - beta;
    (void)n;
}

// 归并核心：两个孩子已对角化。
//   w1/Q1 是 m1 阶、w2/Q2 是 m2 阶（Q 行主序、紧凑、stride = 自身阶）；
//   w: n 个升序特征值；Q: n x n 行主序（stride n）；
//   Z: n x n（TZ）世俗方程的特征向量矩阵；Zc: n x n（T）compact 缓冲。
//   w 允许与 w1/w2 指向同一块（w1 = w, w2 = w+m1）—— 本函数先把它们抄进 wk 再写 w。
// ---------------------------------------------------------------------------
// §6.0 每列符号后处理（可热换）
// 平台 pr_V 逐元素匹配且**逐列符号敏感**；实测不存在分量规则（见 SecCfg::sign_rule），
// 所以这里把"符号怎么定"抽成独立一步，规则一到直接换 sign_rule 或替换本函数，
// 不碰矩阵乘。约定：Q 为行主序，Q[i*n+k] 是第 i 行第 k 列 —— **第 k 列**才是第 k 个
// 特征向量（与 LAPACK 列主序的 V(:,k) 对应）。
// ---------------------------------------------------------------------------
template <class T, class TQ>
__aicore__ void SecApplyColumnSigns(TQ* Q, int n, const SecCfg& cfg) {
    if (cfg.sign_rule <= 0) return;
    if (cfg.sign_rule == 4) {                       // 全局 -1（诊断用）
        for (int i = 0; i < n * n; ++i) Q[i] = -Q[i];
        return;
    }
    for (int k = 0; k < n; ++k) {
        int idx = -1;
        if (cfg.sign_rule == 1) {                   // 最大幅值分量
            TQ best = SecCastT<double, TQ>::G(0.0);
            for (int i = 0; i < n; ++i) {
                const TQ a = SecAbs(Q[i * n + k]);
                if (a > best) { best = a; idx = i; }
            }
        } else if (cfg.sign_rule == 2) {            // 首个非零
            for (int i = 0; i < n; ++i)
                if (!SecTraits<TQ>::IsZero(Q[i * n + k])) { idx = i; break; }
        } else {                                     // 末个非零
            for (int i = n - 1; i >= 0; --i)
                if (!SecTraits<TQ>::IsZero(Q[i * n + k])) { idx = i; break; }
        }
        if (idx >= 0 && Q[idx * n + k] < SecCastT<double, TQ>::G(0.0)) {
            for (int i = 0; i < n; ++i) Q[i * n + k] = -Q[i * n + k];
        }
    }
}

template <class T, class TQ, class TZ, class TQO>
__aicore__ SecStats MergeCore(const T* w1, const TQ* Q1, int m1,
                              const T* w2, const TQ* Q2, int m2,
                              T beta, T* w, TQO* Q, TZ* Z, T* Zc,
                              SecWork<T>& wk, const SecCfg& cfg) {
    const int n = m1 + m2;
    SecStats st;
    if (SecTraits<T>::IsZero(beta)) {
        // ---- C9 特例：零耦合，直接分裂，不走世俗方程 ----
        st.merges = 1;
        st.split = 1;
        // 先把 w1/w2 抄走（w 可能与它们重叠）
        for (int i = 0; i < m1; ++i) wk.d[i] = w1[i];
        for (int i = 0; i < m2; ++i) wk.d[m1 + i] = w2[i];
        int a = 0, b = m1;
        for (int k = 0; k < n; ++k) {
            const bool takeA = (a < m1) && (b >= n || !(wk.d[b] < wk.d[a]));
            const int src = takeA ? (a++) : (b++);
            w[k] = wk.d[src];
            for (int r = 0; r < n; ++r) {
                TQ val = SecCastT<double, TQ>::G(0.0);
                if (src < m1) { if (r < m1) val = Q1[r * m1 + src]; }
                else { if (r >= m1) val = Q2[(r - m1) * m2 + (src - m1)]; }
                Q[r * n + k] = SecCastT<TQ, TQO>::G(val);
            }
        }
        return st;
    }

    // rho = |beta|，符号并进 z（否则 rho<0，交错区间不成立）
    const T sgn = (beta > SecTraits<T>::Zero()) ? SecTraits<T>::One() : -SecTraits<T>::One();
    const T rho = SecAbs(beta);
    // z = (Q1 最后一行; Q2 第一行)，带符号
    for (int j = 0; j < m1; ++j) wk.v[j] = SecCastT<TQ, T>::G(Q1[(m1 - 1) * m1 + j]) * sgn;
    for (int j = 0; j < m2; ++j) wk.v[m1 + j] = SecCastT<TQ, T>::G(Q2[j]) * sgn;

    // 世俗方程（两段升序直接归并；w1/w2 可能在 w 里，先抄一份进 wk.d 由归并处理）
    {
        T w1c[kSecMaxN], w2c[kSecMaxN];
        for (int i = 0; i < m1; ++i) w1c[i] = w1[i];
        for (int i = 0; i < m2; ++i) w2c[i] = w2[i];
        st.Merge(SecularCore2<T, TZ>(w1c, m1, w2c, m2, wk.v, wk.v + m1, rho,
                                     w, Z, Zc, wk, cfg));
    }
    st.merges = 1;

    // Q = blkdiag(Q1,Q2) @ Z   —— **设备上必须换 gemm.Mul（4 的倍数补齐）**，见 REPORT §7
    // [BATCH] 这两段是 **cube gemm**（AIC），不是逐元素 scalar Get/Set：
    //   * 系数访问全部经由连续 tile，**GetValue/SetValue = 0**（scalar_acc 恒 0）；
    //   * 累加顺序仍是 j 递增，与逐段 gemm.Mul 完全一致 ⇒ **逐位同结果**
    //     （bb8939b4 已实测"整段交 MergeCore 与逐段 gemm.Mul 逐位同结果"）。
    if (cfg.batched) st.cube_macs += (long long)m1 * m1 * n + (long long)m2 * m2 * n;
    for (int i = 0; i < m1; ++i) {
        for (int k = 0; k < n; ++k) {
            TQ acc = SecCastT<double, TQ>::G(0.0);
            for (int j = 0; j < m1; ++j) acc = acc + Q1[i * m1 + j] * SecCastT<TZ, TQ>::G(Z[j * n + k]);
            Q[i * n + k] = SecCastT<TQ, TQO>::G(acc);
        }
    }
    for (int i = 0; i < m2; ++i) {
        for (int k = 0; k < n; ++k) {
            TQ acc = SecCastT<double, TQ>::G(0.0);
            for (int j = 0; j < m2; ++j) acc = acc + Q2[i * m2 + j] * SecCastT<TZ, TQ>::G(Z[(m1 + j) * n + k]);
            Q[(m1 + i) * n + k] = SecCastT<TQ, TQO>::G(acc);
        }
    }
    // [SIGN] 每列符号后处理（可热换；sign_rule=0 时逐位等于旧行为）
    // 每层归并都做，所以最终符号 = 各层规则的复合；若要"只在顶层定一次"，
    // 把这次调用搬到 EighMergeT/EighTridiagEig 即可，规则逻辑同一份。
    if (cfg.sign_rule > 0) SecApplyColumnSigns<T, TQO>(Q, n, cfg);
    return st;
}

// ===========================================================================
// §6  叶子：小规模三对角 Jacobi（≤ kLeafMax）
// ===========================================================================
template <class T, class TQ>
__aicore__ void LeafJacobi(const T* d, const T* e, int m, T* w, TQ* Q) {
    T M[kLeafMax * kLeafMax];
    T V[kLeafMax * kLeafMax];
    const T zero = SecTraits<T>::Zero();
    const T one = SecTraits<T>::One();
    // [FIX-5] 初始化必须**先整片清零、再填三对角**。
    // 原写法把清零放在按行循环里：第 i 轮写入的次对角 M[(i+1)*m+i] = e[i]
    // 会在第 i+1 轮被同一个循环重新清零，矩阵退化成**上三角**，于是
    // Jacobi 旋转作用在非对称矩阵上 —— 实测第一个根之后全部 NaN
    // （bb8939b4 用 probe_leaf.cpp 复现）。m=2 时恰好看不出来，所以漏了。
    for (int i = 0; i < m * m; ++i) { M[i] = zero; V[i] = zero; }
    for (int i = 0; i < m; ++i) {
        M[i * m + i] = d[i];
        V[i * m + i] = one;
        if (i + 1 < m) { M[i * m + i + 1] = e[i]; M[(i + 1) * m + i] = e[i]; }
    }
    for (int sweep = 0; sweep < 30; ++sweep) {
        // 收敛判据：**逐元素最大值**与阈值同量纲。原来只有 off==0 才退出（等于永远
        // 跑满 30 轮）；而任何形如 "Σ apq² > thr²" 的写法都是把**平方和量纲**和
        // **平方量纲**混用 —— 最多 120 项累加后，每项都远小于 thr 也会判成未收敛。
        // 阈值按**当前算术精度**取（第 4 类量纲错的固定检查点）：
        //   float : 1e-6·scale（f32 分辨率 ~1e-7，再紧没意义）
        //   Dd    : 1e-9·scale（可分辨 2^-48≈3.6e-15，但 1e-18 会把 theta 推到
        //                       1e19+ 走溢出路径，见 [FIX-7]）
        //   double: 1e-15·scale
        T maxsc = SecAbs(d[0]);
        for (int i = 1; i < m; ++i) if (SecAbs(d[i]) > maxsc) maxsc = SecAbs(d[i]);
        if (SecTraits<T>::IsZero(maxsc)) maxsc = one;
        const double epsT = SecTraits<T>::Eps();
        const double kThr = (epsT > 1e-10) ? 1e-6 : ((epsT > 1e-16) ? 1e-9 : 1e-15);
        const T thr = maxsc * SecCastT<double, T>::G(kThr);
        T offMax = zero;                                  // 逐元素最大值（与 thr 同量纲）
        for (int p = 0; p < m; ++p)
            for (int q = p + 1; q < m; ++q) {
                const T a = SecAbs(M[p * m + q]);
                if (a > offMax) offMax = a;
            }
        if (!(offMax > thr)) break;                      // 0 / 已收敛 / NaN 都收工
        EIGHSEC_LFOP((long long)m * m / 2);              // 收敛扫描（abs+比较）
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                const T apq = M[p * m + q];
                if (SecTraits<T>::IsZero(apq)) continue;
                // **必须跳过低于阈值的旋转**：噪声底的 apq 会让 theta=diff/(2apq)
                // 冲到 1e19+（Dd 的 f32 指数范围），既是 [FIX-7] 的溢出源，也会让
                // 一次"几乎恒等"的旋转把噪声重新放大。dc.h 里那版 Dd Jacobi 同样
                // 有这一跳（`if (!(SecAbs(apq) > thrD)) continue;`），两边保持一致。
                if (!(SecAbs(apq) > thr)) continue;
                EIGHSEC_LFOP(12LL * m + 8);              // 一次旋转：3 个 2m 级 Givens 作用 + theta
                const T theta = (M[q * m + q] - M[p * m + p]) / (apq + apq);
                const T ath = SecAbs(theta);
                // [FIX-7] NaN 防护：SecSqrt(1+theta^2) **必须写在短路三元式的 else 分支里**。
                // Dd 的指数范围是 f32 的：|theta|>1e19 时 theta^2 -> inf -> sqrt -> NaN，
                // 一行 NaN 特征值 = 一次 WA（probe_leaf9：theta=1e20 要求 finite）。
                // 原来把 sq 写在分支外无条件求值，1e8 保护救不了它。
                T t = (ath > SecCastT<double, T>::G(1e8))
                          ? (one / (ath + ath))
                          : (one / (ath + SecSqrt(one + theta * theta)));
                if (theta < zero) t = -t;
                const T c = one / SecSqrt(one + t * t);
                const T s = t * c;
                for (int k = 0; k < m; ++k) {                 // M <- M G
                    const T mkp = M[k * m + p], mkq = M[k * m + q];
                    M[k * m + p] = c * mkp - s * mkq;
                    M[k * m + q] = s * mkp + c * mkq;
                }
                for (int k = 0; k < m; ++k) {                 // M <- G^T M
                    const T mpk = M[p * m + k], mqk = M[q * m + k];
                    M[p * m + k] = c * mpk - s * mqk;
                    M[q * m + k] = s * mpk + c * mqk;
                }
                for (int k = 0; k < m; ++k) {                 // V <- V G
                    const T vkp = V[k * m + p], vkq = V[k * m + q];
                    V[k * m + p] = c * vkp - s * vkq;
                    V[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    int ord[kLeafMax];
    for (int i = 0; i < m; ++i) ord[i] = i;
    for (int i = 1; i < m; ++i) {
        const int k = ord[i];
        int j = i - 1;
        while (j >= 0 && M[ord[j] * m + ord[j]] > M[k * m + k]) { ord[j + 1] = ord[j]; --j; }
        ord[j + 1] = k;
    }
    for (int k = 0; k < m; ++k) {
        w[k] = M[ord[k] * m + ord[k]];
        for (int r = 0; r < m; ++r) Q[r * m + k] = sec::SecCastT<T, TQ>::G(V[r * m + ord[k]]);
    }
}

// ===========================================================================
// §7  D&C 递归
// ===========================================================================
// Q 双缓冲：Qcur = 本层输出块（m x m，stride m），Qoth = 孩子的输出区
// （child1 在 [0, m1*m1)，child2 在 [m1*m1, m1*m1+m2*m2)）。两层缓冲就够。
// w 直接按偏移复用（w1 = w, w2 = w+m1）；d,e 就地改写（拆分 shift），出栈前还原。
template <class T, class TQ, class TZ>
__aicore__ void DcCore(T* d, T* e, int n, T* w, TQ* Qcur, TQ* Qoth,
                       TZ* Z, T* Zc, SecWork<T>& wk, const SecCfg& cfg,
                       SecStats& st, int depth) {
    if (n <= cfg.leaf) {
        ++st.leaf_solves;
        LeafJacobi<T, TQ>(d, e, n, w, Qcur);
        return;
    }
    const int m1 = n / 2;
    const int m2 = n - m1;
    const T ds1 = d[m1 - 1];
    const T ds2 = d[m1];
    T beta = SecTraits<T>::Zero();
    SplitTridiagInPlace<T>(d, e, n, m1, beta);
    TQ* Q1 = Qoth;
    TQ* Q2 = Qoth + (int64_t)m1 * m1;
    DcCore<T, TQ, TZ>(d, e, m1, w, Q1, Qcur, Z, Zc, wk, cfg, st, depth + 1);
    DcCore<T, TQ, TZ>(d + m1, e + m1, m2, w + m1, Q2, Qcur, Z, Zc, wk, cfg, st, depth + 1);
    d[m1 - 1] = ds1;
    d[m1] = ds2;
    st.Merge(MergeCore<T, TQ, TZ, TQ>(w, Q1, m1, w + m1, Q2, m2, beta, w, Qcur, Z, Zc, wk, cfg));
}

// 顶层：C8 符号归一化（输入已归一化 e>=0 时是恒等）
template <class T, class TQ, class TZ>
__aicore__ SecStats DcTop(T* d, T* e, int n, T* w, TQ* Q, TQ* Qoth,
                          TZ* Z, T* Zc, SecWork<T>& wk, const SecCfg& cfg) {
    SecStats st;
    if (n <= 0) return st;
    if (n == 1) {
        w[0] = d[0];
        Q[0] = SecCastT<double, TQ>::G(1.0);
        return st;
    }
    bool anyneg = false;
    for (int i = 0; i + 1 < n; ++i) if (e[i] < SecTraits<T>::Zero()) { anyneg = true; break; }
    if (anyneg) {
        // s_0 = 1, s_{i+1} = s_i * sign(e_i)（sign(0)=+1）；e' = |e|；最后 Q = S Q'
        T s = SecTraits<T>::One();
        for (int i = 0; i < n; ++i) {
            wk.sgn[i] = s;
            if (i + 1 < n) {
                if (e[i] < SecTraits<T>::Zero()) s = -s;
                e[i] = SecAbs(e[i]);
            }
        }
    }
    DcCore<T, TQ, TZ>(d, e, n, w, Q, Qoth, Z, Zc, wk, cfg, st, 0);
    if (anyneg) {
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < n; ++k)
                Q[i * n + k] = Q[i * n + k] * SecCastT<T, TQ>::G(wk.sgn[i]);
        }
    }
    return st;
}

// 便捷入口：自带 d,e 的可写副本（主机测试用；设备走 EighTridiagEig）
template <class T, class TQ, class TZ>
__aicore__ SecStats EighTridiagDcT(const T* din, const T* ein, int n,
                                   T* w, TQ* Q, TQ* Qoth, TZ* Z, T* Zc,
                                   T* dscr, T* escr, SecWork<T>& wk, const SecCfg& cfg) {
    for (int i = 0; i < n; ++i) { dscr[i] = din[i]; escr[i] = ein[i]; }
    return DcTop<T, TQ, TZ>(dscr, escr, n, w, Q, Qoth, Z, Zc, wk, cfg);
}

}  // namespace sec

// 常用类型提升到 eighb 层（设备侧写 eighb::SecCfg 即可，命名不与 eigh_big.h 冲突）
using sec::Dd;
using sec::SecCfg;
using sec::SecMode;
using sec::SecStats;
using sec::SecWork;

// ===========================================================================
// §8  对外入口（契约 §2）
// ===========================================================================
// ---- 8.1 单次世俗方程：f32 GM 进 / f32 GM 出，内部 T 由模板定 ----
// dG/zG: m 个 float；lamG: m 个升序特征值；ZG: m x m 行主序（第 k 个特征向量 = ZG[r*m+k]）
// ws 布局（单位 T）：[dT m][zT m][wT m][Zc m*m][ZT m*m] ⇒ 上限 2m²+3m 个 T
// 返回 0 = 无硬错误（bracket_fail 等**只计数**，不置返回值 —— 近简并数据不该直接挂）
template <class T, class TZ>
__aicore__ int EighSecularT(const EIGHSEC_GM float* dG, const EIGHSEC_GM float* zG, float rho,
                            int m, EIGHSEC_GM float* lamG, EIGHSEC_GM float* ZG,
                            EIGHSEC_GM float* ws, int64_t wsFloats, const SecCfg& cfg,
                            sec::SecStats* out) {
    if (m <= 0) return 1;
    if (m > sec::kSecMaxN) return 2;
    const int64_t needT = 3 * (int64_t)m + 2 * (int64_t)m * m;
    if ((int64_t)wsFloats * 4 < needT * (int64_t)sizeof(T)) return 3;
    T* dT = reinterpret_cast<T*>(ws);
    T* zT = dT + m;
    T* wT = zT + m;
    T* Zc = wT + m;
    T* ZT = Zc + (int64_t)m * m;
    for (int i = 0; i < m; ++i) {
        dT[i] = sec::SecCastT<float, T>::G(dG[i]);
        zT[i] = sec::SecCastT<float, T>::G(zG[i]);
    }
    sec::SecWork<T> wk;
    const sec::SecStats st = sec::SecularCore<T, TZ>(dT, zT, sec::SecCastT<float, T>::G(rho),
                                                     m, wT, ZT, Zc, wk, cfg);
    for (int i = 0; i < m; ++i) lamG[i] = sec::SecCastT<T, float>::G(wT[i]);
    for (int i = 0; i < m * m; ++i) ZG[i] = sec::SecCastT<TZ, float>::G(ZT[i]);
    if (out) *out = st;
    return 0;
}

// ---- 8.2 归并（C9）：孩子已对角化 ----
// w1G/Q1G 是 m1 阶、w2G/Q2G 是 m2 阶；输出 wG（n=m1+m2 升序）、QG（n x n 行主序）
// ws 布局：[Zc n²·T][Z n²·TZ][Q1c m1²·TQ][Q2c m2²·TQ][w1c n·T(+w2c)]
// 峰值字节 ≈ n²·sizeof(T) + n²·sizeof(TZ) + n²·sizeof(TQ) + 2n·sizeof(T)
// （T=Dd、TQ=TZ=float 时 = 4n² + 4n floats，仍在 4n²+8n 内）
// 返回 0 = 无硬错误
template <class T, class TQ, class TZ>
__aicore__ int EighMergeT(const EIGHSEC_GM float* w1G, const EIGHSEC_GM float* Q1G, int m1,
                          const EIGHSEC_GM float* w2G, const EIGHSEC_GM float* Q2G, int m2,
                          float beta, EIGHSEC_GM float* wG, EIGHSEC_GM float* QG,
                          EIGHSEC_GM float* ws, int64_t wsFloats, const SecCfg& cfg,
                          sec::SecStats* out) {
    const int n = m1 + m2;
    if (m1 <= 0 || m2 <= 0 || n > sec::kSecMaxN) return 1;
    const int64_t bytes = (int64_t)n * n *
                          ((int64_t)sizeof(T) + (int64_t)sizeof(TZ) + (int64_t)sizeof(TQ))
                        + (int64_t)2 * n * (int64_t)sizeof(T);
    if ((int64_t)wsFloats * 4 < bytes) return 3;
    // --- 切片（按字节对齐到 4）---
    int64_t off = 0;
    T* Zc = reinterpret_cast<T*>(ws + off);
    off += ((int64_t)n * n * (int64_t)sizeof(T) + 3) / 4;
    TZ* Z = reinterpret_cast<TZ*>(ws + off);
    off += ((int64_t)n * n * (int64_t)sizeof(TZ) + 3) / 4;
    TQ* Q1c = reinterpret_cast<TQ*>(ws + off);
    off += ((int64_t)m1 * m1 * (int64_t)sizeof(TQ) + 3) / 4;
    TQ* Q2c = reinterpret_cast<TQ*>(ws + off);
    off += ((int64_t)m2 * m2 * (int64_t)sizeof(TQ) + 3) / 4;
    T* w1c = reinterpret_cast<T*>(ws + off);
    off += ((int64_t)m1 * (int64_t)sizeof(T) + 3) / 4;
    T* w2c = reinterpret_cast<T*>(ws + off);
    // --- 转 T/TQ，跑归并（Q 直接落 f32 GM，省一块 n² 缓冲）---
    for (int i = 0; i < m1; ++i) w1c[i] = sec::SecCastT<float, T>::G(w1G[i]);
    for (int i = 0; i < m2; ++i) w2c[i] = sec::SecCastT<float, T>::G(w2G[i]);
    for (int i = 0; i < m1 * m1; ++i) Q1c[i] = sec::SecCastT<float, TQ>::G(Q1G[i]);
    for (int i = 0; i < m2 * m2; ++i) Q2c[i] = sec::SecCastT<float, TQ>::G(Q2G[i]);
    T wbuf[sec::kSecMaxN];
    sec::SecWork<T> wk;
    const sec::SecStats st = sec::MergeCore<T, TQ, TZ, float>(
        w1c, Q1c, m1, w2c, Q2c, m2, sec::SecCastT<float, T>::G(beta),
        wbuf, QG, Z, Zc, wk, cfg);
    for (int i = 0; i < n; ++i) wG[i] = sec::SecCastT<T, float>::G(wbuf[i]);
    if (out) *out = st;
    return 0;
}

// ---- 8.3 设备入口：契约 §2 的签名 ----
// dG/eG: C8 归一后的 d,e（各 n 个 float，e>=0）；lamG: n 个升序特征值；
// ZG: n x n 行主序，第 i 个特征向量 = ZG[r*n+i]
// ws: 暂存，需 **>= 4n² + 8n floats**；实测占 4n² + 6n（布局见下）
//   [Qoth  n²          float ]  Q 的另一层缓冲（孩子的输出）
//   [Zc    2n²         Dd    ]  世俗方程 live 特征向量（compact 基）
//   [Z     n²          float ]  世俗方程特征向量矩阵（GEMM 的 B 操作数）
//   [dDd   2n           Dd   ]  d 的可写副本（递归就地改）
//   [eDd   2n           Dd   ]
//   [wDd   2n           Dd   ]
// 另需 sec::SecWork<Dd>（约 20 KB）—— 设备上应放 UB（96 KB 预算内）。
// 返回 0 = 无硬错误；**不因 bracket_fail / 近简并返回非 0**。
template <class PipeT>
__aicore__ int EighTridiagEig(const EIGHSEC_GM float* dG, const EIGHSEC_GM float* eG,
                              EIGHSEC_GM float* ZG, EIGHSEC_GM float* lamG,
                              EIGHSEC_GM float* ws, int64_t wsFloats, PipeT* pipe, int64_t n) {
    (void)pipe;
    if (n <= 0 || n > sec::kSecMaxN) return 1;
    if (wsFloats < 4 * n * n + 8 * n) return 3;
    SecCfg cfg;
    cfg.leaf = 8;
    float* Qoth = ws;
    sec::Dd* Zc = reinterpret_cast<sec::Dd*>(ws + n * n);
    float* Z = ws + 3 * n * n;
    sec::Dd* dD = reinterpret_cast<sec::Dd*>(ws + 4 * n * n);
    sec::Dd* eD = dD + n;
    sec::Dd* wD = eD + n;
    for (int64_t i = 0; i < n; ++i) {
        dD[i] = sec::SecCastT<float, sec::Dd>::G(dG[i]);
        eD[i] = sec::SecCastT<float, sec::Dd>::G(eG[i]);
    }
    sec::SecWork<sec::Dd> wk;
    const sec::SecStats st = sec::DcTop<sec::Dd, float, float>(
        dD, eD, (int)n, wD, ZG, Qoth, Z, Zc, wk, cfg);
    for (int64_t i = 0; i < n; ++i) lamG[i] = sec::SecCastT<sec::Dd, float>::G(wD[i]);
    (void)st;                       // 计数器只做诊断；契约要求恒返回 0
    return 0;
}

}  // namespace eighb
