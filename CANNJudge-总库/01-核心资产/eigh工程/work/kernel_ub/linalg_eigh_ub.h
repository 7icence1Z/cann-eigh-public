// =============================================================================
//  work/kernel_ub/linalg_eigh_ub.h
//  eigh kernel 单矩阵核心 —— UB 全驻 + Ascend C Vector API 版（W1 交付件）
// =============================================================================
//
//  【算法】严格照 docs/架构契约-官方原型.md §5.3 / §5.4 / §6：
//    · round-robin 配对（与 ref/jacobi_ref.py::_round_robin_rounds **逐对同序**）
//    · stable Givens（hypot 防上溢 + apq==0 短路）
//    · A 与 Q 施加**同一个** J
//    · 末尾 MGS 重正交 Q（契约 §6：必需，不可省）
//    · 特征值非降序 + Q 列同步置换
//
//  【决定整体结构的两个实测事实（在 cann-9.0.0 头文件里核对，出处见 README §4）】
//    1) 910B（dav_c220）**没有 Scatter**：
//       asc/impl/basic_api/dav_c220/kernel_operator_vec_scatter_impl.h:39
//         `ASCENDC_REPORT_NOT_SUPPORT(false, "Scatter");`
//       → "把算好的行写回列"的跨步**散写**无法用向量指令完成。
//    2) 910B **有 Gather**（Level-2 `Gather(dst, src, srcOffset, srcBaseAddr, count)`，
//       dav_c220 落到 `vgather`，见 impl/.../dav_c220/kernel_operator_vec_gather_impl.h:71）
//       → 跨步**读**可以用一条向量指令完成。
//
//  【本实现的结构：整轮（round）粒度 + 两步全矩阵遍历】
//    对称矩阵有 A[i*n+j] == A[j*n+i]，即"列 p"与"行 p"是同一条数值、只是访问模式不同；
//    二维 Jacobi 的两侧乘法里必有一侧是跨步的。于是：
//      Pass B（列侧，A ← A·J）：逐行处理；每行用 **1 次 Gather** 取"本行按本轮配对置换后的副本"，
//                              再用整行向量运算合成，**写回是连续写**；
//      Pass A（行侧，A ← Jᵀ·A）：逐对把**两整行**（连续）做向量合成 → **零 Gather**；
//      2×2 块用轮前的 (app,aqq,apq) 精确修正（与契约 §5.4/参考实现同口径）。
//    → 热循环里**没有一次 GetValue/SetValue 逐元素访问**：跨步访存只出现在 Gather 里。
//
//  【整轮一起施加】每轮先把 n/2 个不相交对的 (c,s) 一次算完，再整轮施加——
//    与参考实现"每轮 n/2 个不相交对同时旋转"完全等价（对之间不相交，施加顺序无影响）。
//
//  【MGS】契约要求的是"对 Q 的**列**做 MGS"。实现方式：先转置 Q（n 次 Gather + n 次连续写），
//    转置后"列"变成"行"，MGS 主体全程连续向量运算（零 Gather），最后再转置回 Q。
//
//  【尚未编译验证】本文件在 910B / ASC 环境**尚未编译**（本机无 cmake、无 ASC 代码生成）。
//    已用 ub_sim.h + algo_reference.cpp 让**同一份源码**在 g++ 下真实执行做算法自证（README §5）。
// =============================================================================
#pragma once

#if defined(EIGH_UB_SIM)
#include "ub_sim.h"           // 本机 g++ 自证用模拟层（测试件，非交付件）
#else
#include "kernel_operator.h"  // 真机：CANN Ascend C
#endif

namespace EighUb {

using namespace AscendC;

// ---------------------------------------------------------------- 可调参数
#ifndef EIGH_UB_MAX_N
#define EIGH_UB_MAX_N 128                // 契约 §5.1：UB 全驻上限（n=128 时 A+Q=128KB）
#endif
#ifndef EIGH_UB_GATHER_OFFSET_BYTES
#define EIGH_UB_GATHER_OFFSET_BYTES 1    // Gather 的 srcOffset 单位：1=字节（默认；见 README §4.5）
#endif
#ifndef EIGH_UB_USE_GATHER
#define EIGH_UB_USE_GATHER 1             // 0 = 退化逐元素跨步访问（仅 CPU 域兜底，非性能路径）
#endif

constexpr int32_t kFp32PerRepeat = 64;   // 256B / 4B
constexpr int32_t kFp32PerBlock  = 8;    // 32B / 4B
constexpr float   kTinyF         = 1.0e-38f;

// ---------------------------------------------------------------------------
//  ★ 行距（leading dimension）必须 32B 对齐
//  真机/CPU 孪生实测：任何 Vector API 的 tensor **起始地址必须 32B 对齐**
//  （kernel_npu_debug.h:109 CheckTensorAlignment，报错样例 "current start address is 1156"）。
//  若直接用 ld = n，则 n 不是 8 的倍数时行视图 A[i*n] 起始地址 4*i*n 就不是 32 的倍数 -> 非法。
//  因此内部统一用 ld = ceil(n/8)*8 作为行距；列 [n, ld) 是填充，**内核从不读写**。
//  → 调用方须按 `EighUbRequiredElems(n)` 大小分配 A/Q（n=8 的倍数时 ld==n，与旧约定完全一致）。
// ---------------------------------------------------------------------------
__aicore__ inline int64_t EighUbLeadingDim(int64_t n) { return (n + 7) / 8 * 8; }
__aicore__ inline int64_t EighUbRequiredElems(int64_t n) { return n * EighUbLeadingDim(n); }

// 小暂存区布局（单位：float 个数）—— 与 EighUbCore 中逐段声明严格一致（段长 = ld）
//   35 段长度 ld 的 float  +  T1/T2 各 (ld+64)  +  acc(64) + part(16)  +  7 段长度 ld 的 int32
constexpr int32_t kScratchFloatsPerLd = 44;
constexpr int32_t kScratchFloatsConst = 256;

__aicore__ inline int32_t EighUbScratchFloats(int64_t n) {
    return static_cast<int32_t>(kScratchFloatsPerLd * EighUbLeadingDim(n)) + kScratchFloatsConst;
}

// =============================================================================
//  0. 基础工具
// =============================================================================

// 标量开方：走 1 元素向量 Sqrt（真机可用，不依赖 sqrtf 标量实现）
__aicore__ inline float SqrtScalarV(const LocalTensor<float>& t) {
    Sqrt(t, t, 1);
    return t.GetValue(0);
}

// ---------------------------------------------------------------------------
//  Round-robin 配对：参考实现 ref/jacobi_ref.py::_round_robin_rounds 的逐对同序等价闭式
//
//   参考实现（每轮 m2/2 个不相交对；含虚拟索引的对被丢弃）：
//       m2 = n (n 偶) / n+1 (n 奇) ;  base = m2 - 1 ;  轮 r ∈ [0, m2-1)
//          对 (base, r)
//          对 i = 1..m2/2-1 : ((r+i) mod base, (r-i) mod base)
//   本函数按"矩阵位置 x"表述（等价且可向量化）：
//       x == base                        -> partner = r
//       i = (x - r) mod base
//            i == 0                       -> partner = base
//            else                         -> partner = (2r - x) mod base
//       partner >= n（虚拟索引）          -> 自配对（= 该对被丢弃，本轮该位置不旋转）
//   等价性由 algo_reference.cpp::CheckPairTable 对 n=1..48 的全部轮次逐对比对实测通过。
// ---------------------------------------------------------------------------
__aicore__ inline int64_t PartnerOf(int64_t n, int64_t r, int64_t x) {
    const int64_t m2 = (n % 2 == 0) ? n : (n + 1);
    const int64_t base = m2 - 1;
    int64_t partner;
    if (x == base) {
        partner = r;
    } else {
        int64_t i = (x - r) % base;
        if (i < 0) i += base;
        if (i == 0) {
            partner = base;
        } else {
            partner = (2 * r - x) % base;
            if (partner < 0) partner += base;
        }
    }
    if (partner >= n) partner = x;
    return partner;
}

// 一趟 sweep 的轮数（= len(_round_robin_rounds(n))）
__aicore__ inline int64_t RoundCountOf(int64_t n) {
    const int64_t m2 = (n % 2 == 0) ? n : (n + 1);
    return m2 - 1;
}

// ---------------------------------------------------------------------------
//  向量化"条件/符号"惯用法（不依赖 Compare/Select，只用基础 Vector API 家族）
//      sgn(x)   = x / (|x| + TINY)        ∈ {-1, 0, +1}   （|x| 为正常数时精确等于 ±1）
//      unit(x)  = 1 - |sgn(x)|            ∈ {0, 1}        （x == 0 时为 1，否则 0）
//  用途：
//    ① sign(tau) 取 +1 @ tau==0（对齐参考实现 sign(0)=+1 的约定）
//    ② apq == 0 时把旋转短路成 (c,s)=(1,0)
//    ③ "整数式子的分支"（t0<0 / i==0 / u1>=base / partner>=n）全部退化成 ±1 后取正部
// ---------------------------------------------------------------------------
__aicore__ inline void MakeSignUnit(const LocalTensor<float>& x, const LocalTensor<float>& sgn,
                                    const LocalTensor<float>& unit, const LocalTensor<float>& tmp,
                                    const LocalTensor<float>& oneF, int32_t cnt) {
    Abs(tmp, x, cnt);              // |x|
    Adds(tmp, tmp, kTinyF, cnt);   // |x| + TINY > 0
    Div(sgn, x, tmp, cnt);         // ±1 或 0
    Abs(tmp, sgn, cnt);            // |sgn| ∈ {0,1}
    Sub(unit, oneF, tmp, cnt);     // 1 - |sgn|
}

// 整数式子的布尔值 -> {0,1}：b = max( sgn(v + 0.5), 0 ) == (v >= 0)；v 为整数时严格正确
__aicore__ inline void BoolOfIntZ(const LocalTensor<float>& v, const LocalTensor<float>& out,
                                  const LocalTensor<float>& zeroF, const LocalTensor<float>& tmp,
                                  int32_t cnt) {
    Adds(tmp, v, 0.5f, cnt);
    Abs(out, tmp, cnt);
    Adds(out, out, kTinyF, cnt);
    Div(out, tmp, out, cnt);       // v+0.5 > 0 -> +1 ; < 0 -> -1
    Max(out, out, zeroF, cnt);     // -> 1 / 0
}

// (v < 0) -> {0,1}：= 1 - (v >= 0)。方向与 BoolOfIntZ **相反**，勿混用。
__aicore__ inline void BoolOfNegIntZ(const LocalTensor<float>& v, const LocalTensor<float>& out,
                                     const LocalTensor<float>& oneF, const LocalTensor<float>& zeroF,
                                     const LocalTensor<float>& tmp, int32_t cnt) {
    BoolOfIntZ(v, out, zeroF, tmp, cnt);
    Sub(out, oneF, out, cnt);
}

// ---------------------------------------------------------------------------
//  归约：64 路累加器 + WholeReduceSum（避免 ReduceSum Level-2 对 sharedTmpBuffer 的容量要求）
// ---------------------------------------------------------------------------
// acc[0..63] += src[0..cnt)^2 ；prod 为长度 ≥ 64 的工作区（与 src 不同缓冲区）
__aicore__ inline void AccumSquare(const LocalTensor<float>& acc, const LocalTensor<float>& prod,
                                   const LocalTensor<float>& src, int32_t cnt) {
    int32_t off = 0;
    while (off < cnt) {
        const int32_t len = (cnt - off > kFp32PerRepeat) ? kFp32PerRepeat : (cnt - off);
        Mul(prod, src[off], src[off], len);
        Add(acc, acc, prod, len);
        off += len;
    }
}

// acc[0..63] += a[0..cnt) .* b[0..cnt)
__aicore__ inline void AccumDot(const LocalTensor<float>& acc, const LocalTensor<float>& prod,
                                const LocalTensor<float>& a, const LocalTensor<float>& b, int32_t cnt) {
    int32_t off = 0;
    while (off < cnt) {
        const int32_t len = (cnt - off > kFp32PerRepeat) ? kFp32PerRepeat : (cnt - off);
        Mul(prod, a[off], b[off], len);
        Add(acc, acc, prod, len);
        off += len;
    }
}

__aicore__ inline float ReduceAcc(const LocalTensor<float>& acc, const LocalTensor<float>& part) {
    WholeReduceSum(part, acc, kFp32PerRepeat, 1, 1, 1, kFp32PerBlock);
    return part.GetValue(0);
}

// Σ_{i,j<n} A[i][j]² —— 逐行 count=n（跳过 32B 填充列）
__aicore__ inline float SqSumRows(const LocalTensor<float>& A, int64_t n, int32_t ld,
                                  const LocalTensor<float>& acc, const LocalTensor<float>& prod,
                                  const LocalTensor<float>& part) {
    Duplicate(acc, 0.0f, kFp32PerRepeat);
    for (int64_t i = 0; i < n; ++i) {
        AccumSquare(acc, prod, A[i * ld], static_cast<int32_t>(n));
    }
    return ReduceAcc(acc, part);
}

// Σ_{i≠j} A[i][j]² —— 逐行"先平方、再把对角元精确置零后累加"，
// 避免 "ΣA² - Σdiag²" 在 float32 下的大数相减抵消（实测会让 n=16/32/100 永远判不收敛）
__aicore__ inline float OffDiagSqSum(const LocalTensor<float>& A, int64_t n, int32_t ld,
                                     const LocalTensor<float>& acc, const LocalTensor<float>& prod,
                                     const LocalTensor<float>& part) {
    Duplicate(acc, 0.0f, kFp32PerRepeat);
    for (int64_t i = 0; i < n; ++i) {
        int32_t off = 0;
        while (off < n) {
            // 必须按 <=64 分块：acc 只有 64 路，直接 Add(acc, acc, prod, n) 在 n>64 时会越界
            const int32_t len = (static_cast<int32_t>(n) - off > kFp32PerRepeat)
                                    ? kFp32PerRepeat : (static_cast<int32_t>(n) - off);
            Mul(prod, A[i * ld + off], A[i * ld + off], len);
            if (i >= off && i < off + len) prod.SetValue(i - off, 0.0f);   // 精确剔除对角元
            Add(acc, acc, prod, len);
            off += len;
        }
    }
    return ReduceAcc(acc, part);
}

__aicore__ inline float SumSqAll(const LocalTensor<float>& src, int32_t cnt,
                                 const LocalTensor<float>& acc, const LocalTensor<float>& prod,
                                 const LocalTensor<float>& part) {
    Duplicate(acc, 0.0f, kFp32PerRepeat);
    AccumSquare(acc, prod, src, cnt);
    return ReduceAcc(acc, part);
}

__aicore__ inline float DotAll(const LocalTensor<float>& a, const LocalTensor<float>& b, int32_t cnt,
                               const LocalTensor<float>& acc, const LocalTensor<float>& prod,
                               const LocalTensor<float>& part) {
    Duplicate(acc, 0.0f, kFp32PerRepeat);
    AccumDot(acc, prod, a, b, cnt);
    return ReduceAcc(acc, part);
}

// ---------------------------------------------------------------------------
//  Gather 包装（EIGH_UB_USE_GATHER=0 时退化为逐元素跨步访问：仅 CPU 域兜底，非性能路径）
//    offsets : uint32 偏移张量；baseBytes : 相对 src 起点的**字节**偏移
// ---------------------------------------------------------------------------
__aicore__ inline void GatherRow(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                 const LocalTensor<uint32_t>& offsets, uint32_t baseBytes, int32_t cnt) {
#if EIGH_UB_USE_GATHER
    Gather(dst, src, offsets, baseBytes, static_cast<uint32_t>(cnt));
#else
    const int32_t base = static_cast<int32_t>(baseBytes / sizeof(float));
    for (int32_t i = 0; i < cnt; ++i) {
        dst.SetValue(i, src.GetValue(base + static_cast<int32_t>(offsets.GetValue(i) / sizeof(float))));
    }
#endif
}

// =============================================================================
//  1. 对外接口
// -----------------------------------------------------------------------------
//  A / Q  : n*n；线性下标 i*n+j = 第 i 行第 j 列（与 src/op_kernel/eigh_kernel.cpp 同）
//  A      : 进为已按 UPLO 补全的 A_eff（未选中三角不读，由调用方保证）
//  Q      : 无需初值（内部置 I）；出为特征向量，**列** j 对应 w[j]
//  w      : 出为特征值，**非降序**
//  tol    : 收敛阈值（off_diag_F <= tol*||A_eff||_F，与参考实现同口径）
//  outSweeps    : 实际执行的完整 sweep 数（轮首判收敛，收敛则不计数 —— 与参考实现同口径）
//  outRotations : 实际施加的**非平凡**旋转个数（apq != 0 的对）；配对槽位总数 = sweeps*n(n-1)/2
// =============================================================================
__aicore__ inline void EighUbSingleMatrix(LocalTensor<float>& A, LocalTensor<float>& Q, LocalTensor<float>& w,
                                          int64_t n, float tol, int32_t maxSweeps,
                                          int32_t& outSweeps, int32_t& outRotations);

// 显式暂存区版本（scratchSmall ≥ EighUbScratchFloats(n)；scratchN2 ≥ n*n float）
__aicore__ inline void EighUbSingleMatrixEx(LocalTensor<float>& A, LocalTensor<float>& Q, LocalTensor<float>& w,
                                            const LocalTensor<float>& scratchSmall,
                                            const LocalTensor<float>& scratchN2,
                                            int64_t n, float tol, int32_t maxSweeps,
                                            int32_t& outSweeps, int32_t& outRotations);

// =============================================================================
//  2. 核心实现
// =============================================================================
__aicore__ inline void EighUbCore(LocalTensor<float>& A, LocalTensor<float>& Q, LocalTensor<float>& w,
                                  const LocalTensor<float>& S, const LocalTensor<float>& SN2,
                                  int64_t n, float tol, int32_t maxSweeps,
                                  int32_t& outSweeps, int32_t& outRotations) {
    outSweeps = 0;
    outRotations = 0;
    if (n <= 0) return;

    const int32_t cntN = static_cast<int32_t>(n);
    const int32_t ld = static_cast<int32_t>(EighUbLeadingDim(n));   // 行距（32B 对齐）
    const int32_t cntLD = ld;                                       // 行距长度（含填充列）
    (void)cntLD;
    const int32_t padRep = ld + kFp32PerRepeat;   // T1/T2 需容纳归约对齐的尾巴

    // ---------------- 暂存区布局（与 EighUbScratchFloats 对应） ----------------
    int32_t seg = 0;
    const LocalTensor<float> cvec  = S[seg]; seg += ld;   // 位置索引的 cos
    const LocalTensor<float> svec  = S[seg]; seg += ld;   // 位置索引的 sin（含配对符号）
    const LocalTensor<float> tvec  = S[seg]; seg += ld;   // 位置索引的 t（2x2 块修正用）
    const LocalTensor<float> piF   = S[seg]; seg += ld;   // partner(x)
    const LocalTensor<float> ramp  = S[seg]; seg += ld;   // x = 0..n-1
    const LocalTensor<float> loF   = S[seg]; seg += ld;
    const LocalTensor<float> hiF   = S[seg]; seg += ld;
    const LocalTensor<float> diagC = S[seg]; seg += ld;
    const LocalTensor<float> appC  = S[seg]; seg += ld;
    const LocalTensor<float> aqqC  = S[seg]; seg += ld;
    const LocalTensor<float> apqC  = S[seg]; seg += ld;
    const LocalTensor<float> sigF  = S[seg]; seg += ld;   // MakeSignUnit 输出（可复用）
    const LocalTensor<float> unitF = S[seg]; seg += ld;   // MakeSignUnit 输出（可复用）
    const LocalTensor<float> nzF   = S[seg]; seg += ld;   // nz = |sgn(apq)|
    const LocalTensor<float> srawF = S[seg]; seg += ld;   // 无符号 s（Pass A 行侧用）
    const LocalTensor<float> sgnF  = S[seg]; seg += ld;   // sign(tau)（sign(0)=+1）
    const LocalTensor<float> sigP  = S[seg]; seg += ld;   // sign(x - partner)
    const LocalTensor<float> absP  = S[seg]; seg += ld;   // |sigP|
    const LocalTensor<float> unitP = S[seg]; seg += ld;   // 1-|sigP|
    const LocalTensor<float> t0F   = S[seg]; seg += ld;
    const LocalTensor<float> bF    = S[seg]; seg += ld;   // 复用：neg / un / uge
    const LocalTensor<float> iF    = S[seg]; seg += ld;
    const LocalTensor<float> u0F   = S[seg]; seg += ld;
    const LocalTensor<float> u1F   = S[seg]; seg += ld;
    const LocalTensor<float> mF    = S[seg]; seg += ld;
    const LocalTensor<float> ringF = S[seg]; seg += ld;
    const LocalTensor<float> pfF   = S[seg]; seg += ld;
    const LocalTensor<float> valF  = S[seg]; seg += ld;
    const LocalTensor<float> tauF  = S[seg]; seg += ld;
    const LocalTensor<float> denF  = S[seg]; seg += ld;
    const LocalTensor<float> dF    = S[seg]; seg += ld;
    const LocalTensor<float> WF    = S[seg]; seg += ld;
    const LocalTensor<float> oneF  = S[seg]; seg += ld;
    const LocalTensor<float> zeroF = S[seg]; seg += ld;
    const LocalTensor<float> idxF  = S[seg]; seg += ld;
    const LocalTensor<float> T1    = S[seg]; seg += padRep;
    const LocalTensor<float> T2    = S[seg]; seg += padRep;
    const LocalTensor<float> acc   = S[seg]; seg += kFp32PerRepeat;
    const LocalTensor<float> part  = S[seg]; seg += 16;
    const LocalTensor<int32_t> offDiag    = S[seg].ReinterpretCast<int32_t>(); seg += ld;
    const LocalTensor<int32_t> offPartner = S[seg].ReinterpretCast<int32_t>(); seg += ld;
    const LocalTensor<int32_t> offLo      = S[seg].ReinterpretCast<int32_t>(); seg += ld;
    const LocalTensor<int32_t> offHi      = S[seg].ReinterpretCast<int32_t>(); seg += ld;
    const LocalTensor<int32_t> offPivot   = S[seg].ReinterpretCast<int32_t>(); seg += ld;
    const LocalTensor<int32_t> offTrans   = S[seg].ReinterpretCast<int32_t>(); seg += ld;
    const LocalTensor<int32_t> offPerm    = S[seg].ReinterpretCast<int32_t>(); seg += ld;   // 排序列置换
    (void)seg;
#if defined(EIGH_UB_DEBUG_PREP)
    printf("[DBG] core n=%d scratchFloats=%d segUsed=%d\n", (int)n, (int)EighUbScratchFloats(n), (int)seg);
#endif

    // ---------------- 0) 初始化：Q = I、常量偏移、ramp、1/0 向量 ----------------
    // T1/T2 行尾 [n, ld) 不会被任何 count=n 的算子写入；先清零，保证随行搬运进填充列的值恒为 0。
    Duplicate(T1, 0.0f, padRep);
    Duplicate(T2, 0.0f, padRep);
    Duplicate(oneF, 1.0f, cntN);
    Duplicate(zeroF, 0.0f, cntN);
    Duplicate(Q, 0.0f, static_cast<int32_t>(EighUbRequiredElems(n)));   // 含填充列，一次置零
    for (int64_t i = 0; i < n; ++i) {                      // O(n) 初始化，非热循环
        Q.SetValue(i * ld + i, 1.0f);
        ramp.SetValue(i, static_cast<float>(i));
        offDiag.SetValue(i, static_cast<int32_t>((i * ld + i) * 4));   // 字节偏移
        offTrans.SetValue(i, static_cast<int32_t>(i * ld * 4));        // 字节偏移
    }

    // ---------------- 1) ||A_eff||_F（收敛判据基准） ----------------
    T1.SetValue(0, SqSumRows(A, n, ld, acc, T2, part));
    const float normA = SqrtScalarV(T1);
    if (!(normA > 0.0f)) {                                  // 零矩阵：w=0, Q=I
        Duplicate(w, 0.0f, cntN);
        return;
    }
    const float tolAbs = tol * normA;

    // ---------------- 2) Jacobi sweeps ----------------
    const int64_t nRounds = RoundCountOf(n);
    for (int32_t sweep = 0; sweep < maxSweeps; ++sweep) {
        // 2a) 轮首收敛判据：off_F = sqrt(Σ_{i≠j}A_ij²) <= tol*||A||_F（与参考实现同口径）
        T1.SetValue(0, OffDiagSqSum(A, n, ld, acc, T2, part));
        if (SqrtScalarV(T1) <= tolAbs) break;

        for (int64_t r = 0; r < nRounds; ++r) {
#if defined(EIGH_UB_DEBUG_PREP)
            printf("[DBG] sweep=%d r=%lld\n", (int)sweep, (long long)r);
            fflush(stdout);
#endif
#if defined(EIGH_UB_DEBUG_ROUND)
            if (sweep == 0 && n <= 4) {
                printf("[DBG-R%lld-BEFORE] A:", (long long)r);
                for (int64_t i = 0; i < n; ++i) for (int64_t j = 0; j < n; ++j) printf(" %.9g", A.GetValue(i * ld + j));
                printf("\n[DBG-R%lld-BEFORE] Q:", (long long)r);
                for (int64_t i = 0; i < n; ++i) for (int64_t j = 0; j < n; ++j) printf(" %.9g", Q.GetValue(i * ld + j));
                printf("\n[DBG-R%lld-BEFORE] cvec:", (long long)r);
                printf("\n"); fflush(stdout);
            }
#endif
            const int64_t m2 = (n % 2 == 0) ? n : (n + 1);
            const float baseF = static_cast<float>(m2 - 1);
            const float rF = static_cast<float>(r);

            // ---------- 2b-1) 本轮配对结构（向量化，闭式等价于 _round_robin_rounds） ----------
            Adds(t0F, ramp, -rF, cntN);                                  // t0 = x - r
            BoolOfNegIntZ(t0F, bF, oneF, zeroF, T2, cntN);               // bF = (t0 < 0)
            Muls(iF, bF, baseF, cntN);
            Add(iF, iF, t0F, cntN);                                      // t0 + base*(t0<0) ∈ [0, base]
            // 完整取模：t0 == base 时还需再减一次 base（x == base 且 r == 0 的情形）
            Adds(dF, iF, -baseF, cntN);
            BoolOfIntZ(dF, bF, zeroF, T2, cntN);                         // bF = (i >= base)
            Muls(dF, bF, baseF, cntN);
            Sub(iF, iF, dF, cntN);                                       // i = (x-r) mod base
            MakeSignUnit(iF, sigF, unitF, T2, oneF, cntN);               // unitF = (i == 0)
            Muls(u0F, ramp, -1.0f, cntN);
            Adds(u0F, u0F, 2.0f * rF, cntN);                             // u0 = 2r - x
            BoolOfNegIntZ(u0F, bF, oneF, zeroF, T2, cntN);               // bF = (u0 < 0)
            Muls(u1F, bF, baseF, cntN);
            Add(u1F, u1F, u0F, cntN);                                    // u1 = u0 mod base 的前半步
            Adds(dF, u1F, -baseF, cntN);                                 // d = u1 - base
            BoolOfIntZ(dF, bF, zeroF, T2, cntN);                         // bF = (u1 >= base)
            Muls(dF, bF, baseF, cntN);
            Sub(mF, u1F, dF, cntN);                                      // m = (2r-x) mod base
            // 注：仅当 u1 == 2*base（只可能出现在 n 为奇数且 r == base、x == 0 时）此处会得到
            //     m == base 而非 0；而该位置恰好是 i == 0 -> iz == 1 -> ring == base 的自配对位置
            //     （ring = m + iz*(base-m)），m 被 iz 完全遮蔽，故不影响结果。
            Muls(ringF, mF, -1.0f, cntN);
            Adds(ringF, ringF, baseF, cntN);                             // base - m
            Mul(ringF, ringF, unitF, cntN);                              // iz*(base-m)
            Add(ringF, ringF, mF, cntN);                                 // ring partner
            Adds(dF, ramp, -baseF, cntN);
            MakeSignUnit(dF, sigF, unitF, T2, oneF, cntN);               // unitF = (x == base)
            Muls(pfF, unitF, rF, cntN);                                  // pv*r
            Sub(dF, oneF, unitF, cntN);
            Mul(dF, dF, ringF, cntN);
            Add(pfF, pfF, dF, cntN);                                     // partner0
            Adds(dF, pfF, -static_cast<float>(n), cntN);
            BoolOfIntZ(dF, valF, zeroF, T2, cntN);                       // valF = (partner0 >= n)
            Sub(valF, oneF, valF, cntN);                                 // valF = valid
            Mul(piF, pfF, valF, cntN);
            Sub(dF, oneF, valF, cntN);
            Mul(dF, dF, ramp, cntN);
            Add(piF, piF, dF, cntN);                                     // piF = partner(x)（无效->自配对）
            Min(loF, ramp, piF, cntN);
            Max(hiF, ramp, piF, cntN);
            // Gather 偏移（字节）：Gather 的 srcOffset 为字节偏移
            Muls(T1, piF, static_cast<float>(sizeof(float)), cntN);
            Cast(offPartner, T1, RoundMode::CAST_ROUND, cntN);
            Muls(T1, loF, static_cast<float>(sizeof(float)), cntN);
            Cast(offLo, T1, RoundMode::CAST_ROUND, cntN);
            Muls(T1, hiF, static_cast<float>(sizeof(float)), cntN);
            Cast(offHi, T1, RoundMode::CAST_ROUND, cntN);
            Muls(T1, loF, static_cast<float>(ld), cntN);
            Add(T1, T1, hiF, cntN);
            Muls(T1, T1, static_cast<float>(sizeof(float)), cntN);
            Cast(offPivot, T1, RoundMode::CAST_ROUND, cntN);

#if defined(EIGH_UB_DEBUG_PREP)
            if (r < 3) {
                printf("[DBG] n=%d r=%d pi:", (int)n, (int)r);
                for (int t = 0; t < cntN; ++t) printf(" %d", (int)piF.GetValue(t));
                printf(" | lo:");
                for (int t = 0; t < cntN; ++t) printf(" %d", (int)loF.GetValue(t));
                printf(" | hi:");
                for (int t = 0; t < cntN; ++t) printf(" %d", (int)hiF.GetValue(t));
                printf("\n      offLo:");
                for (int t = 0; t < cntN; ++t) printf(" %d", (int)offLo.GetValue(t));
                printf(" | offHi:");
                for (int t = 0; t < cntN; ++t) printf(" %d", (int)offHi.GetValue(t));
                printf(" | offPivot:");
                for (int t = 0; t < cntN; ++t) printf(" %d", (int)offPivot.GetValue(t));
                printf(" | offPartner:");
                for (int t = 0; t < cntN; ++t) printf(" %d", (int)offPartner.GetValue(t));
                printf("\n");
                fflush(stdout);
            }
#endif
            // ---------- 2b-2) 本轮旋转参数（整轮一次算出） ----------
            GatherRow(diagC, A, offDiag.ReinterpretCast<uint32_t>(), 0, cntN);        // A[j][j]
            GatherRow(appC, diagC, offLo.ReinterpretCast<uint32_t>(), 0, cntN);       // diag[lo]
            GatherRow(aqqC, diagC, offHi.ReinterpretCast<uint32_t>(), 0, cntN);       // diag[hi]
            GatherRow(apqC, A, offPivot.ReinterpretCast<uint32_t>(), 0, cntN);        // A[lo][hi]
            {   // 整轮全平凡（apq 全 0：对角阵 / 已收敛轮）-> 跳过该轮（不计旋转）
                Duplicate(acc, 0.0f, kFp32PerRepeat);
                Abs(dF, apqC, cntN);
                AccumSquare(acc, T1, dF, cntN);
                if (ReduceAcc(acc, part) == 0.0f) continue;
            }
            // denSafe = 2*apq + (1-|sgn(apq)|)；nz = |sgn(apq)|
            MakeSignUnit(apqC, sigF, unitF, T2, oneF, cntN);
            Abs(nzF, sigF, cntN);
            Muls(denF, apqC, 2.0f, cntN);
            Add(denF, denF, unitF, cntN);
            Sub(tauF, aqqC, appC, cntN);
            Div(tauF, tauF, denF, cntN);                                 // tau = (aqq-app)/(2apq)
            // sign(tau)，且 sign(0) = +1（对齐参考实现约定）
            MakeSignUnit(tauF, sigF, unitF, T2, oneF, cntN);
            Add(sgnF, sigF, unitF, cntN);
            // h = hypot(1, tau)，防 tau² 上溢：
            //   m = max(1,|tau|) , s = min(1,|tau|) , h = m*sqrt(1 + (s/m)^2) = sqrt(1+tau^2)
            //   （**必须**用 s/m：早期写成 (tau/m) 时，|tau|>1 会得到 m*sqrt(2) 而算错旋转角）
            Abs(mF, tauF, cntN);
            Min(dF, mF, oneF, cntN);                                     // s = min(1,|tau|)
            Max(mF, mF, oneF, cntN);                                     // m = max(1,|tau|)
            Div(dF, dF, mF, cntN);                                       // s/m ∈ [0,1]
            Mul(dF, dF, dF, cntN);
            Adds(dF, dF, 1.0f, cntN);
            Sqrt(dF, dF, cntN);
            Mul(dF, dF, mF, cntN);                                       // h
            Abs(T1, tauF, cntN);
            Add(T1, T1, dF, cntN);                                       // |tau| + h
            Div(T1, oneF, T1, cntN);
            Mul(T1, T1, sgnF, cntN);                                     // sign/(|tau|+h)
            Mul(tvec, T1, nzF, cntN);                                    // t（apq==0 -> 0）
            Mul(T1, tvec, tvec, cntN);
            Adds(T1, T1, 1.0f, cntN);
            Sqrt(T1, T1, cntN);
            Div(cvec, oneF, T1, cntN);                                   // c = 1/sqrt(1+t²)
            Mul(srawF, tvec, cvec, cntN);                                // s = t*c（**无符号**，Pass A 用）

            // ---------- 2b-3) 配对符号：自配对位置取 (c,s)=(1,0)（否则会被整体缩放） ----------
            Sub(dF, ramp, piF, cntN);                                    // x - partner
            MakeSignUnit(dF, sigP, unitP, T2, oneF, cntN);               // sigP=±1/0, unitP=1-|sig|
            Abs(absP, sigP, cntN);
            Mul(cvec, cvec, absP, cntN);
            Add(cvec, cvec, unitP, cntN);                                // 自配对 -> c = 1
            Mul(svec, srawF, sigP, cntN);                                // 有符号 s：Pass B 列侧用；自配对 -> 0

            // ---------- 2b-4) Pass B：列侧 A ← A·J **且** Q ← Q·J（同一个 J，契约 §5.4） ----------
            // 逐行 1 次 Gather + 整行向量运算 + 连续写回；A 与 Q 用同一套 (cvec,svec) 与置换。
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t rowBase = static_cast<uint32_t>(i * ld * sizeof(float));
                GatherRow(WF, A, offPartner.ReinterpretCast<uint32_t>(), rowBase, cntN);
                Mul(T1, A[i * ld], cvec, cntN);                          // c ⊙ row
                Mul(T2, WF, svec, cntN);                                 // s ⊙ 置换行
                Add(T1, T1, T2, cntN);
                DataCopy(A[i * ld], T1, ld)   /* count=ld: 32B 对齐 */;
                GatherRow(WF, Q, offPartner.ReinterpretCast<uint32_t>(), rowBase, cntN);
                Mul(T1, Q[i * ld], cvec, cntN);
                Mul(T2, WF, svec, cntN);
                Add(T1, T1, T2, cntN);
                DataCopy(Q[i * ld], T1, ld)   /* count=ld: 32B 对齐 */;                           // 特征向量按列累积
            }

            // ---------- 2b-5) Pass A：行侧 A ← Jᵀ·A（两整行连续运算，零 Gather）+ 2×2 块修正 ----------
            //  行侧用**无符号** s：new_row_lo = c·row_lo − s·row_hi ; new_row_hi = c·row_hi + s·row_lo
            //  （列侧才用带符号的 svec：svec[lo]=−s, svec[hi]=+s；混用会把 Jᵀ 写成 J）
            for (int64_t j = 0; j < n; ++j) {
                const int64_t hi = static_cast<int64_t>(piF.GetValue(j));
                if (hi <= j) continue;                                   // 每对只做一次（lo = j）
                const float cj = cvec.GetValue(j);
                const float sj = srawF.GetValue(j);                      // **无符号** s（Pass A 行侧约定）
                const float app = appC.GetValue(j);
                const float aqq = aqqC.GetValue(j);
                const float apq = apqC.GetValue(j);
                const float tj = tvec.GetValue(j);
                Muls(T1, A[j * ld], cj, cntN);
                Muls(WF, A[hi * ld], sj, cntN);
                Sub(T1, T1, WF, cntN);                                   // new_row_lo
                Muls(T2, A[hi * ld], cj, cntN);
                Muls(WF, A[j * ld], sj, cntN);
                Add(T2, T2, WF, cntN);                                   // new_row_hi
                // 2×2 块精确修正（契约 §5.4；app/aqq/apq 为轮前值，与参考实现同口径）
                T1.SetValue(j, app - tj * apq);
                T1.SetValue(hi, 0.0f);
                T2.SetValue(j, 0.0f);
                T2.SetValue(hi, aqq + tj * apq);
                DataCopy(A[j * ld], T1, ld)   /* count=ld: 32B 对齐 */;
                DataCopy(A[hi * ld], T2, ld)   /* count=ld: 32B 对齐 */;
                if (apq != 0.0f) ++outRotations;
            }
#if defined(EIGH_UB_DEBUG_ROUND)
            if (sweep == 0 && n <= 4) {
                printf("[DBG-R%lld-AFTER] A:", (long long)r);
                for (int64_t i = 0; i < n; ++i) for (int64_t j = 0; j < n; ++j) printf(" %.9g", A.GetValue(i * ld + j));
                printf("\n[DBG-R%lld-AFTER] Q:", (long long)r);
                for (int64_t i = 0; i < n; ++i) for (int64_t j = 0; j < n; ++j) printf(" %.9g", Q.GetValue(i * ld + j));
                printf("\n"); fflush(stdout);
            }
#endif
        }
        ++outSweeps;
    }

#if defined(EIGH_UB_DEBUG_SWEEP)
    printf("[DBG-SWEEP] after sweeps: A(rows):\n");
    for (int64_t i = 0; i < n; ++i) { for (int64_t j = 0; j < n; ++j) printf(" %10.6f", A.GetValue(i * ld + j)); printf("\n"); }
    printf("[DBG-SWEEP] Q(rows):\n");
    for (int64_t i = 0; i < n; ++i) { for (int64_t j = 0; j < n; ++j) printf(" %10.6f", Q.GetValue(i * ld + j)); printf("\n"); }
    fflush(stdout);
#endif
    // ---------------- 3) w = diag(A) ----------------
    GatherRow(w, A, offDiag.ReinterpretCast<uint32_t>(), 0, cntN);

    // ---------------- 4) ★ MGS 重正交 Q（契约 §6，必需） ----------------
    // 契约要求对 Q 的**列**做 MGS。做法：转置 Q（n 次 Gather + n 次连续写）→ 列变行 → MGS 主体全程连续。
    for (int64_t i = 0; i < n; ++i) {
        GatherRow(T1, Q, offTrans.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(i * sizeof(float)), cntN);
        DataCopy(SN2[i * ld], T1, ld)   /* count=ld: 32B 对齐 */;                             // SN2[i][*] = Q[*][i]
    }
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < j; ++k) {
            const float dot = DotAll(SN2[j * ld], SN2[k * ld], cntN, acc, T2, part);
            Muls(T2, SN2[k * ld], dot, cntN);
            Sub(SN2[j * ld], SN2[j * ld], T2, cntN);
        }
        T1.SetValue(0, DotAll(SN2[j * ld], SN2[j * ld], cntN, acc, T2, part));
        const float nrm = SqrtScalarV(T1);
        if (nrm > 0.0f) {
            Muls(SN2[j * ld], SN2[j * ld], 1.0f / nrm, cntN);
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        GatherRow(T1, SN2, offTrans.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(i * sizeof(float)), cntN);
        DataCopy(Q[i * ld], T1, ld)   /* count=ld: 32B 对齐 */;                               // Q = SN2ᵀ
    }

    // ---------------- 5) 非降序排序 + Q 列同步置换 ----------------
    // 稳定插入排序（与 numpy argsort(kind="stable") 同稳定性）；每矩阵一次 O(n²) 标量比较
    for (int64_t i = 0; i < n; ++i) idxF.SetValue(i, static_cast<float>(i));
    for (int64_t i = 1; i < n; ++i) {
        const float keyW = w.GetValue(i);
        const float keyI = idxF.GetValue(i);
        int64_t j = i - 1;
        while (j >= 0 && w.GetValue(j) > keyW) {
            w.SetValue(j + 1, w.GetValue(j));
            idxF.SetValue(j + 1, idxF.GetValue(j));
            --j;
        }
        w.SetValue(j + 1, keyW);
        idxF.SetValue(j + 1, keyI);
    }
    // Q_new[:, j] = Q_old[:, idx[j]]：Q 的一行是连续的，直接"按列序 Gather 出一整行 -> 连续写回"。
    // （原先的"就地两两交换"写法对 2-轮换会换两次、对一般轮换也不成立，已废弃）
    for (int64_t j = 0; j < n; ++j) {
        offPerm.SetValue(j, static_cast<int32_t>(idxF.GetValue(j) * static_cast<float>(sizeof(float))));
    }
    for (int64_t i = 0; i < n; ++i) {
        GatherRow(T1, Q, offPerm.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(i * ld * sizeof(float)), cntN);
        DataCopy(Q[i * ld], T1, ld)   /* count=ld: 32B 对齐 */;
    }
}

// -----------------------------------------------------------------------------
//  冻结接口（任务书原文签名）
//  约定（★ 32B 对齐）：
//   · A / Q 必须按 `EighUbRequiredElems(n)` = n*ceil(n/8)*8 个 float 分配，矩阵按**行距 ld=ceil(n/8)*8**
//     存放；列 [n, ld) 是填充，内核从不读写。（n 为 8 的倍数时 ld == n，与旧约定一致）
//   · Q 需额外 EighUbScratchFloats(n) 个 float 的尾部空间充当小暂存区；
//   · A 的缓冲区在返回前被复用为 n*ld 的转置暂存区（A_eff 内容被破坏）。
//     需保留 A_eff 时请用 EighUbSingleMatrixEx 显式传入 scratchN2。
// -----------------------------------------------------------------------------
__aicore__ inline void EighUbSingleMatrix(LocalTensor<float>& A, LocalTensor<float>& Q, LocalTensor<float>& w,
                                          int64_t n, float tol, int32_t maxSweeps,
                                          int32_t& outSweeps, int32_t& outRotations) {
    const LocalTensor<float> S = Q[EighUbRequiredElems(n)];   // 已 32B 对齐
    EighUbCore(A, Q, w, S, A, n, tol, maxSweeps, outSweeps, outRotations);
}

__aicore__ inline void EighUbSingleMatrixEx(LocalTensor<float>& A, LocalTensor<float>& Q, LocalTensor<float>& w,
                                            const LocalTensor<float>& scratchSmall,
                                            const LocalTensor<float>& scratchN2,
                                            int64_t n, float tol, int32_t maxSweeps,
                                            int32_t& outSweeps, int32_t& outRotations) {
    EighUbCore(A, Q, w, scratchSmall, scratchN2, n, tol, maxSweeps, outSweeps, outRotations);
}

}  // namespace EighUb
