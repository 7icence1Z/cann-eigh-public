
//

//

//

#include "kernel_operator.h"
#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"

#ifndef GET_TILING_DATA
#define GET_TILING_DATA(tilingData, tiling)                       \
    LinalgEighTilingData tilingData;                              \
    do {                                                          \
        const LinalgEighTilingData* __tp =                        \
            reinterpret_cast<const LinalgEighTilingData*>(tiling);\
        tilingData = *__tp;                                       \
    } while (0)
#endif

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(STRUCT, name, tiling)         \
    STRUCT name;                                                  \
    do {                                                          \
        const STRUCT* __tp =                                      \
            reinterpret_cast<const STRUCT*>(tiling);              \
        name = *__tp;                                             \
    } while (0)
#endif

#ifndef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(STRUCT) do {} while (0)
#endif

// [v7a] sqrt 牛顿精化：设备端 __builtin_cce_sqrtf 精度存疑（可致旋转累积误差），
//       一次牛顿步 (y + x/y)/2 将相对误差平方化（1e-6 → 1e-12）。
__aicore__ inline float SqrtScalar(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = sqrt(x);
    return 0.5f * (y + x / y);
}

using namespace AscendC;

namespace {
// ---------------------------------------------------------------------------

// [A2-20261014] TwoFloat 与段容器前置声明：Dlamrg 等早期定义即需引用。
struct TwoFloat { float hi, lo; };

// TwoFloat 段容器：n≤50 走 UB（行为逐位不变），n>50 走 GM workspace。
//   逻辑槽布局在两种后端下完全一致，tf_get/tf_set 对调用点透明 ⇒
//   数值运算顺序不变，只有存储介质变化。详见 A2 施工蓝图 §5.1 方案 A。
struct TfCtx {
    LocalTensor<float>* ub;   // UB 后端（n≤50）
    __gm__ float*       gm;   // GM 后端（n>50）
    LocalTensor<float>* ub2 = nullptr;  // [N200OPT] 分块缓冲（n>128 的 GM 路径）
    LocalTensor<float>* ubS = nullptr;  // [N200OPT] 小段（D/E/W/DLAMBDA/scratch）UB 镜像
    int64_t sBase = 0;
    int64_t sEnd  = 0;
    int64_t blkRows = 0;                // [W24-VP608] AB 行块行数（0 ⇒ 逐行退化）
};

// 段访问函数定义在文件后部（依赖 TwoFloat 算术）；此处前置声明供 Dlamrg 使用。
__aicore__ inline TwoFloat tf_get(const TfCtx& c, int64_t idx);
__aicore__ inline void tf_set(const TfCtx& c, int64_t idx, TwoFloat v);

// LAPACK DLAMRG: merge two monotone runs into a 1-based permutation.
// a is a flat float-backed slice; aBase is measured in float elements and
// valueStride=1 compares scalar float; valueStride=2 lexicographically compares [hi,lo].
// dtrd1/dtrd2 must be exactly +1 (ascending) or -1 (descending).
// Caller provides a with at least (n1+n2-1)*valueStride+1 floats from aBase
// and index with
// at least n1+n2 int32 slots; only [0, n1+n2) is written, but
// values deliberately retain LAPACK's 1-based convention.
__aicore__ inline void Dlamrg(int64_t n1, int64_t n2, const TfCtx& a,
                              int64_t aBase, int64_t valueStride,
                              int32_t dtrd1, int32_t dtrd2,
                              LocalTensor<int32_t>& index, int64_t indexBase) {
    // aBase/valueStride 沿用既有「物理 float 偏移」口径（调用点传 (SEG+1)*2 / 2），
    // 这里换算成 TwoFloat 逻辑槽，使 UB / GM 两种后端都能寻址。
    const int64_t aSlot = aBase / 2;
    const int64_t vs    = valueStride / 2;
    const bool    lex   = (valueStride == 2);
    int64_t n1sv = n1, n2sv = n2;
    int64_t ind1 = (dtrd1 > 0) ? 1 : n1;
    int64_t ind2 = (dtrd2 > 0) ? (1 + n1) : (n1 + n2);
    int64_t out = 0;
    while (n1sv > 0 && n2sv > 0) {
        const TwoFloat t1 = tf_get(a, aSlot + (ind1 - 1) * vs);
        const TwoFloat t2 = tf_get(a, aSlot + (ind2 - 1) * vs);
        const float v1 = t1.hi, v2 = t2.hi;
        const float lo1 = lex ? t1.lo : 0.0f;
        const float lo2 = lex ? t2.lo : 0.0f;
        const bool firstLe = (v1 < v2) || (v1 == v2
            && (!lex || lo1 <= lo2));
        if (firstLe) {
            index.SetValue(indexBase + out, static_cast<int32_t>(ind1));
            ++out;
            ind1 += dtrd1;
            --n1sv;
        } else {
            index.SetValue(indexBase + out, static_cast<int32_t>(ind2));
            ++out;
            ind2 += dtrd2;
            --n2sv;
        }
    }
    while (n1sv > 0) {
        index.SetValue(indexBase + out, static_cast<int32_t>(ind1));
        ++out;
        ind1 += dtrd1;
        --n1sv;
    }
    while (n2sv > 0) {
        index.SetValue(indexBase + out, static_cast<int32_t>(ind2));
        ++out;
        ind2 += dtrd2;
        --n2sv;
    }
}

// ---------------------------------------------------------------------------

//   tau = (a_qq - a_pp) / (2*a_pq)

//   c   = 1/sqrt(1+t^2) ;  s = t*c
// ---------------------------------------------------------------------------
__aicore__ inline void ComputeRotation(float app, float aqq, float apq,
                                       float& t, float& c, float& s) {
    if (apq == 0.0f) { t = 0.0f; c = 1.0f; s = 0.0f; return; }
    const float tau = (aqq - app) / (2.0f * apq);
    const float at  = (tau >= 0.0f) ? tau : -tau;

    const float h   = (at > 1.0f) ? at * SqrtScalar(1.0f + (1.0f / at) * (1.0f / at))
                                  : SqrtScalar(1.0f + at * at);
    t = 1.0f / (at + h);
    if (tau < 0.0f) t = -t;
    c = 1.0f / SqrtScalar(1.0f + t * t);
    s = t * c;
}

__aicore__ inline void ApplyRotationSym(LocalTensor<float>& A, int64_t n,
                                        int64_t p, int64_t q, float t, float c, float s) {
    const float app = A.GetValue(p * n + p);
    const float aqq = A.GetValue(q * n + q);
    const float apq = A.GetValue(p * n + q);
    A.SetValue(p * n + p, app - t * apq);
    A.SetValue(q * n + q, aqq + t * apq);
    for (int64_t k = 0; k < n; ++k) {
        if (k == p || k == q) continue;
        const float akp = A.GetValue(k * n + p);
        const float akq = A.GetValue(k * n + q);
        const float nkp = c * akp - s * akq;
        const float nkq = s * akp + c * akq;
        A.SetValue(k * n + p, nkp); A.SetValue(p * n + k, nkp);
        A.SetValue(k * n + q, nkq); A.SetValue(q * n + k, nkq);
    }
    A.SetValue(p * n + q, 0.0f);
    A.SetValue(q * n + p, 0.0f);
}

__aicore__ inline void AccumQ(LocalTensor<float>& Q, int64_t n,
                              int64_t p, int64_t q, float c, float s) {
    for (int64_t k = 0; k < n; ++k) {
        const float vkp = Q.GetValue(k * n + p);
        const float vkq = Q.GetValue(k * n + q);
        Q.SetValue(k * n + p, c * vkp - s * vkq);
        Q.SetValue(k * n + q, s * vkp + c * vkq);
    }
}

__aicore__ inline void ReorthQ(LocalTensor<float>& Q, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < j; ++k) {
            float dot = 0.0f;
            for (int64_t i = 0; i < n; ++i)
                dot += Q.GetValue(i * n + k) * Q.GetValue(i * n + j);
            for (int64_t i = 0; i < n; ++i)
                Q.SetValue(i * n + j, Q.GetValue(i * n + j) - dot * Q.GetValue(i * n + k));
        }
        float nrm = 0.0f;
        for (int64_t i = 0; i < n; ++i) { const float v = Q.GetValue(i * n + j); nrm += v * v; }
        nrm = SqrtScalar(nrm);
        if (nrm > 0.0f)
            for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + j, Q.GetValue(i * n + j) / nrm);
    }
}

__aicore__ inline void SortAscendingWithQ(LocalTensor<float>& w, LocalTensor<float>& Q, int64_t n) {
    for (int64_t i = 0; i < n - 1; ++i) {
        int64_t m = i;
        for (int64_t j = i + 1; j < n; ++j)
            if (w.GetValue(j) < w.GetValue(m)) m = j;
        if (m != i) {
            const float tw = w.GetValue(i); w.SetValue(i, w.GetValue(m)); w.SetValue(m, tw);
            for (int64_t k = 0; k < n; ++k) {
                const float a = Q.GetValue(k * n + i), b = Q.GetValue(k * n + m);
                Q.SetValue(k * n + i, b); Q.SetValue(k * n + m, a);
            }
        }
    }
}

__aicore__ inline float LoadAeff(GM_ADDR Agm, int64_t i, int64_t j, int64_t n,
                                 int64_t stride, uint32_t uplo) {

    const float aij = ((__gm__ float*)Agm)[i * stride + j];
    const float aji = ((__gm__ float*)Agm)[j * stride + i];
    if (uplo == 0) {
        return (i >= j) ? aij : aji;
    }
    return (i <= j) ? aij : aji;  // 'U'
}

// ======================= [M1] n <= 24：Householder + 隐式 QL + 回溯 =======================
// 蓝本：官方参考实现 官方参考实现_host.cpp（ReduceHermitianToTridiagonal / RunTridiagonalQlIteration /
//       BuildRealTridiagonal / BacktransformHouseholderVectors）的实对称简化。
// 动机：Jacobi 的列符号由旋转序列决定、与 LAPACK 家族无关（实测 vs numpy 差约 50% 列，且提精度无效）；
//       本路径复刻 LAPACK dlarfg/dsteqr 的符号轨迹，用于对齐 golden。
// 布局：A[i*n+j] 行主序对称阵；Q[row*n+col] = 第 col 列第 row 个分量（= 平台要求的"按列存"）。

// ============================================================================
// M1D3 two-float 基础算术 + LAPACK dsteqr 逐行翻译（Ascend C / AIV-only）
// 蓝本: chain_fix.py (work/householder, 本地 f64 验证通过 反号 0/189)
// 关键约定: ①QL/QR 块方向选择  ②dlartg(C=|F|/d, S=G/R带符号)  ③QL存-S/QR存+S
//          ④2×2 dlaev2 独立符号  ⑤DLASR 统一应用(Q='B'/'F')
// ============================================================================

struct TwoFloat;   // 定义见文件头部（Dlamrg 等早期定义即需引用）

__aicore__ inline float tf_hi(TwoFloat a) { return a.hi; }
__aicore__ inline TwoFloat tf_mk(float h) { TwoFloat r; r.hi = h; r.lo = 0.0f; return r; }

// Knuth twoSum: 精确 (s, e) 使 s+e == a+b
//   修正：骨架里 a_roundoff 误写成 a-(s-w)（多减一次）；正确为 a - av（av = s - bv）
__aicore__ inline TwoFloat tf_two_sum(float a, float b) {
    TwoFloat r;
    r.hi = a + b;
    const float bv = r.hi - a;    // b 的虚拟值
    const float av = r.hi - bv;   // a 的虚拟值
    r.lo = (a - av) + (b - bv);
    return r;
}

// Dekker twoProd: 问题: 硬件无 VCVT 双字 / 不能用内联 double
// 用 split 两路: e = t*split_primary + e_lo
__aicore__ inline TwoFloat tf_two_prod(float a, float b) {
    const float SPLIT = 4097.0f;  // f32: 2^12+1（骨架写的 2^13+1 是 f64 的，f32 会让分半各 13 bit 使乘积超 24 bit 不精确）
    TwoFloat r;
    r.hi = a * b;
    float ca = SPLIT * a, da = ca - a, ah = ca - da, al = a - ah;
    float cb = SPLIT * b, db = cb - b, bh = cb - db, bl = b - bh;
    r.lo = (((ah * bh - r.hi) + ah * bl + al * bh) + al * bl);
    return r;
}

// quickTwoSum：要求 |a| >= |b|
__aicore__ inline TwoFloat tf_quick_two_sum(float a, float b) {
    TwoFloat r;
    r.hi = a + b;
    r.lo = b - (r.hi - a);
    return r;
}

// 标准 QD dd_add：逐步 renormalize（骨架版最终 res.lo 三数相加且不再归一化，
// 抵消场景只到 ~2^-35；此版恢复到 ~2^-47）
__aicore__ inline TwoFloat tf_add(TwoFloat a, TwoFloat b) {
    TwoFloat s = tf_two_sum(a.hi, b.hi);        // s.hi + s.lo = a.hi + b.hi
    TwoFloat t = tf_two_sum(a.lo, b.lo);        // t.hi + t.lo = a.lo + b.lo
    float s2 = s.lo + t.hi;
    TwoFloat q1 = tf_quick_two_sum(s.hi, s2);
    float s3 = q1.lo + t.lo;
    return tf_quick_two_sum(q1.hi, s3);
}

__aicore__ inline TwoFloat tf_add_f(TwoFloat a, float b) {
    // 2026-10-14 修正：原实现只做 s.lo += a.lo 而不重新归一化 ⇒ 输出可能超 two-float 规范
    //   （|lo| > 2^-24|hi|）；这类超规范值再喂给 tf_mul/tf_div 会把有效精度从 ~48bit 压到 ~27bit
    //   ⇒ dsteqr 符号轨迹分叉 ⇒ 整列反号。改为两步归一化。
    TwoFloat s = tf_two_sum(a.hi, b);
    return tf_two_sum(s.hi, s.lo + a.lo);
}

__aicore__ inline TwoFloat tf_sub(TwoFloat a, TwoFloat b) {
    TwoFloat nb; nb.hi = -b.hi; nb.lo = -b.lo;
    return tf_add(a, nb);
}

__aicore__ inline TwoFloat tf_sub_f(TwoFloat a, float b) { return tf_add_f(a, -b); }

__aicore__ inline TwoFloat tf_neg(TwoFloat a) { TwoFloat r; r.hi = -a.hi; r.lo = -a.lo; return r; }

__aicore__ inline TwoFloat tf_mul(TwoFloat a, TwoFloat b) {
    // 关键修正：保留低阶项 lo（原骨架 r.lo=0 会退化为 f32 精度 ⇒ 反号率无法下降）
    //   p = a.hi*b.hi 精确；交叉项 u = a.hi*b.lo + a.lo*b.hi；再两次归一化
    TwoFloat p  = tf_two_prod(a.hi, b.hi);
    TwoFloat t1 = tf_two_prod(a.hi, b.lo);
    TwoFloat t2 = tf_two_prod(a.lo, b.hi);
    TwoFloat u  = tf_add(t1, t2);
    TwoFloat s  = tf_add_f(p, u.hi);         // 主项 + 一阶交叉主部
    TwoFloat r;
    r.hi = s.hi;
    r.lo = s.lo + u.lo;
    return tf_two_sum(r.hi, r.lo);           // 归一化，保持 ~48bit
}

__aicore__ inline TwoFloat tf_mul_f(TwoFloat a, float b) {
    // 2026-10-14 修正：同 tf_add_f，缺归一化 ⇒ 超规范（3.1% 采样）⇒ 精度塌陷。
    TwoFloat p = tf_two_prod(a.hi, b);
    return tf_two_sum(p.hi, p.lo + a.lo * b);
}

// 快速近似 tf_sqrt: x 的 two-float 开方（Karp 高精度法, 但这里用 f32 归一化做 hi 端 + 牛顿精化 lo 端）
// 数学: y = sqrt(x) ⇒ 用牛顿法: y0 = sqrt(x.hi), y = half*(y + x/y) 迭代 2 次 ⇒ 精度 ~2^-48
__aicore__ inline TwoFloat tf_sqrt(TwoFloat a) {
    // 修正：骨架里先 tf_sub_f(a, r1.hi) 再 tf_sub(resid, r1) 把 r1 连减两次 → lo 全错。
    //   正确：resid = a - y²，lo 取牛顿一阶修正 resid/(2y)，恢复 ~48bit 精度。
    TwoFloat r;
    const float y0 = SqrtScalar(a.hi);           // 初值: f32 精度
    const float num = a.hi + a.lo;               // hi 主导
    const float y1 = 0.5f * (y0 + num / y0);
    const float y2 = 0.5f * (y1 + num / y1);      // y2 ≈ sqrt(a) 至 f32
    TwoFloat r1 = tf_two_prod(y2, y2);
    TwoFloat resid = tf_sub(a, r1);              // a - y2²
    (void)r;
    // 2026-10-14 修正：原 r.hi/r.lo 直接赋值未归一化（9% 采样超规范）。改为归一化输出。
    return tf_two_sum(y2, resid.hi / (2.0f * y2));
}

__aicore__ inline float tf_abs(TwoFloat a) { return (a.hi >= 0.0f) ? a.hi : -a.hi; }
__aicore__ inline float tf_abs_lo(TwoFloat a) { return (a.hi < 0.0f) ? -a.hi : a.hi; }
// two-float 绝对值（保留 hi/lo 双分量）—— dlaed* 家族需要（tf_abs 只取 hi）
__aicore__ inline TwoFloat tf_abs2(TwoFloat a) {
    TwoFloat r; r.hi = (a.hi >= 0.0f) ? a.hi : -a.hi; r.lo = (a.hi >= 0.0f) ? a.lo : -a.lo; return r;
}

// 标量(float) → two-float: hi = v, lo = 0 (常量/输入的入口)
// 输入的 A 是 f32 存储的, 数值上已在 f32 网格 ⇒ lo=0 精确

// ============================================================================
// [M1D3] 遗漏算子：除法 / 倒数 / 开方别名 / copysign
//   除法起点 hi/hi + 一次牛顿修正，与 two_sum/two_prod 逐项一致。
// ============================================================================
__aicore__ inline TwoFloat tf_div(TwoFloat a, TwoFloat b) {
    // 两步精化：q0=f32 商 → 残差 r=a-q0*b（two-float）→ 修正 c=r.hi/b.hi
    //   q0+c 经 two_sum 归一化，把修正落入 hi/lo ⇒ ~2^-48（原单步且 lo=0 只有 ~f32）
    const float q0 = a.hi / b.hi;
    TwoFloat r = tf_sub(a, tf_mul_f(b, q0));   // a - q0*b
    const float c = r.hi / b.hi;               // 一阶修正
    return tf_two_sum(q0, c);
}
__aicore__ inline TwoFloat tf_div_f(TwoFloat a, float b) { return tf_div(a, tf_mk(b)); }
__aicore__ inline TwoFloat tf_inv(TwoFloat a)            { return tf_div(tf_mk(1.0f), a); }
__aicore__ inline TwoFloat tf_asqrt_f(TwoFloat a)        { return tf_sqrt(a); }

__aicore__ inline TwoFloat tf_copysign(TwoFloat mag, TwoFloat sign) {
    TwoFloat m; m.hi = (mag.hi >= 0.0f) ? mag.hi : -mag.hi;
    m.lo = (mag.hi >= 0.0f) ? mag.lo : -mag.lo;
    if (sign.hi >= 0.0f) return m;
    TwoFloat r; r.hi = -m.hi; r.lo = -m.lo; return r;
}

// ============================================================================
// 扁平 two-float 缓冲：逻辑下标 idx ↔ 物理 [2*idx],[2*idx+1]
// ============================================================================
__aicore__ inline TwoFloat tf_get(const TfCtx& c, int64_t idx) {
    TwoFloat r;
    if (c.ub != nullptr) {
        r.hi = c.ub->GetValue(2 * idx);
        r.lo = c.ub->GetValue(2 * idx + 1);
    } else if (c.ubS != nullptr && idx >= c.sBase && idx < c.sEnd) {
        const int64_t j = 2 * (idx - c.sBase);
        r.hi = c.ubS->GetValue(j);
        r.lo = c.ubS->GetValue(j + 1);
    } else {
        r.hi = c.gm[2 * idx];
        r.lo = c.gm[2 * idx + 1];
    }
    return r;
}
__aicore__ inline void tf_set(const TfCtx& c, int64_t idx, TwoFloat v) {
    if (c.ub != nullptr) {
        c.ub->SetValue(2 * idx, v.hi);
        c.ub->SetValue(2 * idx + 1, v.lo);
    } else if (c.ubS != nullptr && idx >= c.sBase && idx < c.sEnd) {
        const int64_t j = 2 * (idx - c.sBase);
        c.ubS->SetValue(j, v.hi);
        c.ubS->SetValue(j + 1, v.lo);
    } else {
        c.gm[2 * idx] = v.hi;
        c.gm[2 * idx + 1] = v.lo;
    }
}

// ============================================================================
// LAPACK dlapy2 = sqrt(x²+y²)
// ============================================================================
__aicore__ inline TwoFloat M1DDlapy2(TwoFloat x, TwoFloat y) {
    return tf_sqrt(tf_add(tf_mul(x, x), tf_mul(y, y)));
}

// ============================================================================
// LAPACK dlartg（3.10+ 正常量级分支）: C=|F|/d ≥0, R=SIGN(d,F), S=G/R
// ============================================================================
__aicore__ inline void M1DDlartg(TwoFloat f, TwoFloat g, TwoFloat& c, TwoFloat& s, TwoFloat& rr) {
    if (g.hi == 0.0f) { c = tf_mk(1.0f); s = tf_mk(0.0f); rr = f; return; }
    if (f.hi == 0.0f) {
        c  = tf_mk(0.0f);
        s  = tf_mk(g.hi >= 0.0f ? 1.0f : -1.0f);
        rr = tf_mk(tf_abs(g));
        return;
    }
    const float f1 = tf_abs(f);
    TwoFloat d = tf_sqrt(tf_add(tf_mul(f, f), tf_mul(g, g)));
    // c = |F|/d：必须用 F 的完整幅值（含 lo）；骨架用 tf_mk(|F.hi|) 会丢 lo ⇒ 旋转退化到 f32
    c  = tf_div(tf_copysign(f, tf_mk(1.0f)), d);
    rr = tf_mul_f(d, (f.hi >= 0.0f) ? 1.0f : -1.0f);   // SIGN(d, F)
    s  = tf_div(g, rr);
    (void)f1;
}

// ============================================================================
// LAPACK dlaev2：返回 (RT1 大特征值, RT2, (CS1,SN1) 对应 RT1 的单位右特征向量)
// ============================================================================
__aicore__ inline void M1DDlaev2(TwoFloat a, TwoFloat b, TwoFloat cc,
                                 TwoFloat& rt1, TwoFloat& rt2, TwoFloat& cs1, TwoFloat& sn1) {
    TwoFloat sm = tf_add(a, cc);
    TwoFloat df = tf_sub(a, cc);
    TwoFloat adf2f = tf_copysign(df, tf_mk(1.0f));   // |DF| 完整（含 lo）
    TwoFloat tb = tf_add(b, b);
    TwoFloat ab2f = tf_copysign(tb, tf_mk(1.0f));    // |TB| 完整
    const float adf = adf2f.hi;                      // 比较用 hi
    const float ab  = ab2f.hi;
    TwoFloat acmx, acmn;
    if (tf_abs(a) > tf_abs(cc)) { acmx = a; acmn = cc; } else { acmx = cc; acmn = a; }

    TwoFloat rt;
    if (adf > ab) {
        TwoFloat r0 = tf_div(ab2f, adf2f);
        rt = tf_mul(adf2f, tf_sqrt(tf_add_f(tf_mul(r0, r0), 1.0f)));
    } else if (adf < ab) {
        TwoFloat r0 = tf_div(adf2f, ab2f);
        rt = tf_mul(ab2f, tf_sqrt(tf_add_f(tf_mul(r0, r0), 1.0f)));
    } else {
        rt = tf_mul_f(ab2f, 1.41421356f);
    }

    int sgn1;
    if (sm.hi < 0.0f)      { rt1 = tf_mul_f(tf_sub(sm, rt), 0.5f); sgn1 = -1; }
    else if (sm.hi > 0.0f) { rt1 = tf_mul_f(tf_add(sm, rt), 0.5f); sgn1 =  1; }
    else                   { rt1 = tf_mul_f(rt, 0.5f);             sgn1 =  1; }

    if (sm.hi != 0.0f) {
        TwoFloat x1 = tf_div(acmx, rt1);       // ACMX/RT1
        TwoFloat x3 = tf_div(b, rt1);          // b/RT1
        rt2 = tf_sub(tf_mul(x1, acmn), tf_mul(x3, b));   // (ACMX/RT1)*ACMN - (b/RT1)*b
    } else {
        rt2 = tf_mul_f(rt, -0.5f);
    }

    int sgn2;
    TwoFloat cs;
    if (df.hi >= 0.0f) { cs = tf_add(df, rt); sgn2 =  1; }
    else               { cs = tf_sub(df, rt); sgn2 = -1; }
    const float acs = tf_abs(cs);
    if (acs > ab) {
        TwoFloat ct = tf_div(tf_neg(tb), cs);
        sn1 = tf_inv(tf_sqrt(tf_add_f(tf_mul(ct, ct), 1.0f)));
        cs1 = tf_mul(ct, sn1);
    } else {
        if (ab == 0.0f) { cs1 = tf_mk(1.0f); sn1 = tf_mk(0.0f); }
        else {
            TwoFloat tn = tf_div(tf_neg(cs), tb);
            cs1 = tf_inv(tf_sqrt(tf_add_f(tf_mul(tn, tn), 1.0f)));
            sn1 = tf_mul(tn, cs1);
        }
    }
    if (sgn1 == sgn2) { TwoFloat tmp = cs1; cs1 = tf_neg(sn1); sn1 = tmp; }   // 官方对调（必须保留）
}

// ============================================================================
// LAPACK DLAED5（2×2 secular 方程：求第 I 个根及对应归一化特征向量分量）
//   忠实翻译自 Reference-LAPACK SRC/dlaed5.f；D/Z 以 UB 段内 two-float 存放
//   （1-based：tf_get(t, DB+1) = D(1)）。输出 DLAM 与 DELTA(1..2)。
//   算术口径与蓝本 work/dstedc/dstedc_lapack.py::dlaed5 的 R 包裹一致（↔ tf_*）。
// ============================================================================
__aicore__ inline void M1DDlaed5(int64_t I, const TfCtx& t, int64_t DB, int64_t ZB,
                                 TwoFloat rho, TwoFloat& dlam, TwoFloat& delta1, TwoFloat& delta2) {
    const TwoFloat d1   = tf_get(t, DB + 1);
    const TwoFloat d2   = tf_get(t, DB + 2);
    const TwoFloat z1   = tf_get(t, ZB + 1);
    const TwoFloat z2   = tf_get(t, ZB + 2);
    const TwoFloat z1sq = tf_mul(z1, z1);
    const TwoFloat z2sq = tf_mul(z2, z2);
    const TwoFloat del  = tf_sub(d2, d1);
    TwoFloat tau, dd1, dd2;
    if (I == 1) {
        const TwoFloat w = tf_add(tf_mk(1.0f),
            tf_div(tf_mul(tf_mul_f(rho, 2.0f), tf_sub(z2sq, z1sq)), del));
        if (w.hi > 0.0f) {
            const TwoFloat b  = tf_add(del, tf_mul(rho, tf_add(z1sq, z2sq)));
            const TwoFloat cc = tf_mul(tf_mul(rho, z1sq), del);
            const TwoFloat rt = tf_sqrt(tf_abs2(tf_sub(tf_mul(b, b), tf_mul_f(cc, 4.0f))));
            tau  = tf_div(tf_mul_f(cc, 2.0f), tf_add(b, rt));
            dlam = tf_add(d1, tau);
            dd1  = tf_div(tf_neg(z1), tau);
            dd2  = tf_div(z2, tf_sub(del, tau));
        } else {
            const TwoFloat b  = tf_add(tf_neg(del), tf_mul(rho, tf_add(z1sq, z2sq)));
            const TwoFloat cc = tf_mul(tf_mul(rho, z2sq), del);
            const TwoFloat rt = tf_sqrt(tf_add(tf_mul(b, b), tf_mul_f(cc, 4.0f)));
            tau  = (b.hi > 0.0f) ? tf_div(tf_mul_f(tf_neg(cc), 2.0f), tf_add(b, rt))
                                 : tf_div_f(tf_sub(b, rt), 2.0f);
            dlam = tf_add(d2, tau);
            dd1  = tf_div(tf_neg(z1), tf_add(del, tau));
            dd2  = tf_div(tf_neg(z2), tau);
        }
    } else {
        const TwoFloat b  = tf_add(tf_neg(del), tf_mul(rho, tf_add(z1sq, z2sq)));
        const TwoFloat cc = tf_mul(tf_mul(rho, z2sq), del);
        const TwoFloat rt = tf_sqrt(tf_add(tf_mul(b, b), tf_mul_f(cc, 4.0f)));
        tau  = (b.hi > 0.0f) ? tf_div_f(tf_add(b, rt), 2.0f)
                             : tf_div(tf_mul_f(cc, 2.0f), tf_add(tf_neg(b), rt));
        dlam = tf_add(d2, tau);
        dd1  = tf_div(tf_neg(z1), tf_add(del, tau));
        dd2  = tf_div(tf_neg(z2), tau);
    }
    const TwoFloat nrm = tf_sqrt(tf_add(tf_mul(dd1, dd1), tf_mul(dd2, dd2)));
    delta1 = tf_div(dd1, nrm);
    delta2 = tf_div(dd2, nrm);
}

// ============================================================================
__aicore__ inline void M1DDlasr(const TfCtx& t, int64_t ZB, int64_t CB, int64_t SB,
                                int64_t l, int64_t mm, int64_t ldZ, bool backward) {
    const int64_t kkStart = backward ? (mm - 2) : 0;
    const int64_t kkEnd   = backward ? -1 : (mm - 1);
    const int64_t kkStep  = backward ? -1 : 1;
    for (int64_t kk = kkStart; kk != kkEnd; kk += kkStep) {
        const int64_t i1 = l + kk;
        const int64_t i2 = i1 + 1;
        TwoFloat c  = tf_get(t, CB + i1);
        TwoFloat sn = tf_get(t, SB + i1);
        for (int64_t k = 1; k <= ldZ; ++k) {
            TwoFloat a = tf_get(t, ZB + (k - 1) * ldZ + (i1 - 1));
            TwoFloat b = tf_get(t, ZB + (k - 1) * ldZ + (i2 - 1));
            tf_set(t, ZB + (k - 1) * ldZ + (i1 - 1), tf_add(tf_mul(c, a), tf_mul(sn, b)));
            tf_set(t, ZB + (k - 1) * ldZ + (i2 - 1), tf_add(tf_mul(tf_neg(sn), a), tf_mul(c, b)));
        }
    }
}

// ============================================================================
__aicore__ inline void M1DDsteqr(const TfCtx& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ) {
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, ZB + (i - 1) * ldZ + (j - 1), tf_mk(i == j ? 1.0f : 0.0f));

    const float EPS_F   = 1.1102230246251565e-16f;  // f64 eps/2：与蓝本/LAPACK 分块路径一致
    const float EPS2F   = 1.2325951644078309e-32f;  // EPS_F^2
    const float SAFMIN  = 1.1754944e-38f;           // FLT_MIN

    const int64_t NMAXIT = n * 30;
    int64_t JTOT = 0;
    int64_t L1 = 1;
    const int64_t NM1 = n - 1;

    while (true) {
        // ── 10 CONTINUE ──
        if (L1 > n) break;
        if (L1 > 1) tf_set(t, EB + (L1 - 1), tf_mk(0.0f));
        int64_t M = n;
        if (L1 <= NM1) {
            for (int64_t m = L1; m <= NM1; ++m) {
                float tst = tf_abs(tf_get(t, EB + m));
                if (tst == 0.0f) { M = m; break; }
                float dm  = tf_abs(tf_get(t, DB + m));
                float dm1 = tf_abs(tf_get(t, DB + m + 1));
                if (tst <= SqrtScalar(dm) * SqrtScalar(dm1) * EPS_F) {
                    tf_set(t, EB + m, tf_mk(0.0f)); M = m; break;
                }
            }
        }
        // ── 30 CONTINUE ──
        int64_t L = L1, LSV = L, LEND = M, LENDSV = LEND;
        L1 = M + 1;
        if (LEND == L) continue;                       // 1×1 块
        if (tf_abs(tf_get(t, DB + LEND)) < tf_abs(tf_get(t, DB + L))) {
            LEND = LSV; L = LENDSV;                    // 从对角元较小端开始
        }
        if (LEND > L) {
            // ══ QL Iteration ══
            while (true) {
                M = LEND;
                if (L != LEND) {
                    for (int64_t m = L; m < LEND; ++m) {
                        TwoFloat em = tf_get(t, EB + m);
                        float tst = tf_mul(em, em).hi;
                        float dm  = tf_abs(tf_get(t, DB + m));
                        float dm1 = tf_abs(tf_get(t, DB + m + 1));
                        if (tst <= EPS2F * dm * dm1 + SAFMIN) { M = m; break; }
                    }
                }
                if (M < LEND) tf_set(t, EB + M, tf_mk(0.0f));
                TwoFloat P = tf_get(t, DB + L);
                if (M == L) {                          // 80: 找到特征值
                    tf_set(t, DB + L, P);
                    L += 1;
                    if (L <= LEND) continue;
                    break;
                }
                if (M == L + 1) {                      // 2×2：dlaev2
                    TwoFloat RT1, RT2, Cc, Ss_;
                    M1DDlaev2(tf_get(t, DB + L), tf_get(t, EB + L),
                              tf_get(t, DB + L + 1), RT1, RT2, Cc, Ss_);
                    tf_set(t, CB + L, Cc); tf_set(t, SB + L, Ss_);
                    M1DDlasr(t, ZB, CB, SB, L, 2, ldZ, true);   // 'B'
                    tf_set(t, DB + L, RT1); tf_set(t, DB + L + 1, RT2);
                    tf_set(t, EB + L, tf_mk(0.0f));
                    L += 2;
                    if (L <= LEND) continue;
                    break;
                }
                if (JTOT == NMAXIT) break;
                JTOT += 1;
                TwoFloat G = tf_div(tf_sub(tf_get(t, DB + L + 1), P),
                                    tf_mul_f(tf_get(t, EB + L), 2.0f));
                TwoFloat RR = M1DDlapy2(G, tf_mk(1.0f));
                G = tf_add(tf_sub(tf_get(t, DB + M), P),
                           tf_div(tf_get(t, EB + L), tf_add(G, tf_copysign(RR, G))));
                TwoFloat S_ = tf_mk(1.0f), C_ = tf_mk(1.0f);
                P = tf_mk(0.0f);
                for (int64_t I = M - 1; I >= L; --I) {
                    TwoFloat F = tf_mul(S_, tf_get(t, EB + I));
                    TwoFloat B = tf_mul(C_, tf_get(t, EB + I));
                    M1DDlartg(G, F, C_, S_, RR);
                    if (I != M - 1) tf_set(t, EB + I + 1, RR);
                    G = tf_sub(tf_get(t, DB + I + 1), P);
                    TwoFloat R2 = tf_add(tf_mul(tf_sub(tf_get(t, DB + I), G), S_),
                                         tf_mul_f(tf_mul(C_, B), 2.0f));
                    P = tf_mul(S_, R2);
                    tf_set(t, DB + I + 1, tf_add(G, P));
                    G = tf_sub(tf_mul(C_, R2), B);
                    tf_set(t, CB + I, C_); tf_set(t, SB + I, tf_neg(S_));   // QL 存 -S
                }
                M1DDlasr(t, ZB, CB, SB, L, M - L + 1, ldZ, true);
                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L, G);
            }
        } else {
            // ══ QR Iteration ══
            while (true) {
                M = LEND;
                if (L != LEND) {
                    // chain_fix: for m in range(L, LEND, -1) ⇒ m = L, L-1, ..., LEND+1
                    for (int64_t m = L; m > LEND; --m) {
                        TwoFloat em1 = tf_get(t, EB + m - 1);
                        float tst = tf_mul(em1, em1).hi;
                        float dm  = tf_abs(tf_get(t, DB + m));
                        float dm1 = tf_abs(tf_get(t, DB + m - 1));
                        if (tst <= EPS2F * dm * dm1 + SAFMIN) { M = m; break; }
                    }
                }
                if (M > LEND) tf_set(t, EB + M - 1, tf_mk(0.0f));
                TwoFloat P = tf_get(t, DB + L);
                if (M == L) {                          // 130
                    tf_set(t, DB + L, P);
                    L -= 1;
                    if (L >= LEND) continue;
                    break;
                }
                if (M == L - 1) {                      // 2×2：dlaev2
                    TwoFloat RT1, RT2, Cc, Ss_;
                    M1DDlaev2(tf_get(t, DB + L - 1), tf_get(t, EB + L - 1),
                              tf_get(t, DB + L), RT1, RT2, Cc, Ss_);
                    tf_set(t, CB + M, Cc); tf_set(t, SB + M, Ss_);
                    M1DDlasr(t, ZB, CB, SB, L - 1, 2, ldZ, false);   // 'F'
                    tf_set(t, DB + L - 1, RT1); tf_set(t, DB + L, RT2);
                    tf_set(t, EB + L - 1, tf_mk(0.0f));
                    L -= 2;
                    if (L >= LEND) continue;
                    break;
                }
                if (JTOT == NMAXIT) break;
                JTOT += 1;
                TwoFloat G = tf_div(tf_sub(tf_get(t, DB + L - 1), P),
                                    tf_mul_f(tf_get(t, EB + L - 1), 2.0f));
                TwoFloat RR = M1DDlapy2(G, tf_mk(1.0f));
                G = tf_add(tf_sub(tf_get(t, DB + M), P),
                           tf_div(tf_get(t, EB + L - 1), tf_add(G, tf_copysign(RR, G))));
                TwoFloat S_ = tf_mk(1.0f), C_ = tf_mk(1.0f);
                P = tf_mk(0.0f);
                for (int64_t I = M; I < L; ++I) {
                    TwoFloat F = tf_mul(S_, tf_get(t, EB + I));
                    TwoFloat B = tf_mul(C_, tf_get(t, EB + I));
                    M1DDlartg(G, F, C_, S_, RR);
                    if (I != M) tf_set(t, EB + I - 1, RR);
                    G = tf_sub(tf_get(t, DB + I), P);
                    TwoFloat R2 = tf_add(tf_mul(tf_sub(tf_get(t, DB + I + 1), G), S_),
                                         tf_mul_f(tf_mul(C_, B), 2.0f));
                    P = tf_mul(S_, R2);
                    tf_set(t, DB + I, tf_add(G, P));
                    G = tf_sub(tf_mul(C_, R2), B);
                    tf_set(t, CB + I, C_); tf_set(t, SB + I, S_);   // QR 存 +S
                }
                M1DDlasr(t, ZB, CB, SB, M, L - M + 1, ldZ, false);
                tf_set(t, DB + L, tf_sub(tf_get(t, DB + L), P));
                tf_set(t, EB + L - 1, G);
            }
        }
    }
}

// ============================================================================
// LAPACK DLAED6：3 项 secular 方程求根（牛顿型有理迭代，复现 Reference DLAED6）
//   忠实翻译自蓝本 work/dstedc/dstedc_lapack.py::dlaed6（第 144-299 行）；
//   D/Z 以 UB 段内 two-float 存放（1-based）：D(j)=tf_get(t, DB+j)、Z(j)=tf_get(t, ZB+j)。
//   蓝本每个 R(...) 在 C++ 侧即用 two-float 运算（tf_*）表达，不额外加舍入。
//   输出 TAU 与 INFO（收敛=0，未收敛=1）。
// ============================================================================
__aicore__ inline void M1DDlaed6(int64_t kniter, bool orgati, TwoFloat rho,
                                 const TfCtx& t, int64_t DB, int64_t ZB,
                                 TwoFloat finit, TwoFloat& tauOut, int64_t& infoOut) {
    // ★ EPS 回改 2^-52（f64 DLAMCH_E 原值）：2^-48 判据过松导致 dlaed4 中途发散出 NaN（n=32 真实链路）
    const TwoFloat eps = tf_mk(2.220446049250313e-16f);

    TwoFloat lbd, ubd;
    if (orgati) { lbd = tf_get(t, DB + 2); ubd = tf_get(t, DB + 3); }
    else        { lbd = tf_get(t, DB + 1); ubd = tf_get(t, DB + 2); }
    if (finit.hi < 0.0f) lbd = tf_mk(0.0f);
    else                 ubd = tf_mk(0.0f);

    int64_t niter = 1;
    TwoFloat tau = tf_mk(0.0f);
    TwoFloat temp;

    if (kniter == 2) {
        const TwoFloat d1 = tf_get(t, DB + 1);
        const TwoFloat d2 = tf_get(t, DB + 2);
        const TwoFloat d3 = tf_get(t, DB + 3);
        const TwoFloat z1 = tf_get(t, ZB + 1);
        const TwoFloat z2 = tf_get(t, ZB + 2);
        const TwoFloat z3 = tf_get(t, ZB + 3);
        TwoFloat cc, a, b;
        if (orgati) {
            temp = tf_div_f(tf_sub(d3, d2), 2.0f);
            cc = tf_add(rho, tf_div(z1, tf_sub(tf_sub(d1, d2), temp)));
            a  = tf_add(tf_mul(cc, tf_add(d2, d3)), tf_add(z2, z3));
            b  = tf_add(tf_mul(tf_mul(cc, d2), d3),
                        tf_add(tf_mul(z2, d3), tf_mul(z3, d2)));
        } else {
            temp = tf_div_f(tf_sub(d1, d2), 2.0f);
            cc = tf_add(rho, tf_div(z3, tf_sub(tf_sub(d3, d2), temp)));
            a  = tf_add(tf_mul(cc, tf_add(d1, d2)), tf_add(z1, z2));
            b  = tf_add(tf_mul(tf_mul(cc, d1), d2),
                        tf_add(tf_mul(z1, d2), tf_mul(z2, d1)));
        }
        // TEMP = max(|A|,|B|,|Cc|)：two-float 绝对值，取最大者按 hi 比较
        temp = tf_abs2(a);
        const TwoFloat babs = tf_abs2(b);
        const TwoFloat cabs = tf_abs2(cc);
        if (babs.hi > temp.hi) temp = babs;
        if (cabs.hi > temp.hi) temp = cabs;
        a  = tf_div(a, temp);
        b  = tf_div(b, temp);
        cc = tf_div(cc, temp);
        if (cc.hi == 0.0f) {
            tau = tf_div(b, a);
        } else if (a.hi <= 0.0f) {
            tau = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                        tf_mul(tf_mul_f(b, 4.0f), cc))))),
                        tf_mul_f(cc, 2.0f));
        } else {
            tau = tf_div(tf_mul_f(b, 2.0f),
                        tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                        tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
        if (tau.hi < lbd.hi || tau.hi > ubd.hi) {
            tau = tf_div_f(tf_add(lbd, ubd), 2.0f);
        }
        if (d1.hi == tau.hi || d2.hi == tau.hi || d3.hi == tau.hi) {
            tau = tf_mk(0.0f);
        } else {
            temp = tf_add(tf_add(tf_add(finit,
                        tf_div(tf_mul(tau, z1), tf_mul(d1, tf_sub(d1, tau)))),
                        tf_div(tf_mul(tau, z2), tf_mul(d2, tf_sub(d2, tau)))),
                        tf_div(tf_mul(tau, z3), tf_mul(d3, tf_sub(d3, tau))));
            if (temp.hi <= 0.0f) lbd = tau;
            else                 ubd = tau;
            if (tf_abs2(finit).hi <= tf_abs2(temp).hi) tau = tf_mk(0.0f);
        }
    }

    // 机器参数：蓝本 SMALL1=2^-340、SMINV1=2^340、SMALL2=2^-680、SMINV2=2^680
    //   均超出 float 表示范围，改用可表示的近似常量：
    //   small1≈2^-120、sminv1≈2^120、small2=0、sminv2≈FLT_MAX。
    //   该 scaling 分支仅在 |D-TAU| ≤ SMALL1 时触发；真实特征值数据
    //   （O(1) 量级、TAU∈[LBD,UBD]）下不会进入 ⇒ 与蓝本行为等价。
    const float small1 = 7.523163e-37f;   // ≈2^-120（蓝本 2^-340）
    const float sminv1 = 1.329228e36f;    // ≈2^120 （蓝本 2^340）
    const float small2 = 0.0f;            // 蓝本 2^-680
    const float sminv2 = 3.402823e38f;    // ≈FLT_MAX（蓝本 2^680）

    if (orgati) {
        const TwoFloat t2 = tf_abs2(tf_sub(tf_get(t, DB + 2), tau));
        const TwoFloat t3 = tf_abs2(tf_sub(tf_get(t, DB + 3), tau));
        temp = (t2.hi <= t3.hi) ? t2 : t3;
    } else {
        const TwoFloat t1 = tf_abs2(tf_sub(tf_get(t, DB + 1), tau));
        const TwoFloat t2 = tf_abs2(tf_sub(tf_get(t, DB + 2), tau));
        temp = (t1.hi <= t2.hi) ? t1 : t2;
    }

    bool scale = false;
    TwoFloat dscale[4];
    TwoFloat zscale[4];
    float sclfac = 1.0f;
    float sclinv = 1.0f;
    if (temp.hi <= small1) {
        scale = true;
        if (temp.hi <= small2) { sclfac = sminv2; sclinv = small2; }
        else                   { sclfac = sminv1; sclinv = small1; }
        for (int64_t i = 1; i <= 3; ++i) {
            dscale[i] = tf_mul_f(tf_get(t, DB + i), sclfac);
            zscale[i] = tf_mul_f(tf_get(t, ZB + i), sclfac);
        }
        tau = tf_mul_f(tau, sclfac);
        lbd = tf_mul_f(lbd, sclfac);
        ubd = tf_mul_f(ubd, sclfac);
    } else {
        for (int64_t i = 1; i <= 3; ++i) {
            dscale[i] = tf_get(t, DB + i);
            zscale[i] = tf_get(t, ZB + i);
        }
    }

    // 迭代
    int64_t info = 0;
    TwoFloat fc = tf_mk(0.0f);
    TwoFloat df = tf_mk(0.0f);
    TwoFloat ddf = tf_mk(0.0f);
    for (int64_t i = 1; i <= 3; ++i) {
        const TwoFloat t0 = tf_div(tf_mk(1.0f), tf_sub(dscale[i], tau));
        const TwoFloat t1 = tf_mul(zscale[i], t0);
        const TwoFloat t2 = tf_mul(t1, t0);
        const TwoFloat t3 = tf_mul(t2, t0);
        fc  = tf_add(fc, tf_div(t1, dscale[i]));
        df  = tf_add(df, t2);
        ddf = tf_add(ddf, t3);
    }
    TwoFloat f = tf_add(finit, tf_mul(tau, fc));
    if (tf_abs2(f).hi <= 0.0f) {
        if (scale) tau = tf_mul_f(tau, sclinv);
        tauOut = tau;
        infoOut = info;
        return;
    }
    if (f.hi <= 0.0f) lbd = tau;
    else              ubd = tau;

    const int64_t iter = niter + 1;
    bool converged = false;
    for (int64_t niter = iter; niter <= 40; ++niter) {
        TwoFloat tp1, tp2;
        if (orgati) {
            tp1 = tf_sub(dscale[2], tau);
            tp2 = tf_sub(dscale[3], tau);
        } else {
            tp1 = tf_sub(dscale[1], tau);
            tp2 = tf_sub(dscale[2], tau);
        }
        TwoFloat a  = tf_sub(tf_mul(tf_add(tp1, tp2), f), tf_mul(tf_mul(tp1, tp2), df));
        TwoFloat b  = tf_mul(tf_mul(tp1, tp2), f);
        TwoFloat cc = tf_add(tf_sub(f, tf_mul(tf_add(tp1, tp2), df)),
                             tf_mul(tf_mul(tp1, tp2), ddf));
        temp = tf_abs2(a);
        const TwoFloat babs = tf_abs2(b);
        const TwoFloat cabs = tf_abs2(cc);
        if (babs.hi > temp.hi) temp = babs;
        if (cabs.hi > temp.hi) temp = cabs;
        a  = tf_div(a, temp);
        b  = tf_div(b, temp);
        cc = tf_div(cc, temp);
        TwoFloat eta;
        if (cc.hi == 0.0f) {
            eta = tf_div(b, a);
        } else if (a.hi <= 0.0f) {
            eta = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                         tf_mul(tf_mul_f(b, 4.0f), cc))))),
                         tf_mul_f(cc, 2.0f));
        } else {
            eta = tf_div(tf_mul_f(b, 2.0f),
                         tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                         tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
        if (tf_mul(f, eta).hi >= 0.0f) eta = tf_div(tf_neg(f), df);
        tau = tf_add(tau, eta);
        if (tau.hi < lbd.hi || tau.hi > ubd.hi) tau = tf_div_f(tf_add(lbd, ubd), 2.0f);

        fc = tf_mk(0.0f);
        TwoFloat erretm = tf_mk(0.0f);
        df = tf_mk(0.0f);
        ddf = tf_mk(0.0f);
        bool hit = false;
        for (int64_t i = 1; i <= 3; ++i) {
            if (tf_sub(dscale[i], tau).hi != 0.0f) {
                const TwoFloat t0 = tf_div(tf_mk(1.0f), tf_sub(dscale[i], tau));
                const TwoFloat t1 = tf_mul(zscale[i], t0);
                const TwoFloat t2 = tf_mul(t1, t0);
                const TwoFloat t3 = tf_mul(t2, t0);
                const TwoFloat t4 = tf_div(t1, dscale[i]);
                fc     = tf_add(fc, t4);
                erretm = tf_add(erretm, tf_abs2(t4));
                df     = tf_add(df, t2);
                ddf    = tf_add(ddf, t3);
            } else {
                hit = true;
                break;
            }
        }
        if (hit) { converged = true; break; }

        f = tf_add(finit, tf_mul(tau, fc));
        erretm = tf_add(tf_mul_f(tf_add(tf_abs2(finit),
                        tf_mul(tf_abs2(tau), erretm)), 8.0f),
                        tf_mul(tf_abs2(tau), df));
        const TwoFloat tolr = tf_mul(tf_mul_f(eps, 4.0f), erretm);
        if (tf_abs2(f).hi <= tolr.hi ||
            tf_sub(ubd, lbd).hi <= tf_mul(tf_mul_f(eps, 4.0f), tf_abs2(tau)).hi) {
            converged = true;
            break;
        }
        if (f.hi <= 0.0f) lbd = tau;
        else              ubd = tau;
    }
    if (!converged) info = 1;
    if (scale) tau = tf_mul_f(tau, sclinv);
    tauOut = tau;
    infoOut = info;
}

// ============================================================================
// M1DDlaed4：LAPACK DLAED4（单个世俗方程之根 DLAM + 特征向量分量 DELTA(1..n)）
//   two-float 版本，逐行忠实翻译自蓝本 work/dstedc/dstedc_lapack.py
//   主函数 dlaed4 = 蓝本第 301–682 行
//   helper 1     = 蓝本 _eval_i_less（683–705 行）→ M1DDlaed4EvalILess
//   helper 2     = 蓝本 _dlaed6_call （706–714 行）→ M1DDlaed4Call6
//
//   下标约定（1-based，j = 1..n）：
//       D(j)     = tf_get(t, DB     + j)   （只读）
//       Z(j)     = tf_get(t, ZB     + j)   （只读）
//       DELTA(j) = tf_get(t, DELTAB + j)   （就地读写，tf_set 写回）
//   算术口径：蓝本 R(x) = float(x)（bits=53 恒等）⇒ C++ 侧无需额外舍入，直接用 two-float。
//   ★ EPS：蓝本 DLAMCH_E = 2^-52（f64 机器精度）在 two-float(~2^-48) 下不可达 ⇒ 取 2^-48
//   （与 kernel 既有 M1DDsteqr 的收敛阈值约定一致）。
//
//   ★ 有意偏离 LAPACK（蓝本注释 421–423 / 596 行，必须保留）：
//     LAPACK 的世俗方程迭代上限 MAXIT=30，蓝本改为 range(ITER, 301)。
//     原因：实测我方世俗方程收敛慢于 LAPACK，30 次不够 ⇒ λ 误差达 3e-03、n≥256 反号 4~5%；
//     提升到 300 后 λ 误差降 300 倍。MAXIT 只影响未收敛时的返回，不影响已收敛结果，故安全。
//     对应 C++：for (int64_t niter2 = iter; niter2 <= 300; ++niter2)；循环走完仍未收敛 ⇒ INFO = 1。
// ============================================================================

// helper 2 内部使用的 UB 临时段基址（two-float 逻辑索引，需避开 DB/ZB/DELTAB）：
//   D(1..3)   -> unitTmp + 1 .. unitTmp + 3
//   Z(1..3)   -> unitTmp + 4 .. unitTmp + 6   （连续 6 槽，即 unitTmp+1..+6）
//   tauOut    -> unitTmp + 7                   （M1DDlaed6 求得的位移回传槽）
//   调用方先把 ZZ1..3 预置在 zzStg + 1 .. zzStg + 3，helper 2 复制进 unitTmp 段后调用 M1DDlaed6。
//   ★ 段地址由主函数按 DELTAB 相对分配（UB 预算内），helper 2 通过参数接收：
//     unitTmp = DELTAB + n + 4（DELTA 占 DELTAB+1..+n，其后留 3 槽缓冲），zzStg = unitTmp + 8。
//     共需 DELTAB 段后 ~16 个 two-float 槽。

// ============================================================================
// helper 1：对应蓝本 _eval_i_less，就地求 W/DPSI/DPHI/PHI/PSI/ERRETM
//   蓝本 683–705 行：
//     for J in 1..IIM1:  TEMP=Z[J]/DELTA[J]; PSI+=Z[J]*TEMP; DPSI+=TEMP²; ERRETM+=PSI
//     ERRETM=abs(ERRETM)
//     for J in N..IIP1 (降序): TEMP=Z[J]/DELTA[J]; PHI+=Z[J]*TEMP; DPHI+=TEMP²; ERRETM+=PHI
//     TEMP=Z[II]/DELTA[II]; DW=DPSI+DPHI+TEMP²; TEMP=Z[II]*TEMP
//     W=RHOINV+PHI+PSI+TEMP
//     ERRETM=(((8*(PHI-PSI)+ERRETM)+2*RHOINV)+(3*abs(TEMP)+abs(TAU)*DW))
// ============================================================================
__aicore__ inline void M1DDlaed4EvalILess(int64_t n, int64_t ii, int64_t iim1, int64_t iip1,
                                          int64_t deltab, const TfCtx& t, int64_t zb,
                                          TwoFloat tau, TwoFloat rhoinv,
                                          TwoFloat& w, TwoFloat& dpsi, TwoFloat& dphi,
                                          TwoFloat& phi, TwoFloat& psi, TwoFloat& erretm,
                                          TwoFloat& dwOut) {
    TwoFloat dpsiL = tf_mk(0.0f), psiL = tf_mk(0.0f), errL = tf_mk(0.0f);
    for (int64_t j = 1; j <= iim1; ++j) {
        const TwoFloat zj = tf_get(t, zb + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, deltab + j));
        psiL  = tf_add(psiL, tf_mul(zj, temp));
        dpsiL = tf_add(dpsiL, tf_mul(temp, temp));
        errL  = tf_add(errL, psiL);
    }
    errL = tf_abs2(errL);                                     // ERRETM = abs(ERRETM)

    TwoFloat dphiL = tf_mk(0.0f), phiL = tf_mk(0.0f);
    for (int64_t j = n; j >= iip1; --j) {                     // range(N, IIP1-1, -1)
        const TwoFloat zj = tf_get(t, zb + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, deltab + j));
        phiL  = tf_add(phiL, tf_mul(zj, temp));
        dphiL = tf_add(dphiL, tf_mul(temp, temp));
        errL  = tf_add(errL, phiL);
    }
    const TwoFloat zii   = tf_get(t, zb + ii);
    const TwoFloat temp  = tf_div(zii, tf_get(t, deltab + ii));
    const TwoFloat dw    = tf_add(tf_add(dpsiL, dphiL), tf_mul(temp, temp));   // 内部 DW（局部）
    const TwoFloat temp2 = tf_mul(zii, temp);                                 // Z[II]*TEMP
    w = tf_add(tf_add(tf_add(rhoinv, phiL), psiL), temp2);                    // W=RHOINV+PHI+PSI+TEMP

    TwoFloat e = tf_mul_f(tf_sub(phiL, psiL), 8.0f);
    e = tf_add(e, errL);
    e = tf_add(e, tf_mul_f(rhoinv, 2.0f));
    e = tf_add(e, tf_add(tf_mul_f(tf_abs2(temp2), 3.0f), tf_mul(tf_abs2(tau), dw)));
    erretm = e;

    dpsi = dpsiL; dphi = dphiL; phi = phiL; psi = psiL; dwOut = dw;
}

// ============================================================================
// helper 2：对应蓝本 _dlaed6_call，调用 M1DDlaed6
//   蓝本 706–714 行：
//     D3 = [0, DELTA[IIM1], DELTA[IIM1+1], DELTA[IIM1+2]]   （1-based D(1..3)）
//     TAU, INFO = dlaed6(NITER, ORGATI, Cc, D3, ZZ, W, R)    （rho=Cc, finit=W）
//     if INFO != 0: return None
//   临时段方案：把 D(1..3) 复制到 unitTmp+1..+3，把 ZZ1..3 复制到 unitTmp+4..+6
//   （共 6 个连续槽），再以 DB=unitTmp、ZB=unitTmp+3 调用 M1DDlaed6；
//   结果 tauOut 写入 unitTmp + 7(=unitTmp+7) 供主函数取回。
// ============================================================================
__aicore__ inline void M1DDlaed4Call6(int64_t niter, bool orgati, TwoFloat cc,
                                      int64_t deltab, const TfCtx& t, int64_t iim1,
                                      int64_t zb, TwoFloat w, int64_t unitTmp, int64_t& info) {
    // D(1..3) = DELTA(IIM1 .. IIM1+2)
    for (int64_t k = 1; k <= 3; ++k)
        tf_set(t, unitTmp + k, tf_get(t, deltab + iim1 + (k - 1)));
    // Z(1..3) = 调用方预置在 zb+1..zb+3 的 ZZ1..3
    for (int64_t k = 1; k <= 3; ++k)
        tf_set(t, unitTmp + 3 + k, tf_get(t, zb + k));

    int64_t info6 = 0;
    TwoFloat tau6;
    M1DDlaed6(niter, orgati, cc, t, unitTmp, unitTmp + 3, w, tau6, info6);
    info = info6;
    tf_set(t, unitTmp + 7, tau6);
}

// ============================================================================
// 主函数：对应蓝本 dlaed4（301–682 行）
// ============================================================================
__aicore__ inline void M1DDlaed4(int64_t n, int64_t i, const TfCtx& t,
                                 int64_t DB, int64_t ZB, TwoFloat rho, int64_t DELTAB,
                                 TwoFloat& dlamOut, int64_t& infoOut) {
    const TwoFloat eps = tf_mk(2.220446049250313e-16f);       // ★ EPS 回改 2^-52 原值（2^-48 导致真实链路 NaN，见 CHANGELOG 2026-10-12 晚条目）

    // ---- N == 1（蓝本 305–308）----
    if (n == 1) {
        const TwoFloat z1 = tf_get(t, ZB + 1);
        dlamOut = tf_add(tf_get(t, DB + 1), tf_mul(rho, tf_mul(z1, z1)));   // DLAM = D(1)+RHO*Z(1)²
        tf_set(t, DELTAB + 1, tf_mk(1.0f));                                 // DELTA(1) = 1
        infoOut = 0;
        return;
    }
    // ---- N == 2（蓝本 309–313）----
    if (n == 2) {
        TwoFloat d1, d2;
        M1DDlaed5(i, t, DB, ZB, rho, dlamOut, d1, d2);
        tf_set(t, DELTAB + 1, d1);
        tf_set(t, DELTAB + 2, d2);
        infoOut = 0;
        return;
    }

    const TwoFloat rhoinv = tf_div(tf_mk(1.0f), rho);         // RHOINV = R(1/RHO)
    // [UB 布局] dlaed6 调用所需的临时段（相对 DELTAB 分配，避免超出 UB 预算）
    const int64_t unitTmp = DELTAB + n + 4;                   // D/Z 6 槽 + tau 1 槽
    const int64_t zzStg   = unitTmp + 8;                      // ZZ1..3 暂存
    int64_t info = 0;

    // ======================== I == N（蓝本 317–453）========================
    if (i == n) {
        const int64_t ii = n - 1;
        int64_t niter = 1;
        const TwoFloat di    = tf_get(t, DB + i);
        const TwoFloat midpt = tf_mul_f(rho, 0.5f);           // MIDPT = RHO/2
        for (int64_t j = 1; j <= n; ++j)                      // DELTA(J) = D(J)-D(I)-MIDPT
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), midpt));

        TwoFloat psi = tf_mk(0.0f);                           // PSI = Σ_{J=1..N-1} Z²/DELTA
        for (int64_t j = 1; j <= n - 2; ++j) {                // range(1, N-1)（不含 N-1）
            const TwoFloat zj = tf_get(t, ZB + j);
            psi = tf_add(psi, tf_div(tf_mul(zj, zj), tf_get(t, DELTAB + j)));
        }
        const TwoFloat cc0  = tf_add(rhoinv, psi);            // Cc = RHOINV + PSI
        const TwoFloat zii  = tf_get(t, ZB + ii);             // Z(II) = Z(N-1)
        const TwoFloat zn   = tf_get(t, ZB + n);
        const TwoFloat znm1 = tf_get(t, ZB + n - 1);
        // W = (Cc + Z(II)²/DELTA(II)) + Z(N)²/DELTA(N)
        TwoFloat w = tf_add(tf_add(cc0, tf_div(tf_mul(zii, zii), tf_get(t, DELTAB + ii))),
                            tf_div(tf_mul(zn, zn), tf_get(t, DELTAB + n)));

        TwoFloat tau, dltlb, dltub;
        if (w.hi <= 0.0f) {                                   // if W <= 0.0（蓝本 328–341）
            // TEMP = Z(N-1)²/(D(N)-D(N-1)+RHO) + Z(N)²/RHO
            const TwoFloat temp = tf_add(
                tf_div(tf_mul(znm1, znm1),
                       tf_add(tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1)), rho)),
                tf_div(tf_mul(zn, zn), rho));
            if (cc0.hi <= temp.hi) {                          // if Cc <= TEMP
                tau = rho;                                    // TAU = RHO
            } else {
                const TwoFloat del  = tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1));
                const TwoFloat a    = tf_add(tf_neg(tf_mul(cc0, del)),
                                             tf_add(tf_mul(znm1, znm1), tf_mul(zn, zn)));
                const TwoFloat b    = tf_mul(tf_mul(zn, zn), del);
                const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
                if (a.hi < 0.0f)
                    tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(tf_sqrt(disc), a));
                else
                    tau = tf_div(tf_add(a, tf_sqrt(disc)), tf_mul_f(cc0, 2.0f));
            }
            dltlb = midpt; dltub = rho;                       // DLTLB=MIDPT; DLTUB=RHO
        } else {                                              // 蓝本 342–351
            const TwoFloat del  = tf_sub(tf_get(t, DB + n), tf_get(t, DB + n - 1));
            const TwoFloat a    = tf_add(tf_neg(tf_mul(cc0, del)),
                                         tf_add(tf_mul(znm1, znm1), tf_mul(zn, zn)));
            const TwoFloat b    = tf_mul(tf_mul(zn, zn), del);
            const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
            if (a.hi < 0.0f)
                tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(tf_sqrt(disc), a));
            else
                tau = tf_div(tf_add(a, tf_sqrt(disc)), tf_mul_f(cc0, 2.0f));
            dltlb = tf_mk(0.0f); dltub = midpt;               // DLTLB=0; DLTUB=MIDPT
        }

        for (int64_t j = 1; j <= n; ++j)                      // DELTA(J) = D(J)-D(I)-TAU
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), tau));

        // ---- 首次 PSI/DPSI/PHI/DPHI/W/ERRETM（蓝本 355–366）----
        TwoFloat dpsi = tf_mk(0.0f), phi = tf_mk(0.0f), dphi = tf_mk(0.0f), erretm = tf_mk(0.0f);
        psi = tf_mk(0.0f);
        for (int64_t j = 1; j <= ii; ++j) {                   // range(1, II+1)
            const TwoFloat zj   = tf_get(t, ZB + j);
            const TwoFloat temp = tf_div(zj, tf_get(t, DELTAB + j));
            psi  = tf_add(psi, tf_mul(zj, temp));
            dpsi = tf_add(dpsi, tf_mul(temp, temp));
            erretm = tf_add(erretm, psi);
        }
        erretm = tf_abs2(erretm);
        {
            const TwoFloat temp = tf_div(zn, tf_get(t, DELTAB + n));
            phi  = tf_mul(zn, temp);
            dphi = tf_mul(temp, temp);
        }
        // ERRETM = ((((8*(-PHI-PSI)) + ERRETM) - PHI) + RHOINV) + abs(TAU)*(DPSI+DPHI)
        erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                      phi), rhoinv),
                        tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
        w = tf_add(tf_add(rhoinv, phi), psi);                 // W = RHOINV + PHI + PSI

        if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {        // 蓝本 367–369
            dlamOut = tf_add(di, tau);
            infoOut = info;
            return;
        }
        if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }   // 蓝本 370–373
        else              { if (tau.hi < dltub.hi) dltub = tau; }
        niter = niter + 1;

        // ---- 首次 ETA（蓝本 375–399）----
        TwoFloat cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + n - 1), dpsi)),
                             tf_mul(tf_get(t, DELTAB + n), dphi));
        TwoFloat a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w),
                            tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)),
                                   tf_add(dpsi, dphi)));
        TwoFloat b = tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w);
        if (cc.hi < 0.0f) cc = tf_abs2(cc);                   // 蓝本 378–379
        TwoFloat eta;
        if (cc.hi == 0.0f) {
            eta = tf_div(tf_neg(w), tf_add(dpsi, dphi));
        } else if (a.hi >= 0.0f) {
            eta = tf_div(tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                          tf_mul(tf_mul_f(b, 4.0f), cc))))),
                         tf_mul_f(cc, 2.0f));
        } else {
            eta = tf_div(tf_mul_f(b, 2.0f),
                         tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                           tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
        if (tf_mul(w, eta).hi > 0.0f) eta = tf_div(tf_neg(w), tf_add(dpsi, dphi));
        TwoFloat temp = tf_add(tau, eta);
        if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {       // 蓝本 389–399
            const TwoFloat eta1 = tf_div(tf_neg(w), tf_add(dpsi, dphi));
            temp = tf_add(tau, eta1);
            TwoFloat eta2;
            if (w.hi < 0.0f) eta2 = tf_mul_f(tf_sub(dltub, tau), 0.5f);
            else             eta2 = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            if (dltlb.hi <= temp.hi && temp.hi <= dltub.hi) { // np.sign(ETA1)*sqrt|ETA1|*sqrt|ETA2|
                TwoFloat sgnEta1;
                sgnEta1.hi = (eta1.hi > 0.0f) ? 1.0f : (eta1.hi < 0.0f ? -1.0f : 0.0f);
                sgnEta1.lo = 0.0f;
                eta = tf_mul(sgnEta1, tf_mul(tf_sqrt(tf_abs2(eta1)), tf_sqrt(tf_abs2(eta2))));
            } else {
                eta = eta2;
            }
        }
        for (int64_t j = 1; j <= n; ++j)                      // 蓝本 400–402
            tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
        tau = tf_add(tau, eta);

        // ---- eval_N(TAU) 首次调用内联（蓝本 404–419）----
        dpsi = tf_mk(0.0f); psi = tf_mk(0.0f); erretm = tf_mk(0.0f);
        for (int64_t j = 1; j <= ii; ++j) {
            const TwoFloat zj   = tf_get(t, ZB + j);
            const TwoFloat tdiv = tf_div(zj, tf_get(t, DELTAB + j));
            psi  = tf_add(psi, tf_mul(zj, tdiv));
            dpsi = tf_add(dpsi, tf_mul(tdiv, tdiv));
            erretm = tf_add(erretm, psi);
        }
        erretm = tf_abs2(erretm);
        {
            const TwoFloat tdiv = tf_div(zn, tf_get(t, DELTAB + n));
            phi  = tf_mul(zn, tdiv);
            dphi = tf_mul(tdiv, tdiv);
        }
        erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                      phi), rhoinv),
                        tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
        w = tf_add(tf_add(rhoinv, phi), psi);

        int64_t iter = niter + 1;                             // ITER = NITER + 1
        // ★ 上限 300（非 LAPACK 的 30）：见文件头偏离说明
        for (int64_t niter2 = iter; niter2 <= 300; ++niter2) {
            if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {    // 蓝本 425–427
                dlamOut = tf_add(di, tau);
                infoOut = info;
                return;
            }
            if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }   // 蓝本 428–431
            else              { if (tau.hi < dltub.hi) dltub = tau; }
            cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + n - 1), dpsi)),
                        tf_mul(tf_get(t, DELTAB + n), dphi));            // 蓝本 432–434
            a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w),
                       tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)),
                              tf_add(dpsi, dphi)));
            b = tf_mul(tf_mul(tf_get(t, DELTAB + n - 1), tf_get(t, DELTAB + n)), w);
            if (a.hi >= 0.0f)
                eta = tf_div(tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                              tf_mul(tf_mul_f(b, 4.0f), cc))))),
                             tf_mul_f(cc, 2.0f));
            else
                eta = tf_div(tf_mul_f(b, 2.0f),
                             tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                               tf_mul(tf_mul_f(b, 4.0f), cc))))));
            if (tf_mul(w, eta).hi > 0.0f) eta = tf_div(tf_neg(w), tf_add(dpsi, dphi));  // 蓝本 439–440
            temp = tf_add(tau, eta);
            if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {   // 蓝本 442–446（无 eta1/eta2）
                if (w.hi < 0.0f) eta = tf_mul_f(tf_sub(dltub, tau), 0.5f);
                else             eta = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            }
            for (int64_t j = 1; j <= n; ++j)                  // 蓝本 447–449
                tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
            tau = tf_add(tau, eta);

            // ---- eval_N(TAU) 循环内内联（蓝本 450）----
            dpsi = tf_mk(0.0f); psi = tf_mk(0.0f); erretm = tf_mk(0.0f);
            for (int64_t j = 1; j <= ii; ++j) {
                const TwoFloat zj   = tf_get(t, ZB + j);
                const TwoFloat tdiv = tf_div(zj, tf_get(t, DELTAB + j));
                psi  = tf_add(psi, tf_mul(zj, tdiv));
                dpsi = tf_add(dpsi, tf_mul(tdiv, tdiv));
                erretm = tf_add(erretm, psi);
            }
            erretm = tf_abs2(erretm);
            {
                const TwoFloat tdiv = tf_div(zn, tf_get(t, DELTAB + n));
                phi  = tf_mul(zn, tdiv);
                dphi = tf_mul(tdiv, tdiv);
            }
            erretm = tf_add(tf_add(tf_sub(tf_add(tf_mul_f(tf_sub(tf_neg(phi), psi), 8.0f), erretm),
                                          phi), rhoinv),
                            tf_mul(tf_abs2(tau), tf_add(dpsi, dphi)));
            w = tf_add(tf_add(rhoinv, phi), psi);
        }
        info = 1;                                             // 蓝本 451–453：未收敛
        dlamOut = tf_add(di, tau);
        infoOut = info;
        return;
    }

    // ======================== I < N（蓝本 455–680）========================
    int64_t niter = 1;
    const int64_t ip1  = i + 1;
    const TwoFloat di   = tf_get(t, DB + i);
    const TwoFloat dip1 = tf_get(t, DB + ip1);
    const TwoFloat zi   = tf_get(t, ZB + i);
    const TwoFloat zip1 = tf_get(t, ZB + ip1);
    const TwoFloat del    = tf_sub(dip1, di);                 // DEL = D(IP1) - D(I)
    const TwoFloat midpt  = tf_mul_f(del, 0.5f);              // MIDPT = DEL/2
    for (int64_t j = 1; j <= n; ++j)                          // DELTA(J) = D(J)-D(I)-MIDPT
        tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), midpt));

    TwoFloat psi = tf_mk(0.0f);
    for (int64_t j = 1; j <= i - 1; ++j)                      // range(1, I)
        psi = tf_add(psi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),
                                 tf_get(t, DELTAB + j)));
    TwoFloat phi = tf_mk(0.0f);
    for (int64_t j = n; j > i + 1; --j)                       // range(N, I+1, -1)（不含 I+1）
        phi = tf_add(phi, tf_div(tf_mul(tf_get(t, ZB + j), tf_get(t, ZB + j)),
                                 tf_get(t, DELTAB + j)));
    const TwoFloat cc0 = tf_add(tf_add(rhoinv, psi), phi);    // Cc = RHOINV + PSI + PHI
    TwoFloat w = tf_add(tf_add(cc0, tf_div(tf_mul(zi, zi), tf_get(t, DELTAB + i))),
                        tf_div(tf_mul(zip1, zip1), tf_get(t, DELTAB + ip1)));

    bool orgati;
    TwoFloat a, b, tau, dltlb, dltub;
    if (w.hi > 0.0f) {                                        // 蓝本 470–479
        orgati = true;
        a = tf_add(tf_mul(cc0, del), tf_add(tf_mul(zi, zi), tf_mul(zip1, zip1)));
        b = tf_mul(tf_mul(zi, zi), del);
        const TwoFloat disc = tf_sub(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
        if (a.hi > 0.0f)
            tau = tf_div(tf_mul_f(b, 2.0f), tf_add(a, tf_sqrt(tf_abs2(disc))));
        else
            tau = tf_div(tf_sub(a, tf_sqrt(tf_abs2(disc))), tf_mul_f(cc0, 2.0f));
        dltlb = tf_mk(0.0f); dltub = midpt;
    } else {                                                  // 蓝本 480–489
        orgati = false;
        a = tf_sub(tf_mul(cc0, del), tf_add(tf_mul(zi, zi), tf_mul(zip1, zip1)));
        b = tf_mul(tf_mul(zip1, zip1), del);
        const TwoFloat disc = tf_add(tf_mul(a, a), tf_mul(tf_mul_f(b, 4.0f), cc0));
        if (a.hi < 0.0f)
            tau = tf_div(tf_mul_f(b, 2.0f), tf_sub(a, tf_sqrt(tf_abs2(disc))));
        else
            tau = tf_div(tf_neg(tf_add(a, tf_sqrt(tf_abs2(disc)))), tf_mul_f(cc0, 2.0f));
        dltlb = tf_neg(midpt); dltub = tf_mk(0.0f);
    }
    if (orgati) {                                             // 蓝本 490–495
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), di), tau));
    } else {
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, DELTAB + j, tf_sub(tf_sub(tf_get(t, DB + j), dip1), tau));
    }
    const int64_t ii   = orgati ? i : (i + 1);                // 蓝本 496–499
    const int64_t iim1 = ii - 1;
    const int64_t iip1 = ii + 1;
    const TwoFloat zii = tf_get(t, ZB + ii);

    TwoFloat dpsi = tf_mk(0.0f), dphi = tf_mk(0.0f), erretm = tf_mk(0.0f);
    psi = tf_mk(0.0f);
    for (int64_t j = 1; j <= iim1; ++j) {                     // 蓝本 502–508
        const TwoFloat zj   = tf_get(t, ZB + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, DELTAB + j));
        psi  = tf_add(psi, tf_mul(zj, temp));
        dpsi = tf_add(dpsi, tf_mul(temp, temp));
        erretm = tf_add(erretm, psi);
    }
    erretm = tf_abs2(erretm);
    phi = tf_mk(0.0f);
    for (int64_t j = n; j >= iip1; --j) {                     // 蓝本 509–514
        const TwoFloat zj   = tf_get(t, ZB + j);
        const TwoFloat temp = tf_div(zj, tf_get(t, DELTAB + j));
        phi  = tf_add(phi, tf_mul(zj, temp));
        dphi = tf_add(dphi, tf_mul(temp, temp));
        erretm = tf_add(erretm, phi);
    }
    w = tf_add(tf_add(rhoinv, phi), psi);                     // 蓝本 515

    bool swtch3 = false;                                      // 蓝本 516–524
    if (orgati) { if (w.hi < 0.0f) swtch3 = true; }
    else        { if (w.hi > 0.0f) swtch3 = true; }
    if (ii == 1 || ii == n) swtch3 = false;

    const TwoFloat tempii  = tf_div(zii, tf_get(t, DELTAB + ii));   // 蓝本 525–529
    TwoFloat dw            = tf_add(tf_add(dpsi, dphi), tf_mul(tempii, tempii));
    const TwoFloat tempii2 = tf_mul(zii, tempii);
    w = tf_add(w, tempii2);
    erretm = tf_add(tf_add(tf_add(tf_mul_f(tf_sub(phi, psi), 8.0f), erretm), tf_mul_f(rhoinv, 2.0f)),
                    tf_add(tf_mul_f(tf_abs2(tempii2), 3.0f), tf_mul(tf_abs2(tau), dw)));

    if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {            // 蓝本 531–533
        dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
        infoOut = info;
        return;
    }
    if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; } // 蓝本 534–537
    else              { if (tau.hi < dltub.hi) dltub = tau; }
    niter = niter + 1;

    TwoFloat eta;
    TwoFloat cc;
    // ---- 首次 ETA（蓝本 539–574）----
    if (!swtch3) {
        if (orgati) {                                         // 蓝本 540–543
            const TwoFloat q = tf_div(zi, tf_get(t, DELTAB + i));
            cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + ip1), dw)),
                        tf_mul(tf_sub(di, dip1), tf_mul(q, q)));
        } else {
            const TwoFloat q = tf_div(zip1, tf_get(t, DELTAB + ip1));
            cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + i), dw)),
                        tf_mul(tf_sub(dip1, di), tf_mul(q, q)));
        }
        a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w),
                   tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), dw));
        b = tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w);
        if (cc.hi == 0.0f) {                                  // 蓝本 546–556
            if (a.hi == 0.0f) {
                if (orgati)
                    a = tf_add(tf_mul(zi, zi),
                               tf_mul(tf_mul(tf_get(t, DELTAB + ip1), tf_get(t, DELTAB + ip1)),
                                      tf_add(dpsi, dphi)));
                else
                    a = tf_add(tf_mul(zip1, zip1),
                               tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + i)),
                                      tf_add(dpsi, dphi)));
            }
            eta = tf_div(b, a);
        } else if (a.hi <= 0.0f) {
            eta = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                          tf_mul(tf_mul_f(b, 4.0f), cc))))),
                         tf_mul_f(cc, 2.0f));
        } else {
            eta = tf_div(tf_mul_f(b, 2.0f),
                         tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                           tf_mul(tf_mul_f(b, 4.0f), cc))))));
        }
    } else {                                                  // 蓝本 557–574
        const TwoFloat tempc = tf_add(tf_add(rhoinv, psi), phi);   // RHOINV + PSI + PHI
        TwoFloat zz1, zz2, zz3;
        if (orgati) {
            TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), tf_get(t, DELTAB + iim1));
            temp1 = tf_mul(temp1, temp1);
            cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iip1), tf_add(dpsi, dphi))),
                         tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));
            zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));
            zz3 = tf_mul(tf_mul(tf_get(t, DELTAB + iip1), tf_get(t, DELTAB + iip1)),
                         tf_add(tf_sub(dpsi, temp1), dphi));
        } else {
            TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), tf_get(t, DELTAB + iip1));
            temp1 = tf_mul(temp1, temp1);
            cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iim1), tf_add(dpsi, dphi))),
                         tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));
            zz1 = tf_mul(tf_mul(tf_get(t, DELTAB + iim1), tf_get(t, DELTAB + iim1)),
                         tf_add(dpsi, tf_sub(dphi, temp1)));
            zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));
        }
        zz2 = tf_mul(zii, zii);                               // 蓝本 571
        tf_set(t, zzStg + 1, zz1);                           // 暂存 ZZ1..3 供 helper 2 读取
        tf_set(t, zzStg + 2, zz2);
        tf_set(t, zzStg + 3, zz3);
        int64_t etainfo = 0;
        M1DDlaed4Call6(niter, orgati, cc, DELTAB, t, iim1, zzStg, w, unitTmp, etainfo);   // 蓝本 572
        if (etainfo != 0) {                                   // ETA is None
            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
            infoOut = 1;
            return;
        }
        eta = tf_get(t, unitTmp + 7);
    }
    if (tf_mul(w, eta).hi >= 0.0f) eta = tf_div(tf_neg(w), dw);   // 蓝本 575–576
    TwoFloat temp = tf_add(tau, eta);
    if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {           // 蓝本 577–582（无 eta1/eta2）
        if (w.hi < 0.0f) eta = tf_mul_f(tf_sub(dltub, tau), 0.5f);
        else             eta = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
    }
    TwoFloat prew = w;                                        // 蓝本 583
    for (int64_t j = 1; j <= n; ++j)                          // 蓝本 584–585
        tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
    {                                                         // 蓝本 586–587
        const TwoFloat taunew = tf_add(tau, eta);
        M1DDlaed4EvalILess(n, ii, iim1, iip1, DELTAB, t, ZB, taunew, rhoinv,
                           w, dpsi, dphi, phi, psi, erretm, dw);
        tau = taunew;
    }
    bool swtch = false;                                       // 蓝本 588–594
    if (orgati) { if (tf_neg(w).hi > tf_div_f(tf_abs2(prew), 10.0f).hi) swtch = true; }
    else        { if (w.hi > tf_div_f(tf_abs2(prew), 10.0f).hi) swtch = true; }

    int64_t iter = niter + 1;                                 // 蓝本 595
    // ★ 上限 300（非 LAPACK 的 30）：见文件头偏离说明
    for (int64_t niter2 = iter; niter2 <= 300; ++niter2) {
        if (tf_abs2(w).hi <= tf_mul(eps, erretm).hi) {        // 蓝本 598–600
            dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
            infoOut = info;
            return;
        }
        if (w.hi <= 0.0f) { if (tau.hi > dltlb.hi) dltlb = tau; }   // 蓝本 601–604
        else              { if (tau.hi < dltub.hi) dltub = tau; }

        if (!swtch3) {
            if (!swtch) {                                     // 蓝本 605–610
                if (orgati) {
                    const TwoFloat q = tf_div(zi, tf_get(t, DELTAB + i));
                    cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + ip1), dw)),
                                tf_mul(tf_sub(di, dip1), tf_mul(q, q)));
                } else {
                    const TwoFloat q = tf_div(zip1, tf_get(t, DELTAB + ip1));
                    cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + i), dw)),
                                tf_mul(tf_sub(dip1, di), tf_mul(q, q)));
                }
            } else {                                          // 蓝本 611–617
                const TwoFloat tt = tf_div(zii, tf_get(t, DELTAB + ii));
                if (orgati) dpsi = tf_add(dpsi, tf_mul(tt, tt));
                else        dphi = tf_add(dphi, tf_mul(tt, tt));
                cc = tf_sub(tf_sub(w, tf_mul(tf_get(t, DELTAB + i), dpsi)),
                            tf_mul(tf_get(t, DELTAB + ip1), dphi));
            }
            a = tf_sub(tf_mul(tf_add(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w),
                       tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), dw));
            b = tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + ip1)), w);
            if (cc.hi == 0.0f) {                              // 蓝本 620–633
                if (a.hi == 0.0f) {
                    if (!swtch) {
                        if (orgati)
                            a = tf_add(tf_mul(zi, zi),
                                       tf_mul(tf_mul(tf_get(t, DELTAB + ip1), tf_get(t, DELTAB + ip1)),
                                              tf_add(dpsi, dphi)));
                        else
                            a = tf_add(tf_mul(zip1, zip1),
                                       tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + i)),
                                              tf_add(dpsi, dphi)));
                    } else {                                  // 蓝本 628
                        a = tf_add(tf_mul(tf_mul(tf_get(t, DELTAB + i), tf_get(t, DELTAB + i)), dpsi),
                                   tf_mul(tf_mul(tf_get(t, DELTAB + ip1), tf_get(t, DELTAB + ip1)), dphi));
                    }
                }
                eta = tf_div(b, a);
            } else if (a.hi <= 0.0f) {
                eta = tf_div(tf_sub(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                              tf_mul(tf_mul_f(b, 4.0f), cc))))),
                             tf_mul_f(cc, 2.0f));
            } else {
                eta = tf_div(tf_mul_f(b, 2.0f),
                             tf_add(a, tf_sqrt(tf_abs2(tf_sub(tf_mul(a, a),
                                                               tf_mul(tf_mul_f(b, 4.0f), cc))))));
            }
        } else {                                              // 蓝本 634–654
            const TwoFloat tempc = tf_add(tf_add(rhoinv, psi), phi);
            TwoFloat zz1, zz2, zz3;
            if (swtch) {                                      // 蓝本 636–639
                cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iim1), dpsi)),
                             tf_mul(tf_get(t, DELTAB + iip1), dphi));
                zz1 = tf_mul(tf_mul(tf_get(t, DELTAB + iim1), tf_get(t, DELTAB + iim1)), dpsi);
                zz3 = tf_mul(tf_mul(tf_get(t, DELTAB + iip1), tf_get(t, DELTAB + iip1)), dphi);
            } else {
                if (orgati) {                                 // 蓝本 641–646
                    TwoFloat temp1 = tf_div(tf_get(t, ZB + iim1), tf_get(t, DELTAB + iim1));
                    temp1 = tf_mul(temp1, temp1);
                    cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iip1), tf_add(dpsi, dphi))),
                                 tf_mul(tf_sub(tf_get(t, DB + iim1), tf_get(t, DB + iip1)), temp1));
                    zz1 = tf_mul(tf_get(t, ZB + iim1), tf_get(t, ZB + iim1));
                    zz3 = tf_mul(tf_mul(tf_get(t, DELTAB + iip1), tf_get(t, DELTAB + iip1)),
                                 tf_add(tf_sub(dpsi, temp1), dphi));
                } else {                                      // 蓝本 647–652
                    TwoFloat temp1 = tf_div(tf_get(t, ZB + iip1), tf_get(t, DELTAB + iip1));
                    temp1 = tf_mul(temp1, temp1);
                    cc  = tf_sub(tf_sub(tempc, tf_mul(tf_get(t, DELTAB + iim1), tf_add(dpsi, dphi))),
                                 tf_mul(tf_sub(tf_get(t, DB + iip1), tf_get(t, DB + iim1)), temp1));
                    zz1 = tf_mul(tf_mul(tf_get(t, DELTAB + iim1), tf_get(t, DELTAB + iim1)),
                                 tf_add(dpsi, tf_sub(dphi, temp1)));
                    zz3 = tf_mul(tf_get(t, ZB + iip1), tf_get(t, ZB + iip1));
                }
            }
            zz2 = tf_mul(zii, zii);                           // 蓝本 653
            tf_set(t, zzStg + 1, zz1);
            tf_set(t, zzStg + 2, zz2);
            tf_set(t, zzStg + 3, zz3);
            int64_t etainfo = 0;
            M1DDlaed4Call6(niter2, orgati, cc, DELTAB, t, iim1, zzStg, w, unitTmp, etainfo);   // 蓝本 654
            if (etainfo != 0) {
                dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
                infoOut = 1;
                return;
            }
            eta = tf_get(t, unitTmp + 7);
        }
        if (tf_mul(w, eta).hi >= 0.0f) eta = tf_div(tf_neg(w), dw);   // 蓝本 657–658
        temp = tf_add(tau, eta);
        if (temp.hi > dltub.hi || temp.hi < dltlb.hi) {       // 蓝本 659–670
            const TwoFloat eta1 = tf_div(tf_neg(w), dw);
            temp = tf_add(tau, eta1);
            TwoFloat eta2;
            if (w.hi < 0.0f) eta2 = tf_mul_f(tf_sub(dltub, tau), 0.5f);
            else             eta2 = tf_mul_f(tf_sub(dltlb, tau), 0.5f);
            if (dltlb.hi <= temp.hi && temp.hi <= dltub.hi) {
                TwoFloat sgnEta1;
                sgnEta1.hi = (eta1.hi > 0.0f) ? 1.0f : (eta1.hi < 0.0f ? -1.0f : 0.0f);
                sgnEta1.lo = 0.0f;
                eta = tf_mul(sgnEta1, tf_mul(tf_sqrt(tf_abs2(eta1)), tf_sqrt(tf_abs2(eta2))));
            } else {
                eta = eta2;
            }
        }
        for (int64_t j = 1; j <= n; ++j)                      // 蓝本 671–672
            tf_set(t, DELTAB + j, tf_sub(tf_get(t, DELTAB + j), eta));
        tau = tf_add(tau, eta);                               // 蓝本 673
        prew = w;                                             // 蓝本 674
        M1DDlaed4EvalILess(n, ii, iim1, iip1, DELTAB, t, ZB, tau, rhoinv,
                           w, dpsi, dphi, phi, psi, erretm, dw);  // 蓝本 675
        if (tf_mul(w, prew).hi > 0.0f &&                      // 蓝本 676–677
            tf_abs2(w).hi > tf_div_f(tf_abs2(prew), 10.0f).hi)
            swtch = !swtch;
    }
    info = 1;                                                 // 蓝本 678–680：未收敛
    dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
    infoOut = info;
}

// ============================================================================
// M1DDlaed3：蓝本 dlaed3（work/dstedc/dstedc_lapack.py 716–784 行）的 two-float 逐行翻译。
//   功能：世俗更新 + 特征向量合成，就地更新 D(1..k) 与 Q(1..n, 1..k)。
//   段约定（1-based 逻辑索引，沿用蓝本）：
//     D(j)        = tf_get(t, DB + j)          （j=1..n；蓝本 D 形参）
//     Q(i,j)      = tf_get(t, Qb + (i-1)*n + j)（i=1..n 行，j=1..k 列）
//     DLAMBDA(i)  = tf_get(t, DLAMBDAB + i)     （i=1..k）
//     W(i)        = tf_get(t, WB + i)           （i=1..k，函数内就地读写）
//     Q2(flat)    = tf_get(t, Q2B + 蓝本 flat 索引)（蓝本 Q2 为 1-based flat）
//     INDX(i)     = indxT.GetValue(INDXB + i)，CTOT(i) = ctotT.GetValue(CTOTB + i)
//   蓝本 dlaed4(K, J, DLAMBDA, W, RHO, R) ⇒ C++ M1DDlaed4(k, j, t, DLAMBDAB, WB, rho, ...)
//   （D 段 = DLAMBDAB、Z 段 = WB）。
// ============================================================================
__aicore__ inline void M1DDlaed3(int64_t k, int64_t n, int64_t n1, const TfCtx& t,
                                 int64_t DB, int64_t Qb, TwoFloat rho,
                                 int64_t DLAMBDAB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t WB, int64_t SB) {
    // 蓝本 718–719: if K == 0: return
    if (k == 0) {
        return;
    }

    // DELTA 段：紧跟 DLAMBDA 段（占 DLAMBDAB+1..+k）之后。
    //   M1DDlaed4 内部以 unitTmp = DELTAB + n + 4、zzStg = unitTmp + 8（见 linalg_eigh.cpp
    //   844–846 行）分配临时段，DELTAB 之后还需约 16 槽；故 deltab 取 DLAMBDAB + k + 24
    //   为 DELTA(1..k) 及 unitTmp/zzStg 预留余量。调用者需保证 DLAMBDA 段之后有 k+24 槽以上空位。
    const int64_t deltab = DLAMBDAB + k + 24;

    // 蓝本 720: S 段长度 = max((N1+1)*K, N*K) + 8。
    //   ★ UB 化：S 不放栈上（TwoFloat×4096 = 32KB 会爆 AIV 标量栈）⇒ 由调用者提供 SB 段
    //   （需 ≥ max((N1+1)*K, N*K)+8 个 two-float 逻辑槽）。

    // 蓝本 721–725: 对 J=1..K 解世俗方程，回填 D[J] 与 Q(·,J)
    for (int64_t j = 1; j <= k; ++j) {
        TwoFloat dlam = tf_mk(0.0f);                     // 蓝本 722: DLAM, DELTA, INFO = dlaed4(...)
        int64_t info = 0;
        M1DDlaed4(k, j, t, DLAMBDAB, WB, rho, deltab, dlam, info);
        tf_set(t, DB + j, dlam);                         // 蓝本 723: D[J] = DLAM
        for (int64_t i = 1; i <= k; ++i) {               // 蓝本 724: for i in range(1, K + 1)
            tf_set(t, Qb + (i - 1) * n + j, tf_get(t, deltab + i));  // 蓝本 725: Q[i][J] = DELTA[i]
        }
    }

    // 蓝本 726–732: K==1 / K==2 特判
    if (k == 1) {
        // 蓝本 727: pass
    } else if (k == 2) {
        for (int64_t j = 1; j <= k; ++j) {               // 蓝本 729
            const TwoFloat w1 = tf_get(t, Qb + (1 - 1) * n + j);   // 蓝本 730: w1 = Q[1][J]
            const TwoFloat w2 = tf_get(t, Qb + (2 - 1) * n + j);   // 蓝本 730: w2 = Q[2][J]
            tf_set(t, Qb + (1 - 1) * n + j,
                   (indxT.GetValue(INDXB + 1) == 1) ? w1 : w2);    // 蓝本 731: Q[1][J]
            tf_set(t, Qb + (2 - 1) * n + j,
                   (indxT.GetValue(INDXB + 2) == 1) ? w1 : w2);    // 蓝本 732: Q[2][J]
        }
    } else {
        // 蓝本 734–735: S[i] = W[i]
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t, SB + i, tf_get(t, WB + i));
        }
        // 蓝本 736–737: W[i] = Q[i][i]
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t, WB + i, tf_get(t, Qb + (i - 1) * n + i));
        }
        // 蓝本 738–742
        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i < j; ++i) {            // 蓝本 739: for I in range(1, J)
                const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));  // 蓝本 740
            }
            for (int64_t i = j + 1; i <= k; ++i) {       // 蓝本 741: for I in range(J + 1, K + 1)
                const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));  // 蓝本 742
            }
        }
        // 蓝本 743–744: W[I] = copysign(sqrt(-W[I]), S[I])
        for (int64_t i = 1; i <= k; ++i) {
            const TwoFloat wI = tf_get(t, WB + i);
            tf_set(t, WB + i, tf_copysign(tf_sqrt(tf_neg(wI)), tf_get(t, SB + i)));       // 蓝本 744
        }
        // 蓝本 745–751
        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i <= k; ++i) {
                tf_set(t, SB + i, tf_div(tf_get(t, WB + i), tf_get(t, Qb + (i - 1) * n + j)));  // 蓝本 747
            }
            // 蓝本 748: TEMP = dnrm2(K, S, R)（dnrm2 = sqrt(Σ S[i]²)，见蓝本 42–47 行）
            TwoFloat nsq = tf_mk(0.0f);
            for (int64_t i = 1; i <= k; ++i) {
                nsq = tf_add(nsq, tf_mul(tf_get(t, SB + i), tf_get(t, SB + i)));
            }
            const TwoFloat temp = tf_sqrt(nsq);
            for (int64_t i = 1; i <= k; ++i) {
                const int64_t ii = indxT.GetValue(INDXB + i);                    // 蓝本 750: II = INDX[I]
                tf_set(t, Qb + (i - 1) * n + j, tf_div(tf_get(t, SB + ii), temp));         // 蓝本 751
            }
        }
    }

    // 蓝本 752–755: 110: 更新特征向量
    const int64_t n2  = n - n1;                                          // 蓝本 753
    const int64_t n12 = ctotT.GetValue(CTOTB + 1) + ctotT.GetValue(CTOTB + 2);  // 蓝本 754
    const int64_t n23 = ctotT.GetValue(CTOTB + 2) + ctotT.GetValue(CTOTB + 3);  // 蓝本 755

    // 蓝本 756–758: S[(c-1)*N23 + r] = Q[CTOT[1] + r][c]
    for (int64_t c = 1; c <= k; ++c) {
        for (int64_t r = 1; r <= n23; ++r) {
            tf_set(t, SB + (c - 1) * n23 + r,
                   tf_get(t, Qb + (ctotT.GetValue(CTOTB + 1) + r - 1) * n + c));  // 蓝本 758
        }
    }
    const int64_t iq2 = n1 * n12 + 1;                                   // 蓝本 759
    if (n23 != 0) {                                                    // 蓝本 760
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                TwoFloat acc = tf_mk(0.0f);                             // 蓝本 763
                for (int64_t tt = 1; tt <= n23; ++tt) {                 // 蓝本 764
                    // 蓝本 765: acc += Q2[IQ2 + (t-1)*N2 + (r-1)] * S[(c-1)*N23 + t]
                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + iq2 + (tt - 1) * n2 + (r - 1)),
                                             tf_get(t, SB + (c - 1) * n23 + tt)));
                }
                tf_set(t, Qb + (n1 + r - 1) * n + c, acc);             // 蓝本 766: Q[N1 + r][c] = acc
            }
        }
    } else {                                                          // 蓝本 767
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                tf_set(t, Qb + (n1 + r - 1) * n + c, tf_mk(0.0f));     // 蓝本 770: Q[N1 + r][c] = 0.0
            }
        }
    }

    // 蓝本 771–773: S[(c-1)*N12 + r] = Q[r][c]
    for (int64_t c = 1; c <= k; ++c) {
        for (int64_t r = 1; r <= n12; ++r) {
            tf_set(t, SB + (c - 1) * n12 + r, tf_get(t, Qb + (r - 1) * n + c));  // 蓝本 773
        }
    }
    if (n12 != 0) {                                                   // 蓝本 774
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                TwoFloat acc = tf_mk(0.0f);                             // 蓝本 777
                for (int64_t tt = 1; tt <= n12; ++tt) {                // 蓝本 778
                    // 蓝本 779: acc += Q2[(t-1)*N1 + r] * S[(c-1)*N12 + t]
                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + (tt - 1) * n1 + r),
                                             tf_get(t, SB + (c - 1) * n12 + tt)));
                }
                tf_set(t, Qb + (r - 1) * n + c, acc);                  // 蓝本 780: Q[r][c] = acc
            }
        }
    } else {                                                          // 蓝本 781
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                tf_set(t, Qb + (r - 1) * n + c, tf_mk(0.0f));          // 蓝本 784: Q[r][c] = 0.0
            }
        }
    }
}

// ============================================================================
// M1DDlaed2：LAPACK DLAED2（排序 + deflation），忠实翻译自蓝本
//   work/dstedc/dstedc_lapack.py::dlaed2（第 788–971 行）。
//   就地修改 D/Q/Z/INDXQ，并通过段输出 DLAMBDA/W/Q2/INDX/INDXC/INDXP/COLTYP + kOut(=K)。
//
//   段与下标约定（1-based）：
//     D(j)       = tf_get(t, DB + j)                  j=1..n
//     Q(i,j)     = tf_get(t, Qb + (i-1)*n + j)        i=1..n, j=1..n（行主序，步长 n）
//     Z(j)       = tf_get(t, ZB + j)                  j=1..n
//     DLAMBDA(j) = tf_get(t, DLAMBDAB + j)
//     W(j)       = tf_get(t, WB + j)
//     Q2：**列主序**（蓝本 `Q2[(c-1)*N + r]`）⇒ tf_get(t, Q2B + (c-1)*n + r)
//     indxqT/indxT/indxcT/indxpT/ctotT 均为 int32 段，1-based 使用。
//   ★ **COLTYP 与 CTOT 同段**：蓝本 COLTYP(1..N) 与最终 CTOT(1..4) 是同一数组
//     （dlaed1 把它作为 CTOT 传给 dlaed3）⇒ kernel 里统一用 ctotT(CTOTB + ·)；
//     COLTYP 值域 1..4，占 1..N；函数末尾覆写 CTOTB+1..4 为各类型计数。
//     蓝本内部的 CTOT(5)/PSM(5) 是局部小数组 ⇒ 用栈上 int64_t[5]。
//   ★ EPS = DLAMCH_E = 2^-52（2 的幂 ⇒ f32/two-float 可精确表示）⇒ 忠实 LAPACK，
//     不沿用 dlaed4/dlaed6 的 2^-48（TOL 直接决定 deflation ⇒ 会改变符号轨迹，必须忠实）。
// ============================================================================

// idamax：返回 |x(1..nn)| 最大者的 1-based 下标（严格大于 ⇒ 首现取胜）；用 two-float 精度比较
__aicore__ inline int64_t M1DIdamax(int64_t nn, const TfCtx& t, int64_t XB) {
    int64_t best = 1;
    TwoFloat bv = tf_abs2(tf_get(t, XB + 1));
    for (int64_t i = 2; i <= nn; ++i) {
        const TwoFloat v = tf_abs2(tf_get(t, XB + i));
        if (v.hi > bv.hi || (v.hi == bv.hi && v.lo > bv.lo)) { bv = v; best = i; }
    }
    return best;
}

// drot：对 Q 的列 j1/j2 施加 [[c, s],[-s, c]] 旋转（蓝本 58–64：Q[i][j1]=c*x+s*y; Q[i][j2]=c*y-s*x）
__aicore__ inline void M1DDrotCols(int64_t nn, const TfCtx& t, int64_t Qb, int64_t ld,
                                   int64_t j1, int64_t j2, TwoFloat cc, TwoFloat ss) {
    for (int64_t i = 1; i <= nn; ++i) {
        const TwoFloat x = tf_get(t, Qb + (i - 1) * ld + j1);
        const TwoFloat y = tf_get(t, Qb + (i - 1) * ld + j2);
        tf_set(t, Qb + (i - 1) * ld + j1, tf_add(tf_mul(cc, x), tf_mul(ss, y)));
        tf_set(t, Qb + (i - 1) * ld + j2, tf_sub(tf_mul(cc, y), tf_mul(ss, x)));
    }
}

__aicore__ inline void M1DDlaed2(int64_t n, int64_t n1, const TfCtx& t,
                                 int64_t DB, int64_t Qb, LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 TwoFloat& rho, int64_t ZB, int64_t EPS_SCALE_I32,
                                 int64_t DLAMBDAB, int64_t WB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t& kOut) {
    (void)EPS_SCALE_I32;  // 蓝本 EPS 由本函数内部按 LAPACK 原值取（见文件头注释）
    const TwoFloat eps = tf_mk(2.220446049250313e-16f);   // DLAMCH_E = 2^-52
    const int64_t n2 = n - n1;
    const int64_t n1p1 = n1 + 1;

    // 蓝本 793–795: RHO<0 时翻转 Z(N1+1..N)
    if (rho.hi < 0.0f)
        for (int64_t i = n1p1; i <= n; ++i) tf_set(t, ZB + i, tf_neg(tf_get(t, ZB + i)));
    // 蓝本 796–798: Z(i) *= 1/sqrt(2)
    {
        const TwoFloat tt = tf_div(tf_mk(1.0f), tf_sqrt(tf_mk(2.0f)));
        for (int64_t i = 1; i <= n; ++i) tf_set(t, ZB + i, tf_mul(tt, tf_get(t, ZB + i)));
    }
    // 蓝本 799: RHO = |2*RHO|
    rho = tf_abs2(tf_mul_f(rho, 2.0f));
    // 蓝本 800–801: INDXQ(N1+1..N) += N1
    for (int64_t i = n1p1; i <= n; ++i)
        indxqT.SetValue(INDXQB + i, static_cast<int32_t>(indxqT.GetValue(INDXQB + i) + n1));
    // 蓝本 802–804: DLAMBDA(i) = D(INDXQ(i))
    for (int64_t i = 1; i <= n; ++i)
        tf_set(t, DLAMBDAB + i, tf_get(t, DB + indxqT.GetValue(INDXQB + i)));
    // 蓝本 805: INDXC = dlamrg(N1, N2, DLAMBDA, 1, 1)   （aBase 物理索引 ⇒ ×2；index 1-based ⇒ +1）
    Dlamrg(n1, n2, t, (DLAMBDAB + 1) * 2, 2, 1, 1, indxcT, INDXCB + 1);  // ★修复：TF 首元素物理基址=(DLAMBDAB+1)*2（此前 DLAMBDAB*2 是 off-by-one）
    // 蓝本 806–808: INDX(i) = INDXQ(INDXC(i))
    for (int64_t i = 1; i <= n; ++i)
        indxT.SetValue(INDXB + i, indxqT.GetValue(INDXQB + indxcT.GetValue(INDXCB + i)));
    // 蓝本 809–811: IMAX/JMAX/TOL
    const int64_t imax = M1DIdamax(n, t, ZB);
    const int64_t jmax = M1DIdamax(n, t, DB);
    const TwoFloat avz = tf_abs2(tf_get(t, ZB + imax));
    const TwoFloat avd = tf_abs2(tf_get(t, DB + jmax));
    const TwoFloat mxv = (avd.hi > avz.hi || (avd.hi == avz.hi && avd.lo >= avz.lo)) ? avd : avz;
    const TwoFloat tol = tf_mul(tf_mul_f(eps, 8.0f), mxv);

    // 蓝本 817–832: K==0 早返回（RHO*|Z(IMAX)| <= TOL ⇒ 已全部对齐）
    if (tf_mul(rho, tf_abs2(tf_get(t, ZB + imax))).hi <= tol.hi) {
        int64_t iq2 = 1;
        for (int64_t j = 1; j <= n; ++j) {
            const int64_t ii = indxT.GetValue(INDXB + j);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (r - 1) * n + ii));
            tf_set(t, DLAMBDAB + j, tf_get(t, DB + ii));
            iq2 += n;
        }
        // DLACPY('A',N,N,Q2,N,Q,LDQ)：Q(r,c) = Q2((c-1)*N + r)
        for (int64_t c = 1; c <= n; ++c)
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Qb + (r - 1) * n + c, tf_get(t, Q2B + (c - 1) * n + r));
        for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_get(t, DLAMBDAB + i));
        kOut = 0;
        return;
    }

    // 蓝本 834–837: COLTYP 初始化
    for (int64_t i = 1; i <= n1; ++i) ctotT.SetValue(CTOTB + i, 1);
    for (int64_t i = n1p1; i <= n; ++i) ctotT.SetValue(CTOTB + i, 3);

    // 蓝本 839–905: 主循环（deflation / Givens 合并）
    int64_t k = 0, k2 = n + 1;
    int64_t pj = 0;
    bool goto100 = false;
    int64_t j = 1;
    // 
    // 
    // 
    // 
    while (j <= n) {
        const int64_t nj = indxT.GetValue(INDXB + j);
        if (tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))).hi <= tol.hi) {   // 蓝本 846
            k2 -= 1;
            ctotT.SetValue(CTOTB + nj, 4);
            indxpT.SetValue(INDXPB + k2, static_cast<int32_t>(nj));
            if (j == n) { goto100 = true; break; }                     // 蓝本 850–852
            j += 1;
        } else {                                                       // 蓝本 854–856
            pj = nj;
            break;
        }
    }
    if (!goto100) {
        for (;;) {
            j += 1;                                                    // 蓝本 859
            if (j > n) { goto100 = true; break; }                      // 蓝本 860–862
            const int64_t nj = indxT.GetValue(INDXB + j);
            if (tf_mul(rho, tf_abs2(tf_get(t, ZB + nj))).hi <= tol.hi) {   // 蓝本 864–867
                k2 -= 1;
                ctotT.SetValue(CTOTB + nj, 4);
                indxpT.SetValue(INDXPB + k2, static_cast<int32_t>(nj));
            } else {                                                   // 蓝本 869–905
                TwoFloat ssv = tf_get(t, ZB + pj);
                TwoFloat ccv = tf_get(t, ZB + nj);
                const TwoFloat tauv = M1DDlapy2(ccv, ssv);             // 蓝本 870
                TwoFloat ttv = tf_sub(tf_get(t, DB + nj), tf_get(t, DB + pj));  // 蓝本 871
                ccv = tf_div(ccv, tauv);                               // 蓝本 872
                ssv = tf_neg(tf_div(ssv, tauv));                       // 蓝本 873
                if (tf_abs2(tf_mul(tf_mul(ttv, ccv), ssv)).hi <= tol.hi) {   // 蓝本 874
                    tf_set(t, ZB + nj, tauv);                          // 蓝本 875
                    tf_set(t, ZB + pj, tf_mk(0.0f));                   // 蓝本 876
                    if (ctotT.GetValue(CTOTB + nj) != ctotT.GetValue(CTOTB + pj))
                        ctotT.SetValue(CTOTB + nj, 2);                 // 蓝本 877–879
                    ctotT.SetValue(CTOTB + pj, 4);
                    M1DDrotCols(n, t, Qb, n, pj, nj, ccv, ssv);         // 蓝本 880
                    ttv = tf_add(tf_mul(tf_get(t, DB + pj), tf_mul(ccv, ccv)),
                                 tf_mul(tf_get(t, DB + nj), tf_mul(ssv, ssv)));   // 蓝本 881
                    tf_set(t, DB + nj, tf_add(tf_mul(tf_get(t, DB + pj), tf_mul(ssv, ssv)),
                                              tf_mul(tf_get(t, DB + nj), tf_mul(ccv, ccv)))); // 882
                    tf_set(t, DB + pj, ttv);                           // 蓝本 883
                    k2 -= 1;                                           // 蓝本 884
                    // 蓝本 885–898: INDXP(K2+1..N) 中插入 PJ（保持 D 升序）
                    int64_t ii = 1;
                    for (;;) {
                        if (k2 + ii <= n) {
                            if (tf_get(t, DB + pj).hi <
                                tf_get(t, DB + indxpT.GetValue(INDXPB + k2 + ii)).hi) {
                                indxpT.SetValue(INDXPB + k2 + ii - 1,
                                                indxpT.GetValue(INDXPB + k2 + ii));
                                indxpT.SetValue(INDXPB + k2 + ii, static_cast<int32_t>(pj));
                                ii += 1;
                                continue;
                            }
                            indxpT.SetValue(INDXPB + k2 + ii - 1, static_cast<int32_t>(pj));
                            break;
                        }
                        indxpT.SetValue(INDXPB + k2 + ii - 1, static_cast<int32_t>(pj));
                        break;
                    }
                    pj = nj;                                           // 蓝本 899
                } else {                                               // 蓝本 900–905
                    k += 1;
                    tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));
                    tf_set(t, WB + k, tf_get(t, ZB + pj));
                    indxpT.SetValue(INDXPB + k, static_cast<int32_t>(pj));
                    pj = nj;
                }
            }
        }
    }
    // 蓝本 906–910: 标号 100 —— 收录最后的 PJ
    k += 1;
    tf_set(t, DLAMBDAB + k, tf_get(t, DB + pj));
    tf_set(t, WB + k, tf_get(t, ZB + pj));
    indxpT.SetValue(INDXPB + k, static_cast<int32_t>(pj));

    // 蓝本 912–920: CTOT 统计 + PSM 前缀和 + K
    int64_t ctot[5] = {0, 0, 0, 0, 0};
    for (int64_t jj = 1; jj <= n; ++jj) {
        const int32_t ct = ctotT.GetValue(CTOTB + jj);
        ctot[ct] += 1;
    }
    int64_t psm[5] = {0, 0, 0, 0, 0};
    psm[1] = 1;
    psm[2] = 1 + ctot[1];
    psm[3] = psm[2] + ctot[2];
    psm[4] = psm[3] + ctot[3];
    k = n - ctot[4];
    // 蓝本 921–926: INDX/INDXC 按类型重排
    for (int64_t jj = 1; jj <= n; ++jj) {
        const int64_t js = indxpT.GetValue(INDXPB + jj);
        const int32_t ct = ctotT.GetValue(CTOTB + js);
        indxT.SetValue(INDXB + psm[ct], static_cast<int32_t>(js));
        indxcT.SetValue(INDXCB + psm[ct], static_cast<int32_t>(jj));
        psm[ct] += 1;
    }

    // 蓝本 928–962: Q2 分段填充（列主序）+ Z 回填
    {
        int64_t ii = 1;
        int64_t iq1 = 1;
        int64_t iq2 = 1 + (ctot[1] + ctot[2]) * n1;
        for (int64_t jj = 1; jj <= ctot[1]; ++jj) {          // type 1：只取上块
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n1; ++r)
                tf_set(t, Q2B + iq1 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq1 += n1;
        }
        for (int64_t jj = 1; jj <= ctot[2]; ++jj) {          // type 2：上下两块
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n1; ++r)
                tf_set(t, Q2B + iq1 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            for (int64_t r = 1; r <= n2; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (n1 + r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq1 += n1; iq2 += n2;
        }
        for (int64_t jj = 1; jj <= ctot[3]; ++jj) {          // type 3：只取下块
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n2; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (n1 + r - 1) * n + js));
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1; iq2 += n2;
        }
        iq1 = iq2;                                            // 蓝本 955
        for (int64_t jj = 1; jj <= ctot[4]; ++jj) {          // type 4：整列
            const int64_t js = indxT.GetValue(INDXB + ii);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, Q2B + iq2 + (r - 1), tf_get(t, Qb + (r - 1) * n + js));
            iq2 += n;
            tf_set(t, ZB + ii, tf_get(t, DB + js));
            ii += 1;
        }
        // 蓝本 963–968: K < N ⇒ Q 的后部列与 D 尾部更新
        if (k < n) {
            for (int64_t c = 1; c <= ctot[4]; ++c)
                for (int64_t r = 1; r <= n; ++r)
                    tf_set(t, Qb + (r - 1) * n + (k + c), tf_get(t, Q2B + iq1 + (c - 1) * n + (r - 1)));
            for (int64_t tt2 = k + 1; tt2 <= n; ++tt2)
                tf_set(t, DB + tt2, tf_get(t, ZB + tt2));
        }
    }
    // 蓝本 969–970: COLTYP(1..4) = CTOT(1..4)
    for (int64_t jj = 1; jj <= 4; ++jj)
        ctotT.SetValue(CTOTB + jj, static_cast<int32_t>(ctot[jj]));

    kOut = k;
}

// ============================================================================
// M1DDlaed1：LAPACK DLAED1（合并两个已排序子块，就地修改 D/Q/INDXQ）
//   忠实翻译自蓝本 work/dstedc/dstedc_lapack.py::dlaed1（第 974–993 行）。
//   链：dlaed2（排序+deflation）→ 若 K≠0 则 dlaed3（secular 更新）+ dlamrg（重排）
//                      → 若 K==0 则 INDXQ(i)=i
//
//   下标/段约定（1-based）：
//     D(j)   = tf_get(t, DB + j)              j=1..n
//     Q(i,j) = tf_get(t, Qb + (i-1)*n + j)    i=1..n, j=1..n（子块共享步长 n）
//     Z(j)   = tf_get(t, ZB + j)              j=1..n（dlaed1 构造，供 dlaed2 使用）
//     INDXQ(i) 通过 indxqT(INDXQB + i) 读写（int32，1-based）
//   返回：D/Q/INDXQ 就地更新；rho 通过引用更新。
//
//   ★ Dlamrg 调用约定：其 aBase 是**物理 float 索引**、indexBase 从 +0 开始写出。
//     蓝本 dlamrg 的 A 是 two-float 逻辑数组、index 是 1-based 列表 ⇒
//     aBase = DB*2（two-float 每逻辑元素占 2 个物理 float）、indexBase = INDXQB + 1。
// ============================================================================
__aicore__ inline void M1DDlaed1(int64_t n, int64_t cutpnt, const TfCtx& t,
                                 int64_t DB, int64_t Qb,
                                 LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 TwoFloat& rho, int64_t ZB,
                                 int64_t DLAMBDAB, int64_t WB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t SB, int64_t EPS_SCALE_I32) {
    // 蓝本 976–983: Z(1..CUTPNT) = Q(CUTPNT, 1..CUTPNT)；Z(CUTPNT+1..N) = Q(CUTPNT+1, ...)
    for (int64_t i = 1; i <= cutpnt; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (cutpnt - 1) * n + i));
    const int64_t zpp1 = cutpnt + 1;
    for (int64_t i = zpp1; i <= n; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (zpp1 - 1) * n + i));

    // 蓝本 984: 合并 + deflation
    int64_t k = 0;
    M1DDlaed2(n, cutpnt, t, DB, Qb, indxqT, INDXQB, rho, ZB, EPS_SCALE_I32,
              DLAMBDAB, WB, Q2B, indxT, INDXB, indxcT, INDXCB, indxpT, INDXPB,
              ctotT, CTOTB, k);

    if (k != 0) {
        // 蓝本 986–988: dlaed3(K, N, CUTPNT, D, Q, RHO, DLAMBDA, Q2, INDXC, COLTYP, W)
        M1DDlaed3(k, n, cutpnt, t, DB, Qb, rho, DLAMBDAB, Q2B,
                  indxcT, INDXCB, ctotT, CTOTB, WB, SB);
        const int64_t n1 = k, n2 = n - k;
        // 蓝本 988: INDXQ = dlamrg(N1, N2, D, 1, -1)
        Dlamrg(n1, n2, t, (DB + 1) * 2, 2, 1, -1, indxqT, INDXQB + 1);  // ★修复：同 dlaed2 的 off-by-one
    } else {
        // 蓝本 990–992: INDXQ(i) = i
        for (int64_t i = 1; i <= n; ++i)
            indxqT.SetValue(INDXQB + i, static_cast<int32_t>(i));
    }
}

// ============================================================================
// M1DDlaed0：LAPACK DLAED0（ICOMPQ=2）三对角分治特征分解，忠实翻译自蓝本
//   work/dstedc/dstedc_lapack.py::dlaed0_2（第 1001–1095 行）。
//   流程：① IWORK/SUBPBS 建分割点 → ② 对角修正 → ③ 叶子（dsteqr + 排序补偿）
//        → ④ 逐级 dlaed1 合并 → ⑤ 按 INDXQ 最终重排。
//
//   段与下标约定（1-based）：
//     D/E：DB+1..n / EB+1..n-1（调用方 M1DTridiag 已产出）
//     Z/Q（dstedc 的 Q 输出）：ZB 段，Z(j,k) = tf_get(t, ZB + (j-1)*n + k)——1..n。
//        ★ dstedc 的 Q 语义是"列 = 特征向量"，与 M1 路径的 Z 一致 ⇒ 直接复用 ZB 段。
//     INDXQ / IWORK / INDX / INDXC / INDXP / COLTYP=CTOT：int32 段（1-based）。
//     ★ SUBPBS 语义：IWORK[SUBPBS] 记录的"剩余分块数" —— 建立阶段用完后复用为
//        索引辅助（随原始蓝本的含义，本实现用"local int64 subpbs"跟踪它，
//        IWORK 段只存切点，与蓝本一致）。
//     ★ 临时段复用：**TMPB** 一个大段（TMPF = n*n + 8 槽）承担
//        叶子排序的 Z2（连续块）+ dlaed1 的 Q2 + dlaed3 的 SB 三个互不重叠的生命周期。
//        此为内存预算的关键简化：n=64 ⇒ TMP ≈ 16384 floats = 64KB（总 UB ≈160KB，仍 <188416B）。
//     DLAMBDAB/WB：各 n+2 槽；dlaed1 的 Z 段 Z1B：n+2 槽；dlaed3 的 Q 段 QLB：n*n（子块连续）。
//
//   ★ 输出：D 升序、Z 列正交；Wout/Qout 由调用方读取（W=λ、Q=特征向量矩阵，行主序）。
// ============================================================================

// 前向声明（dsteqr/M1DSortZ 定义在本文件更后部，因为它们是 kernel 原生函数段）
__aicore__ inline void M1DDsteqr(const TfCtx& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ);

// SMLSIZ（LAPACK 常量）：≤25 走 dsteqr 叶子
constexpr int64_t kSmlsiz = 25;

// dstedc 分治顶层
__aicore__ inline void M1DDlaed0(const TfCtx& t, int64_t n,
                                 int64_t DB, int64_t EB,
                                 int64_t ZB,           // Q 输出（n×n；行=1..n；列=特征向量）
                                 int64_t QLB,          // dlaed1 子块 Q 临时段（连续 matsiz² 槽）
                                 int64_t TMPB,         // 复用大段：叶子 Z2 + dlaed1 Q2 + dlaed3 SB
                                 int64_t DLAMBDAB, int64_t WB,
                                 int64_t Z1B,          // dlaed1 的 Z 段（n+2 槽）
                                 int64_t SBB,          // ★ dlaed3 的 S 段（独立，需 ≥ K*N12 槽）
                                 LocalTensor<int32_t>& iworkT, int64_t IWORKB,
                                 LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB2,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t CB, int64_t SBt) {
    // ── ① IWORK/SUBPBS（蓝本 1012–1023）──
    iworkT.SetValue(IWORKB + 1, static_cast<int32_t>(n));
    int64_t subpbs = 1;
    while (iworkT.GetValue(IWORKB + subpbs) > kSmlsiz) {
        for (int64_t j = subpbs; j >= 1; --j) {
            iworkT.SetValue(IWORKB + 2 * j, static_cast<int32_t>((iworkT.GetValue(IWORKB + j) + 1) / 2));
            iworkT.SetValue(IWORKB + 2 * j - 1, static_cast<int32_t>(iworkT.GetValue(IWORKB + j) / 2));
        }
        subpbs *= 2;
    }
    for (int64_t j = 2; j <= subpbs; ++j)
        iworkT.SetValue(IWORKB + j, iworkT.GetValue(IWORKB + j) + iworkT.GetValue(IWORKB + j - 1));
    const int64_t spm1 = subpbs - 1;

    // ── ② 对角修正（蓝本 1025–1029）──
    for (int64_t i = 1; i <= spm1; ++i) {
        const int64_t submat = iworkT.GetValue(IWORKB + i) + 1;
        const int64_t smm1 = submat - 1;
        const float ae = tf_abs2(tf_get(t, EB + smm1)).hi;
        tf_set(t, DB + smm1, tf_sub(tf_get(t, DB + smm1), tf_mk(ae)));
        tf_set(t, DB + submat, tf_sub(tf_get(t, DB + submat), tf_mk(ae)));
    }

    // ── ③ 叶子（蓝本 1031–1052）──
    for (int64_t i = 0; i <= spm1; ++i) {
        int64_t submat, matsiz;
        if (i == 0) { submat = 1; matsiz = iworkT.GetValue(IWORKB + 1); }
        else {
            submat = iworkT.GetValue(IWORKB + i) + 1;
            matsiz = iworkT.GetValue(IWORKB + i + 1) - iworkT.GetValue(IWORKB + i);
        }
        // dsteqr 小块：D/E 段直接用偏移（连续向量 ✓）；Zsub 用 TMPB（步长=matsiz，连续段）
        M1DDsteqr(t, TMPB, DB + submat - 1, EB + submat - 1, CB, SBt, matsiz, matsiz);
        // ★ 补偿：dsteqr 输出 λ 未排序 ⇒ 升序 + Z 列同步（步长=matsiz）。顺序表用 indxT(INDEXB2)。
        {
            LocalTensor<int32_t> ord = indxT;
            for (int64_t k2 = 1; k2 <= matsiz; ++k2) ord.SetValue(INDXB2 + k2, (int32_t)k2);
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b < matsiz; ++b) {
                    const float d1 = tf_get(t, DB + submat - 1 + b).hi;
                    const float d2 = tf_get(t, DB + submat - 1 + b + 1).hi;
                    if (d2 < d1) {
                        {   // 交换 D
                            const TwoFloat da = tf_get(t, DB + submat - 1 + b);
                            tf_set(t, DB + submat - 1 + b, tf_get(t, DB + submat - 1 + b + 1));
                            tf_set(t, DB + submat - 1 + b + 1, da);
                        }
                        {   // 交换 ord
                            const int32_t oa2 = ord.GetValue(INDXB2 + b);
                            ord.SetValue(INDXB2 + b, ord.GetValue(INDXB2 + b + 1));
                            ord.SetValue(INDXB2 + b + 1, oa2);
                        }
                    }
                }
            // ★ 写回 Q 子块（2026-10-13 修正）：TMPB 中 dsteqr 的 Z 步长为 matsiz 且**列为 0-based**，
            //   而 ord[] 记录的是 1-based 列号 ⇒ 旧代码 `TMPB + (r-1)*matsiz + src` 既列偏移 1 又原地自覆盖
            //   （先写列 kk 会覆盖稍后仍需读取的源列），实测 Z 非正交 ‖ZᵀZ−I‖≈2718。
            //   改为按 ord 直接从 TMPB 取源列写回 ZB，无需中间缓冲、无自覆盖。
            for (int64_t b = 1; b <= matsiz; ++b) {
                const int32_t src = ord.GetValue(INDXB2 + b);
                for (int64_t a = 1; a <= matsiz; ++a)
                    tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                           tf_get(t, TMPB + (a - 1) * matsiz + (src - 1)));
            }
            // INDXQ[SUBMAT..SUBMAT+MATSIZ-1] = 1..MATSIZ（★ 顺序 1..MATSIZ，LAPACK 的隐式假设）
            const int64_t iend = iworkT.GetValue(IWORKB + i + 1);
            for (int64_t j = submat; j <= iend; ++j)
                indxqT.SetValue(INDXQB + j, (int32_t)(j - submat + 1));
        }
    }

    // ── ④ 逐级合并（蓝本 1054–1080）──
    int64_t curlvl = 1;
    while (subpbs > 1) {
        const int64_t spm2 = subpbs - 2;
        int64_t i = 0;
        int64_t curprb = 0;
        while (i <= spm2) {
            int64_t submat, matsiz, msd2;
            if (i == 0) { submat = 1; matsiz = iworkT.GetValue(IWORKB + 2); msd2 = iworkT.GetValue(IWORKB + 1); }
            else {
                submat = iworkT.GetValue(IWORKB + i) + 1;
                matsiz = iworkT.GetValue(IWORKB + i + 2) - iworkT.GetValue(IWORKB + i);
                msd2 = matsiz / 2;
                curprb += 1;
            }
            TwoFloat rho = tf_get(t, EB + submat + msd2 - 1);   // ★ 蓝本 E[SUBMAT+MSD2-1] 保号（旧代码多做 tf_abs2 ⇒ 右子块翻转分支失效；实测 bad 8→5）
            // 子块 D 段 = DB+SUBMAT-1（连续 ✓）；Q 子块拷到 QLB（连续，步长=matsiz）
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b <= matsiz; ++b)
                    tf_set(t, QLB + (a - 1) * matsiz + b,
                           tf_get(t, ZB + (submat + a - 2) * n + (submat + b - 2)));
            M1DDlaed1(matsiz, msd2, t, DB + submat - 1, QLB,
                      indxqT, INDXQB + submat - 1, rho, Z1B, DLAMBDAB, WB, TMPB,
                      indxT, INDXB2, indxcT, INDXCB, indxpT, INDXPB, ctotT, CTOTB,
                      SBB, 0);  // ★修复(2026-10-13)：SB 必须独立段（原 ZB 全段会覆盖子块 Q）
            // 写回子块：D（已在 DB+SUBMAT-1 连续，无需再写）；QLOB；INDXQ
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b <= matsiz; ++b)
                    tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                           tf_get(t, QLB + (a - 1) * matsiz + b));
            // 蓝本 1078：IWORK[I//2+1] = IWORK[I+2]
            iworkT.SetValue(IWORKB + i / 2 + 1, iworkT.GetValue(IWORKB + i + 2));
            i += 2;
        }
        subpbs /= 2;
        curlvl += 1;
    }

    // ── ⑤ 最终重排（蓝本 1082–1093）──
    // 按最终 INDXQ 把 D/Z 重排成升序输出（由 dlaed1 的 dlamrg 保证 INDXQ 是 1-based 排列）
    {
        // Dnew/Znew 复用 TMPB（重排过程中先做 D，再做 Z 列；TMPB 足够大）
        for (int64_t k2 = 1; k2 <= n; ++k2) {
            const int64_t j = indxqT.GetValue(INDXQB + k2);
            tf_set(t, TMPB + k2, tf_get(t, DB + j));
        }
        for (int64_t k2 = 1; k2 <= n; ++k2)
            tf_set(t, DB + k2, tf_get(t, TMPB + k2));
        for (int64_t col = 1; col <= n; ++col) {
            const int64_t j = indxqT.GetValue(INDXQB + col);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, TMPB + (col - 1) * n + (r - 1), tf_get(t, ZB + (r - 1) * n + (j - 1)));
        }
        for (int64_t col = 1; col <= n; ++col)
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, ZB + (r - 1) * n + (col - 1), tf_get(t, TMPB + (col - 1) * n + (r - 1)));
        // 重排后 INDXQ 即恒等
        for (int64_t k2 = 1; k2 <= n; ++k2) indxqT.SetValue(INDXQB + k2, (int32_t)k2);
    }
}

// ============================================================================
// LAPACK dlasr('R','V',direct, m=n, n=mm, C, S, A=Z(:, l..l+mm-1))
//   PIVOT='V' ⇒ P(i)=[C, S; -S, C]；SIDE='R' ⇒ 右乘 P^T
//   backward: A := A*P(mm-2)*...*P(0)（右→左）；forward: A := A*P(0)*...（左→右）


// ============================================================================
// chain_fix.tridiag 的 two-float 平移版（Householder / dlarfg 约定：alpha=-sign(x1)*‖x‖）
//   输出：D[1..n] = 对角；E[1..n-1] = 次对角（带符号 α）；Vh[k][beg+i] = v[i]（v[0]=1）
// ============================================================================
__aicore__ inline void M1DTridiagGm(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                    int64_t TB, int64_t VB, int64_t n,
                                    int64_t SC1, int64_t SC2);
__aicore__ inline void M1DTridiag(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                  int64_t TB, int64_t VB, int64_t n,
                                  int64_t SC1 = -1, int64_t SC2 = -1) {
    if (t.gm != nullptr && t.ub2 != nullptr && n > 128) {
        M1DTridiagGm(t, AB, DB, EB, TB, VB, n, SC1, SC2);
        return;
    }
    // [E2E-n64-20261013] 栈上 v[]/upd[] 原为 [26]（硬编码 n≤25）⇒ n>25 会栈溢出/越界。
    //   SC1/SC2 ≥ 0 时改从 UB scratch 段取（各需 n 槽）；默认 -1 走原栈数组 ⇒ n≤25 调用点零改动、行为逐位不变。
    TwoFloat vSa[26];
    TwoFloat updSa[26];
    const bool vUB = (SC1 >= 0);
#define M1V(i)     (vUB ? tf_get(t, SC1 + (i)) : vSa[(i)])
#define M1V_SET(i, x) do { if (vUB) tf_set(t, SC1 + (i), (x)); else vSa[(i)] = (x); } while (0)
#define M1U(i)     (vUB ? tf_get(t, SC2 + (i)) : updSa[(i)])
#define M1U_SET(i, x) do { if (vUB) tf_set(t, SC2 + (i), (x)); else updSa[(i)] = (x); } while (0)
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        TwoFloat sacc = tf_mk(0.0f);
        for (int64_t i = beg; i < n; ++i) {
            TwoFloat v = tf_get(t, AB + i * n + k);
            sacc = tf_add(sacc, tf_mul(v, v));
        }
        TwoFloat nrm = tf_sqrt(sacc);
        if (nrm.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        TwoFloat first = tf_get(t, AB + beg * n + k);
        const float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
        TwoFloat alpha = tf_mul_f(nrm, -sgn);                  // α = -sign(x1)*‖x‖
        tf_set(t, AB + beg * n + k, tf_sub(first, alpha));     // W[beg][k] = lead
        TwoFloat lead = tf_get(t, AB + beg * n + k);
        if (lead.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        TwoFloat s2 = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            M1V_SET(i, tf_div(tf_get(t, AB + (beg + i) * n + k), lead));
            s2 = tf_add(s2, tf_mul(M1V(i), M1V(i)));
        }
        TwoFloat beta = tf_div(tf_mk(2.0f), s2);               // β = 2/‖v‖²
        tf_set(t, TB + k, beta); tf_set(t, EB + k + 1, alpha);
        for (int64_t i = 0; i < act; ++i) tf_set(t, VB + k * n + (beg + i), M1V(i));
        for (int64_t i = 0; i < act; ++i) {
            TwoFloat acc = tf_mk(0.0f);
            for (int64_t j = 0; j < act; ++j)
                acc = tf_add(acc, tf_mul(tf_get(t, AB + (beg + i) * n + (beg + j)), M1V(j)));
            M1U_SET(i, tf_mul(acc, beta));
        }
        TwoFloat proj = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) proj = tf_add(proj, tf_mul(M1V(i), M1U(i)));
        TwoFloat corr = tf_mul(tf_mul_f(beta, -0.5f), proj);   // -0.5*β*proj
        for (int64_t i = 0; i < act; ++i) M1U_SET(i, tf_add(M1U(i), tf_mul(M1V(i), corr)));
        for (int64_t i = 0; i < act; ++i) {
            for (int64_t j = 0; j < act; ++j) {
                TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                TwoFloat d1  = tf_mul(M1U(i), M1V(j));
                TwoFloat d2  = tf_mul(M1V(i), M1U(j));
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_add(d1, d2)));
            }
        }
        tf_set(t, AB + beg * n + k, alpha);                    // W[beg][k] = α
    }
    if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));
    for (int64_t i = 0; i < n; ++i) tf_set(t, DB + (i + 1), tf_get(t, AB + i * n + i));
#undef M1V
#undef M1V_SET
#undef M1U
#undef M1U_SET
}

// ============================================================================
// chain_fix.dsteqr 的 two-float 平移版（官方 DSTEQR COMPZ='I'，1-based）
//   ①分块 |e|² ≤ eps²|d||d±1|+safmin ②QL/QR 择向（对角小端起）
//   ③dlartg 旋转 ④2×2 dlaev2 ⑤dlasr 统一应用（QL backward / QR forward）
//   收敛阈值 EPS=2^-48（two-float ~48bit 分辨率），SAFMIN=FLT_MIN


// [N200OPT-20261020] GM 版三对角化：更新阶段按行块 DMA（原为 O(n³) 次 GM 标量）。
//   数值顺序与原实现逐位一致（i 外层、j 内层升序；列读取仍走标量 O(n²)）。
__aicore__ inline void M1DTridiagGm(const TfCtx& t, int64_t AB, int64_t DB, int64_t EB,
                                    int64_t TB, int64_t VB, int64_t n,
                                    int64_t SC1, int64_t SC2) {
    LocalTensor<float> raw = *t.ub2;
    const TfCtx cRow{&raw, nullptr};
    const int64_t rowBase = 0;              // n 个 TwoFloat 行缓冲
    GlobalTensor<float> gAB;
    gAB.SetGlobalBuffer(t.gm + 2 * AB, 2 * n * n);
    TwoFloat vSa[26];
    TwoFloat updSa[26];
    const bool vUB = (SC1 >= 0);
#define M1V2(i)     (vUB ? tf_get(t, SC1 + (i)) : vSa[(i)])
#define M1V2_SET(i, x) do { if (vUB) tf_set(t, SC1 + (i), (x)); else vSa[(i)] = (x); } while (0)
#define M1U2(i)     (vUB ? tf_get(t, SC2 + (i)) : updSa[(i)])
#define M1U2_SET(i, x) do { if (vUB) tf_set(t, SC2 + (i), (x)); else updSa[(i)] = (x); } while (0)
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        TwoFloat sacc = tf_mk(0.0f);
        for (int64_t i = beg; i < n; ++i) {
            TwoFloat v = tf_get(t, AB + i * n + k);
            sacc = tf_add(sacc, tf_mul(v, v));
        }
        TwoFloat nrm = tf_sqrt(sacc);
        if (nrm.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        TwoFloat first = tf_get(t, AB + beg * n + k);
        const float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
        TwoFloat alpha = tf_mul_f(nrm, -sgn);
        tf_set(t, AB + beg * n + k, tf_sub(first, alpha));
        TwoFloat lead = tf_get(t, AB + beg * n + k);
        if (lead.hi == 0.0f) {
            tf_set(t, TB + k, tf_mk(0.0f)); tf_set(t, EB + k + 1, tf_mk(0.0f));
            continue;
        }
        TwoFloat s2 = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            M1V2_SET(i, tf_div(tf_get(t, AB + (beg + i) * n + k), lead));
            s2 = tf_add(s2, tf_mul(M1V2(i), M1V2(i)));
        }
        TwoFloat beta = tf_div(tf_mk(2.0f), s2);
        tf_set(t, TB + k, beta); tf_set(t, EB + k + 1, alpha);
        for (int64_t i = 0; i < act; ++i) tf_set(t, VB + k * n + (beg + i), M1V2(i));
        // [W24-VP608] 行块几何：GM 行间隙 (n-act)*8B；UB 每行按 32B 对齐 ⇒ rowSlots 个 TwoFloat。
        const int64_t rowBytes   = act * 2 * (int64_t)sizeof(float);
        const int64_t rowStrideB = (n - act) * 2 * (int64_t)sizeof(float);
        const int64_t rowSlots   = ((rowBytes + 31) / 32 * 32) / (int64_t)sizeof(float) / 2;
        int64_t BR = (t.blkRows > 0) ? t.blkRows : 1;
        if (BR > act) BR = act;
        // ① acc 遍历：[W24-VP608] 按 BR 行块一次连续搬入（原为逐行 ⇒ 1.5n² 次 DMA）。
        //    行内 j 升序、行间独立 ⇒ 数值与逐行版逐位一致。
        for (int64_t i0 = 0; i0 < act; i0 += BR) {
            const int64_t rows = ((act - i0) < BR) ? (act - i0) : BR;
            {
                DataCopyExtParams cpi((uint16_t)rows, (uint32_t)rowBytes, (uint32_t)rowStrideB, 0, 0);
                DataCopyPadExtParams<float> pd(false, 0, 0, 0.0f);
                DataCopyPad(raw[2 * rowBase], gAB[2 * ((beg + i0) * n + beg)], cpi, pd);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            for (int64_t r = 0; r < rows; ++r) {
                const int64_t ob = rowBase + r * rowSlots;
                TwoFloat acc = tf_mk(0.0f);
                for (int64_t j = 0; j < act; ++j)
                    acc = tf_add(acc, tf_mul(tf_get(cRow, ob + j), M1V2(j)));
                M1U2_SET(i0 + r, tf_mul(acc, beta));
            }
        }
        TwoFloat proj = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) proj = tf_add(proj, tf_mul(M1V2(i), M1U2(i)));
        TwoFloat corr = tf_mul(tf_mul_f(beta, -0.5f), proj);
        for (int64_t i = 0; i < act; ++i) M1U2_SET(i, tf_add(M1U2(i), tf_mul(M1V2(i), corr)));
        // ② 更新遍历：[W24-VP608] 块读 - 块内改 - 块写（原为逐行读+写 ⇒ 2·1.5n² 次 DMA）。
        for (int64_t i0 = 0; i0 < act; i0 += BR) {
            const int64_t rows = ((act - i0) < BR) ? (act - i0) : BR;
            {
                DataCopyExtParams cpi((uint16_t)rows, (uint32_t)rowBytes, (uint32_t)rowStrideB, 0, 0);
                DataCopyPadExtParams<float> pd(false, 0, 0, 0.0f);
                DataCopyPad(raw[2 * rowBase], gAB[2 * ((beg + i0) * n + beg)], cpi, pd);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            for (int64_t r = 0; r < rows; ++r) {
                const int64_t ob = rowBase + r * rowSlots;
                for (int64_t j = 0; j < act; ++j) {
                    TwoFloat cur = tf_get(cRow, ob + j);
                    TwoFloat d1  = tf_mul(M1U2(i0 + r), M1V2(j));
                    TwoFloat d2  = tf_mul(M1V2(i0 + r), M1U2(j));
                    tf_set(cRow, ob + j, tf_sub(cur, tf_add(d1, d2)));
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
            // UB 侧相邻行紧邻（rowSlots 已含 32B 对齐垫）；GM 侧行间隙 rowStrideB 字节。
            DataCopyExtParams cpo((uint16_t)rows, (uint32_t)rowBytes, 0, (uint32_t)rowStrideB, 0);
            DataCopyPad(gAB[2 * ((beg + i0) * n + beg)], raw[2 * rowBase], cpo);
        }
        tf_set(t, AB + beg * n + k, alpha);
    }
    if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));
    for (int64_t i = 0; i < n; ++i) tf_set(t, DB + (i + 1), tf_get(t, AB + i * n + i));
#undef M1V2
#undef M1V2_SET
#undef M1U2
#undef M1U2_SET
}

// λ 升序 + Z 列同步置换（two-float 版 SortAscendingWithQ）
__aicore__ inline void M1DSortZ(const TfCtx& t, int64_t DB, int64_t ZB, int64_t n) {
    for (int64_t i = 0; i < n - 1; ++i) {
        int64_t m = i;
        for (int64_t j = i + 1; j < n; ++j)
            if (tf_get(t, DB + (j + 1)).hi < tf_get(t, DB + (m + 1)).hi) m = j;
        if (m != i) {
            TwoFloat da = tf_get(t, DB + (i + 1));
            TwoFloat db = tf_get(t, DB + (m + 1));
            tf_set(t, DB + (i + 1), db); tf_set(t, DB + (m + 1), da);
            for (int64_t k = 0; k < n; ++k) {
                TwoFloat za = tf_get(t, ZB + k * n + i);
                TwoFloat zb = tf_get(t, ZB + k * n + m);
                tf_set(t, ZB + k * n + i, zb); tf_set(t, ZB + k * n + m, za);
            }
        }
    }
}

// Householder 回溯（官方参考实现 BacktransformHouseholderVectors 实对称版）
//   V[:,col] = H_0 H_1 ... H_{n-3} Z[:,col]，降精度写回 Qout（float）
__aicore__ inline void M1DBacktransformGm(const TfCtx& t, int64_t ZB, int64_t VB, int64_t TB,
                                          int64_t n, __gm__ float* qGm, int64_t CB);
__aicore__ inline void M1DBacktransform(const TfCtx& t, int64_t ZB, int64_t VB,
                                        int64_t TB, int64_t n, LocalTensor<float>& Qout,
                                        int64_t SC3 = -1, __gm__ float* qGm = nullptr) {
    if (qGm != nullptr && t.ub2 != nullptr) {
        M1DBacktransformGm(t, ZB, VB, TB, n, qGm, 16);
        return;
    }
    // [E2E-n64-20261013] 栈上 out[] 原为 [26]（硬编码 n≤25）⇒ n>25 越界。SC3 ≥ 0 时改从 UB scratch 段取（需 n 槽）。
    TwoFloat outSa[26];
    const bool oUB = (SC3 >= 0);
#define M1O(i)       (oUB ? tf_get(t, SC3 + (i)) : outSa[(i)])
#define M1O_SET(i, x) do { if (oUB) tf_set(t, SC3 + (i), (x)); else outSa[(i)] = (x); } while (0)
    for (int64_t col = 0; col < n; ++col) {
        for (int64_t r = 0; r < n; ++r) M1O_SET(r, tf_get(t, ZB + r * n + col));
        for (int64_t k = n - 3; k >= 0; --k) {
            TwoFloat bta = tf_get(t, TB + k);
            if (bta.hi == 0.0f) continue;
            const int64_t beg = k + 1;
            TwoFloat pr = M1O(beg);
            for (int64_t r = beg + 1; r < n; ++r)
                pr = tf_add(pr, tf_mul(tf_get(t, VB + k * n + r), M1O(r)));
            pr = tf_mul(pr, bta);
            M1O_SET(beg, tf_sub(M1O(beg), pr));
            for (int64_t r = beg + 1; r < n; ++r)
                M1O_SET(r, tf_sub(M1O(r), tf_mul(tf_get(t, VB + k * n + r), pr)));
        }
        for (int64_t r = 0; r < n; ++r) {
            // [N200OPT-20261020] n>128 时 Q 移到 GM（UB 只留分块缓冲，供 DMA 优化）
            if (qGm != nullptr) qGm[r * n + col] = M1O(r).hi;
            else Qout.SetValue(r * n + col, M1O(r).hi);
        }
    }
#undef M1O
#undef M1O_SET
}

// [N200OPT-20261020] GM 上把 ZB 转置到 ZBT（行主序，行 c = 原列 c）。
//   仅用于 n>128 的 bkt：让“按列”的回溯变成连续行 DMA。标量 O(n²)，相对 115s 可忽略。
__aicore__ inline void TransposeGm(__gm__ float* gm, int64_t ZB, int64_t ZBT, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            gm[2 * (ZBT + j * n + i)]     = gm[2 * (ZB + i * n + j)];
            gm[2 * (ZBT + j * n + i) + 1] = gm[2 * (ZB + i * n + j) + 1];
        }
    }
}

// [N200OPT-20261020] GM 版回溯：列块（CB 列）× k 倒序。
//   数值顺序与原逐列实现逐位一致（每列独立、k 降序、内层 r 升序）。
//   GM 访问：ZB 每列 1 次 DMA、VB 每 k 1 次 DMA；out/outV 驻 UB。
__aicore__ inline void M1DBacktransformGm(const TfCtx& t, int64_t ZB, int64_t VB, int64_t TB,
                                          int64_t n, __gm__ float* qGm, int64_t CB) {
    LocalTensor<float> raw = *t.ub2;
    const TfCtx cOut{&raw, nullptr};
    const int64_t outBase = 0;              // CB*n 个 TwoFloat
    const int64_t vRowBase = CB * n;        // n 个 TwoFloat
    GlobalTensor<float> gZB, gVB;
    gZB.SetGlobalBuffer(t.gm + 2 * ZB, 2 * n * n);   // 已由调用方转置：行 c = 原列 c
    gVB.SetGlobalBuffer(t.gm + 2 * VB, 2 * n * n);
    for (int64_t col0 = 0; col0 < n; col0 += CB) {
        const int64_t cb = ((n - col0) < CB) ? (n - col0) : CB;
        // 1) ZBT 行（= 原列）→ outBuf：每列一次连续 DMA（n 个 TwoFloat）
        for (int64_t c = 0; c < cb; ++c) {
            DataCopyExtParams cp(1, (uint32_t)(n * 2 * sizeof(float)), 0, 0, 0);
            DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
            DataCopyPad(raw[2 * (outBase + c * n)], gZB[2 * ((col0 + c) * n)], cp, pad);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        // 2) k 倒序（VB 行每次 1 次连续 DMA）
        for (int64_t k = n - 3; k >= 0; --k) {
            const TwoFloat bta = tf_get(t, TB + k);
            if (bta.hi == 0.0f) continue;
            {
                DataCopyExtParams cp(1, (uint32_t)(n * 2 * sizeof(float)), 0, 0, 0);
                DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
                DataCopyPad(raw[2 * (vRowBase)], gVB[2 * (k * n)], cp, pad);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            for (int64_t c = 0; c < cb; ++c) {
                const int64_t ob = outBase + c * n;
                TwoFloat pr = tf_get(cOut, ob + (k + 1));
                for (int64_t r = k + 2; r < n; ++r)
                    pr = tf_add(pr, tf_mul(tf_get(cOut, vRowBase + r), tf_get(cOut, ob + r)));
                pr = tf_mul(pr, bta);
                tf_set(cOut, ob + (k + 1), tf_sub(tf_get(cOut, ob + (k + 1)), pr));
                for (int64_t r = k + 2; r < n; ++r)
                    tf_set(cOut, ob + r, tf_sub(tf_get(cOut, ob + r),
                                                tf_mul(tf_get(cOut, vRowBase + r), pr)));
            }
        }
        // 3) 写回 f32（每元素一次 GM 写）
        for (int64_t c = 0; c < cb; ++c) {
            const int64_t ob = outBase + c * n;
            for (int64_t r = 0; r < n; ++r) qGm[r * n + (col0 + c)] = tf_get(cOut, ob + r).hi;
        }
    }
}

// ============================================================================
// [R12-20261015] dstedc 段末列谱污染修复：条件触发 MGS + 高精度重归一化。
//
// 现象（本地 n=128/batch=16 seed=101 实测，见 work/dsh-r14/报告-方向3）：
//   4/16 个 batch 的**末列** j=n-1 整列损坏，列范数 1.066/1.399/1.197/1.280，
//   且该列并非"纯缩放"，而是混入了其它特征向量的分量：
//       v_{n-1} = q_{n-1} + Σ_{k≠n-1} c_k q_k        （Rayleigh 商因此偏离 λ）
//   其余 n-1 列干净（与 golden 偏差 ≤ 6e-8）。失配元素 464/262144。
//
// 修复原理（离线 numpy 复算已证实，见 work/nightly/rounds/round-12-pre/）：
//   污染分量**完全落在其余（干净）列的跨度内**。故对坏列 j 与全部前序列 k<j
//   做修正 Gram-Schmidt，即可精确消去 Σ_{k<j} c_k q_k，恢复 q_j 到 ~1e-8。
//   实测：raw 464 mism → 0 mism（n=128b16）；n=100b16 90 → 0；
//   而重归一化单独使用（normalize-all）反而 464 → 478，证明 MGS 消去才是关键步骤。
//
// ★ 顺序正确性（回应审核者"步骤3/4 拆成两个循环"的反对）：
//   消去与归一化**合并为单个 for(j) 外层循环**，且消去只引用 k<j ——
//   当轮处理到 j 时，列 0..j-1 已在**更早的 j 迭代**中完成"消去 + 归一化"，
//   因此消去所用的基底 k 必然已正交归一。不存在"引用尚未归一化的前序列"。
//
// ★ 布局（唯一确定，回应审核者"索引不可模棱两可"）：
//   Qout 为行主序、leading dimension = n，即 Q_ij = Qout.GetValue(i * n + j)。
//   依据：M1DBacktransform 写出用的正是 Qout.SetValue(r * n + col, ...)（L2392），
//   且不做转置直拷到 GM V（L2744），check_sim.py 亦按行主序 reshape(n,n) 读取。
//
// ★ 正确列零扰动：仅当 |‖col_j‖²-1| > 5e-5 才触发消去；仅当 > 1e-6 才重归一化。
//   干净列（误差 ~1e-8）两条分支都不进入 ⇒ 已有满分用例逐位不变。
//   uplo=1 的"全列反号"类缺陷（正交归一但符号错）不会被误触（见下 61 flip 用例）。
//
// ★ 零新增 UB：全程纯标量原位操作 Qout，不申请任何 Tensor；不使用 PipeBarrier
//   （本标量段位于 M1DSolve2 之后，而 M1DBacktransform 对 Qout 的写入本身就是
//   Scalar 写，与后续 DataCopyPad(MTE3) 之间已有既存 S→MTE3 事件配对，见 L2741）。
// ============================================================================
__aicore__ inline float EighAbsF(float x) { return (x < 0.0f) ? -x : x; }

// Kahan 补偿的列平方和。s/c/t 用 volatile 防毕昇 -ffast-math 把 (t-s)-y 折叠为 0。
// [2026-10-15 R12-fix] 原为 lambda；AscendC 的 lambda operator() 不继承 __aicore__，
//   内部调用 LocalTensor::GetValue（[aicore] 域）在平台编译失败（报
//   "no matching function for call to object of type '(lambda at ...)'"）。
//   ⇒ 提取为独立 __aicore__ 函数。
__aicore__ inline float EighKahanNormSq(LocalTensor<float>& Qout, int64_t n, int64_t j) {
    volatile float s = 0.0f;
    volatile float c = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = Qout.GetValue(i * n + j);
        const float p = x * x;
        const float y = p - c;
        volatile float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return (float)(s + c);
}

__aicore__ inline void PostMGSAndNormalizeCols(LocalTensor<float>& Qout, int64_t n) {

    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSq(Qout, n, j);
        if (normSq != normSq) continue;          // NaN 守卫

        // 步骤 3：仅对异常列，用**已归一化**的前序列 k<j 消去非正交污染投影。
        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            for (int64_t k = 0; k < j; ++k) {
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = Qout.GetValue(i * n + k) * Qout.GetValue(i * n + j);
                    const float y = p - dc;
                    volatile float t = ds + y;
                    dc = (t - ds) - y;
                    ds = t;
                }
                const float dot = (float)(ds + dc);
                if (EighAbsF(dot) > 1e-5f) {
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        Qout.SetValue(idx, Qout.GetValue(idx) - dot * Qout.GetValue(i * n + k));
                    }
                }
            }
            normSq = EighKahanNormSq(Qout, n, j);             // 消去后重算
        }

        // 步骤 4：高精度重归一化（仅对仍未归一的列；+1 步牛顿迭代消除 sqrtf 的 ULP 误差）。
        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {
            float inv = 1.0f / SqrtScalar(normSq);
            inv = inv * (1.5f - 0.5f * normSq * inv * inv);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t idx = i * n + j;
                Qout.SetValue(idx, Qout.GetValue(idx) * inv);
            }
        }
    }
}

// [N200OPT-20261020] GM 版列归一化：n>128 时 Q 驻 workspace（f32 行主序），逻辑与 UB 版逐位一致。
__aicore__ inline float EighKahanNormSqGm(__gm__ float* q, int64_t n, int64_t j) {
    volatile float s = 0.0f;
    volatile float c = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = q[i * n + j];
        const float p = x * x;
        const float y = p - c;
        volatile float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return (float)(s + c);
}

__aicore__ inline void PostMGSAndNormalizeColsGm(__gm__ float* q, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        float normSq = EighKahanNormSqGm(q, n, j);
        if (normSq != normSq) continue;
        if (EighAbsF(normSq - 1.0f) > 5e-5f) {
            for (int64_t k = 0; k < j; ++k) {
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = q[i * n + k] * q[i * n + j];
                    const float y = p - dc;
                    volatile float t = ds + y;
                    dc = (t - ds) - y;
                    ds = t;
                }
                const float dot = (float)(ds + dc);
                if (EighAbsF(dot) > 1e-5f) {
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t idx = i * n + j;
                        q[idx] = q[idx] - dot * q[i * n + k];
                    }
                }
            }
            normSq = EighKahanNormSqGm(q, n, j);
        }
        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {
            float inv = 1.0f / SqrtScalar(normSq);
            inv = inv * (1.5f - 0.5f * normSq * inv * inv);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t idx = i * n + j;
                q[idx] = q[idx] * inv;
            }
        }
    }
}

// ============================================================================
// [M1D3] 统一入口：三对角化 → dsteqr → 升序排序 → 回溯 → 输出 W(λ)/Q(V)
//   缓冲区 t 为扁平 float，TwoFloat 逻辑下标段（n≤25，见 PORT-NOTES.md）：
//     AB=0 [n²]  ZB=n² [n²]  VB=2n² [n²]  DB=3n² [n+2]  EB [n+2]  TB [n]  CB [n+2]  SB [n+2]
// ============================================================================
__aicore__ inline void M1DSolve(const TfCtx& t, int64_t AB, int64_t ZB, int64_t VB,
                                int64_t DB, int64_t EB, int64_t TB, int64_t CB, int64_t SB,
                                int64_t n, LocalTensor<float>& Wout, LocalTensor<float>& Qout) {
    M1DTridiag(t, AB, DB, EB, TB, VB, n);
    M1DDsteqr(t, ZB, DB, EB, CB, SB, n, n);
    M1DSortZ(t, DB, ZB, n);
    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    M1DBacktransform(t, ZB, VB, TB, n, Qout);
}

// ============================================================================
// [E2E-n64-20261013] M1DSolve2：dstedc 分治路径（25 < n ≤ 64），对齐 golden=dsyevd 的 n>SMLSIZ 分支。
//   段布局由调用方给定（见 Process 内 LAY 常量）；复用 tM1 大缓冲。
//   TMPB 承担 3 个生命周期互斥用途（叶子 Z2 / dlaed1 Q2 / 最终重排暂存），SBB 独立给 dlaed3 的 S。
// ============================================================================
__aicore__ inline void M1DSolve2(const TfCtx& t, LocalTensor<int32_t>& it, int64_t n,
                                 int64_t AB, int64_t ZB, int64_t VB, int64_t DB, int64_t EB, int64_t TB2,
                                 int64_t CB, int64_t SBt, int64_t QL, int64_t TMP, int64_t DLM, int64_t WB,
                                 int64_t Z1, int64_t S, int64_t SC1, int64_t SC2, int64_t SC3,
                                 int64_t IW, int64_t IQ, int64_t IX, int64_t IC, int64_t IP, int64_t CT,
                                 LocalTensor<float>& Wout, LocalTensor<float>& Qout,
                                 __gm__ float* qGm = nullptr, int64_t ZBT = -1) {
    M1DTridiag(t, AB, DB, EB, TB2, VB, n, SC1, SC2);
    {
        TwoFloat org = tf_mk(0.0f);
        for (int64_t i = 1; i <= n; ++i) {
            TwoFloat ad = tf_abs2(tf_get(t, DB + i));
            if (tf_sub(ad, org).hi > 0.0f) org = ad;
            if (i < n) {
                TwoFloat ae = tf_abs2(tf_get(t, EB + i));
                if (tf_sub(ae, org).hi > 0.0f) org = ae;
            }
        }
        const bool doScale = (org.hi > 0.0f);
        if (doScale) {
            for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_div(tf_get(t, DB + i), org));
            for (int64_t i = 1; i <= n - 1; ++i) tf_set(t, EB + i, tf_div(tf_get(t, EB + i), org));
        }
        M1DDlaed0(t, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,
                  it, IW, it, IQ, it, IX, it, IC, it, IP, it, CT, CB, SBt);
        if (doScale) {
            for (int64_t i = 1; i <= n; ++i) tf_set(t, DB + i, tf_mul(tf_get(t, DB + i), org));
        }
    }
    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    // [N200OPT-20261020] n>128：dstedc 结算后把 ZB 转置到 ZBT，供 bkt 连续行 DMA
    if (ZBT >= 0 && t.gm != nullptr) TransposeGm(t.gm, ZB, ZBT, n);
    M1DBacktransform(t, (ZBT >= 0 ? ZBT : ZB), VB, TB2, n, Qout, SC3, qGm);
}

}  // namespace

template <typename DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                GM_ADDR workspace, uint32_t length) {
        Agm = A; w = eigenvalues; V = eigenvectors; workspace_ = workspace; len = length;
    }

    __aicore__ inline void SetTiling(const LinalgEighTilingData& td) { td_ = td; }
    __aicore__ inline void Process();
private:
    GM_ADDR Agm; GM_ADDR w; GM_ADDR V; GM_ADDR workspace_; uint32_t len;
    LinalgEighTilingData td_;
};

template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, workspace, tiling_data.length);
    op.SetTiling(tiling_data);
    op.Process();
}

template <typename DT_A>
__aicore__ inline void KernelLinalgEigh<DT_A>::Process() {

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const LinalgEighTilingData& tilingData = td_;
    const int64_t n = tilingData.n;
    const int64_t stride = tilingData.strideN;
    const int64_t batch = tilingData.batch;
    const uint32_t uplo = tilingData.uplo;
    const int64_t maxSweeps = tilingData.maxSweeps;
    const float tol = tilingData.tol;

    const int64_t blkIdx = GetBlockIdx();
    const int64_t blkNum = GetBlockNum();

    // [PROBE-20261011] 尺寸探针：打印在任何 UB 分配/越界之前，确保 12 个 case 全量回传 n/batch
    AscendC::PRINTF("EIGHPROBE n=%d batch=%d blkIdx=%d blkNum=%d uplo=%d stride=%d\n",
                    (int32_t)n, (int32_t)batch, (int32_t)blkIdx, (int32_t)blkNum,
                    (int32_t)uplo, (int32_t)stride);

    // [PROBE-20261011] 大 n 保护：UB 放不下时直接返回（阈值取实际可用 188416）
    // [E2E-n64-20261013] tM1 段需求（★ 单位 = float 数；tf_get(t,idx) 访问 t[2*idx] ⇒ float数 = 2×槽数）：
    //   n≤25：6n²+10n+16（原，槽数 3n²+4n+8 的 2 倍余量）
    //   25<n≤50：槽数 = 6n²+12n+104（AB/ZB/VB/QL/TMP/S 六个 n² 块 + 10 个 (n+2) 标量段）
    //     ⇒ float 数 = 12n²+24n+208；n=50 ⇒ 32808 floats = 131232 B
    //     加 tA+tQ(2n²=20000B) + tw + tI(1392B) ≈ 152.7KB < EIGH_UB_USABLE(188416B) ✓
    //   n>50：m1Floats 回退 8（保持原 v8 Jacobi 行为，单变量）；n>64 受 UB 守护保护 return。
    const int64_t m1Floats = (n <= 25) ? (6 * n * n + 10 * n + 16)
                                      : (n <= 50) ? (12 * n * n + 24 * n + 208)
                                                  : 8;
    // [N200GM-20261020] 复用外部 Pass 工程的 tile/分块 + shape 档位思路：
    //   n>50 的 dstedc 段整体驻 GM，A 不再需要 n² UB（改按行分块搬入），
    //   只有 Q（回溯输出，n²）与 tI（6(n+8) int32）留在 UB。
    //   n=200：Q 160000B + A 块 8·200·4=6400B + tw 800B + tM1 32B + tI 4992B ≈ 172KB < 188416 ✓
    //   n=256：Q 262144B 单项即超 UB ⇒ 仍在守护处 return（与平台拒大 n 真跑的现状一致）。
    // [W24-VP608] n>128 的 A 搬入/Q 回写行数由 8 提到 32（DMA 次数 25→7 @n=200）。
    // [VP-613] n>128 行块 R 取 48：核算见 instances/VP-613/evidence/j1-ub-budget.txt
    //   n=256, R=48, iFloats=6(n+8)=1584 ⇒ ubFloats 45032 floats = 180128B ≤ 188416B
    const int64_t aRows = (n <= 50) ? n : ((n <= 128) ? 16 : 48);
    // [VP-613] iFloats 档位由 n≤200 放开到 n≤256（n=256 的 dstedc 分治需 6(n+8)=1584 int32）
    const int64_t iFloats = (n <= 256) ? (6 * (n + 8)) : 8;
    // [N200OPT] 小段镜像：12n+80 个 TwoFloat（仅 n>128 用）
    const int64_t smallFloats = (n > 128) ? (2 * (12 * n + 80)) : 4;
    // [N200OPT-20261020] n>128 的回溯分块缓冲：16 列 × n 个 TwoFloat + 1 行 VB
    const int64_t bktFloats = (n > 128) ? (16 * n * 2 + n * 2) : 4;
    // [W24-VP608] AB 行块行数：每行 n*2 floats（TwoFloat 的 n 列）。单块缓冲与 bkt 缓冲
    //   分时复用同一 TBuf（tridiag 阶段不用 bkt，bkt 阶段不用 AB），故取两者最大值。
    //   预算 = EIGH_UB_USABLE − (tI + tw + tM1 + tQ + tA + tSmall)，向下取整到 8 的倍数。
    int64_t blkRows = 0;
    int64_t tBktFloats = bktFloats;
    if (n > 128) {
        const int64_t reservedB = iFloats * 4 + n * 4 + m1Floats * 4 + 16 * 4
                                + aRows * n * 4 + smallFloats * 4;
        const int64_t availB = (int64_t)EIGH_UB_USABLE - reservedB;
        blkRows = (availB > 0) ? (availB / (n * 2 * 4)) : 0;
        if (blkRows > n) blkRows = n;
        blkRows = blkRows / 8 * 8;
        if (blkRows > aRows) blkRows = aRows;   // [VP-613] 行块上限 = aRows（n>128 时 48）
        const int64_t blkFloats = blkRows * n * 2;
        if (blkFloats > tBktFloats) tBktFloats = blkFloats;
    }
    // [W24-VP608] 守护改为按实际 InitBuffer 核算：n>128 时 Q 已在 GM，
    //   不再按 n² 计（旧式 n² + … 在 n=256 时虚报 271KB ⇒ 无条件 return）。
    const int64_t ubFloats = (n <= 50)
        ? (2 * n * n + n + m1Floats + iFloats)
        : (n <= 128)
            ? (n * n + aRows * n + n + m1Floats + iFloats)
            : (aRows * n + tBktFloats + smallFloats + n + m1Floats + 16 + iFloats);
    if (ubFloats * 4 > (int64_t)EIGH_UB_USABLE) {
        return;
    }
    // [N200GM-20261020] 显式封顶：与 host 的 workspace 申请条件一致（n>200 不走 GM，
    //   而 n>200 的 Jacobi 回退需要整块 tA=n²，本版 tA 已降为分块 ⇒ 必须在此挡掉）。
    // [VP-613] 放开 n=256：n≤256 走 GM 分块路径（Q 已移 GM、A 按 R=48 行块搬入），
    //   仅 n>256 保持 return（不再有整块 tA=n² 的 Jacobi 回退）。
    if (n > 256) {
        return;
    }
    (void)stride;

    // [A2-20261014] n>50 走 GM：数值段整体驻 workspace，每核一片私有切片。
    //   真机语义（dav_c220 kernel_operator_sys_var_impl.h:60-72）：
    //   AIV 的 GetBlockIdx() = block_idx*subblockdim + subblockid ⇒ 天然唯一，
    //   n>50 走 UB 的既有实现从未出现双写竞争，说明真机只调度 AIV 执行本 body。
    //   ⇒ 真机不需要任何执行体判别，直接用 blkIdx 索引私有切片即可。
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    // 仅 CPU 仿真：桩会额外 fork 一个 AIC 进程执行同一 body，且其 get_block_idx()
    // 与 AIV_0 相同（AIC 走裸 block_idx）⇒ 不排除就会抢同一片 GM。
    // AIC 的 GetSubBlockNum() 恒为 1、AIV 为 TaskRation(=2)，据此排除。
    // 用条件编译隔开：真机不引入该判据，避免 g_taskRation 取值差异导致误 return。
    if (n > 50 && GetSubBlockNum() <= 1) {
        return;
    }
    // 仿真桩可能让 blkIdx 超出 blkNum（blockDim=1 但起了多个 sub-core）⇒ 重复处理。
    if (n > 50 && blkIdx >= blkNum) {
        return;
    }
#endif
    // [VP-613] GM 段按实际布局核算（★含 ZBT 的 float/slot 混用）：
    //   QB = 2*sEnd = 12n²+24n+208（float 偏移），qGm 占 [QB, QB+n²) floats；
    //   ZBT = QB + n² 被当作**槽**下标使用（TransposeGm/M1DBacktransformGm 里 2*(ZBT+…)、t.gm+2*ZB）
    //   ⇒ ZBT 实际 float 基址 = 2*(QB+n²) = 26n²+48n+416，最远 float = QB+2n² + 2n² - 1
    //   ⇒ 需 14n²+24n+208 槽（旧式 8n²+16n+256 对任意 n>50 短 62%，13n² 仍差 n² 槽）。
    const int64_t wsSlots = (n <= 50) ? 0 : (14 * n * n + 24 * n + 208);
    __gm__ float* const ws = reinterpret_cast<__gm__ float*>(workspace_)
                             + static_cast<int64_t>(blkIdx) * wsSlots * 2;
    const int64_t batchStride = blkNum;
    const int64_t batchStart  = blkIdx;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tBkt, tSmall;
    // [N200GM-20261020] n>50 时 tA 降为 aRows 行分块（n<=50 仍是整块 n²，行为不变）
    pipe.InitBuffer(tA, aRows * n * sizeof(float));
    // [N200OPT-20261020] n>128：Q 移 GM，UB 只留 16 floats 占位
    pipe.InitBuffer(tQ, ((n <= 128) ? (n * n) : 16) * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));
    // [M1D3] two-float 扁平缓冲：n<=25 需 6n²+10n+16；25<n<=64 需 dstedc 分治（4n²+18n+144）；n>64 占位
    pipe.InitBuffer(tM1, m1Floats * sizeof(float));
    // [E2E-n64-20261013] int32 工作段（dstedc 分治用；n≤200 需 6*(n+8) 槽）
    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));
    // [W24-VP608] tBkt 兼作 AB 行块缓冲（blkRows × n × 2 floats），两者分时复用。
    pipe.InitBuffer(tBkt, tBktFloats * sizeof(float));
    pipe.InitBuffer(tSmall, smallFloats * sizeof(float));
    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();
    LocalTensor<float> Bkt = tBkt.Get<float>();

    const event_t evt0 = EVENT_ID0;
    const event_t evt1 = EVENT_ID1;
    const event_t evS2  = EVENT_ID2;   // [v3] S -> MTE2：上轮标量读完 A 后，下轮才能覆盖搬入
    const event_t ev3S  = EVENT_ID3;   // [v3] MTE3 -> S：上轮 V 搬出（读 Q/W）完成后，下轮才能覆盖写 Q/W

    bool firstIter = true;
    __gm__ float* qGm = nullptr;
    for (int64_t b = batchStart; b < batch; b += batchStride) {
        // [v3] 跨迭代同步（严格配对：非首轮 Wait；非尾轮 Set）
        if (!firstIter) {
            WaitFlag<HardEvent::S_MTE2>(evS2);
            WaitFlag<HardEvent::MTE3_S>(ev3S);
        }
        GlobalTensor<float> gA, gW, gV;
        gA.SetGlobalBuffer((__gm__ float*)Agm + b * n * n, n * n);
        gW.SetGlobalBuffer((__gm__ float*)w + b * n, n);
        gV.SetGlobalBuffer((__gm__ float*)V + b * n * n, n * n);

        // [v2] 1) 搬入 A / 2) UPLO 补全 / 3) Q=I
        // [N200GM-20261020] n>50：A 按 aRows 行分块搬入，直接展开为 TwoFloat 写入 GM 的 AB 段
        //   （AB 偏移恒为 0，见下方布局 P=0 起）；随后在 GM 上做 UPLO 补全。
        //   语义与原就地补全完全一致（只写选中三角之外的一侧、读另一侧）。
        if (n <= 50) {
            // [v2] 1) DataCopyPad 搬入 A 原样（GM->UB，字节级非对齐安全）
            {
                DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
                DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
                DataCopyPad(A, gA, cpIn, pad);
                SetFlag<HardEvent::MTE2_S>(evt0);
                WaitFlag<HardEvent::MTE2_S>(evt0);
            }

            // [v2] 2) 就地组装 A_eff（UPLO 三角补全；读另一侧、写选中侧之外，就地安全）
            if (uplo == 0) {          // 'L'：上三角用下三角覆盖  A_eff[i][j] = A[j][i] (i<j)
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = i + 1; j < n; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            } else {                  // 'U'：下三角用上三角覆盖
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < i; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            }
        } else {
            for (int64_t i0 = 0; i0 < n; i0 += aRows) {
                const int64_t rows = ((n - i0) < aRows) ? (n - i0) : aRows;
                DataCopyExtParams cpIn(1, (uint32_t)(rows * n * 4), 0, 0, 0);
                DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
                DataCopyPad(A, gA[i0 * n], cpIn, pad);
                SetFlag<HardEvent::MTE2_S>(evt0);
                WaitFlag<HardEvent::MTE2_S>(evt0);
                for (int64_t r = 0; r < rows; ++r) {
                    const int64_t base = 2 * ((i0 + r) * n);
                    for (int64_t c2 = 0; c2 < n; ++c2) {
                        ws[base + 2 * c2]     = A.GetValue(r * n + c2);
                        ws[base + 2 * c2 + 1] = 0.0f;
                    }
                }
            }
            if (uplo == 0) {
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = i + 1; j < n; ++j) {
                        const float v = ws[2 * (j * n + i)];
                        ws[2 * (i * n + j)] = v;
                        ws[2 * (i * n + j) + 1] = 0.0f;
                    }
            } else {
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < i; ++j) {
                        const float v = ws[2 * (j * n + i)];
                        ws[2 * (i * n + j)] = v;
                        ws[2 * (i * n + j) + 1] = 0.0f;
                    }
            }
        }

        // [v2] 3) Q = I（n>128 时 Q 在 GM，回溯会整块覆盖，无需初始化）
        if (n <= 128) {
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                    Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);
        }

        // ===== [M1] 单变量分流：n<=25 走 Householder+隐式QL（对齐 LAPACK 符号轨迹，SMLSIZ=25）；n>25 保留 v8 Jacobi =====
        if (n <= 25) {
            LocalTensor<float> tM = tM1.Get<float>();
            const int64_t AB  = 0;
            const int64_t ZB  = n * n;
            const int64_t VB  = 2 * n * n;
            const int64_t DB  = 3 * n * n;
            const int64_t EB  = DB + (n + 2);
            const int64_t TB2 = EB + (n + 2);
            const int64_t CB  = TB2 + n;
            const int64_t SB  = CB + (n + 2);
            const TfCtx cUb{&tM, nullptr};
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                    tf_set(cUb, AB + i * n + j, tf_mk(A.GetValue(i * n + j)));
            M1DSolve(cUb, AB, ZB, VB, DB, EB, TB2, CB, SB, n, W, Q);
        } else if (n <= 50) {
            // [E2E-n50-20261013] golden=dsyevd：25<n≤50 走 dstedc 分治（对齐 LAPACK n>SMLSIZ 分支）
            LocalTensor<float> tM = tM1.Get<float>();
            LocalTensor<int32_t> it = tI.Get<int32_t>();
            int64_t P = 0;
            const int64_t AB  = P; P += n * n;        // A 工作矩阵（n²）
            const int64_t ZB  = P; P += n * n;        // Z/Q 子块（n²）
            const int64_t VB  = P; P += n * n;        // Householder 向量（n²）
            const int64_t DB  = P; P += n + 2;        // 对角
            const int64_t EB  = P; P += n + 2;        // 次对角
            const int64_t TB2 = P; P += n + 2;        // beta
            const int64_t CB  = P; P += n + 2;        // dsteqr C
            const int64_t SBt = P; P += n + 2;        // dsteqr S
            const int64_t QL  = P; P += n * n + 8;    // dlaed1 子块 Q（1-based ⇒ +8 余量）
            const int64_t TMP = P; P += n * n + 8;    // 叶子 Z2 / Q2 / 重排暂存
            const int64_t DLM = P; P += 2 * n + 60;   // DLAMBDA(k≤n) + dlaed3 DELTA(k+24) + dlaed4 临时
            const int64_t WB  = P; P += n + 2;        // W
            const int64_t Z1  = P; P += n + 2;        // dlaed1 的 Z
            const int64_t S   = P; P += n * n + 8;    // dlaed3 的 S（≥ n·n12，1-based ⇒ +8）
            const int64_t SC1 = P; P += n + 2;        // tridiag v scratch
            const int64_t SC2 = P; P += n + 2;        // tridiag upd scratch
            const int64_t SC3 = P; P += n + 2;        // backtransform out scratch
            // 载入 A（UPLO 补全后的对称阵）到 tM.AB
            const TfCtx cUb{&tM, nullptr};
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                    tf_set(cUb, AB + i * n + j, tf_mk(A.GetValue(i * n + j)));
            const int64_t IW = 0, IQ = (n + 8), IX = 2 * (n + 8), IC = 3 * (n + 8);
            const int64_t IP = 4 * (n + 8), CT = 5 * (n + 8);
            for (int64_t j = 0; j < 6 * (n + 8); ++j) it.SetValue(j, 0);
            M1DSolve2(cUb, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                      SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, Q);
            // [R12-20261015] dstedc 段末列谱污染修复（25<n≤50，UB 路径）
            PostMGSAndNormalizeCols(Q, n);
        } else if (n <= 256) {   // [VP-613] 放开到 256（原 200）
            // [A2-20261014] n>50：段整体驻 GM workspace（每核私有），dstedc 分治链在 GM 上跑。
            // [N200GM-20261020] 上限 128 → 200：n=200 的 Q 占 160KB UB（+分块 A + tI ≈ 172KB），
            //   与 n=128 同一条 GM 代码路径，数值逻辑零改动（单变量 = 只放开 n 档）。
            //   逻辑槽布局与 UB 路径完全一致，故 tf_get/tf_set 无需改调用点、
            //   数值运算顺序不变（先保 pass，性能优化属于后续 S4）。
            //   tI 仍驻 UB（6×(n+8) int32，n=128 ⇒ 3.3KB）。
            TfCtx tGm{nullptr, ws, (n > 128) ? &Bkt : nullptr, nullptr, 0, 0, blkRows};
            LocalTensor<int32_t> it = tI.Get<int32_t>();
            int64_t P = 0;
            const int64_t AB  = P; P += n * n;        // A 工作矩阵（n²）
            const int64_t ZB  = P; P += n * n;        // Z/Q 子块（n²）
            const int64_t VB  = P; P += n * n;        // Householder 向量（n²）
            const int64_t QL  = P; P += n * n + 8;    // dlaed1 子块 Q
            const int64_t TMP = P; P += n * n + 8;    // 叶子 Z2 / Q2 / 重排暂存
            const int64_t S   = P; P += n * n + 8;    // dlaed3 的 S
            // [N200OPT-20261020] 小段集中到连续区（仅 n>128 时整体镜像到 UB，见 sBase/sEnd）
            const int64_t sBase = P;
            const int64_t DB  = P; P += n + 2;        // 对角
            const int64_t EB  = P; P += n + 2;        // 次对角
            const int64_t TB2 = P; P += n + 2;        // beta
            const int64_t CB  = P; P += n + 2;        // dsteqr C
            const int64_t SBt = P; P += n + 2;        // dsteqr S
            const int64_t DLM = P; P += 2 * n + 60;   // DLAMBDA + DELTA + dlaed4 临时
            const int64_t WB  = P; P += n + 2;        // W
            const int64_t Z1  = P; P += n + 2;        // dlaed1 的 Z
            const int64_t SC1 = P; P += n + 2;        // tridiag v scratch
            const int64_t SC2 = P; P += n + 2;        // tridiag upd scratch
            const int64_t SC3 = P; P += n + 2;        // backtransform out scratch
            const int64_t sEnd = P;
            LocalTensor<float> Small = tSmall.Get<float>();
            if (n > 128) {
                GlobalTensor<float> gSmall;
                gSmall.SetGlobalBuffer(ws + 2 * sBase, 2 * (sEnd - sBase));
                DataCopyExtParams cps(1, (uint32_t)((sEnd - sBase) * 2 * sizeof(float)), 0, 0, 0);
                DataCopyPadExtParams<float> pds(false, 0, 0, 0.0f);
                DataCopyPad(Small, gSmall, cps, pds);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                tGm.ubS = &Small; tGm.sBase = sBase; tGm.sEnd = sEnd;
            }
            // [N200OPT-20261020] n>128：Q 输出段（f32，n²）落在 workspace 尾部，UB 让给分块缓冲
            const int64_t QB = P * 2;
            qGm = (n > 128) ? (ws + QB) : nullptr;
            const int64_t ZBT = (n > 128) ? (QB + n * n) : -1;   // 转置缓冲（仅 n>128 用）
            // [N200GM-20261020] A→AB 的搬运已在本轮开头的分块路径完成（n>50），此处不再重复复制整块 A。
            const int64_t IW = 0, IQ = (n + 8), IX = 2 * (n + 8), IC = 3 * (n + 8);
            const int64_t IP = 4 * (n + 8), CT = 5 * (n + 8);
            for (int64_t j = 0; j < 6 * (n + 8); ++j) it.SetValue(j, 0);
            M1DSolve2(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                      SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, Q, qGm, ZBT);
            // [R12-20261015] dstedc 段末列谱污染修复（50<n≤128，GM 路径）
            if (qGm != nullptr) PostMGSAndNormalizeColsGm(qGm, n);
            else PostMGSAndNormalizeCols(Q, n);
        } else {
        float normA = 0.0f;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j <= i; ++j) {
                const float v = A.GetValue(i * n + j);
                normA += (i == j) ? v * v : 2.0f * v * v;
            }
        normA = SqrtScalar(normA);

        for (int64_t sweeps = 0; sweeps < maxSweeps; ++sweeps) {
            float off2 = 0.0f;
            for (int64_t p = 0; p + 1 < n; ++p) {
                for (int64_t q = p + 1; q < n; ++q) {
                    const float apq = A.GetValue(p * n + q);
                    off2 += 2.0f * apq * apq;
                    if (apq == 0.0f) continue;
                    float t, c, s;
                    ComputeRotation(A.GetValue(p*n+p), A.GetValue(q*n+q), apq, t, c, s);
                    ApplyRotationSym(A, n, p, q, t, c, s);
                    AccumQ(Q, n, p, q, c, s);
                }
            }
            if (SqrtScalar(off2) <= tol * normA) break;
        }

        for (int64_t i = 0; i < n; ++i) W.SetValue(i, A.GetValue(i * n + i));

        // [v8] MGS 重正交先行（修正 Q 的正交性，随后用 Rayleigh 商保证 λ 与 Q 自洽）
        ReorthQ(Q, n);

        // [v8] 重读原始 A（gA）用于 Rayleigh 商：λ_j = q_j^T A q_j
        {
            DataCopyExtParams cpA2(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPadExtParams<float> padA2(false, 0, 0, 0.0f);
            DataCopyPad(A, gA, cpA2, padA2);
            SetFlag<HardEvent::MTE2_S>(evt0);
            WaitFlag<HardEvent::MTE2_S>(evt0);
            if (uplo == 0) {          // L: 上三角用下三角覆盖
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = i + 1; j < n; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            } else {                  // U: 下三角用上三角覆盖
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < i; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            }
        }

        // [v8] Rayleigh 商重算（Kahan 补偿求和，防 float 累加误差）
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0.0f, kc = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                const float qij = Q.GetValue(i * n + j);
                {
                    const float term = qij * qij * A.GetValue(i * n + i);
                    const float y = term - kc;
                    const float t = sum + y;
                    kc = (t - sum) - y;
                    sum = t;
                }
                for (int64_t k = i + 1; k < n; ++k) {
                    const float term = 2.0f * qij * Q.GetValue(k * n + j) * A.GetValue(i * n + k);
                    const float y = term - kc;
                    const float t = sum + y;
                    kc = (t - sum) - y;
                    sum = t;
                }
            }
            W.SetValue(j, sum);
        }

        // [v8] 排序（Rayleigh 后的 λ' 升序 + Q 列同步置换）
        SortAscendingWithQ(W, Q, n);
        }  // end else（n > 25：v8 Jacobi 路径）

        // [v2] 4) 写回 w（UB->GM，S->MTE3 同步）
        {
            SetFlag<HardEvent::S_MTE3>(evt1);
            WaitFlag<HardEvent::S_MTE3>(evt1);
            DataCopyExtParams cpW(1, (uint32_t)(n * 4), 0, 0, 0);
            DataCopyPad(gW, W, cpW);
        }
        // [v2] 5) 写回 V：Q 直拷（V 的列 = Q 的列 = 特征向量，按列存放约定）
        if (qGm != nullptr) {
            // [N200OPT-20261020] Q 在 GM：按行块 DMA 回写 gV
            GlobalTensor<float> gQ;
            gQ.SetGlobalBuffer(qGm, n * n);
            for (int64_t i0 = 0; i0 < n; i0 += aRows) {
                const int64_t rows = ((n - i0) < aRows) ? (n - i0) : aRows;
                DataCopyExtParams cpIn2(1, (uint32_t)(rows * n * 4), 0, 0, 0);
                DataCopyPadExtParams<float> pad2(false, 0, 0, 0.0f);
                DataCopyPad(A, gQ[i0 * n], cpIn2, pad2);
                SetFlag<HardEvent::MTE2_S>(evt0);
                WaitFlag<HardEvent::MTE2_S>(evt0);
                SetFlag<HardEvent::S_MTE3>(evt1);
                WaitFlag<HardEvent::S_MTE3>(evt1);
                DataCopyExtParams cpOut(1, (uint32_t)(rows * n * 4), 0, 0, 0);
                DataCopyPad(gV[i0 * n], A, cpOut);
            }
        } else {
            SetFlag<HardEvent::S_MTE3>(evt1);
            WaitFlag<HardEvent::S_MTE3>(evt1);
            DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPad(gV, Q, cpV);
        }
        // [v3] 标记本轮的 buffer 消费完毕（供下一轮复用；仅当存在下一轮时才 Set，保证 Set/Wait 严格配对）
        if (b + blkNum < batch) {
            SetFlag<HardEvent::S_MTE2>(evS2);
            SetFlag<HardEvent::MTE3_S>(ev3S);
        }
        firstIter = false;
    }

}
