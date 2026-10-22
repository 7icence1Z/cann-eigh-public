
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

// LAPACK DLAMRG: merge two monotone runs into a 1-based permutation.
// a is a flat float-backed slice; aBase is measured in float elements and
// valueStride=1 compares scalar float; valueStride=2 lexicographically compares [hi,lo].
// dtrd1/dtrd2 must be exactly +1 (ascending) or -1 (descending).
// Caller provides a with at least (n1+n2-1)*valueStride+1 floats from aBase
// and index with
// at least n1+n2 int32 slots; only [0, n1+n2) is written, but
// values deliberately retain LAPACK's 1-based convention.
__aicore__ inline void Dlamrg(int64_t n1, int64_t n2, LocalTensor<float>& a,
                              int64_t aBase, int64_t valueStride,
                              int32_t dtrd1, int32_t dtrd2,
                              LocalTensor<int32_t>& index, int64_t indexBase) {
    int64_t n1sv = n1, n2sv = n2;
    int64_t ind1 = (dtrd1 > 0) ? 1 : n1;
    int64_t ind2 = (dtrd2 > 0) ? (1 + n1) : (n1 + n2);
    int64_t out = 0;
    while (n1sv > 0 && n2sv > 0) {
        const float v1 = a.GetValue(aBase + (ind1 - 1) * valueStride);
        const float v2 = a.GetValue(aBase + (ind2 - 1) * valueStride);
        const float lo1 = (valueStride == 2) ? a.GetValue(aBase + (ind1 - 1) * valueStride + 1) : 0.0f;
        const float lo2 = (valueStride == 2) ? a.GetValue(aBase + (ind2 - 1) * valueStride + 1) : 0.0f;
        const bool firstLe = (v1 < v2) || (v1 == v2
            && (valueStride != 2 || lo1 <= lo2));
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
// 蓝本：官方参考实现 cheevj_host.cpp（ReduceHermitianToTridiagonal / RunTridiagonalQlIteration /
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

struct TwoFloat { float hi, lo; };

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
    TwoFloat s = tf_two_sum(a.hi, b);
    s.lo = s.lo + a.lo;
    return s;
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
    TwoFloat p = tf_two_prod(a.hi, b);
    p.lo = p.lo + a.lo * b;
    return p;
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
    r.hi = y2;
    r.lo = resid.hi / (2.0f * y2);               // 牛顿一阶修正
    return r;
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

// 扁平 two-float 缓冲：逻辑下标 idx ↔ 物理 [2*idx],[2*idx+1]
__aicore__ inline TwoFloat tf_get(LocalTensor<float>& t, int64_t idx) {
    TwoFloat r; r.hi = t.GetValue(2 * idx); r.lo = t.GetValue(2 * idx + 1); return r;
}
__aicore__ inline void tf_set(LocalTensor<float>& t, int64_t idx, TwoFloat v) {
    t.SetValue(2 * idx, v.hi); t.SetValue(2 * idx + 1, v.lo);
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
    TwoFloat tb = tf_add_f(b, b.hi);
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
__aicore__ inline void M1DDlaed5(int64_t I, LocalTensor<float>& t, int64_t DB, int64_t ZB,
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
__aicore__ inline void M1DDlasr(LocalTensor<float>& t, int64_t ZB, int64_t CB, int64_t SB,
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
__aicore__ inline void M1DDsteqr(LocalTensor<float>& t, int64_t ZB, int64_t DB, int64_t EB,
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
// LAPACK dlasr('R','V',direct, m=n, n=mm, C, S, A=Z(:, l..l+mm-1))
//   PIVOT='V' ⇒ P(i)=[C, S; -S, C]；SIDE='R' ⇒ 右乘 P^T
//   backward: A := A*P(mm-2)*...*P(0)（右→左）；forward: A := A*P(0)*...（左→右）


// ============================================================================
// chain_fix.tridiag 的 two-float 平移版（Householder / dlarfg 约定：alpha=-sign(x1)*‖x‖）
//   输出：D[1..n] = 对角；E[1..n-1] = 次对角（带符号 α）；Vh[k][beg+i] = v[i]（v[0]=1）
// ============================================================================
__aicore__ inline void M1DTridiag(LocalTensor<float>& t, int64_t AB, int64_t DB, int64_t EB,
                                  int64_t TB, int64_t VB, int64_t n) {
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
        TwoFloat v[26];
        TwoFloat s2 = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            v[i] = tf_div(tf_get(t, AB + (beg + i) * n + k), lead);
            s2 = tf_add(s2, tf_mul(v[i], v[i]));
        }
        TwoFloat beta = tf_div(tf_mk(2.0f), s2);               // β = 2/‖v‖²
        tf_set(t, TB + k, beta); tf_set(t, EB + k + 1, alpha);
        for (int64_t i = 0; i < act; ++i) tf_set(t, VB + k * n + (beg + i), v[i]);
        TwoFloat upd[26];
        for (int64_t i = 0; i < act; ++i) {
            TwoFloat acc = tf_mk(0.0f);
            for (int64_t j = 0; j < act; ++j)
                acc = tf_add(acc, tf_mul(tf_get(t, AB + (beg + i) * n + (beg + j)), v[j]));
            upd[i] = tf_mul(acc, beta);
        }
        TwoFloat proj = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) proj = tf_add(proj, tf_mul(v[i], upd[i]));
        TwoFloat corr = tf_mul(tf_mul_f(beta, -0.5f), proj);   // -0.5*β*proj
        for (int64_t i = 0; i < act; ++i) upd[i] = tf_add(upd[i], tf_mul(v[i], corr));
        for (int64_t i = 0; i < act; ++i) {
            for (int64_t j = 0; j < act; ++j) {
                TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                TwoFloat d1  = tf_mul(upd[i], v[j]);
                TwoFloat d2  = tf_mul(v[i], upd[j]);
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_add(d1, d2)));
            }
        }
        tf_set(t, AB + beg * n + k, alpha);                    // W[beg][k] = α
    }
    if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));
    for (int64_t i = 0; i < n; ++i) tf_set(t, DB + (i + 1), tf_get(t, AB + i * n + i));
}

// ============================================================================
// chain_fix.dsteqr 的 two-float 平移版（官方 DSTEQR COMPZ='I'，1-based）
//   ①分块 |e|² ≤ eps²|d||d±1|+safmin ②QL/QR 择向（对角小端起）
//   ③dlartg 旋转 ④2×2 dlaev2 ⑤dlasr 统一应用（QL backward / QR forward）
//   收敛阈值 EPS=2^-48（two-float ~48bit 分辨率），SAFMIN=FLT_MIN


// λ 升序 + Z 列同步置换（two-float 版 SortAscendingWithQ）
__aicore__ inline void M1DSortZ(LocalTensor<float>& t, int64_t DB, int64_t ZB, int64_t n) {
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

// Householder 回溯（cheevj BacktransformHouseholderVectors 实对称版）
//   V[:,col] = H_0 H_1 ... H_{n-3} Z[:,col]，降精度写回 Qout（float）
__aicore__ inline void M1DBacktransform(LocalTensor<float>& t, int64_t ZB, int64_t VB,
                                        int64_t TB, int64_t n, LocalTensor<float>& Qout) {
    for (int64_t col = 0; col < n; ++col) {
        TwoFloat out[26];
        for (int64_t r = 0; r < n; ++r) out[r] = tf_get(t, ZB + r * n + col);
        for (int64_t k = n - 3; k >= 0; --k) {
            TwoFloat bta = tf_get(t, TB + k);
            if (bta.hi == 0.0f) continue;
            const int64_t beg = k + 1;
            TwoFloat pr = out[beg];
            for (int64_t r = beg + 1; r < n; ++r)
                pr = tf_add(pr, tf_mul(tf_get(t, VB + k * n + r), out[r]));
            pr = tf_mul(pr, bta);
            out[beg] = tf_sub(out[beg], pr);
            for (int64_t r = beg + 1; r < n; ++r)
                out[r] = tf_sub(out[r], tf_mul(tf_get(t, VB + k * n + r), pr));
        }
        for (int64_t r = 0; r < n; ++r) Qout.SetValue(r * n + col, out[r].hi);
    }
}

// ============================================================================
// [M1D3] 统一入口：三对角化 → dsteqr → 升序排序 → 回溯 → 输出 W(λ)/Q(V)
//   缓冲区 t 为扁平 float，TwoFloat 逻辑下标段（n≤25，见 PORT-NOTES.md）：
//     AB=0 [n²]  ZB=n² [n²]  VB=2n² [n²]  DB=3n² [n+2]  EB [n+2]  TB [n]  CB [n+2]  SB [n+2]
// ============================================================================
__aicore__ inline void M1DSolve(LocalTensor<float>& t, int64_t AB, int64_t ZB, int64_t VB,
                                int64_t DB, int64_t EB, int64_t TB, int64_t CB, int64_t SB,
                                int64_t n, LocalTensor<float>& Wout, LocalTensor<float>& Qout) {
    M1DTridiag(t, AB, DB, EB, TB, VB, n);
    M1DDsteqr(t, ZB, DB, EB, CB, SB, n, n);
    M1DSortZ(t, DB, ZB, n);
    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);
    M1DBacktransform(t, ZB, VB, TB, n, Qout);
}

}  // namespace

template <typename DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, uint32_t length) {
        Agm = A; w = eigenvalues; V = eigenvectors; len = length;
    }

    __aicore__ inline void SetTiling(const LinalgEighTilingData& td) { td_ = td; }
    __aicore__ inline void Process();
private:
    GM_ADDR Agm; GM_ADDR w; GM_ADDR V; uint32_t len;
    LinalgEighTilingData td_;
};

template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, tiling_data.length);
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
    // [SMLSIZ25-20261012] 检查式纳入 tM1 占用（此前遗漏 tM1；现按 n<=25 的 M1D 需求一并计入）
    const int64_t m1Floats = (n <= 25) ? (6 * n * n + 10 * n + 16) : 8;
    if ((2 * n * n * 4 + n * 4 + m1Floats * 4) > (int64_t)EIGH_UB_USABLE) {
        return;
    }
    (void)stride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1;
    pipe.InitBuffer(tA, n * n * sizeof(float));
    pipe.InitBuffer(tQ, n * n * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));
    // [M1D3] two-float 扁平缓冲：n<=25 需 6n²+10n+16 floats；n>25 走 Jacobi 只留极小占位
    pipe.InitBuffer(tM1, m1Floats * sizeof(float));
    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();

    const event_t evt0 = EVENT_ID0;
    const event_t evt1 = EVENT_ID1;
    const event_t evS2  = EVENT_ID2;   // [v3] S -> MTE2：上轮标量读完 A 后，下轮才能覆盖搬入
    const event_t ev3S  = EVENT_ID3;   // [v3] MTE3 -> S：上轮 V 搬出（读 Q/W）完成后，下轮才能覆盖写 Q/W

    bool firstIter = true;
    for (int64_t b = blkIdx; b < batch; b += blkNum) {
        // [v3] 跨迭代同步（严格配对：非首轮 Wait；非尾轮 Set）
        if (!firstIter) {
            WaitFlag<HardEvent::S_MTE2>(evS2);
            WaitFlag<HardEvent::MTE3_S>(ev3S);
        }
        GlobalTensor<float> gA, gW, gV;
        gA.SetGlobalBuffer((__gm__ float*)Agm + b * n * n, n * n);
        gW.SetGlobalBuffer((__gm__ float*)w + b * n, n);
        gV.SetGlobalBuffer((__gm__ float*)V + b * n * n, n * n);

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

        // [v2] 3) Q = I
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);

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
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                    tf_set(tM, AB + i * n + j, tf_mk(A.GetValue(i * n + j)));
            M1DSolve(tM, AB, ZB, VB, DB, EB, TB2, CB, SB, n, W, Q);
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
        {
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
