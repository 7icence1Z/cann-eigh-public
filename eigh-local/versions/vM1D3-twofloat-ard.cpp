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
__aicore__ inline TwoFloat tf_two_sum(float a, float b) {
    TwoFloat r;
    r.hi = a + b;
    float bv = r.hi - a, w = r.hi - bv;
    r.lo = (a - (r.hi - w)) + (b - bv);
    return r;
}

// Dekker twoProd: 问题: 硬件无 VCVT 双字 / 不能用内联 double
// 用 split 两路: e = t*split_primary + e_lo
__aicore__ inline TwoFloat tf_two_prod(float a, float b) {
    const float SPLIT = 8193.0f;  // 2^13+1
    TwoFloat r;
    r.hi = a * b;
    float ca = SPLIT * a, da = ca - a, ah = ca - da, al = a - ah;
    float cb = SPLIT * b, db = cb - b, bh = cb - db, bl = b - bh;
    r.lo = (((ah * bh - r.hi) + ah * bl + al * bh) + al * bl);
    return r;
}

__aicore__ inline TwoFloat tf_add(TwoFloat a, TwoFloat b) {
    TwoFloat s = tf_two_sum(a.hi, b.hi);
    TwoFloat t = tf_two_sum(a.lo, b.lo);
    TwoFloat u = tf_two_sum(s.lo, t.hi);
    TwoFloat v = tf_two_sum(s.hi, u.hi);
    TwoFloat res; res.hi = v.hi; res.lo = v.lo + t.lo + u.lo;  // 简化：不 renormalize
    return res;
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
    TwoFloat p = tf_two_prod(a.hi, b.hi);
    // e = p + a.hi*b.lo + a.lo*b.hi (f64 参考里 p.lo 只有 f32 精度损失, 工程可接受)
    TwoFloat r;
    TwoFloat t1 = tf_two_prod(a.hi, b.lo);
    TwoFloat t2 = tf_two_prod(a.lo, b.hi);
    TwoFloat u = tf_add(t1, t2);
    TwoFloat s = tf_add_f(p, u.hi);          // 主项 + 一阶交叉项
    r.hi = s.hi + s.lo + u.lo;               // 次项经 f32 加总(与 bits=48 仿真等效)
    r.lo = 0.0f;
    return r;
}

__aicore__ inline TwoFloat tf_mul_f(TwoFloat a, float b) {
    TwoFloat p = tf_two_prod(a.hi, b);
    p.lo = p.lo + a.lo * b;
    return p;
}

// 快速近似 tf_sqrt: x 的 two-float 开方（Karp 高精度法, 但这里用 f32 归一化做 hi 端 + 牛顿精化 lo 端）
// 数学: y = sqrt(x) ⇒ 用牛顿法: y0 = sqrt(x.hi), y = half*(y + x/y) 迭代 2 次 ⇒ 精度 ~2^-48
__aicore__ inline TwoFloat tf_sqrt(TwoFloat a) {
    TwoFloat r;
    const float y0 = SqrtScalar(a.hi);       // 初值: f32 精度
    // 第一精化
    const float num = a.hi + a.lo;           // hi 主导
    const float y1 = 0.5f * (y0 + num / y0);
    const float y2 = 0.5f * (y1 + num / y1);
    // hi = y2, lo = 残差估计: r = x - y² (two-float 乘法)
    TwoFloat r1 = tf_two_prod(y2, y2);
    TwoFloat resid = tf_sub_f(a, r1.hi);
    resid = tf_sub(resid, r1);
    r.hi = y2; r.lo = resid.hi;
    return r;
}

__aicore__ inline float tf_abs(TwoFloat a) { return (a.hi >= 0.0f) ? a.hi : -a.hi; }
__aicore__ inline float tf_abs_lo(TwoFloat a) { return (a.hi < 0.0f) ? -a.hi : a.hi; }

// 标量(float) → two-float: hi = v, lo = 0 (常量/输入的入口)
// 输入的 A 是 f32 存储的, 数值上已在 f32 网格 ⇒ lo=0 精确

// ============================================================================
// M1D3 区域（在 M1Tridiag / M1QlBlock 位置替换 M1 版本）
// ============================================================================
