// ================== [M1-TF] n <= 24：two-float（double-float）精度版 ==================
// 动因（2026-10-12 实测）：① f32 无法复刻 f64 LAPACK 的符号轨迹（三种 f32 算法 vs golden 均差 ~50%）；
//   ② AI Core 硬禁 double（平台编译日志原文："double precision operation is not allowed in aicore function"）；
//   ③ 榜单实证 7 队 Pass 且比我们慢 2~8 倍 ⇒ 指向"高精度模拟"。
// 方案：用 (hi, lo) 两个 float32 表示一个 double（Dekker 算法，**不依赖 FMA**），有效尾数 ~48 bit。

struct TF { float hi; float lo; };

__aicore__ inline TF mkTF(float h, float l) { TF r; r.hi = h; r.lo = l; return r; }
__aicore__ inline TF mkTF1(float h) { TF r; r.hi = h; r.lo = 0.0f; return r; }

// Dekker split：把 a 拆成 hi(高 12bit) + lo(低 12bit)
__aicore__ inline void tfSplit(float a, float& h, float& l) {
    const float c = 4097.0f;                 // 2^12 + 1
    const float t = c * a;
    h = t - (t - a);
    l = a - h;
}
__aicore__ inline void tfTwoProd(float a, float b, float& p, float& e) {
    p = a * b;
    float ah, al, bh, bl;
    tfSplit(a, ah, al);
    tfSplit(b, bh, bl);
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}
__aicore__ inline void tfTwoSum(float a, float b, float& s, float& e) {
    s = a + b;
    const float bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

__aicore__ inline TF tfAdd(TF a, TF b) {
    float s, e; tfTwoSum(a.hi, b.hi, s, e);
    e = e + (a.lo + b.lo);
    float s2, e2; tfTwoSum(s, e, s2, e2);
    return mkTF(s2, e2);
}
__aicore__ inline TF tfSub(TF a, TF b) { return tfAdd(a, mkTF(-b.hi, -b.lo)); }
__aicore__ inline TF tfMul(TF a, TF b) {
    float p, e; tfTwoProd(a.hi, b.hi, p, e);
    e = e + (a.hi * b.lo + a.lo * b.hi);
    float p2, e2; tfTwoSum(p, e, p2, e2);
    return mkTF(p2, e2);
}
__aicore__ inline TF tfDiv(TF a, TF b) {
    const float q0 = a.hi / b.hi;
    TF q = mkTF1(q0);
    TF r = tfSub(a, tfMul(q, b));            // 余项（two-float 精度）
    return tfAdd(q, mkTF1(r.hi / b.hi));
}
__aicore__ inline TF tfSqrt(TF a) {
    const float x = (a.hi > 0.0f) ? a.hi : 0.0f;
    const float y0 = sqrt(x);
    TF y = mkTF1(y0);
    y = tfMul(tfAdd(y, tfDiv(a, y)), mkTF1(0.5f));   // 一步 Newton 提升到 two-float 精度
    return y;
}
__aicore__ inline float tfToF(TF a) { return a.hi + a.lo; }
__aicore__ inline TF tfAbs(TF a) { return (a.hi >= 0.0f) ? a : mkTF(-a.hi, -a.lo); }
__aicore__ inline bool tfGe(TF a, TF b) { return (a.hi != b.hi) ? (a.hi > b.hi) : (a.lo >= b.lo); }
__aicore__ inline bool tfIsZero(TF a) { return a.hi == 0.0f && a.lo == 0.0f; }

// —— TF 数组存取（LocalTensor<float> 交错存 hi/lo：逻辑元素 idx 占 2*idx / 2*idx+1）——
__aicore__ inline TF tfaGet(LocalTensor<float>& T, int64_t idx) {
    return mkTF(T.GetValue(2 * idx), T.GetValue(2 * idx + 1));
}
__aicore__ inline void tfaSet(LocalTensor<float>& T, int64_t idx, TF v) {
    T.SetValue(2 * idx, v.hi);
    T.SetValue(2 * idx + 1, v.lo);
}

// 三对角化（TF 版，结构同 f32 版）
__aicore__ inline void M1TridiagTF(LocalTensor<float>& A, LocalTensor<float>& tau,
                                   LocalTensor<float>& e, LocalTensor<float>& upd, int64_t n) {
    for (int64_t step = 0; step + 2 < n; ++step) {
        const int64_t begin = step + 1;
        const int64_t act = n - begin;
        TF nrm2 = mkTF1(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            const TF v = tfaGet(A, (begin + i) * n + step);
            nrm2 = tfAdd(nrm2, tfMul(v, v));
        }
        const TF nrm = tfSqrt(nrm2);
        if (tfIsZero(nrm)) { tfaSet(tau, step, mkTF1(0.0f)); tfaSet(e, step, mkTF1(0.0f)); continue; }
        const TF first = tfaGet(A, begin * n + step);
        const float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
        const TF alpha = mkTF(-sgn * nrm.hi, -sgn * nrm.lo);
        const TF lead = tfSub(first, alpha);
        tfaSet(A, begin * n + step, lead);
        for (int64_t i = 0; i < act; ++i)
            tfaSet(A, (begin + i) * n + step, tfDiv(tfaGet(A, (begin + i) * n + step), lead));
        TF rn2 = mkTF1(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            const TF v = tfaGet(A, (begin + i) * n + step);
            rn2 = tfAdd(rn2, tfMul(v, v));
        }
        const TF beta = tfDiv(mkTF1(2.0f), rn2);
        tfaSet(tau, step, beta);
        tfaSet(e, step, alpha);
        for (int64_t i = 0; i < act; ++i) {
            TF sum = mkTF1(0.0f);
            for (int64_t j = 0; j < act; ++j)
                sum = tfAdd(sum, tfMul(tfaGet(A, (begin + i) * n + (begin + j)), tfaGet(A, (begin + j) * n + step)));
            tfaSet(upd, i, tfMul(beta, sum));
        }
        TF proj = mkTF1(0.0f);
        for (int64_t i = 0; i < act; ++i)
            proj = tfAdd(proj, tfMul(tfaGet(A, (begin + i) * n + step), tfaGet(upd, i)));
        const TF corr = tfMul(tfMul(mkTF1(-0.5f), beta), proj);
        for (int64_t i = 0; i < act; ++i)
            tfaSet(upd, i, tfAdd(tfaGet(upd, i), tfMul(corr, tfaGet(A, (begin + i) * n + step))));
        for (int64_t i = 0; i < act; ++i) {
            const TF ri = tfaGet(A, (begin + i) * n + step);
            const TF ui = tfaGet(upd, i);
            for (int64_t j = 0; j < act; ++j) {
                const TF rj = tfaGet(A, (begin + j) * n + step);
                TF v = tfSub(tfaGet(A, (begin + i) * n + (begin + j)), tfMul(ui, rj));
                v = tfSub(v, tfMul(ri, tfaGet(upd, j)));
                tfaSet(A, (begin + i) * n + (begin + j), v);
            }
        }
        tfaSet(A, begin * n + step, alpha);
    }
    if (n > 1) tfaSet(e, n - 2, tfaGet(A, (n - 1) * n + (n - 2)));
}

// 隐式 QL 单块（TF 版），旋转同步累积到 Q
__aicore__ inline void M1QlBlockTF(LocalTensor<float>& d, LocalTensor<float>& e,
                                   LocalTensor<float>& Q, int64_t n, int64_t left, int64_t right) {
    TF g = tfDiv(tfSub(tfaGet(d, left + 1), tfaGet(d, left)), tfMul(mkTF1(2.0f), tfaGet(e, left)));
    TF r = tfSqrt(tfAdd(tfMul(g, g), mkTF1(1.0f)));
    g = tfAdd(tfSub(tfaGet(d, right), tfaGet(d, left)),
              tfDiv(tfaGet(e, left), tfAdd(g, (g.hi >= 0.0f) ? r : tfAbs(r) == r ? mkTF(-r.hi, -r.lo) : r)));
    TF sine = mkTF1(1.0f), cosine = mkTF1(1.0f), shift = mkTF1(0.0f);
    for (int64_t index = right - 1; index >= left; --index) {
        const TF f = tfMul(sine, tfaGet(e, index));
        const TF b = tfMul(cosine, tfaGet(e, index));
        if (tfGe(tfAbs(f), tfAbs(g))) {                       // |f| >= |g|
            cosine = tfIsZero(f) ? mkTF1(0.0f) : tfDiv(g, f);
            r = tfSqrt(tfAdd(tfMul(cosine, cosine), mkTF1(1.0f)));
            tfaSet(e, index + 1, tfMul(f, r));
            sine = (r.hi > 0.0f) ? tfDiv(mkTF1(1.0f), r) : mkTF1(1.0f);
            cosine = tfMul(cosine, sine);
        } else {
            sine = tfIsZero(g) ? mkTF1(0.0f) : tfDiv(f, g);
            r = tfSqrt(tfAdd(tfMul(sine, sine), mkTF1(1.0f)));
            tfaSet(e, index + 1, tfMul(g, r));
            cosine = (r.hi > 0.0f) ? tfDiv(mkTF1(1.0f), r) : mkTF1(1.0f);
            sine = tfMul(sine, cosine);
        }
        g = tfSub(tfaGet(d, index + 1), shift);
        r = tfAdd(tfMul(tfSub(tfaGet(d, index), g), sine), tfMul(mkTF1(2.0f), tfMul(cosine, b)));
        shift = tfMul(sine, r);
        tfaSet(d, index + 1, tfAdd(g, shift));
        g = tfSub(tfMul(cosine, r), b);
        for (int64_t row = 0; row < n; ++row) {
            const TF first = tfaGet(Q, row * n + index);
            const TF second = tfaGet(Q, row * n + index + 1);
            tfaSet(Q, row * n + index + 1, tfAdd(tfMul(sine, first), tfMul(cosine, second)));
            tfaSet(Q, row * n + index, tfSub(tfMul(cosine, first), tfMul(sine, second)));
        }
    }
    tfaSet(d, left, tfSub(tfaGet(d, left), shift));
    tfaSet(e, left, g);
    tfaSet(e, right, mkTF1(0.0f));
}

// TF 版升序排序（λ 与 Q 列同步置换）
__aicore__ inline void SortAscendingWithQTF(LocalTensor<float>& w, LocalTensor<float>& Q, int64_t n) {
    for (int64_t i = 0; i < n - 1; ++i) {
        int64_t m = i;
        for (int64_t j = i + 1; j < n; ++j)
            if (tfGe(tfaGet(w, m), tfaGet(w, j))) m = j;
        if (m != i) {
            const TF tw = tfaGet(w, i);
            tfaSet(w, i, tfaGet(w, m));
            tfaSet(w, m, tw);
            for (int64_t k = 0; k < n; ++k) {
                const TF a = tfaGet(Q, k * n + i);
                tfaSet(Q, k * n + i, tfaGet(Q, k * n + m));
                tfaSet(Q, k * n + m, a);
            }
        }
    }
}

// TF 版主流程
__aicore__ inline void M1SolveTF(LocalTensor<float>& A, LocalTensor<float>& Q, LocalTensor<float>& W,
                                 LocalTensor<float>& d, LocalTensor<float>& e, LocalTensor<float>& tau,
                                 LocalTensor<float>& ph, LocalTensor<float>& upd, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) tfaSet(Q, i * n + j, mkTF1((i == j) ? 1.0f : 0.0f));
        tfaSet(ph, i, mkTF1(1.0f));
    }
    M1TridiagTF(A, tau, e, upd, n);
    for (int64_t i = 0; i < n; ++i) {
        tfaSet(d, i, tfaGet(A, i * n + i));
        if (i + 1 < n) {
            const TF val = tfaGet(e, i);
            const TF mag = tfAbs(val);
            tfaSet(e, i, mag);
            if (mag.hi > 0.0f) tfaSet(ph, i + 1, tfMul(tfaGet(ph, i), tfDiv(val, mag)));
            else tfaSet(ph, i + 1, tfaGet(ph, i));
        }
    }
    const float eps = 1.1920929e-07f;
    for (int64_t left = 0; left < n; ++left) {
        for (int64_t it = 0; it <= 96; ++it) {
            int64_t right = left;
            for (; right + 1 < n; ++right) {
                const TF scale = tfAdd(tfAbs(tfaGet(d, right)), tfAbs(tfaGet(d, right + 1)));
                const TF thr = tfMul(scale, mkTF1(eps));
                if (tfGe(thr, tfAbs(tfaGet(e, right)))) break;
            }
            if (right == left) break;
            if (it == 96) break;
            M1QlBlockTF(d, e, Q, n, left, right);
        }
    }
    for (int64_t i = 0; i < n; ++i) tfaSet(W, i, tfaGet(d, i));
    SortAscendingWithQTF(W, Q, n);
    for (int64_t col = 0; col < n; ++col) {
        for (int64_t row = 0; row < n; ++row)
            tfaSet(d, row, tfMul(tfaGet(ph, row), tfaGet(Q, row * n + col)));
        for (int64_t step = n - 3; step >= 0; --step) {
            const TF beta = tfaGet(tau, step);
            if (tfIsZero(beta)) continue;
            const int64_t begin = step + 1;
            TF projection = tfaGet(d, begin);
            for (int64_t row = begin + 1; row < n; ++row)
                projection = tfAdd(projection, tfMul(tfaGet(A, row * n + step), tfaGet(d, row)));
            projection = tfMul(projection, beta);
            tfaSet(d, begin, tfSub(tfaGet(d, begin), projection));
            for (int64_t row = begin + 1; row < n; ++row)
                tfaSet(d, row, tfSub(tfaGet(d, row), tfMul(tfaGet(A, row * n + step), projection)));
        }
        for (int64_t row = 0; row < n; ++row) tfaSet(Q, row * n + col, tfaGet(d, row));
    }
}
