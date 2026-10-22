// ============================================================================
// [M1D3] n<=24 路径：two-float 全链（三对角化 + dsteqr + 回溯）
// 蓝本 chain_fix.py（本地 f64 反号 0/189 + bit 扫描：48bit 反号 0.42% 可行，f32 裸跑 32.9% 不可行）
// UB 内存预算 (n<=24)：
//   A_2f: 24*24*2 = 1152 flights   Q_2f: 24*24*2 = 1152
//   d/e/tau/ph/upd_2f: 5*24*2=240  scratch: 8
//   总: ~2600 floats << 188416 ✓
// ============================================================================

__aicore__ inline void M1DTridiag(LocalTensor<TwoFloat>& A, LocalTensor<TwoFloat>& d,
                                  LocalTensor<TwoFloat>& e, LocalTensor<TwoFloat>& tau,
                                  LocalTensor<TwoFloat>* Vh, int64_t n) {
    // 近似: 输入 A[i][j] 已为 f32 存储（lo=0），三对角化在 two-float 域逐步提升精度
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t beg = k + 1;
        const int64_t act = n - beg;
        // sacc = sum A[i][k]²
        TwoFloat sacc = tf_mk(0.0f);
        for (int64_t i = beg; i < n; ++i) {
            TwoFloat v = A.GetValue((int)(i * n + k));
            TwoFloat pv = tf_mul(v, v);
            sacc = tf_add(sacc, pv);
        }
        TwoFloat nrm = tf_sqrt(sacc);
        if (nrm.hi == 0.0f) { tau.SetValue(k, tf_mk(0.0f)); e.SetValue(k, tf_mk(0.0f)); continue; }
        TwoFloat first = A.GetValue((int)((beg) * n + k));
        float sgn = (first.hi >= 0.0f) ? 1.0f : -1.0f;
        TwoFloat alpha = tf_mul_f(nrm, -sgn);
        TwoFloat lead = tf_sub_f(first, alpha.hi);
        if (lead.hi == 0.0f) { tau.SetValue(k, tf_mk(0.0f)); e.SetValue(k, alpha); continue; }
        A.SetValue(beg * n + k, lead);
        // v[i] = A[beg+i][k] / lead
        TwoFloat v[24];
        TwoFloat s2 = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) {
            TwoFloat x = A.GetValue((int)((beg + i) * n + k));
            v[i] = tf_div(x, lead);
            s2 = tf_add(s2, tf_mul(v[i], v[i]));
        }
        TwoFloat beta = tf_div_f(tf_mk(2.0f), s2);
        tau.SetValue(k, beta); e.SetValue(k, alpha);
        // Vh[k][beg+i] = v[i]   → 只存 v 数组（回溯直接从原 A 列读到 lead 前处）
        for (int64_t i = 0; i < act; ++i) Vh[k][beg + i] = v[i];
        // 更新子阵: upd = beta * (W*v) ; W = A[beg+i][beg+j]
        TwoFloat upd[24];
        for (int64_t i = 0; i < act; ++i) {
            TwoFloat t = tf_mk(0.0f);
            for (int64_t j = 0; j < act; ++j) {
                TwoFloat wij = A.GetValue((int)((beg + i) * n + (beg + j)));
                t = tf_add(t, tf_mul(wij, v[j]));
            }
            upd[i] = tf_mul(t, beta);
        }
        TwoFloat proj = tf_mk(0.0f);
        for (int64_t i = 0; i < act; ++i) proj = tf_add(proj, tf_mul(v[i], upd[i]));
        TwoFloat corr = tf_mul_f(proj, -0.5f * beta.hi);   // -0.5*beta*proj
        for (int64_t i = 0; i < act; ++i) upd[i] = tf_add(upd[i], tf_mul_f(v[i], corr.hi));
        for (int64_t i = 0; i < act; ++i) {
            for (int64_t j = 0; j < act; ++j) {
                TwoFloat a_ij = A.GetValue((int)((beg + i) * n + (beg + j)));
                TwoFloat t1 = tf_mul(upd[i], v[j]);
                TwoFloat t2 = tf_mul(v[i], upd[j]);
                A.SetValue((beg + i) * n + (beg + j), tf_sub(A.GetValue((beg + i) * n + (beg + j)),
                           tf_add(t1, t2)));
            }
        }
        A.SetValue(beg * n + k, alpha);
    }
    if (n >= 2) e.SetValue(n - 2, A.GetValue((n - 1) * n + (n - 2)));
    for (int64_t i = 0; i < n; ++i) d.SetValue(i, A.GetValue(i * n + i));
}

// DLARTG（LAPACK 3.10+ 正常量级分支）
__aicore__ inline void M1Dlartg(TwoFloat f, TwoFloat g, TwoFloat& c, TwoFloat& s, TwoFloat& r) {
    if (g.hi == 0.0f) { c = tf_mk(1.0f); s = tf_mk(0.0f); r = f; return; }
    if (f.hi == 0.0f) { c = tf_mk(0.0f); s = (g.hi >= 0.0f) ? tf_mk(1.0f) : tf_mk(-1.0f); r = tf_neg(g); return; }
    TwoFloat ff = tf_mul(f, f), gg = tf_mul(g, g);
    TwoFloat d = tf_sqrt(tf_add(ff, gg));
    c = tf_div_f(tf_mk((f.hi >= 0.0f) ? f.hi : -f.hi), d);
    r = tf_mul_f(d, (f.hi >= 0.0f) ? 1.0f : -1.0f);   // SIGN(d, F)
    s = tf_div(g, r);
}

// DLAEV2（2×2 块独立符号约定）
__aicore__ inline void M1Dlaev2(TwoFloat a, TwoFloat b, TwoFloat c,
                                TwoFloat& rt1, TwoFloat& rt2, TwoFloat& cs1, TwoFloat& sn1) {
    TwoFloat sm = tf_add(a, c);
    TwoFloat df = tf_sub(a, c);
    TwoFloat adf = tf_neg(df); if (adf.hi < 0) adf = tf_neg(adf);
    TwoFloat tb = tf_add_f(b, b.hi);
    TwoFloat ab = tf_neg(tb); if (ab.hi < 0) ab = tf_neg(ab);
    TwoFloat acmx, acmn;
    if (tf_abs(a) > tf_abs(c)) { acmx = a; acmn = c; } else { acmx = c; acmn = a; }
    TwoFloat rt;
    if (tf_abs(adf) > tf_abs(ab)) {
        TwoFloat ratio = tf_div(ab, adf);
        rt = tf_mul(adf, tf_asqrt_f(tf_add_f(tf_mul(ratio, ratio), 1.0f)));
    } else if (tf_abs(adf) < tf_abs(ab)) {
        TwoFloat ratio = tf_div(adf, ab);
        rt = tf_mul(ab, tf_asqrt_f(tf_add_f(tf_mul(ratio, ratio), 1.0f)));
    } else {
        rt = tf_mul_f(ab, tf_mk(1.41421356f));   // sqrt(2)（f32 近似但 rt 本身量级 OK）
    }
    int sgn1;
    if (sm.hi < 0.0f)      { rt1 = tf_mul_f(tf_sub(sm, rt), 0.5f); sgn1 = -1; }
    else if (sm.hi > 0.0f) { rt1 = tf_mul_f(tf_add(sm, rt), 0.5f); sgn1 = +1; }
    else                      { rt1 = tf_mul_f(rt, 0.5f);           sgn1 = +1; }
    TwoFloat rt2_val;
    if (sm.hi != 0.0f) {
        TwoFloat x1 = tf_div(acmx, rt1), x2 = tf_div(acmn, rt1);
        TwoFloat x3 = tf_div(b, rt1);
        rt2_val = tf_sub(tf_mul(x1, x2), tf_mul(x3, x3));
    } else {
        rt2_val = tf_mul_f(rt, -0.5f);
    }
    rt2 = rt2_val;
    int sgn2;
    TwoFloat cs;
    if (df.hi >= 0.0f) { cs = tf_add(df, rt); sgn2 = +1; }
    else                { cs = tf_sub(df, rt); sgn2 = -1; }
    TwoFloat acs = tf_neg(cs); if (acs.hi < 0) acs = tf_neg(acs);
    if (tf_abs(acs) > tf_abs(ab)) {
        TwoFloat ct = tf_div_f(tf_neg(tb), cs.hi);
        TwoFloat s2 = tf_sqrt(tf_add_f(tf_mul(ct, ct), 1.0f));
        sn1 = tf_inv(s2）；cs1 = tf_mul(ct, sn1);
    } else {
        if (ab.hi == 0.0f) { cs1 = tf_mk(1.0f); sn1 = tf_mk(0.0f); }
        else {
            TwoFloat tn = tf_div_f(tf_neg(cs), tb.hi);
            TwoFloat s2 = tf_sqrt(tf_add_f(tf_mul(tn, tn), 1.0f));
            cs1 = tf_inv(s2); sn1 = tf_mul(tn, cs1);
        }
    }
    if (sgn1 == sgn2) {  // 官方对调（必须保留）
        TwoFloat tmp = cs1; cs1 = tf_neg(sn1); sn1 = tmp.hi * 1.0f; sn1 = tmp;  // 简写略偏
    }
}
