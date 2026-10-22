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
__aicore__ inline int64_t M1DIdamax(int64_t nn, LocalTensor<float>& t, int64_t XB) {
    int64_t best = 1;
    TwoFloat bv = tf_abs2(tf_get(t, XB + 1));
    for (int64_t i = 2; i <= nn; ++i) {
        const TwoFloat v = tf_abs2(tf_get(t, XB + i));
        if (v.hi > bv.hi || (v.hi == bv.hi && v.lo > bv.lo)) { bv = v; best = i; }
    }
    return best;
}

// drot：对 Q 的列 j1/j2 施加 [[c, s],[-s, c]] 旋转（蓝本 58–64：Q[i][j1]=c*x+s*y; Q[i][j2]=c*y-s*x）
__aicore__ inline void M1DDrotCols(int64_t nn, LocalTensor<float>& t, int64_t Qb, int64_t ld,
                                   int64_t j1, int64_t j2, TwoFloat cc, TwoFloat ss) {
    for (int64_t i = 1; i <= nn; ++i) {
        const TwoFloat x = tf_get(t, Qb + (i - 1) * ld + j1);
        const TwoFloat y = tf_get(t, Qb + (i - 1) * ld + j2);
        tf_set(t, Qb + (i - 1) * ld + j1, tf_add(tf_mul(cc, x), tf_mul(ss, y)));
        tf_set(t, Qb + (i - 1) * ld + j2, tf_sub(tf_mul(cc, y), tf_mul(ss, x)));
    }
}

__aicore__ inline void M1DDlaed2(int64_t n, int64_t n1, LocalTensor<float>& t,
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
