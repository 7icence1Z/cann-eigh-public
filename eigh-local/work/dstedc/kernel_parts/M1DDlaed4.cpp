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
                                          int64_t deltab, LocalTensor<float>& t, int64_t zb,
                                          TwoFloat tau, TwoFloat rhoinv,
                                          TwoFloat& w, TwoFloat& dpsi, TwoFloat& dphi,
                                          TwoFloat& phi, TwoFloat& psi, TwoFloat& erretm) {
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

    dpsi = dpsiL; dphi = dphiL; phi = phiL; psi = psiL;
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
                                      int64_t deltab, LocalTensor<float>& t, int64_t iim1,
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
__aicore__ inline void M1DDlaed4(int64_t n, int64_t i, LocalTensor<float>& t,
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
    const TwoFloat dw      = tf_add(tf_add(dpsi, dphi), tf_mul(tempii, tempii));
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
                           w, dpsi, dphi, phi, psi, erretm);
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
                           w, dpsi, dphi, phi, psi, erretm);  // 蓝本 675
        if (tf_mul(w, prew).hi > 0.0f &&                      // 蓝本 676–677
            tf_abs2(w).hi > tf_div_f(tf_abs2(prew), 10.0f).hi)
            swtch = !swtch;
    }
    info = 1;                                                 // 蓝本 678–680：未收敛
    dlamOut = orgati ? tf_add(di, tau) : tf_add(dip1, tau);
    infoOut = info;
}
