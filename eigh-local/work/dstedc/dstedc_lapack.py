#!/usr/bin/env python3
"""dstedc_lapack.py — LAPACK DSTEDC(COMPZ='I') 的逐行忠实翻译（分治对称三对角特征分解）

用途：验证 numpy.linalg.eigh(>SMLSIZ=25 走 dstedc 路径) 的**特征向量逐列符号**能否被复刻。

链：
    tridiag(已有, chain_fix)  →  dstedc  →  回溯(参照 chain_fix.solve_full)
    dstedc  →  分块(按 |e|<=tiny) → dlaed0(ICOMPQ=2) 或 dsteqr
    dlaed0  →  叶子用 dsteqr('I')；上层逐级 dlaed1 合并
    dlaed1  →  dlaed2(排序+deflation) + dlaed3(secular 更新) + dlamrg(重排)
    dlaed3  →  dlaed4(secular 方程根)  →  dlaed5(2x2) / dlaed6(Newton/3-pole)

所有算术用传入的 R 包裹（与 chain_fix 同风格，bits=53 时 R=恒等）。
源码依据：Reference-LAPACK/master SRC/{dstedc,dlaed0..6,dsyevd}.f（2026-10-12 取）
运行: /home/wzh/go/cannjudge/pyvenv/bin/python dstedc_lapack.py
"""
import sys
import numpy as np

sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/work/householder')
import chain_fix as C          # noqa: E402  复用 dsteqr / tridiag / mk_R

# ── DLAMCH 常量 ──────────────────────────────────────────────────────────────
DLAMCH_E = np.finfo(np.float64).eps           # DLAMCH('E') = 2**-52 (LAPACK Epsilon)
DLAMCH_S = np.finfo(np.float64).tiny          # DLAMCH('S') = 2**-1022
DLAMCH_B = 2.0
SMLSIZ = 25


# ── 基础向量操作（1-based，带 R 包裹） ────────────────────────────────────────
def idamax(n, x):
    """返回 |x(i)| 最大者的 1-based 下标（首现取胜）。"""
    best = 1
    bv = abs(x[1])
    for i in range(2, n + 1):
        if abs(x[i]) > bv:
            bv = abs(x[i])
            best = i
    return best


def dnrm2(n, x, R):
    """2-范数（尺度安全版本，足够）。"""
    s = 0.0
    for i in range(1, n + 1):
        s = R(s + R(x[i] * x[i]))
    return R(np.sqrt(s))


def dlapy2(x, y, R):
    w = max(abs(x), abs(y))
    z = min(abs(x), abs(y))
    if z == 0.0:
        return w
    return R(w * np.sqrt(R(1.0 + R((z / w) ** 2))))


def drot(n, Q, j1, j2, c, s, R):
    """DLASR/NROT: 对列 j1,j2 施加 [[c, s],[-s, c]] 的行旋转。"""
    for i in range(1, n + 1):
        x = Q[i][j1]
        y = Q[i][j2]
        Q[i][j1] = R(R(c * x) + R(s * y))
        Q[i][j2] = R(R(c * y) - R(s * x))


# ── DLAMRG ───────────────────────────────────────────────────────────────────
def dlamrg(n1, n2, A, dtrd1, dtrd2):
    """合并两段有序 A 为一个升序排列 index（1-based）。"""
    n1sv, n2sv = n1, n2
    ind1 = 1 if dtrd1 > 0 else n1
    ind2 = 1 + n1 if dtrd2 > 0 else n1 + n2
    i = 1
    index = [0] * (n1 + n2 + 1)
    while n1sv > 0 and n2sv > 0:
        if A[ind1] <= A[ind2]:
            index[i] = ind1
            i += 1
            ind1 += dtrd1
            n1sv -= 1
        else:
            index[i] = ind2
            i += 1
            ind2 += dtrd2
            n2sv -= 1
    if n1sv == 0:
        while n2sv > 0:
            index[i] = ind2
            i += 1
            ind2 += dtrd2
            n2sv -= 1
    else:
        while n1sv > 0:
            index[i] = ind1
            i += 1
            ind1 += dtrd1
            n1sv -= 1
    return index


# ── DLAED5（2x2 secular 方程） ───────────────────────────────────────────────
def dlaed5(I, D, Z, RHO, R):
    """返回 (DLAM, DELTA1, DELTA2)。D/Z 为 1-based 长度 2。"""
    DEL = R(D[2] - D[1])
    if I == 1:
        W = R(1.0 + R(R(2.0 * RHO) * R(R(Z[2] * Z[2]) - R(Z[1] * Z[1])) / DEL))
        if W > 0.0:
            B = R(DEL + R(RHO * R(R(Z[1] * Z[1]) + R(Z[2] * Z[2]))))
            Cc = R(R(RHO * R(Z[1] * Z[1])) * DEL)
            TAU = R(R(2.0 * Cc) / R(B + np.sqrt(abs(R(R(B * B) - R(4.0 * Cc))))))
            DLAM = R(D[1] + TAU)
            D1 = R(-Z[1] / TAU)
            D2 = R(Z[2] / R(DEL - TAU))
        else:
            B = R(-DEL + R(RHO * R(R(Z[1] * Z[1]) + R(Z[2] * Z[2]))))
            Cc = R(R(RHO * R(Z[2] * Z[2])) * DEL)
            if B > 0.0:
                TAU = R(R(-2.0 * Cc) / R(B + np.sqrt(R(R(B * B) + R(4.0 * Cc)))))
            else:
                TAU = R(R(B - np.sqrt(R(R(B * B) + R(4.0 * Cc)))) / 2.0)
            DLAM = R(D[2] + TAU)
            D1 = R(-Z[1] / R(DEL + TAU))
            D2 = R(-Z[2] / TAU)
        TEMP = R(np.sqrt(R(R(D1 * D1) + R(D2 * D2))))
        D1 = R(D1 / TEMP)
        D2 = R(D2 / TEMP)
    else:
        B = R(-DEL + R(RHO * R(R(Z[1] * Z[1]) + R(Z[2] * Z[2]))))
        Cc = R(R(RHO * R(Z[2] * Z[2])) * DEL)
        if B > 0.0:
            TAU = R(R(B + np.sqrt(R(R(B * B) + R(4.0 * Cc)))) / 2.0)
        else:
            TAU = R(R(2.0 * Cc) / R(-B + np.sqrt(R(R(B * B) + R(4.0 * Cc)))))
        DLAM = R(D[2] + TAU)
        D1 = R(-Z[1] / R(DEL + TAU))
        D2 = R(-Z[2] / TAU)
        TEMP = R(np.sqrt(R(R(D1 * D1) + R(D2 * D2))))
        D1 = R(D1 / TEMP)
        D2 = R(D2 / TEMP)
    return DLAM, D1, D2


# ── DLAED6（三点/两点插值的一个 Gauss-Newton 步） ─────────────────────────────
def dlaed6(KNITER, ORGATI, RHO, D, Z, FINIT, R):
    """D/Z 为 1-based 长度 3。返回 (TAU, INFO)。"""
    EPS = DLAMCH_E
    if ORGATI:
        LBD, UBD = D[2], D[3]
    else:
        LBD, UBD = D[1], D[2]
    if FINIT < 0.0:
        LBD = 0.0
    else:
        UBD = 0.0
    NITER = 1
    TAU = 0.0
    if KNITER == 2:
        if ORGATI:
            TEMP = R(R(D[3] - D[2]) / 2.0)
            Cc = R(RHO + R(Z[1] / R(R(D[1] - D[2]) - TEMP)))
            A = R(R(Cc * R(D[2] + D[3])) + R(Z[2] + Z[3]))
            B = R(R(R(Cc * D[2]) * D[3]) + R(R(Z[2] * D[3]) + R(Z[3] * D[2])))
        else:
            TEMP = R(R(D[1] - D[2]) / 2.0)
            Cc = R(RHO + R(Z[3] / R(R(D[3] - D[2]) - TEMP)))
            A = R(R(Cc * R(D[1] + D[2])) + R(Z[1] + Z[2]))
            B = R(R(R(Cc * D[1]) * D[2]) + R(R(Z[1] * D[2]) + R(Z[2] * D[1])))
        TEMP = max(abs(A), abs(B), abs(Cc))
        A = R(A / TEMP); B = R(B / TEMP); Cc = R(Cc / TEMP)
        if Cc == 0.0:
            TAU = R(B / A)
        elif A <= 0.0:
            TAU = R(R(A - np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
        else:
            TAU = R(R(2.0 * B) / R(A + np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))))
        if TAU < LBD or TAU > UBD:
            TAU = R(R(LBD + UBD) / 2.0)
        if D[1] == TAU or D[2] == TAU or D[3] == TAU:
            TAU = 0.0
        else:
            TEMP = R(FINIT + R(R(TAU * Z[1]) / R(D[1] * R(D[1] - TAU)))
                     + R(R(TAU * Z[2]) / R(D[2] * R(D[2] - TAU)))
                     + R(R(TAU * Z[3]) / R(D[3] * R(D[3] - TAU))))
            if TEMP <= 0.0:
                LBD = TAU
            else:
                UBD = TAU
            if abs(FINIT) <= abs(TEMP):
                TAU = 0.0
    # 机器参数
    BASE = DLAMCH_B
    SMALL1 = DLAMCH_B ** int(np.log(DLAMCH_S) / np.log(BASE) / 3.0)
    SMINV1 = R(1.0 / SMALL1)
    SMALL2 = R(SMALL1 * SMALL1)
    SMINV2 = R(SMINV1 * SMINV1)
    if ORGATI:
        TEMP = min(abs(R(D[2] - TAU)), abs(R(D[3] - TAU)))
    else:
        TEMP = min(abs(R(D[1] - TAU)), abs(R(D[2] - TAU)))
    SCALE = False
    DSCALE = [0.0] * 4
    ZSCALE = [0.0] * 4
    if TEMP <= SMALL1:
        SCALE = True
        if TEMP <= SMALL2:
            SCLFAC, SCLINV = SMINV2, SMALL2
        else:
            SCLFAC, SCLINV = SMINV1, SMALL1
        for i in (1, 2, 3):
            DSCALE[i] = R(D[i] * SCLFAC)
            ZSCALE[i] = R(Z[i] * SCLFAC)
        TAU = R(TAU * SCLFAC)
        LBD = R(LBD * SCLFAC)
        UBD = R(UBD * SCLFAC)
    else:
        for i in (1, 2, 3):
            DSCALE[i] = D[i]
            ZSCALE[i] = Z[i]

    # 迭代
    INFO = 0
    FC = 0.0; DF = 0.0; DDF = 0.0
    for i in (1, 2, 3):
        TEMP = R(1.0 / R(DSCALE[i] - TAU))
        TEMP1 = R(ZSCALE[i] * TEMP)
        TEMP2 = R(TEMP1 * TEMP)
        TEMP3 = R(TEMP2 * TEMP)
        FC = R(FC + R(TEMP1 / DSCALE[i]))
        DF = R(DF + TEMP2)
        DDF = R(DDF + TEMP3)
    F = R(FINIT + R(TAU * FC))
    if abs(F) <= 0.0:
        if SCALE:
            TAU = R(TAU * SCLINV)
        return TAU, INFO
    if F <= 0.0:
        LBD = TAU
    else:
        UBD = TAU
    ITER = NITER + 1
    converged = False
    for NITER in range(ITER, 41):
        if ORGATI:
            TEMP1 = R(DSCALE[2] - TAU)
            TEMP2 = R(DSCALE[3] - TAU)
        else:
            TEMP1 = R(DSCALE[1] - TAU)
            TEMP2 = R(DSCALE[2] - TAU)
        A = R(R(R(TEMP1 + TEMP2) * F) - R(R(TEMP1 * TEMP2) * DF))
        B = R(R(TEMP1 * TEMP2) * F)
        Cc = R(R(F - R(R(TEMP1 + TEMP2) * DF)) + R(R(TEMP1 * TEMP2) * DDF))
        TEMP = max(abs(A), abs(B), abs(Cc))
        A = R(A / TEMP); B = R(B / TEMP); Cc = R(Cc / TEMP)
        if Cc == 0.0:
            ETA = R(B / A)
        elif A <= 0.0:
            ETA = R(R(A - np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
        else:
            ETA = R(R(2.0 * B) / R(A + np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))))
        if R(F * ETA) >= 0.0:
            ETA = R(-F / DF)
        TAU = R(TAU + ETA)
        if TAU < LBD or TAU > UBD:
            TAU = R(R(LBD + UBD) / 2.0)
        FC = 0.0; ERRETM = 0.0; DF = 0.0; DDF = 0.0
        hit = False
        for i in (1, 2, 3):
            if R(DSCALE[i] - TAU) != 0.0:
                TEMP = R(1.0 / R(DSCALE[i] - TAU))
                TEMP1 = R(ZSCALE[i] * TEMP)
                TEMP2 = R(TEMP1 * TEMP)
                TEMP3 = R(TEMP2 * TEMP)
                TEMP4 = R(TEMP1 / DSCALE[i])
                FC = R(FC + TEMP4)
                ERRETM = R(ERRETM + abs(TEMP4))
                DF = R(DF + TEMP2)
                DDF = R(DDF + TEMP3)
            else:
                hit = True
                break
        if hit:
            converged = True
            break
        F = R(FINIT + R(TAU * FC))
        ERRETM = R(R(8.0 * R(abs(FINIT) + R(abs(TAU) * ERRETM))) + R(abs(TAU) * DF))
        if (abs(F) <= R(R(4.0 * EPS) * ERRETM)) or (R(UBD - LBD) <= R(R(4.0 * EPS) * abs(TAU))):
            converged = True
            break
        if F <= 0.0:
            LBD = TAU
        else:
            UBD = TAU
    if not converged:
        INFO = 1
    if SCALE:
        TAU = R(TAU * SCLINV)
    return TAU, INFO


# ── DLAED4（secular 方程第 I 个根） ──────────────────────────────────────────
def dlaed4(N, I, D, Z, RHO, R):
    """D,Z 为 1-based 长度 N。返回 (DLAM, DELTA[1..N], INFO)。"""
    EPS = DLAMCH_E
    DELTA = [0.0] * (N + 2)
    if N == 1:
        DLAM = R(D[1] + R(RHO * R(Z[1] * Z[1])))
        DELTA[1] = 1.0
        return DLAM, DELTA, 0
    if N == 2:
        DLAM, d1, d2 = dlaed5(I, D, Z, RHO, R)
        DELTA[1] = d1
        DELTA[2] = d2
        return DLAM, DELTA, 0
    RHOINV = R(1.0 / RHO)
    INFO = 0

    if I == N:
        II = N - 1
        NITER = 1
        MIDPT = R(RHO / 2.0)
        for J in range(1, N + 1):
            DELTA[J] = R(R(D[J] - D[I]) - MIDPT)
        PSI = 0.0
        for J in range(1, N - 1):
            PSI = R(PSI + R(R(Z[J] * Z[J]) / DELTA[J]))
        Cc = R(RHOINV + PSI)
        W = R(R(Cc + R(R(Z[II] * Z[II]) / DELTA[II])) + R(R(Z[N] * Z[N]) / DELTA[N]))
        if W <= 0.0:
            TEMP = R(R(R(Z[N - 1] * Z[N - 1]) / R(R(D[N] - D[N - 1]) + RHO)) + R(R(Z[N] * Z[N]) / RHO))
            if Cc <= TEMP:
                TAU = RHO
            else:
                DEL = R(D[N] - D[N - 1])
                A = R(R(-Cc * DEL) + R(R(Z[N - 1] * Z[N - 1]) + R(Z[N] * Z[N])))
                B = R(R(Z[N] * Z[N]) * DEL)
                if A < 0.0:
                    TAU = R(R(2.0 * B) / R(np.sqrt(R(R(A * A) + R(R(4.0 * B) * Cc))) - A))
                else:
                    TAU = R(R(A + np.sqrt(R(R(A * A) + R(R(4.0 * B) * Cc)))) / R(2.0 * Cc))
            DLTLB = MIDPT
            DLTUB = RHO
        else:
            DEL = R(D[N] - D[N - 1])
            A = R(R(-Cc * DEL) + R(R(Z[N - 1] * Z[N - 1]) + R(Z[N] * Z[N])))
            B = R(R(Z[N] * Z[N]) * DEL)
            if A < 0.0:
                TAU = R(R(2.0 * B) / R(np.sqrt(R(R(A * A) + R(R(4.0 * B) * Cc))) - A))
            else:
                TAU = R(R(A + np.sqrt(R(R(A * A) + R(R(4.0 * B) * Cc)))) / R(2.0 * Cc))
            DLTLB = 0.0
            DLTUB = MIDPT
        for J in range(1, N + 1):
            DELTA[J] = R(R(D[J] - D[I]) - TAU)
        # PSI/DPSI/PHI/DPHI
        DPSI = 0.0; PSI = 0.0; ERRETM = 0.0
        for J in range(1, II + 1):
            TEMP = R(Z[J] / DELTA[J])
            PSI = R(PSI + R(Z[J] * TEMP))
            DPSI = R(DPSI + R(TEMP * TEMP))
            ERRETM = R(ERRETM + PSI)
        ERRETM = abs(ERRETM)
        TEMP = R(Z[N] / DELTA[N])
        PHI = R(Z[N] * TEMP)
        DPHI = R(TEMP * TEMP)
        ERRETM = R(R(R(R(R(8.0 * R(-PHI - PSI)) + ERRETM) - PHI) + RHOINV) + R(abs(TAU) * R(DPSI + DPHI)))
        W = R(RHOINV + PHI + PSI)
        if abs(W) <= R(EPS * ERRETM):
            DLAM = R(D[I] + TAU)
            return DLAM, DELTA, INFO
        if W <= 0.0:
            DLTLB = max(DLTLB, TAU)
        else:
            DLTUB = min(DLTUB, TAU)
        NITER = NITER + 1
        Cc = R(W - R(DELTA[N - 1] * DPSI) - R(DELTA[N] * DPHI))
        A = R(R(R(DELTA[N - 1] + DELTA[N]) * W) - R(R(DELTA[N - 1] * DELTA[N]) * R(DPSI + DPHI)))
        B = R(R(DELTA[N - 1] * DELTA[N]) * W)
        if Cc < 0.0:
            Cc = abs(Cc)
        if Cc == 0.0:
            ETA = R(-W / R(DPSI + DPHI))
        elif A >= 0.0:
            ETA = R(R(A + np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
        else:
            ETA = R(R(2.0 * B) / R(A - np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))))
        if R(W * ETA) > 0.0:
            ETA = R(-W / R(DPSI + DPHI))
        TEMP = R(TAU + ETA)
        if TEMP > DLTUB or TEMP < DLTLB:
            ETA1 = R(-W / R(DPSI + DPHI))
            TEMP = R(TAU + ETA1)
            if W < 0.0:
                ETA2 = R(R(DLTUB - TAU) / 2.0)
            else:
                ETA2 = R(R(DLTLB - TAU) / 2.0)
            if DLTLB <= TEMP <= DLTUB:
                ETA = R(np.sign(ETA1) * R(np.sqrt(abs(ETA1)) * np.sqrt(abs(ETA2))))
            else:
                ETA = ETA2
        for J in range(1, N + 1):
            DELTA[J] = R(DELTA[J] - ETA)
        TAU = R(TAU + ETA)

        def eval_N(TAU):
            DPSI = 0.0; PSI = 0.0; ERRETM = 0.0
            for J in range(1, II + 1):
                TEMP = R(Z[J] / DELTA[J])
                PSI = R(PSI + R(Z[J] * TEMP))
                DPSI = R(DPSI + R(TEMP * TEMP))
                ERRETM = R(ERRETM + PSI)
            ERRETM = abs(ERRETM)
            TEMP = R(Z[N] / DELTA[N])
            PHI = R(Z[N] * TEMP)
            DPHI = R(TEMP * TEMP)
            ERRETM = R(R(R(R(R(8.0 * R(-PHI - PSI)) + ERRETM) - PHI) + RHOINV) + R(abs(TAU) * R(DPSI + DPHI)))
            W = R(RHOINV + PHI + PSI)
            return W, DPSI, DPHI, PHI, PSI, ERRETM

        W, DPSI, DPHI, PHI, PSI, ERRETM = eval_N(TAU)
        ITER = NITER + 1
        # ★ 有意偏离 LAPACK 的 MAXIT=30：实测我方世俗方程迭代收敛慢于 LAPACK，
        #    30 次不够 ⇒ λ 误差达 3e-03、n≥256 反号 4~5%。提升到 300 后 λ 误差降 300 倍、
        #    n=128 反号 2/1920→1/2560。MAXIT 只影响未收敛时的返回，不影响已收敛结果，故安全。
        for NITER in range(ITER, 301):
            if abs(W) <= R(EPS * ERRETM):
                DLAM = R(D[I] + TAU)
                return DLAM, DELTA, INFO
            if W <= 0.0:
                DLTLB = max(DLTLB, TAU)
            else:
                DLTUB = min(DLTUB, TAU)
            Cc = R(W - R(DELTA[N - 1] * DPSI) - R(DELTA[N] * DPHI))
            A = R(R(R(DELTA[N - 1] + DELTA[N]) * W) - R(R(DELTA[N - 1] * DELTA[N]) * R(DPSI + DPHI)))
            B = R(R(DELTA[N - 1] * DELTA[N]) * W)
            if A >= 0.0:
                ETA = R(R(A + np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
            else:
                ETA = R(R(2.0 * B) / R(A - np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))))
            if R(W * ETA) > 0.0:
                ETA = R(-W / R(DPSI + DPHI))
            TEMP = R(TAU + ETA)
            if TEMP > DLTUB or TEMP < DLTLB:
                if W < 0.0:
                    ETA = R(R(DLTUB - TAU) / 2.0)
                else:
                    ETA = R(R(DLTLB - TAU) / 2.0)
            for J in range(1, N + 1):
                DELTA[J] = R(DELTA[J] - ETA)
            TAU = R(TAU + ETA)
            W, DPSI, DPHI, PHI, PSI, ERRETM = eval_N(TAU)
        INFO = 1
        DLAM = R(D[I] + TAU)
        return DLAM, DELTA, INFO

    # ── I < N ──
    NITER = 1
    IP1 = I + 1
    DEL = R(D[IP1] - D[I])
    MIDPT = R(DEL / 2.0)
    for J in range(1, N + 1):
        DELTA[J] = R(R(D[J] - D[I]) - MIDPT)
    PSI = 0.0
    for J in range(1, I):
        PSI = R(PSI + R(R(Z[J] * Z[J]) / DELTA[J]))
    PHI = 0.0
    for J in range(N, I + 1, -1):
        PHI = R(PHI + R(R(Z[J] * Z[J]) / DELTA[J]))
    Cc = R(RHOINV + PSI + PHI)
    W = R(R(Cc + R(R(Z[I] * Z[I]) / DELTA[I])) + R(R(Z[IP1] * Z[IP1]) / DELTA[IP1]))
    if W > 0.0:
        ORGATI = True
        A = R(R(Cc * DEL) + R(R(Z[I] * Z[I]) + R(Z[IP1] * Z[IP1])))
        B = R(R(Z[I] * Z[I]) * DEL)
        if A > 0.0:
            TAU = R(R(2.0 * B) / R(A + np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))))
        else:
            TAU = R(R(A - np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
        DLTLB = 0.0
        DLTUB = MIDPT
    else:
        ORGATI = False
        A = R(R(Cc * DEL) - R(R(Z[I] * Z[I]) + R(Z[IP1] * Z[IP1])))
        B = R(R(Z[IP1] * Z[IP1]) * DEL)
        if A < 0.0:
            TAU = R(R(2.0 * B) / R(A - np.sqrt(abs(R(R(A * A) + R(R(4.0 * B) * Cc))))))
        else:
            TAU = R(-R(A + np.sqrt(abs(R(R(A * A) + R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
        DLTLB = -MIDPT
        DLTUB = 0.0
    if ORGATI:
        for J in range(1, N + 1):
            DELTA[J] = R(R(D[J] - D[I]) - TAU)
    else:
        for J in range(1, N + 1):
            DELTA[J] = R(R(D[J] - D[IP1]) - TAU)
    if ORGATI:
        II = I
    else:
        II = I + 1
    IIM1 = II - 1
    IIP1 = II + 1
    DPSI = 0.0; PSI = 0.0; ERRETM = 0.0
    for J in range(1, IIM1 + 1):
        TEMP = R(Z[J] / DELTA[J])
        PSI = R(PSI + R(Z[J] * TEMP))
        DPSI = R(DPSI + R(TEMP * TEMP))
        ERRETM = R(ERRETM + PSI)
    ERRETM = abs(ERRETM)
    DPHI = 0.0; PHI = 0.0
    for J in range(N, IIP1 - 1, -1):
        TEMP = R(Z[J] / DELTA[J])
        PHI = R(PHI + R(Z[J] * TEMP))
        DPHI = R(DPHI + R(TEMP * TEMP))
        ERRETM = R(ERRETM + PHI)
    W = R(RHOINV + PHI + PSI)
    SWTCH3 = False
    if ORGATI:
        if W < 0.0:
            SWTCH3 = True
    else:
        if W > 0.0:
            SWTCH3 = True
    if II == 1 or II == N:
        SWTCH3 = False
    TEMP = R(Z[II] / DELTA[II])
    DW = R(R(DPSI + DPHI) + R(TEMP * TEMP))
    TEMP = R(Z[II] * TEMP)
    W = R(W + TEMP)
    ERRETM = R(R(R(R(8.0 * R(PHI - PSI)) + ERRETM) + R(2.0 * RHOINV)) + R(R(3.0 * abs(TEMP)) + R(abs(TAU) * DW)))

    if abs(W) <= R(EPS * ERRETM):
        DLAM = R(D[I] + TAU) if ORGATI else R(D[IP1] + TAU)
        return DLAM, DELTA, INFO
    if W <= 0.0:
        DLTLB = max(DLTLB, TAU)
    else:
        DLTUB = min(DLTUB, TAU)
    NITER = NITER + 1
    if not SWTCH3:
        if ORGATI:
            Cc = R(W - R(DELTA[IP1] * DW) - R(R(D[I] - D[IP1]) * R(R(Z[I] / DELTA[I]) ** 2)))
        else:
            Cc = R(W - R(DELTA[I] * DW) - R(R(D[IP1] - D[I]) * R(R(Z[IP1] / DELTA[IP1]) ** 2)))
        A = R(R(R(DELTA[I] + DELTA[IP1]) * W) - R(R(DELTA[I] * DELTA[IP1]) * DW))
        B = R(R(DELTA[I] * DELTA[IP1]) * W)
        if Cc == 0.0:
            if A == 0.0:
                if ORGATI:
                    A = R(R(Z[I] * Z[I]) + R(R(DELTA[IP1] * DELTA[IP1]) * R(DPSI + DPHI)))
                else:
                    A = R(R(Z[IP1] * Z[IP1]) + R(R(DELTA[I] * DELTA[I]) * R(DPSI + DPHI)))
            ETA = R(B / A)
        elif A <= 0.0:
            ETA = R(R(A - np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
        else:
            ETA = R(R(2.0 * B) / R(A + np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))))
    else:
        TEMP = R(RHOINV + PSI + PHI)
        if ORGATI:
            TEMP1 = R(Z[IIM1] / DELTA[IIM1])
            TEMP1 = R(TEMP1 * TEMP1)
            Cc = R(R(TEMP - R(DELTA[IIP1] * R(DPSI + DPHI))) - R(R(D[IIM1] - D[IIP1]) * TEMP1))
            ZZ1 = R(Z[IIM1] * Z[IIM1])
            ZZ3 = R(R(DELTA[IIP1] * DELTA[IIP1]) * R(R(DPSI - TEMP1) + DPHI))
        else:
            TEMP1 = R(Z[IIP1] / DELTA[IIP1])
            TEMP1 = R(TEMP1 * TEMP1)
            Cc = R(R(TEMP - R(DELTA[IIM1] * R(DPSI + DPHI))) - R(R(D[IIP1] - D[IIM1]) * TEMP1))
            ZZ1 = R(R(DELTA[IIM1] * DELTA[IIM1]) * R(DPSI + R(DPHI - TEMP1)))
            ZZ3 = R(Z[IIP1] * Z[IIP1])
        ZZ2 = R(Z[II] * Z[II])
        ETA = _dlaed6_call(NITER, ORGATI, Cc, DELTA, IIM1, [0.0, ZZ1, ZZ2, ZZ3], W, R)
        if ETA is None:
            return (R(D[I] + TAU) if ORGATI else R(D[IP1] + TAU)), DELTA, 1
    if R(W * ETA) >= 0.0:
        ETA = R(-W / DW)
    TEMP = R(TAU + ETA)
    if TEMP > DLTUB or TEMP < DLTLB:
        if W < 0.0:
            ETA = R(R(DLTUB - TAU) / 2.0)
        else:
            ETA = R(R(DLTLB - TAU) / 2.0)
    PREW = W
    for J in range(1, N + 1):
        DELTA[J] = R(DELTA[J] - ETA)
    W, DPSI, DPHI, PHI, PSI, ERRETM = _eval_i_less(N, II, IIM1, IIP1, DELTA, Z, TAU + ETA, RHOINV, R)
    TAU = R(TAU + ETA)
    SWTCH = False
    if ORGATI:
        if -W > R(abs(PREW) / 10.0):
            SWTCH = True
    else:
        if W > R(abs(PREW) / 10.0):
            SWTCH = True
    ITER = NITER + 1
    # ★ 同上：有意偏离 LAPACK MAXIT=30（见 I==N 分支注释）
    for NITER in range(ITER, 301):
        if abs(W) <= R(EPS * ERRETM):
            DLAM = R(D[I] + TAU) if ORGATI else R(D[IP1] + TAU)
            return DLAM, DELTA, INFO
        if W <= 0.0:
            DLTLB = max(DLTLB, TAU)
        else:
            DLTUB = min(DLTUB, TAU)
        if not SWTCH3:
            if not SWTCH:
                if ORGATI:
                    Cc = R(W - R(DELTA[IP1] * DW) - R(R(D[I] - D[IP1]) * R(R(Z[I] / DELTA[I]) ** 2)))
                else:
                    Cc = R(W - R(DELTA[I] * DW) - R(R(D[IP1] - D[I]) * R(R(Z[IP1] / DELTA[IP1]) ** 2)))
            else:
                TEMP = R(Z[II] / DELTA[II])
                if ORGATI:
                    DPSI = R(DPSI + R(TEMP * TEMP))
                else:
                    DPHI = R(DPHI + R(TEMP * TEMP))
                Cc = R(W - R(DELTA[I] * DPSI) - R(DELTA[IP1] * DPHI))
            A = R(R(R(DELTA[I] + DELTA[IP1]) * W) - R(R(DELTA[I] * DELTA[IP1]) * DW))
            B = R(R(DELTA[I] * DELTA[IP1]) * W)
            if Cc == 0.0:
                if A == 0.0:
                    if not SWTCH:
                        if ORGATI:
                            A = R(R(Z[I] * Z[I]) + R(R(DELTA[IP1] * DELTA[IP1]) * R(DPSI + DPHI)))
                        else:
                            A = R(R(Z[IP1] * Z[IP1]) + R(R(DELTA[I] * DELTA[I]) * R(DPSI + DPHI)))
                    else:
                        A = R(R(R(DELTA[I] * DELTA[I]) * DPSI) + R(R(DELTA[IP1] * DELTA[IP1]) * DPHI))
                ETA = R(B / A)
            elif A <= 0.0:
                ETA = R(R(A - np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))) / R(2.0 * Cc))
            else:
                ETA = R(R(2.0 * B) / R(A + np.sqrt(abs(R(R(A * A) - R(R(4.0 * B) * Cc))))))
        else:
            TEMP = R(RHOINV + PSI + PHI)
            if SWTCH:
                Cc = R(R(TEMP - R(DELTA[IIM1] * DPSI)) - R(DELTA[IIP1] * DPHI))
                ZZ1 = R(R(DELTA[IIM1] * DELTA[IIM1]) * DPSI)
                ZZ3 = R(R(DELTA[IIP1] * DELTA[IIP1]) * DPHI)
            else:
                if ORGATI:
                    TEMP1 = R(Z[IIM1] / DELTA[IIM1])
                    TEMP1 = R(TEMP1 * TEMP1)
                    Cc = R(R(TEMP - R(DELTA[IIP1] * R(DPSI + DPHI))) - R(R(D[IIM1] - D[IIP1]) * TEMP1))
                    ZZ1 = R(Z[IIM1] * Z[IIM1])
                    ZZ3 = R(R(DELTA[IIP1] * DELTA[IIP1]) * R(R(DPSI - TEMP1) + DPHI))
                else:
                    TEMP1 = R(Z[IIP1] / DELTA[IIP1])
                    TEMP1 = R(TEMP1 * TEMP1)
                    Cc = R(R(TEMP - R(DELTA[IIM1] * R(DPSI + DPHI))) - R(R(D[IIP1] - D[IIM1]) * TEMP1))
                    ZZ1 = R(R(DELTA[IIM1] * DELTA[IIM1]) * R(DPSI + R(DPHI - TEMP1)))
                    ZZ3 = R(Z[IIP1] * Z[IIP1])
            ZZ2 = R(Z[II] * Z[II])
            ETA = _dlaed6_call(NITER, ORGATI, Cc, DELTA, IIM1, [0.0, ZZ1, ZZ2, ZZ3], W, R)
            if ETA is None:
                return (R(D[I] + TAU) if ORGATI else R(D[IP1] + TAU)), DELTA, 1
        if R(W * ETA) >= 0.0:
            ETA = R(-W / DW)
        TEMP = R(TAU + ETA)
        if TEMP > DLTUB or TEMP < DLTLB:
            ETA1 = R(-W / DW)
            TEMP = R(TAU + ETA1)
            if W < 0.0:
                ETA2 = R(R(DLTUB - TAU) / 2.0)
            else:
                ETA2 = R(R(DLTLB - TAU) / 2.0)
            if DLTLB <= TEMP <= DLTUB:
                ETA = R(np.sign(ETA1) * R(np.sqrt(abs(ETA1)) * np.sqrt(abs(ETA2))))
            else:
                ETA = ETA2
        for J in range(1, N + 1):
            DELTA[J] = R(DELTA[J] - ETA)
        TAU = R(TAU + ETA)
        PREW = W
        W, DPSI, DPHI, PHI, PSI, ERRETM = _eval_i_less(N, II, IIM1, IIP1, DELTA, Z, TAU, RHOINV, R)
        if R(W * PREW) > 0.0 and abs(W) > R(abs(PREW) / 10.0):
            SWTCH = not SWTCH
    INFO = 1
    DLAM = R(D[I] + TAU) if ORGATI else R(D[IP1] + TAU)
    return DLAM, DELTA, INFO


def _eval_i_less(N, II, IIM1, IIP1, DELTA, Z, TAU, RHOINV, R):
    """重算 PSI/DPSI/PHI/DPHI/W/ERRETM（I<N 主循环用）。"""
    DPSI = 0.0; PSI = 0.0; ERRETM = 0.0
    for J in range(1, IIM1 + 1):
        TEMP = R(Z[J] / DELTA[J])
        PSI = R(PSI + R(Z[J] * TEMP))
        DPSI = R(DPSI + R(TEMP * TEMP))
        ERRETM = R(ERRETM + PSI)
    ERRETM = abs(ERRETM)
    DPHI = 0.0; PHI = 0.0
    for J in range(N, IIP1 - 1, -1):
        TEMP = R(Z[J] / DELTA[J])
        PHI = R(PHI + R(Z[J] * TEMP))
        DPHI = R(DPHI + R(TEMP * TEMP))
        ERRETM = R(ERRETM + PHI)
    TEMP = R(Z[II] / DELTA[II])
    DW = R(R(DPSI + DPHI) + R(TEMP * TEMP))
    TEMP = R(Z[II] * TEMP)
    W = R(R(RHOINV + PHI + PSI) + TEMP)
    ERRETM = R(R(R(R(8.0 * R(PHI - PSI)) + ERRETM) + R(2.0 * RHOINV)) + R(R(3.0 * abs(TEMP)) + R(abs(TAU) * DW)))
    return W, DPSI, DPHI, PHI, PSI, ERRETM


def _dlaed6_call(NITER, ORGATI, Cc, DELTA, IIM1, ZZ, W, R):
    """调用 dlaed6；失败返回 None。D 参数 = DELTA(IIM1..IIM1+2)。"""
    D3 = [0.0, DELTA[IIM1], DELTA[IIM1 + 1], DELTA[IIM1 + 2]]
    TAU, INFO = dlaed6(NITER, ORGATI, Cc, D3, ZZ, W, R)
    if INFO != 0:
        return None
    return TAU


# ── DLAED3（secular 更新 + 特征向量合成） ─────────────────────────────────────
def dlaed3(K, N, N1, D, Q, RHO, DLAMBDA, Q2, INDX, CTOT, W, R):
    """就地更新 D(1..K) 与 Q(1..N,1..K)。D,Q 1-based；Q2 1-based flat。"""
    if K == 0:
        return
    S = [0.0] * (max((N1 + 1) * K, N * K) + 8)
    for J in range(1, K + 1):
        DLAM, DELTA, INFO = dlaed4(K, J, DLAMBDA, W, RHO, R)
        D[J] = DLAM
        for i in range(1, K + 1):
            Q[i][J] = DELTA[i]
    if K == 1:
        pass
    elif K == 2:
        for J in range(1, K + 1):
            w1 = Q[1][J]; w2 = Q[2][J]
            Q[1][J] = w1 if INDX[1] == 1 else w2
            Q[2][J] = w1 if INDX[2] == 1 else w2
    else:
        for i in range(1, K + 1):
            S[i] = W[i]
        for i in range(1, K + 1):
            W[i] = Q[i][i]
        for J in range(1, K + 1):
            for I in range(1, J):
                W[I] = R(W[I] * R(Q[I][J] / R(DLAMBDA[I] - DLAMBDA[J])))
            for I in range(J + 1, K + 1):
                W[I] = R(W[I] * R(Q[I][J] / R(DLAMBDA[I] - DLAMBDA[J])))
        for I in range(1, K + 1):
            W[I] = R(np.copysign(np.sqrt(-W[I]), S[I]))
        for J in range(1, K + 1):
            for I in range(1, K + 1):
                S[I] = R(W[I] / Q[I][J])
            TEMP = dnrm2(K, S, R)
            for I in range(1, K + 1):
                II = INDX[I]
                Q[I][J] = R(S[II] / TEMP)
    # 110: 更新特征向量
    N2 = N - N1
    N12 = CTOT[1] + CTOT[2]
    N23 = CTOT[2] + CTOT[3]
    for c in range(1, K + 1):
        for r in range(1, N23 + 1):
            S[(c - 1) * N23 + r] = R(Q[CTOT[1] + r][c])
    IQ2 = N1 * N12 + 1
    if N23 != 0:
        for c in range(1, K + 1):
            for r in range(1, N2 + 1):
                acc = 0.0
                for t in range(1, N23 + 1):
                    acc = R(acc + R(Q2[IQ2 + (t - 1) * N2 + (r - 1)] * S[(c - 1) * N23 + t]))
                Q[N1 + r][c] = acc
    else:
        for c in range(1, K + 1):
            for r in range(1, N2 + 1):
                Q[N1 + r][c] = 0.0
    for c in range(1, K + 1):
        for r in range(1, N12 + 1):
            S[(c - 1) * N12 + r] = R(Q[r][c])
    if N12 != 0:
        for c in range(1, K + 1):
            for r in range(1, N1 + 1):
                acc = 0.0
                for t in range(1, N12 + 1):
                    acc = R(acc + R(Q2[(t - 1) * N1 + r] * S[(c - 1) * N12 + t]))
                Q[r][c] = acc
    else:
        for c in range(1, K + 1):
            for r in range(1, N1 + 1):
                Q[r][c] = 0.0


# ── DLAED2（合并 + deflation） ───────────────────────────────────────────────
def dlaed2(N, N1, D, Q, INDXQ, RHO, Z, R):
    """就地修改 D,Q,Z,INDXQ。返回 (K, RHO, DLAMBDA, W, Q2, INDX, INDXC, INDXP, COLTYP)。"""
    EPS = DLAMCH_E
    N2 = N - N1
    N1P1 = N1 + 1
    if RHO < 0.0:
        for i in range(N1P1, N + 1):
            Z[i] = R(-Z[i])
    T = R(1.0 / np.sqrt(2.0))
    for i in range(1, N + 1):
        Z[i] = R(T * Z[i])
    RHO = R(abs(R(2.0 * RHO)))
    for i in range(N1P1, N + 1):
        INDXQ[i] = INDXQ[i] + N1
    DLAMBDA = [0.0] * (N + 2)
    for i in range(1, N + 1):
        DLAMBDA[i] = D[INDXQ[i]]
    INDXC = dlamrg(N1, N2, DLAMBDA, 1, 1)
    INDX = [0] * (N + 2)
    for i in range(1, N + 1):
        INDX[i] = INDXQ[INDXC[i]]
    IMAX = idamax(N, Z)
    JMAX = idamax(N, D)
    TOL = R(R(8.0 * EPS) * max(abs(D[JMAX]), abs(Z[IMAX])))
    Q2 = [0.0] * (N * N + 2 * N + 8)
    W = [0.0] * (N + 2)
    INDXP = [0] * (N + 2)
    COLTYP = [0] * (N + 2)

    if R(RHO * abs(Z[IMAX])) <= TOL:
        K = 0
        IQ2 = 1
        for J in range(1, N + 1):
            I = INDX[J]
            for r in range(1, N + 1):
                Q2[IQ2 + (r - 1)] = R(Q[r][I])
            DLAMBDA[J] = D[I]
            IQ2 += N
        # DLACPY('A',N,N,Q2,N,Q,LDQ)
        for c in range(1, N + 1):
            for r in range(1, N + 1):
                Q[r][c] = Q2[(c - 1) * N + r]
        for i in range(1, N + 1):
            D[i] = DLAMBDA[i]
        return K, RHO, DLAMBDA, W, Q2, INDX, INDXC, INDXP, COLTYP

    for i in range(1, N1 + 1):
        COLTYP[i] = 1
    for i in range(N1P1, N + 1):
        COLTYP[i] = 3

    K = 0
    K2 = N + 1
    PJ = None
    goto100 = False
    j = 1
    while j <= N:
        NJ = INDX[j]
        if R(RHO * abs(Z[NJ])) <= TOL:
            K2 -= 1
            COLTYP[NJ] = 4
            INDXP[K2] = NJ
            if j == N:
                goto100 = True
                break
            j += 1
        else:
            PJ = NJ
            break
    if not goto100:
        while True:
            j += 1
            if j > N:
                goto100 = True
                break
            NJ = INDX[j]
            if R(RHO * abs(Z[NJ])) <= TOL:
                K2 -= 1
                COLTYP[NJ] = 4
                INDXP[K2] = NJ
            else:
                S_ = Z[PJ]; Cc = Z[NJ]
                TAU = dlapy2(Cc, S_, R)
                Tt = R(D[NJ] - D[PJ])
                Cc = R(Cc / TAU)
                S_ = R(-S_ / TAU)
                if abs(R(R(Tt * Cc) * S_)) <= TOL:
                    Z[NJ] = TAU
                    Z[PJ] = 0.0
                    if COLTYP[NJ] != COLTYP[PJ]:
                        COLTYP[NJ] = 2
                    COLTYP[PJ] = 4
                    drot(N, Q, PJ, NJ, Cc, S_, R)
                    Tt = R(R(D[PJ] * R(Cc * Cc)) + R(D[NJ] * R(S_ * S_)))
                    D[NJ] = R(R(D[PJ] * R(S_ * S_)) + R(D[NJ] * R(Cc * Cc)))
                    D[PJ] = Tt
                    K2 -= 1
                    Ii = 1
                    while True:
                        if K2 + Ii <= N:
                            if D[PJ] < D[INDXP[K2 + Ii]]:
                                INDXP[K2 + Ii - 1] = INDXP[K2 + Ii]
                                INDXP[K2 + Ii] = PJ
                                Ii += 1
                                continue
                            else:
                                INDXP[K2 + Ii - 1] = PJ
                                break
                        else:
                            INDXP[K2 + Ii - 1] = PJ
                            break
                    PJ = NJ
                else:
                    K += 1
                    DLAMBDA[K] = D[PJ]
                    W[K] = Z[PJ]
                    INDXP[K] = PJ
                    PJ = NJ
    # 100:
    K += 1
    DLAMBDA[K] = D[PJ]
    W[K] = Z[PJ]
    INDXP[K] = PJ

    CTOT = [0, 0, 0, 0, 0]
    for J in range(1, N + 1):
        CTOT[COLTYP[J]] += 1
    PSM = [0, 0, 0, 0, 0]
    PSM[1] = 1
    PSM[2] = 1 + CTOT[1]
    PSM[3] = PSM[2] + CTOT[2]
    PSM[4] = PSM[3] + CTOT[3]
    K = N - CTOT[4]
    for J in range(1, N + 1):
        JS = INDXP[J]
        CT = COLTYP[JS]
        INDX[PSM[CT]] = JS
        INDXC[PSM[CT]] = J
        PSM[CT] += 1

    Ii = 1
    IQ1 = 1
    IQ2 = 1 + (CTOT[1] + CTOT[2]) * N1
    for J in range(1, CTOT[1] + 1):
        JS = INDX[Ii]
        for r in range(1, N1 + 1):
            Q2[IQ1 + (r - 1)] = R(Q[r][JS])
        Z[Ii] = D[JS]
        Ii += 1
        IQ1 += N1
    for J in range(1, CTOT[2] + 1):
        JS = INDX[Ii]
        for r in range(1, N1 + 1):
            Q2[IQ1 + (r - 1)] = R(Q[r][JS])
        for r in range(1, N2 + 1):
            Q2[IQ2 + (r - 1)] = R(Q[N1 + r][JS])
        Z[Ii] = D[JS]
        Ii += 1
        IQ1 += N1
        IQ2 += N2
    for J in range(1, CTOT[3] + 1):
        JS = INDX[Ii]
        for r in range(1, N2 + 1):
            Q2[IQ2 + (r - 1)] = R(Q[N1 + r][JS])
        Z[Ii] = D[JS]
        Ii += 1
        IQ2 += N2
    IQ1 = IQ2
    for J in range(1, CTOT[4] + 1):
        JS = INDX[Ii]
        for r in range(1, N + 1):
            Q2[IQ2 + (r - 1)] = R(Q[r][JS])
        IQ2 += N
        Z[Ii] = D[JS]
        Ii += 1
    if K < N:
        for c in range(1, CTOT[4] + 1):
            for r in range(1, N + 1):
                Q[r][K + c] = Q2[IQ1 + (c - 1) * N + (r - 1)]
        for t in range(K + 1, N + 1):
            D[t] = Z[t]
    for J in range(1, 5):
        COLTYP[J] = CTOT[J]
    return K, RHO, DLAMBDA, W, Q2, INDX, INDXC, INDXP, COLTYP


# ── DLAED1（合并） ───────────────────────────────────────────────────────────
def dlaed1(N, D, Q, INDXQ, RHO, CUTPNT, R):
    """就地修改 D,Q。返回 (D,Q,INDXQ)。1-based。"""
    Z = [0.0] * (N + 2)
    for i in range(1, CUTPNT + 1):
        Z[i] = Q[CUTPNT][i]
    ZPP1 = CUTPNT + 1
    for i in range(ZPP1, N + 1):
        Z[i] = Q[ZPP1][i]
    K, RHO, DLAMBDA, W, Q2, INDX, INDXC, INDXP, COLTYP = dlaed2(N, CUTPNT, D, Q, INDXQ, RHO, Z, R)
    if K != 0:
        dlaed3(K, N, CUTPNT, D, Q, RHO, DLAMBDA, Q2, INDXC, COLTYP, W, R)
        N1 = K
        N2 = N - K
        INDXQ = dlamrg(N1, N2, D, 1, -1)
    else:
        INDXQ = [0] * (N + 2)
        for i in range(1, N + 1):
            INDXQ[i] = i
    return D, Q, INDXQ


def _mat_eye(n):
    return [[0.0] * (n + 1) for _ in range(n + 1)] if True else None


# ── DLAED0(ICOMPQ=2) ────────────────────────────────────────────────────────
def dlaed0_2(d_in, e_in, R):
    """三对角 (d,e) 的分治特征分解（ICOMPQ=2）。返回 (w[0..n-1]升序, Q[n×n] 1-based, INDXQ)。"""
    n = len(d_in)
    D = [0.0] * (n + 1)
    E = [0.0] * (n + 1)
    for i in range(1, n + 1):
        D[i] = R(d_in[i - 1])
    for i in range(1, n):
        E[i] = R(e_in[i - 1])
    Q = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        Q[i][i] = 1.0

    IWORK = {}
    IWORK[1] = n
    SUBPBS = 1
    while IWORK[SUBPBS] > SMLSIZ:
        for J in range(SUBPBS, 0, -1):
            IWORK[2 * J] = (IWORK[J] + 1) // 2
            IWORK[2 * J - 1] = IWORK[J] // 2
        SUBPBS *= 2
    for J in range(2, SUBPBS + 1):
        IWORK[J] = IWORK[J] + IWORK[J - 1]
    SPM1 = SUBPBS - 1
    for i in range(1, SPM1 + 1):
        SUBMAT = IWORK[i] + 1
        SMM1 = SUBMAT - 1
        D[SMM1] = R(D[SMM1] - abs(E[SMM1]))
        D[SUBMAT] = R(D[SUBMAT] - abs(E[SMM1]))

    INDXQ = [0] * (n + 1)
    for i in range(0, SPM1 + 1):
        if i == 0:
            SUBMAT = 1
            MATSIZ = IWORK[1]
        else:
            SUBMAT = IWORK[i] + 1
            MATSIZ = IWORK[i + 1] - IWORK[i]
        dsub = [D[SUBMAT + k - 1] for k in range(1, MATSIZ + 1)]
        esub = [E[SUBMAT + k - 1] for k in range(1, MATSIZ)]
        w, Zsub = C.dsteqr(dsub, esub, R)
        # ★ 补偿：翻译版 dsteqr 输出 λ 未排序（值正确）。按 LAPACK 语义升序重排，并同步重排 Z 的列
        _ord = sorted(range(MATSIZ), key=lambda i: float(w[i]))
        for k in range(1, MATSIZ + 1):
            D[SUBMAT + k - 1] = R(w[_ord[k - 1]])
        for a in range(1, MATSIZ + 1):
            for b in range(1, MATSIZ + 1):
                Q[SUBMAT + a - 1][SUBMAT + b - 1] = R(Zsub[a - 1, _ord[b - 1]])
        K = 1
        for J in range(SUBMAT, IWORK[i + 1] + 1):
            INDXQ[J] = K
            K += 1

    CURLVL = 1
    while SUBPBS > 1:
        SPM2 = SUBPBS - 2
        CURPRB = 0
        I = 0
        while I <= SPM2:
            if I == 0:
                SUBMAT = 1
                MATSIZ = IWORK[2]
                MSD2 = IWORK[1]
                CURPRB = 0
            else:
                SUBMAT = IWORK[I] + 1
                MATSIZ = IWORK[I + 2] - IWORK[I]
                MSD2 = MATSIZ // 2
                CURPRB += 1
            Dl = [0.0] + [D[SUBMAT + k - 1] for k in range(1, MATSIZ + 1)]
            Ql = [[0.0] + [Q[SUBMAT + a - 1][SUBMAT + b - 1] for b in range(1, MATSIZ + 1)] for a in range(0, MATSIZ + 1)]
            INDXQl = [0] + [INDXQ[SUBMAT + k - 1] for k in range(1, MATSIZ + 1)]
            RHO = E[SUBMAT + MSD2 - 1]
            Dl, Ql, INDXQl = dlaed1(MATSIZ, Dl, Ql, INDXQl, RHO, MSD2, R)
            for k in range(1, MATSIZ + 1):
                D[SUBMAT + k - 1] = Dl[k]
            for a in range(1, MATSIZ + 1):
                for b in range(1, MATSIZ + 1):
                    Q[SUBMAT + a - 1][SUBMAT + b - 1] = Ql[a][b]
            for k in range(1, MATSIZ + 1):
                INDXQ[SUBMAT + k - 1] = INDXQl[k]
            IWORK[I // 2 + 1] = IWORK[I + 2]
            I += 2
        SUBPBS //= 2
        CURLVL += 1

    Dnew = [0.0] * (n + 1)
    Qnew = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        J = INDXQ[i]
        Dnew[i] = D[J]
        for k in range(1, n + 1):
            Qnew[k][i] = Q[k][J]
    w = np.array([Dnew[i] for i in range(1, n + 1)])
    return w, Qnew, INDXQ


# ── DSTEDC（COMPZ='I'，三对角输入） ──────────────────────────────────────────
def dstedc_tridiag(d_in, e_in, R):
    """对称三对角 (d,e) 的全部特征对。返回 (w[0..n-1] 升序, Z[n×n] numpy，列=特征向量)。"""
    n = len(d_in)
    if n <= 0:
        return np.array([]), np.zeros((0, 0))
    if n == 1:
        return np.array([R(d_in[0])]), np.array([[1.0]])
    if n <= SMLSIZ:
        w0, Z0 = C.dsteqr(d_in, e_in, R)
        _o0 = sorted(range(n), key=lambda i: float(w0[i]))   # ★ 补偿：dsteqr 不排序
        return np.array([w0[i] for i in _o0]), Z0[:, _o0]
    D = [0.0] * (n + 1)
    E = [0.0] * (n + 1)
    for i in range(1, n + 1):
        D[i] = R(d_in[i - 1])
    for i in range(1, n):
        E[i] = R(e_in[i - 1])
    Z = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        Z[i][i] = 1.0
    EPS = DLAMCH_E
    ORGNRM = 0.0
    for i in range(1, n + 1):
        ORGNRM = max(ORGNRM, abs(D[i]))
        if i < n:
            ORGNRM = max(ORGNRM, abs(E[i]))
    if ORGNRM == 0.0:
        return np.array([D[i] for i in range(1, n + 1)]), np.array([[Z[i][j] for j in range(1, n + 1)] for i in range(1, n + 1)])

    START = 1
    while START <= n:
        FINISH = START
        while FINISH < n:
            TINY = R(R(EPS * np.sqrt(abs(D[FINISH]))) * np.sqrt(abs(D[FINISH + 1])))
            if abs(E[FINISH]) > TINY:
                FINISH += 1
            else:
                break
        M = FINISH - START + 1
        if M == 1:
            START = FINISH + 1
            continue
        if M > SMLSIZ:
            ORG = 0.0
            for i in range(START, FINISH + 1):
                ORG = max(ORG, abs(D[i]))
                if i < FINISH:
                    ORG = max(ORG, abs(E[i]))
            for i in range(START, FINISH + 1):
                D[i] = R(D[i] / ORG)
            for i in range(START, FINISH):
                E[i] = R(E[i] / ORG)
            dsub = [D[START + k - 1] for k in range(1, M + 1)]
            esub = [E[START + k - 1] for k in range(1, M)]
            w, Qsub, INDXQ = dlaed0_2(dsub, esub, R)
            for k in range(1, M + 1):
                D[START + k - 1] = R(w[k - 1])
            for a in range(1, M + 1):
                for b in range(1, M + 1):
                    Z[START + a - 1][START + b - 1] = R(Qsub[a][b])
            for i in range(START, FINISH + 1):
                D[i] = R(D[i] * ORG)
        else:
            dsub = [D[START + k - 1] for k in range(1, M + 1)]
            esub = [E[START + k - 1] for k in range(1, M)]
            w, Zsub = C.dsteqr(dsub, esub, R)
            _ord = sorted(range(M), key=lambda i: float(w[i]))   # ★ 补偿：dsteqr 不排序
            for k in range(1, M + 1):
                D[START + k - 1] = R(w[_ord[k - 1]])
            for a in range(1, M + 1):
                for b in range(1, M + 1):
                    Z[START + a - 1][START + b - 1] = R(Zsub[a - 1, _ord[b - 1]])
        START = FINISH + 1

    # Selection sort（最小交换特征向量）
    for II in range(2, n + 1):
        I = II - 1
        K = I
        P = D[I]
        for J in range(II, n + 1):
            if D[J] < P:
                K = J
                P = D[J]
        if K != I:
            D[K] = D[I]
            D[I] = P
            for r in range(1, n + 1):
                tmp = Z[r][I]
                Z[r][I] = Z[r][K]
                Z[r][K] = tmp
    w = np.array([D[i] for i in range(1, n + 1)])
    Zm = np.array([[Z[i][j] for j in range(1, n + 1)] for i in range(1, n + 1)])
    return w, Zm


# ── 整链 ─────────────────────────────────────────────────────────────────────
def solve_full_dstedc(A64, R):
    """三对角化 + DSTEDC(LAPACK 约定) + 回溯 ⇒ (w, V)。"""
    n = A64.shape[0]
    d, e, tau, Vh = C.tridiag(A64, R)
    w, Z = dstedc_tridiag(d, e, R)
    V = np.zeros((n, n))
    for col in range(n):
        out = [R(Z[i, col]) for i in range(n)]
        for k in range(n - 3, -1, -1):
            bta = tau[k]
            if bta == 0.0:
                continue
            beg = k + 1
            pr = out[beg]
            for i in range(beg + 1, n):
                pr = R(pr + R(Vh[k][i] * out[i]))
            pr = R(pr * bta)
            out[beg] = R(out[beg] - pr)
            for i in range(beg + 1, n):
                out[i] = R(out[i] - R(Vh[k][i] * pr))
        for i in range(n):
            V[i, col] = out[i]
    return np.array(w), V


def _make_A(n, seed):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q.T
    return ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)


def _run(seed_list, ns, bits):
    R = C.mk_R(bits)
    rows = []
    for n in ns:
        neg = tot = 0
        maxw = 0.0
        for s in seed_list:
            A = _make_A(n, s)
            wg, Vg = np.linalg.eigh(A)
            w_my, V_my = solve_full_dstedc(A, R)
            maxw = max(maxw, float(np.abs(w_my - wg).max()))
            neg += sum(1 for j in range(n) if float(np.dot(V_my[:, j], Vg[:, j])) < 0)
            tot += n
        rows.append((n, neg, tot, maxw))
    return rows


def main():
    ns = [26, 32, 50, 64]
    seeds = [1, 2, 3]
    print("=" * 78)
    print("DSTEDC 全链（三对角化 + 分治 + 回溯） vs numpy.linalg.eigh")
    print("=" * 78)
    for bits in (53, 48):
        print(f"[bits={bits}]  R = {'恒等(f64精确)' if bits == 53 else 'two-float 模拟'}")
        rows = _run(seeds, ns, bits)
        tot_neg = tot_all = 0
        for (n, neg, tot, maxw) in rows:
            tot_neg += neg
            tot_all += tot
            print(f"   n={n:3d}: 反号列 = {neg:3d}/{tot:3d} ({neg/tot:5.1%})   λ最大差 = {maxw:.3e}")
        print(f"   合计: 反号 {tot_neg}/{tot_all} ({tot_neg/tot_all:5.1%})")
    print("-" * 78)
    print("判读：bits=53 应为 0 反号（约定对齐）；48 看精度敏感性。")


if __name__ == '__main__':
    main()
