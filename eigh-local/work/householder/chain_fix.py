#!/usr/bin/env python3
"""dsteqr_lapack.py — 官方 DSTEQR 的逐行忠实翻译（1-based），用于对齐 golden 符号

依据：Reference-LAPACK/SRC/dsteqr.f（2026-10-12 取源码）+ dlartg.f90 + dlaev2.f
与旧版（NR-tqli 结构）的四处关键差异：
  ① 分块：`L1` 出发找第一个满足 `|e(m)|² ≤ eps²|d(m)||d(m+1)| + safmin` 的 M ⇒ 块 [L1,M]；并置 `E(L1-1)=ZERO`
  ② 每块内**选择 QL 或 QR**：`IF |D(LEND)| < |D(L)| THEN 交换 L/LEND` ⇒ 从"对角元较小的一端"开始消
  ③ 收敛判据用上面的平方+d+1 形式（非 NR 吸收判据、非 THRESH）
  ④ **2×2 块直接调 DLAEV2**（不走 QL 迭代）——它有独立的符号约定
  ⑤ 旋转：内循环只保存 (C,-S)（QL）/ (C,+S)（QR），再由 DLASR 从右往左统一应用

判据：与 `scipy.linalg.eigh_tridiagonal(d,e,'stev')` 的 λ 差 < 1e-12 且 Z 逐列反号 = 0。
用法: /home/wzh/go/cannjudge/pyvenv/bin/python dsteqr_lapack.py
"""
import numpy as np
import scipy.linalg as sla


SGN_SS = -1.0     # 传给 dlasr 的 S：Ss[I] = SGN_SS * S_
SGN_ROT = 1.0     # dlasr 旋转符号


def mk_R(bits=53):
    drop = 52 - (bits - 1)
    if drop <= 0:
        return lambda x: float(x)
    mask = np.int64(-1) << np.int64(drop)
    def R(x):
        v = np.float64(x)
        if v == 0.0 or not np.isfinite(v):
            return float(v)
        return float((v.view(np.int64) & mask).view(np.float64))
    return R


def dlartg(f, g, R):
    """LAPACK 3.10+ DLARTG（正常量级分支）：C=|F|/d ≥0，R=SIGN(d,F)，S=G/R"""
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, float(np.sign(g)), abs(g)
    f1 = abs(f)
    d = R(np.sqrt(R(R(f * f) + R(g * g))))
    c = R(f1 / d)
    r = float(np.copysign(d, f))
    return c, R(g / r), r


def dlapy2(x, y, R):
    w = max(abs(x), abs(y)); z = min(abs(x), abs(y))
    if z == 0.0:
        return w
    return R(w * np.sqrt(R(1.0 + R((z / w) ** 2))))


def dlaev2(a, b, c, R):
    """LAPACK DLAEV2：返回 (RT1, RT2, CS1, SN1)；RT1=绝对值较大的特征值，(CS1,SN1)=其单位右特征向量"""
    SM = R(a + c); DF = R(a - c)
    ADF = abs(DF); TB = R(b + b); AB = abs(TB)
    if abs(a) > abs(c):
        ACMX, ACMN = a, c
    else:
        ACMX, ACMN = c, a
    if ADF > AB:
        RT = R(ADF * np.sqrt(R(1.0 + R((AB / ADF) ** 2))))
    elif ADF < AB:
        RT = R(AB * np.sqrt(R(1.0 + R((ADF / AB) ** 2))))
    else:
        RT = R(AB * np.sqrt(2.0))
    if SM < 0.0:
        RT1 = R(0.5 * (SM - RT)); SGN1 = -1
    elif SM > 0.0:
        RT1 = R(0.5 * (SM + RT)); SGN1 = 1
    else:
        RT1 = R(0.5 * RT); SGN1 = 1
    if SM != 0.0:
        RT2 = R(R(R(ACMX / RT1) * ACMN) - R(R(b / RT1) * b))
    else:
        RT2 = R(-0.5 * RT)
    if DF >= 0.0:
        CS = R(DF + RT); SGN2 = 1
    else:
        CS = R(DF - RT); SGN2 = -1
    ACS = abs(CS)
    if ACS > AB:
        CT = R(-TB / CS)
        SN1 = R(1.0 / np.sqrt(R(1.0 + R(CT * CT))))
        CS1 = R(CT * SN1)
    else:
        if AB == 0.0:
            CS1, SN1 = 1.0, 0.0
        else:
            TN = R(-CS / TB)
            CS1 = R(1.0 / np.sqrt(R(1.0 + R(TN * TN))))
            SN1 = R(TN * CS1)
    if SGN1 == SGN2:
        CS1, SN1 = R(-SN1), CS1          # 官方 dlaEv2 的交换（必须保留）
    return RT1, RT2, CS1, SN1


def dsteqr(d_in, e_in, R):
    """官方 DSTEQR（COMPZ='I'）逐行翻译；返回 (w, Z)（1-based 内部，输出 0-based）"""
    n = len(d_in)
    D = [0.0] * (n + 2)
    E = [0.0] * (n + 2)
    for i in range(1, n + 1):
        D[i] = R(d_in[i - 1])
    for i in range(1, n):
        E[i] = R(e_in[i - 1])
    Z = [[0.0] * (n + 2) for _ in range(n + 2)]
    for i in range(1, n + 1):
        Z[i][i] = 1.0

    EPS = np.finfo(np.float64).eps / 2.0
    EPS2 = R(EPS * EPS)
    SAFMIN = np.finfo(np.float64).tiny

    NMAXIT = n * 30
    JTOT = 0
    L1 = 1
    NM1 = n - 1

    while True:
        # ── 10 CONTINUE ──
        if L1 > n:
            break
        if L1 > 1:
            E[L1 - 1] = 0.0
        M = n
        if L1 <= NM1:
            for m in range(L1, NM1 + 1):
                TST = abs(E[m])
                if TST == 0.0:
                    M = m
                    break
                # ① 官方判据：|e| <= sqrt|d(m)|*sqrt|d(m+1)|*eps
                if TST <= R(R(np.sqrt(abs(D[m])) * np.sqrt(abs(D[m + 1]))) * EPS):
                    E[m] = 0.0
                    M = m
                    break
        # ── 30 CONTINUE ──
        L = L1
        LSV = L
        LEND = M
        LENDSV = LEND
        L1 = M + 1
        if LEND == L:
            continue                      # 1×1 块
        # (缩放 ANORM 分支省略：正常量级不触发)
        # ② 选 QL / QR
        if abs(D[LEND]) < abs(D[L]):
            LEND = LSV
            L = LENDSV
        if LEND > L:
            # ══ QL Iteration ══
            while True:
                # 40 CONTINUE：找小块
                M = LEND
                if L != LEND:
                    for m in range(L, LEND):
                        TST = R(abs(E[m]) ** 2)
                        if TST <= R(R(R(EPS2 * abs(D[m])) * abs(D[m + 1])) + SAFMIN):
                            M = m
                            break
                # 60 CONTINUE
                if M < LEND:
                    E[M] = 0.0
                P = D[L]
                if M == L:
                    D[L] = P                 # 80: Eigenvalue found
                    L += 1
                    if L <= LEND:
                        continue
                    break
                if M == L + 1:
                    RT1, RT2, C, S = dlaev2(D[L], E[L], D[L + 1], R)
                    Cp = [0.0] * (n + 2); Sp = [0.0] * (n + 2)
                    Cp[L] = C; Sp[L] = S
                    # DLASR('R','V','B', N, 2, ...) on Z(:, L..L+1)
                    dlasr(Z, L, 2, Cp, Sp, R, n, direct='B')
                    D[L] = RT1; D[L + 1] = RT2; E[L] = 0.0
                    L += 2
                    if L <= LEND:
                        continue
                    break
                if JTOT == NMAXIT:
                    break
                JTOT += 1
                # 形成 shift
                G = R(R(D[L + 1] - P) / R(2.0 * E[L]))
                RR = dlapy2(G, 1.0, R)
                G = R(D[M] - P + R(E[L] / R(G + np.copysign(RR, G))))
                S_ = 1.0; C_ = 1.0; P = 0.0
                Cs = [0.0] * (n + 2); Ss = [0.0] * (n + 2)
                for I in range(M - 1, L - 1, -1):
                    F = R(S_ * E[I]); B = R(C_ * E[I])
                    C_, S_, RR = dlartg(G, F, R)
                    if I != M - 1:
                        E[I + 1] = RR
                    G = R(D[I + 1] - P)
                    R2 = R(R(R(D[I] - G) * S_) + R(2.0 * R(C_ * B)))
                    P = R(S_ * R2)
                    D[I + 1] = R(G + P)
                    G = R(R(C_ * R2) - B)
                    Cs[I] = C_; Ss[I] = -S_          # QL: 官方存 -S
                # DLASR('R','V','B', N, MM, Cs, Ss, Z(:,L..M))
                dlasr(Z, L, M - L + 1, Cs, Ss, R, n, direct='B')
                D[L] = R(D[L] - P)
                E[L] = G
                # GO TO 40
        else:
            # ══ QR Iteration ══
            while True:
                # 90 CONTINUE
                M = LEND
                if L != LEND:
                    for m in range(L, LEND, -1):
                        TST = R(abs(E[m - 1]) ** 2)
                        if TST <= R(R(R(EPS2 * abs(D[m])) * abs(D[m - 1])) + SAFMIN):
                            M = m
                            break
                # 110 CONTINUE
                if M > LEND:
                    E[M - 1] = 0.0
                P = D[L]
                if M == L:
                    D[L] = P                          # 130
                    L -= 1
                    if L >= LEND:
                        continue
                    break
                if M == L - 1:
                    RT1, RT2, C, S = dlaev2(D[L - 1], E[L - 1], D[L], R)
                    Cp = [0.0] * (n + 2); Sp = [0.0] * (n + 2)
                    Cp[M] = C; Sp[M] = S
                    dlasr(Z, L - 1, 2, Cp, Sp, R, n, direct='F')
                    D[L - 1] = RT1; D[L] = RT2; E[L - 1] = 0.0
                    L -= 2
                    if L >= LEND:
                        continue
                    break
                if JTOT == NMAXIT:
                    break
                JTOT += 1
                G = R(R(D[L - 1] - P) / R(2.0 * E[L - 1]))
                RR = dlapy2(G, 1.0, R)
                G = R(D[M] - P + R(E[L - 1] / R(G + np.copysign(RR, G))))
                S_ = 1.0; C_ = 1.0; P = 0.0
                Cs = [0.0] * (n + 2); Ss = [0.0] * (n + 2)
                for I in range(M, L):
                    F = R(S_ * E[I]); B = R(C_ * E[I])
                    C_, S_, RR = dlartg(G, F, R)
                    if I != M:
                        E[I - 1] = RR
                    G = R(D[I] - P)
                    R2 = R(R(R(D[I + 1] - G) * S_) + R(2.0 * R(C_ * B)))
                    P = R(S_ * R2)
                    D[I] = R(G + P)
                    G = R(R(C_ * R2) - B)
                    Cs[I] = C_; Ss[I] = S_           # QR: 官方存 +S
                dlasr(Z, M, L - M + 1, Cs, Ss, R, n, direct='F')
                D[L] = R(D[L] - P)
                E[L - 1] = G
                # GO TO 90

    w = np.array([D[i] for i in range(1, n + 1)])
    Zm = np.array([[Z[i][j] for j in range(1, n + 1)] for i in range(1, n + 1)])
    return w, Zm


def dlasr(Z, l, mm, C, S, R, n, direct='B'):
    """LAPACK DLASR( 'R', 'V', direct, m=N, n=MM, C, S, A=Z(:, l..l+mm-1) )
    PIVOT='V': P(i) = [ C(i)  S(i) ; -S(i)  C(i) ]
    DIRECT='B': A := A * P(mm-2) * ... * P(0)   （从右往左）
    DIRECT='F': A := A * P(0) * P(1) * ...      （从左往右）
    """
    order = range(mm - 2, -1, -1) if direct == 'B' else range(0, mm - 1)
    for kk in order:
        i1 = l + kk
        i2 = i1 + 1
        c = C[i1]; sn = S[i1]
        for k in range(1, n + 1):
            a = Z[k][i1]; b = Z[k][i2]
            # LAPACK: SIDE='R' ⇒ A := A * P^T；P(i) = [c, s; -s, c]
            # ⇒ P(i)^T = [c, -s; s, c] ⇒ new_i = c*a - s*b ; new_i1 = s*a + c*b
            Z[k][i1] = R(R(c * a) + R(sn * b))
            Z[k][i2] = R(R(-sn * a) + R(c * b))


def tridiag(A, R):
    """Householder 三对角化（dlarfg 约定：alpha = -sign(x1)*norm），返回 (d, e, tau, W)"""
    n = A.shape[0]
    W = [[R(A[i, j]) for j in range(n)] for i in range(n)]
    d = [0.0] * n; e = [0.0] * max(n - 1, 0); tau = [0.0] * n
    Vh = [[0.0] * n for _ in range(n)]
    for k in range(n - 2):
        beg = k + 1; act = n - beg
        sacc = 0.0
        for i in range(beg, n):
            sacc = R(sacc + R(W[i][k] * W[i][k]))
        nrm = R(np.sqrt(sacc))
        if nrm == 0.0:
            continue
        first = W[beg][k]
        alpha = R(-(1.0 if first >= 0 else -1.0) * nrm)
        W[beg][k] = R(first - alpha)
        lead = W[beg][k]
        if lead == 0.0:
            continue
        v = [R(W[i][k] / lead) for i in range(beg, n)]
        s2 = 0.0
        for i in range(act):
            s2 = R(s2 + R(v[i] * v[i]))
        beta = R(2.0 / s2); tau[k] = beta; e[k] = alpha
        for i in range(act):
            Vh[k][beg + i] = v[i]
        upd = [0.0] * act
        for i in range(act):
            t = 0.0
            for j in range(act):
                t = R(t + R(W[beg + i][beg + j] * v[j]))
            upd[i] = R(beta * t)
        proj = 0.0
        for i in range(act):
            proj = R(proj + R(v[i] * upd[i]))
        corr = R(R(-0.5 * beta) * proj)
        for i in range(act):
            upd[i] = R(upd[i] + R(corr * v[i]))
        for i in range(act):
            for j in range(act):
                W[beg + i][beg + j] = R(W[beg + i][beg + j] - R(upd[i] * v[j]) - R(v[i] * upd[j]))
        W[beg][k] = alpha
    if n >= 2:
        e[n - 2] = W[n - 1][n - 2]
    for i in range(n):
        d[i] = W[i][i]
    return d, e, tau, Vh


def solve_full(A64, R):
    """整链：三对角化 + dsteqr(LAPACK 约定) + 回溯 ⇒ (w, V)"""
    n = A64.shape[0]
    d, e, tau, Vh = tridiag(A64, R)
    ev, Z = dsteqr(d, e, R)
    order = sorted(range(n), key=lambda i: ev[i])
    w = [ev[i] for i in order]
    V = np.zeros((n, n))
    for col, src in enumerate(order):
        out = [R(Z[i, src]) for i in range(n)]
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


def main():
    rng = np.random.default_rng(20261012)
    print("=" * 84)
    print("整链验证（三对角化 + LAPACK 约定 dsteqr + 回溯）vs numpy.linalg.eigh")
    print("=" * 84)
    for bits in (53, 48, 40, 32, 24):
        R = mk_R(bits)
        neg_tot = tot = 0; maxw = 0.0
        for n in (8, 15, 16, 24):
            for t in range(2):
                Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
                A = Q @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q.T
                A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
                wg, Vg = np.linalg.eigh(A)
                w_my, V_my = solve_full(A, R)
                maxw = max(maxw, float(np.abs(w_my - wg).max()))
                neg_tot += sum(1 for j in range(n) if float(np.dot(V_my[:, j], Vg[:, j])) < 0)
                tot += n
        print(f"  bits={bits:2d}: λ最大差={maxw:.2e}  与 numpy 反号列={neg_tot:3d}/{tot} ({neg_tot/tot:5.1%})")
    print("-" * 84)
    print("判读：bits=53 反号率应 ≈0（约定已对齐）；随后看 48/40/24 是否随精度下降而升高")


if __name__ == '__main__':
    main()
