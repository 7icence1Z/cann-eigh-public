import numpy as np
from chain_fix import dlapy2


def tridiag_ref(A, R):
    """按参考 LAPACK dsytd2(UPLO='L') 的运算顺序：dlarfg + dsymv + dsyr2"""
    n = A.shape[0]
    W = [[R(A[i, j]) for j in range(n)] for i in range(n)]
    d = [0.0] * n; e = [0.0] * max(n - 1, 0); tau = [0.0] * n
    Vh = [[0.0] * n for _ in range(n)]
    for k in range(n - 2):
        beg = k + 1
        m = n - beg
        alpha = W[beg][k]
        xnorm = 0.0
        for i in range(beg + 1, n):
            xnorm = R(xnorm + R(W[i][k] * W[i][k]))
        xnorm = R(np.sqrt(xnorm))
        if xnorm == 0.0:
            e[k] = alpha
            d[k] = W[k][k]
            continue
        beta = R(-np.copysign(dlapy2(alpha, xnorm, R), alpha))
        taui = R(R(beta - alpha) / beta)
        scal = R(1.0 / R(alpha - beta))
        v = [1.0] + [R(W[i][k] * scal) for i in range(beg + 1, n)]
        e[k] = beta
        tau[k] = taui
        for i in range(m):
            Vh[k][beg + i] = v[i]
        # dsymv (lower): x = tau * A * v, 参考实现的列优先累加顺序
        y = [0.0] * m
        for j in range(m):
            t1 = R(taui * v[j]); t2 = 0.0
            y[j] = R(y[j] + R(t1 * W[beg + j][beg + j]))
            for i in range(j + 1, m):
                y[i] = R(y[i] + R(t1 * W[beg + i][beg + j]))
                t2 = R(t2 + R(W[beg + i][beg + j] * v[i]))
            y[j] = R(y[j] + R(taui * t2))
        dot = 0.0
        for i in range(m):
            dot = R(dot + R(y[i] * v[i]))
        alpha2 = R(R(-0.5 * taui) * dot)
        w = [R(y[i] + R(alpha2 * v[i])) for i in range(m)]
        # dsyr2 (lower): A := A - v w^T - w v^T
        for j in range(m):
            t1 = R(-w[j]); t2 = R(-v[j])
            for i in range(j, m):
                W[beg + i][beg + j] = R(R(W[beg + i][beg + j] + R(v[i] * t1)) + R(w[i] * t2))
                W[beg + j][beg + i] = W[beg + i][beg + j]
        W[beg][k] = e[k]
    if n >= 2:
        e[n - 2] = W[n - 1][n - 2]
    for i in range(n):
        d[i] = W[i][i]
    return d, e, tau, Vh
