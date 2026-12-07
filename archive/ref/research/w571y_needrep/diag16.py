#!/usr/bin/env python3
"""小格 n<=16 的诊断：nr0 与 base 的逐位差、V 的布局/列序。"""
import numpy as np
import hs571y as HS
from abl import VARS, run_one, pr_sign, cluster_gap


def colfit(A, uplo, Vh):
    """每一列在参考基下能配到的最好 |dot|（与排序无关）。"""
    U = HS.a_eff(A, uplo)
    w, Vref = np.linalg.eigh(U.astype(np.float64))
    Vh = np.asarray(Vh, dtype=np.float64)
    if Vh.ndim == 3:
        Vh = Vh[0]
    n = Vh.shape[0]
    Vh = Vh.reshape(n, -1)
    best = []
    for j in range(Vh.shape[1]):
        a = Vh[:, j] / (np.linalg.norm(Vh[:, j]) + 1e-30)
        d = np.abs(Vref.T @ a)
        best.append((-d.max(), int(np.argmax(d))))
    return sorted(best, reverse=True)


for n in (15, 16):
    for seed in (12345, 7):
        A = cluster_gap(n, seed, 2.5e-4)
        _, Wb, Vb, _ = run_one("base", A)
        _, Wn, Vn, _ = run_one("nr0", A)
        sv, mv = HS.bits_equal(Vn, Vb)
        sw, mw = HS.bits_equal(Wn, Wb)
        print("n=%d seed=%d  V: same=%s maxdiff=%.3e   W: same=%s maxdiff=%.3e"
              % (n, seed, sv, mv, sw, mw))
        pr0, _ = pr_sign(A, 0, Wb, Vb)
        prT, _ = pr_sign(A, 0, Wb, np.asarray(Vb)[0].reshape(n, n).T if np.asarray(Vb).ndim == 3
                         else np.asarray(Vb).reshape(n, n).T)
        print("      pr_sign(V)=%.6f  pr_sign(V.T)=%.6f  colfit(top5)=%s"
              % (pr0, prT, ["%.6f" % (-a) for a, _ in colfit(A, 0, Vb)[:5]]))
