import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack
from chain_fix import mk_R, solve_full, tridiag, dsteqr

rng = np.random.default_rng(20261012)
R = mk_R(53)
for n in (8, 15, 16, 24):
    for t in range(3):
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        if n != 24 or t != 0:
            continue
        wg, Vg = np.linalg.eigh(A)
        ws, Vs = sla.eigh(A, driver='ev')
        w, V = solve_full(A, R)
        flips = [j for j in range(n) if np.dot(V[:, j], Vg[:, j]) < 0]
        print("my flips:", flips)
        print("scipy ev vs numpy flips:", sum(1 for j in range(n) if np.dot(Vs[:, j], Vg[:, j]) < 0))
        print("my vs scipy ev flips:", sum(1 for j in range(n) if np.dot(V[:, j], Vs[:, j]) < 0))
        # 三对角化锚点
        d, e, tau, Vh = tridiag(A, R)
        c, dd, ee, tt = lapack.dsytrd(A, lower=1)[:4]
        print("d diff", np.abs(np.array(d) - dd).max(), "e diff", np.abs(np.array(e) - ee).max())
        # QL 锚点
        wz, Zl = sla.eigh_tridiagonal(np.array(d), np.array(e), eigvals_only=False, lapack_driver='stev')
        my_w, my_Z = dsteqr(d, e, R)
        flips_Z = [j for j in range(n) if np.dot(my_Z[:, j], Zl[:, j]) < 0]
        print("dsteqr vs stev flips:", flips_Z, "λ diff", np.abs(my_w - wz).max())
        # 近似重复的特征值
        gap = np.diff(np.sort(wg))
        print("min eig gap", gap.min())
