import sys
import numpy as np
import scipy.linalg as sla
from chain_fix import mk_R, solve_full, tridiag, dsteqr
R = mk_R(53)
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
for n in (8, 15, 16, 24):
    fw = fz = tot = 0; bad = []
    for t in range(reps):
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        wg, Vg = np.linalg.eigh(A)
        w, V = solve_full(A, R)
        fw += sum(1 for j in range(n) if np.dot(V[:, j], Vg[:, j]) < 0)
        d, e, tau, Vh = tridiag(A, R)
        mw, mZ = dsteqr(d, e, R)
        wz, Zl = sla.eigh_tridiagonal(np.array(d), np.array(e), lapack_driver='stev')
        o = np.argsort(mw); mZ = mZ[:, o]
        nz = sum(1 for j in range(n) if np.dot(mZ[:, j], Zl[:, j]) < 0)
        fz += nz
        if nz: bad.append(t)
        tot += n
    print(f"n={n:2d}: 整链反号 {fw}/{tot}   dsteqr-vs-stev 反号 {fz}/{tot}  出错矩阵 {bad[:10]}")
