import sys
import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack
import chain_fix as C
import exact_variant as X
C.dlartg = X.dlartg_exact
R = C.mk_R(53)
rng = np.random.default_rng(1)
for n in (8, 15, 16, 24):
    for t in range(300):
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        wg, Vg = np.linalg.eigh(A)
        w, V = C.solve_full(A, R)
        fl = sum(1 for j in range(n) if np.dot(V[:, j], Vg[:, j]) < 0)
        if fl == 0:
            continue
        d, e, tau, Vh = C.tridiag(A, R)
        c, dd, ee, ltau = lapack.dsytrd(A, lower=1)[:4]
        Vl = lapack.dsyev(A, compute_v=1, lower=1)[1]
        wz, Zl = sla.eigh_tridiagonal(dd, ee, lapack_driver='stev')
        Qlap = Vl @ Zl.T
        Qm = np.zeros((n, n))
        for col in range(n):
            out = [1.0 if i == col else 0.0 for i in range(n)]
            for k in range(n - 3, -1, -1):
                bta = tau[k]
                if bta == 0.0: continue
                beg = k + 1
                pr = out[beg]
                for i in range(beg + 1, n): pr += Vh[k][i] * out[i]
                pr *= bta
                out[beg] -= pr
                for i in range(beg + 1, n): out[i] -= Vh[k][i] * pr
            Qm[:, col] = out
        qflip = sum(1 for j in range(n) if np.dot(Qm[:, j], Qlap[:, j]) < 0)
        dsv = sum(1 for j in range(n) if np.dot(Vl[:, j], Vg[:, j]) < 0)
        mw, mZ = C.dsteqr(list(d), list(e), R)
        o = np.argsort(mw); mZ = mZ[:, o]
        zflip = sum(1 for j in range(n) if np.dot(mZ[:, j], Zl[:, j]) < 0)
        print(f"n={n} t={t}: 我的整链反号={fl}  dsyev反号(vs numpy)={dsv}  Q反号={qflip}  Z反号={zflip}  d/e差={np.abs(np.array(d)-dd).max():.1e},{np.abs(np.array(e)-ee).max():.1e}")
