import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack
from chain_fix import mk_R, tridiag, dsteqr

rng = np.random.default_rng(20261012)
R = mk_R(53)
for n in (8, 15, 16, 24):
    for t in range(3):
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        if n != 24 or t != 0:
            continue
        d, e, tau, Vh = tridiag(A, R)
        c, dd, ee, ltau = lapack.dsytrd(A, lower=1)[:4]
        # LAPACK 的 V 与 Z（用 stev 的 Z 作为 dsteqr 锚点）
        wl, Vl, info = lapack.dsyev(A, compute_v=1, lower=1)[:3]
        wz, Zl = sla.eigh_tridiagonal(dd, ee, lapack_driver='stev')
        Qlap = Vl @ Zl.T
        T = np.diag(dd) + np.diag(ee, 1) + np.diag(ee, -1)
        print("||A-QlapTQlap^T||", np.abs(A - Qlap @ T @ Qlap.T).max(), "orth", np.abs(Qlap.T @ Qlap - np.eye(n)).max())
        # 我的 Q
        Qm = np.zeros((n, n))
        for col in range(n):
            out = [1.0 if i == col else 0.0 for i in range(n)]
            for k in range(n - 3, -1, -1):
                bta = tau[k]
                if bta == 0.0:
                    continue
                beg = k + 1
                pr = out[beg]
                for i in range(beg + 1, n):
                    pr += Vh[k][i] * out[i]
                pr *= bta
                out[beg] -= pr
                for i in range(beg + 1, n):
                    out[i] -= Vh[k][i] * pr
            Qm[:, col] = out
        print("Q_mine vs Q_lap 反号列", sum(1 for j in range(n) if np.dot(Qm[:, j], Qlap[:, j]) < 0), "最大差(对齐符号后)",
              np.abs(Qm * np.sign(np.sum(Qm * Qlap, axis=0)) - Qlap).max())
        print("||A-QmTQm^T||", np.abs(A - Qm @ T @ Qm.T).max())
        # dsteqr
        mw, mZ = dsteqr(list(dd), list(ee), R)
        o = np.argsort(mw); mw = mw[o]; mZ = mZ[:, o]
        print("dsteqr λ diff", np.abs(mw - wz).max(), "Z 反号", sum(1 for j in range(n) if np.dot(mZ[:, j], Zl[:, j]) < 0))
        print("dsteqr Z 对齐符号后最大差", np.abs(mZ * np.sign(np.sum(mZ * Zl, axis=0)) - Zl).max())
        Vm = Qm @ mZ
        print("我的整链 vs dsyev 反号", sum(1 for j in range(n) if np.dot(Vm[:, j], Vl[:, j]) < 0))
        print("我的 Q 与 dsyev-Q(Qlap) 列反号", sum(1 for j in range(n) if np.dot(Qm[:, j], Qlap[:, j]) < 0))
