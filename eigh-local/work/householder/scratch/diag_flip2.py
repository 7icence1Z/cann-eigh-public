import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack
from chain_fix import mk_R, solve_full, tridiag, dsteqr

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
        print("tau diff", np.abs(np.array(tau[:n - 2]) - ltau[:n - 2]).max())
        Qlap = lapack.dorgtr(c, ltau, lower=1)[0]
        # 我的 Q：对单位阵做回溯
        Qmine = np.zeros((n, n))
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
            Qmine[:, col] = out
        print("Q mine vs dorgtr 最大差", np.abs(Qmine - Qlap).max())
        flips_Q = [j for j in range(n) if np.dot(Qmine[:, j], Qlap[:, j]) < 0]
        print("Q 列反号数", len(flips_Q), flips_Q)
        # 验证 Q T Q^T = A
        T = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        print("||A-Q T Q^T|| mine", np.abs(A - Qmine @ T @ Qmine.T).max(),
              "lap", np.abs(A - Qlap @ T @ Qlap.T).max())
        # dsteqr 对拍（排序后）
        wz, Zl = sla.eigh_tridiagonal(np.array(d), np.array(e), lapack_driver='stev')
        mw, mZ = dsteqr(d, e, R)
        o = np.argsort(mw)
        mw = mw[o]; mZ = mZ[:, o]
        print("dsteqr λ diff", np.abs(mw - wz).max())
        print("dsteqr Z 列反号", sum(1 for j in range(n) if np.dot(mZ[:, j], Zl[:, j]) < 0), "/", n)
        # 完整：同一 Z，用 dorgtr 的 Q 变换
        Vq = Qlap @ Zl
        Vm = Qmine @ mZ
        print("V(mine) vs Qlap@Zl 反号", sum(1 for j in range(n) if np.dot(Vm[:, j], Vq[:, j]) < 0))
        wg, Vg = np.linalg.eigh(A)
        print("Qlap@Zl vs numpy 反号", sum(1 for j in range(n) if np.dot(Vq[:, j], Vg[:, j]) < 0))
        print("mine Q@mZ vs numpy 反号", sum(1 for j in range(n) if np.dot(Vm[:, j], Vg[:, j]) < 0))
