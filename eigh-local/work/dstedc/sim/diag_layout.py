#!/usr/bin/env python3
"""判定 sim 输出的 V 布局（行主序 vs 列主序）并用特征向量方程独立验证数值正确性。

特征向量方程判据（布局无关）：
  行主序： A @ V[:,j] ≈ λ_j V[:,j]
  列主序： A @ V[j,:]^T ≈ λ_j V[j,:]^T
用法： python3 work/dstedc/sim/diag_layout.py <sim_out.txt>
"""
import sys

import numpy as np

RTOL = ATOL = 5e-3


def main(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo = int(head[0]), int(head[1]), int(head[2])
        vals = [float(x) for x in fh]
    it = iter(vals)
    A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    w = np.array([next(it) for _ in range(n)])
    Vraw = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))

    def pr(X, Y):
        return 1.0 - (~np.isclose(X, Y, rtol=RTOL, atol=ATOL)).sum() / Y.size

    print(f"n={n}")
    print(f"  (a) Vraw   vs Q  : pr={pr(Vraw, Q):.6f}")
    print(f"  (b) Vraw.T vs Q  : pr={pr(Vraw.T, Q):.6f}")
    print(f"  (c) Vraw   vs Q.T: pr={pr(Vraw, Q.T):.6f}")

    # 特征向量方程残差（两种布局）
    r_row = []
    r_col = []
    for j in range(n):
        vr = Vraw[:, j]
        r_row.append(np.linalg.norm(A @ vr - w[j] * vr) / max(np.linalg.norm(vr), 1e-30))
        vc = Vraw[j, :]
        r_col.append(np.linalg.norm(A @ vc - w[j] * vc) / max(np.linalg.norm(vc), 1e-30))
    print(f"  残差(按列读): max={max(r_row):.3e}  → {'成立' if max(r_row) < 1e-3 else '不成立'}")
    print(f"  残差(按行读): max={max(r_col):.3e}  → {'成立' if max(r_col) < 1e-3 else '不成立'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
