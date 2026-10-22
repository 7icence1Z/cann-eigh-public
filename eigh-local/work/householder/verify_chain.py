import sys
import numpy as np
from chain_fix import mk_R, solve_full, tridiag

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 20261012)
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
R = mk_R(53)

worst_w = 0.0
neg_tot = tot = 0
for n in (8, 15, 16, 24):
    for t in range(reps):
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        wg, Vg = np.linalg.eigh(A)
        w, V = solve_full(A, R)
        dw = float(np.abs(w - wg).max())
        worst_w = max(worst_w, dw)
        neg = sum(1 for j in range(n) if float(np.dot(V[:, j], Vg[:, j])) < 0)
        neg_tot += neg
        tot += n
        res = float(np.abs(A @ V - V * w).max())
        orth = float(np.abs(V.T @ V - np.eye(n)).max())
        print(f"n={n:2d} t={t} λ差={dw:.2e} 反号={neg}/{n} 残差={res:.2e} 正交={orth:.2e}")
print(f"TOTAL 反号 {neg_tot}/{tot}  λ最大差 {worst_w:.2e}")
