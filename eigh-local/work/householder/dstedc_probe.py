#!/usr/bin/env python3
"""独立验证：numpy.linalg.eigh 是否在 n>25 切换到 dstedc（分治）路径。

判据（上一棒结论）：
  n<=25: numpy ≡ scipy driver='ev'（dsteqr/QL）反号 0%
  n>25 : numpy ≡ driver='evd'（dstedc）反号 0%，而 'ev' 反号 40-55%
"""
import numpy as np
import scipy.linalg as sla

def flip_rate(Va, Vb):
    n = Va.shape[1]
    return sum(1 for j in range(n) if float(np.dot(Va[:, j], Vb[:, j])) < 0), n

print(f"{'n':>4} | {'ev(QL)':>10} | {'evd(dstedc)':>12} | {'evr':>8}")
print("-" * 46)
for n in (16, 24, 25, 26, 32, 50, 64):
    tot = {'ev': 0, 'evd': 0, 'evr': 0}; cols = 0
    for t in range(3):
        rng = np.random.default_rng(7000 + n * 10 + t)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        wg, Vg = np.linalg.eigh(A)
        for drv in tot:
            w, V = sla.eigh(A, driver=drv)
            f, c = flip_rate(V, Vg)
            tot[drv] += f; cols = c
    print(f"{n:>4} | {tot['ev']/ (cols*3):>9.1%} | {tot['evd']/(cols*3):>11.1%} | {tot['evr']/(cols*3):>7.1%}")
print()
print("判读: 若 n<=25 行 ev≈0% 且 n>=26 行 ev 突增、evd 恒 0% ⇒ 确认 SMLSIZ=25 切换")
