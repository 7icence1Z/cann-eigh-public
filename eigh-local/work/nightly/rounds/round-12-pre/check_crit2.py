#!/usr/bin/env python3
"""判据2：列范数误差 < 5e-7，列间正交误差 < 1e-5（对 128x16 / 64x2 / 50x3 所有 batch）。"""
import sys
import numpy as np
worst_norm = 0.0
worst_orth = 0.0
for path in sys.argv[1:]:
    with open(path) as fh:
        h = fh.readline().split(); n, batch, uplo, seed = map(int, h[:4])
        vals = [float(x) for x in fh]
    it = iter(vals)
    wn = wo = 0.0
    for b in range(batch):
        A = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
        for _ in range(n): next(it)   # skip w
        V = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
        cn = max(abs(np.linalg.norm(V[:, j]) - 1.0) for j in range(n))
        orth = np.abs(V.T @ V - np.eye(n)).max()
        wn = max(wn, cn); wo = max(wo, orth)
    worst_norm = max(worst_norm, wn); worst_orth = max(worst_orth, wo)
    ok = "OK " if (wn < 5e-7 and wo < 1e-5) else "VIOLATION"
    print(f"  {ok} {path.rsplit('/',1)[-1]:22s} n={n:4d} b={batch:3d}  max|‖col‖-1|={wn:.3e} (<5e-7)  max|VᵗV-I|={wo:.3e} (<1e-5)")
print(f"\nGLOBAL worst: norm_err={worst_norm:.3e}  orth_err={worst_orth:.3e}")
print("判据2:", "PASS" if (worst_norm < 5e-7 and worst_orth < 1e-5) else "FAIL")
