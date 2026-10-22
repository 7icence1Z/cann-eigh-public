#!/usr/bin/env python3
"""VP-302: generate f64 gold (solution) for a dump dir via numpy lstsq.

Usage: python3 gen_gold.py DIR M N K BATCH [--check-existing]
Writes DIR/Xgold_np.f64 (batch, n, k) float64.
With --check-existing compares against DIR/Xgold.f64 if present.
"""
import sys
import os
import numpy as np

dirp = sys.argv[1]
m, n, k, batch = (int(x) for x in sys.argv[2:6])
check = "--check-existing" in sys.argv

A = np.fromfile(os.path.join(dirp, "A.f32"), dtype=np.float32)
B = np.fromfile(os.path.join(dirp, "B.f32"), dtype=np.float32)
A = A.reshape(batch, m, n).astype(np.float64)
B = B.reshape(batch, m, k).astype(np.float64)

sol = np.zeros((batch, n, k), dtype=np.float64)
for b in range(batch):
    x, _, _, _ = np.linalg.lstsq(A[b], B[b], rcond=None)
    sol[b] = x

np.asarray(sol, dtype=np.float64).tofile(os.path.join(dirp, "Xgold_np.f64"))
print("wrote", os.path.join(dirp, "Xgold_np.f64"), "shape", sol.shape)

if check:
    p = os.path.join(dirp, "Xgold.f64")
    if os.path.exists(p):
        g = np.fromfile(p, dtype=np.float64).reshape(batch, n, k)
        d = np.abs(g - sol)
        rel = d / np.maximum(np.abs(sol), 1e-30)
        print("existing Xgold max_abs_diff=%.3e max_rel=%.3e" % (d.max(), rel.max()))
    else:
        print("no existing Xgold.f64")
