#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dbg_pair.py -- trace inverse iteration on one near-degenerate pair (dev tool)."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sturm_lib as L

fam = sys.argv[1] if len(sys.argv) > 1 else 'cluster'
n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
i = int(sys.argv[4]) if len(sys.argv) > 4 else 6

np.set_printoptions(precision=8, linewidth=200, suppress=True)
p = L.prepare(fam, n, seed)
w = p['w_ref']
d64 = p['d32'].astype(np.float64)
e64 = p['e32'].astype(np.float64)
j = i + 1
print('gap  %.3e' % (w[j] - w[i]))
print('T eig vs A eig max diff %.2e' % np.abs(np.sort(w) - np.sort(w)).max())
T64 = np.diag(d64) + np.diag(e64, 1) + np.diag(e64, -1)
print('eig err of T (fp32 d,e vs fp64 A):',
      np.abs(np.linalg.eigvalsh(T64) - w).max())

for name, dt in (('f32', np.float32), ('f64', np.float64)):
    d = p['d32'].astype(dt) if dt is np.float32 else d64.astype(dt)
    e = p['e32'].astype(dt) if dt is np.float32 else e64.astype(dt)
    for slot in (i, j):
        rng = np.random.default_rng(5 + slot)
        x = L._normalize_cols(rng.standard_normal((n, 1)).astype(dt))
        lam = dt(w[slot])
        for it in range(4):
            sig = lam + dt(1.0 + abs(float(lam))) * dt(1e-5)
            y = L.thomas_solve(d, e, np.array([sig], dtype=dt), x)
            y = L._normalize_cols(y)
            lam = L.rayleigh(d, e, y)[0]
            x = y
            print('%s slot %d it %d  lam-wi=%+.3e  lam-wj=%+.3e' %
                  (name, slot, it, float(lam) - w[i], float(lam) - w[j]))
        # overlap of final vector with the two reference eigenvectors
        Y = p['Q64'].astype(np.float64) @ x.astype(np.float64)
        print('   overlap with v_i, v_j:', np.abs(Y[:, 0] @ p['V_ref'][:, i]),
              np.abs(Y[:, 0] @ p['V_ref'][:, j]))
