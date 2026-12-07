#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dbg_solve.py -- replicate sturm_lib.solve() internals with prints (dev tool)."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sturm_lib as L

np.set_printoptions(precision=8, linewidth=220, suppress=True)
fam = sys.argv[1] if len(sys.argv) > 1 else 'cluster'
n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
DT = np.float64 if (len(sys.argv) > 4 and sys.argv[4] == 'f64') else np.float32

p = L.prepare(fam, n, seed)
w = p['w_ref']
d = p['d32'].astype(DT)
e = p['e32'].astype(DT)
rng = np.random.default_rng(np.random.SeedSequence([991, n, seed, 0]))
X = L._normalize_cols(rng.standard_normal((n, n)).astype(DT))
lam = w.astype(DT).copy()
print('start lam == w_ref ?', np.abs(lam - w.astype(DT)).max())
for it in range(2):
    sig = lam + (DT(1.0) + np.abs(lam)) * DT(1e-5)
    Y = L.thomas_solve(d, e, sig, X)
    Y = L._normalize_cols(Y)
    lam = L.rayleigh(d, e, Y)
    X = Y
    print('iter %d: dlam =' % it, (lam.astype(np.float64) - w))
    # purity of each column w.r.t. the reference eigenbasis of T
    wT, VT = np.linalg.eigh(np.diag(d.astype(np.float64)) + np.diag(e.astype(np.float64), 1)
                            + np.diag(e.astype(np.float64), -1))
    ov = np.abs(VT.T @ Y.astype(np.float64))
    print('  purity (max overlap) =', np.round(ov.max(axis=0), 6))
    print('  argmax (which T-eigvec each col resembles) =', ov.argmax(axis=0))
print('after internal loop, GS:')
Y = L.gram_schmidt(Y, 2)
lam2 = L.rayleigh(d, e, Y)
print('dlam after gs2 =', lam2.astype(np.float64) - w)
