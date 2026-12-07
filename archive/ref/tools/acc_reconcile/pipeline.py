#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pipeline.py -- the audited pipeline, re-implemented (sturm bisection + shifted
inverse iteration + Gram-Schmidt + fp32 back-transformation).

This mirrors the *semantics* of ref/tools/sturm_acc/sturm_lib.solve() closely
enough to compare numbers, but every line is our own code and every knob that
matters for the audit is exposed as a parameter.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

F32 = C.F32
F64 = C.F64


def start_block(n, kind, rng):
    if kind == 'rand':
        return C.normalize_cols(rng.standard_normal((n, n)).astype(F32))
    if kind == 'ones':
        X = np.ones((n, n), dtype=F32)
        for j in range(n):
            X[j % n, j] = F32(2.0)
        return C.normalize_cols(X)
    if kind == 'lane':
        return np.eye(n, dtype=F32)
    raise ValueError(kind)


def solve(A32, R=15, iters=3, ortho='gs2', clamp=True, sort_out=True,
          start='rand', seed=0, shift_rel=1e-5, rayleigh_q=True,
          rq_after_gs=True, lam_mode='bisect', ortol=None, gs_norm='pass',
          keep_grad=False):
    """Run lambda+vector phase.  Returns dict with lam, V, Y, d, e, Q, lo, hi.

    ortho:   'none' | 'gs1' | 'gs2' | 'gs2col' | 'local'  ('local' needs ortol)
    ortol:   dstein-style threshold in *absolute* eigenvalue units
             (callers pass a multiple of ||T||_1 to model ORTOL = c*||T||_1)
    """
    n = A32.shape[0]
    d, e, Q = C.householder_tridiag(A32, F32)
    w_ref, V_ref = C.reference(A32)

    glo, ghi = C.gershgorin(d, e)
    width0 = ghi - glo
    if lam_mode == 'exact':
        lam = w_ref.astype(F32)
        lo = hi = lam.astype(F64)
        clamp = False
    else:
        lam, lo, hi = C.sturm_bisect(d, e, R, glo, ghi)

    rng = np.random.default_rng(np.random.SeedSequence([991, n, seed, 7]))
    X = start_block(n, start, rng)
    Y = X
    if iters > 0:
        for _ in range(int(iters)):
            sig = lam + (F32(1.0) + np.abs(lam)) * F32(shift_rel)
            sig = sig.astype(F32)
            if clamp:
                sig = np.clip(sig, lo.astype(F32), hi.astype(F32)).astype(F32)
            Y = C.normalize_cols(C.thomas_solve(d, e, sig, Y, dtype=F32))
            if rayleigh_q:
                lam = C.rayleigh_tri(d, e, Y, dtype=F32).astype(F32)
                if clamp:
                    lam = np.clip(lam, lo.astype(F32), hi.astype(F32)).astype(F32)

    # ---- orthogonalisation
    if ortho == 'none':
        Y = C.normalize_cols(Y)
    elif ortho == 'gs1':
        Y = C.gram_schmidt(Y, 1, norm=gs_norm)
    elif ortho == 'gs2':
        Y = C.gram_schmidt(Y, 2, norm=gs_norm)
    elif ortho == 'gs2col':
        Y = C.gram_schmidt(Y, 2, norm='col')
    elif ortho == 'local':
        if ortol is None:
            ortol = 1e-3 * C.t_norm1(d, e)
        Y = C.local_mgs(Y, np.asarray(lam, dtype=F64), ortol, passes=2)
    else:
        raise ValueError(ortho)

    if rayleigh_q and rq_after_gs:
        lam = C.rayleigh_tri(d, e, Y, dtype=F32).astype(F32)
        if clamp:
            lam = np.clip(lam, lo.astype(F32), hi.astype(F32)).astype(F32)

    if sort_out:
        order = np.argsort(lam, kind='stable')
        lam = lam[order]
        Y = Y[:, order]

    V = (Q @ Y).astype(F32)
    return dict(lam=lam, V=V, Y=Y, d=d, e=e, Q=Q, lo=lo, hi=hi,
                width0=width0, w_ref=w_ref, V_ref=V_ref, n=n)
