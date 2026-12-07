#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_families.py -- is our re-implementation numerically trustworthy?

Checks (all must print OK):
  1. make_family() is *bit-identical* to ref/tools/sturm_acc/sturm_lib.make_family
     for every family and n used in the audit  -> the audit sees the same
     matrices as the audited documents.
  2. our fp32 Householder gives  ||Q^T A Q - T||_F / ||A||_F = O(eps32).
  3. our fp32 Thomas solve solves the tridiagonal system: residual = O(eps32).
  4. our fp32 bisection with R rounds lands within the predicted bracket width.
  5. local_mgs(ortol=+inf) == global GS over the whole set (sanity of the
     dstein policy implementation).

Usage:  py -3 check_families.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

STURM_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         '..', 'sturm_acc'))


def main():
    ok = True

    # ---- 1. generator identity -------------------------------------------
    print('== 1. make_family vs sturm_lib.make_family (bit identity) ==')
    try:
        sys.path.insert(0, STURM_DIR)
        import sturm_lib as SL
        for n in (15, 16, 50, 64, 200, 256):
            for fam in C.FAMILIES:
                for seed in range(3):
                    a = C.make_family(fam, n, seed)
                    b = SL.make_family(fam, n, seed)
                    same = (a.shape == b.shape) and np.array_equal(a, b)
                    if not same:
                        ok = False
                        print('  MISMATCH %-10s n=%3d seed=%d' % (fam, n, seed))
            print('  n=%3d all families bit-identical' % n)
    except ImportError as exc:
        print('  [skip] sturm_lib not importable: %r' % (exc,))

    # ---- 2. Householder quality ------------------------------------------
    print('== 2. fp32 Householder: ||Q^T A Q - T||_F / ||A||_F ==')
    for fam in C.FAMILIES:
        for n in (16, 64, 256):
            A = C.make_family(fam, n, 0)
            d, e, Q = C.householder_tridiag(A, C.F32)
            T = np.diag(d.astype(C.F64)) + np.diag(e.astype(C.F64), 1) + np.diag(e.astype(C.F64), -1)
            B = C.F64(Q).T @ C.F64(A) @ C.F64(Q)
            rel = np.linalg.norm(B - T, 'fro') / np.linalg.norm(C.F64(A), 'fro')
            oq = np.linalg.norm(C.F64(Q).T @ C.F64(Q) - np.eye(n), 'fro')
            wq = np.linalg.eigvalsh(T)
            wref, _ = C.reference(A)
            dw = np.max(np.abs(np.sort(wq) - wref)) / max(np.max(np.abs(wref)), 1e-300)
            flag = 'OK' if (rel < 1e-5 and oq < 1e-4 and dw < 1e-5) else 'CHECK'
            if flag != 'OK':
                ok = False
            print('  %-10s n=%3d  relres=%.2e  ||Q^TQ-I||_F=%.2e  dlam_rel=%.2e  %s'
                  % (fam, n, rel, oq, dw, flag))

    # ---- 3. Thomas solve --------------------------------------------------
    print('== 3. fp32 Thomas: ||X - Z|| / ||Z|| with b = (T - sig I) z  ==')
    for fam in ('cluster', 'scaled'):
        for n in (16, 64):
            A = C.make_family(fam, n, 0)
            d, e, _ = C.householder_tridiag(A, C.F32)
            w, _ = C.reference(A)
            sig = (w + np.sign(w) * 1e-5 * (1.0 + np.abs(w))).astype(C.F32)
            T = np.diag(C.F64(d)) + np.diag(C.F64(e), 1) + np.diag(C.F64(e), -1)
            Z = np.random.default_rng(1).standard_normal((n, n))
            B = np.stack([(T - float(s) * np.eye(n)) @ Z[:, k]
                          for k, s in enumerate(sig)], axis=1).astype(C.F32)
            X = C.thomas_solve(d, e, sig, B).astype(C.F64)
            rel = float(np.linalg.norm(X - Z) / np.linalg.norm(Z))
            flag = 'OK' if rel < 1e-2 else 'CHECK'
            if flag != 'OK':
                ok = False
            print('  %-10s n=%3d  relerr=%.2e  %s' % (fam, n, rel, flag))

    # ---- 4. bisection bracket --------------------------------------------
    print('== 4. fp32 bisection R=15: max|lam - lam_ref| vs predicted W/2 ==')
    for fam in ('random', 'cluster'):
        for n in (16, 64):
            A = C.make_family(fam, n, 0)
            d, e, _ = C.householder_tridiag(A, C.F32)
            glo, ghi = C.gershgorin(d, e)
            lam, lo, hi = C.sturm_bisect(d, e, 15, glo, ghi)
            w, _ = C.reference(A)
            err = np.max(np.abs(C.F64(lam) - w))
            pred = 0.5 * (ghi - glo) / 2 ** 15
            flag = 'OK' if err <= 2.0 * pred + 1e-6 else 'CHECK'
            if flag != 'OK':
                ok = False
            print('  %-10s n=%3d  err=%.2e  W/2^R=%.2e  %s' % (fam, n, err, pred, flag))

    # ---- 5. local_mgs with ortol=inf == column-wise MGS ------------------
    print('== 5. local_mgs(ortol=inf) == gram_schmidt(passes=2, norm=col) ==')
    rng = np.random.default_rng(3)
    n = 64
    X = rng.standard_normal((n, n)).astype(C.F32)
    lam = np.sort(rng.standard_normal(n))
    a = C.local_mgs(X, lam, np.inf, passes=2)
    b = C.gram_schmidt(X, 2, norm='col')
    d = float(np.max(np.abs(C.F64(a) - C.F64(b))))
    print('  max|diff| = %.2e  occ2(a)=%.2e  %s'
          % (d, C.occ2_of(a)[1], 'OK' if d < 1e-6 else 'CHECK'))
    if d >= 1e-6:
        ok = False

    print('\nRESULT:', 'ALL OK' if ok else 'SOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
