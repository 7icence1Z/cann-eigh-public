#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_problems.py -- build the problem files consumed by probe2_variants.exe / exp5_cells.py.

Every float is written as its raw IEEE bit pattern so the C++ side reads bit-exact
values without any decimal round-trip.

Reuses (does not re-implement):
  ref/tools/sturm_acc/sturm_lib.py   -> make_family(), householder_tridiag()
  (the same generators the audited documents used, so numbers stay comparable)

Problems:
  * trigger families (structured, exact integer entries):
        toep50 / toep64      d == 2, e == 1          (Toeplitz)
        pathlap50 / pathlap64 d = [1,2,..,2,1], e = -1 (path-graph Laplacian)
    x grid: 4001 uniform fp32 points over the Gershgorin interval + the integers
    that make a pivot vanish exactly.
  * judged families (the 12 cells are 6 families x {n=50, n=64}, plus n=200/256
    which the kernel does NOT route through the Sturm path at all):
        random / cluster / tight / laplacian / scaled / toeplitz
    d,e = fp32 Householder tridiagonalisation of the fp32 matrix.

Usage:
  py -3 gen_problems.py            # writes ./problems/*.txt and ./problems/manifest.txt
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'sturm_acc'))
import sturm_lib as L                                        # noqa: E402

F32 = np.float32


def hx32(a):
    u = np.ascontiguousarray(np.asarray(a, F32)).view(np.uint32).ravel()
    return ' '.join('%08X' % int(v) for v in u)


def hx64(a):
    u = np.ascontiguousarray(np.asarray(a, np.float64)).view(np.uint64).ravel()
    return ' '.join('%016X' % int(v) for v in u)


def kernel_probe_grid(d, e):
    """Exactly the kernel's probe points: P[t] = loG + (t+0.5)*wG/n, then the
    same points a 16/24-round bisection would visit are produced on the fly by
    the C++ side; here we only need a scan grid."""
    d = np.asarray(d, F32)
    e = np.asarray(e, F32)
    n = d.size
    lo = d[0]
    hi = d[0]
    for i in range(n):
        rad = F32(0.0)
        if i > 0:
            rad = F32(rad + np.abs(e[i - 1]))
        if i + 1 < n:
            rad = F32(rad + np.abs(e[i]))
        a = F32(d[i] - rad)
        b = F32(d[i] + rad)
        if a < lo:
            lo = a
        if b > hi:
            hi = b
    wG = F32(hi - lo)
    P = np.array([F32(lo + F32(F32(F32(t) + F32(0.5)) * wG) / F32(n)) for t in range(n)], F32)
    return F32(lo), F32(hi), P


def structured(fam, n):
    d = np.empty(n, F32)
    e = np.empty(n - 1, F32)
    if fam == 'toeplitz':
        d[:] = 2.0
        e[:] = 1.0
    elif fam == 'pathlap':
        d[:] = 2.0
        d[0] = d[-1] = 1.0
        e[:] = -1.0
    elif fam == 'adv_step':          # half the matrix shifted: x=1 is NOT an eigenvalue
        d[:] = 2.0
        d[n // 2:] = 3.0
        e[:] = 1.0
    elif fam == 'adv_bump':          # one large coupling in the middle
        d[:] = 2.0
        e[:] = 1.0
        e[n // 3] = 2.0
    elif fam == 'adv_shift':         # one single shifted diagonal entry
        d[:] = 2.0
        d[2 * n // 3] = 2.5
        e[:] = 1.0
    else:
        raise ValueError(fam)
    return d, e


def ref_eigs_tridiag(d, e):
    """fp64 spectrum of the fp32 tridiagonal (the matrix the algorithm sees)."""
    from scipy.linalg import eigvalsh_tridiagonal
    return eigvalsh_tridiagonal(np.asarray(d, np.float64), np.asarray(e, np.float64))


def write_problem(os_dir, name, d, e, wref, xgrid, note):
    n = d.size
    path = os.path.join(os_dir, name + '.txt')
    with open(path, 'w', encoding='ascii') as f:
        f.write('PROBLEM 1\n')
        f.write('name %s\n' % name)
        f.write('n %d\n' % n)
        f.write('d %s\n' % hx32(d))
        f.write('e %s\n' % hx32(e))
        f.write('wref %s\n' % hx64(wref))
        f.write('xgrid %d %s\n' % (len(xgrid), hx32(xgrid)))
        f.write('END\n')
    return path, note


def main():
    out = os.path.join(HERE, 'problems')
    os.makedirs(out, exist_ok=True)
    manifest = []
    # ---------------- structured triggers, n = 50 / 64 -------------------
    for fam, ns in (('toeplitz', (50, 64)), ('pathlap', (50, 64)),
                    ('adv_step', (64,)), ('adv_bump', (64,)), ('adv_shift', (64,))):
        for n in ns:
            d, e = structured(fam, n)
            w = ref_eigs_tridiag(d, e)
            lo, hi, P = kernel_probe_grid(d, e)
            grid = np.linspace(float(lo), float(hi), 4001).astype(F32)
            extra = np.array([1.0, 2.0, 3.0, 0.0, 4.0], F32)
            xg = np.unique(np.concatenate([grid, P, extra])).astype(F32)
            name = '%s%d' % (fam, n)
            manifest.append(write_problem(out, name, d, e, w, xg, fam))
            A = np.diag(np.asarray(d, np.float64)) + np.diag(np.asarray(e, np.float64), 1) \
                + np.diag(np.asarray(e, np.float64), -1)
            np.save(os.path.join(out, name + '_A.npy'), A.astype(F32))
            print('# %-10s n=%d  probes=%d  spectrum[%.6g,%.6g]' % (name, n, len(xg), w[0], w[-1]))
    # ---------------- judged families ------------------------------------
    for n in (50, 64, 200, 256):
        for fam in ('random', 'cluster', 'tight', 'laplacian', 'scaled'):
            prob = L.prepare(fam, n, 0)
            d, e = prob['d32'], prob['e32']
            lo, hi, P = kernel_probe_grid(d, e)
            grid = np.linspace(float(lo), float(hi), 257 if n > 64 else 513).astype(F32)
            xg = np.unique(np.concatenate([grid, P])).astype(F32)
            name = '%s%s%d' % ('g_', fam, n)
            manifest.append(write_problem(out, name, d, e, prob['w_ref'], xg, fam))
            np.save(os.path.join(out, name + '_A.npy'), prob['A32'])
            print('# %-14s n=%d  probes=%d  occ1(d32 exact)=%.2e'
                  % (name, n, len(xg), L.occ1(prob, prob['w_ref'].astype(F32))))
        # one structured family in the judged sweep, to show the fix *does* bite
        d, e = structured('toeplitz', n)
        w = ref_eigs_tridiag(d, e)
        lo, hi, P = kernel_probe_grid(d, e)
        grid = np.linspace(float(lo), float(hi), 257 if n > 64 else 513).astype(F32)
        xg = np.unique(np.concatenate([grid, P])).astype(F32)
        name = 'g_toeplitz%d' % n
        manifest.append(write_problem(out, name, d, e, w, xg, 'toeplitz'))
        A = np.diag(np.asarray(d, np.float64)) + np.diag(np.asarray(e, np.float64), 1) \
            + np.diag(np.asarray(e, np.float64), -1)
        np.save(os.path.join(out, name + '_A.npy'), A.astype(F32))
        print('# %-14s n=%d  probes=%d' % (name, n, len(xg)))
    with open(os.path.join(out, 'manifest.txt'), 'w', encoding='ascii') as f:
        for p, note in manifest:
            f.write('%s %s\n' % (os.path.basename(p), note))
    print('# wrote %d problems to %s' % (len(manifest), out))


if __name__ == '__main__':
    main()
