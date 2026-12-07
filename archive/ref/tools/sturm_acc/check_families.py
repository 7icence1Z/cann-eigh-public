#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_families.py -- self-check of sturm_lib.

Part 1: for each (family, n) report the true spectrum of the fp32-roundeded
        input matrix: spectral radius, ||A||_F, and the *actual* minimum
        adjacent gap (what the judge data really looks like after fp32 casting).
Part 2: end-to-end sanity -- R=15 / R=24 / exact-shift, all-fp32, and the
        reported relative lambda error (should reproduce the
        "1.00e-06 @ n=200, 2.80e-06 @ n=256" order of magnitude).

Usage:
    py -3 check_families.py            # all families, n=15,16,50,64, 8 seeds
    py -3 check_families.py --n 64 --seeds 20
"""
import argparse
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sturm_lib as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='15,16,50,64')
    ap.add_argument('--family', default='all')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--R', default='8,15,24')
    args = ap.parse_args()

    ns = [int(t) for t in args.n.split(',')]
    fams = list(L.FAMILIES) if args.family == 'all' else args.family.split(',')
    Rs = [t for t in args.R.split(',')]
    Rs = [int(t) if t.strip() not in ('inf', 'INF', 'infinity') else 'inf' for t in Rs]

    print('=== Part 1: spectrum of the fp32 input (fp64 reference eigh) ===')
    print('%8s %4s %10s %10s %12s %12s' %
          ('family', 'n', 'rho(A)', '||A||_F', 'min|gap|', 'mean|gap|'))
    for fam in fams:
        for n in ns:
            gaps, rhos, nfs = [], [], []
            for s in range(args.seeds):
                A = L.make_family(fam, n, s).astype(np.float64)
                w = np.linalg.eigvalsh(A)
                gaps.append(np.min(np.abs(np.diff(w))) if n > 1 else np.inf)
                rhos.append(np.abs(w).max())
                nfs.append(np.linalg.norm(A, 'fro'))
            print('%8s %4d %10.4f %10.4f %12.3e %12.3e' %
                  (fam, n, max(rhos), np.mean(nfs), min(gaps), np.mean(gaps)))

    print()
    print('=== Part 2: relative lambda error of the full fp32 pipeline ===')
    print('%8s %4s %5s %12s %10s %10s %10s' %
          ('family', 'n', 'R', 'max|dlam|/|lam|', 'occ1', 'occ2', 'occ3'))
    for fam in fams:
        for n in ns:
            for R in list(Rs) + ['inf']:
                m1 = m2 = m3 = rl = 0.0
                for s in range(args.seeds):
                    p = L.prepare(fam, n, s)
                    lam, V, _ = L.solve(p, R=(10 ** 9 if R == 'inf' else int(R)),
                                        lam_mode=('exact' if R == 'inf' else 'bisect'),
                                        ortho='gs2')
                    o1, o2, o3, r = L.metrics(p, lam, V)
                    m1, m2, m3, rl = max(m1, o1), max(m2, o2), max(m3, o3), max(rl, r)
                print('%8s %4d %5s %12.3e %10.3e %10.3e %10.3e' %
                      (fam, n, R, rl, m1, m2, m3))


if __name__ == '__main__':
    main()
