#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_floor.py  --  where the fp32 error floor comes from.

Four measurements per (n, family, seed), all max-reduced over seeds:

  S0  exact (fp64) eigenvalues + eigenvectors, only rounded to fp32 on output
      -> the irreducible "storage" floor of the three criteria
  S1  lambda = fp32(R=inf midpoint) i.e. the bisection bracket is exact but the
      value is still quantised to the fp32 grid            -> quantisation floor
  S2  vectors = one fp32 inverse-iteration pass starting from the exact fp64
      eigenvector (no start-vector accident possible)      -> arithmetic floor
  S3  bisection only (no vectors at all): occ1 = |midpoint - lam| / tol
      -> pure interval-truncation error

Usage
  py -3 exp_floor.py --n 15,16,50,64 --seeds 200
  py -3 exp_floor.py --n 64 --family tight --seeds 50
"""
import argparse
import sys
import os
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sturm_lib as L


def fmt(x):
    if x != x:
        return '     nan'
    if x == float('inf'):
        return '     inf'
    return '%9.2e' % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='15,16,50,64')
    ap.add_argument('--family', default='all')
    ap.add_argument('--seeds', type=int, default=200)
    ap.add_argument('--R', default='15,20')
    args = ap.parse_args()

    ns = [int(t) for t in args.n.split(',')]
    fams = list(L.FAMILIES) if args.family == 'all' else args.family.split(',')
    Rs = [int(t) for t in args.R.split(',')]
    t0 = time.time()

    acc = {}
    for fam in fams:
        for n in ns:
            acc[(n, fam)] = dict(s0=[0.0, 0.0, 0.0], s1=[0.0, 0.0, 0.0],
                                 s2=[0.0, 0.0, 0.0], rel=[0.0, 0.0],
                                 s3={R: 0.0 for R in Rs})

    for fam in fams:
        for n in ns:
            for s in range(args.seeds):
                p = L.prepare(fam, n, s)
                b = acc[(n, fam)]
                w = p['w_ref']
                Vex = p['V_ref']

                # S0: pure storage floor
                o1, o2, o3, _ = L.metrics(p, w.astype(np.float32),
                                          Vex.astype(np.float32))
                b['s0'] = [max(b['s0'][0], o1), max(b['s0'][1], o2),
                           max(b['s0'][2], o3)]

                # S1: exact vectors, lambda = fp32 rounding of the exact value
                b['s1'] = [max(b['s1'][0], o1), b['s1'][1], b['s1'][2]]

                # S2: one inverse-iteration pass starting from the exact vector
                d, e = p['d32'], p['e32']
                X = (p['Q32'].astype(np.float32).T
                     @ Vex.astype(np.float32)).astype(np.float32)
                sig = np.float32(1.0) * w.astype(np.float32) \
                    + (np.float32(1.0) + np.abs(w.astype(np.float32))) * np.float32(1e-5)
                Y = L._normalize_cols(L.thomas_solve(d, e, sig, X))
                lam2 = L.rayleigh(d, e, Y)
                Y = L.gram_schmidt(Y, 2)
                lam2 = L.rayleigh(d, e, Y)
                Vw = (p['Q32'].astype(np.float32) @ Y.astype(np.float32)).astype(np.float32)
                o1, o2, o3, rl = L.metrics(p, lam2, Vw)
                b['s2'] = [max(b['s2'][0], o1), max(b['s2'][1], o2),
                           max(b['s2'][2], o3)]
                b['rel'] = [max(b['rel'][0], rl), b['rel'][1]]

                # S3: bisection only
                for R in Rs:
                    lam, lo, hi = L.sturm_bisect(d, e, R)
                    b['s3'][R] = max(b['s3'][R], L.occ1(p, lam))
            print('# floor n=%d %s (%.1fs)' % (n, fam, time.time() - t0), file=sys.stderr)

    print('=' * 116)
    print('TABLE F -- error floor of the three criteria, max over %d seeds' %
          args.seeds)
    print('          S0 exact(fp64) rounded to fp32 | S2 one fp32 inverse '
          'iteration from the exact vector')
    print(' ' * 10 + '| S3 bisection-only occ1 for R = %s' % ','.join(str(R) for R in Rs))
    print('=' * 116)
    print('%4s %-10s %9s %9s %9s | %9s %9s %9s | %9s %9s' %
          ('n', 'family', 'occ1', 'occ2', 'occ3', 'occ1', 'occ2', 'occ3',
           'occ1', 'occ1'))
    print('%4s %-10s %s | %s | %s' % ('', '', '     S0 storage      ',
                                      '     S2 arithmetic   ', '   S3 truncation'))
    for fam in fams:
        for n in ns:
            b = acc[(n, fam)]
            print('%4d %-10s %9s %9s %9s | %9s %9s %9s | %9s %9s' %
                  (n, fam, fmt(b['s0'][0]), fmt(b['s0'][1]), fmt(b['s0'][2]),
                   fmt(b['s2'][0]), fmt(b['s2'][1]), fmt(b['s2'][2]),
                   fmt(b['s3'][Rs[0]]), fmt(b['s3'][Rs[-1]])))
        print()
    print('# total wall time %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
