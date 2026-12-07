#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_a_R_sweep.py  --  Experiment A: bisection round count R sweep.

For n in {15,16,50,64} x family in {random,cluster,tight,laplacian,scaled} x
`seeds` random seeds, compare R in {6,8,10,12,15,20} and report the three
judge-criterion occupancies (>1 == fail):

  occ1 = max_i |dlam_i| / (1e-4 + 1e-4|lam_i|)        criterion 1 (eigenvalues)
  occ2 = ||V^T V - I||_F / 1e-4                        criterion 2 (orthogonality)
  occ3 = ||A - V Lam V^T||_F / (1e-4 ||A||_F)          criterion 3 (residual)

Four tables:
  T1  bisection only  (lambda = interval midpoint, no inverse iteration)
      -> pure "interval too wide" error, the analytic W/2 story
  T2  full pipeline   (inverse iteration + optional Rayleigh + GS)
  T3  floor           (lambda taken from the fp64 reference, i.e. R = infinity)
      -> what "fp32 accumulation" alone costs; a larger R cannot go below this
  T4  source split    (dtype of tridiagonalization x dtype of the solve, and
      lam_mode = bisect vs exact) at R=8 and R=15

Usage:
  py -3 exp_a_R_sweep.py                                  # everything, 200 seeds
  py -3 exp_a_R_sweep.py --n 64 --family tight --seeds 50
  py -3 exp_a_R_sweep.py --sep 0                          # skip table T4
"""
import argparse
import sys
import os
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sturm_lib as L

R_INF = 'inf'


def parse_ns(text):
    return [int(t) for t in str(text).split(',') if t.strip()]


def fmt(x):
    if x != x:
        return '     nan'
    if x == float('inf'):
        return '     inf'
    return '%8.3e' % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='15,16,50,64')
    ap.add_argument('--family', default='all')
    ap.add_argument('--seeds', type=int, default=200)
    ap.add_argument('--R', default='6,8,10,12,15,20')
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--ortho', default='gs2', choices=['none', 'gs1', 'gs2'])
    ap.add_argument('--sort', type=int, default=0)
    ap.add_argument('--clamp', type=int, default=0)
    ap.add_argument('--post-gs', type=int, default=0)
    ap.add_argument('--sep', type=int, default=1, help='1 = also run table T4')
    ap.add_argument('--shift-rel', type=float, default=1e-5)
    args = ap.parse_args()

    ns = parse_ns(args.n)
    fams = list(L.FAMILIES) if args.family == 'all' else args.family.split(',')
    Rs = [int(t) for t in args.R.split(',')]
    t0 = time.time()

    t1 = {}
    t2 = {}
    t3 = {}
    t4 = {}
    for fam in fams:
        for n in ns:
            for R in Rs:
                t1[(n, fam, R)] = (0.0, 0)
                t2[(n, fam, R)] = [0.0, 0.0, 0.0, 0]
            t3[(n, fam)] = [0.0, 0.0, 0.0, 0.0]
            for key in ((32, 32), (32, 64), (64, 32), (64, 64)):
                for mode in ('r8', 'r15', 'exact'):
                    t4[(n, fam, key, mode)] = [0.0, 0.0, 0.0]
            for s in range(args.seeds):
                p = L.prepare(fam, n, s)
                # ---- T1: midpoint only
                for R in Rs:
                    lam, V, info = L.solve(p, R=R, iters=0, rayleigh_q=False,
                                           ortho='none')
                    m1 = L.occ1(p, lam)
                    a = t1[(n, fam, R)]
                    t1[(n, fam, R)] = (max(a[0], m1), a[1] + (1 if m1 > 1 else 0))
                # ---- T2/T3
                for R in list(Rs) + [R_INF]:
                    kw = dict(iters=args.iters, ortho=args.ortho,
                              shift_rel=args.shift_rel, sort_out=bool(args.sort),
                              clamp=bool(args.clamp),
                              post_gs=args.post_gs)
                    if R == R_INF:
                        lam, V, info = L.solve(p, lam_mode='exact', **kw)
                    else:
                        lam, V, info = L.solve(p, R=R, **kw)
                    o1, o2, o3, rl = L.metrics(p, lam, V)
                    if R == R_INF:
                        b = t3[(n, fam)]
                        b[0] = max(b[0], o1)
                        b[1] = max(b[1], o2)
                        b[2] = max(b[2], o3)
                        b[3] = max(b[3], rl)
                    else:
                        b = t2[(n, fam, R)]
                        b[0] = max(b[0], o1)
                        b[1] = max(b[1], o2)
                        b[2] = max(b[2], o3)
                        b[3] += 1 if max(o1, o2, o3) > 1 else 0
                # ---- T4
                if args.sep:
                    for key in ((32, 32), (32, 64), (64, 32), (64, 64)):
                        dt_s = np.float32 if key[1] == 32 else np.float64
                        dt_t = np.float32 if key[0] == 32 else np.float64
                        for mode in ('r8', 'r15', 'exact'):
                            R = 8 if mode == 'r8' else 15
                            lam, V, info = L.solve(
                                p, R=R, dtype_solve=dt_s, dtype_tri=dt_t,
                                lam_mode=('exact' if mode == 'exact' else 'bisect'),
                                iters=3, ortho='gs2', clamp=bool(args.clamp),
                                sort_out=bool(args.sort))
                            o1, o2, o3, rl = L.metrics(p, lam, V)
                            b = t4[(n, fam, key, mode)]
                            b[0] = max(b[0], o1)
                            b[1] = max(b[1], o2)
                            b[2] = max(b[2], o3)
            if args.sep:
                pass
            print('# done n=%d family=%s seeds=%d (%.1fs)' %
                  (n, fam, args.seeds, time.time() - t0), file=sys.stderr)

    print()
    print('=' * 108)
    print('TABLE T1 -- bisection ONLY (lambda = interval midpoint, no inverse '
          'iteration): occ1, the pure "interval too wide" error')
    print('=' * 108)
    print('%4s %-10s %5s %10s %10s %10s' %
          ('n', 'family', 'R', 'max occ1', 'fails', 'W/2 = G/2^R  (see T2 note)'))
    for fam in fams:
        for n in ns:
            for R in Rs:
                m, f = t1[(n, fam, R)]
                print('%4d %-10s %5d %10s %10d' % (n, fam, R, fmt(m), f))
            print()

    print('=' * 108)
    print('TABLE T2 -- FULL pipeline (iters=%d, ortho=%s, sort=%d, clamp=%d): '
          'occupancy of the three judge criteria' %
          (args.iters, args.ortho, args.sort, args.clamp))
    print('=' * 108)
    print('%4s %-10s %5s %10s %10s %10s %8s' %
          ('n', 'family', 'R', 'occ1', 'occ2', 'occ3', 'fail/seed'))
    for fam in fams:
        for n in ns:
            for R in list(Rs) + [R_INF]:
                if R == R_INF:
                    b = t3[(n, fam)]
                    print('%4d %-10s %5s %10s %10s %10s' %
                          (n, fam, 'inf', fmt(b[0]), fmt(b[1]), fmt(b[2])))
                else:
                    b = t2[(n, fam, R)]
                    print('%4d %-10s %5d %10s %10s %10s %8d' %
                          (n, fam, R, fmt(b[0]), fmt(b[1]), fmt(b[2]), b[3]))
            print()

    print('=' * 108)
    print('TABLE T3 -- floor, i.e. R = infinity (shift = exact fp64 eigenvalue, '
          'rest of the pipeline still fp32)')
    print('=' * 108)
    print('%4s %-10s %10s %10s %10s %12s' %
          ('n', 'family', 'occ1', 'occ2', 'occ3', '|dlam|/rho'))
    for fam in fams:
        for n in ns:
            b = t3[(n, fam)]
            print('%4d %-10s %10s %10s %10s %12.3e' %
                  (n, fam, fmt(b[0]), fmt(b[1]), fmt(b[2]), b[3]))

    if args.sep:
        print()
        print('=' * 108)
        print('TABLE T4 -- error source split (n x family): dtype of '
              'tridiagonalization x dtype of solve, lam_mode=bisect(R=8/15) or '
              'exact(R=inf); iters=3, ortho=gs2')
        print('=' * 108)
        print('%4s %-10s %9s %8s %10s %10s %10s' %
              ('n', 'family', 'tri/solve', 'lam', 'occ1', 'occ2', 'occ3'))
        for fam in fams:
            for n in ns:
                for key in ((32, 32), (32, 64), (64, 32), (64, 64)):
                    for mode in ('r8', 'r15', 'exact'):
                        b = t4[(n, fam, key, mode)]
                        lab = '%d/%d' % key
                        print('%4d %-10s %9s %8s %10s %10s %10s' %
                              (n, fam, lab,
                               {'r8': 'R=8', 'r15': 'R=15', 'exact': 'inf'}[mode],
                               fmt(b[0]), fmt(b[1]), fmt(b[2])))
                print()

    print('# total wall time %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()


