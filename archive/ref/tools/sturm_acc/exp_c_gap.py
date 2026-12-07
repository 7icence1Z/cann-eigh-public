#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_c_gap.py  --  Experiment C: strong-cluster boundary.

part c1  gap sweep on a matrix with exactly ONE near-degenerate pair:
         "if the gap is smaller than the bisection precision, does
          criterion 1 still pass?" and "at which gap does criterion 2
          / 3 break?"
part c2  (a) resolution of the fp32 Sturm count per family (fp32 vs fp64)
         (b) what a +/-1 count error (index swap) costs each criterion
part c3  inverse-iteration collapse on near-degenerate spectra: failure
         rate vs gap / pass count / start vector / shift size

Usage
  py -3 exp_c_gap.py --part c1 --n 16 --seeds 50
  py -3 exp_c_gap.py --part c2 --n 64 --seeds 50
  py -3 exp_c_gap.py --part c3 --n 16 --seeds 100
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
    return '%8.2e' % x


# --------------------------------------------------------------------------
def part_c1(args):
    ns = [int(t) for t in args.n.split(',')]
    gaps = [float(t) for t in args.gap.split(',')]
    Rs = [int(t) for t in args.R.split(',')]
    t0 = time.time()
    acc = {}
    for n in ns:
        for g in gaps:
            for R in Rs:
                for cl in (0, 1):
                    acc[(n, g, R, cl)] = [0.0, 0.0, 0.0, 0, 0, 0]
    for n in ns:
        for g in gaps:
            for s in range(args.seeds):
                p = L.prepare('pair', n, s, gap=g)
                for R in Rs:
                    for cl in (0, 1):
                        lam, V, info = L.solve(p, R=R, iters=args.iters,
                                               ortho='gs2', clamp=bool(cl),
                                               sort_out=bool(args.sort))
                        o1, o2, o3, rl = L.metrics(p, lam, V)
                        d = L.dup_count(p, V)
                        b = acc[(n, g, R, cl)]
                        b[0] = max(b[0], o1)
                        b[1] = max(b[1], o2)
                        b[2] = max(b[2], o3)
                        b[3] += 1 if not (max(o1, o2, o3) <= 1) else 0
                        b[4] = max(b[4], d)
                        b[5] += 1 if d > 0 else 0
            print('# c1 n=%d gap=%.0e (%.1fs)' % (n, g, time.time() - t0), file=sys.stderr)

    for cl in (0, 1):
        print('=' * 118)
        print('TABLE C1 -- ONE near-degenerate pair in an otherwise well separated '
              'spectrum; iters=%d, ortho=gs2, clamp=%d, seeds=%d'
              % (args.iters, cl, args.seeds))
        print('          gap/tol = g / (1e-4+1e-4|lam|) tells you whether an '
              'index swap can be seen by criterion 1')
        print('=' * 118)
        print('%4s %9s %5s %10s %9s %10s %10s %7s %5s' %
              ('n', 'gap', 'R', 'occ1', 'gap/tol', 'occ2', 'occ3', 'fail', 'dup'))
        for n in ns:
            for g in gaps:
                for R in Rs:
                    b = acc[(n, g, R, cl)]
                    print('%4d %9.1e %5d %10s %9.2f %10s %10s %7d %5d' %
                          (n, g, R, fmt(b[0]), g / (2e-4), fmt(b[1]), fmt(b[2]),
                           int(b[3]), int(b[4])))
            print()

    print('TABLE C1b -- per-seed failure rate (any criterion)')
    print('%4s %9s' % ('n', 'gap') + ''.join(' | R=%-2d clamp=%d' % (R, cl)
                                            for R in Rs for s in (0, 1)))
    for n in ns:
        for g in gaps:
            line = '%4d %9.1e' % (n, g)
            for R in Rs:
                for cl in (0, 1):
                    line += ' | %6.0f%%' % (100.0 * acc[(n, g, R, cl)][3] / args.seeds)
            print(line)
    print()


# --------------------------------------------------------------------------
def count_resolution(d, e, w, dts):
    """Smallest relative delta with 100% correct counts on both sides."""
    out = {}
    n = d.size
    for name, dt in dts:
        dd = d.astype(dt)
        ee = e.astype(dt)
        e2 = ee * ee
        good_any = None
        bad_at_tol = None
        for k in range(2, 13):                 # delta_rel = 10^-k
            rel = 10.0 ** (-k)
            bad = 0
            for i in range(n):
                delta = dt(rel * (1.0 + abs(float(w[i]))))
                lo = L.sturm_count(dd, e2, np.array([w[i] - delta], dtype=dt))[0]
                hi = L.sturm_count(dd, e2, np.array([w[i] + delta], dtype=dt))[0]
                if int(lo) != i or int(hi) != i + 1:
                    bad += 1
            if bad == 0 and good_any is None:
                good_any = rel
            if abs(rel - 1e-4) < 1e-12:
                bad_at_tol = bad
        out[name] = (good_any, bad_at_tol)
    return out


def part_c2(args):
    ns = [int(t) for t in args.n.split(',')]
    fams = list(L.FAMILIES) if args.family == 'all' else args.family.split(',')
    t0 = time.time()
    dts = [('f32', np.float32), ('f64', np.float64)]

    print('=' * 118)
    print('TABLE C2a -- resolution of the Sturm count: smallest relative delta '
          '(delta = rel*(1+|lam|)) such')
    print('            that count(lam-delta)=i and count(lam+delta)=i+1 for ALL '
          'i; "bad@1e-4" = number of')
    print('            eigenvalues whose count is wrong at delta = the judge '
          'criterion-1 tolerance.')
    print('            (max-reduced over %d seeds; nf = never correct down to 1e-12)'
          % args.seeds)
    print('=' * 118)
    print('%4s %-10s %8s %12s %12s %10s %10s %9s' %
          ('n', 'family', 'min gap', 'f32 resol', 'f64 resol', 'f32 bad@1e-4',
           'f64 bad@1e-4', 'W/2 R=15'))
    for fam in fams:
        for n in ns:
            worst32 = 0.0
            worst64 = 0.0
            bad32 = 0
            bad64 = 0
            mingap = np.inf
            W2 = 0.0
            for s in range(args.seeds):
                p = L.prepare(fam, n, s)
                w = p['w_ref']
                mingap = min(mingap, float(np.diff(w).min()))
                r = count_resolution(p['d32'], p['e32'], w, dts)
                a = r['f32'][0]
                b = r['f64'][0]
                worst32 = max(worst32, 1.0 if a is None else a)
                worst64 = max(worst64, 1.0 if b is None else b)
                bad32 = max(bad32, r['f32'][1] or 0)
                bad64 = max(bad64, r['f64'][1] or 0)
                glo, ghi = L.gershgorin(p['d32'], p['e32'])
                W2 = max(W2, (float(ghi) - float(glo)) / 2.0 ** 16)
            print('%4d %-10s %8.1e %12.0e %12.0e %10d %10d %9.2e' %
                  (n, fam, mingap, worst32, worst64, bad32, bad64, W2))
            print('         (%.1fs)' % (time.time() - t0), file=sys.stderr)

    # ---- C2b: what a +/-1 index error costs
    print()
    print('=' * 118)
    print('TABLE C2b -- simulated count error: the closest adjacent pair of '
          'eigenvalues is swapped in the')
    print('            OUTPUT (lam_i <-> lam_{i+1} with their vectors), '
          'everything else exact (shift = fp64 lam)')
    print('=' * 118)
    print('%4s %-10s %10s %10s %10s %10s %10s' %
          ('n', 'family', 'swapped gap', 'gap/tol', 'occ1', 'occ2', 'occ3'))
    for fam in fams:
        for n in ns:
            w1 = w2 = w3 = 0.0
            gmax = 0.0
            gtol = 0.0
            for s in range(args.seeds):
                p = L.prepare(fam, n, s)
                w = p['w_ref']
                lam, V, info = L.solve(p, lam_mode='exact', iters=args.iters,
                                       ortho='gs2')
                lam = np.asarray(lam, dtype=np.float64).copy()
                V = np.asarray(V, dtype=np.float32).copy()
                j = int(np.argmin(np.diff(w)))
                lam[[j, j + 1]] = lam[[j + 1, j]]
                V[:, [j, j + 1]] = V[:, [j + 1, j]]
                o1, o2, o3, rl = L.metrics(p, lam, V)
                w1 = max(w1, o1)
                w2 = max(w2, o2)
                w3 = max(w3, o3)
                g = float(w[j + 1] - w[j])
                if g / (L.TOL1_ATOL + L.TOL1_RTOL * abs(float(w[j]))) > gtol:
                    gtol = g / (L.TOL1_ATOL + L.TOL1_RTOL * abs(float(w[j])))
                    gmax = g
            print('%4d %-10s %10.2e %10.2f %10s %10s %10s' %
                  (n, fam, gmax, gtol, fmt(w1), fmt(w2), fmt(w3)))
    print()


# --------------------------------------------------------------------------
def part_c3(args):
    ns = [int(t) for t in args.n.split(',')]
    gaps = [float(t) for t in args.gap.split(',')]
    iters = [int(t) for t in args.it.split(',')]
    starts = args.start.split(',')
    t0 = time.time()
    acc = {}
    for n in ns:
        for g in gaps:
            for it in iters:
                for st in starts:
                    acc[(n, g, it, st)] = [0.0, 0.0, 0.0, 0, 0]
    for n in ns:
        for g in gaps:
            for s in range(args.seeds):
                p = L.prepare('cluster', n, s, gap=g)
                for it in iters:
                    for st in starts:
                        lam, V, info = L.solve(p, R=15, iters=it, ortho='gs2',
                                               sort_out=bool(args.sort), start=st,
                                               clamp=bool(args.clamp))
                        o1, o2, o3, rl = L.metrics(p, lam, V)
                        d = L.dup_count(p, V)
                        b = acc[(n, g, it, st)]
                        b[0] = max(b[0], o1)
                        b[1] = max(b[1], o2)
                        b[2] = max(b[2], o3)
                        b[3] += 1 if max(o1, o2, o3) > 1 else 0
                        b[4] += 1 if d > 0 else 0
            print('# c3 n=%d gap=%.0e (%.1fs)' % (n, g, time.time() - t0), file=sys.stderr)

    print('=' * 124)
    print('TABLE C3 -- inverse-iteration collapse: all eigenvalues in pairs of '
          'separation `gap`, n slots, R=15,')
    print('            gs2; failure rate = seeds where any criterion > 1 '
          '(seeds=%d, clamp=%d)' % (args.seeds, args.sort))
    print('            "dup" = seeds where two output vectors are the same '
          'eigenvector (collision)')
    print('=' * 124)
    print('%4s %9s %4s %-5s %10s %10s %10s %8s %7s' %
          ('n', 'gap', 'it', 'start', 'occ1', 'occ2', 'occ3', 'failrate', 'dup%'))
    for n in ns:
        for g in gaps:
            for it in iters:
                for st in starts:
                    b = acc[(n, g, it, st)]
                    print('%4d %9.1e %4d %-5s %10s %10s %10s %7.0f%% %6.0f%%' %
                          (n, g, it, st, fmt(b[0]), fmt(b[1]), fmt(b[2]),
                           100.0 * b[3] / args.seeds, 100.0 * b[4] / args.seeds))
            print()
    print('# total wall time %.1f s' % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='c1', choices=['c1', 'c2', 'c3'])
    ap.add_argument('--n', default='16')
    ap.add_argument('--family', default='all')
    ap.add_argument('--seeds', type=int, default=50)
    ap.add_argument('--gap', default='3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6')
    ap.add_argument('--R', default='8,15')
    ap.add_argument('--it', default='1,2,3,5')
    ap.add_argument('--start', default='rand,pos,lane')
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--sort', type=int, default=0)
    ap.add_argument('--clamp', type=int, default=0)
    args = ap.parse_args()
    if args.part == 'c1':
        part_c1(args)
    elif args.part == 'c2':
        part_c2(args)
    else:
        part_c3(args)


if __name__ == '__main__':
    main()


