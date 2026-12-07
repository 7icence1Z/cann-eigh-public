#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_b_rayleigh.py  --  Experiment B: does the Rayleigh quotient buy back
anything, i.e. is  "R=8 + Rayleigh"  >=  "R=15 without"?

Protocol matrix (each row is one complete lambda/vector scheme):

  R8/noRQ/i3     bisection only                 (no Rayleigh quotient)
  R8/RQ/i1..5    bisection + inverse iteration + Rayleigh, 1..5 passes
  R8/RQ/i3/sort  + device-side sort of (lam, v)
  R8/RQ/i3/cnt   + count-guided re-scatter (one extra Sturm pass)
  R10,R12,R15 ... same rows for R=10/12/15

Tables
  B1  detail:  n x family x protocol -> max occ1/occ2/occ3 + #failing seeds
  B2  worst-family matrix: for each protocol, max over the 5 families
  B3  lambda relative error |dlam|/rho
  B4  number of (n,family) combos with a failing seed
  B5  eigenpair collisions (duplicates), max over seeds and #seeds affected

Usage:
  py -3 exp_b_rayleigh.py                        # n=15,16,50,64, 200 seeds
  py -3 exp_b_rayleigh.py --n 64 --seeds 50 --detail 1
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
    return '%8.3e' % x


PROTOCOLS = [
    # label,               R,  rq,    iters, sort, repair, clamp, start
    ('R8/noRQ/i3',         8,  False, 3, 0, 'none',  0, 'rand'),
    ('R8/RQ/i1',           8,  True,  1, 0, 'none',  0, 'rand'),
    ('R8/RQ/i2',           8,  True,  2, 0, 'none',  0, 'rand'),
    ('R8/RQ/i3',           8,  True,  3, 0, 'none',  0, 'rand'),
    ('R8/RQ/i3/clamp',     8,  True,  3, 0, 'none',  1, 'rand'),
    ('R8/RQ/i5/clamp',     8,  True,  5, 0, 'none',  1, 'rand'),
    ('R8/RQ/i3/sort',      8,  True,  3, 1, 'none',  0, 'rand'),
    ('R8/RQ/i3/cl+sort',   8,  True,  3, 1, 'none',  1, 'rand'),
    ('R10/RQ/i3/clamp',    10, True,  3, 0, 'none',  1, 'rand'),
    ('R12/RQ/i3',          12, True,  3, 0, 'none',  0, 'rand'),
    ('R12/RQ/i3/clamp',    12, True,  3, 0, 'none',  1, 'rand'),
    ('R15/noRQ/i3',        15, False, 3, 0, 'none',  0, 'rand'),
    ('R15/RQ/i2',          15, True,  2, 0, 'none',  0, 'rand'),
    ('R15/RQ/i3',          15, True,  3, 0, 'none',  0, 'rand'),
    ('R15/RQ/i3/clamp',    15, True,  3, 0, 'none',  1, 'rand'),
    ('R15/RQ/i5',          15, True,  5, 0, 'none',  0, 'rand'),
    ('R15/RQ/i3/sort',     15, True,  3, 1, 'none',  0, 'rand'),
    ('R15/RQ/i3/cl+sort',  15, True,  3, 1, 'none',  1, 'rand'),
    ('R20/RQ/i3/clamp',    20, True,  3, 0, 'none',  1, 'rand'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='15,16,50,64')
    ap.add_argument('--family', default='all')
    ap.add_argument('--seeds', type=int, default=200)
    ap.add_argument('--detail', type=int, default=0)
    ap.add_argument('--ortho', default='gs2', choices=['none', 'gs1', 'gs2'])
    ap.add_argument('--shift-mode', default='up', choices=['up', 'alt'])
    ap.add_argument('--shift-rel', type=float, default=1e-5)
    args = ap.parse_args()

    ns = [int(t) for t in args.n.split(',')]
    fams = list(L.FAMILIES) if args.family == 'all' else args.family.split(',')
    t0 = time.time()
    K = len(PROTOCOLS)

    res = {}
    for label, *_ in PROTOCOLS:
        for n in ns:
            for fam in fams:
                # occ1, occ2, occ3, rel_lam, nfail, maxdup, ndup_seeds, nnan
                res[(label, n, fam)] = [0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0]

    for n in ns:
        for fam in fams:
            for s in range(args.seeds):
                p = L.prepare(fam, n, s)
                for label, R, rq, iters, sort, repair, clamp, start in PROTOCOLS:
                    lam, V, info = L.solve(p, R=R, iters=iters, rayleigh_q=rq,
                                           ortho=args.ortho, sort_out=bool(sort),
                                           repair=repair, clamp=bool(clamp),
                                           start=start,
                                           shift_mode=args.shift_mode,
                                           shift_rel=args.shift_rel)
                    o1, o2, o3, rl = L.metrics(p, lam, V)
                    d = L.dup_count(p, V)
                    b = res[(label, n, fam)]
                    b[0] = max(b[0], o1)
                    b[1] = max(b[1], o2)
                    b[2] = max(b[2], o3)
                    b[3] = max(b[3], rl)
                    b[4] += 1 if not (max(o1, o2, o3) <= 1) else 0
                    b[7] += 1 if not np.isfinite(o1) else 0
                    b[5] = max(b[5], d)
                    b[6] += 1 if d > 0 else 0
            print('# done n=%d %s (%.1fs)' % (n, fam, time.time() - t0), file=sys.stderr)

    if args.detail:
        print('=' * 122)
        print('TABLE B1 -- detail: max occupancy over %d seeds '
              '(ortho=%s, shift=%s, shift_rel=%g)' %
              (args.seeds, args.ortho, args.shift_mode, args.shift_rel))
        print('=' * 122)
        print('%4s %-10s %-15s %10s %10s %10s %8s %6s' %
              ('n', 'family', 'protocol', 'occ1', 'occ2', 'occ3', 'fail', 'dup'))
        for n in ns:
            for fam in fams:
                for label, *_ in PROTOCOLS:
                    b = res[(label, n, fam)]
                    print('%4d %-10s %-15s %10s %10s %10s %8d %6d' %
                          (n, fam, label, fmt(b[0]), fmt(b[1]), fmt(b[2]),
                           int(b[4]), int(b[5])))
                print()

    print('=' * 122)
    print('TABLE B2 -- worst family: max over {%s} of each occupancy' % (','.join(fams),))
    print('          ortho=%s  shift=%s  shift_rel=%g  seeds=%d' %
          (args.ortho, args.shift_mode, args.shift_rel, args.seeds))
    print('=' * 122)
    hdr = '%-15s' % 'protocol'
    for n in ns:
        hdr += ' | n=%-3d occ1    occ2    occ3' % n
    print(hdr)
    for label, *_ in PROTOCOLS:
        line = '%-15s' % label
        for n in ns:
            w1 = max(res[(label, n, f)][0] for f in fams)
            w2 = max(res[(label, n, f)][1] for f in fams)
            w3 = max(res[(label, n, f)][2] for f in fams)
            line += ' | %8.3e %7.3e %7.3e' % (w1, w2, w3)
        print(line)

    print()
    print('TABLE B3 -- lambda relative error max|dlam|/rho (max over seeds+fams)')
    print('%-15s' % 'protocol' + ''.join(' | n=%-3d ' % n for n in ns))
    for label, *_ in PROTOCOLS:
        print('%-15s' % label + ''.join(
            ' | %.2e' % max(res[(label, n, f)][3] for f in fams) for n in ns))

    print()
    print('TABLE B4 -- (n,family) combos with >=1 failing seed   [out of %d]' % len(fams))
    print('%-15s' % 'protocol' + ''.join(' | n=%-3d' % n for n in ns))
    for label, *_ in PROTOCOLS:
        print('%-15s' % label + ''.join(
            ' | %5d' % sum(1 for f in fams if res[(label, n, f)][4] > 0) for n in ns))

    print()
    print('TABLE B5 -- eigenpair collisions: max over (families,seeds) of dup, and '
          'number of seeds with dup>0 (summed over families)')
    print('%-15s' % 'protocol' + ''.join(' | n=%-3d maxdup/nseed' % n for n in ns))
    for label, *_ in PROTOCOLS:
        print('%-15s' % label + ''.join(
            ' | %5d /%5d' % (max(res[(label, n, f)][5] for f in fams),
                             sum(res[(label, n, f)][6] for f in fams)) for n in ns))

    print('TABLE B6 -- seeds whose output is not finite (fp32 divide by zero: '
          'an exactly zero\n            Thomas pivot, or a fully collapsed vector) '
          '-- summed over families, out of %d' % (args.seeds * len(fams)))
    print('%-15s' % 'protocol' + ''.join(' | n=%-3d nnan' % n for n in ns))
    for label, *_ in PROTOCOLS:
        print('%-15s' % label + ''.join(
            ' | %8d' % sum(res[(label, n, f)][7] for f in fams) for n in ns))

    print('# total wall time %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()

