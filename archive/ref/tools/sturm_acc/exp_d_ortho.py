#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_d_ortho.py  --  Experiment D: how many Gram-Schmidt passes are needed?

Variants
  none    no orthogonalization at all (what the Rayleigh quotient alone gives)
  gs1     one modified Gram-Schmidt pass
  gs2     two passes (re-orthogonalization, the current kernel behaviour)
  gs2r    gs2 followed by one more inverse-iteration pass on the rejected
          (nearly dependent) columns -- explicit re-start of a collapsed lane

Reports, per (n, family, variant): occ2 (the judge criterion-2 occupancy),
occ3 and the collision count, max-reduced over seeds.

Usage
  py -3 exp_d_ortho.py --n 16,64 --seeds 200
  py -3 exp_d_ortho.py --n 64 --family tight --seeds 50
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
    ap.add_argument('--n', default='16,64')
    ap.add_argument('--family', default='all')
    ap.add_argument('--seeds', type=int, default=200)
    ap.add_argument('--R', type=int, default=15)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--clamp', type=int, default=1)
    ap.add_argument('--sort', type=int, default=1)
    ap.add_argument('--gap', default='2.5e-4,1e-5',
                    help='gaps used for the extra family "pair"')
    args = ap.parse_args()

    ns = [int(t) for t in args.n.split(',')]
    fams = list(L.FAMILIES) if args.family == 'all' else args.family.split(',')
    gaps = [float(t) for t in args.gap.split(',')]
    variants = ('none', 'gs1', 'gs2', 'gs2+clean')
    t0 = time.time()

    acc = {}
    for n in ns:
        for fam in fams:
            keys = [('pair', g) for g in gaps] if fam == 'pair' else [(fam, None)]
            for key in keys:
                for v in variants:
                    acc[(n, key, v)] = [0.0, 0.0, 0.0, 0, 0]

    for n in ns:
        for fam in fams:
            keys = [('pair', g) for g in gaps] if fam == 'pair' else [(fam, None)]
            for s in range(args.seeds):
                for f, g in keys:
                    p = L.prepare(f, n, s, gap=g)
                    for v in variants:
                        lam, V, info = L.solve(p, R=args.R, iters=args.iters,
                                               ortho='gs2' if v.endswith('clean') else v,
                                               clamp=bool(args.clamp),
                                               post_gs=1 if v.endswith('clean') else 0,
                                               sort_out=bool(args.sort))
                        o1, o2, o3, rl = L.metrics(p, lam, V)
                        d = L.dup_count(p, V)
                        b = acc[(n, (f, g), v)]
                        b[0] = max(b[0], o2)
                        b[1] = max(b[1], o3)
                        b[2] = max(b[2], o1)
                        b[3] = max(b[3], d)
                        b[4] += 1 if not (max(o1, o2, o3) <= 1) else 0
            print('# done n=%d %s (%.1fs)' % (n, fam, time.time() - t0), file=sys.stderr)

    print('=' * 112)
    print('TABLE D -- orthogonalization: none / one pass / two passes; '
          'R=%d iters=%d clamp=%d seeds=%d'
          % (args.R, args.iters, args.clamp, args.seeds))
    print('          occ2 = ||V^T V - I||_F / 1e-4   (criterion 2, must be <= 1)')
    print('=' * 112)
    print('%4s %-12s %-6s %10s %10s %10s %7s %6s' %
          ('n', 'family', 'ortho', 'occ2', 'occ3', 'occ1', 'dup', 'fail%'))
    for n in ns:
        for fam in fams:
            keys = [('pair', g) for g in gaps] if fam == 'pair' else [(fam, None)]
            for key in keys:
                for v in variants:
                    b = acc[(n, key, v)]
                    nm = key[0] + ('' if key[1] is None else ' gap%.0e' % key[1])
                    print('%4d %-12s %-6s %10s %10s %10s %7d %5.0f%%' %
                          (n, nm, v, fmt(b[0]), fmt(b[1]), fmt(b[2]),
                           int(b[3]), 100.0 * b[4] / args.seeds))
                print()
    print('# total wall time %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()

