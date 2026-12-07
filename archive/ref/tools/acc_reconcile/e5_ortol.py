#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e5_ortol.py -- 矛盾 5：ORTOL = 1e-3·‖T‖₁ 够不够？

文档丁 LIT_SPECTRAL_SLICING.md：dstein 的局部 MGS 只在 gap ≤ ORTOL = 1e-3‖T‖₁ 的
   簇内做，因为角度界 |vᵢᵀvⱼ| ≲ ε‖A‖/gap，gap > 1e-3‖A‖ 时已经 < 1e-4，所以够；
   建议抬到 2e-3‖A‖。
本实验的判据是文档要求的判据②：‖VᵀV−I‖_F ≤ 1e-4。它是 **Frobenius** 范数，
把 n(n−1)/2 个 |vᵢᵀvⱼ| 平方后求和，所以"每一对都 < 1e-4"远不够：
每一对要 ≲ 1e-4/√(n(n−1)/2)（n=64: 9.1e-6；n=256: 5.5e-7）。
ORTOL 该取多大，由这个数决定，不是由 1e-4 决定。这是本实验要量出来的东西。

A 部分：五个标准族 × n 网格 × ORTOL 倍数，全部共享同一批逆迭代向量。
B 部分：可控 gap 的成对谱（make_pairs），扫 gap 找 ORTOL=1e-3‖T‖₁ 的**漏网窗口**。
C 部分：同样 gap，但只有 1 对紧（其余宽敞）——验证 Frobenius 累加效应。

Usage:
  py -3 e5_ortol.py --n 15,16,50,64,200,256 --seeds 3
  py -3 e5_ortol.py --skip-a
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import pipeline as P

MULTS = (1e-3, 2e-3, 1e-2, 1e-1, 0.3, 1.0, 2.0)
GAPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6, 1e-7)


def one(A, args):
    """Return dict of ortho-variant -> (occ2, pair) for a single matrix."""
    base = P.solve(A, R=args.R, iters=args.iters, ortho='none', seed=0)
    Q, Y0, lam = base['Q'], base['Y'], base['lam']
    T1 = C.t_norm1(base['d'], base['e'])
    out = {}
    Yv = C.gram_schmidt(Y0, 2, norm='pass')
    V = (Q @ Yv).astype(C.F32)
    out['gs2'] = (C.occ2_of(V)[1], C.orth_pair(V))
    Yv = C.normalize_cols(Y0)
    V = (Q @ Yv).astype(C.F32)
    out['none'] = (C.occ2_of(V)[1], C.orth_pair(V))
    for m in MULTS:
        Yv = C.local_mgs(Y0, np.asarray(lam, dtype=C.F64), m * T1, passes=2)
        V = (Q @ Yv).astype(C.F32)
        out[m] = (C.occ2_of(V)[1], C.orth_pair(V))
    return out, T1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='15,16,50,64,200,256')
    ap.add_argument('--fams', default='random,cluster,tight,laplacian,scaled')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--R', type=int, default=15)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--skip-a', action='store_true')
    ap.add_argument('--skip-b', action='store_true')
    args = ap.parse_args()
    ns = [int(t) for t in str(args.n).split(',')]
    t0 = time.time()

    print('# e5_ortol.py n=%s fams=%s seeds=%d R=%d iters=%d'
          % (args.n, args.fams, args.seeds, args.R, args.iters))
    print('# occ2 = ||V^T V - I||_F / 1e-4 (>1 = FAIL);  pair = max|v_i^T v_j|')
    print('# per-pair budget for criterion 2: 1e-4/sqrt(n(n-1)/2)')

    if not args.skip_a:
        for n in ns:
            print()
            print('=' * 100)
            print('A) n=%d  sqrt(n(n-1))=%.1f  per-pair budget=%.2e'
                  % (n, np.sqrt(n * (n - 1)), C.TOL2 / np.sqrt(n * (n - 1) / 2.0)))
            for fam in str(args.fams).split(','):
                acc = {}
                for s in range(args.seeds):
                    A = C.make_family(fam, n, s)
                    o, T1 = one(A, args)
                    for k, v in o.items():
                        acc.setdefault(k, []).append(v)
                print('  family=%-10s ||T||_1=%.2e' % (fam, T1))
                print('     %-14s %10s %10s %10s' % ('ortho', 'occ2 max', 'pair max', 'verdict'))
                for k in ['none', 'gs2'] + list(MULTS):
                    if k not in acc:
                        continue
                    tag = {'none': '0 (none)', 'gs2': 'gs2 global'}.get(
                        k, '%.0e*|T|1' % k if isinstance(k, float) else str(k))
                    om = max(x[0] for x in acc[k])
                    pm = max(x[1] for x in acc[k])
                    print('     %-14s %10.3e %10.3e %10s'
                          % (tag, om, pm, 'FAIL' if om > 1 else 'pass'))

    if not args.skip_b:
        for n in (64, 256):
            if n not in ns:
                continue
            for npair_tag, npair in (('all n/2 pairs tight', None), ('only 1 pair tight', 1)):
                print()
                print('=' * 100)
                print('B) n=%d  成对谱，%s；gap/||A||=gap（||A||_2=1）' % (n, npair_tag))
                print('   %8s %10s %10s %10s %10s %10s'
                      % ('gap', 'ortol=0', '1e-3', '2e-3', '1e-1', 'gs2 glob'))
                print('   ' + '-' * 76)
                for g in GAPS:
                    row = []
                    for key in ('none', 1e-3, 2e-3, 1e-1, 'gs2'):
                        m = 0.0
                        for s in range(args.seeds):
                            A = C.make_pairs(n, s, g, npair=npair)
                            o, T1 = one(A, args)
                            m = max(m, o[key][0])
                        row.append(m)
                    mark = ''
                    if row[1] > 1 and row[0] > 1:
                        mark = '  <- 1e-3 漏网'
                    print('   %8.1e %10.3e %10.3e %10.3e %10.3e %10.3e%s'
                          % (g, row[0], row[1], row[2], row[3], row[4], mark))

    print('\n# wall %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
