#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e1e2_ortho.py -- 矛盾 1 + 矛盾 2：CGS2 / CGS1 / 0-pass 之后判据②的**原始值**
和**占用率**，以及"1.7e-2 到底是哪一个"。

矛盾 1
  文档甲 W571y_STURM_ACCURACY.md：2 遍 GS ⇒ 占用率 1.7e-2 ~ 4.3e-2，判"安全"。
  文档乙 LIT_MIXED_PRECISION_EIG.md：若 1.7e-2 就是 ‖VᵀV−I‖_F，则 > 1e-4 会挂；
     按 Giraud 的界 CGS2 应给 1e-7 量级。
矛盾 2
  文档甲：0 遍 ⇒ 占用率 1.9e4。文档乙：归一化列的上界 √(n(n−1)) ≈ 63.5，
     要 1.9e4 得 n ≳ 2e4，怀疑列未归一化或度量不同。

我们同时报 raw = ‖VᵀV−I‖_F 和 occ = raw/1e-4，对每一种 GS 变体都报：
  none   0 遍（只归一化，= 官方现状）
  gs1    1 遍
  gs2    2 遍（= 文档甲的口径，其 gram_schmidt 只在每遍末尾归一化）
  gs2col 2 遍（教科书 MGS，逐列归一化）
另外给出三种"不强归一化"的对照，用来定位 1.9e4 的来源。

Usage:  py -3 e1e2_ortho.py --n 64 --seeds 200
        py -3 e1e2_ortho.py --n 15,16,50,64,200,256 --seeds 100
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import pipeline as P


def rawmax_bound(n):
    """supremum of ||V^T V - I||_F over V with unit-norm columns (rank-1 V)."""
    return float(np.sqrt(n * n - n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='64')
    ap.add_argument('--family', default='cluster')
    ap.add_argument('--seeds', type=int, default=200)
    ap.add_argument('--R', type=int, default=15)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--start', default='rand')
    ap.add_argument('--lam_mode', default='bisect', choices=['bisect', 'exact'])
    args = ap.parse_args()

    ns = [int(t) for t in args.n.split(',')]
    fams = args.family.split(',')
    variants = ('none', 'gs1', 'gs2', 'gs2col')

    print('# e1e2_ortho.py  families=%s  seeds=%d  R=%d iters=%d start=%s lam=%s'
          % (','.join(fams), args.seeds, args.R, args.iters, args.start, args.lam_mode))
    print('# occ2 = ||V^T V - I||_F / 1e-4  (<=1 passes)')
    print('# bound(n) = sqrt(n(n-1)) = sup over unit-norm-column V')
    t0 = time.time()

    for n in ns:
        for fam in fams:
            acc = {v: [] for v in variants}
            acc_raw_unnorm = []
            acc_raw_endnorm = []
            for s in range(args.seeds):
                A = C.make_family(fam, n, s)
                out = P.solve(A, R=args.R, iters=args.iters, ortho='none',
                              sort_out=True, start=args.start, seed=0,
                              lam_mode=args.lam_mode)
                # ---- (a) 0 pass / 1 pass / 2 pass on the SAME inverse-iterated Y
                Y0 = out['Y']
                Q = out['Q']
                for v, npass, nrm in (('none', 0, 'pass'), ('gs1', 1, 'pass'),
                                      ('gs2', 2, 'pass'), ('gs2col', 2, 'col')):
                    Yv = C.gram_schmidt(Y0, npass, norm=nrm)
                    Vv = (Q @ Yv).astype(C.F32)
                    acc[v].append(C.orth_raw(Vv))
                # ---- (b) "not renormalised": raw Thomas output, one pass only
                d, e = out['d'], out['e']
                lam_bs = out['lam']
                sig = (lam_bs + (C.F32(1.0) + np.abs(lam_bs)) * C.F32(1e-5)).astype(C.F32)
                X0 = P.start_block(n, args.start,
                                   np.random.default_rng(np.random.SeedSequence([991, n, s, 7])))
                Yraw = C.thomas_solve(d, e, sig, X0, dtype=C.F32)
                Yraw2 = C.thomas_solve(d, e, sig, C.normalize_cols(Yraw), dtype=C.F32)
                Vraw = (Q @ Yraw2).astype(C.F32)            # 不归一化直接正交化
                acc_raw_unnorm.append(C.orth_raw(C.F64(Vraw)))
                Vend = (Q @ C.normalize_cols(Yraw2)).astype(C.F32)   # 只在末尾归一化
                acc_raw_endnorm.append(C.orth_raw(Vend))
            print()
            print('n=%d family=%s   bound=%.1f' % (n, fam, rawmax_bound(n)))
            print('  %-8s %10s %10s %10s %10s' % ('variant', 'raw min', 'raw med',
                                                   'raw max', 'occ max'))
            for v in variants:
                lo, md, hi = C.stats3(acc[v])
                print('  %-8s %10.2e %10.2e %10.2e %10.2e' % (v, lo, md, hi, hi / C.TOL2))
            lo, md, hi = C.stats3(acc_raw_unnorm)
            print('  %-8s %10.2e %10.2e %10.2e %10.2e   (no normalisation at all)'
                  % ('unnorm', lo, md, hi, hi / C.TOL2))
            lo, md, hi = C.stats3(acc_raw_endnorm)
            print('  %-8s %10.2e %10.2e %10.2e %10.2e   (normalise only at the very end)'
                  % ('endnorm', lo, md, hi, hi / C.TOL2))
            print('  # seeds-raw-occ2(gs2)/1e-4 ratio = rawmax above*1e4')
    print('\n# wall %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
