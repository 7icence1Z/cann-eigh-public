#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e4_breakdown.py -- 矛盾 4：`scaled` 族（×1e3）上纯 fp32 是不是"必然超容差"？
击穿阈值在哪里？

文档丙 W571y_DC_FP32.md §1.2：scaled（×1e3，dc32lib 定义）纯 fp32 的 occ1
   = 1.14 / 1.36 / 4.44 / 3.61 / 8.07 / 7.36（n=15/16/50/64/200/256，200 seed 最大）。
文档乙 LIT_MIXED_PRECISION_EIG.md：×1e3 下 fp32 占用率只有 3e-4~6e-4
   （通过，余量 ~2000×），只有 min|λ| ≪ ‖A‖ 时才挂。

判决表是三档而不是一档：
   接 max over seeds（文档丙的口径） / 中位数 seed / 占用率>1 的 seed 比例
最后一档是两份文档都没有的，但它决定 "必然" 还是 "偶发"。

另外三件事：
 (a) 扫 min|λ|/‖A‖₂ 找击穿阈值；
 (b) 三个 LAPACK fp32 驱动（ssyev=QR / ssyevd / ssyevr）互相对照，
     检验"换任何 fp32 算法都一样"；
 (c) 两种参考口径都报：R1 = A32 精确谱（算法误差），R2 = 未舍入谱（端到端）。

Usage:  py -3 e4_breakdown.py --n 64,256 --seeds 5 --fams 200
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

RATIOS = (1.0, 1e-1, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6, 1e-7, 1e-8)


def occ1_pair(A32, A64=None, driver='evd'):
    w_ref, _ = C.reference(A32)
    w1, _ = sla.eigh(A32, driver=driver)
    w1 = np.asarray(w1, dtype=C.F64)
    o1 = float(np.max(np.abs(w1 - w_ref) / (C.TOL1_ATOL + C.TOL1_RTOL * np.abs(w_ref))))
    if A64 is None:
        A64 = np.asarray(A32, dtype=C.F64)
    w_true = C.reference_pre_round(A64)
    o2 = float(np.max(np.abs(w1 - w_true) / (C.TOL1_ATOL + C.TOL1_RTOL * np.abs(w_true))))
    An = float(np.linalg.norm(np.asarray(A32, dtype=C.F64), 2))
    lm = float(np.min(np.abs(w_ref)))
    return o1, o2, An, lm


def triple(v):
    v = np.asarray(v)
    return float(np.max(v)), float(np.median(v)), float(np.mean(v > 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='64,256')
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--fams', type=int, default=200)
    args = ap.parse_args()
    ns = [int(t) for t in str(args.n).split(',')]

    print('# e4_breakdown.py n=%s sweep-seeds=%d family-seeds=%d eps32=%.4e '
          '1e-4/eps32=%.1f' % (args.n, args.seeds, args.fams, C.EPS32,
                               C.TOL1_ATOL / C.EPS32))
    print('# occ1 = max|lam-w_ref|/(1e-4+1e-4|w_ref|)  >1 = FAIL')
    print()

    for n in ns:
        print('=' * 100)
        print('(a) n=%d 击穿扫描:  A = An*Q diag(linspace(r,1,n)) Q^T, min|lam|/||A|| = r'
              % n)
        print('%9s %11s %11s %11s %11s %11s'
              % ('r', '|lam_min|', 'occ1 An=1e3', '|lam_min|', 'occ1 An=2sqn*1e3', ''))
        print('-' * 100)
        for r in RATIOS:
            out = []
            for An_scale in (1.0e3, 2.0 * np.sqrt(n) * 1e3):
                m1 = 0.0
                lmin = float('nan')
                for s in range(args.seeds):
                    ev = np.linspace(r, 1.0, n)
                    A64 = C.make_prescribed(n, s, ev, scale=An_scale)
                    A32 = A64.astype(C.F32)
                    o1, _, Ann, _ = occ1_pair(A32, A64)
                    m1 = max(m1, o1)
                    lmin = r * Ann
                out.append((lmin, m1))
            print('%9.1e %11.2e %11.3e   %11.2e %11.3e'
                  % (r, out[0][0], out[0][1], out[1][0], out[1][1]))
        print()

        print('=' * 100)
        print('(b) n=%d 真实族，%d seed：max / median / frac(occ1>1)' % (n, args.fams))
        print('%-24s %10s %10s %11s %11s %11s'
              % ('family', '||A||_2', 'min|lam|', 'occ1 max', 'occ1 med', 'frac>1'))
        print('-' * 100)
        fams = [('judge scaled 1e3', lambda nn, s: C.make_family('scaled', nn, s)),
                ('dc32 scaled 1e3', C.make_dc_scaled),
                ('judge random', lambda nn, s: C.make_family('random', nn, s)),
                ('judge laplacian', lambda nn, s: C.make_family('laplacian', nn, s))]
        for name, maker in fams:
            vals = []
            An = lm = float('nan')
            for s in range(args.fams):
                A32 = maker(n, s)
                o1, _, Ann, lmm = occ1_pair(A32)
                vals.append(o1)
                An, lm = Ann, lmm
            mx, md, fr = triple(vals)
            print('%-24s %10.3e %10.3e %11.3e %11.3e %11.3f'
                  % (name, An, lm, mx, md, fr))
        print()

        print('=' * 100)
        print('(c) n=%d 换驱动：ssyev(QR) / ssyevd(D&C) / ssyevr(MRRR)，dc32 scaled 1e3'
              % n)
        print('%-12s %11s %11s %11s' % ('driver', 'occ1 max', 'occ1 med', 'frac>1'))
        print('-' * 100)
        for drv, tag in (('ev', 'ssyev/QR'), ('evd', 'ssyevd'), ('evr', 'ssyevr/MRRR')):
            vals = []
            for s in range(args.fams):
                A32 = C.make_dc_scaled(n, s)
                o1, _, _, _ = occ1_pair(A32, driver=drv)
                vals.append(o1)
            mx, md, fr = triple(vals)
            print('%-12s %11.3e %11.3e %11.3f' % (tag, mx, md, fr))
        print()


if __name__ == '__main__':
    main()
