#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e4b_dc32.py -- 矛盾 4 的第一张表：用文档丙自己的库（dc32lib）复现他 §1.2 的
scaled 表格，并补上他没报的两列（中位数、失败率）。

丙的 §1.2 表（200 seed 取 max 占用率）：
    n  = 15 / 16 / 50 / 64 / 200 / 256
    o1 = 1.14 / 1.36 / 4.44 / 3.61 / 8.07 / 7.36
本脚本只读导入 ref/tools/dc_fp32/dc32lib.py，不改它。

Usage:  py -3 e4b_dc32.py --n 15,16,50,64,200,256 --seeds 200
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      '..', 'dc_fp32'))

TOL1_ATOL = 1e-4
TOL1_RTOL = 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='15,16,50,64,200,256')
    ap.add_argument('--seeds', type=int, default=200)
    args = ap.parse_args()

    sys.path.insert(0, DC_DIR)
    import dc32lib as D

    print('# e4b_dc32.py  seeds=%d  (doc C\'s own dc32lib.make_A, driver=evd)' % args.seeds)
    print('# occ1 = max|lam - w_ref| / (1e-4 + 1e-4|w_ref|), w_ref = fp64 exact of A_eff')
    print('%5s %11s %11s %11s %9s %9s %9s'
          % ('n', 'occ1 max', 'occ1 med', 'frac>1', '||A||_2', 'min|lam|', 'doc C'))
    print('-' * 74)
    claim = {15: 1.14, 16: 1.36, 50: 4.44, 64: 3.61, 200: 8.07, 256: 7.36}
    for n in [int(t) for t in str(args.n).split(',')]:
        vals = []
        An = lm = float('nan')
        for s in range(args.seeds):
            A_in, A_eff = D.make_A(n, 'scaled', s)
            Ai = np.asarray(A_in, dtype=np.float32)
            w_ref = D.reference(A_eff)
            w, V = sla.eigh(Ai, driver='evd')
            w = np.asarray(w, dtype=np.float64)
            occ = np.max(np.abs(w - w_ref) / (TOL1_ATOL + TOL1_RTOL * np.abs(w_ref)))
            vals.append(float(occ))
            An = float(np.linalg.norm(np.asarray(A_eff, dtype=np.float64), 2))
            lm = float(np.min(np.abs(w_ref)))
        v = np.asarray(vals)
        print('%5d %11.3e %11.3e %9.3f %9.3e %9.3e %9.2f'
              % (n, v.max(), np.median(v), np.mean(v > 1.0), An, lm, claim.get(n, float('nan'))))


if __name__ == '__main__':
    main()
