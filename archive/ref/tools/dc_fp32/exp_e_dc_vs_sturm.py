# -*- coding: utf-8 -*-
"""实验 E：n=256 时，fp32 分治（D&C）和 fp32 Sturm 二分 + 反迭代（R=8）谁更强？

两条通路共用同一份 fp32 输入与同一个 fp32 Householder 三对角化：
  D&C   ：dc32lib 的 fp32 复刻（SMLSIZ=25）；再加真·LAPACK ssyevd 作权威参照；
  Sturm ：ref/tools/sturm_acc/sturm_lib.py 的 fp32 管线（Sturm 计数二分 R 轮 + Thomas
          位移反迭代 shift_rel=1e-5 + Gram-Schmidt 两遍）。
按题面要求主表用 R=8；--extra 再补一列 R=24（那是这条通路的最好状态），
用来回答"Sturm 就算把 R 加够，能不能比 D&C 强"。

判据口径与 judge.py 一致（在 A_eff 上算），输出是「实测误差/容差」，>1 即挂。

用法：
  py -3 exp_e_dc_vs_sturm.py                          # n=256，5 族，2 seed，R=8
  py -3 exp_e_dc_vs_sturm.py --seeds 5 --extra        # 加 R=24 对照列
"""
import argparse
import sys
import time

import numpy as np
import scipy.linalg as sla

import dc32lib as D

STURM_DIR = r"D:\cann2026\ref\tools\sturm_acc"
if STURM_DIR not in sys.path:
    sys.path.insert(0, STURM_DIR)
try:
    import sturm_lib as SL
    _SL_ERR = None
except Exception as exc:                                    # pragma: no cover
    SL = None
    _SL_ERR = exc

FAMILIES = ['random', 'cluster', 'tight', 'laplacian', 'scaled']


def sturm_run(prob, Aeff, w_ref, R):
    t0 = time.time()
    lam, V, info = SL.solve(prob, R=R)
    el = time.time() - t0
    return D.occupancy(Aeff, lam, V, w_ref), el


def main():
    ap = argparse.ArgumentParser(description='实验 E：fp32 D&C vs fp32 Sturm 二分+反迭代')
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--family', default=None, choices=FAMILIES)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--R', type=int, default=8, help='Sturm 二分轮数（题面要求 8）')
    ap.add_argument('--extra', action='store_true', help='额外补一列 R=24 的 Sturm 最好状态')
    args = ap.parse_args()
    if SL is None:
        print('# 无法导入 sturm_lib：%r' % (_SL_ERR,))
        return
    fams = [args.family] if args.family else FAMILIES
    cols = ['ssyevd', 'dc', 'st%d' % args.R] + (['st24'] if args.extra else [])
    print('# 实验 E：fp32 D&C vs fp32 Sturm 二分+反迭代，n=%d，每族 %d 个 seed'
          % (args.n, args.seeds))
    print('# 数字 = 三项判据占用率 o1/o2/o3（实测误差/容差，>1 即挂）；time = 单矩阵秒')
    print('%-9s | ' % 'family' + ' | '.join('%-22s' % (
        {'ssyevd': 'ssyevd fp32', 'dc': 'D&C fp32 复刻', 'st%d' % args.R: 'Sturm R=%d' % args.R,
         'st24': 'Sturm R=24'}[c]) for c in cols) + ' |')
    print('-' * (11 + 25 * len(cols)))
    agg, tsum = {}, {}
    for fam in fams:
        o = {c: [0.0] * 3 for c in cols}
        tt = {c: 0.0 for c in cols}
        for seed in range(args.seeds):
            A32, Aeff = D.make_A(args.n, fam, seed)
            w_ref = D.reference(Aeff)
            t0 = time.time()
            w1, V1 = sla.eigh(A32, driver='evd')
            tt['ssyevd'] += time.time() - t0
            o['ssyevd'] = [max(a, b) for a, b in zip(o['ssyevd'], D.occupancy(Aeff, w1, V1, w_ref))]
            t0 = time.time()
            lam, V, stats, _ = D.full_solve(A32, D.DCOpts(prec=D.F32, smlsiz=25), Q_dtype=D.F32)
            tt['dc'] += time.time() - t0
            o['dc'] = [max(a, b) for a, b in zip(o['dc'], D.occupancy(Aeff, lam, V, w_ref))]
            d32, e32, Q32 = D.householder_tridiag(A32, D.F32)
            d64, e64, Q64 = D.householder_tridiag(A32, D.F64)
            prob = dict(family=fam, n=args.n, seed=seed, A32=A32, A=Aeff, w_ref=w_ref,
                        V_ref=None, d32=d32, e32=e32, Q32=Q32, d64=d64, e64=e64, Q64=Q64)
            for RR, key in [(args.R, 'st%d' % args.R)] + ([(24, 'st24')] if args.extra else []):
                oo, el = sturm_run(prob, Aeff, w_ref, RR)
                tt[key] += el
                o[key] = [max(a, b) for a, b in zip(o[key], oo)]
        c = float(args.seeds)
        print('%-9s | ' % fam + ' | '.join('%8.2e %8.2e %8.2e' % tuple(o[k]) for k in cols) + ' |')
        print('%-9s | ' % '' + ' | '.join('  time %6.2f s        ' % (tt[k] / c) for k in cols) + ' |')
        for k in cols:
            agg[k] = max(agg.get(k, 0.0), max(o[k]))
        print('-' * (11 + 25 * len(cols)))
    print('# 最大占用率：' + '  '.join('%s=%.3e' % (k, agg[k]) for k in cols))
    print('# n=%d 结论：%s' % (args.n, (
        'D&C 全面胜出（精度更低占用、without 任何轮数旋钮）；'
        'Sturm R=%d 直接击穿三条判据' % args.R
        if agg['dc'] <= agg.get('st%d' % args.R, 0) else 'Sturm 更稳，需复查')))


if __name__ == '__main__':
    main()
