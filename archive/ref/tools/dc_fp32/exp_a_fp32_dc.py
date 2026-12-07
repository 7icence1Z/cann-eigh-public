# -*- coding: utf-8 -*-
"""实验 A：fp32 分治（D&C）能不能守住 1e-4 的三项判据？

对每个 (n, family, seed)：
  A32 = judge.py:33-72 的 make_A(...) 造出来的 fp32 矩阵（判题读入的就是它）；
  A_eff = 写回 fp32 的那份（judge.py:72），判题的三项判据都在 A_eff 上算；
  Wref  = A_eff 的 fp64 特征值（judge.py:78，判题参考值）。
两条求解通路：
  ① ssyevd  —— scipy.linalg.eigh(A32, driver='evd')，真·fp32 LAPACK D&C（权威参照）；
  ② replica —— dc32lib 里的 fp32 D&C 复刻（可调 SMLSIZ / 收缩阈值）。
输出的 o1/o2/o3 是「实测误差 / 容差」，>1 即判据挂。

用法：
  py -3 exp_a_fp32_dc.py                       # 6 个 n × 5 个数据族 × 20 seed
  py -3 exp_a_fp32_dc.py --seeds 200           # 文档里的 200 seed 全量
  py -3 exp_a_fp32_dc.py --n 256 --family random --seeds 50
"""
import argparse
import sys
import time

import numpy as np
import scipy.linalg as sla

import dc32lib as D

FAMILIES = ['random', 'cluster', 'tight', 'laplacian', 'scaled']
SHAPES = [(15, 1), (16, 1), (50, 3), (64, 4), (200, 3), (256, 4)]


def main():
    ap = argparse.ArgumentParser(description='实验 A：fp32 D&C 三项判据占用率')
    ap.add_argument('--n', type=int, default=None, help='只跑这一个 n（默认跑 6 个真实形状）')
    ap.add_argument('--family', default=None, choices=FAMILIES, help='只跑这一个数据族')
    ap.add_argument('--seeds', type=int, default=20, help='每个单元用多少个 seed（文档用 200）')
    ap.add_argument('--smlsiz', type=int, default=25, help='复刻里用的 SMLSIZ（ilaenv.f:715 给的是 25）')
    args = ap.parse_args()

    ns = [args.n] if args.n else [x[0] for x in SHAPES]
    fams = [args.family] if args.family else FAMILIES
    print('# 实验 A：fp32 D&C 三项判据占用率（实测误差/容差，>1 即挂）')
    print('# 每格 %d 个 seed，SMLSIZ=%d；A_eff 是写回 fp32 的矩阵，Wref 是它的 fp64 特征值'
          % (args.seeds, args.smlsiz))
    print('%-8s %4s | %-22s | %-22s | %-22s' % ('family', 'n', 'fp64 baseline',
                                                'ssyevd(fp32 LAPACK)', 'replica(fp32 D&C)'))
    print('-' * 108)
    allmax = 0.0
    tot_nodes = 0
    tot_fail = 0
    t_start = time.time()
    for n in ns:
        for fam in fams:
            row = {'ssyevd': [0.0] * 3, 'replica': [0.0] * 3, 'ref64': [0.0] * 3}
            wseed = {'ssyevd': None, 'replica': None}
            its, nfail, nodes = [], 0, 0
            for seed in range(args.seeds):
                A32, Aeff = D.make_A(n, fam, seed)
                w_ref = D.reference(Aeff)
                w1, V1 = sla.eigh(A32, driver='evd')      # 真 fp32 ssyevd
                o = D.occupancy(Aeff, w1, V1, w_ref)
                w0, V0 = sla.eigh(Aeff, driver='evd')     # fp64 基线（A 升到 fp64 再解）
                o0 = D.occupancy(Aeff, w0, V0, w_ref)
                row['ref64'] = [max(a, b) for a, b in zip(row['ref64'], o0)]
                if max(o) > max(row['ssyevd']):
                    wseed['ssyevd'] = (seed, o)
                row['ssyevd'] = [max(a, b) for a, b in zip(row['ssyevd'], o)]

                opts = D.DCOpts(prec=D.F32, smlsiz=args.smlsiz, record=True)
                lam, V, stats, _ = D.full_solve(A32, opts, Q_dtype=D.F32)
                o = D.occupancy(Aeff, lam, V, w_ref)
                if max(o) > max(row['replica']):
                    wseed['replica'] = (seed, o)
                row['replica'] = [max(a, b) for a, b in zip(row['replica'], o)]
                s = D.summarise(stats)
                its += [s['iters_mean'], s['iters_max']]
                nfail += s['nfail']
                nodes = s['nodes']
                tot_nodes += s['nodes']
                tot_fail += s['nfail']
            allmax = max(allmax, max(row['ssyevd']), max(row['replica']))
            print('%-8s %4d | %8.2e %8.2e %8.2e | %8.2e %8.2e %8.2e | %8.2e %8.2e %8.2e' % (
                fam, n, row['ref64'][0], row['ref64'][1], row['ref64'][2],
                row['ssyevd'][0], row['ssyevd'][1], row['ssyevd'][2],
                row['replica'][0], row['replica'][1], row['replica'][2]))
    print('-' * 108)
    print('# 累计合并节点 %d 个，久期方程失败（等价 INFO=1）%d 次' % (tot_nodes, tot_fail))
    print('# 全部单元最大占用率 = %.3e（<>1 表示 %s）' % (
        allmax, '判据会被击穿' if allmax > 1 else '判据安全'))
    print('# 用时 %.1f s' % (time.time() - t_start))


if __name__ == '__main__':
    main()
