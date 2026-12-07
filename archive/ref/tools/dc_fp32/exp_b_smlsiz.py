# -*- coding: utf-8 -*-
"""实验 B：SMLSIZ 到底影不影响精度？

ilaenv.f:715 里 SMLSIZ 是无条件写死的 25，与精度无关（fp32/fp64 都是 25）。
于是 n=256 时：底部 16 个 25×25 块（实际是 25/25/25/...) + 4 层合并。
本实验把 SMLSIZ 改成 {8,16,25,32,64}，在 5 个数据族上量：
  ① 三项判据占用率（判据会不会被击穿）；
  ② 每层久期方程的迭代次数（合并层数变了，久期方程变得更难还是更容易）；
  ③ 合并节点数、收缩后规模 K/N、GEMM flop。
参照系：真 fp32 LAPACK D&C（scipy eigh driver='evd'，内部 SMLSIZ=25）。

用法：
  py -3 exp_b_smlsiz.py                        # n ∈ {64,200,256}，各 10 seed
  py -3 exp_b_smlsiz.py --n 256 --seeds 100
"""
import argparse
import time

import numpy as np
import scipy.linalg as sla

import dc32lib as D

FAMILIES = ['random', 'cluster', 'tight', 'laplacian', 'scaled']
SMLSIZS = [8, 16, 25, 32, 64]


def main():
    ap = argparse.ArgumentParser(description='实验 B：SMLSIZ 对精度的影响')
    ap.add_argument('--n', type=int, default=None, help='只跑这一个 n（默认 64/200/256）')
    ap.add_argument('--family', default=None, choices=FAMILIES)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--prec', default='fp32', choices=['fp32', 'fp64'])
    args = ap.parse_args()

    prec = D.F32 if args.prec == 'fp32' else D.F64
    ns = [args.n] if args.n else [64, 200, 256]
    fams = [args.family] if args.family else FAMILIES
    print('# 实验 B：SMLSIZ 敏感度（%s 工作精度，A32 输入不变）' % args.prec)
    print('# o1/o2/o3 = 实测误差/容差（>1 即挂）；it=久期方程平均迭代数，K/N=收缩后规模占比')
    print('%-8s %4s %6s | %-24s | %5s %5s %6s %6s %10s' % (
        'family', 'n', 'smlsiz', 'o1max o2max o3max', 'nodes', 'it', 'itmax', 'K/N', 'flop'))
    print('-' * 96)
    t0 = time.time()
    overall = {}
    for n in ns:
        for fam in fams:
            for sm in SMLSIZS:
                o = np.zeros(3)
                nodes = it = itmax = 0
                kn = flop = 0.0
                nfail = 0
                for seed in range(args.seeds):
                    A32, Aeff = D.make_A(n, fam, seed)
                    w_ref = D.reference(Aeff)
                    opts = D.DCOpts(prec=prec, smlsiz=sm, record=True)
                    lam, V, stats, _ = D.full_solve(A32, opts)
                    oo = D.occupancy(Aeff, lam, V, w_ref)
                    o = np.maximum(o, oo)
                    s = D.summarise(stats)
                    nodes += s['nodes']
                    it += s['iters_mean']
                    itmax = max(itmax, s['iters_max'])
                    kn += s['K_over_N']
                    flop += s['flop']
                    nfail += s['nfail']
                cnt = float(args.seeds)
                print('%-8s %4d %6d | %8.2e %8.2e %8.2e | %5.1f %5.2f %6d %6.3f %10.2e%s' % (
                    fam, n, sm, o[0], o[1], o[2], nodes / cnt, it / cnt, itmax,
                    kn / cnt, flop / cnt, '  fail=%d' % nfail if nfail else ''))
                overall[(n, sm)] = max(overall.get((n, sm), 0.0), o.max())
            print('-' * 96)
    print('# 全表最大占用率 %.3e' % max(overall.values()))
    print('# 用时 %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
