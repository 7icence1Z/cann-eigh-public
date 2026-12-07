# -*- coding: utf-8 -*-
"""实验 C：收缩阈值 TOL 从 8*eps64 放大到 8*eps32（5.4e8 倍）会怎样？

dlaed2.f:217 的判据是  TOL = 8*EPS*max( |D|max, |Z|max )，
其中 EPS 取「工作精度」的机器 eps —— 在 fp32 里就是 1.19e-7，
于是 TOL 比 fp64 大 5.4e8 倍。两条判据：
  判据 1（dlaed2.f:255）： rho*|z_j| <= TOL                      —— 单极点收缩
  判据 2（dlaed2.f:285）： |T*C*S| <= TOL（T=d_NJ-d_PJ）          —— 一对极点旋转后收缩
  全局短路（dlaed2.f:223）： rho*|z|max <= TOL                   —— 整个合并退化成拼接
本实验用同一个复刻内核（dc32lib），只改 TOL 里的 EPS，量：
  α = K/N（收缩后存活极点占合并规模的比例，越小=收缩越狠）；
  defl1/defl2/glos 三类收缩各发生多少次；
  三项判据占用率（判断「过度收缩」是否把精度吃掉）。
用法：
  py -3 exp_c_tol_alpha.py                       # n=256，5 族，10 seed
  py -3 exp_c_tol_alpha.py --seeds 50 --n 200
"""
import argparse
import time

import numpy as np

import dc32lib as D

FAMILIES = ['random', 'cluster', 'tight', 'laplacian', 'scaled']
EPS64 = float(np.finfo(np.float64).eps)
EPS32 = float(np.finfo(np.float32).eps)


def sweep(n, fam, seeds, prec, tol_eps):
    """返回该 (n,fam) 单元在给定 TOL 下的统计。"""
    o = np.zeros(3)
    alpha = it = itmax = 0.0
    alpha_top = ntop = 0.0
    d1 = d2 = gl = nf = 0
    nodes = 0.0
    for seed in range(seeds):
        A32, Aeff = D.make_A(n, fam, seed)
        w_ref = D.reference(Aeff)
        opts = D.DCOpts(prec=prec, smlsiz=25, tol_eps=tol_eps, record=True)
        lam, V, stats, _ = D.full_solve(A32, opts)
        o = np.maximum(o, D.occupancy(Aeff, lam, V, w_ref))
        s = D.summarise(stats)
        nodes += s['nodes']
        alpha += s['K_over_N']
        if stats:                      # 只取最上层那个合并节点（N 最大）的 K/N
            top = max(stats, key=lambda r: r['N'])
            alpha_top += top['K'] / float(top['N'])
            ntop += top['N']
        it += s['iters_mean']
        itmax = max(itmax, s['iters_max'])
        d1 += s['defl1']
        d2 += s['defl2']
        gl += s['glos']
        nf += s['nfail']
    c = float(seeds)
    return dict(o=o, alpha=alpha / c, it=it / c, itmax=itmax, d1=d1, d2=d2, gl=gl,
                nf=nf, nodes=nodes / c, alpha_top=alpha_top / c, ntop=ntop / c)


def main():
    ap = argparse.ArgumentParser(description='实验 C：收缩阈值 TOL 的精度效应')
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--family', default=None, choices=FAMILIES)
    ap.add_argument('--seeds', type=int, default=10)
    args = ap.parse_args()
    fams = [args.family] if args.family else FAMILIES
    cases = [
        ('fp64/(8eps64)', D.F64, EPS64),
        ('fp64/(8eps32)', D.F64, EPS32),
        ('fp32/(8eps64)', D.F32, EPS64),
        ('fp32/(8eps32)', D.F32, EPS32),
    ]
    print('# 实验 C：收缩阈值 TOL = 8*eps*max(|D|max,|Z|max)，eps 从 eps64 放大到 eps32（%0.1f 倍）'
          % (EPS32 / EPS64))
    print('# n=%d，每格 %d 个 seed；alpha=K/N（越小收缩越狠）；o1/o2/o3=实测误差/容差' % (args.n, args.seeds))
    hdr = ('%-9s | %-15s | %6s %6s %6s %6s %6s %6s %5s | %s' % (
        'family', 'case', 'alpha', 'a_top', 'defl1', 'defl2', 'glos', 'it', 'itmx',
        'o1max o2max o3max'))
    print(hdr)
    print('-' * len(hdr))
    t0 = time.time()
    res = {}
    for fam in fams:
        for name, prec, eps in cases:
            r = sweep(args.n, fam, args.seeds, prec, eps)
            res[(fam, name)] = r
            print('%-9s | %-15s | %6.3f %6.3f %6.1f %6.1f %6.1f %6.2f %5d | %8.2e %8.2e %8.2e%s' % (
                fam, name, r['alpha'], r['alpha_top'], r['d1'] / args.seeds, r['d2'] / args.seeds,
                r['gl'] / args.seeds, r['it'], r['itmax'], r['o'][0], r['o'][1], r['o'][2],
                '  FAIL=%d' % r['nf'] if r['nf'] else ''))
        print('-' * len(hdr))
    # 汇总：放大 TOL 带来的 alpha 变化与占用率变化
    print('# 汇总（每个 family 的平均）：')
    for name, _, _ in cases:
        a = np.mean([res[(f, name)]['alpha'] for f in fams])
        om = max(max(res[(f, name)]['o']) for f in fams)
        it = np.mean([res[(f, name)]['it'] for f in fams])
        print('#   %-15s  平均 alpha=%.3f  最大占用率=%.3e  平均迭代=%.2f' % (name, a, om, it))
    print('# 用时 %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
