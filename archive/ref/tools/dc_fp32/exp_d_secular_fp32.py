# -*- coding: utf-8 -*-
"""实验 D：fp32 的 dlaed4（久期方程求解器）会不会 30 次迭代不收敛？能不能救？

久期方程  1/rho + sum_j z_j^2/(d_j - lam) = 0   每个合并节点要解 K 次（K=收缩后规模）。
LAPACK 的 MAXIT=30，超了直接 INFO=1（致命错、无降级路径）——这是 D&C 唯一的硬失败点。
本实验在**真实合并数据**上量三件事：
  ① 迭代次数分布（均值/中位/P99/最大）、哪个根最难（末根 vs 内部根）；
  ② 30 次迭代有多少条方程解不出来（fp32 与 fp64 对照）；
  ③ 救不救得回来：把 MAXIT 放到 100 / 300 / 无穷（看是不是「迭代不够」还是「精度到底」）。
数据来源：dc32lib 的复刻内核在 n=256、5 个数据族上跑出的每个 (d,z,rho) 合并节点。
可选：若给了 --exe（编译出来的 netlib SLAED4 驱动），再额外跑一遍**真·LAPACK 单精度
SLAED4**，它的 INFO 才是权威口径，并顺便量它返回的特征值相对 fp64 参考根的误差。

用法：
  py -3 exp_d_secular_fp32.py                                  # 复刻内核，n=256，5 族，3 seed
  py -3 exp_d_secular_fp32.py --exe "%TEMP%\\w571y_dc\\fp32sec\\secdrv2.exe"
"""
import argparse
import os
import subprocess
import tempfile
import time

import numpy as np

import dc32lib as D

FAMILIES = ['random', 'cluster', 'tight', 'laplacian', 'scaled']


def collect_nodes(n, fam, seeds, prec):
    """跑复刻内核并抓出每个合并节点收缩后的 (d,z,rho)。"""
    nodes = []
    for seed in range(seeds):
        A32, Aeff = D.make_A(n, fam, seed)
        col = []
        opts = D.DCOpts(prec=prec, smlsiz=25, collect=col)
        D.full_solve(A32, opts)
        nodes += [c for c in col if c['d'].size > 2]
    return nodes


def replica_stats(nodes, maxit):
    """用复刻的 fp32 久期方程求解器解全部方程，返回迭代次数列表与失败计数明细。"""
    iters, fails, worst = [], [], []
    for nd in nodes:
        d, z, rho = nd['d'], nd['z'], nd['rho']
        K = d.size
        for i in range(K):
            lam, nit, ok, delta = D.secular_root(d, z, rho, i, D.F32, maxit=maxit)
            iters.append(nit)
            if not ok:
                fails.append((K, i, nit))
    return np.array(iters, dtype=float), fails


def slаed4_real(nodes, exe):
    """调编译出来的 netlib SLAED4（fp32），返回 (迭代, INFO!=0 列表, |dlam-lam_ref|/tol)。"""
    tmpdir = tempfile.mkdtemp(prefix='secd4_')
    fin = os.path.join(tmpdir, 'in.txt')
    iters, bad, errs = [], [], []
    for nd in nodes:
        d, z, rho = nd['d'], nd['z'], nd['rho']
        K = d.size
        ref = np.linalg.eigvalsh(np.diag(d.astype(np.float64))
                                 + float(rho) * np.outer(z.astype(np.float64), z.astype(np.float64)))
        with open(fin, 'w') as f:
            f.write('%d\n%.9e\n' % (K, float(rho)))
            f.write(' '.join('%.9e' % float(x) for x in d) + '\n')
            f.write(' '.join('%.9e' % float(x) for x in z) + '\n')
        out = subprocess.run([exe, fin], capture_output=True, text=True).stdout.splitlines()
        for ln in out:
            p = ln.split()
            if len(p) != 4:
                continue
            i, dlam, info, lcnt = int(p[0]), float(p[1]), int(p[2]), int(p[3])
            iters.append(lcnt)
            tol = 1e-4 + 1e-4 * abs(ref[i - 1])
            errs.append(abs(dlam - ref[i - 1]) / tol)
            if info != 0:
                bad.append((K, i - 1, info, lcnt))
    return np.array(iters, dtype=float), bad, np.array(errs, dtype=float)


def summary(it, K=()):
    if it.size == 0:
        return dict(n=0, mean=0, p50=0, p99=0, mx=0)
    return dict(n=it.size, mean=it.mean(), p50=np.percentile(it, 50),
                p99=np.percentile(it, 99), mx=it.max())


def stress_cases():
    """人造的病态节点：专门用来把 MAXIT=30 逼到 INFO=1，看清失败机理。"""
    rng = np.random.default_rng(0)
    K = 256
    return [
        ('rho 远小于 ulp(d)', 2, np.array([-1.0, 1.0]), np.array([1.0, 1.0]), 1e-20),
        ('rho 小于 ulp(d)', 3, np.array([-1.0, 0.0, 1.0]), np.array([1.0, 1.0, 1.0]), 1e-14),
        ('tight 族的隙宽', 4, np.array([0.0, 2.5e-6, 5e-6, 1.0]),
         np.array([1.0, 1.0, 1.0, 1.0]), 1e-3),
        ('等距 8 阶/隙 1e-7', 8, np.arange(8) * 1e-7, np.ones(8), 1.0),
        ('权重 1e-30', 4, np.array([-2.0, -0.5, 0.25, 3.0]),
         np.array([1e-30, 1.0, 1.0, 1.0]), 1.0),
        ('K=256 大 rho', K, np.arange(K) * 1.0, np.ones(K), 1e5),
        ('K=256 强集聚', K, np.arange(K) * 1e-4, rng.random(K) + 0.5, 1e-2),
        ('权重强不均', 6, np.array([-3.0, -1.0, -0.6, 0.2, 0.5, 2.0]),
         np.array([1e-8, 1.0, 1e-8, 1.0, 1e-8, 1.0]), 0.7),
    ]


def run_stress(exe):
    """对人造病态节点跑真 SLAED4 + 复刻 fp32 + fp64，看谁会 INFO=1。"""
    import tempfile
    print()
    print('# 人造病态节点（用来逼出 INFO=1；真实数据里没有这种 rho/d 比例）')
    print('%-18s %4s | %-30s | %-30s' % ('case', 'K', 'SLAED4 fp32 (fail/maxit/|Δλ|)',
                                        'replica fp32 (fail/maxit/|Δλ|)'))
    print('-' * 92)
    tmpdir = tempfile.mkdtemp(prefix='stress4_')
    fin = os.path.join(tmpdir, 'in.txt')
    for name, K, d, z, rho in stress_cases():
        d32 = d.astype(np.float32)
        z32 = z.astype(np.float32)
        rho32 = np.float32(rho)
        ref = np.linalg.eigvalsh(np.diag(d.astype(np.float64))
                                 + float(rho) * np.outer(z.astype(np.float64), z.astype(np.float64)))
        # 真 SLAED4
        if exe:
            with open(fin, 'w') as f:
                f.write('%d\n%.9e\n' % (K, float(rho)))
                f.write(' '.join('%.9e' % float(x) for x in d32) + '\n')
                f.write(' '.join('%.9e' % float(x) for x in z32) + '\n')
            out = subprocess.run([exe, fin], capture_output=True, text=True).stdout.splitlines()
            sl_lam = np.zeros(K)
            sl_nf = 0
            sl_its = []
            for ln in out:
                p = ln.split()
                if len(p) != 4:
                    continue
                sl_lam[int(p[0]) - 1] = float(p[1])
                if int(p[2]) != 0:
                    sl_nf += 1
                sl_its.append(int(p[3]))
            sl_err = float(np.max(np.abs(sl_lam - ref)))
            sl_it = max(sl_its) if sl_its else 0
        else:
            sl_nf, sl_it, sl_err = -1, -1, float('nan')
        # 复刻 fp32
        lam = np.zeros(K)
        nf = 0
        its = []
        for i in range(K):
            li, nit, ok, _ = D.secular_root(d32, z32, rho32, i, D.F32, maxit=30)
            lam[i] = li
            its.append(nit)
            if not ok:
                nf += 1
        err = float(np.max(np.abs(lam - ref)))
        print('%-18s %4d | %5d /%5d /%9.2e        | %5d /%5d /%9.2e' % (
            name, K, sl_nf, sl_it, sl_err, nf, max(its), err))


def main():
    ap = argparse.ArgumentParser(description='实验 D：fp32 久期方程 30 次迭代够不够')
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--family', default=None, choices=FAMILIES)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--exe', default=None, help='netlib SLAED4 驱动（编译产物）路径')
    ap.add_argument('--stress', action='store_true', help='额外跑人造病态节点')
    args = ap.parse_args()
    fams = [args.family] if args.family else FAMILIES
    exe = args.exe
    if exe and not os.path.exists(exe):
        print('# 警告：--exe 不存在，跳过真 LAPACK 对照：%s' % exe)
        exe = None

    print('# 实验 D：fp32 久期方程（dlaed4 等价）在真实合并数据上的收敛性')
    print('# n=%d，每族 %d 个 seed；每个合并节点解 K 条方程；MAXIT=30 是 LAPACK 的 INFO=1 门槛'
          % (args.n, args.seeds))
    hdr = ('%-9s | %6s %6s | %-26s | %-26s | %s' % (
        'family', 'nodes', 'eqs', 'replica fp32 (it mean/p99/max)', 'replica fp32 fail@30/100/300',
        'SLAED4 real: fail / itmax / err/tol'))
    print(hdr)
    print('-' * len(hdr))
    t0 = time.time()
    tot = dict(eqs=0, f30=0, f100=0, f300=0, fsl=0, sl_n=0, mx=0, mxsl=0)
    all_err = []
    last_root_it, inner_it = [], []
    for fam in fams:
        nodes = collect_nodes(args.n, fam, args.seeds, D.F32)
        eqs = sum(int(nd['d'].size) for nd in nodes)
        it30, f30 = replica_stats(nodes, 30)
        it100, f100 = replica_stats(nodes, 100)
        it300, f300 = replica_stats(nodes, 300)
        # 末根 vs 内部根的迭代数（末根走单极点分支，LAPACK 里也单列）
        for nd in nodes:
            d, z, rho = nd['d'], nd['z'], nd['rho']
            K = d.size
            _, nit_last, _, _ = D.secular_root(d, z, rho, K - 1, D.F32, maxit=30)
            last_root_it.append(nit_last)
            for i in range(K - 1):
                _, nit, _, _ = D.secular_root(d, z, rho, i, D.F32, maxit=30)
                inner_it.append(nit)
        s = summary(it30)
        line = '%-9s | %6d %6d | %6.2f / %5.2f / %5d | %5d /%5d /%5d | ' % (
            fam, len(nodes), eqs, s['mean'], s['p99'], s['mx'],
            len(f30), len(f100), len(f300))
        if exe:
            itsl, badsl, errsl = slаed4_real(nodes, exe)
            ss = summary(itsl)
            line += '%5d / %5d / %8.2e' % (len(badsl), ss['mx'], errsl.max())
            tot['fsl'] += len(badsl)
            tot['sl_n'] += itsl.size
            tot['mxsl'] = max(tot['mxsl'], ss['mx'])
            all_err.append(errsl.max())
        else:
            line += '(未提供 --exe)'
        print(line)
        tot['eqs'] += eqs
        tot['f30'] += len(f30)
        tot['f100'] += len(f100)
        tot['f300'] += len(f300)
        tot['mx'] = max(tot['mx'], s['mx'])
        if f30:
            print('    fail@30 明细 (K, i, iters)：%s' % f30[:6])
    print('-' * len(hdr))
    print('# 合计：%d 条方程；复刻 fp32 失败 MAXIT=30:%d / 100:%d / 300:%d；最大迭代 %d'
          % (tot['eqs'], tot['f30'], tot['f100'], tot['f300'], tot['mx']))
    if exe:
        print('# 真 SLAED4(fp32)：%d 条方程，INFO!=0 共 %d 条，最大迭代 %d，最大 |Δλ|/容差 %.2e'
              % (tot['sl_n'], tot['fsl'], tot['mxsl'], max(all_err)))
    print('# 末根（单极点分支）迭代 均值 %.2f 最大 %d；内部根 均值 %.2f 最大 %d'
          % (np.mean(last_root_it), max(last_root_it), np.mean(inner_it), max(inner_it)))
    print('# 用时 %.1f s' % (time.time() - t0))
    if args.stress:
        run_stress(exe)


if __name__ == '__main__':
    main()
