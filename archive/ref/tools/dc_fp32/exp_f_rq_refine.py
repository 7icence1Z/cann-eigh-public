# -*- coding: utf-8 -*-
"""实验 F（附加）：一步 Rayleigh 商精修能不能给判据 1 加保险？

动机：§1 显示判据 1 的预算被 fp32 算术地板吃掉（laplacian n=256 已到 0.91），
而判据 1 的容差 1e-4 与 `eps32·‖A‖₂` 直接对撞。若把已经算出来的特征向量 v 拿去做一步

    λ' = vᵀ A v / vᵀ v        （**高精度累加**：这里用 fp64 算点积）

因为 ‖Av − λv‖ ~ eps32·‖A‖，Rayleigh 商的误差是它的**平方**量级（≈ ‖r‖²/gap + eps64·‖A‖），
所以 λ 能被拉回 1e-8 量级 —— 只改特征值，不动特征向量，判据 2/3 完全不受影响。

对拍对象：real fp32 ssyevd 与 dc32lib 复刻两条通路的 (λ, V)，各给"精修前后"的 o1。

用法：
  py -3 exp_f_rq_refine.py                    # n=256，5 族，3 seed
  py -3 exp_f_rq_refine.py --n 200 --seeds 5
"""
import argparse

import numpy as np
import scipy.linalg as sla

import dc32lib as D

FAMILIES = ['random', 'cluster', 'tight', 'laplacian', 'scaled']


def rq_refine(Aeff, V):
    """把 fp32 特征向量升到 fp64，用 fp64 累加算 Rayleigh 商（= 高精度累加的一步精修）。"""
    Vd = np.asarray(V, dtype=np.float64)
    AV = Aeff @ Vd
    num = np.einsum('ij,ij->j', Vd, AV)
    den = np.einsum('ij,ij->j', Vd, Vd)
    return num / den


def main():
    ap = argparse.ArgumentParser(description='实验 F：一步 Rayleigh 商精修')
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--family', default=None, choices=FAMILIES)
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    fams = [args.family] if args.family else FAMILIES
    print('# 实验 F：一步 Rayleigh 商精修（fp64 累加点积），n=%d，每族 %d seed' % (args.n, args.seeds))
    print('# 数字是判据 1 的占用率 o1（实测误差/容差，>1 即挂）')
    print('%-9s | %-25s | %-25s' % ('family', 'ssyevd fp32  o1 前 -> 后',
                                    'D&C 复刻 fp32  o1 前 -> 后'))
    print('-' * 70)
    worst = dict(before_ref=0.0, after_ref=0.0, before_dc=0.0, after_dc=0.0)
    for fam in fams:
        b_ref = a_ref = b_dc = a_dc = 0.0
        for seed in range(args.seeds):
            A32, Aeff = D.make_A(args.n, fam, seed)
            w_ref = D.reference(Aeff)
            w1, V1 = sla.eigh(A32, driver='evd')
            b_ref = max(b_ref, D.occupancy(Aeff, w1, V1, w_ref)[0])
            a_ref = max(a_ref, D.occupancy(Aeff, rq_refine(Aeff, V1), V1, w_ref)[0])
            lam, V, stats, _ = D.full_solve(A32, D.DCOpts(prec=D.F32, smlsiz=25), Q_dtype=D.F32)
            b_dc = max(b_dc, D.occupancy(Aeff, lam, V, w_ref)[0])
            a_dc = max(a_dc, D.occupancy(Aeff, rq_refine(Aeff, V), V, w_ref)[0])
        print('%-9s | %10.2e -> %10.2e | %10.2e -> %10.2e' % (fam, b_ref, a_ref, b_dc, a_dc))
        worst['before_ref'] = max(worst['before_ref'], b_ref)
        worst['after_ref'] = max(worst['after_ref'], a_ref)
        worst['before_dc'] = max(worst['before_dc'], b_dc)
        worst['after_dc'] = max(worst['after_dc'], a_dc)
    print('-' * 70)
    print('# 最坏 o1：ssyevd %.2e -> %.2e（改善 %.0f 倍）；复刻 %.2e -> %.2e（改善 %.0f 倍）' % (
        worst['before_ref'], worst['after_ref'], worst['before_ref'] / max(worst['after_ref'], 1e-30),
        worst['before_dc'], worst['after_dc'], worst['before_dc'] / max(worst['after_dc'], 1e-30)))
    print('# 精修只改特征值、不动特征向量，o2/o3 完全不变（未重算）')


if __name__ == '__main__':
    main()
