#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e3_rq.py -- 矛盾 3：一步 Rayleigh 商精修到底能不能把判据①的占用率从 0.485
拉到 2.1e-6（"23 万倍"），以及理论界 |λ̃−λ| < 7‖A‖ε² 是否成立。

文档丙 W571y_DC_FP32.md §1.5：n=256 `scaled` 族（矩阵 ×1e3），
    occ1 0.485 → 2.14e-6（≈2.27e5 倍），靠一步 λ' = vᵀAv/vᵀv。
文档乙 LIT_MIXED_PRECISION_EIG.md：方向符合平方收敛律，但反推的 ε 与 fp32
    特征向量精度对不上，找不到对应公式。

本脚本对 `scaled` 的**两种**现行定义都跑（这是关键：‖A‖ 差 30 倍）：
  scaled_norm : sturm_lib / 判题口径 —— 谱半径归一化到 1 再 ×1e3  ⇒ ‖A‖₂ = 1e3
  scaled_dc   : dc32lib 口径   —— (B+Bᵀ)×1e3，不归一化       ⇒ ‖A‖₂ ≈ 3e4 (n=256)

每条通路都报：
  occ1_before / occ1_after（判据①占用率）
  raw |Δλ|_max（对照 fp64 精确特征值）
  以及三个候选理论界是否成立：
     B1: |λ̃−λ| < 7‖A‖ε²                 （文档乙转述的形式）
     B2: |λ̃−λ| ≤ ‖r‖²/gap + ε‖A‖        （标准 Rayleigh 商扰动界，r = Av−λv）
     B3: |λ̃−λ| ≤ ‖r‖                  （Cauchy 交错/残差界，|ρ−λ| ≤ ‖r‖）
另外测"Rayleigh 商在 fp32 里算"（不高精度累加）能不能救。

Usage:  py -3 e3_rq.py --n 256 --seeds 5
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

EPS32 = C.EPS32


def rq_fp64(A32, V32):
    """λ' = vᵀAv / vᵀv，A 与 v 全程 fp32 数据，累加在 fp64（= 高精度累加）。"""
    Vd = np.asarray(V32, dtype=C.F64)
    AV = np.asarray(A32, dtype=C.F64) @ Vd
    num = np.einsum('ij,ij->j', Vd, AV)
    den = np.einsum('ij,ij->j', Vd, Vd)
    return num / den


def rq_fp32(A32, V32):
    """同样的公式，但 A@V 与全部求和都在 fp32 里做（文档丙 §1.5 注意 1 的反例）。"""
    AV = (A32 @ V32).astype(C.F32)
    y = np.asarray(V32, dtype=C.F32)
    num = np.sum(y * AV, axis=0, dtype=C.F32)
    den = np.sum(y * y, axis=0, dtype=C.F32)
    return (num / den).astype(C.F32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='256')
    ap.add_argument('--seeds', type=int, default=5)
    args = ap.parse_args()
    ns = [int(t) for t in str(args.n).split(',')]

    print('# e3_rq.py  n=%s seeds=%d  (eps32=%.6e)' % (args.n, args.seeds, EPS32))
    print('# occ1 = max|lam-w_ref|/(1e-4+1e-4|w_ref|);  w_ref = fp64 exact of the fp32 matrix')
    print()

    for n in ns:
        for fam, maker in (('scaled_norm', lambda nn, s: C.make_family('scaled', nn, s)),
                           ('scaled_dc', C.make_dc_scaled)):
            hdr = ('%-12s n=%3d | %-28s | %-28s | %-24s'
                   % (fam, n, 'ssyevd fp32 occ1 (bef->aft)', 'raw |dlam|_max (bef->aft)',
                      '7||A||eps^2'))
            print(hdr)
            print('-' * len(hdr))
            worst = dict(b=0.0, a=0.0, ab=0.0, a32=0.0, b1=0, b2=0, b3=0, tot=0)
            for seed in range(args.seeds):
                A32 = maker(n, seed)
                w_ref, _ = C.reference(A32)
                w1, V1 = sla.eigh(A32, driver='evd')
                o1b, rawb = C.occ1_of(w_ref, w1)
                # --- refined with fp64 accumulation
                lam64 = rq_fp64(A32, V1)
                o1a, rawa = C.occ1_of(w_ref, lam64)
                # --- refined with fp32 accumulation (the documented pitfall)
                lam32 = rq_fp32(A32, V1)
                o1_32, raw32 = C.occ1_of(w_ref, lam32)
                worst['b'] = max(worst['b'], o1b)
                worst['a'] = max(worst['a'], o1a)
                worst['ab'] = max(worst['ab'], rawb)
                worst['a32'] = max(worst['a32'], o1_32)
                # --- bound tests on the refined (fp64-accumulated) values
                A64 = np.asarray(A32, dtype=C.F64)
                nrmA = float(np.linalg.norm(A64, 2))
                Vd = np.asarray(V1, dtype=C.F64)
                r = A64 @ Vd - Vd * lam64[None, :]
                rn = np.linalg.norm(r, axis=0)
                gaps = np.empty(n, dtype=C.F64)
                ws = np.sort(w_ref)
                for i in range(n):
                    j = int(np.argmin(np.abs(ws - lam64[i])))
                    left = ws[j] - ws[j - 1] if j > 0 else np.inf
                    right = ws[j + 1] - ws[j] if j < n - 1 else np.inf
                    gaps[i] = min(left, right)
                b1 = 7.0 * nrmA * EPS32 ** 2
                b2 = rn ** 2 / np.maximum(gaps, 1e-30) + EPS32 * nrmA
                b3 = rn
                dref = np.abs(lam64 - w_ref)
                worst['b1'] += int(np.any(dref > b1))
                worst['b2'] += int(np.any(dref > b2))
                worst['b3'] += int(np.any(dref > b3))
                worst['tot'] += 1
                if seed < 2 or seed == args.seeds - 1:
                    print('  seed %2d | %9.3e -> %9.3e (%8.1fx) | %9.3e -> %9.3e | '
                          'B1=%.2e  fp32-rq occ1=%.2e'
                          % (seed, o1b, o1a, o1b / max(o1a, 1e-300), rawb, rawa, b1, o1_32))
            print('  WORST    | %9.3e -> %9.3e (%8.1fx) | %9.3e -> %9.3e'
                  % (worst['b'], worst['a'], worst['b'] / max(worst['a'], 1e-300),
                     worst['ab'], 0.0))
            print('  fp32-accumulated RQ worst occ1 = %.3e' % worst['a32'])
            print('  bound violations over %d seeds: B1(7||A||eps^2)=%d  '
                  'B2(||r||^2/gap+eps||A||)=%d  B3(||r||)=%d'
                  % (worst['tot'], worst['b1'], worst['b2'], worst['b3']))
            print()


if __name__ == '__main__':
    main()
