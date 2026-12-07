# -*- coding: utf-8 -*-
"""ref_dc_gap.py -- 同一矩阵上的 fp32 D&C 对照 + 谱间隔统计（§1.3 / §4.1 用）。

用法： py -3 ref_dc_gap.py [--n 256]
"""
import argparse
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, r"D:\cann2026\ref\tools\dc_fp32")

import numpy as np  # noqa: E402
import dc32lib as D  # noqa: E402

FAMS = ("laplacian", "random", "cluster", "tight", "scaled")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()
    print("# n=%d  fp32 D&C 复刻的三项占用率 + 参考谱间隔分布" % a.n)
    for fam in FAMS:
        A32, Aeff = D.make_A(a.n, fam, 0)
        w = D.reference(Aeff)
        lam, V, stats, _ = D.full_solve(A32)
        o1, o2, o3 = D.occupancy(Aeff, lam, V, w)
        g = np.sort(np.diff(np.sort(w)))
        T = float(np.abs(w).max())
        print("%-10s o1=%.3e o2=%.3e o3=%.3e | ||T||=%.4g gap: min %.3e p10 %.3e "
              "p50 %.3e p90 %.3e | gap<=1.2e-3||T||(=%.3e): %.1f%%"
              % (fam, o1, o2, o3, T, g.min(), np.percentile(g, 10),
                 np.percentile(g, 50), np.percentile(g, 90), 1.2e-3 * T,
                 100.0 * float(np.mean(g <= 1.2e-3 * T))))


if __name__ == "__main__":
    main()
