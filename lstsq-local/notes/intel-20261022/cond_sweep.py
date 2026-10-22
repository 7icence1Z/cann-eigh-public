# -*- coding: utf-8 -*-
"""P0-1c：cond 扫到题面上限 1e3，看各 n 在题面判据下的余量。

若 n=16/64 在 cond=1e3 仍有 >1 倍余量，则「c6(n=16) 挂」只能是实现缺陷。
"""
import sys
sys.path.insert(0, "/tmp/pylibs")
sys.path.insert(0, "/home/wzh/go/cannjudge/lstsq/local")

import numpy as np
from py_qr import householder_lstsq

ATOL = RTOL = 1e-4


def gen_cond(n, k, cond, seed):
    rng = np.random.default_rng(seed)
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0.0, -np.log10(cond), n)
    A = (q1 * s) @ q2.T
    B = rng.standard_normal((n, k))
    return A, B


print(f"题面判据 |d| <= {ATOL:g} + {RTOL:g}*|g| ；cond 上限 1e3")
h = f"{'n':>4}{'k':>3}{'cond':>7}{'pass':>7}{'/tot':>6}{'worst d/lim':>13}{'余量x':>8}{'max|d|':>11}"
print(h)
print("-" * len(h))
worst_overall = {}
for n in (16, 64, 256):
    for k in (1, 4):
        for cond in (1e2, 1e3):
            A, B = gen_cond(n, k, cond, seed=7000 + n + k)
            g, _ = householder_lstsq(A, B, np.float64)
            x, _ = householder_lstsq(A, B, np.float32)
            xa, _ = householder_lstsq(A, B, np.float32, np.float64)
            for tag, xx in (("f32", x), ("f32acc64", xa)):
                d = np.abs(xx - g)
                lim = ATOL + RTOL * np.abs(g)
                ok = int((d <= lim).sum())
                wr = float((d / lim).max())
                print(f"{n:>4}{k:>3}{cond:>7.0e}{ok:>7}{'/'+str(d.size):>6}{wr:>13.3e}{1/wr:>8.1f}{d.max():>11.3e}  {tag}")
                worst_overall[(n, k, cond, tag)] = wr

print("\n=== 余量汇总（越小越危险）===")
for n in (16, 64, 256):
    for tag in ("f32", "f32acc64"):
        vals = [(c, 1 / worst_overall[(n, k, c, tag)]) for k in (1, 4) for c in (1e2, 1e3)]
        s = "  ".join(f"cond{k:g}:{v:.1f}x" for k, v in vals)
        print(f"  n={n:<4}{tag:<10}{s}")
