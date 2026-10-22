# -*- coding: utf-8 -*-
"""P0-1b：用题面明文判据 |d| <= atol + rtol*|g| 重算，反推「挂掉需要多大 |d|」。

题面（notes/启动与testcase探测-20261017.md:28）：
  solution 与 residuals 均 atol<=1e-4、rtol<=1e-4
  范围 m∈[1,1024], n∈[1,min(m,512)], k∈[1,64], batch∈[1,32], cond2<=1e3

结论目标：f32 纯实现按此判据是否本该全过；若全过，则 c6 挂=实现 bug 而非精度墙。
"""
import sys
sys.path.insert(0, "/tmp/pylibs")
sys.path.insert(0, "/home/wzh/go/cannjudge/lstsq/local")

import numpy as np
from py_qr import householder_lstsq

ATOL = RTOL = 1e-4


def gen(n, k, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "int":
        A = rng.integers(1, 11, size=(n, n)).astype(np.float64)
        B = rng.integers(1, 11, size=(n, k)).astype(np.float64)
    elif kind == "gauss":
        A = rng.standard_normal((n, n))
        B = rng.standard_normal((n, k))
    else:
        q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
        q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = np.logspace(0.0, -2.0, n)
        A = (q1 * s) @ q2.T
        B = rng.standard_normal((n, k))
    return A, B


def verdict(g, x):
    """题面判据：|d| <= atol + rtol*|g|"""
    d = np.abs(x - g)
    lim = ATOL + RTOL * np.abs(g)
    ok = d <= lim
    # 需要把 |d| 放大多少倍才会全挂（最严元素）
    worst_ratio = float((d / lim).max())
    return int(ok.sum()), ok.size, worst_ratio, float(d.max()), float(np.abs(g).max())


print(f"题面判据: |d| <= {ATOL:g} + {RTOL:g}*|g|")
h = f"{'n':>4}{'k':>3}{'dist':>7}{'pass/tot':>11}{'worst d/lim':>13}{'max|d|':>11}{'max|g|':>10}{'余量x':>8}"
print(h)
print("-" * len(h))

bad = []
for n in (16, 64, 256):
    for k in (1, 2, 4):
        for kind in ("int", "gauss", "cond"):
            A, B = gen(n, k, kind, seed=1000 + n + k)
            g, _ = householder_lstsq(A, B, np.float64)
            x, _ = householder_lstsq(A, B, np.float32)
            p, t, wr, md, mg = verdict(g, x)
            margin = 1.0 / wr if wr > 0 else float("inf")
            flag = "" if p == t else "  <== FAIL"
            print(f"{n:>4}{k:>3}{kind:>7}{p:>6}/{t:<4}{wr:>13.3e}{md:>11.3e}{mg:>10.3e}{margin:>8.1f}{flag}")
            if p != t:
                bad.append((n, k, kind, p, t, wr))

print(f"\n=== 按题面判据：{27 - len(bad)}/27 组全通过 ===")
if bad:
    for b in bad:
        print("  FAIL", b)
else:
    print("  ⇒ 纯 f32 + 无列主元 QR 在 cond<=1e2 下按题面判据【全部通过】")
    print("  ⇒ 因此 c6（n=16, 分母64）挂掉不可能是舍入精度，只能是实现的代码路径缺陷。")

print("\n=== 挂掉所需的 |d| 阈值（max|g| 取 O(1) 时）===")
for mg in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
    print(f"  max|g|={mg:<8g} ⇒ 单元素挂掉需 |d| > {ATOL + RTOL*mg:.3e}")
print("\n=== 反推：若实测 f32 的 max|d| ~ 1e-7，要挂需放大 ===")
print(f"  {ATOL/1e-7:.0f}x  (即实现误差需比正常 f32 差 3 个数量级)")
