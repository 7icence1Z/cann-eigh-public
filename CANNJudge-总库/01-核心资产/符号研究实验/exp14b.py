"""exp14b.py — pairwise 符号谱 + kernel vs 各 driver（target 匹配）。

平台观测（v2 时代）：
  - v2(串行 Jacobi 自然符号) 全 case 平均 = 58.35%
  - vY(-V) = 41.65%（互补）
  - 小 n 组平均 66.1% [62.5, 73.3, 68.75, 60]
  - 大 n 组平均 50.4%
"""
import numpy as np
import scipy.linalg as sla
import sys
sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim

rng = np.random.default_rng(313)

def tri_rand(n):
    A = np.zeros((n, n), dtype=np.float32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(np.float32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A

def rand_sym(n):
    X = rng.standard_normal((n, n)).astype(np.float32)
    return ((X + X.T) / 2).astype(np.float32)

DRIVERS = {
    'evr': lambda A: sla.eigh(A.astype(np.float64), driver='evr')[1],
    'evd': lambda A: sla.eigh(A.astype(np.float64), driver='evd')[1],
    'ev':  lambda A: sla.eigh(A.astype(np.float64), driver='ev')[1],
    'evx': lambda A: sla.eigh(A.astype(np.float64), driver='evx')[1],
    'numpy': lambda A: np.linalg.eigh(A.astype(np.float64))[1],
}

def agree(va, vb):
    return float(np.mean(np.sign(va) == np.sign(vb)))

for cname, ctor in {'tri_rand': tri_rand}.items():
    n = 16
    trials = 6
    # 收集每 trial 的所有输出
    data = []
    for t in range(trials):
        A = ctor(n)
        rec = {}
        for k, f in DRIVERS.items():
            rec[k] = f(A)
        q2 = KernelSim(n, pair_order='serial').solve(A, 'L')[1]
        rec['our_v2'] = q2.astype(np.float64)
        data.append(rec)
    keys = list(DRIVERS.keys()) + ['our_v2']
    print(f"=== pairwise 符号谱（{cname} n={n} trials={trials}）===")
    print("        " + " ".join(f"{k:>8s}" for k in keys))
    for a in keys:
        row = []
        for b in keys:
            m = np.mean([agree(d[a], d[b]) for d in data])
            row.append(f"{m:8.4f}")
        print(f"{a:>8s} " + " ".join(row))
