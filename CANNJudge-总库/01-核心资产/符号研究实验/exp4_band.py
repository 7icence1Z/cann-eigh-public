"""exp4_band.py — 三对角/带状构造对齐率细化 + 模式对照。

目的：
  1. 确认 tridiag 家族的对齐率（占 69%）细节：Laplacian/常数次对角/随机次对角/带宽
  2. 测 tridiag 下 raw/maxabs/flipall 三模式 vs scipy，对照平台 raw=58.35%/maxabs=52.4%/flipall=41.65%
     （注意平台是 8 case 混合平均，其中 4 小 n 4 大 n——这里先看 n=16 的相对模式）
  3. 尺寸趋势：n=16 vs 32
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, F32

rng = np.random.default_rng(31)


def tri_rand(n):               # 随机对角 + 随机次对角
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def tri_const(n):              # 随机对角 + 常数次对角 -1
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = np.full(n - 1, -1.0, dtype=F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def laplacian(n):              # 经典 1D Laplacian [-1,2,-1]
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = 2.0
    e = np.full(n - 1, -1.0, dtype=F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def laplacian_scaled(n):       # 一般 SPD tridiag: 对角随机正, 次对角 -1（对角占优 SPD）
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(2.5, 6, n)   # > 2 保证 SPD
    e = np.full(n - 1, -1.0, dtype=F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def band2(n):                  # 半带宽 2 随机带
    A = np.zeros((n, n), dtype=F32)
    for k in range(3):
        d = rng.uniform(-2, 2, n - k).astype(F32)
        i = np.arange(n - k)
        A[i, i + k] = d
        if k > 0:
            A[i + k, i] = d
    return ((A + A.T) / 2).astype(F32)


CONSTRUCTS = {
    'tri_rand': tri_rand,
    'tri_const': tri_const,
    'laplacian': laplacian,
    'laplacian_scaled': laplacian_scaled,
    'band2': band2,
}


def run(n, trials=12):
    print(f"=== n={n}, trials={trials} ===")
    print(f"{'construct':18s} {'mode':10s} {'vs scipy':>10s} {'±std':>8s}   {'vs numpy':>10s}")
    for name, fn in CONSTRUCTS.items():
        for mode in ['raw', 'maxabs', 'flipall']:
            ag_sp, ag_np = [], []
            for t in range(trials):
                A = fn(n)
                _, V_sp = sla.eigh(A.astype(np.float64))
                _, V_np = np.linalg.eigh(A.astype(np.float64))
                sim = KernelSim(n, sym_mode=mode)
                _, Q = sim.solve(A, 'L')
                ag_sp.append(np.mean(np.sign(Q) == np.sign(V_sp)))
                ag_np.append(np.mean(np.sign(Q) == np.sign(V_np)))
            print(f"  {name:18s} {mode:10s} {np.mean(ag_sp):10.4f} {np.std(ag_sp):8.4f}   {np.mean(ag_np):10.4f}", flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    run(n, trials)
