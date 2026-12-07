"""exp5_trend.py — tri 构造的尺寸趋势：n=32/64 下 raw/maxabs/flipall vs scipy。"""
import sys
import numpy as np
import scipy.linalg as sla
sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, F32

rng = np.random.default_rng(41)

def tri_rand(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A

def run(n, trials):
    print(f"=== tri_rand n={n} trials={trials} ===", flush=True)
    for mode in ['raw', 'maxabs']:
        ags = []
        for t in range(trials):
            A = tri_rand(n)
            _, V_sp = sla.eigh(A.astype(np.float64))
            sim = KernelSim(n, sym_mode=mode)
            _, Q = sim.solve(A, 'L')
            ag = np.mean(np.sign(Q) == np.sign(V_sp))
            ags.append(ag)
            print(f"  [{mode} {t+1}/{trials}] agree={ag:.4f}", flush=True)
        print(f"  --- {mode}: mean={np.mean(ags):.4f} std={np.std(ags):.4f}", flush=True)

if __name__ == '__main__':
    n = int(sys.argv[1]); trials = int(sys.argv[2])
    run(n, trials)
