"""exp6_full.py — tri 构造下：our[conv_a] vs ref[conv_b] 完整对齐矩阵。

平台三观测（8-case 平均）：v2(raw)=58.35% / vY(flipall)=41.65% / vZ(maxabs)=52.4%
目标：找到 (构造, ref 形态) 组合，使本地预测逼近这组数字。
高效实现：our 只跑一次 solve(raw)，然后本地做 conv 后处理（= kernel 的等效做法）。
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, F32

rng = np.random.default_rng(53)


def tri_rand(n, scale=2.0):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-scale, scale, n - 1).astype(F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def tri_const(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = np.full(n - 1, -1.0, dtype=F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def laplacian_scaled(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(2.5, 6, n)
    e = np.full(n - 1, -1.0, dtype=F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def conv(V, mode):
    n = V.shape[1]
    Vn = V.copy()
    for j in range(n):
        col = Vn[:, j]
        if mode == 'raw':
            pass
        elif mode == 'maxabs':
            k = int(np.argmax(np.abs(col)))
            if col[k] < 0:
                Vn[:, j] = -col
        elif mode == 'first':
            if col[0] < 0:
                Vn[:, j] = -col
        elif mode == 'first_nz':
            nz = np.nonzero(np.abs(col) > 1e-12)[0]
            if len(nz) and col[nz[0]] < 0:
                Vn[:, j] = -col
        elif mode == 'colsum':
            if col.sum() < 0:
                Vn[:, j] = -col
        elif mode == 'diag':
            if col[j] < 0:
                Vn[:, j] = -col
        elif mode == 'flipall':
            Vn[:, j] = -col
    return Vn


def run(n, trials, construct_name, constructor):
    print(f"\n=== {construct_name} n={n} trials={trials} ===", flush=True)
    our_modes = ['raw', 'maxabs', 'flipall', 'first', 'colsum', 'diag']
    ref_modes = ['raw', 'maxabs', 'first', 'first_nz', 'colsum', 'diag']

    # agree[a][b] = 元素同号率 our[a] vs ref[b]；col_agree 同（列级）
    agree = {(a, b): [] for a in our_modes for b in ref_modes}
    col_agree = {(a, b): [] for a in our_modes for b in ref_modes}

    for t in range(trials):
        A = constructor(n)
        _, Vref = sla.eigh(A.astype(np.float64))
        sim = KernelSim(n, sym_mode='raw')
        _, Qraw = sim.solve(A, 'L')
        our = {a: conv(Qraw, a) for a in our_modes}
        ref = {b: conv(Vref, b) for b in ref_modes}
        for a in our_modes:
            for b in ref_modes:
                agree[(a, b)].append(np.mean(np.sign(our[a]) == np.sign(ref[b])))
                d = np.einsum('ij,ij->j', our[a], ref[b])
                col_agree[(a, b)].append(np.mean(d > 0))
        if (t + 1) % 5 == 0:
            print(f"  [{t+1}/{trials}]", flush=True)

    print(f"{'our\\ref':10s}" + "".join(f"{b:>9s}" for b in ref_modes))
    for a in our_modes:
        row = f"  {a:8s}"
        for b in ref_modes:
            row += f" {np.mean(agree[(a,b)]):8.4f}"
        print(row)
    print("--- 列同号率 ---")
    print(f"{'our\\ref':10s}" + "".join(f"{b:>9s}" for b in ref_modes))
    for a in our_modes:
        row = f"  {a:8s}"
        for b in ref_modes:
            row += f" {np.mean(col_agree[(a,b)]):8.4f}"
        print(row)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    run(n, trials, 'tri_rand', tri_rand)
    run(n, trials, 'tri_const', tri_const)
    run(n, trials, 'laplacian_scaled', laplacian_scaled)
