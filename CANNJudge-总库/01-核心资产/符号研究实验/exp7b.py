"""exp7b.py — 配对调度对符号对齐率的影响：串行 vs round-robin。

对比：
  A) kernel_sim（串行 p<q 扫描）
  B) ref/jacobi_ref（round-robin 轮次配对，"官方调度血统"的 1x1 退化）
  C) 两者互相对齐
参考：scipy.linalg.eigh (dsyevr)
构造：tri_rand / laplacian_scaled / random / lam_construct
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, F32

sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh

rng = np.random.default_rng(67)


def tri_rand(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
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


def rand_sym(n):
    X = rng.standard_normal((n, n)).astype(F32)
    return ((X + X.T) / F32(2)).astype(F32)


def lam_construct(n):
    X = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(X)
    Q = Q * np.sign(np.diag(R))
    lam = np.arange(1, n + 1, dtype=np.float64)
    A = (Q * lam) @ Q.T
    return ((A + A.T) / 2).astype(F32)


CONSTRUCTS = {
    'tri_rand': tri_rand,
    'lap_scaled': laplacian_scaled,
    'random': rand_sym,
    'lam_construct': lam_construct,
}


def run(n, trials=15):
    print(f"=== n={n}, trials={trials} ===")
    print(f"{'construct':14s} {'serial vs scipy':>16s} {'RR vs scipy':>12s} {'serial vs RR':>13s} {'colA':>7s} {'colB':>7s}")
    for name, ctor in CONSTRUCTS.items():
        a_sp, b_sp, ab = [], [], []
        col_a, col_b = [], []
        for t in range(trials):
            A = ctor(n)
            _, V_sp = sla.eigh(A.astype(np.float64))
            sim = KernelSim(n, sym_mode='raw')
            _, Qserial = sim.solve(A, 'L')
            _, Qrr = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100,
                                 dtype=np.float32, reorth=True)
            Qrr = Qrr.astype(np.float64)
            Qserial = Qserial.astype(np.float64)
            a_sp.append(np.mean(np.sign(Qserial) == np.sign(V_sp)))
            b_sp.append(np.mean(np.sign(Qrr) == np.sign(V_sp)))
            ab.append(np.mean(np.sign(Qserial) == np.sign(Qrr)))
            col_a.append(np.mean(np.einsum('ij,ij->j', Qserial, V_sp) > 0))
            col_b.append(np.mean(np.einsum('ij,ij->j', Qrr, V_sp) > 0))
        print(f"  {name:12s} {np.mean(a_sp):16.4f} {np.mean(b_sp):12.4f} {np.mean(ab):13.4f} "
              f"{np.mean(col_a):7.4f} {np.mean(col_b):7.4f}", flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    run(n, trials)
