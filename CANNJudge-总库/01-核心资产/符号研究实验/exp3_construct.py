"""exp3_construct.py — 找能复现"平台对齐率模式"的测试矩阵构造。

平台实测（our kernel raw vs 平台参考）：
  n=15/16 的 4 个 case 平均 66%（.625/.7333/.6875/.6）
  n=128 的 2 个 case ~50.4%/55.1%
目标：哪些矩阵构造能给出"小 n 高对齐、大 n 低对齐"的分化？
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, rand_sym, F32

sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh


def make_random(n, rng):
    return rand_sym(n, rng)


def make_diag_dom(n, rng, eps):
    """对角占优：diag(U[1,10]) + eps*随机对称"""
    D = np.diag(rng.uniform(1, 10, n)).astype(F32)
    S = rand_sym(n, rng)
    return (D + F32(eps) * S).astype(F32)


def make_lam_construct(n, rng):
    """Q diag(1..n) Q^T 构造（Q Haar 随机正交）"""
    X = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(X)
    Q = Q * np.sign(np.diag(R))
    lam = np.arange(1, n + 1, dtype=np.float64)
    A = (Q * lam) @ Q.T
    return ((A + A.T) / 2).astype(F32)


def make_lam_construct_gap(n, rng):
    """λ 有间隔约束的构造：λ_i = i 加随机间隙"""
    X = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(X)
    Q = Q * np.sign(np.diag(R))
    lam = np.cumsum(rng.uniform(0.5, 1.5, n))
    A = (Q * lam) @ Q.T
    return ((A + A.T) / 2).astype(F32)


def make_tridiag(n, rng):
    A = np.zeros((n, n), dtype=F32)
    d = rng.uniform(1, 10, n).astype(F32)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
    A[np.arange(n), np.arange(n)] = d
    i = np.arange(n - 1)
    A[i, i + 1] = e
    A[i + 1, i] = e
    return A


def make_diag_plus_rank(n, rng, k):
    """对角 + 低秩扰动"""
    D = np.diag(rng.uniform(1, 20, n)).astype(F32)
    L = rng.standard_normal((n, k)).astype(F32)
    return (D + L @ L.T).astype(F32)


def make_identity_perturb(n, rng, eps):
    """I + eps * 随机对称（特征值接近 1，特征向量敏感）"""
    return (np.eye(n, dtype=F32) + F32(eps) * rand_sym(n, rng)).astype(F32)


CONSTRUCTS = {
    'random': lambda n, r: make_random(n, r),
    'diagdom_e0.1': lambda n, r: make_diag_dom(n, r, 0.1),
    'diagdom_e0.5': lambda n, r: make_diag_dom(n, r, 0.5),
    'diagdom_e2': lambda n, r: make_diag_dom(n, r, 2.0),
    'lambda_1to_n': lambda n, r: make_lam_construct(n, r),
    'lambda_gap': lambda n, r: make_lam_construct_gap(n, r),
    'tridiag': lambda n, r: make_tridiag(n, r),
    'diag_rank3': lambda n, r: make_diag_plus_rank(n, r, 3),
    'I_perturb_0.1': lambda n, r: make_identity_perturb(n, r, 0.1),
    'I_perturb_1': lambda n, r: make_identity_perturb(n, r, 1.0),
}


def run(n, trials=15):
    rng = np.random.default_rng(23)
    print(f"=== n={n}, trials={trials} — our(kernel-sim raw) vs scipy 对齐率 ===")
    for name, fn in CONSTRUCTS.items():
        agrees = []
        agrees_np = []
        for t in range(trials):
            A = fn(n, rng)
            _, V_sp = sla.eigh(A.astype(np.float64))
            _, V_np = np.linalg.eigh(A.astype(np.float64))
            sim = KernelSim(n, sym_mode='raw')
            _, Q = sim.solve(A, 'L')
            agrees.append(np.mean(np.sign(Q) == np.sign(V_sp)))
            agrees_np.append(np.mean(np.sign(Q) == np.sign(V_np)))
        print(f"  {name:16s} vs scipy: {np.mean(agrees):.4f} ± {np.std(agrees):.4f}   vs numpy: {np.mean(agrees_np):.4f}")


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    run(n, trials)
