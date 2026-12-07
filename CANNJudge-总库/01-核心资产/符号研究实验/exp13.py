"""exp13.py — 参考族大扫描：找 R 使 (our_v2 vs R ≈ 0.5835) 且 (our_vR1 vs R ≈ 0.458)。

平台观测：our_v2(串行自然) = 58.35% 平均；our_vR1(RR-sim 自然) = 45.8% 平均。
本地候选参考族：dsyevr/dsyevd/dsyev_ev/dsyevr_evx + 各驱动器。
矩阵：tri_rand（主）、random、lam_construct。
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from kernel_sim import KernelSim, F32
from kernel_rrsim_preview import rrsim_solve  # 注意：无排序版本；用 diag7 的带排序版本
from jacobi_ref import jacobi_eigh

rng = np.random.default_rng(211)


# ---- 带排序的 RR-sim（diag7 版，复制为本地函数）----
def rrsim_sorted(A, n, max_sweeps=100, tol=F32(1e-6)):
    from kernel_rrsim_preview import make_rounds
    sim = KernelSim(n)
    A = A.copy().astype(F32)
    idx = np.triu_indices(n, k=1)
    A[idx] = A.T[idx]
    Q = np.eye(n, dtype=F32)
    rounds = make_rounds(n)
    normA = F32(0)
    for i in range(n):
        for j in range(i + 1):
            v = A[i, j]
            normA = F32(normA + (v * v if i == j else F32(2) * v * v))
    normA = sim._sqrt(normA)
    for _ in range(max_sweeps):
        off2 = F32(0)
        for pairs in rounds:
            m = len(pairs)
            if m == 0:
                continue
            app = np.empty(m, dtype=F32); aqq = np.empty(m, dtype=F32); apq = np.empty(m, dtype=F32)
            ts = np.empty(m, dtype=F32); cs = np.empty(m, dtype=F32); sss = np.empty(m, dtype=F32)
            for kk, (p, q) in enumerate(pairs):
                apq[kk] = A[p, q]
                off2 = F32(off2 + F32(2) * apq[kk] * apq[kk])
                app[kk] = A[p, p]; aqq[kk] = A[q, q]
                if apq[kk] == 0:
                    ts[kk] = F32(0); cs[kk] = F32(1); sss[kk] = F32(0)
                    continue
                t, c, s = sim._compute_rotation(A[p, p], A[q, q], apq[kk])
                ts[kk] = t; cs[kk] = c; sss[kk] = s
            for kk, (p, q) in enumerate(pairs):
                t = ts[kk]; c = cs[kk]; s = sss[kk]
                if t == 0 and s == 0:
                    continue
                rp = A[p, :].copy(); rq = A[q, :].copy()
                A[p, :] = c * rp - s * rq
                A[q, :] = s * rp + c * rq
            for kk, (p, q) in enumerate(pairs):
                t = ts[kk]; c = cs[kk]; s = sss[kk]
                if t == 0 and s == 0:
                    continue
                cp = A[:, p].copy(); cq = A[:, q].copy()
                A[:, p] = c * cp - s * cq
                A[:, q] = s * cp + c * cq
            for kk, (p, q) in enumerate(pairs):
                if apq[kk] == 0:
                    continue
                t = ts[kk]
                A[p, p] = F32(app[kk] - t * apq[kk])
                A[q, q] = F32(aqq[kk] + t * apq[kk])
                A[p, q] = F32(0); A[q, p] = F32(0)
            for kk, (p, q) in enumerate(pairs):
                t = ts[kk]; c = cs[kk]; s = sss[kk]
                if t == 0 and s == 0:
                    continue
                qp = Q[:, p].copy(); qq = Q[:, q].copy()
                Q[:, p] = c * qp - s * qq
                Q[:, q] = s * qp + c * qq
        for j in range(n):
            for k in range(j):
                dot = F32(0)
                for i in range(n):
                    dot = F32(dot + Q[i, k] * Q[i, j])
                Q[:, j] = Q[:, j] - dot * Q[:, k]
            nrm = F32(0)
            for i in range(n):
                nrm = F32(nrm + Q[i, j] * Q[i, j])
            nrm = sim._sqrt(nrm)
            if nrm > 0:
                Q[:, j] = Q[:, j] / nrm
        if sim._sqrt(off2) <= tol * normA:
            break
    w = np.diag(A)
    order = np.argsort(w, kind='stable')
    Q = Q[:, order]
    return Q.astype(np.float64)


def tri_rand(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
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


REFS = {
    'scipy_evr': lambda A: sla.eigh(A.astype(np.float64), driver='evr')[1],
    'scipy_evd': lambda A: sla.eigh(A.astype(np.float64), driver='evd')[1],
    'scipy_ev': lambda A: sla.eigh(A.astype(np.float64), driver='ev')[1],
    'scipy_evx': lambda A: sla.eigh(A.astype(np.float64), driver='evx')[1],
    'numpy': lambda A: np.linalg.eigh(A.astype(np.float64))[1],
}


def run(n=16, trials=6):
    print(f"=== exp13 参考族扫描 n={n} trials={trials} ===")
    print("目标模式：v2≈0.5835 且 vR1≈0.458（差 ≈ +0.125）")
    for cname, ctor in {'tri_rand': tri_rand, 'random': rand_sym, 'lam': lam_construct}.items():
        res = {}
        for rname, rfn in REFS.items():
            a2, a1 = [], []
            for t in range(trials):
                A = ctor(n)
                V = rfn(A)
                Q2 = KernelSim(n, pair_order='serial').solve(A, 'L')[1]
                Q1 = rrsim_sorted(A, n)
                a2.append(np.mean(np.sign(Q2) == np.sign(V)))
                a1.append(np.mean(np.sign(Q1) == np.sign(V)))
            res[rname] = (np.mean(a2), np.mean(a1))
            print(f"  {cname:9s} vs {rname:10s}: v2={np.mean(a2):.4f}  vR1={np.mean(a1):.4f}  (Δ={np.mean(a2)-np.mean(a1):+.4f})", flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    run(n, trials)
