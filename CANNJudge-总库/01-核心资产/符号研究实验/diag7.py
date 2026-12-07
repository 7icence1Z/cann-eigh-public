"""diag7.py — 修复（加最终排序）后重测：kernel 语义 RR-sim 是否 ≈ jacobi_ref。"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from kernel_sim import F32, KernelSim
from kernel_rrsim_preview import make_rounds, tri_rand
from jacobi_ref import jacobi_eigh

def rrsim_solve_sorted(A, n, max_sweeps=100, tol=F32(1e-6), param='f32'):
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
        # MGS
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
    # ★ 最终排序（按对角）
    w = np.diag(A)
    order = np.argsort(w, kind='stable')
    Q = Q[:, order]
    return Q.astype(np.float64)

n = 16
print("=== 修复后（带排序）对照 ===")
for t in range(4):
    A = tri_rand(n)
    _, V_sp = sla.eigh(A.astype(np.float64))
    Qn = rrsim_solve_sorted(A, n)
    _, Qf = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100, dtype=np.float32, reorth=True)
    Qf = Qf.astype(np.float64)
    aN = np.mean(np.sign(Qn) == np.sign(V_sp))
    aF = np.mean(np.sign(Qf) == np.sign(V_sp))
    print(f"  [t{t+1}] kernel-RRsim(排序版)={aN:.4f}  jacobi_ref={aF:.4f}")
