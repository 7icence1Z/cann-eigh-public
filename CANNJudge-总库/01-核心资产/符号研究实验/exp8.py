"""exp8.py — RR(同时) vs RR(顺序串行) vs serial：谁在 tri 类构造上最接近 scipy 符号。

目的：为 kernel 改造选最小必要变更。
  A) serial        — 当前 kernel（p<q 串行扫描）
  B) RR-sim        — 轮次制同时旋转（numpy 广播 = jacobi_ref）
  C) RR-seq        — 轮次制"顺序串行"旋转（枚举顺序=round-robin 表，逐对即时更新）★
  D) RR-seq-norm   — C 但用与 kernel 相同的 ComputeRotation（同一公式）
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, F32
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh, _round_robin_rounds

rng = np.random.default_rng(83)


def tri_rand(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def lap_scaled(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(2.5, 6, n)
    e = np.full(n - 1, -1.0, dtype=F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


def rr_seq_solve(A, n, max_sweeps=100, tol=F32(1e-6), uplo='L', same_formula=True):
    """RR 配对表 + 串行即时更新的 Jacobi。same_formula=True 用 kernel 的 ComputeRotation。"""
    A = A.copy().astype(F32)
    if uplo == 'L':
        idx = np.triu_indices(n, k=1)
        A[idx] = A.T[idx]
    else:
        idx = np.tril_indices(n, k=-1)
        A[idx] = A.T[idx]
    Q = np.eye(n, dtype=F32)
    sim = KernelSim(n)  # for _sqrt / _compute_rotation

    rounds = _round_robin_rounds(n)
    normA = F32(0)
    for i in range(n):
        for j in range(i + 1):
            v = A[i, j]
            normA = F32(normA + (v * v if i == j else F32(2) * v * v))
    normA = sim._sqrt(normA)

    for _ in range(max_sweeps):
        off2 = F32(0)
        for (plo, phi) in rounds:
            for kk in range(len(plo)):
                p, q = int(plo[kk]), int(phi[kk])
                apq = A[p, q]
                off2 = F32(off2 + F32(2) * apq * apq)
                if apq == 0:
                    continue
                if same_formula:
                    t, c, s = sim._compute_rotation(A[p, p], A[q, q], apq)
                else:
                    tau = F32((A[q, q] - A[p, p]) / (F32(2) * apq))
                    if tau >= 0:
                        tt = F32(1) / (tau + sim._sqrt(F32(1) + tau * tau))
                    else:
                        tt = -F32(1) / (-tau + sim._sqrt(F32(1) + tau * tau))
                    c = F32(1) / sim._sqrt(F32(1) + tt * tt); s = tt * c; t = tt
                app_, aqq_ = A[p, p], A[q, q]
                A[p, p] = F32(app_ - t * apq)
                A[q, q] = F32(aqq_ + t * apq)
                mask = (np.arange(n) != p) & (np.arange(n) != q)
                akp = A[mask, p].copy(); akq = A[mask, q].copy()
                nkp = c * akp - s * akq
                nkq = s * akp + c * akq
                A[mask, p] = nkp; A[p, mask] = nkp
                A[mask, q] = nkq; A[q, mask] = nkq
                A[p, q] = F32(0); A[q, p] = F32(0)
                vkp = Q[:, p].copy(); vkq = Q[:, q].copy()
                Q[:, p] = c * vkp - s * vkq
                Q[:, q] = s * vkp + c * vkq
        if sim._sqrt(off2) <= tol * normA:
            break
    return Q.astype(np.float64)


def run(n, trials=10):
    print(f"=== n={n}, trials={trials} ===", flush=True)
    for cname, ctor in {'tri_rand': tri_rand, 'lap_scaled': lap_scaled}.items():
        res = {k: [] for k in ['serial', 'RR-sim', 'RR-seq', 'RR-seq-nf']}
        res_col = {k: [] for k in ['serial', 'RR-sim', 'RR-seq']}
        for t in range(trials):
            A = ctor(n)
            _, V_sp = sla.eigh(A.astype(np.float64))
            Qserial = KernelSim(n, sym_mode='raw').solve(A, 'L')[1]
            _, Qrr = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100, dtype=np.float32, reorth=True)
            Qrr = Qrr.astype(np.float64)
            Qseq = rr_seq_solve(A, n, same_formula=True)
            Qseq_nf = rr_seq_solve(A, n, same_formula=False)
            res['serial'].append(np.mean(np.sign(Qserial) == np.sign(V_sp)))
            res['RR-sim'].append(np.mean(np.sign(Qrr) == np.sign(V_sp)))
            res['RR-seq'].append(np.mean(np.sign(Qseq) == np.sign(V_sp)))
            res['RR-seq-nf'].append(np.mean(np.sign(Qseq_nf) == np.sign(V_sp)))
            for k, Q in [('serial', Qserial), ('RR-sim', Qrr), ('RR-seq', Qseq)]:
                res_col[k].append(np.mean(np.einsum('ij,ij->j', Q, V_sp) > 0))
            print(f"  [{cname} {t+1}/{trials}] serial={res['serial'][-1]:.3f} RRsim={res['RR-sim'][-1]:.3f} RRseq={res['RR-seq'][-1]:.3f}", flush=True)
        print(f"--- {cname} n={n} ---")
        for k in res:
            print(f"    {k:10s} elem={np.mean(res[k]):.4f}  (col: {np.mean(res_col.get(k,[0])):.4f})")


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    run(n, trials)
