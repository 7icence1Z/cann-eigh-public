"""exp12.py — 分解 preview 与 jacobi_ref 的差异来源：
  V0 = preview 原样（f32 参数 + make_rounds）
  V1 = preview + f64 参数（其余不变）
  V2 = preview + _round_robin_rounds 配对表（其余不变）
  V3 = preview + f64 + numpy 配对表
  V4 = V3 + 轮首收敛检查（ref 语义）
先做配对表等价断言。
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from kernel_sim import F32, KernelSim
from kernel_rrsim_preview import make_rounds, tri_rand as _tr
from jacobi_ref import _round_robin_rounds, jacobi_eigh

# --- 配对表等价断言 ---
for n in (15, 16, 17, 32):
    mine = make_rounds(n)
    ref = _round_robin_rounds(n)
    ref_l = [[(int(a), int(b)) for a, b in zip(lo.tolist(), hi.tolist())] for (lo, hi) in ref]
    same = mine == ref_l
    print(f"pair table n={n}: {'SAME' if same else 'DIFFER'}")
    if not same:
        for i, (m, r) in enumerate(zip(mine, ref_l)):
            if m != r:
                print(f"  round{i}: mine={m[:4]}... ref={r[:4]}...")

rng = np.random.default_rng(151)


def solve_variant(A, n, param='f32', pairs_src='mine', conv='sweepend', max_sweeps=100, tol=F32(1e-6)):
    sim = KernelSim(n)
    A = A.copy().astype(F32)
    idx = np.triu_indices(n, k=1)
    A[idx] = A.T[idx]
    Q = np.eye(n, dtype=F32)
    if pairs_src == 'mine':
        rounds = make_rounds(n)
    else:
        rounds = [[(int(a), int(b)) for a, b in zip(lo.tolist(), hi.tolist())]
                  for (lo, hi) in _round_robin_rounds(n)]

    normA = F32(0)
    for i in range(n):
        for j in range(i + 1):
            v = A[i, j]
            normA = F32(normA + (v * v if i == j else F32(2) * v * v))
    normA = sim._sqrt(normA)

    for _ in range(max_sweeps):
        if conv == 'roundhead':
            w64 = A.astype(np.float64)
            total = (w64 * w64).sum()
            diag = np.diagonal(w64)
            offr = np.sqrt(max(total - (diag * diag).sum(), 0.0)) / max(np.sqrt(total), 1e-300)
            if offr <= 1e-6:
                break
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
                if param == 'f32':
                    t, c, s = sim._compute_rotation(A[p, p], A[q, q], apq[kk])
                else:
                    a64, q64, pq64 = float(A[p, p]), float(A[q, q]), float(apq[kk])
                    tau = (q64 - a64) / (2.0 * pq64)
                    sgn = -1.0 if tau < 0 else 1.0
                    tt = sgn / (abs(tau) + np.sqrt(1.0 + tau * tau))
                    c = F32(1.0 / np.sqrt(1.0 + tt * tt)); s = F32(tt) * c; t = F32(tt)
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
        if conv == 'sweepend' and sim._sqrt(off2) <= tol * normA:
            break
    return Q.astype(np.float64)


def run(n=16, trials=5):
    print(f"=== exp12 n={n} trials={trials} ===", flush=True)
    variants = {
        'V0 f32+mine': dict(param='f32', pairs_src='mine'),
        'V1 f64+mine': dict(param='f64', pairs_src='mine'),
        'V2 f32+np': dict(param='f32', pairs_src='np'),
        'V3 f64+np': dict(param='f64', pairs_src='np'),
        'V4 f64+np+roundhead': dict(param='f64', pairs_src='np', conv='roundhead'),
    }
    res = {k: [] for k in variants}
    res['jacobi_ref'] = []
    for t in range(trials):
        A = _tr(n)
        _, V_sp = sla.eigh(A.astype(np.float64))
        for k, kw in variants.items():
            Q = solve_variant(A, n, **kw)
            res[k].append(np.mean(np.sign(Q) == np.sign(V_sp)))
        _, Qf = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100, dtype=np.float32, reorth=True)
        res['jacobi_ref'].append(np.mean(np.sign(Qf.astype(np.float64)) == np.sign(V_sp)))
        print(f"[t{t+1}] " + " ".join(f"{k}={res[k][-1]:.3f}" for k in res), flush=True)
    print("--- 平均 ---")
    for k in res:
        print(f"  {k:22s} {np.mean(res[k]):.4f}")


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    run(n, trials)
