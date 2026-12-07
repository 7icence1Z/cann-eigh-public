"""exp9.py — 分离"同时性"与"收敛语义"：谁让 RR 逼近 scipy？

变体（tri_rand / lap_scaled, n=16）：
  X0 = RR-seq + kernel off2 语义            （已知 ~50%）
  X1 = RR-seq + 轮首 off_ratio 检查(f64)    （分离"收敛语义"）
  X2 = X1 但参数计算用 kernel 公式(f32)      （分离"公式"）
  X3 = RR-sim + kernel off2 语义            （分离"同时性"）
  X4 = RR-sim 关闭重正交                     （分离"NS 重正交"）
  X5 = RR-sim + MGS（kernel 风格重正交）      （分离"重正交方法"）
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, F32
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh, _round_robin_rounds, _ns_reorth_, _row_mix

rng = np.random.default_rng(97)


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


def rr_seq_var(A, n, conv='kernel', formula='kernel', max_sweeps=100, tol=F32(1e-6), uplo='L'):
    """RR 表 + 串行即时更新。conv: 'kernel'(off2 累加) | 'ref'(轮首 off_ratio f64)。
       formula: 'kernel'(f32 ComputeRotation) | 'ref'(f64 公式)。"""
    A = A.copy().astype(F32)
    if uplo == 'L':
        idx = np.triu_indices(n, k=1)
        A[idx] = A.T[idx]
    else:
        idx = np.tril_indices(n, k=-1)
        A[idx] = A.T[idx]
    Q = np.eye(n, dtype=F32)
    sim = KernelSim(n)
    rounds = _round_robin_rounds(n)

    def off_ratio():
        w64 = A.astype(np.float64)
        total = (w64 * w64).sum()
        diag = np.diagonal(w64)
        off2 = max(total - (diag * diag).sum(), 0.0)
        return np.sqrt(off2) / max(np.sqrt((w64 * w64).sum()), 1e-300)

    normA = F32(0)
    for i in range(n):
        for j in range(i + 1):
            v = A[i, j]
            normA = F32(normA + (v * v if i == j else F32(2) * v * v))
    normA = sim._sqrt(normA)

    for _ in range(max_sweeps):
        if conv == 'ref' and off_ratio() <= 1e-6:
            break
        off2 = F32(0)
        for (plo, phi) in rounds:
            for kk in range(len(plo)):
                p, q = int(plo[kk]), int(phi[kk])
                apq = A[p, q]
                off2 = F32(off2 + F32(2) * apq * apq)
                if apq == 0:
                    continue
                if formula == 'kernel':
                    t, c, s = sim._compute_rotation(A[p, p], A[q, q], apq)
                else:
                    app64 = np.float64(A[p, p]); aqq64 = np.float64(A[q, q]); apq64 = np.float64(apq)
                    tau = (aqq64 - app64) / (2.0 * apq64)
                    sgn = -1.0 if tau < 0 else 1.0
                    tt = sgn / (abs(tau) + np.sqrt(1.0 + tau * tau))
                    c = F32(1.0 / np.sqrt(1.0 + tt * tt)); s = F32(tt) * c; t = F32(tt)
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
        if conv == 'kernel' and sim._sqrt(off2) <= tol * normA:
            break
    return Q.astype(np.float64)


def rr_sim_var(A, n, conv='ref', reorth='ns', max_sweeps=100, tol=1e-6, uplo='L', q_dtype=np.float32):
    """RR 同时（向量化）+ 可切换收敛/重正交。参考 jacobi_ref 主流程。"""
    dtype = np.float32
    A_eff = A.copy()
    if uplo == 'L':
        idx = np.triu_indices(n, k=1)
        A_eff[idx] = A_eff.T[idx]
    else:
        idx = np.tril_indices(n, k=-1)
        A_eff[idx] = A_eff.T[idx]
    W = A_eff.astype(dtype, copy=True)
    Qa = np.eye(n, dtype=q_dtype)
    rounds = _round_robin_rounds(n)
    sim = KernelSim(n)
    normA64 = np.sqrt((W.astype(np.float64) ** 2).sum())
    normA = F32(normA64) if conv == 'kernel' else None
    buf1 = np.empty((n,), dtype=dtype); buf2 = np.empty((n,), dtype=dtype)
    Qbuf1 = np.empty((n,), dtype=q_dtype); Qbuf2 = np.empty((n,), dtype=q_dtype)

    def off_ratio():
        w64 = W.astype(np.float64)
        total = (w64 * w64).sum()
        diag = np.diagonal(w64)
        return np.sqrt(max(total - (diag * diag).sum(), 0.0)) / max(np.sqrt(total), 1e-300)

    for _ in range(max_sweeps):
        if conv == 'ref' and off_ratio() <= tol:
            break
        off2 = F32(0)
        for (plo, phi) in rounds:
            m = len(plo)
            if m == 0:
                continue
            # 一维向量化：把每轮的 m 对全部一起处理
            app = W[plo, plo].astype(np.float64)
            aqq = W[phi, phi].astype(np.float64)
            apq = W[plo, phi].astype(np.float64)
            for kk in range(m):
                off2 = F32(off2 + F32(2) * F32(apq[kk]) * F32(apq[kk]))
            nz = apq != 0.0
            denom = np.where(nz, 2.0 * np.where(nz, apq, 1.0), 1.0)
            tau = np.where(nz, (aqq - app) / denom, 0.0)
            sgn = np.where(tau < 0.0, -1.0, 1.0)
            t = np.where(nz, sgn / (np.abs(tau) + np.sqrt(1.0 + tau * tau)), 0.0)
            inv = 1.0 / np.sqrt(1.0 + t * t)
            cA = inv.astype(dtype); sA = (t * inv).astype(dtype)
            # 行相位（同时）
            Rp = W[plo, :].copy(); Rq = W[phi, :].copy()
            W[plo, :] = cA[:, None] * Rp - sA[:, None] * Rq
            W[phi, :] = sA[:, None] * Rp + cA[:, None] * Rq
            # 列相位（同时）
            Xt = W.T.copy()
            Rp2 = Xt[plo, :].copy(); Rq2 = Xt[phi, :].copy()
            Xt[plo, :] = cA[:, None] * Rp2 - sA[:, None] * Rq2
            Xt[phi, :] = sA[:, None] * Rp2 + cA[:, None] * Rq2
            W = Xt.T.copy()
            # 对角更新
            W[plo, plo] = (app - t * apq).astype(dtype)
            W[phi, phi] = (aqq + t * apq).astype(dtype)
            W[plo, phi] = 0; W[phi, plo] = 0
            # Q 累积（行相位，Qa 行=Q 列）
            Qp = Qa[plo, :].copy(); Qq = Qa[phi, :].copy()
            cQ = inv.astype(q_dtype); sQ = (t * inv).astype(q_dtype)
            Qa[plo, :] = cQ[:, None] * Qp - sQ[:, None] * Qq
            Qa[phi, :] = sQ[:, None] * Qp + cQ[:, None] * Qq
        if conv == 'kernel' and sim._sqrt(off2) <= tol * normA:
            break
        if reorth == 'ns':
            QaV = Qa[None]
            _ns_reorth_(QaV)
        elif reorth == 'mgs':
            Qmat = Qa.T.copy()  # 列=Q 列
            for j in range(n):
                for k in range(j):
                    dot = F32(0)
                    for i in range(n):
                        dot = F32(dot + Qmat[i, k] * Qmat[i, j])
                    Qmat[:, j] = Qmat[:, j] - dot * Qmat[:, k]
                nrm = F32(0)
                for i in range(n):
                    nrm = F32(nrm + Qmat[i, j] * Qmat[i, j])
                nrm = sim._sqrt(nrm)
                if nrm > 0:
                    Qmat[:, j] = Qmat[:, j] / nrm
            Qa = Qmat.T.copy()
    Q = np.ascontiguousarray(Qa.swapaxes(-1, -2)).astype(np.float64)
    return Q


def run(n=16, trials=8):
    print(f"=== n={n}, trials={trials} ===", flush=True)
    for cname, ctor in {'tri_rand': tri_rand, 'lap_scaled': lap_scaled}.items():
        res = {k: [] for k in ['X0', 'X1', 'X2', 'X3', 'X4', 'X5']}
        for t in range(trials):
            A = ctor(n)
            _, V_sp = sla.eigh(A.astype(np.float64))
            for key, Q in [
                ('X0', rr_seq_var(A, n, conv='kernel', formula='kernel')),
                ('X1', rr_seq_var(A, n, conv='ref', formula='ref')),
                ('X2', rr_seq_var(A, n, conv='ref', formula='kernel')),
                ('X3', rr_sim_var(A, n, conv='kernel')),
                ('X4', rr_sim_var(A, n, conv='ref', reorth='none')),
                ('X5', rr_sim_var(A, n, conv='ref', reorth='mgs')),
            ]:
                res[key].append(np.mean(np.sign(Q) == np.sign(V_sp)))
            print(f"[{cname} {t+1}/{trials}] " + " ".join(f"{k}={res[k][-1]:.3f}" for k in res), flush=True)
        print(f"--- {cname} n={n} 平均 ---")
        for k in res:
            print(f"    {k}: {np.mean(res[k]):.4f}", flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    run(n, trials)
