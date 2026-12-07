"""kernel_rrsim_preview.py — 按"将要在 kernel 里实现的结构"逐条模拟 RR-sim：

  1. 配对表：圆桌轮转（与 _round_robin_rounds 同语义，但按"kernel 将现场生成"的方式）
  2. 每轮：先采集全对 (app,aqq,apq)（轮首）→ 算 (t,c,s)（f32, kernel 公式含 sqrt 牛顿精化）
  3. 行相位（就地逐对；行独享）→ 列相位 → 对角覆盖 → Q 相位
  4. 收敛：off2 累加（旋转前）+ 轮末检查 sqrt(off2) <= tol*||A||（现状 kernel 语义）
  5. 重正交：MGS（现状 kernel），每轮末
验证目标：tri_rand n=16 → 对齐率应 ~0.9（接近 jacobi_ref 0.93）
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import F32, KernelSim

rng = np.random.default_rng(131)


def make_rounds(n):
    """kernel 风格现场生成：圆桌轮转配对表（语义同 _round_robin_rounds）。"""
    m2 = n if n % 2 == 0 else n + 1
    rounds = []
    for r in range(m2 - 1):
        raw = [(m2 - 1, r)]
        for i in range(1, m2 // 2):
            raw.append(((r + i) % (m2 - 1), (r - i) % (m2 - 1)))
        cleaned = []
        for (p, q) in raw:
            if p < n and q < n and p != q:
                cleaned.append((min(p, q), max(p, q)))
        rounds.append(cleaned)
    return rounds


def rrsim_solve(A, n, max_sweeps=100, tol=F32(1e-6), uplo='L', conv='sweepend'):
    """RR-sim 版求解（kernel 将实现的结构）。conv: 'sweepend'（现状语义）|'roundhead'。"""
    sim = KernelSim(n)
    A = A.copy().astype(F32)
    if uplo == 'L':
        idx = np.triu_indices(n, k=1)
        A[idx] = A.T[idx]
    else:
        idx = np.tril_indices(n, k=-1)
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
            # Pass A: 轮首采集 + 参数
            app = np.empty(m, dtype=F32); aqq = np.empty(m, dtype=F32); apq = np.empty(m, dtype=F32)
            ts = np.empty(m, dtype=F32); cs = np.empty(m, dtype=F32); sss = np.empty(m, dtype=F32)
            for kk, (p, q) in enumerate(pairs):
                apq[kk] = A[p, q]
                off2 = F32(off2 + F32(2) * apq[kk] * apq[kk])
                if apq[kk] == 0:
                    ts[kk] = F32(0); cs[kk] = F32(1); sss[kk] = F32(0)
                    app[kk] = A[p, p]; aqq[kk] = A[q, q]
                    continue
                app[kk] = A[p, p]; aqq[kk] = A[q, q]
                t, c, s = sim._compute_rotation(A[p, p], A[q, q], apq[kk])
                ts[kk] = t; cs[kk] = c; sss[kk] = s
            # Pass B: 行相位（就地逐对，行独享）
            for kk, (p, q) in enumerate(pairs):
                t = ts[kk]; c = cs[kk]; s = sss[kk]
                if t == 0 and s == 0:
                    continue
                rp = A[p, :].copy(); rq = A[q, :].copy()
                A[p, :] = c * rp - s * rq
                A[q, :] = s * rp + c * rq
            # Pass C: 列相位
            for kk, (p, q) in enumerate(pairs):
                t = ts[kk]; c = cs[kk]; s = sss[kk]
                if t == 0 and s == 0:
                    continue
                cp = A[:, p].copy(); cq = A[:, q].copy()
                A[:, p] = c * cp - s * cq
                A[:, q] = s * cp + c * cq
            # Pass D: 对角覆盖 + 交叉清零
            for kk, (p, q) in enumerate(pairs):
                if apq[kk] == 0:
                    continue
                t = ts[kk]
                A[p, p] = F32(app[kk] - t * apq[kk])
                A[q, q] = F32(aqq[kk] + t * apq[kk])
                A[p, q] = F32(0); A[q, p] = F32(0)
            # Pass E: Q 相位（列 = 特征向量；读轮首/当前值——列独享）
            for kk, (p, q) in enumerate(pairs):
                t = ts[kk]; c = cs[kk]; s = sss[kk]
                if t == 0 and s == 0:
                    continue
                qp = Q[:, p].copy(); qq = Q[:, q].copy()
                Q[:, p] = c * qp - s * qq
                Q[:, q] = s * qp + c * qq
        # MGS 重正交（现状 kernel 逻辑）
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
        # 收敛检查（现状 kernel 语义：轮末检查）
        if sim._sqrt(off2) <= tol * normA:
            break
    return Q.astype(np.float64)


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


def run(n, trials):
    print(f"=== kernel-RRsim 预览 n={n} trials={trials} ===", flush=True)
    for cname, ctor in {'tri_rand': tri_rand, 'lap_scaled': lap_scaled}.items():
        res = []
        res_serial = []
        for t in range(trials):
            A = ctor(n)
            _, V_sp = sla.eigh(A.astype(np.float64))
            Q = rrsim_solve(A, n)
            res.append(np.mean(np.sign(Q) == np.sign(V_sp)))
            Qs = KernelSim(n).solve(A, 'L')[1]
            res_serial.append(np.mean(np.sign(Qs) == np.sign(V_sp)))
            print(f"  [{cname} {t+1}/{trials}] rrsim={res[-1]:.3f} serial={res_serial[-1]:.3f}", flush=True)
        print(f"--- {cname} n={n}: kernel-RRsim={np.mean(res):.4f}  serial={np.mean(res_serial):.4f}", flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]); trials = int(sys.argv[2])
    run(n, trials)
