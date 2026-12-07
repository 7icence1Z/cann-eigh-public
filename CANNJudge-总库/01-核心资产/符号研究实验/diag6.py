"""diag6.py — 三步对拍：
  step1: 逐行复刻 jacobi_ref 的 1 sweep（原样写法）== 本尊 jacobi_eigh(1 sweep)?
  step2: 复刻版 vs preview：第一轮后的 W 与 Qa 最大差
  step3: 若第 1 轮后即不同：逐对（首几对）参数对比
"""
import sys
import numpy as np

sys.path.insert(0, '/tmp/eigh_sign_exp')
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from kernel_sim import F32
from kernel_rrsim_preview import rrsim_solve, tri_rand
from jacobi_ref import jacobi_eigh, _round_robin_rounds, _row_mix, _ns_reorth_, complete_symmetric

F64 = np.float64
rng = np.random.default_rng(11)
n = 16
A = tri_rand(n)


# ---------- step1: 逐行复刻 jacobi_ref 的 1 sweep ----------
def ref_clone(A, n, n_rounds=1, reorth=False, dump=None):
    dtype = np.float32
    A_eff = complete_symmetric(A, 'L')
    W = A_eff.astype(dtype, copy=True).reshape(1, n, n)
    m2 = n if n % 2 == 0 else n + 1
    Qa = np.eye(m2, dtype=dtype).reshape(1, m2, m2).copy()
    rounds = _round_robin_rounds(n)
    m_max = n // 2
    buf1 = np.empty((1, m_max, m2), dtype=dtype)
    buf2 = np.empty((1, m_max, m2), dtype=dtype)
    Qbuf1 = np.empty((1, m_max, m2), dtype=dtype)
    Qbuf2 = np.empty((1, m_max, m2), dtype=dtype)
    Xt = np.empty((1, m2, m2), dtype=dtype)
    for cnt in range(n_rounds):
        for (p, q) in rounds:
            if p.size == 0:
                continue
            app = W[:, p, p].astype(F64)
            aqq = W[:, q, q].astype(F64)
            apq = W[:, p, q].astype(F64)
            nz = apq != 0.0
            denom = np.where(nz, 2.0 * np.where(nz, apq, 1.0), 1.0)
            tau = np.where(nz, (aqq - app) / denom, 0.0)
            tau = np.nan_to_num(tau, nan=0.0, posinf=np.finfo(F64).max, neginf=-np.finfo(F64).max)
            sgn = np.where(tau < 0.0, -1.0, 1.0)
            t = np.where(nz, sgn / (np.abs(tau) + np.sqrt(1.0 + tau * tau)), 0.0)
            inv = 1.0 / np.sqrt(1.0 + t * t)
            c = inv; s = t * inv
            cA = c.astype(dtype); sA = s.astype(dtype)
            mp = p.size
            _row_mix(W, p, q, cA, sA, buf1[:, :mp, :], buf2[:, :mp, :])
            np.copyto(Xt, W.transpose(0, 2, 1))
            _row_mix(Xt, p, q, cA, sA, buf1[:, :mp, :], buf2[:, :mp, :])
            np.copyto(W, Xt.transpose(0, 2, 1))
            W[:, p, p] = (app - t * apq).astype(dtype)
            W[:, q, q] = (aqq + t * apq).astype(dtype)
            W[:, p, q] = 0
            W[:, q, p] = 0
            cQ = c.astype(dtype); sQ = s.astype(dtype)
            _row_mix(Qa, p, q, cQ, sQ, Qbuf1[:, :mp, :], Qbuf2[:, :mp, :])
        if reorth:
            _ns_reorth_(Qa)
    if dump is not None:
        dump['W'] = W[0].copy(); dump['Qa'] = Qa[0].copy()
    return W[0].copy(), Qa[0].copy()


# step1: 复刻 vs 本尊（1 sweep, reorth=False）
Wc, Qc = ref_clone(A, n, n_rounds=1, reorth=False)
_, QJ = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=1, dtype=np.float32, reorth=False)
QJ = QJ.astype(np.float64)
print("step1 复刻 vs 本尊(Q): max|d| =", np.abs(Qc.astype(np.float64) - QJ).max())

# 本尊的 W 无法直接取——用 Q 一致性推断。并打印复刻版 W 的对角（应≈特征值部分）
print("  复刻版 W 对角前4:", np.diag(Wc)[:4])

# step2: 复刻 vs preview：各自 1 sweep 后 W / Q 差
QP = rrsim_solve(A, n, max_sweeps=1)
# preview 的 Q 列 = 特征向量（应与复刻版 Qa.T 一致——Qa 行=Q 列）
QP_as_Qa = QP.T  # 转成 Qa 式
dQ = np.abs(Qc.astype(np.float64) - QP_as_Qa).max()
print("step2 复刻(Qa) vs preview(Qa式): max|dQ| =", dQ)
print("      sign 差比例 =", np.mean(np.sign(Qc) != np.sign(QP_as_Qa)))

# step3: 第一轮后对比（单轮）——逐对复刻 1 轮的两版
Wc1, Qc1 = ref_clone(A, n, n_rounds=1, reorth=False)


# preview 单轮版（单轮后状态）：
def preview_one_round(A, n):
    sim = None
    from kernel_sim import KernelSim
    sim = KernelSim(n)
    A = A.copy().astype(F32)
    idx = np.triu_indices(n, k=1)
    A[idx] = A.T[idx]
    Q = np.eye(n, dtype=F32)
    from kernel_rrsim_preview import make_rounds
    rounds = make_rounds(n)
    for pairs in [rounds[0]]:  # 只跑第一轮
        m = len(pairs)
        app = np.empty(m, dtype=F32); aqq = np.empty(m, dtype=F32); apq = np.empty(m, dtype=F32)
        ts = np.empty(m, dtype=F32); cs = np.empty(m, dtype=F32); sss = np.empty(m, dtype=F32)
        for kk, (p, q) in enumerate(pairs):
            apq[kk] = A[p, q]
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
    return A, Q


# ref_clone 单轮（隔离出第一轮）
def ref_clone_r0(A, n):
    Wc_, Qc_ = ref_clone(A, n, n_rounds=1, reorth=False)
    return Wc_, Qc_


Wr, Qr = ref_clone_r0(A, n)
Wp, Qp = preview_one_round(A, n)
print("step3 单轮后: W max|d| =", np.abs(Wr.astype(np.float64) - Wp.astype(np.float64)).max(),
      " Qa max|d| =", np.abs(Qr.astype(np.float64) - Qp.T.astype(np.float64)).max())

# 首个 pair 的参数对比
rounds = _round_robin_rounds(n)
p0, q0 = rounds[0][0][0], rounds[0][1][0]
print("first pair:", p0, q0, "apq=", A[p0, q0])
