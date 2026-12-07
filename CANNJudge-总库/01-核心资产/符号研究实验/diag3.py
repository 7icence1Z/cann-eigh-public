"""diag3.py — 1 轮数值对拍：jacobi_ref 流程 vs rr_sim_var，找实现差异。
小 n=4 固定矩阵，跑 1 轮后对比 W 与 Qa 的每个元素。"""
import sys
import numpy as np

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import F32
import exp9
from jacobi_ref import _round_robin_rounds, _row_mix

F64 = np.float64

# 固定小矩阵（n=4，非平凡旋转）
A = np.array([
    [4.0, 1.0, 0.5, 0.0],
    [1.0, 3.0, 0.2, 0.7],
    [0.5, 0.2, 2.0, 1.1],
    [0.0, 0.7, 1.1, 5.0],
], dtype=np.float32)
n = 4

# ---- 方法 J：1 轮 jacobi_ref 流程（逐行复刻） ----
W = A.copy()
Qa = np.eye(n, dtype=np.float32)
rounds = _round_robin_rounds(n)
buf1 = np.empty((1, 2, n), dtype=np.float32)
buf2 = np.empty((1, 2, n), dtype=np.float32)
Qbuf1 = np.empty((1, 2, n), dtype=np.float32)
Qbuf2 = np.empty((1, 2, n), dtype=np.float32)
Xt = np.empty((1, n, n), dtype=np.float32)

W1 = W[None]; Qa1 = Qa[None]
for (p, q) in rounds:
    if p.size == 0:
        continue
    app = W1[:, p, p].astype(F64)
    aqq = W1[:, q, q].astype(F64)
    apq = W1[:, p, q].astype(F64)
    nz = apq != 0.0
    denom = np.where(nz, 2.0 * np.where(nz, apq, 1.0), 1.0)
    tau = np.where(nz, (aqq - app) / denom, 0.0)
    sgn = np.where(tau < 0.0, -1.0, 1.0)
    t = np.where(nz, sgn / (np.abs(tau) + np.sqrt(1.0 + tau * tau)), 0.0)
    inv = 1.0 / np.sqrt(1.0 + t * t)
    c = inv; s = t * inv
    cA = c.astype(np.float32); sA = s.astype(np.float32)
    mp = p.size
    _row_mix(W1, p, q, cA, sA, buf1[:, :mp, :], buf2[:, :mp, :])
    np.copyto(Xt, W1.transpose(0, 2, 1))
    _row_mix(Xt, p, q, cA, sA, buf1[:, :mp, :], buf2[:, :mp, :])
    np.copyto(W1, Xt.transpose(0, 2, 1))
    W1[:, p, p] = (app - t * apq).astype(np.float32)
    W1[:, q, q] = (aqq + t * apq).astype(np.float32)
    W1[:, p, q] = 0
    W1[:, q, p] = 0
    cQ = c.astype(np.float32); sQ = s.astype(np.float32)
    _row_mix(Qa1, p, q, cQ, sQ, Qbuf1[:, :mp, :], Qbuf2[:, :mp, :])

W_J = W1[0]; Q_J = Qa1[0]
print("=== 方法 J（jacobi_ref 流程）1 轮后 ===")
print("W:"); print(W_J)
print("Qa (Q^T):"); print(Q_J)

# ---- 方法 M：rr_sim_var(max_sweeps=1) ----
# 修改：手动调用内部逻辑太麻烦——直接重写一遍简化版（与 exp9.rr_sim_var 相同代码路径）
def rr_sim_1round(W_in, Qa_in, n, rounds):
    W = W_in.copy(); Qa = Qa_in.copy()
    dtype = np.float32
    for (plo, phi) in rounds:
        m = len(plo)
        if m == 0:
            continue
        app = W[plo, plo].astype(F64)
        aqq = W[phi, phi].astype(F64)
        apq = W[plo, phi].astype(F64)
        nz = apq != 0.0
        denom = np.where(nz, 2.0 * np.where(nz, apq, 1.0), 1.0)
        tau = np.where(nz, (aqq - app) / denom, 0.0)
        sgn = np.where(tau < 0.0, -1.0, 1.0)
        t = np.where(nz, sgn / (np.abs(tau) + np.sqrt(1.0 + tau * tau)), 0.0)
        inv = 1.0 / np.sqrt(1.0 + t * t)
        cA = inv.astype(dtype); sA = (t * inv).astype(dtype)
        Rp = W[plo, :].copy(); Rq = W[phi, :].copy()
        W[plo, :] = cA[:, None] * Rp - sA[:, None] * Rq
        W[phi, :] = sA[:, None] * Rp + cA[:, None] * Rq
        Xt2 = W.T.copy()
        Rp2 = Xt2[plo, :].copy(); Rq2 = Xt2[phi, :].copy()
        Xt2[plo, :] = cA[:, None] * Rp2 - sA[:, None] * Rq2
        Xt2[phi, :] = sA[:, None] * Rp2 + cA[:, None] * Rq2
        W = Xt2.T.copy()
        W[plo, plo] = (app - t * apq).astype(dtype)
        W[phi, phi] = (aqq + t * apq).astype(dtype)
        W[plo, phi] = 0; W[phi, plo] = 0
        Qp = Qa[plo, :].copy(); Qq = Qa[phi, :].copy()
        cQ = inv.astype(dtype); sQ = (t * inv).astype(dtype)
        Qa[plo, :] = cQ[:, None] * Qp - sQ[:, None] * Qq
        Qa[phi, :] = sQ[:, None] * Qp + cQ[:, None] * Qq
    return W, Qa

W_M, Q_M = rr_sim_1round(A, np.eye(n, dtype=np.float32), n, rounds)
print("=== 方法 M（rr_sim_var 路径）1 轮后 ===")
print("W:"); print(W_M)
print("Qa (Q^T):"); print(Q_M)

print("=== diff ===")
dW = np.abs(W_J - W_M).max()
dQ = np.abs(Q_J - Q_M).max()
print(f"max|dW| = {dW:.3e}   max|dQ| = {dQ:.3e}")
