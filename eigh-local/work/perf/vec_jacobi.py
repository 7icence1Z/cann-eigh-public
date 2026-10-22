#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""vec_jacobi.py —— `ref/jacobi_ref.py` 的 **numpy 向量化等价实现**（W5 自带）。

为什么需要它
------------
任务书允许："n=512 的 Python 参考实现可能很慢（纯 Python 循环）。若超时，
**允许**用 numpy 向量化的等价实现替换（但必须与 `ref/jacobi_ref.py` 在 n=64 上
对拍一致后才可用）"。

实际情况触发了该条款：
  1. `ref/jacobi_ref.py` 在 W5 执行期间被其他执行体改了 3 版
     （sha256 15aefff2… → 94987426… → 68b2cc6f…），
  2. 且本机被并行执行体压到 **load average 27.5 / 24 核**，ref 在 n=100 的
     墙钟从 0.06 s 涨到 4.8 s（×80），n=512 已不可接受。
  3. 新版 ref 的 `reorth` 默认 **True**（每 sweep 末 Newton-Schulz 重正交），
     若照默认调用，"不做重正交"对照组的基线会被引擎悄悄污染 → 必须显式关掉。

本模块与 ref 的**算法与数值路径逐行等价**（同样的 round-robin 配对表、
同样的旋转参数公式、同样的 f32 A 路径/f64 参数、同样的收敛判据、
同样的升序排序与 fp32 输出），只是把逐对循环换成"整轮按对向量化"。
它 **复用 ref 的 `complete_symmetric` 与 `_round_robin_rounds`**（契约 §5.3 要求
配对表逐对同序），因此不存在"另写一套算法"的问题。

等价性由 `bench.py::verify_engine_against_ref()` 在 n∈{8,16,32,64}、
(q_dtype, reorth) ∈ {(fp32,False),(fp64,False),(fp32,True)} 上逐配置对拍，
未通过对拍即拒绝使用（bench 会直接报错退出）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REF_DIR = Path(__file__).resolve().parent.parent.parent / "ref"
if str(_REF_DIR) not in sys.path:
    sys.path.insert(0, str(_REF_DIR))

import jacobi_ref as jr                       # noqa: E402  复用补全/配对表

F32 = np.float32
F64 = np.float64

__all__ = ["jacobi_eigh_vec", "ns_reorth", "ENGINE_DESC"]

ENGINE_DESC = ("work/perf/vec_jacobi.py —— ref/jacobi_ref.py 的向量化等价实现"
               "（同一算法/同一数值路径；复用 ref 的 complete_symmetric 与 "
               "_round_robin_rounds）")


def ns_reorth(Qa, passes=1):
    """一步 Newton-Schulz 重正交（与 ref::_ns_reorth_ 同式，供对拍）。

    Qa 存 Q^T（行 = Q 的列）：G = Qa Qaᵀ = I + E；Qa ← Qa − ½·(E Qa)。
    在 fp64 内算，结果 cast 回 Qa.dtype。
    """
    Qb = Qa.astype(F64)
    N = Qa.shape[-1]
    eye = np.eye(N)
    for _ in range(passes):
        G = Qb @ Qb.swapaxes(-1, -2)
        E = G - eye
        Qb = Qb - 0.5 * (E @ Qb)
    Qa[:] = Qb.astype(Qa.dtype)


def jacobi_eigh_vec(A, uplo="L", tol=1e-6, max_sweeps=100, dtype=F32,
                    q_dtype=F32, reorth=False, return_info=False):
    """与 ref::jacobi_eigh(**同签名同语义**) 的向量化等价实现。

    q_dtype : Q 累积精度（fp32 = 真机诚实的严格 f32；fp64 = 高精度路线）
    reorth  : True → 每 sweep 末做一步 fp64 Newton-Schulz 重正交（对齐 ref 现默认）
    """
    A = np.asarray(A)
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"A 形状必须是 [..., n, n]，收到 {A.shape}")
    n = A.shape[-1]
    if n == 0:
        raise ValueError("n 必须 >= 1")
    uplo = str(uplo).upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"UPLO 必须是 'L' 或 'U'，收到 {uplo!r}")

    # --- 单三角补全：直接复用 ref（未选中三角的垃圾值绝不被读）---
    A_eff = jr.complete_symmetric(A, uplo)
    W = A_eff.astype(dtype, copy=True)
    lead_shape = W.shape[:-2]
    B = int(np.prod(lead_shape)) if lead_shape else 1
    W = W.reshape(B, n, n)

    # 奇数 n：嵌入 (n+1) 维，虚拟行列恒 0，含虚拟索引的对被丢弃
    m2 = n if n % 2 == 0 else n + 1
    if m2 != n:
        Wbig = np.zeros((B, m2, m2), dtype=dtype)
        Wbig[:, :n, :n] = W
        W = Wbig

    # Q 按列存（[B, m2, m2]，第 i 列 = 第 i 个特征向量）
    Q = np.broadcast_to(np.eye(m2, dtype=q_dtype), (B, m2, m2)).copy()
    # 配对表：复用 ref（契约 §5.3 要求逐对同序）
    rounds = jr._round_robin_rounds(n)

    anorm = np.sqrt((W.astype(F64) ** 2).sum(axis=(-1, -2)))
    anorm_safe = np.maximum(anorm, 1e-300)

    def off_ratio():
        w64 = W.astype(F64)
        total = (w64 * w64).sum(axis=(-1, -2))
        diag = np.diagonal(w64, axis1=-2, axis2=-1)
        off2 = np.maximum(total - (diag * diag).sum(axis=-1), 0.0)
        return np.sqrt(off2) / anorm_safe

    converged = False
    sweeps_used = 0
    for _ in range(max_sweeps):
        if off_ratio().max() <= tol:
            converged = True
            break
        for (p, q) in rounds:
            if p.size == 0:
                continue
            # 旋转前值（f64 内算参数，防 tau 上溢/下溢）——逐式与 ref 相同
            app = W[:, p, p].astype(F64)
            aqq = W[:, q, q].astype(F64)
            apq = W[:, p, q].astype(F64)

            nz = apq != 0.0
            denom = np.where(nz, 2.0 * np.where(nz, apq, 1.0), 1.0)
            tau = np.where(nz, (aqq - app) / denom, 0.0)
            tau = np.nan_to_num(tau, nan=0.0, posinf=np.finfo(F64).max,
                                neginf=-np.finfo(F64).max)
            sgn = np.where(tau < 0.0, -1.0, 1.0)          # 约定 sign(0)=+1
            t = np.where(nz, sgn / (np.abs(tau) + np.sqrt(1.0 + tau * tau)), 0.0)
            inv = 1.0 / np.sqrt(1.0 + t * t)
            c, s = inv, t * inv

            cA, sA = c.astype(dtype), s.astype(dtype)

            # --- A ← A J（列相位，先取两列快照；契约 §5.4）---
            Cp = W[:, :, p]
            Cq = W[:, :, q]
            W[:, :, p] = cA[:, None, :] * Cp - sA[:, None, :] * Cq
            W[:, :, q] = sA[:, None, :] * Cp + cA[:, None, :] * Cq

            # --- A ← Jᵀ A（行相位）---
            Rp = W[:, p, :]
            Rq = W[:, q, :]
            W[:, p, :] = cA[:, :, None] * Rp - sA[:, :, None] * Rq
            W[:, q, :] = sA[:, :, None] * Rp + cA[:, :, None] * Rq

            # --- 对角精确更新 + 消去元置 0（用旋转前值）---
            W[:, p, p] = (app - t * apq).astype(dtype)
            W[:, q, q] = (aqq + t * apq).astype(dtype)
            W[:, p, q] = 0
            W[:, q, p] = 0

            # --- Q ← Q G（特征向量按列累积，精度 = q_dtype）---
            cQ, sQ = c.astype(q_dtype), s.astype(q_dtype)
            Qp = Q[:, :, p]
            Qq = Q[:, :, q]
            Q[:, :, p] = cQ[:, None, :] * Qp - sQ[:, None, :] * Qq
            Q[:, :, q] = sQ[:, None, :] * Qp + cQ[:, None, :] * Qq
        sweeps_used += 1
        if reorth:
            ns_reorth(Q, passes=1)

    final_ratio = float(off_ratio().max())

    w = np.diagonal(W, axis1=-2, axis2=-1)[:, :n].astype(dtype)
    order = np.argsort(w, axis=1, kind="stable")
    w_sorted = np.take_along_axis(w, order, axis=1)
    Q_out_full = Q[:, :n, :].astype(F32)
    Q_sorted = np.take_along_axis(Q_out_full, order[:, None, :], axis=2)
    w_out = w_sorted.reshape(lead_shape + (n,))
    Q_out = Q_sorted.reshape(lead_shape + (n, n))

    if return_info:
        info = {"sweeps": sweeps_used, "converged": converged,
                "final_off_ratio_max": final_ratio, "tol": tol,
                "dtype": str(np.dtype(dtype)), "q_dtype": str(np.dtype(q_dtype)),
                "reorth": bool(reorth), "engine": "vec"}
        return w_out, Q_out, info
    return w_out, Q_out


if __name__ == "__main__":       # 冒烟
    rng = np.random.default_rng(0)
    for nn in (1, 2, 5, 8, 33):
        Aa = rng.standard_normal((1, nn, nn)).astype(F32)
        Aa = ((Aa + Aa.swapaxes(-1, -2)) / 2).astype(F32)
        w, Q, info = jacobi_eigh_vec(Aa, return_info=True)
        print(f"n={nn:>3} sweeps={info['sweeps']} "
              f"orth={float(np.max(jr.orthogonality_error(Q))):.2e}")
