# -*- coding: utf-8 -*-
"""wy_ref.py —— fp64 参考实现：对称三对角化（unblocked + blocked WY）与全谱驱动。

**数学来源：`D:\\cann2026\\ref\\research\\W571x_WY_FORMULA.md` §3（行 480-620）**。
本文件逐函数照抄该文档里「已验证可运行」的 numpy 实现，**不重新推导任何公式**。
照抄时只加了三类东西（都在本文件的注释里标了 `[ORACLE+]`）：

  1. `variant` 开关：故意做错的公式（缺 C 项 / 缺 T / tau:=1），用来生成
     `selftest.py` 需要的「错误签名」，证明 checker 抓得住结构性错误。
  2. `eigh_via_wy()`：把「前端（三对角化）」接上「后端（三对角特征分解）」，
     输出全谱 (lambda, V) —— 这才是可以和 kernel 输出对拍的 golden。
  3. `diag_*`：统一的诊断量出口（‖T−QᵀAQ‖/‖A‖、‖QᵀQ−I‖、max|Δd|、max|Δe|）。

照抄对照表（文档行号 → 本文件符号）：
    W571x_WY_FORMULA.md:488-499  larfg            → larfg
    W571x_WY_FORMULA.md:502-505  dense_sym        → dense_sym
    W571x_WY_FORMULA.md:508-509  tridiag_matrix   → tridiag_matrix
    W571x_WY_FORMULA.md:513-522  dlarft           → dlarft
    W571x_WY_FORMULA.md:526-555  dlatrd_panel     → dlatrd_panel
    W571x_WY_FORMULA.md:559-586  sym_tridiag_blocked → sym_tridiag_blocked

⚠️ 文档 §3 末尾（行 644）那条警告必须保留：
   `d[n-1] = A[n-1,n-1]` 必须在循环**之后**单独取，最后一块的对角元没有反射子。
   漏掉它 max|Δd| = 0.468，而所有「块内自洽」检查仍是 1e-16 —— **自洽检查抓不到**。
"""
from __future__ import annotations

import numpy as np

ORACLE_VERSION = "oracle-1.0"

# 与 judge.py:29 完全一致的三项判据常数（题面原文口径）
ATOL = 1e-4
RTOL = 1e-4

# 错误变体名（只给 selftest / 文档用；默认 'correct'）
VARIANTS = ("correct", "no_C", "no_T", "tau1")


# ---------------------------------------------------------------- 1. reflector
def larfg(alpha, x):
    """H = I - tau*[1;v][1;v]^T with H*[alpha;x] = [beta;0].
    Returns (beta, v_full, tau); v_full[0] = 1 always; tau == 0 => no reflector."""
    xnorm = float(np.linalg.norm(x))
    if xnorm == 0.0:
        return alpha, np.zeros(1 + x.size), 0.0
    beta = -np.copysign(np.hypot(alpha, xnorm), alpha)     # -SIGN(DLAPY2,alpha)
    v = np.empty(1 + x.size)
    v[0] = 1.0
    v[1:] = x / (alpha - beta)                             # DSCAL(1/(alpha-beta))
    tau = (beta - alpha) / beta
    return beta, v, tau


def dense_sym(n, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    return (M + M.T) / 2


def tridiag_matrix(d, e):
    return np.diag(d) + np.diag(e, 1) + np.diag(e, -1)


# ------------------------------------------------- 2. T from DLARFT (forward)
def dlarft(V, tau):
    """T for  Q = H_0 H_1 ... H_{b-1} = I - V T V^T.  Structure agnostic."""
    b = len(tau)
    T = np.zeros((b, b))
    for i in range(b):
        T[i, i] = tau[i]
        if i:
            z = -(tau[i]) * (V[:, :i].T @ V[:, i])
            T[:i, i] = T[:i, :i] @ z
    return T


# ------------------------------------------------------------ 3. DLATRD panel
def dlatrd_panel(M, nb):
    """V[:,i] = reflector i (V[:i+1,i]=0, V[i+1,i]=1);
    W[:,i] = tau_i*(M^(i)V[:,i] - 0.5*tau_i*(V[:,i]^T M^(i) V[:,i]) V[:,i]),
    M^(i) = M - sum_{k<i}(V[:,k]W[:,k]^T + W[:,k]V[:,k]^T)."""
    M = np.array(M, dtype=float)
    m = M.shape[0]
    nb = int(min(nb, m))
    d, e, tau = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    V = np.zeros((m, nb))
    W = np.zeros((m, nb))
    for i in range(nb):
        if i > 0:                                  # (a) fold the previous steps
            M[i:, i] -= M[i:, :i] @ W[i, :i]
            M[i:, i] -= W[i:, :i] @ M[i, :i]
        beta, v, ti = larfg(M[i + 1, i], M[i + 2:, i].copy())
        d[i], e[i], tau[i] = M[i, i], beta, ti
        if ti == 0.0:
            continue
        M[i + 1:, i] = v                           # A(I+1,I) = ONE
        V[i + 1:, i] = v
        col = M[i + 1:, i + 1:] @ v                # (b) DSYMV, block-start tail
        if i > 0:
            a1 = W[i + 1:, :i].T @ v               # DGEMV('T')  on W
            a2 = V[i + 1:, :i].T @ v               # DGEMV('T')  on V
            col -= V[i + 1:, :i] @ a1              # DGEMV('N')  V
            col -= W[i + 1:, :i] @ a2              # DGEMV('N')  W
        col *= ti                                  # DSCAL
        col += (-0.5 * ti * float(col @ v)) * v    # ALPHA + DAXPY
        W[i + 1:, i] = col
    return dict(d=d, e=e, V=V, W=W, tau=tau)


# ---------------------------------------------- 4. blocked DSYTRD (the driver)
def sym_tridiag_blocked(A, b=32, variant="correct"):
    """blocked DSYTRD。返回 (d, e, Q)。

    `variant` 是 [ORACLE+] 加的，只影响**块尾秩 2b 更新的 W 公式**，用来复现
    W571x_WY_FORMULA.md §3.3 的错误签名表：
        'correct' —— W = A V T − ½ V C   （唯一正确式，WY-1）
        'no_C'    —— W = A V T           （丢四阶项 ⇒ ‖T−QᵀAQ‖/‖A‖ ≈ 1.272）
        'no_T'    —— W = A V             （丢 T ⇒ ≈ 1.664）
        'tau1'    —— dlarft 里把 tau 当 1（⇒ ‖QᵀQ−I‖ 爆掉）
    数学以文档为准；这四种之外不要自己发明。
    """
    if variant not in VARIANTS:
        raise ValueError("variant 必须是 %r 之一，收到 %r" % (VARIANTS, variant))
    A = np.array(A, dtype=float)
    n = A.shape[0]
    d = np.zeros(n)
    e = np.zeros(max(n - 1, 0))
    Q = np.eye(n)
    I = 0
    while I < n - 1:
        nb = int(min(b, n - I - 1))
        m = n - I
        pan = dlatrd_panel(A[I:, I:], nb)
        V, tau = pan["V"], pan["tau"]
        d[I:I + nb] = pan["d"]
        e[I:I + nb] = pan["e"]

        T = dlarft(V, np.ones_like(tau) if variant == "tau1" else tau)   # b x b
        X = A[I:, I:] @ V                        # GEMM   m x b
        S = V.T @ X                              # GEMM   b x b   (V^T A V)
        C = T.T @ S @ T                          # b x b   <-- 4th order term
        if variant == "correct":
            W = X @ T - 0.5 * V @ C              # <-- THE formula
        elif variant == "no_C":
            W = X @ T                            # [ORACLE+] 故意做错
        elif variant == "no_T":
            W = X                                # [ORACLE+] 故意做错
        else:                                    # 'tau1'
            W = X @ T - 0.5 * V @ C
        V2, W2 = V[nb:, :], W[nb:, :]
        A[I + nb:, I + nb:] -= V2 @ W2.T + W2 @ V2.T     # DSYR2K rank 2*nb

        Qblk = np.eye(m) - V @ T @ V.T            # == H_0 H_1 ... H_{nb-1}
        Q[:, I:] = Q[:, I:] @ Qblk               # block back-transform
        I += nb
    d[n - 1] = A[n - 1, n - 1]      # ★ 必须在循环后单独取（见文件头警告）
    return d, e, Q


# ------------------------------------------------------- [ORACLE+] 全谱驱动
def eigh_via_wy(A, b=32, variant="correct"):
    """前端（WY 三对角化）+ 后端（稠密三对角特征分解）→ 全谱 (lambda, V)。

    返回 dict：
        lam   (n,)   升序特征值        —— golden 的特征值基准
        V     (n,n)  V[:,j] = 第 j 个特征向量（升序）  —— golden 的特征向量基准
        d,e   (n,)/(n-1,)  三对角对角/次对角（无规范自由度，可直接对拍）
        Q     (n,n)  累积的正交因子（T = Qᵀ A Q）
        T     (n,n)  tridiag(d,e)
        diag  dict   前端诊断量
    """
    A = np.ascontiguousarray(A, dtype=float)
    n = A.shape[0]
    d, e, Q = sym_tridiag_blocked(A, b=b, variant=variant)
    T = tridiag_matrix(d, e)
    with np.errstate(all="ignore"):
        w, S = np.linalg.eigh(T)          # S 的列 = T 的特征向量（升序）
    V = Q @ S
    return dict(lam=w, V=V, d=d, e=e, Q=Q, T=T,
                diag=frontend_diag(A, d, e, Q))


def frontend_diag(A, d, e, Q):
    """前端（三对角化）诊断量。N 归一化一律用 ‖A‖_F（除 orth，它是绝对量）。"""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    na = float(np.linalg.norm(A, "fro"))
    na = na if na > 0 else 1.0
    T = tridiag_matrix(d, e)
    return dict(
        tridiag_res=float(np.linalg.norm(T - Q.T @ A @ Q, "fro") / na),   # ‖T−QᵀAQ‖F/‖A‖F
        orth=float(np.linalg.norm(Q.T @ Q - np.eye(n), "fro")),           # ‖QᵀQ−I‖F
        offdiag=float(np.linalg.norm(Q.T @ A @ Q - T, "fro") / na),
    )


def resid(A, lam, V):
    """后端诊断：三项判据里的正交性与重构（与 judge.evaluate 同式，行 81-82）。"""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    lam = np.asarray(lam, dtype=float)
    V = np.asarray(V, dtype=float)
    na = float(np.linalg.norm(A, "fro"))
    na = na if na > 0 else 1e-30
    return dict(
        orth=float(np.linalg.norm(V.T @ V - np.eye(n), "fro")),
        rec=float(np.linalg.norm(A - (V * lam) @ V.T, "fro") / na),
        max_dlam=float(np.max(np.abs(np.linalg.eigvalsh(A) - lam), initial=0.0)),
    )


# ------------------------------------------------- [ORACLE+] 文档数值复现
DOC_REPRO_N256 = dict(max_dlam=1.634e-13, orth=3.502e-14, rec=2.490e-15)


def doc_repro(verbose=True):
    """复现 W571x_WY_FORMULA.md §3 的真实输出（行 625-642），用来证明本文件与文档同源。

    文档用的数据是 `dense_sym(n, seed=n)`（**不是** judge 的数据族），所以这里必须
    用同一个生成器，否则数字对不上不构成反证。
    """
    rows = []
    for n in (15, 16, 50, 64, 200, 256):
        A = dense_sym(n, seed=n)
        naf = np.linalg.norm(A, "fro")
        d, e, Q = sym_tridiag_blocked(A, 32)
        w, S = np.linalg.eigh(tridiag_matrix(d, e))
        V = Q @ S
        w_ref = np.linalg.eigvalsh(A)
        r = dict(n=n,
                 max_dlam=float(np.max(np.abs(w - w_ref))),
                 orth=float(np.linalg.norm(V.T @ V - np.eye(n), "fro")),
                 rec=float(np.linalg.norm(A - (V * w) @ V.T, "fro") / naf))
        rows.append(r)
        if verbose:
            print("n=%3d  max|dl|=%.3e  ||V^TV-I||_F=%.3e  ||A-VLV^T||_F/||A||_F=%.3e"
                  % (n, r["max_dlam"], r["orth"], r["rec"]))
    return rows


if __name__ == "__main__":
    print("=== 复现 W571x_WY_FORMULA.md §3 行 635-642（dense_sym, b=32）===")
    rows = doc_repro()
    r = [x for x in rows if x["n"] == 256][0]
    print("\n文档 n=256 参考值: max|dl|=1.634e-13  orth=3.502e-14  rec=2.490e-15")
    ok = all(abs(r[k] / DOC_REPRO_N256[k] - 1.0) <= 0.5 for k in
             ("max_dlam", "orth", "rec"))
    print("本机 n=256 相对文档偏差 <50%%: %s" % ("是" if ok else "否"))
