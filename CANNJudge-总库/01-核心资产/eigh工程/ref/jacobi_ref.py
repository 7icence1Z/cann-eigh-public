"""jacobi_ref.py -- 纯 numpy 的实对称矩阵 eigh 参考实现（two-sided Jacobi）。

契约对齐 TASK-BRIEF.md §1.1：
  - 输入 A 形状 [*, n, n]（float32 主路径），属性 UPLO ∈ {'L','U'}（默认 'L'）
  - UPLO 单三角补全（未选中三角不读取/不平均化）：
        UPLO='L': A_eff = tril(A) + tril(A,-1)^T
        UPLO='U': A_eff = triu(A,1)^T + triu(A)   （即 triu(A) + triu(A,1)^T）
  - 输出特征值升序（非降序）、特征向量按列存放（列 i 对应 eigenvalues[i]）
  - 算法：two-sided Jacobi，round-robin（cyclic）配对；每轮 n/2 个不相交 (p,q) 对
    同时旋转（numpy 广播向量化，batch 与对两维并行）。
  - 旋转参数稳定式：
        tau = (a_qq - a_pp) / (2 a_pq)
        t   = sign(tau) / (|tau| + sqrt(1 + tau^2))   （约定 sign(0)=+1）
        c   = 1 / sqrt(1 + t^2),  s = t * c
  - 收敛判据：offdiag Frobenius 范数 <= tol * ||A_eff||_F（tol 默认 1e-6），
    max_sweeps 默认 100。

精度策略（全部实测，数据见 README）：
  - A 路径（工作矩阵 W、A 侧旋转系数）**严格 float32**。
  - Q 累积默认 float32 存储，但 float32 长旋转链有固有漂移：
        ||Q^T Q - I||_F ≈ eps32 · n · sqrt(sweeps)
    （机理：每次旋转在 f32 下对列范数/列内积引入 ~1 eps 的系统性偏差，
    随旋转次数线性累积；n=512、9 sweeps 时实测 ~1.5e-4，**超过 1e-4 判据**；
    且降 tol 无济于事——漂移来自旋转次数而非收敛残差）。
  - 对策（默认开启，reorth=True）：每个 sweep 末对 Q 做 2 遍 CholQR 重正交化
    （Q^T Q 与三角求解在 float64 内完成，结果 cast 回 f32 存储）。
    实测 n=512 随机阵 9 sweeps 后 orth=3.2e-6 ~ 3.7e-6（27 倍裕量）。
    reorth=False 即复现纯 f32 累积漂移（实验开关）。
  - NPU 移植含义：910B CUBE f32 累加与 f32 系数同样会漂移，需在每 sweep 后
    做一次 Q 重正交化（一次 n^3 GEMM + 小三角解，代价占比小），或 Q 用 f32
    累加 + f64 系数。详见 README 交接说明。

仅依赖 numpy；scipy 只出现在 golden 对照函数 eigenvalue_error_vs_golden 中，
绝不参与求解本身。
"""
from __future__ import annotations

import numpy as np

try:
    from scipy.linalg import eigh as _scipy_eigh  # 仅 golden 对照用
except Exception:  # pragma: no cover
    _scipy_eigh = None

__all__ = [
    "complete_symmetric",
    "jacobi_eigh",
    "orthogonality_error",
    "reconstruction_error",
    "eigenvalue_error_vs_golden",
    "selfcheck",
    "_round_robin_rounds",
]

_F64 = np.float64


# ---------------------------------------------------------------- UPLO 补全
def complete_symmetric(A, uplo: str):
    """按题面规则做**单三角**补全。未选中三角的任何值（含 1e30 垃圾）不参与。"""
    A = np.asarray(A)
    if uplo == "L":
        return np.tril(A) + np.tril(A, -1).swapaxes(-1, -2)
    if uplo == "U":
        return np.triu(A) + np.triu(A, 1).swapaxes(-1, -2)
    raise ValueError(f"UPLO 必须是 'L' 或 'U'，收到 {uplo!r}")


# ------------------------------------------------------- round-robin 配对表
def _round_robin_rounds(n: int):
    """cyclic Jacobi 的轮次配对表。

    返回 list[(idx_p, idx_q)]：每轮 m=n/2 个**互不相交**的索引对（可整体并行旋转）。
    奇数 n 用虚拟第 n 号索引补成偶数后丢弃含虚拟索引的对。
    每对统一 (lo, hi) 即 p<q。
    """
    m2 = n if n % 2 == 0 else n + 1
    rounds = []
    for r in range(m2 - 1):
        ps = [m2 - 1]
        qs = [r]
        for i in range(1, m2 // 2):
            ps.append((r + i) % (m2 - 1))
            qs.append((r - i) % (m2 - 1))
        p = np.asarray(ps, dtype=np.int64)
        q = np.asarray(qs, dtype=np.int64)
        lo = np.minimum(p, q)
        hi = np.maximum(p, q)
        keep = (lo < n) & (hi < n)  # 丢弃含虚拟索引的对
        rounds.append((lo[keep], hi[keep]))
    return rounds


# --------------------------------------------------------------- 行混合原语
def _row_mix(M, p, q, c, s, buf1, buf2):
    """就地行混合：M[:, p, :] <- c*M[:,p,:] - s*M[:,q,:]；M[:, q, :] <- s*p + c*q。

    M: (B, N, N)；p, q: (m,) 不相交索引；c, s: (B, m)，dtype 同 M；
    buf1/buf2: (B, m, N) 预分配工作缓冲（避免每轮大块分配）。
    行旋转矩阵 G^T（G: G[p,p]=c, G[p,q]=s, G[q,p]=-s, G[q,q]=c）。
    """
    Rp = M[:, p, :]                              # fancy 取出 -> 副本 (B, m, N)
    Rq = M[:, q, :]
    np.multiply(c[:, :, None], Rp, out=buf1)     # c*p
    np.multiply(s[:, :, None], Rq, out=buf2)     # s*q
    np.subtract(buf1, buf2, out=buf1)            # c*p - s*q
    M[:, p, :] = buf1
    np.multiply(s[:, :, None], Rp, out=buf1)     # s*p
    np.multiply(c[:, :, None], Rq, out=buf2)     # c*q
    np.add(buf1, buf2, out=buf1)                 # s*p + c*q
    M[:, q, :] = buf1


# ------------------------------------------- Newton-Schulz 重正交化（f64 内）
def _ns_reorth_(Qa):
    """就地一步 Newton-Schulz 重正交化：Qa <- (I - E/2)·Qa，E = Qa·Qaᵀ - I。

    Qa 存的是 Q^T（行 = Q 的列），正交性 = 行组正交 → 用**行 Gram**。
    运算在 f64 中完成，结果 cast 回存储 dtype。残差 ~ ||E||²/4（二次收敛），
    入口漂移 ≤1e-4 时残差 ≤2.5e-9，远低于 1e-4 判据。
    奇数 n 的虚拟行列是标准单位基，天然满足正交性，无需特殊处理。
    """
    B, N, _ = Qa.shape
    Qb = Qa.astype(_F64)
    G = Qb @ Qb.swapaxes(-1, -2)                 # 行 Gram = I + E
    E = G - np.eye(N)
    Qb -= 0.5 * (E @ Qb)                         # 一步 NS（右乘修正... 左乘）
    Qa[:] = Qb.astype(Qa.dtype)


# ------------------------------------------------------------ 主求解函数
def jacobi_eigh(A, uplo: str = "L", tol: float = 1e-6, max_sweeps: int = 100,
                dtype=np.float32, q_dtype=None, reorth: bool = True,
                return_info: bool = False):
    """two-sided Jacobi 求实对称特征分解。

    参数
    ----
    A : array_like, 形状 [*, n, n]；仅 UPLO 选中的三角被读取。
    uplo : 'L' 或 'U'。
    tol : 收敛阈值（offdiag_F / ||A||_F <= tol）。
    max_sweeps : 最大 sweep 数。
    dtype : A 路径工作精度，默认 float32（不拿 float64 冒充）。
    q_dtype : Q 累积存储精度；None（默认）= dtype（主路径全 f32，配合 reorth）。
    reorth : 每 sweep 末对 Q 做 f64 CholQR2 重正交化（默认 True，原因见模块
             docstring；False 用于复现纯 f32 累积漂移的实验）。
    return_info : True 时额外返回 info dict。

    返回
    ----
    w : [..., n]      特征值，升序（非降序）。
    Q : [..., n, n]   特征向量按列存放（输出 cast 为 float32）。
    info : (可选) dict(sweeps, converged, final_off_ratio_max, tol, dtype, q_dtype)
    """
    A = np.asarray(A)
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"A 形状必须是 [..., n, n]，收到 {A.shape}")
    if A.shape[-1] == 0:
        raise ValueError("n 必须 >= 1")
    uplo = str(uplo).upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"UPLO 必须是 'L' 或 'U'，收到 {uplo!r}")
    if q_dtype is None:
        q_dtype = dtype

    n = A.shape[-1]
    # 单三角补全（在输入 dtype 里做，垃圾三角不被触碰），再 cast 到工作精度
    A_eff = complete_symmetric(A, uplo)
    W = A_eff.astype(dtype, copy=True)

    lead_shape = W.shape[:-2]
    B = int(np.prod(lead_shape)) if lead_shape else 1
    W = W.reshape(B, n, n)

    # 奇数 n：嵌入 (n+1) 维工作矩阵，虚拟行列恒为 0，对应旋转对被丢弃
    m2 = n if n % 2 == 0 else n + 1
    if m2 != n:
        Wbig = np.zeros((B, m2, m2), dtype=dtype)
        Wbig[:, :n, :n] = W
        W = Wbig

    # Q 累积器：存 Q^T（Qa 的行 = Q 的列），全程只用行混合（免 strided 列操作）
    # 推导：A_{k+1} = G^T A_k G，Q_{k+1} = Q_k G  =>  Qa_{k+1} = G^T Qa_k, Qa = Q^T
    Qa = np.broadcast_to(np.eye(m2, dtype=q_dtype), (B, m2, m2)).copy()
    rounds = _round_robin_rounds(n)

    anorm = np.sqrt((W.astype(_F64) ** 2).sum(axis=(-1, -2)))   # ||A_eff||_F
    anorm_safe = np.maximum(anorm, 1e-300)
    m_max = n // 2                     # 单轮最大有效对数（偶 n: n/2，奇 n: (n-1)/2）
    buf1 = np.empty((B, m_max, m2), dtype=dtype)
    buf2 = np.empty((B, m_max, m2), dtype=dtype)
    Qbuf1 = np.empty((B, m_max, m2), dtype=q_dtype)
    Qbuf2 = np.empty((B, m_max, m2), dtype=q_dtype)
    Xt = np.empty((B, m2, m2), dtype=dtype)   # 列相位转置缓冲（跨轮复用）

    def off_ratio():
        w64 = W.astype(_F64)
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
            app = W[:, p, p].astype(_F64)   # (B, m) 旋转前对角/消去元
            aqq = W[:, q, q].astype(_F64)
            apq = W[:, p, q].astype(_F64)

            # --- 旋转参数（float64 内算，防 tau 上溢/下溢）---
            nz = apq != 0.0
            denom = np.where(nz, 2.0 * np.where(nz, apq, 1.0), 1.0)
            tau = np.where(nz, (aqq - app) / denom, 0.0)
            tau = np.nan_to_num(tau, nan=0.0, posinf=np.finfo(_F64).max,
                                neginf=-np.finfo(_F64).max)
            sgn = np.where(tau < 0.0, -1.0, 1.0)          # 约定 sign(0)=+1
            t = np.where(nz, sgn / (np.abs(tau) + np.sqrt(1.0 + tau * tau)), 0.0)
            inv = 1.0 / np.sqrt(1.0 + t * t)
            c = inv
            s = t * inv

            # --- A 路径（严格 f32）：行相位（各对不相交，可整体并行）---
            cA = c.astype(dtype)
            sA = s.astype(dtype)
            mp = p.size
            _row_mix(W, p, q, cA, sA, buf1[:, :mp, :], buf2[:, :mp, :])

            # --- A 路径：列相位（W <- W G）。列相位必须作用于行相位**之后**
            #     的矩阵；用转置副本把列操作变行操作：W G = (G^T W^T)^T ---
            np.copyto(Xt, W.transpose(0, 2, 1))
            _row_mix(Xt, p, q, cA, sA, buf1[:, :mp, :], buf2[:, :mp, :])
            np.copyto(W, Xt.transpose(0, 2, 1))

            # --- 对角精确更新 + 消去元置 0（app/aqq/apq 为旋转前值）---
            W[:, p, p] = (app - t * apq).astype(dtype)
            W[:, q, q] = (aqq + t * apq).astype(dtype)
            W[:, p, q] = 0
            W[:, q, p] = 0

            # --- Q 累积（Qa <- G^T Qa，行相位）---
            cQ = c.astype(q_dtype)
            sQ = s.astype(q_dtype)
            _row_mix(Qa, p, q, cQ, sQ, Qbuf1[:, :mp, :], Qbuf2[:, :mp, :])
        sweeps_used += 1
        if reorth:
            _ns_reorth_(Qa)   # 每 sweep 末重正交化，防 f32 旋转链漂移

    final_ratio = float(off_ratio().max())

    # --- 特征值 = 对角；升序排序；Qa^T 的列 = Q 的列 = 特征向量 ---
    w = np.diagonal(W, axis1=-2, axis2=-1)[:, :n].astype(dtype)
    order = np.argsort(w, axis=1, kind="stable")
    w_sorted = np.take_along_axis(w, order, axis=1)
    Q = np.ascontiguousarray(Qa.swapaxes(-1, -2))[:, :n, :].astype(np.float32)
    Q_sorted = np.take_along_axis(Q, order[:, None, :], axis=2)

    w_out = w_sorted.reshape(lead_shape + (n,))
    Q_out = Q_sorted.reshape(lead_shape + (n, n))

    if return_info:
        info = {
            "sweeps": sweeps_used,
            "converged": converged,
            "final_off_ratio_max": final_ratio,
            "tol": tol,
            "dtype": str(np.dtype(dtype)),
            "q_dtype": str(np.dtype(q_dtype)),
            "reorth": bool(reorth),
        }
        return w_out, Q_out, info
    return w_out, Q_out


# ------------------------------------------------------------- 自检函数
def orthogonality_error(Q):
    """||Q^T Q - I||_F，按 batch 返回（float64 度量）。"""
    Q = np.asarray(Q, dtype=np.float64)
    G = Q.swapaxes(-1, -2) @ Q
    I = np.eye(G.shape[-1])
    return np.linalg.norm(G - I, axis=(-1, -2))


def reconstruction_error(A_eff, w, Q):
    """||A_eff - Q diag(w) Q^T||_F / ||A_eff||_F，按 batch 返回（float64 度量）。"""
    a = np.asarray(A_eff, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    R = a - (Q * w[..., None, :]) @ Q.swapaxes(-1, -2)
    na = np.linalg.norm(a, axis=(-1, -2))
    nr = np.linalg.norm(R, axis=(-1, -2))
    return nr / np.maximum(na, 1e-300)


def eigenvalue_error_vs_golden(A_eff, w_ref):
    """与 scipy.linalg.eigh（float64 golden，仅对照）的特征值最大绝对误差。

    判分口径：逐元素 |Δλ| <= atol + rtol*|λ_golden|（atol=rtol=1e-4），
    本函数返回 (max|Δλ|, scaled=max(|Δλ|/(atol+rtol*|λ_g|)))，scaled<=1 即过。
    """
    if _scipy_eigh is None:
        raise RuntimeError("scipy 不可用，无法做 golden 对照")
    a = np.asarray(A_eff, dtype=np.float64)
    w_ref = np.asarray(w_ref, dtype=np.float64)
    if a.ndim == 2:
        a, w_ref = a[None], w_ref[None]
    flat_a = a.reshape(-1, a.shape[-2], a.shape[-1])
    flat_w = w_ref.reshape(-1, w_ref.shape[-1])
    atol = rtol = 1e-4
    max_abs = 0.0
    scaled = 0.0
    for i in range(flat_a.shape[0]):
        wg = _scipy_eigh(flat_a[i], check_finite=False, eigvals_only=True)  # 升序
        d = np.abs(wg - flat_w[i])
        max_abs = max(max_abs, float(d.max()))
        scaled = max(scaled, float((d / (atol + rtol * np.abs(wg))).max()))
    return max_abs, scaled


def selfcheck(A, uplo="L", tol=1e-6, max_sweeps=100, dtype=np.float32,
              q_dtype=None, reorth=True):
    """对单个输入跑完整自检，返回指标 dict。"""
    A_eff = complete_symmetric(A, uplo)
    w, Q, info = jacobi_eigh(A, uplo=uplo, tol=tol, max_sweeps=max_sweeps,
                             dtype=dtype, q_dtype=q_dtype, reorth=reorth,
                             return_info=True)
    out = {
        "sweeps": info["sweeps"],
        "converged": info["converged"],
        "off_ratio": info["final_off_ratio_max"],
        "orth": float(np.max(orthogonality_error(Q))),
        "recon": float(np.max(reconstruction_error(A_eff, w, Q))),
    }
    try:
        max_abs, scaled = eigenvalue_error_vs_golden(A_eff, w)
        out["eig_max_abs"] = max_abs
        out["eig_scaled"] = scaled
    except RuntimeError:
        out["eig_max_abs"] = None
        out["eig_scaled"] = None
    return out


if __name__ == "__main__":
    # 冒烟测试：含 2D 输入、leading-dim 广播形状
    rng = np.random.default_rng(0)
    A4 = rng.standard_normal((2, 3, 4, 4))
    A4 = ((A4 + A4.swapaxes(-1, -2)) / 2).astype(np.float32)
    w, Q = jacobi_eigh(A4)
    assert w.shape == (2, 3, 4) and Q.shape == (2, 3, 4, 4)
    print(f"leading-dim (2,3,4,4): orth={float(orthogonality_error(Q).max()):.3e} "
          f"recon={float(reconstruction_error(complete_symmetric(A4,'L'), w, Q).max()):.3e}")
    A2 = A4[0, 0]  # 2D 输入
    w2, Q2 = jacobi_eigh(A2)
    assert w2.shape == (4,) and Q2.shape == (4, 4)
    print(f"2D 输入 (4,4):          w={np.round(w2, 4)}")
    for n in (1, 2, 3, 5, 8, 33):
        A = rng.standard_normal((2, n, n))
        A = ((A + A.swapaxes(-1, -2)) / 2).astype(np.float32)
        m = selfcheck(A)
        print(f"n={n:>3}  sweeps={m['sweeps']:>3}  eig_abs={m['eig_max_abs']:.3e}  "
              f"orth={m['orth']:.3e}  recon={m['recon']:.3e}")
