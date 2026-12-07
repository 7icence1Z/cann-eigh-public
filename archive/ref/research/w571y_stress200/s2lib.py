#!/usr/bin/env python3
"""W571y STRESS n>=65 —— 矩阵族 + 判据封装。

复用 D:\\cann2026\\ref\\research\\w571y_hostsim\\hs571y.py（四道锁原样不改），
只补上 n>64 需要的**多簇可控谱**矩阵族。

谱构造（与 W571y_OPTION_B_VERIFY.md 的 clu2 同族，推广到 kmax 个簇）：
    d = 各簇中心 + 簇内偏移
    簇中心 c_j 均布于 [-1, 1]（kmax=2 -> {-1, +1}；kmax=3 -> {-1, 0, +1}）
    簇内偏移 = gap * arange(s_j)
    A = Q diag(d) Q^T, Q 随机正交（QR of randn）
    => ‖A‖₂ = max|d| ≈ 1，所以「gap 相对 ‖A‖₂」=== 绝对 gap
"""
import sys
from pathlib import Path

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
import numpy as np

import hs571y as H   # noqa: E402

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs"
LOG.mkdir(parents=True, exist_ok=True)
TOL = 1e-4


# ------------------------------------------------------------------ 矩阵族
def sizes_for(n, kmax, shape="bal"):
    """簇大小。bal=均分；last1/last = 一簇只有一个元素（两种摆法）。"""
    if kmax == 1:
        return [n]
    if shape == "bal":
        b = n // kmax
        s = [b] * (kmax - 1)
        s.append(n - b * (kmax - 1))
        return s
    if shape == "one_last":       # [n-1, 1] (kmax=2) / [n-2, 1, 1] (kmax=3)
        return [n - (kmax - 1)] + [1] * (kmax - 1)
    if shape == "one_first":
        return [1] * (kmax - 1) + [n - (kmax - 1)]
    if shape == "half_half" and kmax == 2:
        return [n // 2, n - n // 2]
    if shape == "big_small":      # [n*3/4, n/4]
        a = (3 * n) // 4
        return [a] + [((n - a) // (kmax - 1))] * (kmax - 2) + [n - a - ((n - a) // (kmax - 1)) * (kmax - 2)] if kmax > 2 else [a, n - a]
    raise SystemExit("bad shape " + shape)


def fam_clusters(n, seed, kmax=2, gap=1e-4, shape="bal", scale=1.0):
    """返回 float32 对称阵 A，kmax 个簇、簇内相邻间距 = gap*scale（相对 ‖A‖₂）。"""
    rng = np.random.default_rng(seed)
    ss = sizes_for(n, kmax, shape)
    assert sum(ss) == n, (ss, n)
    if kmax == 1:
        centers = [0.0]
    else:
        centers = list(np.linspace(-1.0, 1.0, kmax))
    d = np.empty(n)
    p = 0
    for c, s in zip(centers, ss):
        d[p:p + s] = c + gap * np.arange(s)
        p += s
    Q = H.rand_orth(n, rng)
    A = (Q @ np.diag(d) @ Q.T)
    A = ((A + A.T) * 0.5) * scale
    return A.astype(np.float32)


# ------------------------------------------------------------------ 判据
def measure(exe, A, uplo, stats=False, blocks=1):
    Ao, W, V, err = H.run(exe, A, uplo=uplo, stats=stats, blocks=blocks)
    j = H.judge(A, uplo, W, V)
    oc = H.occ(j)
    return dict(j=j, oc=oc, W=W, V=V, err=err,
                kmax_out=H.kmax_of(W)[0],
                runs_out=H.kmax_of(W)[1])


def colnorms(V):
    V = np.asarray(V, np.float64)
    if V.ndim == 3:
        V = V[0]
    return np.sqrt((V * V).sum(axis=0))


def realgap(A, uplo):
    Ae = H.a_eff(A, uplo)
    d = np.linalg.eigvalsh(Ae)
    return float(np.min(np.diff(d))) if d.size > 1 else float("inf"), d
