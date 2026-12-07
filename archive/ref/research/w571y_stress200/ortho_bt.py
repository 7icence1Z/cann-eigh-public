#!/usr/bin/env python3
"""W571y_N2UB_CLUSTER_ORTHO 用：**误差到底来自 QL 还是回代**。

做法：把同一个 bal 双簇谱 A 先在 float64 里做成**三对角** T = H A Hᵀ（Householder），
再喂给 kernel。T 的三对角已经就位 ⇒ kernel 段 1 的反射镜恒为恒等（tau = 0）⇒
段 6「回代」变成逐位恒等 ⇒ 剩下唯一的误差来源就是段 3 的隐式 QL 追赶。

若 occ②(T) ≈ occ②(A) ⇒ 误差几乎全在 QL ⇒ 去相关可以放在**转置之前**（段 4 之后、段 5 之前，
行 = 特征向量、连续访存、零额外转置）。
若 occ②(T) ≪ occ②(A) ⇒ 回代是主要误差源 ⇒ 只能放到段 6 之后（要两次转置）。
"""
import json
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402


def to_tridiag(A):
    """对称阵 -> 对称三对角（同谱）。scipy hessenberg 之后强制对称化。"""
    Ae = np.asarray(A, np.float64)
    T, Q = sla.hessenberg(Ae, calc_q=True)
    T = (T + T.T) * 0.5
    # 只保留三对角（把残渣清零）
    n = T.shape[0]
    T = np.triu(np.tril(T, 1), -1)
    T = (T + T.T) - np.diag(np.diag(T))
    return T


def intra_fro(V, n, kmax=2):
    V = np.asarray(V, np.float64)
    if V.ndim == 3:
        V = V[0]
    G = V.T @ V - np.eye(n)
    iu = np.triu_indices(n, 1)
    A = np.abs(G[iu])
    k = np.zeros(n, np.int64)
    b = n // kmax
    for c in range(kmax):
        k[b * c:min(b * (c + 1), n)] = c
    k[b * (kmax - 1):] = kmax - 1
    intra = (k[iu[0]] == k[iu[1]])
    return float(np.sqrt(2.0 * (A[intra] ** 2).sum())), float(np.sqrt(2.0 * (A[~intra] ** 2).sum()))


def main():
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), flush=True)
    rows = []
    for n in (128, 200):
        for s in range(3):
            A = S.fam_clusters(n, s * 7 + 910000, kmax=2, gap=1e-4, shape="bal")
            T = to_tridiag(A)
            for tag, M in (("denseA", A), ("tridiagT", T.astype(np.float32))):
                r = S.measure(exe, M, 0)
                fi, fx = intra_fro(r["V"], n)
                rec = dict(n=n, s=s, tag=tag, occ2=r["oc"]["orth"],
                           occ_lam=r["oc"]["lam"], fro_intra=fi, fro_inter=fx)
                rows.append(rec)
                print("n=%3d s=%d %-9s occ2=%6.3f intra=%9.3e inter=%9.3e"
                      % (n, s, tag, rec["occ2"], fi, fx), flush=True)
    (S.LOG / "ortho_bt.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
