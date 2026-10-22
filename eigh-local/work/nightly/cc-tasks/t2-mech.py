#!/usr/bin/env python3
"""诊断：失败是否 = 单列整体反号（正交归一但符号错）而非数值污染。"""
import sys
import numpy as np

for path in sys.argv[1:]:
    lines = open(path).read().split()
    it = iter(lines)
    n, batch, uplo, seed = (int(next(it)) for _ in range(4))
    print(f"===== {path}  n={n} batch={batch} uplo={uplo} seed={seed} =====")
    for b in range(batch):
        A = np.array([float(next(it)) for _ in range(n * n)]).reshape(n, n)
        w = np.array([float(next(it)) for _ in range(n)])
        V = np.array([float(next(it)) for _ in range(n * n)]).reshape(n, n)
        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))

        # 每列：反号一致性
        dots = np.array([float(np.dot(V[:, j], Q[:, j])) for j in range(n)])
        neg = dots < 0
        # 反号列，取绝对值后是否逐元素相等
        Vfix = V.copy()
        Vfix[:, neg] *= -1.0
        mism_raw = ~np.isclose(V, Q, rtol=5e-3, atol=5e-3)
        mism_fix = ~np.isclose(Vfix, Q, rtol=5e-3, atol=5e-3)
        colbad = [j for j in range(n) if mism_raw[:, j].any()]
        print(f"  [b{b}] 反号列={neg.sum()} ({np.where(neg)[0][:12].tolist()})  "
              f"mism_raw={mism_raw.sum()}  mism_after_signfix={mism_fix.sum()}  "
              f"坏列={len(colbad)} {colbad[:12]}")
        # 反号列的每列最大绝对偏差
        for j in np.where(neg)[0][:4]:
            d = np.abs(Vfix[:, j] - Q[:, j]).max()
            print(f"        列{j}: max|Vfix-Q|={d:.3e}  |V|正交? {np.linalg.norm(V[:,j]):.6f}")
        # Q 正交性
        G = V.T @ V
        off = np.abs(G - np.eye(n)).max()
        print(f"        V^T V - I 的 max = {off:.3e};  w vs lam mism={int((~np.isclose(w,lam,rtol=5e-3,atol=5e-3)).sum())}/{n}")
        print()
