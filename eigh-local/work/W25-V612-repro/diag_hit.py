#!/usr/bin/env python3
"""诊断命中配置：NaN 分布、反号列是否真为整列符号翻转（|dot|≈1 & dot<0）、失配构成。"""
import sys
import numpy as np

sys.path.insert(0, "/tmp/vm3-VP-612-sim")
import report as R

path = sys.argv[1]
n, batch, uplo, seed = R.load_head(path)
print(f"n={n} b={batch} uplo={uplo} seed={seed}  ({path})")
for b, A, w, V in R.load(path):
    A32 = A.astype(np.float32).astype(np.float64)
    lam, Q = np.linalg.eigh(A32, UPLO=("L" if uplo == 0 else "U"))
    fin_w = np.isfinite(w); fin_V = np.isfinite(V)
    mism = ~np.isclose(V, Q, rtol=5e-3, atol=5e-3)
    per_col = mism.sum(axis=0)
    dots = np.array([float(np.dot(np.nan_to_num(V[:, j]), Q[:, j])) for j in range(n)])
    nan_cols = [j for j in range(n) if not fin_V[:, j].all()]
    nan_rows = [i for i in range(n) if not fin_V[i, :].all()]
    print(f" b{b}: nan_w={int((~fin_w).sum())} nan_V={int((~fin_V).sum())} nan_cols={nan_cols[:10]} nan_rows={nan_rows[:10]}")
    print(f"      λ 排序一致={bool(np.all(np.diff(w) >= -1e-9))} λmin={lam.min():.3e} λmax={lam.max():.3e} "
          f"mingap/topo={np.min(np.abs(np.diff(lam)))/lam.max():.2e}")
    # 只看有限列
    for j in range(n):
        if per_col[j] == 0: continue
        d = dots[j]
        if abs(d) > 0.99:
            kind = "整列符号翻转(|dot|≈1,d<0)" if d < 0 else "同向但失配"
        elif abs(d) < 0.9:
            kind = "簇内基混合"
        else:
            kind = "部分反号"
        print(f"      col{j:2d}: dot={d:+.6f} |dot|={abs(d):.4f} n_mism={int(per_col[j])}/{n} "
              f"nan={not fin_V[:, j].all()} -> {kind}  λ[{j}]={lam[j]:.6e} 周围gap={np.min(np.abs(np.diff(lam))):.2e}")
