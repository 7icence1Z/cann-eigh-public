#!/usr/bin/env python3
"""诊断 uplo=1 的 ~50% 反号性质：是符号约定、列置换、还是布局(转置)错位。"""
import sys
import numpy as np

sys.path.insert(0, "/tmp/vm3-VP-612-sim")
import report as R

path = sys.argv[1]
n, batch, uplo, seed = R.load_head(path)
print(f"n={n} b={batch} uplo={uplo} seed={seed}")
for b, A, w, V in R.load(path):
    A32 = A.astype(np.float32).astype(np.float64)
    lam, Q = np.linalg.eigh(A32, UPLO=("L" if uplo == 0 else "U"))
    Vt = V.T
    orth = np.abs(Vt @ V - np.eye(n)).max()
    # 假设1：纯符号（列共线）
    dots = np.array([np.dot(V[:, j], Q[:, j]) for j in range(n)])
    adot = np.abs(dots)
    # 假设2：列置换（逐列与所有 golden 列的最大相关）
    C = np.abs(Vt @ Q)          # C[j,k] = |<V[:,j], Q[:,k]>|
    best = C.max(axis=0)        # 每个 golden 列找到的最佳匹配
    perm = C.argmax(axis=0)
    # 假设3：V 是 Q 的转置（布局错位）
    dT = np.abs((V - Q.T)).max()
    # V 是否仍对角化 A（即 V 本身是 A 的有效特征基）
    resid = np.abs(V @ np.diag(w) @ V.T - A32).max() / max(np.abs(A32).max(), 1e-300)
    print(f" b{b}: orth_err={orth:.3e}  |dot(Vj,Qj)|min={adot.min():.3f} mean={adot.mean():.3f} "
          f"n(|dot|<0.9)={int((adot<0.9).sum())}")
    print(f"      列置换最佳匹配 |<Vj,Q_k>|: min={best.min():.3f} mean={best.mean():.3f} "
          f"cols_with_best>0.99={int((best>0.99).sum())}/{n}")
    print(f"      max|V-Q.T|={dT:.3e}   resid||V diag(w) Vᵀ - A||/||A||={resid:.3e}")
    # 若 V 是有效特征基，则 per-column 反号只是符号；检查 V[:,j] 与 Q[:,k] 的一一对应
    print(f"      perm unique={len(set(perm.tolist()))}/{n}")
