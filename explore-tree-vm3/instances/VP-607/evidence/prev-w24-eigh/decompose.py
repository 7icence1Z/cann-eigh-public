#!/usr/bin/env python3
"""J1/J2 定量分解：把 kernel↔golden 的元素失配拆成
   (a) 输入 float32 量化、(b) dsteqr vs dstedc 路径差、(c) kernel 剩余差
并给出近简并簇的子空间主夹角（基不唯一性）。
用法: PYTHONPATH=/home/wzh/go/pylibs python3 decompose.py <dir> <tag>
"""
import glob, json, sys
import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal, lapack

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        head = fh.readline().split()
        n = int(head[0])
        vals = [float(x) for x in fh]
    it = iter(vals)
    A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    w = np.array([next(it) for _ in range(n)])
    V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    return n, A, w, V


def er_flip(X, Y):
    n = Y.shape[0]
    er = float((~np.isclose(X, Y, rtol=RTOL, atol=ATOL)).sum() / Y.size)
    fl = int(sum(1 for j in range(n) if np.dot(X[:, j], Y[:, j]) < 0))
    return er, fl


def clusters_of(lam, gapfac=1e-4):
    thr = gapfac * float(np.abs(lam).max())
    g = np.abs(np.diff(lam)); n = len(lam)
    out, j = [], 0
    while j < n - 1:
        if g[j] < thr:
            k = j
            while k < n - 1 and g[k] < thr:
                k += 1
            out.append(list(range(j, k + 1))); j = k + 1
        else:
            j += 1
    return out, thr


def orgtr_lower(ab, tau, n):
    """从 dsytrd(lower=1) 的输出手动构造 Q = H(0)H(1)...H(n-2)（无 dorgtr 包装）。"""
    Q = np.eye(n)
    for j in range(n - 2, -1, -1):
        v = np.zeros(n); v[j + 1:] = ab[j + 1:, j]; v[j] = 1.0
        Q = Q - tau[j] * np.outer(v, v @ Q)
    return Q


def max_principal_angle_sin(X, Y):
    """sin(最大主夹角)，X,Y 列正交（n×k）"""
    s = np.linalg.svd(X.T @ Y, compute_uv=False)
    s = np.clip(s, -1, 1)
    return float(np.sqrt(max(0.0, 1.0 - s.min() ** 2)))


def main(d, tag):
    rows = []
    for p in sorted(glob.glob(f"{d}/{tag}_n64_s*.txt"), key=lambda x: int(x.split("_s")[-1][:-4])):
        n, A, w, V = load(p)
        lam, Q = eigh(A, driver="evd")                    # dstedc (=numpy golden)
        A32 = A.astype(np.float32).astype(np.float64)
        lam32, Q32 = eigh(A32, driver="evd")              # 量化输入 + dstedc
        # 同一 double A 上做 dsteqr 路径：dsytrd -> dstev(dsteqr)
        _ab, dd, ee, _tau, _info = lapack.dsytrd(A, lower=1)
        Qtrd = orgtr_lower(_ab, _tau, n)                    # 显式 Q（手动累积 Householder）
        # self-check: Q T Q^T == A ?
        _T = np.diag(dd) + np.diag(ee, 1) + np.diag(ee, -1)
        _chk = float(np.abs(Qtrd @ _T @ Qtrd.T - A).max() / max(1e-30, np.abs(A).max()))
        assert _chk < 1e-10, f"orgtr self-check failed: {_chk}"

        wt, Zt = eigh_tridiagonal(dd, ee, lapack_driver="stev")   # dstev -> dsteqr
        Vs = Qtrd @ Zt
        cl, thr = clusters_of(lam)
        # 子空间主夹角（簇内）
        ang = []
        for c in cl:
            if len(c) < 2:
                continue
            ang.append(max_principal_angle_sin(Q[:, c], V[:, c]))
        # 簇外主夹角（每列单独）
        deg = {c for cc in cl for c in cc}
        ndg = [j for j in range(n) if j not in deg]
        ang_out = max((max_principal_angle_sin(Q[:, [j]], V[:, [j]]) for j in ndg), default=0.0)
        r = dict(
            seed=int(p.split("_s")[-1][:-4]), n=n, n_clusters=len(cl), n_deg_cols=len(deg),
            er_kernel_golden=er_flip(V, Q)[0], flip_kernel_golden=er_flip(V, Q)[1],
            er_kernel_golden_float32A=er_flip(V, Q32)[0],          # kernel vs 同量化输入的 dstedc
            er_float32A_golden=er_flip(Q32, Q)[0],                  # 纯输入量化贡献
            er_dsteqr_golden=er_flip(Vs, Q)[0],                     # 同 double A：dsteqr vs dstedc
            flip_dsteqr_golden=er_flip(Vs, Q)[1],
            er_kernel_dsteqr=er_flip(V, Vs)[0],
            flip_kernel_dsteqr=er_flip(V, Vs)[1],
            max_angle_in_clusters=max(ang) if ang else 0.0,
            max_angle_outside=max(0.0, ang_out),
        )
        rows.append(r)
        print(f"s{r['seed']:>2}: er(K,dc)={r['er_kernel_golden']:.4f} flip={r['flip_kernel_golden']} | "
              f"er(K,dc32)={r['er_kernel_golden_float32A']:.4f} | er(dc32,dc)={r['er_float32A_golden']:.4f} | "
              f"er(qr,dc)={r['er_dsteqr_golden']:.4f} flip(qr,dc)={r['flip_dsteqr_golden']} | "
              f"er(K,qr)={r['er_kernel_dsteqr']:.4f} | sinθin={r['max_angle_in_clusters']:.2e} sinθout={r['max_angle_outside']:.2e}")
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    print("\n=== means ===")
    for k in keys:
        print(f"  {k:>26}: {sum(r[k] for r in rows)/len(rows):.5f}")
    print("  total flip(K,dc)=", sum(r["flip_kernel_golden"] for r in rows),
          " total flip(qr,dc)=", sum(r["flip_dsteqr_golden"] for r in rows),
          " total flip(K,qr)=", sum(r["flip_kernel_dsteqr"] for r in rows))
    json.dump(rows, open(f"{d}/decompose_{tag}.json", "w"), indent=1)
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/vm3-VP607-n64/j1/out",
         sys.argv[2] if len(sys.argv) > 2 else "pairs")
