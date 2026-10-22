#!/usr/bin/env python3
"""J2 证据：同一 double 三对角 (d,e) 上，dsteqr(dstev) 与 dstedc(dsyevd) 的特征向量基差，
以及各自近简并簇内的子空间是否一致（主夹角）→ 量化「路径切换」的潜在收益上限。
用法: PYTHONPATH=/home/wzh/go/pylibs python3 td_compare.py <dir> <tag>
"""
import glob, json, sys
import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal, lapack

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        head = fh.readline().split(); n = int(head[0]); vals = [float(x) for x in fh]
    it = iter(vals)
    A = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
    _w = np.array([next(it) for _ in range(n)])
    V = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
    return n, A, V


def er_flip(X, Y):
    n = Y.shape[0]
    return (float((~np.isclose(X, Y, rtol=RTOL, atol=ATOL)).sum()/Y.size),
            int(sum(1 for j in range(n) if np.dot(X[:, j], Y[:, j]) < 0)))


def clusters_of(lam, gapfac=1e-4):
    thr = gapfac*float(np.abs(lam).max()); g = np.abs(np.diff(lam)); n = len(lam)
    out, j = [], 0
    while j < n-1:
        if g[j] < thr:
            k = j
            while k < n-1 and g[k] < thr: k += 1
            out.append(list(range(j, k+1))); j = k+1
        else: j += 1
    return out


def sin_max(X, Y):
    s = np.clip(np.linalg.svd(X.T@Y, compute_uv=False), -1, 1)
    return float(np.sqrt(max(0.0, 1.0-s.min()**2)))


rows = []
d = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vm3-VP607-n64/j1/out"
tag = sys.argv[2] if len(sys.argv) > 2 else "pairs"
for p in sorted(glob.glob(f"{d}/{tag}_n64_s*.txt"), key=lambda x: int(x.split("_s")[-1][:-4])):
    n, A, V = load(p)
    ab, dd, ee, tau, info = lapack.dsytrd(A, lower=1)   # 只用 (d,e)，不用 ab
    T = np.diag(dd)+np.diag(ee, 1)+np.diag(ee, -1)
    lam, Zdc = eigh(T, driver="evd")                     # dstedc（n=64 > SMLSIZ）
    _wq, Zqr = eigh_tridiagonal(dd, ee, lapack_driver="stev")   # dstev -> dsteqr
    # 特征值一致性自检（dstedc 与 dsteqr 在同一 (d,e) 上）
    _lq = np.linalg.eigvalsh(T)
    er, fl = er_flip(Zqr, Zdc)
    cl = clusters_of(lam)
    deg = {c for cc in cl for c in cc}; ndg = [j for j in range(n) if j not in deg]
    ang_in = max((sin_max(Zdc[:, c], Zqr[:, c]) for c in cl if len(c) > 1), default=0.0)
    ang_out = max((sin_max(Zdc[:, [j]], Zqr[:, [j]]) for j in ndg), default=0.0)
    # kernel V vs 两个路径的基（V 与 Z 不同坐标系，不能直接比元素；只报告簇内子空间可行性）
    r = dict(seed=int(p.split("_s")[-1][:-4]), er_qr_vs_dc=er, flip_qr_vs_dc=fl,
             dlam_max=float(np.abs(_lq-lam).max()), n_clusters=len(cl),
             sin_in_clusters=ang_in, sin_outside=ang_out)
    rows.append(r)
    print(f"s{r['seed']:>2}: er(dsteqr,dstedc)={er:.4f} flip={fl:>2} |dλ|max={r['dlam_max']:.2e} "
          f"clusters={r['n_clusters']} sinθin={ang_in:.2e} sinθout={ang_out:.2e}")

print("\n=== means over %d seeds ===" % len(rows))
for k in ("er_qr_vs_dc", "dlam_max", "sin_in_clusters", "sin_outside"):
    print(f"  {k:>18}: {sum(r[k] for r in rows)/len(rows):.5f}")
print("  total flip(dsteqr vs dstedc on same td) =", sum(r["flip_qr_vs_dc"] for r in rows), "/", len(rows)*n)
json.dump(rows, open(f"{d}/td_compare_{tag}.json", "w"), indent=1)
