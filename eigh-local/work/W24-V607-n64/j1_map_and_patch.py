#!/usr/bin/env python3
"""J1 1:1 定位（失配元素在近简并列内的占比）+ J3 补丁原型（纯输出层，等价于 kernel 内后处理）
两种候选补丁：
  P1 canonical sign：每列令 |V[i*,j]| 最大分量为正（"翻号捷径"）
  P2 canonical subspace：对每个近简并簇做 pivoted-QR 规范化（只做簇内正交变换，仅用 A）
"""
import glob, json, sys
import numpy as np

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        head = fh.readline().split(); n = int(head[0]); vals = [float(x) for x in fh]
    it = iter(vals)
    A = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
    _w = np.array([next(it) for _ in range(n)])
    V = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
    return n, A, V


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


def er_flip(X, Y):
    n = Y.shape[0]
    return (float((~np.isclose(X, Y, rtol=RTOL, atol=ATOL)).sum()/Y.size),
            int(sum(1 for j in range(n) if np.dot(X[:, j], Y[:, j]) < 0)))


def canonical_sign(V):
    W = V.copy()
    for j in range(W.shape[1]):
        i = int(np.argmax(np.abs(W[:, j])))
        if W[i, j] < 0: W[:, j] = -W[:, j]
    return W


def canonical_subspace(V, cl):
    W = V.copy()
    for c in cl:
        if len(c) < 2: continue
        S = W[:, c]
        # pivoted QR：按列 2-范数降序选主元，再 QR（确定性规范化）
        norms = np.linalg.norm(S, axis=0)
        order = np.argsort(-norms, kind="stable")
        Q, R = np.linalg.qr(S[:, order])
        d = np.sign(np.diag(R)); d[d == 0] = 1.0
        S2 = Q * d                                 # 令 R 对角为正
        W[:, c] = S2
    return W


rows = []
d = "/tmp/vm3-VP607-n64/j1/out"
for p in sorted(glob.glob(f"{d}/pairs_n64_s*.txt"), key=lambda x: int(x.split("_s")[-1][:-4])):
    n, A, V = load(p)
    lam, Q = np.linalg.eigh(A)                    # numpy f64 = LAPACK dsyevd = dstedc
    cl = clusters_of(lam)
    deg = sorted({c for cc in cl for c in cc})
    mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
    deg_mask = np.isin(np.arange(n), deg)
    tot = int(mism.sum())
    in_deg = int(mism[:, deg_mask].sum()) if deg else 0
    er0, fl0 = er_flip(V, Q)
    er1, fl1 = er_flip(canonical_sign(V), Q)
    er2, fl2 = er_flip(canonical_subspace(V, cl), Q)
    r = dict(seed=int(p.split("_s")[-1][:-4]), n=n, n_deg_cols=len(deg), n_clusters=len(cl),
             tot_mismatch=tot, mismatch_in_degcols=in_deg,
             frac_mismatch_in_degcols=round(in_deg/max(1, tot), 4),
             deg_col_share=round(len(deg)/n, 4),
             er0=er0, flip0=fl0, er_P1=er1, flip_P1=fl1, er_P2=er2, flip_P2=fl2,
             flipcols=[int(j) for j in range(n) if np.dot(V[:, j], Q[:, j]) < 0],
             degcols=deg)
    rows.append(r)
    print(f"s{r['seed']:>2}: deg_cols={len(deg):>2}/{n} mism_in_deg={in_deg:>5}/{tot:>5}={100*r['frac_mismatch_in_degcols']:.1f}%"
          f" | base er={er0:.4f} flip={fl0} | P1(sign) er={er1:.4f} flip={fl1} | P2(subspace) er={er2:.4f} flip={fl2}"
          f" | flipcols={r['flipcols']} deg={deg}")

print("\n=== means over %d seeds ===" % len(rows))
for k in ("frac_mismatch_in_degcols", "deg_col_share", "er0", "flip0", "er_P1", "flip_P1", "er_P2", "flip_P2"):
    print(f"  {k:>24}: {sum(r[k] for r in rows)/len(rows):.5f}")
print("  total flip base=%d  P1=%d  P2=%d" % (sum(r["flip0"] for r in rows),
                                             sum(r["flip_P1"] for r in rows), sum(r["flip_P2"] for r in rows)))
json.dump(rows, open(f"{d}/j1_map_and_patch.json", "w"), indent=1)
