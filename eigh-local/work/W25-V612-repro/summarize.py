#!/usr/bin/env python3
"""严格口径汇总：区分「真整列符号翻转」/「簇内基混合」/「NaN 崩溃」/「污染列」。
口径：
  real_flip   列 j: 全列有限 & |<Vj,Qj>|>0.99 & <0 & n_mism==n   （= 整列符号翻转）
  near_flip   列 j: 全列有限 & |dot|>0.99 & dot<0 & n_mism>=n-1
  mixed       列 j: 全列有限 & |dot|<0.9（簇内基混合，非反号）
  nan_col     列 j: 含非有限值
  contaminated 列 j: 有限但 |dot|>1.5（说明读到污染值 1e30 且未 NaN）
"""
import glob
import json
import os
import sys

import numpy as np

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        h = fh.readline().split()
        n, batch, uplo, seed = int(h[0]), int(h[1]), int(h[2]), int(h[3])
        vals = [float(x) for x in fh]
    it = iter(vals)
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        yield b, A, w, V
    return n, batch, uplo, seed


def strict(path):
    n, batch, uplo, seed = load_head(path)
    agg = dict(n=n, batch=batch, uplo=uplo, seed=seed, real_flip=0, near_flip=0, mixed=0,
               nan_cols=0, contam=0, mism=0, tot=n * n * batch, tot_cols=n * batch,
               pr_V=0.0, lam_relmax=0.0, mingap_rel=1e9, nan_any=False)
    mism_tot = 0
    for b, A, w, V in load(path):
        A32 = A.astype(np.float32).astype(np.float64)
        lam, Q = np.linalg.eigh(A32, UPLO=("L" if uplo == 0 else "U"))
        fin = np.isfinite(V)
        mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
        per_col = mism.sum(axis=0)
        mism_tot += int(mism.sum())
        dots = np.array([float(np.dot(np.nan_to_num(V[:, j], nan=0.0, posinf=0.0, neginf=0.0),
                                     Q[:, j])) for j in range(n)])
        for j in range(n):
            fin_col = bool(fin[:, j].all()) and bool(np.isfinite(w).all())
            ad = abs(dots[j])
            if not fin_col:
                agg["nan_cols"] += 1
                agg["nan_any"] = True
                continue
            if ad > 1.5:
                agg["contam"] += 1
                continue
            if ad > 0.99 and dots[j] < 0:
                if per_col[j] == n:
                    agg["real_flip"] += 1
                if per_col[j] >= n - 1:
                    agg["near_flip"] += 1
            elif ad < 0.9:
                agg["mixed"] += 1
        if np.all(np.isfinite(w)):
            lr = float(np.max(np.abs(w - lam) / np.maximum(np.abs(lam), 1e-30)))
            agg["lam_relmax"] = max(agg["lam_relmax"], lr)
        span = float(np.max(np.abs(lam)))
        if n > 1 and span > 0:
            agg["mingap_rel"] = min(agg["mingap_rel"], float(np.min(np.abs(np.diff(lam))) / span))
    agg["mism"] = mism_tot
    agg["pr_V"] = 1.0 - mism_tot / float(agg["tot"])
    agg["real_flip_rate_col"] = agg["real_flip"] / float(agg["tot_cols"])
    agg["real_flip_rate_elem"] = agg["real_flip"] * n / float(agg["tot"])
    return agg


def load_head(path):
    with open(path) as fh:
        h = fh.readline().split()
    return int(h[0]), int(h[1]), int(h[2]), int(h[3])


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vm3-VP-612-sim/outs/*.txt"
    rows = []
    for p in sorted(glob.glob(pat)):
        try:
            a = strict(p)
        except Exception as e:
            print(f"!! {os.path.basename(p)} {e}")
            continue
        a["file"] = os.path.basename(p)[:-4]
        rows.append(a)
        print(f"{a['file']:34s} n={a['n']} b={a['batch']} u={a['uplo']} s{a['seed']} "
              f"realflip={a['real_flip']}/{a['tot_cols']}({a['real_flip_rate_col']:.2%}) "
              f"near={a['near_flip']} mixed={a['mixed']} nan_col={a['nan_cols']} "
              f"contam={a['contam']} pr_V={a['pr_V']:.4f} "
              f"λrel={a['lam_relmax']:.1e} mingap={a['mingap_rel']:.1e}")
    out = "/home/wzh/go/verimode3/instances/VP-612/evidence/strict_summary.json"
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"-> {out}  ({len(rows)} files)")


if __name__ == "__main__":
    sys.exit(main())
