#!/usr/bin/env python3
"""J1: 复现 n=64 pairs 靶子反号，定位失配列 ↔ 近简并位点 1:1 对应。
用法: PYTHONPATH=/home/wzh/go/pylibs python3 probe_j1.py <outfile> [--json]
"""
import json
import sys

import numpy as np

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch = int(head[0]), int(head[1])
        vals = [float(x) for x in fh]
    it = iter(vals)
    A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    w = np.array([next(it) for _ in range(n)])
    V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)  # 列主序: V[col*n+row]
    V = V.reshape(n, n)
    return n, A, w, V


def analyze(path, gapfac=1e-4):
    n, A, w, V = load(path)
    lam, Q = np.linalg.eigh(A, UPLO="L")           # golden = numpy f64 (LAPACK dsyevd => dstedc for n>25)
    lamf, Qf = np.linalg.eigh(A.astype(np.float32).astype(np.float64), UPLO="L")  # float 截断后 golden
    mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
    er = float(mism.sum() / Q.size)
    dots = np.array([np.dot(V[:, j], Q[:, j]) for j in range(n)])
    flipcols = [int(j) for j in range(n) if dots[j] < 0]
    # 近简并对：相邻 gap < gapfac*||A||
    normA = float(np.abs(lam).max())
    thr = gapfac * normA
    gaps = np.diff(lam)
    clusters = []
    j = 0
    while j < n - 1:
        if abs(gaps[j]) < thr:
            k = j
            while k < n - 1 and abs(gaps[k]) < thr:
                k += 1
            clusters.append(list(range(j, k + 1)))   # 列下标集合
            j = k + 1
        else:
            j += 1
    degcols = sorted({c for cl in clusters for c in cl})
    overlap = sorted(set(flipcols) & set(degcols))
    erfl = ~np.isclose(V, Qf, rtol=RTOL, atol=ATOL)
    return dict(
        path=path, n=n,
        er=round(er, 6), n_flip=len(flipcols), flip_rate=round(len(flipcols) / n, 6),
        flipcols=flipcols, clusters=clusters, n_degenerate_cols=len(degcols),
        overlap=overlap, n_overlap=len(overlap),
        overlap_frac_of_flip=round(len(overlap) / max(1, len(flipcols)), 4),
        normA=normA, gap_thr=thr,
        min_gap=float(np.abs(gaps).min()),
        gaps_at_clusters=[float(abs(gaps[c[-1] - 1])) for c in clusters],
        erw=round(float((~np.isclose(w, lam, rtol=RTOL, atol=ATOL)).sum() / n), 6),
        er_vs_float_golden=round(float(erfl.sum() / Qf.size), 6),
        n_flip_vs_float_golden=int(sum(1 for j2 in range(n) if np.dot(V[:, j2], Qf[:, j2]) < 0)),
        dots=[[int(j), round(float(dots[j]), 4)] for j in range(n) if abs(dots[j]) < 0.999],
    )


if __name__ == "__main__":
    r = analyze(sys.argv[1])
    if "--json" in sys.argv:
        print(json.dumps(r, ensure_ascii=False))
    else:
        for k in ("er", "n_flip", "flip_rate", "flipcols", "clusters", "overlap",
                  "overlap_frac_of_flip", "n_flip_vs_float_golden", "er_vs_float_golden",
                  "erw", "gap_thr", "min_gap", "gaps_at_clusters"):
            print(f"{k}: {r[k]}")
        print("small-|dot| cols:", r["dots"])
