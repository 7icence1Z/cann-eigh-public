#!/usr/bin/env python3
"""列级失配诊断：读 sim_out.txt，打印每列失配元素数 + 是否整列反号。
用法: PYTHONPATH=... python3 diag_cols.py <sim_out.txt> [label]
"""
import sys

import numpy as np

RTOL = ATOL = 5e-3


def main(path, label=""):
    with open(path) as fh:
        head = fh.readline().split()
        n = int(head[0])
        vals = [float(x) for x in fh]
    it = iter(vals)
    A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    w = np.array([next(it) for _ in range(n)])
    V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    lam, Q = np.linalg.eigh(A, UPLO="L")
    mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
    percol = mism.sum(axis=0)
    bad = [(j, int(percol[j]), int(np.dot(V[:, j], Q[:, j]) < 0)) for j in range(n) if percol[j] > 0]
    erf = mism.sum() / Q.size
    print(f"{label} n={n} er={erf:.4f} ({mism.sum()}/{Q.size}) badcols={len(bad)}/{n} "
          f"[col,#mism,flip]={bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""))
