#!/usr/bin/env python3
"""扫描不同 A 分布 × seed 下的 eigh 失配（与 check_sim.py 同判据）。
用法: PYTHONPATH=/home/wzh/go/pylibs /usr/bin/python3 scan_dist.py [n1,n2,...]
"""
import os
import subprocess
import sys

import numpy as np

APP = "/tmp/dstedc_sim_build/app"
RTOL = ATOL = 5e-3
SEEDS = list(range(1, 13))
DISTS = ["lcg", "randn", "widespec", "nearmerge", "clustered"]


def run_one(dist, n, seed):
    out = f"/tmp/scan_{dist}_{n}_{seed}.txt"
    env = dict(os.environ)
    env["SIM_A_DIST"] = dist
    subprocess.run([APP, str(n), "1", "0", str(seed), out],
                   env=env, capture_output=True, text=True, check=True)
    with open(out) as fh:
        head = fh.readline().split()
        n2, batch = int(head[0]), int(head[1])
        vals = [float(x) for x in fh]
    it = iter(vals)
    n = n2
    A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    w = np.array([next(it) for _ in range(n)])
    V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    lam, Q = np.linalg.eigh(A, UPLO="L")
    mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
    er = mism.sum() / Q.size
    flip = sum(1 for j in range(n) if np.dot(V[:, j], Q[:, j]) < 0)
    mismw = ~np.isclose(w, lam, rtol=RTOL, atol=ATOL)
    erw = mismw.sum() / lam.size
    return er, flip, erw, n


def main():
    ns = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [64, 50]
    for n in ns:
        print(f"\n===== n={n} (batch=1, uplo=L) =====")
        for dist in DISTS:
            row = []
            for s in SEEDS:
                try:
                    er, flip, erw, _ = run_one(dist, n, s)
                except Exception as e:  # noqa
                    row.append(f"s{s}:ERR")
                    continue
                row.append(f"s{s}: er={er:.4f} flip={flip:2d}")
            print(f"  [{dist:9s}] " + " | ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
