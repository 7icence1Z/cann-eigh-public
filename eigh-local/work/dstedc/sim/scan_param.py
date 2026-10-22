#!/usr/bin/env python3
"""参数扫描（记录 er / 坏列数 / 整列反号列数），用于 nearmerge 的 SIM_NM_GAP 细扫。
用法: PYTHONPATH=... python3 scan_param.py <dist> <key> <vals_csv> <n> <seed0> <seed1>
"""
import os
import subprocess
import sys

import numpy as np

APP = "/tmp/dstedc_sim_build/app"
RTOL = ATOL = 5e-3


def run_one(dist, n, seed, extra):
    out = "/tmp/scan_p.txt"
    env = dict(os.environ)
    env["SIM_A_DIST"] = dist
    env.update({k: str(v) for k, v in extra.items()})
    subprocess.run([APP, str(n), "1", "0", str(seed), out], env=env,
                   capture_output=True, text=True, check=True)
    with open(out) as fh:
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
    badcols = int((percol > 0).sum())
    nflip = int(sum(1 for j in range(n) if percol[j] == n and np.dot(V[:, j], Q[:, j]) < 0))
    return mism.sum() / Q.size, badcols, nflip


def main():
    dist, key, vals, n, s0, s1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    print(f"===== dist={dist} key={key} n={n} seeds {s0}..{s1} =====")
    for v in [float(x) for x in vals.split(",")]:
        row = []
        for s in range(s0, s1 + 1):
            try:
                er, bc, nf = run_one(dist, n, s, {key: v})
                row.append(f"s{s}:er={er:.3f} bc={bc:2d} fl={nf:2d}")
            except Exception:
                row.append(f"s{s}:ERR")
        print(f"  {key}={v:g}  " + " | ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
