#!/usr/bin/env python3
"""强度扫描：nearmerge 的 SIM_NM_GAP / pairs 的 SIM_PAIR_GAP × seed，找中间失配态。
用法: PYTHONPATH=/home/wzh/go/pylibs /usr/bin/python3 scan_intensity.py [n]
"""
import os
import subprocess
import sys

import numpy as np

APP = "/tmp/dstedc_sim_build/app"
RTOL = ATOL = 5e-3
SEEDS = list(range(1, 9))
GAPS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7]


def run_one(dist, n, seed, extra):
    out = "/tmp/scan_int.txt"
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
    er = mism.sum() / Q.size
    flip = sum(1 for j in range(n) if np.dot(V[:, j], Q[:, j]) < 0)
    return er, flip


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    for dist, key in [("nearmerge", "SIM_NM_GAP"), ("pairs", "SIM_PAIR_GAP")]:
        print(f"\n===== {dist}  n={n}  scan {key} =====")
        for g in GAPS:
            row = []
            for s in SEEDS:
                try:
                    er, flip = run_one(dist, n, s, {key: g})
                    tag = f"er={er:.3f}/f{flip:2d}"
                except Exception:
                    tag = "ERR"
                row.append(f"s{s}:{tag}")
            print(f"  {key}={g:g}  " + " | ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
