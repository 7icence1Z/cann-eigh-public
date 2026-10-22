#!/usr/bin/env python3
# VP-510 diagnostic (mechanism, not a J-criterion): how far is each chain from the f32 sgels
# golden vs from a float64 dgels solve?
#
# Reading:
#   dist(K1, sgels) << dist(K1, f64)  => the sgels golden and K1 are the same algorithm family
#                                        (plain f32, only ordering/rounding apart) => the K1
#                                        replica is faithful.
#   dist(K0, sgels) ~= dist(K0, f64)  => K0 (TwoSum-compensated) is simply more accurate than
#                                        both, so a smaller bad-count against sgels is an
#                                        ACCURACY effect, not proof that the platform golden
#                                        equals K0.
import argparse
import pathlib

import numpy as np
from scipy.linalg import lapack as L

VARS = ["K0", "K1", "K2", "K1b", "K1c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--max-cases", type=int, default=0)
    args = ap.parse_args()
    cases = []
    for line in (pathlib.Path(args.data) / "cases.txt").read_text().splitlines():
        if not line.strip():
            continue
        nm, m, n, k, b, sd, path = line.split()
        cases.append((nm, int(m), int(n), int(k), int(b), int(sd), path))

    acc = {v: {"to_sgels": [], "to_f64": []} for v in VARS}
    nseen = 0
    print(f"{'case':<10}{'b':>3} " + " ".join(f"{v + ' sgl/f64':>18}" for v in VARS))
    for (nm, m, n, k, batch, sd, path) in cases:
        with open(path, "rb") as f:
            hdr = np.fromfile(f, dtype=np.int32, count=4)
            assert tuple(hdr) == (m, n, k, batch)
            A = np.fromfile(f, dtype=np.float32, count=batch * m * n).reshape(batch, m, n)
            B = np.fromfile(f, dtype=np.float32, count=batch * m * k).reshape(batch, m, k)
            G = np.fromfile(f, dtype=np.float32, count=batch * n * k).reshape(batch, n, k)
        for b in range(batch):
            if args.max_cases and nseen >= args.max_cases:
                break
            nseen += 1
            x64 = L.dgels(A[b].astype(np.float64), B[b].astype(np.float64), trans="N")[1][:n, :k]
            row = []
            for v in VARS:
                p = f"{args.dump}/{nm}_{sd}_{b}_{v}.bin"
                if not pathlib.Path(p).exists():
                    row.append("n/a")
                    continue
                x = np.fromfile(p, dtype=np.float32).reshape(n, k).astype(np.float64)
                ds = float((np.abs(x - G[b].astype(np.float64)) /
                            np.maximum(np.abs(G[b].astype(np.float64)), 1e-30)).max())
                d6 = float((np.abs(x - x64) / np.maximum(np.abs(x64), 1e-30)).max())
                acc[v]["to_sgels"].append(ds)
                acc[v]["to_f64"].append(d6)
                row.append(f"{ds:.2e}/{d6:.2e}")
            print(f"{nm:<10}{b:>3} " + " ".join(f"{r:>18}" for r in row))
    print("\n# summary (max relative elementwise difference, median over batches)")
    for v in VARS:
        if acc[v]["to_sgels"]:
            print(f"{v:<4} to_sgels median {np.median(acc[v]['to_sgels']):.3e} max "
                  f"{max(acc[v]['to_sgels']):.3e} | to_f64 median "
                  f"{np.median(acc[v]['to_f64']):.3e} max {max(acc[v]['to_f64']):.3e} | "
                  f"ratio sgels/f64 (median) "
                  f"{np.median(acc[v]['to_sgels']) / np.median(acc[v]['to_f64']):.3f}")


if __name__ == "__main__":
    main()
