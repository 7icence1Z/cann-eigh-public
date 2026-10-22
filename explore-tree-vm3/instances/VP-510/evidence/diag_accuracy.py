#!/usr/bin/env python3
# VP-510 diagnostic (NOT a J-criterion, and not an f64-golden verdict): why does K0 sit
# closer to the f32 sgels golden than K1 does?
#
# Hypothesis: K0's TwoSum compensation makes it more accurate, so it lands nearer to any
# result whose error is small -- including both the sgels golden and a high-precision solve.
# Here we measure, on the dumped chains (cond=1e2), the distance of each chain to a float64
# dgels solve. If |K0 - f64| < |K1 - f64| systematically, the "K0 wins on bad-count" effect
# is an accuracy effect, not evidence that the platform golden is sgels.
import argparse
import pathlib

import numpy as np
from scipy.linalg import lapack as L

VARS = ["K0", "K1", "K2", "K1b", "K1c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dump", required=True)
    args = ap.parse_args()
    cases = []
    for line in (pathlib.Path(args.data) / "cases.txt").read_text().splitlines():
        if not line.strip():
            continue
        nm, m, n, k, b, sd, path = line.split()
        cases.append((nm, int(m), int(n), int(k), int(b), int(sd), path))

    acc = {v: {"rel": [], "bad": 0, "n": 0} for v in VARS}
    print(f"{'case':<10}{'b':>3} " + " ".join(f"{v + '-vs-f64':>13}" for v in VARS))
    for (nm, m, n, k, batch, sd, path) in cases:
        with open(path, "rb") as f:
            hdr = np.fromfile(f, dtype=np.int32, count=4)
            assert tuple(hdr) == (m, n, k, batch)
            A = np.fromfile(f, dtype=np.float32, count=batch * m * n).reshape(batch, m, n)
            B = np.fromfile(f, dtype=np.float32, count=batch * m * k).reshape(batch, m, k)
            G = np.fromfile(f, dtype=np.float32, count=batch * n * k).reshape(batch, n, k)
        for b in range(batch):
            x64 = L.dgels(A[b].astype(np.float64), B[b].astype(np.float64), trans="N")[1][:n, :k]
            row = []
            for v in VARS:
                p = f"{args.dump}/{nm}_{sd}_{b}_{v}.bin"
                if not pathlib.Path(p).exists():
                    row.append("n/a")
                    continue
                x = np.fromfile(p, dtype=np.float32).reshape(n, k)
                d = np.abs(x.astype(np.float64) - x64)
                rel = float((d / np.maximum(np.abs(x64), 1e-30)).max())
                tol = 1e-4 + 1e-4 * np.abs(G[b])
                acc[v]["rel"].append(rel)
                acc[v]["bad"] += int(np.sum(d > tol.astype(np.float64)))
                acc[v]["n"] += x.size
                row.append(f"{rel:.3e}")
            print(f"{nm:<10}{b:>3} " + " ".join(f"{r:>13}" for r in row))
    print("\n# summary vs float64 dgels (diagnostic only)")
    for v in VARS:
        if acc[v]["rel"]:
            print(f"{v:<4} max rel {max(acc[v]['rel']):.3e}  median rel "
                  f"{float(np.median(acc[v]['rel'])):.3e}  bad-vs-f64 {acc[v]['bad']}/{acc[v]['n']}")


if __name__ == "__main__":
    main()
