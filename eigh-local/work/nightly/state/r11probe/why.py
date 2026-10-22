#!/usr/bin/env python3
"""Round-11: analyze WHY specific matrices corrupt only the last eigenvector column.

Hypothesis: the dstedc/dlaed path fails for a specific spectral structure
(e.g. deflated / clustered / nearly-degenerate root) and the failure manifests
as column n-1 not being normalized (norms 1.066 / 1.399) -- a structural
"last deflated block" signature rather than memory corruption.

Reads the sim_out file (A, w, V per batch) and reports, for each batch:
  - column-norm deviation of the last column
  - the full spectrum (eigenvalue gaps) of A
  - whether w matches numpy
"""
import sys

import numpy as np


def main(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    rows = []
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        cn = np.linalg.norm(V, axis=0)
        dev = np.abs(cn - 1.0)
        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))
        gaps = np.diff(lam)
        wm = np.abs(w - lam).max()
        rows.append(dict(b=b, dev_last=dev[-1], dev_max=dev.max(),
                         w_err=wm, lam_min=lam[0], lam_max=lam[-1],
                         gap_min=gaps.min(), gap_max=gaps.max(),
                         cond=lam.max() / max(abs(lam.min()), 1e-300)))

    bad = [r for r in rows if r["dev_last"] > 5e-5]
    good = [r for r in rows if r["dev_last"] <= 5e-5]

    def stat(rs, key):
        v = [r[key] for r in rs]
        return f"min={min(v):.4e} max={max(v):.4e} mean={np.mean(v):.4e}" if v else "n/a"

    print(f"=== n={n} batch={batch} uplo={uplo} seed={int(seed)} ===")
    print(f"CORRUPTED batches (last-col dev > 5e-5): {[r['b'] for r in bad]}")
    print(f"CLEAN batches: {len(good)}/{len(rows)}")
    print()
    print(f"{'key':<16} {'CORRUPT (<-- compare)':<52} {'CLEAN'}")
    for key in ("dev_last", "dev_max", "w_err", "lam_min", "lam_max",
                "gap_min", "gap_max", "cond"):
        print(f"{key:<16} {stat(bad, key):<52} {stat(good, key)}")
    print()
    print("per-batch detail:")
    print(f"{'b':>3} {'dev_last':>11} {'dev_max':>11} {'w_err':>11} "
          f"{'lam_min':>11} {'lam_max':>11} {'gap_min':>11} {'gap_max':>11} {'status':>9}")
    for r in rows:
        st = "CORRUPT" if r["dev_last"] > 5e-5 else "clean"
        print(f"{r['b']:>3} {r['dev_last']:>11.3e} {r['dev_max']:>11.3e} "
              f"{r['w_err']:>11.3e} {r['lam_min']:>11.4e} {r['lam_max']:>11.4e} "
              f"{r['gap_min']:>11.3e} {r['gap_max']:>11.3e} {st:>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
