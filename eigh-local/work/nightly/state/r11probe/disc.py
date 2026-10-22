#!/usr/bin/env python3
"""Round-11 discriminator: per-column diagnostics of kernel Q output.

Step-1 of the master's directive:
  1. per-column 2-norm deviation | ||Q[:,j]|| - 1 |
  2. per-column orthogonality violation: max_k | (Q^T Q)_{kj} | for k != j
  3. distribution shape: only last column(s) abnormal => boundary/OOB class;
     scattered multi-column abnormal => algorithmic class
  4. batch comparison: n=128 batch=16 vs batch=1 (does corruption persist?)

Usage: python3 disc.py <sim_out.txt> [--dump-colnorm]
"""
import sys

import numpy as np


def main(path, dump=False):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)

    agg = {
        "max_cnorm_dev": 0.0, "argmax_cnorm_col": -1, "argmax_cnorm_batch": -1,
        "max_offdiag": 0.0, "argmax_off_col": -1, "argmax_off_batch": -1,
        "n_over_1e6": 0, "n_over_5e5": 0, "n_over_1e3": 0, "total_cols": 0,
        "max_resid": 0.0, "min_colnorm": 1e30,
    }
    worst_dev = []          # (batch, col, dev)
    lastcols_all = []       # per-batch list of (col, dev) for last few cols
    prs = []

    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)

        cn = np.linalg.norm(V, axis=0)
        dev = np.abs(cn - 1.0)
        G = V.T @ V
        offdiag_col = np.abs(G - np.eye(n)).max(axis=0)   # per-column worst off-diag
        res = np.linalg.norm(A @ V - V * w[None, :], axis=0)

        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))
        mism = ~np.isclose(V, Q, rtol=5e-3, atol=5e-3)
        pr = 1 - mism.sum() / (n * n)
        prs.append(pr)

        agg["total_cols"] += n
        agg["n_over_1e6"] += int((dev > 1e-6).sum())
        agg["n_over_5e5"] += int((dev > 5e-5).sum())
        agg["n_over_1e3"] += int((dev > 1e-3).sum())
        agg["min_colnorm"] = min(agg["min_colnorm"], float(cn.min()))
        agg["max_resid"] = max(agg["max_resid"], float(res.max()))

        j = int(dev.argmax())
        if dev[j] > agg["max_cnorm_dev"]:
            agg["max_cnorm_dev"] = float(dev[j])
            agg["argmax_cnorm_col"] = j
            agg["argmax_cnorm_batch"] = b
        k = int(offdiag_col.argmax())
        if offdiag_col[k] > agg["max_offdiag"]:
            agg["max_offdiag"] = float(offdiag_col[k])
            agg["argmax_off_col"] = k
            agg["argmax_off_batch"] = b

        for c in range(n):
            worst_dev.append((b, c, float(dev[c])))
        lastcols_all.append([(c, float(dev[c])) for c in range(max(0, n - 4), n)])

        if dump:
            print(f"  [b={b:2d}] pr={pr:.6f} max_dev={dev[j]:.3e}@col{j} "
                  f"max_offdiag={offdiag_col[k]:.3e}@col{k} "
                  f"resid_max={res.max():.3e} cnorm[{cn.min():.6f},{cn.max():.6f}]")

    print(f"=== n={n} batch={batch} uplo={uplo} seed={int(seed)} ===")
    print(f"  pr: min={min(prs):.6f} max={max(prs):.6f} mean={np.mean(prs):.6f}")
    print(f"  [1] colnorm dev: max={agg['max_cnorm_dev']:.3e} "
          f"at (batch={agg['argmax_cnorm_batch']}, col={agg['argmax_cnorm_col']})")
    print(f"      cols over 1e-3: {agg['n_over_1e3']}/{agg['total_cols']}  "
          f"over 5e-5: {agg['n_over_5e5']}/{agg['total_cols']}  "
          f"over 1e-6: {agg['n_over_1e6']}/{agg['total_cols']}")
    print(f"      min column norm over all batches = {agg['min_colnorm']:.6f}")
    print(f"  [2] orthogonality: max|QtQ-I|={agg['max_offdiag']:.3e} "
          f"at (batch={agg['argmax_off_batch']}, col={agg['argmax_off_col']})")
    print(f"      max residual |AQ - Q*diag(w)| = {agg['max_resid']:.3e}")

    # [3] distribution shape: where do the largest deviations live?
    worst_dev.sort(key=lambda t: -t[2])
    print("  [3] distribution of largest colnorm deviations (top 10):")
    for (b, c, d) in worst_dev[:10]:
        tag = "LAST" if c >= n - 4 else ("first" if c < 4 else "")
        print(f"      batch={b:2d} col={c:4d} (n-1-col={n - 1 - c:3d}) dev={d:.3e} {tag}")

    lastdev = [d for lst in lastcols_all for (c, d) in lst]
    print(f"      last-4-columns dev: max={max(lastdev):.3e} "
          f"mean={np.mean(lastdev):.3e}")
    allconly = [d for (_, c, d) in worst_dev if c < n - 4]
    print(f"      non-last-columns dev: max={max(allconly) if allconly else 0.0:.3e} "
          f"mean={np.mean(allconly) if allconly else 0.0:.3e}")
    return 0


if __name__ == "__main__":
    dump = "--dump-colnorm" in sys.argv
    sys.exit(main(sys.argv[1], dump))
