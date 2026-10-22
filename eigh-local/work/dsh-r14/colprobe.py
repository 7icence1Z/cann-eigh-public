#!/usr/bin/env python3
"""For each failing batch: identify the single bad column and characterise it.

Questions:
  - which column index j?
  - is it the same j every time? (e.g. always the last few)
  - what is the eigenvector's structure (how many significant entries)?
  - is the kernel V[:,j] a rotated version of golden in a 2D subspace, or is it
    the golden of a *neighbouring* eigenvector (index off-by-one)?
  - residual ||A v - lam v|| for kernel's v vs golden's q
  - correlation with neighbours
"""
import sys
import numpy as np

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    out = []
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        out.append((A, w, V))
    return n, batch, uplo, seed, out


def main(path):
    n, batch, uplo, seed, data = load(path)
    print(f"# {path}  n={n} batch={batch} uplo={uplo} seed={seed}")
    for b, (A, w, V) in enumerate(data):
        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))
        rV = np.abs(V - Q) / (ATOL + RTOL * np.abs(Q))
        colbad = (rV > 1.0).sum(axis=0)
        badj = np.nonzero(colbad)[0]
        if len(badj) == 0:
            continue
        print(f"\n=== batch {b}: bad columns {badj.tolist()} "
              f"(counts {colbad[badj].tolist()}) ===")
        print(f"  ||V^T V - I||_inf = {np.abs(V.T@V - np.eye(n)).max():.3e}")
        print(f"  ||Q^T Q - I||_inf = {np.abs(Q.T@Q - np.eye(n)).max():.3e}")
        for j in badj:
            v = V[:, j]; q = Q[:, j]
            print(f"  -- column j={j}")
            print(f"     |lam_j - w_j| = {abs(lam[j]-w[j]):.3e}  lam_j={lam[j]:.8g} w_j={w[j]:.8g}")
            print(f"     ||A v - w_j v|| = {np.linalg.norm(A@v - w[j]*v):.3e}   "
                  f"||A q - lam_j q|| = {np.linalg.norm(A@q - lam[j]*q):.3e}")
            print(f"     ||v-q|| = {np.linalg.norm(v-q):.3e}   <v,q> = {v@q:.6f}")
            # residual of v against WHOLE spectrum (is v still an eigenvector?)
            res = np.array([np.linalg.norm(A@v - lam[k]*v) for k in range(n)])
            kbest = int(res.argmin())
            print(f"     best-matching golden eigen-index for v: {kbest} "
                  f"(res={res[kbest]:.3e}); |lam_kbest - w_j|={abs(lam[kbest]-w[j]):.3e}")
            print(f"     nnz(|v|>1e-3) = {int((np.abs(v)>1e-3).sum())} / {n}   "
                  f"nnz(|q|>1e-3) = {int((np.abs(q)>1e-3).sum())}")
            # where are the bad elements?
            badrows = np.nonzero(rV[:, j] > 1.0)[0]
            print(f"     bad rows: {len(badrows)}  range [{badrows.min()},{badrows.max()}]")
            print(f"     |v| on bad rows: min={np.abs(v[badrows]).min():.3e} "
                  f"max={np.abs(v[badrows]).max():.3e}")
            goodrows = np.setdiff1d(np.arange(n), badrows)
            print(f"     |v| on good rows: min={np.abs(v[goodrows]).min():.3e} "
                  f"max={np.abs(v[goodrows]).max():.3e}")
            # is the bad column's error correlated with q of a neighbour?
            for k in (j-2, j-1, j+1, j+2):
                if 0 <= k < n:
                    print(f"       <v, q_{k}> = {v@Q[:,k]:+.6f}   |lam_{k}-lam_{j}|={abs(lam[k]-lam[j]):.3e}")
            print(f"       diag shadow of v: {np.round(v[badrows][:8],5).tolist()}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
