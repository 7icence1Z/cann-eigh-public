#!/usr/bin/env python3
"""Isolate the last-column corruption mechanism.

Hypothesis H: the failing column is the LAST column of the *whole* n-vector, and
the corruption comes from a dsteqr rotation (dlartg/dlaev2) that degenerates in
the top-right sub-block. Test: reconstruct a clean LAPACK dstedc-like pipeline in
float64 (exact) and see (a) which column of numpy's output matches the bad one,
(b) whether the kernel V is a valid eigenvector for ANY lambda.

Also test the alternative H2: the back-transform/permutation indirection.
"""
import sys
import numpy as np

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo = int(head[0]), int(head[1]), int(head[2])
        vals = [float(x) for x in fh]
    it = iter(vals)
    out = []
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        out.append((A, w, V))
    return n, batch, uplo, out


def orth_defect(V):
    return np.abs(V.T @ V - np.eye(V.shape[0])).max()


def main(path):
    n, batch, uplo, data = load(path)
    print(f"# {path} n={n}")
    # global column-wise orthogonality defect: which columns are non-orthogonal?
    for b, (A, w, V) in enumerate(data):
        lam, Q = np.linalg.eigh(A)
        rV = np.abs(V - Q) / (ATOL + RTOL * np.abs(Q))
        cb = (rV > 1.0).sum(axis=0)
        G = V.T @ V
        # per-column norm & max off-diagonal coupling
        norms = np.linalg.norm(V, axis=0)
        off = np.abs(G - np.eye(n)).max(axis=1)
        bad = cb > 0
        if bad.any():
            print(f"\n== batch {b} bad cols={np.nonzero(bad)[0].tolist()}")
            print("   col :  ||v_j||    max_k|G_jk|  |G_j,n-1|")
            for j in list(np.nonzero(bad)[0]) + [n - 1, n - 2]:
                print(f"   {j:4d}: {norms[j]:.6f}   {off[j]:.4f}      {abs(G[j,n-1]):.4f}")
            j = int(np.nonzero(bad)[0][0])
            v = V[:, j]
            print(f"   col {j}: V-then-Q is {1 if v@Q[:,j]>0 else -1} sign aligned, "
                  f"||v||={np.linalg.norm(v):.4f}")
            # FIX test: replace col j by a properly re-orthogonalised version
            # (Gram-Schmidt against all other columns) and re-evaluate
            W = V.copy()
            for k in range(n):
                if k == j: continue
                W[:, j] -= (W[:, k] @ W[:, j]) * W[:, k]
            W[:, j] /= np.linalg.norm(W[:, j])
            rW = np.abs(W - Q) / (ATOL + RTOL * np.abs(Q))
            print(f"   after GS-fixing col {j} only: badV={int((rW>1.0).sum())} "
                  f"(was {int((rV>1.0).sum())})  orth_defect={orth_defect(W):.3e}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
