#!/usr/bin/env python3
"""Round-11 probe: measure column norms / orthogonality / residual of kernel Q output."""
import sys

import numpy as np


def main(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        cn = np.linalg.norm(V, axis=0)  # column norms
        dev = np.abs(cn - 1.0)
        G = V.T @ V
        off = np.abs(G - np.eye(n)).max()
        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))
        res = np.linalg.norm(A @ V - V * w[None, :], axis=0)
        mism = ~np.isclose(V, Q, rtol=5e-3, atol=5e-3)
        print(
            f"n={n} b={b}: max|colnorm-1|={dev.max():.3e} (argmax j={int(dev.argmax())}) "
            f"max_j colnorm={cn.max():.6f} min={cn.min():.6f} "
            f"|offdiag(QtQ)|max={off:.3e} max_resid={res.max():.3e} "
            f"over_1e-6={(dev > 1e-6).sum()}/{n} over_5e-5={(dev > 5e-5).sum()}/{n} "
            f"pr={1 - mism.sum() / (n * n):.6f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
