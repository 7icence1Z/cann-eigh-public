#!/usr/bin/env python3
"""Where does kSturmRound 16->13 actually break?
Fam clu2 (pair gap g) and cluK (K eigenvalues packed in span s)."""
import sys
import numpy as np
import rc

n, batch = 64, 4
e1 = rc.build("B1"); e2 = rc.build("R13")


def cluK(n, seed, K, span):
    rng = np.random.default_rng(seed)
    d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
    pos = int(rng.integers(0, max(1, n - K)))
    c = d[pos]
    d[pos:pos + K] = c + span * np.arange(K) / max(K - 1, 1)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def score(exe, A, uplo, tag):
    W, V, _ = rc.run(exe, A, uplo, 20, tag)
    badV = badL = 0
    cols = []
    for j in range(A.shape[0]):
        wr, vr = rc.ref(A[j], uplo)
        okV, okW, _ = rc.elem_match(V[j], W[j], vr, wr)
        badV += int((~okV).sum()); badL += int((~okW).sum())
        cols.append(sorted(set(np.where(~okV)[1].tolist())))
    D = n * n * A.shape[0]
    return 1.0 - badV / D, badV, badL, cols


def line(tag, g, r1, r2):
    print("%-28s pr_B1=%.6f badV=%-5d badLam=%-3d | pr_R13=%.6f badV=%-5d badLam=%-3d | cols_R13=%s"
          % (tag, r1[0], r1[1], r1[2], r2[0], r2[1], r2[2],
             [c for c in r2[3] if c][:4]), flush=True)


if __name__ == "__main__":
    print("=== clu2 pair, gap sweep (n=64 batch=4, judge tol atol=rtol=1e-4) ===", flush=True)
    for g in [2e-4, 1e-4, 5e-5, 3e-5, 2e-5, 1e-5, 5e-6, 1e-6]:
        for seed in (555, 4242):
            A = rc.batch_of(n, batch, "clu2", seed, g)
            r1 = score(e1, A, 0, "B1"); r2 = score(e2, A, 0, "R13")
            line("clu2 gap=%.0e seed=%d" % (g, seed), g, r1, r2)
    print("=== cluK (K-fold cluster, span s) ===", flush=True)
    for (K, s) in [(10, 1e-4), (10, 1e-3), (10, 1e-5), (4, 1e-4), (16, 1e-3), (8, 3e-4)]:
        for seed in (11, 22):
            A = np.stack([cluK(n, seed * 100 + j, K, s) for j in range(batch)])
            r1 = score(e1, A, 0, "B1"); r2 = score(e2, A, 0, "R13")
            line("cluK K=%d span=%.0e seed=%d" % (K, s, seed), s, r1, r2)
