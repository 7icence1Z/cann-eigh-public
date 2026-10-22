#!/usr/bin/env python3
"""Decisive test of the last-column bug hypothesis.

Reference tridiag:   for k in range(n-2):   -> k = 0 .. n-3   (n-2 Householder steps)
Kernel   M1DTridiag: for (k=0; k+2<n; ++k)  -> k = 0 .. n-3   (n-2 steps)     SAME
Backtransform ref:   for k in range(n-3,-1,-1) -> k = n-3 .. 0                (n-2 steps) SAME
Kernel backtransform: for (k=n-3; k>=0; --k)  -> k = n-3 .. 0                 SAME

So the loop bounds AGREE.  The reference chain runs n-2 Householder steps but
LAPACK DSTEGR/DSYTRD run only n-3?  No: LAPACK DSYTRD runs n-2 steps too, and the
LAST step (k=n-3) has act = n-(k+1) = 2 elements -> a 2x2 Householder.

So: for the LAST Householder (k=n-3), act=2.  Then:
  - v = [1, v1]  (2 elements)
  - beta = 2/||v||^2
  - W[beg][k] = alpha     (beg = n-2)
  - e[n-2] = W[n-1][n-2]  <-- the subdiagonal E[n-2] is READ FROM W[n-1][n-2]

BUT the reflection applied at step k writes into W[beg+i][beg+j] for i,j in [0,act).
With beg=n-2, act=2: it writes W[n-2][n-2], W[n-2][n-1], W[n-1][n-2], W[n-1][n-1].
Then W[beg][k] = W[n-2][n-3] = alpha.
And e[n-2] = W[n-1][n-2]  <-- set by the reflection.

This is the CORE question: does the kernel correctly produce E[n-2]?

In the kernel, `tf_set(t, EB + k + 1, alpha)` writes E[k+1] = E[n-2] = alpha
(the NEW alpha of the LAST step), and then line 2334
`if (n >= 2) tf_set(t, EB + (n - 1), tf_get(t, AB + (n - 1) * n + (n - 2)));`
OVERWRITES E[n-1] (1-based) = E index n-1, i.e. the LAST subdiagonal!

1-based: E(1..n-1).  E(n-1) is the last subdiagonal.  In 0-based that is e[n-2].
Kernel line 2334 writes EB + (n-1) which in 1-based is E(n-1) = e[n-2] in 0-based.
And tf_get(AB + (n-1)*n + (n-2)) = A[n-1][n-2]  (0-based) = W[n-1][n-2].

OK so that is CORRECT and intended. Fine.

So where is the bug?  Test EMPIRICALLY: reproduce the kernel's exact arithmetic in
Python for the failing case and compare column n-1 against golden.
"""
import sys
import numpy as np

sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/work/householder')
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/work/dstedc')
import chain_fix as C
import dstedc_lapack as L


def lcg(seed, count):
    s = seed
    out = []
    for _ in range(count):
        s = (s * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
        out.append(((s >> 33) & 0xFFFFFF) / 16777216.0 - 0.5)
    return out


def build(seed, n, b):
    vals = lcg(seed + 0x1000 * b, n * (n + 1) // 2)
    A = np.zeros((n, n))
    k = 0
    for i in range(n):
        for j in range(i + 1):
            A[i, j] = vals[k]; A[j, i] = vals[k]; k += 1
    return A.astype(np.float32).astype(np.float64)


n = 128
for b in (0, 1, 2, 3):
    A32 = build(101, n, b)
    lam, Q = np.linalg.eigh(A32)
    R = C.mk_R(48)
    d, e, tau, Vh = C.tridiag(A32, R)
    d = [float(x) for x in d]; e = [float(x) for x in e]
    # FULL reference chain: dstedc_tridiag
    w, Z = L.dstedc_tridiag(d, e, R)
    Z = np.array(Z, dtype=float)
    w = np.array([float(x) for x in w])
    # apply backtransform
    V = np.zeros((n, n))
    for col in range(n):
        out = [float(Z[i, col]) for i in range(n)]
        for k in range(n - 3, -1, -1):
            bta = float(tau[k])
            if bta == 0.0:
                continue
            beg = k + 1
            pr = out[beg]
            for i in range(beg + 1, n):
                pr = R(pr + R(float(Vh[k][i]) * out[i]))
            pr = R(pr * bta)
            out[beg] = R(out[beg] - pr)
            for i in range(beg + 1, n):
                out[i] = R(out[i] - R(float(Vh[k][i]) * pr))
        V[:, col] = out
    rV = np.abs(V - np.abs(Q)) / (5e-3 + 5e-3 * np.abs(Q))
    # handle sign
    flips = [j for j in range(n) if V[:, j] @ Q[:, j] < 0]
    Vs = V.copy()
    for j in flips:
        Vs[:, j] = -Vs[:, j]
    rV = np.abs(Vs - Q) / (5e-3 + 5e-3 * np.abs(Q))
    cb = (rV > 1.0).sum(axis=0)
    print(f"batch {b}: pyref ||VtV-I||inf={np.abs(Vs.T@Vs-np.eye(n)).max():.3e} "
          f"badcols={np.nonzero(cb)[0].tolist()} "
          f"coln-1 bad={cb[n-1]} maxr={rV.max():.3e} "
          f"||V[:,n-1]||={np.linalg.norm(Vs[:,n-1]):.6f}")
