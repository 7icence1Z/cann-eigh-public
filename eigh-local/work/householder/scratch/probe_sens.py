import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack
import chain_fix as C
import exact_variant as X
C.dlartg = X.dlartg_exact
R = C.mk_R(53)
rng = np.random.default_rng(1)
target = {15: 120, 16: 66}
for n in (8, 15, 16, 24):
    for t in range(300):
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        if target.get(n) != t:
            continue
        d, e, tau, Vh = C.tridiag(A, R)
        log = []
        orig = C.dlartg
        def spy(f, g, R_):
            if f != 0 and g != 0:
                log.append((abs(f) / abs(g), abs(g) / max(abs(f), 1e-300), f, g))
            return orig(f, g, R_)
        C.dlartg = spy
        mw, mZ = C.dsteqr(list(d), list(e), R)
        C.dlartg = orig
        print("n", n, "t", t, "dlartg调用", len(log))
        print("  最小 |f|/|g|:", min(x[0] for x in log), "  最小 |g|/|f|:", min(x[1] for x in log))
        print("  min |e| =", float(np.min(np.abs(e))), " min |d_i - d_j| =", float(np.min(np.abs(np.subtract.outer(d, d)[np.triu_indices(n, 1)]))))
        print("  d=", np.round(d, 6))
