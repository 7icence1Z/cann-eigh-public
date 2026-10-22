import sys
import numpy as np
import scipy.linalg as sla
import chain_fix as C
import exact_variant as X
mode = sys.argv[1]
base = X.dlartg_exact
def dl(f, g, R):
    c, s, r = base(f, g, R)
    if f != 0 and g != 0 and abs(g) < 1e-12 * abs(f):
        if mode == 'zero':
            s = 0.0
        elif mode == 'flip':
            s = -s
    return c, s, r
C.dlartg = dl
R = C.mk_R(53)
rng = np.random.default_rng(1)
for n in (8, 15, 16, 24):
    fz = 0; bad = []
    for t in range(300):
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        wg, Vg = np.linalg.eigh(A)
        w, V = C.solve_full(A, R)
        nf = sum(1 for j in range(n) if np.dot(V[:, j], Vg[:, j]) < 0)
        fz += nf
        if nf: bad.append(t)
    print(f"[{mode}] n={n}: 整链反号 {fz}  出错 {bad[:8]}")
