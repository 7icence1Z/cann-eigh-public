import numpy as np
import scipy.linalg as sla
import chain_fix as C
R = C.mk_R(53)
stats = {'lartg_min_ratio': 1.0, 'lartg_calls': 0, 'dlaev2_calls': 0}
orig_lartg = C.dlartg
def probe_lartg(f, g, R):
    stats['lartg_calls'] += 1
    if f != 0 and g != 0:
        stats['lartg_min_ratio'] = min(stats['lartg_min_ratio'], abs(f) / max(abs(g), 1e-300))
    return orig_lartg(f, g, R)
C.dlartg = probe_lartg
orig_ev2 = C.dlaev2
def probe_ev2(a, b, c, R):
    stats['dlaev2_calls'] += 1
    return orig_ev2(a, b, c, R)
C.dlaev2 = probe_ev2

rng = np.random.default_rng(1)
for n in (8, 15, 16, 24):
    for t in range(300):
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        if n == 24 and t == 78:
            wg, Vg = np.linalg.eigh(A)
            d, e, tau, Vh = C.tridiag(A, R)
            stats.update(lartg_min_ratio=1.0, lartg_calls=0, dlaev2_calls=0)
            mw, mZ = C.dsteqr(d, e, R)
            o = np.argsort(mw); mw = mw[o]; mZ = mZ[:, o]
            wz, Zl = sla.eigh_tridiagonal(np.array(d), np.array(e), lapack_driver='stev')
            flips = [j for j in range(n) if np.dot(mZ[:, j], Zl[:, j]) < 0]
            print("stats", stats)
            print("flipped cols", flips, "their eig", wz[flips])
            print("min |e|", np.min(np.abs(e)), "e small:", np.sort(np.abs(e))[:4])
            print("max |Z_mine - Z_stev| on flipped (after sign align, no)", [float(np.abs(mZ[:, j] + Zl[:, j]).max()) for j in flips])
            print("flipped col component magnitudes at 0:", [float(Zl[0, j]) for j in flips])
            print("eig gap near flipped", [float(np.min(np.abs(wz[j] - np.delete(wz, j)))) for j in flips])
            raise SystemExit
        d = None
