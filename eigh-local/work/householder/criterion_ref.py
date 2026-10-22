import numpy as np
import chain_fix as C
import tridiag_ref as T
R = C.mk_R(53)
def solve_ref(A):
    n = A.shape[0]
    d, e, tau, Vh = T.tridiag_ref(A, R)
    ev, Z = C.dsteqr(d, e, R)
    order = sorted(range(n), key=lambda i: ev[i])
    w = np.array([ev[i] for i in order]); V = np.zeros((n, n))
    for col, src in enumerate(order):
        out = [R(Z[i, src]) for i in range(n)]
        for k in range(n - 3, -1, -1):
            bta = tau[k]
            if bta == 0.0: continue
            beg = k + 1
            pr = out[beg]
            for i in range(beg + 1, n): pr = R(pr + R(Vh[k][i] * out[i]))
            pr = R(pr * bta)
            out[beg] = R(out[beg] - pr)
            for i in range(beg + 1, n): out[i] = R(out[i] - R(Vh[k][i] * pr))
        V[:, col] = out
    return w, V
ok_sets = 0; sets = 0; flips = 0; cols = 0; worst = 0.0
for seed in range(200):
    rng = np.random.default_rng(1000 + seed)
    sf = 0
    for n in (8, 15, 16, 24):
        for t in range(3):
            Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
            A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
            A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
            wg, Vg = np.linalg.eigh(A)
            w, V = solve_ref(A)
            worst = max(worst, float(np.abs(w - wg).max()))
            sf += sum(1 for j in range(n) if np.dot(V[:, j], Vg[:, j]) < 0); cols += n
    sets += 1; flips += sf; ok_sets += (sf == 0)
print(f"[tridiag_ref] 零反号组 {ok_sets}/{sets}；总反号 {flips}/{cols}；λ最大差 {worst:.2e}")
