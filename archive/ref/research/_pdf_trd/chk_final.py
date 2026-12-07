import numpy as np
rng = np.random.default_rng(11)

# ---------------- part 1: fp32 vs fp64 accuracy of rank-2 update vs explicit H A H -------------
def tridiag(A0, dt, mode):
    A = A0.astype(dt).copy(); n = A.shape[0]
    Q = np.eye(n, dtype=dt)
    for i in range(n - 2):
        x = A[i + 1:, i].copy()
        nx = dt(np.linalg.norm(x.astype(np.float64)))
        if nx == 0: continue
        v = x.copy(); sgn = dt(1.0) if v[0] >= 0 else dt(-1.0)
        v[0] = v[0] + sgn * nx
        beta = -sgn * nx
        tau = dt(2.0) / (v @ v)
        idx = np.s_[i + 1:, i + 1:]
        H = np.eye(n, dtype=dt); H[idx] -= tau * np.outer(v, v)
        if mode == "rank2":
            xv = tau * (A[idx] @ v)
            w = xv - dt(0.5) * tau * (xv @ v) * v
            A[idx] = A[idx] - np.outer(v, w) - np.outer(w, v)
            A[i + 1:, i] = 0; A[i, i + 1:] = 0
            A[i, i + 1] = beta; A[i + 1, i] = beta
        else:
            A = H @ A @ H
            A = (A + A.T) / dt(2.0)
        Q = Q @ H                                   # <-- right multiply (forward order)
    return A, Q

print("=== part 1: backward error  ||Q^T A Q - T||_F / ||A||_F  ;  ||Q^T Q - I||_F ===")
for n in (32, 64, 128, 256):
    M = rng.standard_normal((n, n)); M = (M + M.T) / 2
    for mode in ("rank2", "explicit"):
        for dt in (np.float32, np.float64):
            T, Q = tridiag(M, dt, mode)
            R = Q.astype(np.float64).T @ M @ Q.astype(np.float64) - T.astype(np.float64)
            be = np.linalg.norm(R) / np.linalg.norm(M)
            ort = np.linalg.norm(Q.astype(np.float64).T @ Q.astype(np.float64) - np.eye(n))
            print(f"  n={n:3d} {mode:9s} {np.dtype(dt).name}: backerr={be:.3e}  ort={ort:.3e}")

# ---------------- part 2: single Wilkinson shift vs "double" (two-shift) pass ----------------
def wilkinson(d, e):
    a, b, c = d[-2], e[-1], d[-1]
    m = (a + c) / 2.0; s = np.hypot((a - c) / 2.0, b)
    return m - np.sign((a - c) / 2.0) * s if (a - c) != 0 else m - s      # eigenvalue nearer to c

def qr_step(T, mu):
    Q, R = np.linalg.qr(T - mu * np.eye(T.shape[0]))
    return R @ Q + mu * np.eye(T.shape[0])

def run(T0, strategy, tol=1e-12, maxsteps=20000):
    T = T0.copy(); n = T.shape[0]
    lo, hi = 0, n - 1            # active block [lo, hi]
    steps = 0; work = 0
    while hi > lo:
        d = np.diag(T); e = np.diag(T, 1)
        # deflate from the top and the bottom of the active block
        moved = True
        while moved and hi > lo:
            moved = False
            if abs(e[hi - 1]) <= tol * (abs(d[hi - 1]) + abs(d[hi])):
                hi -= 1; moved = True
            elif abs(e[lo]) <= tol * (abs(d[lo]) + abs(d[lo + 1])):
                lo += 1; moved = True
        if hi <= lo: break
        m = hi - lo + 1
        sub = T[lo:hi + 1, lo:hi + 1]
        if strategy == "single":
            mu = wilkinson(np.diag(sub), np.diag(sub, 1))
            T[lo:hi + 1, lo:hi + 1] = qr_step(sub, mu)
            steps += 1; work += m
        else:                                    # two shifts, both eigenvalues of trailing 2x2
            a, b, c = sub[-2, -2], sub[-1, -2], sub[-1, -1]
            m0 = (a + c) / 2.0; s0 = np.hypot((a - c) / 2.0, b)
            mu1, mu2 = m0 - s0, m0 + s0
            sub = qr_step(sub, mu2)              # nearer-to-corner eigenvalue first
            T[lo:hi + 1, lo:hi + 1] = qr_step(sub, mu1)
            steps += 2; work += 2 * m
        if steps > maxsteps: break
    return steps, work, np.sort(np.diag(T))

print("\n=== part 2: shifted QR steps to converge (tridiagonal, tol=1e-12 relative) ===")
for n in (32, 64):
    for trial in range(3):
        d = rng.uniform(-2, 2, n); e = rng.uniform(0.3, 1.0, n - 1)
        T0 = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        ref = np.sort(np.linalg.eigvalsh(T0))
        for st in ("single", "double"):
            s, w, ev = run(T0, st)
            print(f"  n={n:3d} trial{trial} {st:6s}: steps={s:5d}  sum(block size)={w:7d}  max|ev-ref|={np.abs(ev-ref).max():.2e}")
