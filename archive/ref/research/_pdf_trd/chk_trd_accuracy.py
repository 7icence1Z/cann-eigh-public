import numpy as np
rng = np.random.default_rng(3)

def tridiag_rank2(A0, dt):
    A = A0.astype(dt).copy(); n = A.shape[0]
    Q = np.eye(n, dtype=dt)
    for i in range(n - 2):
        x = A[i + 1:, i].astype(dt)
        nx = dt(np.linalg.norm(x.astype(np.float64)))
        if nx == 0: continue
        v = x.copy()
        sgn = 1.0 if v[0] >= 0 else -1.0
        v[0] = dt(v[0] + sgn * nx)
        beta = dt(-sgn * nx)                               # new off-diagonal entry
        tau = dt(2.0 / float(v @ v))                       # tau = 2/||v||^2
        idx = np.s_[i + 1:, i + 1:]
        # rank-2 update:  x_ := tau*A*v ; w := x_ - tau/2*(x_.v)v ; A -= v w^T + w v^T
        xv = tau * (A[idx] @ v)
        w = xv - dt(0.5) * tau * float(xv @ v) * v
        A[idx] = A[idx] - np.outer(v, w) - np.outer(w, v)
        A[i + 1:, i] = 0
        A[i, i + 1:] = 0
        A[i, i + 1] = beta
        A[i + 1, i] = beta
        # accumulate Q <- Q H  (right multiply, forward generation order)
        qs = np.s_[i + 1:, :]
        Q[qs] = Q[qs] - (tau * v)[:, None] * (v[:, None].T @ Q[qs])
    return A, Q

def tridiag_explicit(A0, dt):
    A = A0.astype(dt).copy(); n = A.shape[0]
    Q = np.eye(n, dtype=dt)
    for i in range(n - 2):
        x = A[i + 1:, i].astype(dt)
        nx = dt(np.linalg.norm(x.astype(np.float64)))
        if nx == 0: continue
        v = x.copy(); v[0] = dt(v[0] + (nx if v[0] >= 0 else -nx))
        tau = dt(2.0 / float(v @ v))
        H = np.eye(n, dtype=dt); H[i + 1:, i + 1:] -= tau * np.outer(v, v)
        A = H @ A @ H                      # explicit, full n x n
        A[np.tril_indices(n, -1)] = A.T[np.tril_indices(n, -1)]
        Q = Q @ H
    return A, Q

def backerr(A0, T, Q, dt):
    A = A0.astype(dt)
    R = Q.T @ A @ Q - T
    A = A.astype(np.float64); R = R.astype(np.float64); Qf = Q.astype(np.float64)
    return (np.linalg.norm(R) / np.linalg.norm(A),
            np.linalg.norm(Qf.T @ Qf - np.eye(A.shape[0])))

for n in (32, 64, 128):
    M = rng.standard_normal((n, n)); M = (M + M.T) / 2
    for name, f in (("rank-2", tridiag_rank2), ("explicit-HAH", tridiag_explicit)):
        for dt in (np.float32, np.float64):
            T, Q = f(M, dt)
            be, ort = backerr(M, T, Q, dt)
            print(f"n={n:3d} {name:12s} {np.dtype(dt).name}: backerr={be:.3e}  ||Q^TQ-I||={ort:.3e}")
