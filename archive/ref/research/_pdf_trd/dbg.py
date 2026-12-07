import numpy as np
rng = np.random.default_rng(3)
n = 6
M = rng.standard_normal((n, n)); M = (M + M.T) / 2

def steps(A0, mode):
    A = A0.astype(np.float64).copy(); Q = np.eye(n)
    for i in range(n - 2):
        x = A[i + 1:, i].copy()
        nx = np.linalg.norm(x)
        if nx == 0: continue
        v = x.copy(); sgn = 1.0 if v[0] >= 0 else -1.0
        v[0] += sgn * nx; beta = -sgn * nx; tau = 2.0 / (v @ v)
        H = np.eye(n); H[i + 1:, i + 1:] -= tau * np.outer(v, v)
        if mode == "rank2":
            xv = tau * (A[i + 1:, i + 1:] @ v)
            w = xv - 0.5 * tau * (xv @ v) * v
            A[i + 1:, i + 1:] -= np.outer(v, w) + np.outer(w, v)
            A[i + 1:, i] = 0; A[i, i + 1:] = 0; A[i, i + 1] = beta; A[i + 1, i] = beta
        else:
            A = H @ A @ H
            A = (A + A.T) / 2
        Q = Q @ H
        err_HAH = np.abs(A - H @ A @ H).max() if False else 0.0
        print(f"step i={i} mode={mode:6s} beta={beta:.4f} max|A-A^T|={np.abs(A-A.T).max():.2e}")
    return A, Q

A1, Q1 = steps(M, "rank2")
A2, Q2 = steps(M, "explicit")
print("max|A_rank2 - A_explicit| =", np.abs(A1 - A2).max())
print("max|Q_rank2 - Q_explicit| =", np.abs(Q1 - Q2).max())
print("backerr rank2   :", np.linalg.norm(Q1.T @ M @ Q1 - A1) / np.linalg.norm(M))
print("check T is tridiag, off-band max:", np.abs(A1 - np.diag(np.diag(A1)) - np.diag(np.diag(A1, 1), 1) - np.diag(np.diag(A1, -1), -1)).max())
