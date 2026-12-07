import numpy as np
rng = np.random.default_rng(0)

# ---------- A. rank-2 identity  HAH = A - q u^T - u q^T ----------
def check_rank2(n=6, dt=np.float64):
    A = rng.standard_normal((n, n)); A = A + A.T
    u = rng.standard_normal(n)
    tau = 2.0 / (u @ u)
    H = np.eye(n) - tau * np.outer(u, u)
    exact = H @ A @ H
    HH = 0.5 * (u @ u)            # their H := 0.5*||u||^2
    p = (A @ u) / HH
    K = (u @ p) / (2 * HH)        # their K
    q = p - K * u
    rank2 = A - np.outer(q, u) - np.outer(u, q)
    # LAPACK DSYTD2 form: x = tau*A*u; w = x - (tau/2)(x.v)v; A -= v w^T + w v^T
    x = tau * (A @ u)
    w = x - 0.5 * tau * (x @ u) * u
    lapack = A - np.outer(u, w) - np.outer(w, u)
    e1 = np.abs(rank2 - exact).max(); e2 = np.abs(lapack - exact).max()
    return e1, e2, np.abs(rank2 - lapack).max()

print("A. rank-2 identity errors (fp64, n=6):", ["%.3e" % v for v in check_rank2()])
print("A. same in fp32:", ["%.3e" % v for v in check_rank2(dt=np.float32)])

# ---------- B. BatchED wilkinson_shift: are BOTH returned shifts eigenvalues? ----------
def batchED_shift(a00, a01, a11, eps=1e-10):
    sigma = (a00 - a11) / 2
    temp = (np.sign(sigma) * a01**2) / (abs(sigma) + np.sqrt(sigma**2 + a01**2) + eps)
    return a00 - temp, a11 - temp

for (a00, a01, a11) in [(4.0, 1.0, 1.0), (3.0, 0.5, 7.0), (2.0, 1.0, 2.0)]:
    mu1, mu2 = batchED_shift(a00, a01, a11)
    ev = np.linalg.eigvalsh(np.array([[a00, a01], [a01, a11]]))
    m, s = (a00 + a11) / 2, np.sqrt(((a00 - a11) / 2) ** 2 + a01**2)
    print(f"B. block=[[{a00},{a01}],[{a01},{a11}]] true_ev={ev} -> batchED mu=({mu1:.6f},{mu2:.6f}) exact m+-s=({m-s:.6f},{m+s:.6f})")

# ---------- C. Givens locality on symmetric tridiagonal: 4x4? ----------
def locality(n=10, i=4):
    d = rng.standard_normal(n); e = rng.standard_normal(n - 1)
    T = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    th = 0.7; c, s_ = np.cos(th), np.sin(th)
    G = np.eye(n); G[i, i] = c; G[i + 1, i + 1] = c; G[i, i + 1] = -s_; G[i + 1, i] = s_
    T2 = G.T @ T @ G
    D = np.abs(T2 - T) > 0
    rows = np.where(D.any(axis=1))[0]; cols = np.where(D.any(axis=0))[0]
    return rows.min(), rows.max(), cols.min(), cols.max()

print("C. Givens(i=4) changes rows", locality()[0], "..", locality()[1], "cols", locality()[2], "..", locality()[3], " (expect i-1..i+2)")

# ---------- D. WY / compact-WY direction rule ----------
def house_vec(x):
    n = len(x); v = x.copy(); s = np.linalg.norm(x)
    v[0] += np.sign(v[0]) * s if v[0] != 0 else s
    beta = -np.sign(v[0]) * s if v[0] != 0 else -s
    v = v / v[0]
    tau = 2.0 / (v @ v)
    return v, tau

n = 8
Xs = [rng.standard_normal(n - i) for i in range(4)]     # 4 reflectors, sizes n,n-1,...
Hs, Vs = [], []
for i, x in enumerate(Xs):
    v, tau = house_vec(x)
    H = np.eye(n)
    idx = slice(i, n)
    H[i:, i:] -= tau * np.outer(v, v)
    Hs.append(H)
    vv = np.zeros(n); vv[idx] = v; Vs.append((vv, tau))

V = np.column_stack([v for v, _ in Vs]); taus = np.array([t for _, t in Vs])
P_true = Hs[0] @ Hs[1] @ Hs[2] @ Hs[3]

def compact_wy(V, taus):
    k = V.shape[1]; T = np.zeros((k, k))
    for j in range(k):
        vj = V[:, j]; T[: j + 1, j] = -taus[j] * (V[:, : j + 1].T @ vj)
        T[j, j] = taus[j]
    return T
T = compact_wy(V, taus)
P_wy = np.eye(n) - V @ T @ V.T
print("D1. compact-WY reconstruction error:", "%.3e" % np.abs(P_wy - P_true).max())

A = rng.standard_normal((n, n))
right_ok = A @ P_true
right_wy = A - ((A @ V) @ T) @ V.T
print("D2. right apply A@P via WY error:", "%.3e" % np.abs(right_wy - right_ok).max(), " (formula: A - ((AV)T)V^T, V in generation order)")

# block decomposition: two blocks of 2, block order reversed -> how big is the error?
b1 = np.eye(n) - V[:, 0:2] @ T[0:2, 0:2] @ V[:, 0:2].T
b2 = np.eye(n) - V[:, 2:4] @ T[2:4, 2:4] @ V[:, 2:4].T
print("D3. blocks forward b1@b2:", "%.3e" % np.abs(b1 @ b2 - P_true).max(),
      " reversed b2@b1:", "%.3e" % np.abs(b2 @ b1 - P_true).max())
