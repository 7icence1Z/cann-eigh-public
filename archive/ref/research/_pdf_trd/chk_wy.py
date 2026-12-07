import numpy as np
rng = np.random.default_rng(1)

def house(x):
    n = len(x); v = x.astype(float).copy()
    s = np.linalg.norm(x)
    v[0] += s if v[0] >= 0 else -s
    v = v / v[0]
    tau = 2.0 / (v @ v)
    return v, tau

def compact_wy(V, taus):
    """Q = I - V T V^T  with V=[v1..vk] in GENERATION order, T upper triangular.
       Recursion: T_j = [[T_{j-1}, -tau_j T_{j-1} (V_{j-1}^T v_j)],[0, tau_j]]"""
    k = V.shape[1]
    T = np.zeros((k, k))
    for j in range(k):
        if j > 0:
            T[:j, j] = -taus[j] * (T[:j, :j] @ (V[:, :j].T @ V[:, j]))
        T[j, j] = taus[j]
    return T

n, k = 10, 5
Hs, Vs, taus = [], [], []
for i in range(k):
    x = rng.standard_normal(n - i)
    v, tau = house(x)
    idx = slice(i, n)
    H = np.eye(n); H[idx, idx] -= tau * np.outer(v, v)
    Hs.append(H)
    vv = np.zeros(n); vv[idx] = v
    Vs.append(vv); taus.append(tau)
V = np.column_stack(Vs); taus = np.array(taus)
P = np.eye(n)
for H in Hs:
    P = P @ H                      # P = H1 H2 ... Hk  (generation order, left to right)
T = compact_wy(V, taus)
Pw = np.eye(n) - V @ T @ V.T
print("WY reconstruction   ||P - (I-VTV^T)||      = %.3e" % np.abs(P - Pw).max())

A = rng.standard_normal((n, n))
print("right apply  ||AP - (A - ((AV)T)V^T)||    = %.3e" % np.abs(A @ P - (A - ((A @ V) @ T) @ V.T)).max())
print("left  apply  ||PA - (A - V(T(V^T A)))||   = %.3e" % np.abs(P @ A - (A - V @ (T @ (V.T @ A)))).max())

# same formula but with V columns REVERSED inside the block (the MR !2341 failure mode)
def rev_apply(A, V, taus, blocksize):
    m = V.shape[1]
    for s in range(0, m, blocksize):
        blk = V[:, s:s + blocksize]; tb = compact_wy(blk, taus[s:s + blocksize])
        A = A - ((A @ blk) @ tb) @ blk.T
    return A

def rev_blocks_apply(A, V, taus, blocksize):
    m = V.shape[1]; starts = list(range(0, m, blocksize))
    for s in reversed(starts):                      # <-- reversed BLOCK order
        blk = V[:, s:s + blocksize]; tb = compact_wy(blk, taus[s:s + blocksize])
        A = A - ((A @ blk) @ tb) @ blk.T
    return A

for nb in (2, 5, 10):
    e_f = np.abs(rev_apply(A, V, taus, nb) - A @ P).max() if nb <= 5 else float('nan')
    e_r = np.abs(rev_blocks_apply(A, V, taus, nb) - A @ P).max()
    print(f"  blocksize={nb:2d}  forward-block-order error={e_f:.3e}   reversed-block-order error={e_r:.3e}")
