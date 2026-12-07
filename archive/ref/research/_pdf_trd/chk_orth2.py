import numpy as np, time

U = float(np.finfo(np.float32).eps)
WALL = 1e-4


def orth(Z):
    Z64 = Z.astype(np.float64); n = Z64.shape[0]
    return float(np.linalg.norm(Z64.T @ Z64 - np.eye(n)))


def recon(A32, Z32, lam):
    A = A32.astype(np.float64); Z = Z32.astype(np.float64); l = lam.astype(np.float64)
    return float(np.linalg.norm((Z * l) @ Z.T - A) / np.linalg.norm(A))


def reflector(A, i):
    x = A[i + 1:, i].copy()
    nx = np.float32(np.linalg.norm(x.astype(np.float64)))
    if nx == 0: return None
    v = x.copy(); sgn = np.float32(1.0) if v[0] >= 0 else np.float32(-1.0)
    v[0] = np.float32(v[0] + sgn * nx); beta = np.float32(-sgn * nx)
    vd = v.astype(np.float64); tau = np.float32(2.0 / (vd @ vd))
    return v, tau, beta


def trd(A0, nb=0):
    A = A0.astype(np.float32).copy(); n = A.shape[0]
    Z = np.eye(n, dtype=np.float32); Vb, Tb = [], []
    for i in range(n - 2):
        r = reflector(A, i)
        if r is None: continue
        v, tau, beta = r
        idx = np.s_[i + 1:, i + 1:]
        xv = tau * (A[idx] @ v)
        w = xv - np.float32(0.5) * tau * np.float32(xv.astype(np.float64) @ v.astype(np.float64)) * v
        A[idx] = A[idx] - np.outer(v, w) - np.outer(w, v)
        A[i + 1:, i] = 0; A[i, i + 1:] = 0; A[i, i + 1] = beta; A[i + 1, i] = beta
        if nb == 0:
            H = np.eye(n, dtype=np.float32); H[idx] -= tau * np.outer(v, v)
            Z = Z @ H
        else:
            vv = np.zeros(n, dtype=np.float32); vv[i + 1:] = v
            Vb.append(vv); Tb.append(tau)
            if len(Vb) == nb or i == n - 3:
                V = np.column_stack(Vb); k = V.shape[1]
                T = np.zeros((k, k), dtype=np.float32)
                for j in range(k):
                    if j > 0: T[:j, j] = -Tb[j] * (T[:j, :j] @ (V[:, :j].T @ V[:, j]))
                    T[j, j] = Tb[j]
                Z = Z - ((Z @ V) @ T) @ V.T
                Vb, Tb = [], []
    return A, Z


def apply_givens(Z, k, seed=1):
    rng = np.random.default_rng(seed); n = Z.shape[0]
    for _ in range(k):
        i = int(rng.integers(0, n - 1)); th = rng.uniform(0, 2 * np.pi)
        c, s = np.float32(np.cos(th)), np.float32(np.sin(th))
        a = Z[:, i].copy(); b = Z[:, i + 1].copy()
        Z[:, i] = c * a - s * b; Z[:, i + 1] = s * a + c * b
    return Z


def jacobi(A0, maxsweep=14, tol=1e-6):
    A = A0.astype(np.float32).copy(); n = A.shape[0]
    V = np.eye(n, dtype=np.float32); hist = {}
    normA = float(np.linalg.norm(A.astype(np.float64)))
    for sw in range(1, maxsweep + 1):
        off = float(np.linalg.norm(np.tril(A, -1).astype(np.float64)))
        if off <= tol * normA:
            hist[sw] = ("conv", off / normA, orth(V), np.diag(A).copy()); break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p, q]
                if apq == 0: continue
                app = A[p, p]; aqq = A[q, q]
                theta = np.float32((aqq - app) / (np.float32(2.0) * apq))
                t = np.float32(1.0 / (abs(theta) + np.sqrt(theta * theta + 1.0)))
                if theta < 0: t = -t
                c = np.float32(1.0 / np.sqrt(t * t + 1.0)); s = t * c
                ap = A[:, p].copy(); aq = A[:, q].copy()          # columns first
                A[:, p] = c * ap - s * aq
                A[:, q] = s * ap + c * aq
                A[p, :] = A[:, p]; A[q, :] = A[:, q]              # restore symmetry
                A[p, p] = app - t * apq; A[q, q] = aqq + t * apq  # exact 2x2 block
                A[p, q] = 0; A[q, p] = 0
                vp = V[:, p].copy(); vq = V[:, q].copy()
                V[:, p] = c * vp - s * vq; V[:, q] = s * vp + c * vq
        hist[sw] = ("sweep", float(np.linalg.norm(np.tril(A, -1).astype(np.float64))) / normA,
                    orth(V), np.diag(A).copy())
    return A, V, hist


# ---- sanity: Jacobi at n=32 against numpy ----
rng = np.random.default_rng(7)
m = rng.standard_normal((32, 32)); m = np.float32((m + m.T) / 2)
Aj, Vj, hj = jacobi(m, maxsweep=20)
lam = np.sort(np.diag(Aj).astype(np.float64))
ref = np.linalg.eigvalsh(m.astype(np.float64))
print("SANITY n=32 jacobi: sweeps=%d  max|lam-ref|=%.3e  orth=%.2e  recon=%.3e" %
      (len(hj), np.abs(lam - ref).max(), orth(Vj), recon(m, Vj, np.diag(Aj))))

print("\n=== per-sweep: offdiag_rel / ||V^TV-I||_F / recon ===")
for n in (128, 200, 256):
    M = rng.standard_normal((n, n)); M = np.float32((M + M.T) / 2)
    t0 = time.time()
    A, V, h = jacobi(M, maxsweep=12)
    nrot = sum(1 for _ in range(0))
    print(f"--- n={n} (wall {WALL:.0e}) ---  [{time.time()-t0:.1f}s]")
    for sw in sorted(h):
        tag, off, o, d = h[sw]
        print(f"   sweep {sw:2d} [{tag:5s}] off/||A||={off:.2e}  orth={o:.2e} ({o/WALL*100:5.1f}% wall)  recon={recon(M,V,d):.2e}")
    print(f"   rotations upper bound = {n*(n-1)//2*len(h)}  (law 9e-8*sqrt(k) = {9e-8*np.sqrt(n*(n-1)//2*len(h)):.2e})")

print("\n=== TRD then QR-stage rotations (k = 1.1 n^2) ===")
for n in (128, 200, 256):
    M = rng.standard_normal((n, n)); M = np.float32((M + M.T) / 2)
    T, Zexp = trd(M, nb=0)
    T2, Zwy = trd(M, nb=16)
    k = int(1.1 * n * n)
    Zexp2 = apply_givens(Zexp.copy(), k)
    Zwy2 = apply_givens(Zwy.copy(), k)
    # end-to-end recon with a numerically good diagonalizer of T (only helps us)
    W = np.linalg.eigh(T.astype(np.float64))[1].astype(np.float32)
    lam = np.linalg.eigh(T.astype(np.float64))[0]
    Qexp = Zexp @ W; Qwy = Zwy @ W
    Qfull = Zexp2 @ W
    print(f"  n={n:3d}: TRD-only orth exp={orth(Zexp):.2e} wy={orth(Zwy):.2e} | +{k} rotations: exp={orth(Zexp2):.2e} wy={orth(Zwy2):.2e}"
          f" | recon(Q=Z*W) exp={recon(M,Qexp,lam):.2e} wy={recon(M,Qwy,lam):.2e} full(+rot)={recon(M,Qfull,lam):.2e}")
