import numpy as np, time

U = float(np.finfo(np.float32).eps)      # 1.192e-07
print("fp32 eps =", U)
WALL = 1e-4                              # 判据②  ||Q^T Q - I||_F <= 1e-4


def orth(Z):
    Z64 = Z.astype(np.float64); n = Z64.shape[0]
    return float(np.linalg.norm(Z64.T @ Z64 - np.eye(n)))


def recon(A32, Z32, lam):
    A = A32.astype(np.float64); Z = Z32.astype(np.float64); l = lam.astype(np.float64)
    return float(np.linalg.norm((Z * l) @ Z.T - A) / np.linalg.norm(A))


def reflector(A, i, dt=np.float32):
    x = A[i + 1:, i].copy()
    nx = np.float32(np.linalg.norm(x.astype(np.float64)))
    if nx == 0: return None
    v = x.copy()
    sgn = np.float32(1.0) if v[0] >= 0 else np.float32(-1.0)
    v[0] = np.float32(v[0] + sgn * nx)
    beta = np.float32(-sgn * nx)
    vd = v.astype(np.float64)
    tau = np.float32(2.0 / (vd @ vd))
    return v, tau, beta


def trd(A0, mode, nb=16, ckpt=(16, 32, 64, 128, 192, 254)):
    """mode: 'rank2' | 'hah'  (T update form); Z accumulated explicitly by forming H,
       or via compact WY when nb>0."""
    A = A0.astype(np.float32).copy(); n = A.shape[0]
    Z = np.eye(n, dtype=np.float32)
    out = {}
    Vblk, Tblk = [], []
    for i in range(n - 2):
        r = reflector(A, i)
        if r is None: continue
        v, tau, beta = r
        idx = np.s_[i + 1:, i + 1:]
        if mode == "rank2":
            xv = tau * (A[idx] @ v)
            w = xv - np.float32(0.5) * tau * np.float32(xv.astype(np.float64) @ v.astype(np.float64)) * v
            A[idx] = A[idx] - np.outer(v, w) - np.outer(w, v)
        else:
            H = np.eye(n, dtype=np.float32); H[idx] -= tau * np.outer(v, v)
            A = H @ A @ H
            A = np.float32(0.5) * (A + A.T)
        A[i + 1:, i] = 0; A[i, i + 1:] = 0; A[i, i + 1] = beta; A[i + 1, i] = beta
        if nb == 0:
            H = np.eye(n, dtype=np.float32); H[idx] -= tau * np.outer(v, v)
            Z = Z @ H
        else:
            vv = np.zeros(n, dtype=np.float32); vv[i + 1:] = v
            Vblk.append(vv); Tblk.append(tau)
            if len(Vblk) == nb or i == n - 3:
                V = np.column_stack(Vblk); k = V.shape[1]
                T = np.zeros((k, k), dtype=np.float32)
                for j in range(k):
                    if j > 0:
                        T[:j, j] = -Tblk[j] * (T[:j, :j] @ (V[:, :j].T @ V[:, j]))
                    T[j, j] = Tblk[j]
                Z = Z - ((Z @ V) @ T) @ V.T
                Vblk, Tblk = [], []
        if (i + 2) in ckpt:
            out[i + 2] = orth(Z)
    out["final"] = orth(Z)
    return A, Z, out


def givens_growth(n, ks, seed=0):
    rng = np.random.default_rng(seed)
    Z = np.eye(n, dtype=np.float32)
    res = {}; done = 0
    ks = sorted(ks)
    for k in ks:
        while done < k:
            i = rng.integers(0, n - 1)
            th = rng.uniform(0, 2 * np.pi)
            c, s = np.float32(np.cos(th)), np.float32(np.sin(th))
            a = Z[:, i].copy(); b = Z[:, i + 1].copy()
            Z[:, i] = c * a - s * b; Z[:, i + 1] = s * a + c * b
            done += 1
        res[k] = orth(Z)
    return res


def jacobi(A0, maxsweep=14, tol=1e-6):
    A = A0.astype(np.float32).copy(); n = A.shape[0]
    V = np.eye(n, dtype=np.float32); hist = {}
    normA = np.float32(np.linalg.norm(A.astype(np.float64)))
    for sw in range(1, maxsweep + 1):
        off = np.linalg.norm(np.tril(A, -1).astype(np.float64))
        if off <= tol * float(normA): break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p, q]
                if apq == 0: continue
                theta = np.float32((A[q, q] - A[p, p]) / (np.float32(2.0) * apq))
                t = np.float32(1.0 / (abs(theta) + np.sqrt(theta * theta + 1))) if theta != 0 else np.float32(1.0)
                if theta < 0: t = -t
                c = np.float32(1.0 / np.sqrt(t * t + 1)); s = t * c
                app, aqq = A[p, p], A[q, q]
                A[p, p] = app - t * apq; A[q, q] = aqq + t * apq
                A[p, q] = 0; A[q, p] = 0
                ap = A[p, :].copy(); aq = A[q, :].copy()
                A[p, :] = c * ap - s * aq; A[q, :] = s * ap + c * aq
                ap = A[:, p].copy(); aq = A[:, q].copy()
                A[:, p] = c * ap - s * aq; A[:, q] = s * ap + c * aq
                vp = V[:, p].copy(); vq = V[:, q].copy()
                V[:, p] = c * vp - s * vq; V[:, q] = s * vp + c * vq
        hist[sw] = orth(V)
    return A, V, hist


rng = np.random.default_rng(42)
for n in (128, 200, 256):
    M = rng.standard_normal((n, n)); M = np.float32((M + M.T) / 2)
    print(f"\n================ n = {n}   (wall = {WALL:.0e}, u = {U:.2e}, budget/u = {WALL/U:.0f}) ================")

    t0 = time.time()
    for mode in ("rank2", "hah"):
        T, Z, hist = trd(M, mode, nb=0)
        print(f"  TRD explicit-Z, T-update={mode:6s}: " + "  ".join(f"k={k}:{v:.2e}" for k, v in hist.items()), f" [{time.time()-t0:.1f}s]")
    for nb in (16, 32):
        T, Z, hist = trd(M, "rank2", nb=nb)
        print(f"  TRD compact-WY nb={nb:2d}     : " + "  ".join(f"k={k}:{v:.2e}" for k, v in hist.items()), f" [{time.time()-t0:.1f}s]")

    print("  Givens accumulation growth (Z <- Z*G, 2 columns each):")
    g = givens_growth(n, [int(1e3), int(3.2e3), int(1e4), int(3.2e4), int(1e5), int(2e5)])
    for k, v in g.items():
        print(f"      k={k:7d}  ||Q^TQ-I||_F = {v:.2e}   (={v/U:.0f}u, v/sqrt(k)={v/np.sqrt(k):.2e}, v/k={v/k:.2e})")

    t0 = time.time()
    Aj, Vj, hj = jacobi(M)
    print(f"  Jacobi: sweeps={list(hj.keys())[-1]}  orth per sweep: " + "  ".join(f"{k}:{v:.2e}" for k, v in list(hj.items())[:3]) +
          f" ... final={hj[list(hj.keys())[-1]]:.2e}  recon={recon(M, Vj, np.diag(Aj)):.2e}  [{time.time()-t0:.1f}s]")

    Tf, Zf, _ = trd(M, "rank2", nb=0)
    lam = np.diag(Tf).copy()
    print(f"  TRD-only final: orth={orth(Zf):.2e} (={orth(Zf)/WALL*100:.0f}% of wall)   recon(T only)={recon(M, Zf, lam):.2e}")
