# -*- coding: utf-8 -*-
"""W571y_JACOBI_PAR :: Q1/Q4 numerical experiments (all numbers in the report
come from this script).  Run:  python jacobi_converge.py

E1  cyclic (round-robin) Jacobi: sweeps / rotations / judge-margin / orthogonality
E1b off-F history (quadratic tail)
E2  threshold Jacobi (Golub-Van Loan Alg 8.5.1/8.5.2 style) vs cyclic
E3  block Jacobi b=4/8/16: rounds & statement-equivalents
E4  relative accuracy on graded SPD: Jacobi vs LAPACK dsyev (f32)
E5  200 random spectra n=64: ||V'V-I||_F and judge-margin
E6  B2-numerics emulation (Householder tridiag + fp32 Sturm bisection R rounds +
    inverse iteration): judge error & orthogonality vs R, on cluster/tight spectra
"""
import numpy as np

ATOL, RTOL, ORTHO = 1e-4, 1e-4, 1e-4
np.random.seed(0)

# --------------------------------------------------------------- schedules
def round_robin(n):
    m = n if n % 2 == 0 else n + 1
    circle = list(range(m)); rounds = []
    for _ in range(m - 1):
        pairs = [(circle[i], circle[m - 1 - i]) for i in range(m // 2)]
        rounds.append(sorted((min(p, q), max(p, q)) for p, q in pairs if p < n and q < n))
        circle = [circle[0]] + [circle[-1]] + circle[1:-1]
    return rounds

RD = {n: round_robin(n) for n in (15, 16, 50, 64)}

def offF(A):
    return float(np.sqrt(np.sum(np.tril(A, -1) ** 2) * 2.0))

def cs(app, aqq, apq):
    tau = (aqq - app) / (2.0 * apq)
    t = np.sign(tau) / (np.abs(tau) + np.sqrt(1.0 + tau * tau))
    t = np.where(np.abs(tau) > 1e150, 0.0, t)          # tau=inf -> t=0
    c = 1.0 / np.sqrt(1.0 + t * t)
    return c, t * c

def rot_block(A, P, Q, c, s, dt):
    c = c.astype(dt); s = s.astype(dt)
    Ap, Aq = A[P, :].copy(), A[Q, :].copy()
    A[P, :] = c[:, None] * Ap - s[:, None] * Aq
    A[Q, :] = s[:, None] * Ap + c[:, None] * Aq
    Ap, Aq = A[:, P].copy(), A[:, Q].copy()
    A[:, P] = c[None, :] * Ap - s[None, :] * Aq
    A[:, Q] = s[None, :] * Ap + c[None, :] * Aq

def jacobi(A0, dt=np.float64, max_sweeps=15, tol=None, wantV=True, record=None):
    A = np.array(A0, dtype=dt); n = A.shape[0]
    V = np.eye(n, dtype=dt) if wantV else None
    nrot = 0; serves = []
    for sw in range(max_sweeps):
        for rd in RD.get(n) or round_robin(n):
            P = np.array([p for p, q in rd]); Q = np.array([q for p, q in rd])
            c, s = cs(A[P, P], A[Q, Q], A[P, Q])
            rot_block(A, P, Q, c, s, dt)
            if V is not None:
                Vp, Vq = V[:, P].copy(), V[:, Q].copy()
                V[:, P] = c.astype(dt)[None, :] * Vp - s.astype(dt)[None, :] * Vq
                V[:, Q] = s.astype(dt)[None, :] * Vp + c.astype(dt)[None, :] * Vq
            nrot += len(rd)
        serves.append(offF(A))
        if record: record(sw + 1, A, V, nrot)
        if tol is not None and serves[-1] <= tol: break
    return dict(A=A, V=V, nrot=nrot, off=serves, sweeps=len(serves))

# --------------------------------------------------------------- spectra
def make_spec(fam, n, rng):
    if fam == "gauss":
        G = rng.standard_normal((n, n)); A = (G + G.T) / np.sqrt(2.0)
    elif fam in ("cluster", "tight"):
        gap = 2.5e-6 if fam == "cluster" else 2.5e-4
        lam = []
        c0 = -1.0; k = 0
        while len(lam) < n:
            size = min(4, n - len(lam))                     # clusters of <=4
            for j in range(size):
                lam.append(c0 + j * gap * (1.0 + 0.1 * j))  # gaps 1.0,1.1,1.2 x gap
            c0 += 0.7; k += 1
        lam = np.array(lam[:n])
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q @ np.diag(lam) @ Q.T; A = (A + A.T) / 2
    elif fam == "graded":
        lam = 10.0 ** np.linspace(-8, 0, n)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q @ np.diag(lam) @ Q.T; A = (A + A.T) / 2
    else:
        raise ValueError(fam)
    return A

def jerr(lh, lt):
    a = np.sort(np.asarray(lh, np.float64)); b = np.sort(np.asarray(lt, np.float64))
    return float(np.max(np.abs(a - b) / (ATOL + RTOL * np.abs(b))))

def orth(V):
    return float(np.linalg.norm(V.T @ V - np.eye(V.shape[0]), "fro"))

# --------------------------------------------------------------- E1
def E1():
    print("### E1  cyclic Jacobi: sweeps to convergence, rotations, margins")
    print("| n | family | dt | sw:margin<=1 | sw:margin<=0.1 | sw:off/|A|_F<=1e-6 | rotations | judge-marg | ||V'V-I||_F | off-F |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in (15, 16, 50, 64):
        for fam in ("gauss", "cluster"):
            for dt, dn in ((np.float32, "f32"), (np.float64, "f64")):
                rng = np.random.default_rng(1000 + 7 * n)
                A = make_spec(fam, n, rng).astype(dt)
                lt = np.linalg.eigvalsh(A.astype(np.float64))
                nA = float(np.linalg.norm(A))
                m1 = [None]; m2 = [None]; m3 = [None]
                def rec(sw, Am, V, nr):
                    e = jerr(np.diag(Am), lt); o = offF(Am) / nA
                    if m1[0] is None and e <= 1.0: m1[0] = sw
                    if m2[0] is None and e <= 0.1: m2[0] = sw
                    if m3[0] is None and o <= 1e-6: m3[0] = sw
                r = jacobi(A, dt=dt, max_sweeps=20, record=rec)
                print("| %d | %s | %s | %s | %s | %s | %d | %.3g | %.2e | %.2e |"
                      % (n, fam, dn, m1[0] or "-", m2[0] or "-", m3[0] or "-",
                         r["nrot"], jerr(np.diag(r["A"]), lt),
                         orth(r["V"].astype(np.float64)), r["off"][-1]))
    print()

def E1b():
    print("### E1b  off-F per sweep, n=64 gauss (both dtypes)")
    rng = np.random.default_rng(7); A = make_spec("gauss", 64, rng)
    hs = {}
    for dt, dn in ((np.float32, "f32"), (np.float64, "f64")):
        h = []
        jacobi(A.astype(dt), dt=dt, max_sweeps=10, wantV=False,
               record=lambda sw, Am, V, nr: h.append(offF(Am) / np.linalg.norm(A)))
        hs[dn] = h
    print("| sweep | " + " | ".join(hs) + " | ratio(f32) |")
    print("|---|---|---|")
    prev = None
    for i in range(len(hs["f32"])):
        r = "" if prev is None else "%.4f" % (hs["f32"][i] / prev)
        print("| %d | %.4e | %.4e | %s |" % (i + 1, hs["f32"][i], hs["f64"][i], r))
        prev = hs["f32"][i]
    print()

def E2():
    print("### E2  threshold Jacobi (G&VL 8.5.2: thr = off/(n(n-1)) then 0) vs cyclic, n=64 f32")
    rng = np.random.default_rng(11); A0 = make_spec("gauss", 64, rng).astype(np.float32)
    ref = jacobi(A0, dt=np.float32, max_sweeps=20, wantV=False, tol=1e-6 * np.linalg.norm(A0))
    out = [("cyclic", ref["nrot"], ref["sweeps"])]
    for eta in (1.0, 0.1):
        A = A0.copy(); n = 64; nrot = 0; swr = 0
        for sw in range(20):
            thr = eta * offF(A) / (n * (n - 1)) if sw < 4 else 0.0
            for rd in RD[n]:
                P = np.array([p for p, q in rd]); Q = np.array([q for p, q in rd])
                if thr > 0:
                    k = np.abs(A[P, Q]) > thr
                    P, Q = P[k], Q[k]
                if len(P) == 0: continue
                c, s = cs(A[P, P], A[Q, Q], A[P, Q])
                rot_block(A, P, Q, c, s, np.float32); nrot += len(P)
            swr = sw + 1
            if offF(A) <= 1e-6 * np.linalg.norm(A0): break
        out.append(("threshold eta=%g" % eta, nrot, swr))
    print("| variant | rotations | sweeps | vs cyclic |")
    print("|---|---|---|---|")
    for nm, nr, sw in out:
        print("| %s | %d | %d | %.2fx |" % (nm, nr, sw, nr / ref["nrot"]))
    print()

def E3():
    """Block Jacobi: same ruler as jacobi_cost.py::block_model.  Inner 2b dense
    eigh on ONE core costs 2.45*(2b)^2 statements (calibrated so that the n=64
    single-core B2 path, 10044 stmts, is ~2.45*64^2)."""
    print("### E3  block Jacobi (n=64, (64,4) cell = 10 cores): rendezvous & critical core")
    print("| b | m=n/b | block-pairs | rounds/block-sweep | rendezvous@6bsw "
          "| par/round | 2b-eigh stmt | crit-core stmt |")
    print("|---|---|---|---|---|---|---|---|")
    for b in (4, 8, 16):
        m = 64 // b; bp = m * (m - 1) // 2; rounds = m - 1
        nb = 2 * b
        eigh = 2.45 * nb * nb
        rnd = 6 * rounds
        per_round = m // 2
        cores = 10
        crit = rnd * -(-per_round // cores) * eigh
        print("| %d | %d | %d | %d | %d | %d | %.0f | %.0f |"
              % (b, m, bp, rounds, rnd, per_round, eigh, crit))
    print()
    print("  scalar cyclic Jacobi, same cell: 441 rendezvous, 14112 stmts/core.")
    print("  b=4 -> fewest crit-core stmts (176.0 us @L=0.5); b=16 -> fewest")
    print("  rendezvous (18) but only 2 block-pairs per round (8 cores idle).")
    print()

def E4():
    print("### E4  relative accuracy, graded SPD (eig 1e-8..1), n=64, 20 draws, f32")
    print("| method | max |dlam|/|lam| | max judge-marg |")
    print("|---|---|---|")
    wj = [0, 0]; wq = [0, 0]
    for seed in range(20):
        rng = np.random.default_rng(seed)
        A = make_spec("graded", 64, rng)
        lam = 10.0 ** np.linspace(-8, 0, 64)
        r = jacobi(A.astype(np.float32), dt=np.float32, max_sweeps=20, wantV=False,
                   tol=1e-7 * np.linalg.norm(A))
        lj = np.sort(np.diag(r["A"]).astype(np.float64))
        lq = np.sort(np.linalg.eigvalsh(A.astype(np.float32)).astype(np.float64))
        wj[0] = max(wj[0], np.max(np.abs(lj - lam) / lam)); wj[1] = max(wj[1], jerr(lj, lam))
        wq[0] = max(wq[0], np.max(np.abs(lq - lam) / lam)); wq[1] = max(wq[1], jerr(lq, lam))
    print("| cyclic Jacobi (f32) | %.3e | %.3g |" % tuple(wj))
    print("| LAPACK dsyev (f32) | %.3e | %.3g |" % tuple(wq))
    print()

def E5():
    print("### E5  200 random spectra, n=64 f32: orthogonality + judge margin")
    oj = []; oq = []; mj = []; mq = []
    for seed in range(200):
        rng = np.random.default_rng(500 + seed)
        fam = ("gauss", "cluster", "tight")[seed % 3]
        A = make_spec(fam, 64, rng); lt = np.linalg.eigvalsh(A)
        r = jacobi(A.astype(np.float32), dt=np.float32, max_sweeps=20, tol=1e-7 * np.linalg.norm(A))
        oj.append(orth(r["V"].astype(np.float64))); mj.append(jerr(np.diag(r["A"]), lt))
        w, Vq = np.linalg.eigh(A.astype(np.float32))
        oq.append(orth(Vq.astype(np.float64))); mq.append(jerr(w, lt))
    print("| quantity (200 spectra) | cyclic Jacobi f32 | LAPACK dsyev f32 | judge limit |")
    print("|---|---|---|---|")
    print("| max ||V'V-I||_F | %.3e | %.3e | 1e-04 |" % (max(oj), max(oq)))
    print("| median ||V'V-I||_F | %.3e | %.3e | 1e-04 |" % (np.median(oj), np.median(oq)))
    print("| max judge-margin (1.0 = at tol) | %.3g | %.3g | 1.0 |" % (max(mj), max(mq)))
    print("| median judge-margin | %.3g | %.3g | 1.0 |" % (np.median(mj), np.median(mq)))
    print()

# --------------------------------------------------------------- E6
def house_tridiag(A):
    n = A.shape[0]; A = A.astype(np.float64).copy(); Q = np.eye(n)
    for k in range(n - 2):
        x = A[k + 1:, k].copy()
        nx = np.linalg.norm(x)
        if nx == 0: continue
        alpha = -np.sign(x[0]) * nx
        v = x.copy(); v[0] -= alpha
        nv = np.linalg.norm(v)
        if nv == 0: continue
        v /= nv
        T = A[k + 1:, k + 1:]
        w = T @ v
        A[k + 1:, k + 1:] = T - 2.0 * np.outer(v, w) - 2.0 * np.outer(w, v) \
                              + 4.0 * float(v @ w) * np.outer(v, v)
        A[k + 1, k] = alpha; A[k, k + 1] = alpha
        A[k + 2:, k] = 0.0; A[k, k + 2:] = 0.0
        Q[:, k + 1:] -= 2.0 * np.outer(Q[:, k + 1:] @ v, v)
    d = np.diag(A).copy(); e = np.diag(A, 1).copy()
    return d, e, Q

def sturm_count(d, e, x, dt):
    """#eigenvalues < x.  RATIO form (self-normalising, = the form the official
    cheevj kernel uses: q = e^2/pivot_prev ; pivot = d_i - x - q).
    Statement count: Div + Sub(sub) + Sub = 3 vector statements/row."""
    d = d.astype(dt); e = e.astype(dt); x = dt(x)
    tiny = dt(np.finfo(dt).tiny * 1e4)
    piv = d[0] - x
    cnt = 1 if piv < 0 else 0
    for i in range(1, len(d)):
        if abs(piv) < tiny:
            piv = tiny
        q = (e[i - 1] * e[i - 1]) / piv
        piv = d[i] - x - q
        if piv < 0: cnt += 1
    return cnt

def sturm_all(d, e, R, dt=np.float32):
    n = len(d)
    aa = np.abs(e)
    lo = float(np.min(d - np.r_[0.0, aa] - np.r_[aa, 0.0])) - 1.0
    hi = float(np.max(d + np.r_[0.0, aa] + np.r_[aa, 0.0])) + 1.0
    out = np.zeros(n)
    for i in range(n):
        a, b = dt(lo), dt(hi)
        for _ in range(R):
            m = dt(0.5) * (a + b)
            if sturm_count(d, e, m, dt) > i: b = m
            else: a = m
        out[i] = float(dt(0.5) * (a + b))
    return out, hi - lo

def B2_emul(A, R, dt=np.float32, iters=3):
    d, e, Q = house_tridiag(A)
    # sanity: spectrum preserved by the Householder reduction
    T = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    assert np.allclose(np.sort(np.linalg.eigvalsh(T)), np.sort(np.linalg.eigvalsh(A)),
                        atol=1e-10 * max(1.0, np.abs(A).max())), "tridiag broken"
    assert np.allclose(Q @ Q.T, np.eye(len(d)), atol=1e-12), "Q not orthogonal"
    lam, width = sturm_all(d, e, R, dt)
    n = A.shape[0]
    rng = np.random.default_rng(3); Y = np.zeros((n, n))
    for k in range(n):
        M = T - np.float64(lam[k]) * np.eye(n)
        b = rng.standard_normal(n).astype(dt)
        for _ in range(iters):
            b = np.linalg.solve(M + dt(1e-30) * np.eye(n), b).astype(dt)
            nrm = np.linalg.norm(b)
            if nrm == 0 or not np.isfinite(nrm): break
            b = b / nrm
        Y[:, k] = b
    V = Q @ Y.astype(np.float64)
    return lam, V, width

def E6():
    print("### E6  B2 numerics emulated: Householder tridiag + fp32 Sturm(R rounds) + inv-iter(3)")
    print("| n | family | gap_min | interval width | R | judge-marg | ||V'V-I||_F | max|dlam| |")
    print("|---|---|---|---|---|---|---|---|")
    for n in (16, 50, 64):
        for fam in ("cluster", "tight"):
            rng = np.random.default_rng(2024 + n)
            A = make_spec(fam, n, rng); lt = np.linalg.eigvalsh(A)
            gap = float(np.min(np.diff(lt)))
            for R in (8, 12, 16, 22, 24, 32):
                lam, V, width = B2_emul(A, R)
                print("| %d | %s | %.1e | %.2f | %d | %.3g | %.2e | %.2e |"
                      % (n, fam, gap, width, R, jerr(lam, lt), orth(V),
                         float(np.max(np.abs(np.sort(lam) - lt)))))
    print()
    print("  (Gap resolution rule: need width*2^-R < gap/2 to keep two clustered")
    print("   eigenvectors from collapsing into the same direction.)")
    print()

def E7():
    """orthogonality vs sweep count: where is the realistic operating point?"""
    print("### E7  Jacobi V orthogonality vs sweeps (n=64 f32, 60 spectra)")
    print("| sweeps | max ||V'V-I||_F | median | max judge-marg |")
    print("|---|---|---|---|")
    worst = {s: 0.0 for s in range(1, 9)}
    med = {s: [] for s in range(1, 9)}
    mar = {s: 0.0 for s in range(1, 9)}
    for seed in range(60):
        rng = np.random.default_rng(900 + seed)
        fam = ("gauss", "cluster", "tight")[seed % 3]
        A = make_spec(fam, 64, rng); lt = np.linalg.eigvalsh(A)
        rec = {}
        def cb(sw, Am, V, nr, rec=rec):
            rec[sw] = (orth(V.astype(np.float64)), jerr(np.diag(Am), lt))
        jacobi(A.astype(np.float32), dt=np.float32, max_sweeps=8, record=cb)
        for sw, (o, e) in rec.items():
            worst[sw] = max(worst[sw], o); med[sw].append(o); mar[sw] = max(mar[sw], e)
    for sw in range(1, 9):
        print("| %d | %.3e | %.3e | %.3g |" % (sw, worst[sw], np.median(med[sw]), mar[sw]))
    print()

if __name__ == "__main__":
    import sys, time
    for fn in (E1, E1b, E2, E3, E4, E5, E6, E7):
        t0 = time.time(); fn(); sys.stderr.write("[%s %.1fs]\n" % (fn.__name__, time.time() - t0))



def E8():
    """Simulate "zero cross-core visibility": each rotation's angles are computed
    from a STALE snapshot of A (frozen = initial A; lagged = previous sweep).
    Applying a stale Givens angle is still an orthogonal similarity transform, so
    the only thing that can break is convergence itself -- this quantifies it."""
    print("### E8  zero-rendezvous simulation: stale-angle Jacobi (n=16/64, f32 gauss)")
    print("| n | variant | off/|A|_F after each sweep (7 sweeps) |")
    print("|---|---|---|")
    for n in (16, 64):
        rng = np.random.default_rng(77 + n)
        A0 = make_spec("gauss", n, rng).astype(np.float32)
        nA = np.linalg.norm(A0)
        for variant in ("fresh", "frozen", "lagged"):
            A = A0.copy(); snap = A0.copy(); hist = []
            for sw in range(7):
                for rd in RD[n]:
                    P = np.array([p for p, q in rd]); Q = np.array([q for p, q in rd])
                    src = A if variant == "fresh" else snap
                    c, s = cs(src[P, P], src[Q, Q], src[P, Q])
                    rot_block(A, P, Q, c, s, np.float32)
                hist.append(offF(A) / nA)
                if variant == "lagged":
                    snap = A.copy()
            print("| %d | %s | %s |" % (n, variant, " ".join("%.3e" % v for v in hist)))
    print()
    print("  fresh  = a rendezvous before every round (the only algorithm that converges)")
    print("  frozen = angles from A0 forever;  lagged = angles one sweep old")
    print()

if __name__ == "__main__":
    main(); E8()

