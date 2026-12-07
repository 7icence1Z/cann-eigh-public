#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""common.py -- shared kernel for the W571y ACC NUMBERS RECONCILE audit.

Purpose: independently re-implement (numpy/scipy only, no reuse of the audited
code paths for the *maths*) the pieces needed to adjudicate six numeric claims
between our internal documents.

Design rules
------------
* fp32 arithmetic is simulated by rounding every intermediate to np.float32.
  A single numpy expression that keeps `float32` dtype does NOT accumulate in
  fp32 for reductions in all numpy versions, so every reduction that matters
  goes through an explicit fp32 `np.add.reduce`/`np.sum(..., dtype=F32)`.
* The fp64 reference is `scipy.linalg.eigh` (driver 'evd'), exactly as stated
  in the task.  Our pipeline never touches fp64 except for the reference and
  for the deliberately-fp64 "high precision accumulation" variants.
* Spectral families are re-implemented here and then *bit-checked* against
  `ref/tools/sturm_acc/sturm_lib.make_family` (see check_families.py) so that
  numbers are comparable with the audited documents.  Only the generator is
  shared by definition; all judging/orthogonalisation/reference code is ours.

Occupancy convention (the thing being audited)
----------------------------------------------
    occ1 = max_i |lam_i - w_ref_i| / (1e-4 + 1e-4*|w_ref_i|)     <= 1 passes
    occ2 = ||V^T V - I||_F / 1e-4                                <= 1 passes
    occ3 = ||A - V Lam V^T||_F / (1e-4 * ||A||_F)                 <= 1 passes
`occ` is a *ratio to threshold*, never a raw measured value.  Every script
therefore prints the raw measured value AND the occupancy.
"""

import numpy as np
from scipy.linalg import eigh as _eigh64

F32 = np.float32
F64 = np.float64
EPS32 = float(np.finfo(np.float32).eps)      # 1.1920929e-07
EPS64 = float(np.finfo(np.float64).eps)      # 2.2204460e-16

TOL1_ATOL = 1e-4
TOL1_RTOL = 1e-4
TOL2 = 1e-4
TOL3 = 1e-4

PIVOT_BIAS = 1e-20          # same guard the audited pipeline uses (sturm_lib:38)

FAMILIES = ('random', 'cluster', 'tight', 'laplacian', 'scaled')
FAM_ID = {f: i + 1 for i, f in enumerate(FAMILIES)}
FAM_GAP = {'cluster': 2.5e-4, 'tight': 2.5e-6}


# ==========================================================================
# spectral families (bit-identical to sturm_lib.make_family where applicable)
# ==========================================================================
def _rng(family, n, seed):
    return np.random.default_rng(np.random.SeedSequence([FAM_ID[family], n, seed]))


def _orth(rng, n):
    G = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(G)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s


def _from_spectrum(rng, ev):
    n = ev.size
    Q = _orth(rng, n)
    A = (Q * ev) @ Q.T
    return 0.5 * (A + A.T)


def _graph_laplacian(rng, n, avg_deg=3.0):
    L = np.zeros((n, n), dtype=F64)
    edges = set()
    for i in range(n - 1):
        edges.add((i, i + 1))
    target = int(avg_deg * n)
    guard = 0
    while len(edges) < target and guard < 100000:
        guard += 1
        i, j = rng.integers(0, n, 2)
        if i == j:
            continue
        edges.add((int(min(i, j)), int(max(i, j))))
    for i, j in edges:
        L[i, i] += 1.0
        L[j, j] += 1.0
        L[i, j] -= 1.0
        L[j, i] -= 1.0
    return L


def make_family(family, n, seed, gap=None):
    """fp32 judging-style matrix, exactly as sturm_lib.make_family."""
    rng = _rng(family, n, seed)
    if family == 'random':
        G = rng.standard_normal((n, n))
        A = 0.5 * (G + G.T)
        A = A / np.abs(A).sum(axis=1).max()
        A = A / np.abs(np.linalg.eigvalsh(A)).max()
    elif family in ('cluster', 'tight'):
        gap = FAM_GAP[family] if gap is None else float(gap)
        m = (n + 1) // 2
        centers = np.linspace(-1.0, 1.0, m + 2)[1:-1]
        ev = []
        for c in centers:
            ev.append(c - 0.5 * gap)
            ev.append(c + 0.5 * gap)
        A = _from_spectrum(rng, np.array(ev[:n]))
    elif family == 'laplacian':
        A = _graph_laplacian(rng, n)
        A = A / np.abs(np.linalg.eigvalsh(A)).max()
    elif family == 'scaled':
        G = rng.standard_normal((n, n))
        A = 0.5 * (G + G.T)
        A = A / np.abs(np.linalg.eigvalsh(A)).max()
        A = A * 1.0e3
    else:
        raise ValueError('unknown family %r' % (family,))
    return np.ascontiguousarray(A.astype(F32))


def make_dc_scaled(n, seed):
    """The *other* `scaled` in circulation: dc32lib.make_A('scaled').

    A = (B + B^T) * 1e3 with B ~ N(0,1) and NO spectral normalisation, so
    ||A||_2 ~ 1e3 * 2*sqrt(n) instead of exactly 1e3.  This 30x difference in
    ||A|| is one of the two 口径 that must be kept apart in 矛盾 4.
    """
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n))
    A = (B + B.T) * 1e3
    Ai = A.astype(F32)
    Ai = np.tril(Ai) + np.tril(Ai, -1).T
    return np.ascontiguousarray(Ai)


def make_prescribed(n, seed, ev, scale=1.0):
    """fp32 matrix = scale * Q diag(ev) Q^T with the *fp64* ev (then rounded)."""
    rng = np.random.default_rng(np.random.SeedSequence([777, n, seed]))
    A = _from_spectrum(rng, np.asarray(ev, dtype=F64)) * float(scale)
    return np.ascontiguousarray(A.astype(F32))


# ==========================================================================
# fp32 Householder tridiagonalisation  A = Q T Q^T
# ==========================================================================
def householder_tridiag(A, dtype=F32):
    """Returns (d, e, Q) with Q^T A Q = T(d, e).  All arithmetic in `dtype`."""
    dt = np.dtype(dtype).type
    ddt = np.dtype(dtype)
    A = np.array(A, dtype=ddt, copy=True)
    n = A.shape[0]
    d = np.zeros(n, dtype=ddt)
    e = np.zeros(max(n - 1, 0), dtype=ddt)
    vs = []
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for k in range(n - 2):
            d[k] = A[k, k]
            x = A[k + 1:, k].copy()
            nx = dt(np.sqrt(np.sum(x * x, dtype=ddt)))
            if nx == 0:
                e[k] = dt(0.0)
                vs.append(None)
                continue
            alpha = dt(-nx) if x[0] >= 0 else dt(nx)
            v = x.copy()
            v[0] = dt(v[0] - alpha)              # v = x - alpha*e1
            vv = dt(np.sum(v * v, dtype=ddt))
            if vv == 0:
                e[k] = dt(0.0)
                vs.append(None)
                continue
            beta = dt(dt(2.0) / vv)
            A22 = A[k + 1:, k + 1:]              # view: in-place updates
            p = dt(beta) * (A22 @ v)
            w = p - (dt(0.5) * dt(beta) * dt(np.sum(p * v, dtype=ddt))) * v
            A22 -= np.outer(v, w)
            A22 -= np.outer(w, v)
            e[k] = alpha
            vs.append(v)
        if n >= 2:
            d[n - 2] = A[n - 2, n - 2]
            d[n - 1] = A[n - 1, n - 1]
            e[n - 2] = A[n - 1, n - 2]
        # Q = H_0 H_1 ... H_{n-3}: right-multiply in increasing k
        Q = np.eye(n, dtype=ddt)
        for k in range(n - 2):
            v = vs[k]
            if v is None:
                continue
            vv = dt(np.sum(v * v, dtype=ddt))
            if vv == 0:
                continue
            beta = dt(dt(2.0) / vv)
            Qs = Q[:, k + 1:]
            Q[:, k + 1:] = Qs - np.outer(Qs @ v, dt(beta) * v)
    return d, e, Q


def gershgorin(d, e):
    n = d.size
    lo = float(np.min(d - np.concatenate(([0.0], np.abs(e))) - np.concatenate((np.abs(e), [0.0]))))
    hi = float(np.max(d + np.concatenate(([0.0], np.abs(e))) + np.concatenate((np.abs(e), [0.0]))))
    return lo, hi


def t_norm1(d, e):
    """||T||_1 for symmetric tridiagonal (the quantity dstein's ORTOL uses)."""
    n = d.size
    row = np.abs(d).astype(F64).copy()
    row[1:] += np.abs(e).astype(F64)
    row[:-1] += np.abs(e).astype(F64)
    return float(np.max(row))


# ==========================================================================
# fp32 Sturm count + bisection (vectorised over lanes)
# ==========================================================================
def sturm_count(d, e2, sig, bias=PIVOT_BIAS):
    """count(lam) = number of eigenvalues < lam, branchless (sign of pivots)."""
    n = d.size
    m = np.size(sig)
    sig = np.asarray(sig, dtype=F64).reshape(m)
    p = (d[0:1].astype(F64) - sig) - bias
    cnt = (p < 0).astype(np.int64)
    e2d = e2.astype(F64)
    for i in range(1, n):
        p = (d[i].astype(F64) - sig) - e2d[i - 1] / p - bias
        cnt += (p < 0)
    return cnt


def sturm_bisect(d, e, R, glo=None, ghi=None, bias=PIVOT_BIAS):
    """R rounds of bisection per lane (all n lanes in parallel, ascending)."""
    n = d.size
    e2 = (e * e).astype(F64)
    if glo is None or ghi is None:
        glo, ghi = gershgorin(d, e)
    width = float(ghi) - float(glo)
    lo = np.full(n, float(glo)) + width * 1e-9
    hi = np.full(n, float(ghi)) - width * 1e-9
    for _ in range(int(R)):
        mid = 0.5 * (lo + hi)
        cnt = sturm_count(d, e2, mid, bias=bias)
        # count(mid) = #eigenvalues < mid.  mid <= lam_i  <=>  count(mid) <= i
        left = (cnt <= np.arange(n))
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    lam = 0.5 * (lo + hi)
    return lam.astype(F32), lo, hi


# ==========================================================================
# fp32 shifted inverse iteration on the tridiagonal (Thomas), vectorised
# ==========================================================================
def thomas_solve(d, e, sig, B, bias=PIVOT_BIAS, dtype=None):
    """Solve (T - sig I) x = b for every column of B, sig per column (fp32).

    Thomas algorithm: forward sweep with modified pivots (dd) and modified rhs
    (mu), then back substitution.  A forward-only recurrence is NOT enough --
    it solves L and skips the back substitution of U.
    """
    dt = np.dtype(dtype) if dtype is not None else B.dtype
    cast = dt.type
    n = d.size
    m = B.shape[1]
    sig = np.asarray(sig, dtype=dt).reshape(1, m)
    dd = (np.asarray(d, dtype=dt).reshape(n, 1) - sig) - cast(bias)      # (n,m)
    mu = np.empty((max(n - 1, 0), m), dtype=dt)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for i in range(1, n):
            mu[i - 1] = np.asarray(e[i - 1], dtype=dt) / dd[i - 1]
            dd[i] = dd[i] - mu[i - 1] * np.asarray(e[i - 1], dtype=dt)
        y = np.array(B, dtype=dt, copy=True)
        for i in range(1, n):
            y[i] = y[i] - mu[i - 1] * y[i - 1]
        x = y
        x[n - 1] = y[n - 1] / dd[n - 1]
        for i in range(n - 2, -1, -1):
            x[i] = (y[i] - np.asarray(e[i], dtype=dt) * x[i + 1]) / dd[i]
    return x


def normalize_cols(Y):
    dt = Y.dtype
    nrm = np.sqrt(np.sum(Y * Y, axis=0, dtype=dt))
    nrm = np.where(nrm == 0, dt.type(1.0), nrm)
    return Y / nrm


def rayleigh_tri(d, e, Y, dtype=F64):
    """Column-wise Rayleigh quotient y^T T y / y^T y of the tridiagonal T."""
    dt = np.dtype(dtype)
    Yd = Y.astype(dt)
    y2 = Yd * Yd
    num = np.sum(d.astype(dt)[:, None] * y2, axis=0, dtype=dt)
    if e.size:
        num = num + dt.type(2.0) * np.sum(e.astype(dt)[:, None] * Yd[:-1] * Yd[1:],
                                          axis=0, dtype=dt)
    den = np.sum(y2, axis=0, dtype=dt)
    return (num / den)


# ==========================================================================
# Gram-Schmidt variants
# ==========================================================================
def gram_schmidt(Y, passes, dtype=None, norm='pass'):
    """Modified GS over columns, `passes` passes (0 = normalise only).

    norm='pass'  -- the audited pipeline's exact variant (sturm_lib.gram_schmidt):
                    all column norms are restored only at the END of a pass, so
                    the projection coefficients c_j = v_j^T v_i are exact only
                    while the v_j are unit length.  Reproduced verbatim so that
                    numbers are comparable with W571y_STURM_ACCURACY.md.
    norm='col'   -- textbook MGS: renormalise column i immediately after it has
                    been orthogonalised against 0..i-1 (correct for any input
                    conditioning).  This is what a real kernel does.
    """
    dt = np.dtype(dtype) if dtype is not None else Y.dtype
    cast = dt.type
    Y = np.array(Y, dtype=dt, copy=True)
    if passes <= 0:
        return normalize_cols(Y)
    m = Y.shape[1]
    for _ in range(int(passes)):
        Y = normalize_cols(Y)                 # column 0 must be unit length too
        for i in range(1, m):
            c = (Y[:, :i].T @ Y[:, i]).astype(dt)
            Y[:, i] = Y[:, i] - Y[:, :i] @ c
            if norm == 'col':
                nrm = cast(np.sqrt(np.sum(Y[:, i] * Y[:, i], dtype=dt)))
                if nrm != 0:
                    Y[:, i] = Y[:, i] / nrm
        Y = normalize_cols(Y)
    return Y


def local_mgs(Y, lam, ortol, passes=2, dtype=None):
    """LAPACK dstein.f orthogonalisation policy (local, consecutive, 2 passes).

    dstein keeps GPIND = index of the first vector of the current *cluster*;
    before normalising x_J it re-orthogonalises against x_GPIND..x_{J-1} twice.
    A cluster is a maximal run of eigenvalues with consecutive gaps <= ORTOL.
    """
    dt = np.dtype(dtype) if dtype is not None else Y.dtype
    cast = dt.type
    Y = np.array(Y, dtype=dt, copy=True)
    m = Y.shape[1]
    lam = np.asarray(lam, dtype=F64)
    Y = normalize_cols(Y)
    gpind = 0
    for j in range(1, m):
        if abs(lam[j] - lam[j - 1]) > ortol:
            gpind = j
        if gpind == j:
            continue
        for _ in range(int(passes)):
            for i in range(gpind, j):
                c = cast(np.sum(Y[:, i] * Y[:, j], dtype=dt))
                Y[:, j] = Y[:, j] - c * Y[:, i]
        nrm = cast(np.sqrt(np.sum(Y[:, j] * Y[:, j], dtype=dt)))
        if nrm != 0:
            Y[:, j] = Y[:, j] / nrm
    return Y


# ==========================================================================
# judging metrics -- always report raw value AND occupancy
# ==========================================================================
def orth_raw(V):
    Vd = np.asarray(V, dtype=F64)
    n = Vd.shape[0]
    G = Vd.T @ Vd - np.eye(n)
    return float(np.linalg.norm(G, 'fro'))


def occ1_of(A_ref_w, lam):
    w = np.asarray(A_ref_w, dtype=F64)
    lam = np.asarray(lam, dtype=F64)
    if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(w))):
        return float('inf'), float('inf')
    absd = np.abs(lam - w)
    den = TOL1_ATOL + TOL1_RTOL * np.abs(w)
    return float(np.max(absd / den)), float(np.max(absd))


def occ2_of(V):
    raw = orth_raw(V)
    return raw, raw / TOL2


def orth_pair(V):
    """max_{i<j} |v_i^T v_j| -- what the dstein angle bound actually bounds.

    Compare with occ2: the judging criterion ② is a *Frobenius* norm, i.e. it
    sums n(n-1)/2 squares, so a per-pair bound must be ~1e-4/sqrt(n(n-1)/2).
    """
    Vd = np.asarray(V, dtype=F64)
    n = Vd.shape[0]
    G = np.abs(Vd.T @ Vd - np.eye(n))
    np.fill_diagonal(G, 0.0)
    return float(np.max(G))


def occ3_of(A, lam, V):
    A = np.asarray(A, dtype=F64)
    Vd = np.asarray(V, dtype=F64)
    lam = np.asarray(lam, dtype=F64)
    rec = float(np.linalg.norm(A - (Vd * lam) @ Vd.T, 'fro'))
    an = float(np.linalg.norm(A, 'fro'))
    return rec, rec / (TOL3 * an)


def reference(A32):
    """fp64 exact eigenpairs of the fp32 matrix the algorithm actually sees."""
    return _eigh64(np.asarray(A32, dtype=F64), driver='evd')


def reference_pre_round(A64):
    """fp64 exact eigenvalues of the *unrounded* matrix (end-to-end 口径)."""
    w, _ = _eigh64(np.asarray(A64, dtype=F64), driver='evd')
    return w


def make_pairs(n, seed, gap, npair=None, radius=1.0):
    """Symmetric matrix with eigenvalue pairs of spacing `gap` inside [-radius,radius].

    gap is an *absolute* gap and ||A||_2 = radius, so gap/||A||_2 = gap/radius.
    This is the sweep knob for the dstein ORTOL threshold: ORTOL = c*||A||
    catches a pair iff gap <= c*radius.
    """
    assert n % 2 == 0
    m = n // 2
    if npair is None:
        npair = m
    rng = np.random.default_rng(np.random.SeedSequence([4242, n, seed]))
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    centres = np.linspace(-radius, radius, m + 2)[1:-1]
    ev = np.empty(n, dtype=F64)
    for i in range(m):
        if i < npair:
            ev[2 * i] = centres[i] - gap / 2.0
            ev[2 * i + 1] = centres[i] + gap / 2.0
        else:                                  # only npair pairs are tight
            ev[2 * i] = centres[i] - 0.5 * radius / m
            ev[2 * i + 1] = centres[i] + 0.5 * radius / m
    A = (Q * ev) @ Q.T
    A = 0.5 * (A + A.T)
    A32 = A.astype(F32)
    A32 = np.tril(A32) + np.tril(A32, -1).T     # strictly-symmetric legal matrix
    return A32


def stats3(xs):
    a = np.asarray(xs, dtype=F64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float('nan'), float('nan'), float('nan')
    return float(np.min(a)), float(np.median(a)), float(np.max(a))
