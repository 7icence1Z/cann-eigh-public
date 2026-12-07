#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sturm_lib.py -- fp32 simulation of the B2 eigh pipeline.

Pipeline modelled (mirrors the Ascend 910B cheevj network / our B2 scheme):

    1. Householder tridiagonalization       A = Q T Q^T,  T = (d, e)
    2. Gershgorin interval  [glo, ghi]      (+ 64*eps*scale margin, as in
                                             cheevj_e2e_fixed.hpp:386-409)
    3. Sturm bisection, R fixed rounds      kernel form:
         p_0   = (d_0 - sigma) - 1e-20
         p_i   = (d_i - sigma) - e2_{i-1}/p_{i-1} - 1e-20     e2 = e*e (pre-squared)
         count += bit31(p_i)                                  (IEEE sign bit)
       branch:  count(mid) <= target  ->  lo = mid  else  hi = mid
       lambda = 0.5*(lo + hi)
    4. shifted inverse iteration            sigma = lambda + sgn*(1+|lambda|)*1e-5
       (Thomas / LDL solve of T - sigma I, `iters` passes, optional Rayleigh)
    5. optional Gram-Schmidt               none / 1 pass / 2 passes
    6. Rayleigh quotient                   lambda = y^T T y / y^T y
    7. back transformation                 V = Q Y     (fp32 matmul)

Everything is pure numpy; scipy is used ONLY for the fp64 reference eigh.

Judging metrics (score_mode=1, three criteria):
    occ1 = max_i |lam_i - w_ref_i| / (1e-4 + 1e-4*|w_ref_i|)          <= 1  pass
    occ2 = ||V^T V - I||_F / 1e-4                                      <= 1  pass
    occ3 = ||A - V Lam V^T||_F / (1e-4 * ||A||_F)                       <= 1  pass
(occ > 1 == that criterion fails; "occupancy" = fraction of the budget used)
"""

import numpy as np
from scipy.linalg import eigh as _scipy_eigh

F32 = np.float32
F64 = np.float64
EPS32 = float(np.finfo(np.float32).eps)      # 1.1920929e-07
EPS64 = float(np.finfo(np.float64).eps)
PIVOT_BIAS = 1e-20

TOL1_ATOL = 1e-4
TOL1_RTOL = 1e-4
TOL2 = 1e-4
TOL3 = 1e-4

FAMILIES = ('random', 'cluster', 'tight', 'laplacian', 'scaled')
FAM_ID = {f: i + 1 for i, f in enumerate(FAMILIES)}
FAM_ID['pair'] = len(FAMILIES) + 1

# judge data family gap floors (per task statement)
FAM_GAP = {'cluster': 2.5e-4, 'tight': 2.5e-6}


# --------------------------------------------------------------------------
# data families
# --------------------------------------------------------------------------
def _rng(family, n, seed):
    return np.random.default_rng(np.random.SeedSequence([FAM_ID[family], n, seed]))


def _orth(rng, n):
    G = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(G)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s


def _from_spectrum(rng, ev):
    """Random symmetric matrix with prescribed spectrum."""
    n = ev.size
    Q = _orth(rng, n)
    A = (Q * ev) @ Q.T
    return 0.5 * (A + A.T)


def _laplacian(rng, n, avg_deg=3.0):
    """Connected random graph Laplacian (integer entries -> fp32 exact)."""
    L = np.zeros((n, n), dtype=F64)
    edges = set()
    for i in range(n - 1):                      # path => connected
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
    """Return A32 (fp32 input matrix, C-order) for (family, n, seed).

    `gap` overrides the built-in cluster separation and is mandatory for
    family='pair' (one near-degenerate pair, everything else well separated).
    """
    rng = _rng(family, n, seed)
    if family == 'random':
        G = rng.standard_normal((n, n))
        A = 0.5 * (G + G.T)
        A = A / np.abs(A).sum(axis=1).max()             # roughly O(1)
        A = A / np.abs(np.linalg.eigvalsh(A)).max()     # spectral radius = 1
    elif family == 'pair':
        if gap is None:
            raise ValueError("family='pair' needs gap=")
        ev = np.linspace(-1.0, 1.0, n)
        c = 0.5 * (ev[n // 2 - 1] + ev[n // 2])
        ev[n // 2 - 1] = c - 0.5 * gap
        ev[n // 2] = c + 0.5 * gap
        A = _from_spectrum(rng, ev)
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
        A = _laplacian(rng, n)
        A = A / np.abs(np.linalg.eigvalsh(A)).max()
    elif family == 'scaled':
        G = rng.standard_normal((n, n))
        A = 0.5 * (G + G.T)
        A = A / np.abs(np.linalg.eigvalsh(A)).max()
        A = A * 1.0e3
    else:
        raise ValueError('unknown family %r' % (family,))
    return np.ascontiguousarray(A.astype(F32))


# --------------------------------------------------------------------------
# 1. Householder tridiagonalization (unblocked, fp32 or fp64 arithmetic)
# --------------------------------------------------------------------------
def householder_tridiag(A, dtype=F32):
    """Tridiagonalize symmetric A.  Returns (d, e, Q) with Q^T A Q = T."""
    dt = np.dtype(dtype)
    cast = dt.type
    A = np.array(A, dtype=dt, copy=True)
    n = A.shape[0]
    d = np.zeros(n, dtype=dt)
    e = np.zeros(max(n - 1, 0), dtype=dt)
    vs, betas = [], []
    for k in range(n - 2):
        x = A[k + 1:, k].copy()
        nx = cast(np.sqrt(np.sum(x * x, dtype=dt)))
        if nx == 0:
            d[k] = A[k, k]
            e[k] = cast(0)
            continue
        alpha = cast(-nx) if x[0] >= 0 else cast(nx)
        v = x.copy()
        v[0] = v[0] - alpha
        vtv = np.sum(v * v, dtype=dt)
        if vtv == 0:
            d[k] = A[k, k]
            e[k] = cast(0)
            continue
        beta = cast(2.0) / vtv
        A22 = A[k + 1:, k + 1:]
        p = beta * (A22 @ v)
        K = cast(0.5) * beta * np.sum(v * p, dtype=dt)   # = beta^2 (v'Av)/2
        q = p - K * v
        A22 -= np.outer(v, q) + np.outer(q, v)
        # bookkeeping: column/row k below the diagonal become alpha*e1
        e[k] = alpha
        A[k + 1:, k] = cast(0)
        A[k, k + 1:] = cast(0)
        A[k + 1, k] = alpha
        A[k, k + 1] = alpha
        d[k] = A[k, k]
        vs.append(v)
        betas.append(beta)
    if n >= 2:
        d[n - 2] = A[n - 2, n - 2]
        d[n - 1] = A[n - 1, n - 1]
        e[n - 2] = A[n - 1, n - 2]
    elif n == 1:
        d[0] = A[0, 0]
    # accumulated Q = P_0 P_1 ... P_{n-3}
    Q = np.eye(n, dtype=dt)
    for k in range(len(vs) - 1, -1, -1):
        v = vs[k]
        beta = betas[k]
        w = beta * (v @ Q[k + 1:, :])
        Q[k + 1:, :] = Q[k + 1:, :] - np.outer(v, w)
    return d, e, Q


# --------------------------------------------------------------------------
# 2. Gershgorin interval
# --------------------------------------------------------------------------
def gershgorin(d, e):
    """[glo, ghi] enclosing the spectrum, with a 64*eps*scale safety margin."""
    dt = d.dtype.type
    n = d.size
    if n == 1:
        lo_i = d.copy()
        hi_i = d.copy()
    else:
        r = np.zeros(n, dtype=d.dtype)
        r[:-1] += np.abs(e)
        r[1:] += np.abs(e)
        lo_i = d - r
        hi_i = d + r
    scale = dt(max(abs(float(lo_i.min())), abs(float(hi_i.max())), 1e-30))
    pad = dt(64.0) * dt(EPS32 if d.dtype == F32 else EPS64) * scale
    return dt(lo_i.min() - pad), dt(hi_i.max() + pad)


# --------------------------------------------------------------------------
# 3. Sturm count + bisection (kernel form)
# --------------------------------------------------------------------------
def sturm_count(d, e2, sig, bias=PIVOT_BIAS):
    """count(sigma) = #{(d,e) pivots < 0} for ALL sigmas at once.

    d (n,), e2 (n-1,) pre-squared off-diagonal, sig (m,).  -> int32 (m,)
    """
    dt = d.dtype.type
    n = d.size
    p = (d[0] - sig) - dt(bias)
    cnt = np.signbit(p).astype(np.int32)
    for i in range(1, n):
        q = e2[i - 1] / p
        p = (d[i] - sig) - q
        p = p - dt(bias)
        cnt += np.signbit(p).astype(np.int32)
    return cnt


def sturm_bisect(d, e, R, glo=None, ghi=None, bias=PIVOT_BIAS):
    """R rounds of bisection for all n eigenvalues (lane = eigenvalue index)."""
    dt = d.dtype.type
    n = d.size
    if glo is None or ghi is None:
        glo, ghi = gershgorin(d, e)
    e2 = e * e
    lo = np.full(n, glo, dtype=d.dtype)
    hi = np.full(n, ghi, dtype=d.dtype)
    tgt = np.arange(n, dtype=np.int32)
    for _ in range(int(R)):
        mid = (lo + hi) * dt(0.5)
        cnt = sturm_count(d, e2, mid, bias)
        mask = cnt <= tgt
        lo = np.where(mask, mid, lo)
        hi = np.where(mask, hi, mid)
    lam = ((lo + hi) * dt(0.5)).astype(d.dtype)
    return lam, lo, hi


# --------------------------------------------------------------------------
# 4. shifted inverse iteration (Thomas solve of T - sigma I)
# --------------------------------------------------------------------------
def thomas_solve(d, e, sig, b, bias=PIVOT_BIAS):
    """Solve (T - diag(sig)) y = b for every column; b (n,m), sig (m,)."""
    dt = b.dtype.type
    n, m = b.shape
    dd = d[:, None] - sig[None, :] - dt(bias)          # (n,m)
    mu = np.empty((max(n - 1, 0), m), dtype=b.dtype)
    for i in range(1, n):
        mu[i - 1] = e[i - 1] / dd[i - 1]
        dd[i] = dd[i] - mu[i - 1] * e[i - 1]
    y = b.copy()
    for i in range(1, n):
        y[i] = y[i] - mu[i - 1] * y[i - 1]
    x = y
    x[n - 1] = y[n - 1] / dd[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (y[i] - e[i] * x[i + 1]) / dd[i]
    return x


def rayleigh(d, e, Y):
    """Column-wise Rayleigh quotient y^T T y / y^T y."""
    dt = Y.dtype.type
    y2 = Y * Y
    num = np.sum(d[:, None] * y2, axis=0)
    if e.size:
        num = num + dt(2.0) * np.sum(e[:, None] * Y[:-1] * Y[1:], axis=0)
    den = np.sum(y2, axis=0)
    return (num / den).astype(Y.dtype)


def _normalize_cols(Y):
    nrm = np.sqrt(np.sum(Y * Y, axis=0))
    nrm[nrm == 0] = 1
    return Y / nrm


def gram_schmidt(Y, passes):
    """Modified Gram-Schmidt over columns, `passes` passes (0 = none)."""
    if passes <= 0:
        return _normalize_cols(Y)
    n, m = Y.shape
    for _ in range(int(passes)):
        for i in range(1, m):
            c = Y[:, :i].T @ Y[:, i]
            Y[:, i] = Y[:, i] - Y[:, :i] @ c
        Y = _normalize_cols(Y)
    return Y


# --------------------------------------------------------------------------
# top level: one full solve + judging metrics
# --------------------------------------------------------------------------
def prepare(family, n, seed, gap=None):
    """Build the problem: fp32 input, fp64 reference, both tridiagonalizations."""
    A32 = make_family(family, n, seed, gap=gap)
    A = A32.astype(F64)
    w_ref, V_ref = _scipy_eigh(A, driver='evd')      # ascending, fp64
    d32, e32, Q32 = householder_tridiag(A32, F32)
    d64, e64, Q64 = householder_tridiag(A32, F64)
    return dict(family=family, n=n, seed=seed, A32=A32, A=A,
                w_ref=w_ref, V_ref=V_ref,
                d32=d32, e32=e32, Q32=Q32,
                d64=d64, e64=e64, Q64=Q64)


def _start_matrix(n, dt, kind, rng):
    """Initial block for inverse iteration.

    'rand'    iid normal, one independent column per eigenvalue lane (LAPACK-ish)
    'pos'     the same strictly positive deterministic vector for every lane
    'alt'     +/-1 alternating, deterministic
    'lane'    e_{lane}: a single 1 at row = lane index
    """
    if kind == 'rand':
        return _normalize_cols(rng.standard_normal((n, n)).astype(dt))
    if kind == 'pos':
        v = np.arange(1, n + 1, dtype=dt)
        return _normalize_cols(np.repeat(v[:, None], n, axis=1))
    if kind == 'alt':
        v = np.where(np.arange(n) % 2 == 0, dt(1.0), dt(-1.0)).astype(dt)
        return _normalize_cols(np.repeat(v[:, None], n, axis=1))
    if kind == 'lane':
        return np.eye(n, dtype=dt)
    if kind == 'kernel':
        # exactly the official cheevj_tridiag_inverse.hpp initialisation:
        # all ones, plus a 1 at seedRow = (firstColumn + localColumn) % n
        X = np.ones((n, n), dtype=dt)
        for j in range(n):
            X[(j % n), j] = dt(2.0)
        return _normalize_cols(X)
    if kind == 'kernelhash':
        # the n=2048 variant: deterministic +/-1 hash, dense and lane-distinct
        r = np.arange(n, dtype=np.int64)[:, None]
        c = np.arange(n, dtype=np.int64)[None, :]
        h = (r * np.int64(2654435761)) ^ (c * np.int64(2246822519))
        return _normalize_cols(np.where((h & 1) == 0, dt(1.0), dt(-1.0)).astype(dt))
    raise ValueError('unknown start %r' % (kind,))


def solve(prob, R=15, dtype_solve=F32, dtype_tri=F32, lam_mode='bisect',
          iters=2, shift_rel=1e-5, shift_mode='up', ortho='gs2',
          rayleigh_q=True, seed=0, sort_out=False, repair='none', start='rand',
          clamp=False, rq_after_gs=True, post_gs=0):
    """Run the lambda/vector phase and return (lam, V, info).

    sort_out=True emulates a device-side sort of the (lambda, v) pairs before
    writing them out -- it repairs index/centre mis-assignment but NOT
    collisions (two slots converging onto the same eigenpair).
    repair='count' additionally re-scatters every (lambda, v) pair to slot
    count(lambda) (one extra Sturm pass, branchless); slots that lost a
    collision keep the bisection midpoint.
    start selects the initial vector block, see _start_matrix.
    clamp=True keeps every shift (and every Rayleigh value) inside the
    bisection bracket [lo, hi] -- stops the Rayleigh feedback from
    migrating a lane into a neighbour's basin.
    post_gs=N runs N extra "inverse iteration + orthogonalization" cleanup
    rounds after the first GS pass (each round can only shrink the residual).
    """
    f32 = (np.dtype(dtype_solve) == np.dtype(F32))
    dt = F32 if f32 else F64
    if np.dtype(dtype_tri) == np.dtype(F32):
        d, e, Q = prob['d32'], prob['e32'], prob['Q32']
    else:
        d, e, Q = prob['d64'], prob['e64'], prob['Q64']
    d = d.astype(dt)
    e = e.astype(dt)
    n = d.size

    glo, ghi = gershgorin(d, e)
    width0 = float(ghi) - float(glo)

    # ---- lambda
    if lam_mode == 'exact':                    # "R = infinity" reference shift
        lam_bs = prob['w_ref'].astype(dt)
        lo = hi = lam_bs
    else:
        lam_bs, lo, hi = sturm_bisect(d, e, R, glo, ghi)
    lam = lam_bs.copy()
    if lam_mode == 'exact':
        clamp = False                          # no bracket exists in exact mode

    # ---- inverse iteration
    rng = np.random.default_rng(np.random.SeedSequence([991, prob['n'], prob['seed'], int(seed)]))
    X = _start_matrix(n, dt, start, rng)
    sgn = np.ones(n, dtype=dt)
    if shift_mode == 'alt':
        sgn = np.where(np.arange(n) % 2 == 0, dt(1.0), dt(-1.0)).astype(dt)
    if int(iters) <= 0:                       # bisection only: no vectors at all
        info = dict(width0=width0, lam_bs=lam_bs, lo=lo, hi=hi,
                    bisect_err=float(np.max(np.abs(lam_bs.astype(F64) - prob['w_ref']))))
        return lam, None, info
    for _ in range(int(iters)):
        sig = lam + sgn * (dt(1.0) + np.abs(lam)) * dt(shift_rel)
        if clamp:
            sig = np.clip(sig, lo, hi)
        Y = thomas_solve(d, e, sig, X)
        Y = _normalize_cols(Y)
        if rayleigh_q:
            lam = rayleigh(d, e, Y)
            if clamp:                          # never leave the bracket
                lam = np.clip(lam, lo, hi)
        X = Y

    # ---- orthogonalization
    Y = gram_schmidt(Y, {'none': 0, 'gs1': 1, 'gs2': 2}.get(ortho, 2))
    if rayleigh_q and rq_after_gs:
        # rows of Y stayed orthonormal, so the quotient is legitimate -- but GS
        # does perturb the columns, so re-clamp it when clamping is on.
        lam = rayleigh(d, e, Y)
        if clamp:
            lam = np.clip(lam, lo, hi)

    # ---- optional cleanup rounds: iterate + orthogonalize again
    for _ in range(int(post_gs)):
        sig = lam + sgn * (dt(1.0) + np.abs(lam)) * dt(shift_rel)
        if clamp:
            sig = np.clip(sig, lo, hi)
        Y = _normalize_cols(thomas_solve(d, e, sig, Y))
        if rayleigh_q:
            lam = rayleigh(d, e, Y)
            if clamp:
                lam = np.clip(lam, lo, hi)
        Y = gram_schmidt(Y, {'none': 0, 'gs1': 1, 'gs2': 2}.get(ortho, 2))
        if rayleigh_q and rq_after_gs:
            lam = rayleigh(d, e, Y)
            if clamp:
                lam = np.clip(lam, lo, hi)
        X = Y

    # ---- optional count-guided re-scatter (needs vectors in the T basis)
    if repair == 'count':
        cnt = sturm_count(d, e * e, lam)
        new_lam = lam_bs.copy()
        new_Y = Y.copy()
        seen = np.zeros(n, dtype=bool)
        for i in range(n - 1, -1, -1):
            j = int(cnt[i]) - 1          # count(lam) = #{pivots<0} = i+1 for lam_i
            if 0 <= j < n and not seen[j]:
                new_lam[j] = lam[i]
                new_Y[:, j] = Y[:, i]
                seen[j] = True
        lam = new_lam
        Y = new_Y

    # ---- back transformation (what the kernel writes out: fp32)
    if sort_out:
        order = np.argsort(lam, kind='stable')
        lam = lam[order]
        Y = Y[:, order]
    V = (Q.astype(dt) @ Y).astype(F32)

    info = dict(width0=width0, lam_bs=lam_bs, lo=lo, hi=hi,
                bisect_err=float(np.max(np.abs(lam_bs.astype(F64) - prob['w_ref']))) if n else 0.0)
    return lam, V, info


def occ1(prob, lam):
    """Judge criterion 1 occupancy for a bare eigenvalue vector."""
    w = prob['w_ref']
    lam = np.asarray(lam, dtype=F64)
    return float(np.max(np.abs(lam - w) / (TOL1_ATOL + TOL1_RTOL * np.abs(w))))


def metrics(prob, lam, V):
    """Three judge occupancies for one (lam, V) pair.  V is fp32 as written out.

    A non-finite lambda or V (fp32 divide by zero in the Thomas solve) is
    reported as +inf so that it always counts as a failure.
    """
    A = prob['A']
    w = prob['w_ref']
    lam = np.asarray(lam, dtype=F64)
    if not np.all(np.isfinite(lam)) or not np.all(np.isfinite(np.asarray(V, dtype=F64))):
        return float('inf'), float('inf'), float('inf'), float('inf')
    o1 = occ1(prob, lam)
    Vl = np.asarray(V, dtype=F64)
    occ2 = float(np.linalg.norm(Vl.T @ Vl - np.eye(A.shape[0]), 'fro') / TOL2)
    An = np.linalg.norm(A, 'fro')
    res = A - (Vl * lam) @ Vl.T
    occ3 = float(np.linalg.norm(res, 'fro') / (TOL3 * An))
    rho = float(np.max(np.abs(w))) if w.size else 1.0
    rel_lam = float(np.max(np.abs(lam - w))) / max(rho, 1e-300)
    return o1, occ2, occ3, rel_lam


def dup_count(prob, V):
    """How many output eigenpairs are *duplicates* (collisions).

    Each column of V is matched to the reference eigenvector it resembles most;
    V is a valid basis iff the resulting map is a permutation, so
    0 == every slot owns a distinct eigenvector, k > 0 == k collisions.
    """
    Vl = np.asarray(V, dtype=F64)
    if Vl.ndim != 2:
        return -1
    C = np.abs(prob['V_ref'].T @ Vl)
    best = np.argmax(C, axis=0)
    return int(best.size - np.unique(best).size)


def parsed_list(text, cast=float):
    if text is None:
        return None
    if isinstance(text, (list, tuple)):
        return [cast(t) for t in text]
    return [cast(t) for t in str(text).replace(';', ',').split(',') if t.strip()]
