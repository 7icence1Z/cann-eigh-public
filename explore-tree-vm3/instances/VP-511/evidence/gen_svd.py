#!/usr/bin/env python3
# VP-511 J1: f32 SVD golden candidates (sgesdd / sgelsd x2-3 rcond / one-sided Jacobi).
#
# Data construction is copied verbatim from VP-510/evidence/gen_golden.py (which is in
# turn identical to cannjudge/lstsq/local/numpy_ref.py::make_matrix):
#   A = (Q1 * diag(logspace(0, -log10(cond), n))) @ Q2^T, B ~ N(0,1), cast to float32.
#
# Outputs (all under --outdir):
#   data/<name>_c<condtag>_<seed>.bin
#       int32[4] header (m,n,k,batch)
#       float32 A(batch*m*n row-major) | B(batch*m*k row-major)
#       then NGOLD blocks of float32 X(batch*n*k row-major), in GOLD_ORDER
#   cases_svd.txt   "<name> <m> <n> <k> <batch> <seed> <cond> <path>" per line
#   golden_svd.json J1 metadata: dtype/info per candidate, sgesdd-vs-sgelsd cross-check,
#                   Jacobi sweep counts, rank/rcond behaviour.
#
# G_qr is NOT stored here: it is the C++ kernel K0 (VP-502 replica), eval'd in compare_svd.cpp.
import argparse
import json
import pathlib

import numpy as np
from scipy.linalg import lapack as L

SHAPES = [
    ("S1_t64", 64, 4, 4, 4),
    ("S2_t512", 128, 16, 2, 16),
    ("S3_t3072", 512, 256, 4, 3),
    ("S4_t45", 45, 5, 3, 3),
    ("S5_t300", 100, 10, 10, 3),
    ("S6_t2400", 256, 20, 10, 12),
]
SEEDS = [1, 20261017, 42]
CONDS = [10.0, 30.0, 100.0, 300.0, 1e3]

GOLD_ORDER = ["G_svd2_neg1", "G_svd2_np", "G_svd_sgesdd", "G_jac", "G_svd2_cut1e3"]
NGOLD = len(GOLD_ORDER)

EPS32 = float(np.finfo(np.float32).eps)


def make_matrix(rng, m, n, cond):
    if n == 1:
        return rng.standard_normal((m, 1))
    q1, _ = np.linalg.qr(rng.standard_normal((m, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0.0, -np.log10(cond), n)
    return (q1 * s) @ q2.T


def gen_ab(m, n, k, batch, cond, seed):
    rng = np.random.default_rng(seed)
    A = np.empty((batch, m, n), dtype=np.float32)
    B = np.empty((batch, m, k), dtype=np.float32)
    for b in range(batch):
        A[b] = make_matrix(rng, m, n, cond).astype(np.float32)
        B[b] = rng.standard_normal((m, k)).astype(np.float32)
    return A, B


# --------------------------------------------------------------------------- sgelsd
def sgelsd32(A, B, cond):
    """scipy f32 sgelsd (SVD-based least squares). cond=-1 -> LAPACK single-precision eps."""
    lw, iw, _ = L.sgelsd_lwork(A.shape[0], A.shape[1], B.shape[1])
    x, s, rank, info = L.sgelsd(A, B, cond=cond, lwork=int(lw), size_iwork=int(iw))
    return x, s, rank, info


# --------------------------------------------------------------------------- sgesdd
def sgesdd32(A, B, rcond):
    """scipy f32 sgesdd (divide & conquer SVD) + explicit pseudo-inverse solve, all f32."""
    u, s, vt, info = L.sgesdd(A, full_matrices=0, compute_uv=1)
    if info != 0:
        raise RuntimeError(f"sgesdd info={info}")
    smax = float(s[0])
    keep = s > np.float32(rcond * smax)
    sinv = np.where(keep, 1.0 / np.where(keep, s, np.float32(1.0)), np.float32(0.0))
    sinv = sinv.astype(np.float32)
    ub = np.dot(u.T, B)                       # (n,k) f32 gemm
    x = np.dot(vt.T, sinv[:, None] * ub)      # (n,k) f32 gemm
    return x.astype(np.float32), s, int(keep.sum()), info


# --------------------------------------------------------------------------- Jacobi
def jacobi_svd32(A, max_sweeps=40):
    """One-sided (Hestenes) Jacobi SVD, float32 arithmetic throughout.

    Returns (V, s, Bf, sweeps, off_last) with A ~= Bf @ V^T, Bf = A @ V (columns orthogonal),
    s = column norms of Bf.  Cyclic sweeps over (p,q); a rotation is applied iff
    |gamma| > eps * sqrt(alpha*beta) (standard relative-coupling test).
    """
    m, n = A.shape
    Bf = np.array(A, dtype=np.float32, order="F", copy=True)
    V = np.eye(n, dtype=np.float32)
    eps = np.float32(EPS32)
    off_last = 0.0
    sweeps = 0
    if n < 2:
        s = np.sqrt(np.sum(Bf * Bf, axis=0)).astype(np.float32)
        return V, s, Bf, 0, 0.0
    for sweep in range(max_sweeps):
        sweeps = sweep + 1
        off = 0.0
        for p in range(n - 1):
            bp = Bf[:, p]
            for q in range(p + 1, n):
                bq = Bf[:, q]
                alpha = float(np.dot(bp, bp))
                beta = float(np.dot(bq, bq))
                gam = float(np.dot(bp, bq))
                if gam == 0.0:
                    continue
                scale = np.sqrt(alpha * beta)
                if scale == 0.0:
                    continue
                tau = abs(gam) / scale
                if tau <= EPS32:
                    continue
                off += tau
                zeta = (beta - alpha) / (2.0 * gam)
                if zeta == 0.0:
                    t = np.float32(1.0)
                else:
                    t = np.float32(np.sign(zeta) / (abs(zeta) + np.sqrt(1.0 + zeta * zeta)))
                c = np.float32(1.0 / np.sqrt(1.0 + float(t) * float(t)))
                s_ = np.float32(float(c) * float(t))
                bp_new = c * bp - s_ * bq
                bq_new = s_ * bp + c * bq
                Bf[:, p] = bp_new
                Bf[:, q] = bq_new
                vp = V[:, p].copy()
                vq = V[:, q].copy()
                V[:, p] = c * vp - s_ * vq
                V[:, q] = s_ * vp + c * vq
        off_last = off
        if off <= n * EPS32:
            break
    s = np.sqrt(np.sum(Bf * Bf, axis=0)).astype(np.float32)
    return V, s, Bf, sweeps, off_last


def jacobi_lstsq32(A, B, rcond):
    V, s, Bf, sweeps, off = jacobi_svd32(A)
    smax = float(s.max())
    keep = s > np.float32(rcond * smax)
    sinv = np.where(keep, 1.0 / np.where(keep, s, np.float32(1.0)), np.float32(0.0))
    sinv = sinv.astype(np.float32)
    bf = np.dot(Bf.T, B)                      # (n,k) = Sigma * (U^T B)
    # A = U S V^T, Bf = U S => x = V S^-1 U^T B = V S^-2 (Bf^T B)
    x = np.dot(V, (sinv * sinv)[:, None] * bf)
    return x.astype(np.float32), s, int(keep.sum()), sweeps, off


def cond_tag(c):
    # must be unique per cond: 10/30/100/300/1000 -> "10"/"30"/"100"/"300"/"1e3"
    return "1e3" if c >= 1000 else f"{c:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/tmp/vm3-VP-511-data")
    args = ap.parse_args()
    out = pathlib.Path(args.outdir)
    (out / "data").mkdir(parents=True, exist_ok=True)

    manifest = {
        "gold_order": GOLD_ORDER,
        "shapes": [{"name": s[0], "m": s[1], "n": s[2], "k": s[3], "batch": s[4]} for s in SHAPES],
        "seeds": SEEDS, "conds": CONDS, "cases": [], "j1": {},
    }
    dtype_ok = {g: True for g in GOLD_ORDER}
    info_bad = []
    # cross-checks
    xcheck = {f"{a}_vs_{b}": {"max_abs": 0.0, "nonbit": 0, "total": 0}
              for a, b in [("G_svd2_neg1", "G_svd2_np"), ("G_svd_sgesdd", "G_svd2_neg1"),
                           ("G_jac", "G_svd_sgesdd")]}
    rank_stats = {g: {"min_rank": 10 ** 9, "max_rank": -1} for g in
                  ["G_svd2_neg1", "G_svd2_np", "G_svd_sgesdd", "G_jac", "G_svd2_cut1e3"]}
    jac_sweeps = []
    rcond_np = None

    cases_lines = []
    for name, m, n, k, batch in SHAPES:
        rcond_np = EPS32 * max(m, n)   # numpy.linalg.lstsq default rcond for f32
        for cond in CONDS:
            for seed in SEEDS:
                A, B = gen_ab(m, n, k, batch, cond, seed)
                Xs = {g: np.empty((batch, n, k), dtype=np.float32) for g in GOLD_ORDER}
                jac_sw = []
                ranks = {g: [] for g in GOLD_ORDER}
                for b in range(batch):
                    x, s, rank, info = sgelsd32(A[b], B[b], -1.0)
                    if x.dtype != np.float32:
                        dtype_ok["G_svd2_neg1"] = False
                    if info != 0:
                        info_bad.append((name, cond, seed, b, "G_svd2_neg1", int(info)))
                    Xs["G_svd2_neg1"][b] = x[:n, :k]
                    ranks["G_svd2_neg1"].append(rank)

                    x, s, rank, info = sgelsd32(A[b], B[b], rcond_np)
                    if x.dtype != np.float32:
                        dtype_ok["G_svd2_np"] = False
                    if info != 0:
                        info_bad.append((name, cond, seed, b, "G_svd2_np", int(info)))
                    Xs["G_svd2_np"][b] = x[:n, :k]
                    ranks["G_svd2_np"].append(rank)

                    x, s, rank, info = sgelsd32(A[b], B[b], 1e-3)
                    if x.dtype != np.float32:
                        dtype_ok["G_svd2_cut1e3"] = False
                    if info != 0:
                        info_bad.append((name, cond, seed, b, "G_svd2_cut1e3", int(info)))
                    Xs["G_svd2_cut1e3"][b] = x[:n, :k]
                    ranks["G_svd2_cut1e3"].append(rank)

                    x, s, rank, info = sgesdd32(A[b], B[b], rcond_np)
                    if x.dtype != np.float32:
                        dtype_ok["G_svd_sgesdd"] = False
                    if info != 0:
                        info_bad.append((name, cond, seed, b, "G_svd_sgesdd", int(info)))
                    Xs["G_svd_sgesdd"][b] = x
                    ranks["G_svd_sgesdd"].append(rank)

                    x, s, rank, sw, off = jacobi_lstsq32(A[b], B[b], rcond_np)
                    if x.dtype != np.float32:
                        dtype_ok["G_jac"] = False
                    Xs["G_jac"][b] = x
                    ranks["G_jac"].append(rank)
                    jac_sw.append(sw)

                for g in GOLD_ORDER:
                    for r in ranks[g]:
                        rank_stats[g]["min_rank"] = min(rank_stats[g]["min_rank"], r)
                        rank_stats[g]["max_rank"] = max(rank_stats[g]["max_rank"], r)

                def xck(a, bb):
                    d = np.abs(Xs[a].astype(np.float64) - Xs[bb].astype(np.float64))
                    rec = xcheck[f"{a}_vs_{bb}"]
                    rec["max_abs"] = max(rec["max_abs"], float(d.max()))
                    rec["nonbit"] += int(np.sum(Xs[a] != Xs[bb]))
                    rec["total"] += Xs[a].size

                xck("G_svd2_neg1", "G_svd2_np")
                xck("G_svd_sgesdd", "G_svd2_neg1")
                xck("G_jac", "G_svd_sgesdd")

                tag = cond_tag(cond)
                fname = f"{name}_c{tag}_{seed}.bin"
                path = out / "data" / fname
                with open(path, "wb") as f:
                    np.array([m, n, k, batch], dtype=np.int32).tofile(f)
                    A.tofile(f)
                    B.tofile(f)
                    for g in GOLD_ORDER:
                        Xs[g].tofile(f)

                cond_act = float(np.linalg.cond(A[0].astype(np.float64)))
                manifest["cases"].append({
                    "name": name, "m": m, "n": n, "k": k, "batch": batch, "seed": seed,
                    "cond_target": cond, "cond_actual": cond_act,
                    "n_elems": int(batch * n * k), "bin": str(path),
                    "jacobi_sweeps": jac_sw,
                    "max_abs_golden": {g: float(np.abs(Xs[g]).max()) for g in GOLD_ORDER},
                })
                cases_lines.append(
                    f"{name} {m} {n} {k} {batch} {seed} {cond:.6g} {path}")
                jac_sweeps.extend(jac_sw)
                print(f"[ok] {name:9s} cond={cond:<6g} seed={seed:<9d} "
                      f"cond_act={cond_act:9.1f} jac_sw={max(jac_sw)} "
                      f"|sgesdd-sgelsd|max={xcheck['G_svd_sgesdd_vs_G_svd2_neg1']['max_abs']:.2e}",
                      flush=True)

    manifest["j1"] = {
        "scipy_version": __import__("scipy").__version__,
        "numpy_version": np.__version__,
        "gold_order": GOLD_ORDER,
        "output_dtype_float32": dtype_ok,
        "info_nonzero": info_bad,
        "rcond_np_formula": "finfo(float32).eps * max(m,n)",
        "rcond_np_by_shape": {s[0]: EPS32 * max(s[1], s[2]) for s in SHAPES},
        "cross_checks": xcheck,
        "rank_stats": rank_stats,
        "jacobi": {
            "algorithm": "one-sided Hestenes, cyclic (p,q) sweeps, float32, rel. coupling test "
                         "|gamma| <= eps*sqrt(alpha*beta), stop when sweep off <= n*eps",
            "max_sweeps_observed": int(max(jac_sweeps)) if jac_sweeps else 0,
            "min_sweeps_observed": int(min(jac_sweeps)) if jac_sweeps else 0,
        },
        "sgesdd_solve": "u,s,vt = sgesdd(A, full_matrices=0); x = vt.T @ (s^-1 * (u.T @ B))",
    }
    (out / "cases_svd.txt").write_text("\n".join(cases_lines) + "\n", encoding="utf-8")
    (out / "golden_svd.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[done] {len(cases_lines)} cases -> {out}")


if __name__ == "__main__":
    main()
