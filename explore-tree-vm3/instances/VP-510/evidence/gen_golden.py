#!/usr/bin/env python3
# VP-510 J1: f32 scipy.lapack.sgels golden generation + single-precision confirmation.
#
# Data construction is identical to /home/wzh/go/cannjudge/lstsq/local/numpy_ref.py
# make_matrix(): A = (Q1 * diag(logspace(0, -log10(cond), n))) @ Q2^T, B ~ N(0,1),
# then everything is cast to float32 (operator input dtype).
#
# Outputs (all under --outdir):
#   data/<name>_<seed>.bin   int32[4] header (m,n,k,batch) then float32
#                            A(batch*m*n row-major) | B(batch*m*k row-major) |
#                            Xgolden(batch*n*k row-major, from sgels)
#   cases.txt                "<name> <m> <n> <k> <batch> <seed> <path>" per line
#   golden.json              per-case metadata + J1 confirmation evidence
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
COND = 1e3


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


def sgels32(A, B):
    """scipy f32 sgels (trans='N'); returns x[:n,:k] float32."""
    x = L.sgels(A, B, trans="N")[1]
    return x


def manual_chain32(A, B):
    """sgeqrf -> sormqr('L','T') -> strtrs('U','N','N'), all float32."""
    a = np.array(A, dtype=np.float32, order="F", copy=True)
    b = np.array(B, dtype=np.float32, order="F", copy=True)
    m, n = a.shape
    qr, tau, _w, info = L.sgeqrf(a)
    if info != 0:
        raise RuntimeError(f"sgeqrf info={info}")
    lw = int(L.sormqr("L", "T", qr, tau, b, -1)[1][0])
    c, _w2, info2 = L.sormqr("L", "T", qr, tau, b, lw)
    if info2 != 0:
        raise RuntimeError(f"sormqr info={info2}")
    r = np.triu(qr[:n, :n]).astype(np.float32)
    rhs = np.ascontiguousarray(c[:n, :]).astype(np.float32)
    x, info3 = L.strtrs(r, rhs, lower=0, trans=0, unitdiag=0)
    if info3 != 0:
        raise RuntimeError(f"strtrs info={info3}")
    return x.astype(np.float32)


def dgels64(A, B):
    """f64 dgels reference (to show f32/f64 golden differ)."""
    x = L.dgels(A.astype(np.float64), B.astype(np.float64), trans="N")[1]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/tmp/vm3-VP-510-data")
    ap.add_argument("--cond", type=float, default=COND)
    args = ap.parse_args()
    cond = args.cond
    out = pathlib.Path(args.outdir)
    (out / "data").mkdir(parents=True, exist_ok=True)

    manifest = {"cond": cond, "seeds": SEEDS, "cases": [], "j1": {}}
    dtype_ok = True
    chain_max_abs = 0.0
    chain_bit_equal = 0
    chain_total = 0
    d64_max_rel = 0.0
    d64_nonbit = 0
    d64_total = 0

    cases_lines = []
    for name, m, n, k, batch in SHAPES:
        for seed in SEEDS:
            A, B = gen_ab(m, n, k, batch, cond, seed)
            X = np.empty((batch, n, k), dtype=np.float32)
            fname = f"{name}_{seed}.bin"
            path = out / "data" / fname
            with open(path, "wb") as f:
                np.array([m, n, k, batch], dtype=np.int32).tofile(f)
                A.tofile(f)
                B.tofile(f)
                # placeholder, rewritten after golden computed (same layout)
                X.tofile(f)
            xmaxdiff_chain = 0.0
            for b in range(batch):
                xg = sgels32(A[b], B[b])
                if xg.dtype != np.float32:
                    dtype_ok = False
                X[b] = xg[:n, :k].astype(np.float32)
                xm = manual_chain32(A[b], B[b])
                d = np.abs(X[b].astype(np.float64) - xm.astype(np.float64))
                xmaxdiff_chain = max(xmaxdiff_chain, float(d.max()))
                chain_max_abs = max(chain_max_abs, xmaxdiff_chain)
                chain_bit_equal += int(np.sum(X[b] == xm))
                chain_total += X[b].size
                xd = dgels64(A[b], B[b])[:n, :k]
                dd = np.abs(X[b].astype(np.float64) - xd)
                rel = float((dd / np.maximum(np.abs(xd), 1e-30)).max())
                d64_max_rel = max(d64_max_rel, rel)
                d64_nonbit += int(np.sum(X[b] != xd.astype(np.float32)))
                d64_total += X[b].size
            # rewrite complete file (header + A + B + golden)
            with open(path, "wb") as f:
                np.array([m, n, k, batch], dtype=np.int32).tofile(f)
                A.tofile(f)
                B.tofile(f)
                X.tofile(f)
            cond_act = float(np.linalg.cond(A[0].astype(np.float64)))
            manifest["cases"].append({
                "name": name, "m": m, "n": n, "k": k, "batch": batch,
                "seed": seed, "n_elems": n * k, "cond_target": cond,
                "cond_actual": cond_act,
                "max_abs_golden": float(np.abs(X).max()),
                "sgels_minus_manual_chain_max_abs": xmaxdiff_chain,
                "bin": str(path),
            })
            cases_lines.append(f"{name} {m} {n} {k} {batch} {seed} {path}")
            print(f"[ok] {name} seed={seed} m={m} n={n} k={k} b={batch} "
                  f"cond={cond_act:.1f} |sgels-manual|max={xmaxdiff_chain:.3e}")

    manifest["j1"] = {
        "scipy_version": __import__("scipy").__version__,
        "numpy_version": np.__version__,
        "sgels_input_dtype": "float32",
        "sgels_output_dtype_float32": dtype_ok,
        "manual_chain": "sgeqrf -> sormqr(L,T) -> strtrs(U,N,N) all float32",
        "manual_chain_max_abs_diff_vs_sgels": chain_max_abs,
        "manual_chain_bitequal_elems": chain_bit_equal,
        "manual_chain_total_elems": chain_total,
        "dgels_f64_vs_sgels32_max_rel": d64_max_rel,
        "dgels_f64_vs_sgels32_nonbitequal_elems": d64_nonbit,
        "dgels_f64_total_elems": d64_total,
        "note": ("scipy.linalg.lapack.sgels is the single-precision LAPACK driver: it "
                 "accepts float32 and returns float32; feeding float64 is silently "
                 "downcast (dgels is a separate wrapper)."),
    }
    (out / "cases.txt").write_text("\n".join(cases_lines) + "\n", encoding="utf-8")
    (out / "golden.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[done] {len(cases_lines)} cases -> {out}")


if __name__ == "__main__":
    main()
