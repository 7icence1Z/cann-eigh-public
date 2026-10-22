#!/usr/bin/env python3
# VP-511 J3: aggregate compare_svd.json (K0 vs 5 f32 SVD-path candidates) and decide
# whether any candidate reproduces the platform signature:
#   "most shapes -> exactly 1 mismatched element, at index nk-1; S3_t3072 (3072 elems)
#    -> about 30 mismatches".
#
# Two statistics matter and are reported separately:
#   bad_excl_nk1  = mismatches OUTSIDE index (n-1,k-1).  This is the only part that carries
#                   information about the golden's arithmetic path, because V228 writes 0
#                   into (n-1,k-1) unconditionally -> that slot must mismatch whenever the
#                   true value is non-zero, for ANY golden.
#   k0z_*         = K0 with the same "zero the last slot" write applied (V228 replica), which
#                   isolates how much of the platform signature that write alone explains.
#
# Platform targets on non-nk1 elements: 0 for every shape except S3_t3072 (3072-1 = 29).
#
# Usage: analyze_svd.py compare_svd.json [cases_svd.txt] [outdir]
import json
import pathlib
import statistics as st
import sys

import numpy as np

GOLDS = ["G_svd2_neg1", "G_svd2_np", "G_svd_sgesdd", "G_jac", "G_svd2_cut1e3"]
SHAPE_ORDER = ["S1_t64", "S2_t512", "S3_t3072", "S4_t45", "S5_t300", "S6_t2400"]
COND_ORDER = [10.0, 30.0, 100.0, 300.0, 1000.0]

# platform signature, expressed on the only informative channel (non-nk1 mismatches)
NON_NK1_TARGET = {"S3_t3072": 29, "default": 0}


def target_non_nk1(shape):
    return NON_NK1_TARGET.get(shape, NON_NK1_TARGET["default"])


def aggregate(recs):
    out = {}
    n_batches = len(recs)
    n_elems = sum(r["n_elems"] for r in recs)
    for g in GOLDS:
        bads = [r[g]["bad"] for r in recs]
        flat = [(r, bd) for r in recs for bd in r[g]["bad_list"]]
        nk1_bad = sum(1 for r, bd in flat if bd[0] == r["n"] - 1 and bd[1] == r["k"] - 1)
        last_bad = sum(1 for r, bd in flat if bd[0] == r["n"] - 1)
        out[g] = {
            "total_bad": sum(bads),
            "bad_excl_nk1": sum(bads) - nk1_bad,
            "n_batches": n_batches,
            "n_elems": n_elems,
            "bad_per_batch_median": float(st.median(bads)),
            "bad_per_batch_max": max(bads),
            "bad_per_batch": bads,
            "nk1_bad": nk1_bad,
            "lastrow_bad": last_bad,
            "only_nk1_batches": sum(1 for r in recs if r[g]["only_nk1_bad"]),
            "all_lastrow_batches": sum(1 for r in recs if r[g]["all_bads_in_last_row"]),
            "nk1_rel_median": float(st.median([r[g]["nk1_rel"] for r in recs])),
            "nk1_margin_median": float(st.median([r[g]["nk1_margin"] for r in recs])),
            "max_rel_diff": max(r[g]["max_rel_diff"] for r in recs),
            # K0 with V228's "zero the last slot" write
            "k0z_total_bad": sum(r[g]["k0z_bad"] for r in recs),
            "k0z_only_nk1_batches": sum(1 for r in recs if r[g]["k0z_only_nk1_bad"]),
            "k0z_sig_batches": sum(1 for r in recs
                                   if r[g]["k0z_bad"] == 1 and r[g]["k0z_only_nk1_bad"]),
            "n": recs[0]["n"], "k": recs[0]["k"],
        }
    return out


def verdict_non_nk1(shape, agg, slop=2):
    tgt = target_non_nk1(shape)
    got = agg["bad_excl_nk1"]
    return {"target": tgt, "got": got, "ok": abs(got - tgt) <= max(slop, int(0.5 * tgt))}


def read_bin(path):
    with open(path, "rb") as f:
        hdr = np.fromfile(f, dtype=np.int32, count=4)
        m, n, k, batch = (int(x) for x in hdr)
        A = np.fromfile(f, dtype=np.float32, count=batch * m * n).reshape(batch, m, n)
        B = np.fromfile(f, dtype=np.float32, count=batch * m * k).reshape(batch, m, k)
        X = {}
        for g in GOLDS:
            X[g] = np.fromfile(f, dtype=np.float32, count=batch * n * k).reshape(batch, n, k)
    return m, n, k, batch, A, B, X


def cross_compare(cases_path):
    pairs = [("G_svd2_neg1", "G_svd2_np"), ("G_svd_sgesdd", "G_svd2_neg1"),
             ("G_jac", "G_svd_sgesdd"), ("G_svd2_cut1e3", "G_svd2_neg1")]
    acc = {f"{a}|{b}": {"bad": 0, "elems": 0, "max_abs": 0.0} for a, b in pairs}
    for line in pathlib.Path(cases_path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        path = parts[7]
        _, _, _, _, _, _, X = read_bin(path)
        for a, b in pairs:
            g = X[b].astype(np.float64)
            tol = 1e-4 + 1e-4 * np.abs(g)
            d = np.abs(X[a].astype(np.float64) - g)
            key = f"{a}|{b}"
            acc[key]["bad"] += int((d > tol).sum())
            acc[key]["elems"] += d.size
            acc[key]["max_abs"] = max(acc[key]["max_abs"], float(d.max()))
    return acc


def main():
    jpath = sys.argv[1] if len(sys.argv) > 1 else "compare_svd.json"
    cpath = sys.argv[2] if len(sys.argv) > 2 else None
    outdir = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else ".")
    recs = json.loads(pathlib.Path(jpath).read_text())

    groups = {}
    for r in recs:
        groups.setdefault((r["shape"], float(r["cond"])), []).append(r)
    keys = sorted(groups, key=lambda kk: (SHAPE_ORDER.index(kk[0]),
                                          COND_ORDER.index(kk[1]) if kk[1] in COND_ORDER else 99))
    AGG = {kk: aggregate(groups[kk]) for kk in keys}
    VER = {kk: {g: verdict_non_nk1(kk[0], AGG[kk][g]) for g in GOLDS} for kk in keys}

    md = []
    md.append("# VP-511 J2/J3 · K0 (f32 QR) vs f32 SVD-path candidates\n")
    md.append("Tolerance `tol = 1e-4 + 1e-4*|golden|`. Counts (`bad`, `elems`) are summed over 3 seeds "
              "x batch of one shape at one cond, i.e. over 3 cases — divide by 3 for a per-case "
              "number (one S3_t3072 case = 3072 elements). `bad` = mismatched elements; `bad_excl_nk1` excludes "
              "index (n-1,k-1) — the slot V228 overwrites with 0, so a mismatch there is "
              "expected for ANY golden and carries no information about the golden's path.\n")
    md.append("Platform signature targets (non-nk1 channel): 0 for every shape except "
              "S3_t3072, where 3072 total - 1 nk1 = 29.\n")

    for cond in COND_ORDER:
        ks = [kk for kk in keys if kk[1] == cond]
        if not ks:
            continue
        md.append(f"\n## cond = {cond:g}\n")
        md.append("| shape | elems | candidate | bad | bad_excl_nk1 | target | non-nk1 ok | "
                  "nk1 bad | only-nk1 batches | k0z bad (V228 write) | k0z = 1@nk1 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for kk in ks:
            for g in GOLDS:
                a = AGG[kk][g]
                v = VER[kk][g]
                md.append(
                    f"| {kk[0]} | {a['n_elems']} | {g} | {a['total_bad']} | "
                    f"{a['bad_excl_nk1']} | {v['target']} | {'YES' if v['ok'] else 'no'} | "
                    f"{a['nk1_bad']} | {a['only_nk1_batches']}/{a['n_batches']} | "
                    f"{a['k0z_total_bad']} | "
                    f"{a['k0z_sig_batches']}/{a['n_batches']} |")

    md.append("\n## J3 decision table — non-nk1 mismatches per (cond, candidate)\n")
    md.append("| cond | candidate | S1_t64 | S2_t512 | S3_t3072 | S4_t45 | S5_t300 | S6_t2400 | "
              "shapes within target |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    fit = {}
    for cond in COND_ORDER:
        ks = [kk for kk in keys if kk[1] == cond]
        if not ks:
            continue
        for g in GOLDS:
            cells, nok = [], 0
            for kk in ks:
                v = VER[kk][g]
                cells.append(f"{v['got']}/{v['target']}")
                nok += int(v["ok"])
            fit[f"{cond:g}|{g}"] = {"shapes_ok": nok, "n_shapes": len(ks)}
            md.append(f"| {cond:g} | {g} | " + " | ".join(cells) + f" | {nok}/{len(ks)} |")

    cross = cross_compare(cpath) if cpath else {}
    if cross:
        md.append("\n## SVD candidates vs each other (same tolerance; all 90 cases, 95895 elems)\n")
        md.append("| pair (A vs B) | bad | elems | bad fraction | max |A-B| |")
        md.append("|---|---|---|---|---|")
        for k, v in cross.items():
            a, b = k.split("|")
            md.append(f"| {a} vs {b} | {v['bad']} | {v['elems']} | "
                      f"{v['bad']/max(1,v['elems']):.2e} | {v['max_abs']:.3e} |")

    (outdir / "match_table_svd.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    verdict = {
        "gold_order": GOLDS,
        "tolerance": "1e-4 + 1e-4*|golden|",
        "non_nk1_target": {"default": 0, "S3_t3072": 29},
        "per_group": {f"{kk[0]}|{kk[1]:g}": {g: AGG[kk][g] for g in GOLDS} for kk in keys},
        "non_nk1_verdict": {f"{kk[0]}|{kk[1]:g}": {g: VER[kk][g] for g in GOLDS} for kk in keys},
        "fit": fit,
        "cross_candidate": cross,
    }
    (outdir / "analysis_svd.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")

    print("== total bad (nk1 + non-nk1) per (shape, cond) ==")
    print(f"{'shape':10s} {'cond':>5s} " + " ".join(f"{g:>14s}" for g in GOLDS))
    for kk in keys:
        print(f"{kk[0]:10s} {kk[1]:5g} " +
              " ".join(f"{AGG[kk][g]['total_bad']:>14d}" for g in GOLDS))
    print("\n== non-nk1 bad vs target (target: 0, except S3_t3072=29) ==")
    for kk in keys:
        cells = " ".join(f"{AGG[kk][g]['bad_excl_nk1']:>3d}" for g in GOLDS)
        print(f"{kk[0]:10s} {kk[1]:5g} [{cells} ]")
    print("\n== K0z (V228 write) batches that reproduce 'exactly 1 bad @ nk-1' ==")
    for kk in keys:
        cells = " ".join(f"{AGG[kk][g]['k0z_sig_batches']:>2d}/{AGG[kk][g]['n_batches']:<2d}"
                         for g in GOLDS)
        print(f"{kk[0]:10s} {kk[1]:5g} [{cells} ]")
    print("\n== shapes within target per (cond, candidate) ==")
    for cond in COND_ORDER:
        for g in GOLDS:
            kk = f"{cond:g}|{g}"
            if kk in fit:
                print(f"  cond={cond:<6g} {g:15s} {fit[kk]['shapes_ok']}/{fit[kk]['n_shapes']}")
    if cross:
        print("\n== candidates vs each other ==")
        for k, v in cross.items():
            print(f"  {k:32s} bad={v['bad']:6d}/{v['elems']:6d} maxabs={v['max_abs']:.3e}")
    print(f"\n[out] {outdir/'match_table_svd.md'}  {outdir/'analysis_svd.json'}")


if __name__ == "__main__":
    main()
