#!/usr/bin/env python3
"""VP-503 analysis: aggregate raw_results.json into the J2 match table.

Usage: python3 analyze.py <raw_results.json> [label]
stdlib only (no numpy in this environment).
"""
import json
import statistics
import sys
from collections import defaultdict

TOL = lambda g: 1e-4 + 1e-4 * abs(g)


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def agg(recs, golden):
    rs = [r for r in recs if r["golden"] == golden]
    out = {}
    for ver in ("k0", "k1"):
        rel = [r[ver]["nk1_rel"] for r in rs]
        mar = [r[ver]["nk1_margin"] for r in rs]
        match = sum(r[ver]["match"] for r in rs)
        nel = sum(r["n_elems"] for r in rs)
        n_one = sum(1 for r in rs if r["n_elems"] - r[ver]["match"] == 1)
        n_zero = sum(1 for r in rs if r[ver]["match"] == r["n_elems"])
        out[ver] = dict(
            n=len(rs),
            rel_mean=statistics.mean(rel),
            rel_med=statistics.median(rel),
            rel_max=max(rel),
            mar_mean=statistics.mean(mar),
            mar_med=statistics.median(mar),
            mar_max=max(mar),
            fail_nk1=sum(1 for m in mar if m > 1.0),
            match=match,
            nel=nel,
            ds_total_minus_1=n_one,
            ds_all_match=n_zero,
            mism_elems=nel - match,
        )
    out["k1_better_nk1"] = sum(
        1 for r in rs if r["k1"]["nk1_margin"] < r["k0"]["nk1_margin"])
    out["k0_better_nk1"] = sum(
        1 for r in rs if r["k1"]["nk1_margin"] > r["k0"]["nk1_margin"])
    out["tie_nk1"] = sum(
        1 for r in rs if r["k1"]["nk1_margin"] == r["k0"]["nk1_margin"])
    out["k1_vs_g3_max_rel"] = max(r["k1_vs_g3_max_rel"] for r in rs)
    out["k0_vs_g3_max_rel"] = max(r["k0_vs_g3_max_rel"] for r in rs)
    return out


def main():
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else path
    recs = load(path)
    goldens = ["G1_svd64", "G2_qr64", "G3_f32naive"]
    shapes = []
    for r in recs:
        if r["shape"] not in shapes:
            shapes.append(r["shape"])

    table = {"label": label, "n_records": len(recs), "by_shape": {}, "overall": {}}
    for g in goldens:
        table["overall"][g] = agg(recs, g)
    for s in shapes:
        sub = [r for r in recs if r["shape"] == s]
        table["by_shape"][s] = {
            "note": sub[0]["note"], "m": sub[0]["m"], "n": sub[0]["n"],
            "k": sub[0]["k"], "batch": sub[0]["batch"],
            "goldens": {g: agg(sub, g) for g in goldens},
        }

    with open(f"match_table_{label}.json", "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, sort_keys=False)

    # human-readable markdown
    lines = []
    lines.append(f"# VP-503 match table — {label} ({len(recs)} records)\n")
    for g in goldens:
        o = table["overall"][g]
        lines.append(f"\n## golden = {g}\n")
        lines.append("| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | "
                     "nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | "
                     "match / elems | ds(total-1) | ds(all match) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ver in ("k0", "k1"):
            v = o[ver]
            lines.append(
                f"| {ver} | {v['n']} | {v['rel_mean']:.3e} | {v['rel_med']:.3e} | "
                f"{v['rel_max']:.3e} | {v['mar_mean']:.3f} | {v['mar_med']:.3f} | "
                f"{v['mar_max']:.3f} | {v['fail_nk1']} | {v['match']}/{v['nel']} | "
                f"{v['ds_total_minus_1']} | {v['ds_all_match']} |")
        lines.append(f"\nK1 better at nk-1: {o['k1_better_nk1']} / {o['k0_better_nk1']} "
                     f"(K0 better) / {o['tie_nk1']} tie, out of {o['k0']['n']} datasets.")
        lines.append(f"max_rel vs G3 over all elems: K0={o['k0_vs_g3_max_rel']:.3e} "
                     f"K1={o['k1_vs_g3_max_rel']:.3e}")

    lines.append("\n# Per-shape nk-1 relative error (median over seeds/batches)\n")
    lines.append("| shape | m | n | k | batch | K0 rel(G1) | K1 rel(G1) | K0 rel(G2) | "
                 "K1 rel(G2) | K0 rel(G3) | K1 rel(G3) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in shapes:
        b = table["by_shape"][s]
        gs = b["goldens"]
        lines.append(
            f"| {s} | {b['m']} | {b['n']} | {b['k']} | {b['batch']} | "
            f"{gs['G1_svd64']['k0']['rel_med']:.3e} | {gs['G1_svd64']['k1']['rel_med']:.3e} | "
            f"{gs['G2_qr64']['k0']['rel_med']:.3e} | {gs['G2_qr64']['k1']['rel_med']:.3e} | "
            f"{gs['G3_f32naive']['k0']['rel_med']:.3e} | "
            f"{gs['G3_f32naive']['k1']['rel_med']:.3e} |")

    lines.append("\n# Per-shape nk-1 margin (max over seeds/batches)\n")
    lines.append("| shape | K0 mar(G1) | K1 mar(G1) | K0 mar(G2) | K1 mar(G2) | K0 mar(G3) | "
                 "K1 mar(G3) | K1 better count |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in shapes:
        b = table["by_shape"][s]
        gs = b["goldens"]
        lines.append(
            f"| {s} | {gs['G1_svd64']['k0']['mar_max']:.2f} | "
            f"{gs['G1_svd64']['k1']['mar_max']:.2f} | {gs['G2_qr64']['k0']['mar_max']:.2f} | "
            f"{gs['G2_qr64']['k1']['mar_max']:.2f} | "
            f"{gs['G3_f32naive']['k0']['mar_max']:.2f} | "
            f"{gs['G3_f32naive']['k1']['mar_max']:.2f} | "
            f"{gs['G1_svd64']['k1_better_nk1']}/{gs['G1_svd64']['k0']['n']} |")

    lines.append("\n# Per-shape total match count vs G1 (f64 SVD) and mismatch spread\n")
    lines.append("| shape | K0 match | K1 match | elems | K0 ds(total-1) | K1 ds(total-1) | "
                 "K0 mism elems | K1 mism elems |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in shapes:
        gs = table["by_shape"][s]["goldens"]["G1_svd64"]
        lines.append(
            f"| {s} | {gs['k0']['match']} | {gs['k1']['match']} | {gs['k0']['nel']} | "
            f"{gs['k0']['ds_total_minus_1']} | {gs['k1']['ds_total_minus_1']} | "
            f"{gs['k0']['mism_elems']} | {gs['k1']['mism_elems']} |")

    md = "\n".join(lines) + "\n"
    with open(f"match_table_{label}.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
