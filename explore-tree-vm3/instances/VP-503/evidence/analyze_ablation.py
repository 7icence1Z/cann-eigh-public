#!/usr/bin/env python3
"""VP-503 ablation analysis: {comp, plain} x {v_hat, dlarfg-tau} against G1 (f64 SVD).

Usage: python3 analyze_ablation.py <raw_xxx.json.ablation.json> [label]
"""
import json
import statistics
import sys

ORDER = ["K0_comp_vhat", "V1_plain_vhat", "V2_comp_tau", "K1_plain_tau"]


def main():
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else path
    with open(path, "r", encoding="utf-8") as f:
        recs = json.load(f)

    out = {"label": label, "n_records": len(recs), "variants": {}, "by_shape": {}}
    for v in ORDER:
        rs = [r for r in recs if r["variant"] == v]
        rel = [r["nk1_rel"] for r in rs]
        mar = [r["nk1_margin"] for r in rs]
        out["variants"][v] = {
            "n": len(rs),
            "rel_mean": statistics.mean(rel),
            "rel_med": statistics.median(rel),
            "rel_max": max(rel),
            "mar_mean": statistics.mean(mar),
            "mar_med": statistics.median(mar),
            "mar_max": max(mar),
            "fail_nk1": sum(1 for m in mar if m > 1.0),
            "match": sum(r["match"] for r in rs),
            "nel": sum(r["n_elems"] for r in rs),
        }
    shapes = []
    for r in recs:
        if r["shape"] not in shapes:
            shapes.append(r["shape"])
    for v in ORDER:
        for s in shapes:
            sub = [r for r in recs if r["variant"] == v and r["shape"] == s]
            if not sub:
                continue
            out["by_shape"].setdefault(s, {})[v] = {
                "rel_med": statistics.median([r["nk1_rel"] for r in sub]),
                "mar_max": max(r["nk1_margin"] for r in sub),
                "fail": sum(1 for r in sub if r["nk1_margin"] > 1.0),
                "n": len(sub),
                "mism": sum(r["n_elems"] - r["match"] for r in sub),
                "nel": sum(r["n_elems"] for r in sub),
            }

    with open(f"ablation_{label}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    L = [f"# VP-503 ablation vs G1 (f64 SVD) — {label}, {len(recs)//4} datasets\n"]
    L.append("| variant | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | "
             "nk1 margin max | nk1 fail (m>1) | mismatch elems / total |")
    L.append("|---|---|---|---|---|---|---|---|")
    for v in ORDER:
        d = out["variants"][v]
        L.append(f"| {v} | {d['rel_mean']:.3e} | {d['rel_med']:.3e} | {d['rel_max']:.3e} | "
                 f"{d['mar_mean']:.3f} | {d['mar_max']:.3f} | {d['fail_nk1']} | "
                 f"{d['nel']-d['match']} / {d['nel']} |")
    L.append("\n## per shape\n")
    L.append("| shape | variant | nk1 rel med | nk1 margin max | nk1 fail | mismatch elems |")
    L.append("|---|---|---|---|---|---|")
    for s in out["by_shape"]:
        for v in ORDER:
            d = out["by_shape"][s][v] if v in out["by_shape"][s] else None
            if d is None:
                continue
            L.append(f"| {s} | {v} | {d['rel_med']:.3e} | {d['mar_max']:.3f} | {d['fail']} | "
                     f"{d['mism']}/{d['nel']} |")
    md = "\n".join(L) + "\n"
    with open(f"ablation_{label}.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
