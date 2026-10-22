#!/usr/bin/env python3
# VP-510 J2/J3 analysis: aggregate compare.json (K0/K1/K2 vs f32 sgels golden) into
# per-shape tables and print the J3 verdict inputs.
import argparse
import json
import pathlib
import statistics

VARIANTS = ["K0", "K1", "K2", "K1b", "K1c"]


def load(path):
    rows = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return rows


def summarize(rows, cond):
    by_shape = {}
    for r in rows:
        s = by_shape.setdefault(r["shape"], {
            "m": r["m"], "n": r["n"], "k": r["k"], "batch": r["batch"],
            "batches": 0, "elems": 0,
            **{v: {"bad": 0, "elems": 0, "nk1_margin": [], "max_abs_diff": 0.0,
                   "only_nk1": 0, "all_last_row": 0, "bad_hist": {}} for v in VARIANTS},
        })
        s["batches"] += 1
        s["elems"] += r["n_elems"]
        for v in VARIANTS:
            d = r[v]
            s[v]["bad"] += d["bad"]
            s[v]["elems"] += r["n_elems"]
            s[v]["nk1_margin"].append(d["nk1_margin"])
            s[v]["max_abs_diff"] = max(s[v]["max_abs_diff"], d["max_abs_diff"])
            if d["only_nk1_bad"]:
                s[v]["only_nk1"] += 1
            if d["all_bads_in_last_row"] and d["bad"] > 0:
                s[v]["all_last_row"] += 1
            for bd in d["bad_list"]:
                mg = bd[2]
                key = ">10" if mg > 10 else (">3" if mg > 3 else "<=3")
                s[v]["bad_hist"][key] = s[v]["bad_hist"].get(key, 0) + 1
    return by_shape


def fmt_shape(name, s, cond):
    lines = []
    lines.append(f"\n### {name}  (m={s['m']} n={s['n']} k={s['k']} batch={s['batch']}, "
                 f"cond={cond:g}, {s['batches']} batches, {s['elems']} elements)\n")
    lines.append("| variant | bad | match | bad rate | nk-1 margin (median / max) | "
                 "max abs diff | only-nk1 batches | all-bads-in-last-row batches | bad margin hist |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        d = s[v]
        med = statistics.median(d["nk1_margin"]) if d["nk1_margin"] else float("nan")
        mx = max(d["nk1_margin"]) if d["nk1_margin"] else float("nan")
        hist = ", ".join(f"{k}:{n}" for k, n in sorted(d["bad_hist"].items()))
        lines.append(f"| {v} | {d['bad']} | {d['elems'] - d['bad']}/{d['elems']} | "
                     f"{d['bad'] / d['elems']:.4f} | {med:.2f} / {mx:.2f} | "
                     f"{d['max_abs_diff']:.3e} | {d['only_nk1']} | {d['all_last_row']} | {hist or '-'} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--cond", type=float, required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--json", dest="js", required=True)
    args = ap.parse_args()

    rows = load(args.inp)
    by_shape = summarize(rows, args.cond)
    tot = {v: {"bad": 0, "elems": 0, "only_nk1": 0, "all_last_row": 0,
               "nk1_margin": [], "max_abs_diff": 0.0, "bad_hist": {}} for v in VARIANTS}
    for s in by_shape.values():
        for v in VARIANTS:
            tot[v]["bad"] += s[v]["bad"]
            tot[v]["elems"] += s[v]["elems"]
            tot[v]["only_nk1"] += s[v]["only_nk1"]
            tot[v]["all_last_row"] += s[v]["all_last_row"]
            tot[v]["nk1_margin"] += s[v]["nk1_margin"]
            tot[v]["max_abs_diff"] = max(tot[v]["max_abs_diff"], s[v]["max_abs_diff"])
            for k, n in s[v]["bad_hist"].items():
                tot[v]["bad_hist"][k] = tot[v]["bad_hist"].get(k, 0) + n

    md = [f"# VP-510 · K0/K1/K2 vs f32 scipy.lapack.sgels golden (cond={args.cond:g})\n",
          "K0 = current kernel order (non-normalized v, beta=2/vtv, TwoSum on ss/vtv/w).  ",
          "K1 = plain LAPACK sgeqrf/sormqr order (dlarfg tau form, plain f32 sdot/saxpy).  ",
          "K2 = K0 with plain ss/vtv, TwoSum kept on w.  ",
          "Tolerance: `1e-4 + 1e-4*|golden|` (harness contract).\n"]
    for name, s in by_shape.items():
        md.append(fmt_shape(name, s, args.cond))
    md.append("\n## Overall\n")
    md.append("| variant | bad | match | nk-1 margin (median / max) | max abs diff | "
              "only-nk1 batches | bad margin hist |")
    md.append("|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        d = tot[v]
        med = statistics.median(d["nk1_margin"]) if d["nk1_margin"] else float("nan")
        mx = max(d["nk1_margin"]) if d["nk1_margin"] else float("nan")
        hist = ", ".join(f"{k}:{n}" for k, n in sorted(d["bad_hist"].items()))
        md.append(f"| {v} | {d['bad']} | {d['elems'] - d['bad']}/{d['elems']} | "
                  f"{med:.2f} / {mx:.2f} | {d['max_abs_diff']:.3e} | {d['only_nk1']} | {hist or '-'} |")

    # J3 verdict inputs: per-shape winner by bad count, plus nk-1 margin winner
    shape_win = {}
    for name, s in by_shape.items():
        b = {v: s[v]["bad"] for v in VARIANTS}
        best = min(b, key=b.get)
        shape_win[name] = {"bad": b, "winner": best,
                           "k1_better_than_k0": b["K1"] < b["K0"],
                           "k1_bad_zero_or_only_nk1": b["K1"] == 0}
    wins = {v: sum(1 for w in shape_win.values() if w["winner"] == v) for v in VARIANTS}
    md.append("\n## J3 inputs\n")
    md.append(f"- per-shape winner by bad count: {wins}")
    md.append(f"- shapes where K1 < K0: "
              f"{sum(1 for w in shape_win.values() if w['k1_better_than_k0'])}/{len(shape_win)}")
    md.append(f"- shapes where K1 bad == 0: "
              f"{sum(1 for w in shape_win.values() if w['k1_bad_zero_or_only_nk1'])}/{len(shape_win)}")
    pathlib.Path(args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
    outj = {"cond": args.cond,
            "per_shape": {k: {"m": v["m"], "n": v["n"], "k": v["k"], "batch": v["batch"],
                              **{vv: {kk: vv2 for kk, vv2 in v[vv].items()
                                      if kk != "nk1_margin"} for vv in VARIANTS},
                              "nk1_margin_median": {vv: statistics.median(v[vv]["nk1_margin"])
                                                    for vv in VARIANTS},
                              "nk1_margin_max": {vv: max(v[vv]["nk1_margin"]) for vv in VARIANTS}}
                        for k, v in by_shape.items()},
            "overall": {v: {k: vv for k, vv in tot[v].items() if k != "nk1_margin"} for v in VARIANTS},
            "overall_nk1_margin_median": {v: statistics.median(tot[v]["nk1_margin"]) for v in VARIANTS},
            "shape_winner": shape_win, "wins": wins}
    pathlib.Path(args.js).write_text(json.dumps(outj, indent=1), encoding="utf-8")
    print("\n".join(md[-8:]))
    print(f"[out] {args.md}\n[out] {args.js}")


if __name__ == "__main__":
    main()
