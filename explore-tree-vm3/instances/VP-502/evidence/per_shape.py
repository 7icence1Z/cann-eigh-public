#!/usr/bin/env python3
"""per_shape.py — 按 shape 聚合（3 seed 取均值）四个必需变体 + 3 个附加变体，供 report/result 引用。"""
import json
import sys
from collections import OrderedDict

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "decomp_table.json"))
V = ["a_base", "b_diag64", "c_c64", "d_div64", "e_diag64_last", "f_Rf64", "g_all64"]
agg = OrderedDict()
for r in d["rows"]:
    a = agg.setdefault(r["shape"], {"n": 0, "m": r["m"], "n_": r["n"], "k": r["k"], "cond": r["cond"],
                                    "rel": {v: 0.0 for v in V}, "match": {v: 0 for v in V},
                                    "tot": 0, "hard": {v: 0 for v in V}, "abs": 0.0,
                                    "eR": 0.0, "eC": 0.0, "sd": 0.0, "sd_res": 0.0, "sC": 0.0})
    a["n"] += 1
    a["abs"] += r["variants"]["a_base"]["abs_nk1"]
    a["tot"] += r["variants"]["a_base"]["total"]
    for v in V:
        a["rel"][v] += r["variants"][v]["rel_nk1"]
        a["match"][v] += r["variants"][v]["match"]
        a["hard"][v] += r["variants"][v]["hard"]
    g = r["diag"]
    a["eR"] += g["eR_last"]; a["eC"] += g["eC_last"]
    a["sd"] += g["share_diag_arith"]; a["sd_res"] += g["share_diag_resid"]; a["sC"] += g["share_C_budget"]

print("shape                m    n    k   cond   |x[n-1]|   " + "".join("%13s" % v for v in V))
for name, a in agg.items():
    n = a["n"]
    print("%-20s %4d %4d %4d %6g  %8.2f   " % (name, a["m"], a["n_"], a["k"], a["cond"], a["abs"] / n)
          + "".join("%13.3e" % (a["rel"][v] / n) for v in V))
print("\nmatch (sum over seeds / total entries) / hard")
for name, a in agg.items():
    print("%-20s tot=%d  " % (name, a["tot"]) + "  ".join("%s=%d(h%d)" % (v, a["match"][v], a["hard"][v]) for v in V))
print("\nhypothesis test: improvement factor base/b (want 10x..100x) and base/e (last pivot only)")
for name, a in agg.items():
    rb = a["rel"]["b_diag64"] / a["n"]; r0 = a["rel"]["a_base"] / a["n"]
    re = a["rel"]["e_diag64_last"] / a["n"]
    print("%-20s base/b = %6.2fx   base/e = %6.2fx   base/c = %6.2fx   base/d = %6.2fx   base/f = %8.1fx"
          % (name, r0 / rb if rb else 0, r0 / re if re else 0,
             r0 / (a["rel"]["c_c64"] / a["n"]) if a["rel"]["c_c64"] else 0,
             r0 / (a["rel"]["d_div64"] / a["n"]) if a["rel"]["d_div64"] else 0,
             r0 / (a["rel"]["f_Rf64"] / a["n"]) if a["rel"]["f_Rf64"] else 0))
print("\nper-shape element budget (mean of shares, sums to 1)")
for name, a in agg.items():
    n = a["n"]
    print("%-20s diag_arith=%.4f  diag_resid=%.4f  C=%.4f   (eR=%.2e eC=%.2e)"
          % (name, a["sd"] / n, a["sd_res"] / n, a["sC"] / n, a["eR"] / n, a["eC"] / n))
