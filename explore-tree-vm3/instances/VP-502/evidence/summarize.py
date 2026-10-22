#!/usr/bin/env python3
"""summarize.py — 把 sim_qr 的 decomp_table.json 打成可读表（纯标准库）"""
import json
import sys

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "decomp_table.json"))
V = ["a_base", "b_diag64", "c_c64", "d_div64", "e_diag64_last", "f_Rf64", "g_all64"]

print("== per case: nk-1 relative error / match count / hard count ==")
hdr = "%-18s %-10s %6s " % ("shape", "case", "Rnn") + "".join("%14s" % v for v in V)
print(hdr)
for r in d["rows"]:
    key = "%s/s%d" % (r["shape"], r["seed"] % 100000)
    line = "%-18s %-10s %6.3f " % (r["shape"], str(r["seed"]), r["diag"]["Rnn_f64"])
    for v in V:
        m = r["variants"][v]
        line += "%14.3e" % m["rel_nk1"]
    print(line)
    line2 = "%-18s %-10s %6s " % ("", "match", "")
    for v in V:
        m = r["variants"][v]
        line2 += "%14s" % ("%d/%d" % (m["match"], m["total"]))
    print(line2)
    line3 = "%-18s %-10s %6s " % ("", "hard", "")
    for v in V:
        line3 += "%14d" % r["variants"][v]["hard"]
    print(line3)
    g = r["diag"]
    print("    eR_last=%.3e  eR_b=%.3e  eC_last=%.3e  share_R=%.3f share_C=%.3f  diag_mach=%.3f colR=%.3f"
          % (g["eR_last"], g["eR_last_with_f64diag"], g["eC_last"], g["share_R"], g["share_C"],
             g["diag_machinery_share_of_eR"], g["colR_share_of_eR"]))

s = d["summary"]
print("\n== summary over %d cases ==" % s["ncase"])
print("mean rel_nk1 :", "  ".join("%s=%.3e" % (v, s["mean_rel_nk1"][v]) for v in V))
print("improvement  :", "  ".join("%s=%.3f" % (v, s["improvement_vs_base"][v]) for v in V))
print("mean rel_all :", "  ".join("%s=%.3e" % (v, s["mean_rel_all"][v]) for v in V))
print("match_frac   :", "  ".join("%s=%.4f" % (v, s["match_frac"][v]) for v in V))
print("hard_total   :", "  ".join("%s=%d" % (v, s["hard_total"][v]) for v in V))
eb = s["element_budget"]
print("element_budget: diag_machinery=%.4f  R_column_corruption=%.4f  C_projection=%.4f  (eR=%.3e eC=%.3e)"
      % (eb["share_diag_machinery"], eb["share_R_column_corruption"], eb["share_C_projection"],
         eb["mean_eR_last"], eb["mean_eC_last"]))
