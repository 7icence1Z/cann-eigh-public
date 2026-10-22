import json

OUT = "/home/wzh/go/verimode3/instances/VP-309/evidence"
d = json.load(open(OUT + "/cross_case.json"))

L = []
L.append("VP-309 cross-case: |C/R| vs pr (4 cases, batch=4, k=4)")
L.append("")
L.append("case  shape(m,n,k,b)     N=n*k*b   C_lastlast(b3)   |C/R|(b3)   pr(ledger base)  pr(replica)  pr(C->0)")
for c in d["cases"]:
    s = c["shape"]
    L.append("%-4s  (%d,%d,%d,%d)      %5d   %+13.6f   %9.3f   %.6f        %.6f    %.6f" % (
        c["case"], s["m"], s["n"], s["k"], s["batch"], c["total_elements_N"],
        c["C_lastlast_b3"], c["abs_C_over_R_b3"], c["pr_ledger_baseline"],
        c["pr_replica_vs_gold"], c["pr_replica_C_zeroed"]))
L.append("")
L.append("pr source: trial-ledger.jsonl L104 (W16-baseline-via-shared-cookie) = L101 (W16-V70-normV) for these 4 cases")
L.append("replica: C->0 changes exactly 1 solution slot per batch (4 of N) => dpr = -4/N = -1/(n*k)")
L.append("")
L.append("--- J2 rank statistics (n=4) ---")
st = d["J2_stats"]
for k in ("spearman_absC_over_R_vs_pr", "spearman_absC_vs_pr", "spearman_absC_over_R_vs_mismatch",
          "pearson_absC_over_R_vs_pr"):
    L.append("  %-38s = %+.6f" % (k, st[k]))
p = st["exact_permutation_test_absC_over_R_vs_pr"]
L.append("  exact permutation: |rho|=%.6f, %d/%d permutations reach |rho| >= observed -> two-sided p=%.3f" % (
    p["rho"], p["hits_ge_abs_rho"], p["permutations"], p["two_sided_p"]))
L.append("  attainable |rho| range under the tied pr vector: [%.6f, %.6f]; observed rho is the MINIMUM" % (
    p["min_abs_rho_over_perms"], p["max_abs_rho_over_perms"]))
L.append("")
L.append("--- J3 pr if C[n-1][k-1] -> 0 ---")
L.append("case  N     pr_now  M1(value-level)  dpr_M1     M2(poison-removal)  dpr_M2")
for r in d["J3_prediction_table"]["rows"]:
    L.append("%-4s  %5d  %.6f  %.6f      %+.6f  %.6f            %+.6f" % (
        r["case"], r["N"], r["pr_now_device"], r["M1_value_level_pr_after"], r["M1_delta"],
        r["M2_poison_removal_pr_after"], r["M2_delta"]))
L.append("ranking |dpr| M1: " + " > ".join(d["J3_prediction_table"]["ranking_by_M1_abs_delta"]))
L.append("ranking |dpr| M2: " + " > ".join(d["J3_prediction_table"]["ranking_by_M2_abs_delta"]))
L.append("")
L.append("--- cross-check of the elementwise model against the single-slot probes (ledger line 91=V61 zero, line 92=V62 one) ---")
for c in d["cases"]:
    L.append("%-4s  observed pr after replacing the last slot with 0 (V61) / 1.0 (V62): %.9f / %.9f | predicted pr(C->0)=%.9f (diff %+.0f element(s))" % (
        c["case"], c["pr_ledger_V61_zeroslot"], c["pr_ledger_V62_oneslot"], c["pr_replica_C_zeroed"],
        round((c["pr_ledger_V61_zeroslot"] - c["pr_replica_C_zeroed"]) * c["total_elements_N"])))
L.append("")
L.append("--- J4 counterexamples ---")
for x in d["J4_counterexamples"]:
    L.append("  %-6s %s" % (x["case"], x["why"]))
L.append("")
L.append("--- J5 recommendation ---")
L.append("  pick: " + ",".join(d["J5_recommendation"]["pick"]) + " | avoid: " + ",".join(d["J5_recommendation"]["avoid"]))
L.append("  " + d["J5_recommendation"]["why"])
L.append("  " + d["J5_recommendation"]["avoid_why"])
open(OUT + "/summary.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
