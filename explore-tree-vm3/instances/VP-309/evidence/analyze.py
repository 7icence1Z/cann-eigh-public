import json, itertools, math

WORK = "/tmp/vm3-VP-309-work"
OUT = "/home/wzh/go/verimode3/instances/VP-309/evidence"
LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"

# ---- 1) platform pr from ledger (baseline + the "last slot" perturbation rows) ----
recs = []
for i, l in enumerate(open(LEDGER)):
    l = l.strip()
    if l:
        recs.append((i, json.loads(l)))

def prs(idx):
    d = dict(recs)[idx]
    return d.get("variant"), [c.get("pr") for c in d.get("cases", [])], d.get("ts")

base_v, base_pr, base_ts = prs(103)      # W16-baseline-via-shared-cookie (freshest full read)
v70_v, v70_pr, v70_ts = prs(100)         # W16-V70-normV (current source under study)
v61_v, v61_pr, v61_ts = prs(91)          # W15-V61-b3lastzero: single-slot perturbation probe (0)
v62_v, v62_pr, v62_ts = prs(92)          # W15-V62-b3lastone: single-slot perturbation probe (1.0)
v63_v, v63_pr, v63_ts = prs(93)          # W15-V63-b3ftz: no-op control, equals baseline

# ---- 2) replica results (cross_case binary output) ----
cases = []
shapes = {"c0": (32, 16), "c1": (192, 96), "c6": (32, 16), "c8": (768, 384)}
idxmap = {"c0": 0, "c1": 1, "c6": 6, "c8": 8}
for tag in ("c0", "c1", "c6", "c8"):
    d = json.load(open("%s/%s.json" % (WORK, tag)))
    m, n = shapes[tag]
    assert d["shape"]["m"] == m and d["shape"]["n"] == n and d["shape"]["k"] == 4 and d["shape"]["batch"] == 4
    i = idxmap[tag]
    C = [b["C_lastlast"] for b in d["batches"]]
    # C_lastlast for b3 is the VP-209 value; keep the b3 one as the node's C, and the batch mean/max as extras
    cases.append({
        "case": tag,
        "ledger_index": i,
        "shape": {"m": m, "n": n, "k": 4, "batch": 4},
        "total_elements_N": d["N"],
        "C_lastlast_b3": C[3],
        "C_lastlast_all_batches": C,
        "C_abs_b3": abs(C[3]),
        "R_nn_b3": d["batches"][3]["R_nn"],
        "invR_nn_b3": (1.0 / d["batches"][3]["R_nn"]) if d["batches"][3]["R_nn"] else None,
        "x_lastlast_b3": d["batches"][3]["x_base_lastlast"],
        "abs_C_over_R_b3": abs(C[3] / d["batches"][3]["R_nn"]) if d["batches"][3]["R_nn"] else None,
        "pr_ledger_baseline": base_pr[i],
        "pr_ledger_V70": v70_pr[i],
        "pr_ledger_V61_zeroslot": v61_pr[i],
        "pr_ledger_V62_oneslot": v62_pr[i],
        "pr_replica_vs_gold": d["pr_base"],
        "pr_replica_C_zeroed": d["pr_czero"],
        "pr_replica_slot_poisoned_with_C": d["pr_cpois"],
        "delta_elements_C_zeroed": d["delta_match_czero"],
        "delta_pr_C_zeroed_if_base_correct": d["delta_pr_czero"],
        "max_possible_delta_pr_single_slot": 4.0 / d["N"],
    })

# ---- 3) rank correlations (n=4, ties handled by average ranks) ----
def ranks(v):
    order = sorted(range(len(v)), key=lambda k: v[k])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r

def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db) if da and db else float("nan")

def spearman(a, b):
    return pearson(ranks(a), ranks(b))

def exact_perm_p(a, b):
    """two-sided exact permutation p for spearman rho on n=4 (ties kept as observed values)."""
    rho0 = spearman(a, b)
    vals = []
    for perm in itertools.permutations(range(len(b))):
        vals.append(spearman(a, [b[k] for k in perm]))
    hits = sum(1 for v in vals if abs(v) >= abs(rho0) - 1e-12)
    return rho0, hits, len(vals), hits / len(vals)

A = [c["abs_C_over_R_b3"] for c in cases]
B = [c["C_abs_b3"] for c in cases]
P = [c["pr_ledger_baseline"] for c in cases]

stats = {
    "n": 4,
    "vars": {
        "abs_C_over_R": A,
        "abs_C": B,
        "pr_baseline": P,
        "mismatch_fraction_1_minus_pr": [1 - p for p in P],
    },
    "spearman_absC_over_R_vs_pr": exact_perm_p(A, P)[0],
    "spearman_absC_vs_pr": exact_perm_p(B, P)[0],
    "spearman_absC_over_R_vs_mismatch": exact_perm_p(A, [1 - p for p in P])[0],
    "pearson_absC_over_R_vs_pr": pearson(A, P),
    "exact_permutation_test_absC_over_R_vs_pr": {
        "rho": exact_perm_p(A, P)[0],
        "hits_ge_abs_rho": exact_perm_p(A, P)[1],
        "permutations": exact_perm_p(A, P)[2],
        "two_sided_p": exact_perm_p(A, P)[3],
        "min_abs_rho_over_perms": min(abs(v) for v in
            [spearman(A, [P[k] for k in perm]) for perm in itertools.permutations(range(4))]),
        "max_abs_rho_over_perms": max(abs(v) for v in
            [spearman(A, [P[k] for k in perm]) for perm in itertools.permutations(range(4))]),
    },
    "note": "n=4, pr has 3 tied values (0,0,0) so the attainable |rho| set is coarse; p-values are not evidence of anything beyond 'no usable monotone signal'.",
}

# ---- 4) J3: predicted pr if C[n-1][k-1] is set to 0 ----
j3 = []
for c in cases:
    N = c["total_elements_N"]
    pr_now = c["pr_ledger_baseline"]
    m1 = max(pr_now - 4.0 / N, 0.0)          # value-level model: only the 4 written slots move
    m2 = (N - 4.0) / N                        # VP-209 model: zeroing removes the poison entirely
    j3.append({
        "case": c["case"], "N": N, "pr_now_device": pr_now,
        "M1_value_level_pr_after": m1, "M1_delta": m1 - pr_now, "M1_abs_delta": abs(m1 - pr_now),
        "M2_poison_removal_pr_after": m2, "M2_delta": m2 - pr_now, "M2_abs_delta": abs(m2 - pr_now),
        "pr_after_if_correct_algo": c["pr_replica_C_zeroed"],
        "replica_pr_before": c["pr_replica_vs_gold"],
    })
j3.sort(key=lambda r: -r["M1_abs_delta"])
rank_M1 = [r["case"] for r in j3]
rank_M2 = [r["case"] for r in sorted(j3, key=lambda r: -r["M2_abs_delta"])]

out = {
    "vp": "VP-309",
    "node_id": "n09-cross-case",
    "parent": "n-k3-c-last",
    "hypothesis": "poison = C[n-1][k-1] => |C| magnitude should be monotonically related to pr mismatch across cases",
    "pr_semantics": "pr = matched/total, elementwise |d| <= 1e-4 + 1e-4*|golden| (notes/goal-card.md:20, notes/本地数值验收-20261017.md:76); total = n*k*batch = solution element count",
    "ledger_sources": {
        "baseline": {"record_line": 104, "variant": base_v, "ts": base_ts},
        "V70": {"record_line": 101, "variant": v70_v, "ts": v70_ts},
        "V61_zero_slot": {"record_line": 92, "variant": v61_v, "ts": v61_ts},
        "V63_noop_control": {"record_line": 94, "variant": v63_v, "ts": v63_ts},
        "V62_one_slot": {"record_line": 93, "variant": v62_v, "ts": v62_ts},
        "ledger_path": LEDGER,
    },
    "cases": cases,
    "J2_stats": stats,
    "J3_prediction_table": {
        "models": {
            "M1_value_level": "setting C[n-1][k-1]=0 can only change the 4 written solution slots (1 per batch) => |dpr| <= 4/N = 1/(n*k)",
            "M2_poison_removal": "VP-209's stated expectation: zeroing C removes the poison, so failing cases jump to (N-4)/N",
        },
        "rows": j3,
        "ranking_by_M1_abs_delta": rank_M1,
        "ranking_by_M2_abs_delta": rank_M2,
        "vp302_alignment": {
            "vp302_evidence_present_at_write_time": False,
            "independent_recompute_matches_vp302_brief_formula": True,
            "predicted_pr_after_C_zeroed_vs_correct_algo": {c["case"]: c["pr_replica_C_zeroed"] for c in cases},
            "deviation_from_vp302_before_column": "VP-302's 'before' column is the correct-algorithm pr (=1.0 on all four); the device baseline is 1.0 for c0 but 0 for c1/c6/c8, so only c0's 1.0->0.984375 drop is a usable VP-302-style prediction on the device",
        },
    },
    "J4_counterexamples": [
        {"case": "c0", "why": "|C/R|=76.70 (2nd largest) yet pr=1.0; c1 has |C/R|=53.55 (smaller) yet pr=0 -> monotonicity violated in the strongest direction"},
        {"case": "c6/c8", "why": "pr=0 for both |C/R|=85.19 (largest) and 27.20 (smallest), i.e. 3.13x magnitude spread maps to zero pr spread"},
        {"case": "all", "why": "pr is bimodal {1.0, 0}; a value-level single-slot poison can move pr by at most 1/(n*k) <= 0.015625, so no magnitude of C can bridge the 1.0 gap"},
    ],
    "J5_recommendation": {
        "pick": ["c0", "c6"],
        "why": "c0 base pr=1.0 and N=256 => a single-slot poison must show exactly 252/256=0.984375 (one-sided 0.015625 signal, 24x c8's); c6 shares n*k=64 and base pr=0, so K3 must move it to >=0.98",
        "avoid": ["c8"],
        "avoid_why": "N=6144 => single-slot signal 0.000651, 24x smaller than c0/c6 and indistinguishable from ordinary noise; its pr=0 base gives no graded information",
        "secondary": "c2 (pr=0.7516, 2309/3072) is the only graded base and can localise a partial corruption, but its shape is UNKNOWN so predictions there stay qualitative",
    },
}
json.dump(out, open(OUT + "/cross_case.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({"cases": [(c["case"], c["abs_C_over_R_b3"], c["pr_ledger_baseline"], c["pr_replica_C_zeroed"]) for c in cases],
                  "stats": {k: v for k, v in stats.items() if k.startswith("spearman") or k.startswith("pearson")},
                  "perm": stats["exact_permutation_test_absC_over_R_vs_pr"],
                  "rank_M1": rank_M1, "rank_M2": rank_M2}, ensure_ascii=False, indent=1))
