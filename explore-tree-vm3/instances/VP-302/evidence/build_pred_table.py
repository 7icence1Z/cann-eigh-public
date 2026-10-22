#!/usr/bin/env python3
"""VP-302: assemble evidence/pred_table.json from c_zero outputs + ledger facts."""
import json
import os

WORK = "/tmp/vm3-VP-302-work"
OUT = "/home/wzh/go/verimode3/instances/VP-302/evidence/pred_table.json"

# Platform-observed pr, W16-V70-normV baseline (trial-ledger.jsonl L101) and
# W15-V61-b3lastzero (L92, ubSol last element of b3 forced to 0 + scalar touch).
BASE = {
    "c0": 1.0, "c1": 0.0, "c2": 0.750977, "c3": 0.0, "c4": 0.0, "c5": 0.0,
    "c6": 0.0, "c7": 0.0, "c8": 0.0, "c9": 0.0, "c10": 0.0, "c11": 0.999583,
}
V61 = {
    "c0": 0.984375, "c1": 0.998047, "c2": 0.751302, "c3": 0.0, "c4": 0.0, "c5": 0.0,
    "c6": 0.984375, "c7": 0.998047, "c8": 0.999674, "c9": 0.0, "c10": 0.0, "c11": 0.99875,
}
# Shapes: c0/c6=(32,16,4,4), c1=(192,96,4,4), c8=(768,384,4,4) per VP-209.
# c2 shares c8's inferred shape but its data is not available locally; c3/c9 only
# have n*k=15, batch=3 from H1/H2 decomposition -> shape still UNKNOWN.
KNOWN = {
    "c0": {"m": 32, "n": 16, "k": 4, "batch": 4, "dir": "/tmp/vm3-VP-209-cand/d_c0"},
    "c1": {"m": 192, "n": 96, "k": 4, "batch": 4, "dir": "/tmp/vm3-VP-209-cand/d_c1"},
    "c6": {"m": 32, "n": 16, "k": 4, "batch": 4, "dir": "/tmp/vm3-VP-209-cand/d_c6"},
    "c8": {"m": 768, "n": 384, "k": 4, "batch": 4, "dir": "/tmp/vm3-VP-209-cand/d_c8"},
}
# Cases whose shape is inferred but for which no input dump exists -> UNKNOWN.
UNKNOWN = ["c2", "c3", "c4", "c5", "c7", "c9", "c10", "c11"]

local = {}
for tag in KNOWN:
    p = os.path.join(WORK, tag + ".json")
    local[tag] = json.load(open(p))

rows = []
j2 = {}
for i in range(12):
    tag = "c%d" % i
    row = {
        "case": tag,
        "iso_id": "6aba2ce4694b590c3ccb5b%02x" % (0xb4 + 4 * i),
        "shape": None,
        "shape_status": "UNKNOWN",
        "pr_before_platform": BASE[tag],
        "pr_after_pred": None,
        "pr_after_pred_method": "UNKNOWN: shape/inputs not available locally",
        "pr_after_v61_observed": V61[tag],
    }
    if tag in KNOWN:
        s = KNOWN[tag]
        row["shape"] = {"m": s["m"], "n": s["n"], "k": s["k"], "batch": s["batch"]}
        row["shape_status"] = "KNOWN"
        d = local[tag]["case"]
        row["pr_before_replica"] = float(d["pr_before"])
        row["pr_after_replica"] = float(d["pr_after"])
        # Delta-anchored prediction: zeroing C[n-1][k-1] can only remove matches
        # from the platform baseline; if baseline == 0 every element already
        # mismatches, so delta = 0 and pr_after_pred stays 0.
        delta = d["match_after"] - d["match_before"]  # negative or 0
        if BASE[tag] == 0.0:
            row["pr_after_pred"] = 0.0
            row["pr_after_pred_method"] = (
                "delta-anchored: baseline pr=0 => all elements mismatch => "
                "zeroing can remove no match (local delta=%d)" % delta)
        else:
            pred = BASE[tag] + delta / d["total"]
            row["pr_after_pred"] = round(max(0.0, pred), 6)
            row["pr_after_pred_method"] = (
                "delta-anchored: baseline %.6f + local delta %d/%d" %
                (BASE[tag], delta, d["total"]))
        row["local_delta_match"] = delta
        row["local_total"] = d["total"]
    rows.append(row)

    # Shape-independent analytic bounds (no guessing):
    #   zeroing C[n-1][k-1] can only REMOVE matched elements (it changes at most
    #   the k-1 column); therefore pr_after <= pr_before always, and if the
    #   platform baseline is exactly 0 then pr_after = 0 for every shape.
    row["pr_after_upper_bound"] = BASE[tag]
    if BASE[tag] == 0.0:
        row["pr_after_pred_analytic"] = 0.0
        row["analytic_basis"] = (
            "baseline pr=0 => zero matches already; zeroing can only remove matches "
            "=> pr_after=0 regardless of shape (valid only if zeroing does not itself "
            "repair the write-back path)")
    else:
        row["pr_after_pred_analytic"] = None
        row["analytic_basis"] = "exact value needs shape+inputs; upper bound = baseline"

    if tag in KNOWN:
        d = local[tag]["case"]
        j2[tag] = {
            "shape": row["shape"],
            "per_batch": local[tag]["batches"],
            "case_diff_elems": d["diff_elems"],
            "case_total": d["total"],
            "match_before": d["match_before"],
            "match_after": d["match_after"],
            "pr_before_replica": float(d["pr_before"]),
            "pr_after_replica": float(d["pr_after"]),
            "all_bits_eq_sim": d["all_bits_eq_sim"],
        }

out = {
    "vp": "VP-302",
    "node_id": "n02-c-zero-predict",
    "parent": "n-k3-c-last",
    "hypothesis": (
        "Zeroing C[n-1][k-1] changes pr exactly by the number of matched "
        "elements; an offline table can judge VP-301/303 real-machine results."),
    "platform_pr_definition": {
        "formula": "pr = matched_elements / total_elements",
        "tolerance": "|x - gold| <= 1e-4 + 1e-4*|gold|",
        "total": "n*k*batch (denominator confirmed by H1/H2 exact fractions, W14-P0A sec.3)",
    },
    "replica": {
        "source": "VP-209 evidence/cand_dump.cpp arithmetic order (= VP-206 replica.cpp)",
        "kernel": "work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp L175-282",
        "fidelity": "c0/c1/c6 replica x == harness sol.f32 bit-for-bit (sim_mismatch_elems=0); "
                    "c0 b3 x_lastlast bits 0xc2996571 == VP-207 CPU-sim record",
        "c8_gold": "numpy f64 lstsq regenerated (d_c8 has no CPU-sim); numpy vs existing "
                   "Xgold on c0: max_abs_diff=1.49e-13 -> generator validated",
    },
    "j2_local_replica": j2,
    "twelve_case_table": rows,
    "j5_decision": {
        "rule_given": "If real-machine c6/c8 pr jumps to >=0.98 => K3 confirmed.",
        "quantitative_caveat": (
            "Element-level zeroing of C[n-1][k-1] removes exactly 4 matches per case "
            "(c0/c1/c6/c8) and never adds any: c0 1.0->0.984375, c1 1.0->0.997396, "
            "c6 1.0->0.984375, c8 1.0->0.999349 (replica scale). On a platform "
            "baseline of pr=0 all elements already mismatch, so the same change gives "
            "delta=0 => predicted pr_after=0.0, NOT >=0.98."),
        "confirming_combination": [
            "c6 >= 0.98 AND c8 >= 0.98 AND c0 = 0.984375 (+-0.004) AND c1/c7 change "
            "from 0 to >=0.99 => numerically identical to W15-V61-b3lastzero; this "
            "confirms V61's repair mechanism (ubSol scalar touch / write-back), not "
            "isolated K3 numerics.",
        ],
        "falsifying_combinations": [
            "A: c6/c8 stay 0 while c0 1.0->0.984375 => pure C-zeroing as implemented; "
            "write-back failure untouched => K3 prediction (0->>=0.98) falsified and "
            "VP-209's predicted jump is explained by V61's touch, not by K3.",
            "B: c6/c8 stay 0 AND c0 stays 1.0 => zeroing had no effect (C write "
            "eliminated/overwritten) => experiment invalid, not evidence for K3.",
            "C: all 12 pr bit-identical to baseline => zeroing not applied => invalid.",
            "D: c0 drops below 0.98 or any case other than the last-column elements "
            "changes => zeroing leaked beyond C[n-1][k-1] (column-wide effect larger "
            "than replica predicts) => K3 locality falsified.",
            "E: c2 (768x384) changes while c8 does not (or vice versa) at fixed code "
            "=> data-dependent write-back, not K3.",
        ],
        "recommended_control": (
            "Run the same ubSol scalar touch WITHOUT zeroing C (V62-analogue): if "
            "c6/c8 also jump to >=0.98, the jump is a touch/write-back artifact and "
            "cannot confirm K3."),
    },
    "ledger_sources": {
        "baseline": "cannjudge/lstsq/trial-ledger.jsonl L101 W16-V70-normV",
        "v61_observed": "cannjudge/lstsq/trial-ledger.jsonl L92 W15-V61-b3lastzero",
        "v61_code": "work/W15-V61-b3lastzero/code/op_kernel/linalg_lstsq.cpp L279-285 "
                    "(b==3: ubSol.SetValue(total-1, 0.0f))",
    },
    "commands": [
        "g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -o /tmp/vm3-VP-302-work/c_zero /tmp/vm3-VP-302-work/c_zero.cpp",
        "/tmp/vm3-VP-302-work/c_zero --dir=/tmp/vm3-VP-209-cand/d_c0 --m=32 --n=16 --k=4 --batch=4 --tag=c0",
        "/tmp/vm3-VP-302-work/c_zero --dir=/tmp/vm3-VP-209-cand/d_c1 --m=192 --n=96 --k=4 --batch=4 --tag=c1",
        "/tmp/vm3-VP-302-work/c_zero --dir=/tmp/vm3-VP-209-cand/d_c6 --m=32 --n=16 --k=4 --batch=4 --tag=c6",
        "/home/wzh/go/hcc-venv/bin/python /tmp/vm3-VP-302-work/gen_gold.py /tmp/vm3-VP-209-cand/d_c8 768 384 4 4",
        "/tmp/vm3-VP-302-work/c_zero --dir=/tmp/vm3-VP-209-cand/d_c8 --m=768 --n=384 --k=4 --batch=4 --tag=c8",
    ],
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", OUT)
print(json.dumps([{k: r[k] for k in ("case", "shape_status", "pr_before_platform",
                                    "pr_after_pred", "pr_after_v61_observed")}
                  for r in rows], indent=1))
