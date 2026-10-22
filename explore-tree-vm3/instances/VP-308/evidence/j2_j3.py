#!/usr/bin/env python3
"""VP-308 J2/J3: reverse-engineer per-case total from pr values and
predict the effect of forcing K3 = C[n-1][k-1] to 0.0f.

Read-only on:
  /home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl
  instances/VP-209/evidence/c{0,1,6,8}.json

Writes (stdout only):
  - pr_table rows (case -> total, batch, nk, min unit)
  - grid residual of every historical pr value against m/total
  - J3 per-batch Delta|x| vs tolerance 1e-4 + 1e-4*|x|
"""
import json
import sys
from fractions import Fraction

LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"
VP209 = "/home/wzh/go/verimode3/instances/VP-209/evidence"

# J2: total = nk * batch.  nk values from the VP-308 brief for c0/c6/c1/c8;
# the remaining ones are read off the P-01 probe (pr = 1/total) and
# cross-checked against W14-P0A exact H1/H2 fractions.
TOTALS = {
    "c0": 64, "c6": 64,          # nk=16, batch=4
    "c1": 512, "c7": 512,        # nk=128, batch=4
    "c2": 3072, "c8": 3072,      # nk=768, batch=4
    "c3": 45, "c9": 45,          # nk=15, batch=3 (W14-P0A sec.3)
    "c4": 300, "c10": 300,       # nk=100, batch=3 (P-01 1/300)
    "c5": 2400, "c11": 2400,     # nk=800, batch=3 (W14-P0A sec.3)
}
BATCH = {
    "c0": 4, "c1": 4, "c2": 4, "c6": 4, "c7": 4, "c8": 4,
    "c3": 3, "c4": 3, "c5": 3, "c9": 3, "c10": 3, "c11": 3,
}
# Baseline pr (W16-baseline-via-shared-cookie / submit/code) for J3 prediction
BASELINE = {
    "c0": 1.0, "c1": 0.0, "c2": 0.7516276041666666, "c3": 0.0,
    "c4": 0.0, "c5": 0.0, "c6": 0.0, "c7": 0.0, "c8": 0.0,
    "c9": 0.0, "c10": 0.0, "c11": 0.99875,
}
CASES = [f"c{i}" for i in range(12)]


def rows():
    out = []
    with open(LEDGER) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def main():
    rs = rows()
    print(f"LEDGER_ROWS {len(rs)}")

    # ---- J2 table ----
    print("\n=== J2: case -> nk*batch = total, min unit 1/total ===")
    table = {}
    for c in CASES:
        total = TOTALS[c]
        nk = total // BATCH[c]
        table[c] = {
            "total": total, "batch": BATCH[c], "nk": nk,
            "min_unit": 1.0 / total,
            "n_k": "nk = total/batch",
        }
        print(f"{c}: nk={nk:4d} x batch={BATCH[c]} => total={total:5d} "
              f"min_unit={1.0/total:.12g}")

    # ---- grid check: every historical pr must be an integer/total ----
    print("\n=== grid residual r = pr*total - round(pr*total) over all rows ===")
    worst = {}
    nonzero = []
    for r in rs:
        cases = r.get("cases", [])
        if len(cases) != 12:
            continue
        for i, cd in enumerate(cases):
            p = cd.get("pr")
            if p is None:
                continue
            c = CASES[i]
            total = TOTALS[c]
            m = p * total
            mr = round(m)
            resid = abs(m - mr)
            if resid > worst.get(c, 0):
                worst[c] = resid
            if resid > 1e-6:
                nonzero.append((r.get("variant"), r.get("_lineno"), c, p,
                                m, resid))
    for c in CASES:
        print(f"{c}: max_resid={worst.get(c, 0):.3e} "
              f"(tolerance 1e-6) -> {'OK' if worst.get(c,0)<=1e-6 else 'FAIL'}")
    print(f"VIOLATIONS {len(nonzero)}")
    for v in nonzero[:10]:
        print("  VIOLATION", v)

    # Every distinct pr -> m/total for W15/W16/W17 rows
    print("\n=== distinct pr values -> m/total (W15/W16/W17 + P-01) ===")
    seen = set()
    for r in rs:
        v = str(r.get("variant", ""))
        if not (v.startswith("W15") or v.startswith("W16") or
                v.startswith("W17") or v.startswith("P-01")):
            continue
        cases = r.get("cases", [])
        if len(cases) != 12:
            continue
        for i, cd in enumerate(cases):
            p = cd.get("pr")
            if p is None:
                continue
            c = CASES[i]
            key = (c, round(p, 12))
            if key in seen:
                continue
            seen.add(key)
            m = p * TOTALS[c]
            print(f"{v:28s} {c}: pr={p:.12g} = {m:.6f}/{TOTALS[c]}"
                  f" {'INT' if abs(m-round(m))<1e-6 else 'NON-INT'}")

    # ---- J3: tolerance model on VP-209 dumps ----
    print("\n=== J3: K3 -> 0, Delta|x| vs tol = 1e-4 + 1e-4*|x| (VP-209) ===")
    j3 = {}
    for tag in ("c0", "c1", "c6", "c8"):
        d = json.load(open(f"{VP209}/{tag}.json"))
        per_batch = []
        for b in d["batches"]:
            x = b["x_lastlast"]
            gold = b["x_lastlast_gold"]
            ax = abs(x)
            tol = 1e-4 + 1e-4 * ax
            ratio = ax / tol
            per_batch.append({
                "b": b["b"], "x": x, "gold": gold,
                "C": b["C_lastlast"], "R_nn": b["R_nn"],
                "abs_x": ax, "tol": tol, "delta_over_tol": ratio,
                "mismatch_after_zero": ax > tol,
            })
            print(f"{tag} b{b['b']}: x={x:+.9g} gold={gold:+.9g} "
                  f"C={b['C_lastlast']:+.9g} R={b['R_nn']:+.9g} "
                  f"|x|={ax:.6g} tol={tol:.6g} |x|/tol={ratio:.3e} "
                  f"{'MISMATCH' if ax > tol else 'within-tol'}")
        j3[tag] = {"total": TOTALS[tag], "batches": per_batch}

    # ---- J3 prediction for b3 only (K3 lives on b == batch-1) ----
    print("\n=== J3 prediction (only b == batch-1 is touched) ===")
    pred = {}
    for tag in ("c0", "c1", "c6", "c8"):
        d = j3[tag]
        b3 = [b for b in d["batches"] if b["b"] == d["batches"][-1]["b"]][0]
        total = d["total"]
        base = BASELINE[tag]
        print(f"{tag}: baseline_pr={base:.12g} total={total} "
              f"x_b3={b3['x']:+.9g} "
              f"if b3 element was matched -> pr {base:.12g} -> "
              f"{base - 1.0/total:.12g} (Delta=-1/{total}); "
              f"if not matched and |0-gold|<={b3['tol']:.3g} -> "
              f"{base + 1.0/total:.12g}")
        # exact m arithmetic
        m0 = round(base * total)
        m_lo = max(0, m0 - 1)
        m_hi = min(total, m0 + 1)
        pred[tag] = {
            "baseline_pr": base, "baseline_m": m0, "total": total,
            "pr_if_element_flips_to_mismatch": m_lo / total,
            "pr_if_element_flips_to_match": m_hi / total,
            "delta_x": abs(b3["x"]), "tol": b3["tol"],
            "delta_over_tol": b3["abs_x"] / b3["tol"],
        }
        print(f"   exact: m={m0}/{total} -> {m_lo}/{total} or {m_hi}/{total}")

    # ---- V61 observation vs prediction ----
    print("\n=== J3 cross-check: W15-V61-b3lastzero observed pr vs model ===")
    v61 = None
    for r in rs:
        if r.get("variant") == "W15-V61-b3lastzero":
            v61 = [c.get("pr") for c in r["cases"]]
    if v61:
        for i, c in enumerate(CASES):
            p = v61[i]
            total = TOTALS[c]
            print(f"{c}: V61 pr={p:.12g} = {p*total:.6f}/{total} "
                  f"baseline={BASELINE[c]:.12g} "
                  f"(= {BASELINE[c]*total:.6f}/{total}) "
                  f"delta_m={(p-BASELINE[c])*total:+.6f}")

    out = {
        "ledger": LEDGER,
        "ledger_rows": len(rs),
        "j2": table,
        "grid_max_resid": worst,
        "j3_vp209": j3,
        "j3_prediction": pred,
        "v61_observed": v61,
        "baseline": BASELINE,
    }
    with open("/home/wzh/go/verimode3/instances/VP-308/evidence/pr_table.json",
              "w") as f:
        json.dump(out, f, indent=2)
    print("\nWROTE instances/VP-308/evidence/pr_table.json")


if __name__ == "__main__":
    main()
