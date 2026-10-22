#!/usr/bin/env python3
"""VP-308 J1: read-only extraction of pr vectors from trial-ledger.jsonl.

Outputs:
  - one line per ledger row: round, variant, status, pr[12]
  - per-case set of distinct pr values across all variants
  - exact rational (Fraction) decomposition of each distinct pr value
No writes outside stdout.
"""
import json
import sys
from fractions import Fraction
from collections import OrderedDict, defaultdict

LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"


def load():
    rows = []
    with open(LEDGER, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"PARSE_FAIL line={lineno} {e}")
                continue
            d["_lineno"] = lineno
            rows.append(d)
    return rows


def case_prs(row):
    """Return list of 12 pr values (None if absent) in ledger order."""
    out = []
    for c in row.get("cases", []):
        pr = c.get("pr", None)
        out.append(pr)
    return out


def fmt_frac(x):
    if x is None:
        return "-"
    f = Fraction(x).limit_denominator(10**6)
    if f.denominator == 1:
        return f"{x:g}({f.numerator})"
    return f"{x:.9g}({f.numerator}/{f.denominator})"


def main():
    rows = load()
    print(f"LEDGER {LEDGER}")
    print(f"ROWS {len(rows)}")
    print()

    print("=== ALL ROWS: round | variant | status | pass | pr[12] ===")
    for r in rows:
        prs = case_prs(r)
        if len(prs) != 12:
            print(f"L{r['_lineno']:3d} r{r.get('round','?'):>3} "
                  f"{r.get('variant','?'):32s} {r.get('status','?'):14s} "
                  f"pass={r.get('verdict',{}).get('pass')} NCASES={len(prs)}")
            continue
        pv = r.get("verdict", {}).get("pass")
        pt = r.get("verdict", {}).get("total")
        print(f"L{r['_lineno']:3d} r{r.get('round','?'):>3} "
              f"{r.get('variant','?'):32s} {r.get('status','?'):14s} "
              f"pass={pv}/{pt} pr=" + ",".join(
                  ("-" if p is None else f"{p:.9g}") for p in prs))
    print()

    # Group rows by variant family prefixes of interest
    print("=== W16/W17 variant selection ===")
    for r in rows:
        v = str(r.get("variant", ""))
        if any(k in v.upper() for k in ("W16", "W17", "V6", "V7", "V8", "V9")):
            print(f"L{r['_lineno']:3d} r{r.get('round')} {v} "
                  f"status={r.get('status')} pr=" + ",".join(
                      ("-" if p is None else f"{p:.9g}") for p in case_prs(r)))
    print()

    # Distinct pr values per case index
    print("=== PER-CASE distinct pr values (all rows, 12-case rows only) ===")
    percase = defaultdict(OrderedDict)
    for r in rows:
        prs = case_prs(r)
        if len(prs) != 12:
            continue
        for i, p in enumerate(prs):
            if p is None:
                continue
            percase[i].setdefault(round(float(p), 12), []).append(
                str(r.get("variant")))
    for i in range(12):
        vals = sorted(percase[i].keys())
        print(f"c{i}: n_distinct={len(vals)}")
        for v in vals:
            frac = Fraction(v).limit_denominator(10**6)
            print(f"   {v!r:24s} = {fmt_frac(v):28s} "
                  f"variants={len(percase[i][v])} e.g. {percase[i][v][:3]}")
    print()

    # For each case, compute the smallest positive difference between
    # distinct pr values (a lower bound on 1/total granularity).
    print("=== PER-CASE min positive gap between distinct pr values ===")
    for i in range(12):
        vals = sorted(v for v in percase[i] if v > 0)
        gaps = [round(vals[j + 1] - vals[j], 12) for j in range(len(vals) - 1)]
        gaps = [g for g in gaps if g > 0]
        g = min(gaps) if gaps else None
        print(f"c{i}: min_gap={g!r} "
              f"implied_1/gap={(1.0/g) if g else None} "
              f"n_pos_values={len(vals)}")
    print()

    # Exact small-denominator representation search for every distinct value
    print("=== EXACT FRACTION CANONICAL (denominator <= 10000) ===")
    seen = set()
    for i in range(12):
        for v in sorted(percase[i]):
            key = (i, round(v, 12))
            if key in seen:
                continue
            seen.add(key)
            f = Fraction(v).limit_denominator(10000)
            print(f"c{i} {v!r:22s} -> {f.numerator}/{f.denominator}"
                  f" = {float(f):.12g} err={abs(float(f)-v):.3e}")


if __name__ == "__main__":
    main()
