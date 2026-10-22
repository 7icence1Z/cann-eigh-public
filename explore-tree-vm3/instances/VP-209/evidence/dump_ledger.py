#!/usr/bin/env python3
"""Dump selected ledger rows (V56..V70, W16) with case pr/time, and print full schema of one row."""
import json, sys

path = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"
rows = []
with open(path) as f:
    for i, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        rows.append((i + 1, json.loads(line)))

print("total rows:", len(rows))
print("=== full schema of last row ===")
print(json.dumps(rows[-1][1], ensure_ascii=False, indent=1)[:3000])

print("\n=== rows whose variant matches V56..V70 / W16 ===")
keys = ("V56", "V57", "V58", "V59", "V60", "V61", "V62", "V63", "V64", "V65",
        "V66", "V67", "V68", "V70", "W16", "normV", "17-V7")
for ln, r in rows:
    v = str(r.get("variant", ""))
    if any(k.lower() in v.lower() for k in keys):
        cases = r.get("cases") or []
        prs = []
        for c in cases:
            pr = c.get("pr")
            t = c.get("time")
            prs.append(f"{c.get('id')}:pr={pr},t={t}")
        print(f"L{ln} {v} st={r.get('status') or r.get('st')} sid={r.get('submission_id')}")
        print("   ", " | ".join(prs))
