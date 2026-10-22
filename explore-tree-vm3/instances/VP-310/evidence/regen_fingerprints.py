#!/usr/bin/env python3
"""VP-310: 提取判读基准指纹（V61 b3lastzero / V70 baseline / V71 clamp128 / V72）。
输出 evidence/ledger_fingerprints.json。只读 ledger。"""
import json, hashlib

LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"
rows = [json.loads(l) for l in open(LEDGER) if l.strip()]
want = {"W15-V61-b3lastzero", "W16-V70-normV", "W16-V71-clamp128", "W16-V72-double",
        "W16-baseline-via-shared-cookie", "W15-V62-b3lastone"}
out = {"ledger": LEDGER,
       "ledger_md5": hashlib.md5(open(LEDGER, "rb").read()).hexdigest(),
       "ledger_rows": len(rows),
       "fingerprints": {}}
for i, r in enumerate(rows, 1):
    if r.get("variant") in want:
        cases = r.get("cases", [])
        out["fingerprints"][r["variant"]] = {
            "line": i, "ts": r.get("ts"), "status": r.get("status"),
            "quota": r.get("quota"), "source_md5": r.get("source_md5"),
            "pr": [round(c.get("pr") or 0, 8) for c in cases],
            "case_status": [c.get("status") for c in cases],
            "time_us": [round(c.get("time") or 0, 2) for c in cases],
        }
json.dump(out, open("/home/wzh/go/verimode3/instances/VP-310/evidence/ledger_fingerprints.json", "w"),
          ensure_ascii=False, indent=2)
for k, v in out["fingerprints"].items():
    print(k, "line=", v["line"], "pr=", v["pr"])
