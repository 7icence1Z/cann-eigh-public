#!/usr/bin/env python3
"""L-04 result.json 合法性 + 判据覆盖自检。"""
import json
import sys

P = "/home/wzh/go/verimode3/instances/L-04/result.json"
d = json.load(open(P, encoding="utf-8"))
assert d["vp"] == "L-04", d["vp"]
assert d["verdict"] in ("PASS", "FAIL", "INCONCLUSIVE"), d["verdict"]
assert isinstance(d["evidence"], list) and len(d["evidence"]) >= 3
assert isinstance(d["artifacts"], list) and d["artifacts"]
print("json_ok=True vp=%s verdict=%s evidence=%d artifacts=%d" %
      (d["vp"], d["verdict"], len(d["evidence"]), len(d["artifacts"])))
for i, e in enumerate(d["evidence"], 1):
    print("  E%d: %s" % (i, e[:110]))
sys.exit(0)
