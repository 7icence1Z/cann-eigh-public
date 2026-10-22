#!/usr/bin/env python3
"""L-03 产物自检：result.json 合法、schema 字段齐全、artifacts 全部存在。"""
import json
import os
import sys

ROOT = "/home/wzh/go/verimode3"
VP = os.path.join(ROOT, "instances/L-03")

p = os.path.join(VP, "result.json")
try:
    d = json.load(open(p, encoding="utf-8"))
except Exception as e:  # noqa: BLE001
    print("RESULT_JSON_INVALID:", e)
    sys.exit(2)

problems = []
if d.get("vp") != "L-03":
    problems.append(f"vp={d.get('vp')!r}")
if d.get("verdict") not in ("PASS", "FAIL", "INCONCLUSIVE"):
    problems.append(f"verdict={d.get('verdict')!r}")
if not isinstance(d.get("evidence"), list) or not d["evidence"]:
    problems.append("evidence empty")
if not isinstance(d.get("artifacts"), list) or not d["artifacts"]:
    problems.append("artifacts empty")
for rel in d.get("artifacts", []):
    if not os.path.exists(os.path.join(ROOT, rel)):
        problems.append(f"missing artifact: {rel}")
for req in ("notes.md", "evidence"):
    if not os.path.exists(os.path.join(VP, req)):
        problems.append(f"missing required output: {req}")

print("verdict:", d.get("verdict"))
print("evidence items:", len(d.get("evidence", [])))
print("artifacts:", len(d.get("artifacts", [])))
print("problems:", problems if problems else "NONE")
print("SELFCHECK", "PASS" if not problems else "FAIL")
sys.exit(0 if not problems else 1)
