#!/usr/bin/env python3
"""L-16: 对比 orig（原 kernel）与 fixed（零列修法）在 12 档上的 [result] 数值是否逐位一致。
去掉 wall_ms（受并发/负载影响）后按字符串比对。"""
import json
import pathlib
import re

ORIG = pathlib.Path("/tmp/vm3-L-16/logs-orig")
FIXED = pathlib.Path("/tmp/vm3-L-16/logs-fixed")
EVID = pathlib.Path(__file__).resolve().parent
CASES = ["G1", "G2b", "G2a", "G3b", "G3a", "B_square", "B_n1", "B_k1",
         "B_batch3", "B_k64", "B_cond1e3", "B_m1n1"]
wall = re.compile(r"wall_ms=[\d.]+")
out = {"note": "去掉 wall_ms 后逐字比对 [result] 行", "cases": {}, "identical": 0, "different": 0}
for name in CASES:
    def line(p):
        txt = p.read_text(errors="replace")
        m = re.search(r"\[result\].*", txt)
        return wall.sub("wall_ms=X", m.group(0).strip()) if m else None
    a, b = line(ORIG / f"{name}.log"), line(FIXED / f"{name}.log")
    same = (a == b)
    out["cases"][name] = {"identical": same, "orig": a, "fixed": b}
    out["identical" if same else "different"] += 1
print(json.dumps({k: out[k] for k in ("note", "identical", "different")}, ensure_ascii=False))
print(json.dumps(out["cases"], ensure_ascii=False, indent=1)[:1200])
(EVID / "regression-compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
