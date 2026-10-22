#!/usr/bin/env python3
"""L-16: 从 12 档日志提取机器可判定汇总（PASS/FAIL + 关键数值 + 非有限计数）。"""
import json
import pathlib
import re

EVID = pathlib.Path(__file__).resolve().parent
CASES = ["G1", "G2b", "G2a", "G3b", "G3a", "B_square", "B_n1", "B_k1",
         "B_batch3", "B_k64", "B_cond1e3", "B_m1n1"]
res = {"kernel": "lstsq-fixed（含 alpha==0 零列修法）", "cases": {}, "pass": 0, "fail": 0}
pat = re.compile(r"sol_worst_rel=[-\d.e+]+ margin=(?P<margin>[-\d.e+]+) bad_sol=(?P<bad_sol>\d+)\s+"
                 r"res_worst_rel=[-\d.e+]+ margin=[-\d.e+]+ bad_res=(?P<bad_res>\d+)\s+"
                 r"nf_sol=(?P<nf_sol>\d+) nf_res=(?P<nf_res>\d+)\s+=> (?P<verdict>PASS|FAIL)")
for name in CASES:
    log = EVID / f"{name}.log"
    txt = log.read_text(errors="replace")
    m = pat.search(txt)
    cfg = re.search(r"\[cfg\] (.*)", txt)
    res["cases"][name] = {
        "cfg": cfg.group(1) if cfg else None,
        "pass": bool(m and m.group("verdict") == "PASS"),
        "sol_margin": float(m.group("margin")) if m else None,
        "bad_sol": int(m.group("bad_sol")) if m else None,
        "bad_res": int(m.group("bad_res")) if m else None,
        "nf_sol": int(m.group("nf_sol")) if m else None,
        "nf_res": int(m.group("nf_res")) if m else None,
    }
    res["pass" if res["cases"][name]["pass"] else "fail"] += 1
print(json.dumps(res, indent=1, ensure_ascii=False))
(EVID / "cases12-summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
