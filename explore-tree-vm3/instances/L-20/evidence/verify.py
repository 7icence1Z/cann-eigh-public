#!/usr/bin/env python3
"""L-20 产物自检：result.json 合法 JSON + schema 字段 + 证据文件齐备。"""
import json
import os
import pathlib
import sys

INST = pathlib.Path("/home/wzh/go/verimode3/instances/L-20")
ok = True


def chk(cond, msg):
    global ok
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        ok = False


print("[1] result.json 合法性")
p = INST / "result.json"
chk(p.exists(), f"{p} 存在")
d = json.loads(p.read_text(encoding="utf-8"))
chk(isinstance(d, dict), "顶层是 JSON object")
for k in ("vp", "verdict", "evidence", "artifacts", "cost_tokens_est", "notes"):
    chk(k in d, f"schema 字段存在: {k}")
chk(d["verdict"] in ("PASS", "FAIL", "INCONCLUSIVE"), f"verdict 合法: {d['verdict']}")
chk(isinstance(d["evidence"], list) and len(d["evidence"]) >= 1, f"evidence 非空 list (n={len(d['evidence'])})")
chk(isinstance(d["artifacts"], list) and len(d["artifacts"]) >= 1, f"artifacts 非空 list (n={len(d['artifacts'])})")
chk(isinstance(d["cost_tokens_est"], (int, float)), "cost_tokens_est 是数值")

print("[2] artifacts 指向的文件是否真实存在")
for a in d["artifacts"]:
    fp = pathlib.Path("/home/wzh/go/verimode3") / a
    chk(fp.exists(), f"{a}")

print("[3] evidence 目录层文件")
for name in ("case-n1.log", "case-k1.log", "case-mn64.log", "case-batch3.log", "cases-summary.json", "run_cases.sh"):
    fp = INST / "evidence" / name
    chk(fp.exists(), f"evidence/{name} ({fp.stat().st_size if fp.exists() else 0} B)")

print("[4] cases-summary.json 合法性 + 计数一致")
s = json.loads((INST / "evidence" / "cases-summary.json").read_text(encoding="utf-8"))
chk(s["counts"] == {"cases_run": 4, "pass": 3, "fail": 1, "cases_with_runtime_boundary_error": 1}, f"counts = {s['counts']}")
chk(len(s["cases"]) == 4, "cases 数组 4 项")
chk(s["verdict"] == d["verdict"], f"summary.verdict == result.verdict ({s['verdict']})")
for c in s["cases"]:
    exp_fail = c["label"] == "n1"
    chk((c["exit_code"] == 1) == exp_fail, f"case {c['label']}: exit_code={c['exit_code']} 符合预期")

print("[5] 关键断言（对照原始日志复算）")
n1 = (INST / "evidence" / "case-n1.log").read_text(encoding="utf-8", errors="replace")
chk("ReportTensorSizeOverflow" in n1, "case-n1.log 含 ReportTensorSizeOverflow")
chk("128 bytes, while current tensor size is only 64 bytes" in n1, "case-n1.log 含 128 vs 64 原始报错文本")
chk("SIGABRT" in n1, "case-n1.log 含 SIGABRT")
chk("linalg_lstsq.cpp:139" in n1, "backtrace 指向 linalg_lstsq.cpp:139")
chk(n1.count("=> FAIL") == 4, f"case-n1.log 有 4 条 => FAIL (实际 {n1.count('=> FAIL')})")
chk("### exit_code=1" in n1, "driver 记录 exit_code=1")
for lbl in ("case-k1", "case-mn64", "case-batch3"):
    t = (INST / "evidence" / f"{lbl}.log").read_text(encoding="utf-8", errors="replace")
    chk("### exit_code=0" in t and "[summary] PASS" in t, f"{lbl}.log: exit_code=0 + [summary] PASS")
    chk("ReportTensorSizeOverflow" not in t and "SIGABRT" not in t, f"{lbl}.log: 无越界/abort 标记")

print("[6] notes.md")
nt = (INST / "notes.md").read_text(encoding="utf-8")
chk(len(nt.splitlines()) >= 3, f"notes.md 行数 = {len(nt.splitlines())}")

print("\nSELFTEST " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
