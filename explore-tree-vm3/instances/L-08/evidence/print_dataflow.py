#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""print_dataflow.py — 把 check_ubC_dataflow.py 的 JSON 渲染成人类可读表（stdout）"""
import json
import sys

p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))

print("== 判据1：ubC 每段首次写前是否有初始化 ==")
print("%-4s %-24s %-8s %-28s %s" % ("seg", "desc", "首访问", "首访问语句", "初始化OK"))
for t in d["judge1_table"]:
    fa = t["first_access"]
    print("%-4s %-24s %-8s %-28s %s" % (
        t["seg"], t["desc"][:24],
        "-" if fa is None else "L%d/%s" % (fa["line"], fa["kind"]),
        "-" if fa is None else fa["text"][:28],
        t["init_before_first_read"]))
print("judge1_pass =", d["judge1_pass"])
print()
print("== 判据2：ubC 全部读点 & 是否依赖上一段 ==")
print("%-6s %-4s %-14s %-10s %-12s %s" % ("line", "seg", "index_range", "may_i<n", "dep_prev", "prior_dma"))
for r in d["read_points"]:
    print("%-6s %-4s %-14s %-10s %-12s %s" % (
        "L%d" % r["line"], r["seg"],
        "[%s,%s]" % (r["index_lo"], r["index_hi"]),
        r["may_read_i_lt_n"], r["depends_on_prev_segment"], r["prior_dma_in_lines"]))
print("judge2_pass =", d["judge2_pass"])
print()
print("conclusion =", json.dumps(d["conclusion"], ensure_ascii=False))
print()
print("== 读点理由（逐条）==")
for r in d["read_points"]:
    print("L%-4d %s | %s" % (r["line"], r["text"][:60], r["why"]))
