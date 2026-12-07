#!/usr/bin/env python3
"""交付前自检：结构、行数、占位符、禁用的时间单位。结果写 logs/verify.txt。"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
p = HERE.parent / "W571y_SIZE_BUG_SWEEP.md"
raw = p.read_bytes()
t = raw.decode("utf-8")
L = t.splitlines()
OUT = []


def say(*a):
    OUT.append(" ".join(str(x) for x in a))


say("bytes", len(raw), "chars", len(t), "lines", len(L), "BOM", raw[:3] == b"\xef\xbb\xbf")
say("heads:", [l for l in L if l.startswith("## ")])
rows = [l for l in L if re.match(r"^\| \d+ \| '(L|U)' \| ", l)]
say("§1 data rows:", len(rows), "(期望 1024)")
say("其中加粗(FAIL)行:", len([l for l in rows if "**" in l]), "(期望 515)")
say("placeholders left:", "{{" in t, "| tab:", "\t" in t, "| CRLF:", "\r\n" in t)

for pat in [r"\d\s*ms\b", r"\bms\b", r"µs", r"μs", r"\bns\b", r"毫秒", r"微秒", r"纳秒",
            r"\bus\b", r"\d+us\b"]:
    m = re.findall(pat, t)
    if m:
        say("TIME-UNIT HIT", pat, len(m))
say("time-unit check done")

for k in ["B1", "B2", "B3", "B4", "B5", "B6", "var_FIXM", "var_FIXMA", "kmax_ref",
          "58dcfc508c1def90dc5311b3d8998aef", "32528405f0076d22b99dca1c749a3c48",
          "684ed719750ccc42682a9fad7af88be1", "§0", "§1", "§7", "§8"]:
    if k not in t:
        say("MISSING", k)
say("content check done")

i = L.index("## §0 结论七行")
say("§0 区块行数(含标题与分隔):", 0)
blk = L[i:L.index("## §1 判据、口径、以及完整 1024 格扫描表")]
say("§0 raw:", len(blk))
say("§0 列表项数:", len([l for l in blk if re.match(r"^\d\. ", l)]))
say("§0 首项:", [l for l in blk if l.startswith("1. ")][0][:120])
say("--- 分节行数 ---")
for j, l in enumerate(L):
    if l.startswith("## "):
        say("  ", j + 1, l)

(HERE / "logs" / "verify.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
