#!/usr/bin/env python3
"""检查所有 markdown 表格的行列一致性（单元格里未转义的 | 会被抓出来）。"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
t = (HERE.parent / "W571y_SIZE_BUG_SWEEP.md").read_text(encoding="utf-8")
L = t.splitlines()
OUT = []
i = 0
tbl = 0
while i < len(L):
    if L[i].startswith("|"):
        j = i
        while j < len(L) and L[j].startswith("|"):
            j += 1
        blk = L[i:j]
        tbl += 1
        cnt = [l.count("|") - l.count("\\|") for l in blk]
        base = cnt[0]
        bad = [(i + k + 1, c) for k, c in enumerate(cnt) if c != base]
        if bad:
            OUT.append("表%d（第 %d 行起）列数基准 %d，异常行: %s" % (tbl, i + 1, base, bad[:6]))
            for ln, _ in bad[:3]:
                OUT.append("    L%d: %s" % (ln, L[ln - 1][:150]))
        i = j
    else:
        i += 1
OUT.append("表格总数 %d" % tbl)
(HERE / "logs" / "tablecheck.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
