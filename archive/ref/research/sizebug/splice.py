#!/usr/bin/env python3
"""把生成的表拼进 W571y_SIZE_BUG_SWEEP.md 的占位符。"""
import io
import re

HERE = __import__("pathlib").Path(__file__).resolve().parent
REPORT = HERE.parent / "W571y_SIZE_BUG_SWEEP.md"
TABLE1 = (HERE / "logs" / "table1.md").read_text(encoding="utf-8").splitlines()

# 切成 4 块（去掉每块自带的 ### 标题行 + 紧随的空行）
starts = [i for i, l in enumerate(TABLE1) if l.startswith("###")]
starts.append(len(TABLE1))
blocks = []
for a, b in zip(starts, starts[1:]):
    body = TABLE1[a:b]
    body = body[1:]                       # 去掉 '### 1.x ...'
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    blocks.append("\n".join(body))
assert len(blocks) == 4, len(blocks)

# 簇谱 FAIL 明细：只取 cluster_summary.md 里带 ** 的行
cs = (HERE / "logs" / "cluster_summary.md").read_text(encoding="utf-8").splitlines()
clu2 = cs[:next(i for i, l in enumerate(cs) if l.startswith("== 族 cluster"))]
fail_rows = [l for l in clu2 if l.startswith(" | ") and "**" in l]
hdr = [l for l in clu2 if l.startswith(" | n |")][0]
sep = [l for l in clu2 if l.startswith(" |---")][0]
# 收集 orig 与 FIXM 两列的 FAIL 格（FIXMA 全 0，留着看对照）
sel = []
for l in fail_rows:
    cells = [c.strip() for c in l.strip().strip("|").split("|")]
    n = cells[0]
    if any("**" in c for c in cells[3:]):
        sel.append(l)
cluster_tbl = "\n".join([hdr, sep] + sel)
print("clu2 FAIL rows:", len(sel))

text = REPORT.read_text(encoding="utf-8")
for k, body in enumerate(blocks, 1):
    key = "{{TABLE1_%d}}" % k
    assert key in text, key
    text = text.replace(key, body)
assert "{{CLUSTER}}" in text
text = text.replace("{{CLUSTER}}", cluster_tbl)
assert "{{" not in text, re.findall(r"\{\{[^}]*\}\}", text)
REPORT.write_text(text, encoding="utf-8")
raw = REPORT.read_bytes()
print("bytes:", len(raw), "BOM:", raw[:3] == b"\xef\xbb\xbf", "lines:", text.count("\n") + 1)
