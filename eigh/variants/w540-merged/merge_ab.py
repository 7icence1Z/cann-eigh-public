# -*- coding: utf-8 -*-
r"""A(W536 逆迭代) + B(w533 S1/S1b 段1/段5 合批) 三方合包

base  = work\w525\lean4\op_kernel\linalg_eigh.cpp   （两边共同的底座）
ours  = work\w533\wy1\op_kernel\linalg_eigh.cpp     （B）
theirs= work\w536\invit\pkg\op_kernel\linalg_eigh.cpp（A）

只有 3 处冲突，全是「同位置各自新增」/「同一行各加一项」，按下面的解析规则合成：
  c1  base idx 3644 插入点：B 的 M1DALineRbFloats + A 的 M1DALineInvitFloats 顺序拼接
  c2  base idx [3647,3648) 同一行 return：两个项合并成一条 return
  c3  base idx 3769 插入点：B 的合批 helper + A 的逆迭代 helper 顺序拼接
其余 14(B) + 5(A) 处互不重叠，直接按 base 坐标拼接。
"""
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = r"D:\cann2026\work\w525\lean4\op_kernel\linalg_eigh.cpp"
OURS = r"D:\cann2026\work\w533\wy1\op_kernel\linalg_eigh.cpp"
THEIRS = r"D:\cann2026\work\w536\invit\pkg\op_kernel\linalg_eigh.cpp"
OUT = r"D:\cann2026\work\w540\merged\op_kernel\linalg_eigh.cpp"

import difflib
import os

C_INS1 = 3644
C_REP = (3647, 3648)
C_INS2 = 3769


def read_lines(path):
    with open(path, "rb") as f:
        raw = f.read()
    text = raw.decode("utf-8", "replace")
    crlf = text.count("\r\n")
    lf = text.count("\n")
    eol = "\r\n" if crlf and crlf == lf else "\n"
    lines = text.replace("\r\n", "\n").split("\n")
    tail = text.endswith("\n")
    if tail:
        lines = lines[:-1]
    return lines, eol, tail


def hunks(base, other):
    sm = difflib.SequenceMatcher(None, base, other, autojunk=False)
    return [(i1, i2, other[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


base, eol, tail = read_lines(BASE)
hb = hunks(base, read_lines(OURS)[0])
ha = hunks(base, read_lines(THEIRS)[0])

print("base %d 行 / ours(B) %d 处 / theirs(A) %d 处" % (len(base), len(hb), len(ha)))

used_b, used_a = set(), set()
resolved = []

# ---- c1：同一插入点，两个 Floats 助手 ----
for i, h in enumerate(hb):
    if h[0] == h[1] == C_INS1:
        used_b.add(i)
        rb = h[2]
for i, h in enumerate(ha):
    if h[0] == h[1] == C_INS1:
        used_a.add(i)
        it = h[2]
resolved.append((C_INS1, C_INS1, rb + it))

# ---- c2：同一行 return，两个项合并 ----
for i, h in enumerate(hb):
    if (h[0], h[1]) == C_REP:
        used_b.add(i)
for i, h in enumerate(ha):
    if (h[0], h[1]) == C_REP:
        used_a.add(i)
indent = "           "
resolved.append((C_REP[0], C_REP[1], [
    "    return 2 * n * pad + 8 + M1DALineVpFloats(n) + 12 * pad + M1DALineS6Floats(n)",
    indent + "+ M1DALineRbFloats(n) + M1DALineInvitFloats(n);",
    ]))

# ---- c3：同一插入点，两批 helper ----
for i, h in enumerate(hb):
    if h[0] == h[1] == C_INS2:
        used_b.add(i)
        blk_b = h[2]
for i, h in enumerate(ha):
    if h[0] == h[1] == C_INS2:
        used_a.add(i)
        blk_a = h[2]
resolved.append((C_INS2, C_INS2, blk_b + blk_a))

print("解析 %d 处冲突；未用的 B 块 %d / A 块 %d"
      % (len(resolved), len(hb) - len(used_b), len(ha) - len(used_a)))

allh = [h for i, h in enumerate(hb) if i not in used_b] + \
       [h for i, h in enumerate(ha) if i not in used_a] + resolved

# 冲突自检：解析后必须严格不重叠
allh.sort(key=lambda h: (h[0], h[1], len(h[2])))
cur = 0
for s, e, _ in allh:
    if s < cur:
        print("!!! 仍有重叠：起点 %d < 已推进到 %d !!!" % (s, cur))
        sys.exit(2)
    cur = e
print("无重叠：%d 个块" % len(allh))

out, cur = [], 0
for s, e, new in allh:
    out.extend(base[cur:s])
    out.extend(new)
    cur = e
out.extend(base[cur:])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
text = eol.join(out) + (eol if tail else "")
with open(OUT, "wb") as f:
    f.write(text.encode("utf-8"))
print("写出 %s" % OUT)
print("行数 %d（base %d，B +%d，A +%d）"
      % (len(out), len(base), len(read_lines(OURS)[0]) - len(base), len(read_lines(THEIRS)[0]) - len(base)))
print("字节 %d" % len(text.encode("utf-8")))
