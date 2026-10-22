#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C-10 严格核验：
 1) SolveOne 与 SolveOneAlt 函数体归一化后逐字节相同（仅函数名 + PRINTF 前缀不同）
 2) Process 内存在 (b & 1u) == 0u 的偶奇分派到两个函数
 3) PRINTF 计数 >= 7
用法: verify_variant.py <linalg_lstsq.cpp>
"""
import hashlib
import re
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
start = "    __aicore__ inline void SolveOne(uint32_t b,"
end = "\n\n    uint32_t mA = 0, mN = 0"
i = s.index(start)
i2 = s.index("    __aicore__ inline void SolveOneAlt(uint32_t b,")
one = s[i:i2].rstrip()
j2 = s.index(end, i2)
alt = s[i2:j2].rstrip()

norm_one = one
norm_alt = alt.replace("void SolveOneAlt(uint32_t b,", "void SolveOne(uint32_t b,", 1)
norm_alt = norm_alt.replace('AscendC::PRINTF("Q', 'AscendC::PRINTF("P')
h1 = hashlib.sha256(norm_one.encode()).hexdigest()
h2 = hashlib.sha256(norm_alt.encode()).hexdigest()

print("[1] SolveOne lines=%d  SolveOneAlt lines=%d" % (one.count("\n") + 1, alt.count("\n") + 1))
print("[1] sha256(norm SolveOne)    =", h1)
print("[1] sha256(norm SolveOneAlt)  =", h2)
print("[1] BODY_IDENTICAL =", h1 == h2)

# 差异行（归一化后应为 0）
d = []
a, b = norm_one.split("\n"), norm_alt.split("\n")
if len(a) != len(b):
    print("[1] LINE_COUNT_DIFF", len(a), len(b))
for k in range(min(len(a), len(b))):
    if a[k] != b[k]:
        d.append((k + 1, a[k], b[k]))
print("[1] differing_lines_after_norm =", len(d))
for k, x, y in d[:10]:
    print("    L%d\n      one: %s\n      alt: %s" % (k, x, y))

# 2) 分派
k = s.index("if ((b & 1u) == 0u) {")
blk = s[k:k + 700]
print("[2] DISPATCH_FOUND =", True)
if True:
    print("[2] even_branch_has_SolveOne    =", re.search(r"\bSolveOne\(", blk) is not None)
    print("[2] even_branch_has_P1_P9       =", '"P1 solve' in blk and '"P9 done' in blk)
    print("[2] odd_branch_has_SolveOneAlt  =", "SolveOneAlt(" in blk)
    print("[2] odd_branch_has_Q1_Q9        =", '"Q1 solve' in blk and '"Q9 done' in blk)

# 3) PRINTF
print("[3] PRINTF_COUNT =", s.count("PRINTF("))

# 4) 数值算法指纹：确认 tsum_add/alpha/beta/residuals 相关行两份都在
for pat in ["tsum_add(ss, ssC, v * v)", "const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;",
            "const float beta = 2.0f / vtv;", "const float r = ubCol.GetValue(i) - ubC.GetValue(i);"]:
    print("[4] count(%s) = %d" % (pat[:40], s.count(pat)))
