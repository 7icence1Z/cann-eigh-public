#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C-10 变体生成：复制 SolveOne -> SolveOneAlt（函数体逐字节相同，仅函数名 + PRINTF 前缀），
Process 循环按 (b & 1u) 偶奇分派。

用法: make_variant.py <path/to/linalg_lstsq.cpp>
"""
import sys

p = sys.argv[1]
src = open(p, encoding="utf-8").read()

# 1) 定位 SolveOne 定义块（含尾部换行）
start_marker = "    __aicore__ inline void SolveOne(uint32_t b,"
end_marker = "\n\n    uint32_t mA = 0, mN = 0"
i = src.index(start_marker)
j = src.index(end_marker, i)
body = src[i:j]                      # SolveOne 完整定义（逐字节）

# 2) 派生 SolveOneAlt：仅改函数名 + 内部 PRINTF 前缀 P -> Q
alt = body.replace("void SolveOne(uint32_t b,", "void SolveOneAlt(uint32_t b,", 1)
alt = alt.replace('AscendC::PRINTF("P', 'AscendC::PRINTF("Q')
assert alt != body
assert 'AscendC::PRINTF("P' not in alt

# 3) 插入 SolveOneAlt 到 SolveOne 之后
src = src[:j] + "\n\n" + alt + src[j:]

# 4) Process 内偶奇分派
old_dispatch = """            AscendC::PRINTF("P1 solve b=%d\\n", (int32_t)b);
            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
            AscendC::PRINTF("P9 done b=%d\\n", (int32_t)b);"""
new_dispatch = """            if ((b & 1u) == 0u) {
                AscendC::PRINTF("P1 solve b=%d\\n", (int32_t)b);
                SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
                AscendC::PRINTF("P9 done b=%d\\n", (int32_t)b);
            } else {
                AscendC::PRINTF("Q1 solve b=%d\\n", (int32_t)b);
                SolveOneAlt(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
                AscendC::PRINTF("Q9 done b=%d\\n", (int32_t)b);
            }"""
assert src.count(old_dispatch) == 1
src = src.replace(old_dispatch, new_dispatch)

open(p, "w", encoding="utf-8").write(src)
print("[ok] wrote", p)
