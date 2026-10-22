#!/usr/bin/env python3
# L-07 判据1&2 动态取证：在 /tmp 副本的 kernel 里给回代段的每个 ubX/ubCol 访问点加"索引守卫"
#   守卫做两件事：① 记录实际访问的最大下标  ② 任何 idx >= n 的访问计数（应为 0）
# 末尾 PRINTF 输出：m n mp maxX maxCol violX violCol
# 只在 /tmp 副本上改，不动项目树。
import sys

SRC = "/tmp/vm3-L-07/work/submit/code/op_kernel/linalg_lstsq.cpp"
DST = "/tmp/vm3-L-07/dyn/submit/code/op_kernel/linalg_lstsq.cpp"

s = open(SRC, encoding="utf-8").read()

# 1) 守卫原语
helper_anchor = "__aicore__ inline uint32_t alignUp8(uint32_t x) { return (x + 7u) & ~7u; }\n"
assert s.count(helper_anchor) == 1
helper = helper_anchor + """
// ── L-07 动态索引守卫（仅 /tmp 取证副本）────────────────────────────────
__aicore__ inline float l07_get(AscendC::LocalTensor<float> &t, uint32_t i, uint32_t n,
                               uint32_t &mx, uint32_t &vl) {
    if (i >= n) ++vl;
    if (i + 1u > mx) mx = i + 1u;
    return t.GetValue(i);
}
__aicore__ inline void l07_set(AscendC::LocalTensor<float> &t, uint32_t i, float v, uint32_t n,
                               uint32_t &mx, uint32_t &vl) {
    if (i >= n) ++vl;
    if (i + 1u > mx) mx = i + 1u;
    t.SetValue(i, v);
}
// ───────────────────────────────────────────────────────────────────────
"""
s = s.replace(helper_anchor, helper)

# 2) 回代段：声明计数器
decl_anchor = "        for (uint32_t c = 0; c < mK; ++c) {\n            const uint64_t bCol = btBase + (uint64_t)c * mMp;"
assert s.count(decl_anchor) == 1
s = s.replace(
    decl_anchor,
    "        uint32_t dbgMaxX = 0, dbgMaxC = 0, dbgViolX = 0, dbgViolC = 0, dbgN = 0;\n"
    + decl_anchor,
)

# 3) 回代段：替换 6 个访问点（逐个断言唯一）
reps = [
    (
        "                const float xj = ubX.GetValue((uint32_t)jj) / ubCol.GetValue((uint32_t)jj);\n"
        "                ubX.SetValue((uint32_t)jj, xj);\n",
        "                ++dbgN;\n"
        "                const float xj = l07_get(ubX, (uint32_t)jj, mN, dbgMaxX, dbgViolX) /\n"
        "                                  l07_get(ubCol, (uint32_t)jj, mN, dbgMaxC, dbgViolC);\n"
        "                l07_set(ubX, (uint32_t)jj, xj, mN, dbgMaxX, dbgViolX);\n",
    ),
    (
        "                    ubX.SetValue(i, ubX.GetValue(i) - ubCol.GetValue(i) * xj);\n",
        "                    ++dbgN;\n"
        "                    l07_set(ubX, i,\n"
        "                            l07_get(ubX, i, mN, dbgMaxX, dbgViolX) -\n"
        "                                l07_get(ubCol, i, mN, dbgMaxC, dbgViolC) * xj,\n"
        "                            mN, dbgMaxX, dbgViolX);\n",
    ),
    (
        "                ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i));\n",
        "                ubSol.SetValue((uint64_t)i * mK + c, l07_get(ubX, i, mN, dbgMaxX, dbgViolX));\n",
    ),
]
for old, new in reps:
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)

# 4) 回代段结束处打印
tail_anchor = """            for (uint32_t i = 0; i < mN; ++i) {
                ubSol.SetValue((uint64_t)i * mK + c, l07_get(ubX, i, mN, dbgMaxX, dbgViolX));
            }
        }
        // 一次性写 solution"""
assert s.count(tail_anchor) == 1
s = s.replace(
    tail_anchor,
    """            for (uint32_t i = 0; i < mN; ++i) {
                ubSol.SetValue((uint64_t)i * mK + c, l07_get(ubX, i, mN, dbgMaxX, dbgViolX));
            }
        }
        AscendC::PRINTF("[L07DBG] m=%d n=%d mp=%d k=%d maxXIdx=%d maxColIdx=%d violX=%d violCol=%d nlane=%d\\n",
                        (int32_t)mA, (int32_t)mN, (int32_t)mMp, (int32_t)mK,
                        (int32_t)dbgMaxX, (int32_t)dbgMaxC,
                        (int32_t)dbgViolX, (int32_t)dbgViolC, (int32_t)dbgN);
        // 一次性写 solution""",
)

open(DST, "w", encoding="utf-8").write(s)
print("patched ->", DST)
print("diff 概览（与源文件）:")
import difflib
for line in difflib.unified_diff(
    open(SRC, encoding="utf-8").read().splitlines(),
    s.splitlines(),
    fromfile="orig",
    tofile="dyn",
    lineterm="",
    n=1,
):
    print(line)
