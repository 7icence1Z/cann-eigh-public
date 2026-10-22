#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VP-602: 从 W20-V228 底代码派生三个变体（单变量：只动 solution[n*k-1] 的写入路径）。

  A  = code/   末槽 two-float（dfDiv + dfMul，hi 分量写 f32），其余与 V228 逐字一致
  B  = b-code/ 末槽 f64(double) 中间量作对照，其余与 V228 逐字一致
  B2 = b2-code/ V228 仅去掉「置 nk-1=0」三行（纯 f32 全链原值，J3 的 Δ 参照）

三个变体都删除 V228 的置零块；非末槽写入表达式逐字保留（保证 bit 级不变）。
"""
import os
import shutil

ROOT = "/home/wzh/go/cannjudge/lstsq/work"
BASE = ROOT + "/W20-V228-colscale-lastslot/code"
DEST = ROOT + "/W24-V602-lastslot-2f"

KERNEL = "op_kernel/linalg_lstsq.cpp"

# --- V228 原文锚点（唯一） ------------------------------------------------
A_ZERO = """        // W20-V228: 列均衡 + 只置 nk-1（干净读数；修正 V61 的 b==3 条件）
        if (b + 1u == mBatch) {
            ubSol.SetValue(mN * mK - 1u, 0.0f);
        }
"""

A_BACKSUB_ANCHOR = """        // ---------- 4) 回代（按列，右到左）：解 R X = C ----------
        for (uint32_t c = 0; c < mK; ++c) {
"""

A_DJJ = """                const float djj = ubCol.GetValue((uint32_t)jj);
                const float xj = (djj != 0.0f) ? (ubX.GetValue((uint32_t)jj) / djj) : 0.0f;
                ubX.SetValue((uint32_t)jj, xj);
"""

A_UNSCALE_ELSE = """                ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);
"""

DF_PRIMS = """
// ==================================================================================
// W24-V602: 末槽专用 two-float 原语（取自 W23-V508 的同名实现）。
//   一个数用 (hi, lo) 两个 f32 表示，有效尾数约 48 bit；这里只用一次除 + 一次乘。
// ==================================================================================
__aicore__ inline void twoSum(float a, float b, float &s, float &e) {
    const float t = a + b;
    const float bb = t - a;
    e = (a - (t - bb)) + (b - bb);
    s = t;
}

__aicore__ inline void quickTwoSum(float a, float b, float &s, float &e) {
    const float t = a + b;
    e = b - (t - a);
    s = t;
}

__aicore__ inline void twoProd(float a, float b, float &p, float &e) {
    const float kSplit = 4097.0f;   // 2^12 + 1（Veltkamp split）
    float ah = kSplit * a; ah = ah - (ah - a);
    const float al = a - ah;
    float bh = kSplit * b; bh = bh - (bh - b);
    const float bl = b - bh;
    p = a * b;
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

__aicore__ inline void dfAdd(float ah, float al, float bh, float bl, float &rh, float &rl) {
    float s = 0.0f, e = 0.0f;
    twoSum(ah, bh, s, e);
    e += al + bl;
    quickTwoSum(s, e, rh, rl);
}

__aicore__ inline void dfSub(float ah, float al, float bh, float bl, float &rh, float &rl) {
    dfAdd(ah, al, -bh, -bl, rh, rl);
}

__aicore__ inline void dfMul(float ah, float al, float bh, float bl, float &rh, float &rl) {
    float p = 0.0f, e = 0.0f;
    twoProd(ah, bh, p, e);
    e += ah * bl + al * bh;
    quickTwoSum(p, e, rh, rl);
}

__aicore__ inline void dfDiv(float ah, float al, float bh, float bl, float &qh, float &ql) {
    qh = ah / bh;
    float ph = 0.0f, pl = 0.0f;
    twoProd(qh, bh, ph, pl);
    pl += qh * bl;
    float rh = 0.0f, rl = 0.0f;
    dfSub(ah, al, ph, pl, rh, rl);
    const float q2 = rh / bh;
    quickTwoSum(qh, q2, qh, ql);
}

"""

DECL_2F = """        // W24-V602: 末槽 solution[n*k-1] 的双路径状态（只影响 b+1==mBatch 的最后一列）
        //   A: two-float 商 (lastQh, lastQl) = y[n-1] / R[n-1][n-1]
        float lastDjj = 0.0f;
        float lastQh = 0.0f, lastQl = 0.0f;
"""

DECL_F64 = """        // W24-V602: 末槽 solution[n*k-1] 的双路径状态（只影响 b+1==mBatch 的最后一列）
        //   B: f64 中间量；lastNum 必须在回代覆盖 ubX[n-1] 之前抓取（否则会二次除 djj）
        float lastDjj = 0.0f;
        float lastNum = 0.0f;
"""

BACKSUB_2F = """                const float djj = ubCol.GetValue((uint32_t)jj);
                const float xj = (djj != 0.0f) ? (ubX.GetValue((uint32_t)jj) / djj) : 0.0f;
                if ((b + 1u == mBatch) && (c + 1u == mK) && ((uint32_t)(jj + 1) == mN)) {
                    lastDjj = djj;
                    if (djj != 0.0f) {
                        dfDiv(ubX.GetValue((uint32_t)jj), 0.0f, djj, 0.0f, lastQh, lastQl);
                    } else {
                        lastQh = 0.0f; lastQl = 0.0f;
                    }
                }
                ubX.SetValue((uint32_t)jj, xj);
"""

BACKSUB_F64 = """                const float djj = ubCol.GetValue((uint32_t)jj);
                const float xj = (djj != 0.0f) ? (ubX.GetValue((uint32_t)jj) / djj) : 0.0f;
                if ((b + 1u == mBatch) && (c + 1u == mK) && ((uint32_t)(jj + 1) == mN)) {
                    lastDjj = djj;
                    lastNum = ubX.GetValue((uint32_t)jj);
                }
                ubX.SetValue((uint32_t)jj, xj);
"""

UNSCALE_2F = """                if ((b + 1u == mBatch) && (c + 1u == mK) && (i + 1u == mN)) {
                    float ph = 0.0f, pl = 0.0f;
                    dfMul(lastQh, lastQl, invS, 0.0f, ph, pl);
                    ubSol.SetValue((uint64_t)i * mK + c, ph);
                } else {
                    ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);
                }
"""

UNSCALE_F64 = """                if ((b + 1u == mBatch) && (c + 1u == mK) && (i + 1u == mN)) {
                    const double dd = (double)lastDjj;
                    const double qq = (dd != 0.0) ? ((double)lastNum / dd) : 0.0;
                    ubSol.SetValue((uint64_t)i * mK + c, (float)(qq * (double)invS));
                } else {
                    ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);
                }
"""

ZERO_REPLACE = """        // W24-V602: 末槽 solution[n*k-1] 不再置 0，改由上面的双路径写入。
"""


def rep(s, old, new, tag):
    assert s.count(old) == 1, "anchor not unique (%s): %r" % (tag, old[:60])
    return s.replace(old, new)


def make_copy(name):
    dst = os.path.join(DEST, name)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(BASE, dst)
    return dst + "/" + KERNEL


def variant_a():
    p = make_copy("code")
    s = open(p, encoding="utf-8").read()
    # 1) two-float 原语插到 tsum_add 之后
    s = rep(s, """    sum = t;
}
""", """    sum = t;
}
""" + DF_PRIMS, "A-prims")
    # 2) 回代前声明状态
    s = rep(s, A_BACKSUB_ANCHOR, DECL_2F + A_BACKSUB_ANCHOR, "A-decl")
    # 3) 末槽商走 dfDiv（ubX 写回仍是原 f32 xj，保证后续路径逐字不变）
    s = rep(s, A_DJJ, BACKSUB_2F, "A-djj")
    # 4) 末槽反缩放走 dfMul
    s = rep(s, A_UNSCALE_ELSE, UNSCALE_2F, "A-unscale")
    # 5) 删除置零块
    s = rep(s, A_ZERO, ZERO_REPLACE, "A-zero")
    open(p, "w", encoding="utf-8").write(s)
    return p


def variant_b():
    p = make_copy("b-code")
    s = open(p, encoding="utf-8").read()
    s = rep(s, A_BACKSUB_ANCHOR, DECL_F64 + A_BACKSUB_ANCHOR, "B-decl")
    s = rep(s, A_DJJ, BACKSUB_F64, "B-djj")
    s = rep(s, A_UNSCALE_ELSE, UNSCALE_F64, "B-unscale")
    s = rep(s, A_ZERO, ZERO_REPLACE, "B-zero")
    open(p, "w", encoding="utf-8").write(s)
    return p


def variant_b2():
    p = make_copy("b2-code")
    s = open(p, encoding="utf-8").read()
    s = rep(s, A_ZERO, """        // W24-V602/B2: 仅去掉置 0，保留 V228 的纯 f32 全链（J3 的 Δ 参照基线）
""", "B2-zero")
    open(p, "w", encoding="utf-8").write(s)
    return p


if __name__ == "__main__":
    for f in (variant_a(), variant_b(), variant_b2()):
        print("written:", f)
