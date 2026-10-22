#!/usr/bin/env python3
# [W33 / VP-608 / B3] 生成变体：基线 W32-V712 → 列均衡 ubS 双字(hi/lo) + invS 双字 + 位掩码守卫
#
# 用法： python3 01-make_variant.py <out_dir>
#   出参：<out_dir>/code/op_kernel/linalg_lstsq.cpp（其余文件从基线整树复制）
# 纪律：只读基线 work/W32-V712-nonzero-clear/code，写 <out_dir>（调用方传 /tmp/vm3-VP-608-code 或 work/<variant>/code）。
import os
import shutil
import sys

BASE = "/home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code"
out = sys.argv[1]
dst = os.path.join(out, "code")
if os.path.isdir(dst):
    shutil.rmtree(dst)
shutil.copytree(BASE, dst)
p = os.path.join(dst, "op_kernel", "linalg_lstsq.cpp")
src = open(p, encoding="utf-8").read()

def sub(old, new, tag):
    global src
    n = src.count(old)
    assert n == 1, f"{tag}: anchor count={n} (expected 1)"
    src = src.replace(old, new)
    print(f"[ok] {tag}")

# ---------------------------------------------------------------- 1) helper
ANCHOR_DLAPY2 = "// [W29-V707] LAPACK dlapy2"
HELPER = r'''// [W33-VP-608 / B3] f32 双字工具（列均衡与回代缩放两段共用）。
//   基线 W32-V712 的 invS = fl(1/s_j) 只带 24 位相对精度；这里把 invS 拆成 (r, re) 两个字，
//   消费者用 x*r + x*re（一阶修正）即得 ~48 位精度的缩放因子。
//   tprod 为 Dekker TwoProduct：p + pe == a*b（f32 精确）。Veltkamp 拆分 SPLIT=2^12+1。
__aicore__ inline void tprod(float a, float b, float &p, float &pe) {
    p = a * b;
    constexpr float SPLIT = 4097.0f;      // 2^12 + 1
    const float ca = SPLIT * a;
    const float ah = ca - (ca - a);
    const float al = a - ah;
    const float cb = SPLIT * b;
    const float bh = cb - (cb - b);
    const float bl = b - bh;
    pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// 双字倒数：输入 s = hi + lo（hi 为主字、lo 为低字），输出 r + re ≈ 1/s。
//   t   = fl(1/hi)                       （24 位）
//   rem = (1 - t*hi) - lo*t              （用 tprod 拿到 t*hi 的精确残差，rem 为 1 - s*t 的一阶值）
//   r   = fl(t + t*rem)                  牛顿一步后的主字
//   re  = (t - r) + t*rem                Fast2Sum 余项（精确，无二次舍入）
__aicore__ inline void tinv2(float hi, float lo, float &r, float &re) {
    const float t = 1.0f / hi;
    float p, pe;
    tprod(hi, t, p, pe);
    const float rem = ((1.0f - p) - pe) - lo * t;
    const float adj = t * rem;
    r = t + adj;
    re = (t - r) + adj;
}

// IEEE-754 指数域全 1 判定（Inf 或 NaN），位掩码形式：不用「float 与自身自比较」，
//   避免 AIV 编译器 fast-math 把 NaN 检测折成常量。
__aicore__ inline bool f32_nonfinite(float x) {
    union { float f; uint32_t u; } cv;
    cv.f = x;
    return (cv.u & 0x7F800000U) == 0x7F800000U;
}

'''
sub(ANCHOR_DLAPY2, HELPER + ANCHOR_DLAPY2, "helper 插入（tprod/tinv2/f32_nonfinite）")

# ---------------------------------------------------------------- 2) tS 变大：hi[0,mN) + lo[mN,2mN)
sub(
    "        pipe.InitBuffer(tS, ((mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u);",
    "        // [W33-VP-608 / B3] 列均衡 ubS 双字：ubS[0,mN) = hi，ubS[mN,2mN) = lo。\n"
    "        //   仍只 InitBuffer 一次（batch>1 反复 InitBuffer 会撞 UB 上限，见上）；不新增 TBuf、不改 SolveOne 签名。\n"
    "        pipe.InitBuffer(tS, ((2u * mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u);",
    "tS 双字分配",
)

# ---------------------------------------------------------------- 3) 段 0：s_j 写 hi/lo
sub(
    """        for (uint32_t c = 0; c < mN; ++c) {
            ubS.SetValue(c, 0.0f);
        }""",
    """        // [W33-VP-608 / B3] hi 与 lo 同时清零：lo 是 s_j 的双字低字。
        for (uint32_t c = 0; c < mN; ++c) {
            ubS.SetValue(c, 0.0f);
            ubS.SetValue((uint64_t)(mN + c), 0.0f);
        }""",
    "段0 清零 hi/lo",
)
sub(
    "                    if (av > ubS.GetValue(c)) ubS.SetValue(c, av);",
    "                    // max 是精确选择（无舍入）⇒ 换主字时低字置 0，双字对 (hi,lo) 始终精确等于 s_j\n"
    "                    if (av > ubS.GetValue(c)) {\n"
    "                        ubS.SetValue(c, av);\n"
    "                        ubS.SetValue((uint64_t)(mN + c), 0.0f);\n"
    "                    }",
    "段0 max 写 hi/lo",
)

# ---------------------------------------------------------------- 4) 段 1b：AT 缩放用双字 invS
sub(
    """        for (uint32_t c = 0; c < mN; ++c) {
            const float sj = ubS.GetValue(c);
            const float inv = (sj > 1e-30f) ? (1.0f / sj) : 1e30f;
            const uint64_t colA = atBase + (uint64_t)c * mMp;""",
    """        for (uint32_t c = 0; c < mN; ++c) {
            const float sj = ubS.GetValue(c);
            const float sjLo = ubS.GetValue((uint64_t)(mN + c));
            // [W33-VP-608 / B3] invS 双字 + 位掩码守卫：指数域全 1（Inf/NaN）⇒ 1.0f（不再放大成 1e30）。
            float inv = 1.0f, invLo = 0.0f;
            if (f32_nonfinite(sj)) {
                inv = 1.0f;
                invLo = 0.0f;
            } else if (sj > 1e-30f) {
                tinv2(sj, sjLo, inv, invLo);
            } else {
                inv = 1e30f;   // 全 0 列：0*1e30=0，不产生 NaN（W17-V76 原语义保留）
                invLo = 0.0f;
            }
            const uint64_t colA = atBase + (uint64_t)c * mMp;""",
    "段1b invS 双字+守卫",
)
sub(
    """            for (uint32_t i = 0; i < mA; ++i) {
                ubCol.SetValue(i, ubCol.GetValue(i) * inv);
            }""",
    """            for (uint32_t i = 0; i < mA; ++i) {
                // 双字缩放：x*inv 为主项，x*invLo 为一阶修正（invS 的 48 位尾）
                const float xv = ubCol.GetValue(i);
                ubCol.SetValue(i, xv * inv + xv * invLo);
            }""",
    "段1b 双字缩放",
)

# ---------------------------------------------------------------- 5) 段 4：回代反缩放用双字 invS + 守卫
sub(
    """                const float si = ubS.GetValue(i);
                const float invS = (si > 1e-30f) ? (1.0f / si) : 1e30f;
                ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);""",
    """                const float si = ubS.GetValue(i);
                const float siLo = ubS.GetValue((uint64_t)(mN + i));
                // [W33-VP-608 / B3] 回代缩放段：invS 双字 + 与段 1b 同一套位掩码守卫
                float invS = 1.0f, invSLo = 0.0f;
                if (f32_nonfinite(si)) {
                    invS = 1.0f;
                    invSLo = 0.0f;
                } else if (si > 1e-30f) {
                    tinv2(si, siLo, invS, invSLo);
                } else {
                    invS = 1e30f;
                    invSLo = 0.0f;
                }
                const float xv = ubX.GetValue(i);
                ubSol.SetValue((uint64_t)i * mK + c, xv * invS + xv * invSLo);""",
    "段4 双字反缩放+守卫",
)

open(p, "w", encoding="utf-8").write(src)
print(f"[done] {p}")
