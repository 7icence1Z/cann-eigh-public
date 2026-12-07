#!/usr/bin/env python3
"""造一个「只加观测、不改算术」的探针变体 var_probe。

纪律：**绝不修改 kernel 源码**；var_orig 是 `work\\w607\\pkg_vT\\op_kernel\\linalg_eigh.cpp`
的逐字节副本，本脚本只在它上面插文件级计数器与 ++。计数器在进程退出时打印（
一个 hostsim 进程 = 一格），必须先用 check_probe_bitequal.py 证明 W/V 与 var_orig
**逐位相同**，这些计数才可引用。
"""
import hashlib
import io
import os
import shutil

R = r"D:\cann2026\ref\research\w571y_stress200"
SRC = r"D:\cann2026\ref\research\w571y_hostsim\var_orig"


def rd(p):
    return io.open(p, "rb").read()


PROBE_HEAD = r'''#include <cstdio>
static long long hs_p_ub[3];   // MGS_UB : gate / dot / renorm
static long long hs_p_gm[3];   // MGS_GM : gate / dot / renorm
static long long hs_p_n2[3];   // N2QR   : 收缩(split) / 迭代上限 / r==0
static long long hs_p_neg;     // normSq 为 NaN 的列数
static long long hs_p_entry[2]; // [0]=M1DSmSolve 进入次数 [1]=M1DALineSolve 进入次数
static long long hs_p_n1;       // M1DSmSolve 的 n<=1 早退分支命中次数
static long long hs_p_al[3];    // aLine 三分支: [0]=Invit [1]=InvitOrth(MGS) [2]=SmallQL(QL-Z 回退)
struct HsProbeFlush {
    ~HsProbeFlush() {
        std::fprintf(stderr, "[PRB] MGS_UB gate=%lld dot=%lld renorm=%lld\n",
                     hs_p_ub[0], hs_p_ub[1], hs_p_ub[2]);
        std::fprintf(stderr, "[PRB] MGS_GM gate=%lld dot=%lld renorm=%lld\n",
                     hs_p_gm[0], hs_p_gm[1], hs_p_gm[2]);
        std::fprintf(stderr, "[PRB] N2QR split=%lld itercap=%lld rzero=%lld nanSq=%lld\n",
                     hs_p_n2[0], hs_p_n2[1], hs_p_n2[2], hs_p_neg);
        std::fprintf(stderr, "[PRB] ENTRY smSolve=%lld aLineSolve=%lld nLE1_branch=%lld\n",
                     hs_p_entry[0], hs_p_entry[1], hs_p_n1);
        std::fprintf(stderr, "[PRB] ALINE invit=%lld invitOrth=%lld smallQL=%lld\n",
                     hs_p_al[0], hs_p_al[1], hs_p_al[2]);
    }
};
static HsProbeFlush hs_p_flush;
'''


def cut(s, marker):
    i = s.index(marker)
    return s[:i], s[i:]


s = rd(os.path.join(SRC, "linalg_eigh.cpp")).decode("utf-8")

# ---- 分区：N2QR(5268) 在 MGS_UB(6449) 之前，MGS_GM(6490) 最后 ----
i_ub = s.index("__aicore__ inline void PostMGSAndNormalizeCols(LocalTensor<float>& Qout, int64_t n) {")
i_gm = s.index("__aicore__ inline void PostMGSAndNormalizeColsGm(")
assert i_ub < i_gm
n2_zone, ub_zone, gm_zone = s[:i_ub], s[i_ub:i_gm], s[i_gm:]


def rep(zone, old, new, n_expect, tag):
    got = zone.count(old)
    assert got == n_expect, (tag, got, n_expect)
    return zone.replace(old, new)


GATE = "        if (EighAbsF(normSq - 1.0f) > 5e-5f) {\n"
DOT = "                if (EighAbsF(dot) > 1e-5f) {\n"
REN = "        if (EighAbsF(normSq - 1.0f) > 1e-6f && normSq > 1e-30f) {\n"

ub_zone = rep(ub_zone, GATE, GATE + "            ++hs_p_ub[0];\n", 1, "gate_ub")
ub_zone = rep(ub_zone, DOT, DOT + "                    ++hs_p_ub[1];\n", 1, "dot_ub")
ub_zone = rep(ub_zone, REN, REN + "            ++hs_p_ub[2];\n", 1, "ren_ub")
ub_zone = rep(ub_zone, "        if (normSq != normSq) continue;\n",
              "        if (normSq != normSq) { ++hs_p_neg; continue; }\n", 1, "nan_ub")

gm_zone = rep(gm_zone, GATE, GATE + "            ++hs_p_gm[0];\n", 1, "gate_gm")
gm_zone = rep(gm_zone, DOT, DOT + "                    ++hs_p_gm[1];\n", 1, "dot_gm")
gm_zone = rep(gm_zone, REN, REN + "            ++hs_p_gm[2];\n", 1, "ren_gm")

# N2QR：3 份同形代码（串行 + 两个并行变体），全部打点，blocks=1 只有串行那份跑
n2_zone = rep(n2_zone, "if (L == t) { done = true; break; }",
              "if (L == t) { ++hs_p_n2[0]; done = true; break; }", 3, "split")
n2_zone = rep(n2_zone, "if (iter++ >= kSmallUbMaxIter) break;",
              "if (iter++ >= kSmallUbMaxIter) { ++hs_p_n2[1]; break; }", 3, "itercap")
zc = n2_zone.count("zero = true;")
print("  zero=true; 在 N2 区共", zc, "处（QL 追赶的 r==0 事件）")
n2_zone = n2_zone.replace("zero = true;", "zero = true; ++hs_p_n2[2];")

# 入口计数：M1DSmSolve / M1DALineSolve，以及 M1DSmSolve 里的 n<=1 早退
def add_entry(zone, sig, idx, counters):
    i = zone.index(sig)
    j = zone.index(") {\n", i) + len(") {\n")
    return zone[:j] + "".join("    ++%s;\n" % c for c in counters) + zone[j:]


n2_zone = add_entry(n2_zone, "__aicore__ inline void M1DSmSolve(", 0, ["hs_p_entry[0]"])
n2_zone = add_entry(n2_zone, "__aicore__ inline void M1DALineSolve(", 0, ["hs_p_entry[1]"])
n2_zone = add_entry(n2_zone, "__aicore__ inline void M1DALineInvit(", 0, ["hs_p_al[0]"])
n2_zone = add_entry(n2_zone, "__aicore__ inline bool M1DALineInvitOrth(", 0, ["hs_p_al[1]"])
if "__aicore__ inline void M1DSmallQL(" in n2_zone:
    n2_zone = add_entry(n2_zone, "__aicore__ inline void M1DSmallQL(", 0, ["hs_p_al[2]"])
else:
    i = n2_zone.index("M1DSmallQL(")
    raise SystemExit("M1DSmallQL 签名: " + repr(n2_zone[max(0, i - 80):i + 40]))
n2_zone = rep(n2_zone, "    if (n <= 1) {\n        Wt.SetValue(0, A.GetValue(0));",
              "    if (n <= 1) {\n        ++hs_p_n1;\n        Wt.SetValue(0, A.GetValue(0));", 1, "sm_n1")

s = n2_zone + ub_zone + gm_zone
s = PROBE_HEAD + s

out_dir = os.path.join(R, "var_probe")
os.makedirs(out_dir, exist_ok=True)
b = s.encode("utf-8")
io.open(os.path.join(out_dir, "linalg_eigh.cpp"), "wb").write(b)
for f in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
    shutil.copyfile(os.path.join(SRC, f), os.path.join(out_dir, f))
print("orig  md5", hashlib.md5(rd(os.path.join(SRC, "linalg_eigh.cpp"))).hexdigest())
print("probe md5", hashlib.md5(b).hexdigest(), "bytes", len(b))
