# -*- coding: utf-8 -*-
"""mkvariants.py -- 生成 W571y PITCH 审计用的 4 个只读变体（绝不提交、绝不改 kernel 源）。

base      : pkg_vT/op_kernel 原样
pitch     : 改动 1（给 Dlaed1/2/3 加 ldQ 行距，删 3146-3149 / 3155-3158 两趟搬运）
notrans   : 改动 2 的**字面形式**（直接删 3182-3184 转置回写）—— 用来证伪它
kcs129    : 改动 3（kcS 128 -> 129，并把 bt 的上限余量 +n 补进 qbFloats）

单行锚点只在指定行内替换；多行锚点额外校验全局唯一 + 落点行号。
"""
import hashlib
import shutil
import sys
from pathlib import Path

PKG = Path(r"D:\cann2026\work\w607\pkg_vT\op_kernel")
HERE = Path(__file__).resolve().parent
SRC = PKG / "linalg_eigh.cpp"
FILES = ("linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h")

PITCH_EDITS = []


def qb(ln, old_expr, new_expr):
    PITCH_EDITS.append((ln, old_expr, new_expr))


# ---------------- M1DDlaed3 签名 + body ----------------
qb(2365, "int64_t DB, int64_t Qb, TwoFloat rho,",
         "int64_t DB, int64_t Qb, int64_t ldQ, TwoFloat rho,")
qb(2448, "Qb + (i - 1) * n + j", "Qb + (i - 1) * ldQ + j")
qb(2457, "Qb + (1 - 1) * n + j", "Qb + (1 - 1) * ldQ + j")
qb(2458, "Qb + (2 - 1) * n + j", "Qb + (2 - 1) * ldQ + j")
qb(2459, "Qb + (1 - 1) * n + j", "Qb + (1 - 1) * ldQ + j")
qb(2461, "Qb + (2 - 1) * n + j", "Qb + (2 - 1) * ldQ + j")
qb(2471, "Qb + (i - 1) * n + i", "Qb + (i - 1) * ldQ + i")
qb(2477, "Qb + (i - 1) * n + j", "Qb + (i - 1) * ldQ + j")
qb(2482, "Qb + (i - 1) * n + j", "Qb + (i - 1) * ldQ + j")
qb(2494, "M1DWnormVec(t, *gtile, Qb, WB, n, k, indxT, INDXB);",
         "M1DWnormVec(t, *gtile, Qb, WB, ldQ, k, indxT, INDXB);")
qb(2498, "Qb + (i - 1) * n + j", "Qb + (i - 1) * ldQ + j")
qb(2508, "Qb + (i - 1) * n + j", "Qb + (i - 1) * ldQ + j")
qb(2536, "Qb + (o1 + tt) * n + (c0 + cc + 1)", "Qb + (o1 + tt) * ldQ + (c0 + cc + 1)")
qb(2545, "Qb + (o1 + tt - 1) * n + (c0 + cc + 1)", "Qb + (o1 + tt - 1) * ldQ + (c0 + cc + 1)")
qb(2546, "Qb + (n1 + n2 - 1) * n + (c0 + cc + 1)", "Qb + (n1 + n2 - 1) * ldQ + (c0 + cc + 1)")
qb(2562, "Qb + (n1 + r - 1) * n + (c0 + cc + 1)", "Qb + (n1 + r - 1) * ldQ + (c0 + cc + 1)")
qb(2570, "Qb + (ctotT.GetValue(CTOTB + 1) + r - 1) * n + c",
         "Qb + (ctotT.GetValue(CTOTB + 1) + r - 1) * ldQ + c")
qb(2581, "Qb + (n1 + r - 1) * n + c", "Qb + (n1 + r - 1) * ldQ + c")
qb(2588, "Qb + (n1 + r - 1) * n + c", "Qb + (n1 + r - 1) * ldQ + c")
qb(2606, "Qb + tt * n + (c0 + cc + 1)", "Qb + tt * ldQ + (c0 + cc + 1)")
qb(2615, "Qb + (tt - 1) * n + (c0 + cc + 1)", "Qb + (tt - 1) * ldQ + (c0 + cc + 1)")
qb(2632, "Qb + (r - 1) * n + (c0 + cc + 1)", "Qb + (r - 1) * ldQ + (c0 + cc + 1)")
qb(2638, "tf_get(t, Qb + (r - 1) * n + c)", "tf_get(t, Qb + (r - 1) * ldQ + c)")
qb(2649, "Qb + (r - 1) * n + c", "Qb + (r - 1) * ldQ + c")
qb(2656, "Qb + (r - 1) * n + c", "Qb + (r - 1) * ldQ + c")
qb(2815, "M1DDrotCols(n, t, Qb, n, pj, nj, ccv, ssv);",
         "M1DDrotCols(n, t, Qb, ldQ, pj, nj, ccv, ssv);")
qb(2886, "Qb + (r - 1) * n + js", "Qb + (r - 1) * ldQ + js")
qb(2893, "Qb + (r - 1) * n + js", "Qb + (r - 1) * ldQ + js")
qb(2895, "Qb + (n1 + r - 1) * n + js", "Qb + (n1 + r - 1) * ldQ + js")
qb(2902, "Qb + (n1 + r - 1) * n + js", "Qb + (n1 + r - 1) * ldQ + js")
qb(2910, "Qb + (r - 1) * n + js", "Qb + (r - 1) * ldQ + js")
qb(2919, "Qb + (r - 1) * n + (k + c)", "Qb + (r - 1) * ldQ + (k + c)")
# ---------------- M1DDlaed2 ----------------
qb(2706, "int64_t DB, int64_t Qb, LocalTensor<int32_t>& indxqT, int64_t INDXQB,",
         "int64_t DB, int64_t Qb, int64_t ldQ, LocalTensor<int32_t>& indxqT, int64_t INDXQB,")
qb(2754, "Qb + (r - 1) * n + ii", "Qb + (r - 1) * ldQ + ii")
qb(2761, "Qb + (r - 1) * n + c", "Qb + (r - 1) * ldQ + c")
# ---------------- M1DDlaed1 ----------------
qb(2951, "int64_t DB, int64_t Qb,", "int64_t DB, int64_t Qb, int64_t ldQ,")
qb(2962, "Qb + (cutpnt - 1) * n + i", "Qb + (cutpnt - 1) * ldQ + i")
qb(2965, "Qb + (zpp1 - 1) * n + i", "Qb + (zpp1 - 1) * ldQ + i")
qb(2969, "M1DDlaed2(n, cutpnt, t, DB, Qb, indxqT, INDXQB, rho, ZB, EPS_SCALE_I32,",
         "M1DDlaed2(n, cutpnt, t, DB, Qb, ldQ, indxqT, INDXQB, rho, ZB, EPS_SCALE_I32,")
qb(2975, "M1DDlaed3(k, n, cutpnt, t, gtile, gacc, rootN, DB, Qb, rho, DLAMBDAB, Q2B,",
         "M1DDlaed3(k, n, cutpnt, t, gtile, gacc, rootN, DB, Qb, ldQ, rho, DLAMBDAB, Q2B,")
# ---------------- M1DDlaed0：直接映射到 Z 的窗口，删掉两趟搬运 ----------------
qb(3150, "M1DDlaed1(matsiz, msd2, t, gtile, gacc, rootN, DB + submat - 1, QLB,",
         "M1DDlaed1(matsiz, msd2, t, gtile, gacc, rootN, DB + submat - 1,\n"
         "                      ZB + (submat - 1) * (n + 1) - 1, n,")

# 「只穿参、不换底座」的对照变体 pitchT：34 处 ldQ 全穿，但 Qb 仍是 QL、
# ldQ = matsiz、两趟搬运原样保留 ⇒ 语义与 base 完全等价，必须逐字节相同。
# 用来把「穿参穿错了」和「就地改写 Z 触发的真问题」分开。
# 「成对中和」：在两个变体上同时关掉同一块优化，再把差异归因到剩下的块。
# NoG   = 关掉 Dlaed3 的两处向量 GEMM（n23 / n12），退回标量 else 分支
NOG = [
    (2523, "if (gtile != nullptr && gacc != nullptr && k > 0",
           "if (false && gtile != nullptr && gacc != nullptr && k > 0"),
    (2596, "if (gtile != nullptr && gacc != nullptr && k > 0",
           "if (false && gtile != nullptr && gacc != nullptr && k > 0"),
]

QB_QL = list(PITCH_EDITS)
QB_QL[-1] = (3150, "M1DDlaed1(matsiz, msd2, t, gtile, gacc, rootN, DB + submat - 1, QLB,",
                   "M1DDlaed1(matsiz, msd2, t, gtile, gacc, rootN, DB + submat - 1, QLB, matsiz,")

# 整段删除：(起始行, 行数, 首行必须含, 末行必须含)。按行号**降序**施加。
PITCH_DELS = [
    (3155, 4, "for (int64_t a = 1; a <= matsiz; ++a)",
               "tf_get(t, QLB + (a - 1) * matsiz + b));"),
    (3146, 4, "for (int64_t a = 1; a <= matsiz; ++a)",
               "tf_get(t, ZB + (submat + a - 2) * n + (submat + b - 2)));"),
]
NOTRANS_DELS = [
    (3182, 3, "for (int64_t col = 1; col <= n; ++col)",
               "tf_get(t, TMPB + (col - 1) * n + (r - 1)));"),
]

NOTRANS_EDITS = [
    (3182, "        for (int64_t col = 1; col <= n; ++col)\n"
           "            for (int64_t r = 1; r <= n; ++r)\n"
           "                tf_set(t, ZB + (r - 1) * n + (col - 1),"
           " tf_get(t, TMPB + (col - 1) * n + (r - 1)));\n",
           ""),
]

KCS_EDITS = [
    (2530, "const int64_t kcS = ((k < 128) ? ((k + 7) / 8) * 8 : 128);",
           "const int64_t kcS = ((k < 128) ? ((k + 7) / 8) * 8 : 129);"),
    (2600, "const int64_t kcS = ((k < 128) ? ((k + 7) / 8) * 8 : 128);",
           "const int64_t kcS = ((k < 128) ? ((k + 7) / 8) * 8 : 129);"),
    # bt 上限从 n23*128 变 n23*129 ⇒ 多要 n 个 float；
    # ac 是长度 kk<=kcS=129 的列向量，svFloats=128 也不够 ⇒ 多要 8 个 float。
    # 这两处就是「+1024 B 从哪来：不是可有可无，是必须一起改」的证据。
    (7207, ": (n * ((kBW + 7) / 8) * 8);", ": (n * ((kBW + 7) / 8) * 8 + n);"),
    (7212, "const int64_t svFloats = (n <= 50) ? 8 : (((kBW + 7) / 8) * 8);",
           "const int64_t svFloats = (n <= 50) ? 8 : (((kBW + 7) / 8) * 8 + 8);"),
]


# ---------------- 改动 2 sound 版：原地环置换 ----------------
# 把 3177-3184 的「Z -> TMPB(转置) -> Z(转置回来)」往返换成
#   Z[:, col] = Z_old[:, indxq[col]]
# 的原地环置换：GM 访问从 4n^2 降到 2n^2（每列存/取一次临时列，临时列放 TMPB 的
# 高位槽 [n, 2n)，不动任何已有数据），indxq 用完即毁（3186 本来就要重置成恒等）。
PERM_NEW = """        // [改动 2 sound] 原地环置换 Z[:, col] = Z_old[:, indxq[col]]，GM 2n^2 而非 4n^2
        for (int64_t d0 = 1; d0 <= n; ++d0) {
            const int64_t s0 = (int64_t)indxqT.GetValue(INDXQB + d0);
            if (s0 == d0) { indxqT.SetValue(INDXQB + d0, (int32_t)0); continue; }
            if (s0 == 0) continue;
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, TMPB + n + (r - 1), tf_get(t, ZB + (r - 1) * n + (d0 - 1)));
            int64_t cur = d0;
            int64_t src = s0;
            while (src != d0) {
                const int64_t nxt = (int64_t)indxqT.GetValue(INDXQB + src);
                for (int64_t r = 1; r <= n; ++r)
                    tf_set(t, ZB + (r - 1) * n + (cur - 1),
                           tf_get(t, ZB + (r - 1) * n + (src - 1)));
                indxqT.SetValue(INDXQB + cur, (int32_t)0);
                cur = src; src = nxt;
            }
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, ZB + (r - 1) * n + (cur - 1), tf_get(t, TMPB + n + (r - 1)));
            indxqT.SetValue(INDXQB + cur, (int32_t)0);
            indxqT.SetValue(INDXQB + d0, (int32_t)0);
        }"""
PERM_EDITS = [
    (3177, "        for (int64_t col = 1; col <= n; ++col) {", PERM_NEW),
]
# 3178-3184 整段删掉（含 3181 的右花括号），PERM_NEW 自带配对花括号。
PERM_DELS = [
    (3178, 7, "const int64_t j = indxqT.GetValue(INDXQB + col);",
               "tf_get(t, TMPB + (col - 1) * n + (r - 1)));"),
]


def build(name, edits, dels=()):
    dst = HERE / ("var_" + name)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in FILES:
        shutil.copy2(PKG / f, dst / f)
    # 字节级读写：绝不让 Windows 把 LF 翻成 CRLF（原文件 7655 行 / 367396 B，纯 LF）
    txt = (dst / "linalg_eigh.cpp").read_bytes().decode("utf-8")
    lines = txt.split("\n")
    # 先删整段（降序），再改单行；单行锚点用「原行号 - 上方已删掉的行数」重新定位。
    dels = sorted(dels, key=lambda e: -e[0])
    for ln, cnt, first_must, last_must in dels:
        i = ln - 1
        if first_must not in lines[i] or last_must not in lines[i + cnt - 1]:
            sys.exit("!! %s: 待删块 [%d,%d) 头尾不符\n   头: %r\n   尾: %r"
                     % (name, ln, ln + cnt, lines[i][:140], lines[i + cnt - 1][:140]))
        del lines[i:i + cnt]

    def remap(ln):
        return ln - sum(c for (s, c, _a, _b) in dels if s < ln)

    for ln, old, new in sorted(edits, key=lambda e: -e[0]):
        if "\n" in old:
            sys.exit("!! %s: 不该再有跨行锚点" % name)
        i = remap(ln) - 1
        if old not in lines[i]:
            sys.exit("!! %s: 行 %d(→%d) 不含锚点 %r\n   实际: %r"
                     % (name, ln, i + 1, old[:70], lines[i][:140]))
        lines[i] = lines[i].replace(old, new, 1)
    txt = "\n".join(lines)
    (dst / "linalg_eigh.cpp").write_bytes(txt.encode("utf-8"))
    md5 = hashlib.md5((dst / "linalg_eigh.cpp").read_bytes()).hexdigest().upper()
    print("built %-12s md5=%s  bytes=%d  lines=%d"
          % (dst.name, md5, (dst / "linalg_eigh.cpp").stat().st_size, txt.count("\n")))
    return md5


if __name__ == "__main__":
    print("src md5 =", hashlib.md5(SRC.read_bytes()).hexdigest().upper())
    build("base", [], ())
    build("baseNoG", NOG, ())
    build("pitchT", QB_QL, ())
    build("pitchNoG", PITCH_EDITS + NOG, ())
    build("pitch", PITCH_EDITS, PITCH_DELS)
    build("notrans", [], NOTRANS_DELS)
    build("kcs129", KCS_EDITS, ())
