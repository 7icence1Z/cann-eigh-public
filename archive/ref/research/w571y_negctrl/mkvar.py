# -*- coding: utf-8 -*-
"""w571y_negctrl / mkvar.py —— 由 pkgB1 源码**逐字符串替换**生成 N-6 负向对照用的变体。

只读源：D:\\cann2026\\work\\w646\\pkgB1\\op_kernel\\linalg_eigh.cpp
        （272575 B / 6519 行 / md5 b86cd8ebb3b0f99c0c34ebd1340d87e1，先验后改）

产出的 5 个变体（每个目录 = linalg_eigh.cpp + 两个 tiling 头）：

  var_base   : 原样拷贝（无改动）—— 基线
  var_E2ok   : 把 A:3909-3924 的标量 SqrtScalar+`if (xn==0) continue` 换成施工图 §3.3 的
               **E-2 42 行配方**，掩码判据取自**入参** `Sm[R0] <= 0`（正确写法）
  var_E2n6   : 同上，但掩码判据换回 `Lane[sXn] == 0`（**N-6 负向对照**）
  var_basec  : var_base + 普查探针（计数 Sm/dS/eS/tS 里的 0x80000000）
  var_E2c    : var_E2ok + 普查探针 + 判据分歧计数

探针只**读**（GetValue）与 fprintf(stderr)，不改任何数值；因此 var_*c 的数值结果必须与
对应无探针变体逐位相同（negctrl.py 会断言这一点，作为探针自身的中性对照）。

用法：python mkvar.py            # 生成全部 5 个变体
      python mkvar.py --check    # 只校验锚点与 md5，不写文件
"""
import hashlib
import sys
from pathlib import Path

SRC = Path(r"D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp")
SRC_MD5 = "b86cd8ebb3b0f99c0c34ebd1340d87e1"
SRC_BYTES = 272575
SRC_LINES = 6519
HDRS = ["linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"]
SRC_DIR = SRC.parent
HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------- 锚点 1：注入前言
ANCHOR_PREAMBLE = '#include "lib/matmul/matmul_intf.h"\n'

# ----------------------------------------------------------------- 锚点 2：配方替换区
# A:3909-3924（md5 b86cd8eb… 唯一有效）
ANCHOR_RECIPE = """        const float dk = Sm.GetValue(tA + k * pad + k);
        const float x0 = Sm.GetValue(tA + k * pad + k + 1);
        const float xn = SqrtScalar(Sm.GetValue(R0));
        dS[k] = dk;
        if (xn == 0.0f) { eS[k] = x0; tS[k] = 0.0f; continue; }
        const float sg   = (x0 >= 0.0f) ? 1.0f : -1.0f;
        const float tn   = M1DAHyp(x0, xn);
        const float beta = -sg * tn;
        const float lead = x0 - beta;

        const float tauU = sg / (tn * lead);
        eS[k] = beta;
        tS[k] = tauU;

        AscendC::Duplicate(Sm[tA + k * pad], 0.0f, static_cast<uint32_t>(k + 1));
        Sm.SetValue(tA + k * pad + k + 1, lead);
"""

# ----------------------------------------------------------------- 锚点 3：循环结束
ANCHOR_LOOPEND = "    dS[n - 2] = Sm.GetValue(tA + (n - 2) * pad + (n - 2));\n"

# ================================================================ 前言（探针/开关）
PREAMBLE = """
// ===================== w571y_negctrl 生成的注入前言（不改数值） =====================
namespace e2c {
static inline unsigned int bits(float x) { union { float f; unsigned int u; } c; c.f = x; return c.u; }
static long long steps = 0;            // Householder 步数
static long long R0_zero_pos = 0;      // R0 位模式 == 0x00000000
static long long R0_zero_neg = 0;      // R0 位模式 == 0x80000000   <<< G2 的主角
static long long R0_pos = 0;           // R0 有限正
static long long R0_neg = 0;           // R0 有限负（不该出现）
static long long R0_nonfinite = 0;     // R0 = NaN/inf（不该出现）
static long long mat_neg0 = 0;         // 全 n*n 矩阵区里 0x80000000 的累计出现次数
static long long mat_pos0 = 0;         // 矩阵区 +0 的累计次数
static long long mat_val = 0;          // 矩阵区非零元素累计次数
static long long tail_neg0 = 0;        // 尾部（真正进 R0 的那些元素）里 -0 的累计次数
static long long tail_nz = 0;          // 尾部非零元素累计次数
static long long degen = 0;            // (R0 <= 0) 为真的步数 = 退化步
static long long dbl_zero = 0;         // 退化步里 x0 也等于 ±0 的步数（"双零"）
static long long mkz_R0_true = 0;      // 判据取 R0 时为真的步数
static long long mkz_xn_true = 0;      // 判据取 sXn==0 时为真的步数
static long long mkz_disagree = 0;     // 两个判据不一致的步数（N-6 的分歧点）
static long long xn_neg0 = 0;          // Lane[sXn] 位模式 == 0x80000000 的步数
static long long xn_pos0 = 0;          // Lane[sXn] 位模式 == 0x00000000 的步数
static long long xn_nan = 0;           // Lane[sXn] 是 NaN 的步数
}  // namespace e2c
// ================================ 注入前言结束 ================================
"""

# ================================================================ 普查探针（循环顶部）
CENSUS_TOP = """        // ---- [e2c] 步内普查（只读）----
        {
            const unsigned int bR0 = e2c::bits(Sm.GetValue(R0));
            const float fR0 = Sm.GetValue(R0);
            ++e2c::steps;
            if (bR0 == 0x00000000u) { ++e2c::R0_zero_pos; }
            else if (bR0 == 0x80000000u) { ++e2c::R0_zero_neg; }
            else if (bR0 == 0x7FC00000u || (bR0 & 0x7F800000u) == 0x7F800000u) { ++e2c::R0_nonfinite; }
            else if (bR0 & 0x80000000u) { ++e2c::R0_neg; }
            else { ++e2c::R0_pos; }
            long long mneg = 0, mpos = 0, mval = 0;
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    const unsigned int b = e2c::bits(Sm.GetValue(tA + i * pad + j));
                    if (b == 0x80000000u) { ++mneg; }
                    else if (b == 0x00000000u) { ++mpos; }
                    else { ++mval; }
                }
            }
            e2c::mat_neg0 += mneg; e2c::mat_pos0 += mpos; e2c::mat_val += mval;
            long long tneg = 0, tnz = 0;
            for (int64_t j = k + 2; j < n; ++j) {
                const unsigned int b = e2c::bits(Sm.GetValue(tA + k * pad + j));
                if (b == 0x80000000u) { ++tneg; }
                if ((b & 0x7FFFFFFFu) != 0u) { ++tnz; }
            }
            e2c::tail_neg0 += tneg; e2c::tail_nz += tnz;
            const bool r0le = (fR0 <= 0.0f);
            if (r0le) { ++e2c::degen; }
            if (r0le) {
                const float cx0 = Sm.GetValue(tA + k * pad + k + 1);
                if (cx0 == 0.0f) { ++e2c::dbl_zero; }
            }
            if (r0le) { ++e2c::mkz_R0_true; }
            std::fprintf(stderr, "[E2C] step n=%lld k=%lld R0=%08x x0=%08x dk=%08x "
                         "mat_neg0=%lld tail_neg0=%lld tail_nz=%lld R0le=%d\\n",
                         (long long)n, (long long)k, bR0,
                         e2c::bits(Sm.GetValue(tA + k * pad + k + 1)),
                         e2c::bits(Sm.GetValue(tA + k * pad + k)),
                         mneg, tneg, tnz, (int)r0le);
        }
"""

# ================================================================ 普查探针（循环尾部）
CENSUS_END = """    // ---- [e2c] 收尾普查 ----
    {
        long long mneg = 0, mpos = 0, mval = 0;
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                const unsigned int b = e2c::bits(Sm.GetValue(tA + i * pad + j));
                if (b == 0x80000000u) { ++mneg; }
                else if (b == 0x00000000u) { ++mpos; }
                else { ++mval; }
            }
        }
        long long dneg = 0, dpos = 0, eneg = 0, epos = 0, tneg = 0, tpos = 0;
        for (int64_t i = 0; i < n; ++i) {
            const unsigned int bd = e2c::bits(dS[i]);
            const unsigned int be = e2c::bits(eS[i]);
            const unsigned int bt = e2c::bits(tS[i]);
            if (bd == 0x80000000u) { ++dneg; } else if (bd == 0x00000000u) { ++dpos; }
            if (be == 0x80000000u) { ++eneg; } else if (be == 0x00000000u) { ++epos; }
            if (bt == 0x80000000u) { ++tneg; } else if (bt == 0x00000000u) { ++tpos; }
        }
        std::fprintf(stderr,
            "[E2C-END] n=%lld steps=%lld R0(+0)=%lld R0(-0)=%lld R0(+)=%lld R0(-)=%lld R0(nonfin)=%lld "
            "mat(-0)=%lld mat(+0)=%lld mat(val)=%lld tail(-0)=%lld tail(nz)=%lld "
            "degen=%lld dbl_zero=%lld mkz_R0=%lld mkz_xn=%lld mkz_disagree=%lld xn(+0)=%lld xn(-0)=%lld xn(NaN)=%lld "
            "final_mat(-0)=%lld dS(-0)=%lld eS(-0)=%lld tS(-0)=%lld\\n",
            (long long)n, e2c::steps, e2c::R0_zero_pos, e2c::R0_zero_neg, e2c::R0_pos,
            e2c::R0_neg, e2c::R0_nonfinite,
            e2c::mat_neg0, e2c::mat_pos0, e2c::mat_val, e2c::tail_neg0, e2c::tail_nz,
            e2c::degen, e2c::dbl_zero, e2c::mkz_R0_true, e2c::mkz_xn_true, e2c::mkz_disagree,
            e2c::xn_pos0, e2c::xn_neg0, e2c::xn_nan,
            mneg, dneg, eneg, tneg);
    }
"""

# ================================================================ E-2 配方本体
# 逐指令对应施工图 §3.3「新（42 行）」，lane 恒 = 1。Sqrt == std::sqrt、Div == a/b
# （两者都是替身的恒等式实现；见 kernel_operator.h:1156 / :537）。
RECIPE = """        const float dk = Sm.GetValue(tA + k * pad + k);
        const float x0 = Sm.GetValue(tA + k * pad + k + 1);
        // ============== E-2 配方（negctrl 生成，lane=1，逐指令对应 §3.3）==============
        const float e2R0 = Sm.GetValue(R0);
        const float e2Y1 = std::sqrt(e2R0);                 // Sqrt(Lane[sY], Sm[R0])
        const float e2Q1 = e2R0 / e2Y1;                     // Div (Lane[sQ], Sm[R0], Lane[sY])
        const float e2Q2 = e2Y1 + e2Q1;                     // Add (Lane[sQ], Lane[sY], Lane[sQ])
        const float e2Xn = 0.5f * e2Q2;                     // Muls(Lane[sXn], Lane[sQ], 0.5f)
#if E2_MKZ_FROM_R0
        const bool  e2MkZ = (e2R0 <= 0.0f);                 // Compares(mkZ, Sm[R0], 0.0f, LE)  << 正确
#else
        const bool  e2MkZ = (e2Xn == 0.0f);                 // Compares(mkZ, Lane[sXn], 0.0f, EQ) << N-6
#endif
#if E2_CENSUS
        if (e2R0 <= 0.0f) { ++e2c::mkz_R0_true; }
        if (e2Xn == 0.0f) { ++e2c::mkz_xn_true; }
        if ((e2R0 <= 0.0f) != (e2Xn == 0.0f)) { ++e2c::mkz_disagree; }
        {
            const unsigned int bx = e2c::bits(e2Xn);
            if (bx == 0x00000000u) { ++e2c::xn_pos0; }
            else if (bx == 0x80000000u) { ++e2c::xn_neg0; }
            else if ((bx & 0x7F800000u) == 0x7F800000u && (bx & 0x007FFFFFu) != 0u) { ++e2c::xn_nan; }
        }
#endif
        dS[k] = dk;
        const float e2Sg = (x0 >= 0.0f) ? 1.0f : -1.0f;      // Compares(GE)+Select(±1)
        float e2Scr = x0 * x0;                              // Mul (Lane[sScr], x0v, x0v)
        float e2Q3  = e2Xn * e2Xn;                          // Mul (Lane[sQ], Lane[sXn], Lane[sXn])
        e2Scr = e2Scr + e2Q3;                               // Add (Lane[sScr], Lane[sScr], Lane[sQ])
        const float e2Y2 = std::sqrt(e2Scr);                // Sqrt(Lane[sY], Lane[sScr])
        e2Q3 = e2Scr / e2Y2;                                // Div (Lane[sQ], Lane[sScr], Lane[sY])
        e2Q3 = e2Y2 + e2Q3;                                 // Add (Lane[sQ], Lane[sY], Lane[sQ])
        const float e2Tn = 0.5f * e2Q3;                     // Muls(Lane[sTn], Lane[sQ], 0.5f)
        float e2Beta = e2Sg * e2Tn;                         // Mul (Lane[sBeta], Lane[sSg], Lane[sTn])
        e2Beta = -1.0f * e2Beta;                            // Muls(Lane[sBeta], Lane[sBeta], -1.0f)
        float e2ES = 1.0f * e2Beta;                         // Muls(Lane[sES+k], Lane[sBeta], 1.0f)
        if (e2MkZ) { e2ES = x0; }                           // Select(mkZ, Lane[sES+k], x0v)
        float e2Lead = x0 - e2Beta;                         // Sub (Lane[sLead], x0v, Lane[sBeta])
        if (e2MkZ) { e2Lead = 0.0f; }                       // Select(mkZ, Lane[sLead], 0.0f)
        AscendC::Duplicate(Sm[tA + k * pad], 0.0f, static_cast<uint32_t>(k + 1));
        Sm.SetValue(tA + k * pad + k + 1, e2Lead);          // Muls(Sm[tA+k*pad+k+1], Lane[sLead], 1.0f)
        float e2Q4 = e2Tn * e2Lead;                         // Mul (Lane[sQ], Lane[sTn], Lane[sLead])
        float e2Tau = e2Sg / e2Q4;                          // Div (Lane[sTau], Lane[sSg], Lane[sQ])
        if (e2MkZ) { e2Tau = 0.0f; }                        // Select(mkZ, Lane[sTau], 0.0f)
        eS[k] = 1.0f * e2ES;                                // Muls(Lane[sES+k], …, 1.0f) 回读 ⇒ eS[k]
        tS[k] = 1.0f * e2Tau;                               // Muls(Lane[sTS+k], …, 1.0f) 回读 ⇒ tS[k]
        const float lead = e2Lead;
        const float tauU = e2Tau;
        // ============== E-2 配方结束 ==============
        SetFlag<HardEvent::S_V>(evS);
        WaitFlag<HardEvent::S_V>(evS);
"""


def _md5(b):
    return hashlib.md5(b).hexdigest()


def load_src():
    raw = SRC.read_bytes()
    got = _md5(raw)
    if got != SRC_MD5:
        raise SystemExit("[FATAL] 源 md5 不符：%s != %s（行号锚点全部失效，拒绝生成）" % (got, SRC_MD5))
    if len(raw) != SRC_BYTES:
        raise SystemExit("[FATAL] 源字节数不符：%d != %d" % (len(raw), SRC_BYTES))
    txt = raw.decode("utf-8")
    nl = txt.count("\n")
    if nl != SRC_LINES:
        raise SystemExit("[FATAL] 源行数不符：%d != %d" % (nl, SRC_LINES))
    return txt


def check_anchors(txt):
    """返回锚点所在行号（1 基），并断言唯一性。"""
    out = {}
    for name, anchor in [("preamble", ANCHOR_PREAMBLE),
                         ("recipe", ANCHOR_RECIPE),
                         ("loopend", ANCHOR_LOOPEND)]:
        c = txt.count(anchor)
        if c != 1:
            raise SystemExit("[FATAL] 锚点 %s 出现 %d 次（必须恰好 1 次）" % (name, c))
        line = txt[:txt.index(anchor)].count("\n") + 1
        nline = anchor.count("\n")
        out[name] = (line, line + nline - 1)
    return out


def build_variant(txt, anchor_lines, *, recipe=None, census=False, mkz_from_r0=True):
    out = txt
    # 1) 前言（只有需要时注入；var_base 保持逐字节原样）
    if recipe is not None or census:
        pre = PREAMBLE
        if recipe is not None:
            pre += "#define E2_MKZ_FROM_R0 %d\n" % (1 if mkz_from_r0 else 0)
            pre += "#define E2_CENSUS %d\n" % (1 if census else 0)
        elif census:
            pre += "#define E2_CENSUS 1\n"
        out = out.replace(ANCHOR_PREAMBLE, ANCHOR_PREAMBLE + pre, 1)
    # 2) 配方区
    if recipe is not None:
        body = recipe
        if census:
            body = CENSUS_TOP + body
        out = out.replace(ANCHOR_RECIPE, body, 1)
    elif census:
        out = out.replace(ANCHOR_RECIPE, CENSUS_TOP + ANCHOR_RECIPE, 1)
    # 3) 收尾普查
    if census:
        out = out.replace(ANCHOR_LOOPEND, CENSUS_END + ANCHOR_LOOPEND, 1)
    return out


VARIANTS = [
    ("var_base",  dict()),
    ("var_E2ok",  dict(recipe=RECIPE, mkz_from_r0=True)),
    ("var_E2n6",  dict(recipe=RECIPE, mkz_from_r0=False)),
    ("var_basec", dict(census=True)),
    ("var_E2c",   dict(recipe=RECIPE, census=True, mkz_from_r0=True)),
]


def main(argv):
    txt = load_src()
    al = check_anchors(txt)
    print("[OK] 源 md5=%s bytes=%d lines=%d" % (SRC_MD5, SRC_BYTES, SRC_LINES))
    for k, (a, b) in al.items():
        print("[OK] 锚点 %-9s 行 %d-%d" % (k, a, b))
    if "--check" in argv:
        return 0
    for name, kw in VARIANTS:
        d = HERE / name
        d.mkdir(parents=True, exist_ok=True)
        for h in HDRS:
            (d / h).write_bytes((SRC_DIR / h).read_bytes())
        body = build_variant(txt, al, **kw)
        (d / "linalg_eigh.cpp").write_bytes(body.encode("utf-8"))
        print("[WRITE] %-10s %7d B  md5=%s" % (name, len(body.encode("utf-8")),
                                              _md5(body.encode("utf-8"))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
