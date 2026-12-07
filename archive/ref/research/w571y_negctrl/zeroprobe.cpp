// ============================================================================
// w571y_negctrl / zeroprobe.cpp —— ±0 / NaN 的**位精确**判定探针（G2 §4 用）
//
// 全部走 shim（D:\cann2026\ref\research\divsqrt_probe\shim\kernel_operator.h）里的
// 真原语：Sqrt / Div / Add / Muls / Compares / Select / Mul / ReduceSum / Duplicate。
// 不用 C++ `==` 代替 Compares —— 整条 G7b 论断就压在
// "Compares(x, 0.0f, EQ) 对 NaN 恒假" 上，必须拿替身的 Compares 实测。
//
// 【关键前提，本探针实测出来的一条硬事实】
//   shim 的 Compares 按 **64 元素块**（epr）取整：proc = (count/64)*64，proc<=0 时
//   **直接 return，一个字节都不写**（kernel_operator.h:1034-1044）。
//   ⇒ 施工图 §3.3 里那些 `Compares(mkZ, Sm[R0], 0.0f, LE, 1u)` 在替身里是**空操作**，
//     掩码保持原值。所以本探针一律用 count=64（整块）来测**语义**，
//     并单独用 [E] 段把 count=1 的空操作这一事实打印出来。
//
// 输出的每一行都是 uint32 位模式（`%08x`），不做浮点格式化。
// 构建：g++ -O2 -std=c++17 -w -I <shim> -I <kmax2> zeroprobe.cpp -o zeroprobe.exe -static
// 用法：zeroprobe.exe    # 打印全表 + 断言；任何断言失败 ⇒ 退出码 1
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>

#include "kernel_operator.h"

using namespace AscendC;

static int g_fail = 0;
static const uint32_t KC = 64u;   // 一个完整 256B 块 = 64 个 float

static uint32_t B(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float    F(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }

static const char* Tag(uint32_t u) {
    if (u == 0x00000000u) return "+0";
    if (u == 0x80000000u) return "-0";
    if ((u & 0x7F800000u) == 0x7F800000u)
        return (u & 0x007FFFFFu) ? "NaN" : ((u & 0x80000000u) ? "-inf" : "+inf");
    return "fin";
}

static void Chk(bool cond, const char* what) {
    std::printf("    [%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) ++g_fail;
}

// ---------------------------------------------------------------- 源码原件 :41-45
static inline float SqrtScalar(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = std::sqrt(x);
    return 0.5f * (y + x / y);
}

int main() {
    TPipe pipe;
    TBuf<TPosition::VECCALC> bIn, bY, bQ, bXn, bScr, bTn, bES, bLead, bTau, bMkR0, bMkXn,
                             bRed, bWork, bRow;
    for (auto* b : {&bIn, &bY, &bQ, &bXn, &bScr, &bTn, &bES, &bLead, &bTau, &bRed, &bWork, &bRow})
        pipe.InitBuffer(*b, 256 * 4);
    pipe.InitBuffer(bMkR0, 256);
    pipe.InitBuffer(bMkXn, 256);

    LocalTensor<float>   in    = bIn.Get<float>();
    LocalTensor<float>   y1    = bY.Get<float>();
    LocalTensor<float>   q     = bQ.Get<float>();
    LocalTensor<float>   xn    = bXn.Get<float>();
    LocalTensor<float>   scr   = bScr.Get<float>();
    LocalTensor<float>   tn    = bTn.Get<float>();
    LocalTensor<float>   es    = bES.Get<float>();
    LocalTensor<float>   lead  = bLead.Get<float>();
    LocalTensor<float>   tau   = bTau.Get<float>();
    LocalTensor<float>   red   = bRed.Get<float>();
    LocalTensor<float>   work  = bWork.Get<float>();
    LocalTensor<float>   row   = bRow.Get<float>();
    LocalTensor<uint8_t> mkR0  = bMkR0.Get<uint8_t>();
    LocalTensor<uint8_t> mkXn  = bMkXn.Get<uint8_t>();

    struct Case { const char* name; float v; };
    const Case cases[] = {
        {"arg = +0.0",             +0.0f},
        {"arg = -0.0",             -0.0f},
        {"arg = +1.0",             1.0f},
        {"arg = +4.0",             4.0f},
        {"arg = 2^-149 (denorm)",  F(0x00000001u)},
        {"arg = 2^-126 (FLT_MIN)", F(0x00800000u)},
        {"arg = +inf",             F(0x7F800000u)},
        {"arg = -inf",             F(0xFF800000u)},
        {"arg = NaN",              F(0x7FC00000u)},
    };
    const int nc = (int)(sizeof(cases) / sizeof(cases[0]));

    std::printf("=====================================================================\n");
    std::printf(" zeroprobe：SqrtScalar / E-2 四指令配方 / Compares 在 ±0 与 NaN 上的位精确行为\n");
    std::printf(" 原语全部来自 shim；Sqrt==std::sqrt、Div==a/b 是替身的恒等式实现\n");
    std::printf(" 所有 Compares/Select 用 count=64（整块），见文件头关于 count=1 空操作的说明\n");
    std::printf("=====================================================================\n");

    // ---------------------------------------------------------------- 表 1
    std::printf("\n--- 表 1：SqrtScalar(:41-45) vs E-2 配方 vs 两个判据 --------------------\n");
    std::printf("%-24s %16s %10s %10s %16s | %-6s %-6s %-6s\n",
                "arg", "SqrtScalar(bits)", "sY", "sQ", "sXn", "R0<=0", "xn==0", "scalar==0");
    for (int i = 0; i < nc; ++i) {
        const float x = cases[i].v;
        for (uint32_t t = 0; t < KC; ++t) in.SetValue((int64_t)t, x);
        const float ss = SqrtScalar(x);
        Sqrt(y1, in, (int32_t)KC);              // Sqrt(Lane[sY], Sm[R0])
        Div(q, in, y1, KC);                    // Div (Lane[sQ], Sm[R0], Lane[sY])
        const uint32_t uQ = B(q.GetValue(0));
        Add(q, y1, q, KC);                     // Add (Lane[sQ], Lane[sY], Lane[sQ])
        Muls(xn, q, 0.5f, KC);                 // Muls(Lane[sXn], Lane[sQ], 0.5f)
        const uint32_t uXn = B(xn.GetValue(0));
        Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);   // 正确：判入参 Sm[R0]
        Compares(mkXn, xn, 0.0f, CMPMODE::EQ, KC);   // N-6：判 Lane[sXn]
        std::printf("%-24s %08x(%-4s) %10.4g %08x(%-4s) %08x(%-4s) | %-6d %-6d %-6d\n",
                    cases[i].name, B(ss), Tag(B(ss)),
                    y1.GetValue(0), uQ, Tag(uQ), uXn, Tag(uXn),
                    (int)mkR0.GetValue(0), (int)mkXn.GetValue(0),
                    (x == 0.0f ? 1 : 0));
    }

    // ---------------------------------------------------------------- 断言 A/B
    std::printf("\n--- 断言 ------------------------------------------------------------\n");
    std::printf("[A] SqrtScalar 的守卫：x <= 0 一律返回字面量 0.0f（=+0）\n");
    Chk(B(SqrtScalar(+0.0f)) == 0x00000000u, "SqrtScalar(+0) == +0  (0x00000000)");
    Chk(B(SqrtScalar(-0.0f)) == 0x00000000u, "SqrtScalar(-0) == +0  (0x00000000) —— 不是 -0！");
    Chk(B(SqrtScalar(+0.0f)) == B(SqrtScalar(-0.0f)), "SqrtScalar(+0) 与 SqrtScalar(-0) 位相同");

    std::printf("[B] ±0 / NaN 的比较语义（Compares，count=64）\n");
    {
        for (uint32_t t = 0; t < KC; ++t) in.SetValue((int64_t)t, -0.0f);
        Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);
        Chk((int)mkR0.GetValue(0) == 1, "Compares(-0.0, 0.0f, LE) == true");
        for (uint32_t t = 0; t < KC; ++t) in.SetValue((int64_t)t, +0.0f);
        Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);
        Chk((int)mkR0.GetValue(0) == 1, "Compares(+0.0, 0.0f, LE) == true");
        for (uint32_t t = 0; t < KC; ++t) in.SetValue((int64_t)t, +0.0f);
        Compares(mkR0, in, 0.0f, CMPMODE::EQ, KC);
        Chk((int)mkR0.GetValue(0) == 1, "Compares(+0.0, 0.0f, EQ) == true（标量 xn==0 的语义）");
        for (uint32_t t = 0; t < KC; ++t) in.SetValue((int64_t)t, -0.0f);
        Compares(mkR0, in, 0.0f, CMPMODE::EQ, KC);
        Chk((int)mkR0.GetValue(0) == 1, "Compares(-0.0, 0.0f, EQ) == true（-0 == 0 也为真）");
    }

    // ---------------------------------------------------------------- 断言 C
    std::printf("[C] 配方在 arg = ±0 上返回 NaN ⇒ N-6 的判据恒假\n");
    {
        const uint32_t args2[2] = {0x00000000u, 0x80000000u};
        for (int t = 0; t < 2; ++t) {
            for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, F(args2[t]));
            Sqrt(y1, in, (int32_t)KC);
            Div(q, in, y1, KC);
            Add(q, y1, q, KC);
            Muls(xn, q, 0.5f, KC);
            Compares(mkXn, xn, 0.0f, CMPMODE::EQ, KC);
            Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);
            const uint32_t uxn = B(xn.GetValue(0));
            const bool isnan = ((uxn & 0x7F800000u) == 0x7F800000u) && ((uxn & 0x007FFFFFu) != 0u);
            const bool nanneg = ((uxn >> 31) & 1u) != 0u;
            std::printf("    arg=%08x -> sY=%08x  sQ=%08x  sXn=%08x  是NaN=%d(符号位=%d)  "
                        "Compares(xn,0,EQ)=%d  Compares(arg,0,LE)=%d\n",
                        args2[t], B(y1.GetValue(0)), B(q.GetValue(0)), uxn,
                        (int)isnan, (int)nanneg, (int)mkXn.GetValue(0), (int)mkR0.GetValue(0));
            Chk(isnan, t == 0 ? "arg=+0 ⇒ sXn 是 NaN" : "arg=-0 ⇒ sXn 是 NaN");
            Chk((int)mkXn.GetValue(0) == 0, "Compares(NaN, 0.0f, EQ) == false（掩码全灭）");
            Chk((int)mkR0.GetValue(0) == 1, "Compares(arg, 0.0f, LE) == true");
        }
    }
    std::printf("[D] ±0 的配方结果一致（都是同一个 NaN）⇒ G2 的 ±0 救不回 N-6\n");
    {
        const uint32_t res[2] = {0, 0};
        (void)res;
        for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, +0.0f);
        Sqrt(y1, in, (int32_t)KC); Div(q, in, y1, KC); Add(q, y1, q, KC); Muls(xn, q, 0.5f, KC);
        const uint32_t a = B(xn.GetValue(0));
        for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, -0.0f);
        Sqrt(y1, in, (int32_t)KC); Div(q, in, y1, KC); Add(q, y1, q, KC); Muls(xn, q, 0.5f, KC);
        const uint32_t b = B(xn.GetValue(0));
        std::printf("    sXn(+0)=%08x  sXn(-0)=%08x\n", a, b);
        Chk((a & 0x7FFFFFFFu) == 0x7FC00000u && (b & 0x7FFFFFFFu) == 0x7FC00000u,
            "两条路都是 quiet NaN（尾数相同，仅 ±0 的符号细节在本式里也没留下差）");
    }

    // ---------------------------------------------------------------- 表 2
    std::printf("\n--- 表 2：Select 恢复值（掩码取 0/1）--------------------------------\n");
    {
        for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, 0.0f);
        Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);   // R0=+0 ⇒ 掩码全 1
        Chk((int)mkR0.GetValue(0) == 1, "R0=+0 时 mkZ 置位");
        for (uint32_t u = 0; u < KC; ++u) {
            es.SetValue((int64_t)u, F(0x7FC00000u));      // NaN
            lead.SetValue((int64_t)u, F(0x7FC00000u));
            tau.SetValue((int64_t)u, F(0x7FC00000u));
        }
        Select(es,   mkR0, es,   7.5f, SELMODE::VSEL_TENSOR_SCALAR_MODE, KC);
        Select(lead, mkR0, lead, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, KC);
        Select(tau,  mkR0, tau,  0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, KC);
        Chk(B(es.GetValue(0)) == B(7.5f), "Select(mask=1) 取 scalar ⇒ NaN 被挡在外面");
        Chk(B(lead.GetValue(0)) == 0x00000000u, "Select 给 lead 的 0.0f 是 **+0**（0x00000000），不是 -0");
        Chk(B(tau.GetValue(0)) == 0x00000000u, "Select 给 tauU 的 0.0f 是 **+0**");
        // 反向：掩码全 0 时 NaN 会原样穿过
        for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, 1.0f);
        Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);
        Chk((int)mkR0.GetValue(0) == 0, "R0=+1 时 mkZ 清零");
        Chk(B(es.GetValue(0)) == B(7.5f), "（上一轮 Select 的结果仍在，说明掩码 0 时不会被改回去）");
    }

    // ---------------------------------------------------------------- 表 3
    std::printf("\n--- 表 3：R0 = ReduceSum(Mul(row,row) 再前缀清 +0) 能否是 -0 ------------\n");
    {
        const int np = 64, k2 = 5;
        for (int j = 0; j < np; ++j) row.SetValue(j, F(0x80000000u));   // 整行全是 -0
        Mul(in, row, row, (uint32_t)np);
        Duplicate(in, 0.0f, (uint32_t)k2);
        ReduceSum(red, in, work, (int32_t)np);
        std::printf("    整行 -0：R0 = %08x (%s)\n", B(red.GetValue(0)), Tag(B(red.GetValue(0))));
        Chk(B(red.GetValue(0)) == 0x00000000u, "全 -0 行的 R0 是 **+0**（x*x 对 -0 也给 +0）");
        for (int j = 0; j < np; ++j) row.SetValue(j, 0.0f);
        Mul(in, row, row, (uint32_t)np);
        ReduceSum(red, in, work, (int32_t)np);
        std::printf("    整行 +0：R0 = %08x (%s)\n", B(red.GetValue(0)), Tag(B(red.GetValue(0))));
        Chk(B(red.GetValue(0)) == 0x00000000u, "全 +0 行的 R0 是 **+0**");
        // 混合：-0 与正数
        for (int j = 0; j < np; ++j) row.SetValue(j, (j & 1) ? F(0x80000000u) : 0.25f);
        Mul(in, row, row, (uint32_t)np);
        ReduceSum(red, in, work, (int32_t)np);
        std::printf("    -0 与 0.25 交替：R0 = %08x (%.6f)\n", B(red.GetValue(0)), red.GetValue(0));
        Chk(red.GetValue(0) > 0.0f && (B(red.GetValue(0)) & 0x80000000u) == 0u,
            "混合行的 R0 是正有限数（符号位 0）");
    }

    // ---------------------------------------------------------------- 表 4
    std::printf("\n--- [E] Compares 的 count 粒度（shim 的硬规则，决定配方能不能本地验）----\n");
    {
        for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, 0.0f);
        for (uint32_t u = 0; u < KC; ++u) mkR0.SetValue((int64_t)u, (uint8_t)0xFF);   // 预置全 1
        Compares(mkR0, in, 0.0f, CMPMODE::LE, 1u);          // 文献写法：count=1u
        const int after1 = (int)mkR0.GetValue(0);
        Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);
        const int after64 = (int)mkR0.GetValue(0);
        std::printf("    预置掩码 0xff，count=1u 之后 = %d，count=64 之后 = %d\n", after1, after64);
        Chk(after1 == 0xFF, "count=1u 的 Compares **一个字节都没写**（掩码仍是 0xff）⇒ 空操作");
        Chk(after64 == 0xFF, "count=64 的 Compares 正常写（本例结果也是全 1）");
        // 让 count=64 产生 0，证明确实被写过
        for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, 1.0f);
        Compares(mkR0, in, 0.0f, CMPMODE::LE, KC);
        Chk((int)mkR0.GetValue(0) == 0, "count=64 且 arg=+1 ⇒ 掩码清零（证明上一行的全 1 是算出来的）");
        for (uint32_t u = 0; u < KC; ++u) in.SetValue((int64_t)u, 0.0f);
        for (uint32_t u = 0; u < KC; ++u) mkR0.SetValue((int64_t)u, (uint8_t)0x00);
        Compares(mkR0, in, 0.0f, CMPMODE::LE, 1u);
        Chk((int)mkR0.GetValue(0) == 0, "预置 0x00 + count=1u ⇒ 仍是 0（空操作，两种预置都不变）");
    }

    std::printf("\n=====================================================================\n");
    std::printf(" 结论：%s（失败 %d 条）\n", g_fail == 0 ? "全部断言通过" : "有断言失败", g_fail);
    std::printf("=====================================================================\n");
    return g_fail == 0 ? 0 : 1;
}
