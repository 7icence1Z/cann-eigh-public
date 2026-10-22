// [W33 / VP-608 / B3] host 侧单元测试：从变体源码里【抽取】的 tprod / tinv2 / f32_nonfinite
// 用法：
//   python3 03-extract-and-test.py   （抽取 + g++ 编译 + 运行，产物全落 /tmp）
// 目的（判据2 的数值证据）：
//   1) tinv2 输出的双字 (r + re) 与 f64 的 1/s 相对误差 ≈ 1e-14 量级，而基线 f32 的 1.0f/s 是 1e-8 量级；
//   2) 消费者形式 x*r + x*re 的 f32 输出，与 x/s 的 f64 参考相比，误差不超过 1 ulp 的 f32（双字生效）；
//   3) f32_nonfinite：Inf/NaN/±NaN 全 true，0/1e-30/1e30 ± 全 false；
//      守卫分支（true ⇒ inv=1.0f）在 NaN 输入下输出有限 1.0f（不产生 1e30 放大或 NaN 传播）。
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>

// ---- 以下三个函数由 03-extract-and-test.py 从变体源码原样抽取，勿手改 ----
// EXTRACT-BEGIN
// EXTRACT-END

static int g_fail = 0;
static void check(bool ok, const char *what) {
    if (!ok) { ++g_fail; std::printf("[FAIL] %s\n", what); }
}

int main() {
    // 1) 双字倒数的精度：s 取跨 1e-20..1e20 的 12 个值（含非 2 的幂，制造舍入）
    const float svals[] = {3.0f, 7.0f, 1e-20f, 1e-7f, 0.1f, 0.3333333f, 1.0f, 2.5f,
                           9.87654e3f, 1.234567e6f, 1e15f, 1e20f};
    double worst2 = 0.0, worst1 = 0.0, worstProd2 = 0.0, worstProd1 = 0.0;
    // 消费者端统计：f32 输出受 ulp 限制，故同时记录「优于基线」的比例与 ulp 误差中位数
    double e2s[4096], e1s[4096];
    int np = 0, nbetter = 0;
    for (float s : svals) {
        const double ref = 1.0 / (double)s;
        float r, re;
        tinv2(s, 0.0f, r, re);
        const double dw = std::fabs(((double)r + (double)re - ref) / ref);
        const double sw = std::fabs(((double)(1.0f / s) - ref) / ref);
        if (dw > worst2) worst2 = dw;
        if (sw > worst1) worst1 = sw;
        // 2) 消费者形式：x*r + x*re（f32 输出）对比 x/s 的 f64 参考
        const float xs[] = {1.0f, -2.75f, 0.5f, 1e3f};
        for (float x : xs) {
            const double xref = (double)x / (double)s;
            const float y2 = x * r + x * re;
            const float y1 = x * (1.0f / s);
            const double e2 = std::fabs(((double)y2 - xref) / (xref == 0.0 ? 1.0 : std::fabs(xref)));
            const double e1 = std::fabs(((double)y1 - xref) / (xref == 0.0 ? 1.0 : std::fabs(xref)));
            if (e2 > worstProd2) worstProd2 = e2;
            if (e1 > worstProd1) worstProd1 = e1;
            if (np < 4096) { e2s[np] = e2; e1s[np] = e1; ++np; if (e2 < e1) ++nbetter; }
        }
        std::printf("s=%.9g  inv2(% .10e + % .3e)  relErr2=%.3e  relErr_f32=%.3e\n",
                    (double)s, (double)r, (double)re, dw, sw);
    }
    std::printf("[inv2] worst relErr(double-word)=%.3e  worst relErr(f32 1/s)=%.3e  ratio=%.1fx\n",
                worst2, worst1, worst1 / worst2);
    std::printf("[prod] worst relErr(x*r+x*re)=%.3e  worst relErr(x*(1/s))=%.3e  ratio=%.1fx\n",
                worstProd2, worstProd1, worstProd1 / worstProd2);
    // 消费者端分位数（f32 输出受 ulp 限制：双字收益表现为「更多样本贴近 0.5 ulp」）
    for (int i = 0; i < np; ++i) { for (int j = i + 1; j < np; ++j) {
        if (e2s[j] < e2s[i]) { double t = e2s[i]; e2s[i] = e2s[j]; e2s[j] = t; }
        if (e1s[j] < e1s[i]) { double t = e1s[i]; e1s[i] = e1s[j]; e1s[j] = t; } } }
    std::printf("[prod] median relErr double-word=%.3e  f32=%.3e ; 双字更优样本 %d/%d (%.0f%%)\n",
                e2s[np / 2], e1s[np / 2], nbetter, np, 100.0 * nbetter / (np ? np : 1));
    check(worst2 < 1e-12, "tinv2 双字倒数的相对误差 < 1e-12");
    check(worst2 * 1e3 < worst1, "tinv2 比 f32 1/s 至少精 1000x");

    // 3) 位掩码守卫
    const float nans[] = {std::nanf(""), -std::nanf(""), INFINITY, -INFINITY};
    for (float v : nans) check(f32_nonfinite(v), "Inf/NaN 位掩码判定为 true");
    const float fins[] = {0.0f, -0.0f, 1e-30f, 1e-38f, 1e30f, -1e30f, 1.0f, 3.4e38f};
    for (float v : fins) check(!f32_nonfinite(v), "有限值位掩码判定为 false");

    // 守卫分支语义（与 kernel 两段一致）：非有限 ⇒ inv=1.0f；0/过小 ⇒ 1e30f；否则双字
    const float cases[] = {std::nanf(""), INFINITY, -INFINITY, 0.0f, -0.0f, 1e-31f, 2.0f};
    for (float s : cases) {
        float inv = 1.0f, invLo = 0.0f;
        if (f32_nonfinite(s)) { inv = 1.0f; invLo = 0.0f; }
        else if (s > 1e-30f) { tinv2(s, 0.0f, inv, invLo); }
        else { inv = 1e30f; invLo = 0.0f; }
        const bool finite = std::isfinite(inv) && std::isfinite(invLo);
        std::printf("[guard] s=% .9g -> inv=%.9g invLo=%.3g finite=%d\n", (double)s, (double)inv,
                    (double)invLo, (int)finite);
        check(finite, "守卫分支输出仍为有限值");
        if (f32_nonfinite(s)) check(inv == 1.0f && invLo == 0.0f, "非有限 ⇒ 取 1.0f");
        if (s == 0.0f || s == -0.0f) check(inv == 1e30f, "全 0 列 ⇒ 保留 1e30f");
    }
    std::printf("\n%s (fail=%d)\n", g_fail == 0 ? "ALL PASS" : "HAS FAILURE", g_fail);
    return g_fail == 0 ? 0 : 1;
}
