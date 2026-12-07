// ============================================================================
// probe_vec.cpp -- [DIVSQRT-PROBE] 本地 hostsim 替身里「矢量原语 vs 标量表达式」
//                   的逐位（uint32 位模式）对拍工具。
//
// 【必读的诚实前提】
//   本程序用的是 D:\cann2026\ref\tools\hostsim_kmax2\kernel_operator.h 的**主机侧替身**：
//     * AscendC::Div   ==> for(i) dst[i] = src0[i] / src1[i];      // 就是 C++ 的 /
//     * AscendC::Sqrt  ==> for(i) dst[i] = std::sqrt(src[i]);      // 就是 libm 的 sqrt
//   所以「矢量 Div 与标量 / 是否逐位相同」在本环境里是**恒等式**（同一台 x86、同一个
//   编译器、同一条 divss），**测出来必然是 0 差异**。这不是对 Ascend 910B 的测量。
//
//   本程序真正能测（也确实是真测量）的是**语义/控制流层面的差异**：
//     * 内核的标量例程是 SqrtScalar(x) = (x<=0 ? 0 : 0.5*(sqrt(x) + x/sqrt(x)))
//       —— 比裸 sqrt 多一步 Newton 修正 + 一个 x<=0 守卫。
//       它与矢量 Sqrt（裸 sqrt）**不是同一个函数**，差异在 x86 上就能测出来。
//     * 阶段 A 的 cf 站点：标量链 (((-0.5*t)*t)*r) vs 矢量链 Mul/Muls/Mul 的逐位等价，
//       这是 §2.8 的 ∎ 证明的**可执行核对**。
//
// 用法：probe_vec <trace_dir>  ；结果以 TSV 打到 stdout。
// ============================================================================
#include "kernel_operator.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <random>
#include <limits>

using namespace AscendC;

// ------------------------------------------------------------------ 位工具
static inline uint32_t f2b(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static inline float b2f(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }

// 单调序（用于 ULP 距离）
static inline int64_t ordered(float x) {
    const uint32_t u = f2b(x);
    return (u & 0x80000000u) ? -static_cast<int64_t>(u & 0x7fffffffu)
                             : static_cast<int64_t>(u);
}
static inline int64_t ulp_diff(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b)) return INT64_MAX;
    return std::llabs(ordered(a) - ordered(b));
}

// ------------------------------------------------------------------ UB
static TPipe            g_pipe;
static TBuf<TPosition::VECCALC> g_buf;
static LocalTensor<float>       g_A, g_B, g_C, g_D;
static const int                LANE = 64;

static void ub_init() {
    g_pipe.InitBuffer(g_buf, static_cast<size_t>(4 * LANE * 4));
    LocalTensor<float> t = g_buf.Get<float>();
    g_A = t[0 * LANE];
    g_B = t[1 * LANE];
    g_C = t[2 * LANE];
    g_D = t[3 * LANE];
}

// ------------------------------------------------------------------ 统计
struct Stat {
    const char* tag = "";
    long long   total = 0;
    long long   diff = 0;
    long long   maxulp = 0;
    long long   ulp_over1 = 0;
    int         shown = 0;
    void add(const char* t) { tag = t; }
};

static void report(const Stat& s) {
    std::printf("SUM\t%s\t%lld\t%lld\t%lld\t%lld\n",
                s.tag, s.total, s.diff, s.maxulp, s.ulp_over1);
}

// 逐元素比较：scalar[] vs vector[]（两条路径都已有值）
static void compare(Stat& s, const std::vector<float>& sv, const std::vector<float>& vv,
                    const std::vector<float>& a, const std::vector<float>& b) {
    for (size_t i = 0; i < sv.size(); ++i) {
        s.total++;
        const uint32_t x = f2b(sv[i]), y = f2b(vv[i]);
        if (x != y) {
            s.diff++;
            const int64_t u = ulp_diff(sv[i], vv[i]);
            if (u > s.maxulp) s.maxulp = u;
            if (u > 1) s.ulp_over1++;
            if (s.shown < 10) {
                s.shown++;
                std::printf("DIFF\t%s\t%zu\t%08x\t%08x\t%08x\t%08x\t%lld\t%a\t%a\n",
                            s.tag, i, f2b(a[i]), f2b(b[i]), x, y, (long long)u,
                            (double)sv[i], (double)vv[i]);
            }
        } else {
            const int64_t u = ulp_diff(sv[i], vv[i]);
            if (u > s.maxulp) s.maxulp = u;
        }
    }
}

// ================================================================ 实验 A: Div
// scalar: 标量 `/`（用 volatile 挡住自动向量化，保证走 divss）
// vector: AscendC::Div（替身内部是逐元素 `/`）
static void run_div(const char* tag,
                    const std::vector<float>& a, const std::vector<float>& b) {
    Stat st; st.add(tag);
    std::vector<float> sv(a.size()), vv(a.size());
    for (size_t base = 0; base < a.size(); base += LANE) {
        const int cnt = static_cast<int>(std::min<size_t>(LANE, a.size() - base));
        for (int i = 0; i < cnt; ++i) { g_A.SetValue(i, a[base + i]); g_B.SetValue(i, b[base + i]); }
        AscendC::Div(g_C, g_A, g_B, static_cast<uint32_t>(cnt));
        for (int i = 0; i < cnt; ++i) {
            volatile float q = a[base + i] / b[base + i];
            sv[base + i] = q;
            vv[base + i] = g_C.GetValue(i);
        }
    }
    compare(st, sv, vv, a, b);
    report(st);
}

// ================================================================ 实验 B: Sqrt
// 三种「标量」口径都打：
//   B1  AscendC::Sqrt   vs  std::sqrt      （替身恒等式）
//   B2  AscendC::Sqrt   vs  SqrtScalar     （内核真实标量例程 —— 非恒等）
//   B3  std::sqrt       vs  SqrtScalar     （Newton 修正本身的影响）
static inline float SqrtScalarKernel(float x) {           // 抄自 :41-45
    if (x <= 0.0f) return 0.0f;
    const float y = sqrt(x);
    return 0.5f * (y + x / y);
}

static Stat sB1, sB2, sB3;

static void run_sqrt(const char* tag, const std::vector<float>& x) {
    Stat s1, s2, s3;
    s1.add("B1_Sqrt_vs_sqrtf");
    s2.add("B2_Sqrt_vs_SqrtScalar");
    s3.add("B3_sqrtf_vs_SqrtScalar");
    std::vector<float> vv(x.size()), q1(x.size()), q2(x.size());
    for (size_t base = 0; base < x.size(); base += LANE) {
        const int cnt = static_cast<int>(std::min<size_t>(LANE, x.size() - base));
        for (int i = 0; i < cnt; ++i) g_A.SetValue(i, x[base + i]);
        AscendC::Sqrt(g_C, g_A, cnt);
        for (int i = 0; i < cnt; ++i) {
            const float xi = x[base + i];
            volatile float qq = std::sqrt(xi);
            vv[base + i] = g_C.GetValue(i);
            q1[base + i] = qq;
            q2[base + i] = SqrtScalarKernel(xi);
        }
    }
    std::vector<float> z(x.size(), 0.0f);
    compare(s1, q1, vv, x, z);   // B1: 矢量 Sqrt  vs  std::sqrt
    compare(s2, q2, vv, x, z);   // B2: 矢量 Sqrt  vs  内核 SqrtScalar
    compare(s3, q2, q1, x, z);   // B3: std::sqrt   vs  内核 SqrtScalar

    // 让 tag 带上输入集合名，便于在报告里分开看
    static char bufs[3][96];
    std::snprintf(bufs[0], sizeof(bufs[0]), "%s/%s", tag, "Sqrt_vs_sqrtf");
    std::snprintf(bufs[1], sizeof(bufs[1]), "%s/%s", tag, "Sqrt_vs_SqrtScalar");
    std::snprintf(bufs[2], sizeof(bufs[2]), "%s/%s", tag, "sqrtf_vs_SqrtScalar");
    s1.tag = bufs[0]; s2.tag = bufs[1]; s3.tag = bufs[2];
    report(s1); report(s2); report(s3);
    // 汇总
    sB1.total += s1.total; sB1.diff += s1.diff; sB2.total += s2.total; sB2.diff += s2.diff;
    if (s1.maxulp > sB1.maxulp) sB1.maxulp = s1.maxulp;
    if (s2.maxulp > sB2.maxulp) sB2.maxulp = s2.maxulp;
}

// ---- 关键边界表：只在 main 里打一次
static void specials_table() {
    const float specials[] = {
        +0.0f, -0.0f, -1.0f, -1e-30f, -1e-45f, -3.4028235e38f,
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        1e-45f, 1.1754944e-38f, 1.0f, 4.0f, 2.0f, 0.25f
    };
    const char* sname[] = {
        "+0.0f", "-0.0f", "-1.0f", "-1e-30f", "-1e-45f", "-FLT_MAX",
        "-inf", "+inf", "NaN", "1e-45f(denorm min)", "FLT_MIN", "1.0f", "4.0f", "2.0f", "0.25f"
    };
    for (int i = 0; i < 15; ++i) {
        const float xi = specials[i];
        g_A.SetValue(0, xi);
        AscendC::Sqrt(g_C, g_A, 1);
        const float vec = g_C.GetValue(0);
        const float sca = SqrtScalarKernel(xi);
        std::printf("SPECIAL\t%s\t%08x\t%08x\t%08x\t%s\n",
                    sname[i], f2b(xi), f2b(sca), f2b(vec),
                    (f2b(sca) == f2b(vec)) ? "SAME" : "DIFF");
    }
}

// ================================================================ 阶段 A: cf 站点
// 标量: cf = -0.5f * tauU * tauU * r ; 矢量: fl(t*t) -> *-0.5 -> *r
static void run_cf(const char* tag,
                   const std::vector<float>& tau, const std::vector<float>& r) {
    Stat st; st.add(tag);
    std::vector<float> sv(tau.size()), vv(tau.size());
    for (size_t base = 0; base < tau.size(); base += LANE) {
        const int cnt = static_cast<int>(std::min<size_t>(LANE, tau.size() - base));
        for (int i = 0; i < cnt; ++i) {
            g_A.SetValue(i, tau[base + i]);
            g_B.SetValue(i, r[base + i]);
        }
        AscendC::Mul (g_C, g_A, g_A, static_cast<uint32_t>(cnt));   // t*t
        AscendC::Muls(g_C, g_C, -0.5f, static_cast<uint32_t>(cnt)); // -0.5*fl(t^2)
        AscendC::Mul (g_D, g_C, g_B, static_cast<uint32_t>(cnt));   // cf
        for (int i = 0; i < cnt; ++i) {
            volatile float c = -0.5f * tau[base + i] * tau[base + i] * r[base + i];
            sv[base + i] = c;
            vv[base + i] = g_D.GetValue(i);
        }
    }
    compare(st, sv, vv, tau, r);
    report(st);
}

// ================================================================ 输入集合
static std::mt19937_64 g_rng(20261104ull);
static float uni(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

// 真实序列（来自 var_trace 日志）
static std::vector<float> g_R0, g_x0, g_xn, g_tauU, g_sg, g_tnlead, g_hypArg, g_cf;

int main(int argc, char** argv) {
    ub_init();
    specials_table();

    // ---------- A1 正常量级：a,b ∈ [1e-3,1e3] 对数均匀，1e5 组
    {
        std::vector<float> a, b;
        for (int i = 0; i < 100000; ++i) {
            a.push_back(std::pow(10.0f, uni(-3.0f, 3.0f)) * (uni(0.0f, 1.0f) < 0.5f ? -1.0f : 1.0f));
            b.push_back(std::pow(10.0f, uni(-3.0f, 3.0f)) * (uni(0.0f, 1.0f) < 0.5f ? -1.0f : 1.0f));
        }
        run_div("A1_normal_1e-3_1e3", a, b);
    }
    // ---------- A2 次正规 a（1e-38 .. 1e-45），b 正常
    {
        std::vector<float> a, b;
        for (int i = 0; i < 20000; ++i) {
            const float m = uni(1.0f, 1.9999f);
            const int   e = -38 - (i % 8);         // 1e-38 .. 1e-45
            a.push_back(std::ldexp(m, e) * (i & 1 ? -1.0f : 1.0f));
            b.push_back(std::pow(10.0f, uni(-3.0f, 3.0f)) * ((i & 2) ? -1.0f : 1.0f));
        }
        run_div("A2_subnormal_a", a, b);
    }
    // ---------- A3 结果次正规：a/b < 1.18e-38
    {
        std::vector<float> a, b;
        for (int i = 0; i < 20000; ++i) {
            const float m = uni(1.0f, 1.9999f);
            a.push_back(std::ldexp(m, -40 - (i % 6)) * (i & 1 ? -1.0f : 1.0f));
            b.push_back(std::ldexp(uni(1.0f, 1.9999f), 2 + (i % 5)) * ((i & 2) ? -1.0f : 1.0f));
        }
        run_div("A3_subnormal_result", a, b);
    }
    // ---------- A4 b == 0（±0）
    {
        std::vector<float> a, b;
        for (int i = 0; i < 2000; ++i) {
            a.push_back(std::pow(10.0f, uni(-3.0f, 3.0f)) * (i & 1 ? -1.0f : 1.0f));
            b.push_back((i & 2) ? -0.0f : 0.0f);
        }
        run_div("A4_b_zero", a, b);
    }
    // ---------- A5 a == b -> 恰好 1.0
    {
        std::vector<float> a, b;
        for (int i = 0; i < 20000; ++i) {
            const float v = std::pow(10.0f, uni(-3.0f, 3.0f)) * (i & 1 ? -1.0f : 1.0f);
            a.push_back(v); b.push_back(v);
        }
        run_div("A5_a_eq_b", a, b);
    }

    // ---------- B1 正常正数 x ∈ [1e-38,1e38]，1e5 组
    {
        std::vector<float> x;
        for (int i = 0; i < 100000; ++i) x.push_back(std::pow(10.0f, uni(-38.0f, 38.0f)));
        run_sqrt("B1_normal", x);
    }
    // ---------- B2 完全平方数 k^2, k=1..1000
    {
        std::vector<float> x;
        for (int k = 1; k <= 1000; ++k) x.push_back(static_cast<float>(k) * static_cast<float>(k));
        run_sqrt("B2_perfect_square", x);
    }
    // ---------- B3 次正规输入
    {
        std::vector<float> x;
        for (int i = 0; i < 20000; ++i) x.push_back(std::ldexp(uni(1.0f, 1.9999f), -40 - (i % 7)));
        run_sqrt("B3_subnormal", x);
    }
    // ---------- B4 x == 0 / B5 x<0 / B6 inf,NaN
    {
        std::vector<float> x;
        for (int i = 0; i < 2000; ++i) x.push_back((i & 1) ? -0.0f : 0.0f);
        run_sqrt("B4_zero", x);
    }
    {
        std::vector<float> x;
        for (int i = 0; i < 20000; ++i) {
            const float m = uni(1.0f, 1.9999f);
            x.push_back(std::ldexp(-m, -1 - (i % 40)));   // 负、含次正规
        }
        run_sqrt("B5_negative", x);
    }
    {
        std::vector<float> x;
        for (int i = 0; i < 200; ++i) {
            x.push_back((i % 3 == 0) ? std::numeric_limits<float>::infinity()
                       : (i % 3 == 1) ? std::numeric_limits<float>::quiet_NaN()
                                      : -std::numeric_limits<float>::infinity());
        }
        run_sqrt("B6_inf_nan", x);
    }

    // ---------- 真实值（从 var_trace 的日志读，argv[1] 是 logs 目录）
    if (argc >= 2) {
        const std::string dir = argv[1];
        std::vector<float>& R0 = g_R0;
        std::vector<float>& x0 = g_x0;
        std::vector<float>& xn = g_xn;
        std::vector<float>& tauU = g_tauU;
        std::vector<float>& sgv = g_sg;
        std::vector<float>& tnlead = g_tnlead;
        std::vector<float>& hypArg = g_hypArg;
        std::vector<float>& cf = g_cf;
        for (int n : {15, 16, 50, 64}) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/trace_n%d.txt", dir.c_str(), n);
            FILE* f = std::fopen(path, "r");
            if (f == nullptr) { std::fprintf(stderr, "missing %s\n", path); continue; }
            char line[2048];
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                // 逐 token 解析：tag n k <double>...
                std::vector<std::string> tok;
                {
                    char* p = std::strtok(line, " \t\r\n");
                    while (p != nullptr) { tok.push_back(p); p = std::strtok(nullptr, " \t\r\n"); }
                }
                if (tok.size() < 4) continue;
                auto d = [&](size_t i) { return static_cast<float>(std::strtod(tok[i].c_str(), nullptr)); };
                if (tok[0] == "TR1" && tok.size() >= 7) {
                    x0.push_back(d(3)); R0.push_back(d(5)); xn.push_back(d(6));
                } else if (tok[0] == "TR2" && tok.size() >= 10) {
                    sgv.push_back(d(3)); tauU.push_back(d(7)); tnlead.push_back(d(8)); hypArg.push_back(d(9));
                } else if (tok[0] == "TR3" && tok.size() >= 6) {
                    cf.push_back(d(5));
                }
            }
            std::fclose(f);
        }
        std::fprintf(stderr, "REALCOUNT R0=%zu x0=%zu xn=%zu tauU=%zu tnlead=%zu hypArg=%zu cf=%zu\n",
                     R0.size(), x0.size(), xn.size(), tauU.size(), tnlead.size(),
                     hypArg.size(), cf.size());
        // A6: 真实除法 —— 内核里就是 sg / (tn*lead)，tn*lead 由 trace 直接给出
        if (!sgv.empty() && sgv.size() == tnlead.size()) {
            run_div("A6_real_sg_over_tnlead", sgv, tnlead);
        }
        // B7: 真实 sqrt 入参 1（R0：xn = SqrtScalar(R0)）
        if (!R0.empty()) run_sqrt("B7_real_R0", R0);
        // B8: 真实 sqrt 入参 2（M1DAHyp 的 a*a+b*b）
        if (!hypArg.empty()) run_sqrt("B8_real_hypArg", hypArg);
        // B9: 真实 tauU 的绝对值（第二去向，不参与 sqrt，但覆盖量级）
        if (!tauU.empty()) {
            std::vector<float> v;
            for (float t : tauU) v.push_back(std::fabs(t));
            run_sqrt("B9_real_abs_tauU", v);
        }
        // C1: 阶段 A 的 cf 链用真实的 (tauU, R0_of_cf)
        if (!tauU.empty() && !cf.empty()) {
            const size_t m = std::min(tauU.size(), cf.size());
            // 由 cf 反推 r = cf / (-0.5*t^2) 会引入额外舍入；这里直接用 trace 的 R0 顺序
            std::vector<float> t(tauU.begin(), tauU.begin() + m);
            std::vector<float> r;
            for (size_t i = 0; i < m && i < R0.size(); ++i) r.push_back(R0[i]);
            if (r.size() == m) run_cf("C1_phaseA_cf_real", t, r);
        }
    }

    // ---------- 阶段 A 的 cf 链：合成覆盖
    {
        std::vector<float> t, r;
        for (int i = 0; i < 100000; ++i) {
            t.push_back(std::pow(10.0f, uni(-8.0f, 8.0f)) * (i & 1 ? -1.0f : 1.0f));
            r.push_back(std::pow(10.0f, uni(-20.0f, 20.0f)) * (i & 2 ? -1.0f : 1.0f));
        }
        run_cf("C2_phaseA_cf_synth", t, r);
    }

    // ---------- B10 关键：**按 §2.3 保留 Newton 步**的矢量配方 vs 内目标量例程
    //   标量:  y = sqrtf(x);  0.5*(y + x/y)          （x<=0 -> 0）
    //   矢量:  y = Sqrt(x);   0.5*(y + Div(x,y))     （x<=0 -> 0，另需 Select 掩码）
    // 在替身里两者每个单步都是同一台 x86 的同一条指令，因此**必然逐位相同**；
    // 本实验钉的是「配方没有改结构」，不是「真机等价」。
    {
        Stat st; st.add("B10_vecNewtRecipe_vs_SqrtScalar");
        std::vector<float> sv, vv, xs;
        for (int i = 0; i < 100000; ++i) xs.push_back(std::pow(10.0f, uni(-38.0f, 38.0f)));
        for (float t : g_hypArg) if (t > 0.0f) xs.push_back(t);
        for (float t : g_R0)     if (t > 0.0f) xs.push_back(t);
        std::fprintf(stderr, "B10 inputs=%zu (incl. real %zu)\n", xs.size(),
                     g_hypArg.size() + g_R0.size());
        sv.resize(xs.size()); vv.resize(xs.size());
        for (size_t base = 0; base < xs.size(); base += LANE) {
            const int cnt = static_cast<int>(std::min<size_t>(LANE, xs.size() - base));
            for (int i = 0; i < cnt; ++i) g_A.SetValue(i, xs[base + i]);
            AscendC::Sqrt(g_C, g_A, static_cast<uint32_t>(cnt));          // y
            AscendC::Div (g_D, g_A, g_C, static_cast<uint32_t>(cnt));     // x/y
            AscendC::Add (g_D, g_D, g_C, static_cast<uint32_t>(cnt));     // y + x/y
            AscendC::Muls(g_D, g_D, 0.5f, static_cast<uint32_t>(cnt));    // *0.5
            for (int i = 0; i < cnt; ++i) {
                const float xi = xs[base + i];
                volatile float y = std::sqrt(xi);
                volatile float q = xi / y;
                volatile float s = y + q;
                sv[base + i] = 0.5f * s;
                vv[base + i] = g_D.GetValue(i);
            }
        }
        std::vector<float> z(xs.size(), 0.0f);
        compare(st, sv, vv, xs, z);
        report(st);
    }
    return 0;
}
