// unit_dlaed0.cpp —— M1DDlaed0 端到端对拍 harness：随机三对角 → 分治 → 与蓝本对拍
// 用法: ./uapp <ncases> <seed> <outfile>
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace {

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    double next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (double)((s >> 33) & 0xFFFFFF) / 16777216.0 - 0.5;
    }
    double uni() { return next() + 0.5; }
};

}  // namespace

// 段布局（two-float 逻辑槽，n ≤ 64；总预算 n=64：~3.2*64² ≈ 33k 槽 = 66k floats = 264KB？——按实际算）
// tM: TF floats 计算见下 main
int main(int argc, char **argv) {
    const int64_t nCases = (argc > 1) ? std::atoll(argv[1]) : 60;
    const uint64_t seed  = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;
    const char *outPath  = (argc > 3) ? argv[3] : "/tmp/unit_dlaed0.txt";

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    Lcg rng0(seed);
    // 需要先知道最大 n ⇒ 预扫一遍生成 n 列表
    int64_t ns[64], cases = 0;
    Lcg rngA = rng0;
    for (int64_t c = 0; c < nCases; ++c) {
        ns[cases++] = (c == 3) ? 62 : (1 + (int64_t)(rngA.uni() * 64));   // 固定 seed4 第 4 例为 n=62
    }
    int64_t nmax = 0;
    for (int64_t c = 0; c < cases; ++c) if (ns[c] > nmax) nmax = ns[c];

    // UB 段规划（two-float 逻辑槽；n 用 nmax 保护）
    //   [CB|SBt] 独立 2(nn+2) 槽放在最前 ⇒ 不与 D/E/ZB 冲突（此前 CB=0 直接屈 D，dsteqr 写 C/S 覆盖 D/E ⇒ trace 不守恒根因）
    // ── ★ 段间距规则（2026-10-13 定）：DLAMBDAB 之后必须预留 ≥ 2n+60 槽 ──
    //   M1DDlaed3 内 deltab = DLAMBDAB + k + 24（k ≤ n），
    //   M1DDlaed4 内部临时区再需 ~n+28 槽 ⇒ 最大占用 = DLAMBDAB + 2n + 52。
    //   旧布局 WB 紧贴 DLAMBDAB+n+2 ⇒ dlaed4 临时区覆写 W（世俗方程输入）⇒ 链路 λ 偏 1e-2~8e-2 + NaN。
    const int64_t nn = nmax;
    const int64_t CB = 0, SBt = 2 * (nn + 2), DB = SBt + (nn + 2);
    const int64_t EB = DB + nn + 2, ZB = EB + nn + 2, QL = ZB + nn * nn;
    const int64_t TMPB = QL + nn * nn, DLAMBDAB = TMPB + nn * nn + 8, WB = DLAMBDAB + 2 * nn + 60;
    const int64_t Z1B = WB + nn + 2, SBdd = Z1B + nn + 2;   // SBdd = dlaed3 的独立 S 段
    const int64_t szTF = SBdd + nn * nn + 2 * nn + 32;   // ★ S 段需 ≥ matsiz² 槽（n=nn 时）
    pipe.InitBuffer(tb, szTF * 2 * sizeof(float));
    pipe.InitBuffer(tbI, 6 * (nn + 8) * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();
    const int64_t IWORKB = 0, INDXQB = nn + 8, INDXB2 = 2 * (nn + 8), INDXCB = 3 * (nn + 8);
    const int64_t INDXPB = 4 * (nn + 8), CTOTB = 5 * (nn + 8);

    Lcg rng(seed);
    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[unit] cannot open %s\n", outPath); return 1; }
    for (int64_t c = 0; c < nCases; ++c) {
        const int64_t n = ns[c];
        double d[67], e[67];
        d[1] = rng.next() * 4.0;
        for (int64_t j = 2; j <= n; ++j) d[j] = d[j - 1] + rng.next() * 0.4;
        for (int64_t j = 1; j <= n - 1; ++j) e[j] = (rng.next() > 0.0 ? 1.0 : -1.0) * (0.05 + rng.uni());
        double dOrig[67], eOrig[67];
        for (int64_t j = 1; j <= n; ++j) dOrig[j] = d[j];
        for (int64_t j = 1; j <= n - 1; ++j) eOrig[j] = e[j];
        // E[i] = e_in[i-1]，i=1..n-1（蓝本 1004–1006：E[1] 是 d(1)-d(2) 的子对角）
        for (int64_t j = 1; j <= n; ++j) tf_set(t, DB + j, tf_mk((float)d[j]));
        for (int64_t j = 1; j <= n - 1; ++j) tf_set(t, EB + j, tf_mk((float)e[j]));
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= n; ++j)
                // ★ 修复(本轮)：列偏移必须与 kernel 约定一致（列 c → 偏移 c-1）。
                //   旧代码用 `+ j`（列偏移 1..n）⇒ 单位阵被写成"超对角线"，
                //   使非对角块 (16,17)/(32,33)/(48,49) 残留 1，经 merge 放大成整列范数 √2。
                tf_set(t, ZB + (i - 1) * n + (j - 1), tf_mk(i == j ? 1.0f : 0.0f));
        for (int64_t j = 1; j <= 6 * (nn + 8); ++j) it.SetValue(j - 1, 0);

        M1DDlaed0(t, n, DB, EB, ZB, QL, TMPB, DLAMBDAB, WB, Z1B, /*SBB*/SBdd,
                  it, IWORKB, it, INDXQB, it, INDXB2, it, INDXCB, it, INDXPB, it, CTOTB,
                  /*CB*/CB, /*SBt*/SBt);

        std::fprintf(f, "%lld\n", (long long)n);
        for (int64_t j = 1; j <= n; ++j) std::fprintf(f, "%.17g ", dOrig[j]);
        std::fprintf(f, "\n");
        for (int64_t j = 1; j <= n - 1; ++j) std::fprintf(f, "%.17g ", eOrig[j]);
        std::fprintf(f, "\n");
        for (int64_t j = 1; j <= n; ++j) {
            const TwoFloat v = tf_get(t, DB + j);
            std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
        }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= n; ++j) {
                const TwoFloat v = tf_get(t, ZB + (i - 1) * n + j - 1);
                std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
            }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::printf("[unit] %lld cases -> %s\n", (long long)nCases, outPath);
    return 0;
}
