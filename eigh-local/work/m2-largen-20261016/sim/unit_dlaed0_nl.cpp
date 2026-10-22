// unit_dlaed0_nl.cpp —— 指定 n 列表的 M1DDlaed0 端到端对拍（用于测 2 的幂尺寸，如 n=128）
// 用法: ./uapp <nList,逗号分隔> <seed> <outfile>
#include "/home/wzh/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int main(int argc, char **argv) {
    const char *nl = (argc > 1) ? argv[1] : "26,32,50,64,128";
    const uint64_t seed = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;
    const char *outPath = (argc > 3) ? argv[3] : "/tmp/unit_nl.txt";

    int64_t ns[64], cases = 0;
    {
        char *dup = strdup(nl);
        for (char *p = strtok(dup, ","); p && cases < 64; p = strtok(nullptr, ","))
            ns[cases++] = atoll(p);
    }
    int64_t nmax = 0;
    for (int64_t c = 0; c < cases; ++c) if (ns[c] > nmax) nmax = ns[c];

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    const int64_t nn = nmax;
    const int64_t CB = 0, SBt = 2 * (nn + 2), DB = SBt + (nn + 2);
    const int64_t EB = DB + nn + 2, ZB = EB + nn + 2, QL = ZB + nn * nn;
    const int64_t TMPB = QL + nn * nn, DLAMBDAB = TMPB + nn * nn + 8, WB = DLAMBDAB + 2 * nn + 60;
    const int64_t Z1B = WB + nn + 2, SBdd = Z1B + nn + 2;
    const int64_t szTF = SBdd + nn * nn + 2 * nn + 32;
    pipe.InitBuffer(tb, szTF * 2 * sizeof(float));
    pipe.InitBuffer(tbI, 6 * (nn + 8) * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();
    const int64_t IWORKB = 0, INDXQB = nn + 8, INDXB2 = 2 * (nn + 8), INDXCB = 3 * (nn + 8);
    const int64_t INDXPB = 4 * (nn + 8), CTOTB = 5 * (nn + 8);

    Lcg rng(seed);
    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[unit] cannot open %s\n", outPath); return 1; }
    for (int64_t c = 0; c < cases; ++c) {
        const int64_t n = ns[c];
        std::vector<double> d(n + 2), e(n + 2);
        d[1] = rng.next() * 4.0;
        for (int64_t j = 2; j <= n; ++j) d[j] = d[j - 1] + rng.next() * 0.4;
        for (int64_t j = 1; j <= n - 1; ++j) e[j] = (rng.next() > 0.0 ? 1.0 : -1.0) * (0.05 + rng.uni());
        std::vector<double> dOrig(d), eOrig(e);
        for (int64_t j = 1; j <= n; ++j) tf_set(t, DB + j, tf_mk((float)d[j]));
        for (int64_t j = 1; j <= n - 1; ++j) tf_set(t, EB + j, tf_mk((float)e[j]));
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= n; ++j)
                tf_set(t, ZB + (i - 1) * n + (j - 1), tf_mk(i == j ? 1.0f : 0.0f));
        for (int64_t j = 1; j <= 6 * (nn + 8); ++j) it.SetValue(j - 1, 0);

        M1DDlaed0(t, n, DB, EB, ZB, QL, TMPB, DLAMBDAB, WB, Z1B, SBdd,
                  it, IWORKB, it, INDXQB, it, INDXB2, it, INDXCB, it, INDXPB, it, CTOTB,
                  CB, SBt);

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
    std::printf("[unit] %lld cases -> %s\n", (long long)cases, outPath);
    return 0;
}
