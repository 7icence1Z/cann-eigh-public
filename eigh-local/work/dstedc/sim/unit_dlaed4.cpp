// unit_dlaed4.cpp —— M1DDlaed4 单函数对拍 harness（非提交件）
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

constexpr int64_t kMaxN = 20;

}  // namespace

int main(int argc, char **argv) {
    const int64_t nCases = (argc > 1) ? std::atoll(argv[1]) : 300;
    const uint64_t seed  = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;
    const char *outPath  = (argc > 3) ? argv[3] : "/tmp/unit_dlaed4.txt";

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 4096 * sizeof(float));
    LocalTensor<float> t = tb.Get<float>();

    // 段布局（two-float 逻辑索引）
    const int64_t DB = 0, ZB = 32, DELTAB = 64;

    Lcg rng(seed);
    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[unit] cannot open %s\n", outPath); return 1; }
    for (int64_t c = 0; c < nCases; ++c) {
        const int64_t n = 3 + (int64_t)(rng.uni() * (kMaxN - 2));   // 3..kMaxN
        const int64_t i = 1 + (int64_t)(rng.uni() * n * 0.999999);  // 1..n

        double d[kMaxN + 1];
        double z[kMaxN + 1];
        d[1] = rng.next() * 4.0;
        for (int64_t j = 2; j <= n; ++j)
            d[j] = d[j - 1] + 0.2 + rng.uni() * 2.0;                // 严格升序
        for (int64_t j = 1; j <= n; ++j) z[j] = rng.uni() * 2.0;    // 非负
        const double rho = 0.05 + rng.uni() * 3.0;

        for (int64_t j = 1; j <= n; ++j) {
            tf_set(t, DB + j, tf_mk((float)d[j]));
            tf_set(t, ZB + j, tf_mk((float)z[j]));
            tf_set(t, DELTAB + j, tf_mk(0.0f));
        }

        TwoFloat dlam;
        int64_t info = 0;
        M1DDlaed4(n, i, t, DB, ZB, tf_mk((float)rho), DELTAB, dlam, info);

        std::fprintf(f, "%lld %lld %.17g", (long long)n, (long long)i, rho);
        for (int64_t j = 1; j <= n; ++j) std::fprintf(f, " %.17g", d[j]);
        for (int64_t j = 1; j <= n; ++j) std::fprintf(f, " %.17g", z[j]);
        std::fprintf(f, " %.17g %lld", (double)dlam.hi + (double)dlam.lo, (long long)info);
        for (int64_t j = 1; j <= n; ++j) {
            const TwoFloat dj = tf_get(t, DELTAB + j);
            std::fprintf(f, " %.17g", (double)dj.hi + (double)dj.lo);
        }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::printf("[unit] %lld cases -> %s\n", (long long)nCases, outPath);
    return 0;
}
