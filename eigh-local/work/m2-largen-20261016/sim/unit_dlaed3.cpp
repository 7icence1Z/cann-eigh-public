// unit_dlaed3.cpp —— M1DDlaed3 单函数对拍 harness（非提交件）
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

constexpr int64_t kMaxN = 16, kMaxK = 8;

}  // namespace

int main(int argc, char **argv) {
    const int64_t nCases = (argc > 1) ? std::atoll(argv[1]) : 200;
    const uint64_t seed  = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;
    const char *outPath  = (argc > 3) ? argv[3] : "/tmp/unit_dlaed3.txt";

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    pipe.InitBuffer(tb, 4096 * sizeof(float));
    pipe.InitBuffer(tbI, 512 * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();

    // two-float 段（逻辑槽）
    const int64_t DB = 0, ZB = 32, DELTAB = 64, DLAMBDAB = 128, WB = 224;
    const int64_t Q2B = 288, Qb = 832, SB = 1152;
    const int64_t INDXB = 0, CTOTB = 64;

    Lcg rng(seed);
    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[unit] cannot open %s\n", outPath); return 1; }
    for (int64_t c = 0; c < nCases; ++c) {
        const int64_t k  = 2 + (int64_t)(rng.uni() * (kMaxK - 1));
        const int64_t n  = k + (int64_t)(rng.uni() * (kMaxN - k));
        const int64_t n1 = 1 + (int64_t)(rng.uni() * (n - 1));

        double dl[kMaxK + 1], w[kMaxK + 1], Q[kMaxN + 1][kMaxK + 1], D[kMaxN + 1];
        dl[1] = rng.next() * 3.0;
        for (int64_t j = 2; j <= k; ++j) dl[j] = dl[j - 1] + 0.3 + rng.uni() * 2.0;
        for (int64_t j = 1; j <= k; ++j) w[j] = 0.1 + rng.uni() * 2.0;
        for (int64_t i = 1; i <= n; ++i) { D[i] = rng.next() * 2.0; }
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= k; ++j) Q[i][j] = rng.next();
        const double rho = 0.05 + rng.uni() * 2.0;


        // CTOT：三段累积计数，蓝本要求 ct1 + ct2 + ct3 <= n（且 ct1>=1）
        int64_t rem = n;
        const int64_t ct1 = 1 + (int64_t)(rng.uni() * (rem - 2 > 0 ? rem - 2 : 1));
        rem -= ct1;
        const int64_t ct2 = (int64_t)(rng.uni() * (rem + 1));
        rem -= ct2;
        const int64_t ct3 = (int64_t)(rng.uni() * (rem + 1));
        const int64_t n12 = ct1 + ct2, n23 = ct2 + ct3;

        // 置入 UB
        for (int64_t j = 1; j <= n; ++j) tf_set(t, DB + j, tf_mk((float)D[j]));
        for (int64_t j = 1; j <= k; ++j) {
            tf_set(t, DLAMBDAB + j, tf_mk((float)dl[j]));
            tf_set(t, WB + j, tf_mk((float)w[j]));
        }
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= k; ++j) tf_set(t, Qb + (i - 1) * n + j, tf_mk((float)Q[i][j]));
        // Q2：两段（n1*n12 与 n2*n23）随机
        for (int64_t q = 1; q <= n1 * n12 + (n - n1) * n23 + 4; ++q)
            tf_set(t, Q2B + q, tf_mk((float)(rng.next() * 2.0)));
        it.SetValue(CTOTB + 1, (int32_t)ct1);
        it.SetValue(CTOTB + 2, (int32_t)ct2);
        it.SetValue(CTOTB + 3, (int32_t)ct3);
        int32_t idx[kMaxK + 1];
        for (int64_t j = 1; j <= k; ++j) idx[j] = (int32_t)j;
        for (int64_t j = k; j > 1; --j) {   // 洗牌
            const int64_t r2 = 1 + (int64_t)(rng.uni() * j);
            const int32_t tmp = idx[j]; idx[j] = idx[r2]; idx[r2] = tmp;
        }
        for (int64_t j = 1; j <= k; ++j) it.SetValue(INDXB + j, idx[j]);

        M1DDlaed3(k, n, n1, t, DB, Qb, tf_mk((float)rho), DLAMBDAB, Q2B,
                  it, INDXB, it, CTOTB, WB, SB);

        // 输出：输入 + 结果
        std::fprintf(f, "%lld %lld %lld %.17g %lld %lld %lld\n",
                     (long long)k, (long long)n, (long long)n1, rho,
                     (long long)ct1, (long long)ct2, (long long)ct3);
        for (int64_t j = 1; j <= k; ++j) std::fprintf(f, "%.17g ", dl[j]);
        std::fprintf(f, "\n");
        for (int64_t j = 1; j <= k; ++j) std::fprintf(f, "%.17g ", w[j]);
        std::fprintf(f, "\n");
        for (int64_t j = 1; j <= k; ++j) std::fprintf(f, "%d ", idx[j]);
        std::fprintf(f, "\n");
        for (int64_t j = 1; j <= n; ++j) std::fprintf(f, "%.17g ", D[j]);
        std::fprintf(f, "\n");
        for (int64_t q = 1; q <= n1 * n12 + (n - n1) * n23 + 4; ++q) {
            const TwoFloat v = tf_get(t, Q2B + q);
            std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
        }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= k; ++j) std::fprintf(f, "%.17g ", Q[i][j]);
        std::fprintf(f, "\n");
        // 结果
        for (int64_t j = 1; j <= k; ++j) {
            const TwoFloat v = tf_get(t, DB + j);
            std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
        }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= k; ++j) {
                const TwoFloat v = tf_get(t, Qb + (i - 1) * n + j);
                std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
            }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::printf("[unit] %lld cases -> %s\n", (long long)nCases, outPath);
    return 0;
}
