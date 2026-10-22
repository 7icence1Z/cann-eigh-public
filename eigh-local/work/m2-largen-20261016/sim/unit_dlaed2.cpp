// unit_dlaed2.cpp —— M1DDlaed2 单函数对拍 harness（非提交件）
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

constexpr int64_t kMaxN = 12;

}  // namespace

int main(int argc, char **argv) {
    const int64_t nCases = (argc > 1) ? std::atoll(argv[1]) : 150;
    const uint64_t seed  = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;
    const char *outPath  = (argc > 3) ? argv[3] : "/tmp/unit_dlaed2.txt";

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    pipe.InitBuffer(tb, 8192 * sizeof(float));
    pipe.InitBuffer(tbI, 1024 * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();

    const int64_t DB = 0, ZB = 32, DLAMBDAB = 64, WB = 128, Q2B = 192, Qb = 384;
    const int64_t INDXQB = 0, INDXB = 32, INDXCB = 64, INDXPB = 96, CTOTB = 128;

    Lcg rng(seed);
    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[unit] cannot open %s\n", outPath); return 1; }
    for (int64_t c = 0; c < nCases; ++c) {
        const int64_t n  = 4 + (int64_t)(rng.uni() * (kMaxN - 3));
        const int64_t n1 = 1 + (int64_t)(rng.uni() * (n - 1));
        double D[kMaxN + 1], Z[kMaxN + 1], Q[kMaxN + 1][kMaxN + 1];
        int32_t iq[kMaxN + 1];
        for (int64_t i = 1; i <= n; ++i) {
            D[i] = (i == 1) ? (rng.next() * 4.0) : (D[i - 1] + 0.2 + rng.uni() * 2.0);  // 升序（真实链路 D 已排序）
            Z[i] = rng.next();
        }
        // ★ INDXQ 语义（真实链路）：前 N1 个 = 1..N1、后 N2 个 = 1..N2 的**顺序**局部序号。
        //   dlaed2 会对后半 +N1 映射到全局位置；且 dlamrg(DLAMBDA,1,1) 要求两段各自升序
        //   ⇒ 洗牌（或全局序号）会违反 LAPACK 假设、使 INDX 语义错乱。
        for (int64_t i = 1; i <= n1; ++i) iq[i] = (int32_t)i;
        for (int64_t i = n1 + 1; i <= n; ++i) iq[i] = (int32_t)(i - n1);
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= n; ++j) Q[i][j] = rng.next();
        const double rho = (rng.next() > 0.0 ? 1.0 : -1.0) * (0.05 + rng.uni() * 2.0);

        for (int64_t i = 1; i <= n; ++i) {
            tf_set(t, DB + i, tf_mk((float)D[i]));
            tf_set(t, ZB + i, tf_mk((float)Z[i]));
            tf_set(t, DLAMBDAB + i, tf_mk(0.0f));
            tf_set(t, WB + i, tf_mk(0.0f));
            it.SetValue(INDXQB + i, iq[i]);
            it.SetValue(INDXB + i, 0);
            it.SetValue(INDXCB + i, 0);
            it.SetValue(INDXPB + i, 0);
            it.SetValue(CTOTB + i, 0);
        }
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= n; ++j) tf_set(t, Qb + (i - 1) * n + j, tf_mk((float)Q[i][j]));

        TwoFloat rv = tf_mk((float)rho);
        int64_t k = -1;
        std::fprintf(stderr, "[case %lld] n=%lld n1=%lld before\n", (long long)c, (long long)n, (long long)n1);
        M1DDlaed2(n, n1, t, DB, Qb, it, INDXQB, rv, ZB, 0,
                  DLAMBDAB, WB, Q2B, it, INDXB, it, INDXCB, it, INDXPB, it, CTOTB, k);
        std::fprintf(stderr, "[case %lld] after k=%lld\n", (long long)c, (long long)k);

        std::fprintf(f, "%lld %lld %.17g\n", (long long)n, (long long)n1, rho);
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%.17g ", D[i]);
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%.17g ", Z[i]);
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%d ", iq[i]);
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= n; ++j) std::fprintf(f, "%.17g ", Q[i][j]);
        std::fprintf(f, "\n");
        // 结果
        std::fprintf(f, "%lld %.17g\n", (long long)k, (double)rv.hi + (double)rv.lo);
        for (int64_t i = 1; i <= n; ++i) {
            const TwoFloat v = tf_get(t, DB + i);
            std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
        }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i)
            for (int64_t j = 1; j <= n; ++j) {
                const TwoFloat v = tf_get(t, Qb + (i - 1) * n + j);
                std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
            }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) {
            const TwoFloat v = tf_get(t, ZB + i);
            std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
        }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%d ", it.GetValue(INDXQB + i));
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) {
            const TwoFloat v = tf_get(t, DLAMBDAB + i);
            std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
        }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) {
            const TwoFloat v = tf_get(t, WB + i);
            std::fprintf(f, "%.17g ", (double)v.hi + (double)v.lo);
        }
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%d ", it.GetValue(INDXB + i));
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%d ", it.GetValue(INDXCB + i));
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%d ", it.GetValue(INDXPB + i));
        std::fprintf(f, "\n");
        for (int64_t i = 1; i <= n; ++i) std::fprintf(f, "%d ", it.GetValue(CTOTB + i));
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::printf("[unit] %lld cases -> %s\n", (long long)nCases, outPath);
    return 0;
}
