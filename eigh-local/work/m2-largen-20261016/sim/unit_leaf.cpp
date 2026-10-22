// unit_leaf.cpp —— n=16 单叶复现：M1DTridiag?否（直接给 d/e）→ M1DDsteqr + 排序补偿 → 对拍 numpy
// 用法: ./uapp <n> <seed>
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

int main(int argc, char **argv) {
    const int64_t n = (argc > 1) ? std::atoll(argv[1]) : 16;
    const uint64_t seed = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb;
    // 布局：CB[nn+4] | SBt[nn+4] | ETMP[nn+2] | Z[2*n*n]（步长 n 槽）| D[nn+2]
    const int64_t CB = 0, SBt = n + 4, ETMP = SBt + n + 4, ZB = ETMP + n + 2, DB = ZB + 2 * n * n;
    const int64_t szTF = DB + n + 2;
    pipe.InitBuffer(tb, szTF * 2 * sizeof(float));
    LocalTensor<float> t = tb.Get<float>();

    Lcg rng(seed);
    double d[67], e[67];
    d[1] = rng.next() * 4.0;
    for (int64_t j = 2; j <= n; ++j) d[j] = d[j - 1] + rng.next() * 0.4;
    for (int64_t j = 1; j <= n - 1; ++j) e[j] = (rng.next() > 0.0 ? 1.0 : -1.0) * (0.05 + rng.uni());

    for (int64_t j = 1; j <= n; ++j) tf_set(t, DB + j, tf_mk((float)d[j]));
    for (int64_t j = 1; j <= n - 1; ++j) tf_set(t, ETMP + j, tf_mk((float)e[j]));

    M1DDsteqr(t, ZB, DB, ETMP, CB, SBt, n, n);
    // 排序补偿（与 dlaed0 相同算法）
    int32_t ord[67];
    for (int64_t k2 = 1; k2 <= n; ++k2) ord[k2] = (int32_t)k2;
    for (int64_t a = 1; a <= n; ++a)
        for (int64_t b = 1; b < n; ++b) {
            const float d1 = tf_get(t, DB + b).hi;
            if (tf_get(t, DB + b + 1).hi < d1) {
                const TwoFloat da = tf_get(t, DB + b);
                tf_set(t, DB + b, tf_get(t, DB + b + 1));
                tf_set(t, DB + b + 1, da);
                const int32_t oa = ord[b]; ord[b] = ord[b + 1]; ord[b + 1] = oa;
            }
        }
    {
        TwoFloat colbuf[67];
        for (int64_t kk = 1; kk <= n; ++kk) {
            const int32_t src = ord[kk];
            for (int64_t r = 1; r <= n; ++r) colbuf[r - 1] = tf_get(t, ZB + (r - 1) * n + src);
            for (int64_t r = 1; r <= n; ++r) tf_set(t, ZB + (r - 1) * n + kk, colbuf[r - 1]);
        }
    }
    std::printf("%lld\n", (long long)n);
    for (int64_t j = 1; j <= n; ++j) std::printf("%.17g ", d[j]);
    std::printf("\n");
    for (int64_t j = 1; j <= n - 1; ++j) std::printf("%.17g ", e[j]);
    std::printf("\n");
    for (int64_t j = 1; j <= n; ++j) {
        const TwoFloat v = tf_get(t, DB + j);
        std::printf("%.17g ", (double)v.hi + (double)v.lo);
    }
    std::printf("\n");
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j) {
            const TwoFloat v = tf_get(t, ZB + (i - 1) * n + j);
            std::printf("%.17g ", (double)v.hi + (double)v.lo);
        }
    std::printf("\n");
    return 0;
}
