// unit_dlaed6.cpp —— M1DDlaed6 单函数对拍 harness（非提交件）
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
    double uni() { return (next() + 0.5); }   // [0,1)
};

}  // namespace

int main(int argc, char **argv) {
    const int64_t nCases = (argc > 1) ? std::atoll(argv[1]) : 500;
    const uint64_t seed  = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;
    const char *outPath  = (argc > 3) ? argv[3] : "/tmp/unit_dlaed6.txt";

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 512 * sizeof(float));
    LocalTensor<float> t = tb.Get<float>();
    const int64_t DB = 0, ZB = 16;

    Lcg rng(seed);
    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[unit] cannot open %s\n", outPath); return 1; }
    for (int64_t c = 0; c < nCases; ++c) {
        // D(1..3) 严格升序；Z 同号（LAPACK 中 Z 为 z² 比值，非负）
        const double d1 = rng.next() * 4.0;
        const double d2 = d1 + 0.3 + rng.uni() * 3.0;
        const double d3 = d2 + 0.3 + rng.uni() * 3.0;
        const double z1 = rng.uni() * 2.0;
        const double z2 = rng.uni() * 2.0;
        const double z3 = rng.uni() * 2.0;
        const double rho = 0.05 + rng.uni() * 2.0;
        double finit = (rng.next() > 0.0 ? 1.0 : -1.0) * (0.1 + rng.uni() * 2.0);
        const int orgati = (rng.next() > 0.0) ? 1 : 0;
        const int kniter = (rng.next() > 0.0) ? 2 : 4;

        tf_set(t, DB + 1, tf_mk((float)d1));
        tf_set(t, DB + 2, tf_mk((float)d2));
        tf_set(t, DB + 3, tf_mk((float)d3));
        tf_set(t, ZB + 1, tf_mk((float)z1));
        tf_set(t, ZB + 2, tf_mk((float)z2));
        tf_set(t, ZB + 3, tf_mk((float)z3));

        TwoFloat tau;
        int64_t info = 0;
        M1DDlaed6(kniter, orgati != 0, tf_mk((float)rho), t, DB, ZB, tf_mk((float)finit), tau, info);

        std::fprintf(f, "%d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %lld\n",
                     kniter, orgati, d1, d2, d3, z1, z2, z3, rho, finit,
                     (double)tau.hi + (double)tau.lo, (long long)info);
    }
    std::fclose(f);
    std::printf("[unit] %lld cases -> %s\n", (long long)nCases, outPath);
    return 0;
}
