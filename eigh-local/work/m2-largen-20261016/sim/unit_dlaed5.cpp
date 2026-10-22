// unit_dlaed5.cpp —— M1DDlaed5 单函数对拍 harness（非提交件）
//
// 生成随机 2×2 secular 输入（I, D1<D2, Z1,Z2, RHO>0），调用 kernel 内的 M1DDlaed5，
// 输出输入与结果供 Python 蓝本对拍。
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
};

}  // namespace

int main(int argc, char **argv) {
    const int64_t nCases = (argc > 1) ? std::atoll(argv[1]) : 500;
    const uint64_t seed  = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1ull;
    const char *outPath  = (argc > 3) ? argv[3] : "/tmp/unit_dlaed5.txt";

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 256 * sizeof(float));
    LocalTensor<float> t = tb.Get<float>();
    const int64_t DB = 0, ZB = 16;

    Lcg rng(seed);
    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[unit] cannot open %s\n", outPath); return 1; }
    for (int64_t c = 0; c < nCases; ++c) {
        const double d1  = rng.next() * 4.0;
        const double d2  = d1 + 0.5 + std::fabs(rng.next()) * 4.0;
        const double z1  = rng.next();
        const double z2  = rng.next();
        const double rho = 0.1 + std::fabs(rng.next()) * 3.0;
        const int64_t I  = (rng.next() > 0.0) ? 2 : 1;

        tf_set(t, DB + 1, tf_mk((float)d1));
        tf_set(t, DB + 2, tf_mk((float)d2));
        tf_set(t, ZB + 1, tf_mk((float)z1));
        tf_set(t, ZB + 2, tf_mk((float)z2));

        TwoFloat dlam, o1, o2;
        M1DDlaed5(I, t, DB, ZB, tf_mk((float)rho), dlam, o1, o2);

        std::fprintf(f, "%lld %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                     (long long)I, d1, d2, z1, z2, rho,
                     (double)dlam.hi + (double)dlam.lo,
                     (double)o1.hi + (double)o1.lo,
                     (double)o2.hi + (double)o2.lo);
    }
    std::fclose(f);
    std::printf("[unit] %lld cases -> %s\n", (long long)nCases, outPath);
    return 0;
}
