// VP-206: standalone regenerator for the CPU-sim inputs.
// Byte-for-byte copy of the harness's Lcg (xorshift64) + MakeMatrix (Gram-Schmidt, fp64)
// + f32 quantization, so evidence/inputs.json can pin a reproducible seed.
//
// Build: g++ -std=c++17 -O2 -o gen_inputs gen_inputs.cpp
// Run:   ./gen_inputs --m=128 --n=64 --k=4 --cond=100 --seed=20261017 --out=DIR

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>

namespace {

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
    double sym() { return 2.0 * unit() - 1.0; }
};

void MakeMatrix(Lcg& rng, uint32_t m, uint32_t n, double cond, std::vector<double>& A) {
    std::vector<double> G((size_t)m * n), H((size_t)n * n);
    for (auto& x : G) x = rng.sym();
    for (auto& x : H) x = rng.sym();

    std::vector<double> Q1((size_t)m * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        std::vector<double> v(m);
        for (uint32_t i = 0; i < m; ++i) v[i] = G[(size_t)i * n + c];
        for (uint32_t p = 0; p < c; ++p) {
            double dot = 0.0;
            for (uint32_t i = 0; i < m; ++i) dot += v[i] * Q1[(size_t)i * n + p];
            for (uint32_t i = 0; i < m; ++i) v[i] -= dot * Q1[(size_t)i * n + p];
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < m; ++i) nrm += v[i] * v[i];
        nrm = std::sqrt(nrm);
        for (uint32_t i = 0; i < m; ++i) Q1[(size_t)i * n + c] = v[i] / nrm;
    }
    std::vector<double> Q2((size_t)n * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        std::vector<double> v(n);
        for (uint32_t i = 0; i < n; ++i) v[i] = H[(size_t)i * n + c];
        for (uint32_t p = 0; p < c; ++p) {
            double dot = 0.0;
            for (uint32_t i = 0; i < n; ++i) dot += v[i] * Q2[(size_t)i * n + p];
            for (uint32_t i = 0; i < n; ++i) v[i] -= dot * Q2[(size_t)i * n + p];
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < n; ++i) nrm += v[i] * v[i];
        nrm = std::sqrt(nrm);
        for (uint32_t i = 0; i < n; ++i) Q2[(size_t)i * n + c] = v[i] / nrm;
    }
    A.assign((size_t)m * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        const double s = (n == 1) ? 1.0 : std::pow(10.0, -std::log10(cond) * (double)c / (double)(n - 1));
        for (uint32_t i = 0; i < m; ++i) {
            double acc = 0.0;
            for (uint32_t p = 0; p < n; ++p) acc += Q1[(size_t)i * n + p] * s * Q2[(size_t)c * n + p];
            A[(size_t)i * n + c] = acc;
        }
    }
}

void Write(const std::string& p, const void* d, size_t n) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "open fail %s\n", p.c_str()); std::exit(2); }
    std::fwrite(d, 1, n, f);
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t m = 0, n = 0, k = 0;
    double cond = 100.0;
    uint64_t seed = 20261017ull;
    std::string out;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--m=", 0) == 0) m = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--n=", 0) == 0) n = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--k=", 0) == 0) k = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--cond=", 0) == 0) cond = std::atof(s.c_str() + 7);
        else if (s.rfind("--seed=", 0) == 0) seed = std::strtoull(s.c_str() + 7, nullptr, 10);
        else if (s.rfind("--out=", 0) == 0) out = s.c_str() + 6;
    }
    if (!m || !n || !k || out.empty()) {
        std::fprintf(stderr, "usage: gen_inputs --m= --n= --k= --cond= --seed= --out=DIR\n");
        return 2;
    }
    std::vector<double> A64, B64;
    Lcg rng(seed);
    MakeMatrix(rng, m, n, cond, A64);
    B64.resize((size_t)m * k);
    for (auto& x : B64) x = rng.sym();

    std::vector<float> A((size_t)m * n), B((size_t)m * k);
    for (size_t i = 0; i < A.size(); ++i) A[i] = (float)A64[i];
    for (size_t i = 0; i < B.size(); ++i) B[i] = (float)B64[i];
    Write(out + "/A_regen.f32", A.data(), A.size() * sizeof(float));
    Write(out + "/B_regen.f32", B.data(), B.size() * sizeof(float));
    std::printf("gen_inputs m=%u n=%u k=%u cond=%.17g seed=%llu -> %s\n",
                m, n, k, cond, (unsigned long long)seed, out.c_str());
    return 0;
}
