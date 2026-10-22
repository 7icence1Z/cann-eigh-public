// VP-203 κ(R) 离线对比：复刻 cpu_sim_main.cpp 的 Lcg/MakeMatrix，
// 对同一 (m,n,cond,seed) 比较
//   before      : QR(A)                 的 R 对角与 κ1(R)
//   after        : QR(A*D^-1)           的 R 对角与 κ1(R)（缩放坐标，kernel 实际求解的系统）
//   after_unscaled: R_a * D             的 R 对角（换回原坐标，等价 x 的尺度）
// 只用 fp64 QR + f32 量化/缩放，避免依赖 numpy。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
    double sym() { return 2.0 * unit() - 1.0; }
};

static void MakeMatrix(Lcg& rng, uint32_t m, uint32_t n, double cond, std::vector<double>& A) {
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

// Householder QR（列主序 m*n，行主序存储），返回 R 的 n*n 上三角（行主序 [i*n+j]）
static void QR64(std::vector<double> A, uint32_t m, uint32_t n, std::vector<double>& R) {
    R.assign((size_t)n * n, 0.0);
    for (uint32_t j = 0; j < n; ++j) {
        double ss = 0.0;
        for (uint32_t i = j; i < m; ++i) ss += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        const double nrm = std::sqrt(ss);
        if (nrm == 0.0) continue;
        const double a0 = A[(size_t)j * n + j];
        const double alpha = (a0 >= 0.0) ? -nrm : nrm;
        const double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (uint32_t i = j + 1; i < m; ++i) vtv += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        if (vtv <= 0.0) { R[(size_t)j * n + j] = alpha; continue; }
        const double beta = 2.0 / vtv;
        for (uint32_t c = j + 1; c < n; ++c) {
            double w = v0 * A[(size_t)j * n + c];
            for (uint32_t i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * A[(size_t)i * n + c];
            w *= beta;
            A[(size_t)j * n + c] -= v0 * w;
            for (uint32_t i = j + 1; i < m; ++i) A[(size_t)i * n + c] -= A[(size_t)i * n + j] * w;
        }
        A[(size_t)j * n + j] = alpha;
    }
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i; j < n; ++j) R[(size_t)i * n + j] = A[(size_t)i * n + j];
}

// ||R||_1 * ||R^{-1}||_1（列和范数；R 上三角，精确前代求逆）
static double cond1(const std::vector<double>& R, uint32_t n) {
    double nrm = 0.0;
    for (uint32_t j = 0; j < n; ++j) {
        double cs = 0.0;
        for (uint32_t i = 0; i <= j; ++i) cs += std::fabs(R[(size_t)i * n + j]);
        nrm = std::max(nrm, cs);
    }
    // 逆的列和：求解 R X = e_j
    std::vector<double> X((size_t)n * n, 0.0);
    for (uint32_t j = 0; j < n; ++j) {
        std::vector<double> x(n, 0.0);
        x[j] = 1.0;
        for (int i = (int)n - 1; i >= 0; --i) {
            double s = x[(uint32_t)i];
            for (uint32_t p = (uint32_t)i + 1; p < n; ++p) s -= R[(size_t)i * n + p] * x[p];
            const double d = R[(size_t)i * n + (uint32_t)i];
            x[(uint32_t)i] = (d != 0.0) ? s / d : 0.0;
        }
        for (uint32_t i = 0; i < n; ++i) X[(size_t)i * n + j] = x[i];
    }
    double inrm = 0.0;
    for (uint32_t j = 0; j < n; ++j) {
        double cs = 0.0;
        for (uint32_t i = 0; i < n; ++i) cs += std::fabs(X[(size_t)i * n + j]);
        inrm = std::max(inrm, cs);
    }
    return nrm * inrm;
}

static void diagStats(const std::vector<double>& R, uint32_t n, double& mn, double& mx, double& ratio) {
    mn = 1e300; mx = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double d = std::fabs(R[(size_t)i * n + i]);
        if (d < mn) mn = d;
        if (d > mx) mx = d;
    }
    ratio = (mn > 0.0) ? mx / mn : INFINITY;
}

int main(int argc, char** argv) {
    uint32_t m = 128, n = 64;
    double cond = 1e2;
    uint64_t seed = 20261017ull;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--m=", 0) == 0) m = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--n=", 0) == 0) n = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--cond=", 0) == 0) cond = std::atof(s.c_str() + 7);
        else if (s.rfind("--seed=", 0) == 0) seed = std::strtoull(s.c_str() + 7, nullptr, 10);
    }
    Lcg rng(seed);
    std::vector<double> A64;
    MakeMatrix(rng, m, n, cond, A64);

    // 与 kernel 输入一致：先量化到 f32
    std::vector<double> Aq((size_t)m * n);
    for (size_t i = 0; i < Aq.size(); ++i) Aq[i] = (double)(float)A64[i];

    // kernel 的缩放：sjf = max_i |(float)A_ij|; invf = 1.0f/sjf (sj<=1e-30 -> 1e30f)
    std::vector<float> sjf(n, 0.0f), invf(n, 1e30f);
    for (uint32_t j = 0; j < n; ++j) {
        float mx = 0.0f;
        for (uint32_t i = 0; i < m; ++i) {
            float v = (float)Aq[(size_t)i * n + j];
            if (v < 0.0f) v = -v;
            if (v > mx) mx = v;
        }
        sjf[j] = mx;
        invf[j] = (mx > 1e-30f) ? (1.0f / mx) : 1e30f;
    }
    std::vector<double> As((size_t)m * n);
    for (uint32_t i = 0; i < m; ++i)
        for (uint32_t j = 0; j < n; ++j)
            As[(size_t)i * n + j] = (double)((float)Aq[(size_t)i * n + j] * invf[j]);

    std::vector<double> Rb, Ra;
    QR64(Aq, m, n, Rb);
    QR64(As, m, n, Ra);

    double mnb, mxb, rb;
    diagStats(Rb, n, mnb, mxb, rb);
    double mna, mxa, ra;
    diagStats(Ra, n, mna, mxa, ra);
    // 换回原坐标：R_unscaled = R_a * D ⇒ 对角 |R_a,jj| * s_j
    double mnu = 1e300, mxu = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double d = std::fabs(Ra[(size_t)i * n + i]) * (double)sjf[i];
        if (d < mnu) mnu = d;
        if (d > mxu) mxu = d;
    }
    const double ru = (mnu > 0.0) ? mxu / mnu : INFINITY;
    const double k1b = cond1(Rb, n), k1a = cond1(Ra, n);

    std::printf("[kappa] m=%u n=%u cond=%.0f seed=%llu\n", m, n, cond, (unsigned long long)seed);
    std::printf("  before       : |R_ii| min=%.6e max=%.6e diag_ratio=%.6e  cond1(R)=%.6e\n", mnb, mxb, rb, k1b);
    std::printf("  after(scaled): |R_ii| min=%.6e max=%.6e diag_ratio=%.6e  cond1(R)=%.6e\n", mna, mxa, ra, k1a);
    std::printf("  after(unscal): |R_ii| min=%.6e max=%.6e diag_ratio=%.6e\n", mnu, mxu, ru);
    std::printf("  diag_ratio improvement (before/after_scaled) = %.6e\n", ra > 0.0 ? rb / ra : 0.0);
    return 0;
}
