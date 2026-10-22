// sim_qr.cpp — VP-502 / g02-lastslot-decomp
// Bit-faithful float32 replica of the lstsq kernel's Householder QR (incl. tsum_add TwoSum
// compensation) + column back substitution, with per-component precision switches, plus an
// f64 reference of the *same* algorithm.
//
// Kernel reference (read-only): /home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp
//   L175-255 : Householder QR over the column-major AT workspace (+ BT for C = Q^T B)
//   L259-279 : back substitution  R X = C
//   L18-23   : tsum_add (TwoSum / Knuth) compensated accumulation
//   L183-189 : R[j][j] = alpha = +-sqrt(ss+ssC)   <-- the diagonal under test
//
// Build: g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math sim_qr.cpp -o sim_qr
// (SSE2 binary32 ops; -ffp-contract=off prevents FMA contraction so every op rounds to f32.)
//
// Variants (J2): a_base / b_diag64 / c_c64 / d_div64  (+ extras e/f/g for attribution)
//   a_base  : kernel as-is, everything f32
//   b_diag64: only the R diagonal is accumulated + sqrt'ed in f64, then stored back as f32
//   c_c64   : only C = Q^T B (B-column projections + back-sub numerator) in f64
//   d_div64 : only the back-substitution division computed in f64 (then rounded to f32)
//   e_diag64_last : b) restricted to j == n-1 (the last pivot only)
//   f_Rf64  : R side (A columns + diagonal + back-sub arithmetic) in f64, C storage kept f32
//   g_all64 : all arithmetic f64 (floor: only input/output quantization left)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <string>
#include <string>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------- RNG (xorshift64*)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; }
    double u() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        double u1 = u(); if (u1 < 1e-300) u1 = 1e-300;
        double u2 = u();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

// ---------------------------------------------------------------- helpers
static inline void tsum_add(float &sum, float &comp, float x) {   // kernel L18-23
    const float t  = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

// Householder QR of a random matrix -> Q (m x n, orthonormal columns), double precision
static std::vector<double> householder_q(int m, int n, Rng &rng) {
    std::vector<double> a((size_t)m * n);
    for (size_t i = 0; i < a.size(); ++i) a[i] = rng.gauss();
    std::vector<double> q((size_t)m * m, 0.0);
    for (int i = 0; i < m; ++i) q[(size_t)i * m + i] = 1.0;
    std::vector<double> v((size_t)m);
    for (int j = 0; j < n && j < m; ++j) {
        double nrm = 0.0;
        for (int i = j; i < m; ++i) nrm += a[(size_t)i * n + j] * a[(size_t)i * n + j];
        nrm = std::sqrt(nrm);
        if (nrm == 0.0) continue;
        double a0 = a[(size_t)j * n + j];
        double alpha = (a0 >= 0.0) ? -nrm : nrm;
        double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (int i = j + 1; i < m; ++i) { double x = a[(size_t)i * n + j]; vtv += x * x; }
        if (vtv <= 0.0) continue;
        double beta = 2.0 / vtv;
        v[j] = v0;
        for (int i = j + 1; i < m; ++i) v[i] = a[(size_t)i * n + j];
        for (int c = j; c < n; ++c) {
            double w = 0.0;
            for (int i = j; i < m; ++i) w += v[i] * a[(size_t)i * n + c];
            w *= beta;
            for (int i = j; i < m; ++i) a[(size_t)i * n + c] -= v[i] * w;
        }
        for (int c = 0; c < m; ++c) {
            double w = 0.0;
            for (int i = j; i < m; ++i) w += v[i] * q[(size_t)i * m + c];
            w *= beta;
            for (int i = j; i < m; ++i) q[(size_t)i * m + c] -= v[i] * w;
        }
    }
    std::vector<double> out((size_t)m * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) out[(size_t)i * n + j] = q[(size_t)i * m + j];
    return out;
}

// Harness-like input: cond2(A) == cond, same construction as lstsq/local/numpy_ref.py make_matrix()
//   q1 (m x n) orthonormal, q2 (n x n) orthonormal, s = logspace(0, -log10(cond), n)
//   A = (q1 * s) @ q2^T , then quantized to float32 (operator input dtype)
static void make_inputs(int m, int n, int k, double cond, uint64_t seed,
                        std::vector<float> &Af, std::vector<float> &Bf) {
    Rng rng(seed);
    std::vector<double> q1 = householder_q(m, n, rng);
    std::vector<double> q2 = householder_q(n, n, rng);
    std::vector<double> s((size_t)n);
    for (int j = 0; j < n; ++j)
        s[j] = (n == 1) ? 1.0 : std::pow(10.0, -std::log10(cond) * (double)j / (double)(n - 1));
    Af.assign((size_t)m * n, 0.0f);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int t = 0; t < n; ++t) acc += q1[(size_t)i * n + t] * s[t] * q2[(size_t)j * n + t];
            Af[(size_t)i * n + j] = (float)acc;
        }
    Bf.assign((size_t)m * k, 0.0f);
    for (int i = 0; i < m; ++i)
        for (int c = 0; c < k; ++c) Bf[(size_t)i * k + c] = (float)rng.gauss();
}

// ---------------------------------------------------------------- f32 kernel replica
struct Opt32 {
    bool diag64all  = false;   // b) R diagonal computed in f64, stored f32
    bool diag64last = false;   // e) same, only j == n-1
    bool c64        = false;   // c) C = Q^T B path in f64
    bool div64      = false;   // d) back-substitution division in f64
};

struct Diag {
    std::vector<double> Rdiag;    // stored diagonal (R[j][j]) as computed
    std::vector<double> Clast;    // C[n-1][c] after QR (back-sub numerator)
};

static void qr_f32(const std::vector<float> &A, const std::vector<float> &B,
                   int m, int n, int k, const Opt32 &o,
                   std::vector<float> &sol, Diag &dg) {
    std::vector<float> AT((size_t)n * m);            // column-major [n][m], like the kernel workspace
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) AT[(size_t)j * m + i] = A[(size_t)i * n + j];
    std::vector<double> BT((size_t)k * m);           // column-major [k][m]; f32-quantized on write
    for (int c = 0; c < k; ++c)
        for (int i = 0; i < m; ++i) BT[(size_t)c * m + i] = (double)B[(size_t)i * k + c];

    std::vector<float> v((size_t)m);
    dg.Rdiag.assign((size_t)n, 0.0);

    for (int j = 0; j < n; ++j) {                    // kernel L175
        float *col = &AT[(size_t)j * m];
        const float a0 = col[j];
        const bool d64 = o.diag64all || (o.diag64last && j == n - 1);
        float alpha;
        if (d64) {                                   // variant b/e: f64 accumulation + sqrt, stored f32
            double ss = 0.0;
            for (int i = j; i < m; ++i) { double x = (double)col[i]; ss += x * x; }
            double nrm = std::sqrt(ss);
            alpha = (float)((a0 >= 0.0f) ? -nrm : nrm);
        } else {                                     // kernel L183-189 (f32 + TwoSum)
            float ss = 0.0f, ssC = 0.0f;
            for (int i = j; i < m; ++i) { const float x = col[i]; tsum_add(ss, ssC, x * x); }
            const float s = ss + ssC;
            const float nrm = std::sqrt(s);
            alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
        }
        dg.Rdiag[(size_t)j] = (double)alpha;
        const float v0 = a0 - alpha;                 // kernel L190 (f32 in all variants)
        float vtv = 0.0f, vtvC = 0.0f;               // kernel L191-197
        tsum_add(vtv, vtvC, v0 * v0);
        for (int i = j + 1; i < m; ++i) { const float x = col[i]; tsum_add(vtv, vtvC, x * x); }
        vtv += vtvC;

        if (vtv > 0.0f) {                            // kernel L199
            const float beta = 2.0f / vtv;
            v[j] = v0;
            for (int i = j + 1; i < m; ++i) v[i] = col[i];
            for (int c = j + 1; c < n; ++c) {        // 3a) A right-hand columns (always f32)
                float *cc = &AT[(size_t)c * m];
                float w = 0.0f, wC = 0.0f;
                for (int i = j; i < m; ++i) tsum_add(w, wC, v[i] * cc[i]);
                w = (w + wC) * beta;
                for (int i = j; i < m; ++i) cc[i] = cc[i] - v[i] * w;
            }
            for (int c = 0; c < k; ++c) {            // 3b) B all columns
                double *cc = &BT[(size_t)c * m];
                if (o.c64) {
                    double w = 0.0;
                    for (int i = j; i < m; ++i) w += (double)v[i] * cc[i];
                    w *= (double)beta;
                    for (int i = j; i < m; ++i) cc[i] -= (double)v[i] * w;
                } else {
                    float w = 0.0f, wC = 0.0f;
                    for (int i = j; i < m; ++i) { float x = (float)cc[i]; tsum_add(w, wC, v[i] * x); }
                    w = (w + wC) * beta;
                    for (int i = j; i < m; ++i) { float x = (float)cc[i]; cc[i] = (double)(x - v[i] * w); }
                }
            }
        }
        col[j] = alpha;                              // 3c) diagonal write, kernel L249
    }

    dg.Clast.assign((size_t)k, 0.0);
    for (int c = 0; c < k; ++c) dg.Clast[(size_t)c] = BT[(size_t)c * m + (n - 1)];

    // back substitution (kernel L259-283)
    sol.assign((size_t)n * k, 0.0f);
    for (int c = 0; c < k; ++c) {
        std::vector<double> X((size_t)m);
        for (int i = 0; i < m; ++i) X[i] = BT[(size_t)c * m + i];
        for (int jj = n - 1; jj >= 0; --jj) {
            const float *col = &AT[(size_t)jj * m];
            float xj;
            if (o.div64) xj = (float)(X[(size_t)jj] / (double)col[jj]);   // variant d
            else         xj = (float)X[(size_t)jj] / col[jj];             // kernel L270 (f32 div)
            X[(size_t)jj] = (double)xj;
            if (o.c64) {
                for (int i = 0; i < jj; ++i) X[(size_t)i] -= (double)col[i] * (double)xj;
            } else {
                for (int i = 0; i < jj; ++i) {
                    float x = (float)X[(size_t)i];
                    X[(size_t)i] = (double)(x - col[i] * xj);
                }
            }
        }
        for (int i = 0; i < n; ++i) sol[(size_t)i * k + c] = (float)X[(size_t)i];
    }
}

// ---------------------------------------------------------------- f64 reference / R-side f64
// b_f32 == true : f64 arithmetic everywhere, but C storage and the back-sub accumulator are
//                 quantized to f32 after every write (the "only the R side in f64" variant f)
// b_f32 == false: pure f64 reference (variant g)
// template so the same code can be run on f64 inputs (--validate against numpy gels golden)
template <class Tin>
static void qr_f64(const std::vector<Tin> &A, const std::vector<Tin> &B,
                   int m, int n, int k, bool b_f32,
                   std::vector<double> &sold, std::vector<double> &Rdiag,
                   std::vector<double> &Clast) {
    std::vector<double> AT((size_t)n * m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) AT[(size_t)j * m + i] = (double)A[(size_t)i * n + j];
    std::vector<double> BT((size_t)k * m);
    for (int c = 0; c < k; ++c)
        for (int i = 0; i < m; ++i) BT[(size_t)c * m + i] = (double)B[(size_t)i * k + c];

    std::vector<double> v((size_t)m);
    Rdiag.assign((size_t)n, 0.0);
    for (int j = 0; j < n; ++j) {
        double *col = &AT[(size_t)j * m];
        const double a0 = col[j];
        double ss = 0.0;
        for (int i = j; i < m; ++i) ss += col[i] * col[i];
        const double alpha = (a0 >= 0.0) ? -std::sqrt(ss) : std::sqrt(ss);
        Rdiag[(size_t)j] = alpha;
        const double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (int i = j + 1; i < m; ++i) vtv += col[i] * col[i];
        if (vtv > 0.0) {
            const double beta = 2.0 / vtv;
            v[j] = v0;
            for (int i = j + 1; i < m; ++i) v[i] = col[i];
            for (int c = j + 1; c < n; ++c) {
                double *cc = &AT[(size_t)c * m];
                double w = 0.0;
                for (int i = j; i < m; ++i) w += v[i] * cc[i];
                w *= beta;
                for (int i = j; i < m; ++i) cc[i] -= v[i] * w;
            }
            for (int c = 0; c < k; ++c) {
                double *cc = &BT[(size_t)c * m];
                double w = 0.0;
                for (int i = j; i < m; ++i) w += v[i] * cc[i];
                w *= beta;
                for (int i = j; i < m; ++i) {
                    cc[i] -= v[i] * w;
                    if (b_f32) cc[i] = (double)(float)cc[i];
                }
            }
        }
        col[j] = alpha;
    }
    Clast.assign((size_t)k, 0.0);
    for (int c = 0; c < k; ++c) Clast[(size_t)c] = BT[(size_t)c * m + (n - 1)];

    sold.assign((size_t)n * k, 0.0);
    for (int c = 0; c < k; ++c) {
        std::vector<double> X((size_t)m);
        for (int i = 0; i < m; ++i) X[i] = BT[(size_t)c * m + i];
        for (int jj = n - 1; jj >= 0; --jj) {
            const double *col = &AT[(size_t)jj * m];
            double xj = X[(size_t)jj] / col[jj];
            if (b_f32) xj = (double)(float)xj;
            X[(size_t)jj] = xj;
            for (int i = 0; i < jj; ++i) {
                X[(size_t)i] -= col[i] * xj;
                if (b_f32) X[(size_t)i] = (double)(float)X[(size_t)i];
            }
        }
        for (int i = 0; i < n; ++i) sold[(size_t)i * k + c] = X[(size_t)i];
    }
}

// ---------------------------------------------------------------- metrics
struct Met {
    double rel_nk1 = 0.0;     // max_c |dx[n-1][c]| / |x64[n-1][c]|
    double abs_nk1 = 0.0;     // max_c |dx[n-1][c]|
    double rel_all = 0.0;     // max over the whole n*k solution
    int match = 0;            // # entries bit-identical to float32(f64 reference)
    int hard  = 0;            // # entries with |dx| > 1e-4 + 1e-4*|x64|
    int total = 0;
};

static Met metrics(const std::vector<float> &sol, const std::vector<double> &ref, int n, int k) {
    Met mt;
    mt.total = n * k;
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < k; ++c) {
            const size_t idx = (size_t)i * k + c;
            const double d = (double)sol[idx] - ref[idx];
            const double a = std::fabs(d);
            const double den = std::fabs(ref[idx]) > 1e-300 ? std::fabs(ref[idx]) : 1e-300;
            mt.rel_all = std::max(mt.rel_all, a / den);
            if (i == n - 1) {
                mt.rel_nk1 = std::max(mt.rel_nk1, a / den);
                mt.abs_nk1 = std::max(mt.abs_nk1, a);
            }
            if ((float)ref[idx] == sol[idx]) ++mt.match;
            if (a > 1e-4 + 1e-4 * std::fabs(ref[idx])) ++mt.hard;
        }
    return mt;
}

static double relerr(double a, double b) {
    const double den = std::fabs(b) > 1e-300 ? std::fabs(b) : 1e-300;
    return std::fabs(a - b) / den;
}

// ---------------------------------------------------------------- driver
struct Shape { const char *name; int m, n, k; double cond; };

int main(int argc, char **argv) {
    // -------- validate mode: compare the f64 path + f32 replica against a numpy lstsq (gels) golden
    if (argc > 2 && std::strcmp(argv[1], "--validate") == 0) {
        FILE *g = fopen(argv[2], "rb");
        if (!g) { std::perror(argv[2]); return 1; }
        int m = 0, n = 0, k = 0;
        if (fread(&m, 4, 1, g) != 1 || fread(&n, 4, 1, g) != 1 || fread(&k, 4, 1, g) != 1) {
            std::fprintf(stderr, "bad header\n"); return 1;
        }
        std::vector<double> Ad((size_t)m * n), Bd((size_t)m * k), Sd((size_t)n * k);
        if (fread(Ad.data(), 8, Ad.size(), g) != Ad.size() ||
            fread(Bd.data(), 8, Bd.size(), g) != Bd.size() ||
            fread(Sd.data(), 8, Sd.size(), g) != Sd.size()) {
            std::fprintf(stderr, "short read\n"); return 1;
        }
        fclose(g);
        std::vector<float> Af(Ad.begin(), Ad.end()), Bf(Bd.begin(), Bd.end());

        auto report = [&](const char *tag, const std::vector<double> &s) {
            double rel_all = 0.0, rel_nk1 = 0.0;
            int hard = 0;
            std::string where;
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < k; ++c) {
                    const size_t idx = (size_t)i * k + c;
                    const double den = std::fabs(Sd[idx]) > 1e-300 ? std::fabs(Sd[idx]) : 1e-300;
                    const double r = std::fabs(s[idx] - Sd[idx]) / den;
                    rel_all = std::max(rel_all, r);
                    if (i == n - 1) rel_nk1 = std::max(rel_nk1, r);
                    if (std::fabs(s[idx] - Sd[idx]) > 1e-4 + 1e-4 * std::fabs(Sd[idx])) {
                        ++hard;
                        if (hard <= 8) {
                            char buf[128];
                            std::snprintf(buf, sizeof buf, " (i=%d,c=%d,rel=%.2e,|x|=%.3g,lin=%zu)", i, c, r,
                                          std::fabs(Sd[idx]), idx);
                            where += buf;
                        }
                    }
                }
            std::printf("%s m=%d n=%d k=%d  rel_all=%.3e rel_nk1=%.3e hard=%d/%d%s\n", tag, m, n, k,
                        rel_all, rel_nk1, hard, n * k, where.c_str());
        };
        std::vector<double> s64, Rd, Cl;
        qr_f64(Ad, Bd, m, n, k, false, s64, Rd, Cl);   // exact f64 on the numpy input
        report("f64_on_f64input", s64);
        qr_f64(Af, Bf, m, n, k, false, s64, Rd, Cl);   // f64 on the f32-quantized operator input
        report("f64_on_f32input", s64);
        std::vector<float> sol32; Diag dg;
        { Opt32 o; qr_f32(Af, Bf, m, n, k, o, sol32, dg); }
        std::vector<double> s32(sol32.begin(), sol32.end());
        report("f32_kernel_replica", s32);
        return 0;
    }
    const char *outpath = (argc > 1) ? argv[1] : "sim_result.json";
    const Shape shapes[] = {
        {"S1_32x16x4_c1e2",    32,  16,  4, 1e2},
        {"S2_128x64x4_c1e2",  128,  64,  4, 1e2},
        {"S3_192x96x4_c1e2",  192,  96,  4, 1e2},
        {"S4_192x96x4_c1e4",  192,  96,  4, 1e4},   // real c1 regime: |R_nn| ~ 1e-2, x[n-1] ~ 50
        {"S5_512x256x4_c1e3", 512, 256,  4, 1e3},
        {"S6_128x64x64_c1e2", 128,  64, 64, 1e2},   // k upper bound
    };
    const uint64_t seeds[3] = {20261017ULL, 20261018ULL, 20261019ULL};
    const int NS = (int)(sizeof(shapes) / sizeof(shapes[0]));

    FILE *f = fopen(outpath, "w");
    if (!f) { std::perror(outpath); return 1; }
    fprintf(f, "{\n\"shapes\": [");
    for (int i = 0; i < NS; ++i)
        fprintf(f, "%s{\"name\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"cond\":%g}",
                i ? "," : "", shapes[i].name, shapes[i].m, shapes[i].n, shapes[i].k, shapes[i].cond);
    fprintf(f, "],\n\"seeds\": [20261017,20261018,20261019],\n\"rows\": [\n");

    bool firstrow = true;
    // aggregate accumulators (per variant)
    const char *vnames[] = {"a_base", "b_diag64", "c_c64", "d_div64", "e_diag64_last", "f_Rf64", "g_all64"};
    const int NV = 7;
    std::vector<double> sum_rel_nk1(NV, 0.0), sum_rel_all(NV, 0.0);
    std::vector<long long> sum_match(NV, 0), sum_hard(NV, 0);
    long long sum_entries = 0;
    int ncase = 0;
    double sum_share_diag = 0.0, sum_share_colR = 0.0, sum_share_C = 0.0, sum_eR = 0.0, sum_eC = 0.0;

    for (int si = 0; si < NS; ++si) {
        const Shape &S = shapes[si];
        for (int sd = 0; sd < 3; ++sd) {
            std::vector<float> A, B;
            make_inputs(S.m, S.n, S.k, S.cond, seeds[sd], A, B);

            // f64 reference (variant g is the algorithmic floor; g itself is measured against pure f64)
            std::vector<double> sold64, Rd64, Cl64;
            qr_f64(A, B, S.m, S.n, S.k, false, sold64, Rd64, Cl64);
            // sanity: residual check of the reference vs input
            std::vector<double> resnorm((size_t)S.k, 0.0);
            for (int c = 0; c < S.k; ++c) {
                double s = 0.0;
                for (int i = 0; i < S.m; ++i) {
                    double ax = 0.0;
                    for (int j = 0; j < S.n; ++j) ax += (double)A[(size_t)i * S.n + j] * sold64[(size_t)j * S.k + c];
                    double r = (double)B[(size_t)i * S.k + c] - ax;
                    s += r * r;
                }
                resnorm[(size_t)c] = s;
            }

            Diag dga, dgb, dge;
            std::vector<float> sola, solb, solc, sold, sole, solf, solg;
            // a) baseline
            { Opt32 o; qr_f32(A, B, S.m, S.n, S.k, o, sola, dga); }
            // b) diag f64
            { Opt32 o; o.diag64all = true; qr_f32(A, B, S.m, S.n, S.k, o, solb, dgb); }
            // c) C f64
            { Opt32 o; o.c64 = true; qr_f32(A, B, S.m, S.n, S.k, o, solc, dga); }
            // d) division f64
            { Opt32 o; o.div64 = true; qr_f32(A, B, S.m, S.n, S.k, o, sold, dga); }
            // e) diag f64 only at the last pivot
            { Opt32 o; o.diag64last = true; qr_f32(A, B, S.m, S.n, S.k, o, sole, dge); }
            // f) R side f64 (A columns + diag + backsub arithmetic in f64, C storage f32)
            { std::vector<double> s64, Rd, Cl; qr_f64(A, B, S.m, S.n, S.k, true, s64, Rd, Cl);
              solf.assign((size_t)S.n * S.k, 0.0f);
              for (size_t i = 0; i < s64.size(); ++i) solf[i] = (float)s64[i]; }
            // g) all f64
            { solg.assign((size_t)S.n * S.k, 0.0f);
              for (size_t i = 0; i < sold64.size(); ++i) solg[i] = (float)sold64[i]; }

            Met ma = metrics(sola, sold64, S.n, S.k);
            Met mb = metrics(solb, sold64, S.n, S.k);
            Met mc = metrics(solc, sold64, S.n, S.k);
            Met md = metrics(sold, sold64, S.n, S.k);
            Met me = metrics(sole, sold64, S.n, S.k);
            Met mf = metrics(solf, sold64, S.n, S.k);
            Met mg = metrics(solg, sold64, S.n, S.k);

            // element-level budget for the nk-1 slot: x[n-1][c] = C[n-1][c] / R[n-1][n-1]
            // first-order split  dx/x = dC/C - dR/R :
            //   d_diag : part of the diagonal error that f64 arithmetic removes (alpha_b vs alpha_base)
            //   d_stor : what is left after f64 arithmetic (f32 storage ulp + upstream column corruption)
            //   eC     : relative error of the numerator C[n-1][c]
            double eR = relerr(dga.Rdiag[S.n - 1], Rd64[S.n - 1]);
            double eR_b = relerr(dgb.Rdiag[S.n - 1], Rd64[S.n - 1]);
            const double d_diag = relerr(dgb.Rdiag[S.n - 1], dga.Rdiag[S.n - 1]);
            const double d_stor = eR_b;
            double eC = 0.0;
            for (int c = 0; c < S.k; ++c) eC = std::max(eC, relerr(dga.Clast[(size_t)c], Cl64[(size_t)c]));
            const double bsum = d_diag + d_stor + eC;
            const double shareR = (eR + eC) > 0 ? eR / (eR + eC) : 0.0;
            const double shareC = (eR + eC) > 0 ? eC / (eR + eC) : 0.0;
            const double diag_machinery = (eR > 0) ? std::fabs(eR - eR_b) / eR : 0.0;  // frac of eR removed by f64 diag
            const double colR = 1.0 - diag_machinery;                                   // rest of the R error

            fprintf(f,
                "%s {\"shape\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"cond\":%g,\"seed\":%llu,"
                "\"variants\":{",
                firstrow ? "" : ",\n", S.name, S.m, S.n, S.k, S.cond, (unsigned long long)seeds[sd]);
            firstrow = false;
            auto emit = [&](const char *nm, const Met &mm, bool last) {
                fprintf(f, "\"%s\":{\"rel_nk1\":%.6e,\"abs_nk1\":%.6e,\"rel_all\":%.6e,\"match\":%d,\"hard\":%d,\"total\":%d}%s",
                        nm, mm.rel_nk1, mm.abs_nk1, mm.rel_all, mm.match, mm.hard, mm.total, last ? "" : ",");
            };
            emit("a_base", ma, false); emit("b_diag64", mb, false); emit("c_c64", mc, false);
            emit("d_div64", md, false); emit("e_diag64_last", me, false);
            emit("f_Rf64", mf, false); emit("g_all64", mg, true);
            fprintf(f,
                "},\"diag\":{\"Rnn_stored_f32\":%.17g,\"Rnn_f64\":%.17g,\"eR_last\":%.6e,\"eR_last_with_f64diag\":%.6e,"
                "\"eC_last\":%.6e,\"share_R\":%.4f,\"share_C\":%.4f,"
                "\"d_diag_arith\":%.6e,\"d_diag_resid\":%.6e,"
                "\"share_diag_arith\":%.4f,\"share_diag_resid\":%.4f,\"share_C_budget\":%.4f,"
                "\"diag_machinery_share_of_eR\":%.4f,\"colR_share_of_eR\":%.4f},"
                "\"res_ref\":[",
                dga.Rdiag[S.n - 1], Rd64[S.n - 1], eR, eR_b, eC, shareR, shareC,
                d_diag, d_stor,
                bsum > 0 ? d_diag / bsum : 0.0, bsum > 0 ? d_stor / bsum : 0.0,
                bsum > 0 ? eC / bsum : 0.0,
                diag_machinery, colR);
            for (int c = 0; c < S.k; ++c) fprintf(f, "%s%.6e", c ? "," : "", resnorm[(size_t)c]);
            fprintf(f, "]}\n");

            const Met *ms[NV] = {&ma, &mb, &mc, &md, &me, &mf, &mg};
            for (int v = 0; v < NV; ++v) {
                sum_rel_nk1[v] += ms[v]->rel_nk1;
                sum_rel_all[v] += ms[v]->rel_all;
                sum_match[v] += ms[v]->match;
                sum_hard[v] += ms[v]->hard;
            }
            sum_share_diag += d_diag / (bsum > 0 ? bsum : 1.0);
            sum_share_colR += d_stor / (bsum > 0 ? bsum : 1.0);
            sum_share_C += eC / (bsum > 0 ? bsum : 1.0);
            sum_eR += eR; sum_eC += eC;
            sum_entries += (long long)S.n * S.k;
            ++ncase;
        }
    }

    // ---------- summary
    fprintf(f, "],\n\"summary\": {\"ncase\": %d,\n", ncase);
    fprintf(f, "  \"mean_rel_nk1\": {");
    for (int v = 0; v < NV; ++v) fprintf(f, "%s\"%s\":%.6e", v ? "," : "", vnames[v], sum_rel_nk1[v] / ncase);
    fprintf(f, "},\n  \"mean_rel_all\": {");
    for (int v = 0; v < NV; ++v) fprintf(f, "%s\"%s\":%.6e", v ? "," : "", vnames[v], sum_rel_all[v] / ncase);
    fprintf(f, "},\n  \"match_frac\": {");
    for (int v = 0; v < NV; ++v)
        fprintf(f, "%s\"%s\":%.6f", v ? "," : "", vnames[v],
                (double)sum_match[v] / (double)std::max(1LL, sum_entries));
    fprintf(f, "},\n  \"hard_total\": {");
    for (int v = 0; v < NV; ++v) fprintf(f, "%s\"%s\":%lld", v ? "," : "", vnames[v], (long long)sum_hard[v]);
    fprintf(f, "},\n");
    fprintf(f, "  \"improvement_vs_base\": {");
    for (int v = 0; v < NV; ++v)
        fprintf(f, "%s\"%s\":%.4f", v ? "," : "", vnames[v],
                sum_rel_nk1[0] > 0 ? (sum_rel_nk1[0] - sum_rel_nk1[v]) / sum_rel_nk1[0] : 0.0);
    fprintf(f, "},\n");
    fprintf(f,
        "  \"element_budget\": {\"share_diag_machinery\": %.4f, \"share_R_column_corruption\": %.4f, "
        "\"share_C_projection\": %.4f, \"mean_eR_last\": %.6e, \"mean_eC_last\": %.6e}\n",
        sum_share_diag / ncase, sum_share_colR / ncase, sum_share_C / ncase, sum_eR / ncase, sum_eC / ncase);
    fprintf(f, "}\n}\n");
    fclose(f);
    std::printf("wrote %s (%d cases x %d variants)\n", outpath, ncase, NV);
    return 0;
}
