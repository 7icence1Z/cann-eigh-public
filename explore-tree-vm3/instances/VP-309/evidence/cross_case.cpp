// VP-309: cross-case C-vs-pr check on top of the VP-206/209 bit-exact f32 replica.
// Reads a CPU-sim dump dir (A.f32, B.f32, Xgold.f64 [, sol.f32]) and for every batch computes:
//   x_base   : the V70 (correct) algorithm as written in work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp
//   x_czero  : same, but C[n-1][k-1] forced to 0.0f immediately before back substitution
//   x_cpois  : same, but the solution slot (n-1,k-1) overwritten with C[n-1][k-1] ("poison = C" literal model)
// and counts matches against the golden solution under the platform tolerance 1e-4 + 1e-4*|gold|.
// Output: one JSON object per case on stdout.
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -o cross_case cross_case.cpp
// Run:   ./cross_case --dir=/tmp/vm3-VP-209-cand/d_c0 --m=32 --n=16 --k=4 --batch=4 --tag=c0

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>

namespace {

inline void TsumAdd(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}
inline uint32_t AlignUp8(uint32_t x) { return (x + 7u) & ~7u; }
inline uint32_t Bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

std::vector<unsigned char> ReadFile(const std::string& p, bool& ok) {
    ok = false;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "[read] cannot open %s\n", p.c_str()); return {}; }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> buf((size_t)(sz > 0 ? sz : 0));
    if (sz > 0 && std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) { std::fclose(f); return {}; }
    std::fclose(f); ok = true; return buf;
}
template <typename T>
std::vector<T> ReadVec(const std::string& p, bool& ok) {
    std::vector<unsigned char> raw = ReadFile(p, ok);
    if (!ok) return {};
    std::vector<T> v(raw.size() / sizeof(T));
    std::memcpy(v.data(), raw.data(), v.size() * sizeof(T));
    return v;
}

struct Result {
    std::vector<float> x_base, x_czero, x_cpois;
    float C_lastlast = 0.0f, R_nn = 0.0f, x_base_lastlast = 0.0f;
    float x_czero_lastlast = 0.0f, x_cpois_lastlast = 0.0f;
};

// mode: 0 = baseline, 1 = C[n-1][k-1] zeroed before backsub, 2 = solution slot poisoned with C[n-1][k-1]
Result SolveOne(const std::vector<float>& A, const std::vector<float>& B,
                uint32_t m, uint32_t n, uint32_t k, int mode) {
    const uint32_t mp = AlignUp8(m);
    std::vector<float> AT((size_t)n * mp, 0.0f), BT((size_t)k * mp, 0.0f);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) AT[(size_t)j * mp + i] = A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) BT[(size_t)c * mp + i] = B[(size_t)i * k + c];
    }

    std::vector<float> V(mp, 0.0f);
    for (uint32_t j = 0; j < n; ++j) {
        const uint64_t colJ = (uint64_t)j * mp;
        const float a0 = AT[colJ + j];
        float ss = 0.0f, ssC = 0.0f;
        for (uint32_t i = j; i < m; ++i) { const float v = AT[colJ + i]; TsumAdd(ss, ssC, v * v); }
        const float nrm = std::sqrt(ss + ssC);
        const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
        const float v0 = a0 - alpha;
        float vtv = 0.0f, vtvC = 0.0f;
        TsumAdd(vtv, vtvC, v0 * v0);
        for (uint32_t i = j + 1; i < m; ++i) { const float v = AT[colJ + i]; TsumAdd(vtv, vtvC, v * v); }
        vtv += vtvC;
        if (vtv > 0.0f) {
            const float nv = std::sqrt(vtv);
            const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
            V[j] = v0 * invv;
            for (uint32_t i = j + 1; i < m; ++i) V[i] = AT[colJ + i] * invv;
            for (uint32_t c = j + 1; c < n; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * AT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i) AT[colC + i] = AT[colC + i] - V[i] * w;
            }
            for (uint32_t c = 0; c < k; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * BT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i) BT[colC + i] = BT[colC + i] - V[i] * w;
            }
        }
        AT[colJ + j] = alpha;
    }

    Result out;
    const uint64_t colR = (uint64_t)(n - 1) * mp;
    out.R_nn = AT[colR + (n - 1)];
    out.C_lastlast = BT[(size_t)(k - 1) * mp + (n - 1)];
    out.x_base.assign((size_t)n * k, 0.0f);
    out.x_czero.assign((size_t)n * k, 0.0f);
    out.x_cpois.assign((size_t)n * k, 0.0f);

    std::vector<float> X(mp, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < mp; ++i) X[i] = BT[(size_t)c * mp + i];
        if (mode == 1 && c == k - 1) X[(uint32_t)(n - 1)] = 0.0f;   // C[n-1][k-1] -> 0 before backsub
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const uint64_t cr = (uint64_t)jj * mp;
            const float xj = X[(uint32_t)jj] / AT[cr + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i) X[i] = X[i] - AT[cr + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) {
            out.x_base[(size_t)i * k + c] = X[i];
            out.x_czero[(size_t)i * k + c] = X[i];
        }
    }
    out.x_cpois = out.x_base;
    if (mode == 0) {
        out.x_base_lastlast = out.x_base[(size_t)(n - 1) * k + (k - 1)];
    }
    // literal "poison = C[n-1][k-1]" model: the written solution slot equals C, not C/R
    out.x_cpois[(size_t)(n - 1) * k + (k - 1)] = out.C_lastlast;
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir, tag = "shape";
    uint32_t m = 0, n = 0, k = 0, batch = 1;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--dir=", 0) == 0) dir = s.c_str() + 6;
        else if (s.rfind("--m=", 0) == 0) m = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--n=", 0) == 0) n = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--k=", 0) == 0) k = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--batch=", 0) == 0) batch = (uint32_t)std::strtoul(s.c_str() + 8, nullptr, 10);
        else if (s.rfind("--tag=", 0) == 0) tag = s.c_str() + 6;
    }
    if (dir.empty() || !m || !n || !k || !batch) {
        std::fprintf(stderr, "usage: cross_case --dir=DIR --m= --n= --k= --batch= [--tag=]\n");
        return 2;
    }
    bool okA = false, okB = false;
    std::vector<float> A = ReadVec<float>(dir + "/A.f32", okA);
    std::vector<float> B = ReadVec<float>(dir + "/B.f32", okB);
    if (!okA || !okB || A.size() < (size_t)batch * m * n || B.size() < (size_t)batch * m * k) {
        std::fprintf(stderr, "[read] bad A/B in %s (A=%zu B=%zu)\n", dir.c_str(), A.size(), B.size());
        return 2;
    }
    bool okG = false;
    std::vector<double> Gold = ReadVec<double>(dir + "/Xgold.f64", okG);
    bool okS = false;
    std::vector<float> Sol = ReadVec<float>(dir + "/sol.f32", okS);
    if (!okG || Gold.size() < (size_t)batch * n * k) {
        std::fprintf(stderr, "[read] bad Xgold in %s (size=%zu need=%zu)\n", dir.c_str(),
                     Gold.size(), (size_t)batch * n * k);
        return 2;
    }

    const size_t N = (size_t)n * (size_t)k * (size_t)batch;   // compared element count
    size_t m_base = 0, m_czero = 0, m_cpois = 0, m_sim = 0;
    size_t m_base_solf32 = 0, m_czero_solf32 = 0;
    double worst_base = 0.0, worst_czero = 0.0;
    std::printf("{\"tag\": \"%s\", \"shape\": {\"m\": %u, \"n\": %u, \"k\": %u, \"batch\": %u}, ", tag.c_str(), m, n, k, batch);
    std::printf("\"N\": %zu, \"tolerance\": \"1e-4+1e-4*|gold|\", \"batches\": [", N);
    for (uint32_t b = 0; b < batch; ++b) {
        std::vector<float> Ab(A.begin() + (size_t)b * m * n, A.begin() + (size_t)(b + 1) * m * n);
        std::vector<float> Bb(B.begin() + (size_t)b * m * k, B.begin() + (size_t)(b + 1) * m * k);
        Result rb = SolveOne(Ab, Bb, m, n, k, 0);
        Result rc = SolveOne(Ab, Bb, m, n, k, 1);
        Result rp = SolveOne(Ab, Bb, m, n, k, 2);
        size_t mb = 0, mc = 0, mp_ = 0;
        double wb = 0.0, wc = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t c = 0; c < k; ++c) {
                const double g = Gold[(size_t)b * n * k + (size_t)i * k + c];
                const double tol = 1e-4 + 1e-4 * std::fabs(g);
                const double db = std::fabs((double)rb.x_base[(size_t)i * k + c] - g);
                const double dc = std::fabs((double)rc.x_czero[(size_t)i * k + c] - g);
                const double dp = std::fabs((double)rp.x_cpois[(size_t)i * k + c] - g);
                if (db <= tol) ++mb; else if (db / (std::fabs(g) + 1e-30) > wb) wb = db / (std::fabs(g) + 1e-30);
                if (dc <= tol) ++mc; else if (dc / (std::fabs(g) + 1e-30) > wc) wc = dc / (std::fabs(g) + 1e-30);
                if (dp <= tol) ++mp_;
                if (okS && Sol.size() >= (size_t)(b + 1) * n * k) {
                    const double dsf = std::fabs((double)Sol[(size_t)b * n * k + (size_t)i * k + c] - g);
                    if (dsf <= tol) ++m_sim;
                    const double d0 = std::fabs((double)Sol[(size_t)b * n * k + (size_t)i * k + c] -
                                                (double)rb.x_base[(size_t)i * k + c]);
                    const double d1 = std::fabs((double)Sol[(size_t)b * n * k + (size_t)i * k + c] -
                                                (double)rc.x_czero[(size_t)i * k + c]);
                    if (d0 <= 1e-4 + 1e-4 * std::fabs((double)rb.x_base[(size_t)i * k + c])) ++m_base_solf32;
                    if (d1 <= 1e-4 + 1e-4 * std::fabs((double)rc.x_czero[(size_t)i * k + c])) ++m_czero_solf32;
                }
            }
        }
        m_base += mb; m_czero += mc; m_cpois += mp_;
        if (wb > worst_base) worst_base = wb;
        if (wc > worst_czero) worst_czero = wc;
        std::printf("%s{\"b\": %u, \"C_lastlast\": %.9g, \"C_lastlast_bits\": \"0x%08x\", \"R_nn\": %.9g, "
                    "\"x_base_lastlast\": %.9g, \"x_czero_lastlast\": %.9g, \"x_cpois_lastlast\": %.9g, "
                    "\"match_base\": %zu, \"match_czero\": %zu, \"match_cpois\": %zu, "
                    "\"n\": %u, \"k\": %u}",
                    b ? ", " : "", b, rb.C_lastlast, Bits(rb.C_lastlast), rb.R_nn,
                    rb.x_base_lastlast, rc.x_czero_lastlast, rp.x_cpois_lastlast,
                    mb, mc, mp_, n, k);
    }
    std::printf("], ");
    std::printf("\"pr_base\": %.9g, \"pr_czero\": %.9g, \"pr_cpois\": %.9g, ", 
                (double)m_base / (double)N, (double)m_czero / (double)N, (double)m_cpois / (double)N);
    std::printf("\"match_base\": %zu, \"match_czero\": %zu, \"match_cpois\": %zu, ", m_base, m_czero, m_cpois);
    std::printf("\"delta_match_czero\": %zd, \"delta_pr_czero\": %.9g, ",
                (ssize_t)m_czero - (ssize_t)m_base, (double)m_czero / (double)N - (double)m_base / (double)N);
    std::printf("\"worst_rel_base\": %.6g, \"worst_rel_czero\": %.6g, ", worst_base, worst_czero);
    if (okS) {
        std::printf("\"pr_solf32_vs_gold\": %.9g, \"pr_replica_vs_solf32\": %.9g, \"pr_czero_vs_solf32\": %.9g", 
                    (double)m_sim / (double)N, (double)m_base_solf32 / (double)N, (double)m_czero_solf32 / (double)N);
    } else {
        std::printf("\"pr_solf32_vs_gold\": null, \"pr_replica_vs_solf32\": null, \"pr_czero_vs_solf32\": null");
    }
    std::printf("}\n");
    return 0;
}
