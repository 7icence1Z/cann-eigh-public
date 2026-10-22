// VP-206: pure-local f32 replica of work/W16-V70-normV kernel + f64 reference.
// Reads the CPU-sim dump (A/B inputs, kernel solution, workspace) and reproduces the
// kernel's exact arithmetic order (tsum_add compensated sums, normalized Householder,
// column-wise back substitution). No numpy, no platform quota.
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math replica.cpp -o replica
// Run:   ./replica --dir=/tmp/vm3-VP-206-dump/d_n64_m128 --m=128 --n=64 --k=4

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace {

struct Dump {
    uint32_t m = 0, n = 0, k = 0, mp = 0;
    std::vector<float> A;      // row-major m*n
    std::vector<float> B;      // row-major m*k
    std::vector<float> sol;    // row-major n*k (kernel output)
    std::vector<float> ws;     // workspace floats
    std::vector<double> xgold;
    std::vector<double> rgold;
};

std::vector<unsigned char> ReadFile(const std::string& p, bool& ok) {
    ok = false;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "[read] cannot open %s\n", p.c_str()); return {}; }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> buf((size_t)(sz > 0 ? sz : 0));
    if (sz > 0 && std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f); std::fprintf(stderr, "[read] short read %s\n", p.c_str()); return {};
    }
    std::fclose(f);
    ok = true;
    return buf;
}

template <typename T>
std::vector<T> ReadVec(const std::string& p, size_t expect, bool& ok) {
    std::vector<unsigned char> raw = ReadFile(p, ok);
    if (!ok) return {};
    std::vector<T> v(raw.size() / sizeof(T));
    std::memcpy(v.data(), raw.data(), v.size() * sizeof(T));
    if (expect && v.size() != expect)
        std::fprintf(stderr, "[read] %s: %zu elems, expected %zu\n", p.c_str(), v.size(), expect);
    return v;
}

// ---- kernel primitives (must match linalg_lstsq.cpp exactly) ----
inline void TsumAdd(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

inline uint32_t AlignUp8(uint32_t x) { return (x + 7u) & ~7u; }

struct F32Result {
    std::vector<float> AT;   // column-major, stride mp: AT[j*mp+i] = R[i][j] for i<=j
    std::vector<float> BT;   // column-major, stride mp: BT[c*mp+i] = C[i][c] for i<n
    std::vector<float> x;    // row-major n*k
};

// Bit-exact replica of the kernel's QR + back substitution, on one batch.
F32Result ReplicateKernel(const Dump& d) {
    const uint32_t m = d.m, n = d.n, k = d.k, mp = d.mp;
    F32Result out;
    out.AT.assign((size_t)n * mp, 0.0f);
    out.BT.assign((size_t)k * mp, 0.0f);

    // 1) transpose A -> AT (column-major, stride mp), 2) transpose B -> BT
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) out.AT[(size_t)j * mp + i] = d.A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) out.BT[(size_t)c * mp + i] = d.B[(size_t)i * k + c];
    }
    // workspace was memset to 0; padding rows [m, mp) stay 0 (mirrors DataCopyPad layout)

    std::vector<float> V(mp, 0.0f);  // ubV

    // 3) Householder QR (identical loop/order to the kernel)
    for (uint32_t j = 0; j < n; ++j) {
        const uint64_t colJ = (uint64_t)j * mp;
        const float a0 = out.AT[colJ + j];

        float ss = 0.0f, ssC = 0.0f;
        for (uint32_t i = j; i < m; ++i) {
            const float v = out.AT[colJ + i];
            TsumAdd(ss, ssC, v * v);
        }
        const float nrm = std::sqrt(ss + ssC);
        const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
        const float v0 = a0 - alpha;

        float vtv = 0.0f, vtvC = 0.0f;
        TsumAdd(vtv, vtvC, v0 * v0);
        for (uint32_t i = j + 1; i < m; ++i) {
            const float v = out.AT[colJ + i];
            TsumAdd(vtv, vtvC, v * v);
        }
        vtv += vtvC;

        if (vtv > 0.0f) {
            const float nv = std::sqrt(vtv);
            const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
            V[j] = v0 * invv;
            for (uint32_t i = j + 1; i < m; ++i) V[i] = out.AT[colJ + i] * invv;

            // 3a) remaining columns of A
            for (uint32_t c = j + 1; c < n; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.AT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i)
                    out.AT[colC + i] = out.AT[colC + i] - V[i] * w;
            }
            // 3b) all columns of B
            for (uint32_t c = 0; c < k; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.BT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i)
                    out.BT[colC + i] = out.BT[colC + i] - V[i] * w;
            }
        }
        // 3c) diagonal <- alpha (rows i>j keep original values; i<j are already R)
        out.AT[colJ + j] = alpha;
    }

    // 4) back substitution, per column, right to left (identical to kernel)
    out.x.assign((size_t)n * k, 0.0f);
    std::vector<float> X(mp, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < mp; ++i) X[i] = out.BT[(size_t)c * mp + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const uint64_t colR = (uint64_t)jj * mp;
            const float xj = X[(uint32_t)jj] / out.AT[colR + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i)
                X[i] = X[i] - out.AT[colR + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) out.x[(size_t)i * k + c] = X[i];
    }
    return out;
}

// ---- f64 reference: byte-for-byte the harness's HouseholderLstsq64, plus C and R ----
void HouseholderLstsq64(const std::vector<double>& Ain, const std::vector<double>& Bin,
                        uint32_t m, uint32_t n, uint32_t k,
                        std::vector<double>& X, std::vector<double>& C,
                        std::vector<double>& R, std::vector<double>& res) {
    std::vector<double> A = Ain, B = Bin;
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
        if (vtv <= 0.0) continue;
        const double beta = 2.0 / vtv;
        for (uint32_t c = j + 1; c < n; ++c) {
            double w = v0 * A[(size_t)j * n + c];
            for (uint32_t i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * A[(size_t)i * n + c];
            w *= beta;
            A[(size_t)j * n + c] -= v0 * w;
            for (uint32_t i = j + 1; i < m; ++i) A[(size_t)i * n + c] -= A[(size_t)i * n + j] * w;
        }
        for (uint32_t c = 0; c < k; ++c) {
            double w = v0 * B[(size_t)j * k + c];
            for (uint32_t i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * B[(size_t)i * k + c];
            w *= beta;
            B[(size_t)j * k + c] -= v0 * w;
            for (uint32_t i = j + 1; i < m; ++i) B[(size_t)i * k + c] -= A[(size_t)i * n + j] * w;
        }
        A[(size_t)j * n + j] = alpha;
    }
    X.assign((size_t)n * k, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (int i = (int)n - 1; i >= 0; --i) {
            double s = B[(size_t)i * k + c];
            for (uint32_t j = (uint32_t)i + 1; j < n; ++j)
                s -= A[(size_t)i * n + j] * X[(size_t)j * k + c];
            X[(size_t)i * k + c] = s / A[(size_t)i * n + (uint32_t)i];
        }
    }
    C.assign((size_t)n * k, 0.0);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t c = 0; c < k; ++c) C[(size_t)i * k + c] = B[(size_t)i * k + c];
    R.assign((size_t)n * n, 0.0);
    for (uint32_t j = 0; j < n; ++j)
        for (uint32_t i = 0; i <= j; ++i) R[(size_t)i * n + j] = A[(size_t)i * n + j];
    res.assign(k, 0.0);
    if (m > n) {
        for (uint32_t c = 0; c < k; ++c) {
            double ss = 0.0;
            for (uint32_t i = n; i < m; ++i) {
                double r = Bin[(size_t)i * k + c];
                for (uint32_t j = 0; j < n; ++j) r -= Ain[(size_t)i * n + j] * X[(size_t)j * k + c];
                ss += r * r;
            }
            res[c] = ss;
        }
    }
}

// f64 back substitution on column-major R (stride mp) and column-major C (stride mp).
std::vector<double> Backsub64Col(const std::vector<double>& Rcol, uint32_t ldR,
                                 const std::vector<double>& Ccol, uint32_t ldC,
                                 uint32_t n, uint32_t k) {
    std::vector<double> x((size_t)n * k, 0.0);
    std::vector<double> X(n, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) X[i] = Ccol[(size_t)c * ldC + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const double xj = X[(uint32_t)jj] / Rcol[(size_t)jj * ldR + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i)
                X[i] = X[i] - Rcol[(size_t)jj * ldR + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) x[(size_t)i * k + c] = X[i];
    }
    return x;
}

// f32 back substitution on column-major R/C already cast to float (kernel order).
std::vector<float> Backsub32Col(const std::vector<float>& Rcol, uint32_t ldR,
                                const std::vector<float>& Ccol, uint32_t ldC,
                                uint32_t n, uint32_t k) {
    std::vector<float> x((size_t)n * k, 0.0f);
    std::vector<float> X(n, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) X[i] = Ccol[(size_t)c * ldC + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const float xj = X[(uint32_t)jj] / Rcol[(size_t)jj * ldR + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i)
                X[i] = X[i] - Rcol[(size_t)jj * ldR + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) x[(size_t)i * k + c] = X[i];
    }
    return x;
}

double RelErr(double got, double want) {
    const double err = std::fabs(got - want);
    return (std::fabs(want) > 1e-30) ? err / std::fabs(want) : err;
}

std::string Fmt(const char* fmt, double v) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), fmt, v);
    return std::string(buf);
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    uint32_t m = 0, n = 0, k = 0;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--dir=", 0) == 0) dir = s.c_str() + 6;
        else if (s.rfind("--m=", 0) == 0) m = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--n=", 0) == 0) n = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--k=", 0) == 0) k = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
    }
    if (dir.empty() || !m || !n || !k) {
        std::fprintf(stderr, "usage: replica --dir=<dumpdir> --m= --n= --k=\n");
        return 2;
    }
    const uint32_t mp = AlignUp8(m);
    const size_t wsFloats = (size_t)2 * n * mp + (size_t)2 * k * mp;

    Dump d;
    d.m = m; d.n = n; d.k = k; d.mp = mp;
    bool ok = false;
    d.A = ReadVec<float>(dir + "/A.f32", (size_t)m * n, ok);       if (!ok) return 3;
    d.B = ReadVec<float>(dir + "/B.f32", (size_t)m * k, ok);       if (!ok) return 3;
    d.sol = ReadVec<float>(dir + "/sol.f32", (size_t)n * k, ok);   if (!ok) return 3;
    d.ws = ReadVec<float>(dir + "/ws.f32", 0, ok);               if (!ok) return 3;
    d.xgold = ReadVec<double>(dir + "/Xgold.f64", (size_t)n * k, ok);     if (!ok) return 3;
    d.rgold = ReadVec<double>(dir + "/Rgold.f64", k, ok);                 if (!ok) return 3;

    // ---------- replica ----------
    const F32Result rep = ReplicateKernel(d);

    // ---------- f64 reference (recomputed in-process, same algorithm as harness) ----------
    std::vector<double> A64((size_t)m * n), B64((size_t)m * k);
    for (size_t i = 0; i < A64.size(); ++i) A64[i] = (double)d.A[i];
    for (size_t i = 0; i < B64.size(); ++i) B64[i] = (double)d.B[i];
    std::vector<double> x64, C64, R64, res64;
    HouseholderLstsq64(A64, B64, m, n, k, x64, C64, R64, res64);

    // cross-check: recomputed f64 vs harness-dumped golden (bitwise-ish)
    double dgold_max = 0.0, dRgold_max = 0.0;
    for (size_t i = 0; i < x64.size(); ++i)
        dgold_max = std::max(dgold_max, std::fabs(x64[i] - d.xgold[i]));
    for (uint32_t c = 0; c < k; ++c)
        dRgold_max = std::max(dRgold_max, std::fabs(res64[c] - d.rgold[c]));

    // ---------- extract C / R from the CPU-sim workspace and compare with replica ----------
    const uint64_t btOff = (uint64_t)2 * n * mp;   // BT starts after AT and AT0
    double sim_rep_c = 0.0;    // sim BT vs replica BT (bit-level fidelity of QR)
    std::vector<double> cSimRel((size_t)n * k, 0.0);
    size_t bit_mismatch_BT = 0;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t c = 0; c < k; ++c) {
            const float vs = d.ws[btOff + (size_t)c * mp + i];
            const float vr = rep.BT[(size_t)c * mp + i];
            if (std::memcmp(&vs, &vr, sizeof(float)) != 0) ++bit_mismatch_BT;
            sim_rep_c = std::max(sim_rep_c, std::fabs((double)vs - (double)vr));
            cSimRel[(size_t)i * k + c] = RelErr((double)vs, C64[(size_t)i * k + c]);
        }
    }
    // R diagonal / upper triangle from AT: replica vs f64
    double eRdiag = 0.0, eRoff = 0.0;
    double absRoff = 0.0, normR = 1e-300;
    for (uint32_t j = 0; j < n; ++j) {
        eRdiag = std::max(eRdiag, RelErr((double)rep.AT[(size_t)j * mp + j], R64[(size_t)j * n + j]));
        for (uint32_t i = 0; i <= j; ++i)
            normR = std::max(normR, std::fabs(R64[(size_t)i * n + j]));
        for (uint32_t i = 0; i < j; ++i) {
            const double dv = std::fabs((double)rep.AT[(size_t)j * mp + i] - R64[(size_t)i * n + j]);
            eRoff = std::max(eRoff, RelErr((double)rep.AT[(size_t)j * mp + i], R64[(size_t)i * n + j]));
            absRoff = std::max(absRoff, dv);
        }
    }
    const double eRoff_norm = absRoff / normR;

    // ---------- J1: replica vs CPU-sim solution ----------
    double j1_max_rel = 0.0;
    size_t j1_bit_mismatch = 0;
    std::vector<double> repVsSim((size_t)n * k, 0.0);
    for (size_t i = 0; i < rep.x.size(); ++i) {
        const double got = (double)rep.x[i], want = (double)d.sol[i];
        repVsSim[i] = RelErr(got, want);
        j1_max_rel = std::max(j1_max_rel, repVsSim[i]);
        if (std::memcmp(&rep.x[i], &d.sol[i], sizeof(float)) != 0) ++j1_bit_mismatch;
    }

    // ---------- J2/J3: replica (== kernel) vs f64 ----------
    struct Item { uint32_t i, c; double rel, err; };
    std::vector<Item> items;
    items.reserve(rep.x.size());
    double e_x = 0.0;
    size_t hard_bad = 0;   // contest tolerance: |dx| <= 1e-4 + 1e-4*|x64| (harness ATOL/RTOL)
    size_t soft_bad = 0;   // rel > 1e-5
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t c = 0; c < k; ++c) {
            const size_t idx = (size_t)i * k + c;
            const double got = (double)rep.x[idx], want = x64[idx];
            const double err = std::fabs(got - want);
            const double rel = RelErr(got, want);
            items.push_back({i, c, rel, err});
            e_x = std::max(e_x, rel);
            if (err > 1e-4 + 1e-4 * std::fabs(want)) ++hard_bad;
            if (rel > 1e-5) ++soft_bad;
        }
    }
    std::sort(items.begin(), items.end(),
              [](const Item& a, const Item& b) { return a.rel > b.rel; });

    double e_C = 0.0;
    for (double v : cSimRel) e_C = std::max(e_C, v);

    // C (post-QR right-hand side) element-wise targets
    struct CItem { uint32_t i, c; double rel; };
    std::vector<CItem> citems;
    citems.reserve((size_t)n * k);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t c = 0; c < k; ++c)
            citems.push_back({i, c, cSimRel[(size_t)i * k + c]});
    std::sort(citems.begin(), citems.end(),
              [](const CItem& a, const CItem& b) { return a.rel > b.rel; });

    // ---------- segregation experiments ----------
    // (a) QR error only: f32 C/R -> f64 back substitution
    std::vector<double> R32_as64((size_t)n * mp, 0.0), C32_as64((size_t)k * mp, 0.0);
    for (size_t i = 0; i < R32_as64.size(); ++i) R32_as64[i] = (double)rep.AT[i];
    for (size_t i = 0; i < C32_as64.size(); ++i) C32_as64[i] = (double)rep.BT[i];
    const std::vector<double> x_qr32_bs64 = Backsub64Col(R32_as64, mp, C32_as64, mp, n, k);
    // (b) back-substitution error only: f64 C/R quantized to f32 -> f32 back substitution
    std::vector<float> R64_as32((size_t)n * mp, 0.0f), C64_as32((size_t)k * mp, 0.0f);
    for (uint32_t j = 0; j < n; ++j)
        for (uint32_t i = 0; i <= j; ++i)
            R64_as32[(size_t)j * mp + i] = (float)R64[(size_t)i * n + j];
    for (uint32_t c = 0; c < k; ++c)
        for (uint32_t i = 0; i < n; ++i)
            C64_as32[(size_t)c * mp + i] = (float)C64[(size_t)i * k + c];
    const std::vector<float> x_qr64_bs32 = Backsub32Col(R64_as32, mp, C64_as32, mp, n, k);

    double e_qr_seg = 0.0, e_bs_seg = 0.0;
    for (size_t i = 0; i < (size_t)n * k; ++i) {
        e_qr_seg = std::max(e_qr_seg, RelErr(x_qr32_bs64[i], x64[i]));
        e_bs_seg = std::max(e_bs_seg, RelErr((double)x_qr64_bs32[i], x64[i]));
    }

    // ---------- print ----------
    std::printf("== VP-206 replica vs CPU-sim / f64 ==\n");
    std::printf("shape m=%u n=%u k=%u mp=%u\n", m, n, k, mp);
    std::printf("[J1] replica_vs_sim max_rel=%.3e bit_mismatch=%zu/%zu  (pass if <1e-6)\n",
                j1_max_rel, j1_bit_mismatch, rep.x.size());
    std::printf("[J1] QR segment: BT(sim)_vs_BT(replica) max_abs=%.3e bit_mismatch=%zu/%zu\n",
                sim_rep_c, bit_mismatch_BT, (size_t)n * k);
    std::printf("[J1] f64 self-check: |x64_recomputed-Xgold_dump|max=%.3e |res-Xgold|max=%.3e\n",
                dgold_max, dRgold_max);
    std::printf("[J3] e_C(QR C, f32 vs f64) max_rel=%.3e ; e_Rdiag=%.3e ; e_Roff_rel(max, near-zero artefact)=%.3e ; e_Roff_norm=%.3e\n",
                e_C, eRdiag, eRoff, eRoff_norm);
    std::printf("[J3] e_x(total, f32 vs f64) max_rel=%.3e ; hard_bad(1e-4+1e-4|w|)=%zu ; soft_bad(rel>1e-5)=%zu\n",
                e_x, hard_bad, soft_bad);
    std::printf("[J3] isolated: QR-only(f32 C/R -> f64 backsub)=%.3e ; backsub-only(f64 C/R ->f32)=%.3e\n",
                e_qr_seg, e_bs_seg);
    const char* dom = (e_qr_seg > 2.0 * e_bs_seg) ? "QR"
                    : (e_bs_seg > 2.0 * e_qr_seg) ? "BACKSUB" : "MIXED";
    std::printf("[J3] dominant=%s (ratio QR/BACKSUB=%.2f)\n", dom,
                (e_bs_seg > 0.0) ? e_qr_seg / e_bs_seg : 0.0);
    std::printf("[J2] top-8 rel errors (i=row/backsub step, c=col, lin=i*k+c):\n");
    for (size_t t = 0; t < items.size() && t < 8; ++t)
        std::printf("     i=%u c=%u lin=%u rel=%.3e abs=%.3e x=%.9e x64=%.9e\n",
                    items[t].i, items[t].c, items[t].i * k + items[t].c, items[t].rel, items[t].err,
                    (double)rep.x[(size_t)items[t].i * k + items[t].c],
                    x64[(size_t)items[t].i * k + items[t].c]);

    // concentration statistics (is the mismatch pinned to the last back-substitution rows?)
    const size_t topN = std::min<size_t>(8, items.size());
    size_t top_in_last4 = 0, top_at_nm1 = 0;
    for (size_t t = 0; t < topN; ++t) {
        if (items[t].i + 4 >= n) ++top_in_last4;
        if (items[t].i == n - 1) ++top_at_nm1;
    }
    std::printf("[J2] argmax_i=%u (n-1=%u) top%d_in_last4_rows=%zu/%zu top%d_at_n-1=%zu/%zu\n",
                items[0].i, n - 1, (int)topN, top_in_last4, topN, (int)topN, top_at_nm1, topN);
    std::printf("[J3] top-8 C(QR) rel errors: ");
    for (size_t t = 0; t < citems.size() && t < 8; ++t)
        std::printf("(i=%u,c=%u,%.2e) ", citems[t].i, citems[t].c, citems[t].rel);
    std::printf("\n");

    // mismatch index lists (JSON-ish, written to files below)
    std::string tp = dir + "/targets.json";
    FILE* f = std::fopen(tp.c_str(), "w");
    if (f) {
        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"shape\": {\"m\": %u, \"n\": %u, \"k\": %u, \"mp\": %u},\n", m, n, k, mp);
        std::fprintf(f, "  \"j1_replica_vs_sim\": {\"max_rel\": %.17g, \"bit_mismatch\": %zu, \"n_elems\": %zu},\n",
                     j1_max_rel, j1_bit_mismatch, rep.x.size());
        std::fprintf(f, "  \"j1_qr_bit_mismatch_BT\": %zu,\n", bit_mismatch_BT);
        std::fprintf(f, "  \"f64_selfcheck\": {\"x_max_abs_diff\": %.17g, \"res_max_abs_diff\": %.17g},\n",
                     dgold_max, dRgold_max);
        std::fprintf(f, "  \"j3\": {\"e_C\": %.17g, \"e_Rdiag\": %.17g, \"e_Roff_rel\": %.17g, "
                        "\"e_Roff_norm\": %.17g, "
                        "\"e_x_total\": %.17g, \"e_qr_only\": %.17g, \"e_backsub_only\": %.17g, "
                        "\"dominant\": \"%s\"},\n",
                     e_C, eRdiag, eRoff, eRoff_norm, e_x, e_qr_seg, e_bs_seg, dom);
        std::fprintf(f, "  \"hard_bad_count\": %zu, \"soft_bad_count\": %zu,\n", hard_bad, soft_bad);
        std::fprintf(f, "  \"concentration\": {\"argmax_i\": %u, \"n_minus_1\": %u, "
                        "\"top8_in_last4_rows\": %zu, \"top8_at_n_minus_1\": %zu},\n",
                     items[0].i, n - 1, top_in_last4, top_at_nm1);
        std::fprintf(f, "  \"c_top8\": [\n");
        for (size_t t = 0; t < citems.size() && t < 8; ++t)
            std::fprintf(f, "    {\"i\": %u, \"c\": %u, \"rel\": %.17g}%s\n",
                         citems[t].i, citems[t].c, citems[t].rel,
                         (t + 1 < citems.size() && t + 1 < 8) ? "," : "");
        std::fprintf(f, "  ],\n");
        std::fprintf(f, "  \"top8\": [\n");
        for (size_t t = 0; t < items.size() && t < 8; ++t)
            std::fprintf(f, "    {\"i\": %u, \"c\": %u, \"lin\": %u, \"rel\": %.17g, \"abs\": %.17g}%s\n",
                         items[t].i, items[t].c, items[t].i * k + items[t].c, items[t].rel,
                         items[t].err, (t + 1 < items.size() && t + 1 < 8) ? "," : "");
        std::fprintf(f, "  ],\n");
        std::fprintf(f, "  \"hard_bad_indices\": [");
        {
            bool first = true;
            for (uint32_t i = 0; i < n; ++i)
                for (uint32_t c = 0; c < k; ++c) {
                    const size_t idx = (size_t)i * k + c;
                    const double want = x64[idx], got = (double)rep.x[idx];
                    if (std::fabs(got - want) > 1e-4 + 1e-4 * std::fabs(want)) {
                        std::fprintf(f, "%s{\"i\": %u, \"c\": %u, \"lin\": %u, \"rel\": %.17g}",
                                     first ? "" : ", ", i, c, (uint32_t)idx, RelErr(got, want));
                        first = false;
                    }
                }
        }
        std::fprintf(f, "],\n");
        std::fprintf(f, "  \"soft_bad_indices\": [");
        {
            bool first = true;
            for (uint32_t i = 0; i < n; ++i)
                for (uint32_t c = 0; c < k; ++c) {
                    const size_t idx = (size_t)i * k + c;
                    const double rel = RelErr((double)rep.x[idx], x64[idx]);
                    if (rel > 1e-5) {
                        std::fprintf(f, "%s{\"i\": %u, \"c\": %u, \"lin\": %u, \"rel\": %.17g}",
                                     first ? "" : ", ", i, c, (uint32_t)idx, rel);
                        first = false;
                    }
                }
        }
        std::fprintf(f, "],\n");
        std::fprintf(f, "  \"row_rel_max\": [");
        for (uint32_t i = 0; i < n; ++i) {
            double mx = 0.0;
            for (uint32_t c = 0; c < k; ++c)
                mx = std::max(mx, RelErr((double)rep.x[(size_t)i * k + c], x64[(size_t)i * k + c]));
            std::fprintf(f, "%s%.6e", i ? ", " : "", mx);
        }
        std::fprintf(f, "]\n}\n");
        std::fclose(f);
    } else {
        std::fprintf(stderr, "[warn] cannot write %s\n", tp.c_str());
    }
    std::printf("[out] targets -> %s\n", tp.c_str());
    return 0;
}
