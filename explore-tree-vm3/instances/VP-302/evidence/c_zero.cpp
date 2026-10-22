// VP-302: C[n-1][k-1] zeroing predictor on top of the VP-206/VP-209 bit-exact f32 replica.
// Copies the arithmetic order of VP-209 evidence/cand_dump.cpp (itself VP-206 replica.cpp),
// then runs back substitution twice per batch:
//   before : C[n-1][k-1] as produced by QR
//   after  : C[n-1][k-1] forced to 0.0f right before back substitution
// Emits JSON with per-batch element counts, diff positions, relative errors, and
// platform-style match counts at tol = 1e-4 + 1e-4*|gold|.
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math c_zero.cpp -o c_zero
// Run:   ./c_zero --dir=DIR --m= --n= --k= --batch= [--tag=]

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
    if (sz > 0 && std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f); ok = false; return {};
    }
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

struct BatchOut {
    uint32_t b = 0;
    float C_lastlast = 0.0f;
    uint32_t C_lastlast_bits = 0;
    float x_before_lastlast = 0.0f;
    float x_after_lastlast = 0.0f;
    float gold_lastlast = 0.0f;
    int diff_elems = 0;               // # elements whose f32 bits differ before vs after
    int diff_row = -1, diff_col = -1; // where (single expected position)
    double rel_delta_norm = 0.0;      // ||x_after - x_before||_2 / ||x_before||_2
    double max_rel_delta = 0.0;       // max |dx| / max(|x_before|, tiny)
    int match_before = 0, match_after = 0, match_zero_output = 0; // vs gold, tol=1e-4+1e-4|gold|
    double rel_err_before_2norm = -1.0, rel_err_after_2norm = -1.0; // ||x-gold||_2/||gold||_2
    double max_rel_err_before = -1.0, max_rel_err_after = -1.0;     // max |x-gold|/|gold|
    int total = 0;
    bool x_before_bits_eq_sim = false; // all elements bit-equal to sol.f32 (when available)
    int sim_mismatch_elems = -1;       // -1 = no sol.f32
};

struct ReplicaOut {
    std::vector<float> AT;
    std::vector<float> BT;
    std::vector<float> x;
};

// Householder QR exactly as kernel L175-258 (same order as VP-206 replica / VP-209 cand_dump).
ReplicaOut QR(const std::vector<float>& A, const std::vector<float>& B,
              uint32_t m, uint32_t n, uint32_t k) {
    const uint32_t mp = AlignUp8(m);
    ReplicaOut out;
    out.AT.assign((size_t)n * mp, 0.0f);
    out.BT.assign((size_t)k * mp, 0.0f);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) out.AT[(size_t)j * mp + i] = A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) out.BT[(size_t)c * mp + i] = B[(size_t)i * k + c];
    }
    std::vector<float> V(mp, 0.0f);
    for (uint32_t j = 0; j < n; ++j) {
        const uint64_t colJ = (uint64_t)j * mp;
        const float a0 = out.AT[colJ + j];
        float ss = 0.0f, ssC = 0.0f;
        for (uint32_t i = j; i < m; ++i) { const float v = out.AT[colJ + i]; TsumAdd(ss, ssC, v * v); }
        const float nrm = std::sqrt(ss + ssC);
        const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
        const float v0 = a0 - alpha;
        float vtv = 0.0f, vtvC = 0.0f;
        TsumAdd(vtv, vtvC, v0 * v0);
        for (uint32_t i = j + 1; i < m; ++i) { const float v = out.AT[colJ + i]; TsumAdd(vtv, vtvC, v * v); }
        vtv += vtvC;
        if (vtv > 0.0f) {
            const float nv = std::sqrt(vtv);
            const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
            V[j] = v0 * invv;
            for (uint32_t i = j + 1; i < m; ++i) V[i] = out.AT[colJ + i] * invv;
            for (uint32_t c = j + 1; c < n; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.AT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i) out.AT[colC + i] = out.AT[colC + i] - V[i] * w;
            }
            for (uint32_t c = 0; c < k; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.BT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i) out.BT[colC + i] = out.BT[colC + i] - V[i] * w;
            }
        }
        out.AT[colJ + j] = alpha;
    }
    return out;
}

// Back substitution exactly as kernel L263-282. BT is taken by value (may be modified).
std::vector<float> BackSub(std::vector<float> BT, const std::vector<float>& AT,
                           uint32_t m, uint32_t n, uint32_t k, bool zero_c_last) {
    const uint32_t mp = AlignUp8(m);
    if (zero_c_last) BT[(size_t)(k - 1) * mp + (n - 1)] = 0.0f;
    std::vector<float> x((size_t)n * k, 0.0f);
    std::vector<float> X(mp, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < mp; ++i) X[i] = BT[(size_t)c * mp + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const uint64_t cr = (uint64_t)jj * mp;
            const float xj = X[(uint32_t)jj] / AT[cr + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i)
                X[i] = X[i] - AT[cr + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) x[(size_t)i * k + c] = X[i];
    }
    return x;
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
        std::fprintf(stderr, "usage: c_zero --dir=DIR --m= --n= --k= --batch= [--tag=]\n");
        return 2;
    }
    bool okA = false, okB = false;
    std::vector<float> A = ReadVec<float>(dir + "/A.f32", okA);
    std::vector<float> B = ReadVec<float>(dir + "/B.f32", okB);
    if (!okA || !okB || A.size() < (size_t)batch * m * n || B.size() < (size_t)batch * m * k) {
        std::fprintf(stderr, "[read] bad A/B in %s (A=%zu B=%zu)\n", dir.c_str(), A.size(), B.size());
        return 2;
    }
    bool okS = false, okG = false;
    std::vector<float> Sol = ReadVec<float>(dir + "/sol.f32", okS);
    std::vector<double> Gold = ReadVec<double>(dir + "/Xgold.f64", okG);

    const double atol = 1e-4, rtol = 1e-4;
    std::vector<BatchOut> outs;
    int case_match_before = 0, case_match_after = 0, case_match_zero = 0, case_total = 0;
    int case_diff_elems = 0;
    bool all_bits_eq_sim = true;
    int sim_missing = 0;

    std::printf("{\n");
    std::printf("  \"tag\": \"%s\", \"shape\": {\"m\": %u, \"n\": %u, \"k\": %u, \"batch\": %u, \"mp\": %u},\n",
                tag.c_str(), m, n, k, batch, AlignUp8(m));
    std::printf("  \"tolerance\": {\"atol\": %g, \"rtol\": %g, \"formula\": \"|x-gold| <= atol + rtol*|gold|\"},\n", atol, rtol);
    std::printf("  \"batches\": [\n");

    for (uint32_t b = 0; b < batch; ++b) {
        std::vector<float> Ab(A.begin() + (size_t)b * m * n, A.begin() + (size_t)(b + 1) * m * n);
        std::vector<float> Bb(B.begin() + (size_t)b * m * k, B.begin() + (size_t)(b + 1) * m * k);
        ReplicaOut r = QR(Ab, Bb, m, n, k);
        const uint32_t mp = AlignUp8(m);
        std::vector<float> xb = BackSub(r.BT, r.AT, m, n, k, false);
        std::vector<float> xa = BackSub(r.BT, r.AT, m, n, k, true);

        BatchOut o;
        o.b = b;
        o.C_lastlast = r.BT[(size_t)(k - 1) * mp + (n - 1)];
        o.C_lastlast_bits = Bits(o.C_lastlast);
        o.x_before_lastlast = xb[(size_t)(n - 1) * k + (k - 1)];
        o.x_after_lastlast = xa[(size_t)(n - 1) * k + (k - 1)];
        double num = 0.0, den = 0.0, maxrel = 0.0;
        for (size_t i = 0; i < xb.size(); ++i) {
            if (Bits(xb[i]) != Bits(xa[i])) {
                ++o.diff_elems;
                o.diff_row = (int)(i / k);
                o.diff_col = (int)(i % k);
            }
            const double d = (double)xa[i] - (double)xb[i];
            num += d * d;
            den += (double)xb[i] * (double)xb[i];
            const double rel = std::fabs(d) / (std::fabs((double)xb[i]) > 1e-30 ? std::fabs((double)xb[i]) : 1e-30);
            if (i == (size_t)(n - 1) * k + (k - 1)) maxrel = rel;
        }
        o.rel_delta_norm = (den > 0.0) ? std::sqrt(num / den) : 0.0;
        o.max_rel_delta = maxrel;
        o.total = (int)(xb.size());

        const size_t gold_base = (size_t)b * n * k;
        if (okG && Gold.size() >= gold_base + n * k) {
            double nb = 0.0, na = 0.0, ng = 0.0, mb = 0.0, ma = 0.0;
            for (size_t i = 0; i < xb.size(); ++i) {
                const double g = Gold[gold_base + i];
                const double db = (double)xb[i] - g, da = (double)xa[i] - g;
                nb += db * db; na += da * da; ng += g * g;
                if (std::fabs(g) > 1e-30) {
                    const double rb = std::fabs(db) / std::fabs(g), ra = std::fabs(da) / std::fabs(g);
                    if (rb > mb) mb = rb;
                    if (ra > ma) ma = ra;
                }
            }
            o.rel_err_before_2norm = (ng > 0.0) ? std::sqrt(nb / ng) : 0.0;
            o.rel_err_after_2norm = (ng > 0.0) ? std::sqrt(na / ng) : 0.0;
            o.max_rel_err_before = mb;
            o.max_rel_err_after = ma;
        }
        auto match_one = [&](float v, size_t idx, bool have) -> int {
            if (!have) return 0;
            const double g = Gold[gold_base + idx];
            const double tol = atol + rtol * std::fabs(g);
            return (std::fabs((double)v - g) <= tol) ? 1 : 0;
        };
        for (size_t i = 0; i < xb.size(); ++i) {
            o.match_before += match_one(xb[i], i, okG && Gold.size() >= gold_base + n * k);
            o.match_after += match_one(xa[i], i, okG && Gold.size() >= gold_base + n * k);
            o.match_zero_output += match_one(0.0f, i, okG && Gold.size() >= gold_base + n * k);
        }
        if (okG && Gold.size() >= gold_base + n * k) {
            o.gold_lastlast = (float)Gold[gold_base + (size_t)(n - 1) * k + (k - 1)];
        }
        if (okS && Sol.size() >= (size_t)(b + 1) * n * k) {
            o.sim_mismatch_elems = 0;
            for (size_t i = 0; i < xb.size(); ++i) {
                if (Bits(xb[i]) != Bits(Sol[(size_t)b * n * k + i])) ++o.sim_mismatch_elems;
            }
            o.x_before_bits_eq_sim = (o.sim_mismatch_elems == 0);
            if (!o.x_before_bits_eq_sim) all_bits_eq_sim = false;
        } else {
            o.sim_mismatch_elems = -1;
            ++sim_missing;
        }

        case_match_before += o.match_before;
        case_match_after += o.match_after;
        case_match_zero += o.match_zero_output;
        case_total += o.total;
        case_diff_elems += o.diff_elems;
        outs.push_back(o);
    }

    for (size_t i = 0; i < outs.size(); ++i) {
        const BatchOut& o = outs[i];
        std::printf("    {\"b\": %u, \"C_lastlast\": %.9g, \"C_lastlast_bits\": \"0x%08x\", "
                    "\"x_before_lastlast\": %.9g, \"x_before_lastlast_bits\": \"0x%08x\", "
                    "\"x_after_lastlast\": %.9g, \"gold_lastlast\": %.9g, "
                    "\"diff_elems\": %d, \"diff_pos\": [%d, %d], "
                    "\"rel_delta_norm\": %.9g, \"max_rel_delta\": %.9g, \"rel_err_before_2norm\": %.9g, \"rel_err_after_2norm\": %.9g, \"max_rel_err_before\": %.9g, \"max_rel_err_after\": %.9g, "
                    "\"match_before\": %d, \"match_after\": %d, \"match_zero_output\": %d, "
                    "\"total\": %d, \"x_before_bits_eq_sim\": %s, \"sim_mismatch_elems\": %d}%s\n",
                    o.b, o.C_lastlast, o.C_lastlast_bits,
                    o.x_before_lastlast, Bits(o.x_before_lastlast),
                    o.x_after_lastlast, o.gold_lastlast,
                    o.diff_elems, o.diff_row, o.diff_col,
                    o.rel_delta_norm, o.max_rel_delta,
                    o.rel_err_before_2norm, o.rel_err_after_2norm, o.max_rel_err_before, o.max_rel_err_after,
                    o.match_before, o.match_after, o.match_zero_output,
                    o.total,
                    o.x_before_bits_eq_sim ? "true" : "false", o.sim_mismatch_elems,
                    (i + 1 < outs.size()) ? "," : "");
    }

    const bool have_gold = okG && Gold.size() >= (size_t)batch * n * k;
    std::printf("  ],\n");
    std::printf("  \"case\": {\"total\": %d, \"diff_elems\": %d, \"match_before\": %d, \"match_after\": %d, "
                "\"match_zero_output\": %d, \"pr_before\": %s, \"pr_after\": %s, \"pr_zero_output\": %s, "
                "\"gold_available\": %s, \"sim_available\": %s, \"all_bits_eq_sim\": %s}\n",
                case_total, case_diff_elems, case_match_before, case_match_after,
                case_match_zero,
                have_gold ? (std::to_string((double)case_match_before / case_total).c_str()) : "\"UNKNOWN\"",
                have_gold ? (std::to_string((double)case_match_after / case_total).c_str()) : "\"UNKNOWN\"",
                have_gold ? (std::to_string((double)case_match_zero / case_total).c_str()) : "\"UNKNOWN\"",
                have_gold ? "true" : "false",
                (sim_missing < (int)batch) ? "true" : "false",
                (sim_missing < (int)batch) ? (all_bits_eq_sim ? "true" : "false") : "\"NA\"");
    std::printf("}\n");
    return 0;
}
