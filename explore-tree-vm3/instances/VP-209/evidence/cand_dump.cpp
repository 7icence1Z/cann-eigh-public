// VP-209: candidate-mechanism dump on top of the VP-206 bit-exact f32 replica.
// Reproduces work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp (QR + back substitution)
// per batch and records every named candidate intermediate quantity for the LAST batch (b3)
// and, for cross-batch comparison, all batches.
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math cand_dump.cpp -o cand_dump
// Run:   ./cand_dump --dir=DIR --m=32 --n=16 --k=4 --batch=4 --tag=c0
// Inputs (CPU-sim dump): A.f32 (batch*m*n), B.f32 (batch*m*k), sol.f32 (batch*n*k),
//                        Xgold.f64 (batch*n*k, double)
// Output: JSON on stdout (redirect to *.json)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace {

inline void TsumAdd(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}
inline uint32_t AlignUp8(uint32_t x) { return (x + 7u) & ~7u; }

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

inline uint32_t Bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
inline int Exp2(float x) { int e; std::frexp((double)x, &e); return e; }

struct BatchCand {
    uint32_t b = 0;
    std::vector<float> x_last;      // x[n-1][c], c=0..k-1
    float x_lastlast = 0.0f;        // x[n-1][k-1]  (b3 last element = the poison candidate)
    float R_nn = 0.0f;              // R[n-1][n-1] = alpha at last Householder step
    float invR_nn = 0.0f;           // 1/R[n-1][n-1] (backsub divisor)
    float R_diag_absmin = 0.0f;
    std::vector<float> C_n;         // post-QR BT[n-1][c], c=0..k-1
    float C_lastlast = 0.0f;        // C[n-1][k-1]
    std::vector<float> xj_n;        // C_n[c] / R_nn  (single-step update for x[n-1])
    float delta_max = 0.0f;         // max_{i<n-1} |R[i][n-1] * xj_n[k-1]|
    float Rcol_norm = 0.0f;         // ||R[0:n-1][n-1]||_2 (column above diag)
    float vhat_n = 0.0f;            // last-step Householder v_hat[n-1]
    float vhat_last_nonzero = 0.0f; // last nonzero v_hat component of the last step (= vhat_n)
    float nv_last = 0.0f;           // sqrt(vtv) at j=n-1
    float vtv_last = 0.0f;
    float B_last_row_norm = 0.0f;   // ||B[m-1][0:k]||_2 on the ORIGINAL B (f64)
    float B_last_row_inf = 0.0f;
    float x_lastlast_gold = 0.0f;   // f64 reference x[n-1][k-1]
    float x_lastlast_sim = 0.0f;    // kernel CPU-sim x[n-1][k-1] for b3
    float x_lastlast_rel = 0.0f;
    uint32_t x_lastlast_bits = 0, R_nn_bits = 0, C_lastlast_bits = 0, vhat_n_bits = 0;
};

struct Replica {
    std::vector<float> AT;  // stride mp
    std::vector<float> BT;  // stride mp
    std::vector<float> x;   // n*k row-major
    BatchCand cand;
};

Replica ReplicateOne(const std::vector<float>& A, const std::vector<float>& B,
                     uint32_t m, uint32_t n, uint32_t k, uint32_t b) {
    const uint32_t mp = AlignUp8(m);
    Replica out;
    out.AT.assign((size_t)n * mp, 0.0f);
    out.BT.assign((size_t)k * mp, 0.0f);
    out.cand.b = b;

    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) out.AT[(size_t)j * mp + i] = A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) out.BT[(size_t)c * mp + i] = B[(size_t)i * k + c];
    }

    std::vector<float> V(mp, 0.0f);
    float Rdiag_min = 1e38f;
    float vhat_n = 0.0f, nv_last = 0.0f, vtv_last = 0.0f;

    // 3) Householder QR (identical order to kernel L175-258)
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
            if (j + 1 == n) { vhat_n = V[n - 1]; nv_last = nv; vtv_last = vtv; }
        }
        out.AT[colJ + j] = alpha;
        const float ad = std::fabs(alpha);
        if (ad < Rdiag_min) Rdiag_min = ad;
    }

    // candidate quantities after QR
    const uint64_t colR = (uint64_t)(n - 1) * mp;
    const float R_nn = out.AT[colR + (n - 1)];
    out.cand.R_nn = R_nn;
    out.cand.R_nn_bits = Bits(R_nn);
    out.cand.invR_nn = (R_nn != 0.0f) ? (1.0f / R_nn) : 0.0f;
    out.cand.R_diag_absmin = Rdiag_min;
    out.cand.vhat_n = vhat_n;
    out.cand.vhat_last_nonzero = vhat_n;
    out.cand.vhat_n_bits = Bits(vhat_n);
    out.cand.nv_last = nv_last;
    out.cand.vtv_last = vtv_last;
    out.cand.C_n.resize(k);
    out.cand.xj_n.resize(k);
    float rcol = 0.0f;
    for (uint32_t i = 0; i < n - 1; ++i) rcol += out.AT[colR + i] * out.AT[colR + i];
    out.cand.Rcol_norm = std::sqrt(rcol);
    for (uint32_t c = 0; c < k; ++c) out.cand.C_n[c] = out.BT[(size_t)c * mp + (n - 1)];
    out.cand.C_lastlast = out.cand.C_n[k - 1];
    out.cand.C_lastlast_bits = Bits(out.cand.C_lastlast);

    // 4) back substitution (kernel L263-282); record the last-step (jj = n-1) quantities
    out.x.assign((size_t)n * k, 0.0f);
    std::vector<float> X(mp, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < mp; ++i) X[i] = out.BT[(size_t)c * mp + i];
        float delta_max_c = 0.0f;
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const uint64_t cr = (uint64_t)jj * mp;
            const float xj = X[(uint32_t)jj] / out.AT[cr + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            if (jj + 1 == (int32_t)n) {
                out.cand.xj_n[c] = xj;
                for (uint32_t i = 0; i < (uint32_t)jj; ++i) {
                    const float d = std::fabs(out.AT[cr + i] * xj);
                    if (d > delta_max_c) delta_max_c = d;
                }
            }
            for (uint32_t i = 0; i < (uint32_t)jj; ++i)
                X[i] = X[i] - out.AT[cr + i] * xj;
        }
        if (c == k - 1) out.cand.delta_max = delta_max_c;
        for (uint32_t i = 0; i < n; ++i) out.x[(size_t)i * k + c] = X[i];
    }
    out.cand.x_last.resize(k);
    for (uint32_t c = 0; c < k; ++c) out.cand.x_last[c] = out.x[(size_t)(n - 1) * k + c];
    out.cand.x_lastlast = out.x[(size_t)(n - 1) * k + (k - 1)];
    out.cand.x_lastlast_bits = Bits(out.cand.x_lastlast);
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
        std::fprintf(stderr, "usage: cand_dump --dir=DIR --m= --n= --k= --batch= [--tag=]\n");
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

    std::vector<BatchCand> cds;
    for (uint32_t b = 0; b < batch; ++b) {
        std::vector<float> Ab(A.begin() + (size_t)b * m * n, A.begin() + (size_t)(b + 1) * m * n);
        std::vector<float> Bb(B.begin() + (size_t)b * m * k, B.begin() + (size_t)(b + 1) * m * k);
        Replica r = ReplicateOne(Ab, Bb, m, n, k, b);
        BatchCand bc = r.cand;
        double bl = 0.0; float bi = 0.0f;
        for (uint32_t c = 0; c < k; ++c) {
            const float v = Bb[(size_t)(m - 1) * k + c];
            bl += (double)v * (double)v;
            if (std::fabs(v) > bi) bi = std::fabs(v);
        }
        bc.B_last_row_norm = (float)std::sqrt(bl);
        bc.B_last_row_inf = bi;
        if (okG && Gold.size() >= (size_t)(b + 1) * n * k) {
            bc.x_lastlast_gold = (float)Gold[(size_t)b * n * k + (size_t)(n - 1) * k + (k - 1)];
        }
        if (okS && Sol.size() >= (size_t)(b + 1) * n * k) {
            bc.x_lastlast_sim = Sol[(size_t)b * n * k + (size_t)(n - 1) * k + (k - 1)];
        }
        const double den = std::fabs((double)bc.x_lastlast_gold);
        bc.x_lastlast_rel = (den > 0.0) ? (float)(std::fabs((double)bc.x_lastlast - (double)bc.x_lastlast_gold) / den) : 0.0f;
        cds.push_back(bc);
    }

    // ---- JSON output ----
    std::printf("{\n");
    std::printf("  \"tag\": \"%s\", \"shape\": {\"m\": %u, \"n\": %u, \"k\": %u, \"batch\": %u, \"mp\": %u},\n",
                tag.c_str(), m, n, k, batch, AlignUp8(m));
    std::printf("  \"source_lines\": {\"qr\": \"op_kernel/linalg_lstsq.cpp:175-258\", "
                "\"alpha_Rdiag\": \"199-210\", \"vhat\": \"203-208\", \"C_apply\": \"232-250\", "
                "\"backsub\": \"263-282\", \"solution_write\": \"284-292\"},\n");
    std::printf("  \"batches\": [\n");
    for (size_t bi = 0; bi < cds.size(); ++bi) {
        const BatchCand& c = cds[bi];
        std::printf("    {\"b\": %u, \"x_lastlast\": %.9g, \"x_lastlast_bits\": \"0x%08x\", "
                    "\"x_lastlast_exp2\": %d, \"x_lastlast_gold\": %.9g, \"x_lastlast_sim\": %.9g, "
                    "\"x_lastlast_rel\": %.6g, \"x_last\": [",
                    c.b, c.x_lastlast, c.x_lastlast_bits, Exp2(c.x_lastlast),
                    c.x_lastlast_gold, c.x_lastlast_sim, c.x_lastlast_rel);
        for (uint32_t cc = 0; cc < k; ++cc) std::printf("%s%.9g", cc ? ", " : "", c.x_last[cc]);
        std::printf("], \"R_nn\": %.9g, \"R_nn_bits\": \"0x%08x\", \"invR_nn\": %.9g, "
                    "\"R_diag_absmin\": %.9g, \"C_n\": [",
                    c.R_nn, c.R_nn_bits, c.invR_nn, c.R_diag_absmin);
        for (uint32_t cc = 0; cc < k; ++cc) std::printf("%s%.9g", cc ? ", " : "", c.C_n[cc]);
        std::printf("], \"C_lastlast\": %.9g, \"C_lastlast_bits\": \"0x%08x\", \"xj_n\": [",
                    c.C_lastlast, c.C_lastlast_bits);
        for (uint32_t cc = 0; cc < k; ++cc) std::printf("%s%.9g", cc ? ", " : "", c.xj_n[cc]);
        std::printf("], \"delta_max\": %.9g, \"Rcol_norm\": %.9g, "
                    "\"vhat_n\": %.9g, \"vhat_n_bits\": \"0x%08x\", \"vhat_n_exp2\": %d, "
                    "\"nv_last\": %.9g, \"vtv_last\": %.9g, "
                    "\"B_last_row_norm\": %.9g, \"B_last_row_inf\": %.9g}%s\n",
                    c.delta_max, c.Rcol_norm, c.vhat_n, c.vhat_n_bits, Exp2(c.vhat_n),
                    c.nv_last, c.vtv_last, c.B_last_row_norm, c.B_last_row_inf,
                    (bi + 1 < cds.size()) ? "," : "");
    }
    std::printf("  ]\n}\n");
    return 0;
}
