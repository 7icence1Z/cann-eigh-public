// VP-307: step-by-step error injection locator for C[n-1][k-1].
// Reuses VP-206's replica arithmetic (tsum_add compensated sums + normalized-v_hat
// Householder, same loop/order as the kernel) but dumps the last RHS column after
// every Householder step j = 0..n-1, against three references computed in the SAME
// arithmetic sequence at higher precision:
//   * f64  (double storage, double arithmetic)
//   * f80  (long double storage/arithmetic)  -> truth for "is f64 good enough"
//   * harness f64 (unnormalized-v / beta form, VP-206 HouseholderLstsq64) -> algorithm
//     equivalence cross-check.
// Extra experiments:
//   * single-step injection : f64 everywhere except one step j done in f32 arithmetic
//   * single-step protection: f32 everywhere except one step j done in f64 arithmetic
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math dump_curve.cpp -o dump_curve
// Run:   ./dump_curve --dir=DIR --m=128 --n=64 --k=4 --out=curve.json --txt=curve.txt

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace {

uint32_t AlignUp8(uint32_t x) { return (x + 7u) & ~7u; }

inline void TsumAdd(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

struct StepInfo {
    double a0 = 0, nrm = 0, alpha = 0, v0 = 0, vtv = 0, nv = 0, invv = 0, Vj = 0;
    double dot_last = 0, w_last = 0, maxupd_last = 0;
    double vrest_frac = 0;   // sqrt(sum_{i>j} V_i^2), V normalized so this is the rest share
    double resid_err = 0;    // rows n..m-1 of the last column: ||f32-f64||/||col64||
    double d_upd_err = 0;    // error injected by THIS step into row j's update, /||col64||
    double coupling_bound = 0; // 2*|V_j|*resid_err_before: upper bound of residual-row coupling
    double c_n1 = 0, c_rowj = 0, c_norm = 0;
};

// ---------------- f32 Householder step, storage type STORE ----------------
// STORE=float  : bit-exact kernel replica step
// STORE=double : same f32 arithmetic, result widened (single-step injection probe)
template <typename STORE>
void StepF32(std::vector<STORE>& AT, std::vector<STORE>& BT,
             uint32_t j, uint32_t m, uint32_t n, uint32_t k, uint32_t mp,
             StepInfo& si, bool record) {
    const uint64_t colJ = (uint64_t)j * mp;
    const float a0 = (float)AT[colJ + j];
    si.a0 = a0;

    float ss = 0.0f, ssC = 0.0f;
    for (uint32_t i = j; i < m; ++i) {
        const float v = (float)AT[colJ + i];
        TsumAdd(ss, ssC, v * v);
    }
    const float nrm = std::sqrt(ss + ssC);
    const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
    const float v0 = a0 - alpha;

    float vtv = 0.0f, vtvC = 0.0f;
    TsumAdd(vtv, vtvC, v0 * v0);
    for (uint32_t i = j + 1; i < m; ++i) {
        const float v = (float)AT[colJ + i];
        TsumAdd(vtv, vtvC, v * v);
    }
    vtv += vtvC;
    si.nrm = nrm; si.alpha = alpha; si.v0 = v0; si.vtv = vtv;

    if (vtv > 0.0f) {
        const float nv = std::sqrt(vtv);
        const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
        si.nv = nv; si.invv = invv;
        std::vector<float> V(mp, 0.0f);
        V[j] = v0 * invv;
        for (uint32_t i = j + 1; i < m; ++i) V[i] = (float)AT[colJ + i] * invv;
        si.Vj = V[j];
        double vr = 0.0;
        for (uint32_t i = j + 1; i < m; ++i) vr += (double)V[i] * (double)V[i];
        si.vrest_frac = (nv > 0.0f) ? std::sqrt(vr) : 0.0;

        for (uint32_t c = j + 1; c < n; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            float w = 0.0f, wC = 0.0f;
            for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * (float)AT[colC + i]);
            w = 2.0f * (w + wC);
            for (uint32_t i = j; i < m; ++i)
                AT[colC + i] = (STORE)((float)AT[colC + i] - V[i] * w);
        }
        for (uint32_t c = 0; c < k; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            float w = 0.0f, wC = 0.0f;
            for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * (float)BT[colC + i]);
            w = 2.0f * (w + wC);
            float mx = 0.0f;
            for (uint32_t i = j; i < m; ++i) {
                const float upd = V[i] * w;
                if (std::fabs(upd) > mx) mx = std::fabs(upd);
                BT[colC + i] = (STORE)((float)BT[colC + i] - upd);
            }
            if (c == k - 1) { si.w_last = w; si.dot_last = 0.5 * w; si.maxupd_last = mx; }
        }
    }
    AT[colJ + j] = (STORE)alpha;
    if (record) {
        const uint64_t colB = (uint64_t)(k - 1) * mp;
        double s2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double v = (double)BT[colB + i];
            s2 += v * v;
        }
        si.c_norm = std::sqrt(s2);
        si.c_n1 = (double)BT[colB + (n - 1)];
        si.c_rowj = (double)BT[colB + j];
    }
}

// ---------------- high-precision step, storage STORE, arithmetic ACC ----------------
// STORE=double, ACC=double          : f64 reference (same normalized-v algorithm)
// STORE=long double, ACC=long double: truth reference
// STORE=float, ACC=double          : single-step protection probe
template <typename STORE, typename ACC>
void StepHi(std::vector<STORE>& AT, std::vector<STORE>& BT,
            uint32_t j, uint32_t m, uint32_t n, uint32_t k, uint32_t mp,
            StepInfo& si, bool record) {
    const uint64_t colJ = (uint64_t)j * mp;
    const ACC a0 = (ACC)AT[colJ + j];
    si.a0 = (double)a0;

    ACC ss = (ACC)0;
    for (uint32_t i = j; i < m; ++i) {
        const ACC v = (ACC)AT[colJ + i];
        ss += v * v;
    }
    const ACC nrm = std::sqrt(ss);
    const ACC alpha = (a0 >= (ACC)0) ? -nrm : nrm;
    const ACC v0 = a0 - alpha;
    ACC vtv = v0 * v0;
    for (uint32_t i = j + 1; i < m; ++i) {
        const ACC v = (ACC)AT[colJ + i];
        vtv += v * v;
    }
    si.nrm = (double)nrm; si.alpha = (double)alpha; si.v0 = (double)v0; si.vtv = (double)vtv;

    if (vtv > (ACC)0) {
        const ACC nv = std::sqrt(vtv);
        const ACC invv = (nv > (ACC)0) ? ((ACC)1 / nv) : (ACC)0;
        si.nv = (double)nv; si.invv = (double)invv;
        std::vector<ACC> V(mp, (ACC)0);
        V[j] = v0 * invv;
        for (uint32_t i = j + 1; i < m; ++i) V[i] = (ACC)AT[colJ + i] * invv;
        si.Vj = (double)V[j];
        double vr = 0.0;
        for (uint32_t i = j + 1; i < m; ++i) vr += (double)V[i] * (double)V[i];
        si.vrest_frac = (nv > (ACC)0) ? std::sqrt(vr) : 0.0;

        for (uint32_t c = j + 1; c < n; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            ACC w = (ACC)0;
            for (uint32_t i = j; i < m; ++i) w += V[i] * (ACC)AT[colC + i];
            w = (ACC)2 * w;
            for (uint32_t i = j; i < m; ++i)
                AT[colC + i] = (STORE)((ACC)AT[colC + i] - V[i] * w);
        }
        for (uint32_t c = 0; c < k; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            ACC w = (ACC)0;
            for (uint32_t i = j; i < m; ++i) w += V[i] * (ACC)BT[colC + i];
            w = (ACC)2 * w;
            ACC mx = (ACC)0;
            for (uint32_t i = j; i < m; ++i) {
                const ACC upd = V[i] * w;
                if (std::fabs((double)upd) > (double)mx) mx = std::fabs(upd);
                BT[colC + i] = (STORE)((ACC)BT[colC + i] - upd);
            }
            if (c == k - 1) { si.w_last = (double)w; si.dot_last = 0.5 * (double)w; si.maxupd_last = (double)mx; }
        }
    }
    AT[colJ + j] = (STORE)alpha;
    if (record) {
        const uint64_t colB = (uint64_t)(k - 1) * mp;
        ACC s2 = (ACC)0;
        for (uint32_t i = 0; i < n; ++i) {
            const ACC v = (ACC)BT[colB + i];
            s2 += v * v;
        }
        si.c_norm = (double)std::sqrt(s2);
        si.c_n1 = (double)BT[colB + (n - 1)];
        si.c_rowj = (double)BT[colB + j];
    }
}

// ---- runners (AT/BT taken by value so the caller's copy is untouched) ----
// hp_step  >= 0 : that step is done with f64 arithmetic (protection probe)
template <typename STORE>
std::vector<StepInfo> RunF32(std::vector<STORE> AT, std::vector<STORE> BT,
                             uint32_t m, uint32_t n, uint32_t k, uint32_t mp,
                             int hp_step, std::vector<STORE>* finalBT = nullptr,
                             std::vector<STORE>* finalAT = nullptr) {
    std::vector<StepInfo> steps(n);
    for (uint32_t j = 0; j < n; ++j) {
        if ((int)j == hp_step)
            StepHi<STORE, double>(AT, BT, j, m, n, k, mp, steps[j], true);
        else
            StepF32<STORE>(AT, BT, j, m, n, k, mp, steps[j], true);
    }
    if (finalBT) *finalBT = BT;
    if (finalAT) *finalAT = AT;
    return steps;
}

// inj_step >= 0 : that step is done with f32 arithmetic (injection probe)
template <typename STORE, typename ACC>
std::vector<StepInfo> RunHi(std::vector<STORE> AT, std::vector<STORE> BT,
                            uint32_t m, uint32_t n, uint32_t k, uint32_t mp,
                            int inj_step, std::vector<STORE>* finalBT = nullptr,
                            std::vector<STORE>* finalAT = nullptr) {
    std::vector<StepInfo> steps(n);
    for (uint32_t j = 0; j < n; ++j) {
        if ((int)j == inj_step)
            StepF32<STORE>(AT, BT, j, m, n, k, mp, steps[j], true);
        else
            StepHi<STORE, ACC>(AT, BT, j, m, n, k, mp, steps[j], true);
    }
    if (finalBT) *finalBT = BT;
    if (finalAT) *finalAT = AT;
    return steps;
}

// back substitution, f32, verbatim kernel order (to prove the f32 path still
// reproduces the CPU-sim solution bit-for-bit)
std::vector<float> BackSubF32(const std::vector<float>& AT, const std::vector<float>& BT,
                              uint32_t n, uint32_t k, uint32_t mp) {
    std::vector<float> x((size_t)n * k, 0.0f);
    std::vector<float> X(mp, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < mp; ++i) X[i] = BT[(size_t)c * mp + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const uint64_t colR = (uint64_t)jj * mp;
            const float xj = X[(uint32_t)jj] / AT[colR + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i)
                X[i] = X[i] - AT[colR + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) x[(size_t)i * k + c] = X[i];
    }
    return x;
}

bool ReadFile(const std::string& p, std::vector<unsigned char>& out) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "[read] cannot open %s\n", p.c_str()); return false; }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t)(sz > 0 ? sz : 0));
    if (sz > 0 && std::fread(out.data(), 1, (size_t)sz, f) != (size_t)sz) { std::fclose(f); return false; }
    std::fclose(f);
    return true;
}

template <typename T>
std::vector<T> ReadVec(const std::string& p) {
    std::vector<unsigned char> raw;
    if (!ReadFile(p, raw)) return {};
    std::vector<T> v(raw.size() / sizeof(T));
    std::memcpy(v.data(), raw.data(), v.size() * sizeof(T));
    return v;
}

struct RowErr { double e_abs = 0, e_rel = 0, e_colnorm = 0; };

double Med(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir, outp, txtp;
    uint32_t m = 0, n = 0, k = 0;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--dir=", 0) == 0) dir = s.c_str() + 6;
        else if (s.rfind("--m=", 0) == 0) m = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--n=", 0) == 0) n = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--k=", 0) == 0) k = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--out=", 0) == 0) outp = s.c_str() + 6;
        else if (s.rfind("--txt=", 0) == 0) txtp = s.c_str() + 6;
    }
    if (dir.empty() || !m || !n || !k) {
        std::fprintf(stderr, "usage: dump_curve --dir= --m= --n= --k= --out= --txt=\n");
        return 2;
    }
    const uint32_t mp = AlignUp8(m);

    std::vector<float> A = ReadVec<float>(dir + "/A.f32");
    std::vector<float> B = ReadVec<float>(dir + "/B.f32");
    std::vector<float> sol = ReadVec<float>(dir + "/sol.f32");
    if (A.size() != (size_t)m * n || B.size() != (size_t)m * k) {
        std::fprintf(stderr, "[read] bad input sizes %zu %zu\n", A.size(), B.size());
        return 3;
    }

    auto BuildAT = [&](auto zero) {
        using T = decltype(zero);
        std::vector<T> AT((size_t)n * mp, (T)0), BT((size_t)k * mp, (T)0);
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) AT[(size_t)j * mp + i] = (T)A[(size_t)i * n + j];
            for (uint32_t c = 0; c < k; ++c) BT[(size_t)c * mp + i] = (T)B[(size_t)i * k + c];
        }
        return std::make_pair(AT, BT);
    };

    auto [ATf, BTf] = BuildAT(0.0f);
    auto [ATd, BTd] = BuildAT(0.0);
    auto [ATld, BTld] = BuildAT((long double)0.0);

    // ---------- 0) f32 path fidelity: still bit-identical to the CPU-sim solution? ----------
    std::vector<float> BTf_saved = BTf;
    std::vector<float> ATf_final, BTf_final;
    std::vector<StepInfo> st32 = RunF32<float>(ATf, BTf, m, n, k, mp, -1, &BTf_final, &ATf_final);
    std::vector<float> xf = BackSubF32(ATf_final, BTf_final, n, k, mp);
    size_t bit_mis = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < xf.size() && i < sol.size(); ++i) {
        if (std::memcmp(&xf[i], &sol[i], sizeof(float)) != 0) ++bit_mis;
        max_abs = std::max(max_abs, std::fabs((double)xf[i] - (double)sol[i]));
    }

    // ---------- 1) references ----------
    std::vector<StepInfo> st64 = RunHi<double, double>(ATd, BTd, m, n, k, mp, -1);
    std::vector<StepInfo> stld = RunHi<long double, long double>(ATld, BTld, m, n, k, mp, -1);

    // ---------- 2) per-step error curves ----------
    std::vector<double> e_col(n), e_n1_cn(n), e_n1_rel(n), e_abs(n), e64_vs_ld(n);
    for (uint32_t j = 0; j < n; ++j) {
        double sq = 0.0;
        // need full-column diff, not just row n-1: rerun not needed, c_norm only.
        // Element-wise column diff is reconstructed from the two runs' recorded values
        // only for row n-1; the column L2 diff is obtained from the full runs below.
        (void)sq;
        e_abs[j] = std::fabs(st32[j].c_n1 - st64[j].c_n1);
        e_n1_cn[j] = (st64[j].c_norm > 0.0) ? (e_abs[j] / st64[j].c_norm) : 0.0;
        e_n1_rel[j] = (std::fabs(st64[j].c_n1) > 1e-30) ? (e_abs[j] / std::fabs(st64[j].c_n1)) : 0.0;
        e64_vs_ld[j] = std::fabs(st64[j].c_n1 - stld[j].c_n1) /
                       (stld[j].c_norm > 0.0 ? stld[j].c_norm : 1.0);
    }

    // Full-column L2 diff per step: re-run both paths and snapshot columns each step.
    // (cheap: only k-1 column, n values)
    auto colCurve = [&](auto runFn) {
        std::vector<double> out(n);
        // runFn returns the column snapshot after each step
        return out;
    };
    (void)colCurve;

    // Element-wise final-row analysis + full column L2 per step, done by an explicit
    // two-track loop (f32 / f64) that copies the last column after every step.
    std::vector<std::vector<double>> col32(n, std::vector<double>(mp, 0.0));
    std::vector<std::vector<double>> col64(n, std::vector<double>(mp, 0.0));
    {
        std::vector<float> AT = BuildAT(0.0f).first, BT = BTf_saved;
        std::vector<double> ATd2 = BuildAT(0.0).first, BTd2 = BuildAT(0.0).second;
        for (uint32_t j = 0; j < n; ++j) {
            StepInfo a, b;
            StepF32<float>(AT, BT, j, m, n, k, mp, a, true);
            StepHi<double, double>(ATd2, BTd2, j, m, n, k, mp, b, true);
            for (uint32_t i = 0; i < mp; ++i) {
                col32[j][i] = (double)BT[(size_t)(k - 1) * mp + i];
                col64[j][i] = (double)BTd2[(size_t)(k - 1) * mp + i];
            }
        }
    }
    for (uint32_t j = 0; j < n; ++j) {
        double sd = 0.0, sn = 0.0, sr = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double d = col32[j][i] - col64[j][i];
            sd += d * d;
            sn += col64[j][i] * col64[j][i];
        }
        for (uint32_t i = n; i < mp; ++i) {
            const double d = col32[j][i] - col64[j][i];
            sr += d * d;
        }
        e_col[j] = (sn > 0.0) ? std::sqrt(sd / sn) : 0.0;
        st32[j].resid_err = (sn > 0.0) ? std::sqrt(sr / sn) : 0.0;
        const double cn = (sn > 0.0) ? std::sqrt(sn) : 1.0;
        const double e_rowj_now = col32[j][j] - col64[j][j];
        const double e_rowj_prev = (j > 0) ? (col32[j - 1][j] - col64[j - 1][j]) : 0.0;
        st32[j].d_upd_err = (e_rowj_now - e_rowj_prev) / cn;
        const double resid_before = (j > 0) ? st32[j - 1].resid_err : 0.0;
        st32[j].coupling_bound = 2.0 * std::fabs(st32[j].Vj) * resid_before;
    }

    // ---------- 3) jump detection ----------
    std::vector<double> dcol(n, 0.0);
    double prev = 0.0;
    for (uint32_t j = 0; j < n; ++j) { dcol[j] = e_col[j] - prev; prev = e_col[j]; }
    std::vector<double> adcol(n);
    for (uint32_t j = 0; j < n; ++j) adcol[j] = std::fabs(dcol[j]);
    const double med_step = Med(adcol);
    std::vector<uint32_t> order(n);
    for (uint32_t j = 0; j < n; ++j) order[j] = j;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return adcol[a] > adcol[b]; });
    const uint32_t jstar = order[0];
    const double jump_ratio = (med_step > 0.0) ? (adcol[jstar] / med_step) : 0.0;

    // ---------- 4) single-step injection (f64 everywhere, step j in f32) ----------
    std::vector<double> inj(n, 0.0);   // final C[n-1] deviation from pure f64, / final col norm
    {
        std::vector<double> ATd0 = BuildAT(0.0).first, BTd0 = BuildAT(0.0).second;
        std::vector<double> finalBT;
        std::vector<StepInfo> pure = RunHi<double, double>(ATd0, BTd0, m, n, k, mp, -1, &finalBT);
        const double pure_v = finalBT[(size_t)(k - 1) * mp + (n - 1)];
        double cn = 0.0;
        for (uint32_t i = 0; i < n; ++i) { const double v = finalBT[(size_t)(k - 1) * mp + i]; cn += v * v; }
        cn = std::sqrt(cn);
        for (uint32_t j = 0; j < n; ++j) {
            std::vector<double> fb;
            RunHi<double, double>(ATd0, BTd0, m, n, k, mp, (int)j, &fb);
            inj[j] = std::fabs(fb[(size_t)(k - 1) * mp + (n - 1)] - pure_v) / cn;
        }
        (void)pure;
    }

    // ---------- 5) single-step protection (f32 everywhere, step j in f64) ----------
    std::vector<double> prot(n, 0.0), prot_base_probe(1, 0.0);
    {
        std::vector<float> ATf0 = BuildAT(0.0f).first, BTf0 = BuildAT(0.0f).second;
        std::vector<float> finalBT;
        RunF32<float>(ATf0, BTf0, m, n, k, mp, -1, &finalBT);
        const double base_v = finalBT[(size_t)(k - 1) * mp + (n - 1)];
        // f64 truth value at the same slot
        std::vector<double> ATd0 = BuildAT(0.0).first, BTd0 = BuildAT(0.0).second, fb64;
        RunHi<double, double>(ATd0, BTd0, m, n, k, mp, -1, &fb64);
        const double truth_v = fb64[(size_t)(k - 1) * mp + (n - 1)];
        double cn = 0.0;
        for (uint32_t i = 0; i < n; ++i) { const double v = fb64[(size_t)(k - 1) * mp + i]; cn += v * v; }
        cn = std::sqrt(cn);
        prot_base_probe[0] = std::fabs(base_v - truth_v) / cn;
        for (uint32_t j = 0; j < n; ++j) {
            std::vector<float> fb;
            RunF32<float>(ATf0, BTf0, m, n, k, mp, (int)j, &fb);
            prot[j] = std::fabs((double)fb[(size_t)(k - 1) * mp + (n - 1)] - truth_v) / cn;
        }
    }

    // ---------- 6) harness-style f64 cross-check (unnormalized v, beta form) ----------
    // Verbatim VP-206 HouseholderLstsq64, C only, to show the f64 reference here is the
    // same algorithm up to rounding.
    double harness_diff_n1 = 0.0, harness_coldiff = 0.0;
    {
        std::vector<double> A2((size_t)m * n), B2((size_t)m * k);
        for (size_t i = 0; i < A2.size(); ++i) A2[i] = (double)A[i];
        for (size_t i = 0; i < B2.size(); ++i) B2[i] = (double)B[i];
        for (uint32_t j = 0; j < n; ++j) {
            double ss = 0.0;
            for (uint32_t i = j; i < m; ++i) ss += A2[(size_t)i * n + j] * A2[(size_t)i * n + j];
            const double nrm = std::sqrt(ss);
            if (nrm == 0.0) continue;
            const double a0 = A2[(size_t)j * n + j];
            const double alpha = (a0 >= 0.0) ? -nrm : nrm;
            const double v0 = a0 - alpha;
            double vtv = v0 * v0;
            for (uint32_t i = j + 1; i < m; ++i) vtv += A2[(size_t)i * n + j] * A2[(size_t)i * n + j];
            if (vtv <= 0.0) continue;
            const double beta = 2.0 / vtv;
            for (uint32_t c = j + 1; c < n; ++c) {
                double w = v0 * A2[(size_t)j * n + c];
                for (uint32_t i = j + 1; i < m; ++i) w += A2[(size_t)i * n + j] * A2[(size_t)i * n + c];
                w *= beta;
                A2[(size_t)j * n + c] -= v0 * w;
                for (uint32_t i = j + 1; i < m; ++i) A2[(size_t)i * n + c] -= A2[(size_t)i * n + j] * w;
            }
            for (uint32_t c = 0; c < k; ++c) {
                double w = v0 * B2[(size_t)j * k + c];
                for (uint32_t i = j + 1; i < m; ++i) w += A2[(size_t)i * n + j] * B2[(size_t)i * k + c];
                w *= beta;
                B2[(size_t)j * k + c] -= v0 * w;
                for (uint32_t i = j + 1; i < m; ++i) B2[(size_t)i * k + c] -= A2[(size_t)i * n + j] * w;
            }
            A2[(size_t)j * n + j] = alpha;
        }
        std::vector<double> ATd0 = BuildAT(0.0).first, BTd0 = BuildAT(0.0).second, fb;
        RunHi<double, double>(ATd0, BTd0, m, n, k, mp, -1, &fb);
        double cn = 0.0;
        for (uint32_t i = 0; i < n; ++i) { const double v = fb[(size_t)(k - 1) * mp + i]; cn += v * v; }
        cn = std::sqrt(cn);
        harness_diff_n1 = std::fabs(B2[(size_t)(n - 1) * k + (k - 1)] - fb[(size_t)(k - 1) * mp + (n - 1)]) / cn;
        for (uint32_t i = 0; i < n; ++i)
            harness_coldiff = std::max(harness_coldiff,
                std::fabs(B2[(size_t)i * k + (k - 1)] - fb[(size_t)(k - 1) * mp + i]) / cn);
    }

    // ---------- 7) final row-wise error map (each row j is frozen after step j) ----------
    std::vector<RowErr> rows(n);
    {
        std::vector<double> ATd0 = BuildAT(0.0).first, BTd0 = BuildAT(0.0).second, fb;
        RunHi<double, double>(ATd0, BTd0, m, n, k, mp, -1, &fb);
        double cn = 0.0;
        for (uint32_t i = 0; i < n; ++i) { const double v = fb[(size_t)(k - 1) * mp + i]; cn += v * v; }
        cn = std::sqrt(cn);
        for (uint32_t i = 0; i < n; ++i) {
            const double a = (double)BTf_final[(size_t)(k - 1) * mp + i];
            const double b = fb[(size_t)(k - 1) * mp + i];
            rows[i].e_abs = std::fabs(a - b);
            rows[i].e_colnorm = rows[i].e_abs / cn;
            rows[i].e_rel = (std::fabs(b) > 1e-30) ? (rows[i].e_abs / std::fabs(b)) : 0.0;
        }
    }

    // ---------- 8) JSON ----------
    if (!outp.empty()) {
        FILE* f = std::fopen(outp.c_str(), "w");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", outp.c_str()); return 4; }
        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"shape\": {\"m\": %u, \"n\": %u, \"k\": %u, \"mp\": %u, \"dir\": \"%s\"},\n",
                     m, n, k, mp, dir.c_str());
        std::fprintf(f, "  \"f32_fidelity\": {\"bit_mismatch_x\": %zu, \"max_abs_x\": %.17g, \"sol_elems\": %zu},\n",
                     bit_mis, max_abs, sol.size());
        std::fprintf(f, "  \"reference_checks\": {\"f64_vs_f80_n1_colnorm\": %.17g, \"harness_f64_vs_normalized_f64_n1_colnorm\": %.17g, \"harness_f64_vs_normalized_f64_colmax_colnorm\": %.17g},\n",
                     (n > 0 ? e64_vs_ld[n - 1] : 0.0), harness_diff_n1, harness_coldiff);
        std::fprintf(f, "  \"max_jump\": {\"j_star\": %u, \"metric\": \"e_colnorm\", \"delta\": %.17g, \"e_before\": %.17g, \"e_after\": %.17g, \"median_abs_delta\": %.17g, \"ratio_to_median\": %.17g, \"e_colnorm_at_jstar\": %.17g},\n",
                     jstar, dcol[jstar], (jstar > 0 ? e_col[jstar - 1] : 0.0), e_col[jstar],
                     med_step, jump_ratio, e_col[jstar]);
        std::fprintf(f, "  \"final_last_elem\": {\"c32_n1\": %.17g, \"c64_n1\": %.17g, \"c80_n1\": %.17g, \"e_abs_vs_f64\": %.17g, \"e_rel_vs_f64\": %.17g, \"e_colnorm_vs_f64\": %.17g, \"final_col_norm_f64\": %.17g},\n",
                     st32[n - 1].c_n1, st64[n - 1].c_n1, stld[n - 1].c_n1,
                     e_abs[n - 1], e_n1_rel[n - 1], e_n1_cn[n - 1], st64[n - 1].c_norm);
        std::fprintf(f, "  \"steps\": [\n");
        for (uint32_t j = 0; j < n; ++j) {
            std::fprintf(f,
                "    {\"j\": %u, \"e_colnorm\": %.12g, \"delta_e_colnorm\": %.12g,"
                " \"e_n1_colnorm\": %.12g, \"e_n1_rel\": %.12g, \"e_abs_n1\": %.12g,"
                " \"c32_n1\": %.12g, \"c64_n1\": %.12g, \"c32_norm\": %.12g, \"c64_norm\": %.12g,"
                " \"e64_vs_f80_n1\": %.12g,"
                " \"f32_nrm\": %.12g, \"f64_nrm\": %.12g, \"f32_v0\": %.12g, \"f32_nv\": %.12g,"
                " \"f32_invv\": %.12g, \"f32_Vj\": %.12g, \"f64_v0\": %.12g, \"f64_nv\": %.12g,"
                " \"f64_Vj\": %.12g, \"f64_vrest_frac\": %.12g, "
                " \"f32_w_last\": %.12g, \"f64_w_last\": %.12g,"
                " \"f32_dot_last\": %.12g, \"f32_maxupd_last\": %.12g, \"w_over_colnorm\": %.12g,"
                " \"vrest_frac\": %.12g, \"resid_err\": %.12g,"
                " \"d_upd_err\": %.12g, \"coupling_bound\": %.12g,"
                " \"f32_c_rowj\": %.12g, \"f64_c_rowj\": %.12g}%s\n",
                j, e_col[j], dcol[j], e_n1_cn[j], e_n1_rel[j], e_abs[j],
                st32[j].c_n1, st64[j].c_n1, st32[j].c_norm, st64[j].c_norm,
                e64_vs_ld[j],
                st32[j].nrm, st64[j].nrm, st32[j].v0, st32[j].nv,
                st32[j].invv, st32[j].Vj, st64[j].v0, st64[j].nv,
                st64[j].Vj, st64[j].vrest_frac,
                st32[j].w_last, st64[j].w_last,
                st32[j].dot_last, st32[j].maxupd_last,
                (st32[j].c_norm > 0.0 ? st32[j].w_last / st32[j].c_norm : 0.0),
                st32[j].vrest_frac, st32[j].resid_err,
                st32[j].d_upd_err, st32[j].coupling_bound,
                st32[j].c_rowj, st64[j].c_rowj,
                (j + 1 == n) ? "" : ",");
        }
        std::fprintf(f, "  ],\n");
        std::fprintf(f, "  \"top_jumps\": [");
        for (int t = 0; t < 5; ++t) {
            const uint32_t j = order[t];
            std::fprintf(f, "%s{\"j\": %u, \"delta\": %.12g, \"e_colnorm\": %.12g}",
                         t ? ", " : "", j, dcol[j], e_col[j]);
        }
        std::fprintf(f, "],\n");
        std::fprintf(f, "  \"single_step_injection\": [");
        for (uint32_t j = 0; j < n; ++j)
            std::fprintf(f, "%s{\"j\": %u, \"e_n1_colnorm\": %.12g}", j ? ", " : "", j, inj[j]);
        std::fprintf(f, "],\n");
        std::fprintf(f, "  \"single_step_protection\": {\"baseline_e_n1_colnorm\": %.12g, \"steps\": [", prot_base_probe[0]);
        for (uint32_t j = 0; j < n; ++j)
            std::fprintf(f, "%s{\"j\": %u, \"e_n1_colnorm\": %.12g}", j ? ", " : "", j, prot[j]);
        std::fprintf(f, "]},\n");
        std::fprintf(f, "  \"final_row_errors\": [");
        for (uint32_t i = 0; i < n; ++i)
            std::fprintf(f, "%s{\"row\": %u, \"e_abs\": %.12g, \"e_rel\": %.12g, \"e_colnorm\": %.12g}",
                         i ? ", " : "", i, rows[i].e_abs, rows[i].e_rel, rows[i].e_colnorm);
        std::fprintf(f, "]\n}\n");
        std::fclose(f);
    }

    // ---------- 9) human-readable summary ----------
    FILE* t = txtp.empty() ? stdout : std::fopen(txtp.c_str(), "w");
    if (!t) return 4;
    std::fprintf(t, "== shape m=%u n=%u k=%u mp=%u dir=%s\n", m, n, k, mp, dir.c_str());
    std::fprintf(t, "[fidelity] f32 replica vs CPU-sim sol: bit_mismatch=%zu/%zu max_abs=%.3e\n",
                 bit_mis, sol.size(), max_abs);
    std::fprintf(t, "[ref] f64 vs f80 (last row, colnorm-normalized): max=%.3e ; harness-f64 vs normalized-f64 (col max): %.3e\n",
                 [&] { double mx = 0; for (uint32_t j = 0; j < n; ++j) mx = std::max(mx, e64_vs_ld[j]); return mx; }(),
                 harness_coldiff);
    std::fprintf(t, "[curve] j, e_colnorm, delta, e_n1_colnorm, e_n1_rel, |c64_n1|, f32_w, f64_w, w/colnorm\n");
    for (uint32_t j = 0; j < n; ++j) {
        std::fprintf(t, "  %3u  %.4e  %+.3e  %.4e  %.4e  %.4e  %+.4e  %+.4e  %+.3e  %.3e  %.3e  %+.3e  %.3e\n",
                     j, e_col[j], dcol[j], e_n1_cn[j], e_n1_rel[j], std::fabs(st64[j].c_n1),
                     st32[j].w_last, st64[j].w_last,
                     (st32[j].c_norm > 0.0 ? st32[j].w_last / st32[j].c_norm : 0.0),
                     st32[j].vrest_frac, st32[j].resid_err, st32[j].d_upd_err, st32[j].coupling_bound);
    }
    std::fprintf(t, "[jump] j*=%u delta=%+.3e e_before=%.3e e_after=%.3e ratio_to_median=%.2f\n",
                 jstar, dcol[jstar], (jstar > 0 ? e_col[jstar - 1] : 0.0), e_col[jstar], jump_ratio);
    std::fprintf(t, "[jump-top5]");
    for (int q = 0; q < 5; ++q) std::fprintf(t, " j=%u(%+.2e)", order[q], dcol[order[q]]);
    std::fprintf(t, "\n[final] C[n-1][k-1] f32=%.9e f64=%.9e f80=%.9e | e_abs=%.3e e_rel=%.3e e_colnorm=%.3e\n",
                 st32[n - 1].c_n1, st64[n - 1].c_n1, stld[n - 1].c_n1,
                 e_abs[n - 1], e_n1_rel[n - 1], e_n1_cn[n - 1]);
    std::fprintf(t, "[inject] single step j in f32 (rest f64), final C[n-1] deviation / colnorm:\n");
    for (uint32_t j = 0; j < n; ++j) std::fprintf(t, "  %3u %.4e\n", j, inj[j]);
    std::fprintf(t, "[protect] single step j in f64 (rest f32), final C[n-1] err / colnorm (baseline=%.4e):\n", prot_base_probe[0]);
    for (uint32_t j = 0; j < n; ++j) std::fprintf(t, "  %3u %.4e\n", j, prot[j]);
    std::fprintf(t, "[rows] final row errors (row j frozen after step j), top10 by e_colnorm:\n");
    {
        std::vector<uint32_t> ridx(n);
        for (uint32_t i = 0; i < n; ++i) ridx[i] = i;
        std::sort(ridx.begin(), ridx.end(), [&](uint32_t a, uint32_t b) { return rows[a].e_colnorm > rows[b].e_colnorm; });
        for (int q = 0; q < 10 && q < (int)n; ++q)
            std::fprintf(t, "  row=%u e_abs=%.3e e_colnorm=%.3e e_rel=%.3e\n",
                         ridx[q], rows[ridx[q]].e_abs, rows[ridx[q]].e_colnorm, rows[ridx[q]].e_rel);
    }
    if (t != stdout) std::fclose(t);
    return 0;
}
