// VP-305 / node n05-pivot-static
// ---------------------------------------------------------------------------
// 目的：在**合成病态矩阵**上判定 W17 的列主元（V73, xGEQP3 式）能否改变
//       QR 后 RHS 矩阵 C 的最后一列 C[n-1][k-1]，并降低其误差。
//
// 三方对照（全部纯本地，零平台额度）：
//   A) nopivot      : 逐行照抄 instances/VP-206/evidence/replica.cpp 的 ReplicateKernel
//                     （tsum_add 补偿、归一化 Householder、列主序 stride mp、按列回代）
//   B) pivot_v73    : 在 A 的 QR 每步加入 W17-V73 的列主元
//                     （剩余列 [j,n) 中按 [j,m) 平方和选最大 → 整列交换 → perm[j]=pj
//                       → 回代后 x[perm[j]] = x_perm[j]，完全照抄 V73 的 perm 写法）
//   C) pivot_correct: 同一选列规则，但用 LAPACK 式 perm 追踪（交换列时交换 perm），
//                     用于区分"列主元算法本身的效果"与"V73 perm 实现的潜在缺陷"
//
// f64 参考：cpu_sim / replica 的 HouseholderLstsq64（行主序），同三模式；
//   x_gold = f64 nopivot 解（与 harness golden 同算法）。
//
// 生成器：MakeMatrix 同款 A = Q1·diag(s)·Q2^T（Gram-Schmidt 造 Q），再加列缩放/置换。
//   固定种子，矩阵以 f32 落盘（--matdir），供他人重跑。
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -o pivot_static pivot_static.cpp
// Run:   ./pivot_static --m=128 --n=64 --k=4 --seed=20261019 --matdir=<dir> --jsonout=<file>
//        [--dumpgroup=<group id> --dumpdir=<dir>]  # 导出 VP-206 replica 兼容 dump 做逐位对拍
// ---------------------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace {

// ---------------- 确定性伪随机（与 cpu_sim 同款 xorshift64） ----------------
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
    double sym() { return 2.0 * unit() - 1.0; }
};

// 与 cannjudge/lstsq/local/cpu_sim/cpu_sim_main.cpp:118 MakeMatrix 同算法。
// A = Q1 * diag(s) * Q2^T, s_c = 10^{-log10(cond)*c/(n-1)}（列范数单调递减）。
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

std::vector<float> ToF32(const std::vector<double>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = (float)v[i];
    return o;
}

// f32 列范数（与 kernel 同口径：元素平方的 f64 累加后开方，仅用于描述矩阵）
double ColNorm32(const std::vector<float>& A, uint32_t m, uint32_t n, uint32_t c) {
    double ss = 0.0;
    for (uint32_t i = 0; i < m; ++i) {
        const double v = (double)A[(size_t)i * n + c];
        ss += v * v;
    }
    return std::sqrt(ss);
}

// 按列缩放到给定目标范数（f64 归一化后转 f32；f32 列范数会落在 target*(1±1e-7)）
void ScaleColsToTarget(std::vector<double>& A, uint32_t m, uint32_t n, const std::vector<double>& target) {
    for (uint32_t c = 0; c < n; ++c) {
        double ss = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            const double v = A[(size_t)i * n + c];
            ss += v * v;
        }
        const double nrm = std::sqrt(ss);
        const double f = (nrm > 0.0) ? target[c] / nrm : 1.0;
        for (uint32_t i = 0; i < m; ++i) A[(size_t)i * n + c] *= f;
    }
}

// ---------------- f32 kernel 复刻（VP-206 replica 的算术顺序） ----------------
inline void TsumAdd(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}
inline uint32_t AlignUp8(uint32_t x) { return (x + 7u) & ~7u; }

enum PivotMode { kNone = 0, kV73 = 1, kCorrect = 2 };

struct F32Out {
    std::vector<float> AT;   // col-major, stride mp: AT[j*mp+i] = R[i][j] (i<=j) / 反射子
    std::vector<float> BT;   // col-major, stride mp: BT[c*mp+i] = C[i][c]
    std::vector<float> x;    // row-major n*k（已按各自 perm 反置换）
    std::vector<uint32_t> perm_v73;   // V73: perm[j] = 第 j 步选中的当前列索引 pj
    std::vector<uint32_t> perm_orig;  // 正确追踪：perm_orig[j] = 原始列号
    uint32_t nswap = 0;
    uint32_t bad_r = 0;      // R 对角为 0 的步数（防 nan 哨兵）
};

F32Out RunF32(const std::vector<float>& A, const std::vector<float>& B,
              uint32_t m, uint32_t n, uint32_t k, PivotMode mode) {
    const uint32_t mp = AlignUp8(m);
    F32Out out;
    out.AT.assign((size_t)n * mp, 0.0f);
    out.BT.assign((size_t)k * mp, 0.0f);
    out.perm_v73.resize(n);
    out.perm_orig.resize(n);
    for (uint32_t i = 0; i < n; ++i) out.perm_v73[i] = out.perm_orig[i] = i;

    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) out.AT[(size_t)j * mp + i] = A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) out.BT[(size_t)c * mp + i] = B[(size_t)i * k + c];
    }

    std::vector<float> V(mp, 0.0f);
    for (uint32_t j = 0; j < n; ++j) {
        const uint64_t colJ = (uint64_t)j * mp;

        // --- 3p) 列主元选择（V73 原文：剩余列 [j,n) 中 [j,m) 平方和最大者，tsum_add 累加）---
        if (mode != kNone) {
            uint32_t pj = j;
            float best = -1.0f;
            for (uint32_t c = j; c < n; ++c) {
                const uint64_t colP = (uint64_t)c * mp;
                float ss = 0.0f, ssC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(ss, ssC, out.AT[colP + i] * out.AT[colP + i]);
                const float nc = ss + ssC;
                if (nc > best) { best = nc; pj = c; }
            }
            out.perm_v73[j] = pj;
            if (pj != j) {
                ++out.nswap;
                const uint64_t colP = (uint64_t)pj * mp;
                for (uint32_t i = 0; i < mp; ++i) std::swap(out.AT[colJ + i], out.AT[colP + i]);
                std::swap(out.perm_orig[j], out.perm_orig[pj]);
            }
        }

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

            for (uint32_t c = j + 1; c < n; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.AT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i)
                    out.AT[colC + i] = out.AT[colC + i] - V[i] * w;
            }
            for (uint32_t c = 0; c < k; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.BT[colC + i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i)
                    out.BT[colC + i] = out.BT[colC + i] - V[i] * w;
            }
        }
        out.AT[colJ + j] = alpha;
    }

    // 4) 按列回代，右到左（与 kernel 相同的运算顺序）
    out.x.assign((size_t)n * k, 0.0f);
    std::vector<float> X(mp, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < mp; ++i) X[i] = out.BT[(size_t)c * mp + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const uint64_t colR = (uint64_t)jj * mp;
            const float diag = out.AT[colR + (uint32_t)jj];
            if (diag == 0.0f) { ++out.bad_r; }
            const float xj = X[(uint32_t)jj] / diag;
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i)
                X[i] = X[i] - out.AT[colR + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t dst = i;
            if (mode == kV73) dst = out.perm_v73[i] % n;
            else if (mode == kCorrect) dst = out.perm_orig[i];
            out.x[(size_t)dst * k + c] = X[i];
        }
    }
    return out;
}

// ---------------- f64 参考（cpu_sim HouseholderLstsq64 + 可选列主元） ----------------
struct F64Out {
    std::vector<double> C;   // row-major n*k = Q^T B（QR 后 RHS）
    std::vector<double> x;   // row-major n*k（已反置换）
    std::vector<uint32_t> perm_v73, perm_orig;
    uint32_t nswap = 0;
    double kRmax = 0.0, kRmin = 1e300;   // |R_ii| 对角比（cond 估计口径同 VP-201）
};

F64Out RunF64(std::vector<double> A, std::vector<double> B,
              uint32_t m, uint32_t n, uint32_t k, PivotMode mode) {
    F64Out out;
    out.perm_v73.resize(n);
    out.perm_orig.resize(n);
    for (uint32_t i = 0; i < n; ++i) out.perm_v73[i] = out.perm_orig[i] = i;

    for (uint32_t j = 0; j < n; ++j) {
        if (mode != kNone) {
            uint32_t pj = j;
            double best = -1.0;
            for (uint32_t c = j; c < n; ++c) {
                double ss = 0.0;
                for (uint32_t i = j; i < m; ++i) ss += A[(size_t)i * n + c] * A[(size_t)i * n + c];
                if (ss > best) { best = ss; pj = c; }
            }
            out.perm_v73[j] = pj;
            if (pj != j) {
                ++out.nswap;
                for (uint32_t i = 0; i < m; ++i) std::swap(A[(size_t)i * n + j], A[(size_t)i * n + pj]);
                std::swap(out.perm_orig[j], out.perm_orig[pj]);
            }
        }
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
        const double ad = std::fabs(alpha);
        if (ad > out.kRmax) out.kRmax = ad;
        if (ad < out.kRmin) out.kRmin = ad;
        A[(size_t)j * n + j] = alpha;
    }

    out.C.assign((size_t)n * k, 0.0);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t c = 0; c < k; ++c) out.C[(size_t)i * k + c] = B[(size_t)i * k + c];

    out.x.assign((size_t)n * k, 0.0);
    std::vector<double> X(n, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) X[i] = B[(size_t)i * k + c];
        for (int i = (int)n - 1; i >= 0; --i) {
            double s = X[(uint32_t)i];
            for (uint32_t j = (uint32_t)i + 1; j < n; ++j) s -= A[(size_t)i * n + j] * X[j];
            X[(uint32_t)i] = s / A[(size_t)i * n + (uint32_t)i];
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t dst = i;
            if (mode == kV73) dst = out.perm_v73[i] % n;
            else if (mode == kCorrect) dst = out.perm_orig[i];
            out.x[(size_t)dst * k + c] = X[i];
        }
    }
    return out;
}

double RelErr(double got, double want) {
    const double err = std::fabs(got - want);
    return (std::fabs(want) > 1e-30) ? err / std::fabs(want) : err;
}

bool IsPermutation(const std::vector<uint32_t>& p) {
    std::vector<char> seen(p.size(), 0);
    for (uint32_t v : p) {
        if (v >= p.size() || seen[v]) return false;
        seen[v] = 1;
    }
    return true;
}

struct SolStats {
    double worst_rel = 0.0;
    uint32_t bad = 0;   // 平台口径 |Δ| > 1e-4 + 1e-4|want|
    uint32_t nan = 0;
};

SolStats EvalSol(const std::vector<float>& x, const std::vector<double>& gold, uint32_t n, uint32_t k) {
    SolStats s;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t c = 0; c < k; ++c) {
            const size_t idx = (size_t)i * k + c;
            const double got = (double)x[idx];
            const double want = gold[idx];
            if (!std::isfinite(got)) { ++s.nan; continue; }
            s.worst_rel = std::max(s.worst_rel, RelErr(got, want));
            if (std::fabs(got - want) > 1e-4 + 1e-4 * std::fabs(want)) ++s.bad;
        }
    }
    return s;
}

struct GroupData {
    std::string id, desc;
    std::vector<float> A, B;      // row-major f32 (kernel 输入)
    std::vector<double> A64, B64; // f64 版（f32 值提升）
    std::vector<double> colnorm;  // f32 列范数
};

}  // namespace

int main(int argc, char** argv) {
    uint32_t m = 128, n = 64, k = 4;
    uint64_t seed = 20261019ull;
    std::string matdir, jsonout, dumpgroup, dumpdir;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s.rfind("--m=", 0) == 0) m = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--n=", 0) == 0) n = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--k=", 0) == 0) k = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--seed=", 0) == 0) seed = std::strtoull(s.c_str() + 7, nullptr, 10);
        else if (s.rfind("--matdir=", 0) == 0) matdir = s.c_str() + 9;
        else if (s.rfind("--jsonout=", 0) == 0) jsonout = s.c_str() + 10;
        else if (s.rfind("--dumpgroup=", 0) == 0) dumpgroup = s.c_str() + 12;
        else if (s.rfind("--dumpdir=", 0) == 0) dumpdir = s.c_str() + 10;
    }
    if (m < n || n < 2 || k < 1) {
        std::fprintf(stderr, "bad shape m=%u n=%u k=%u (need m>=n>=2, k>=1)\n", m, n, k);
        return 2;
    }

    std::vector<GroupData> groups;

    // ---------------- g0: 列范数严格递增（MakeMatrix 的镜像：s 反向，再显式列归一化） ----------------
    {
        GroupData g;
        g.id = "g0_colnorm_strict_increasing";
        g.desc = "A=Q1*diag(s)*Q2^T (cond=1e6) then columns scaled to target=10^{-3..+3} strictly increasing; "
                 "mirrors W17 MakeMatrix whose column norms are monotonically decreasing";
        Lcg rng(seed + 1000);
        std::vector<double> A;
        MakeMatrix(rng, m, n, 1e6, A);
        std::vector<double> target(n);
        for (uint32_t c = 0; c < n; ++c)
            target[c] = std::pow(10.0, -3.0 + 6.0 * (double)c / (double)(n - 1));
        ScaleColsToTarget(A, m, n, target);
        Lcg rngB(seed + 5000);
        std::vector<double> Bv((size_t)m * k);
        for (auto& v : Bv) v = rngB.sym();
        g.A = ToF32(A); g.B = ToF32(Bv);
        g.A64.resize(g.A.size()); g.B64.resize(g.B.size());
        for (size_t i = 0; i < g.A.size(); ++i) g.A64[i] = (double)g.A[i];
        for (size_t i = 0; i < g.B.size(); ++i) g.B64[i] = (double)g.B[i];
        g.colnorm.resize(n);
        for (uint32_t c = 0; c < n; ++c) g.colnorm[c] = ColNorm32(g.A, m, n, c);
        groups.push_back(std::move(g));
    }

    // ---------------- g1: 随机列缩放 1e-6..1e6（log-uniform，固定种子） ----------------
    {
        GroupData g;
        g.id = "g1_random_colscale_1e-6_1e6";
        g.desc = "A=Q1*diag(s)*Q2^T (cond=1e2), each column log-uniform scaled to 10^{U(-6,6)}; "
                 "column norms non-monotone";
        Lcg rng(seed + 2000);
        std::vector<double> A;
        MakeMatrix(rng, m, n, 1e2, A);
        Lcg rngS(seed + 7000);
        std::vector<double> target(n);
        for (uint32_t c = 0; c < n; ++c) target[c] = std::pow(10.0, -6.0 + 12.0 * rngS.unit());
        ScaleColsToTarget(A, m, n, target);
        Lcg rngB(seed + 5001);
        std::vector<double> Bv((size_t)m * k);
        for (auto& v : Bv) v = rngB.sym();
        g.A = ToF32(A); g.B = ToF32(Bv);
        g.A64.resize(g.A.size()); g.B64.resize(g.B.size());
        for (size_t i = 0; i < g.A.size(); ++i) g.A64[i] = (double)g.A[i];
        for (size_t i = 0; i < g.B.size(); ++i) g.B64[i] = (double)g.B[i];
        g.colnorm.resize(n);
        for (uint32_t c = 0; c < n; ++c) g.colnorm[c] = ColNorm32(g.A, m, n, c);
        groups.push_back(std::move(g));
    }

    // ---------------- g2: 近奇异 cond=1e8 + 列随机置换（列范数非单调） ----------------
    {
        GroupData g;
        g.id = "g2_near_singular_cond1e8_permuted";
        g.desc = "A=Q1*diag(s)*Q2^T with cond=1e8 (MakeMatrix criterion), then fixed-seed column permutation "
                 "so column norms are non-monotone while sigma ratio stays 1e8";
        Lcg rng(seed + 3000);
        std::vector<double> A;
        MakeMatrix(rng, m, n, 1e8, A);
        Lcg rngP(seed + 8000);
        std::vector<uint32_t> perm(n);
        for (uint32_t i = 0; i < n; ++i) perm[i] = i;
        for (uint32_t i = n - 1; i > 0; --i) {
            const uint32_t j = (uint32_t)(rngP.unit() * (double)(i + 1));
            if (j > i) continue;
            std::swap(perm[i], perm[j]);
        }
        std::vector<double> Ap((size_t)m * n);
        for (uint32_t i = 0; i < m; ++i)
            for (uint32_t c = 0; c < n; ++c) Ap[(size_t)i * n + c] = A[(size_t)i * n + perm[c]];
        Lcg rngB(seed + 5002);
        std::vector<double> Bv((size_t)m * k);
        for (auto& v : Bv) v = rngB.sym();
        g.A = ToF32(Ap); g.B = ToF32(Bv);
        g.A64.resize(g.A.size()); g.B64.resize(g.B.size());
        for (size_t i = 0; i < g.A.size(); ++i) g.A64[i] = (double)g.A[i];
        for (size_t i = 0; i < g.B.size(); ++i) g.B64[i] = (double)g.B[i];
        g.colnorm.resize(n);
        for (uint32_t c = 0; c < n; ++c) g.colnorm[c] = ColNorm32(g.A, m, n, c);
        groups.push_back(std::move(g));
    }

    // ---------------- 落盘矩阵（f32, row-major） ----------------
    if (!matdir.empty()) {
        for (const GroupData& g : groups) {
            const std::string dir = matdir + "/" + g.id;
            std::string cmd = "mkdir -p '" + dir + "'";
            if (std::system(cmd.c_str()) != 0) std::fprintf(stderr, "[warn] mkdir failed %s\n", dir.c_str());
            const std::string fa = dir + "/A.f32", fb = dir + "/B.f32";
            FILE* f = std::fopen(fa.c_str(), "wb");
            if (!f) { std::fprintf(stderr, "[err] cannot write %s\n", fa.c_str()); return 3; }
            std::fwrite(g.A.data(), sizeof(float), g.A.size(), f); std::fclose(f);
            f = std::fopen(fb.c_str(), "wb");
            if (!f) { std::fprintf(stderr, "[err] cannot write %s\n", fb.c_str()); return 3; }
            std::fwrite(g.B.data(), sizeof(float), g.B.size(), f); std::fclose(f);
            // 记录维度，便于离线重跑
            const std::string fm = dir + "/shape.txt";
            f = std::fopen(fm.c_str(), "w");
            if (f) { std::fprintf(f, "m=%u n=%u k=%u seed=%llu\n", m, n, k,
                                  (unsigned long long)seed); std::fclose(f); }
        }
    }

    // ---------------- 计算 ----------------
    struct Res {
        uint32_t nswap;
        uint32_t bad_r;
        bool perm_ok;
        double C_last;        // f32 C[n-1][k-1]
        double C_last_ref;    // f64 同算法 C[n-1][k-1]
        double C_last_rel;
        double x_last_row_rel;   // max_c RelErr(x[n-1][c]) —— K3 链条末端
        SolStats sol;
    };
    struct GroupRes {
        std::string id;
        double cond_est;
        std::vector<double> colnorm;
        bool strictly_increasing;
        Res np, v73, corr;
        bool v73_perm_equals_correct;
        bool v73_perm_is_permutation;
        std::vector<uint32_t> perm_v73_vec;
        uint32_t v73_perm_dups = 0;
    };
    std::vector<GroupRes> gres;

    for (const GroupData& g : groups) {
        GroupRes gr;
        gr.id = g.id;
        gr.colnorm = g.colnorm;
        gr.strictly_increasing = true;
        for (uint32_t c = 1; c < n; ++c)
            if (!(g.colnorm[c] > g.colnorm[c - 1])) gr.strictly_increasing = false;

        // f64 gold（harness 口径：无主元）
        F64Out gold = RunF64(g.A64, g.B64, m, n, k, kNone);
        gr.cond_est = (gold.kRmin > 0.0) ? (gold.kRmax / gold.kRmin) : 0.0;

        auto one = [&](PivotMode mode, const char* /*tag*/) {
            F32Out f = RunF32(g.A, g.B, m, n, k, mode);
            F64Out r = RunF64(g.A64, g.B64, m, n, k, mode);
            Res out;
            out.nswap = f.nswap;
            out.bad_r = f.bad_r;
            out.perm_ok = IsPermutation(f.perm_orig);
            const size_t cidx = (size_t)(n - 1) * k + (k - 1);
            out.C_last = (double)f.BT[(size_t)(k - 1) * AlignUp8(m) + (n - 1)];
            out.C_last_ref = r.C[cidx];
            out.C_last_rel = RelErr(out.C_last, out.C_last_ref);
            out.x_last_row_rel = 0.0;
            for (uint32_t c = 0; c < k; ++c) {
                const size_t idx = (size_t)(n - 1) * k + c;
                out.x_last_row_rel = std::max(out.x_last_row_rel, RelErr((double)f.x[idx], gold.x[idx]));
            }
            out.sol = EvalSol(f.x, gold.x, n, k);
            return out;
        };
        gr.np = one(kNone, "np");
        gr.v73 = one(kV73, "v73");
        gr.corr = one(kCorrect, "corr");

        // V73 perm 的合法性：v73 存的是"当前列索引"，正确置换需要追踪原始列号
        {
            F32Out f73 = RunF32(g.A, g.B, m, n, k, kV73);
            F32Out fc = RunF32(g.A, g.B, m, n, k, kCorrect);
            gr.v73_perm_is_permutation = IsPermutation(f73.perm_v73);
            gr.v73_perm_equals_correct = IsPermutation(f73.perm_v73) &&
                                         (f73.perm_v73 == fc.perm_orig);
            gr.perm_v73_vec = f73.perm_v73;
            {
                std::vector<char> seen(n, 0);
                for (uint32_t v : f73.perm_v73) {
                    if (v >= n || seen[v]) { ++gr.v73_perm_dups; continue; }
                    seen[v] = 1;
                }
            }
        }
        gres.push_back(std::move(gr));
    }

    // ---------------- 打印 ----------------
    std::printf("== VP-305 pivot_static (f32 kernel replica, m=%u n=%u k=%u seed=%llu) ==\n",
                m, n, k, (unsigned long long)seed);
    for (const GroupRes& g : gres) {
        std::printf("\n[group] %s\n", g.id.c_str());
        std::printf("  cond_est(|Rii|max/min, f64) = %.3e   colnorm_f32 [%.3e .. %.3e] strictly_increasing=%d\n",
                    g.cond_est, g.colnorm.front(), g.colnorm.back(), (int)g.strictly_increasing);
        std::printf("  nswap: nopivot=%u  v73=%u  correct=%u\n", g.np.nswap, g.v73.nswap, g.corr.nswap);
        std::printf("  C[n-1][k-1] f32 : nopivot=%.9e  v73=%.9e  correct=%.9e\n",
                    g.np.C_last, g.v73.C_last, g.corr.C_last);
        std::printf("  C[n-1][k-1] f64ref: nopivot=%.9e  v73=%.9e  correct=%.9e\n",
                    g.np.C_last_ref, g.v73.C_last_ref, g.corr.C_last_ref);
        std::printf("  C last rel err  : nopivot=%.3e  v73=%.3e  correct=%.3e\n",
                    g.np.C_last_rel, g.v73.C_last_rel, g.corr.C_last_rel);
        std::printf("  sol_worst_rel   : nopivot=%.3e  v73=%.3e  correct=%.3e\n",
                    g.np.sol.worst_rel, g.v73.sol.worst_rel, g.corr.sol.worst_rel);
        std::printf("  x[n-1][*]_rel   : nopivot=%.3e  v73=%.3e  correct=%.3e\n",
                    g.np.x_last_row_rel, g.v73.x_last_row_rel, g.corr.x_last_row_rel);
        std::printf("  bad_sol(1e-4+1e-4) : nopivot=%u  v73=%u  correct=%u ; nan: %u/%u/%u ; bad_r: %u/%u/%u\n",
                    g.np.sol.bad, g.v73.sol.bad, g.corr.sol.bad,
                    g.np.sol.nan, g.v73.sol.nan, g.corr.sol.nan,
                    g.np.bad_r, g.v73.bad_r, g.corr.bad_r);
        std::printf("  v73 perm: is_permutation=%d equals_correct=%d dup_slots=%u\n",
                    (int)g.v73_perm_is_permutation, (int)g.v73_perm_equals_correct, g.v73_perm_dups);
        std::printf("    head[0..7] =");
        for (uint32_t i = 0; i < 8 && i < n; ++i) std::printf(" %u", g.perm_v73_vec[i]);
        std::printf("   tail[%u..%u] =", n >= 8 ? n - 8 : 0, n - 1);
        for (uint32_t i = (n >= 8 ? n - 8 : 0); i < n; ++i) std::printf(" %u", g.perm_v73_vec[i]);
        std::printf("\n");
        const double relchg = RelErr(g.v73.C_last, g.np.C_last);
        const double relchg_c = RelErr(g.corr.C_last, g.np.C_last);
        std::printf("  |C_v73 - C_np|/|C_np| = %.3e ; |C_correct - C_np|/|C_np| = %.3e\n", relchg, relchg_c);
        const double imp = (g.v73.C_last_rel > 0.0) ? g.np.C_last_rel / g.v73.C_last_rel : 0.0;
        const double impc = (g.corr.C_last_rel > 0.0) ? g.np.C_last_rel / g.corr.C_last_rel : 0.0;
        std::printf("  C last improve factor (nopivot/pivot): v73=%.3fx  correct=%.3fx\n", imp, impc);
        const double simp = (g.v73.sol.worst_rel > 0.0) ? g.np.sol.worst_rel / g.v73.sol.worst_rel : 0.0;
        const double simpc = (g.corr.sol.worst_rel > 0.0) ? g.np.sol.worst_rel / g.corr.sol.worst_rel : 0.0;
        std::printf("  sol improve factor (nopivot/pivot): v73=%.3fx  correct=%.3fx\n", simp, simpc);
    }

    // ---------------- （可选）导出 VP-206 replica 兼容 dump，用于逐位对拍 ----------------
    if (!dumpdir.empty()) {
        size_t gi = 0;
        for (; gi < groups.size(); ++gi)
            if (groups[gi].id == dumpgroup) break;
        if (gi == groups.size()) {
            std::fprintf(stderr, "[err] unknown --dumpgroup=%s\n", dumpgroup.c_str());
            return 5;
        }
        const GroupData& gd = groups[gi];
        const uint32_t mp = AlignUp8(m);
        F64Out gold = RunF64(gd.A64, gd.B64, m, n, k, kNone);
        F32Out np = RunF32(gd.A, gd.B, m, n, k, kNone);
        std::string cmd = "mkdir -p '" + dumpdir + "'";
        if (std::system(cmd.c_str()) != 0) std::fprintf(stderr, "[warn] mkdir failed %s\n", dumpdir.c_str());
        auto wr = [&](const char* name, const void* p, size_t bytes) {
            const std::string path = dumpdir + "/" + name;
            FILE* fp = std::fopen(path.c_str(), "wb");
            if (!fp) { std::fprintf(stderr, "[err] write %s\n", path.c_str()); std::exit(6); }
            std::fwrite(p, 1, bytes, fp);
            std::fclose(fp);
        };
        wr("A.f32", gd.A.data(), gd.A.size() * sizeof(float));
        wr("B.f32", gd.B.data(), gd.B.size() * sizeof(float));
        wr("sol.f32", np.x.data(), np.x.size() * sizeof(float));
        std::vector<float> ws((size_t)2 * n * mp + (size_t)2 * k * mp, 0.0f);
        std::memcpy(ws.data(), np.AT.data(), np.AT.size() * sizeof(float));
        std::memcpy(ws.data() + (size_t)2 * n * mp, np.BT.data(), np.BT.size() * sizeof(float));
        wr("ws.f32", ws.data(), ws.size() * sizeof(float));
        wr("Xgold.f64", gold.x.data(), gold.x.size() * sizeof(double));
        std::vector<double> resv(k, 0.0);
        for (uint32_t c = 0; c < k; ++c) {
            double ss2 = 0.0;
            for (uint32_t i = n; i < m; ++i) {
                double r0 = gd.B64[(size_t)i * k + c];
                for (uint32_t j = 0; j < n; ++j) r0 -= gd.A64[(size_t)i * n + j] * gold.x[(size_t)j * k + c];
                ss2 += r0 * r0;
            }
            resv[c] = ss2;
        }
        wr("Rgold.f64", resv.data(), resv.size() * sizeof(double));
        std::printf("[dump] VP-206-compatible dump written to %s (group %s)\n",
                    dumpdir.c_str(), dumpgroup.c_str());
    }

    // ---------------- JSON ----------------
    if (!jsonout.empty()) {
        FILE* f = std::fopen(jsonout.c_str(), "w");
        if (!f) { std::fprintf(stderr, "[err] cannot write %s\n", jsonout.c_str()); return 4; }
        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"vp\": \"VP-305\",\n");
        std::fprintf(f, "  \"node_id\": \"n05-pivot-static\",\n");
        std::fprintf(f, "  \"parent\": \"n-qr-err\",\n");
        std::fprintf(f, "  \"shape\": {\"m\": %u, \"n\": %u, \"k\": %u},\n", m, n, k);
        std::fprintf(f, "  \"seed\": %llu,\n", (unsigned long long)seed);
        std::fprintf(f, "  \"f32_replica_source\": \"instances/VP-206/evidence/replica.cpp ReplicateKernel (VP-206 PASS: bit-exact vs CPU-sim)\",\n");
        std::fprintf(f, "  \"pivot_impl_source\": \"work/W17-V73-colpivot op_kernel/linalg_lstsq.cpp (xGEQP3-style, perm[j]=pj)\",\n");
        std::fprintf(f, "  \"x_gold_definition\": \"f64 Householder QR, no pivot (harness HouseholderLstsq64)\",\n");
        std::fprintf(f, "  \"groups\": [\n");
        for (size_t gi = 0; gi < gres.size(); ++gi) {
            const GroupRes& g = gres[gi];
            const GroupData& gd = groups[gi];
            std::fprintf(f, "    {\n");
            std::fprintf(f, "      \"id\": \"%s\",\n", g.id.c_str());
            std::fprintf(f, "      \"desc\": \"%s\",\n", gd.desc.c_str());
            std::fprintf(f, "      \"cond_est_Rdiag_f64\": %.17g,\n", g.cond_est);
            std::fprintf(f, "      \"colnorm_f32\": {\"min\": %.17g, \"max\": %.17g, \"strictly_increasing\": %s,\n        \"values\": [",
                         g.colnorm.front(), g.colnorm.back(), g.strictly_increasing ? "true" : "false");
            for (uint32_t c = 0; c < n; ++c) std::fprintf(f, "%s%.9g", c ? ", " : "", g.colnorm[c]);
            std::fprintf(f, "]},\n");
            auto pr = [&](const char* tag, const Res& r) {
                std::fprintf(f, "      \"%s\": {\"nswap\": %u, \"bad_r_diag\": %u, \"perm_is_permutation\": %s, "
                                "\"C_last_f32\": %.17g, \"C_last_f64ref\": %.17g, \"C_last_rel_err\": %.17g, "
                                "\"sol_worst_rel\": %.17g, \"x_last_row_rel\": %.17g, \"bad_sol\": %u, \"nan\": %u}",
                             tag, r.nswap, r.bad_r, r.perm_ok ? "true" : "false",
                             r.C_last, r.C_last_ref, r.C_last_rel,
                             r.sol.worst_rel, r.x_last_row_rel, r.sol.bad, r.sol.nan);
            };
            pr("nopivot", g.np); std::fprintf(f, ",\n");
            pr("pivot_v73", g.v73); std::fprintf(f, ",\n");
            pr("pivot_correct", g.corr); std::fprintf(f, ",\n");
            const double relchg = RelErr(g.v73.C_last, g.np.C_last);
            const double relchg_c = RelErr(g.corr.C_last, g.np.C_last);
            const double imp = (g.v73.C_last_rel > 0.0) ? g.np.C_last_rel / g.v73.C_last_rel : 0.0;
            const double impc = (g.corr.C_last_rel > 0.0) ? g.np.C_last_rel / g.corr.C_last_rel : 0.0;
            const double simp = (g.v73.sol.worst_rel > 0.0) ? g.np.sol.worst_rel / g.v73.sol.worst_rel : 0.0;
            const double simpc = (g.corr.sol.worst_rel > 0.0) ? g.np.sol.worst_rel / g.corr.sol.worst_rel : 0.0;
            std::fprintf(f, "      \"C_last_changed\": {\"v73_rel_change_vs_nopivot\": %.17g, \"correct_rel_change_vs_nopivot\": %.17g},\n",
                         relchg, relchg_c);
            std::fprintf(f, "      \"C_last_improve_factor\": {\"v73\": %.17g, \"correct\": %.17g},\n", imp, impc);
            std::fprintf(f, "      \"sol_improve_factor\": {\"v73\": %.17g, \"correct\": %.17g},\n", simp, simpc);
            std::fprintf(f, "      \"v73_perm_is_permutation\": %s,\n", g.v73_perm_is_permutation ? "true" : "false");
            std::fprintf(f, "      \"v73_perm_duplicate_slots\": %u,\n", g.v73_perm_dups);
            std::fprintf(f, "      \"v73_perm_head\": [");
            for (uint32_t i = 0; i < 8 && i < n; ++i) std::fprintf(f, "%s%u", i ? ", " : "", g.perm_v73_vec[i]);
            std::fprintf(f, "],\n      \"v73_perm_tail\": [");
            for (uint32_t i = (n >= 8 ? n - 8 : 0); i < n; ++i) std::fprintf(f, "%s%u", (i != (n >= 8 ? n - 8 : 0)) ? ", " : "", g.perm_v73_vec[i]);
            std::fprintf(f, "],\n");
            std::fprintf(f, "      \"v73_perm_equals_correct\": %s\n", g.v73_perm_equals_correct ? "true" : "false");
            std::fprintf(f, "    }%s\n", (gi + 1 < gres.size()) ? "," : "");
        }
        std::fprintf(f, "  ]\n}\n");
        std::fclose(f);
        std::printf("\n[json] wrote %s\n", jsonout.c_str());
    }
    return 0;
}
