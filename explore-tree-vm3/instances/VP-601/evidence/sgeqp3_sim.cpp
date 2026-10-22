// sgeqp3_sim.cpp —— VP-601：f32 逐步模拟器（K0 = V228 kernel 顺序 / K1 = LAPACK sgeqp3 顺序）
//
// 目的：在零额度下比较两条 f32 数值路径对 solution[n*k-1] 的影响。
//
//  ★ K0 = W20-V228-colscale-lastslot/op_kernel/linalg_lstsq.cpp 的逐步复刻：
//      A 列 inf-范数缩放 → tsum_add(TwoSum) 补偿 Householder（v 单位化, w=2(v^T x)）
//      → 按列 gaxpy 回代 → 反缩放 → 可选置 sol[n*k-1]=0
//  ★ K1 = LAPACK sgeqp3 的逐步复刻（列主元 QR + Businger-Golub 增量列范数）：
//      vn1/vn2 列 2-范数 → 每步选 vn1 最大列 → 交换列（记录 nswap/perm）
//      → SLARFG（beta/tau 形式）→ SLARF 应用到 A 右侧列 → 列范数更新
//      → 重放 reflectors（SORMQR 'L','T' 顺序：j 递增）应用到 B
//      → STRSM('L','U','N','N') 回代 → 逆 perm 写回
//
//  本地无 LAPACK 源码（/usr 无 liblapack、find 无 sgeqp3*），K1 按 LAPACK 3.x
//  SGEQP3/SGEQRF/SLARFG/SLARF/SORMQR/STRSM 的公开标准算法手写。
//
//  数据生成与 local/cpu_sim/cpu_sim_main.cpp 完全同构（Lcg xorshift64 + MakeMatrix
//  Gram-Schmidt 造 cond 可控 A），并先量化到 f32 再算（与 kernel 输入一致）。
//
// 用法：
//   g++ -O2 -std=c++17 sgeqp3_sim.cpp -o /tmp/vm3-VP-601-sgeqp3-sim
//   /tmp/vm3-VP-601-sgeqp3-sim [--cond=1000] [--json=out.json] [--small]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

namespace {

// ---------------- 与 harness 一致的确定性伪随机 ----------------
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
    double sym() { return 2.0 * unit() - 1.0; }
};

// ---------------- fp64 参考：Householder QR 最小二乘（同 cpu_sim_main.cpp）----------------
void HouseholderLstsq64(const std::vector<double>& Ain, const std::vector<double>& Bin,
                        uint32_t m, uint32_t n, uint32_t k,
                        std::vector<double>& X) {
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
}

// ---------------- fp64 造数据（同 cpu_sim_main.cpp 的 MakeMatrix）----------------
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

// ---------------- f32 工具 ----------------
// kernel 的无分支补偿累加（TwoSum / Knuth）
inline void tsum_add(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}
inline float nrm2_naive(const float* p, size_t cnt, size_t stride) {
    float ss = 0.0f;
    for (size_t i = 0; i < cnt; ++i) { const float v = p[i * stride]; ss += v * v; }
    return std::sqrt(ss);
}

// ============================ K0：V228 kernel 顺序 ============================
// A/B 行主序 (m*n / m*k)。sol 行主序 n*k。zeroLast=1 时复刻 kernel 的 sol[n*k-1]=0。
void K0_v228(const std::vector<float>& Ain, const std::vector<float>& Bin,
             uint32_t m, uint32_t n, uint32_t k, std::vector<float>& sol, int zeroLast) {
    // 0) A 每列 inf-范数
    std::vector<float> s((size_t)n, 0.0f);
    for (uint32_t j = 0; j < n; ++j)
        for (uint32_t i = 0; i < m; ++i) {
            float av = Ain[(size_t)i * n + j];
            if (av < 0.0f) av = -av;
            if (av > s[j]) s[j] = av;
        }
    // 1) 转置 + 列缩放（AT 列主序：AT[j*m+i]）
    std::vector<float> AT((size_t)n * m);
    for (uint32_t j = 0; j < n; ++j) {
        const float sj = s[j];
        const float inv = (sj > 1e-30f) ? (1.0f / sj) : 1e30f;
        for (uint32_t i = 0; i < m; ++i) AT[(size_t)j * m + i] = Ain[(size_t)i * n + j] * inv;
    }
    // 2) B 转置（BT 列主序：BT[c*m+i]）
    std::vector<float> BT((size_t)k * m);
    for (uint32_t c = 0; c < k; ++c)
        for (uint32_t i = 0; i < m; ++i) BT[(size_t)c * m + i] = Bin[(size_t)i * k + c];

    // 3) Householder QR（补偿累加 + v 单位化）
    std::vector<float> vhat((size_t)m);
    for (uint32_t j = 0; j < n; ++j) {
        float* colJ = &AT[(size_t)j * m];
        const float a0 = colJ[j];
        float ss = 0.0f, ssC = 0.0f;
        for (uint32_t i = j; i < m; ++i) { const float v = colJ[i]; tsum_add(ss, ssC, v * v); }
        const float nrm = std::sqrt(ss + ssC);
        const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
        const float v0 = a0 - alpha;
        float vtv = 0.0f, vtvC = 0.0f;
        tsum_add(vtv, vtvC, v0 * v0);
        for (uint32_t i = j + 1; i < m; ++i) { const float v = colJ[i]; tsum_add(vtv, vtvC, v * v); }
        vtv += vtvC;
        if (vtv > 0.0f) {
            const float nv = std::sqrt(vtv);
            const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
            vhat[j] = v0 * invv;
            for (uint32_t i = j + 1; i < m; ++i) vhat[i] = colJ[i] * invv;
            // 3a) A 右侧列
            for (uint32_t c = j + 1; c < n; ++c) {
                float* colC = &AT[(size_t)c * m];
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) tsum_add(w, wC, vhat[i] * colC[i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i) colC[i] = colC[i] - vhat[i] * w;
            }
            // 3b) B 全部列
            for (uint32_t c = 0; c < k; ++c) {
                float* colC = &BT[(size_t)c * m];
                float w = 0.0f, wC = 0.0f;
                for (uint32_t i = j; i < m; ++i) tsum_add(w, wC, vhat[i] * colC[i]);
                w = 2.0f * (w + wC);
                for (uint32_t i = j; i < m; ++i) colC[i] = colC[i] - vhat[i] * w;
            }
        }
        colJ[j] = alpha;  // 3c) 对角写 alpha
    }

    // 4) 回代（按列，右到左 gaxpy）+ 反缩放
    sol.assign((size_t)n * k, 0.0f);
    std::vector<float> x((size_t)m);
    for (uint32_t c = 0; c < k; ++c) {
        std::memcpy(x.data(), &BT[(size_t)c * m], sizeof(float) * m);
        for (int jj = (int)n - 1; jj >= 0; --jj) {
            const float* colR = &AT[(size_t)jj * m];
            const float djj = colR[jj];
            const float xj = (djj != 0.0f) ? (x[jj] / djj) : 0.0f;
            x[jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i) x[i] = x[i] - colR[i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const float si = s[i];
            const float invS = (si > 1e-30f) ? (1.0f / si) : 1e30f;
            sol[(size_t)i * k + c] = x[i] * invS;
        }
    }
    if (zeroLast) sol[(size_t)n * k - 1] = 0.0f;
}

// ============================ K1：LAPACK sgeqp3 顺序 ============================
struct K1Info { int nswap = 0; std::vector<int> perm; };

void K1_sgeqp3(const std::vector<float>& Ain, const std::vector<float>& Bin,
               uint32_t m, uint32_t n, uint32_t k, std::vector<float>& sol, K1Info& info,
               int scaleCols = 0) {
    const uint32_t minmn = (m < n) ? m : n;
    // 可选的列 inf-范数缩放（= V228 的 V76 列均衡；LAPACK SGEQP3 本体不做）
    std::vector<float> scol((size_t)n, 1.0f);
    if (scaleCols) {
        for (uint32_t j = 0; j < n; ++j) {
            float mv = 0.0f;
            for (uint32_t i = 0; i < m; ++i) {
                float av = Ain[(size_t)i * n + j];
                if (av < 0.0f) av = -av;
                if (av > mv) mv = av;
            }
            scol[j] = mv;
        }
    }
    // A 列主序：AF[j*m+i]（scaleCols=0 时与 LAPACK SGEQP3 一致，无 equilibrate）
    std::vector<float> AF((size_t)n * m);
    for (uint32_t j = 0; j < n; ++j) {
        const float inv = scaleCols ? ((scol[j] > 1e-30f) ? (1.0f / scol[j]) : 1e30f) : 1.0f;
        for (uint32_t i = 0; i < m; ++i) AF[(size_t)j * m + i] = Ain[(size_t)i * n + j] * inv;
    }

    // vn1/vn2：初始完整列 2-范数（SGEQP3 入口 SNRM2）
    std::vector<float> vn1((size_t)n), vn2((size_t)n);
    for (uint32_t j = 0; j < n; ++j) { vn1[j] = nrm2_naive(&AF[(size_t)j * m], m, 1); vn2[j] = vn1[j]; }

    std::vector<int> perm((size_t)n);
    for (uint32_t j = 0; j < n; ++j) perm[j] = (int)j;
    std::vector<float> tau((size_t)n, 0.0f);
    int nswap = 0;

    for (uint32_t j = 0; j < n; ++j) {
        // --- 列主元选择（Businger–Golub：取剩余列 vn1 最大者，首次最大）---
        if (j + 1 < n) {
            uint32_t pvt = j;
            for (uint32_t i = j + 1; i < n; ++i)
                if (vn1[i] > vn1[pvt]) pvt = i;
            if (pvt != j) {
                for (uint32_t i = 0; i < m; ++i) std::swap(AF[(size_t)pvt * m + i], AF[(size_t)j * m + i]);
                std::swap(vn1[j], vn1[pvt]);
                std::swap(vn2[j], vn2[pvt]);
                std::swap(perm[j], perm[pvt]);
                ++nswap;
            }
        }
        float* colJ = &AF[(size_t)j * m];
        // --- SLARFG：生成 H(j) = I - tau*v*v^T，v(1)=1 ---
        const float alpha = colJ[j];
        const float xnorm = nrm2_naive(&colJ[j + 1], (size_t)(m - j - 1), 1);
        float beta = alpha;
        float tauj = 0.0f;
        if (xnorm == 0.0f) {
            tauj = 0.0f;
        } else {
            const float mag = std::sqrt(alpha * alpha + xnorm * xnorm);
            beta = (alpha >= 0.0f) ? -mag : mag;      // SLARFG: BETA = -SIGN(MAG,ALPHA)
            const float denom = alpha - beta;          // 与 beta 同号，无数值抵消
            tauj = (beta - alpha) / beta;
            const float scal = 1.0f / denom;
            for (uint32_t i = j + 1; i < m; ++i) colJ[i] *= scal;
        }
        colJ[j] = beta;
        tau[j] = tauj;
        if (tauj != 0.0f) {
            // --- SLARF：H(j) 左乘 A(j:m, j+1:n) ---
            for (uint32_t c = j + 1; c < n; ++c) {
                float* colC = &AF[(size_t)c * m];
                float w = colC[j];                     // v(1)=1
                for (uint32_t i = j + 1; i < m; ++i) w += colJ[i] * colC[i];
                w *= tauj;
                colC[j] -= w;
                for (uint32_t i = j + 1; i < m; ++i) colC[i] -= colJ[i] * w;
            }
            // --- 部分列范数更新（SGEQRF/SGEQP3 的 VN1/VN2 公式）---
            if (j + 1 < minmn) {
                for (uint32_t c = j + 1; c < n; ++c) {
                    if (vn1[c] != 0.0f) {
                        const float ratio = std::fabs(AF[(size_t)c * m + j]) / vn1[c];
                        float t = 1.0f - ratio * ratio;
                        if (t < 0.0f) t = 0.0f;
                        const float r2 = vn1[c] / vn2[c];
                        const float t2 = 1.0f + 0.05f * t * r2 * r2;
                        if (t2 == 1.0f) {
                            vn1[c] = nrm2_naive(&AF[(size_t)c * m + j + 1], (size_t)(m - j - 1), 1);
                            vn2[c] = vn1[c];
                        } else {
                            vn1[c] = vn1[c] * std::sqrt(t);
                        }
                    }
                }
            }
        }
    }

    // --- SORMQR('L','T')：Q^T B，Q = H(0)H(1)...H(n-1) ⇒ 按 j 递增顺序应用 ---
    std::vector<float> BT((size_t)k * m);
    for (uint32_t c = 0; c < k; ++c)
        for (uint32_t i = 0; i < m; ++i) BT[(size_t)c * m + i] = Bin[(size_t)i * k + c];
    for (uint32_t j = 0; j < minmn; ++j) {
        if (tau[j] == 0.0f) continue;
        const float* colJ = &AF[(size_t)j * m];
        for (uint32_t c = 0; c < k; ++c) {
            float* colC = &BT[(size_t)c * m];
            float w = colC[j];
            for (uint32_t i = j + 1; i < m; ++i) w += colJ[i] * colC[i];
            w *= tau[j];
            colC[j] -= w;
            for (uint32_t i = j + 1; i < m; ++i) colC[i] -= colJ[i] * w;
        }
    }
    // --- STRSM('L','U','N','N')：解 R X = Q^T B 的前 n 行 ---
    std::vector<float> x((size_t)m);
    std::vector<float> xp((size_t)n * k, 0.0f);  // 置换坐标下的解
    for (uint32_t c = 0; c < k; ++c) {
        std::memcpy(x.data(), &BT[(size_t)c * m], sizeof(float) * m);
        for (int jj = (int)minmn - 1; jj >= 0; --jj) {
            const float* colR = &AF[(size_t)jj * m];
            const float djj = colR[jj];
            const float xj = (djj != 0.0f) ? (x[jj] / djj) : 0.0f;
            x[jj] = xj;
            for (int i = 0; i < jj; ++i) x[i] = x[i] - colR[i] * xj;
        }
        for (uint32_t j = 0; j < n; ++j) xp[(size_t)j * k + c] = x[j];
    }
    // --- 逆 perm：xp[j] 对应原列 perm[j]（scaleCols 时再反缩放 x_j = x_s_j / s_j）---
    sol.assign((size_t)n * k, 0.0f);
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t oj = (uint32_t)perm[j];
        const float invS = scaleCols ? ((scol[oj] > 1e-30f) ? (1.0f / scol[oj]) : 1e30f) : 1.0f;
        for (uint32_t c = 0; c < k; ++c)
            sol[(size_t)oj * k + c] = xp[(size_t)j * k + c] * invS;   // 不置 0
    }
    info.nswap = nswap;
    info.perm = perm;
}

// ---------------- 工具：FNV-1a over f32 bits ----------------
uint32_t bits_of(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
uint64_t fnv_all(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float x : v) {
        uint32_t u = bits_of(x);
        for (int i = 0; i < 4; ++i) { h ^= (u >> (8 * i)) & 0xFFu; h *= 1099511628211ull; }
    }
    return h;
}

struct Shape { const char* id; uint32_t total; uint32_t m, n, k; };
const Shape SHAPES_ALL[] = {
    {"dbg128", 256, 128,  64,  4},
    {"c0",   64,   32,   16,  4},
    {"c3",   45,   45,   15,  3},
    {"c4",  300,  150,   75,  4},
    {"c1",  512,  256,  128,  4},
    {"c11", 2400, 1200, 600,  4},
    {"c2",  3072, 1536, 768,  4},
};
const uint64_t SEEDS[] = {1ull, 20261017ull, 42ull};

double relof(double a, double b) {
    const double d = std::fabs(a - b);
    return (std::fabs(b) > 1e-30) ? d / std::fabs(b) : d;
}

}  // namespace

int main(int argc, char** argv) {
    double cond = 1000.0;
    const char* jsonPath = nullptr;
    bool small = false;
    // --permute：MakeMatrix 造好 A 后再随机置换列（cond 不变，但列范数乱序）
    //   目的：让 sgeqp3 的列主元真正触发（nswap>0），检验“主元路径”是否改变 nk-1。
    bool permute = false;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s.rfind("--cond=", 0) == 0) cond = std::atof(s.c_str() + 7);
        else if (s.rfind("--json=", 0) == 0) jsonPath = argv[i] + 7;
        else if (s == "--small") small = true;
        else if (s == "--permute") permute = true;
    }

    std::FILE* jf = jsonPath ? std::fopen(jsonPath, "w") : stdout;
    if (!jf) { std::printf("[error] 无法写 %s\n", jsonPath ? jsonPath : "(null)"); return 2; }
    std::fprintf(jf, "{\n \"cond\": %g,\n \"permute\": %s,\n \"cases\": [\n", cond, permute ? "true" : "false");
    bool first = true;

    const size_t nShapes = sizeof(SHAPES_ALL) / sizeof(SHAPES_ALL[0]);
    for (size_t si = 0; si < nShapes; ++si) {
        const Shape& sh = SHAPES_ALL[si];
        if (small && (size_t)sh.m * sh.n > (size_t)256u * 128u) continue;
        for (size_t sdi = 0; sdi < 3; ++sdi) {
            const uint64_t seed = SEEDS[sdi];
            const size_t aPer = (size_t)sh.m * sh.n, bPer = (size_t)sh.m * sh.k;
            std::vector<double> A64(aPer), B64(bPer);
            Lcg rng(seed);
            MakeMatrix(rng, sh.m, sh.n, cond, A64);
            for (auto& x : B64) x = rng.sym();
            if (permute) {
                // Fisher-Yates：只用确定性 rng，保证可复现；B 已生成，不受影响
                std::vector<uint32_t> p((size_t)sh.n);
                for (uint32_t i = 0; i < sh.n; ++i) p[i] = i;
                for (uint32_t i = sh.n; i > 1; --i) {
                    const uint32_t k2 = (uint32_t)(rng.next() % (uint64_t)i);
                    std::swap(p[i - 1], p[k2]);
                }
                std::vector<double> Atmp = A64;
                for (uint32_t j = 0; j < sh.n; ++j)
                    for (uint32_t i = 0; i < sh.m; ++i)
                        A64[(size_t)i * sh.n + j] = Atmp[(size_t)i * sh.n + p[j]];
            }
            std::vector<float> A32(aPer), B32(bPer);
            for (size_t i = 0; i < aPer; ++i) A32[i] = (float)A64[i];
            for (size_t i = 0; i < bPer; ++i) B32[i] = (float)B64[i];
            std::vector<double> Aq(aPer), Bq(bPer);
            for (size_t i = 0; i < aPer; ++i) Aq[i] = (double)A32[i];
            for (size_t i = 0; i < bPer; ++i) Bq[i] = (double)B32[i];

            std::vector<double> Xg;
            HouseholderLstsq64(Aq, Bq, sh.m, sh.n, sh.k, Xg);

            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> solK0raw, solK0, solK1, solK1s;
            K0_v228(A32, B32, sh.m, sh.n, sh.k, solK0raw, 0);
            K0_v228(A32, B32, sh.m, sh.n, sh.k, solK0, 1);
            K1Info info, info_s;
            K1_sgeqp3(A32, B32, sh.m, sh.n, sh.k, solK1, info, 0);
            K1_sgeqp3(A32, B32, sh.m, sh.n, sh.k, solK1s, info_s, 1);
            const auto t1 = std::chrono::steady_clock::now();
            const double secs = std::chrono::duration<double>(t1 - t0).count();

            const size_t nk = (size_t)sh.n * sh.k;
            const size_t last = nk - 1;
            size_t bitdiff_all = 0, bitdiff_nonlast = 0, tol_mismatch_nonlast = 0;
            double maxrel_nonlast = 0.0;
            for (size_t i = 0; i < nk; ++i) {
                const bool same = (bits_of(solK0raw[i]) == bits_of(solK1[i]));
                if (!same) ++bitdiff_all;
                if (i != last) {
                    if (!same) ++bitdiff_nonlast;
                    const double a = (double)solK0raw[i], b = (double)solK1[i];
                    const double err = std::fabs(a - b);
                    const double lim = 1e-4 + 1e-4 * std::fabs(a);
                    if (err > lim) ++tol_mismatch_nonlast;
                    const double r = relof(a, b);
                    if (r > maxrel_nonlast) maxrel_nonlast = r;
                }
            }
            const double k0raw = (double)solK0raw[last];
            const double k1v = (double)solK1[last];
            const double k1sv = (double)solK1s[last];
            const double g = Xg[last];
            // K1s（sgeqp3 + V228 列缩放）的差异统计
            size_t k1s_tolmis = 0, k1s_bitdiff = 0;
            double k1s_maxrel = 0.0;
            for (size_t i = 0; i < nk; ++i) {
                if (i == last) continue;
                const double a = (double)solK0raw[i], b = (double)solK1s[i];
                const double err = std::fabs(a - b);
                const double lim = 1e-4 + 1e-4 * std::fabs(a);
                if (err > lim) ++k1s_tolmis;
                if (bits_of(solK0raw[i]) != bits_of(solK1s[i])) ++k1s_bitdiff;
                const double r = relof(a, b);
                if (r > k1s_maxrel) k1s_maxrel = r;
            }
            double k0_worst = 0.0, k1_worst = 0.0;
            for (size_t i = 0; i < nk; ++i) {
                if (i == last) continue;
                k0_worst = std::max(k0_worst, relof((double)solK0raw[i], (double)Xg[i]));
                k1_worst = std::max(k1_worst, relof((double)solK1[i], (double)Xg[i]));
            }

            std::fprintf(jf,
                "%s  {\"shape\": \"%s\", \"total\": %u, \"m\": %u, \"n\": %u, \"k\": %u, \"seed\": %llu,\n"
                "   \"nswap\": %d, \"perm_head\": [%d,%d,%d,%d],\n"
                "   \"last\": {\"idx\": %zu, \"k0_raw\": %.9g, \"k0_zero\": 0, \"k1\": %.9g, \"gold64\": %.17g,\n"
                "            \"k1_vs_k0raw_rel\": %.3e, \"k1_vs_gold_rel\": %.3e, \"k0raw_vs_gold_rel\": %.3e,\n"
                "            \"k1_bits\": %u, \"k0raw_bits\": %u, \"same_bits\": %s},\n"
                "   \"diff\": {\"bitdiff_all\": %zu, \"bitdiff_nonlast\": %zu, \"tol_mismatch_nonlast\": %zu, \"maxrel_nonlast\": %.3e,\n"
                "            \"k0_nonlast_worst_rel_vs_gold\": %.3e, \"k1_nonlast_worst_rel_vs_gold\": %.3e},\n"
                "   \"k1s\": {\"nk1\": %.9g, \"rel_vs_k0raw\": %.3e, \"tolmis_nonlast\": %zu, \"bitdiff_nonlast\": %zu, \"maxrel\": %.3e},\n"
                "   \"hash\": {\"k0raw\": \"%016llx\", \"k1\": \"%016llx\"},\n"
                "   \"secs\": %.2f}",
                first ? "" : ",\n", sh.id, sh.total, sh.m, sh.n, sh.k, (unsigned long long)seed,
                info.nswap, info.perm[0],
                info.perm.size() > 1 ? info.perm[1] : -1,
                info.perm.size() > 2 ? info.perm[2] : -1,
                info.perm.size() > 3 ? info.perm[3] : -1,
                last, k0raw, k1v, g,
                relof(k1v, k0raw), relof(k1v, g), relof(k0raw, g),
                bits_of(solK1[last]), bits_of(solK0raw[last]),
                (bits_of(solK0raw[last]) == bits_of(solK1[last])) ? "true" : "false",
                bitdiff_all, bitdiff_nonlast, tol_mismatch_nonlast, maxrel_nonlast,
                k0_worst, k1_worst,
                k1sv, relof(k1sv, k0raw), k1s_tolmis, k1s_bitdiff, k1s_maxrel,
                (unsigned long long)fnv_all(solK0raw), (unsigned long long)fnv_all(solK1), secs);
            std::fflush(jf);
            first = false;
            std::printf("[case] %s total=%u m=%u n=%u k=%u seed=%llu nswap=%d nk1(k0raw)=%.9g nk1(k1)=%.9g "
                        "gold=%.9g rel(k1-k0raw)=%.2e bitdiff_nonlast=%zu (%.1fs)\n"
                        "       [k0_bytes] %.9g %.9g %.9g %.9g | [k1_bytes] %.9g %.9g %.9g %.9g\n",
                        sh.id, sh.total, sh.m, sh.n, sh.k, (unsigned long long)seed, info.nswap,
                        k0raw, k1v, g, relof(k1v, k0raw), bitdiff_nonlast, secs,
                        (double)solK0raw[0], (double)solK0raw[1], (double)solK0raw[2], (double)solK0raw[3],
                        (double)solK1[0], (double)solK1[1], (double)solK1[2], (double)solK1[3]);
            std::fflush(stdout);
            (void)solK0;
        }
    }
    std::fprintf(jf, "\n ]\n}\n");
    if (jsonPath) std::fclose(jf);
    return 0;
}
