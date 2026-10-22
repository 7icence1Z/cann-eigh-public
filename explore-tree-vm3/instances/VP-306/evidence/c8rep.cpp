// W19-VP-306: C[n-1][k-1] 列均衡前后对比复刻（纯 f32，运算顺序与 kernel 相同）
// 用途：c8(768,384,4,4) 的 CPU 仿真超预算时，给出 V70 vs V76 的 C bits 对照；
//       同时用 c0/c1/c6 与真机 CPU-sim 探针值对拍，锚定复刻保真度。
// 编译：g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -o c8rep c8rep.cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace {

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
    double sym() { return 2.0 * unit() - 1.0; }
};

inline void TsumAdd(float &sum, float &comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}
inline uint32_t AlignUp8(uint32_t x) { return (x + 7u) & ~7u; }
inline uint32_t Bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }

// 与 cpu_sim_main.cpp MakeMatrix 完全一致
void MakeMatrix(Lcg &rng, uint32_t m, uint32_t n, double cond, std::vector<double> &A) {
    std::vector<double> G((size_t)m * n), H((size_t)n * n);
    for (auto &x : G) x = rng.sym();
    for (auto &x : H) x = rng.sym();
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

struct Out {
    float C_lastlast = 0.0f;
    float x_lastlast = 0.0f;
    float R_nn = 0.0f;
};

// f64 参考：同一输入（V76 时用 f32 量化后的缩放值）的 QR 后 C[n-1][k-1]
double CLastLast64(const std::vector<float> &A, const std::vector<float> &B,
                   uint32_t m, uint32_t n, uint32_t k, bool colscale) {
    std::vector<double> AT((size_t)n * m, 0.0), BT((size_t)k * m, 0.0);
    std::vector<float> S((size_t)n, 1.0f);
    if (colscale) {
        for (uint32_t c = 0; c < n; ++c) {
            float mx = 0.0f;
            for (uint32_t i = 0; i < m; ++i) {
                float av = A[(size_t)i * n + c];
                if (av < 0.0f) av = -av;
                if (av > mx) mx = av;
            }
            S[c] = (mx > 1e-30f) ? (1.0f / mx) : 1e30f;
        }
    }
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            float av = A[(size_t)i * n + j];
            if (colscale) av = av * S[j];
            AT[(size_t)j * m + i] = (double)av;
        }
        for (uint32_t c = 0; c < k; ++c) BT[(size_t)c * m + i] = (double)B[(size_t)i * k + c];
    }
    std::vector<double> V(m, 0.0);
    for (uint32_t j = 0; j < n; ++j) {
        const size_t colJ = (size_t)j * m;
        const double a0 = AT[colJ + j];
        double ss = 0.0;
        for (uint32_t i = j; i < m; ++i) ss += AT[colJ + i] * AT[colJ + i];
        const double nrm = std::sqrt(ss);
        const double alpha = (a0 >= 0.0) ? (-nrm) : nrm;
        const double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (uint32_t i = j + 1; i < m; ++i) vtv += AT[colJ + i] * AT[colJ + i];
        if (vtv > 0.0) {
            const double invv = 1.0 / std::sqrt(vtv);
            V[j] = v0 * invv;
            for (uint32_t i = j + 1; i < m; ++i) V[i] = AT[colJ + i] * invv;
            for (uint32_t c = j + 1; c < n; ++c) {
                const size_t colC = (size_t)c * m;
                double w = 0.0;
                for (uint32_t i = j; i < m; ++i) w += V[i] * AT[colC + i];
                w *= 2.0;
                for (uint32_t i = j; i < m; ++i) AT[colC + i] -= V[i] * w;
            }
            for (uint32_t c = 0; c < k; ++c) {
                const size_t colC = (size_t)c * m;
                double w = 0.0;
                for (uint32_t i = j; i < m; ++i) w += V[i] * BT[colC + i];
                w *= 2.0;
                for (uint32_t i = j; i < m; ++i) BT[colC + i] -= V[i] * w;
            }
        }
        AT[colJ + j] = alpha;
    }
    return BT[(size_t)(k - 1) * m + (n - 1)];
}

// 纯 f32 QR 复刻（顺序同 kernel L221-305）；colscale=true 时复刻 V76 列均衡
Out Replicate(const std::vector<float> &A, const std::vector<float> &B,
              uint32_t m, uint32_t n, uint32_t k, bool colscale) {
    const uint32_t mp = AlignUp8(m);
    std::vector<float> AT((size_t)n * mp, 0.0f), BT((size_t)k * mp, 0.0f);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) AT[(size_t)j * mp + i] = A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) BT[(size_t)c * mp + i] = B[(size_t)i * k + c];
    }
    std::vector<float> S((size_t)n, 1.0f);
    if (colscale) {
        for (uint32_t c = 0; c < n; ++c) {
            float mx = 0.0f;
            for (uint32_t i = 0; i < m; ++i) {
                float av = AT[(size_t)c * mp + i];
                if (av < 0.0f) av = -av;
                if (av > mx) mx = av;
            }
            const float inv = (mx > 1e-30f) ? (1.0f / mx) : 1e30f;
            S[c] = inv;
            for (uint32_t i = 0; i < m; ++i) AT[(size_t)c * mp + i] *= inv;
        }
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
    Out o;
    o.C_lastlast = BT[(size_t)(k - 1) * mp + (n - 1)];
    o.R_nn = AT[(size_t)(n - 1) * mp + (n - 1)];
    // 回代（同 kernel）：解 R X = C，再按 S 反缩放
    std::vector<float> X(mp, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < mp; ++i) X[i] = BT[(size_t)c * mp + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const uint64_t cr = (uint64_t)jj * mp;
            const float djj = AT[cr + (uint32_t)jj];
            const float xj = (djj != 0.0f) ? (X[(uint32_t)jj] / djj) : 0.0f;
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i) X[i] = X[i] - AT[cr + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const float si = S[i];
            const float invS = (si > 1e-30f) ? (1.0f / si) : 1e30f;
            X[i] = X[i] * S[i];  // S[i]=1/s_i，x = y/s_i (D^{-1})
        }
        if (c == k - 1) o.x_lastlast = X[n - 1];
    }
    return o;
}

}  // namespace

int main(int argc, char **argv) {
    uint32_t m = 32, n = 16, k = 4, batch = 4;
    uint64_t seed = 20261017ull;
    double cond = 1e2;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--m=", 0) == 0) m = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--n=", 0) == 0) n = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--k=", 0) == 0) k = (uint32_t)std::strtoul(s.c_str() + 4, nullptr, 10);
        else if (s.rfind("--batch=", 0) == 0) batch = (uint32_t)std::strtoul(s.c_str() + 8, nullptr, 10);
        else if (s.rfind("--seed=", 0) == 0) seed = std::strtoull(s.c_str() + 7, nullptr, 10);
        else if (s.rfind("--cond=", 0) == 0) cond = std::atof(s.c_str() + 7);
    }
    Lcg rng(seed);
    const size_t aPer = (size_t)m * n, bPer = (size_t)m * k;
    std::vector<float> Ab(batch * aPer), Bb(batch * bPer);
    for (uint32_t b = 0; b < batch; ++b) {
        std::vector<double> A((size_t)aPer), B((size_t)bPer);
        MakeMatrix(rng, m, n, cond, A);
        for (auto &x : B) x = rng.sym();
        for (size_t i = 0; i < aPer; ++i) Ab[(size_t)b * aPer + i] = (float)A[i];
        for (size_t i = 0; i < bPer; ++i) Bb[(size_t)b * bPer + i] = (float)B[i];
    }
    const uint32_t lb = batch - 1;
    std::vector<float> A(Ab.begin() + (size_t)lb * aPer, Ab.begin() + (size_t)(lb + 1) * aPer);
    std::vector<float> B(Bb.begin() + (size_t)lb * bPer, Bb.begin() + (size_t)(lb + 1) * bPer);
    Out v70 = Replicate(A, B, m, n, k, false);
    Out v76 = Replicate(A, B, m, n, k, true);
    const double c64_70 = CLastLast64(A, B, m, n, k, false);
    const double c64_76 = CLastLast64(A, B, m, n, k, true);
    const double e70 = std::fabs((double)v70.C_lastlast - c64_70) / std::fabs(c64_70);
    const double e76 = std::fabs((double)v76.C_lastlast - c64_76) / std::fabs(c64_76);
    std::printf("shape=(%u,%u,%u,%u) seed=%llu b=%u\n", m, n, k, batch,
                (unsigned long long)seed, lb);
    std::printf("V70  C_lastlast=%.9g bits=%u(0x%08x) x_lastlast=%.9g R_nn=%.9g C64=%.12g relerr=%.3e\n",
                v70.C_lastlast, Bits(v70.C_lastlast), Bits(v70.C_lastlast), v70.x_lastlast, v70.R_nn, c64_70, e70);
    std::printf("V76  C_lastlast=%.9g bits=%u(0x%08x) x_lastlast=%.9g R_nn=%.9g C64=%.12g relerr=%.3e\n",
                v76.C_lastlast, Bits(v76.C_lastlast), Bits(v76.C_lastlast), v76.x_lastlast, v76.R_nn, c64_76, e76);
    std::printf("delta C bits = %d ulp ; relerr_ratio V70/V76 = %.3f\n",
                (int)((int64_t)Bits(v76.C_lastlast) - (int64_t)Bits(v70.C_lastlast)), e70 / e76);
    return 0;
}
