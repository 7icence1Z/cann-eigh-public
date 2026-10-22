// VP-202 诊断：C++ 复刻 kernel 的 f32 QR/回代 + 一次迭代精化，比较 fp64 golden。
// 只为判定 "W17-V74 的 n64 恶化 4x 是算法本质还是实现 bug"；不参与提交。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

struct Lcg {
    unsigned long long s;
    explicit Lcg(unsigned long long seed) : s(seed ? seed : 88172645463325252ull) {}
    unsigned long long next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
    double sym() { return 2.0 * unit() - 1.0; }
};

static void MakeMatrix(Lcg& rng, unsigned m, unsigned n, double cond, std::vector<double>& A) {
    std::vector<double> G((size_t)m * n), H((size_t)n * n);
    for (auto& x : G) x = rng.sym();
    for (auto& x : H) x = rng.sym();
    std::vector<double> Q1((size_t)m * n, 0.0);
    for (unsigned c = 0; c < n; ++c) {
        std::vector<double> v(m);
        for (unsigned i = 0; i < m; ++i) v[i] = G[(size_t)i * n + c];
        for (unsigned p = 0; p < c; ++p) {
            double dot = 0.0;
            for (unsigned i = 0; i < m; ++i) dot += v[i] * Q1[(size_t)i * n + p];
            for (unsigned i = 0; i < m; ++i) v[i] -= dot * Q1[(size_t)i * n + p];
        }
        double nrm = 0.0;
        for (unsigned i = 0; i < m; ++i) nrm += v[i] * v[i];
        nrm = std::sqrt(nrm);
        for (unsigned i = 0; i < m; ++i) Q1[(size_t)i * n + c] = v[i] / nrm;
    }
    std::vector<double> Q2((size_t)n * n, 0.0);
    for (unsigned c = 0; c < n; ++c) {
        std::vector<double> v(n);
        for (unsigned i = 0; i < n; ++i) v[i] = H[(size_t)i * n + c];
        for (unsigned p = 0; p < c; ++p) {
            double dot = 0.0;
            for (unsigned i = 0; i < n; ++i) dot += v[i] * Q2[(size_t)i * n + p];
            for (unsigned i = 0; i < n; ++i) v[i] -= dot * Q2[(size_t)i * n + p];
        }
        double nrm = 0.0;
        for (unsigned i = 0; i < n; ++i) nrm += v[i] * v[i];
        nrm = std::sqrt(nrm);
        for (unsigned i = 0; i < n; ++i) Q2[(size_t)i * n + c] = v[i] / nrm;
    }
    A.assign((size_t)m * n, 0.0);
    for (unsigned c = 0; c < n; ++c) {
        const double s = (n == 1) ? 1.0 : std::pow(10.0, -std::log10(cond) * (double)c / (double)(n - 1));
        for (unsigned i = 0; i < m; ++i) {
            double acc = 0.0;
            for (unsigned p = 0; p < n; ++p) acc += Q1[(size_t)i * n + p] * s * Q2[(size_t)c * n + p];
            A[(size_t)i * n + c] = acc;
        }
    }
}

static void Golden(const std::vector<double>& Ain, const std::vector<double>& Bin,
                   unsigned m, unsigned n, unsigned k, std::vector<double>& X) {
    std::vector<double> A = Ain, B = Bin;
    for (unsigned j = 0; j < n; ++j) {
        double ss = 0.0;
        for (unsigned i = j; i < m; ++i) ss += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        double nrm = std::sqrt(ss);
        if (nrm == 0.0) continue;
        const double a0 = A[(size_t)j * n + j];
        const double alpha = (a0 >= 0.0) ? -nrm : nrm;
        const double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (unsigned i = j + 1; i < m; ++i) vtv += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        if (vtv <= 0.0) continue;
        const double beta = 2.0 / vtv;
        for (unsigned c = j + 1; c < n; ++c) {
            double w = v0 * A[(size_t)j * n + c];
            for (unsigned i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * A[(size_t)i * n + c];
            w *= beta;
            A[(size_t)j * n + c] -= v0 * w;
            for (unsigned i = j + 1; i < m; ++i) A[(size_t)i * n + c] -= A[(size_t)i * n + j] * w;
        }
        for (unsigned c = 0; c < k; ++c) {
            double w = v0 * B[(size_t)j * k + c];
            for (unsigned i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * B[(size_t)i * k + c];
            w *= beta;
            B[(size_t)j * k + c] -= v0 * w;
            for (unsigned i = j + 1; i < m; ++i) B[(size_t)i * k + c] -= A[(size_t)i * n + j] * w;
        }
        A[(size_t)j * n + j] = alpha;
    }
    X.assign((size_t)n * k, 0.0);
    for (unsigned c = 0; c < k; ++c) {
        for (int i = (int)n - 1; i >= 0; --i) {
            double s = B[(size_t)i * k + c];
            for (unsigned j = (unsigned)i + 1; j < n; ++j) s -= A[(size_t)i * n + j] * X[(size_t)j * k + c];
            X[(size_t)i * k + c] = s / A[(size_t)i * n + (unsigned)i];
        }
    }
}

static inline void tsum_add(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

// f32 复刻：AT/BT 列主序（mp = alignUp8(m)）
struct Work {
    unsigned m, n, k, mp;
    std::vector<float> AT, BT;  // n*mp / k*mp
};

static Work house_f32(const std::vector<float>& A, const std::vector<float>& B,
                      unsigned m, unsigned n, unsigned k, bool verbose) {
    const unsigned mp = (m + 7u) & ~7u;
    Work w{m, n, k, mp, std::vector<float>((size_t)n * mp, 0.f), std::vector<float>((size_t)k * mp, 0.f)};
    for (unsigned i = 0; i < m; ++i)
        for (unsigned c = 0; c < n; ++c) w.AT[(size_t)c * mp + i] = A[(size_t)i * n + c];
    for (unsigned i = 0; i < m; ++i)
        for (unsigned c = 0; c < k; ++c) w.BT[(size_t)c * mp + i] = B[(size_t)i * k + c];
    const std::vector<float> AT0 = w.AT;

    for (unsigned j = 0; j < n; ++j) {
        float* col = &w.AT[(size_t)j * mp];
        const float a0 = col[j];
        float ss = 0.f, ssC = 0.f;
        for (unsigned i = j; i < m; ++i) tsum_add(ss, ssC, col[i] * col[i]);
        const float nrm = std::sqrt(ss + ssC);
        const float alpha = (a0 >= 0.f) ? -nrm : nrm;
        const float v0 = a0 - alpha;
        float vtv = 0.f, vtvC = 0.f;
        tsum_add(vtv, vtvC, v0 * v0);
        for (unsigned i = j + 1; i < m; ++i) tsum_add(vtv, vtvC, col[i] * col[i]);
        vtv += vtvC;
        if (vtv > 0.f) {
            const float nv = std::sqrt(vtv);
            const float invv = (nv > 0.f) ? (1.f / nv) : 0.f;
            std::vector<float> vhat(m, 0.f);
            vhat[j] = v0 * invv;
            for (unsigned i = j + 1; i < m; ++i) vhat[i] = col[i] * invv;
            for (unsigned c = j + 1; c < n; ++c) {
                float* cc = &w.AT[(size_t)c * mp];
                float ww = 0.f, wC = 0.f;
                for (unsigned i = j; i < m; ++i) tsum_add(ww, wC, vhat[i] * cc[i]);
                ww = 2.f * (ww + wC);
                for (unsigned i = j; i < m; ++i) cc[i] -= vhat[i] * ww;
            }
            for (unsigned c = 0; c < k; ++c) {
                float* cc = &w.BT[(size_t)c * mp];
                float ww = 0.f, wC = 0.f;
                for (unsigned i = j; i < m; ++i) tsum_add(ww, wC, vhat[i] * cc[i]);
                ww = 2.f * (ww + wC);
                for (unsigned i = j; i < m; ++i) cc[i] -= vhat[i] * ww;
            }
        }
        col[j] = alpha;
    }
    if (verbose) {
        double fro = 0.0;
        for (size_t i = 0; i < w.AT.size(); ++i) fro += (double)w.AT[i] * w.AT[i];
        std::printf("  [dbg] ||AT||_F=%.6e  AT[0][0]=%.6e AT0[0][0]=%.6e\n", std::sqrt(fro), (double)w.AT[0], (double)AT0[0]);
    }
    return w;
}

static void backsolve(const Work& w, std::vector<float>& X) {  // X: n*k 行主序
    for (unsigned c = 0; c < w.k; ++c) {
        std::vector<float> x(w.mp);
        for (unsigned i = 0; i < w.mp; ++i) x[i] = w.BT[(size_t)c * w.mp + i];
        for (int jj = (int)w.n - 1; jj >= 0; --jj) {
            const float* col = &w.AT[(size_t)jj * w.mp];
            const float xj = x[(unsigned)jj] / col[(unsigned)jj];
            x[(unsigned)jj] = xj;
            for (unsigned i = 0; i < (unsigned)jj; ++i) x[i] -= col[i] * xj;
        }
        for (unsigned i = 0; i < w.n; ++i) X[(size_t)i * w.k + c] = x[i];
    }
}

int main(int argc, char** argv) {
    unsigned m = (argc > 1) ? (unsigned)std::atoi(argv[1]) : 128;
    unsigned n = (argc > 2) ? (unsigned)std::atoi(argv[2]) : 64;
    unsigned k = (argc > 3) ? (unsigned)std::atoi(argv[3]) : 4;
    const double cond = 100.0;
    Lcg rng(20261017ull);

    std::vector<double> A64((size_t)m * n);
    MakeMatrix(rng, m, n, cond, A64);
    std::vector<double> B64((size_t)m * k);
    for (auto& x : B64) x = rng.sym();

    std::vector<float> A32((size_t)m * n), B32((size_t)m * k);
    std::vector<double> Aq((size_t)m * n), Bq((size_t)m * k);
    for (size_t i = 0; i < A64.size(); ++i) { A32[i] = (float)A64[i]; Aq[i] = (double)A32[i]; }
    for (size_t i = 0; i < B64.size(); ++i) { B32[i] = (float)B64[i]; Bq[i] = (double)B32[i]; }

    std::vector<double> Xg;
    Golden(Aq, Bq, m, n, k, Xg);

    Work w1 = house_f32(A32, B32, m, n, k, true);
    std::vector<float> X1((size_t)n * k, 0.f);
    backsolve(w1, X1);

    // r = B - A x1（f32，逐元素）
    const bool comp_res = (argc > 4) && (std::string(argv[4]) == "comp");
    std::vector<float> R((size_t)m * k, 0.f);
    for (unsigned c = 0; c < k; ++c)
        for (unsigned i = 0; i < m; ++i) {
            float acc = B32[(size_t)i * k + c];
            if (comp_res) {
                float s = 0.f, sC = 0.f;
                for (unsigned j = 0; j < n; ++j) tsum_add(s, sC, -(A32[(size_t)i * n + j] * X1[(size_t)j * k + c]));
                acc = B32[(size_t)i * k + c] + s + sC;
            } else {
                for (unsigned j = 0; j < n; ++j) acc -= A32[(size_t)i * n + j] * X1[(size_t)j * k + c];
            }
            R[(size_t)i * k + c] = acc;
        }

    Work w2 = house_f32(A32, R, m, n, k, false);
    std::vector<float> Xd((size_t)n * k, 0.f);
    backsolve(w2, Xd);

    auto worst = [&](const std::vector<float>& X) {
        double wr = 0.0;
        for (size_t i = 0; i < X.size(); ++i) {
            const double got = (double)X[i], want = Xg[i];
            const double err = std::fabs(got - want);
            const double rel = (std::fabs(want) > 1e-30) ? err / std::fabs(want) : err;
            if (rel > wr) wr = rel;
        }
        return wr;
    };
    std::vector<float> X2((size_t)n * k);
    for (size_t i = 0; i < X2.size(); ++i) X2[i] = X1[i] + Xd[i];

    double nr = 0.0, nb = 0.0, nd = 0.0, nx = 0.0;
    for (auto v : R) nr += (double)v * v;
    for (auto v : B32) nb += (double)v * v;
    for (auto v : Xd) nd += (double)v * v;
    for (auto v : X1) nx += (double)v * v;
    std::printf("shape m=%u n=%u k=%u  x1_worst_rel=%.4e  x2_worst_rel=%.4e  ratio=%.3f\n",
                m, n, k, worst(X1), worst(X2), worst(X2) / worst(X1));
    std::printf("  ||r||=%.4e ||b||=%.4e ||delta||=%.4e ||x1||=%.4e\n",
                std::sqrt(nr), std::sqrt(nb), std::sqrt(nd), std::sqrt(nx));
    return 0;
}
