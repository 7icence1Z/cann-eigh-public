// VP-503: g03-lapack-order
//   K0 = current kernel order (W16-V70-normV): tsum_add compensated dot products,
//        normalized Householder vector v_hat, w = 2*(v_hat^T x), column-wise backsub.
//   K1 = LAPACK sgeqrf/sormqr/strsm naive order: plain f32 sdot accumulation,
//        dlarfg beta formula (v NOT normalized, v[0]=1 implicit, tau=(beta-a0)/beta),
//        saxpy per column (col -= v*w, w *= tau), same right-to-left column backsub.
//   G1 = f64 SVD (one-sided Jacobi) lstsq -> f32
//   G2 = f64 Householder QR lstsq -> f32
//   G3 = f32 LAPACK naive QR, column-major ld=m (independent code path from K1) -> f32
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math lapack_order.cpp -o lapack_order
// Run:   ./lapack_order [--out=FILE] [seed ...]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace {

// ---------------------------------------------------------------- RNG
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t NextU64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double U() { return ((NextU64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    double Gauss() {
        const double u1 = U(), u2 = U();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

// ---------------------------------------------------------------- f64 helpers
// Householder QR of A (m x n, row-major), returns Q (m x n, orthonormal columns).
void QrOrthonormal(const std::vector<double>& Ain, int m, int n, std::vector<double>& Q) {
    std::vector<double> A = Ain;
    std::vector<std::vector<double>> vs;
    std::vector<double> betas;
    for (int j = 0; j < n; ++j) {
        double norm = 0.0;
        for (int i = j; i < m; ++i) norm += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        norm = std::sqrt(norm);
        const double a0 = A[(size_t)j * n + j];
        const double alpha = (a0 >= 0.0) ? -norm : norm;
        const double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (int i = j + 1; i < m; ++i) vtv += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        std::vector<double> v((size_t)(m - j));
        v[0] = v0;
        for (int i = j + 1; i < m; ++i) v[(size_t)(i - j)] = A[(size_t)i * n + j];
        vs.push_back(v);
        const double beta = (vtv > 0.0) ? 2.0 / vtv : 0.0;
        betas.push_back(beta);
        for (int c = j; c < n; ++c) {
            double w = v0 * A[(size_t)j * n + c];
            for (int i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * A[(size_t)i * n + c];
            w *= beta;
            A[(size_t)j * n + c] -= v0 * w;
            for (int i = j + 1; i < m; ++i)
                A[(size_t)i * n + c] -= A[(size_t)i * n + j] * w;
        }
        A[(size_t)j * n + j] = alpha;
    }
    Q.assign((size_t)m * n, 0.0);
    for (int j = 0; j < n; ++j) Q[(size_t)j * n + j] = 1.0;
    for (int j = n - 1; j >= 0; --j) {
        const std::vector<double>& v = vs[(size_t)j];
        for (int c = 0; c < n; ++c) {
            double w = v[0] * Q[(size_t)j * n + c];
            for (int i = j + 1; i < m; ++i) w += v[(size_t)(i - j)] * Q[(size_t)i * n + c];
            w *= betas[(size_t)j];
            Q[(size_t)j * n + c] -= v[0] * w;
            for (int i = j + 1; i < m; ++i) Q[(size_t)i * n + c] -= v[(size_t)(i - j)] * w;
        }
    }
}

// f64 Householder QR lstsq, row-major, dot-product back substitution (G2).
void Lstsq64Qr(std::vector<double> A, std::vector<double> B, int m, int n, int k,
               std::vector<double>& X) {
    for (int j = 0; j < n; ++j) {
        double ss = 0.0;
        for (int i = j; i < m; ++i) ss += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        const double nrm = std::sqrt(ss);
        if (nrm == 0.0) continue;
        const double a0 = A[(size_t)j * n + j];
        const double alpha = (a0 >= 0.0) ? -nrm : nrm;
        const double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (int i = j + 1; i < m; ++i) vtv += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        if (vtv <= 0.0) continue;
        const double beta = 2.0 / vtv;
        for (int c = j + 1; c < n; ++c) {
            double w = v0 * A[(size_t)j * n + c];
            for (int i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * A[(size_t)i * n + c];
            w *= beta;
            A[(size_t)j * n + c] -= v0 * w;
            for (int i = j + 1; i < m; ++i) A[(size_t)i * n + c] -= A[(size_t)i * n + j] * w;
        }
        for (int c = 0; c < k; ++c) {
            double w = v0 * B[(size_t)j * k + c];
            for (int i = j + 1; i < m; ++i) w += A[(size_t)i * n + j] * B[(size_t)i * k + c];
            w *= beta;
            B[(size_t)j * k + c] -= v0 * w;
            for (int i = j + 1; i < m; ++i) B[(size_t)i * k + c] -= A[(size_t)i * n + j] * w;
        }
        A[(size_t)j * n + j] = alpha;
    }
    X.assign((size_t)n * k, 0.0);
    for (int c = 0; c < k; ++c) {
        for (int i = n - 1; i >= 0; --i) {
            double s = B[(size_t)i * k + c];
            for (int j = i + 1; j < n; ++j) s -= A[(size_t)i * n + j] * X[(size_t)j * k + c];
            X[(size_t)i * k + c] = s / A[(size_t)i * n + i];
        }
    }
}

// One-sided Jacobi SVD of A (m x n row-major, m>=n) in f64.
// On return A holds the original A*V columns and V (n x n) is orthogonal.
void OneSidedJacobi(std::vector<double>& A, int m, int n, std::vector<double>& V) {
    V.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) V[(size_t)i * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        bool changed = false;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int i = 0; i < m; ++i) {
                    const double x = A[(size_t)i * n + p], y = A[(size_t)i * n + q];
                    app += x * x;
                    aqq += y * y;
                    apq += x * y;
                }
                if (app == 0.0 || aqq == 0.0) continue;
                if (std::fabs(apq) <= 1e-15 * std::sqrt(app * aqq)) continue;
                changed = true;
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = ((tau >= 0.0) ? 1.0 : -1.0) /
                                 (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = c * t;
                for (int i = 0; i < m; ++i) {
                    const double x = A[(size_t)i * n + p], y = A[(size_t)i * n + q];
                    A[(size_t)i * n + p] = c * x - s * y;
                    A[(size_t)i * n + q] = s * x + c * y;
                }
                for (int i = 0; i < n; ++i) {
                    const double x = V[(size_t)i * n + p], y = V[(size_t)i * n + q];
                    V[(size_t)i * n + p] = c * x - s * y;
                    V[(size_t)i * n + q] = s * x + c * y;
                }
            }
        }
        if (!changed) break;
    }
}

// f64 SVD lstsq: x = V * ((U^T b)/s) = V * ((A_col . b)/s^2)
void Lstsq64Svd(std::vector<double> A, const std::vector<double>& B, int m, int n, int k,
                std::vector<double>& X) {
    std::vector<double> V;
    OneSidedJacobi(A, m, n, V);
    X.assign((size_t)n * k, 0.0);
    for (int c = 0; c < k; ++c) {
        for (int p = 0; p < n; ++p) {
            double sp = 0.0, ab = 0.0;
            for (int i = 0; i < m; ++i) {
                const double a = A[(size_t)i * n + p];
                sp += a * a;
                ab += a * B[(size_t)i * k + c];
            }
            if (sp <= 0.0) continue;
            const double coef = ab / sp;  // (U_p . b) / s_p
            for (int i = 0; i < n; ++i) X[(size_t)i * k + c] += V[(size_t)i * n + p] * coef;
        }
    }
}

// ---------------------------------------------------------------- kernel primitives
inline void TsumAdd(float& sum, float& comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

struct F32Sol {
    std::vector<float> AT;  // column-major, stride mp: AT[j*mp+i] = R[i][j] (upper) / v (lower)
    std::vector<float> BT;  // column-major, stride mp: BT[c*mp+i] = C[i][c]
    std::vector<float> x;   // row-major n*k
};

// K0: bit-exact copy of the W16-V70-normV kernel order (VP-206 replica).
F32Sol KernelK0(const std::vector<float>& A, const std::vector<float>& B,
                uint32_t m, uint32_t n, uint32_t k, uint32_t mp) {
    F32Sol out;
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

// K1: LAPACK sgeqrf (dlarfg + slarf/sgemv/sger in plain sdot/saxpy order) + strsm-style
// right-to-left column back substitution. Same column-major padded layout as the kernel.
F32Sol KernelK1(const std::vector<float>& A, const std::vector<float>& B,
                uint32_t m, uint32_t n, uint32_t k, uint32_t mp) {
    F32Sol out;
    out.AT.assign((size_t)n * mp, 0.0f);
    out.BT.assign((size_t)k * mp, 0.0f);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) out.AT[(size_t)j * mp + i] = A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) out.BT[(size_t)c * mp + i] = B[(size_t)i * k + c];
    }
    for (uint32_t j = 0; j < n; ++j) {
        const uint64_t colJ = (uint64_t)j * mp;
        const float a0 = out.AT[colJ + j];
        // dlarfg / snrm2: plain f32 accumulation over x = A[j+1..m-1][j]
        float ss = 0.0f;
        for (uint32_t i = j + 1; i < m; ++i) {
            const float v = out.AT[colJ + i];
            ss += v * v;
        }
        if (ss == 0.0f) {                 // xnorm == 0 -> H = I, beta = alpha, tau = 0
            out.AT[colJ + j] = a0;
            continue;
        }
        const float xnorm = std::sqrt(ss);
        const float mag = std::sqrt(a0 * a0 + ss);      // dlapy2, naive
        const float beta = (a0 >= 0.0f) ? -mag : mag;   // -sign(alpha)*||.||
        const float tau = (beta - a0) / beta;           // dlarfg: tau=(beta-alpha)/beta
        const float scal = 1.0f / (a0 - beta);          // dscal on x
        (void)xnorm;
        for (uint32_t i = j + 1; i < m; ++i) out.AT[colJ + i] *= scal;
        // slarf: H = I - tau*v*v^T with v[0] = 1 implicit
        for (uint32_t c = j + 1; c < n; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            float w = out.AT[colC + j];                 // v[0]*col[j] == col[j]
            for (uint32_t i = j + 1; i < m; ++i) w += out.AT[colJ + i] * out.AT[colC + i];
            w *= tau;
            out.AT[colC + j] = out.AT[colC + j] - w;
            for (uint32_t i = j + 1; i < m; ++i)
                out.AT[colC + i] = out.AT[colC + i] - out.AT[colJ + i] * w;
        }
        for (uint32_t c = 0; c < k; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            float w = out.BT[colC + j];
            for (uint32_t i = j + 1; i < m; ++i) w += out.AT[colJ + i] * out.BT[colC + i];
            w *= tau;
            out.BT[colC + j] = out.BT[colC + j] - w;
            for (uint32_t i = j + 1; i < m; ++i)
                out.BT[colC + i] = out.BT[colC + i] - out.AT[colJ + i] * w;
        }
        out.AT[colJ + j] = beta;
    }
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

// G3: f32 naive LAPACK order written independently: column-major with ld = m (no padding),
// dlarfg beta form, plain sdot + saxpy, right-to-left column backsub.
std::vector<float> KernelG3(const std::vector<float>& A, const std::vector<float>& B,
                            uint32_t m, uint32_t n, uint32_t k) {
    const uint32_t ld = m;
    std::vector<float> AT((size_t)n * ld, 0.0f), BT((size_t)k * ld, 0.0f);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) AT[(size_t)j * ld + i] = A[(size_t)i * n + j];
        for (uint32_t c = 0; c < k; ++c) BT[(size_t)c * ld + i] = B[(size_t)i * k + c];
    }
    for (uint32_t j = 0; j < n; ++j) {
        const size_t cj = (size_t)j * ld;
        const float alpha = AT[cj + j];
        float nrm2 = 0.0f;
        for (uint32_t i = j + 1; i < m; ++i) nrm2 += AT[cj + i] * AT[cj + i];
        if (nrm2 == 0.0f) continue;
        const float beta = -((alpha >= 0.0f) ? 1.0f : -1.0f) *
                           std::sqrt(alpha * alpha + nrm2);
        const float tau = (beta - alpha) / beta;
        const float inv = 1.0f / (alpha - beta);
        for (uint32_t i = j + 1; i < m; ++i) AT[cj + i] = AT[cj + i] * inv;
        for (uint32_t c = j + 1; c < n; ++c) {
            const size_t cc = (size_t)c * ld;
            float w = AT[cc + j];
            for (uint32_t i = j + 1; i < m; ++i) w = w + AT[cj + i] * AT[cc + i];
            w = w * tau;
            AT[cc + j] = AT[cc + j] - w;
            for (uint32_t i = j + 1; i < m; ++i) AT[cc + i] = AT[cc + i] - AT[cj + i] * w;
        }
        for (uint32_t c = 0; c < k; ++c) {
            const size_t cc = (size_t)c * ld;
            float w = BT[cc + j];
            for (uint32_t i = j + 1; i < m; ++i) w = w + AT[cj + i] * BT[cc + i];
            w = w * tau;
            BT[cc + j] = BT[cc + j] - w;
            for (uint32_t i = j + 1; i < m; ++i) BT[cc + i] = BT[cc + i] - AT[cj + i] * w;
        }
        AT[cj + j] = beta;
    }
    std::vector<float> x((size_t)n * k, 0.0f), X(m, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < m; ++i) X[i] = BT[(size_t)c * ld + i];
        for (int32_t jj = (int32_t)n - 1; jj >= 0; --jj) {
            const size_t cj = (size_t)jj * ld;
            const float xj = X[(uint32_t)jj] / AT[cj + (uint32_t)jj];
            X[(uint32_t)jj] = xj;
            for (uint32_t i = 0; i < (uint32_t)jj; ++i) X[i] = X[i] - AT[cj + i] * xj;
        }
        for (uint32_t i = 0; i < n; ++i) x[(size_t)i * k + c] = X[i];
    }
    return x;
}

// V1 = K0 with ONLY the compensation removed (TsumAdd -> plain f32 adds);
//      the normalized v_hat reflector (w = 2*(v_hat^T x)) is kept.
F32Sol KernelV1(const std::vector<float>& A, const std::vector<float>& B,
                uint32_t m, uint32_t n, uint32_t k, uint32_t mp) {
    F32Sol out;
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
        float ss = 0.0f;
        for (uint32_t i = j; i < m; ++i) {
            const float v = out.AT[colJ + i];
            ss += v * v;
        }
        const float nrm = std::sqrt(ss);
        const float alpha = (a0 >= 0.0f) ? (-nrm) : nrm;
        const float v0 = a0 - alpha;
        float vtv = v0 * v0;
        for (uint32_t i = j + 1; i < m; ++i) {
            const float v = out.AT[colJ + i];
            vtv += v * v;
        }
        if (vtv > 0.0f) {
            const float nv = std::sqrt(vtv);
            const float invv = (nv > 0.0f) ? (1.0f / nv) : 0.0f;
            V[j] = v0 * invv;
            for (uint32_t i = j + 1; i < m; ++i) V[i] = out.AT[colJ + i] * invv;
            for (uint32_t c = j + 1; c < n; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f;
                for (uint32_t i = j; i < m; ++i) w += V[i] * out.AT[colC + i];
                w = 2.0f * w;
                for (uint32_t i = j; i < m; ++i)
                    out.AT[colC + i] = out.AT[colC + i] - V[i] * w;
            }
            for (uint32_t c = 0; c < k; ++c) {
                const uint64_t colC = (uint64_t)c * mp;
                float w = 0.0f;
                for (uint32_t i = j; i < m; ++i) w += V[i] * out.BT[colC + i];
                w = 2.0f * w;
                for (uint32_t i = j; i < m; ++i)
                    out.BT[colC + i] = out.BT[colC + i] - V[i] * w;
            }
        }
        out.AT[colJ + j] = alpha;
    }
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

// V2 = K0 with ONLY the reflector switched to the LAPACK dlarfg form
//      (xnorm over j+1..m-1, beta = -sign(a0)*||.||, tau = (beta-a0)/beta, v[0]=1,
//      w = tau*(v^T x)); every reduction stays compensated.
F32Sol KernelV2(const std::vector<float>& A, const std::vector<float>& B,
                uint32_t m, uint32_t n, uint32_t k, uint32_t mp) {
    F32Sol out;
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
        float ss = 0.0f, ssC = 0.0f;                 // xnorm^2 over rows j+1..m-1
        for (uint32_t i = j + 1; i < m; ++i) {
            const float v = out.AT[colJ + i];
            TsumAdd(ss, ssC, v * v);
        }
        const float xnorm2 = ss + ssC;
        if (xnorm2 == 0.0f) {
            out.AT[colJ + j] = a0;                   // H = I
            continue;
        }
        const float mag = std::sqrt(a0 * a0 + xnorm2);
        const float beta = (a0 >= 0.0f) ? -mag : mag;
        const float tau = (beta - a0) / beta;
        const float scal = 1.0f / (a0 - beta);
        V[j] = 1.0f;
        for (uint32_t i = j + 1; i < m; ++i) V[i] = out.AT[colJ + i] * scal;
        for (uint32_t c = j + 1; c < n; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            float w = 0.0f, wC = 0.0f;
            for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.AT[colC + i]);
            w = tau * (w + wC);
            for (uint32_t i = j; i < m; ++i)
                out.AT[colC + i] = out.AT[colC + i] - V[i] * w;
        }
        for (uint32_t c = 0; c < k; ++c) {
            const uint64_t colC = (uint64_t)c * mp;
            float w = 0.0f, wC = 0.0f;
            for (uint32_t i = j; i < m; ++i) TsumAdd(w, wC, V[i] * out.BT[colC + i]);
            w = tau * (w + wC);
            for (uint32_t i = j; i < m; ++i)
                out.BT[colC + i] = out.BT[colC + i] - V[i] * w;
        }
        out.AT[colJ + j] = beta;
    }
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

// ---------------------------------------------------------------- data generation
struct Dataset {
    int m, n, k, batch;
    double cond;
    std::vector<std::vector<float>> A, B;  // per batch, row-major
};

// A = Q1 * diag(s) * Q2^T with log-spaced s in [1, 1/cond]; B random gaussian.
Dataset Generate(int m, int n, int k, int batch, double cond, uint64_t seed) {
    Dataset d;
    d.m = m;
    d.n = n;
    d.k = k;
    d.batch = batch;
    d.cond = cond;
    Rng rng(seed * 1000003ull + 12345ull);
    d.A.resize((size_t)batch);
    d.B.resize((size_t)batch);
    for (int b = 0; b < batch; ++b) {
        std::vector<double> R1((size_t)m * n), R2((size_t)n * n);
        for (size_t i = 0; i < R1.size(); ++i) R1[i] = rng.Gauss();
        for (size_t i = 0; i < R2.size(); ++i) R2[i] = rng.Gauss();
        std::vector<double> Q1, Q2;
        QrOrthonormal(R1, m, n, Q1);
        QrOrthonormal(R2, n, n, Q2);
        std::vector<double> s((size_t)n);
        for (int j = 0; j < n; ++j)
            s[(size_t)j] = (n == 1) ? 1.0 : std::pow(cond, -(double)j / (double)(n - 1));
        std::vector<float> Af((size_t)m * n);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int l = 0; l < n; ++l)
                    acc += Q1[(size_t)i * n + l] * s[(size_t)l] * Q2[(size_t)j * n + l];
                Af[(size_t)i * n + j] = (float)acc;
            }
        }
        std::vector<float> Bf((size_t)m * k);
        for (size_t i = 0; i < Bf.size(); ++i) Bf[i] = (float)rng.Gauss();
        d.A[(size_t)b] = std::move(Af);
        d.B[(size_t)b] = std::move(Bf);
    }
    return d;
}

inline uint32_t AlignUp8(uint32_t x) { return (x + 7u) & ~7u; }

double RelErr(double got, double want) {
    const double e = std::fabs(got - want);
    return (std::fabs(want) > 1e-30) ? e / std::fabs(want) : e;
}

struct Shape {
    const char* name;
    int m, n, k, batch;
    const char* note;
};

}  // namespace

int main(int argc, char** argv) {
    std::vector<uint64_t> seeds;
    std::string outPath = "/tmp/vm3-VP-503-lapack-order/raw_results.json";
    double kCond = 1e3;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s.rfind("--out=", 0) == 0) outPath = s.substr(6);
        else if (s.rfind("--cond=", 0) == 0) kCond = std::atof(s.c_str() + 7);
        else seeds.push_back((uint64_t)std::strtoull(s.c_str(), nullptr, 10));
    }
    if (seeds.empty()) seeds = {1ull, 20261017ull, 42ull, 7ull};

    const Shape shapes[] = {
        {"S1_t64", 64, 4, 4, 4, "n*k*b=64"},
        {"S2_t512", 128, 16, 2, 16, "n*k*b=512"},
        {"S3_t3072", 512, 256, 4, 3, "n*k*b=3072 (c2 known 512x256x4x3)"},
        {"S4_t45", 45, 5, 3, 3, "n*k*b=45"},
        {"S5_t300", 100, 10, 10, 3, "n*k*b=300"},
        {"S6_t2400", 256, 20, 10, 12, "n*k*b=2400"},
    };

    FILE* out = std::fopen(outPath.c_str(), "w");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", outPath.c_str());
        return 2;
    }
    const std::string ablPath = outPath + ".ablation.json";
    FILE* abl = std::fopen(ablPath.c_str(), "w");
    if (!abl) {
        std::fprintf(stderr, "cannot open %s\n", ablPath.c_str());
        return 2;
    }
    std::fprintf(abl, "[\n");
    bool first_abl = true;
    std::fprintf(out, "[\n");
    bool first_rec = true;
    std::printf("%-9s %-9s %4s %10s %10s %9s %9s %10s %10s\n", "shape", "seed", "b",
                "k0rel_G1", "k1rel_G1", "k0m_G1", "k1m_G1", "k0_G3abs", "k1_G3abs");

    for (const Shape& sh : shapes) {
        for (uint64_t seed : seeds) {
            Dataset d = Generate(sh.m, sh.n, sh.k, sh.batch, kCond, seed);
            const uint32_t m = (uint32_t)sh.m, n = (uint32_t)sh.n, k = (uint32_t)sh.k;
            const uint32_t mp = AlignUp8(m);
            for (int b = 0; b < sh.batch; ++b) {
                const std::vector<float>& Af = d.A[(size_t)b];
                const std::vector<float>& Bf = d.B[(size_t)b];
                const F32Sol k0 = KernelK0(Af, Bf, m, n, k, mp);
                const F32Sol k1 = KernelK1(Af, Bf, m, n, k, mp);
                const F32Sol v1 = KernelV1(Af, Bf, m, n, k, mp);
                const F32Sol v2 = KernelV2(Af, Bf, m, n, k, mp);
                const std::vector<float> g3 = KernelG3(Af, Bf, m, n, k);

                std::vector<double> A64(Af.size()), B64(Bf.size());
                for (size_t i = 0; i < A64.size(); ++i) A64[i] = (double)Af[i];
                for (size_t i = 0; i < B64.size(); ++i) B64[i] = (double)Bf[i];
                std::vector<double> x64_qr, x64_svd;
                Lstsq64Qr(A64, B64, (int)m, (int)n, (int)k, x64_qr);
                Lstsq64Svd(A64, B64, (int)m, (int)n, (int)k, x64_svd);

                std::vector<float> g1((size_t)n * k), g2((size_t)n * k);
                for (size_t i = 0; i < g1.size(); ++i) {
                    g1[i] = (float)x64_svd[i];
                    g2[i] = (float)x64_qr[i];
                }
                const size_t nk1 = (size_t)n * k - 1;

                // ---- 2x2 ablation vs G1: {comp, plain} x {v_hat, dlarfg-tau} ----
                {
                    const char* vn[4] = {"K0_comp_vhat", "V1_plain_vhat", "V2_comp_tau",
                                         "K1_plain_tau"};
                    const std::vector<float>* vx[4] = {&k0.x, &v1.x, &v2.x, &k1.x};
                    for (int t = 0; t < 4; ++t) {
                        const std::vector<float>& X = *vx[t];
                        const double gnk = (double)g1[nk1];
                        const double tl = 1e-4 + 1e-4 * std::fabs(gnk);
                        size_t mt = 0;
                        for (size_t i = 0; i < (size_t)n * k; ++i) {
                            const double tol = 1e-4 + 1e-4 * std::fabs((double)g1[i]);
                            if (std::fabs((double)X[i] - (double)g1[i]) <= tol) ++mt;
                        }
                        std::fprintf(abl,
                                     "%s{\"shape\": \"%s\", \"seed\": %llu, \"b\": %d, "
                                     "\"cond\": %.0f, \"variant\": \"%s\", "
                                     "\"nk1_rel\": %.17g, \"nk1_margin\": %.17g, "
                                     "\"match\": %zu, \"n_elems\": %zu}",
                                     first_abl ? "" : ",\n", sh.name,
                                     (unsigned long long)seed, b, kCond, vn[t],
                                     RelErr((double)X[nk1], gnk),
                                     std::fabs((double)X[nk1] - gnk) / tl, mt,
                                     (size_t)n * k);
                        first_abl = false;
                    }
                }
                const double tol1 = 1e-4 + 1e-4 * std::fabs((double)g1[nk1]);
                std::printf("%-9s %-9llu %4d %10.3e %10.3e %9.2f %9.2f %10.3e %10.3e\n",
                            sh.name, (unsigned long long)seed, b,
                            RelErr((double)k0.x[nk1], (double)g1[nk1]),
                            RelErr((double)k1.x[nk1], (double)g1[nk1]),
                            std::fabs((double)k0.x[nk1] - (double)g1[nk1]) / tol1,
                            std::fabs((double)k1.x[nk1] - (double)g1[nk1]) / tol1,
                            std::fabs((double)k0.x[nk1] - g3[nk1]),
                            std::fabs((double)k1.x[nk1] - g3[nk1]));

                double k0k1max = 0.0, g3k1max = 0.0, g3k0max = 0.0;
                for (size_t i = 0; i < (size_t)n * k; ++i) {
                    k0k1max = std::max(k0k1max, std::fabs((double)k0.x[i] - k1.x[i]) /
                                                    (1e-4 + 1e-4 * std::fabs((double)g1[i])));
                    g3k1max = std::max(g3k1max, RelErr((double)k1.x[i], g3[i]));
                    g3k0max = std::max(g3k0max, RelErr((double)k0.x[i], g3[i]));
                }

                const char* gnames[3] = {"G1_svd64", "G2_qr64", "G3_f32naive"};
                const std::vector<float>* gs[3] = {&g1, &g2, &g3};
                for (int gi = 0; gi < 3; ++gi) {
                    const std::vector<float>& g = *gs[(size_t)gi];
                    size_t m0 = 0, m1 = 0, mr0 = 0, mr1 = 0;
                    for (uint32_t i = 0; i < n; ++i) {
                        for (uint32_t c = 0; c < k; ++c) {
                            const size_t idx = (size_t)i * k + c;
                            const double tol = 1e-4 + 1e-4 * std::fabs((double)g[idx]);
                            if (std::fabs((double)k0.x[idx] - g[idx]) <= tol) {
                                ++m0;
                                if (i == n - 1) ++mr0;
                            }
                            if (std::fabs((double)k1.x[idx] - g[idx]) <= tol) {
                                ++m1;
                                if (i == n - 1) ++mr1;
                            }
                        }
                    }
                    const double gnk = (double)g[nk1];
                    const double tol = 1e-4 + 1e-4 * std::fabs(gnk);
                    const double a0 = std::fabs((double)k0.x[nk1] - gnk);
                    const double a1 = std::fabs((double)k1.x[nk1] - gnk);

                    // top-8 mismatch lists (by margin) for K0 and K1 vs this golden
                    struct Bad { uint32_t i, c; double margin; };
                    std::vector<Bad> b0, b1;
                    for (uint32_t i = 0; i < n; ++i) {
                        for (uint32_t c = 0; c < k; ++c) {
                            const size_t idx = (size_t)i * k + c;
                            const double tl = 1e-4 + 1e-4 * std::fabs((double)g[idx]);
                            const double q0 = std::fabs((double)k0.x[idx] - g[idx]) / tl;
                            const double q1 = std::fabs((double)k1.x[idx] - g[idx]) / tl;
                            if (q0 > 1.0) b0.push_back({i, c, q0});
                            if (q1 > 1.0) b1.push_back({i, c, q1});
                        }
                    }
                    std::sort(b0.begin(), b0.end(),
                              [](const Bad& x, const Bad& y) { return x.margin > y.margin; });
                    std::sort(b1.begin(), b1.end(),
                              [](const Bad& x, const Bad& y) { return x.margin > y.margin; });

                    std::fprintf(out, "%s{\n", first_rec ? "" : ",\n");
                    first_rec = false;
                    std::fprintf(out,
                                 "  \"shape\": \"%s\", \"note\": \"%s\", \"m\": %d, \"n\": %d, "
                                 "\"k\": %d, \"batch\": %d, \"seed\": %llu, \"b\": %d, "
                                 "\"golden\": \"%s\", \"cond\": %.0f, \"nk1_index\": %zu, "
                                 "\"n_elems\": %zu,\n",
                                 sh.name, sh.note, sh.m, sh.n, sh.k, sh.batch,
                                 (unsigned long long)seed, b, gnames[gi], kCond, nk1,
                                 (size_t)n * k);
                    std::fprintf(out,
                                 "  \"k0\": {\"nk1_abs\": %.17g, \"nk1_rel\": %.17g, "
                                 "\"nk1_margin\": %.17g, \"match\": %zu, \"match_last_row\": %zu},\n",
                                 a0, RelErr((double)k0.x[nk1], gnk), a0 / tol, m0, mr0);
                    std::fprintf(out,
                                 "  \"k1\": {\"nk1_abs\": %.17g, \"nk1_rel\": %.17g, "
                                 "\"nk1_margin\": %.17g, \"match\": %zu, \"match_last_row\": %zu},\n",
                                 a1, RelErr((double)k1.x[nk1], gnk), a1 / tol, m1, mr1);
                    std::fprintf(out,
                                 "  \"k0_vs_k1_max_margin_all_elems_vs_this_golden\": %.17g,\n"
                                 "  \"k1_vs_g3_max_rel\": %.17g,\n"
                                 "  \"k0_vs_g3_max_rel\": %.17g,\n",
                                 k0k1max, g3k1max, g3k0max);
                    std::fprintf(out, "  \"k0_mismatch_all\": [");
                    for (size_t t = 0; t < b0.size(); ++t)
                        std::fprintf(out, "%s[%u,%u,%.4g]", t ? "," : "", b0[t].i, b0[t].c,
                                     b0[t].margin);
                    std::fprintf(out, "],\n  \"k1_mismatch_all\": [");
                    for (size_t t = 0; t < b1.size(); ++t)
                        std::fprintf(out, "%s[%u,%u,%.4g]", t ? "," : "", b1[t].i, b1[t].c,
                                     b1[t].margin);
                    std::fprintf(out, "]\n}\n");
                }
            }
        }
    }
    std::fprintf(out, "]\n");
    std::fclose(out);
    std::fprintf(abl, "\n]\n");
    std::fclose(abl);
    std::printf("[out] %s\n[out] %s\n", outPath.c_str(), ablPath.c_str());
    return 0;
}
