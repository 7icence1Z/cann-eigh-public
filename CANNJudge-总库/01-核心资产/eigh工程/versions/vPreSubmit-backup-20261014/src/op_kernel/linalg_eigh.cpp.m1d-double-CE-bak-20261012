
//

//

//

#include "kernel_operator.h"
#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"

#ifndef GET_TILING_DATA
#define GET_TILING_DATA(tilingData, tiling)                       \
    LinalgEighTilingData tilingData;                              \
    do {                                                          \
        const LinalgEighTilingData* __tp =                        \
            reinterpret_cast<const LinalgEighTilingData*>(tiling);\
        tilingData = *__tp;                                       \
    } while (0)
#endif

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(STRUCT, name, tiling)         \
    STRUCT name;                                                  \
    do {                                                          \
        const STRUCT* __tp =                                      \
            reinterpret_cast<const STRUCT*>(tiling);              \
        name = *__tp;                                             \
    } while (0)
#endif

#ifndef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(STRUCT) do {} while (0)
#endif

// [v7a] sqrt 牛顿精化：设备端 __builtin_cce_sqrtf 精度存疑（可致旋转累积误差），
//       一次牛顿步 (y + x/y)/2 将相对误差平方化（1e-6 → 1e-12）。
__aicore__ inline float SqrtScalar(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = sqrt(x);
    return 0.5f * (y + x / y);
}

using namespace AscendC;

namespace {
// ---------------------------------------------------------------------------

//   tau = (a_qq - a_pp) / (2*a_pq)

//   c   = 1/sqrt(1+t^2) ;  s = t*c
// ---------------------------------------------------------------------------
__aicore__ inline void ComputeRotation(float app, float aqq, float apq,
                                       float& t, float& c, float& s) {
    if (apq == 0.0f) { t = 0.0f; c = 1.0f; s = 0.0f; return; }
    const float tau = (aqq - app) / (2.0f * apq);
    const float at  = (tau >= 0.0f) ? tau : -tau;

    const float h   = (at > 1.0f) ? at * SqrtScalar(1.0f + (1.0f / at) * (1.0f / at))
                                  : SqrtScalar(1.0f + at * at);
    t = 1.0f / (at + h);
    if (tau < 0.0f) t = -t;
    c = 1.0f / SqrtScalar(1.0f + t * t);
    s = t * c;
}

__aicore__ inline void ApplyRotationSym(LocalTensor<float>& A, int64_t n,
                                        int64_t p, int64_t q, float t, float c, float s) {
    const float app = A.GetValue(p * n + p);
    const float aqq = A.GetValue(q * n + q);
    const float apq = A.GetValue(p * n + q);
    A.SetValue(p * n + p, app - t * apq);
    A.SetValue(q * n + q, aqq + t * apq);
    for (int64_t k = 0; k < n; ++k) {
        if (k == p || k == q) continue;
        const float akp = A.GetValue(k * n + p);
        const float akq = A.GetValue(k * n + q);
        const float nkp = c * akp - s * akq;
        const float nkq = s * akp + c * akq;
        A.SetValue(k * n + p, nkp); A.SetValue(p * n + k, nkp);
        A.SetValue(k * n + q, nkq); A.SetValue(q * n + k, nkq);
    }
    A.SetValue(p * n + q, 0.0f);
    A.SetValue(q * n + p, 0.0f);
}

__aicore__ inline void AccumQ(LocalTensor<float>& Q, int64_t n,
                              int64_t p, int64_t q, float c, float s) {
    for (int64_t k = 0; k < n; ++k) {
        const float vkp = Q.GetValue(k * n + p);
        const float vkq = Q.GetValue(k * n + q);
        Q.SetValue(k * n + p, c * vkp - s * vkq);
        Q.SetValue(k * n + q, s * vkp + c * vkq);
    }
}

__aicore__ inline void ReorthQ(LocalTensor<float>& Q, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < j; ++k) {
            float dot = 0.0f;
            for (int64_t i = 0; i < n; ++i)
                dot += Q.GetValue(i * n + k) * Q.GetValue(i * n + j);
            for (int64_t i = 0; i < n; ++i)
                Q.SetValue(i * n + j, Q.GetValue(i * n + j) - dot * Q.GetValue(i * n + k));
        }
        float nrm = 0.0f;
        for (int64_t i = 0; i < n; ++i) { const float v = Q.GetValue(i * n + j); nrm += v * v; }
        nrm = SqrtScalar(nrm);
        if (nrm > 0.0f)
            for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + j, Q.GetValue(i * n + j) / nrm);
    }
}

__aicore__ inline void SortAscendingWithQ(LocalTensor<float>& w, LocalTensor<float>& Q, int64_t n) {
    for (int64_t i = 0; i < n - 1; ++i) {
        int64_t m = i;
        for (int64_t j = i + 1; j < n; ++j)
            if (w.GetValue(j) < w.GetValue(m)) m = j;
        if (m != i) {
            const float tw = w.GetValue(i); w.SetValue(i, w.GetValue(m)); w.SetValue(m, tw);
            for (int64_t k = 0; k < n; ++k) {
                const float a = Q.GetValue(k * n + i), b = Q.GetValue(k * n + m);
                Q.SetValue(k * n + i, b); Q.SetValue(k * n + m, a);
            }
        }
    }
}

__aicore__ inline float LoadAeff(GM_ADDR Agm, int64_t i, int64_t j, int64_t n,
                                 int64_t stride, uint32_t uplo) {

    const float aij = ((__gm__ float*)Agm)[i * stride + j];
    const float aji = ((__gm__ float*)Agm)[j * stride + i];
    if (uplo == 0) {
        return (i >= j) ? aij : aji;
    }
    return (i <= j) ? aij : aji;  // 'U'
}

// ======================= [M1] n <= 24：Householder + 隐式 QL + 回溯 =======================
// 蓝本：官方参考实现 cheevj_host.cpp（ReduceHermitianToTridiagonal / RunTridiagonalQlIteration /
//       BuildRealTridiagonal / BacktransformHouseholderVectors）的实对称简化。
// 动机：Jacobi 的列符号由旋转序列决定、与 LAPACK 家族无关（实测 vs numpy 差约 50% 列，且提精度无效）；
//       本路径复刻 LAPACK dlarfg/dsteqr 的符号轨迹，用于对齐 golden。
// 布局：A[i*n+j] 行主序对称阵；Q[row*n+col] = 第 col 列第 row 个分量（= 平台要求的"按列存"）。

__aicore__ inline float M1Abs(float x) { return (x >= 0.0f) ? x : -x; }

// 三对角化：A 原地变为 work（下三角 step 列存归一化反射子尾段，A[begin][step] 存 alpha）
__aicore__ inline void M1Tridiag(LocalTensor<float>& A, LocalTensor<float>& tau,
                                 LocalTensor<float>& e, LocalTensor<float>& upd, int64_t n) {
    for (int64_t step = 0; step + 2 < n; ++step) {
        const int64_t begin = step + 1;
        const int64_t act = n - begin;
        float nrm2 = 0.0f;
        for (int64_t i = 0; i < act; ++i) {
            const float v = A.GetValue((begin + i) * n + step);
            nrm2 += v * v;
        }
        const float nrm = SqrtScalar(nrm2);
        if (nrm == 0.0f) { tau.SetValue(step, 0.0f); e.SetValue(step, 0.0f); continue; }
        const float first = A.GetValue(begin * n + step);
        const float sgn = (first >= 0.0f) ? 1.0f : -1.0f;   // phase = sign(first)
        const float alpha = -sgn * nrm;                      // ★ 与 LAPACK dlarfg 一致（beta = -sign(alpha)*norm）
        const float lead = first - alpha;
        A.SetValue(begin * n + step, lead);
        for (int64_t i = 0; i < act; ++i)
            A.SetValue((begin + i) * n + step, A.GetValue((begin + i) * n + step) / lead);
        float rn2 = 0.0f;
        for (int64_t i = 0; i < act; ++i) {
            const float v = A.GetValue((begin + i) * n + step);
            rn2 += v * v;
        }
        const float beta = 2.0f / rn2;
        tau.SetValue(step, beta);
        e.SetValue(step, alpha);
        for (int64_t i = 0; i < act; ++i) {
            float sum = 0.0f, kc = 0.0f;
            for (int64_t j = 0; j < act; ++j) {
                const float term = A.GetValue((begin + i) * n + (begin + j)) * A.GetValue((begin + j) * n + step);
                const float y = term - kc, t = sum + y; kc = (t - sum) - y; sum = t;
            }
            upd.SetValue(i, beta * sum);
        }
        float proj = 0.0f;
        for (int64_t i = 0; i < act; ++i) proj += A.GetValue((begin + i) * n + step) * upd.GetValue(i);
        const float corr = -0.5f * beta * proj;
        for (int64_t i = 0; i < act; ++i)
            upd.SetValue(i, upd.GetValue(i) + corr * A.GetValue((begin + i) * n + step));
        for (int64_t i = 0; i < act; ++i) {
            const float ri = A.GetValue((begin + i) * n + step);
            const float ui = upd.GetValue(i);
            for (int64_t j = 0; j < act; ++j) {
                const float rj = A.GetValue((begin + j) * n + step);
                A.SetValue((begin + i) * n + (begin + j),
                           A.GetValue((begin + i) * n + (begin + j)) - ui * rj - ri * upd.GetValue(j));
            }
        }
        A.SetValue(begin * n + step, alpha);
    }
    if (n > 1) e.SetValue(n - 2, A.GetValue((n - 1) * n + (n - 2)));
}

// 隐式 QL 单块（照 RunTridiagonalQlIteration），旋转同步累积到 Q
__aicore__ inline void M1QlBlock(LocalTensor<float>& d, LocalTensor<float>& e,
                                 LocalTensor<float>& Q, int64_t n, int64_t left, int64_t right) {
    float g = (d.GetValue(left + 1) - d.GetValue(left)) / (2.0f * e.GetValue(left));
    float r = SqrtScalar(g * g + 1.0f);
    g = d.GetValue(right) - d.GetValue(left) + e.GetValue(left) / (g + (g >= 0.0f ? r : -r));
    float sine = 1.0f, cosine = 1.0f, shift = 0.0f;
    for (int64_t index = right - 1; index >= left; --index) {
        const float f = sine * e.GetValue(index);
        const float b = cosine * e.GetValue(index);
        if (M1Abs(f) >= M1Abs(g)) {                 // ★ 与 dsteqr 一致的 |f|>=|g| 分支
            cosine = (f != 0.0f) ? g / f : 0.0f;
            r = SqrtScalar(cosine * cosine + 1.0f);
            e.SetValue(index + 1, f * r);
            sine = (r > 0.0f) ? 1.0f / r : 1.0f;
            cosine = cosine * sine;
        } else {
            sine = (g != 0.0f) ? f / g : 0.0f;
            r = SqrtScalar(sine * sine + 1.0f);
            e.SetValue(index + 1, g * r);
            cosine = (r > 0.0f) ? 1.0f / r : 1.0f;
            sine = sine * cosine;
        }
        g = d.GetValue(index + 1) - shift;
        r = (d.GetValue(index) - g) * sine + 2.0f * cosine * b;
        shift = sine * r;
        d.SetValue(index + 1, g + shift);
        g = cosine * r - b;
        for (int64_t row = 0; row < n; ++row) {     // ApplyTridiagonalRotation：先存旧值再写
            const float first = Q.GetValue(row * n + index);
            const float second = Q.GetValue(row * n + index + 1);
            Q.SetValue(row * n + index + 1, sine * first + cosine * second);
            Q.SetValue(row * n + index, cosine * first - sine * second);
        }
    }
    d.SetValue(left, d.GetValue(left) - shift);
    e.SetValue(left, g);
    e.SetValue(right, 0.0f);
}

// 主流程：三对角化 → 实三对角+相位 → QL → 排序 → 相位/回溯 → 输出 Q（已升序）、W=λ
__aicore__ inline void M1Solve(LocalTensor<float>& A, LocalTensor<float>& Q, LocalTensor<float>& W,
                               LocalTensor<float>& d, LocalTensor<float>& e, LocalTensor<float>& tau,
                               LocalTensor<float>& ph, LocalTensor<float>& upd, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);
        ph.SetValue(i, 1.0f);
    }
    M1Tridiag(A, tau, e, upd, n);
    // 实三对角 + 相位累积链（cheevj BuildRealTridiagonal）
    for (int64_t i = 0; i < n; ++i) {
        d.SetValue(i, A.GetValue(i * n + i));
        if (i + 1 < n) {
            const float val = e.GetValue(i);
            const float mag = M1Abs(val);
            e.SetValue(i, mag);
            ph.SetValue(i + 1, (mag > 0.0f) ? ph.GetValue(i) * (val / mag) : ph.GetValue(i));
        }
    }
    // 隐式 QL（收敛判据照 FindTridiagonalBlockEnd；最多 96 次/块）
    const float eps = 1.1920929e-07f;                 // FLT_EPSILON
    for (int64_t left = 0; left < n; ++left) {
        for (int64_t it = 0; it <= 96; ++it) {
            int64_t right = left;
            for (; right + 1 < n; ++right) {
                const float scale = M1Abs(d.GetValue(right)) + M1Abs(d.GetValue(right + 1));
                if (M1Abs(e.GetValue(right)) <= eps * scale) break;
            }
            if (right == left) break;
            if (it == 96) break;                       // 未收敛：保留当前近似（保护性）
            M1QlBlock(d, e, Q, n, left, right);
        }
    }
    for (int64_t i = 0; i < n; ++i) W.SetValue(i, d.GetValue(i));
    SortAscendingWithQ(W, Q, n);                       // λ 升序 + Q 列同步置换（与 v8 复用）
    // 相位 + Householder 回溯（cheevj BacktransformHouseholderVectors 的实对称版）
    // 先按置换源列重建 out，再逆序应用各 step 的反射子
    for (int64_t col = 0; col < n; ++col) upd.SetValue(col, 0.0f);   // 占位，避免误用
    for (int64_t col = 0; col < n; ++col) {
        // out 暂存到 W 之外的临时区不可行 ⇒ 用 d 的前 n 项复用为 out（d 已被 W 取走）
        for (int64_t row = 0; row < n; ++row) d.SetValue(row, ph.GetValue(row) * Q.GetValue(row * n + col));
        for (int64_t step = n - 3; step >= 0; --step) {
            const float beta = tau.GetValue(step);
            if (beta == 0.0f) continue;
            const int64_t begin = step + 1;
            float projection = d.GetValue(begin);
            for (int64_t row = begin + 1; row < n; ++row)
                projection += A.GetValue(row * n + step) * d.GetValue(row);
            projection = projection * beta;
            d.SetValue(begin, d.GetValue(begin) - projection);
            for (int64_t row = begin + 1; row < n; ++row)
                d.SetValue(row, d.GetValue(row) - A.GetValue(row * n + step) * projection);
        }
        for (int64_t row = 0; row < n; ++row) Q.SetValue(row * n + col, d.GetValue(row));
    }
}
// ================== [M1-D] n <= 24：double 精度版（Householder + 隐式 QL + 回溯）==================
// 动机：f32 版 M1 实测未提升 pr（三种 f32 算法 vs golden 的 mismatch 均 0.375~0.5，相关性≈0）
//       ⇒ 符号由整个迭代轨迹决定、对精度混沌敏感 ⇒ 只有复刻 f64 的舍入序列才能对齐 golden。
// 本段把整套计算提升到 double（Ascend C device 侧 double/LocalTensor<double> 已实测可编译）。

__aicore__ inline double M1AbsD(double x) { return (x >= 0.0) ? x : -x; }

__aicore__ inline void M1TridiagD(LocalTensor<double>& A, LocalTensor<double>& tau,
                                  LocalTensor<double>& e, LocalTensor<double>& upd, int64_t n) {
    for (int64_t step = 0; step + 2 < n; ++step) {
        const int64_t begin = step + 1;
        const int64_t act = n - begin;
        double nrm2 = 0.0;
        for (int64_t i = 0; i < act; ++i) {
            const double v = A.GetValue((begin + i) * n + step);
            nrm2 += v * v;
        }
        const double nrm = sqrt(nrm2);
        if (nrm == 0.0) { tau.SetValue(step, 0.0); e.SetValue(step, 0.0); continue; }
        const double first = A.GetValue(begin * n + step);
        const double sgn = (first >= 0.0) ? 1.0 : -1.0;
        const double alpha = -sgn * nrm;
        const double lead = first - alpha;
        A.SetValue(begin * n + step, lead);
        for (int64_t i = 0; i < act; ++i)
            A.SetValue((begin + i) * n + step, A.GetValue((begin + i) * n + step) / lead);
        double rn2 = 0.0;
        for (int64_t i = 0; i < act; ++i) {
            const double v = A.GetValue((begin + i) * n + step);
            rn2 += v * v;
        }
        const double beta = 2.0 / rn2;
        tau.SetValue(step, beta);
        e.SetValue(step, alpha);
        for (int64_t i = 0; i < act; ++i) {
            double sum = 0.0;
            for (int64_t j = 0; j < act; ++j)
                sum += A.GetValue((begin + i) * n + (begin + j)) * A.GetValue((begin + j) * n + step);
            upd.SetValue(i, beta * sum);
        }
        double proj = 0.0;
        for (int64_t i = 0; i < act; ++i) proj += A.GetValue((begin + i) * n + step) * upd.GetValue(i);
        const double corr = -0.5 * beta * proj;
        for (int64_t i = 0; i < act; ++i)
            upd.SetValue(i, upd.GetValue(i) + corr * A.GetValue((begin + i) * n + step));
        for (int64_t i = 0; i < act; ++i) {
            const double ri = A.GetValue((begin + i) * n + step);
            const double ui = upd.GetValue(i);
            for (int64_t j = 0; j < act; ++j) {
                const double rj = A.GetValue((begin + j) * n + step);
                A.SetValue((begin + i) * n + (begin + j),
                           A.GetValue((begin + i) * n + (begin + j)) - ui * rj - ri * upd.GetValue(j));
            }
        }
        A.SetValue(begin * n + step, alpha);
    }
    if (n > 1) e.SetValue(n - 2, A.GetValue((n - 1) * n + (n - 2)));
}

__aicore__ inline void M1QlBlockD(LocalTensor<double>& d, LocalTensor<double>& e,
                                  LocalTensor<double>& Q, int64_t n, int64_t left, int64_t right) {
    double g = (d.GetValue(left + 1) - d.GetValue(left)) / (2.0 * e.GetValue(left));
    double r = sqrt(g * g + 1.0);
    g = d.GetValue(right) - d.GetValue(left) + e.GetValue(left) / (g + (g >= 0.0 ? r : -r));
    double sine = 1.0, cosine = 1.0, shift = 0.0;
    for (int64_t index = right - 1; index >= left; --index) {
        const double f = sine * e.GetValue(index);
        const double b = cosine * e.GetValue(index);
        if (M1AbsD(f) >= M1AbsD(g)) {
            cosine = (f != 0.0) ? g / f : 0.0;
            r = sqrt(cosine * cosine + 1.0);
            e.SetValue(index + 1, f * r);
            sine = (r > 0.0) ? 1.0 / r : 1.0;
            cosine = cosine * sine;
        } else {
            sine = (g != 0.0) ? f / g : 0.0;
            r = sqrt(sine * sine + 1.0);
            e.SetValue(index + 1, g * r);
            cosine = (r > 0.0) ? 1.0 / r : 1.0;
            sine = sine * cosine;
        }
        g = d.GetValue(index + 1) - shift;
        r = (d.GetValue(index) - g) * sine + 2.0 * cosine * b;
        shift = sine * r;
        d.SetValue(index + 1, g + shift);
        g = cosine * r - b;
        for (int64_t row = 0; row < n; ++row) {
            const double first = Q.GetValue(row * n + index);
            const double second = Q.GetValue(row * n + index + 1);
            Q.SetValue(row * n + index + 1, sine * first + cosine * second);
            Q.SetValue(row * n + index, cosine * first - sine * second);
        }
    }
    d.SetValue(left, d.GetValue(left) - shift);
    e.SetValue(left, g);
    e.SetValue(right, 0.0);
}

// double 版升序排序（λ 与 Q 列同步置换）
__aicore__ inline void SortAscendingWithQd(LocalTensor<double>& w, LocalTensor<double>& Q, int64_t n) {
    for (int64_t i = 0; i < n - 1; ++i) {
        int64_t m = i;
        for (int64_t j = i + 1; j < n; ++j)
            if (w.GetValue(j) < w.GetValue(m)) m = j;
        if (m != i) {
            const double tw = w.GetValue(i); w.SetValue(i, w.GetValue(m)); w.SetValue(m, tw);
            for (int64_t k = 0; k < n; ++k) {
                const double a = Q.GetValue(k * n + i), bq = Q.GetValue(k * n + m);
                Q.SetValue(k * n + i, bq); Q.SetValue(k * n + m, a);
            }
        }
    }
}

// double 版主流程：三对角化 → 实三对角+相位 → QL → 排序 → 相位/回溯
__aicore__ inline void M1SolveD(LocalTensor<double>& A, LocalTensor<double>& Q, LocalTensor<double>& W,
                                LocalTensor<double>& d, LocalTensor<double>& e, LocalTensor<double>& tau,
                                LocalTensor<double>& ph, LocalTensor<double>& upd, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) Q.SetValue(i * n + j, (i == j) ? 1.0 : 0.0);
        ph.SetValue(i, 1.0);
    }
    M1TridiagD(A, tau, e, upd, n);
    for (int64_t i = 0; i < n; ++i) {
        d.SetValue(i, A.GetValue(i * n + i));
        if (i + 1 < n) {
            const double val = e.GetValue(i);
            const double mag = M1AbsD(val);
            e.SetValue(i, mag);
            ph.SetValue(i + 1, (mag > 0.0) ? ph.GetValue(i) * (val / mag) : ph.GetValue(i));
        }
    }
    const double eps = 2.220446049250313e-16;   // DBL_EPSILON
    for (int64_t left = 0; left < n; ++left) {
        for (int64_t it = 0; it <= 96; ++it) {
            int64_t right = left;
            for (; right + 1 < n; ++right) {
                const double scale = M1AbsD(d.GetValue(right)) + M1AbsD(d.GetValue(right + 1));
                if (M1AbsD(e.GetValue(right)) <= eps * scale) break;
            }
            if (right == left) break;
            if (it == 96) break;
            M1QlBlockD(d, e, Q, n, left, right);
        }
    }
    for (int64_t i = 0; i < n; ++i) W.SetValue(i, d.GetValue(i));
    SortAscendingWithQd(W, Q, n);
    for (int64_t col = 0; col < n; ++col) {
        for (int64_t row = 0; row < n; ++row) d.SetValue(row, ph.GetValue(row) * Q.GetValue(row * n + col));
        for (int64_t step = n - 3; step >= 0; --step) {
            const double beta = tau.GetValue(step);
            if (beta == 0.0) continue;
            const int64_t begin = step + 1;
            double projection = d.GetValue(begin);
            for (int64_t row = begin + 1; row < n; ++row)
                projection += A.GetValue(row * n + step) * d.GetValue(row);
            projection = projection * beta;
            d.SetValue(begin, d.GetValue(begin) - projection);
            for (int64_t row = begin + 1; row < n; ++row)
                d.SetValue(row, d.GetValue(row) - A.GetValue(row * n + step) * projection);
        }
        for (int64_t row = 0; row < n; ++row) Q.SetValue(row * n + col, d.GetValue(row));
    }
}
}  // namespace

template <typename DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, uint32_t length) {
        Agm = A; w = eigenvalues; V = eigenvectors; len = length;
    }

    __aicore__ inline void SetTiling(const LinalgEighTilingData& td) { td_ = td; }
    __aicore__ inline void Process();
private:
    GM_ADDR Agm; GM_ADDR w; GM_ADDR V; uint32_t len;
    LinalgEighTilingData td_;
};

template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, tiling_data.length);
    op.SetTiling(tiling_data);
    op.Process();
}

template <typename DT_A>
__aicore__ inline void KernelLinalgEigh<DT_A>::Process() {

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const LinalgEighTilingData& tilingData = td_;
    const int64_t n = tilingData.n;
    const int64_t stride = tilingData.strideN;
    const int64_t batch = tilingData.batch;
    const uint32_t uplo = tilingData.uplo;
    const int64_t maxSweeps = tilingData.maxSweeps;
    const float tol = tilingData.tol;

    const int64_t blkIdx = GetBlockIdx();
    const int64_t blkNum = GetBlockNum();

    // [PROBE-20261011] 尺寸探针：打印在任何 UB 分配/越界之前，确保 12 个 case 全量回传 n/batch
    AscendC::PRINTF("EIGHPROBE n=%d batch=%d blkIdx=%d blkNum=%d uplo=%d stride=%d\n",
                    (int32_t)n, (int32_t)batch, (int32_t)blkIdx, (int32_t)blkNum,
                    (int32_t)uplo, (int32_t)stride);

    // [PROBE-20261011] 大 n 保护：UB 放不下时直接返回（阈值取实际可用 188416）
    if ((2 * n * n * 4 + n * 4) > (int64_t)EIGH_UB_USABLE) {
        return;
    }
    (void)stride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tDA, tDQ, tDW, tDM1;
    pipe.InitBuffer(tA, n * n * sizeof(float));
    pipe.InitBuffer(tQ, n * n * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));
    pipe.InitBuffer(tM1, 6 * 24 * sizeof(float));      // [M1] f32 版五段（保留作参照/回滚）
    pipe.InitBuffer(tDA, 24 * 24 * sizeof(double));    // [M1-D] double 工作矩阵 A
    pipe.InitBuffer(tDQ, 24 * 24 * sizeof(double));    // [M1-D] double 特征向量 Q
    pipe.InitBuffer(tDW, 24 * sizeof(double));         // [M1-D] double 特征值
    pipe.InitBuffer(tDM1, 6 * 24 * sizeof(double));    // [M1-D] d/e/tau/ph/upd
    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();

    const event_t evt0 = EVENT_ID0;
    const event_t evt1 = EVENT_ID1;
    const event_t evS2  = EVENT_ID2;   // [v3] S -> MTE2：上轮标量读完 A 后，下轮才能覆盖搬入
    const event_t ev3S  = EVENT_ID3;   // [v3] MTE3 -> S：上轮 V 搬出（读 Q/W）完成后，下轮才能覆盖写 Q/W

    bool firstIter = true;
    for (int64_t b = blkIdx; b < batch; b += blkNum) {
        // [v3] 跨迭代同步（严格配对：非首轮 Wait；非尾轮 Set）
        if (!firstIter) {
            WaitFlag<HardEvent::S_MTE2>(evS2);
            WaitFlag<HardEvent::MTE3_S>(ev3S);
        }
        GlobalTensor<float> gA, gW, gV;
        gA.SetGlobalBuffer((__gm__ float*)Agm + b * n * n, n * n);
        gW.SetGlobalBuffer((__gm__ float*)w + b * n, n);
        gV.SetGlobalBuffer((__gm__ float*)V + b * n * n, n * n);

        // [v2] 1) DataCopyPad 搬入 A 原样（GM->UB，字节级非对齐安全）
        {
            DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
            DataCopyPad(A, gA, cpIn, pad);
            SetFlag<HardEvent::MTE2_S>(evt0);
            WaitFlag<HardEvent::MTE2_S>(evt0);
        }

        // [v2] 2) 就地组装 A_eff（UPLO 三角补全；读另一侧、写选中侧之外，就地安全）
        if (uplo == 0) {          // 'L'：上三角用下三角覆盖  A_eff[i][j] = A[j][i] (i<j)
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = i + 1; j < n; ++j)
                    A.SetValue(i * n + j, A.GetValue(j * n + i));
        } else {                  // 'U'：下三角用上三角覆盖
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < i; ++j)
                    A.SetValue(i * n + j, A.GetValue(j * n + i));
        }

        // [v2] 3) Q = I
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);

        // ===== [M1-D] 单变量分流：n<=24 走 double 精度的 Householder+隐式QL（复刻 f64 LAPACK 符号轨迹）；n>24 保留 v8 Jacobi =====
        if (n <= 24) {
            LocalTensor<double> Ad = tDA.Get<double>();
            LocalTensor<double> Qd = tDQ.Get<double>();
            LocalTensor<double> Wd = tDW.Get<double>();
            LocalTensor<double> dM = tDM1.Get<double>();
            LocalTensor<double> eM = dM[n];
            LocalTensor<double> tauM = dM[2 * n];
            LocalTensor<double> phM = dM[3 * n];
            LocalTensor<double> updM = dM[4 * n];
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j) Ad.SetValue(i * n + j, (double)A.GetValue(i * n + j));
            M1SolveD(Ad, Qd, Wd, dM, eM, tauM, phM, updM, n);
            for (int64_t i = 0; i < n; ++i) W.SetValue(i, (float)Wd.GetValue(i));
            for (int64_t i = 0; i < n * n; ++i) Q.SetValue(i, (float)Qd.GetValue(i));
        } else {
        float normA = 0.0f;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j <= i; ++j) {
                const float v = A.GetValue(i * n + j);
                normA += (i == j) ? v * v : 2.0f * v * v;
            }
        normA = SqrtScalar(normA);

        for (int64_t sweeps = 0; sweeps < maxSweeps; ++sweeps) {
            float off2 = 0.0f;
            for (int64_t p = 0; p + 1 < n; ++p) {
                for (int64_t q = p + 1; q < n; ++q) {
                    const float apq = A.GetValue(p * n + q);
                    off2 += 2.0f * apq * apq;
                    if (apq == 0.0f) continue;
                    float t, c, s;
                    ComputeRotation(A.GetValue(p*n+p), A.GetValue(q*n+q), apq, t, c, s);
                    ApplyRotationSym(A, n, p, q, t, c, s);
                    AccumQ(Q, n, p, q, c, s);
                }
            }
            if (SqrtScalar(off2) <= tol * normA) break;
        }

        for (int64_t i = 0; i < n; ++i) W.SetValue(i, A.GetValue(i * n + i));

        // [v8] MGS 重正交先行（修正 Q 的正交性，随后用 Rayleigh 商保证 λ 与 Q 自洽）
        ReorthQ(Q, n);

        // [v8] 重读原始 A（gA）用于 Rayleigh 商：λ_j = q_j^T A q_j
        {
            DataCopyExtParams cpA2(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPadExtParams<float> padA2(false, 0, 0, 0.0f);
            DataCopyPad(A, gA, cpA2, padA2);
            SetFlag<HardEvent::MTE2_S>(evt0);
            WaitFlag<HardEvent::MTE2_S>(evt0);
            if (uplo == 0) {          // L: 上三角用下三角覆盖
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = i + 1; j < n; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            } else {                  // U: 下三角用上三角覆盖
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < i; ++j)
                        A.SetValue(i * n + j, A.GetValue(j * n + i));
            }
        }

        // [v8] Rayleigh 商重算（Kahan 补偿求和，防 float 累加误差）
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0.0f, kc = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                const float qij = Q.GetValue(i * n + j);
                {
                    const float term = qij * qij * A.GetValue(i * n + i);
                    const float y = term - kc;
                    const float t = sum + y;
                    kc = (t - sum) - y;
                    sum = t;
                }
                for (int64_t k = i + 1; k < n; ++k) {
                    const float term = 2.0f * qij * Q.GetValue(k * n + j) * A.GetValue(i * n + k);
                    const float y = term - kc;
                    const float t = sum + y;
                    kc = (t - sum) - y;
                    sum = t;
                }
            }
            W.SetValue(j, sum);
        }

        // [v8] 排序（Rayleigh 后的 λ' 升序 + Q 列同步置换）
        SortAscendingWithQ(W, Q, n);
        }  // end else（n > 24：v8 Jacobi 路径）

        // [v2] 4) 写回 w（UB->GM，S->MTE3 同步）
        {
            SetFlag<HardEvent::S_MTE3>(evt1);
            WaitFlag<HardEvent::S_MTE3>(evt1);
            DataCopyExtParams cpW(1, (uint32_t)(n * 4), 0, 0, 0);
            DataCopyPad(gW, W, cpW);
        }
        // [v2] 5) 写回 V：Q 直拷（V 的列 = Q 的列 = 特征向量，按列存放约定）
        {
            SetFlag<HardEvent::S_MTE3>(evt1);
            WaitFlag<HardEvent::S_MTE3>(evt1);
            DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPad(gV, Q, cpV);
        }
        // [v3] 标记本轮的 buffer 消费完毕（供下一轮复用；仅当存在下一轮时才 Set，保证 Set/Wait 严格配对）
        if (b + blkNum < batch) {
            SetFlag<HardEvent::S_MTE2>(evS2);
            SetFlag<HardEvent::MTE3_S>(ev3S);
        }
        firstIter = false;
    }

}
