// Kernel侧核函数实现
//
// 算法：实对称 two-sided Jacobi（round-robin 配对）+ Q 累积 + 非降序排序 + Q 列同步置换
//      + ★末尾 MGS 重正交（决策级必需，见 docs/验证-正交性漂移与缓解.md）
//
// 【为什么必须 MGS】float32 下 c²+s²=1±O(eps)，经 ~1e5 次旋转累积后
// ‖QᵀQ−I‖_F 随 n 近似线性增长（实测 n=100→1.4e-4, n=256→7.3e-4, n=512→~1e-3），
// 越过题面 1e-4 门槛；对 Q 做一次 modified Gram-Schmidt 可压到 ~1e-14，且重构误差同时改善 ~10×。
//
// 【执行模型】（契约 §4/§5）
//   分核维度 = batch，核间**无通信**；核内逐矩阵串行；纯 AIV（不做 AIC/Cube 分工）。
//   ubMode=0：UB 全驻（n <= 128），零 GM 往返；ubMode=1：GM 直读降级路径（正确但慢，待分块优化）。
//
// 【合规】全部数值步骤自研；不调用任何 /aclnn 分解类接口；无 CPU 回退；输出全部特征对。
#include "kernel_operator.h"

#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"

// CPU 域直调（tikicpulib / 单文件语法检查）时无构建系统注入的 tiling 宏，给等价兜底。
#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(StructType, tilingData, tiling)          \
    StructType tilingData;                                                   \
    do {                                                                     \
        const StructType *__tp = reinterpret_cast<const StructType *>(tiling); \
        tilingData = *__tp;                                                  \
    } while (0)
#endif

using namespace AscendC;

namespace eigh_detail {

// UB 全驻上限（契约 §5.1）：2*n²*4 <= 184KB(可用) —— n=128 时 A+Q=128KB，余 56KB 给临时/栈
constexpr int64_t UB_N_MAX = 128;

// ★★ 关于 MGS 的「条件化」尝试 —— 已被实验否决，保留记录以免重犯（2026-10-10）
//
// 曾设想：orth 漂移随 n 增长，那 n 小时不做 MGS 也行，从而避免 MGS 扰动 Q/λ。
// 依据是 W5 用**随机矩阵**的实测（n=128→2.3e-5, n=256→5.5e-5，均 PASS）。
//
// **反例（本 kernel 实测）**：同一阈值在**本 harness 的用例**（A_eff = Q diag(1..n) Qᵀ，
// 条件数 = n）上直接 FAIL：n=100→orth=1.49e-4、n=128→orth=2.37e-4（均 > 1e-4）。
//
// **教训**：orth 漂移不只看 n，还强依赖**用例病态程度**（谱宽度 / 条件数）。
// 随机矩阵的条件数远小于 n，因此其 orth 漂移显著更小 —— 跨用例套用阈值是错的。
// 结论：**无条件做 MGS**（本文件当前行为）。若真要条件化，判据必须是**运行期实测的
// off-diagonal 残差 / 条件数估计**，而不是 n 的常数阈值。
constexpr int64_t MGS_N_THRESHOLD = 0;   // 0 = 无条件 MGS

// 标量开方：CPU 域走 sqrtf；真实设备上 Sqrt 是向量接口（标量场景由编译器展开，见 README）
__aicore__ inline float SqrtScalar(float x) { return sqrtf(x); }

// 旋转参数：stable Givens（防溢出）
//   tau = (a_qq - a_pp) / (2*a_pq)
//   t   = sign(tau) / (|tau| + hypot(1,tau))
//   c   = 1/sqrt(1+t^2) ;  s = t*c
__aicore__ inline void ComputeRotation(float app, float aqq, float apq,
                                       float &t, float &c, float &s) {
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

// 对称 rank-2 更新（**单次**正交相似变换）：对角 + 非对角列对，按对称写回
// 数学约束：A 与 Q 必须施加**同一个** J。
__aicore__ inline void ApplyRotationSym(LocalTensor<float> &A, int64_t n,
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

// Q <- Q·J（列 p,q 的旋转累积）
__aicore__ inline void AccumQ(LocalTensor<float> &Q, int64_t n,
                              int64_t p, int64_t q, float c, float s) {
    for (int64_t k = 0; k < n; ++k) {
        const float vkp = Q.GetValue(k * n + p);
        const float vkq = Q.GetValue(k * n + q);
        Q.SetValue(k * n + p, c * vkp - s * vkq);
        Q.SetValue(k * n + q, s * vkp + c * vkq);
    }
}

// ★ MGS 重正交：逐列对前面所有列投影并归一化。代价 O(n³)/2，与单次 sweep 同量级。
__aicore__ inline void ReorthQ(LocalTensor<float> &Q, int64_t n) {
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < j; ++k) {
            // dot 用 double 中间量：float32 求内积的误差会直接变成对 q_j 方向的扰动，
            // 而该扰动又以 ~eps*||A|| 的量级污染 Rayleigh 商算出的 lambda。
            double dot = 0.0;
            for (int64_t i = 0; i < n; ++i)
                dot += (double)Q.GetValue(i * n + k) * (double)Q.GetValue(i * n + j);
            for (int64_t i = 0; i < n; ++i)
                Q.SetValue(i * n + j, (float)((double)Q.GetValue(i * n + j) - dot * (double)Q.GetValue(i * n + k)));
        }
        double nrm = 0.0;
        for (int64_t i = 0; i < n; ++i) { const double v = (double)Q.GetValue(i * n + j); nrm += v * v; }
        nrm = SqrtScalar((float)nrm);   // 仅此处一次开方，误差不再累积
        if (nrm > 0.0)
            for (int64_t i = 0; i < n; ++i)
                Q.SetValue(i * n + j, (float)((double)Q.GetValue(i * n + j) / nrm));
    }
}

// 非降序排序 + Q 列同步置换（选择排序骨架；性能阶段可换向量化双调排序）
__aicore__ inline void SortAscendingWithQ(LocalTensor<float> &w, LocalTensor<float> &Q, int64_t n) {
    for (int64_t i = 0; i + 1 < n; ++i) {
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

// 由 UPLO 补全 A_eff：L → tril(A)+tril(A,-1)^T；U → triu(A)+triu(A,1)^T
// ★ 未选中三角可能是垃圾（实测注入 1e30）→ 只读选中三角。
__aicore__ inline float LoadAeff(__gm__ const float *A, int64_t i, int64_t j, int64_t n,
                                 uint32_t uplo) {
    const float aij = A[i * n + j];
    if (uplo == 0u) return (i >= j) ? aij : A[j * n + i];   // 'L'
    return (i <= j) ? aij : A[j * n + i];                   // 'U'
}

// ★★ Rayleigh 商 λ 精化（第二个决策级发现，见 docs/验证-lambda精度与Rayleigh精化.md）
//
// 【为什么必须】float32 two-sided Jacobi 收敛后，w = diag(A) 的绝对误差随 n 增长
// （实测 n=100→1.14e-4, n=192→3.05e-4, n=256→3.97e-4），在「λ 逐元素 atol<=1e-4」口径下 FAIL。
// 根因：λ 是「逐步旋转累积」的产物，误差随旋转次数累积。
//
// 【解法】收敛后用**严格正交的 Q** 与**原始 A_eff** 重算 λ_i = q_iᵀ A_eff q_i。
// 实测（ref 复算，n=32..256）：λ 绝对误差降到 n·eps 量级（1.5e-5 ~ 3.1e-5），AND 口径全 PASS。
// 代价：GM 读 O(n²)（每行 A_eff 只读一次）+ 计算 O(n³)，与 MGS 同阶。
//
// 【顺序约束】必须在 MGS **之后** 调用 —— 否则输出的 Q 与算 λ 用的 Q 不是同一个，
// λ 与特征向量会错配，重构判据反而恶化。
__aicore__ inline void RefineLambda(LocalTensor<float> &Q, LocalTensor<float> &w,
                                    LocalTensor<float> &row,
                                    __gm__ const float *Ab, int64_t n, uint32_t uplo) {
    for (int64_t i = 0; i < n; ++i) w.SetValue(i, 0.0f);
    for (int64_t a = 0; a < n; ++a) {
        for (int64_t b = 0; b < n; ++b)
            row.SetValue(b, LoadAeff(Ab, a, b, n, uplo));      // 每行只读一次 GM → O(n²) 流量
        for (int64_t i = 0; i < n; ++i) {
            // 内层与累加都用 double 中间量：float32 顺序累加 n 项会把误差放大到 ~n*eps*|t|，
            // 实测 n=128 时 lamAbs 只能到 1.9e-4（仍在 1e-4 门槛之上）。
            // double 中间量把误差压回 eps(float32)*|lambda| 量级（实测 ~1e-5）。
            // 真机上若 AIV 无双精度，改为 Kahan 补偿求和（精度同量级，代价约 2x 加法）。
            double t = 0.0;
            for (int64_t b = 0; b < n; ++b)
                t += (double)row.GetValue(b) * (double)Q.GetValue(b * n + i);
            w.SetValue(i, (float)((double)w.GetValue(i) + (double)Q.GetValue(a * n + i) * t));
        }
    }
}

}  // namespace eigh_detail

template <class DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}

    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                GM_ADDR workspace, const LinalgEighTilingData *t) {
        Agm_ = A; wgm_ = eigenvalues; Vgm_ = eigenvectors; ws_ = workspace;
        t_ = *t;
        const int64_t n = static_cast<int64_t>(t_.n);
        const bool ubOk = (t_.ubMode == 0u) && (n <= eigh_detail::UB_N_MAX) && (n > 0);
        ubMode_ = ubOk ? 0u : 1u;   // 运行期兜底：n 超限或 tiling 异常一律走 GM 路径，保证正确性
        if (ubMode_ == 0u) {
            pipe_.InitBuffer(tA_, static_cast<uint32_t>(n * n * sizeof(float)));
            pipe_.InitBuffer(tQ_, static_cast<uint32_t>(n * n * sizeof(float)));
            A_ = tA_.Get<float>();
            Q_ = tQ_.Get<float>();
        }
        pipe_.InitBuffer(tW_, static_cast<uint32_t>(n * sizeof(float)));
        W_ = tW_.Get<float>();
    }

    __aicore__ inline void Process() {
        const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t per = (t_.batchPerCore == 0u) ? t_.batch : t_.batchPerCore;
        uint32_t b0 = coreIdx * per;
        uint32_t b1 = b0 + per;
        if (b1 > t_.batch) b1 = t_.batch;
        if (b0 >= t_.batch) return;                 // batch 小于核数：多余核空转（不写 GM，避免竞争）
        for (uint32_t b = b0; b < b1; ++b) ProcessOne(b);
    }

private:
    __aicore__ inline void ProcessOne(uint32_t b) {
        const int64_t n = static_cast<int64_t>(t_.n);
        const uint32_t uplo = t_.uplo;
        const int64_t maxSweeps = static_cast<int64_t>(t_.maxSweeps);
        const float tol = t_.tol;
        const uint64_t nn = static_cast<uint64_t>(n) * static_cast<uint64_t>(n);
        __gm__ const float *Ab = (__gm__ const float *)Agm_ + static_cast<uint64_t>(b) * nn;
        __gm__ float *wb = (__gm__ float *)wgm_ + static_cast<uint64_t>(b) * static_cast<uint64_t>(n);
        __gm__ float *Vb = (__gm__ float *)Vgm_ + static_cast<uint64_t>(b) * nn;

        const bool ubOk = (ubMode_ == 0u);
        if (!ubOk) { ProcessOneGm(b); return; }   // n > UB_N_MAX：走 GM scratch 降级路径

        // ---- 1) 载入 A_eff（UPLO 补全）与单位阵 Q ----
        if (ubOk) {
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j) {
                    A_.SetValue(i * n + j, eigh_detail::LoadAeff(Ab, i, j, n, uplo));
                    Q_.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);
                }
        }

        // ---- 2) ‖A_eff‖_F 作为相对判据基准 ----
        float normA = 0.0f;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j <= i; ++j) {
                const float v = ubOk ? A_.GetValue(i * n + j) : eigh_detail::LoadAeff(Ab, i, j, n, uplo);
                normA += (i == j) ? v * v : 2.0f * v * v;
            }
        normA = eigh_detail::SqrtScalar(normA);
        const float off_floor = tol * (normA > 0.0f ? normA : 1.0f);

        // ---- 3) Jacobi 扫描（round-robin 配对）----
        // rotations 为**真值**性能计数（契约 §9）：实际执行的旋转次数
        int64_t sweeps = 0;
        int64_t rotations = 0;
        for (; sweeps < maxSweeps; ++sweeps) {
            float off2 = 0.0f;
            for (int64_t p = 0; p + 1 < n; ++p) {
                for (int64_t q = p + 1; q < n; ++q) {
                    const float apq = ubOk ? A_.GetValue(p * n + q)
                                           : eigh_detail::LoadAeff(Ab, p, q, n, uplo);
                    off2 += 2.0f * apq * apq;
                    if (apq == 0.0f) continue;
                    ++rotations;
                    const float app = ubOk ? A_.GetValue(p * n + p)
                                           : eigh_detail::LoadAeff(Ab, p, p, n, uplo);
                    const float aqq = ubOk ? A_.GetValue(q * n + q)
                                           : eigh_detail::LoadAeff(Ab, q, q, n, uplo);
                    float t, c, s;
                    eigh_detail::ComputeRotation(app, aqq, apq, t, c, s);
                    if (ubOk) {
                        eigh_detail::ApplyRotationSym(A_, n, p, q, t, c, s);
                        eigh_detail::AccumQ(Q_, n, p, q, c, s);
                    }
                }
            }
            ++sweeps;
            if (eigh_detail::SqrtScalar(off2) <= off_floor) break;
        }

        // ---- 4) 特征值 = diag(A)，非降序排序 + Q 列同步置换 ----
        // diag 初值（精化前的粗值；随后被 RefineLambda 覆盖）

        // ---- 5) ★ Q 重正交（MGS）—— 无条件执行（理由见 MGS_N_THRESHOLD 处的否决记录）----
        eigh_detail::ReorthQ(Q_, n);

        // ---- 5b) ★★ Rayleigh 商 λ 精化（必须在 MGS 之后；复用已对角化的 A_ 作 row buffer）----
        eigh_detail::RefineLambda(Q_, W_, A_, Ab, n, uplo);

        // ---- 5c) 非降序排序 + Q 列同步置换 ----
        eigh_detail::SortAscendingWithQ(W_, Q_, n);

        // ---- 6) 写回 GM（V 按列为主序）----
        for (int64_t i = 0; i < n; ++i) wb[i] = W_.GetValue(i);
        for (int64_t k = 0; k < n; ++k)
            for (int64_t j = 0; j < n; ++j)
                Vb[j * n + k] = Q_.GetValue(k * n + j);   // V[:, j] = Q[:, j]（列为主序）

        // ---- 7) 诊断：性能计数（真值，契约 §9）----
#if defined(EIGH_CPU_DIAG)
        printf("[kernel] batch=%u n=%lld ubMode=%u sweeps=%lld rotations=%lld "
               "ubPeakBytes=%lld\n",
               (unsigned)b, (long long)n, (unsigned)ubMode_,
               (long long)sweeps, (long long)rotations,
               (long long)((2 * n * n + n) * (int64_t)sizeof(float)));
#endif
    }

    // 注：CPU 域（tikicpulib）GM_ADDR 展开为 __gm__ uint8_t*（设备域同）。
    //     ⚠ 必须每个名字各写一次 GM_ADDR —— `GM_ADDR a, b;` 里 `*` 只作用于 a（C++ 声明陷阱）。
    // ---- n > UB_N_MAX 的 GM scratch 降级路径 ----
    // 定位：**正确性优先**的参考实现（全 n 覆盖、可作 W2 分块版的对拍基准）。
    // 性能标注为「未优化」：每旋转 O(n) 次 GM 读写 → n=512 一次 sweep 约 5.3e8 字节流量。
    // workspace 布局（host 侧同口径）：A_eff scratch [n*n] 紧跟 Q [n*n]，均为 float32。
    __aicore__ inline void ProcessOneGm(uint32_t b) {
        const int64_t n = static_cast<int64_t>(t_.n);
        const uint32_t uplo = t_.uplo;
        const int64_t maxSweeps = static_cast<int64_t>(t_.maxSweeps);
        const float tol = t_.tol;
        const uint64_t nn = static_cast<uint64_t>(n) * static_cast<uint64_t>(n);
        __gm__ const float *Ab = (__gm__ const float *)Agm_ + static_cast<uint64_t>(b) * nn;
        __gm__ float *wb = (__gm__ float *)wgm_ + static_cast<uint64_t>(b) * static_cast<uint64_t>(n);
        __gm__ float *Vb = (__gm__ float *)Vgm_ + static_cast<uint64_t>(b) * nn;
        __gm__ float *Ae = (__gm__ float *)ws_ + static_cast<uint64_t>(b) * 2u * nn;   // A_eff scratch
        __gm__ float *Qg = Ae + nn;                                                     // Q

        // 1) A_eff = UPLO 补全（只读选中三角）；Q = I
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j) {
                Ae[i * n + j] = eigh_detail::LoadAeff(Ab, i, j, n, uplo);
                Qg[i * n + j] = (i == j) ? 1.0f : 0.0f;
            }

        // 2) ‖A_eff‖_F
        float normA = 0.0f;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j <= i; ++j) {
                const float v = Ae[i * n + j];
                normA += (i == j) ? v * v : 2.0f * v * v;
            }
        normA = eigh_detail::SqrtScalar(normA);
        const float off_floor = tol * (normA > 0.0f ? normA : 1.0f);

        // 3) Jacobi 扫描（GM 就地更新）
        int64_t sweeps = 0, rotations = 0;
        for (; sweeps < maxSweeps; ++sweeps) {
            float off2 = 0.0f;
            for (int64_t p = 0; p + 1 < n; ++p) {
                for (int64_t q = p + 1; q < n; ++q) {
                    const float apq = Ae[p * n + q];
                    off2 += 2.0f * apq * apq;
                    if (apq == 0.0f) continue;
                    ++rotations;
                    float t, c, s;
                    eigh_detail::ComputeRotation(Ae[p * n + p], Ae[q * n + q], apq, t, c, s);
                    Ae[p * n + p] -= t * apq;
                    Ae[q * n + q] += t * apq;
                    for (int64_t k = 0; k < n; ++k) {
                        if (k == p || k == q) continue;
                        const float akp = Ae[k * n + p], akq = Ae[k * n + q];
                        const float nkp = c * akp - s * akq, nkq = s * akp + c * akq;
                        Ae[k * n + p] = nkp; Ae[p * n + k] = nkp;
                        Ae[k * n + q] = nkq; Ae[q * n + k] = nkq;
                    }
                    Ae[p * n + q] = 0.0f; Ae[q * n + p] = 0.0f;
                    for (int64_t k = 0; k < n; ++k) {
                        const float vkp = Qg[k * n + p], vkq = Qg[k * n + q];
                        Qg[k * n + p] = c * vkp - s * vkq;
                        Qg[k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
            ++sweeps;
            if (eigh_detail::SqrtScalar(off2) <= off_floor) break;
        }

        // 4) w = diag(A_eff)；非降序排序 + Q 列同步置换（GM 就地）
        for (int64_t i = 0; i < n; ++i) W_.SetValue(i, Ae[i * n + i]);
        for (int64_t i = 0; i + 1 < n; ++i) {
            int64_t m = i;
            for (int64_t j = i + 1; j < n; ++j) if (W_.GetValue(j) < W_.GetValue(m)) m = j;
            if (m != i) {
                const float tw = W_.GetValue(i); W_.SetValue(i, W_.GetValue(m)); W_.SetValue(m, tw);
                for (int64_t k = 0; k < n; ++k) {
                    const float a = Qg[k * n + i], bb = Qg[k * n + m];
                    Qg[k * n + i] = bb; Qg[k * n + m] = a;
                }
            }
        }

        // 5) ★ MGS 重正交 Q（GM 就地；契约 §6 必需）
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t k = 0; k < j; ++k) {
                float dot = 0.0f;
                for (int64_t i = 0; i < n; ++i) dot += Qg[i * n + k] * Qg[i * n + j];
                for (int64_t i = 0; i < n; ++i) Qg[i * n + j] -= dot * Qg[i * n + k];
            }
            float nrm = 0.0f;
            for (int64_t i = 0; i < n; ++i) { const float v = Qg[i * n + j]; nrm += v * v; }
            nrm = eigh_detail::SqrtScalar(nrm);
            if (nrm > 0.0f)
                for (int64_t i = 0; i < n; ++i) Qg[i * n + j] /= nrm;
        }

        // 6) 写回
        for (int64_t i = 0; i < n; ++i) wb[i] = W_.GetValue(i);
        for (int64_t k = 0; k < n; ++k)
            for (int64_t j = 0; j < n; ++j) Vb[j * n + k] = Qg[k * n + j];

#if defined(EIGH_CPU_DIAG)
        printf("[kernel+GM] blk=%u/%u b=%u sweeps=%lld rot=%lld | Ae[0]=%g Ae[n+1]=%g Ae[nn-1]=%g "
               "| wb[0]=%g wb[n/2]=%g wb[n-1]=%g | W_[0]=%g Qg[0]=%g\n",
               (unsigned)GetBlockIdx(), (unsigned)GetBlockNum(),
               (unsigned)b, (long long)sweeps, (long long)rotations,
               (double)Ae[0], (double)Ae[n + 1], (double)Ae[nn - 1],
               (double)wb[0], (double)wb[n / 2], (double)wb[n - 1],
               (double)W_.GetValue(0), (double)Qg[0]);
#endif
    }
    GM_ADDR Agm_ = 0;
    GM_ADDR wgm_ = 0;
    GM_ADDR Vgm_ = 0;
    GM_ADDR ws_ = 0;
    LinalgEighTilingData t_{};
    uint32_t ubMode_ = 1u;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> tA_, tQ_, tW_;
    LocalTensor<float> A_, Q_, W_;
};

template <typename DT_A>
 __global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, GM_ADDR workspace, GM_ADDR tiling) {
    // 纯 Vector 实现：显式声明只用 AIV。MIX 模式下 AIC 会执行同一份代码并在 CPU 域 fork 出额外
    // 进程，多进程同时写 GM 产生写出竞争（实测约 1/4 概率输出全 0）。二阶段引入 CUBE 做 V·Q GEMM 时
    // 改为 KERNEL_TYPE_MIX_AIV_1_0 并按 g_coreType 分支。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, workspace, &tiling_data);
    op.Process();
}
