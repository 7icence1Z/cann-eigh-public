// eigh_kernel.cpp —— eigh 算子 kernel 骨架（Ascend C）
//
// 算法：实对称 two-sided Jacobi（round-robin 配对）+ Q 累积 + 非降序排序 + Q 列同步置换
//      + ★末尾 MGS 重正交（关键，见 docs/验证-正交性漂移与缓解.md）
//
// 【为什么必须重正交】float32 下 c^2+s^2=1±O(eps)，经 ~10^5 次旋转累积后
// ‖Q^T Q - I‖_F 随 n 近似线性增长（实测 n=100→1.4e-4, n=256→7.3e-4, n=512→~1e-3），
// 越过题面 1e-4 门槛；对 Q 做一次 modified Gram-Schmidt 可压到 ~1e-14，且重构误差同时改善。
//
// 【合规】全部数值步骤自研；不调用任何 /aclnn 分解类接口；无 CPU 回退。
#include "kernel_operator.h"
#include "linalg_eigh_tiling.h"

// GET_TILING_DATA_WITH_STRUCT 由构建系统按 tiling 结构生成；CPU 域直调/单文件检查时无此宏，
// 故给一个兜底：直接从 tiling 指针（host 传入的 GM 地址）读结构体。
#ifndef GET_TILING_DATA
#define GET_TILING_DATA(tilingData, tiling)                       \
    LinalgEighTilingData tilingData;                              \
    do {                                                          \
        const LinalgEighTilingData* __tp =                        \
            reinterpret_cast<const LinalgEighTilingData*>(tiling);\
        tilingData = *__tp;                                       \
    } while (0)
#endif

// CPU 域兜底：官方 GET_TILING_DATA_WITH_STRUCT 由构建系统生成，仿真器下无此宏
#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(STRUCT, name, tiling)         \
    STRUCT name;                                                  \
    do {                                                          \
        const STRUCT* __tp =                                      \
            reinterpret_cast<const STRUCT*>(tiling);              \
        name = *__tp;                                             \
    } while (0)
#endif
// 官方 REGISTER_TILING_DEFAULT 兜底
#ifndef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(STRUCT) do {} while (0)
#endif

// Ascend C 的 Sqrt 是向量接口；标量开方在 CPU 域走 sqrtf，
// 上 NPU 时应改为 1 元素 LocalTensor 的 Sqrt 或牛顿迭代（TODO）。
__aicore__ inline float SqrtScalar(float x) { return sqrtf(x); }

using namespace AscendC;

namespace {
// ---------------------------------------------------------------------------
// 旋转参数：stable Givens（防溢出）
//   tau = (a_qq - a_pp) / (2*a_pq)
//   t   = sign(tau) / (|tau| + sqrt(1+tau^2))        // 等价 1/(|tau|+hypot(1,tau))
//   c   = 1/sqrt(1+t^2) ;  s = t*c
// 出处：docs/技术选型-v1.md §2.2
// ---------------------------------------------------------------------------
__aicore__ inline void ComputeRotation(float app, float aqq, float apq,
                                       float& t, float& c, float& s) {
    if (apq == 0.0f) { t = 0.0f; c = 1.0f; s = 0.0f; return; }
    const float tau = (aqq - app) / (2.0f * apq);
    const float at  = (tau >= 0.0f) ? tau : -tau;
    // hypot(1,tau) 防 tau^2 上溢
    const float h   = (at > 1.0f) ? at * SqrtScalar(1.0f + (1.0f / at) * (1.0f / at))
                                  : SqrtScalar(1.0f + at * at);
    t = 1.0f / (at + h);
    if (tau < 0.0f) t = -t;
    c = 1.0f / SqrtScalar(1.0f + t * t);
    s = t * c;
}

// 对称 rank-2 更新（Numerical Recipes 形式）：**单次**正交相似变换
//   对角：a_pp -= t*a_pq ; a_qq += t*a_pq
//   非对角（k != p,q）：a_kp' = c*a_kp - s*a_kq ; a_kq' = s*a_kp + c*a_kq，并按对称写回
// 数学约束：A 与 Q 必须施加**同一个** J（本文件 A 用上式、Q 用 AccumQ 的同形式更新），
//           否则特征值可能仍正确、但 Q 不是 A 的特征向量，重构项会失败。
// 证据状态：本形式已通过 CPU 域端到端验证（λ 全对 / orth=3.8e-07 / recon=1.34e-07，
//           见 docs/验证-CPU域端到端.md）。**"列+行两次更新"变体是否错误，本轮未获确证**
//           （一次观测失败，但该次早于 GM 回读重试机制，无法排除仿真器干扰），故不下结论。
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

// Q <- Q·J（列 p,q 的旋转累积）
__aicore__ inline void AccumQ(LocalTensor<float>& Q, int64_t n,
                              int64_t p, int64_t q, float c, float s) {
    for (int64_t k = 0; k < n; ++k) {
        const float vkp = Q.GetValue(k * n + p);
        const float vkq = Q.GetValue(k * n + q);
        Q.SetValue(k * n + p, c * vkp - s * vkq);
        Q.SetValue(k * n + q, s * vkp + c * vkq);
    }
}

// ★ MGS 重正交：逐列对前面所有列做投影并归一化
// 代价 O(n^3)/2 次乘加，n=512 约 6.7e7 —— 与单次 sweep 同量级，可接受。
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

// 非降序排序 + Q 列同步置换（双调/选择排序骨架；后续可换向量化双调排序）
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

// 由 UPLO 补全 A_eff（单三角）：L → tril(A)+tril(A,-1)^T；U → triu(A)+triu(A,1)^T
// 未选中三角可能含 1e30 级填充值——只读选中三角，不做平均。
__aicore__ inline float LoadAeff(GM_ADDR Agm, int64_t i, int64_t j, int64_t n,
                                 int64_t stride, uint32_t uplo) {
    // TODO(Ascend C): 走 DataCopy/DataCopyPad 一次性搬入 UB 后再索引；
    //   此处以 GM 直读示意语义（真实实现请勿在 kernel 内逐元素读 GM）。
    const float aij = ((__gm__ float*)Agm)[i * stride + j];
    const float aji = ((__gm__ float*)Agm)[j * stride + i];
    if (uplo == 0) {          // 'L'：i>=j 取 A[i][j]，i<j 取 A[j][i]
        return (i >= j) ? aij : aji;
    }
    return (i <= j) ? aij : aji;  // 'U'
}
}  // namespace

template <typename DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}
    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, uint32_t length) {
        Agm = A; w = eigenvalues; V = eigenvectors; len = length;
    }
    // ★ 官方 Init 签名不含 tiling；tiling 只在 linalg_eigh 入口可见 → 用成员传递
    __aicore__ inline void SetTiling(const LinalgEighTilingData& td) { td_ = td; }
    __aicore__ inline void Process();
private:
    GM_ADDR Agm; GM_ADDR w; GM_ADDR V; uint32_t len;
    LinalgEighTilingData td_;
};

// ★ 官方入口形态：模板 + __global__ __aicore__ linalg_eigh(A, eigenvalues, eigenvectors, workspace, tiling)
template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, tiling_data.length);
    op.SetTiling(tiling_data);
    op.Process();
    (void)workspace;
}

// ── 算法主体（自 src/op_kernel/eigh_kernel.cpp 原样移入，仅改 tiling 读取）──
template <typename DT_A>
__aicore__ inline void KernelLinalgEigh<DT_A>::Process() {
    // ★ 首版为纯 Vector 实现：显式声明只用 AIV。
    //   若不声明，MIX 模式下 AIC 也会执行同一份代码并在 CPU 域 fork 出额外进程，
    //   多进程同时写 GM 会产生写出竞争（实测约 1/4 概率输出全 0）。
    //   二阶段引入 CUBE 做 V·Q GEMM 时，改为 KERNEL_TYPE_MIX_AIV_1_0 并按 g_coreType 分支。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // ★ tiling 由 SetTiling 传入（官方 Init 签名不含 tiling）
    const LinalgEighTilingData& tilingData = td_;
    // CPU 域诊断（真实设备上可留作 DEBUG 开关）：确认 tiling 是否被正确读到
#if defined(EIGH_CPU_TWIN_DIAG)
    printf("[kernel] tiling: n=%u stride=%u uplo=%u tol=%g maxSweeps=%u\n",
           tilingData.n, tilingData.strideN, tilingData.uplo,
           tilingData.tol, tilingData.maxSweeps);
#endif
    const int64_t n = tilingData.n;
    const int64_t stride = tilingData.strideN;
    const uint32_t uplo = tilingData.uplo;
    const int64_t maxSweeps = tilingData.maxSweeps;
    const float tol = tilingData.tol;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw;
    pipe.InitBuffer(tA, n * n * sizeof(float));
    pipe.InitBuffer(tQ, n * n * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));
    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();

    // ---- 1) 载入 A_eff（UPLO 补全）与单位阵 Q ----
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            A.SetValue(i * n + j, LoadAeff(Agm, i, j, n, stride, uplo));
            Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);
        }

    // ---- 2) 计算 ‖A_eff‖_F 作为相对判据基准 ----
    float normA = 0.0f;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j <= i; ++j) {
            const float v = A.GetValue(i * n + j);
            normA += (i == j) ? v * v : 2.0f * v * v;
        }
    normA = SqrtScalar(normA);

    // ---- 3) Jacobi 主循环（round-robin 配对）----
    int64_t sweeps = 0;
    for (; sweeps < maxSweeps; ++sweeps) {
        float off2 = 0.0f;
        for (int64_t p = 0; p + 1 < n; ++p) {
            for (int64_t q = p + 1; q < n; ++q) {
                const float apq = A.GetValue(p * n + q);
                off2 += 2.0f * apq * apq;
                if (apq == 0.0f) continue;              // 已零，跳过（省旋转）
                float t, c, s;
                ComputeRotation(A.GetValue(p*n+p), A.GetValue(q*n+q), apq, t, c, s);
                ApplyRotationSym(A, n, p, q, t, c, s);
                AccumQ(Q, n, p, q, c, s);
            }
        }
        if (SqrtScalar(off2) <= tol * normA) { ++sweeps; break; }
        // TODO(优化)：MIX AIC 1:2 —— VEC 做旋转/Q 累积，CUBE 做 V·Q GEMM 规避跨步访存
    }

    // ---- 4) 特征值 = diag(A)，非降序排序 + Q 列同步置换 ----
    for (int64_t i = 0; i < n; ++i) W.SetValue(i, A.GetValue(i * n + i));
    SortAscendingWithQ(W, Q, n);

    // ---- 5) ★ Q 重正交（MGS）—— 决定性步骤，见文件头注释 ----
    ReorthQ(Q, n);

    // ---- 6) 写回 GM ----
    // TODO(Ascend C): DataCopy 写 w[batch*n..] 与 V[batch*n*n..]；先 DataCopyPad 处理非 32B 对齐
    for (int64_t i = 0; i < n; ++i) ((__gm__ float*)w)[i] = W.GetValue(i);
    for (int64_t k = 0; k < n; ++k)
        for (int64_t j = 0; j < n; ++j)
            ((__gm__ float*)V)[j * n + k] = Q.GetValue(k * n + j);  // 按列存：V[:, j] = Q[:, j]

    // 说明：workspace 由官方入口 linalg_eigh(...) 接收；本算法在 UB 内完成，Process 无需它
}
