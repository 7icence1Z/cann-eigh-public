// linalg_eigh_stub.cpp —— CPU 仿真 harness 的**自证桩 kernel**（官方模板形态）
//
// 【这是什么】
//   W4 的 harness 需要先证明"链路本身是通的"，而 W1/W2 的真 kernel 可能尚未就绪。
//   本文件就是一个**官方模板形态**的完整 eigh 实现：
//     - `template <class DT_A> class KernelLinalgEigh` + `Init/Process`（同 official-template）
//     - `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT`（同契约 §3.3）
//     - `template <typename DT_A> __global__ __aicore__ void linalg_eigh(...)` 官方签名
//   算法与 src/op_kernel/eigh_kernel.cpp（已在 CPU 域端到端验证 PASS）同源：
//     two-sided Jacobi（round-robin）+ Q 累积 + 非降序排序 + **MGS 重正交**。
//
// 【定位】这是**桩**，不是交付 kernel。W1/W2 交付后用 build_and_run.sh --kernel=<path>
//   直接替换，harness 侧一行不用改（前提：入口签名与 tiling 头一致，见 README §7）。
//
// 【合规】全部数值步骤自研；不调用任何 /aclnn 分解类接口；无 CPU 回退。

#include "kernel_operator.h"

#include "linalg_eigh_tiling.h"
#include "tiling_key_linalg_eigh.h"   // 官方原件；由 shim/ 提供 g++ 可编译的宏实现
#include "cpu_sim_metrics.h"

namespace {

__aicore__ inline float SqrtScalar(float x) { return sqrtf(x); }

// ---------------------------------------------------------------------------
// 旋转参数：stable Givens（防溢出）—— 契约 §5.4 冻结公式
//   tau = (a_qq - a_pp) / (2*a_pq)
//   h   = hypot(1, tau)
//   t   = sign(tau) / (|tau| + h)
//   c   = 1/sqrt(1+t^2) ;  s = t*c
// ---------------------------------------------------------------------------
__aicore__ inline void ComputeRotation(float app, float aqq, float apq,
                                       float& t, float& c, float& s, uint64_t& flops) {
    if (apq == 0.0f) { t = 0.0f; c = 1.0f; s = 0.0f; flops += 1; return; }
    const float tau = (aqq - app) / (2.0f * apq);
    const float at  = (tau >= 0.0f) ? tau : -tau;
    const float h   = (at > 1.0f) ? at * SqrtScalar(1.0f + (1.0f / at) * (1.0f / at))
                                  : SqrtScalar(1.0f + at * at);
    t = 1.0f / (at + h);
    if (tau < 0.0f) t = -t;
    c = 1.0f / SqrtScalar(1.0f + t * t);
    s = t * c;
    flops += 14;   // 上式的乘/加/除/开方计数（近似：3+1+4+2+1+2+1）
}

// 对称 rank-2 更新（契约 §5.4）：**单次**正交相似变换
//   A 与 Q 必须施加**同一个** J，否则特征值可能仍对但 Q 不是特征向量。
__aicore__ inline void ApplyRotationSym(AscendC::LocalTensor<float>& A, int64_t n,
                                        int64_t p, int64_t q, float t, float c, float s,
                                        uint64_t& flops) {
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
    flops += 4 + 6 * (uint64_t)(n - 2);
}

// Q <- Q·J（列 p,q 的旋转累积）
__aicore__ inline void AccumQ(AscendC::LocalTensor<float>& Q, int64_t n,
                              int64_t p, int64_t q, float c, float s, uint64_t& flops) {
    for (int64_t k = 0; k < n; ++k) {
        const float vkp = Q.GetValue(k * n + p);
        const float vkq = Q.GetValue(k * n + q);
        Q.SetValue(k * n + p, c * vkp - s * vkq);
        Q.SetValue(k * n + q, s * vkp + c * vkq);
    }
    flops += 6 * (uint64_t)n;
}

// ★ MGS 重正交（契约 §6 硬约束）：float32 下 ‖QᵀQ−I‖_F 随 n 线性增长，
//   n≥100 会越过 1e-4；不做这一步的变体必须在报告里标注为**不达标**。
__aicore__ inline void ReorthQ(AscendC::LocalTensor<float>& Q, int64_t n, uint64_t& flops) {
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < j; ++k) {
            float dot = 0.0f;
            for (int64_t i = 0; i < n; ++i) dot += Q.GetValue(i * n + k) * Q.GetValue(i * n + j);
            for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + j, Q.GetValue(i * n + j) - dot * Q.GetValue(i * n + k));
            flops += 4 * (uint64_t)n;
        }
        float nrm = 0.0f;
        for (int64_t i = 0; i < n; ++i) { const float v = Q.GetValue(i * n + j); nrm += v * v; }
        nrm = SqrtScalar(nrm);
        if (nrm > 0.0f)
            for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + j, Q.GetValue(i * n + j) / nrm);
        flops += 3 * (uint64_t)n;
    }
}

// 非降序排序 + Q 列同步置换
__aicore__ inline void SortAscendingWithQ(AscendC::LocalTensor<float>& w,
                                          AscendC::LocalTensor<float>& Q, int64_t n) {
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

// UPLO 单三角补全（契约 §2）：只读**选中三角**，未选中三角可能是垃圾（实测注入 1e30）
__aicore__ inline float LoadAeff(__gm__ float* Agm, int64_t i, int64_t j, int64_t n, uint32_t uplo) {
    const float aij = Agm[i * n + j];
    const float aji = Agm[j * n + i];
    if (uplo == 0) return (i >= j) ? aij : aji;   // 'L'
    return (i <= j) ? aij : aji;                  // 'U'
}

}  // namespace

// ===========================================================================
// 官方模板形态的 kernel 类（结构对齐 official-template/op_kernel/linalg_eigh.cpp）
// ===========================================================================
template <class DT_A>
class KernelLinalgEigh {
public:
    __aicore__ inline KernelLinalgEigh() {}

    __aicore__ inline void Init(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                GM_ADDR workspace, const LinalgEighTilingData* tiling) {
        aGm_ = (__gm__ DT_A*)A;
        wGm_ = (__gm__ float*)eigenvalues;
        vGm_ = (__gm__ float*)eigenvectors;
        wsGm_ = (__gm__ uint8_t*)workspace;
        n_ = (int64_t)tiling->n;
        batch_ = tiling->batch;
        uplo_ = tiling->uplo;
        maxSweeps_ = (int64_t)tiling->maxSweeps;
        tol_ = tiling->tol;
        batchPerCore_ = tiling->batchPerCore;
        core_ = (uint32_t)AscendC::GetBlockIdx();
        met_.magic = 0;
    }

    __aicore__ inline void Process() {
        if (n_ <= 0) return;

        // UB 预算（真值：InitBuffer 声明的字节数）
        const uint32_t ubBytes = (uint32_t)(2 * n_ * n_ * sizeof(float) + n_ * sizeof(float));
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> tA, tQ, tW;
        pipe.InitBuffer(tA, (uint32_t)(n_ * n_ * sizeof(float)));
        pipe.InitBuffer(tQ, (uint32_t)(n_ * n_ * sizeof(float)));
        pipe.InitBuffer(tW, (uint32_t)(n_ * sizeof(float)));
        AscendC::LocalTensor<float> A = tA.Get<float>();
        AscendC::LocalTensor<float> Q = tQ.Get<float>();
        AscendC::LocalTensor<float> W = tW.Get<float>();

        CpuSimMetrics m{};
        m.version = CPU_SIM_METRICS_VERSION;
        m.ub_mode = 0;
        m.ub_peak_bytes = ubBytes;
        m.core_idx = core_;
        m.tol = tol_;

        const uint32_t b0 = core_ * batchPerCore_;
        const uint32_t b1 = (b0 + batchPerCore_ > batch_) ? batch_ : (b0 + batchPerCore_);
        uint32_t done = 0;
        if (b0 < batch_) {
            for (uint32_t b = b0; b < b1; ++b) {
                ProcessOne(b, A, Q, W, m);
                ++done;
            }
        }
        m.cores_active = done;
        // ★只在**真的做了活**的核上写指标：
        //   tikicpulib 在 numBlocks=1 时也会 fork 出 blockIdx=1 的 AIV（MIX 模式还有 AIC），
        //   若让空跑核也按 blockIdx 索引写 workspace，就会越界（实测 SIGSEGV）。
        if (done == 0) return;
        m.magic = CPU_SIM_METRICS_MAGIC;
        // 指标回传到 workspace（每核一段，host 侧聚合）
        if (wsGm_ != nullptr) {
            __gm__ CpuSimMetrics* slot = (__gm__ CpuSimMetrics*)(wsGm_ + core_ * sizeof(CpuSimMetrics));
            *slot = m;
        }
    }

private:
    __aicore__ inline void ProcessOne(uint32_t b, AscendC::LocalTensor<float>& A,
                                      AscendC::LocalTensor<float>& Q,
                                      AscendC::LocalTensor<float>& W, CpuSimMetrics& m) {
        const int64_t n = n_;
        __gm__ float* Ab = aGm_ + (int64_t)b * n * n;

        // ---- 1) 载入 A_eff（只读选中三角，另一三角对称补全）与 Q <- I ----
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j) {
                A.SetValue(i * n + j, LoadAeff(Ab, i, j, n, uplo_));
                Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);
            }
        m.gm_bytes += (uint64_t)(n * (n + 1) / 2) * sizeof(float);   // 只读选中三角

        // ---- 2) ‖A_eff‖_F（收敛判据分母） ----
        float normA2 = 0.0f;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j <= i; ++j) {
                const float v = A.GetValue(i * n + j);
                normA2 += (i == j) ? v * v : 2.0f * v * v;
            }
        const float normA = SqrtScalar(normA2);
        m.norm_a_final = normA;

        // ---- 3) Jacobi 主循环（round-robin，契约 §5.3 / §5.4）----
        int64_t sweeps = 0;
        for (; sweeps < maxSweeps_; ++sweeps) {
            float off2 = 0.0f;
            for (int64_t p = 0; p + 1 < n; ++p) {
                for (int64_t q = p + 1; q < n; ++q) {
                    const float apq = A.GetValue(p * n + q);
                    off2 += 2.0f * apq * apq;
                    ++m.off_diag_iters;
                    if (apq == 0.0f) continue;
                    float t, c, s;
                    ComputeRotation(A.GetValue(p * n + p), A.GetValue(q * n + q), apq, t, c, s, m.flops);
                    ApplyRotationSym(A, n, p, q, t, c, s, m.flops);
                    AccumQ(Q, n, p, q, c, s, m.flops);
                    ++m.rotations;
                }
            }
            m.off_norm_final = SqrtScalar(off2);
            if (m.off_norm_final <= tol_ * normA) { ++sweeps; break; }
        }
        m.sweeps += (uint32_t)sweeps;

        // ---- 4) 特征值 = diag(A)；非降序排序 + Q 列同步置换 ----
        for (int64_t i = 0; i < n; ++i) W.SetValue(i, A.GetValue(i * n + i));
        SortAscendingWithQ(W, Q, n);

        // ---- 5) ★ Q 重正交（MGS）—— 契约 §6 硬约束，不得省略 ----
        //   CPU_SIM_NO_REORTH 是**实验开关**：用来在 harness 里复现"省掉 MGS"的后果
        //   （‖QᵀQ−I‖_F 随 n 增长并越过 1e-4）。带该开关的结果一律**不达标**。
#if defined(CPU_SIM_NO_REORTH)
        (void)ReorthQ;   // 实验：故意跳过重正交
#else
        ReorthQ(Q, n, m.flops);
#endif

        // ---- 6) 写回 GM（w 行主序；V 列主序：V[:, j] = Q[:, j]）----
        __gm__ float* wb = wGm_ + (int64_t)b * n;
        __gm__ float* vb = vGm_ + (int64_t)b * n * n;
        for (int64_t i = 0; i < n; ++i) wb[i] = W.GetValue(i);
        for (int64_t k = 0; k < n; ++k)
            for (int64_t j = 0; j < n; ++j)
                vb[j * n + k] = Q.GetValue(k * n + j);
        m.gm_bytes += (uint64_t)(n * n + n) * sizeof(float);
    }

    __gm__ DT_A* aGm_ = nullptr;
    __gm__ float* wGm_ = nullptr;
    __gm__ float* vGm_ = nullptr;
    __gm__ uint8_t* wsGm_ = nullptr;
    int64_t n_ = 0;
    uint32_t batch_ = 0, uplo_ = 0, batchPerCore_ = 0, core_ = 0;
    int64_t maxSweeps_ = 100;
    float tol_ = 1e-6f;
    CpuSimMetrics met_{};
};

// ===========================================================================
// 官方签名入口（契约 §3.3，冻结）
// ===========================================================================
template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgEighTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgEighTilingData, tiling_data, tiling);
    KernelLinalgEigh<DT_A> op;
    op.Init(A, eigenvalues, eigenvectors, workspace, &tiling_data);
    op.Process();
}

// CPU 仿真链接需要：host 侧只声明模板、拿不到定义，故在 kernel 翻译单元里显式实例化。
// 真机（ASC 构建）走 tiling_key 机制，不需要这一段 → 用 ASCENDC_CPU_DEBUG 隔离。
#if defined(ASCENDC_CPU_DEBUG)
template void linalg_eigh<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);
#endif
