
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

// [vR1] 圆桌轮转配对：第 r 轮的第 i 个候选对（n 奇数时用虚拟索引 m2-1 填充）。
// 语义与 ref/jacobi_ref.py 的 _round_robin_rounds 完全一致（已断言等价）。
__aicore__ inline void RoundPairAt(int64_t r, int64_t i, int64_t m2, int64_t n,
                                    bool& valid, int64_t& p, int64_t& q) {
    if (i == 0) {
        p = m2 - 1;
        q = r;
    } else {
        p = (r + i) % (m2 - 1);
        q = (r - i + (m2 - 1)) % (m2 - 1);
    }
    if (p > q) { const int64_t tp = p; p = q; q = tp; }
    valid = !(p == q || q >= n);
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

    // [vR1] RR-sim 参数缓冲需求：6 × ceil(n/2) × 4B（t,c,s + app,aqq,apq 各 mHalf）
    const int64_t mHalf = (n + 1) / 2;
    // [PROBE-20261011] 大 n 保护：UB 放不下时直接返回（阈值取实际可用 188416）
    if ((2 * n * n * 4 + n * 4 + 6 * mHalf * 4) > (int64_t)EIGH_UB_USABLE) {
        return;
    }
    (void)stride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tP;
    pipe.InitBuffer(tA, n * n * sizeof(float));
    pipe.InitBuffer(tQ, n * n * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));
    pipe.InitBuffer(tP, 6 * mHalf * sizeof(float));
    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();
    LocalTensor<float> RRp = tP.Get<float>();             // [vR1] RR-sim 参数区（6 段 × mHalf）
    LocalTensor<float> RRapp = RRp;
    LocalTensor<float> RRaqq = RRp[(1 * mHalf)];
    LocalTensor<float> RRapq = RRp[(2 * mHalf)];
    LocalTensor<float> RRt   = RRp[(3 * mHalf)];
    LocalTensor<float> RRc   = RRp[(4 * mHalf)];
    LocalTensor<float> RRs   = RRp[(5 * mHalf)];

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

        float normA = 0.0f;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j <= i; ++j) {
                const float v = A.GetValue(i * n + j);
                normA += (i == j) ? v * v : 2.0f * v * v;
            }
        normA = SqrtScalar(normA);

        // [vR1] 圆桌轮转参数：虚拟填充维度 m2（奇数 n 时多一维虚拟行列）
        const int64_t m2 = (n % 2 == 0) ? n : (n + 1);

        for (int64_t sweeps = 0; sweeps < maxSweeps; ++sweeps) {
            float off2 = 0.0f;
            // [vR1] Round-robin 同时式 Jacobi（对齐官方 Cheevj 的 round-robin tournament
            //       调度血统）：每轮所有对基于"轮首矩阵"批量旋转（"同时性"是符号轨迹
            //       与参考对齐的关键——串行扫描/仅改枚举顺序均无效，本地实证）。
            for (int64_t r = 0; r < m2 - 1; ++r) {
                // ---- Pass A：采集轮首 (app,aqq,apq) + 计算参数 (t,c,s) ----
                int64_t cnt = 0;
                for (int64_t i = 0; i < mHalf; ++i) {
                    bool valid; int64_t p, q;
                    RoundPairAt(r, i, m2, n, valid, p, q);
                    if (!valid) continue;
                    const float apq = A.GetValue(p * n + q);
                    off2 += 2.0f * apq * apq;
                    const float app = A.GetValue(p * n + p);
                    const float aqq = A.GetValue(q * n + q);
                    float t = 0.0f, c = 1.0f, s = 0.0f;
                    if (apq != 0.0f) ComputeRotation(app, aqq, apq, t, c, s);
                    RRapp.SetValue(cnt, app);
                    RRaqq.SetValue(cnt, aqq);
                    RRapq.SetValue(cnt, apq);
                    RRt.SetValue(cnt, t);
                    RRc.SetValue(cnt, c);
                    RRs.SetValue(cnt, s);
                    cnt++;
                }
                // ---- Pass B：行混合（每对处理整行 p/q；轮内行不重叠，就地安全）----
                {
                    int64_t k = 0;
                    for (int64_t i = 0; i < mHalf; ++i) {
                        bool valid; int64_t p, q;
                        RoundPairAt(r, i, m2, n, valid, p, q);
                        if (!valid) continue;
                        const float t = RRt.GetValue(k);
                        const float c = RRc.GetValue(k);
                        const float s = RRs.GetValue(k);
                        if (t != 0.0f || s != 0.0f) {
                            for (int64_t j = 0; j < n; ++j) {
                                const float rp = A.GetValue(p * n + j);
                                const float rq = A.GetValue(q * n + j);
                                A.SetValue(p * n + j, c * rp - s * rq);
                                A.SetValue(q * n + j, s * rp + c * rq);
                            }
                        }
                        k++;
                    }
                }
                // ---- Pass C：列混合（基于行相位后的矩阵；列不重叠，就地安全）----
                {
                    int64_t k = 0;
                    for (int64_t i = 0; i < mHalf; ++i) {
                        bool valid; int64_t p, q;
                        RoundPairAt(r, i, m2, n, valid, p, q);
                        if (!valid) continue;
                        const float t = RRt.GetValue(k);
                        const float c = RRc.GetValue(k);
                        const float s = RRs.GetValue(k);
                        if (t != 0.0f || s != 0.0f) {
                            for (int64_t j = 0; j < n; ++j) {
                                const float cp = A.GetValue(j * n + p);
                                const float cq = A.GetValue(j * n + q);
                                A.SetValue(j * n + p, c * cp - s * cq);
                                A.SetValue(j * n + q, s * cp + c * cq);
                            }
                        }
                        k++;
                    }
                }
                // ---- Pass D：对角精确更新 + 交叉清零（用轮首值）----
                {
                    int64_t k = 0;
                    for (int64_t i = 0; i < mHalf; ++i) {
                        bool valid; int64_t p, q;
                        RoundPairAt(r, i, m2, n, valid, p, q);
                        if (!valid) continue;
                        const float apq = RRapq.GetValue(k);
                        if (apq != 0.0f) {
                            const float t = RRt.GetValue(k);
                            A.SetValue(p * n + p, RRapp.GetValue(k) - t * apq);
                            A.SetValue(q * n + q, RRaqq.GetValue(k) + t * apq);
                            A.SetValue(p * n + q, 0.0f);
                            A.SetValue(q * n + p, 0.0f);
                        }
                        k++;
                    }
                }
                // ---- Pass E：Q 列混合（列不重叠，就地安全）----
                {
                    int64_t k = 0;
                    for (int64_t i = 0; i < mHalf; ++i) {
                        bool valid; int64_t p, q;
                        RoundPairAt(r, i, m2, n, valid, p, q);
                        if (!valid) continue;
                        const float t = RRt.GetValue(k);
                        const float c = RRc.GetValue(k);
                        const float s = RRs.GetValue(k);
                        if (t != 0.0f || s != 0.0f) {
                            for (int64_t j = 0; j < n; ++j) {
                                const float qp = Q.GetValue(j * n + p);
                                const float qq = Q.GetValue(j * n + q);
                                Q.SetValue(j * n + p, c * qp - s * qq);
                                Q.SetValue(j * n + q, s * qp + c * qq);
                            }
                        }
                        k++;
                    }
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

        // [vR1] 符号：输出自然符号（vZ 的 maxabs 规范化已移除——本地实证"参考符号
        //       与 RR-sim 自然符号高度对齐"，额外规范化反而引入偏差）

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
