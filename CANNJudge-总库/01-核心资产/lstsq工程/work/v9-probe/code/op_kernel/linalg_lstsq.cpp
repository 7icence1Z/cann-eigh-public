// Kernel侧核函数实现（v6：UB 列缓冲 + 列主序 + 32B 对齐 DMA，gels 语义）
//
// 两条来自真机实测的硬约束（2026-10-17）：
//   1) GlobalTensor 的标量 GetValue/SetValue 对非 32B 对齐 offset 会触发
//      ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035) ⇒ 全部读写走 DataCopyPad + LocalTensor。
//   2) DataCopyPad 的 GM 起始地址必须 32B 对齐 ⇒ 列主序布局用 mp = alignUp(m, 8) 作为列 stride，
//      每次搬【整列 mp 个 float】，列内偏移 j 在 UB 上处理。
//
// workspace（float 数, per batch）：[ AT: n*mp ][ BT: k*mp ]
#include "kernel_operator.h"

#include "linalg_lstsq_tiling.h"
#include "tiling_key_linalg_lstsq.h"

__aicore__ inline uint32_t alignUp8(uint32_t x) { return (x + 7u) & ~7u; }

// 无分支补偿累加（TwoSum / Knuth）
__aicore__ inline void tsum_add(float &sum, float &comp, float x) {
    const float t = sum + x;
    const float bb = t - sum;
    comp += (sum - (t - bb)) + (x - bb);
    sum = t;
}

template <class DT_A>
class KernelLinalgLstsq {
public:
    __aicore__ inline KernelLinalgLstsq() {}

    __aicore__ inline void Init(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                GM_ADDR workspace, uint32_t length,
                                uint32_t m, uint32_t n, uint32_t k, uint32_t batch) {
        (void)length;
        mA = m; mN = n; mK = k; mBatch = batch;
        mMp = alignUp8(m);
        const uint64_t batchU = (uint64_t)batch;

        mAinGm.SetGlobalBuffer((__gm__ DT_A *)A, (uint64_t)m * n * batchU);
        mBinGm.SetGlobalBuffer((__gm__ DT_A *)B, (uint64_t)m * k * batchU);
        mSolGm.SetGlobalBuffer((__gm__ float *)solution, (uint64_t)n * (uint64_t)k * batchU);
        mResGm.SetGlobalBuffer((__gm__ float *)residuals, (uint64_t)k * batchU);

        mOffAT = 0;
        mOffAT0 = (uint64_t)n * mMp * batchU;          // 原始 A 的列主序副本（残差用）
        mOffBT = mOffAT0 + (uint64_t)n * mMp * batchU;
        mOffBT0 = mOffBT + (uint64_t)k * mMp * batchU; // 原始 B 的列主序副本（残差用）
        mOffEnd = mOffBT0 + (uint64_t)k * mMp * batchU;
        mWs.SetGlobalBuffer((__gm__ float *)workspace, mOffEnd);
    }

    __aicore__ inline void Process() {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        // ★TPipe/UB buffer 必须每个核只创建一次：batch>1 时在 SolveOne 内反复 InitBuffer
        //   会重复占用 UB（真机实测 → VECTOR_CORE_EXCEPTION 507035）。
        const uint32_t R = 8u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> tRow, tT, tCol, tC, tV, tX, tSol;
        pipe.InitBuffer(tRow, ((R * mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tT, (alignUp8(R) * mN) * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tCol, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tC, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tV, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tX, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tSol, (mN * mK + 7u) / 8u * 32u + 32u);
        AscendC::LocalTensor<float> ubRow = tRow.Get<float>();
        AscendC::LocalTensor<float> ubT = tT.Get<float>();
        AscendC::LocalTensor<float> ubCol = tCol.Get<float>();
        AscendC::LocalTensor<float> ubC = tC.Get<float>();
        AscendC::LocalTensor<float> ubV = tV.Get<float>();
        AscendC::LocalTensor<float> ubX = tX.Get<float>();
        AscendC::LocalTensor<float> ubSol = tSol.Get<float>();

        const uint32_t cores = (uint32_t)AscendC::GetBlockNum();
        const uint32_t step = (cores == 0u) ? 1u : cores;
        for (uint32_t b = (uint32_t)AscendC::GetBlockIdx(); b < mBatch; b += step) {
            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
        }
    }

private:
    // 【探针 v9】只测 DataCopyPad 的两类边界：
    //   (a) 4 字节小长度写（非 32B 倍数）
    //   (b) 非 32B 对齐起始地址（offset 1 float）
    __aicore__ inline void SolveOne(uint32_t b,
                                    AscendC::LocalTensor<float> ubRow,
                                    AscendC::LocalTensor<float> ubT,
                                    AscendC::LocalTensor<float> ubCol,
                                    AscendC::LocalTensor<float> ubC,
                                    AscendC::LocalTensor<float> ubV,
                                    AscendC::LocalTensor<float> ubX,
                                    AscendC::LocalTensor<float> ubSol) {
        (void)ubRow; (void)ubT; (void)ubCol; (void)ubC; (void)ubX; (void)ubSol;
        ubV.SetValue(0, 7.0f);
        AscendC::DataCopyExtParams cp1(1, (uint32_t)sizeof(float), 0, 0, 0);
        // (b) 非对齐起始 + (a) 4B 长度
        AscendC::DataCopyPad(mSolGm[(uint64_t)b * (uint64_t)mN * (uint64_t)mK + 1u], ubV, cp1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
    }

    uint32_t mA = 0, mN = 0, mK = 0, mBatch = 1, mMp = 0;
    uint64_t mOffAT = 0, mOffAT0 = 0, mOffBT = 0, mOffBT0 = 0, mOffEnd = 0;
    AscendC::GlobalTensor<DT_A> mAinGm;
    AscendC::GlobalTensor<DT_A> mBinGm;
    AscendC::GlobalTensor<float> mSolGm;
    AscendC::GlobalTensor<float> mResGm;
    AscendC::GlobalTensor<float> mWs;
};

template <typename DT_A>
__global__ __aicore__ void linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                        GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LinalgLstsqTilingData);
    GET_TILING_DATA_WITH_STRUCT(LinalgLstsqTilingData, tiling_data, tiling);
    KernelLinalgLstsq<DT_A> op;
    op.Init(A, B, solution, residuals, workspace, tiling_data.length,
            tiling_data.m, tiling_data.n, tiling_data.k, tiling_data.batch);
    op.Process();
}
