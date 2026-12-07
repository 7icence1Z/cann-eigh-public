// =============================================================================
//  work/kernel_ub/cpu_twin_kernel.cpp
//  W1 CPU 域孪生（tikicpulib）运行壳：**调用 linalg_eigh_ub.h 里的真实 Vector API 实现**
//  目的：在没有 NPU 的本机，让 `EighUbSingleMatrix` 连同 `Gather/vgather` 真跑一遍。
//  这不是性能验证（CPU 仿真无周期/吞吐含义），只是功能与 API 语义验证。
//
//  编译： bash work/kernel_ub/build_cpu_twin.sh
//  运行： cd /tmp/w1_cpu_twin && ./app_cpu
// =============================================================================
#include "kernel_operator.h"
#include "linalg_eigh_ub.h"

using namespace AscendC;

// 控制块（host 通过 tiling 指针传入；CPU 域直接按 GM 读）
struct CpuTwinCtrl {
    int32_t n;
    int32_t maxSweeps;
    float   tol;
    int32_t sweeps;      // out
    int32_t rotations;   // out
};

extern "C" __global__ __aicore__ void eigh_ub_cpu_twin(GM_ADDR Agm, GM_ADDR wgm, GM_ADDR Vgm,
                                                       GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    // ★ CPU 孪生实测：KERNEL_TASK_TYPE_DEFAULT(AIV_ONLY) 在本机**不生效**，
    //   框架仍会 fork AIC_0；AIC 上的 Vector 指令是空操作但会照写 GM，把 AIV 结果覆盖成 0。
    //   因此必须显式用 ASCEND_IS_AIV 门控（见 work/kernel_ub/probe/PROBE_RESULTS.md）。
    if ASCEND_IS_AIV {
        const __gm__ CpuTwinCtrl* ctrl = reinterpret_cast<const __gm__ CpuTwinCtrl*>(tiling);
        const int64_t n = ctrl->n;
        const int32_t maxSweeps = ctrl->maxSweeps;
        const float tol = ctrl->tol;
        const int64_t nn = n * n;
        const int64_t ld = EighUb::EighUbLeadingDim(n);          // 32B 对齐行距
        const int64_t need = EighUb::EighUbRequiredElems(n);     // A/Q 所需元素数
        (void)nn;

        TPipe pipe;
        TBuf<TPosition::VECCALC> tA, tQ, tW;
        pipe.InitBuffer(tA, (need + 512) * sizeof(float));
        pipe.InitBuffer(tQ, (need + EighUb::EighUbScratchFloats(n) + 512) * sizeof(float));
        pipe.InitBuffer(tW, (n + 512) * sizeof(float));
        LocalTensor<float> A = tA.Get<float>();
        LocalTensor<float> Q = tQ.Get<float>();
        LocalTensor<float> W = tW.Get<float>();

        // GM -> UB：宿主按**行距 ld 的行填充布局**提供 A_eff（见 README §6.6），
        // 于是这里只需一次连续、32B 对齐的搬运（count = n*ld 是 8 的倍数 ✓）。
        {
            GlobalTensor<float> Ag;
            Ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(Agm), need);
            DataCopy(A, Ag, static_cast<int32_t>(need));
        }

        int32_t sweeps = 0, rotations = 0;
        EighUb::EighUbSingleMatrix(A, Q, W, n, tol, maxSweeps, sweeps, rotations);

        // w 写回：UB->GM 的 DataCopy 同样要求 count 32B 对齐，故按 ld 搬运（host 只取前 n 个）
        {
            GlobalTensor<float> Wg;
            Wg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wgm), ld);
            DataCopy(Wg, W, static_cast<int32_t>(ld));
        }
        // Q 写回：按 src/op_kernel/eigh_kernel.cpp 的口径 V[j*n + k] = Q[k][j]（特征向量按列存）
        for (int64_t k = 0; k < n; ++k) {
            for (int64_t j = 0; j < n; ++j) {
                reinterpret_cast<__gm__ float*>(Vgm)[j * n + k] = Q.GetValue(k * ld + j);   // 注意行距 ld
            }
        }
        reinterpret_cast<__gm__ CpuTwinCtrl*>(tiling)->sweeps = sweeps;
        reinterpret_cast<__gm__ CpuTwinCtrl*>(tiling)->rotations = rotations;
    }
}
