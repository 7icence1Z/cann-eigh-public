// cpu_sim_metrics.h —— CPU 仿真 harness 的**真值指标**回传通道
//
// 【通道选择】指标经 kernel 的 `workspace` 形参（官方签名的第 4 个 GM_ADDR）回传：
//   host 侧 `GmAlloc(sizeof(CpuSimMetrics))` → 清零 → 作为 workspace 传入；
//   kernel 末尾写入字段 + magic；host 回读。
//   这与契约 §3.3 的签名完全兼容，无需改 kernel 入口。
//
// 【为什么需要 magic】tikicpulib 会在同一 kernel 上 fork 出多个核进程（见 README §3），
//   回读可能拿到"没被写过的"缓冲区；magic 是判定"这次回读是否可信"的依据，
//   harness 据此重试（并如实打印尝试次数）。
//
// 【诚实边界】这里的 sweeps/rotations/ub_peak/gm_bytes 都是 **kernel 侧计数出来的真值**，
//   不是从仿真器性能计数器读的（tikicpulib 是功能仿真器，不提供周期/吞吐计数）。

#pragma once

#include <cstdint>

#define CPU_SIM_METRICS_MAGIC 0x45494748u  /* 'EIGH' */
#define CPU_SIM_METRICS_VERSION 1u

struct CpuSimMetrics {
    uint32_t magic;          // = CPU_SIM_METRICS_MAGIC 表示本结构已被 kernel 写过
    uint32_t version;        // = CPU_SIM_METRICS_VERSION
    uint32_t sweeps;         // ★真值：实际扫描轮数（含收敛判定那一轮）
    uint32_t rotations;      // ★真值：实际执行的 Jacobi 旋转次数（apq==0 跳过的不计）
    uint32_t ub_peak_bytes;  // ★真值：UB 峰值占用（= InitBuffer 声明的字节数）
    uint32_t ub_mode;        // 0=UB 全驻；1=GM 分块
    uint32_t core_idx;       // 写出本结构的核编号（多核时给出参与核数）
    uint32_t cores_active;   // 实际执行的批数（= min(batch, aivCores)）
    uint64_t flops;          // ★真值：kernel 侧累加的浮点运算次数（乘加各计 1）
    uint64_t gm_bytes;       // ★真值：kernel 侧累加的 GM 读写字节数
    uint64_t off_diag_iters; // 收敛判据迭代次数（off² 累加次数）
    float    off_norm_final; // 末轮 off-diagonal F 范数
    float    norm_a_final;   // ‖A_eff‖_F（收敛判据的分母基准）
    float    tol;            // 实际使用的收敛阈值
    float    pad;
};
