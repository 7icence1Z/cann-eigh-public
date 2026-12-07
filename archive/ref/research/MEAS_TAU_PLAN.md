# MEAS_TAU_PLAN — 昇腾 910B/Atlas A2 的 `τ`（跨核屏障单价）与相关常数测量方案

> 本文只写**方案**，不含任何 kernel 实现改动。目标机：Ascend 910B / Atlas A2，架构版本 **2201**，AscendC，40 AIV + 20 AIC，fp32，UB 188416 B。
> 被测/只读对象：`D:/cann2026/work/w607/pkg_vT/op_kernel/linalg_eigh.cpp`（实测 367396 B / **7147 行**，注意任务书写的 7655 行与本机实际不一致，见 §8-U1）。
> 所有代码块按"可直接照抄"写，但**编译/运行前请先做 §1.5 的 canary**，因为部分组合会**永久挂死**而不是变慢。

---

## §0 七行摘要

1. **`τ` 从未被公开测过**：本轮检索（exa/tavily/bing/keenable + `gh` code/issues）在昇腾公开材料里**没有找到任何一条** `SyncAll` / `CrossCoreSetFlag` 的单次代价数字；唯一一条沾边的一手实测是**核内** `SetFlag/WaitFlag` 6 对 ≈ 0 µs（被流水掩盖），**与跨核屏障无关**。
2. **"254 次同步 vs 35 µs"那对"互相矛盾的数"是量纲错位**：`35 µs` 是**单步**代价，`8890 µs = 254 × 35 µs` 才是总量（`LIT_PAR_TRIDIAG.md:514` 原文）。所以 `τ ∈ [0.5, 5] µs` 与"每步 35 µs"**完全相容**，`W571_N256_MASTER_SYNTHESIS.md` §7.41.1（`L4372-4388`）与"`τ<0.14 µs` 才可用 40 核"这条判据都应当撤销。
3. 因此 `τ` 的正确用途是 **`p* = W/τ`（并行度上限）**：`τ ≤ 3.5 µs ⇒ n=256 三对角每矩阵 10 核最优`；`τ > 35 µs ⇒ 加核才转负`。**τ 不再是"并行三对角化能否成立"的生死判据。**
4. **主频 1.8 GHz 是标称值，已被两份独立材料证伪**：第三方 910B4 一手实测 = 满载 **1650 MHz** / 空闲 **800 MHz**；`deepseek-ai/DeepEP-Ascend` 把 `1650000000` 硬编码进代码并留 `TODO: no hardcode, obtain by runtime`。所有 cycle↔µs 换算先按 **1.65 GHz** 走。
5. **升频要 ~25 次 launch**（前 1–5 次 14.0–14.9 µs → 26 次后稳定 4.3–4.5 µs）。`msopprof --warm-up` 默认只有 **5**，不够；**空 kernel 地板在 800 MHz 下会假性高 2 倍**。§1 的方案用"一次 launch 内扫完整个 K"来根治这个问题。
6. **官方已有两组能直接当先验的数**：Atlas A2 **满核头开销 ≈ 20~21 µs**；A2 空 kernel 曲线（Mix 口径）`p=1/2/8/10/16/20/24 → 2.72/4.16/5.96/7.42/9.20/11.84/12.66 µs`。⇒ 判据"地板 > 5 µs ⇒ n=16 降 blockDim"**在 p≥8 就已经触发**。
7. **`SyncAll` 硬/软两种在 A2 上都支持**，且都**可扫 `blockDim`**：硬同步用**纯 Vector kernel** 扫 launch 核数即可；软同步用 `usedCores` 参数在**单次 40 核 launch 内**扫参与核数（这是把"地板"与"参与核数"解耦的唯一干净办法）。`linalg_eigh.cpp:3206` 的"子集 launch 必挂（P1）"是**Mix 任务形态**的约束，**不可推广**。

---

## §1 `τ` 微基准的完整可执行方案

### 1.1 先说清楚：到底有几种 `τ`，我们最少要测出 6 个数

| 编号 | 量 | 对应接口（A2 支持情况均已核实） | 为什么必须单列 |
|---|---|---|---|
| **τ_hw_aiv** | 硬同步、仅 AIV 全核 | `SyncAll<true>()`（0 参，**纯 Vector 算子**） | 最常用的那一种；不是下面任何一种 |
| **τ_hw_mix** | 硬同步、AIC+AIV 三段式 | `SyncAll<false>()`（**Mix 任务形态**） | 与 τ_hw_aiv 之差 = **AIC 那一层的代价** ⇒ 判定"有效 p 是 20 还是 40" |
| **τ_soft** | 软同步（GM 计数器） | `SyncAll<true>(gmWs, ubWs, usedCores)` | 唯一能指定**部分核**参与的；用来测 `τ(p)` 的**形状** |
| **τ_fence** | 屏障 + 数据可见性收口 | 屏障 + `dcci/dsb`（PTO 明说屏障**不刷 cache**） | 算法里每一次同步都要带它；**只测裸屏障会系统性低估** |
| **τ_ib** | `IBSet/IBWait` 单向 | `IBSet<true>(gmWs, ubWs, blockIdx, eventID)` | 软件同步，纯轮询，量级完全不同 |
| **τ_cc** | `CrossCoreSetFlag/WaitFlag` | 模式 0 / 1 / 2（flagId 11–14） | 与硬 `SyncAll` 共用 flag 资源（见 §1.3） |

> **关键口径提醒（PTO 原文）**：`SYNCALL` "guarantees barrier **arrival** and nothing else … it does **not** wait for preceding data instructions on the same core"、"neither hard nor soft mode **flushes the cache** for business data"。⇒ **裸屏障 = 下界**，`τ_fence` = 上界。两个都要给，报表里成对出现。

### 1.2 核心设计：**一次 launch 内扫完整个 K 序列**（而不是每个 K 一次 launch）

任务书要求的 `K = 0/1/2/4/8/16/32/64/128/256` 十档 × `R` 次重复 × `p` 八档 × 4 种模式 = 320 格 × 21 = 6720 次 launch。这有两个致命缺点：
- 每次 launch 都要重新经历升频（§0-⑤），**小 K 的点必然在低主频上**，斜率被污染；
- launch 间的 dispatch 抖动 ±2 µs 双峰（本仓 `W571y_HW_BASELINE_MINED.md:183` 有原始记录）会直接进截距和斜率。

**改为：在 kernel 内部用一段 `for j` 循环把整张 K 表跑一遍，每次 launch 输出全表。** 好处：
- 所有 K 点共享**同一个主频状态、同一次 dispatch、同一个地板** ⇒ 斜率是"同一次 launch 内"的配对斜率，`TaskDuration`/`aiv_total_cycles` 里的常数项**精确抵消**；
- 每个 rep 直接产出**一个斜率**（而不是 10 个点），`R` 个斜率就是 `R` 个独立样本，置信区间非常好算（§1.6）；
- 每格里 K=0 的样本就是**同一条件的自地板**，可用于验证 §3 的地板。

> ⚠️ 前提：所有核必须执行**完全相同的次数与顺序**（软同步的硬约束："every participating core … in the same order and the same number of times"，否则 deadlock）。下表方案天然满足。

### 1.3 完整 kernel（可直接照抄）：`tau_bench.asc`

```cpp
// ============================================================================
//  tau_bench.asc  —  τ 微基准（单核 barrier-only / 硬同步 / 软同步）
//  编译: bisheng tau_bench.asc -o tau_bench --npu-arch=dav-2201 -g
//  运行: msopprof --warm-up=100 --aic-metrics=ArithmeticUtilization \
//          ./tau_bench <mode> <p> <usedCores> <outDir>
//    mode: 0=地板(K=0 only)  1=硬同步 AIV-only  2=软同步  3=硬同步+围栏(fence)
//  产物: out/core{i}_c0.bin / out/core{i}_c1.bin  (每档 K 一对绝对时刻)
// ============================================================================
#include "kernel_operator.h"
using namespace AscendC;

// Atlas A2: GetSystemCycle(ISASI) 的计数频率 = 50 MHz ⇒ 1 tick = 20 ns
// (官方原文: "针对Atlas A2系列产品…按照50MHz的频率…time = (cycle数/50)us")
// 注意: 这是【系统参考时钟】，不是 AI Core 主频; 主频要从 aiv_total_cycles 反算(§2)
constexpr int64_t kTickPerUs = 50;
constexpr int32_t kMaxK      = 11;      // 本表档位数
constexpr int32_t kMaxCore   = 64;      // 核数上界, 留余量

// 档位表用 switch 而不是 static 局部数组: 设备侧 static 数组可能被放进常量区,
// 带来初始化顺序/拷贝语义的不确定性, 且 switch 是零成本的。
__aicore__ inline int32_t kList(int32_t j) {
    switch (j) {
        case 0:  return 0;
        case 1:  return 1;
        case 2:  return 2;
        case 3:  return 4;
        case 4:  return 8;
        case 5:  return 16;
        case 6:  return 32;
        case 7:  return 64;
        case 8:  return 128;
        case 9:  return 256;
        default: return 512;   // 任务书要求到 256; 多测一档 512 用来看 queueing 饱和
    }
}

extern "C" __global__ __aicore__ void tau_bench(GM_ADDR gmWs, GM_ADDR gmC0, GM_ADDR gmC1,
                                                int32_t mode, int32_t usedCores)
{
    GlobalTensor<int32_t> ws;
    GlobalTensor<int64_t> c0g, c1g;
    ws .SetGlobalBuffer((__gm__ int32_t*)gmWs);
    c0g.SetGlobalBuffer((__gm__ int64_t*)gmC0);
    c1g.SetGlobalBuffer((__gm__ int64_t*)gmC1);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * kMaxCore);            // 软同步要求 >= 32B * GetBlockNum()
    LocalTensor<int32_t> ubWs = ubBuf.Get<int32_t>();

    const int32_t me = GetBlockIdx();

    // ---- (a) kernel 内预热: 把主频拉到稳态, 与 msopprof 的 --warm-up 独立 ----
    //      依据: 第三方实测升频要 ~25 次 launch; 这里用 64 次屏障对齐主频状态
    if (mode != 0) {
        for (int32_t w = 0; w < 64; ++w) {
            if (mode == 1 || mode == 3) { AscendC::SyncAll<true>(); }
            else                        { AscendC::SyncAll<true>(ws, ubWs, usedCores); }
        }
    }

    // ---- (b) 主循环: 一次 launch 扫完整张 K 表 ----
    for (int32_t j = 0; j < kMaxK; ++j) {
        const int32_t K = kList(j);

        PipeBarrier<PIPE_ALL>();                       // 让窗口包含屏障的全流水效应
        const int64_t t0 = GetSystemCycle();           // 绝对时刻, 跨核可比(系统计数器)

        for (int32_t i = 0; i < K; ++i) {
            if (mode == 1) {
                AscendC::SyncAll<true>();                                  // 硬, AIV-only
            } else if (mode == 2) {
                AscendC::SyncAll<true>(ws, ubWs, usedCores);               // 软
            } else if (mode == 3) {
                AscendC::SyncAll<true>();                                  // 硬 + 围栏
                // 让业务数据在屏障处真正可见: 屏障不刷 cache, 必须自己收口
                // dcci/ dsb 的具体可用形式以 CANN 头文件为准; 若无, 用一次 GM 往返代替
                AscendC::DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                                                 DcciDst::CACHELINE_OUT>(ws);
            }
        }
        PipeBarrier<PIPE_ALL>();
        const int64_t t1 = GetSystemCycle();

        c0g.SetValue((int64_t)me * kMaxK + j, t0);
        c1g.SetValue((int64_t)me * kMaxK + j, t1);
    }
}
```

**为什么用 `GetSystemCycle` 而不是 `clock64()`**：前者是官方接口，A2 支持，`int64` 返回值，且官方给了 50 MHz 换算；它是**系统级**计数器（"随系统时钟持续递增"），因此**跨核的绝对值可直接比较** —— 这是下面 §1.4 拆"到达偏斜"与"等待时长"的前提。

### 1.4 从"时刻"到"τ"：三层读数，别混用

设第 `i` 核第 `j` 档的采样为 `t0[i][j]`, `t1[i][j]`（单位 tick，1 tick = 20 ns）。

```text
每核区间时长      D[i][j]   = t1[i][j] - t0[i][j]
到达偏斜(入栏)    A[j]      = max_i t0[i][j] - min_i t0[i][j]
释放偏斜(出栏)    B[j]      = max_i t1[i][j] - min_i t1[i][j]
串行化屏障代价    S[j]      = max_i D[i][j] + A[j]        ← 算法要付的
单核等待代价      W[j]      = median_i D[i][j]            ← 单核视角
```

- **`τ_serial` = dS/dK**（用 `S[j]` 对 `K` 回归）—— 填进 `T = W/p + S·τ` 的**应该是这个**；
- **`τ_wait` = dW/dK**（用 `W[j]` 对 `K` 回归）—— 想拆"纯等待 vs 偏斜"时用；
- 若 `A[j]` 随 `K` 增大而增大，说明**屏障本身在制造偏斜**（例如中央计数器排队），此时 `τ_serial > τ_wait`，二者**不能互相替代**。

> 20 ns 的 tick 对 `K=256` 毫无压力（窗口 ~5–100 µs）。对 `K=1` 则分辨率不足 —— 所以 `K=1` 那一档**只用来验线性，不单独用来出 τ**。

### 1.5 必须扫 `blockDim`（p），且**三种扫法互不等价**

| 目的 | 用什么 | 怎么扫 p | 会不会挂 |
|---|---|---|---|
| `τ(p)` 的形状（`∝⌈log₂P⌉` 还是 `∝P`） | **软同步 `usedCores`** | 单次 40 核 launch，`usedCores = p`；**`blockIdx >= p` 的核直接 `return`，绝不许调屏障**（官方硬约束） | 安全 |
| 硬同步的真实代价 vs p | **纯 Vector kernel + `blockDim = p`** | `<<<p, ...>>>`，p = 1/2/4/8/10/16/20/40 | `p` 等于 launch 核数，安全 |
| AIC 那一层的代价 | **`SyncAll<false>()`**，Mix 任务形态 | `blockDim` 计 **AI Core 数**，AIV = 2× | ⚠ 见下 |

**⚠ 反例警告（本仓已踩过）**：`linalg_eigh.cpp:3206` 写"满核 launch, `SetBlockDim == GetCoreNumAiv()`（=40），**子集 launch 必挂**"。这条**只对 Mix 任务形态成立**（`KERNEL_TASK_TYPE(_, KERNEL_TYPE_MIX_AIV_1_0)` 那条路径）。官方对 `SyncAll<true>` 的说明是"**纯 Vector 算子**的全核同步"，A2 支持；对 Mix 形态才有"三个核间同步"的三段式要求。**不要把 P1 当成"硬同步不能扫 blockDim"。**

### 1.6 统计：斜率 + 置信区间（两条腿都要）

设某 `(mode, p)` 下拿到 `R` 次 launch，每次 launch 给出整条曲线 `{(K_j, T_j)}_{j=0..10}`（`T` 可以是 tick、`TaskDuration`、或 `aiv_total_cycles`）。

**腿 A：launch 内 OLS 斜率（每 rep 一个 τ）**
```text
对某个 rep:  β = Σ(K_j - K̄)(T_j - T̄) / Σ(K_j - K̄)²
             α = T̄ - β·K̄                       ← 截距 = 地板 + 循环开销
             σ² = Σ(T_j - α - βK_j)² / (n - 2)
             se(β) = sqrt(σ² / Σ(K_j - K̄)²)
             R² = 1 - RSS/TSS                    ← 单调性健康度
```
**腿 B：跨 rep 的稳健区间（推荐主用）**
```text
得到 {β_1 ... β_R} ⇒ τ̂ = median(β)
95% CI 用 bootstrap: 有放回重抽 R 个 β, 算 median, 重复 10000 次, 取 2.5%/97.5% 分位
另报 min(β) 与 IQR(β)/τ̂   ← IQR/τ̂ > 0.15 说明这次测量不可用, 换夜间独占重跑
```

**为什么两条腿**：腿 A 的 CI 只反映"同一次 launch 内的拟合误差"，**不含**主频抖动、dispatch 抖动这类 run-to-run 项；腿 B 含。两者差异大 ⇒ 说明 run-to-run 噪声主导 ⇒ **以腿 B 为准**。

**单位**：`GetSystemCycle` 口径 `τ[µs] = β_tick / 50`；`aiv_total_cycles` 口径 `τ[µs] = β_cyc / (f_GHz × 1000)`，`f` 取 §2 实测值（**不要用 1.8**）。

### 1.7 预注册（先写下预期，再测，防止事后解释）

| 预测 | 若被证实 | 若被否证 |
|---|---|---|
| `R² > 0.995`（K 与耗时的线性） | 斜率法成立 | 屏障有 queueing/饱和 ⇒ 只能报"区间有效"的 τ，并改用 `K ≤ K*` 段拟合 |
| `τ_soft > τ_hw_aiv`（软同步更贵） | 与"中央计数器 O(P)"一致 | 说明 GM 原子加极快，硬同步的省时不在单次而在抖动 |
| `τ_soft(p)` 近似 ∝ p，`τ_hw_aiv(p)` 近似 ∝ ⌈log₂p⌉ | 文献模型（dissemination/tournament）在昇腾成立 | 说明是桶形/网格型硬件屏障，`p=40` 的风险比预期低 |
| `τ_hw_mix - τ_hw_aiv` ≈ 常数且 > 0 | AIC 那一层是**固定加价**，不是乘性 | 说明两级结构的耦合比预想紧 |
| `τ_serial > τ_wait` 且差距随 p 增大 | 偏斜主导 ⇒ `p*` 要按 `τ_serial` 打折 | 时钟/计数器读数可能不可跨核比较，先做 §1.5 的自检 |

### 1.8 运行矩阵与挂死防护

```text
cell = (mode, p) :
  mode 0 (地板)      : p = 1,2,4,8,10,16,20,40                        → 8 格
  mode 1 (硬 AIV-only): p = 1,2,4,8,10,16,20,40                        → 8 格
  mode 2 (软)        : p = 1,2,4,8,10,16,20,40 (usedCores=p)           → 8 格
  mode 3 (硬+fence)  : p = 4,10,20,40                                  → 4 格
  另设 mix 入口      : p_AIC = 1,2,4,8,10,20 (AIV=2×)                  → 6 格
每格 R = 21 次 launch（奇数, 便于取中位）
```

- **每格独立超时**（建议 120 s）。超时 = 该组合非法（不是慢），**记 `HANG` 并跳过**，不要重试同一组合。
- **先跑 canary**：`mode=1, p=40, K 最小档`，单独一次；通过后再上矩阵。
- 软同步每格前必须确认 `gmWorkspace` **已清零**（官方："若同步标志的初始值为 1，IBWait 可能提前结束"；软 `SyncAll` 同理）。清零放在 host 侧每次 launch 之前，**不要**依赖 kernel 内自清。
- `p=40` 的软同步是**已知风险点**：40 核往**同一个 int32** 做原子加并轮询同一 cache line，PTO 与 DeepEP 都明确警告"NPU will break down if too many requests fall at the same address"，DeepEP 为此专门插 `nop<300 周期>` 降低轮询频率。**若 `p=40` 软同步结果方差爆炸或挂死，这本身就是一条结论**（见 §7 判据 D4）。

### 1.9 两级结构（"有效 p 是 20 还是 40"）的专门测法

```cpp
// tau_bench_mix.asc  —— 只测 AIC+AIV 三段式硬同步, 与 AIV-only 相减得 AIC 层代价
// 编译: bisheng tau_bench_mix.asc -o tau_bench_mix --npu-arch=dav-2201 -g
// 任务形态: 必须 MIX(AIC 与 AIV 都被拉起)。★ 具体宏名以 CANN 头文件为准,
//           候选 KERNEL_TYPE_MIX_AIC_1_1 / KERNEL_TYPE_MIX_AIC_1_2
//           (本仓 op_kernel 用的 KERNEL_TYPE_MIX_AIV_1_0 是 AIV-only, 不能用于本测试)
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void tau_bench_mix(GM_ADDR gmC0, GM_ADDR gmC1)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);   // ← 待核实, 见 §8-U4
    GlobalTensor<int64_t> c0g, c1g;
    c0g.SetGlobalBuffer((__gm__ int64_t*)gmC0);
    c1g.SetGlobalBuffer((__gm__ int64_t*)gmC1);

    // 三段式: ①AIC等AIV ②所有AIC互等 ③AIV等AIC —— 由 SyncAll<false> 一次完成
    for (int32_t w = 0; w < 64; ++w) { AscendC::SyncAll<false>(); }

    const int32_t me = GetBlockIdx();                    // AIC 口径
    const int32_t sb = GetSubBlockIdx();                 // AIV 内 0/1
    const int64_t slot = (int64_t)me * 2 + sb;

    PipeBarrier<PIPE_ALL>();
    const int64_t t0 = GetSystemCycle();
    for (int32_t i = 0; i < 128; ++i) { AscendC::SyncAll<false>(); }
    PipeBarrier<PIPE_ALL>();
    const int64_t t1 = GetSystemCycle();

    c0g.SetValue(slot, t0);
    c1g.SetValue(slot, t1);
}
```

**判定流程（这是"有效 p"的唯一干净答案）**：

1. 先确认 **实际起来多少核**：kernel 里打印 `GetBlockNum()`、`GetBlockIdx()`、`GetSubBlockIdx()`，或从 `ArithmeticUtilization.csv` 的 `block_id` / `sub_block_id` **去重计数**。→ 这一步同时裁决 §8-U2 的"19 还是 20 个 AIC"。
2. 令 `τ_A` = `τ_hw_aiv`（40 AIV，p=40），`τ_M` = mix 入口的 τ（20 AIC + 40 AIV）。
3. 差值 `Δ = τ_M - τ_A`。再把 `Δ` 与"`τ_A` 从 p=20 增到 p=40 的增量"比：
   - `Δ ≈ 0` 且 `τ_A(40) ≈ τ_A(20)` ⇒ 两级耦合很松，**有效 p = 40**；
   - `Δ` 与 `τ_A(40)` 同量级 ⇒ AIC 那一段是硬加价，**有效 p ≈ 20**（+AIC 段固定开销）。
4. 交叉验证：用软同步 `usedCores=20` vs `40` 的**纯 AIV** 差值，独立估计"多 20 个参与者"的边际成本；若 hard 的 `τ_A(40)-τ_A(20)` 与 soft 的边际成本**方向相反**，说明 hard 的 40 核同步不是 40 参与者规模的（例如硬件按 20 个 AIC 组队），**有效 p = 20**。

---

## §2 单核标准主频的实测方案（不要信 1.8 GHz）

### 2.1 三个必须分开的"频率"

| 频率 | 含义 | 官方/实测值 | 怎么得到 |
|---|---|---|---|
| `f_core` | **AI Core 主频**（DVFS 可变） | 标称 1.8 GHz；**实测满载 1650 MHz / 空闲 800 MHz** | §2.2 |
| `f_sys` | 系统参考计数器（`GetSystemCycle`） | **A2 = 50 MHz（20 ns/tick）**，官方明载 | 官方换算常数 |
| `f_rated` | 型号额定值 | 1.5–1.8 GHz 区间（社区来源） | `OpBasicInfo.csv` 的 `Rated Freq` 列 |

**核心陷阱**：`GetSystemCycle` 走 **50 MHz**，`aiv_total_cycles` 走 **`f_core`**。两者相差 ~33 倍。**任何把 `GetSystemCycle` 差值当 core cycle 用的换算都是错的**，反过来也一样。这也是 1.8 GHz 这个标称值最大的危害来源。

### 2.2 黑盒法（主用）：`aiv_total_cycles` ÷ `aiv_time(us)`

`ArithmeticUtilization.csv` 官方字段定义（已核实）：
- `aiv_time(us)` = "该 Task 被分配到每个 AI Vector Core 计算单元上后，每个 AI Vector Core 计算单元上的执行时间，单位 us"
- `aiv_total_cycles` = "…每个 AI Vector Core 计算单元上的执行的 cycle 总数"

```text
f_core[GHz] = aiv_total_cycles / (1000 × aiv_time_us)
```
例：`aiv_total_cycles = 1650`，`aiv_time = 1.0 µs` ⇒ `f_core = 1.65 GHz`。

```python
# freq_check.py  — 逐核、逐 block 反算主频
# 用法: python freq_check.py OPPROF_xxx/ArithmeticUtilization.csv
import csv, sys, statistics

def pick(row, *names):
    for n in names:
        for k in row:
            if k and n.lower() in k.lower():
                return row[k]
    return None

path = sys.argv[1]
fs = []
with open(path, newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        c = pick(row, 'aiv_total_cycles'); t = pick(row, 'aiv_time')
        if not c or not t:            continue
        try: c = float(c); t = float(t)
        except ValueError:            continue
        if t <= 0 or c <= 0:          continue
        fs.append((pick(row,'block_id'), pick(row,'sub_block_id'), c/(1000.0*t)))

if not fs:
    print('!! 没有可用行: 先确认列名(见 §8-U3)'); raise SystemExit(1)
vals = [x[2] for x in fs]
print(f'n={len(vals)}  median f_core = {statistics.median(vals):.4f} GHz')
print(f'min={min(vals):.4f}  max={max(vals):.4f}  极差/中位={ (max(vals)-min(vals))/statistics.median(vals)*100:.1f}%')
print('按核明细(前 10):', [(b, s, round(v,4)) for b,s,v in fs[:10]])
# 判据: 极差/中位 < 3% ⇒ 该次采集主频稳定, 可用于 cycle<->us 换算
```

**为什么这是"标准主频"而不是"瞬时主频"**：`aiv_time` 与 `aiv_total_cycles` 是**同一时间窗**的两个侧面，两者的比值就是窗口内的**平均** `f_core`。要拿"稳态主频"，就取 §1 那种**长窗口**（K=256 档）的比值；要拿"空闲主频"，取 K=0 档。

### 2.3 白盒法（交叉验证）：`OpBasicInfo.csv` 的 `Current Freq` / `Rated Freq`

官方字段定义（已核实）：`Current Freq` = "Task Duration 过程中的频率"，`Rated Freq` = "Task 运行时额定频率"。

```text
若 Current Freq < 0.97 × Rated Freq  ⇒ 本次采集在降频态, 全部 cycle↔µs 账按
                                       f_correct = Rated/Current 修正后再用
τ_true = τ_measured × f_actual / f_rated
```
> ⚠ 这一列是**降频判据的官方出入证**。凡是 `Current < Rated` 的 rep，**整条剔除**，不要"修正后使用" —— 因为降频通常伴随 K 依赖（大 K 反而升频），修正会引入伪斜率。

### 2.4 升频稳态：本仓已有原始证据，必须据此设定协议

| 观测（第三方一手实测，910B4 / CANN 8.5.0） | 数值 |
|---|---|
| 前 1–5 次 launch | 14.0 – 14.9 µs |
| 第 6–21 次 | 7.2 – 7.5 µs |
| 第 22–25 次 | 陡降 |
| 第 26–1220 次 | **4.3 – 4.5 µs（占 99.5%）** |
| 频率 | 800 MHz → **1650 MHz** |

⇒ **协议**：
1. `msopprof --warm-up=100`（默认 5 远远不够）；
2. kernel 内再做 **64 次屏障预热**（§1.3 的 (a) 段）；
3. `R=21` 次里**丢掉前 3 次**，用后 18 次；
4. 判据：`IQR(β)/median(β) < 0.15`，否则重跑。

### 2.5 兜底核对（host 侧，只用于排除数量级错误）

- `npu-smi` 有频率查询子命令（本机未验证具体 flag，见 §8-U5）；用它确认"满载 1650 / 空闲 800"是否在我们的板子上重现。
- **不要**用 host 侧 `aclrtEventElapsedTime` 当 τ 的口径：本仓实测 host 侧 `launch+sync` = **12.2–16.3 µs**（单核 CPU host），`per_call` 抖动 ±6.5%；这个量级**比 τ 本身大一个数量级**，只能用来给地板量级做 sanity check。

---

## §3 "空 kernel 地板"的扫描方案

### 3.1 官方先验（可以直接当预期值）

**A2 空 kernel 曲线**（官方《分析性能数据》"方法四：查看头开销"，图 `header_cost`，本站已下载副本：`D:\cann2026\ref\research\_img\header_cost.png`）：

| 核数 p | 1 | 2 | 8 | 10 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|---|
| **Mix 空 kernel (µs)** | 2.72 | 4.16 | 5.96 | 7.42 | **9.20** | **11.84** | 12.66 |
| **纯 Cube 空 kernel (µs)** | 2.52 | 2.92 | 3.20 | 3.96 | 4.49 | 5.06 | 5.70 |

同页原文还有一条**点名 A2** 的数：**"以 Atlas A2 系列产品为例，满核头开销约为 20~21 微秒"**，并明确"通过上板 Profiling 数据（**空核函数（Kernel）时的 TaskDuration 数据**）可以看到每个核的启动开销耗时" —— 这正是本节要做的测量，且**官方给的就是 `TaskDuration` 口径**。

> 🔴 两点限制：(1) 曲线的器件口径未注明（x 轴只到 24 核），只能当**形状先验**，不能直接当我们的 p=20/40 地板；(2) 把 Mix 曲线外推到 40 核得 ≈ 20.2 µs，与"满核 20~21 µs"吻合 —— 这是**推导**，不是测量。

### 3.2 扫描方案

- kernel：`mode=0`（§1.3 的同一份二进制、同一个函数），K 全档都走 `K=0` 分支（循环不执行）。这样**地板与 τ 测量共用一条编译产物**，排除"两份代码 icache/寄存器分配不同"带来的假差。
- `blockDim`：`p = 1,2,4,8,10,16,20,40`（AIV 口径）；Mix 口口径另做 `p_AIC = 1,2,4,8,10,20`。
- 每格 `R = 31`（地板比 τ 更容易被抖动污染，多取一点）。
- **统计量用 `min` 与 `median` 两个都报**：
  - `min` = 地板的物理下界（抖动只会加不会减）；
  - `median` = 我们真正会遇到的常态。
  - **判定用 `median`，配额计算用 `min`。**
- 三种口径各算一遍：`TaskDuration`（含 dispatch，官方口径）、`aiv_time`（纯执行）、`GetSystemCycle` 窗口（纯 kernel 内）。

### 3.3 `p=20` vs `p=40` 的地板差 —— 怎么算、怎么用

```text
Δfloor = floor(p=40) - floor(p=20)          # 单位 µs, 同一 mode 口径
若 Δfloor > 0.15 × (n=16 的单核总工作量)    # n=16 总工作量约 20.3 µs(本仓成本模型)
    ⇒ 对 n=16 这种小规模, 升到 40 核是净亏
```

本仓成本模型（`_prof.log`，24.6 ns/op 的**静态估算**，非上板实测）给 `n=16: ops=827 → 20.3 µs`。若 `Δfloor ≈ 9 µs`（由官方曲线 11.84 外推 40 核 ≈ 20.9 的差），则 `Δfloor / 20.3 = 44%` —— **远超 15% 阈值**。

### 3.4 怎么把地板从算法账里扣掉（三条纪律）

1. **优先用差分，不用减法。** 同一 `p` 下的 `τ` 用斜率法（截距里已经含地板，斜率里不含）——**斜率法天然免疫地板**。只有在必须**跨 `p` 比较**时才做减法。
2. 跨 `p` 比较时用 `T_pure(p) = T_meas(p) - floor(p)`，其中 `floor(p)` 取**同一次采集、同一 `mode`、同一 `R` 中位**的空 kernel 值。**不要**用官方曲线值去减（器件/形态不同）。
3. 地板**不可加**：它是 dispatch + 核启动 + TLB + 同地址冲突的复合量，随 `p` 非线性（官方曲线在 p≈2 和 p≈16 附近有折点）。所以 `T_meas = T_pure + floor(p)` 只在**同一 p 内**成立；跨 p 建模请写成 `T(p) = W/p + S·τ(p) + floor(p)` 并对三者分别测量。

---

## §4 `core*_instr_exe.csv` 的读法与"1 语句 = 几条 ISA"判据

### 4.1 文件与字段（官方已核实）

**路径**：`OPPROF_{ts}_XXX/simulator/core{N}.veccore{M}/core{N}.veccore{M}_instr_exe.csv`（Cube 核为 `core*.cubecore*`）。

| 文件 | 字段 | 含义 |
|---|---|---|
| `core*_instr_exe.csv` | `instr` | 指令名称 |
| | `addr` | 指令 PC 地址 |
| | `pipe` | 流水类型（MTE1/MTE2/MTE3/VEC/CUBE） |
| | `call_count` | **该指令的调用次数** |
| | `cycles` | 该指令执行的 cycle 总数 |
| | `running_time(us)` | 该指令的有效执行时间 |
| | `detail` | 参数细节（源/目的地址、长度、步幅） |
| `core*_code_exe.csv` | `code` | `代码文件路径:行号` |
| | `call_count` | **对应代码行所涉及指令的调用次数** |
| | `cycles` | 该行涉及的指令的 cycle 总数 |
| | `running_time(us)` | 该行的有效执行时间 |

> ⚠ **`instr_exe.csv` 没有源码行号列**，`code_exe.csv` 没有 PC 列。所以**不能**直接用 instr 表做"行→指令"归属。归属关系只在 `visualize_data.bin`（MindStudio Insight 的算子代码热点图）里。

### 4.2 三个可操作的判据（按可信度排序）

**判据 ①（最硬，推荐）：已知动态行程数的行 → `call_count / D = ISA/语句`**

```text
对某条语句所在的源码行 L：
    D_L = 该行的动态执行次数（已知常数：K 循环圈数 / if 分支恒真 / 初始化行 = 1）
    ISA_per_stmt(L) = call_count(L) / D_L
取 5–8 条不同类别的语句（1 条向量 Add、1 条标量 GetValue、1 条 DataCopy、1 条 Duplicate、
1 条 Gather、1 条初始化），各类各取中位 ⇒ 得到【分类 ISA/语句表】。
```

**判据 ②（辅助）：静态码量上界**

```text
n_static_instr = instr_exe.csv 中 addr 的去重行数      # = 整个 kernel 的静态指令数
ISA_per_stmt_global ≤ n_static_instr / 830              # 上界, 因为含框架内联/tail/初始化
```
这个上界**必然偏高**（`DataCopy` 会被展开成多条、标量地址计算会内联），所以只用来**证伪"ISA/语句 ≈ 1"**：若 `n_static_instr/830 < 1.5`，那"1 语句≈1 ISA"才可能成立。

**判据 ③（决定性，若要精确）：差分微核**
把 `AscendC::Add(r, a, b, cnt)` 写成固定行程 `T` 的循环，分别放 `N` 条与 `N+1` 条**同类**语句，两次仿真相减：
```text
ISA_per_stmt(class) = ( Σ_addr(N+1) - Σ_addr(N) )      # 静态差
cycles_per_stmt     = ( Σcycles(N+1) - Σcycles(N) ) / T
```
这个办法**唯一能给出"每条语句多少 ISA + 多少 cycle"**，且不受框架代码干扰。

### 4.3 ⚠️ 必须纠正的一处推理：**"ISA/语句塌了 ⇒ 82% 模型塌了"不成立**

任务书里的推理链是："若测得 ISA/语句 ≈ 1，则'282 条标量语句 = 82% 时间'的模型塌成 ~34%，必须重算"。

**这条推理不成立**，因为时间占比 ≠ 语句数占比 × ISA 数占比：

```text
时间占比_i = (语句数_i × ISA/语句_i × cycle/ISA_i) / Σ(...)
```
- 一条**向量** ISA 处理 64/128/256 个元素（`aiv_time` 里一条 `Add(cnt=256)` 的 `cnt` 就是 element 数），一条**标量** ISA 处理 **1** 个元素；
- 所以标量语句的 `cycle/ISA` 与向量语句**不同量纲**。`ISA/语句` 从 4 降到 1，只会让**分母**变小，同时把权重从"常数开销"移向"元素数"，**不能反推 82% → 34%**。

**正确的判据（直接用官方现成列，不需要数 ISA）**：

| 判据 | 怎么读 | 阈值 |
|---|---|---|
| **主判据** | `PipeUtilization.csv` 的 `aiv_scalar_time(us) / TaskDuration(us)`；或 `ArithmeticUtilization.csv` 里 `aiv_vec_ratio` 的补集（近似） | 标量占比 ≥ 70% ⇒ "标量主导"成立 |
| **独立佐证（本仓已有第三方实测）** | 910B4 上 scalar 占 `TaskDuration` = **38–46%**（三次不同 shape/版本：46% / 39% / 40.3%），`vec` 仅 8–16%，`mte2` 24–33%，`icache_miss` 6.3–6.4% | **项目自身的 82% 与第三方 38–46% 差 2 倍 ⇒ 82% 需要重新标定** |
| **`ISA/语句` 的真实用途** | 只用来解释**为什么**标量贵：若 `ISA/语句(标量) ≈ 1` 而标量仍占 40%+，结论是"标量指令**单条就慢**（GetValue/SetValue 往返 UB，延迟高）"，而不是"语句数被高估" | — |

> ⇒ **结论**：任务书要求测的 `ISA/语句` 照测（§4.2 判据 ①②③），但它的判定树应当改成 **"ISA/语句 用来决定优化手段（减少标量语句 vs 减少标量语句的 ISA），不决定 82% 模型的存亡"**。82% 模型的存亡由 `aiv_scalar_time` 直接裁决 —— 而**现成的第三方实测已经把 82% 打成 38–46%**。

### 4.4 落地脚本（照抄）

```python
# isa_per_stmt.py <simulator_dir>
# 输出: (a) 静态码量上界  (b) 指定行的 ISA/语句  (c) 全表 top 热行
import csv, sys, glob, os, statistics, collections

d = sys.argv[1]
instr_files = glob.glob(os.path.join(d, '**', '*_instr_exe.csv'), recursive=True)
code_files  = glob.glob(os.path.join(d, '**', '*_code_exe.csv'),  recursive=True)
print(f'instr 文件 {len(instr_files)} 个, code 文件 {len(code_files)} 个')
if not instr_files: raise SystemExit('!! 没有 instr_exe.csv: 确认是 msopprof simulator 产物, '
                                     '且 A2 上 --aic-metrics 不要用 InstrTimeline(A2 不支持)')

# (a) 静态码量上界 (取 core0.veccore0)
f0 = instr_files[0]
addrs, tot_dyn = set(), 0
with open(f0, newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        a = row.get('addr'); addrs.add(a)
        try: tot_dyn += int(float(row.get('call_count') or 0))
        except ValueError: pass
print(f'[a] {os.path.basename(f0)}: 静态指令(去重 addr)={len(addrs)}  动态指令总数={tot_dyn}')
print(f'    静态/830 语句 上界 = {len(addrs)/830:.2f}  ISA/语句   <-- 只用于证伪 "≈1"')

# (c) 行级热点 (取 core0.veccore0 的 code_exe)
cf = [x for x in code_files if 'veccore0' in x] or code_files
rows = []
with open(cf[0], newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        try: cc = int(float(row.get('call_count') or 0)); cy = int(float(row.get('cycles') or 0))
        except ValueError: continue
        rows.append((row.get('code'), cc, cy, row.get('running_time(us)')))
rows.sort(key=lambda r: -(r[2] or 0))
print(f'\n[c] {os.path.basename(cf[0])} cycle 最高的 15 行:')
print(f"{'code':<46}{'call_count':>11}{'cycles':>10}{'us':>9}{'ISA/语句(需D)':>16}")
for code, cc, cy, us in rows[:15]:
    print(f'{str(code)[:45]:<46}{cc:>11}{cy:>10}{str(us):>9}{"—":>16}')
print('\n  → 对其中行程数 D 已知的行: ISA/语句 = call_count / D   (见 §4.2 判据①)')
```

---

## §5 每个测量项的判据表（"若测得 X，则做 Y"）

> 说明：本节的阈值严格照任务书给定的写；**任务书有三条阈值来自 §0-② 的量纲错位，已在 §5.1 给出修正版**，两组并列，不覆盖。

### 5.1 `τ`（核心项）

| # | 条件 | 动作 | 依据 |
|---|---|---|---|
| T1 | `τ ≤ 3.5 µs` | `p* = 35/τ ≥ 10` ⇒ **n=256 三对角"每矩阵 10 核"是最优档，可直接上** | `p* = W/τ`，`W_step = 35 µs`（本仓 §7.30.5 / `W571y_TWO_LEVERS_AUDIT.md:414`） |
| T2 | `τ > 3.5 µs` | `p* < 10` ⇒ 要么**降 batch（每矩阵升到 20 核）反而更亏**，要么**保持串行**；不要盲目加核 | 同上 |
| T3 | `τ > 35 µs` | **加核在任何核数下都是负收益** ⇒ 三对角化**保持串行**，资源全压 GEMM 段 | 本仓临界 τ = 35 µs |
| T4 | `τ < 0.14 µs` | ⚠ **任务书原判据："可以把 40 核全用上"** —— **但 0.138 = 35 µs / 254** 是"把 254 次屏障压进**单步**预算"的算法，量纲错位（§0-②） | 建议：**改用 T1/T3**；若坚持保留，请标注它只在"S=254 且要求屏障开销 < 单步成本"这一强条件下成立 |
| T5 | `τ ∈ [0.5, 5] µs` | **与 35 µs/步 完全相容**（屏障占 `p=10` 时总时间 `254τ/(889+254τ)` = 6%–59%）；**不要**以此否证"并行三对角化" | `T = 8890/p + S·τ` |
| T6 | 屏障开销希望 ≤ 总时间 10%（`p=10`） | 需 `τ ≤ 0.39 µs` | 解 `254τ ≤ 0.1(889+254τ)` |
| T7 | 屏障开销希望 ≤ 总时间 10%（`p=40`） | 需 `τ ≤ 0.097 µs` | 解 `254τ ≤ 0.1(222+254τ)` |
| T8 | `τ_soft(p)` 随 p 近似线性增长，且 `τ_soft(40) > 3×τ_soft(10)` | 软同步 = 中央计数器 ⇒ **永远优先硬同步**；需要部分核参与时才用软，且 `usedCores` 尽量小 | §1.7 预测表 |
| T9 | `τ_hw_aiv(40) - τ_hw_aiv(20) < 0.1 µs` | 硬同步对 p 不敏感 ⇒ **放心把 p 提到 40**（对应本仓"128→256 节点屏障只涨 3.8%"的类比） | 文献 `τ ∝ ⌈log₂P⌉` |
| T10 | `τ_fence > 2 × τ_hw_aiv` | 说明**围栏（cache 收口）才是真成本** ⇒ 算法层优先做"**减少同步次数**"而不是"降低单次屏障价"；`S` 从 254 压到 ~24 的价值被放大 2 倍 | PTO："不刷 cache" |
| T11 | `p=40` 软同步 `IQR/median > 0.5` 或挂死 | 记为该形态**不可用** ⇒ 部分核参与只能用硬同步的 `blockDim` 扫法，软同步上限按实测能跑通的最大 p | PTO/DeepEP 的同地址警告 |

### 5.2 主频

| # | 条件 | 动作 |
|---|---|---|
| F1 | 实测 `f_core` ∈ [1.60, 1.70] GHz | 确认"标称 1.8 是错的"，**全仓库所有 cycle→µs 换算改 `1.65`**（含 `_prof.log` 的 24.6 ns/op 折算） |
| F2 | 实测 `f_core` ≈ 1.8 GHz | 本仓第三方 1650 MHz 与 DeepEP 的 1.65e9 都是**其它 SKU**；把本机型号/`npu-smi` 版本写进 §8，按本机值走 |
| F3 | `Current Freq < 0.97 × Rated Freq` | 整条 rep 剔除（不要修正后使用） |
| F4 | K=0 档的 `f_core` 明显低于 K=256 档（比值 < 0.8） | **地板是"降频态地板"**，会比真实部署更悲观；地板报表必须标注主频，且"扣地板"要用**同主频档**的 K=0 值 |
| F5 | 极差/中位 > 3%（同一次采集内逐核） | 该采集有核间主频不一致（或计数器不同步）⇒ **禁止**用 `aiv_total_cycles` 做工时归属，退回 `GetSystemCycle`（50 MHz 系统域） |

### 5.3 空 kernel 地板

| # | 条件 | 动作 |
|---|---|---|
| L1 | `floor(40) - floor(20) > 5 µs` | **n=16 必须降 blockDim**（任务书判据；官方曲线暗示 `Δfloor ≈ 9 µs`，**大概率触发**） |
| L2 | `floor(p) > 5 µs` 且 `p ≥ 8` | ⚠ 官方 Mix 曲线 `p=8` 已是 **5.96 µs** ⇒ **n≤16 的格子应在 p ≤ 4~8 运行**；n=16 现在用 4 核是对的，不要为了"并行"提到 10+ |
| L3 | `floor(p) / T_meas(p) > 0.3` | 该 `p` 下**地板主导**，任何"算法优化"的收益上限是 `1 - floor/T`；先把 `p` 降下来再优化 |
| L4 | 地板 `min` 与 `median` 差 > 1.5 µs | 采集环境不稳（同机其他任务/降频）⇒ 换独占时段重跑，报表用 `median` 但标注 `min` |
| L5 | 实测 `floor(20)` 与官方 11.84 µs 差 > 2× | 我们的器件/形态与官方曲线口径不同（官方未注明器件）⇒ **官方曲线降级为"只给形状"**，不得再用它的绝对值 |

### 5.4 `ISA/语句`

| # | 条件 | 动作 |
|---|---|---|
| I1 | `ISA/语句 > 3`（向量类语句） | 任务书判据："§7.31 的 82% 模型成立" —— ⚠ **采纳但需加限定**：它只说明"语句→指令的展开是真实开销"，**不能**替代 `aiv_scalar_time` 来证明 82%（§4.3） |
| I2 | `ISA/语句 ≈ 1` | 任务书判据："82% 塌成 ~34%，必须重算" —— ⚠ **不采纳该推论**；改为：用 `PipeUtilization.csv` 的 `aiv_scalar_time/TaskDuration` 直接量 82% 这个数。**若实测标量占比落在 38–46%，则以实测为准**（与第三方一致），82% 需下调 |
| I3 | 分类表显示 `ISA/语句(标量) ≈ 1` 但标量 cycle 占比仍 > 30% | 结论：**标量单条就慢**（UB 往返延迟），优化方向是**减少标量语句的"条数"**（打包成向量），不是减少每条语句的展开 |
| I4 | 静态上界 `n_static_instr/830 < 1.5` | "1 语句 ≈ 1 ISA"才可能；否则全局上界不足以证伪 |
| I5 | `code_exe.csv` 的 top 热行里，前 10 行的 cycle 合计 > 60% | 优化只需盯这 10 行；§4.4 脚本可直接输出 |

### 5.5 有效 `p`（两级结构）

| # | 条件 | 动作 |
|---|---|---|
| P1 | `GetBlockNum()` 去重得 **20**，`sub_block_id` 去重得 **2** | 确认 20 AIC × 2 AIV，**总参与者 40**；`linalg_eigh.cpp` 的 `GetCoreNumAiv() = 40` 与之相符 |
| P2 | 去重得 **19** AIC | 任务书里"19 AIC × 2 AIV"与"20 AIC × 2 AIV"两处矛盾（§8-U2）由实测裁决：**按实测写**，并把"有效 p = 19×2 = 38 或 20×2 = 40"写进 §8 |
| P3 | `τ_M - τ_A ≈ 0` | 两级耦合松 ⇒ **有效 p = 40**，可直接按 40 核算 `W/p` |
| P4 | `τ_M - τ_A` 与 `τ_A(40)` 同量级 | **有效 p ≈ 20**；`T = W/p` 里的 `p` 只能取 20，40 核只带来 `floor` 增加 |
| P5 | `τ_hw_aiv(40)` 显著大于 `2×τ_hw_aiv(20)`（超线性） | 说明硬件屏障是**桶形/中央式**而非 tournament ⇒ p=40 的代价被低估，重算所有 `p=40` 的场景 |

---

## §6 检索结果：有没有人公开测过昇腾跨核同步的单次代价？

### 6.1 结论（先给答案）

**没有。** 本轮覆盖 exa / tavily / bing / keenable / 百度系 / `gh` code+issues / 知乎站内，**没有找到任何一条**给出 `SyncAll` / `CrossCoreSetFlag` / `IBSet` 单次代价（µs 或 cycle）的公开数字。

| 找过什么 | 结果 |
|---|---|
| `asc.gitcode.com`（hiascend 官方镜像）同步类 API 页（`SyncAll` / `IBSet` / `IBWait` / `CrossCoreSetFlag` / 关键特性 / 系统同步能力概述） | **只有语义、flagId 占用、约束、挂死条件**，**零性能数字** |
| `asc.gitcode.com` 性能优化章（头尾开销 / 分析性能数据 / 获取性能数据 / 性能调优） | 有**空 kernel 地板曲线**与"满核头开销 20~21 µs"，**没有屏障单价** |
| `msopprof` / `msopprof simulator` 用户指南与性能数据字段表 | 有 `TaskDuration`、`aiv_total_cycles`、`aiv_*_time`、`*_wait_id*` 等**手段**，**没有基准值** |
| `pto-isa.gitcode.com` 的 `SYNCALL` 页 | 有 Hard/Soft × AIVOnly/AICOnly/Mix 的**语义与坑**，**零性能数字** |
| GitHub code search（`SyncAll<true>`、`GetSystemCycle`） | 找到大量**使用者**（`deepseek-ai/DeepEP-Ascend`、`sgl-project/sgl-kernel-npu` 等），**没有一个贴出代价** |
| GitHub issues/PR 搜 `SyncAll 耗时 / barrier` | **0 命中** |
| 昇腾论坛/CSDN/知乎系 | 只有"硬同步/软同步"的**定义复述**，无实测 |

### 6.2 但捞到了 5 条可以直接用的"周边数字"

| 量 | 值 | 来源 | 可信度 |
|---|---|---|---|
| **核内** `SetFlag/WaitFlag` 6 对 | **≈ 0 µs**（探针差分 3.90→4.00，反而 +0.1） | 本仓 `W571y_HW_BASELINE_MINED.md:185`（一手，910B4） | 🟡 一手实测 |
| Atlas A2 **满核头开销** | **20~21 µs** | [官方《分析性能数据》](https://asc.gitcode.com/guide/operator_practice/performance_analysis/analyze_performance_data.html)（2026） | 🟢 官方原文 |
| A2 空 kernel（Mix 口径，p=1→24） | **2.72 → 12.66 µs** | [官方《设置合适的核数和核函数类型》](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html)（2026） | 🟢 官方曲线 |
| **算子启动开销**（上一代 → 950） | **3 µs → ~150 ns**（"优化核间同步，将算子启动开销从上一代的 3 µs 降至约 150 ns"） | [CANN 直播稿](https://hwcomputing.csdn.net/69b806340a2f6a37c597e808.html)（2026） | 🟠 二手转述；**注意它与"满核头开销 20~21 µs"不是同一口径** |
| **SMIT/SIMT 时钟** | `kNumSimtCyclesPerSecond = 1650000000`，注释 `TODO: no hardcode, obtain by runtime` | [DeepEP-Ascend `barrier.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend)（2026） | 🟡 生产代码 |

> **`hiascend.com` 取正文的坑（已复现，写进方法论）**：`web_fetch` 对 `https://www.hiascend.com/document/detail/...` 返回 **HTTP 200 但正文为空**（全站 JS 渲染）。→ 一律改走同源镜像 **`asc.gitcode.com`**（该站是 `gitcode.com/cann/asc-devkit` 的自动编译产物，页面底部有 commit 号可溯源），或直接取 `raw.gitcode.com/Ascend/msopprof/raw/master/...` 的 markdown 原文。本轮所有官方结论都走的是镜像 + 原文，**没有一条依赖 hiascend 的可见正文**。

---

## §7 判定树总表

```text
■ 第 0 步（先做，1 小时）：主频 + 核数 + 地板
  ├─ GetBlockNum/GetBlockIdx/GetSubBlockIdx 去重
  │    ├─ 20 AIC × 2 AIV  → 参与者 40，记 P1
  │    └─ 19 AIC × 2 AIV  → 参与者 38，记 P2（任务书两处矛盾，以实测为准）
  ├─ f_core = aiv_total_cycles/(1000·aiv_time_us)
  │    ├─ ∈[1.60,1.70] GHz → 全仓换算改 1.65（F1）
  │    ├─ ≈1.80 GHz       → 本机是别的 SKU，按本机值（F2 + §8）
  │    └─ 逐核极差>3%     → 禁止用 cycles 做工时归属，退回 GetSystemCycle（F5）
  └─ 空 kernel floor(p)，p=1,2,4,8,10,16,20,40
       ├─ floor(p≥8) > 5 µs        → ★ n≤16 的格子降到 p ≤ 8（L2，官方数据已预示会触发）
       ├─ floor(40)-floor(20) > 5  → ★ n=16 必须降 blockDim（L1）
       └─ floor/T_meas > 0.3       → 该 p 下地板主导，先降 p 再谈算法（L3）

■ 第 1 步：τ 六条腿（用 §1.3 一份二进制 + §1.8 矩阵）
  ├─ τ_hw_aiv(p)   ← 硬同步，纯 Vector kernel，扫 launch 核数
  ├─ τ_hw_mix      ← SyncAll<false>，Mix 形态（§1.9）
  ├─ τ_M - τ_A     ├─ ≈0        → 有效 p = 40（P3）
  │                └─ 同量级    → 有效 p ≈ 20（P4）★ 所有 W/p 重算
  ├─ τ_soft(p)     ← usedCores 扫，与 τ_hw_aiv(p) 比形状
  │                ├─ τ_soft ∝ p, τ_hw ∝ ⌈log₂p⌉ → 文献模型成立，放心上 p=40（T9）
  │                └─ 两者同形状                 → 重算 p=40 收益（P5）
  ├─ τ_fence       ├─ > 2×τ_hw_aiv → 优先压 S（次数），不是压单次（T10）
  │                └─ ≈τ_hw_aiv    → 裸屏障口径可用
  └─ τ_ib / τ_cc   ← 只做量级对照；若 ≫τ_hw_aiv，永久排除软件同步路线（T8/T11）

■ 第 2 步：把 τ 代回 T = W_total/p + S·τ（W_total = 8890 µs，S = 254）
  ├─ τ ≤ 3.5 µs  → p* ≥ 10，每矩阵 10 核最优（T1）
  ├─ τ > 3.5 µs  → p* < 10，加核/降 batch 都亏，保持串行（T2）
  ├─ τ > 35 µs   → 任何核数都亏，三对角化彻底串行（T3）
  ├─ 要求屏障<10% 且 p=10 → 需 τ ≤ 0.39 µs（T6）
  └─ 要求屏障<10% 且 p=40 → 需 τ ≤ 0.097 µs（T7）
     ⚠ τ<0.14 µs ⇒ 用满 40 核 这条（T4）来自量纲错位，见 §0-②，不建议再用

■ 第 3 步：标量占比（决定 §7.31 的 82% 模型要不要重算）
  ├─ aiv_scalar_time/TaskDuration ≥ 70% → 82% 成立，标量优化优先（I1）
  ├─ 落在 38–46%（第三方三次一致）     → ★ 82% 高估 2 倍，必须重算（I2）
  └─ ISA/语句 分类表
       ├─ 标量 ≈1 但标量 cycle>30% → 优化"减少标量语句条数"（I3）
       └─ 向量 >3                   → 语句→指令展开真实，但不能替代标量占比（I1 限定）
```

**一页速查（阈值 → 结论）**

| 观测量 | 阈值 | 则 |
|---|---|---|
| `τ` | ≤ 3.5 µs | 每矩阵 10 核最优，放心并行 |
| `τ` | > 3.5 µs | `p* = 35/τ < 10`，降 batch 反亏 |
| `τ` | > 35 µs | 三对角化保持串行 |
| `τ` | ≤ 0.39 µs（p=10）/ ≤ 0.097 µs（p=40） | 屏障开销 ≤ 10% |
| `floor(p)` | > 5 µs @ p≥8 | n≤16 降到 p≤8 |
| `floor(40)-floor(20)` | > 5 µs | n=16 必须降 blockDim |
| `floor/T` | > 0.3 | 地板主导，先降 p |
| `aiv_scalar_time/TaskDuration` | ≥ 70% | 82% 模型成立 |
| 同上 | 38–46% | 82% 高估 2 倍，重算 |
| `ISA/语句`（向量） | > 3 | 展开真实（但不等于 82%） |
| `f_core` | 1.65 vs 1.8 GHz | 修正 9% |
| `Current/Rated Freq` | < 0.97 | 整条 rep 剔除 |

---

## §8 未证实清单（⚫ = 本轮没测到 / 没核到）

| # | 项 | 状态 | 说明 / 下一步 |
|---|---|---|---|
| **U0** | **任何昇腾跨核同步的单次代价公开数字** | ⚫ **不存在** | 见 §6.1；这是本方案的立项理由 |
| **U1** | kernel 行数/字节数 | 🟡 已核 | 实测 **7147 行 / 367396 B**；任务书写的 **7655 行不一致**。字节数一致，行数差异需回填（可能是"逻辑行 vs 物理行"或把某份 vS 当成 vT）。行号类引用（如 `:3206`、`:7274`）按实测行号 |
| **U2** | **19 还是 20 个 AIC** | ⚫ 未裁决 | 任务书自身两处矛盾（背景"20 AIC × 2 AIV"，§1 要求"19 AIC × 2 AIV"）。第三方一手实测 `npu-smi` 口径 = **20**，且"20 不是硬上限，`block_dim=32` 有效"。**以 §5.5 P1/P2 的实测为准** |
| **U3** | A2 上 `PipeUtilization.csv` 的确切列名 | 🟡 部分核 | 已核实 `aiv_time(us)` / `aiv_total_cycles` / `aiv_vec_ratio` / `block_id` / `sub_block_id`（在 `ArithmeticUtilization.csv` 口径下核实）。**`aiv_scalar_time`、`aiv_scalar_wait_id0..15`、`icache_miss_rate` 的具体所属文件与拼写未逐字核到**；脚本已按"子串匹配"写，容错 |
| **U4** | Mix 任务形态的宏名 | ⚫ 未核实 | 本仓只用过 `KERNEL_TYPE_MIX_AIV_1_0`（AIV-only）。AIC+AIV 需要 1:1 或 1:2 的 MIX 类型，**宏名以 `cann` 头文件为准**；`§1.9` 代码块里标了 `待核实`。另：PTO 明确"AIC-only 硬同步在 A2 上不能用 `dav-c220-cube` 编，必须编成 MIX(`dav-c220`)，否则 hang" |
| **U5** | `npu-smi` 查主频的确切子命令 | ⚫ 未核实 | 需在机上试（`npu-smi info -h`）。仅作 §2.5 兜底 |
| **U6** | 软 `SyncAll` 能否**在一个 kernel 内连续调用 K 次** | ⚫ 未核实 | 官方只描述"写 1 → 轮询到全 1"。若它**不自复位**，K>1 会**立即恒真**（第一次之后全 1）⇒ 曲线变成平线。**判据：若 `τ_soft` 的 `R² < 0.5` 且斜率 ≈0，先怀疑这个**，改为每档单独 launch + host 侧清零。§1.7 已把"线性 R²"列为第一预测 |
| **U7** | 仿真器里 `SyncAll` 是否 no-op | 🟡 强证据 | PTO 明说 "In CPU_SIM, every `SYNCALL` overload is currently a compatibility **no-op**"。AscendC 的 `msopprof simulator` 是否同样 → **强烈疑似**。⇒ **τ 不可能在仿真里测**；且 **`instr_exe.csv` 里不会有屏障指令**，用仿真统计"同步相关指令数"会得到 0 |
| **U8** | `35 µs/步` 是实测还是模型 | ⚫ 需回填 | 本仓 `_prof.log` 明确是**静态成本模型**（`24.6 ns/op` 预测，"预测 19.4 us"），**未找到任何 msopprof 上板原始 CSV**。`35 µs/步` 若同源，则它本身也是"模型值"，`W_total = 8890 µs` 应与实测一起重标。**这是 §0-② 之外的第二处"数字来源"风险** |
| **U9** | LogP 拟合（标准误差 < 5%）的原文 | ⚫ 未核 | 方法学引用来自任务书/本仓转述，本轮**未核验原始论文**。方案里改为自洽的 OLS + bootstrap，不依赖该引用 |
| **U10** | "128→256 节点屏障只涨 3.8%" | ⚫ 未核 | 同上，作为类比可留，但**不作为阈值依据** |
| **U11** | 官方空 kernel 曲线的**器件口径** | ⚫ 未注明 | x 轴到 24 核，页面未说哪个 SKU。⇒ 只当形状先验（§3.1 已限制） |
| **U12** | `U2` 的 38–46% 标量占比来自**别人的 kernel** | 🟡 一手但非同题 | 910B4 / CANN 8.5.0 / 单核 host / `BlockDim=1 或 8`，**没有一条是 20/40 核满载**。⇒ 只能用来说明"82% 需要重标"，**不能直接替换**本 kernel 的实测 |

---

## §9 来源表

| # | 来源 | 年 | 提供了什么 | 可信度 |
|---|---|---|---|---|
| 1 | [系统同步能力概述（asc.gitcode.com）](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/system_sync_overview.html) | 2026 | 3 类同步；5 组跨核原语及其**硬/软分类**表 | 🟢 官方 |
| 2 | [SyncAll 接口（asc.gitcode.com）](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html) | 2026 | 软/硬两套原型；`isAIVOnly`；`usedCores`；**A2 支持硬+软，不支持 config 原型**；"纯 Vector 推荐硬同步" | 🟢 官方 |
| 3 | [核间同步关键特性说明（asc.gitcode.com）](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/key_features.html) | 2026 | 模式 0/1/2/4；**flagId 占用**（`SyncAll` AIV=14；Mix=11,12,13）；架构版本 2201 | 🟢 官方 |
| 4 | [IBSet（asc.gitcode.com）](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/IBSet.html) | 2026 | 原型、workspace 尺寸公式、分离模式下仅 AIV 生效、清零要求 | 🟢 官方 |
| 5 | [GetSystemCycle(ISASI)（asc.gitcode.com）](https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetSystemCycle_ISASI.html) | 2026 | **A2 = 50 MHz（20 ns/tick）**；PIPE_S；需 `PipeBarrier`；调测用法 | 🟢 官方 |
| 6 | [SYNCALL（PTO Virtual ISA）](https://pto-isa.gitcode.com/docs/isa/SYNCALL/) | 2026 | `SyncCoreType{AIVOnly,AICOnly,Mix}×SyncAllMode{Hard,Soft}`；**不刷 cache / 不等同核内数据完成**；部分核参与规则；**CPU_SIM 为 no-op**；AIC-only 须编 MIX(`dav-c220`) | 🟢 官方 |
| 7 | [设置合适的核数和核函数类型（asc.gitcode.com）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html) | 2026 | **空 kernel 耗时 vs 核数曲线**（Mix 2.72→12.66；Cube 2.52→5.70）；头开销四源；Kernel 类型影响 | 🟢 官方 |
| 8 | [分析性能数据（asc.gitcode.com）](https://asc.gitcode.com/guide/operator_practice/performance_analysis/analyze_performance_data.html) | 2026 | **A2 满核头开销 20~21 µs**；"空 kernel 的 TaskDuration"就是头开销测法；理论峰值 11.06 TOPS fp32 | 🟢 官方 |
| 9 | [msOpProf 用户指南（gitcode Ascend/msopprof）](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md) | 2026 | `--warm-up`（默认 5，[0,500]）；`--core-id`；`--aic-metrics` 各选项的**产品支持矩阵**（`Source`/`KernelScale` A2 支持；`PcSampling`/`InstrTimeline`/`PipeTimeline` **仅 950**） | 🟢 官方 |
| 10 | [msopprof 性能数据字段（raw.gitcode.com 原文）](https://raw.gitcode.com/Ascend/msopprof/raw/master/docs/zh/user_guide/msopprof_performance_data.md) | 2026 | `aiv_time(us)`/`aiv_total_cycles`/`aiv_vec_ratio` 定义；`OpBasicInfo` 的 **`Current Freq`/`Rated Freq`**；`Task Duration` 含调度+执行+结束响应 | 🟢 官方 |
| 11 | [msopprof simulator 性能数据（raw.gitcode.com 原文）](https://raw.gitcode.com/Ascend/msopprof/raw/master/docs/zh/user_guide/msopprof_simulator_performance_data.md) | 2026 | **`core*_instr_exe.csv` 7 列**（instr/addr/pipe/call_count/cycles/running_time/detail）；`core*_code_exe.csv` 4 列（code/call_count/cycles/running_time） | 🟢 官方 |
| 12 | 本仓 `W571y_HW_BASELINE_MINED.md`（§1.7 表） | 2026 | 第三方 910B4 一手：**满载 1650 / 空闲 800 MHz**、scalar 38–46%、`TaskDuration` ±2 µs 双峰、**升频需 ~25 次 launch**、NOP 斜率 4.94 ns/iter≈8.2 cyc、streamed ±1.4%、**核内 flag 6 对 ≈0 µs**、`npu-smi` 核数 20 | 🟡 一手实测（非同题） |
| 13 | [deepseek-ai/DeepEP-Ascend `barrier.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend) | 2026 | `kNumSimtCyclesPerSecond=1.65e9` + `TODO: no hardcode, obtain by runtime`；轮询插 `nop<300 周期>`；"同地址请求过多会让 NPU break down"；`SyncAll<true>` 生产用法 | 🟡 生产代码 |
| 14 | [CANN 全链路算子开发直播稿（CSDN 转载）](https://hwcomputing.csdn.net/69b806340a2f6a37c597e808.html) | 2026 | "优化核间同步，**算子启动开销从上一代 3 µs 降至约 150 ns**" | 🟠 二手转述 |
| 15 | 本仓 `LIT_PAR_TRIDIAG.md` §7 | 2026 | **`W_total = 254 × 35 µs = 8890 µs`**（量纲错位的原始出处）；`T = W_total/p + S·τ` | 🟡 内部文档 |
| 16 | 本仓 `W571_N256_MASTER_SYNTHESIS.md` §7.30.5 / §7.41 | 2026 | `p* = W/τ`；临界 τ = 35 / 10.8 µs；**§7.41.1 的"7.3× 矛盾"（本文 §0-② 判定为量纲错位，建议撤销）** | 🟡 内部文档（含需撤销项） |
| 17 | 本仓 `linalg_eigh.cpp`（只读） | 2026 | sync 现状：全文 **5 处 `SyncAll`**、**1 对 `CrossCoreSetFlag/WaitFlag`**；`EighParSync()` 封装 + P1–P4 前置条件；"20 块 launch 的 `SyncAll()` 永久挂死" | 🟡 源码 |
| 18 | 本仓 `work/w607/_prof.log` | 2026 | 证明此前分段账是**静态成本模型**（`24.6 ns/op`，"预测 19.4 us"），**不是上板 profiling** | 🟡 源码/日志 |

---

### 附：本轮落地的两个附带产物

- `D:\cann2026\ref\research\_img\header_cost.png` — 官方"头开销随启动核数的变化"原图（§3.1 的表格即由该图读数）。
- 本文件 `D:\cann2026\ref\research\MEAS_TAU_PLAN.md`。
