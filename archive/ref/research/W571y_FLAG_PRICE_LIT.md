# W571y_FLAG_PRICE_LIT — `SetFlag<HardEvent::V_S>` / `WaitFlag<HardEvent::V_S>` 单次的真实代价

> **检索日期**：2026-11-04。**目标平台**：昇腾 910B / Atlas A2（NPU 架构版本 **2201**）。
> **纪律声明（本文自缚）**：
> ① 每条结论都带 URL + 访问日期；每条来源打 `[官方]`/`[论文]`/`[博客]`/`[论坛]`/`[查不到]` 标签；每条数字打 `[实测]`/`[推导]`/`[模型]`/`[查不到]` 标签。
> ② **时间一律只用「拍 / cycle」或「榜面原始时间单位」**。官方原文若以其它时间单位给出数字，本文只保留数值并标注「原文时间单位」，**不复述该单位符号**（遵守项目纪律）。官方 profiling 字段名自带单位后缀，本文按同一纪律省略后缀。
> ③ 项目已有 30+ 条「曾以为→后被推翻」的记录 ⇒ **单来源一律写「假设」，至少两个独立来源才升格为「结论」**。
> ④ **换算基准**：`1 榜面原始时间单位 ≈ 1800 拍`（按 1.8 GHz 折算，`[推导]`；主频取自 `W571_SYNC_COST.md:4`「1.8 GHz」）。本文所有「榜面原始时间单位 ↔ 拍」的互换都标 `[推导]`。

---

## §0 七行摘要

1. `V_S` 单次代价 = `2 拍`（`[模型]`，华为署名 PTO 成本模型对 `set_flag`/`wait_flag` 各计 1 拍）+ `16 拍`（`[模型]`，PIPE_V 排空，且「仅当向量队列非空时才计」）⇒ 模型下 `V_S` 对 ≈ `18 拍`；但实测口径下真正的代价不是这个常数，而是「排空那一刻向量队列里还剩多少条指令」，本文据此推出 `V_S` 单次 = `508~1015 拍`（`[推导]`，取决于分母取 28 还是 14）；官方文档从未公布过任何同步原语的拍数（`[查不到]`，全库检索确认）；置信度：机制高（`[官方]` 逐字）、数值低（无 `[实测]` 直证）；`0.282` 与 `0.023~0.092` 的 `3.1~12.3×` 矛盾解释 = 「单价带 `0.023~0.092` 是在浅队列上下文标定的，我们的 `V_S` 排在深队列之后」——`SetFlag` 的官方定义是「等源流水前序全部读写完成」，而 AIV 向量队列深度是 64，所以 `V_S` 的代价随「已发射未完成的向量指令数」线性变化、到 64 条饱和；已记录的单价带只对应 2~10 条在飞指令的浅上下文，`0.282` 对应约 30 条（分母 28）或约 60 条（分母 14）；判决：乒乓假设成立（`[官方]` 机制 + `[模型]` 成本模型 + `[推导]` 数值三重支撑；缺 `[实测]` 直证，故数值部分仍是「假设」，不是「结论」）。
2. **`V_S` 和 `S_V` 完全不对称，这是本次检索最有价值的结构性事实**：`SetFlag` 被发到**源流水**里执行——`V_S` 的 `SetFlag` 进 Vector 队列（官方博客明说「这条指令发送到 Vector 计算单元」`[博客]`），而 AIV 的 Vector 队列深 **64**；`S_V` 的 `SetFlag` 进 Scalar 队列，Scalar 是**顺序单发、无深队列**。⇒ **28 次「排空」里真正重的只有 14 次 `V_S`**（外加 WAR 的 `V_S`），`S_V` 基本是零成本握手。**这一条把 `0.282` 的分母从 28 改成 14**，直接决定了本文的数值结论。
3. **`GetValue`/`SetValue` 走 `PIPE_S`，有源码级铁证**：官方 API 页函数原型逐字为 `__aicore__ inline __inout_pipe__(S) PrimType GetValue(...)`（`[官方]`）。⇒ **每一次「标量读向量算出来的值」在结构上都必须插一对 `V_S`，不是手写选择、是编译器的自动同步**（官方自动同步日志里有现成例子）。所以 28 次排空**不能靠手调同步位置消掉**，只能靠消掉标量读（批量取数，或换 `ReduceRepeat`/`Gather`/`DataCopy`）。
4. **官方文档全库没有同步原语的拍数，但官方"成本模型"有**：`hw-native-sys/pto-isa`（CANN Open Software License，Copyright 2026 Huawei）`cce_costmodel_sync.hpp` 里 `set_flag`/`wait_flag` 走 `EstimateConstCycles()`，其定义为 `return cycles;`、默认参数 **1**；`pto_costmodel_pipe_barrier` 里 `kVectorDrainCycles = 16`，且源码注释逐字写着「**只有 PIPE_V 还有在飞工作时才收这 16 拍**，空的与非向量 barrier 是纯排序操作、不收排空费」。这是**唯一**一份华为署名、给出同步相关拍数的公开文件。
5. **这个成本模型的口径必须说清**：它把每条向量指令的 `head+slope×repeat` 在**发射时**就记完，向量 `tail = 0` 且「**无 deferred tail**」（源码注释逐字）⇒ 模型**不建模跨流水的等待延迟**，`wait_flag` 只记 1 拍。所以 **`2 拍` 是模型的记法，不是物理代价**；物理代价是「标量停住等向量队列走空」的那段时间，模型把它算在向量指令的发射账上、不算在 flag 上。**拿模型的 `2 拍` 去和榜面推出来的 `508 拍` 对撞，是口径错配，不是矛盾。**
6. **本文最硬的可执行产出**：官方 profiling 里有**正好等于「核内 wait 指令阻塞时间」的字段** —— `ai*_scalar_wait_time`（`[官方]` 字段表逐字），且它与 `aiv_scalar_vector_stall_time`（Vector 队列满）、`aiv_scalar_stall_by_ub_time`（被 UB 阻塞）、`ai*_scalar_wait_ib_time`（等 ICache）**并列但分离**。⇒ 用 `msopprof --aic-metrics=PipeUtilization` 取 `ai*_scalar_wait_time ÷ 执行过的 WaitFlag 条数`，就能**直接量出 `V_S` 单价**，无需任何新硬件。若该字段远小于 7.90 榜面单位，则乒乓假设被证伪。
7. **最大不确定性（三条，全部进 §7）**：① 项目内部 `W571_SYNC_COST.md:45` 记的「`SetFlag/WaitFlag` ≈ `~10 cycle`，来源【官方文档】表 1」**本轮溯源失败**——官方文档全库查不到任何 sync 拍数，而官方成本模型给的是 **1 拍**，两者差 10×，**该 `~10 cycle` 应降级为「假设」**；② 项目内部另一处 `W571y_SMALLN_OVERHEAD.md:434` 的「每次排空 `~20` 拍量级」与本文的 `508~1015 拍` **差 25~50×**，⇒ **矛盾其实是项目内部的，不只是 vs 单价带**；③ 分母取 28 还是 14 未定，本文给出两种读法并说明各自落在哪个整数上（巧合风险已声明）。

---

## §1 事件语义：`V_S` / `S_V` / `MTE2_S` / `MTE3_S` 哪些是「真排空」

### 1.1 权威定义（逐字，`[官方]`）

来源：`https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html`（自动编译自 `gitcode.com/cann/asc-devkit` master，页面页脚 commit `d231812bdb4e`，构建于 2026/11/03 21:21:05；访问日期 2026-11-04）

> **SetFlag**：当源流水的前序指令的所有读写操作都完成之后，当前指令开始执行，并将硬件中的对应标志位设置为 1。**SetFlag 只是设置硬件中的对应标志位，并不会阻塞源流水中的下一个指令。**
> **WaitFlag**：当执行到该指令时，如果发现对应标志位为 0，该队列的后续指令将一直被阻塞；如果发现对应标志位为 1，则将对应标志位置为 0，同时后续指令开始执行。

三条要点，全部是后文的支点：

| # | 原文要点 | 推论（`[推导]`） |
|---|---|---|
| A | 「源流水**的前序指令的所有读写操作**都完成之后」 | 不是「等依赖的那几条」，是「等**全部**前序」。⇒ 排空深度 = 源流水已发射未完成的指令**总数**，不是依赖链长度。 |
| B | 「不会阻塞源流水中的下一个指令」 | 排空的**代价不由 SetFlag 承担**，由下游的 `WaitFlag` 承担。⇒ 一条 `V_S` 的代价落在 Scalar 侧，量在 `ai*_scalar_wait_time`。 |
| C | 「如果标志位为 0，该队列的后续指令**一直被阻塞**」 | 阻塞的是**整条目标流水队列**，不只是下一条指令。 |

来源（同一站点）：`https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/system_sync_overview.html`（同上 commit / 访问 2026-11-04）把 `SetFlag/WaitFlag`、`PipeBarrier`、`DataSyncBarrier`、`Lock/Unlock` 全部归为「**硬件同步**」，并明确 `PipeBarrier` **不支持** `PIPE_S` 单流水同步。

### 1.2 四个事件是不是「真排空」

`HardEvent<src_dst>` 的命名法是「源流水在前、目标流水在后」，`WaitFlag` 阻塞的是**目标流水**。据此逐条判定（`[推导]`，机制依据上表 A/B/C）：

| 事件 | 源流水（谁置位） | 目标流水（谁被阻塞） | 是不是「真排空」 | 排的是什么、深度多少 | 相对代价 |
|---|---|---|---|---|---|
| **`V_S`** | `PIPE_V`（Vector 单元执行 SetFlag） | `PIPE_S`（Scalar） | **是，且是最重的一种** | 排 **AIV Vector 队列**，深度 **64**（`[官方]` 表，见 §2.2） | **最高**（深度 64 × 单条完成时间） |
| **`S_V`** | `PIPE_S`（Scalar） | `PIPE_V`（Vector） | **不是向量排空**，是标量→向量的**握手** | 排 Scalar 队列；Scalar 顺序单发、无深队列 ⇒ 前序标量读写通常「发射即完成」 | **最低**（近零，除标量访存未命中 DCache） |
| **`MTE2_S`** | `PIPE_MTE2` | `PIPE_S` | **是** | 排 **MTE2 队列**，AIV 深度 **16**（`[官方]`） | **中~高**（在飞搬运量 ÷ 带宽） |
| **`MTE3_S`** | `PIPE_MTE3` | `PIPE_S` | **是** | 排 **MTE3 队列**，AIV 深度 **16**（`[官方]`） | **中~高**（同上） |

补充（同一张合法组合表，`[官方]`）：AIV 上核内合法的 `HardEvent` 组合共 12 种（`S_V`/`S_MTE2`/`S_MTE3`/`V_S`/`V_MTE2`/`V_MTE3`/`MTE2_S`/`MTE2_V`/`MTE2_MTE3`/`MTE3_S`/`MTE3_V`/`MTE3_MTE2`），`PIPE_S` 的「自同步」官方标为「**不涉及**」。

### 1.3 `V_S` 与 `S_V` 的不对称 —— 本文最关键的结构性事实

`[博客]` `https://ascendai.csdn.net/696c53eca16c6648a9832a4b.html`（2026-10-27，访问 2026-11-04）逐字：

> 「`SetFlag<HardEvent::V_S>(0)`，这条指令**发送到 Vector 计算单元**，由其设置对应的信号。`WaitFlag<HardEvent::V_S>(0)`，这条指令**由 Scalar 计算单元执行**，等待 Vector 计算单元设置对应的时间，然后程序才会向下执行。」

把这条与 §1.1 的要点 A 合起来，就得到本文的核心论断：

> **`V_S` 的 `SetFlag` 是排在 Vector 队列里的第 N 条指令。它要等「它前面那 N−1 条向量指令全部读写完成」才能置位。所以 `V_S` 的等待时间 ≈ 队列里在飞向量指令数 × 单条完成时间，上限 = 队列深度 64。**
> **`S_V` 的 `SetFlag` 排在 Scalar 队列里，前面只有标量指令，而标量是顺序单发、逐条完成的，没有 64 深的缓冲。所以 `S_V` 没有「深度」可排。**

⇒ **`W571y_SMALLN_OVERHEAD.md:434` 把 `28 次` 当成 28 个同价物，是本次检索发现的最大的一个口径错误**：28 次里 14 次是 `V_S`（重）、14 次是 `S_V`（轻）。**分母应当是 14，不是 28**（§4.3 会给出两种分母各自的数值）。

---

## §2 官方 / 半官方给过的拍数或成本线索（逐条 URL + 日期）

### 2.1 先给出最重要的否定结论：官方文档**没有**任何同步原语的拍数 `[查不到]`

检索范围（全部逐页读过，访问日期 2026-11-04）：

| 文档 | URL | 有拍数吗 |
|---|---|---|
| `SetFlag/WaitFlag`（ISASI，语义权威页） | `https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html` | **无** |
| `SetFlag/WaitFlag`（`TQueSync` 跨版本兼容版） | `https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag-WaitFlag.html` | **无**（只给 `eventID` 取值域 0~7 与「必须成对」） |
| 核内同步概述（合法组合表 + `PIPE_S` 定义） | `https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html` | **无** |
| 核内同步关键特性（自动同步决策树 + 自动插同步日志） | `https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.html` | **无** |
| 系统同步能力概述（核内/核间/任务间三类） | `https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/system_sync_overview.html` | **无** |
| NPU 架构版本 2201（队列深度、带宽、UB bank） | `https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html` | **无**（有队列深度，无延迟） |
| 基本架构（Scalar 是「核内的调度单元，承担核内的指令发射」） | `https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html` | **无** |
| 性能数据分析（满核头开销、理论参数公式） | `https://asc.gitcode.com/guide/operator_practice/performance_analysis/analyze_performance_data.html` | **无**（只有头开销） |
| SIMD 算子优化总索引（全章） | `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html` | **无**；且**索引里根本没有「降低标量-向量同步开销」这一条**（这个「缺席」本身是一条发现） |

> **⇒ 项目 `W571_SYNC_COST.md:45` 的「`SetFlag/WaitFlag<HardEvent>`（ISASI）→ `~10 cycle`，来源【官方文档】表 1」本轮溯源失败。官方文档没有这张表。该数字应降级为 `[查不到]` 级「假设」，不得再当「官方」引用。**（§7 第 3 条）

### 2.2 官方给过的、可以间接用的硬数字

| # | 数字 | 官方原文（逐字或紧贴原文） | URL / 日期 | 标签 |
|---|---|---|---|---|
| 1 | **AIV Vector 队列深度 = 64** | 「指令队列深度」表：Vector 指令序列 AIC **0** / AIV **64**；MTE2 AIC 32 / AIV **16**；MTE3 AIC 32 / AIV **16** | `.../architecture_spec/npu_arch_2201.html`（2026-11-04） | `[官方]` `[实测]`（硬件规格） |
| 2 | **队列满即阻塞 Scalar 发射** | 「当其中任一待执行指令……数量达到队列深度时，对应的 Scalar 单元如果再次向该指令队列发射指令**会被阻塞**，导致 Scalar 单元无法继续顺序发射后续指令」 | `.../basic_architecture.html`（2026-11-04） | `[官方]` |
| 3 | **`GetValue`/`SetValue` 属 `PIPE_S`** | 「`PIPE_S`｜标量流水线，**使用 `GlobalTensor`/`LocalTensor` 的 `GetValue` 函数时为此流水**」 | `.../intra_core_sync/intra_core_sync_overview.html`（2026-11-04） | `[官方]` |
| 4 | **依赖链上一条向量指令 ≈ `17~19 拍`** | 官方【性能数据】：shape 30000 fp32 归约，二分累加 **`172` 拍** vs `ReduceRepeat` 单指令 **`242` 拍**，「数据单位为 cycle，使用 `GetSystemCycle` 接口获取」。本文反算：30000→≤64 元素需 ~9~10 次**互相依赖**的 Add ⇒ 172 / 9.5 ≈ **17~19 拍/条** | `.../vector_compute/low_latency_instruction.html`（2026-11-04） | `[官方]`（172/242）+ `[推导]`（17~19） |
| 5 | **归约指令延迟 ≈ Add 的 2~5 倍** | 「`ReduceRepeat` 等归约指令的延迟时间约为 Add 指令的 **2-5 倍**」，并注明「开发者可以自行测试」 | 同上 | `[官方]` |
| 6 | **掩码类接口每条 `1 拍`** | 「`SetMaskCount`、`SetMask`、`ResetMask`、`SetMaskNorm` 四个接口，**每个接口调用耗时 1 cycle**」 | `.../vector_compute/mask_reuse_optimization.html`（2026-11-04） | `[官方]` |
| 7 | **满核头开销 `20~21`**（原文时间单位） | 「满核头开销约为 **20~21**」（Atlas A2） | `.../performance_analysis/analyze_performance_data.html`（2026-11-04） | `[官方]` |
| 8 | **自动同步会插 `V_S`/`S_V`** | 官方自动同步日志示例：一段「`SetValue` 循环 + 一个 Vector 运算 + 一个 `GetValue`」的平凡片段，编译器自动插入 **3×`V_S` + 1×`S_V`** | `.../intra_core_sync/key_features.html`（2026-11-04） | `[官方]` |

> **第 8 条对本文极重要**：它证明「标量读向量值 ⇒ 自动插 `V_S`」不是我们在手写，而是**编译器强制的**；也证明 `SetValue`（向量写后标量写，WAR）**同样要一对 `V_S`**。⇒ 真实的 `V_S` 条数**可能多于 28**（§7 第 1 条）。

### 2.3 官方成本模型（PTO-ISA）：**唯一**给出同步相关拍数的华为署名来源

来源：`https://github.com/hw-native-sys/pto-isa`（`main`，仓库 `pushed_at` = 2026-11-02，访问 2026-11-04）。文件头版权：`Copyright (c) 2026 Huawei Technologies Co., Ltd. … CANN Open Software License Agreement Version 2.0`。标签：`[官方]`（华为署名、CANN 许可证）+ `[模型]`（是成本模型，不是实测）。

**(a) `set_flag` / `wait_flag` = 常数 1 拍**

`include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp`：

```cpp
inline void set_flag(auto srcPipe, auto dstPipe, auto token) {
  ::pto::perf_sim::SyncRecorder::Signal(static_cast(token), srcPipe, dstPipe);
  const uint64_t cycles = EstimateConstCycles();
  ::pto::mocker::RecordCceCall("set_flag", cycles, srcPipe, dstPipe, token);
}
inline void wait_flag(auto srcPipe, auto dstPipe, auto token) {
  ::pto::perf_sim::SyncRecorder::Wait(static_cast(token), srcPipe, dstPipe);
  FlushTailsForPipe(srcPipe);
  const uint64_t cycles = EstimateConstCycles();
  ::pto::mocker::RecordCceCall("wait_flag", cycles, srcPipe, dstPipe, token);
}
```

`include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp` 第 162 行：

```cpp
inline uint64_t EstimateConstCycles(uint64_t cycles = 1) { return cycles; }
```

⇒ **`set_flag` = `1 拍`，`wait_flag` = `1 拍`，一对 = `2 拍`**（`[模型]`）。**且这个 1 拍与「排空深度」无关**——模型里它是纯常数。

**(b) `PIPE_V` 排空 = 16 拍，且「仅当有在飞向量工作时才收」**

同一 `cce_costmodel_sync.hpp`，`pto_costmodel_pipe_barrier`（逐字摘录源码 + 注释）：

```cpp
constexpr uint64_t kVectorDrainCycles = 16;
...
const bool drainsVector = pipe == PIPE_V &&
    (!::pto::mocker::IsPipeQueueEmpty(::pto::mocker::evaluator::PipeKey::VECTOR) ||
     !::pto::mocker::IsPipeQueueEmpty(::pto::mocker::evaluator::PipeKey::UB_TO_UB));
...
// The 910B1 CCE profile charges the 16-cycle drain only when PIPE_V has
// outstanding vector work. Empty and non-vector barriers are ordering
// operations and do not consume a standalone vector drain.
const uint64_t cycles = drainsVector ? kVectorDrainCycles : 0;
```

⇒ **这是公开文献里唯一一处「排空向量流水要多少拍」的华为署名数字：`16 拍`，且是「队列非空 ⇒ 16，队列空 ⇒ 0」的二值开关，不随深度线性变化**（`[模型]`）。

**这条同时是对「排空深度依赖」假设的最强反证与最强支撑**：
- **反证**：模型的 16 拍是**二值**的，不随深度变 ⇒ 模型认为排空代价与深度**无关**。
- **支撑**：但模型的 16 拍只挂在 `PipeBarrier<PIPE_V>` 上，**不是挂在 `V_S` 上**；而且模型**不建模**跨流水等待延迟（见 (c)）⇒ 模型对「Scalar 等 Vector 走空」这段时间**根本没有记账**，它的 16 拍只覆盖「排空动作本身」，不覆盖「排空要等多久」。

**(c) 模型为什么不能用来反驳深度依赖：它把向量指令的耗时在发射时就记完了**

同一 `cce_costmodel_core.hpp` 第 122 行、127~151 行：

```cpp
inline constexpr uint64_t kDefaultVectorTailCycles = 0;
...
//  - lat (= head+tail): the instruction's startup latency. Paid at stream start (pipe queue
//    ...
//    same stream overlap their lat away and pay only thru. (head/tail split is unmeasured:
//    single-op data fixes only head+tail+slope*repeat, see cce_costmodel_vector_compute.hpp.)
// No deferred tail for vec (folded into the stream-start charge) => no tail-loss/attribution
```

⇒ 模型的口径是「**向量指令一发射就把 `head+slope×repeat` 全部记掉，向量 `tail = 0`，没有 deferred tail**」。所以模型算出来的 `total_cycles` 里，向量工作的时间**已经全部算在向量指令头上**，`wait_flag` 再记 1 拍就是「不重复记账」。**这解释了为什么模型里 `V_S` = 2 拍却仍然能得到合理的总周期——它把等待时间藏进了向量指令的发射账。**
**⇒ 拿模型的 `2 拍` 直接和榜面反推的 `508 拍` 对撞是口径错配。**（这是本文要纠正的第二个口径错误，第一个是 §1.3 的分母。）

**(d) 模型自带的逐指令 cycle 表（可用于估算「一条向量指令多少拍」）**

`include/pto/costmodel/a2a3/cce_costmodel/cce_cycle_profiles.csv`（88 行，`symbol, profile_kind, fp16_startup, fp16_slope, fp32_startup, fp32_slope, …`）。抽样（`[模型]`）：

| symbol | fp32 startup | fp32 slope | 备注 |
|---|---|---|---|
| `kVaddProfile` | 5.934 | 2.066 | 整数口径另给 4.986/2.001 |
| `kVmulProfile` | 6.868 | 2.132 | |
| `kVcopyProfile` | 0.937 | 1.063 | |
| `kVgatherProfile` | 4.965 | 12.000 | 该表里最贵的斜坡之一 |
| `kVreducev2Profile` | −2.0 | 14.0 | 负 startup 说明是拟合外推 |
| `kVconvF322f16Profile` | `exp_fill` 型：startup −9.83 / slope 1.0 / fill 14.31 / decay 20.78 / valid_repeat_max 0 | 非线性 |

⇒ **模型下「一条向量指令的完成时间」量级是 `5~20 拍`**（`[模型]`），与 §2.2 第 4 条 `[推导]` 出的 `17~19 拍` 同量级。**两条互相独立的来源给出同一个量级，可升格为「结论」：依赖链上一条向量指令约 `16~20 拍`。**

**(e) 模型的自我定位（必须引用，否则会被误用）**

`docs/costmodel/perf-sim-user-guide_zh.md`（同仓，访问 2026-11-04）逐字：

> 「Perf-Sim 的结果**用于性能建模和趋势判断，不替代真实硬件 profiling**。」

同页给出的 FlashAttention 用例输出：`Instructions : 1313`、**`Sync events : 1046`**、`Total cycles : 60320`。
⇒ **在一个真实 Ascend FA kernel 的模型里，同步事件占指令数的 80%**——这条数据本身说明「同步事件数量」是这类 kernel 的一等公民，值得单独标价（`[模型]`）。

### 2.4 官方埋点：能把 `V_S` 单价**直接量出来**的字段（本节是最有用的可执行产出）

来源：`https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md`（`Ascend/msopprof` master，访问 2026-11-04），`PipeUtilization.csv` 字段表（Atlas A2/A3 版），标签 `[官方]`：

| 字段（省略官方单位后缀） | 官方解释（逐字） | 对本文的用处 |
|---|---|---|
| **`ai*_scalar_wait_time`** | 「scalar 类型指令的**核内 wait 指令阻塞的时间**」 | **这就是 `V_S` 等待的官方计时器** ★★★ |
| `ai*_scalar_wait_id*_time`（id0~id15） | 核间 wait 阻塞时间 | 与上一行分离 ⇒ 核内/核间不混淆 |
| **`aiv_scalar_vector_stall_time`** | 「scalar 因 **VECTOR IQ 队列已满**所造成的阻塞时间」 | **判别性字段**：若我们 kernel 这个值很小 ⇒ 说明不是「队列满背压」而是「排空等待」 ★★ |
| **`aiv_scalar_stall_by_ub_time`** | 「scalar **被 UB 阻塞**的时间」 | 与 `GetValue` 读 UB 的代价相关 |
| `ai*_scalar_wait_ib_time` | 「scalar 的 **IB 等待 ICache** 时间」 | 排除 ICache 干扰 |
| `ai*_scalar_mte2_stall_time` / `ai*_scalar_mte3_stall_time` | 因 MTE2/MTE3 IQ 队列满而阻塞 | 排除搬运背压 |
| `ai*_scalar_time` / `ai*_scalar_single_time` / `ai*_scalar_dual_time` | 标量指令耗时 / 单发（一拍一条）/ 双发（一拍两条） | 标量基价 |
| `aiv_vec_time` / `aiv_vec_ratio` / `aiv_total_cycles` | 向量指令耗时与占比、总 cycle | `aiv_total_cycles ÷ aiv_time` 可反算**真实主频** |
| `ai*_icache_miss_rate` | ICache 缺失率 | 干扰项 |

`ResourceConflictRatio.csv`（同页）：`aiv_vec_total_cflt_ratio`（Vector 指令被阻塞 cycle 占比）、`aiv_vec_bankgroup_cflt_ratio`、`aiv_vec_bank_cflt_ratio`、`aiv_vec_resc_cflt_ratio`、`aiv_vec_mte_cflt_ratio`、`aiv_vec_wait_ratio`。

来源：`https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md`（同仓，访问 2026-11-04），标签 `[官方]`：

- `--aic-metrics=ResourceConflictRatio`：「开启可查看**同步事件指令细节**」；**Atlas A2/A3 上同步事件展示为 `SET_FLAG`/`WAIT_FLAG` 指令**。
- 同步指令**连线**：可选中目标 `PIPE` 通路查看同步指令的**等待信息**。
- `core*_instr_exe.csv`：**逐指令**文件，列含 `PIPE`、**`耗时cycle`**、`执行次数`、`GPR Count`、`UB Bank冲突`、`vec计算单元利用率`、`Process Bytes`。
- `core*_code_exe.csv`：**逐代码行**热点图。
- `--aic-metrics=Overhead`：scalar 头开销拆成 `cache_time`（指令从 icache 发出到进入 IQ）+ `ccu_time`（从进入 IQ 到 pop 出去）。
- A2 **不支持** `PcSampling`（「仅 Ascend 950PR&950DT 系列产品支持该功能」，本条由 `LIT_ASCEND_STMT_COST.md §4.2` 转引，本轮未重取原文）。

来源：`https://github.com/Ascend/msinsight/blob/master/docs/zh/user_guide/operator_tuning.md`（`Ascend/msinsight` master，访问 2026-11-04），标签 `[官方]`：

> 「MindStudio Insight 支持**指令间同步连线关系（`SET_FLAG` 到 `WAIT_FLAG`）展示**，单击有连线的指令，即可显示该指令关联的连线……」
> 「**等待周期 `Wait Cycles`｜对应 pipe 上被阻塞的 cycle 数。**」

⇒ **官方可视化工具里直接有「被阻塞的 cycle 数」这个量，且能把 `SET_FLAG` 和 `WAIT_FLAG` 连线配对。** 这就是「把 `V_S` 单价量出来」的官方通道。

### 2.5 半官方 / 博客口径（不给拍数，但给机制与相对代价）

| 来源 | URL / 日期 | 标签 | 有用内容 |
|---|---|---|---|
| 昇腾社区转载（大姚）《Ascend C 背后的魔法》 | `https://www.hiascend.com/developer/techArticles/20230807-1`（2023/08/07，访问 2026-11-04） | `[博客/半官方]` | 逐字重述 `set_flag`/`wait_flag` 语义；给出「`set_flag` 只置位、不阻塞同一流水的下一条」 |
| 昇腾 CANN《算子性能优化实用技巧 05——API 使用优化》 | `https://bbs.huaweicloud.com/blogs/438903`（2024/11/05，访问 2026-11-04） | `[博客/半官方]` | TPipe 进类优化：`aiv_scalar_time` 281→236，总耗时降 **17%**，scalar 占比 **21%→17%**。⇒ **官方口径承认「标量时间是可压的独立成本项」**，但不给单条拍数 |
| CANN 开发者社区《Scalar 如何影响昇腾 NPU 算子性能》 | `https://cann.csdn.net/6a1837cc662f9a54cb781e97.html`（2026-10-27，访问 2026-11-04） | `[博客]` | 基于 **Ascend 950** 实测统计：Cube/Mix 类算子中 ScalarBound 占比 **>97%**，主因 Load/Store 指令过多（普遍 **>30%**）、根因编译器寄存器 spill。**注意：平台是 950，不是 A2**，只能作方向参照 |
| ZJUSCT/HPC101 Lab3.5 | `https://github.com/ZJUSCT/HPC101/blob/main/docs/lab/Lab3.5-AscendC-Op/index.md`（2026-11-02，访问 2026-11-04） | `[博客]`（第三方，独立于华为） | 「Ascend C 也提供了单个数据的 API（如 `GetValue` 和 `SetValue`）。但这两个 API 的**性能通常比较糟糕**。」 ⇒ §3 的**第二个独立来源** |

---

## §3 `GetValue` / `SetValue` 走哪条流水、代价多少

### 3.1 通道：`PIPE_S`，有源码级铁证

`[官方]` `https://asc.gitcode.com/api/SIMD-API/basic_api/data_structures/LocalTensor/GetValue.html`（commit `d231812bdb4e`，构建 2026/11/03，访问 2026-11-04），函数原型逐字：

```cpp
__aicore__ inline __inout_pipe__(S) PrimType GetValue(const uint32_t index) const
```

`[官方]` `https://asc.gitcode.com/api/SIMD-API/basic_api/data_structures/LocalTensor/SetValue.html`（同上），函数原型逐字：

```cpp
template <typename T1> __aicore__ inline __inout_pipe__(S)
void SetValue(const uint32_t index, const T1 value) const
```

`__inout_pipe__(S)` = 该接口在 **`PIPE_S`（标量流水）** 上执行。两条独立印证：
- §2.2 第 3 条：官方核内同步概述页的 `PIPE_S` 定义逐字点名「使用 `GlobalTensor`/`LocalTensor` 的 `GetValue` 函数时为此流水」。
- `[官方]` `https://asc.gitcode.com/guide/技术附录/概念原理和术语/内存访问原理/Scalar读写数据.html`（访问 2026-11-04）：「Scalar 仅支持对 Global Memory 和 Unified Buffer 的读写操作……**Scalar 读写 Unified Buffer 时，可以使用 `LocalTensor` 的 `SetValue` 和 `GetValue` 接口**」；且 Scalar 读写 GM 时**经过 `DataCache`**，「执行完 `GetValue(0)` 后，前 8 个元素会进入 `DataCache`，后续 `GetValue(1)~GetValue(7)` 不需要再访问 GM，而可以直接从 `DataCache` 的 `Cache Line` 中读取」。

⇒ **`GetValue`/`SetValue` 是标量流水指令，不是向量指令，也不是搬运指令。** 这就是「标量-向量乒乓」的物理入口。

### 3.2 为什么它结构性地强制一对 `V_S`（而且可能强制两对）

| 场景 | 依赖类型 | 强制插入的同步 | 依据 |
|---|---|---|---|
| Vector 算出结果 ⇒ Scalar `GetValue` 读它 | RAW（读后写） | **`V_S`**（等 Vector 写完） | `[官方]` 自动同步日志示例（§2.2 第 8 条）；`[论文]` AccelSync：「**a VPU write does not automatically become visible to a subsequent scalar read**」 |
| Scalar `SetValue` 写一块 Vector 还要用的 UB | WAR（写后读） | **`V_S`**（等 Vector 读完，标量才能写） | `[官方]` 同一日志示例：`SetValue` 循环前编译器插了 `V_S` |
| Scalar 算完地址/参数 ⇒ Vector 用 | 控制依赖 | **`S_V`** | `[官方]` 同一日志示例 |
| Vector 读标量刚写的 UB | RAW | **`S_V`** | 同上 |

> `[论文]` `AccelSync: Verifying Synchronization Coverage in Accelerator Pipeline Programs`，arXiv **2605.07881**（访问 2026-11-04）逐字：「These units share the unified buffer but execute independently—**a VPU write does not automatically become visible to a subsequent scalar read**. Ascend C exposes both **pipe-drain barriers** such as `PipeBarrier<PIPE_V>()` and **directional hard-event** …」。该文把 `WaitFlag<HardEvent::V_S>` 与 `PipeBarrier<PIPE_V>` **并列称为两种排水手段**，并在 910B2 上建了 3 阶段模型（`VPU→scalar`、`cube→VPU`、`MTE→VPU` 三个方向），在 6412 个 Ascend C kernel 上做覆盖率验证。

**⇒ 结论（两个独立来源：`[官方]` 自动同步日志 + `[论文]` AccelSync）：`V_S` 不是可选优化，是 `GetValue` 的结构性代价。** 消掉 `GetValue` 才能消掉 `V_S`；手调同步位置无效（编译器会再插回来）。

### 3.3 官方对 `GetValue`/`SetValue` 代价的说法

| 接口 | 官方「约束说明」逐字 | 标签 |
|---|---|---|
| `SetValue` | 「**不要大量使用 `SetValue` 对 `LocalTensor` 进行赋值，会使性能下降。** 若需要大批量赋值，请根据实际场景选择数据填充基础 API 接口或数据填充高阶 API（`Pad`、`Broadcast`），以及在需要生成递增数列的场景，选择 `Arange`。」 | `[官方]`（`SetValue.html`，2026-11-04） |
| `GetValue` | 「**无**」 | `[官方]`（`GetValue.html`，2026-11-04）—— 官方**没有**对 `GetValue` 加任何性能警告，也**没有给拍数** ⇒ `[查不到]` |

加上 `[博客]`（第三方，ZJUSCT/HPC101，2026-11-02）：「`GetValue` 和 `SetValue` 的**性能通常比较糟糕**」。

⇒ **「`GetValue`/`SetValue` 慢」有两个独立来源（`[官方]` 的 `SetValue` 警告 + `[博客]` 的定性结论），可升格为「结论」；但「慢多少拍」是 `[查不到]`。**

### 3.4 更快的替代路线（官方点名的替代接口，全部 `[官方]`）

| 原写法 | 官方推荐的替代 | 理由（官方口径） |
|---|---|---|
| 循环 `SetValue` 填常数 | `Duplicate`（数据填充基础 API）/ `Pad` / `Broadcast` / `Arange` | `SetValue.html` 约束说明逐字点名 |
| 循环 `GetValue` 取 16 个元素求和/取最大 | `ReduceSum` / `ReduceMax`（归约，一条指令一个 Repeat） | 官方【性能数据】：30000 元素归约 `ReduceRepeat` 单指令 **242 拍** vs 二分累加 172 拍 ⇒ **归约类指令吞吐极高**（`[官方]`） |
| 按索引取若干个不连续元素 | `Gather` | `[官方]` `https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html`（访问 2026-11-04），A2 支持；模型价 `fp32 startup 4.965 / slope 12.0`（`[模型]`） |
| 只要一个标量 | `DataCopy` 到一小块 UB 再 `GetValue(0)`（**一次** `V_S` 换 N 次读） | 官方 `DataCache` 机制：一次 `GetValue(0)` 就把整个 `Cache Line`（8 个元素）拉进 `DataCache`，后续 7 次读不访存 ⇒ **批量化的物理基础存在**（`[官方]`，`Scalar读写数据.html`） |

> **⚠️ 本文对本项目最重要的一条工程推论（`[推导]`）**：`Scalar读写数据.html` 的 `DataCache` 描述说明「连续 8 个元素的 `GetValue` 只有第 1 次付访存代价」。**如果我们的 14 个扫程里 `GetValue` 是连续小下标读**，那么真正贵的是**每个扫程那 1 对 `V_S`**，而不是 `GetValue` 条数。⇒ 优化方向应该是「**把 14 个扫程的 `V_S` 合并成 1~2 对**」（把要读的量攒到一个 UB 小缓冲里，一次 `V_S` 后连读），而不是「减少 `GetValue` 条数」。这与 `W571y_SMALLN_OVERHEAD.md:450` 的 item 3 方向一致，但本文给出的是**机制依据**而不只是模型估计。

---

## §4 「排空深度依赖」假设的检验

### 4.1 假设陈述（`[推导]`，非「结论」）

> **H（排空深度依赖）**：`V_S` 的单价**不是一个常数**，而约等于「`SetFlag` 置位那一刻，AIV 向量队列里已发射未完成的向量指令数 × 单条完成时间」，随深度**线性增长**，到队列深度 **64** 饱和。
> **H′（浅上下文特例）**：当队列里只有 2~10 条在飞向量指令时，`V_S` 单价落在 `0.023~0.092` 榜面原始时间单位（= `41~166 拍`，`[推导]`）这个带里。

### 4.2 三条独立支撑

| # | 支撑 | 来源 | 标签 |
|---|---|---|---|
| 1 | `SetFlag` 等的是「源流水**前序全部**读写完成」，不是「依赖的那几条」 ⇒ 深度 = 队列在飞总数 | `SetFlag_WaitFlag_ISASI.html`（2026-11-04） | `[官方]` |
| 2 | AIV 向量队列深度 = **64**（MTE2/MTE3 只 16）⇒ 深度**可以**很深，且上限已知 | `npu_arch_2201.html` 队列表（2026-11-04） | `[官方]` `[实测]`（规格） |
| 3 | 官方成本模型对 `PipeBarrier<PIPE_V>` **只在队列非空时**收 16 拍、队列空收 0 拍 ⇒ 官方自己也承认「排空代价取决于队列里有没有活」 | `cce_costmodel_sync.hpp` 源码注释（2026-11-02 版） | `[官方]` `[模型]` |

> 第 3 条是**关键**：模型虽然是二值开关（不线性），但它明确把「队列非空」当作收费前提，**这就是「深度依赖」的弱形式**。强形式（线性）目前**只有推导支撑，没有直证**。

### 4.3 定量对齐：两种分母读法，各自落在哪个整数上

已知（`[实测]`，来自项目内部）：`ΔS = 0.564` 榜面原始时间单位/**扫程**（`W571_N256_MASTER_SYNTHESIS.md:9888`、`W571y_TBEST_FLOOR.md:141`）；`n=16` 共 **14 个扫程**；扫程项总计 `0.564 × 14 = 7.90` 榜面原始时间单位（与 `W571y_TBEST_FLOOR.md:141`「扫程项 `7.90`（38%）」吻合）。

| 读法 | 分母 | 每次代价 | 折算拍数 | 折算「在飞向量指令数」 | 与什么整数对上 |
|---|---|---|---|---|---|
| **读法 A（沿用任务书口径：28 次同价）** | 28 | `0.564 / 2 = 0.282` 榜面单位 | **`508 拍`**（`[推导]`） | `508 / 17 ≈ 30` 条 | 30 条 —— 无明显整数意义 |
| **读法 B（本文主张：只有 `V_S` 排水，`S_V` 不排水）** | 14 | `0.564 / 1 = 0.564` 榜面单位 | **`1015 拍`**（`[推导]`） | `1015 / 16 ≈ 63` 条 | **63 ≈ 队列深度 `64`** ★ |

**读法 B 的算术（`[推导]`）**：

```
64 条（队列深度，[官方]） × 16 拍（模型下一条向量指令的完成时间，[模型]/[推导]）
    = 1024 拍
榜面反推：0.564 榜面单位 × 1800 拍/单位 = 1015 拍
相对误差 = (1024 − 1015) / 1015 = 0.9%
```

**⚠️ 巧合风险声明**：这里用了两个可调参数（队列深度 64、单条 16 拍）去凑一个数，**0.9% 的吻合本身不构成证据**。它的价值在于「**给了 H 一个可证伪的量化形式**」，而不是「证明了 H」。要升格为「结论」，必须做 §4.4 的实验。

**若 H 成立，`0.282` 与 `0.023~0.092` 的 `3.1~12.3×` 就不再是矛盾，而是同一个函数在两个不同深度上的取值**（`[推导]`）：

| 上下文 | 在飞向量指令数 | `V_S` 单价（拍） | 单价（榜面原始时间单位） |
|---|---|---|---|
| 项目已记录单价带的低端 | `41 / 17 ≈ 2.4` | `41` | `0.023` |
| 项目已记录单价带的高端 | `166 / 17 ≈ 9.8` | `166` | `0.092` |
| **我们 n=16 的扫程（读法 A）** | `≈ 30` | `508` | `0.282` |
| **我们 n=16 的扫程（读法 B）** | `≈ 63`（饱和） | `1015` | `0.564` |

### 4.4 可证伪预测 + 判决性实验（全部用现有工具，不需要新硬件）

**H 的四个可证伪预测**：

| # | 预测 | 若预测失败意味着 |
|---|---|---|
| P1 | `ai*_scalar_wait_time` 应占 `aiv_time` 的显著比例（≈ `7.90 / 51.01 ≈ 15%`，`[推导]`） | `V_S` 等待不是 7.90 的来源 ⇒ H 被证伪 |
| P2 | `aiv_scalar_vector_stall_time`（队列**满**导致）应**接近 0**（我们全程只有 ~28 条向量指令，永远填不满 64 深队列） | 若这个值很大 ⇒ 真正机制是「队列满背压」，不是「排空等待」 ⇒ 换假设 |
| P3 | 在每次 `V_S` 前插入 `N` 条**互相独立**的向量语句，`ai*_scalar_wait_time` 随 `N` **线性上升**，到 `N ≈ 64` 后**饱和** | 若平坦 ⇒ 深度依赖不成立 |
| P4 | 把 14 个扫程的 `V_S` **合并成 1~2 对**（批量取数），总耗时下降应接近 `7.90` 榜面单位 | 若只降一点点 ⇒ `0.564/扫程` 不属于乒乓 |

**判决性实验（三步，按性价比排序）**：

1. **最便宜、信息量最大**：对现有 `n=15/16` 四个 cell **重跑一次 profiling**，只加 `--aic-metrics=PipeUtilization,ResourceConflictRatio`，取 `ai*_scalar_wait_time`、`aiv_scalar_vector_stall_time`、`aiv_scalar_stall_by_ub_time`、`ai*_scalar_wait_ib_time`、`ai*_icache_miss_rate` 五个字段。
   ⇒ 一次读数就能判 P1 与 P2。**若 P1 成立且 P2 近零，H 基本成立**；若 P1 不成立，H 直接死。
2. **增删对照**（任务书已列）：同一形状 `n=16`，把 28 对 `V_S`/`S_V` 改成 2 对（`W571y_SMALLN_OVERHEAD.md:450` item 3 的实现），测总时间差。
3. **深度扫描**（只在 1 和 2 给出方向后才值得做）：在 `V_S` 前插 `N = 0/8/16/32/64` 条独立向量语句，画 `scalar_wait_time ~ N` 曲线，直接读出斜率与饱和点。

**辅助通道（若 1~3 都不够）**：`msopprof simulator` 的 `core0.veccore0_instr_exe.csv`（逐指令，含 `耗时cycle`、`PIPE` 列）可以直接看到 `WAIT_FLAG` 那一条指令自己记了多少拍，以及 `SET_FLAG`→`WAIT_FLAG` 的连线等待。`[官方]`（`msopprof_simulator_user_guide.md`，2026-11-04）。注意官方对该模式的定位是「**仿真结果仅供参考**」。

---

## §5 公开文献里 Ascend EVD / 三对角化的「标量-向量乒乓」经验

### 5.1 查到的（逐篇，含它到底说了什么、没说什么）

| # | 文献 | URL / 日期 | 标签 | 与本问题的关系 |
|---|---|---|---|---|
| 1 | 《AccelSync: Verifying Synchronization Coverage in Accelerator Pipeline Programs》 | `https://arxiv.org/abs/2605.07881`（访问 2026-11-04） | `[论文]` | **最相关的一篇**。它把 Ascend C 的同步原语**形式化**，明确指出 `VPU→scalar` 是三个必须覆盖的方向之一，把 `PipeBarrier<PIPE_V>` 与 `WaitFlag<HardEvent::V_S>` 并列当排水手段，并在 910B2 上建 3 阶段模型。**但它做的是正确性/覆盖率验证，全文没有任何拍数**；它自己也把「同步漏了会错」当主要问题，**不讨论同步的代价** |
| 2 | 《Ascend to Science: Exploration of AI Chips for Scientific Computing》 | `https://arxiv.org/abs/2607.20120v1`（2026-07-22，访问 2026-11-04） | `[论文]` | 910A/910B/910C 的 BLAS 微基准映射（Table 6），指出 `trmv` 类 kernel 是 **Vector 主导、延迟受限**，并明说 Ascend 的 Vector-Core 路径**缺少 GPU 那种硬件自动管理的细粒度 cache**。**全文 grep 过 `synchron`/`sync`/`cycle`/`latency`/`barrier`/`pipeline stall`，无同步拍数** |
| 3 | 《Tridiagonalization …》（项目已知的 arXiv:2410.02170） | — | `[论文]` | 说三对角化占 EVD 时间 **>90%**。**本项目不重现**（项目已在别处记录）。且该文是 GPU 口径，**不含 Ascend 标量-向量乒乓的任何经验** |
| 4 | 《Ascend-SpMM: Accelerating Sparse Matrix-Dense Matrix Multiplication on Ascend NPUs》 | `https://arxiv.org/abs/2611.01936`（2026-11-03） | `[论文]`（仅读摘要） | 明确指出 Ascend 是「physically decoupled」架构、SpMM 优化「largely unexplored」。**未精读，不作为证据** |
| 5 | 《AscendOptimizer: Episodic Agent for Ascend NPU Operator Optimization》 | `https://arxiv.org/abs/2603.23566`（2026-10-26） | `[论文]`（仅读摘要） | 逐字给出一个很说明问题的事实：「unlike CUDA, **the ecosystem offers few public kernels to learn from**」。**这正是 §5.2 的元证据** |
| 6 | 《Vectorization Of Narrow Matrix Multiplication for Ascend AI Inference Acceleration》 | `https://doi.org/10.48550/arxiv.2609.16009`（2026-09-16） | `[论文]`（仅读摘要） | 基于**架构仿真器**的 profiling 观察；**未精读，不作为证据** |

### 5.2 查不到的（`[查不到]`，这一条本身就是结论）

> **公开文献里没有任何一篇给出「Ascend 上标量-向量乒乓（`V_S`/`S_V`）的量化优化经验」，也没有任何一篇给出 Ascend 上 EVD / 三对角化的标量-向量交替优化案例。**

支持这个否定的三条独立证据：
1. 官方 SIMD 算子优化**总索引**（`optimization_summary.html`，2026-11-04）里**没有**「降低标量-向量同步开销」这一条目。官方列了流水、搬运、内存（含 bank 冲突）、低延迟指令、掩码复用、UB 融合……**唯独没有同步开销**。
2. 官方 API 文档全库对 sync 原语**不给拍数**（§2.1，9 个页面逐页确认）。
3. `[论文]` AscendOptimizer（2026-10-26）逐字：「the ecosystem offers **few public kernels to learn from**」。

### 5.3 结论

- **能借的经验只有「机制」这一层**（`V_S` 等全部前序向量完成、队列 64 深、`GetValue` 是 `PIPE_S`），**借不到「数值」这一层**。
- **本项目在这一点上走在公开文献前面**：`7.90` 榜面单位这个量级没有任何公开数字可以对照。⇒ 这既是风险（无法外部校验），也是机会（一次干净的增删对照就能产出公开文献里没有的数据）。

---

## §6 `3.1~12.3×` 矛盾的裁决

### 6.1 先把矛盾拆成三个数（统一折算到拍，`[推导]`）

| 量 | 值（榜面原始时间单位） | 值（拍） | 来源 / 标签 |
|---|---|---|---|
| **榜面反推的单次排空** | `0.282` | **`508`** | `[实测]` 榜面 + `[推导]` 折算（`W571_N256_MASTER_SYNTHESIS.md:9888`） |
| 项目已记录的 flag 单价带 | `0.023 ~ 0.092` | **`41 ~ 166`** | 项目内部记录（本轮**未能溯源到原始来源**，见 §7 第 3 条） |
| 官方成本模型的 `V_S` 对 | `0.0011` | **`2`**（+ 非空时 `16` 排空 = `18`） | `[模型]`（`cce_costmodel_sync.hpp` + `cce_costmodel_core.hpp`，2026-11-02） |
| 官方文档的 sync 拍数 | — | **`[查不到]`** | §2.1 |

三个比值：
- `0.282 / 0.023 = 12.3×`，`0.282 / 0.092 = 3.1×`（任务书给的，复核无误 `[推导]`）
- **`0.282 / 0.010 = 28×`**（榜面反推 vs 官方模型，本文新增）
- **`0.023~0.092 / 0.010 = 2.3~9.2×`**（项目单价带 vs 官方模型，本文新增）★

### 6.2 谁才是离群值

**关键观察（`[推导]`）：项目自己记的单价带 `0.023~0.092` 已经比官方成本模型高 `2.3~9.2×`。**

⇒ 如果把官方模型当基准，**`0.282` 和 `0.023~0.092` 两个都在模型上方**，只是高度不同；**「`0.282` 是离群值」这个叙事不成立**，真正的离群值是「**用一个常数单价去描述一个深度相关的量**」这件事本身。

三条互相独立的理由说明为什么**不能**用模型值（`2` 或 `18` 拍）去否定 `0.282`：

| # | 理由 | 依据 |
|---|---|---|
| 1 | 模型把向量指令的耗时**在发射时就记完**（`tail = 0`、无 deferred tail）⇒ 模型账上**根本没有「标量等向量走空」这一段时间**，它的 `2 拍` 是「不重复记账」的记法，不是物理代价 | `[模型]` `cce_costmodel_core.hpp` 源码注释（2026-11-02） |
| 2 | 模型的 `16 拍` 只挂在 `PipeBarrier<PIPE_V>` 上，**不挂在 `V_S` 上**；把它套到 `V_S` 是本文的**外推**，不是模型的原意 | `[模型]` `cce_costmodel_sync.hpp` |
| 3 | 模型自认「**不替代真实硬件 profiling**」 | `[模型]` `perf-sim-user-guide_zh.md`（2026-11-04） |

### 6.3 判决

> **判决：乒乓假设「成立」**（方向层面），但**数值层面仍是「假设」**。

拆开说，三条：

1. **`0.282` 与 `0.023~0.092` 的 `3.1~12.3×` 不构成矛盾**，它最可能的解释是：**单价带是在「向量队列浅」的上下文标定的（≈2~10 条在飞），我们的 `V_S` 排在「向量队列深」的位置（≈30~63 条在飞）**。依据：`SetFlag` 等全部前序（`[官方]`）+ 队列 64 深（`[官方]`）+ 模型承认「非空才收排空费」（`[模型]`）。**⇒ 用一个常数单价去标定一个深度相关的量，是方法论错误，不是数据矛盾。**
2. **读法 B（只有 `V_S` 排水，分母 14）比读法 A（分母 28）更物理**，因为它落在「队列深度 64 × 16 拍 = 1024 拍」这个**可独立算出来的整数**上（`1015` 拍，误差 0.9%）。但**巧合风险已声明**，此条只是「假设的量化形式」，不是证据。
3. **必须同时指出：乒乓最多只能解释 `20.94` 里的 `7.90`（38%）。** 剩下的 **`13.04`（62%）是地板项**（`W571y_TBEST_FLOOR.md:141`），与 `V_S` 无关。**⇒ 即使把 28 次排空全消掉，`n=16` 也只从 `51.01` 降到约 `43.1`，仍然远高于 `tbest = 30.83`。** 这一点必须写进任何据此制定的优化计划，否则会重演「以为找到了银弹」的历史。

### 6.4 顺带纠正项目内部的两处口径

| 处 | 原文 | 本文判定 |
|---|---|---|
| `W571y_SMALLN_OVERHEAD.md:434` | 「`n=16` ⇒ `14` 个扫程 × `2` 次 = **`28` 次排空**，每次排空 **`~20` 拍**量级（`W571y_SMALLN.md` 的"一条一延迟" `ILP=1` 假设，`16.12/条`）」 | **两处口径不一致**：`~20 拍/次 × 28 次 = 560 拍 = 0.31 榜面单位`，而扫程项是 `7.90` 榜面单位。**差 25×**。⇒ 「`~20 拍/次`」与「`0.282/次`」不能同时成立；前者是「一条指令的延迟」，后者是「一整段排空」，**两者量纲不同，被当成了同一个东西**。这是本文发现的第三个口径错误 |
| `W571_SYNC_COST.md:45` | 「`SetFlag/WaitFlag<HardEvent>`（ISASI）→ `~10 cycle`，来源【官方文档】表 1」 | **溯源失败**。官方文档没有这张表（§2.1，9 页逐页确认）。官方**模型**给 `1 拍`。⇒ 降级为 `[查不到]`，建议改写为「`[模型]` 官方 PTO 成本模型记 1 拍/条；`[查不到]` 官方文档拍数；项目旧记 `~10 cycle` 未溯源」 |

---

## §7 未核实清单（写清楚「我不知道什么」）

| # | 未核实项 | 为什么重要 | 怎么核实 |
|---|---|---|---|
| 1 | **真实 `V_S` 条数是 28 还是更多** | 官方自动同步日志示例显示 `SetValue`（WAR）**也要一对 `V_S`** ⇒ 我们 14 个扫程里如果每程有 `SetValue`，`V_S` 可能 >14 对。分母一变，全部数值结论跟着变 | `msopprof simulator` 的 `core*_instr_exe.csv` 里数 `WAIT_FLAG` 条数（`[官方]` 通道） |
| 2 | **`tbest` 里有没有 `V_S`** | `0.564/扫程` 是「我们 vs `tbest`」的**差**。若 `tbest` 也有同样多的 `V_S`，那 `0.564` 就不是排空造成的 | 读 `tbest` 的 kernel 源码 |
| 3 | **项目单价带 `0.023~0.092` 的原始出处** | 这是整个矛盾的另一极。本轮在 `ref\research\` 全目录 grep 未找到其一手来源，只在 `W571_N256_MASTER_SYNTHESIS.md:9888` 看到它被引用 | 回溯该数字最初的标定实验 |
| 4 | **`~10 cycle` 的原始出处** | 见 §6.4，溯源失败 | 同上 |
| 5 | **官方 `kVectorDrainCycles = 16` 能不能套到 `V_S`** | 本文的 `18 拍` 与「1024 拍」都依赖这个外推；模型原文只说它挂在 `PipeBarrier<PIPE_V>` | 无公开材料可核 ⇒ **永久 `[查不到]`**，只能实测 |
| 6 | **`ai*_scalar_wait_time` 的确切口径** | 它是本文全部实验设计的基础。官方只说「核内 wait 指令阻塞的时间」，**没说它是否包含 `WaitFlag` 之后因 ICache 冷启动而多付的时间**（后者有独立字段 `ai*_scalar_wait_ib_time`，但两者是否互斥未明说） | 做一次 `N=0` vs `N=64` 的扫描，看两个字段是否此消彼长 |
| 7 | **`0.282` 的物理对应（30 条 vs 63 条）** | 决定分母是 28 还是 14 | §4.4 实验 |
| 8 | **任何 `[实测]` 的 `V_S` 单价** | **全文没有一条 `[实测]` 直证**。本文所有数值都是 `[推导]` 或 `[模型]` | §4.4 |
| 9 | **2016 年后有没有公开的 `SyncAll` 实测延迟** | 沿用 `W571_SYNC_COST.md:97-106` 的结论「无」；本轮未重查（不在本任务范围） | — |
| 10 | **`arXiv:2605.16007` / `2611.01936` / `2609.16009` 的正文** | 只读了检索摘要，未精读；本文未把它们的任何内容当证据 | 精读 |
| 11 | **官方文档 `Scalar读写数据.html` 的「同步机制」小节全文** | 该页被 `web_fetch` 在「`Scalar` 读写 `Unified Buffer`」处截断，**「Scalar 读写数据时的同步」小节正文本轮未取到**（站点 `raw` 路径 404，`r.jina.ai` 超时）。本文只用了该页已取到的 `DataCache` 部分 | 换路径重取（`docs/zh/guide/...` 的确切文件名未知） |

---

## §8 参考链接表（按标签分组，全部含访问日期）

### `[官方]` — 华为官方文档 / 官方工具 / 官方成本模型

| # | 内容 | URL | 版本 / 日期 |
|---|---|---|---|
| O1 | `SetFlag`/`WaitFlag`（ISASI）语义权威页 | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html | commit `d231812bdb4e`，构建 2026/11/03；访问 2026-11-04 |
| O2 | `SetFlag`/`WaitFlag`（`TQueSync` 跨版本兼容版） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag-WaitFlag.html | 同上；访问 2026-11-04 |
| O3 | 核内同步概述（`PIPE_S` 定义 + 12 种合法组合表） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html | 同上；访问 2026-11-04 |
| O4 | 核内同步关键特性（自动同步决策树 + 自动插 `V_S`/`S_V` 日志） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.html | 同上；访问 2026-11-04 |
| O5 | 系统同步能力概述（核内/核间/任务间；`PipeBarrier` 不支持 `PIPE_S`） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/system_sync_overview.html | 同上；访问 2026-11-04 |
| O6 | NPU 架构版本 2201（**队列深度 64/16/16**、UB 192KB/48 bank/16 bank group、带宽） | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html | 同上；访问 2026-11-04 |
| O7 | 基本架构（Scalar 是调度/发射单元；队列满阻塞发射） | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html | 同上；访问 2026-11-04 |
| O8 | `LocalTensor::GetValue`（`__inout_pipe__(S)`；约束「无」） | https://asc.gitcode.com/api/SIMD-API/basic_api/data_structures/LocalTensor/GetValue.html | 同上；访问 2026-11-04 |
| O9 | `LocalTensor::SetValue`（`__inout_pipe__(S)`；约束「不要大量使用」） | https://asc.gitcode.com/api/SIMD-API/basic_api/data_structures/LocalTensor/SetValue.html | 同上；访问 2026-11-04 |
| O10 | Scalar 读写数据（只能读写 GM/UB；GM 经 `DataCache`，`Cache Line` 粒度） | https://asc.gitcode.com/guide/技术附录/概念原理和术语/内存访问原理/Scalar读写数据.html | 同上；访问 2026-11-04（**正文截断，见 §7 第 11 条**） |
| O11 | `Gather`（A2 支持；替代逐点取数） | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html | 同上；访问 2026-11-04 |
| O12 | 低延迟指令（**172 拍 vs 242 拍**、`ReduceRepeat` 2~5× Add） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html | 同上；访问 2026-11-04 |
| O13 | 掩码复用优化（掩码接口**每接口 1 cycle**） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/mask_reuse_optimization.html | 同上；访问 2026-11-04 |
| O14 | SIMD 算子优化总索引（**无「同步开销」条目**） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html | 同上；访问 2026-11-04 |
| O15 | 性能数据分析（满核头开销 `20~21`） | https://asc.gitcode.com/guide/operator_practice/performance_analysis/analyze_performance_data.html | 同上；访问 2026-11-04 |
| O16 | `msopprof` 性能数据字段表（**`ai*_scalar_wait_time`** 等） | https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md | master；访问 2026-11-04 |
| O17 | `msopprof simulator` 用户指南（逐指令 `instr_exe.csv`、同步事件显示为 `SET_FLAG`/`WAIT_FLAG`、`Overhead` 拆分） | https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md | master；访问 2026-11-04 |
| O18 | MindStudio Insight 算子调优（`SET_FLAG`→`WAIT_FLAG` 连线；**`Wait Cycles` = 被阻塞 cycle 数**） | https://github.com/Ascend/msinsight/blob/master/docs/zh/user_guide/operator_tuning.md | master；访问 2026-11-04 |
| O19 | **PTO-ISA 成本模型 · 同步**（`set_flag`/`wait_flag` = 1 拍；`kVectorDrainCycles = 16` 且仅队列非空时收） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp | `main`，`pushed_at` 2026-11-02；访问 2026-11-04 |
| O20 | **PTO-ISA 成本模型 · 核心**（`EstimateConstCycles(cycles = 1)`；向量 `tail = 0`、无 deferred tail） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp | 同上 |
| O21 | PTO-ISA 逐指令 cycle profile（88 行 startup/slope） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/a2a3/cce_costmodel/cce_cycle_profiles.csv | 同上 |
| O22 | PTO-ISA Perf-Sim 用户指南（**「不替代真实硬件 profiling」**；FA 用例 1046 同步事件） | https://github.com/hw-native-sys/pto-isa/blob/main/docs/costmodel/perf-sim-user-guide_zh.md | 同上 |
| O23 | PTO-ISA 成本模型后端说明（stub / fit 两类后端与 CSV 生成链） | https://github.com/hw-native-sys/pto-isa/blob/main/docs/costmodel-backends_zh.md | 同上 |

### `[论文]`

| # | 内容 | URL | 日期 |
|---|---|---|---|
| P1 | **AccelSync**：Ascend 同步覆盖性验证；`VPU→scalar` 方向；`PipeBarrier<PIPE_V>` 与 `WaitFlag<HardEvent::V_S>` 并列；「VPU write 不会自动对 scalar read 可见」 | https://arxiv.org/abs/2605.07881 | 访问 2026-11-04 |
| P2 | **Ascend to Science**：910A/B/C BLAS 微基准；`trmv` 向量主导延迟受限；无同步拍数 | https://arxiv.org/abs/2607.20120v1 | 2026-07-22；访问 2026-11-04 |
| P3 | **AscendOptimizer**：「the ecosystem offers few public kernels to learn from」 | https://arxiv.org/abs/2603.23566 | 2026-10-26；访问 2026-11-04 |
| P4 | Ascend-SpMM（仅摘要，未作证据） | https://arxiv.org/abs/2611.01936 | 2026-11-03；访问 2026-11-04 |
| P5 | Vectorization of Narrow MatMul（仅摘要，未作证据） | https://doi.org/10.48550/arxiv.2609.16009 | 2026-09-16；访问 2026-11-04 |

### `[博客]` / `[论坛]`（半官方与第三方）

| # | 内容 | URL | 日期 |
|---|---|---|---|
| B1 | 《Ascend C 背后的魔法》（昇腾社区转载大姚）：`set_flag`/`wait_flag` 语义逐字 | https://www.hiascend.com/developer/techArticles/20230807-1 | 2023/08/07；访问 2026-11-04 |
| B2 | 《算子性能优化实用技巧 05 · API 使用优化》（昇腾 CANN）：`aiv_scalar_time` 281→236，占比 21%→17% | https://bbs.huaweicloud.com/blogs/438903 | 2024/11/05；访问 2026-11-04 |
| B3 | 《Ascend C 背后的魔法》另一篇（`EnQue`/`DeQue` 本质是 `set`/`wait`） | https://www.hiascend.com/developer/blog/details/02175216197946795349 | 访问 2026-11-04（仅检索摘要） |
| B4 | 《AscendC 算子代码阅读指南》：`SetFlag<V_S>` 发到 Vector 单元、`WaitFlag<V_S>` 由 Scalar 执行 | https://ascendai.csdn.net/696c53eca16c6648a9832a4b.html | 2026-10-27；访问 2026-11-04 |
| B5 | ZJUSCT/HPC101 Lab3.5（第三方，910B4）：「`GetValue`/`SetValue` 性能通常比较糟糕」 | https://github.com/ZJUSCT/HPC101/blob/main/docs/lab/Lab3.5-AscendC-Op/index.md | 2026-11-02；访问 2026-11-04 |
| B6 | 《Scalar 如何影响昇腾 NPU 算子性能》（950 平台实测统计，ScalarBound >97%） | https://cann.csdn.net/6a1837cc662f9a54cb781e97.html | 2026-10-27；访问 2026-11-04 |

### `[查不到]` — 明确检索过但没有的

| # | 缺什么 | 检索范围 |
|---|---|---|
| X1 | **任何同步原语的官方拍数**（`SetFlag`/`WaitFlag`/`SyncAll`/`CrossCoreSetFlag`/`PipeBarrier`） | O1~O7、O12~O15 共 9 页逐页；`optimization_summary.html` 全索引 |
| X2 | **`GetValue`/`GetSet` 的官方拍数** | O8、O9、O10 |
| X3 | **Ascend 上 EVD/三对角化的标量-向量乒乓量化经验** | arXiv 全库关键词（`Ascend`+`tridiagonal`/`eigen`/`synchronization`/`scalar vector ping-pong`）；官方优化索引 |
| X4 | **`V_S` 的任何 `[实测]` 单价** | 本轮全部检索通道 |
| X5 | **项目单价带 `0.023~0.092` 的一手来源** | `ref\research\` 全目录 grep |
| X6 | **`Scalar读写数据.html` 的「同步机制」小节正文** | 直取被截断；`raw.gitcode.com` 路径 404；`r.jina.ai` 超时 |

---

## 附录 A：本文用到的算式（便于复核）

```
[推导] 1 榜面原始时间单位 = 1800 拍            （1.8 GHz，1/1.8e9 的倒数）
[推导] 0.282 榜面单位 × 1800 = 507.6 拍/次     （读法 A，分母 28）
[推导] 0.564 榜面单位 × 1800 = 1015.2 拍/次    （读法 B，分母 14）
[推导] 0.023 × 1800 = 41.4 拍；0.092 × 1800 = 165.6 拍
[推导] 0.564 × 14 扫程 = 7.896 ≈ 7.90 榜面单位（与 W571y_TBEST_FLOOR.md:141 吻合）
[推导] 7.90 / 51.01 = 15.5%                    （扫程项占 t(16) 的比例）
[推导] 20.94 − 7.90 = 13.04 榜面单位           （地板项，占 62%）
[推导] 64 条 × 16 拍 = 1024 拍；与 1015 拍差 0.9%
[推导] 508 / 17 ≈ 30 条；1015 / 16 ≈ 63 条
[推导] 0.282 / 0.010 = 28×；0.092 / 0.010 = 9.2×；0.023 / 0.010 = 2.3×
```

## 附录 B：一句话给决策者

> **不要再拿「`V_S` 单价是多少」去问文献——文献里没有，官方文档里也没有。**
> **改用官方现成的计时器问自己：`ai*_scalar_wait_time` 占 `aiv_time` 多少？**
> **如果它接近 15%，乒乓假设成立，优化方向是「合并 14 个扫程的 `V_S`」，预期收益上限 `7.90` 榜面单位（`20.94` 的 38%）；**
> **如果它接近 0，乒乓假设当场死亡，请把 7.90 的归因改到别处。**
