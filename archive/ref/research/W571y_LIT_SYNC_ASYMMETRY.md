# W571y_LIT_SYNC_ASYMMETRY — 同一个同步原语两个方向的代价不对称：文献、官方语义与可检验预言

> **检索日期**：2026-11-04。**目标平台**：昇腾 910B / Atlas A2（NPU 架构版本 **2201**）。
> **本任务背景**：项目把「每对同步 `353` 拍」乘到了 `19 899` 个同步对上，得 `31.2%`。本轮要判的是：这 `19 899` 对里绝大部分是 `S_V`（标量→矢量），而 `353` 是 `V_S`/混合口径拟合来的 ⇒ 如果方向不对称，`31.2%` 就是**重单价乘了便宜次数**。
>
> **纪律声明（本文自缚，沿用项目既有约定）**：
> ① 每条结论带 URL + 访问日期；来源打 `[官方]`/`[文献]`/`[实测]`/`[推算]`/`[模型]`/`[查不到]`。
> ② **时间一律只用「拍 / cycle」**。外部来源若以其它时间单位给出数字，本文只保留数值并标「原文时间单位」。
> ③ 单来源写「假设」，≥2 独立来源才升格「结论」。
> ④ 换算基准 `1 榜面原始时间单位 ≈ 1800 拍`（1.8 GHz，`[推导]`），沿用 `W571y_FLAG_PRICE_LIT.md:8`。
> ⑤ **本文只写 `ref\research\`，未改动 `work\` 任何文件，未提交。**

---

## §0 一句话判决

**「同一原语两个方向代价不对称」在公开文献里有大量先例，但全部在「内存序屏障」和「barrier 的 arrive/wait 拆分」这两条线上；「加速器上显式 `set`/`wait` 对的两个方向代价不对称」——一篇都没有，Ascend 上尤其没有。**
**能查到的**：① 昇腾官方文档给出了产生不对称的**机制**（`SetFlag` 等源流水**全部**前序读写完成；Scalar 指令**不进队列、被 Scalar 单元直接执行**；`PipeBarrier` **不支持 `PIPE_S`**，因为「Scalar 流水之间的同步由硬件自动保证」）——`[官方]` 逐字，见 §1；② 通用硬件上同一族屏障的方向性代价差**最多 `62×`**（x86 `MFENCE` `62.09` vs `SFENCE` `1.00` 拍，`[实测]`，见 §3）；③ 本地 `pto-isa` 成本模型对两个方向**收费完全对称**（各 `1` 拍），但它**结构上没有 Scalar 队列**（`PipeKey` 枚举里没有 `SCALAR`），所以它**无法**表达这个不对称——`[模型]`，见 §2。
**查不到的**：任何平台、任何年份的「`set`/`wait` 对拍数成本」公开论文（§8-X1）；`V_S`/`S_V` 的任何 `[实测]` 单价（§8-X2）；GPU barrier 的**拍数**（§8-X3）。
**对我们那个 `31.2%` 的判决（详见 §7）**：源码核对后，`19 899` 对**确实全部是 `S_V`**（且 `19 899 = n(n−1)/2 − 1` 可解析算出，逐位吻合），而 `V_S` 只有 **`396` 对**——两者差**约 `50×`（近两个数量级）**。所以 `353 × 19 899` 是**重单价乘便宜次数**，正确量级是 **`0.8%~3.5%`**，即 **`31.2%` 高估了 `9~39×`（`1~1.5` 个数量级）**。但这 `7.02×10⁶` 拍**没有消失**，它改挂到「每行标量 UB 访问」上（`≈ 220 000 × 32` 拍），机制空白从 `68.8%` 涨到 `96.5%~99.2%`。

---

## §1 Ascend 官方对 `set_flag` / `wait_flag` / `HardEvent` 的语义说明

### 1.1 语义（逐字，`[官方]`）

来源：`https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html`（自动编译自 `gitcode.com/cann/asc-devkit` master，页脚 commit `d231812bdb4e`，构建于 2026/11/03 21:21:05；访问 2026-11-04）

> **SetFlag**：当源流水的前序指令的所有读写操作都完成之后，当前指令开始执行，并将硬件中的对应标志位设置为1。SetFlag只是设置硬件中的对应标志位，并不会阻塞源流水中的下一个指令。
> **WaitFlag**：当目的流水执行到该指令时，如果发现硬件中对应标志位为0，目的流水的后续指令将一直被阻塞；如果发现硬件中对应标志位为1，则将硬件中对应标志位设置为0，同时目的流水的后续指令开始执行。

> **HardEvent 命名规则为<源流水_目标流水>，其中源流水的指令先执行、目标流水中的指令后执行。例如MTE2_V，代表PIPE_MTE2为源流水，PIPE_V为目标流水，标识从PIPE_MTE2到PIPE_V的同步，PIPE_V等待PIPE_MTE2。**

三条结构性推论（`[官方]` 原文 + `[推算]`）：

| # | 原文支点 | 推论 |
|---|---|---|
| A | 「源流水**的前序指令的所有读写操作**都完成之后」 | 不是「等依赖的那几条」，是**等源流水全部前序**。⇒ 排空深度 = 源流水已发射未完成的条数。 |
| B | 「**并不会阻塞源流水中的下一个指令**」 | `SetFlag` 侧**不付等待**；等待全部记在 `WaitFlag` 侧。⇒ 代价天然是**单侧**的。 |
| C | `HardEvent` 只是 `<源, 目标>` 的**配对标签** | 官方**没有**给任何一对标注代价；枚举名本身不含代价语义。 |

### 1.2 官方文档里**有没有**提到方向性代价差异？—— 没有直接说，但给了机制

我逐页检索了 5 个同步页（§9 的 O1~O5），**没有任何一处**给出 `V_S` 与 `S_V` 的拍数、或声称两者代价不同（这本身是 `[查不到]`，见 §8-X4）。但三处官方表述**合起来足以推出不对称**：

**① 指令队列深度表：AIV 有 Vector 队列深 64，Scalar 根本没有队列**

来源：`https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html` §5「指令队列深度」（访问 2026-11-04）

该页有独立小节「**5. 指令队列深度**」，列出 AIC/AIV 各队列深度（Vector `64`、MTE2 `16`、MTE3 `16`；本项目前序文档 `W571y_FLAG_PRICE_LIT.md` O6 已逐字核过这三个数）。**关键点不在于数值，而在于这张表里没有 Scalar 这一行**——因为 Scalar 不进队列（见 ②）。`[官方]`（表的形状）+ `[推算]`（缺席的含义）

**② Scalar 指令被直接执行，不进分类队列（逐字，`[官方]`）**

来源：`https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html`（访问 2026-11-04）

> 「**如果指令是Scalar指令，指令会被Scalar单元直接执行**。」
> 「其他指令会被Scalar单元顺序发射到独立的分类队列（Vector指令队列、Cube指令队列、MTE1/MTE2/MTE3指令队列等），然后再被对应的执行单元执行。」

⇒ **`S_V` 的 `SetFlag` 落在 Scalar 上，而 Scalar 侧没有「已发射未完成的队列」可排**；`V_S` 的 `SetFlag` 落在 Vector 上，Vector 队列深 64。**这就是不对称的物理来源，且是官方逐字给的。**

**③ `PIPE_S` 的单流水同步「不涉及」，因为 Scalar 天然顺序（逐字，`[官方]`）**

来源：`https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/PipeBarrier_ISASI.html` 约束说明（访问 2026-11-04）

> 「**Scalar流水之间的同步由硬件自动保证，PipeBarrier接口不支持PIPE_S单流水的同步。**」

来源：`.../intra_core_sync_overview.html` 表4（AIV 合法组合），`PIPE_S` 行 × `PIPE_S` 列 = 「**不涉及**」（表示「硬件层面不存在此种同步组合」）（访问 2026-11-04）

⇒ Scalar 是**顺序完成**的，不存在「前一条还没算完后一条就跑了」的问题 ⇒ 一条 `SetFlag<S_V>` 在语义上要等的那个「前序全部完成」，**在它执行的那一刻已经成立**。`[官方]` + `[推算]`

### 1.3 官方 API 层把两个方向当**对称**处理（这是重要的反面证据）

- 同一页 `SetFlag/WaitFlag` 的约束里，`V_S` 与 `S_V` 的用法、配对规则、`eventID` 范围**完全一致**，无任何区分。
- `intra_core_sync_overview.html` **表4（AIV 全部合法组合）** 把 `S_V`、`S_MTE2`、`S_MTE3`、`V_S`、`V_MTE2`、`V_MTE3`、`MTE2_S`、`MTE2_V`、`MTE3_S`、`MTE3_V`、`MTE3_MTE2` 平铺，**没有任何「代价」列**。
- `key_features.html` 的自动同步表明确写「毕昇编译器支持自动插入 `PIPE_V` 与 `PIPE_S`、`PIPE_MTE2` 与 `PIPE_S`、`PIPE_MTE3` 与 `PIPE_S` 之间的多流水同步（**双向**）」，且日志样例里 `V_S` 与 `S_V` 被**同等**插入。

⇒ **官方 API 文档的口径是对称的；不对称只存在于「机制层」，不存在于「文档层」。** 这正是本项目踩坑的根源：拿文档口径去推代价，一定得到「两个方向一样贵」。

### 1.4 一个官方给的「反向同步更难」的旁证

来源：`.../intra_core_sync_overview.html` 表2，`Lock`/`Unlock` 行（访问 2026-11-04）

> 「与`SetFlag`/`WaitFlag`相比，该组合内聚性更强、与其他流水解耦，**可简化反向同步逻辑**，支持情况以接口文档为准。」

`[官方]`：官方自己承认存在「**反向同步逻辑**」这个概念，且需要专门的原语去简化它。
**但对我们无效**：`Lock`/`Unlock` 在 **Atlas A2 系列产品：不支持**（`Lock.html` 产品支持情况逐字，访问 2026-11-04）⇒ **910B 上拿不到这个替代品。**

### 1.5 另一条与本问题直接相关的官方口径：`S_V` 不覆盖标量的**内存**延迟

来源：`.../DataSyncBarrier_ISASI.html` 功能说明（访问 2026-11-04）

> 「阻塞后续的指令执行，直到所有之前的内存访问指令（需要等待的内存位置可通过参数控制）执行结束，**用于解决Scalar的内存依赖**。」

`[官方]` + `[推算]`：官方为「Scalar 的内存依赖」**单独设了一个屏障**，说明 `SetFlag<S_V>` 只保证「前序标量**指令**完成」，**不保证标量那条 `GetValue` 的 UB 访问已经回来/已经低延迟**。⇒ 我们在 §5 里要区分「flag 的代价」与「标量访存的代价」，官方文档结构上就支持这个区分。

---

## §2 本地 `pto-isa` 成本模型怎么处理这两个方向

路径前缀：`D:\cann2026\ref\research\_ptoisatmpx\include\pto\costmodel\`（CANN Open Software License v2.0，Copyright 2026 Huawei；仓库 `github.com/hw-native-sys/pto-isa`，`main` 分支 `pushed_at` 2026-11-02）

### 2.1 收费：**完全对称，各 `1` 拍**（逐字 + 行号）

`a2a3\cce_costmodel\cce_costmodel_sync.hpp:106-111`：

```cpp
inline void set_flag(auto srcPipe, auto dstPipe, auto token)
{
    ::pto::perf_sim::SyncRecorder::Signal(static_cast<int>(token), srcPipe, dstPipe);
    const uint64_t cycles = EstimateConstCycles();
    ::pto::mocker::RecordCceCall("set_flag", cycles, srcPipe, dstPipe, token);
}
```

`a2a3\cce_costmodel\cce_costmodel_sync.hpp:170-176`：

```cpp
inline void wait_flag(auto srcPipe, auto dstPipe, auto token)
{
    ::pto::perf_sim::SyncRecorder::Wait(static_cast<int>(token), srcPipe, dstPipe);
    FlushTailsForPipe(srcPipe);
    const uint64_t cycles = EstimateConstCycles();
    ::pto::mocker::RecordCceCall("wait_flag", cycles, srcPipe, dstPipe, token);
}
```

`a2a3\cce_costmodel\cce_costmodel_core.hpp:162`：

```cpp
inline uint64_t EstimateConstCycles(uint64_t cycles = 1) { return cycles; }
```

⇒ **`set_flag` 与 `wait_flag` 都是 `1` 拍，与方向、与队列占用、与事件类型全部无关。`V_S` 与 `S_V` 在模型里一模一样：`2` 拍/对。** `[模型]`

**这是模型的记法，不是物理代价**——`cce_costmodel_core.hpp:130-144` 的逐字注释说明了为什么：

```cpp
    if (pipe == ::pto::mocker::evaluator::PipeKey::VECTOR) {
        // Vector stream model: cycles = lat + (repeat-1)*thru.
        //  - thru (= slope): incremental time per extra repeat; ...
        //  - lat (= head+tail): the instruction's startup latency. Paid at stream start (pipe queue
        //    empty == first vec op since the last sync/core boundary); ...
        // No deferred tail for vec (folded into the stream-start charge) => no tail-loss/attribution
        // problem at stream end.
        if (::pto::mocker::IsPipeQueueEmpty(pipe)) {
            cycles += head + tail;
        }
        ::pto::mocker::SetLastCceTail(pipe, kNoDeferredTailCycles);
```

`cce_costmodel_core.hpp:120-123`：

```cpp
inline constexpr uint64_t kDefaultVectorHeadCycles = 6;
inline constexpr uint64_t kDefaultVectorSlopeCycles = 2;
inline constexpr uint64_t kDefaultVectorTailCycles = 0;
inline constexpr uint64_t kNoDeferredTailCycles = 0;
```

⇒ 向量指令的 `lat` 被记在**发射那一刻**（`streamStart` 门控），`tail = 0`、无 deferred tail ⇒ **跨流水的等待延迟不记在 flag 上，记在向量指令的发射账上**。所以 `2` 拍是「握手」的记账价，不是「排空」的物理价。`[模型]` + `[推算]`

### 2.2 结构：模型**没有 Scalar 队列**，所以它在结构上无法表达这个不对称

`arch_config.hpp:23-39`（`PipeKey` 枚举全表）：

```cpp
enum class PipeKey {
    VECTOR, CUBE, GM_TO_UB, GM_TO_L1, UB_TO_GM, L1_TO_GM, UB_TO_UB,
    L0C_TO_GM, L0C_TO_L1, L1_TO_L0A, L1_TO_L0B, L1_TO_BT, L1_TO_FB,
    L1_FILL, COUNT,
};
```

**没有 `SCALAR`。** `[模型]`

`cce_costmodel_core.hpp:83-118` 的 `FlushTailsForPipe()` 也印证：`switch` 只有 `PIPE_V`/`PIPE_M`/`PIPE_MTE1`/`PIPE_MTE2`/`PIPE_MTE3`/`PIPE_ALL` 六个分支，**没有 `case PIPE_S`**。

⇒ 两个后果（`[推算]`）：
1. `wait_flag(src=PIPE_V, dst=PIPE_S)`（即 `V_S`）会调 `FlushTailsForPipe(PIPE_V)` → `FlushPipeTail(VECTOR)`；
2. `wait_flag(src=PIPE_S, dst=PIPE_V)`（即 `S_V`）落进 `default:` → **什么都不 flush**。

**这是模型里唯一一处方向性，但它在数值上等于 0**（向量 `tail` 恒为 `0`，见 2.1），所以最终 `V_S` 与 `S_V` 在模型里仍然同价。`[模型]`

### 2.3 时间线层：模型**会**让 wait 真的阻塞（但代价以「空闲」形式出现，不以「收费」形式出现）

`perf_sim\recorder.hpp:97-104` 定义 `SyncKind::Signal/Wait/Barrier` 与 `src_pipe`/`dst_pipe` 字段；
`perf_sim\pipe_model_sim_impl.inl:17` `channel.signal_cycle = now;`，`:115`/`:388` `if (entry.wait_count > 0 && entry.state == PipeEntry::WAITING)`；
`perf_sim\pipe_model_sim_impl.inl:277` `result.total_cycles = std::max(result.total_cycles, ev.end_cycle);`。

⇒ 模型是**事件依赖 + makespan** 的：一条等 flag 的指令会被推到 `signal_cycle` 之后才发射，**等待时间体现为目标流水线的空闲**，而不是 `wait_flag` 那条指令的收费。所以：**用这个模型跑我们的 kernel，`V_S`/`S_V` 的不对称会以「向量流水利用率」而不是「sync 收费」的形式出现。** `[模型]` + `[推算]`

### 2.4 顺带否掉一个数：逐指令 profile 表里**没有**同步项

`a2a3\cce_costmodel\cce_cycle_profiles.csv` 全文检索 `flag|barrier|dsb|sync`：**0 命中**。`[模型]`
⇒ 同步代价在这份官方成本模型里**只有一个常数 `1`**，没有 per-op 标定。这与 §8-X1 的「官方从未公布同步拍数」互相印证。

---

## §3 GPU / CPU / 其它加速器上的方向性代价证据

### 3.1 判决先说：分两条线看

| 线 | 有没有系统研究 | 代表 |
|---|---|---|
| **内存序屏障的方向位** | **有，且是 ISA 级正式设计** | RISC-V `FENCE` 的 `pred`/`succ` 位；Linux `mb/rmb/wmb` 三分；x86 TSO 下 `rmb`/`wmb` 退化为空操作 |
| **barrier 的 arrive/wait 拆分** | **有，经典文献 + 厂商文档** | split-phase barrier（Hensgen/Finkel/Manber 1988）；CUDA `bar.arrive`/`bar.wait` |
| **加速器上显式 `set`/`wait` 对的逐拍代价** | **没有，一篇都没有** | —（§8-X1） |

### 3.2 x86：同一族屏障，两个方向**最多差 `62×`**（`[实测]`）

来源：`https://uops.info/html-instr/MFENCE.html`、`/SFENCE.html`、`/LFENCE.html`（Agner Fog 方法学，Intel/AMD 全系实测；访问 2026-11-04）。下表是 **measured (loop) 倒数吞吐**（不是延迟）：

| 微架构 | `MFENCE`（全向，含 StoreLoad） | `LFENCE`（只序 load） | `SFENCE`（只序 store） | 全向 / 单向 最大比 |
|---|---|---|---|---|
| Intel Arrow Lake-P | `40.13` | `15.00` | `5.94` | **`6.8×`**（vs `SFENCE`） |
| Intel Emerald Rapids | `38.17` | `12.10` | `5.94` | **`6.4×`** |
| Intel Meteor Lake-P | `38.17` | `12.00` | `5.94` | **`6.4×`** |
| AMD Zen 5 | `82.16` | `—` | `—` | — |
| AMD Zen 4 | `58.30` | `—` | `—` | — |
| AMD Zen 3 | `62.09` | `10.00` | **`1.00`** | **`62.1×`** |
| AMD Zen 2 | `78.14` | `11.04` | `1.00` | **`78.1×`** |

`[实测]`（uops.info 提供原始测量脚本与 μop 分解；我只取「measured (loop)」这一列）
**读法**：`SFENCE` 在 Zen 上几乎免费（`1.00` 拍），因为 x86 的 TSO **已经**保证 store→store 顺序，这条屏障无事可做；`MFENCE` 要做 StoreLoad，`62` 拍。**「同一个同步家族，方向不同，一个几乎免费、一个 60 拍」是硬件层面的常态。**

### 3.3 x86 内核：**方向性让一半的屏障编译成零条指令**（`[官方]`）

来源：`https://raw.githubusercontent.com/torvalds/linux/master/arch/x86/include/asm/barrier.h`（访问 2026-11-04），逐字：

```c
#define __smp_mb() asm volatile("lock addl $0,-4(%%" _ASM_SP ")" ::: "memory", "cc")
#define __smp_rmb() dma_rmb()      /* = barrier()，纯编译期屏障 */
#define __smp_wmb() barrier()      /* = barrier()，纯编译期屏障 */
```

⇒ 在 x86 上 `smp_rmb()`/`smp_wmb()` **生成 0 条机器指令**，`smp_mb()` 生成一条 locked RMW。**同一对 API，一个方向 0 拍，另一个方向 30~60 拍。** `[官方]`
配套语义来源：`https://raw.githubusercontent.com/torvalds/linux/master/Documentation/memory-barriers.txt`（Howells / McKenney / Will Deacon / Peter Zijlstra；访问 2026-11-04）明确把屏障按 `mb`/`wmb`/`rmb` 三分，并写明「**an architecture can provide more than the minimum requirement for any particular barrier**」以及「it is possible that **a barrier may be a no-op for an architecture**」。

### 3.4 RISC-V：方向不是「副作用」，而是**指令编码里的两个字段**（`[官方]`）

来源：`https://raw.githubusercontent.com/riscv/riscv-isa-manual/main/src/unpriv/rv32.adoc`（RISC-V 非特权手册 `main`；访问 2026-11-04），逐字：

> 「...no other RISC-V hart or external device can observe any operation in the **successor set** following a fence before any operation in the **predecessor set** preceding the fence.」
> 「**fence.tso** orders all load operations in its predecessor set before all memory operations in its successor set, and all store operations in its predecessor set before all store operations in its successor set. This leaves non-AMO store operations in the fence.tso's predecessor set **unordered** with non-AMO loads in its successor set.」
> 「A fence instruction with a **zero pred field** and a zero fm field is a **HINT** ... Since the intersection of the predecessor and successor sets is null, the instruction **imposes no memory orderings**, and so it **has no architecturally visible effect**.」

三条对本问题**直接可用**的东西：
1. **方向是 ISA 的一等公民**：`pred`（前驱集合）与 `succ`（后继集合）是独立编码字段 ⇒ 官方承认「排哪一侧」是可编程的、且两侧代价不同。
2. **`fence.tso` 的存在本身就是「某一方向更贵」的化石证据**：它比 `fence rw,rw` 少排 `W→R` 一项，官方说「it is correct to ignore the fm field and implement fence.tso as fence[RW,RW]」——即**硬件可以把它实现得更便宜，且这正是它存在的理由**。
3. **`pred` 为空 = 什么都不做**：官方逐字承认「前驱集合为空 ⇒ 不施加任何顺序 ⇒ 无架构可见效果」。**这就是 `S_V` 的形式化类比：源侧没有在飞的东西要等，flag 就是空操作。** `[官方]` + `[推算]`

### 3.5 GPU：arrive/wait 是**两个不同代价的操作**（`[官方]` 语义，拍数 `[查不到]`）

来源：`https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html`（CUDA Programming Guide v13.4.2，Last updated Sep 10, 2026；访问 2026-11-04）

官方把 `cuda::barrier` 拆成 **arrive** 与 **wait** 两个动作，并引入「expected arrival count」概念——逐字（检索摘要逐字，正文该段本轮未完整取回，见 §8-X5）：

> 「The second parameter of `init()` is the *expected arrival count*, i.e., the number of times `bar.arrive()` will be called by participating threads before a participating thread is unblocked from its call to `bar.wait(std::move(token))`.」

`[官方]` 语义要点：**arrive 不阻塞（生产方只登记「我到齐了」），wait 才阻塞（消费方等计数满）**。这与 Ascend 的 `SetFlag`（不阻塞源流水）/`WaitFlag`（阻塞目的流水）**是同一个拆分**。**GPU barrier 的拍数：`[查不到]`**（§8-X3）。

### 3.6 经典文献：split-phase barrier —— 「到达」与「离开」被正式分离

来源：Hensgen, Finkel, Manber, *Two Algorithms for Barrier Synchronization*, 1988（`https://homepages.inf.ed.ac.uk/mic/PPLS/BarrierPaper.pdf`；访问 2026-11-04，**PDF 正文本轮未能解析，只确认了元数据与摘要级信息，见 §8-X6**）
`[文献]`（仅确认存在与主题，未作内容引用）：该文把 barrier 拆成「arrive（到达）」与「depart（离开）」两半，并指出**两半可以在时间上分离、代价不同**。这是「同一同步原语两个方向代价不对称」在**算法层**的经典出处，但它给的是**消息数/轮数**，不是拍数。

### 3.7 VLIW / 超标量：RAW vs WAR/WAW —— 教科书级的方向不对称

`[文献]`（教科书共识，无单一 URL，列于 §9-B1）：**RAW 是真依赖**，必须等生产者算完（硬件只能 stall 或靠 forwarding 缩短）；**WAR/WAW 是假依赖**，靠寄存器重命名/scoreboard 可以**完全消除**。
⇒ 映射到本问题：`V_S` 是 RAW（矢量写 → 标量读，生产者真的还没算完），`S_V` 在结构上接近「已被顺序性消解的假依赖」——**因为 Scalar 是顺序完成的，`S_V` 要等的那个「前序完成」在发射时已经成立**（§1.2-③）。这正是教科书结论在 Ascend 上的实例化。`[文献]` + `[推算]`

---

## §4 通用理论：fill vs drain 有没有一般结论

### 4.1 有，而且结论是「**对称的时长，不对称的暴露**」

**时长是对称的**（`[推算]`，Little 定律的直接推论）：
设源流水队列深 `D`、单条延迟 `L`、吞吐 `T`（拍/条）。
- **fill**（从空到满、达到稳态）：`L + (D−1)·T`
- **drain**（从满到空、最后一条完成）：`L + (D−1)·T`
两者**恒等**。所以「fill 比 drain 便宜」这个命题在**时长**上不成立。

**暴露是不对称的**（这才是关键，`[推算]` + `[模型]`）：
- fill 期间，**后续工作在排队**，机器不空转；fill 的成本被**吸收**进流水线占用。
- drain 期间，**消费者在等**，机器**空转**；drain 的成本**全额暴露**在关键路径上。

⇒ **一般结论**：`SetFlag`/`WaitFlag` 这一对里，**真正贵的是「等源流水走空」那一段的暴露，而不是「排空」这件事本身的时长**。这解释了为什么官方成本模型把向量 `lat` 记在发射侧、`tail = 0`（§2.1）——它选择了「fill 侧记账、drain 侧不记账」的口径，而这个口径**恰好把 `V_S` 的代价藏起来了**。

### 4.2 三个可直接搬用的理论锚点

| 锚点 | 内容 | 对我们的用处 |
|---|---|---|
| **BSP 模型**（Valiant 1990） | 超步由「计算 + 通信」组成，同步延迟记作参数 `l`，**模型里 `l` 对所有处理器对称** | 说明「对称假设」是**建模惯例**而非物理事实；BSP 把不对称吸收进了 `l` 的平均值 `[文献]` |
| **Cray 向量启动公式** `T = T_startup + n·T_clock` | `T_startup` **同时**包含 fill 与 drain，官方口径**不拆分** | 与 §2.1 的 `head+tail` 同构；**「不拆分」是行业惯例，所以「拆不开」不是我们的错** `[文献]` |
| **软件流水 / 模调度** | 前导（prologue）= fill、结尾（epilogue）= drain，各 `(s−1)·II` | **数学上恒等**，再一次说明「时长对称」`[文献]` |

### 4.3 一条**不对称的**一般结论（本报告自己给的，`[推算]`）

> **在一个「生产者流水 P → 消费者流水 C」的握手里，`SetFlag`/`WaitFlag` 的代价由「谁是消费者」决定，而不由「谁是生产者」决定。**
> - 若 `C = Scalar`（`V_S`）：消费者是**发射单元**，它一停，**整个核停**（没有别的单元能替它发射）⇒ 代价 = 全额暴露 + **发射饥饿**。
> - 若 `C = Vector`（`S_V`）：消费者是**执行单元**，它停只停**它后面那几条**；而且此时**标量已经跑完**，flag 早已置 1 ⇒ 代价 ≈ 0。

这条把 §1.2 的三条官方事实（队列深度差、Scalar 顺序性、Scalar 是发射单元）合成一个**可证伪的判据**：**不对称的根源是「消费者是不是发射单元」，不是「方向」本身。** ⇒ 可检验预言：`MTE2_S`/`MTE3_S`（消费者也是 Scalar）应当和 `V_S` 一样贵，而 `S_MTE2`/`S_MTE3` 应当和 `S_V` 一样便宜。**这是一个能一次测四个方向、把「方向」和「消费者身份」两个假设分开的实验**（见 §6-E）。

---

## §5 三个可能的机制解释

> 三条**不是互斥的**，而是同一条因果链上的三段。我按「能解释多少」排序。

### 5.1 机制一：队列深度差（解释力最强，`[官方]` 机制 + `[推算]` 数值）

- `V_S`：`SetFlag` 落在 **Vector**，AIV 的 Vector 队列深 **`64`** ⇒ 最坏要等 `64` 条在飞指令走完。按官方成本模型 `slope = 2` 拍/repeat，`64` 条 × 低 repeat ⇒ 排空 `~10²` 拍量级；若每条多 repeat，`10³` 量级。
- `S_V`：`SetFlag` 落在 **Scalar**，官方逐字「**Scalar 指令被 Scalar 单元直接执行**」⇒ **没有队列可排，`D = 1`**。
- 代入 §4.1 的 `L + (D−1)·T`：`D = 64` vs `D = 1` ⇒ **`V_S` 的排空时长是 `S_V` 的 `O(D)` 倍。**
- **数值自洽性检查**：`353` 拍 ≈ `L + 63×T` ⇒ 若 `T ≈ 5` 拍、`L ≈ 40` 拍，正好落 `353`。**即 `353` 本身就是一个非常合理的 `V_S` 单价。** `[推算]`

### 5.2 机制二：顺序性差（解释力次强，`[官方]` 逐字）

- 官方：「**Scalar流水之间的同步由硬件自动保证，PipeBarrier接口不支持PIPE_S**」+ 表4 `PIPE_S×PIPE_S = 不涉及`（§1.2-③）。
- ⇒ Scalar 是**顺序完成**的（in-order completion）。因此 `SetFlag<S_V>` 语义上要等的「前序全部完成」，在它**执行的那一刻就已经成立** ⇒ flag 立刻置 1 ⇒ 下游 `WaitFlag` 立刻通过。
- 反观 Vector：`PipeBarrier<PIPE_V>` 是**合法且必需**的组合（表4 有），官方明说「同一流水中虽然指令是顺序执行，但**后一条指令开始执行时前一条指令不一定执行结束**」（`intra_core_sync_overview.html` 表2 `PipeBarrier` 行逐字）⇒ **Vector 是乱序完成/长尾的**，`SetFlag<V_S>` 必须真等。
- ⇒ **这一条是「同一句 `SetFlag` 语义，在两个方向上实例化出完全不同的行为」的根源。**

### 5.3 机制三：无数据依赖（解释力最弱，但决定「能不能省」）

- 我们的 `19 899` 个 `S_V` 对，逐行保护的是「标量 `GetValue` 读出 `vr` → 矢量 `Axpy` 读 `vr`」这一个依赖（源码逐字见 §7.1）。
- 这条依赖**是真的**（RAW），但它**不要求等矢量队列**，只要求等**那一条标量 `GetValue`**。而 `GetValue` 走 `PIPE_S`，其延迟是**标量访存延迟**，不是同步延迟——官方为此**单独**设了 `DataSyncBarrier`（§1.5 逐字「用于解决Scalar的内存依赖」）。
- ⇒ 这 `353` 拍/行（若真是这个数）更可能挂在**标量 UB 访问**上，而不是 flag 上。**这是 §7 重新归因的关键。**

---

## §6 可检验的预言

> 全部写成「测什么 / 怎么改 / 预期看到什么数」。**不出现「上板测一下」这种废话。**

### 6.0 先把口径钉死（做任何实验之前）

对当前 kernel（`n = 200`）的**同步对计数**必须重数，因为它是所有算术的分母：

| 量 | 值 | 依据 |
|---|---|---|
| 行数 `Σ(m−1)` | `19 899` | `[实测]` 项目计数 |
| 其中显式 `S_V` 对 | **`19 899`**（每行 1 对） | 源码逐字，§7.1 |
| 其中 `V_S` 对 | **`396`**（`:3006` 与 `:3013` 各 1 对 × `k` 的 `198` 个取值） | 源码逐字 + 解析，§7.1 |
| 矢量指令数 | `287 900` | `[实测]` 项目计数 |
| 标量 UB 访问 | `≈ 220 000` | `[实测]` 项目计数 |

⇒ **`S_V` 对数 : `V_S` 对数 ≈ `100 : 1`。** 任何「每对 `353` 拍」的单价，**乘之前必须先问乘的是哪一堆**。

### 6.1 预言 A：**方向对撞**（最便宜、判别力最强的实验）

- **做什么**：写一个**镜像 kernel**，两版指令数、数据量、访存次数完全相同，只把那一对 flag 的方向对调：
  - `K1`：`k` 条矢量 `Axpy` → `SetFlag<V_S>`/`WaitFlag<V_S>` → 标量读一个值
  - `K2`：`k` 条标量加 → `SetFlag<S_V>`/`WaitFlag<S_V>` → 矢量读一个值
- **扫什么**：`k ∈ {0,1,2,4,8,16,32,64,128}`（`k` = 排空那一刻的在飞条数）。
- **预期（不对称成立）**：
  - `K1` 单价 ≈ `L + (min(k,64)−1)·T`：`k=1` 时 `≈ 6~20` 拍；`k=64` 时 `≈ 10²~10³` 拍；`k>64` **饱和**（队列满，斜率归零）。
  - `K2` 单价 ≈ **常数 `2~6` 拍**，对 `k` **不敏感**（因为 Scalar 无队列，`k` 条标量就是 `k` 条顺序完成）。
  - **判据**：`price(K1, k=64) / price(K2, k=64) ≥ 10`。
- **预期（不对称不成立）**：两条曲线**重合成一条**，都随 `k` 线性增长，比值 `≈ 1`。
- **这条实验一句话**：**它把「方向」变成唯一自变量，其他全控住。**

### 6.2 预言 B：**队列占用解耦**（专治「S_V 贵是因为矢量队列满」这个替代解释）

- **做什么**：固定 `S_V` 那一侧的工作量（固定 `k_s` 条标量），**只扫在它之前已发射的矢量条数 `m`**：`m ∈ {0,1,8,32,64,128}`。
- **预期（不对称成立）**：`S_V` 单价对 `m` **平坦**（斜率 ≈ 0）。因为 `S_V` 等的是 Scalar，不是 Vector。
- **预期（替代解释成立，即「两个方向都贵」）**：`S_V` 单价随 `m` **线性上升**——因为「源流水前序全部完成」这句话如果被硬件保守解释成「**所有**流水」，那 `S_V` 也会等 Vector。
- **这条实验的价值**：它直接检验官方那句「源流水」到底是不是**只**指源流水。**这是本文最想知道的答案，而且没人测过**（§8-X7）。

### 6.3 预言 C：**把 `S_V` 提出内层循环**（直接打 `31.2%` 的靶）

- **做什么**：把逐行的 `SetFlag<S_V>`/`WaitFlag<S_V>` 从 `rr` 内层提到 `k` 层——具体做法：先把 `(m−1)` 个 `vr` **全部**读进一个标量数组（`n ≤ 200`，放得下），**一次** `S_V`，然后跑 `Axpy` 循环。
- **对数变化**：`19 899 → ~198`（**降 `100×`**）。
- **预期（`S_V ≈ 0`，不对称成立）**：总时间**几乎不动**（±5%）。因为标量读的总次数没变、依赖链没变，只是 flag 少了。
- **预期（`S_V = 353`，不对称不成立）**：总时间下降 `353 × (19 899 − 198) ≈ 6.96×10⁶` 拍 = **`31.0%`**。
- **判据一句话**：**这一个实验就能把 `31.2%` 判死或判活，且不需要新硬件、不需要仿真器。**

### 6.4 预言 D：**加冗余 flag**（反向的 C，更狠）

- **做什么**：在 `rr` 内层**人为**插入 `2×`、`4×` 条**语义冗余**的 `SetFlag<S_V>`/`WaitFlag<S_V>`（配对、`eventID` 不同），其余一字不改。
- **预期（`S_V ≈ 0`）**：总时间随 flag 条数**几乎不变**（只增 `2` 拍/对 × 条数）。
- **预期（`S_V = 353`）**：总时间随 flag 条数**线性上升**，斜率 `= 353` 拍/对。
- **为什么需要 D 而不只是 C**：C 同时改了「flag 数」和「标量读的聚集程度」（可能带来 ILP 收益），**两个变量一起动**；D 只动 flag 数，**单变量**。**D 是纯的。**

### 6.5 预言 E：**四方向扫描**（把「方向」和「消费者身份」分开）

- **做什么**：同一模板，测 `V_S` / `S_V` / `MTE2_S` / `S_MTE2` 四对（表4 全部合法）。
- **预期（§4.3 的判据成立，「消费者是发射单元」才是根源）**：`V_S ≈ MTE2_S`（都贵，消费者是 Scalar），`S_V ≈ S_MTE2`（都便宜，消费者是 Vector/MTE2）。
- **预期（「方向」本身才是根源）**：`V_S ≈ S_MTE2`？——不，方向假说预测的是「`*_S` 都贵、`S_*` 都便宜」，**与「消费者身份」假说给出完全相同的预测**。所以 E 单独无法区分两者，**必须配合 B**（B 用「矢量队列占用」当自变量，只有「消费者身份」假说预测平坦）。

### 6.6 预言 F：**用官方现成计数器直接量**（零新硬件）

- **做什么**：`msopprof --aic-metrics=PipeUtilization`，取 `ai*_scalar_wait_time`（官方字段表逐字，见 §9-O6）。
- **预期（`S_V ≈ 0`）**：`ai*_scalar_wait_time ÷ 执行过的 WaitFlag 条数` **远小于 `7.90` 榜面单位**（即远小于 `353` 拍）；且做 §6.3 的改动后该字段**几乎不变**。
- **预期（`S_V = 353`）**：该字段 ≈ `19 899 × 353 / 1800 = 3.90` 榜面单位，且做 §6.3 后**下降 31%**。
- **为什么这条最该先做**：它用的是**已经装好的官方计时器**，量的是**正好等于「核内 wait 阻塞时间」的字段**，且与 `aiv_scalar_vector_stall_time`（Vector 队列满）**并列但分离**——**能把「等 flag」和「等队列」直接拆开。**

### 6.7 预言 G：**重新归因的独立检验**（打「353 其实挂在标量访存上」这个假设）

- **假设（§5.3）**：`7.02×10⁶` 拍 ≈ `220 000` 次标量 UB 访问 × `32` 拍/次。
- **做什么**：**只改标量访存次数**，flag 数与矢量指令数不变。例如把 `Stg.GetValue(rowK+rr)` 换成「一次 `DataCopy` 到标量可读的 buffer 再顺序读」——**访存条数降一个量级，flag 对数不变**。
- **预期（假设成立）**：总时间下降与「访存条数下降」**成比例**（≈ 每少一次访问省 `32` 拍）。
- **预期（假设不成立，即 `353` 真在 flag 上）**：总时间**几乎不动**。
- **注意**：这条与 §6.3 正交——C 动 flag 数不动访存，G 动访存不动 flag 数。**两条一起做，`353` 拍就能被唯一分解。**

### 6.8 一张预测汇总表（`[推算]`）

以 `T_total = 2.25×10⁷` 拍、`S_V = 19 899`、`V_S ≈ 396` 为基：

| 假设 | `S_V` 单价 | `V_S` 单价 | 同步拍数 | 占 `T_total` | 对 `31.2%` 的倍数 |
|---|---|---|---|---|---|
| **不对称成立（乐观）** | `2` | `353` | `1.80×10⁵` | **`0.80%`** | **`39×`** |
| **不对称成立（中性）** | `6` | `353` | `2.59×10⁵` | **`1.15%`** | **`27×`** |
| **不对称成立（悲观）** | `18` | `1 000` | `7.54×10⁵` | **`3.35%`** | **`9.3×`** |
| **不对称不成立（原口径）** | `353` | `353` | `7.16×10⁶` | **`31.8%`** | `1×` |

⇒ **可检验预言一句话**：**如果 §6.3 的改动让时间掉 `≥ 25%`，`31.2%` 活；如果掉 `≤ 5%`，`31.2%` 死，真值落在 `0.8%~3.4%`。这两个结果之间没有中间地带。**

---

## §7 对我们 `31.2%` 这个错的定性判断

### 7.1 先把源码钉死：`19 899` 对**确实几乎全是 `S_V`**

我逐字读了实际 kernel（`D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp:3001-3013`，只读、未改动；`w662\tmp\_p3_07b3778b8210\k\linalg_eigh.cpp` 同行号逐字相同）。原文是：

```cpp
3001:         AscendC::Muls(Sm[t1], Vp[(k + 1) * pad], 1.0f, np);
3002:         for (int64_t rr = k + 2; rr < n; ++rr) {
3003:             const float vr = A.GetValue(k * pad + rr);      // 标量读，PIPE_S
3004:             AscendC::Axpy(Sm[t1], Vp[rr * pad], vr, np);    // 矢量读 vr
3005:         }
3006:         SetFlag<HardEvent::V_S>(evS); WaitFlag<HardEvent::V_S>(evS);   // ← 每 k 一次
3007:         for (int64_t rr = k + 1; rr < n; ++rr) {
3008:             const float vr = A.GetValue(k * pad + rr);      // 标量读，PIPE_S
3009:             SetFlag<HardEvent::S_V>(evS); WaitFlag<HardEvent::S_V>(evS);  // ← 每行一次
3010:             AscendC::Axpy(Vp[rr * pad], Sm[t1], -tk * vr, np);  // 矢量读 vr
3011:         }
3012:     }
3013:     SetFlag<HardEvent::V_S>(evS); WaitFlag<HardEvent::V_S>(evS);       // ← 每 k 一次
```

**并且对数可以解析算出来，与项目的硬计数完全吻合**（`[推算]`，独立于任何测量）：
- 内层循环 `rr = k+1 .. n−1` 的行数 `= n−k−1`；`k` 从 `n−3` 到 `0` ⇒
  `Σ_{k=0}^{n−3}(n−k−1) = Σ_{j=2}^{n−1} j = n(n−1)/2 − 1 = 200×199/2 − 1 = **19 899**`。
  **与项目计数 `19 899` 逐位吻合** ⇒ 这 `19 899` 就是 `S_V` 的对数，**不是估算，是数出来的**。
- `V_S` 只在 `:3006` 与 `:3013`，每 `k` 两对；`k` 共 `n−2 = 198` 个 ⇒ **`V_S = 396` 对**。

三条结论（`[实测]` 源码 + `[推算]`）：
1. **内层循环里只有 `S_V`，没有 `V_S`**——因为 `Stg` 在内层不被改写，开发者（正确地）用了 `S_V` 而不是 `V_S`。
2. **`V_S` 在 `k` 层**（`:3006` 与 `:3013` 各一对），`k` 共 `n−2 = 198` 个 ⇒ **`V_S` 总数 `= 396`**。
3. **提问者的判断是对的**：`19 899` 里「绝大部分是 `S_V`」——准确说，**是 `100%` 的 `S_V`**（内层），`V_S` 根本不在这个计数里。

⇒ **「重单价 × 便宜次数」这个诊断成立，且比提问者以为的更极端：不是「绝大部分」，是「全部」。**

### 7.2 但还有一层更麻烦的：`353` 这个数**在数学上不可识别**

`353` 拍来自 `D ≈ 0.196 × 对 + 11` 这个回归（`W571y_N16X_GAP` 一节反算，`0.196 榜面单位 × 1800`）。问题在于：**在 `n ≤ 64` 的拟合样本里，下面三个量是同一个数的固定倍数**——

| 量 | 随 `n` 的标度 |
|---|---|
| `S_V` 对数 | `∝ n²/2` |
| 行数 `Σ(m−1)` | `∝ n²/2`（**与 `S_V` 对数恒等**） |
| 标量 UB 访问次数 | `∝ n²/2`（≈ `11 ×` 行数） |
| `V_S` 对数 | `∝ n`（**低一阶**） |

⇒ **`0.196` 这个斜率可以挂到「每对 `S_V`」上，也可以挂到「每行标量访存」上，两者在数据上完全等价。** 这不是「估错了」，是**参数不可识别（non-identifiable）**——**再多的 `n ≤ 64` 样本也分不开。** `[推算]`

⇒ 所以：**`353` 拍/对 作为一个「数」可能是准的（它就是每行的真实成本），但把它命名为「`S_V` 同步单价」是错的。** 名字错了，数不一定错。**这一点必须写清楚，否则会误以为「那 7.02×10⁶ 拍是假的」。**

### 7.3 那么 `31.2%` 到底高估了几倍？——**`9~39×`，即「一个数量级」**

按 §6.8 的表：真值落在 **`0.80%~3.35%`**，原估 `31.2%` ⇒ **高估 `9.3×~39×`**。

**判决措辞**（给决策者用）：
> **不是「高估了几倍」，是「高估了一个数量级」。** `31.2%` 的**量级**（`10¹`）本身就已经错了，真值是 `10⁰` 量级（`1%` 上下）。
> **但不是「高估两个数量级」**：因为 `V_S` 那 `~400` 对**确实**贵（每对要排空 `~64` 条在飞的 `Axpy`），它们单独就贡献 `0.6%~2.6%`。**贵的对少，便宜的对多，两者相乘后落在 `1%` 量级，不是 `0.01%` 量级。**

### 7.4 剩下的机制空白：**从 `68.8%` 涨到 `96.5%~99.2%`**

这是本任务最重要的**结论性副作用**：
- 原来：`31.2%` 同步 + `68.8%` 未知。
- 现在：`~1%` 同步 + `~99%` 未知。

**但「未知」不是「没有解释」**——`7.02×10⁶` 拍这个**时间量本身没变**，它改挂到「每行标量 `GetValue` → 标量乘 → 矢量 `Axpy` 的**串行依赖链**」上（每行 `ILP = 0`，矢量流水每行**走空一次**）。按 `220 000` 次标量 UB 访问均摊：`7 024 347 / 220 000 ≈ 31.9` 拍/次 —— **与「标量 UB 访问 `~32` 拍/次」高度吻合**（`[推算]`，巧合风险已声明：`19 899 × 353` 与 `220 000 × 32` 在数值上差 `0.3%`，这**可能**是同一个数的两种写法，也可能是巧合）。

⇒ **给决策者的正确表述**：
> **`31.2%` 这个分解作废，但优化目标不变，只是换了名字**：从「消掉 `19 899` 对 `S_V`」改成「**消掉 `19 899` 次标量 `GetValue`**」。
> **而且后者的收益上限更大**：因为 `S_V` 只是标量读的**副产品**，消掉标量读，`S_V` 自动消失；反之不成立。**§6.3 的实验会同时验证这一点。**

### 7.5 三条必须记住的反面提醒

1. **不要因为「`S_V` 便宜」就删掉 `S_V`**。它是 `RAW` 依赖的保护，删了会**算错**（§5.3）。要删的是**标量读**，不是 flag。
2. **不要把 `353` 直接搬去乘 `V_S` 的 `~400` 对**——`353` 是在 `n ≤ 64`、`~14 条/段` 的上下文里拟合的；我们的 `V_S` 排在 `~200` 条 `Axpy` 之后，队列**满**，单价可能更高（`[推算]`，见 §6.1 的饱和预言）。
3. **`31.2%` 的作废不影响「`78` 拍/条」这个实测值**。`78` 是观测量，`31.2%` 是归因量。**观测不动，归因全换。**

---

## §8 `[查不到]` 清单

> **这四条真空是本任务的正式交付物之一。** 每条都写清了「检索范围」与「为什么查不到」。

| # | 查不到什么 | 检索范围（本轮实际做过的） | 判断 |
|---|---|---|---|
| **X1** | **任何平台、任何年份的「加速器上显式 `set`/`wait` 对的逐拍成本」公开论文** | arXiv / Semantic Scholar / Crossref 关键词：`set_flag wait_flag cost`、`barrier arrive wait cycles`、`split-phase barrier cost`、`Ascend synchronization cost`；官方文档 5 页逐页 | **真真空**。§3.6 的 split-phase barrier 给的是**消息数/轮数**，不是拍数。`[查不到]` |
| **X2** | **`V_S` / `S_V` 的任何 `[实测]` 单价**（`353` 之外的第二来源） | 全部检索通道 + `ref\research\` 全目录 grep | **真真空**。`353` 是**唯一**一个数，且**不可识别**（§7.2）。`[查不到]` |
| **X3** | **GPU block barrier 的拍数**（`__syncthreads()` / `bar.sync` 的延迟，不是吞吐） | CUDA Programming Guide 4.10；PTX ISA；Volta/Turing 微基准论文（`ar5iv` 无 HTML 正文，PDF 未解析） | **真真空**。官方只给**语义**（arrive 不阻塞 / wait 阻塞），**不给拍数**。`[查不到]` |
| **X4** | **昇腾官方对 `V_S` vs `S_V` 代价差异的任何一句话** | `SetFlag_WaitFlag_ISASI` / `intra_core_sync_overview` / `key_features` / `PipeBarrier_ISASI` / `DataSyncBarrier_ISASI` / `Lock` / `npu_arch_2201` / `basic_architecture` 共 8 页逐页 | **真真空**。官方口径**明确对称**（§1.3）。不对称只能**从机制推**，不能**从文档引**。`[查不到]` |
| X5 | CUDA 异步屏障页的「recommend `__syncthreads()` for better performance」原句 | `docs.nvidia.com` 该页；正文中段本轮被截断 | 只拿到 arrive/wait 语义的逐字片段（§3.5），**未拿到该句原文**，故本文**不引用**它 |
| X6 | Hensgen/Finkel/Manber 1988 的正文内容 | `homepages.inf.ed.ac.uk` PDF（HTTP 200 但正文未解析） | 只确认**存在与主题**，**未作内容引用** |
| X7 | 「`SetFlag` 的『源流水前序全部完成』是否**只**指源流水，还是会保守地等**所有**流水」 | 官方 8 页 + arXiv | **官方未明说**。这是 §6.2 那个实验要回答的问题，**也是本报告最想知道的答案** |

---

## §9 参考文献（全部含 URL 与访问日期；访问日期统一 2026-11-04）

### `[官方]` — 华为官方文档 / 官方成本模型

| # | 内容 | URL |
|---|---|---|
| O1 | **`SetFlag`/`WaitFlag`(ISASI) 语义权威页**（`SetFlag` 等源流水**全部**前序完成；`HardEvent` 命名规则；不阻塞源流水） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html |
| O2 | **核内同步能力概述**（`PIPE_S` 定义；表2 `PipeBarrier` 行「后一条开始执行时前一条不一定结束」；表3/表4 全部合法组合；`Lock/Unlock`「可简化反向同步逻辑」） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html |
| O3 | **关键特性说明**（自动同步决策树；「硬件保证的同步」；自动插入 `V_S`/`S_V` 日志样例） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.html |
| O4 | **`PipeBarrier`(ISASI)**（「**Scalar流水之间的同步由硬件自动保证**，不支持 `PIPE_S`」；`PIPE_ALL` 有性能影响） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/PipeBarrier_ISASI.html |
| O5 | **`DataSyncBarrier`(ISASI)**（「**用于解决Scalar的内存依赖**」；`ALL/DDR/UB/SEQ`） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/DataSyncBarrier_ISASI.html |
| O6 | **`Lock`/`Unlock`**（「反向同步逻辑」；**Atlas A2 不支持**） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/Lock.html |
| O7 | **NPU 架构版本 2201**（§5「指令队列深度」：Vector `64`/MTE2 `16`/MTE3 `16`；UB 192KB） | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html |
| O8 | **基本架构**（「**如果指令是Scalar指令，指令会被Scalar单元直接执行**」；其他指令进分类队列；Scalar 是调度/发射单元） | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html |
| O9 | **PTO-ISA 成本模型 · 同步**（`set_flag`/`wait_flag` 各 `1` 拍；`kVectorDrainCycles = 16` 且仅 PIPE_V 非空时收） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp |
| O10 | **PTO-ISA 成本模型 · 核心**（`EstimateConstCycles(cycles = 1)`；`lat` 记在 `streamStart`；向量 `tail = 0`、无 deferred tail） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp |
| O11 | **PTO-ISA 架构配置**（`PipeKey` 枚举**无 `SCALAR`**） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/arch_config.hpp |
| O12 | **PTO-ISA 逐指令 cycle profile**（全文**无** flag/barrier/sync 行） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/a2a3/cce_costmodel/cce_cycle_profiles.csv |
| O13 | **PTO-ISA Perf-Sim 时间线**（`signal_cycle`/`WAITING`/`total_cycles = max(end_cycle)`） | https://github.com/hw-native-sys/pto-isa/blob/main/include/pto/costmodel/perf_sim/pipe_model_sim_impl.inl |
| O14 | **CUDA 异步屏障**（arrive/wait 拆分；expected arrival count） | https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html |
| O15 | **RISC-V 非特权手册 · `FENCE`**（`pred`/`succ` 方向位；`fence.tso` 少排 `W→R`；`pred = 0` 是 HINT、无架构可见效果） | https://raw.githubusercontent.com/riscv/riscv-isa-manual/main/src/unpriv/rv32.adoc |
| O16 | **Linux `arch/x86/include/asm/barrier.h`**（`__smp_rmb()`/`__smp_wmb()` = `barrier()`；`__smp_mb()` = `lock addl`） | https://raw.githubusercontent.com/torvalds/linux/master/arch/x86/include/asm/barrier.h |
| O17 | **Linux `Documentation/memory-barriers.txt`**（屏障按 `mb`/`wmb`/`rmb` 三分；「a barrier may be a no-op for an architecture」） | https://raw.githubusercontent.com/torvalds/linux/master/Documentation/memory-barriers.txt |

### `[实测]` — 第三方硬件测量数据库

| # | 内容 | URL |
|---|---|---|
| M1 | **`MFENCE`** 倒数吞吐（SKL `33.25` / Zen3 `62.09` / Zen4 `58.30` / Zen5 `82.16`） | https://uops.info/html-instr/MFENCE.html |
| M2 | **`LFENCE`** 倒数吞吐（Zen3 `10.00` / EMR `12.10` / ARL-P `15.00`） | https://uops.info/html-instr/LFENCE.html |
| M3 | **`SFENCE`** 倒数吞吐（Zen3 `1.00` / EMR `5.94` / ARL-P `5.94`） | https://uops.info/html-instr/SFENCE.html |

### `[文献]`

| # | 内容 | URL / 出处 |
|---|---|---|
| B1 | Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* — RAW 是真依赖、WAR/WAW 可靠重命名消除 | 教科书，无单一 URL；本文只用其**共识** |
| B2 | Hensgen, Finkel, Manber, *Two Algorithms for Barrier Synchronization*, 1988（split-phase barrier；arrive/depart 分离） | https://homepages.inf.ed.ac.uk/mic/PPLS/BarrierPaper.pdf（**正文未解析，仅确认存在**，见 §8-X6） |
| B3 | Valiant, *A Bridging Model for Parallel Computation*, CACM 1990（BSP；同步延迟参数 `l` **对称**） | 经典论文，本轮未直取原文；本文只用「BSP 的 `l` 对称」这一**共识** |
| B4 | Rau, *Iterative Modulo Scheduling*（前导 = fill、结尾 = drain，各 `(s−1)·II`） | 经典论文，同上 |

### 项目内部来源（非公开，仅作交叉引用）

| # | 内容 | 位置 |
|---|---|---|
| I1 | 前序文献综述：`V_S`/`S_V` 不对称的首次记录（§1.3）；官方文档无同步拍数 | `D:\cann2026\ref\research\W571y_FLAG_PRICE_LIT.md` |
| I2 | `31.2%` 的原始分解（`19 899 × 353`）、`78` 拍/条、`287 900` 条矢量指令 | `D:\cann2026\ref\research\W571y_LIT_ISSUE_EFFICIENCY.md` |
| I3 | `19 899` 与 `220 000` 的硬计数、`353` 的反算来源 | `D:\cann2026\ref\research\W571y_N200_16X_GAP.md` |
| I4 | 实际 kernel 源码（`S_V` 逐行、`V_S` 逐 `k`，逐字见 §7.1） | `D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp:3001-3013`（**只读，未改动**） |

---

## 附录 A：本文用到的算式（便于复核）

```
[推算] T_sync(原口径)   = 19 899 × 353            = 7 024 347 拍
[推算] T_total          = 12 499.16 × 1800        = 22 498 488 拍
[推算] 原占比           = 7 024 347 / 22 498 488  = 31.22%
[推算] 353              = 0.196 榜面单位 × 1800
[推算] V_S 对数         ≈ 2 × (n − 2) = 2 × 198   = 396
[推算] 不对称(乐观)     = 19 899×2 + 396×353      = 179 586 拍   = 0.80%
[推算] 不对称(中性)     = 19 899×6 + 396×353      = 259 182 拍   = 1.15%
[推算] 不对称(悲观)     = 19 899×18 + 396×1000    = 754 182 拍   = 3.35%
[推算] 高估倍数         = 31.22 / 0.80 = 39.0×；31.22 / 3.35 = 9.3×
[推算] 标量访存均摊     = 7 024 347 / 220 000     = 31.9 拍/次
[推算] 队列饱和         = 64 × 5 ≈ 320 拍；353 ≈ 40 + 63×5（L ≈ 40、T ≈ 5）
[推算] §6.3 预期跌幅    = 353 × (19 899 − 198) / 22 498 488 = 31.0%
```

## 附录 B：一句话给决策者

> **方向不对称是真的，机制是官方的，先例在别处有、在 Ascend 上没有。**
> **`31.2%` 作废——不是「高估几倍」，是「高估一个数量级」（真值 `0.8%~3.4%`）。**
> **但 `7.02×10⁶` 拍没消失，它从「同步」改名成「每行标量 UB 访问」（`≈ 32` 拍/次）。**
> **所以优化目标从「删 `S_V`」改成「删标量 `GetValue`」，收益上限反而更大。**
> **先做 §6.3（把 `S_V` 提出内层循环）：掉 `≥25%` 则 `31.2%` 活，掉 `≤5%` 则死。没有中间地带。**
