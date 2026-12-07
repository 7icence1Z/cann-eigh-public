# W571 — Ascend 910B/A2 上 40 个 AIV 的同步与任务编排

> 只做检索：官方文档、官方源码、官方样例、官方数值库。**未实现、未编译、未跑任何测试**。
> 标注口径：**【官方文档】/【官方源码】/【官方样例】/【实测·既有】** = 有出处；**【推断】** = 我基于出处的推理，未验证；**【未证实】** = 检索不到，必须实测。

---

## 结论摘要（6 行）

1. **`SyncAll` 有两个完全不同的实现**：无参的 `SyncAll<true>()` 是 **2 条硬件指令**（`ffts_cross_core_sync`+`wait_flag_dev`，占 flagId=14）；三参的 `SyncAll<true>(gm,ub,usedCores)` 是**每轮 1280 B GM 轮询 + 2 组流水 flag**的软件栅栏。我们过去所有"23~33 µs"都来自 **MIX 三段式**（AIC 等 AIV → 20 个 AIC 互等 → AIV 等 AIC），**纯 AIV 单段硬件屏障从未被测过**。
2. **最重要的发现**：模式 0 的硬件全 AIV 屏障**不需要 AIC**。官方 `KERNEL_TASK_TYPE_MIX_AIV_1_0`（= `__mix__(0,1)`）明文"**仅会启动 AI Core 上的 Vector 核**"且"带有硬同步"。⇒ 我们能拿到硬件全核屏障而**不付 +45~75 µs 的 MIX 税**。`__vector__`（`KERNEL_TYPE_AIV_ONLY`）则**根本用不了**任何模式 0/1/2——硬件不开启调度模块。
3. 最便宜的全 AIV 屏障 = `CrossCoreSetFlag<0x0, PIPE_MTE3>(flagId)` + `CrossCoreWaitFlag(flagId)`，**2 条指令、零 GM 流量**；CATLASS 第一方把它封成 `CrossCoreBarrier<0x0,PIPE_MTE3>()`。`SyncAll<true>()` 就是它的一个包装（多一个 `PipeBarrier`、固定 flagId=14）。
4. **n=256 的最少同步次数 = 面板数 P = ⌈n/b⌉，且每面板 1 次即可（不是 2 次）**：因为"把 V_p 应用到自己的列"由**列属主自己做**，属主算下一个面板时只依赖自己的程序序 + V_p 的可见性。下界证明见 §4。
5. **推荐：b=32 ⇒ P=8 次屏障**（正好压在"≤8 次/矩阵"预算内），单次若 ≤1 µs 则总同步 8 µs、全矩阵约 35 µs；若单次真是 23 µs 则 8 次=184 µs、全矩阵约 210 µs（此时应改 b=64 ⇒ P=4）。**先测 L，再定 b**——这一个数字决定 5 倍性能。
6. **零屏障在 n=256 上不成立**（§5 给出证明）：要么至少每面板 1 次同步，要么放弃列并行（冗余复制的代价是 40 倍算力 + 全矩阵副本 256 KB > 192 KB UB）。

---

## §0 前提、口径与本文用到的常数

| 量 | 值 | 来源 |
|---|---|---|
| 硬件 | Atlas A2 / 910B，CANN 9.0.0，NPU 架构版本号 **2201** | 【官方源码】`dav_c220/kernel_operator_sync_impl.h` 的分支选择 |
| AIV 数 | 40 | 任务前提 |
| UB | 192 KB（`TOTAL_UB_SIZE`） | 【官方源码】`kernel_utils_constants.h` |
| `DEFAULT_BLK_NUM` | **8**（int32）= 一个同步槽 = **32 B** | 【官方源码】同上 |
| `ONE_BLK_SIZE` | 32 B | 【官方源码】同上 |
| 硬件同步 flagId 数 | 每核 16 个（0–15），计数器范围 0–15 | 【官方文档】`CrossCoreSetFlag(ISASI)` 约束说明 |
| 单次跨核同步代价 | **L，未知**（唯一实测是 MIX 三段式 23~33 µs，弱差分） | 【实测·既有】见 §1.4 |

**贯穿全文的符号**：`n=256`，面板宽 `b`，面板数 `P=⌈n/b⌉`，单核有效 f32 吞吐 `v`【假设 100 GFLOP/s，由既有笔记"1 TFLOP/s ÷ 10 核"反推，**未证实**】，单次同步代价 `L`。

---

## §1 软件 `SyncAll` 的真实代价

### 1.1 事实：三参版与无参版是两套实现

【官方文档】`SyncAll` 页（<https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html>）把原型分成三类：

```cpp
// 软同步（三参）
template <bool isAIVOnly = true>
__aicore__ inline void SyncAll(const GlobalTensor<int32_t>& gmWorkspace,
                               const LocalTensor<int32_t>& ubWorkspace,
                               const int32_t usedCores = 0);
// 硬同步（无参，A2 只支持"不支持 config 指定流水"这一种）
template <bool isAIVOnly = true>
__aicore__ inline void SyncAll();
```

功能说明原文：软件同步"每一个 AIV 都向全局内存对应位置写入信号值 1，接着每一个 AIV 都持续轮询全局内存中所有 AIV 对应的信号值，直到所有 AIV 核对应的信号值都变为 1"。

【官方源码】`impl/basic_api/kernel_operator_block_sync_intf_impl.h` 把两者分派到 `SoftSyncAllImpl(...)` 和 `SyncAllImpl()`，后者在 2201 上落到 `dav_c220/kernel_operator_sync_impl.h`。

### 1.2 事实：`SoftSyncAllImpl` 的逐行实现（轮询粒度 / backoff / DCCI）

【官方源码】`https://raw.gitcode.com/cann/asc-devkit/raw/master/impl/basic_api/dav_c220/kernel_operator_sync_impl.h`

```cpp
template <__aicore__ inline void SoftSyncAllImpl(__gm__ int32_t* gmWorkspaceAddr,
                                                 __ubuf__ int32_t* ubWorkspaceAddr,
                                                 const int usedCores)
{
    if ASCEND_IS_AIC { return; }                       // ← 软同步对 AIC 直接返回
    __sync_all_stub(usedCores, isAIVOnly);
    PipeBarrier();
    int32_t totalBlocks = isAIVOnly ? GetBlockNum() : (GetTaskRationImpl() * GetBlockNum());
    totalBlocks = usedCores != 0 ? usedCores : totalBlocks;
    int32_t blockIdx = isAIVOnly ? get_block_idx() : GetBlockIdxImpl();

    __gm__   int32_t* localSyncGM = gmWorkspaceAddr + (blockIdx * DEFAULT_BLK_NUM); // 每核独占 32B
    __ubuf__ int32_t* localUbAddr  = ubWorkspaceAddr + (blockIdx * DEFAULT_BLK_NUM);

    // ① 读自己的槽 → +1 → 写回（entry：1 次 GM 读 + 1 次 GM 写）
    copy_gm_to_ubuf(localUbAddr, localSyncGM, 0, 1, 1, 0, 0);
    SetFlag(MTE2_S); WaitFlag(MTE2_S);
    int32_t curValue = *(localUbAddr) + 1;
    *(localUbAddr) = curValue;
    SetFlag(S_MTE3); WaitFlag(S_MTE3);
    copy_ubuf_to_gm(localSyncGM, localUbAddr, 0, 1, 1, 0, 0);
    SetFlag(MTE3_MTE2); WaitFlag(MTE3_MTE2);

    int32_t blockLen = totalBlockCount / GetC0Count(sizeof(int32_t)); // = (8*totalBlocks)/8
    int32_t count = 0;
    while (true) {                                      // ② 紧循环，无 backoff
        copy_gm_to_ubuf(ubWorkspaceAddr, gmWorkspaceAddr, 0, 1, blockLen, 0, 0);
        SetFlag(MTE2_S); WaitFlag(MTE2_S);
        count = 0;
        for (int32_t i = 0; i < totalBlocks; i++) {
            count += *(ubWorkspaceAddr + i * ONE_BLK_FLOAT_NUM);   // 40 次标量读+加
        }
        SetFlag(S_TO_MTE2); WaitFlag(S_TO_MTE2);
        if (count >= totalBlocks * curValue) { break; }
    }
}
```

**四条硬结论（都能从上面源码直接读出）：**

1. **轮询粒度 = 一次性搬 `totalBlocks × 32 B`**。40 核时 = **1280 B / 轮**（20 条 64 B cacheline），不是"一个 int32"。
2. **完全没有 backoff**：`while(true)` 紧循环，无 `sleep` / 无 `delay` / 无指数退避 / 无让核。
3. **`DataCacheCleanAndInvalid` 不在里面，而且不需要**：全程走 `copy_gm_to_ubuf`/`copy_ubuf_to_gm`（MTE2/MTE3 DMA），不碰标量 DCache。**这条很重要**：自己手写"标量 `GetValue` 自旋"才会踩 DCache 陈旧，官方这条路是用 DMA 绕开的。
4. **写不抢同一 cacheline，读才是热点**：每个核的槽位是 `blockIdx * DEFAULT_BLK_NUM`（= 8 个 int32 = 32 B），**写互不重叠**；但**每个核每轮都要读全部 40 个槽（1280 B）**，40 核 × 1280 B = 50 KB/轮的同一段地址 → 热行广播读。

### 1.3 含义：单次代价的物理地板与判据

- **物理地板**：一次软栅栏至少 **3 个 GM 往返**（entry 读 + entry 写 + 至少 1 轮轮询读）。按 GM/L2 单次往返 0.2–0.4 µs 估，**地板 ≈ 0.6–1.2 µs**，且**与偏斜无关地存在**。
- **单轮成本** ≈ 1280 B DMA + `SetFlag/WaitFlag(MTE2_S)` + 40 次标量求和 + `SetFlag/WaitFlag(S_TO_MTE2)` ≈ **0.35–0.7 µs/轮**【推断】。
- **总代价 ≈ 轮数 × 单轮**，轮数正比于核间偏斜。40 核时偏斜大 ⇒ 数十轮 ⇒ **5–30 µs 量级是自洽的**【推断】。
- **判据（给工程用）**：
  - 若实测单次 **< 1.5 µs** ⇒ 说明偏斜很小、轮询很快，软栅栏可用；
  - 若实测 **> 5 µs** ⇒ 几乎全部成本在"等最慢的核"（偏斜），此时**换同步原语没用，要改负载均衡或降低同步次数**；
  - 若 **> 20 µs** ⇒ 与既有 MIX 三段式实测同量级，应判定为"每核都要跑完整轮询 + 长偏斜"，必须把次数压到 ≤8。

> ⚠️ **cacheline 之争的真相**：A2 的 GM 读经 L2、没有 CPU 那种 MESI 式 cacheline 所有权翻转，所以"40 核抢同一 cacheline 导致乒乓"这个 CPU 直觉**不成立**；真实瓶颈是 **①每轮固定 1280 B 的 DMA 描述符 + 传输开销，②每轮 2 组流水 flag 的串行化，③40 次标量求和**。这三项都是"每轮固定成本"，与读多少核无关 ⇒ **减少轮数比减少读量重要**。

### 1.4 事实：我们唯一的实测值其实是"MIX 三段式"

【实测·既有】`work\w549\HANDSHAKE_LATENCY.md` 的 M3 条：唯一有真机读数的同步量是**满核 `SyncAll()`（MIX 形态，40 AIV + 20 AIC）**，同一 n 两格做 K=1 vs K=8 差分，得 `L ≈ 23 µs`（n=16 格）、`≈ 33 µs`（n=50 格）；n=15/200/256 三格差分为**负**（纯噪声）。同一文档 M5 条指出流传的"25~35 µs（上界 90）"**不是测出来的点估计**。

而【官方文档】明写 MIX 形态的硬同步是**三段串联**："首先完成单个 AI Core 内，AIC 与所有 AIV 同步（AIC 等 AIV）；接着完成多个 AI Core 间，所有 AIC 的同步；最后完成单个 AI Core 内，所有 AIV 与 AIC 同步（AIV 等 AIC）"。

### 1.5 含义 / 动作项（§1）

- **含义**：**23~33 µs 是"60 个核、3 段串联"的价格，不是"40 个 AIV、1 段"的价格。** 把它当成纯 AIV 屏障的代价是**高估**，且高估幅度未知（结构上纯 AIV 只走三段中的"模式 0 全 AIV"一段）。
- **动作项 A1（最高价值）**：在 `KERNEL_TASK_TYPE_MIX_AIV_1_0` 下，用**背靠背**（中间不插计算）的 `SyncAll<true>()` 循环 K=1/8/64 做差分，取多次运行的**最小值**，得到纯 AIV 硬件屏障的 L。**这是全项目性价比最高的一次实验**（见 §7 的敏感度表：L 从 23 µs 降到 1 µs，全矩阵从 210 µs 降到 35 µs）。
- **动作项 A2**：同法测三参软件版 `SyncAll<true>(gm,ub,40)`，得到"软件 vs 硬件"的比值，用来验证 §1.3 的"≥3 个 GM 往返"地板模型。
- **动作项 A3**：**永远不要**在计时窗口里把"屏障"和"负载偏斜"混在一起——既有 M3 的差分法（K=1 vs K=8）已经在做这件事，但 n=15/200/256 三格出现负值说明信噪比不够，需要 K=64 以上的跨度。

---

## §2 有没有比 GM 轮询更快的全核屏障？

逐个查官方文档 + 官方源码后的完整清单。**"纯 AIV kernel"分两种，必须分清**：
- `__vector__` = `KERNEL_TYPE_AIV_ONLY`：**硬件不开启调度模块** ⇒ 所有 `CrossCoreSetFlag/WaitFlag`、所有 `SyncAll` 硬件版**都不可用**；
- `__mix__(0,1)` = `KERNEL_TYPE_MIX_AIV_1_0`：**仍然只启动 Vector 核**（没有 AIC），但**开启调度模块** ⇒ 硬件屏障可用。

### 2.1 可用性总表

| # | 原语 | 在 `__vector__` | 在 `__mix__(0,1)` | 单次代价 | 关键限制 |
|---|---|---|---|---|---|
| 1 | `SyncAll<true>()`（硬件） | ❌ 不可用 | ✅ | **未实测**；MIX 三段式 23~33 µs，纯 AIV 单段【推断】为其 1/2~1/3 | flagId=14；需 batchmode |
| 2 | `SyncAll<true>(gm,ub,usedCores)`（软件） | ✅ | ✅ | 未实测；≥3 个 GM 往返 + 轮数×单轮 | gm ≥ `N*32 B` 且**必须清零**；子集只能是 blockIdx 前缀 |
| 3 | `CrossCoreSetFlag<0,PIPE_*>/CrossCoreWaitFlag<0>` | ❌ | ✅ **首选** | 2 条指令、零 GM；与 #1 同一硬件通路 | flagId 0–15，避开 14（SyncAll 占用） |
| 4 | `CrossCoreSetFlag<1>/<2>` | ❌ | 模式 2 需 `__mix__(1,1)`/`(1,2)` ⇒ **必须拉起 AIC** | L≈0.3–2 µs【未证实】+ MIX 税 +45~75 µs【实测】 | 见 §3 |
| 5 | `IBSet/IBWait` | ✅ | ✅ | 点对点；每轮 32 B DMA + 2 组 flag | 只能 1 生产者→1 消费者；gm 必须清零；空间公式见官方 |
| 6 | `InitDetermineComputeWorkspace`/`NotifyNextBlock`/`WaitPreBlock` | ✅ | ✅ | GM 链式 | **强制严格 blockIdx 升序** ⇒ 等价串行化 |
| 7 | `BlockSync::MakeBarrier(groupID, arriveNum)` | ❌ | ❌ | — | **A2 上根本编译不进去**（见 2.3） |
| 8 | 标量原子（CAS 自旋锁） | ❌ | ❌ | — | **A2 无标量原子**（`AtomicAdd/Cas/Exch` 官方产品表"不支持"） |
| 9 | `SetAtomicAdd`（DMA 原子加）+ 轮询 | ✅ | ✅ | 1 次 DMA 原子加 | 只能"加"，不能读改写 ⇒ 可做**单调计数**，做不了可复用锁 |

### 2.2 事实：`SyncAll<true>()` 硬件版就是"2 条指令"

【官方源码】`dav_c220/kernel_operator_sync_impl.h`：

```cpp
template <bool isAIVOnly>
__aicore__ inline void SyncAllImpl()
{
    if ASCEND_IS_AIC {
        if constexpr (!isAIVOnly) { /* AIC 侧：等 AIV，再等全部 AIC */ }
        return;
    }
    if constexpr (isAIVOnly) {
        PipeBarrier();
        ffts_cross_core_sync(PIPE_MTE3, GetffstMsg(0x0, SYNC_AIV_ONLY_ALL)); // mode 0, flagId=14
        wait_flag_dev(SYNC_AIV_ONLY_ALL);
        return;
    }
    /* isAIVOnly=false：三段式（AIC 等 AIV → AIC 全核 → AIV 等 AIC） */
}
```

`GetffstMsg(mode, flagId)` 的位域在【官方源码】`kernel_operator_common_intf_impl.h`：
`0x1 + ((mode&0x3)<<4) + ((flagId&0xf)<<8)`。

**⇒ 纯 AIV 硬件屏障 = `ffts_cross_core_sync` 1 条 + `wait_flag_dev` 1 条。零 GM、零 workspace、零 DCCI。**

### 2.3 事实：`BlockSync::MakeBarrier` 在 A2 上是空的

【官方源码】`impl/basic_api/kernel_operator_block_sync_intf_impl.h` 末尾：

```cpp
namespace BlockSync {
template <__aicore__ inline void MakeBarrier(uint8_t groupID, uint16_t arriveNum) {
#if ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202)) && !defined(ASCENDC_CPU_DEBUG)
    MakeBarrierImpl(groupID, arriveNum);
#endif
}
}
```

**⇒ 唯一一个"任意 arriveNum 的组屏障"只在 9201/9202（950 系）存在；2201（910B）上它是空函数。** 这直接判死了"任意 10 个核自成一组"的想法——与官方文档"子集只能按 blockIdx 前缀指定"互为印证。

### 2.4 事实：CATLASS 的第一方封装与 15 次反向深度

【官方源码】`catlass/include/catlass/arch/cross_core_sync.hpp`（华为官方 Cube 模板库）：

```cpp
// A certain cross core flag can be continuously set up to 15 times without waiting. ...
// if the core performing the set operation runs faster, it may result in the flag being set
// more than 15 times consecutively, leading to a system freeze. To prevent such a freeze,
// we need to wait for the waiting cores to perform a reverse synchronization operation after
// executing the set operation MAX_REVERSE_DEPTH times.
constexpr uint32_t MAX_REVERSE_DEPTH = 15;
constexpr FlagID AIV_INTER_BLOCK_BARRIER    = 8;
constexpr FlagID AIC_INTER_BLOCK_BARRIER    = 9;
constexpr FlagID AIV_INTER_SUBBLOCK_BARRIER = 10;
constexpr FlagID FFTS_MAX_FLAG              = 7;

template <uint8_t MODE, pipe_t PIPE>
CATLASS_DEVICE void CrossCoreBarrier() {
    constexpr FlagID flagId = BarrierFlag<MODE, g_coreType>::ID;
    AscendC::CrossCoreSetFlag<MODE, PIPE>(flagId);
    AscendC::CrossCoreWaitFlag(flagId);
}
```

**三条可直接落地的信息：**
1. **全 AIV 硬件屏障的规范写法 = `CrossCoreSetFlag<0x0, PIPE_MTE3>(8)` + `CrossCoreWaitFlag(8)`**（`CrossCoreBarrier<0x0,PIPE_MTE3>()`），flagId=8。这正是 `SyncAll<true>()` 的展开形态。
2. **单向同步超过 15 次会挂死**：如果生产核跑得比消费核快，同一个 flag 连续 set 超过 15 次 ⇒ 计数器溢出 ⇒ 系统冻结。CATLASS 的解法是**每 15 次插入一次反向同步**（`CrossCoreSetFlagWithReverse` / `CrossCoreWaitFlagWithReverse`）。**这对"流水化、把同步推迟"的设计是硬约束。**
3. **flagId 占位约定**：CATLASS 用 8/9/10 做三种屏障、0–7 留给 FFTS。加上 `SyncAll` 占 14、`isAIVOnly=false` 占 11/12/13 ⇒ 我们自用的 flagId 应取 **0–7**。

### 2.5 含义 / 动作项（§2）

- **含义**：**存在一个比 GM 轮询快一个数量级以上的全核屏障，而且不需要 AIC。** 它不是"新原语"，而是把 `SyncAll<true>()` 拆开、换掉 flagId、去掉那一个 `PipeBarrier`。
- **动作项 B1**：把 kernel 从 `__global__ __vector__` 改为 `__global__ __mix__(0, 1)`，host 侧加 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)`，然后测 `SyncAll<true>()`。**这一步同时验证"零 MIX 税"和"硬件屏障可用"两件事。**
- **动作项 B2**：手写 `CrossCoreSetFlag<0x0,PIPE_MTE3>(0)` + `CrossCoreWaitFlag(0)` 替代 `SyncAll<true>()`，与 B1 对比。差别只有 1 个 `PipeBarrier` 和 flagId，用来确认 `PipeBarrier` 是否可省。
- **动作项 B3**：`__mix__(0,1)` 下 **workspace 不能设 0**——官方 `set_Kernel_type` 页明文"当纯 cube 或者纯 vec 算子强制设定核函数类型为 MIX 类型时，workspace 的大小不能设置为 0，需要设置一个大于 0 的值（比如 16、32 等）"。忘了这条会直接失败。
- **动作项 B4**：若 B1 测出 L 仍 > 5 µs，退路是 **b=64 ⇒ P=4**（§7），而不是换原语。

---

## §3 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 的模式 0/1/2

### 3.1 事实：每个模式的精确语义（【官方文档】）

`CrossCoreSetFlag(ISASI)` 页原文：

- **模式 0**：AI Core 核间的同步控制。对于 AIC 场景，同步所有的 AIC 核……**对于 AIV 场景，同步所有的 AIV 核**，直到所有的 AIV 核都执行到 `CrossCoreSetFlag` 时，`CrossCoreWaitFlag` 后续的指令才会执行。
- **模式 1**：AI Core 内部，AIV 核之间的同步控制。（即同一 AI Core 内的 AIV 之间）
- **模式 2**：AI Core 内部，AIC 与所有 AIV 之间的同步控制。AIC 执行 `CrossCoreSetFlag` 后，两个 AIV 上 `CrossCoreWaitFlag` 后续指令才继续；两个 AIV 都执行 `CrossCoreSetFlag` 后，AIC 上 `CrossCoreWaitFlag` 后续指令才能执行。
- **模式 4**：AI Core 内部，AIC 与单个 AIV 之间（**仅 950 系，A2 不支持**）。

**⇒ 模式 0 就是"全 AIV 的 rendezvous"**，这正是我们要的东西。**这也纠正一个流传的误解**：模式 0 **不是**"同一物理簇内可见的同步"，官方样例的 SCENARIO_NUM=0 就写明是"**纯 Vector 计算场景（16 个 AIV）mode0（AIV 全核同步）**"。

### 3.2 事实：模式 2 是否必须 MIX —— 是，必须拉起 AIC

【官方文档】`CrossCoreSetFlag(ISASI)` 约束说明，表 3"模式与支持的核函数类型配置"（逐字）：

| 模式 | 支持的函数执行空间限定符 | 支持的核函数类型 |
|---|---|---|
| **0** | `__mix__(0,1)`、`__mix__(1,0)`、`__mix__(1,1)`、`__mix__(1,2)` | `KERNEL_TYPE_MIX_AIV_1_0`、`KERNEL_TYPE_MIX_AIC_1_0`、`KERNEL_TYPE_MIX_AIC_1_1`、`KERNEL_TYPE_MIX_AIC_1_2` |
| 1 | `__mix__(1,1)`、`__mix__(1,2)` | `KERNEL_TYPE_MIX_AIC_1_1`、`KERNEL_TYPE_MIX_AIC_1_2` |
| **2** | `__mix__(1,1)`、`__mix__(1,2)` | `KERNEL_TYPE_MIX_AIC_1_1`、`KERNEL_TYPE_MIX_AIC_1_2` |
| 4 | `__mix__(1,2)` | `KERNEL_TYPE_MIX_AIC_1_2` |

同一页的因果说明（逐字）：

> 由于当核函数（Kernel）类型为 `KERNEL_TYPE_AIC_ONLY` 或 `KERNEL_TYPE_AIV_ONLY` 时，**硬件不会开启调度模块**，也就无法正常进行核间同步。

**⇒ 三条判定：**
1. **模式 2 必须 `__mix__(1,1)` 或 `__mix__(1,2)`** ⇒ **必然启动 AIC** ⇒ **必然付 MIX 税（既有实测 +45~75 µs）**。纯 vector kernel 里**不可能**用模式 2。
2. **纯 vector kernel（`__vector__` / `KERNEL_TYPE_AIV_ONLY`）里，模式 0/1/2 全部不可用**（调度模块不开）。
3. **但 `__mix__(0,1)` 里模式 0 可用，且它只启动 Vector 核**（§3.3）。

### 3.3 事实：`KERNEL_TYPE_MIX_AIV_1_0` 只启动 Vector 核

【官方文档】`set_Kernel_type` 页，表 2 取值说明逐字：

> **`KERNEL_TYPE_MIX_AIV_1_0`**：AIC、AIV 混合场景下，使用了多核控制相关指令时，设置核函数（Kernel）的类型为 MIX AIV:AIC 1:0（**带有硬同步**），**算子执行时仅会启动 AI Core 上的 Vector 核**，比如用户在 host 侧设置 numBlocks 为 10，则会启动 10 个 Vector 核。

对比 `KERNEL_TYPE_MIX_AIC_1_1` / `_1_2`：前者"会同时启动 Cube 核和 Vector 核"，后者"10 个 Cube 核和 20 个 Vector 核"。**MIX 税来自"多启动了 AIC 且它们空转"，而 `_AIV_1_0` 一个 AIC 都不启动。**

`inter_core_sync_overview` 表 1 也确认：`__mix__(0, 1)` ⇒ `KERNEL_TYPE_MIX_AIV_1_0` ⇒ "**AIV 为 block，无 subblock**"。

### 3.4 事实：flagId 与计数器的硬约束（【官方文档】）

- 模式 0/1/2：每核 16 个 flagId（0–15），**超范围截取低 4 bit**（flagId=17 ⇒ 1，静默别名）。
- 每个 flagId 一个计数器，**范围 0–15**。"如果调用 `CrossCoreSetFlag` 的次数超过 15 次，计数器的值超出该范围，则会**异常报错，中断流程**。"
- **一个核连续发出的 `CrossCoreSetFlag`，硬件不保证执行顺序**（`<0,PIPE_V>(0)` 后接 `<0,PIPE_V>(1)`，可能 1 先执行）。
- 模式 0 建议开 batchmode（`__schedmode__(mode)` 直调 / `TilingContext::SetScheduleMode`），否则多流并发下可能死锁。
- A2 上 `CrossCoreWaitFlag` 的 `pipe` 模板参数**不生效**，"无论 `pipe` 取值为何，`CrossCoreWaitFlag` 都会阻塞**全部流水**的后续指令"；`modeId` 也不作为硬件指令输入。

### 3.5 含义 / 动作项（§3）

- **含义**：我们要的"纯 AIV + 全核 rendezvous"**有且只有一条路**——`__mix__(0,1)` + 模式 0。这条路**不带 AIC**，所以**不该付 MIX 税**（【推断】，需 B1 实测确认）。
- **动作项 C1**：`__mix__(0,1)` 下自用 flagId 取 **0–7**（避开 CATLASS 的 8/9/10 与 `SyncAll` 的 14，以及 `isAIVOnly=false` 的 11/12/13）。
- **动作项 C2**：**每次 Set 必须有配对的 Wait**，绝不允许同一 flagId 上有 >15 个未消费的 Set。若要流水化，按 CATLASS 的 `MAX_REVERSE_DEPTH=15` 插反向同步，或改用"单调 epoch 计数"（§2.1 #9，没有 15 次上限）。
- **动作项 C3**：因为 `CrossCoreWaitFlag` 在 A2 上阻塞**全部流水**，**屏障后面紧跟的第一条指令的流水会被整体拖住**——所以屏障要放在"确实没有可并行工作"的位置；有可并行工作时用"延迟 k 面板"把 Wait 后移（§4.4）。
- **动作项 C4（风险）**：官方样例 `sync_all.asc` 用的是 `__global__ __vector__` + 无参 `SyncAll()`，且**完全没有写 `KERNEL_TASK_TYPE`**，与文档"必须 `__mix__(0,1)`"矛盾（既有笔记 `ascendc_multicore.md:22` 已记录该矛盾）。**必须实测判定：`__vector__` 下无参 `SyncAll()` 是①静默降级为软同步、②编译失败、还是③直调工程另有一套默认值。** 在此之前，**一律按文档走 `__mix__(0,1)`**。

---

## §4 "最少同步次数"的理论下界

### 4.1 事实：问题的数据依赖（算法结构）

分块三对角化（blocked Householder / WY），面板 p 覆盖列 `J_p = [pb, pb+b-1]`：

```
S1(p) 分解：对 j ∈ J_p 依次算反射子 v_j, τ_j ← 需要 A[j+1:, j] 已被 v_0..v_{j-1} 更新过
S2(p) 成形：V_p (n×b), T_p (b×b)
S3(p) 尾部更新：A[:, J_p+b : n] -= V_p T_p V_pᵀ[:, J_p+b:]
```

**硬依赖**：`S1(p+1)` 需要 `J_{p+1}` 的列已被 `S3(p)` 更新。这是**列方向上的严格递推**，无法用任何调度消除。

### 4.2 推导：每面板 1 次即可（不是 2 次）

设列按属主划分，**每个核只更新自己那几列**（这是"零屏障"设计的前提，也是自然选择）。那么：

- `S3(p)` 作用在 `J_{p+1}` 上的那部分，**由 `J_{p+1}` 的属主自己执行**（它拥有那些列）。
- `S1(p+1)` 由同一个属主执行。
- ⇒ **属主在算 `S1(p+1)` 之前，需要 `J_{p+1}` 已被 `S3(p)` 更新** —— 这是它**自己的程序序**，不需要任何跨核同步。
- ⇒ 属主唯一需要"等别人"的东西是 **`V_p` 和 `T_p` 的可见性**（它们由 `J_p` 的属主算出来）。

**结论：每个面板只需要 1 次跨核同步（发布 V_p/T_p），不是 2 次。** 第 2 次"所有核都更新完"的屏障是**多余的**——没有谁的下一步需要它。

⇒ **B_min = P = ⌈n/b⌉**。

> 对照：官方 `cheevj_tridiag_common.inc` 的 `PublishCommand` 用了**两次** `CommandBarrier`（"First barrier publishes the command, second acknowledges completion of the matching vector update on all 32 row slabs"）。那是因为它的 QL 旋转**必须**等全部行 slab 更新完才能算下一个旋转（旋转参数依赖整个三对角阵），属于**算法本身**要求全同步；而 Householder 面板不要求——**这是本方案能比官方实现少一半屏障的结构性原因**。

### 4.3 下界：为什么不可能少于 P

**命题**：若列被划分到 ≥2 个核，且每核只读写自己的列（不做全复制），则三对角化至少需要 `⌈n/b⌉` 次跨核同步（b = 单核一次能独立处理的最大连续列数）。

**证明（反证）**：
1. 取任意面板 p，其列属主为 `c_p`；取面板 p+1，属主 `c_{p+1}`。若对所有 p 都有 `c_p = c_{p+1}`，则只有一个核在算面板 ⇒ 无列并行（退化）。
2. 否则存在 p 使 `c_p ≠ c_{p+1}`。`S1(p+1)` 需要 `V_p`，而 `V_p` 由 `c_p` 从 `J_p` 的已更新值算出；`J_p` 只有 `c_p` 持有（前提：不做全复制）。
3. ⇒ `V_p` 必须从 `c_p` 传到 `c_{p+1}`（跨核数据流）。
4. 若全程无任何同步原语，则 `c_p` 的写与 `c_{p+1}` 的读之间**没有任何序关系**（A2 上跨核无隐式顺序、无缓存一致性协议保证），读可能看到未写/旧值 ⇒ 结果错误。
5. ⇒ 每对相邻面板之间至少 1 次同步 ⇒ 总数 ≥ P。∎

**"延迟 k 个面板"能不能减少次数？** 不能减少**次数**，只能**隐藏延迟**（见 4.4）。要真正减少 P，只有加大 b——而 b 被 UB 容量卡住（§7.3）。

### 4.4 流水：把 Wait 与计算重叠

依赖是硬的，但**"写回 + 屏障"可以推迟到真正需要时**。具体做法（既有官方实现里已有同构）：

- **lag-1 双缓冲**：算完 `V_p` 立刻 `SetFlag`（发布），但**不马上 Wait**；先去把 `V_{p-1}` 应用到自己的列（这批数据早已可见），等这批活干完再 Wait `V_p`。
- 官方 `cheevj_kernel.cpp` 的 `pairOrdinal & 1`（panel 双缓冲槽位）就是这个思路的实例。
- **效果**：只要"一层面板的尾部更新计算量 > L"，L 就被完全隐藏。以 b=32、v=100 GFLOP/s 计，一层尾部更新 ≈ `2·n·b·(n-pb)` flops ≈ 2~4 MFLOP/40 核 ≈ 0.5~1 µs/核 —— **这正好和 L 同量级**，所以 lag-1 只能隐藏 L ≲ 1 µs 的情况。**L 更大时必须靠加大 b。**
- ⚠️ **约束**：lag-k 意味着 k 个 `SetFlag` 未配对 ⇒ 撞上 §3.4 的"15 次"上限。k ≤ 15，且建议 k ≤ 2。

### 4.5 动作项（§4）

- **动作项 D1**：按"**每面板 1 次**"设计，不要照抄官方的双屏障。
- **动作项 D2**：b=32 ⇒ P=8，正好落在"≤8 次/矩阵"预算内。若 L 实测 >5 µs，改 b=64 ⇒ P=4。
- **动作项 D3**：用 lag-1 把 Wait 后移到"自己的尾部更新之后"，但**不要** lag ≥ 2（收益小、撞 15 次上限）。

---

## §5 无屏障方案的可行性（严格检查）

### 5.1 逐条检查数据依赖

问题重述：n=256 整矩阵 256 KB > 192 KB UB，装不下；能否"每核只读写自己的 GM 列区、面板每核冗余计算"从而**零屏障**？

逐条查：

| 需要的数据 | 谁写的 | 零屏障下能否自给 |
|---|---|---|
| 自己那几列的已更新值 | **自己**（`S3(q)` 中属于自己列的部分） | ✅ 程序序保证 |
| `V_q, T_q`（q < p） | `J_q` 的属主 | ❌ **必须跨核拿到** |
| 面板 p 的列 `J_p` 的已更新值 | `J_p` 属主（= 自己，若自己是属主） | ✅ |
| 若"每核冗余算面板"：`J_p` 的已更新值 | `J_p` 属主**只有一个人** | ❌ 其他核的副本是旧的 |

### 5.2 结论：零屏障在 n=256 上不成立

**唯一能让"冗余算面板"成立的补丁是：每个核维护一份 `J_p` 的私有副本，并自己把 `V_0..V_{p-1}` 全部应用上去。** 逐条算代价：

- 副本大小：`n × b` 浮点。b=16 时 16 KB，b=32 时 32 KB —— **单面板副本装得下**。
- 但要让副本"跟上"，每核必须对**每一个未来面板**应用**所有历史反射子**：`Σ_p 2n b²·p ≈ n b² P²` flops。b=16、P=16 时 ≈ `256·256·256 = 16.8 MFLOP/核`，**约 168 µs/核**（v=100 GFLOP/s）——**比 16 次 ×23 µs = 368 µs 好，但比 16 次 ×1 µs = 16 µs 差一个数量级**。
- 或者：全复制整个尾矩阵 ⇒ `n² × 4 B = 256 KB > 192 KB UB` ⇒ **装不下**（n=200 时 160 KB 勉强，但加上 V/T/scratch 也超）；且每核做 40 倍工作 ⇒ 40×224 µs。
- 或者：每核维护"滚动窗口 W 个面板的副本" ⇒ 每个新面板要补 `O(W)` 次历史反射子应用 ⇒ 总额外 `O(n b² P W)`，仍是数量级以上的冗余。

**⇒ 判定：**
1. **零屏障在 n=256、40 AIV 上不可行**（UB 装不下全副本；滚动副本的冗余算力超过省下的同步成本）。
2. **`≥ P` 次同步是硬下界**（§4.3 已证）。
3. 因此**"零屏障"只能用在没有列方向递推的阶段**（例如：最终的 Q 回代、正交化、逐列独立的子问题）。**三对角化的面板递推阶段必须付 P 次同步。**

### 5.3 但有一个比"屏障"更便宜的替代：单调 epoch 票据

既然下界是"每面板一次**发布-可见性**"，那就**不必用 rendezvous**。可用：

- **单写者单调计数器**：`J_p` 属主写完 `V_p,T_p`（MTE3）后，把 GM 上一个 `int32` 票据 `+1`（`SetAtomicAdd` 或普通写 + `PipeBarrier`）；其他核 `DataCopy` 32 B 轮询该票据直到 `≥ p+1`。
- **优点**：①轮询量 32 B 而非 1280 B（比软 `SyncAll` 少 40 倍）；②**没有 15 次上限**（单调，不会溢出）；③不需要"所有核都到齐"，是**前缀依赖**而非全栅栏——先到的核可以早走。
- **缺点/风险**：①必须保证 `V_p` 的可见性先于票据（生产侧 `MTE3→S` 序）；②消费侧必须用 **DMA 读**（`DataCopy` 到 UB 再 `GetValue`），**不能用标量 `GetValue` 直读 GM**（会命中陈旧 DCache）——这正是官方 `IBWait` 实现的做法（`copy_gm_to_ubuf` → `GetValue`）；③票据用 `SetAtomicAdd` 时，多核并发写同一地址的可见性需要额外验证【未证实】。
- **代价**：【推断】每轮 32 B DMA + 2 组 flag ≈ **0.15–0.4 µs/轮**，比软 `SyncAll` 的单轮便宜约 3–8 倍；总代价仍取决于偏斜。

> 这条路线（"票据"而非"屏障"）是 §7 表里的**方案 F**，也是"零屏障"在工程上最接近的合法形态：**没有 rendezvous，只有数据流上的 release/acquire**。

### 5.4 动作项（§5）

- **动作项 E1**：**放弃"完全零屏障"**，把目标定为"P 次最便宜的发布-可见性同步"。
- **动作项 E2**：实现顺序：先做 B1（硬件全 AIV 屏障，最稳），跑通再试 F（票据），用同一个 b=32 对比。
- **动作项 E3**：票据方案的**正确性检查单**：①生产侧 `V_p` 落 GM 后再涨票据；②消费侧只经 DMA 读票据；③票据初值 0、单调、不回绕；④`n` 个面板的票据用 `uint32` 不会溢出（P ≤ 8）。

---

## §6 官方大规模多核编排范式

### 6.1 事实：`cheevj` 的大 n 路径 —— 硬件同步地址 + 模式 2 面板往返

【官方源码】`src/cheevj/cheevj_kernel.cpp`：

```cpp
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
SetSyncBaseAddr((unsigned long)sync);          // ← 硬件同步地址
```

【官方源码】`src/cheevj/cheevj_host.cpp`：

```cpp
uint8_t* sync = nullptr;
CHEEVJ_CHECK_ACLRT(aclrtGetHardwareSyncAddr((void**)&sync), releaseDeviceBuffers());
cheevj_kernel_do(sync, d_A, d_W, d_info, workSpace, tilingDevice, numBlocks, stream);
```

⇒ **`aclrtGetHardwareSyncAddr` 是 host 侧取"硬件同步地址"，`SetSyncBaseAddr` 把它交给 kernel，之后 `CrossCoreSetFlag<0x2, PIPE_FIX>` 的 flag 就落在这块硬件同步内存里**，而不是普通 GM。这印证了任务前提里"官方 cheevj 用硬件同步地址而不是 `SyncAll`"。

**代价**：`KERNEL_TYPE_MIX_AIC_1_2` ⇒ **必然拉起 20 个 AIC** ⇒ **必然付 +45~75 µs MIX 税**（既有实测 M10）。**这条路我们不该走。**

### 6.2 事实：`cheevj` 的固定形状路径 —— 用 kernel 边界当屏障

【官方源码】同一文件，n=512/1024/2048 走 `cheevj_fixed_*_kernel<<<>>>` 串联：

```cpp
for (panelStart = 0; panelStart < n; panelStart += panelSize) {
    cheevj_fixed_prepare_kernel<<<>>>(...);   // KERNEL_TYPE_AIV_ONLY
    cheevj_fixed_panel_do(...);               // 分解当前面板
    cheevj_fixed_archive_kernel<<<>>>(...);   // KERNEL_TYPE_AIV_ONLY
    cheevj_fixed_build_update_kernel<<<>>>(...); // KERNEL_TYPE_AIC_ONLY
    cheevj_fixed_apply_update_kernel<<<>>>(...); // KERNEL_TYPE_AIV_ONLY
}
cheevj_fixed_finalize_do(...); cheevj_fixed_sturm_do(...); cheevj_fixed_vectors_do(...);
```

**⇒ 范式 A："面板循环 = kernel 循环"，同步次数 0（in-kernel barrier），代价是 kernel 启动/收尾开销 × 5P。** 对 n=256 而言这条路**不可用**（固定形状只覆盖 512/1024/2048，n=256 落到大 n MIX 路径），但**思想可借**：**把"必须全局对齐"的点搬到 kernel 边界，就不必在 kernel 内付屏障。**

### 6.3 事实：`cheevj` 的 AIV-only 阶段 —— 33 参与者 + 软件 `SyncAll` + 双屏障

【官方源码】`src/cheevj/kernel/cheevj_tridiag_vectors.hpp`：

```cpp
constexpr int CHEEVJ_TRIDIAG512_ROW_WORKERS  = 32;
constexpr int CHEEVJ_TRIDIAG512_ROWS_PER_WORKER = 16;   // 32×16 = 512 = n
constexpr int CHEEVJ_TRIDIAG512_PARTICIPANTS = ROW_WORKERS + 1;  // 32 worker + 1 controller
constexpr int CHEEVJ_TRIDIAG512_BARRIER_INTS = PARTICIPANTS * 8; // 33×8 int32 = 33×32 B
constexpr int CHEEVJ_TRIDIAG512_COMMAND_INTS = 32;
static_assert(... UB_BYTES <= 192 * 1024, "... exceeds 910B UB");
```

【官方源码】`cheevj_tridiag_common.inc` 的屏障本体：

```cpp
__aicore__ inline void CommandBarrier(const AscendC::LocalTensor &barrierLocal) {
    AscendC::PipeBarrier();
    AscendC::SyncAll(barrierGlobal, barrierLocal, Participants);   // 三参软同步，usedCores=33
    AscendC::PipeBarrier();
}
__aicore__ inline void PublishCommand(int32_t operation, int32_t index, float cosine, float sine,
                                      const AscendC::LocalTensor &barrierLocal) {
    StoreCommand(operation, index, cosine, sine);
    // First barrier publishes the command, second acknowledges completion
    // of the matching vector update on all 32 row slabs.
    CommandBarrier(barrierLocal);
    CommandBarrier(barrierLocal);          // ← 每次旋转 2 次软 SyncAll
}
```

命令槽的写法（**GM 标志的 32 B 对齐约定**）：

```cpp
// Each scalar is repeated over one aligned 32-byte block.
// This avoids scalar stores while keeping the consumer loads coherent.
AscendC::Duplicate(commandInt,       operation, 8);
AscendC::Duplicate(commandInt[8],    index,     8);
AscendC::Duplicate(commandFloat[16], cosine,    8);
AscendC::Duplicate(commandFloat[24], sine,      8);
```

**⇒ 范式 B（官方唯一在纯 AIV kernel 里高频用屏障的实现）**：
- **切法**：32 个 worker 各占 16 行 slab（行方向唯一归属，`32×16 = n` 恰好覆盖），**1 个 controller** 独占串行递推（隐式 QL 的 d/e 更新），worker 只负责把旋转作用到自己的行 slab 上。
- **同步原语**：**三参软件 `SyncAll`，usedCores = 33（全体参与者）**。
- **次数**：**每次旋转 2 次**（发布 + 确认），迭代上限 256，`first` 循环 n 次 ⇒ **O(n²) 量级的软屏障**。
- **含义**：**官方在这个算子上没有做同步优化**，它接受 O(n²) 次软 `SyncAll`。这是一个"正确性优先"的实现，**不能当性能基线抄**。
- **但它的两个思想值得抄**：①**1 个 controller 做串行递推 + N 个 worker 做并行作用**（我们的面板分解就该这样）；②**命令/标志一律用 `Duplicate` 铺满 32 B 对齐块**（避免标量 store、保证消费侧 DMA 读一致）。

### 6.4 事实：`SyncAll` 软版本的参与者必须是 blockIdx 前缀

【官方源码】`SoftSyncAllImpl`：每核把自己写到 `gmWorkspace + blockIdx*8`，但**轮询永远从 `gmWorkspaceAddr[0]` 开始搬 `totalBlocks*8` 个 int32**。因此 `usedCores=k` 时，**只有 blockIdx 0..k-1 的槽位被读**；blockIdx ≥ k 的核仍会执行（写自己的槽），但**不会等任何人**（它求和的 0..k-1 槽很快满足）。

**⇒ 这是"子集只能是 blockIdx 前缀"的源码级根因**（官方文档只说"usedCores 不能超过 `GetBlockNum()*GetTaskRatio()`"，没写前缀限制；前缀限制是从实现读出来的）【推断，源码级】。**⇒ 想要"任意 10 个核自成一组"，A2 上做不到**（`MakeBarrier` 不存在，`usedCores` 只能前缀）。

### 6.5 动作项（§6）

- **动作项 F1**：**抄"1 controller + N worker"的分工，不抄它的双屏障和 O(n²) 软 `SyncAll`。**
- **动作项 F2**：所有 GM 标志/命令按 **32 B 对齐槽位**写（`Duplicate` 铺满 8 个 int32），这是官方一致约定，也让 DMA 读不会读到半新半旧。
- **动作项 F3**：若最终仍需"每核等所有人"，用 `__mix__(0,1)` + 模式 0（2 条指令），**不要**用三参软 `SyncAll`（1280 B/轮）。
- **动作项 F4**：`geqrf` / `trsm` 的 40 核编排**未检索到具体 kernel 源码**（仓库内 `src/` 下 cheevj/spotrf/cgetrf 可见，geqrf 只在 950 的 C 接口文档里出现）【未证实】——若需要，用 `gh api repos/cann/ops-solver/git/trees/master?recursive=1` 拉全树再定位。

---

## §7 方案对照表 + 待实测清单

### 7.1 同步方案 × 单次代价 × 次数 × 总代价 × 纯 AIV 可用性 × 风险

n=256、40 AIV、b=32（P=8）为基准；"总代价"= 单次 × 8。

| 方案 | 单次代价 | 需次数 | 总代价(×8) | 纯 AIV 可用性 | 风险 |
|---|---|---|---|---|---|
| **A. 硬件 `SyncAll<true>()`**（`__mix__(0,1)`） | **未实测**；MIX 三段式 23~33 µs【实测】，纯 AIV 单段【推断】8~16 µs | 8 | 64~128 µs（推断）；若同 MIX 则 184~264 µs | ✅ 仅 `__mix__(0,1)`；`__vector__` ❌ | 中：需 B1 实测；`__vector__` 样例与文档矛盾 |
| **B. 手写 `CrossCoreSetFlag<0x0,PIPE_MTE3>`+`Wait`** | 与 A 同通路，去掉 1 个 `PipeBarrier`【推断】略快 | 8 | ≈A | ✅ 仅 `__mix__(0,1)` | 低：CATLASS 第一方同款 |
| **C. 软 `SyncAll<true>(gm,ub,40)`** | 未实测；地板 ≥3 GM 往返 ≈0.6~1.2 µs + 轮数×0.35~0.7 µs | 8 | 【推断】5~30 µs×8 = 40~240 µs | ✅ `__vector__` 可用 | 中：gm 必须清零、轮询 1280 B、偏斜放大 |
| **D. 模式 2 `CrossCoreSetFlag<0x2>`**（`__mix__(1,2)`） | 0.3~2 µs【未证实】**+ MIX 税 +45~75 µs【实测】** | 8 | 360~620 µs（税占绝大部分） | ❌ 必须 AIC | **高：判死** |
| **E. `IBSet/IBWait` 点对点** | 未实测；每轮 32 B DMA + 2 组 flag | 8（点对点）× 40 消费者 = 320 次等待 | 远超上表 | ✅ `__vector__` 可用 | 高：星形中心串行 40 次轮询 |
| **F. 单写者单调 epoch 票据 + DMA 轮询**（本文设计） | 【推断】0.15~0.4 µs/轮 | 8 发布 + 前缀等待 | 【推断】3~10 µs | ✅ `__vector__` / `__mix__(0,1)` 均可 | 中：可见性序 + 必须 DMA 读（不能标量读 GM） |
| **G. `BlockSync::MakeBarrier`** | — | — | — | ❌ **A2 无实现** | 判死 |
| **H. 标量 CAS 自旋锁** | — | — | — | ❌ **A2 无标量原子** | 判死 |
| **I. 多 kernel 串联（kernel 边界当屏障）** | kernel 启动/收尾开销【未证实】 | 0 次 in-kernel | 5P 次 kernel 启动 | ✅ | 中：n=256 官方无此路径；启动开销未知 |

### 7.2 敏感度：b 与 L 的联合最优（这是选方案的真正依据）

模型【推断，v=100 GFLOP/s 假设】：
`T(b) ≈ n²·b/v + (4/3)n³/(N·v) + (n/b)·L`
n=256、N=40 ⇒ `(4/3)n³/(N·v) = 5.6 µs`，`n²·b/v = 0.655·b µs`。

| L | b=8 (P=32) | b=16 (P=16) | **b=32 (P=8)** | b=64 (P=4) | 最优 |
|---|---|---|---|---|---|
| 0.3 µs | 20.4 | 20.9 | 29.0 | 50.6 | b=8，20 µs |
| 1 µs | 24.4 | 32.1 | 34.6 | 59.6 | b=8，24 µs |
| 3 µs | 106.8 | 64.1 | **50.6** | 59.6 | b=32，51 µs |
| 10 µs | 328 | 176 | 106.6 | **87.6** | b=64，88 µs |
| 23 µs | — | 384 | 210.6 | **139.6** | b=64，140 µs |
| 33 µs | — | 544 | 290.6 | **179.6** | b=64，180 µs |

**单核参照**：`(4/3)n³/v = 224 µs`（不含面板/标量开销，实际更高）。

**读法**：
- L ≤ 1 µs ⇒ 40 核是 7~9 倍加速，**b=8~32 都行**；
- L = 3 µs ⇒ b=32，4.4 倍；
- L = 23~33 µs ⇒ **必须 b=64（P=4）**，只剩 1.3~1.6 倍加速 —— **这正是"96 次判死、4 次还能活"的分界**；
- **L 从 23 µs 降到 1 µs，全矩阵从 ~140 µs 降到 ~35 µs（4 倍）** ⇒ **测 L 是最高优先级**。

### 7.3 b 的 UB 上限（硬约束）

UB = 192 KB。常驻需要 `V_p`(n·b·4) + `T_p`(b²·4) + 目标列 tile：

| b | V_p | T_p | 合计 | 判定 |
|---|---|---|---|---|
| 8 | 8 KB | 0.25 KB | ~8 KB | ✅ 宽裕 |
| 16 | 16 KB | 1 KB | ~17 KB | ✅ |
| **32** | **32 KB** | **4 KB** | **~36 KB** | ✅ **推荐** |
| 64 | 64 KB | 16 KB | ~80 KB | ✅ 可行但紧 |
| 128 | 128 KB | 64 KB | 192 KB | ❌ **超**（还需 scratch） |

⇒ **b ≤ 64 ⇒ P ≥ 4。这是"最少同步次数"的工程下界（数学下界是 1，被 UB 卡到 4）。**

### 7.4 最终建议（一句话）

> **`__mix__(0,1)` + `KERNEL_TASK_TYPE_MIX_AIV_1_0` + 模式 0 硬件屏障（flagId 0–7），b=32 ⇒ 每矩阵 8 次同步，每面板 1 次（lag-1 把 Wait 后移）。先测 L；若 L > 5 µs 则切 b=64 ⇒ 4 次。**

### 7.5 待实测清单（按价值排序）

| # | 实验 | 目的 | 判据 / 会改变什么 |
|---|---|---|---|
| **1** | `__mix__(0,1)`+`MIX_AIV_1_0` 下，背靠背 `SyncAll<true>()` K=1/8/64 差分，取多次最小值 | 得到**纯 AIV 硬件屏障的 L** | L≤1 µs⇒b=32/8 次；L>5 µs⇒b=64/4 次。**决定 4 倍性能** |
| **2** | 同上但换成 `CrossCoreSetFlag<0x0,PIPE_MTE3>(0)`+`CrossCoreWaitFlag(0)` | 确认 `PipeBarrier` 与 flagId=14 是否可省 | 若 B 显著快于 A，采用 B |
| **3** | `MIX_AIV_1_0` vs `AIV_ONLY` 的**空 kernel 固定开销**（零同步、零计算） | 验证"`__mix__(0,1)` 无 MIX 税" | 若 +45~75 µs 复现 ⇒ 第 2 条结论作废，退回软同步/票据 |
| **4** | `__vector__` + 无参 `SyncAll()`（照抄 `sync_all.asc`）在 40 核上是否**正确 + 多快** | 解决官方文档与官方样例的矛盾 | 若可用且快 ⇒ 连 `__mix__(0,1)` 都不用改 |
| **5** | 三参软 `SyncAll<true>(gm,ub,40)` 单次 | 验证"≥3 GM 往返"地板模型、量化轮数 | 若 <2 µs ⇒ 软同步可接受，方案 C 复活 |
| **6** | 方案 F（单调 epoch 票据）单次 | 验证比软 `SyncAll` 便宜 3–8 倍 | 若成立 ⇒ 用它替掉屏障 |
| **7** | `b=16/32/64` 的**面板阶段实测耗时** | 校准 v 与 `n²b/v` 项 | 修正 §7.2 整张表 |
| **8** | 40 核 vs 20 核 vs 8 核 在**同一 b** 下的总时间 | 找"同步税吃掉并行收益"的拐点 | 决定到底用几个核 |
| **9** | 屏障后紧跟 `CrossCoreWaitFlag` 是否真的阻塞**全部流水**（A2 上 pipe 参数无效） | 决定 Wait 的摆放位置 | 影响 lag-1 能否生效 |

---

## 附：本次检索的来源清单

**官方文档（asc.gitcode.com，asc-devkit master，构建于 2026/11/03）**
- 系统同步能力概述：`/api/SIMD-API/basic_api/sync_control/system_sync_overview.html`
- 核间同步能力概述：`.../inter_core_sync/inter_core_sync_overview.html`
- 关键特性说明（flagId 占用 / 模式原理）：`.../inter_core_sync/key_features.html`
- `SyncAll`：`.../inter_core_sync/SyncAll.html`
- `CrossCoreSetFlag(ISASI)`：`.../inter_core_sync/CrossCoreSetFlag_ISASI.html`
- `CrossCoreWaitFlag(ISASI)`：`.../inter_core_sync/CrossCoreWaitFlag_ISASI.html`
- `IBSet` / `IBWait`：`.../inter_core_sync/IBSet.html`、`IBWait.html`
- 设置核函数类型（`KERNEL_TYPE_MIX_AIV_1_0`）：`/api/SIMD-API/basic_api/Kernel-Tiling/set_Kernel_type.html`

**官方源码（raw.gitcode.com/cann/asc-devkit，GitHub 镜像 hicann/asc-devkit）**
- `impl/basic_api/kernel_operator_block_sync_intf_impl.h`
- `impl/basic_api/dav_c220/kernel_operator_sync_impl.h`（2201 = 910B 的 `SoftSyncAllImpl` / `SyncAllImpl`）
- `impl/basic_api/utils/kernel_utils_constants.h`
- `include/basic_api/kernel_operator_block_sync_intf.h`

**官方样例**
- `examples/01_simd_cpp_api/03_basic_api/05_sync_control/sync_all/sync_all.asc`（`__global__ __vector__` + 无参 `SyncAll()`）

**官方数值库（raw.gitcode.com/cann/ops-solver）**
- `src/cheevj/cheevj_kernel.cpp`、`src/cheevj/cheevj_host.cpp`
- `src/cheevj/kernel/jacobi.hpp`
- `src/cheevj/kernel/cheevj_tridiag_vectors.hpp`
- `src/cheevj/kernel/cheevj_tridiag_vectors_fixed_impl.inc`
- `src/cheevj/kernel/cheevj_tridiag_common.inc`

**第一方模板库**
- `catlass/include/catlass/arch/cross_core_sync.hpp`（`MAX_REVERSE_DEPTH=15`、`CrossCoreBarrier`、flagId 8/9/10）
- `Ascend/agent-skills` → `skills/ascendc-operator-code-gen/references/sync-control-api.md`

**本地既有实测/笔记（只读，未修改）**
- `work\w549\HANDSHAKE_LATENCY.md`（M3/M5/M10/M13/M14 条）
- `work\w549\COST_MODEL.md`
- `ref\research\ascendc_multicore.md`、`ref\research\cheevj_analysis.md`
