# W571y · 40×AIV 上 4 KB「allreduce」怎么落地：官方原语全清单 + 四条路径量化 + 同地址 512 B 串行核实

> **检索型文档。本文件之外未写任何文件；未实现、未修改、未编译任何 kernel 源码；未上板。**
> 目标平台：Atlas A2 / 910B（NPU 架构版本 **2201**），CANN 9.0.0，Ascend C（SIMD-API / ascendc）。
> 场景：n=256 实对称矩阵特征分解（blocked Householder WY）。40 个 AIV，每个核只算自己的行；**唯一的跨核通信是 b×b（32×32 = 1024 float = 4 KB）的小归约 `S = VᵀX`**，且**每个核都需要完整的 S**。
>
> 标注约定：
> - **【官方文档】**＝asc-devkit 官方文档站 / 官方 md 源原文，附 URL（逐字引用，含原文标点/错别字）。
> - **【官方源码】**＝asc-devkit 仓库里的头文件 / 内部实现 / 官方测试，附 `path:line`。
> - **【官方实测】**＝官方文档里给出的上板测量表格（本文件未复现，只做换算）。
> - **【第三方实测】**＝公开仓库里第三方记录的实测数字（本文件未复现）。
> - **【源码】**＝本仓库 `D:\cann2026\tools\hostsim\` 里我们自己的 CANN 9.0.0 API 行为模型（附官方 `file:line` 出处），**只用于确认语义，不用于确认性能**。
> - **【推断】**＝由事实做的算术/工程推演，不是引用。
> - **【未证实】**＝检索不到一手来源，或来源与结论之间缺关键环节。
>
> 官方文档基线：`cann/asc-devkit@master`（2026-11 抓取；产品支持表含 `910b`/`A3` 分支，故对 CANN 9.0.0 + A2 有效）。

---

## §0 结论摘要（6 行）

1. **官方没有"AIV 之间的 allreduce"原语，一个都没有。** CANN 全库的跨核归约只有两类：**(a) 整核 barrier**（`SyncAll` 软/硬、`asc_sync_inter_arrive/wait`），**(b) AIC↔AIV 的 flag 握手**（`CrossCoreSetFlag/WaitFlag`、`asc_sync_block_*`、`asc_sync_subblock_*`、`asc_sync_intra_*`）。`HcclAllReduce` 是**卡间**（NPU 间）通信的 client，需要 comm domain 并由 AI CPU/CCU 服务端执行，**不能**用来做单个算子内 40 个 AIV 的 4 KB 归约。【官方文档】
2. **核内归约原语齐全**（`ReduceSum` L0/L2、`ReduceMax/Min`、`ReduceRepeat`〈旧 `WholeReduceSum`〉、`ReduceDataBlock`〈旧 `BlockReduce`〉、`ReducePairElem`），A2 全支持，但它们**只能把一片数据压成标量/32 B 块和**，不会帮你把"和"搬到别的核上。所以 4 KB 归约的**全部成本都在通信**，不在归约指令本身。【官方文档】
3. **fp32 原子加在 A2 上可用，而且官方把它当作跨 AIV 汇合的第一推荐做法**：`SetAtomicAdd<float>()`（UB→GM 随路原子）A2 支持；`asc_sync_inter_core_overview` 的开篇业务示例就是"每个 AIV 把部分结果**原子累加**写 GM，再跨核同步，再由消费者读取最终结果"。**但 A2 没有标量原子**：`asc_atomic_add` 等标量原子接口在 A2 上**不支持**（950 独占）。【官方文档】
4. **四条路径的判定：A（原子累加 + 1 次 barrier + 回读）胜出，条件是 `L + t_at ≤ 6.5 µs`；否则退到 D（零通信冗余重算，5.5–8 µs）。B、C 被严格支配。** B 的回读要 6.5–10.3 µs（40×160 KB = 6.55 MB 聚合），再加 UB 内 40 项合并 2–3.7 µs；C 要 6 层同步、每层一对 flag 或一次 barrier，`6·L` 起步。A 的通信量只有 320 KB，比 B 小 **20 倍**。【推断，量化见 §2】
5. **"512 B 同地址串行"是真的，但范围被误读了。** 官方原文只说"**同一时刻**访问、且地址落在**连续的 512 B** 范围内，请求会被**串行处理**"，并且"同地址访问的**核数越多**，劣化越严重"。官方 48 核实测给出了换算锚点：48 核**同序**共读一个 6.29 MB 矩阵（302 MB 总流量）用 **474.7 µs ⇒ 聚合 636 GB/s**，**错序**轮转后 **307.4 µs ⇒ 983 GB/s**。往我们这儿折算：**40 核共读同一份 4 KB → 0.3–0.8 µs；40 核共读 40 份 4 KB 槽（合计 160 KB/核、6.55 MB 总读）→ 6.7–10.3 µs**。所以先前"6.4 MB ÷ 35.6 GB/s = 180 µs"的悲观外推**不成立**——35.6 GB/s 是**单核单条 DataCopy** 的饱和带宽，不是 40 核**聚合**带宽。【官方文档 + 官方实测 + 推断】
6. **最关键的未知数只有两个：`L`（40 block 全核 barrier 的真实成本）和 `t_at`（40 核把 4 KB 原子加到同一缓冲的串行化成本）。** 这两个数在任何公开材料里都没有（A2 上纯 Vector 算子只能用**软 SyncAll**，而硬同步必须 `__mix__(0,1)`；我们此前测到的 MIX 形态同步是 23–92 µs，误差带跨 4 倍）。**在测出 L 和 t_at 之前不要动 kernel**；§7 给了两个 ~40 行的上板微基准，合计 2 小时。【未证实】

---

## §1 Q1：归约原语全清单（核内 / 跨核 / 原子）

### 1.1 一句话判据

| 你想要的 | 官方有没有直接原语 | 只能怎么拼 |
|---|---|---|
| 一个核内，把一片 UB 数压成**一个标量** | **有**，很多（§1.2） | — |
| 一个核内，把 1024 个数**逐个**沿 40 个 slot 求和（"逐元素 allreduce"） | **没有**（`ReduceSum` 只能出标量；`ReduceRepeat` 只出每 repeat 一个 partial） | 循环 `Add`（§2 路径 B） |
| **跨核** allreduce（AIV ↔ AIV，单算子内） | **没有** | 写 GM + barrier + 读 GM + 核内合并 |
| **跨核** allreduce（NPU ↔ NPU） | 有：`HcclAllReduce` | 但它不下 AIV 的活（§1.4） |
| **跨核** 汇合（不要求"每核都拿到全量"，只要"结果对"） | **有**：随路原子累加（§1.3） | `SetAtomicAdd<float>` + `DataCopy` |

### 1.2 核内归约原语（A2 全支持）

头文件统一为 `"basic_api/kernel_operator_vec_reduce_intf.h"`；官方 API 页在 `docs/zh/api/SIMD-API/basic_api/vector_compute/reduction_compute/`。

| 原语 | 粒度 / 语义 | A2 dtype | 说明与坑 |
|---|---|---|---|
| `ReduceSum` **Level 0**（高维切分） | `repeatTime` 个 repeat，**repeat 内二叉树 + repeat 间也是树** ⇒ `dst[0]` = 全部元素和（A2 = "方式二"） | `half` `float` | 需要 `sharedTmpBuffer` 存第一轮 partial |
| `ReduceSum` **Level 2**（按 count） | 前 `count` 个元素之和（A2 = "方式一"：repeat 内树、**repeat 间顺序加**），`sharedTmpBuffer` **不被使用** | `half` `float` | 官方内部把 `count` 拆 body/tail 两段各自归约再相加 |
| `ReduceMax` / `ReduceMin` | 同两档；另有 `GetReduceRepeatMaxMinSpr` 取回标量+索引 | `half` `float` | — |
| `ReduceRepeat`（**旧名 `WholeReduceSum`**） | **每个 repeat 各出一个 partial sum**，写到 `dst[r*dstRepStride]`；`repeatTime ∈ [0,255]`；`srcBlkStride/srcRepStride` 单位 **32 B** | `half` `float` | **它不做跨 repeat 合并**——这是和 `ReduceSum` 最容易搞混的地方 |
| `ReduceDataBlock`（**旧名 `BlockReduce`**） | 每个 **32 B DataBlock** 各出一个和，一次迭代处理 8 个 DataBlock；`repeatTime ∈ [0,255]`；`float` 时 dst 需 32 B 对齐 | `half` `float` | 适合"按 32 B 块归约" |
| `ReducePairElem`（旧名 `PairReduceElem`） | 相邻两元素相加 | — | 小工具 |
| `BlockReduce`/`RepeatReduce` 旧名 | — | — | **master 分支已不再导出这两个名字**，只剩 `ReduceDataBlock`/`ReduceRepeat`；CANN 9.0.0 仍可用旧名【源码：`kernel_operator.h:881` 注释"has been updated, please use ReduceRepeat instead"】 |

**把这套原语用到我们场景上的结论：**

- 对 40 个 4 KB slot **逐元素**求和（即路径 B 的 UB 内合并），**没有任何原语能一次做完**——`ReduceSum` 出来的是 1024 个标量的和，不是 1024 个"每位置上 40 项的和"。只能老老实实循环 `Add`。
- 反过来，如果真要一个**标量**（比如算某个范数做停机判据），`ReduceSum(count)` 在 A2 上的指令数是 **FirstStep + SecondStep + FinalStep ≈ 2–3 条向量指令 + 2 个 `PipeBarrier<PIPE_V>`**（【官方源码】`impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h:683-745`：`firstResultNum = DivCeil(repeatTimes, 8)`〔`MAX_REPEAT_TIMES=8`〕、`secondResultNum = DivCeil(4,64)=1` 时 FinalStep 退化成标量拷贝）。**不要**以为它是一条硬件归约指令。
- `ReduceRepeat` 对 256 个 float 需要 `repeatTime=4`（64 float/repeat）**再加一次合并**，即 `≥2` 条指令；n=200 时是 3 个满 repeat + 1 个 8 元素尾巴，`repeatTime=4` + mask。

### 1.3 跨核：官方到底给了什么（全部原语的完整清单）

官方把跨核同步分成 **4 种模式**（【官方文档】`docs/zh/api/SIMD-API/c_api/sync/inter_core_sync/inter_core_sync_overview.md:30-35`，`key_features.md` 有时序图）：

| 模式 | 接口 | 同步范围 | A2 |
|---|---|---|---|
| 模式 0 | `asc_sync_inter_arrive/asc_sync_inter_wait`（旧名 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 的一类用法） | **多 AI Core 之间，全部 AIC 或全部 AIV 的全核同步** | **支持** |
| 模式 1 | `asc_sync_subblock_arrive/wait` | 单个 AI Core 内，全部 AIV（subblock）之间 | 支持 |
| 模式 2 | `asc_sync_block_arrive/wait` | 单个 AI Core 内，AIC ↔ 全部 AIV | 支持 |
| 模式 4 | `asc_sync_intra_arrive/wait` | 单个 AI Core 内，AIC ↔ 单个 AIV | 支持 |

另有高层封装：

| 接口 | 层 | A2 | 语义 | 硬约束（原文要点） |
|---|---|---|---|---|
| `SyncAll<isAIVOnly>()` **硬同步** | `basic_api/kernel_operator_block_sync_intf.h` | **支持**（`docs/.../inter_core_sync/SyncAll.md:44`） | 全核 barrier，**调度模块计数器**实现 | **纯 Vector 算子必须用 `__mix__(0,1)` 修饰核函数，不能用 `__vector__`**，否则硬件不开调度模块；建议开 `batchmode` 独占核；`numBlocks` 必须 ≤ 实际核数，否则多轮调度插入异常同步 ⇒ **"卡死"** |
| `SyncAll(gmWorkspace, ubWorkspace, usedCores)` **软同步** | 同上 | **支持** | GM 轮询 barrier | `gmWorkspace ≥ GetBlockNum()*32 B` **且必须初始化为 0**（host 侧或每核初始化全量）；`ubWorkspace ≥ GetBlockNum()*32 B` |
| 硬同步 + `SyncAllConfig{triggerPipe,waitPipe}` | 同上 | **不支持**（`SyncAll.md:76`） | 指定触发/等待流水 | A2 上只能 `PIPE_ALL` |
| `CrossCoreSetFlag<0x0,PIPE_MTE3>` / `CrossCoreWaitFlag` | ISASI | 支持 | AIC↔AIV 硬件 flag，`flagId` A2 有 16 个（0–15） | 与 `__mix__` 形态绑定 |
| `IBSet/IBWait` | ISASI | 支持 | 核内/组内同步 | — |
| `NotifyNextBlock` / `WaitPreBlock` | ISASI | 支持 | 相邻 block 级联 | 链式，非 all-to-all |
| `InitDetermineComputeWorkspace` | ISASI | 支持 | 申请/初始化软同步用的 GM workspace | — |

**关于模式 0 的硬约束（这是本报告最重要的一处"坑"）** 【官方文档】`asc_sync_inter_arrive.md` 约束说明逐字：

> 调用本接口的核函数（Kernel）**不能使用 `__cube__` 或 `__vector__`** 函数执行空间限定符。使用这两种函数执行空间限定符时，**硬件不会开启调度模块**，无法正常进行核间同步。……支持的函数执行空间限定符为 `__mix__(0, 1)`、`__mix__(1, 0)`、`__mix__(1, 1)`、`__mix__(1, 2)`。

以及：

> 每个计数器**最多连续累加 15 次**（此时计数器的值为 15），必须保证计数器的值不超过 15，**否则触发异常**。
> 针对 NPU 架构版本 2201，硬件不支持配置核间同步模式和流水类型，输入参数 `pipe` **不生效**，此时 `asc_sync_inter_wait` 会阻塞**全部流水**的后续指令。

三条推论，必须写进设计：

- **`n/b = 8` 次 barrier < 15，安全**；但如果将来把 barrier 放进更内层循环（比如每 2 行一次），会撞 15 次上限 → 直接异常。
- **`__vector__` + 硬 `SyncAll<true>()` = 死锁**。这**极可能**就是此前"`SyncAll` 在 20 block 就挂住"的直接原因 —— 当时用的是 `__vector__`（或没写 `__mix__`），硬件调度模块根本没开。【推断，但官方原文与现象完全对得上】
- **A2 上纯 Vector 算子的唯一 barrier 是软 `SyncAll`**（GM 轮询）。要拿到硬件计数器 barrier，必须把算子编译成 `__mix__(0,1)`（`KERNEL_TASK_TYPE_MIX_AIV_1_0`）——而这正是我们测到 **23–92 µs** 的那种形态。**这就是 L 的双峰来源。**

**结论：官方没有 allreduce。allreduce 只能由「写 GM → 一次整核 barrier → 各核读回 → 核内合并」或「随路原子累加 → 一次整核 barrier」拼出来。** 【官方文档】

### 1.4 HCCL 的 `AllReduce` 为什么不能用（一次说清）

【官方文档】`docs/zh/api/.../HCCL_communication.md`、`HCCL_usage.md`、`HCCL_template_params.md`：

- `void Hccl::AllReduce(sendBuf, recvBuf, count, dataType, op, repeat)` 确实是**设备侧 AI Core 可调 API**，且 A2 支持 —— 但它是**客户端**：从 `GetHcclContext<0>()` 取上下文、`InitV2` 起服务，通信**由 AI CPU / CCU 侧的服务端执行**。
- `rankSize` 的语义是**卡/NPU 数**（文档示例是"4 张卡"），不是"一个 NPU 内的 40 个 AIV"。
- 它需要 **comm domain**（host 侧 `HcclCommInitRootInfo` 建域），并且 HCCL 通信域与普通 kernel 的生命周期/流是两套东西，**不能塞进我们这种"单次 launch、8 次小归约、总预算几十 µs"的 kernel**。
- 显式量化：4 KB 走一趟 HCCL 的固定开销在**百 µs 级**（往返 AI CPU），比我们整算子预算还大。

**判定：`HcclAllReduce` 在我们这个场景里是"正确的 API、错误的层级"，不可用。** 【官方文档 + 推断】

### 1.5 原子：DMA 随路 vs 标量（A2 的支持矩阵是分裂的）

**这一节是本报告的核心事实之一：A2 上有 DMA 随路原子，没有标量原子。**

| 接口 | 类型 | A2(910b) | 来源 |
|---|---|---|---|
| `SetAtomicAdd<T>()` | **DMA 随路**（MTE3 搬到 GM 时累加） | **支持** | `docs/zh/api/SIMD-API/basic_api/atomic_operations/SetAtomicAdd.md` 产品支持表（`910b` 分支）；`impl/basic_api/dav_c220/kernel_operator_set_atomic_impl.h:46` |
| `SetAtomicType<T>()` | 随路原子的数据类型 | 支持 | 同上 `SetAtomicType.md` |
| `DisableDmaAtomic()` | 关掉随路原子 | 支持 | `DisableDmaAtomic.md` |
| `SetAtomicMax/Min<T>()` | 随路原子 | 支持 | 同名 md |
| `SetStoreAtomicConfig/GetStoreAtomicConfig` | 存储原子配置寄存器 | **支持**（`SetStoreAtomicConfig_ISASI.md:12`） | 官方测试 `tests/api/c_api/npu_arch_2201/simd_atomic/test_get_st_atomic_cfg.cpp` |
| `AtomicAdd` / `AtomicMin` / `AtomicMax` / `AtomicCas` / `AtomicExch` | **标量原子** | **不支持** | `docs/zh/api/SIMD-API/c_api/atomic/scalar_atomic/asc_atomic_add.md:12` 逐字"Atlas A2系列产品：不支持"；另 `cache_coherence.md:226` 只对 3510 提"支持 Scalar 原子操作" |
| `asc_set_atomic_add_float()` | ISASI 内建 | **支持** | 官方测试 `tests/api/c_api/npu_arch_2201/simd_atomic/test_set_atomic_add_float.cpp:35`（mock `set_atomic_add` + `set_atomic_f32`） |

`SetAtomicAdd<float>` 在 A2 上的**精确语义**（【官方源码】`kernel_operator_set_atomic_impl.h:46-58`）：

```cpp
template <typename T> __aicore__ inline void SetAtomicAddImpl()
{
    ASCENDC_ASSERT(SupportType<T, half, float, int16_t, int32_t, int8_t, bfloat16_t>());
    set_atomic_add();      // 1 条标量寄存器指令
    SetAtomicTypeImpl<T>(); // 1 条（float ⇒ set_atomic_f32()）
}
```

即：**它就是两条标量寄存器写，之后的所有 MTE3 `UB→GM` 搬运都变成"读 GM + 加 + 写 GM"**。开着的状态下**不需要、也不能**再单独调 `SetAtomicType`（内部已含）。

**关键坑（Q4 预答，详见 §4）：**

1. **它不会自动清零** GM：文档明说"本接口不修改 GM 上的原有数据"，你的加法是**加在 GM 现值上**。所以累加槽必须**先置 0**。
2. **它是"状态"，不是"参数"**：不调 `DisableDmaAtomic()` 就会一直生效，后续任何 `DataCopy` 到 GM 都会变成累加。官方原文（反过来说就是这个意思）："关闭数据搬运随路原子操作功能，后续执行数据搬运时，GM 中原始数据将被新搬运数据**完全覆盖**"。官方示例里 `DisableDmaAtomic` 在**前后都调**。
3. **A2 上开启随路原子不需要、也不应该做 `DataCacheCleanAndInvalid`**：随路原子的目标是 GM，走的不是 DCache；L2 与 GM 的一致性由硬件保证。只有"**同一地址之前被标量写过 / 之后要被标量读**"时才需要 DCCI（§1.6）。
4. **A2 上无法用 `SetSaturationStrategy` 控制 int/bf16 饱和模式**（只能用 npu-smi）；fp32 不涉及。

### 1.6 `InitGlobalMemory` / DCCI / DCache 旁路

**`InitGlobalMemory<T>(gm, size, value)` 在 asc-devkit 里确实存在，且 A2 有实现。** 【官方源码】

- 声明：`include/adv_api/utils/init_global_memory.h`（对 `__NPU_ARCH__ == 2201` 走 `init_global_memory_v220_impl.h`）；同文件另有一个 `Fill()` 是 `InitGlobalMemory` 的别名包装。
- 实现（`impl/adv_api/detail/utils/init_global_memory/init_global_memory_v220_impl.h`）：
  ```
  PopStackBuffer → Duplicate(popBuffer, value, popSize)      // 1 条向量填充
  SetFlag/WaitFlag<V_MTE3>                                   // 1 对
  for (round) DataCopyPad(gm[off], popBuffer, blockLen)      // 每条 ≤ MAX_REPEAT_TIMES*MAX_REPEAT_LEN = 8192 元素 = 32 KB
  tail 再一条 DataCopyPad
  PipeBarrier<PIPE_MTE3>()
  ```
  ⇒ **4 KB 清零 = 1 `Duplicate` + 1 `DataCopyPad` + 1 对 flag + 1 `PipeBarrier`**，量级 **0.2–0.5 µs**（【推断】，按 §3.4 的 DataCopy 固定开销 0.16–0.35 µs/条 + 1 条向量指令）。**这比 host 侧 `aclrtMemsetAsync` 的实测 8.9 µs 便宜一个数量级**——但 host 侧那次调用**不进判题计时**（见 §2.4），所以两者不是二选一，是"能用 host 就用 host"。

**DCCI（`DataCacheCleanAndInvalid`）什么时候必须做** 【官方文档】`docs/zh/api/SIMD-API/basic_api/cache_control/system_cache_overview.md` + `cache_coherence.md`：

- **A2(2201) 的 Cache 单元规格（官方表格，逐字）**：

  | 存储单元 | 位置 | 一致性 | Cache Line | 大小 |
  |---|---|---|---|---|
  | **L2 Cache** | **核外共享缓存** | **多个核共享，不考虑多个核之间的 Cache 副本不一致问题** | **512 B** | **192 MB** |
  | AIC ICache | 核内 | 只读 | 128 B | 32 KB |
  | AIV ICache | 核内 | 只读 | 128 B | 16 KB |
  | AIC DCache | 核内（Scalar 数据） | **每核独立，需要考虑一致性** | 64 B | 16 KB |
  | AIV DCache | 核内（Scalar 数据） | **每核独立，需要考虑一致性** | 64 B | 32 KB |

  出处：`cache_coherence.md:28-38`（"NPU架构版本2201Cache单元信息"表，`npu="A3,910b"` 分支）。
  **这条把 §3 的谜底直接揭开了：L2 的 Cache Line 就是 512 B，和"512 B 地址请求粒度"完全一致。**

- **DMA（MTE2/MTE3 `DataCopy`）不经过 DCache**，L2↔GM 一致性由硬件保证 ⇒ **用 `DataCopy` 回读 4 KB 时不需要任何 DCCI**。
- **只在 Scalar 路径读写 GM 时才需要**，粒度 **64 B**（`CacheLine::SINGLE_CACHE_LINE`）；地址不对齐时只刷到 64 B 边界，**要调两次**；`ENTIRE_DATA_CACHE` 官方警告"耗时较大，性能敏感的场景慎用"；`DcciDst::CACHELINE_ATOMIC` **A2 不支持**。
- **`ReadGmBypassDCache` / `WriteGmBypassDCache` 在 A2 上支持**，且官方明确它们的用途就是"多核在同一 Cache Line 内写不同位置时，避免 64 B 粒度的随机覆盖"。⇒ **这是比软 `SyncAll` 更便宜的跨核信号原语**：一个核写 32 B（甚至 4 B）到自己的槽，另一个核用标量读轮询。官方"确定性原子"示例用的正是这个写法（§4.4）。

---

## §2 Q2：4 KB 归约的四条路径，逐条量化

### 2.0 建模常数（全部有据）

| 符号 | 值 | 来源 |
|---|---|---|
| `AIV` 主频 | 1.8 GHz | 【官方实测】`aiv_total_cycles` 与 `Task Duration` 反推（如 42823246 cycles / 539.42 µs = 79.4 MHz?? 见注）|
| 单核 `DataCopy` **固定开销** | **0.16–0.35 µs/条** | 【官方图表拟合】`W571x_MTE2_OVERHEAD.md` §1.2（官方"带宽 vs 单次搬运量"曲线截距） |
| 单核 GM→UB **饱和带宽** | **35.6 GB/s** | 同上（官方图 2 拟合） |
| **48 核同序**共读同址聚合带宽 | **636 GB/s** | 【官方实测】见 §3.2 |
| **48 核错序**共读聚合带宽 | **983 GB/s** | 同上 |
| GM 峰值带宽（A2/A3） | **1.8 TB/s** | 【官方实测】`examples/.../data_copy/README.md:148` 逐字"Atlas A2/A3 系列按 GM 带宽约 1.8TB/s 估算" |
| L2 带宽（A2/A3，官方模型取值） | **5.2 TB/s** | 同上 `:294` 逐字"$\frac{905.97MB}{5.2TB/s}$" |
| UB 可用 | 188416 B（184 KB） | 【官方文档】`npu_arch_2201.md:43,53`：192 KB − 256 B − 8 KB |
| 向量指令发射 | 1 条/cycle（64 fp32 lanes） | 【推断】A2 AIV 64 lane，按 AIV 1.8 GHz ⇒ 115.2 GFLOP/s 单核 |
| **依赖**向量语句 | **17.7 ns**（≈ 32 cycle） | 【实测】本任务预算内的既有权重 |
| UB 标量读（`GetValue`） | ~1–2 ns | 【推断】Scalar 流水，与 Vector 流水可重叠 |

> 注：官方 README 的 `aiv_total_cycles/Task Duration` 比值约 **79.4 MHz/核**（28,054,500 / 328.88 µs），说明该列是 **48 核累加**的 cycle 数（79.4 × 48 ≈ 3.81 GHz?? 仍不符）。**这条曲线我只用它做相对比较，不用它推绝对频率**；绝对频率沿用我们既有的 1.8 GHz 权重。此处标记【未证实】。

### 2.1 待归约的量

- `S = VᵀX`，`V, X` 均为 `n×b`；`b = 32` ⇒ **`S` = 32×32 float = 1024 float = 4096 B**（正好 8 个 512 B 窗口、128 个 32 B block）。
- **每个核都要完整的 S**（因为下一步 `C = TᵀST`、再下一步 `X -= V·(T·S)` 都是每核行本地的，但都需要**全量**的 32×32）。
- 每核只贡献 **n/40 ≈ 6.4 行**的 partial `S_c`。
- **每个核算出 `S_c` 本身几乎免费**：每行 32 条 `Axpy`（长 32，1 repeat），32 条**互相独立**（不同的 S 输出行）⇒ 按发射算 32 × 0.55 ns = 17.6 ns/行 ⇒ 6.4 行 ≈ **0.11 µs**。**成本 100% 在通信。**

### 2.2 四条路径

#### 路径 A：随路原子累加 + 1 次 barrier + 回读

```text
[host]  aclrtMemsetAsync(S_gm[iter], 4096, 0)        // 不进计时
[dev]   算 S_c（UB，4 KB）
         SetAtomicAdd<float>();                     // 2 条标量指令
         DataCopy(S_gm[iter], S_c_ub, 1024);        // 1 条，UB→GM，原子加
         DisableDmaAtomic();                        // 1 条
         SyncAll / asc_sync_inter_arrive(PIPE_MTE3, fid)
         asc_sync_inter_wait(fid)                   // A2: 阻塞全部流水
         DataCopy(S_ub, S_gm[iter], 1024);          // 1 条，4 KB 回读
```

| 项 | 值 | 依据 |
|---|---|---|
| barrier 次数 | **1** | — |
| GM 写 | 40 × 4 KB = **160 KB** | — |
| GM 读 | 40 × 4 KB = **160 KB** | — |
| GM 总流量 | **320 KB** | 0.32 MB |
| 额外向量语句 | **0** | 求和由 L2 做 |
| 额外标量语句 | ~4 | `set_atomic_add` + `set_atomic_f32` + `disable` + 参数 |
| **`t_at`（原子串行化）** | **0.5–18 µs（未知）** | 40 核 × 8 行 = **320 次 512 B 的 RMW** 全落在同一 4 KB；若 L2 每次 RMW ≈ 20 cycle ⇒ **3.6 µs**；若 ≈ 100 cycle ⇒ **17.8 µs** 【未证实】 |
| 回读 | **0.3–0.8 µs** | 160 KB 按 636 GB/s = 0.26 µs，但受单条固定开销 0.16–0.35 µs 支配 |
| **合计（每次归约）** | **`L + t_at + 0.9` µs** | 0.3（写发起）+ 0.5（回读）+ 0.1（算 S_c） |

**路径 A 的三个正确性附件（都容易踩）：**

1. **每次归约用独立槽**。8 次 blocked 迭代都往同一块 4 KB 累加，会**串味**（把 8 次的和叠在一起）。用 `S_gm[8][1024]`（**32 KB** workspace），host 侧一次清零。**不要**在核内每轮清零——那要额外一次 barrier（因为 40 个核得先都读完上一轮才能清）。
2. **barrier 必须带 `PIPE_MTE3` 语义**：`asc_sync_inter_arrive(PIPE_MTE3, fid)` 的参数 `pipe` 在 A2 上**生效**（arrive 侧，"标识在哪条流水的前序指令完成后才允许向调度模块发送通知"）。如果用软 `SyncAll`，A2 又**不支持** `SyncAllConfig{triggerPipe,waitPipe}`，所以要在 `SyncAll` 前手动插 `PipeBarrier<PIPE_MTE3>()` 或 `SetFlag/WaitFlag<HardEvent::MTE3_S>`，否则 barrier 可能在原子写落地之前就被穿过。
3. **运行时 15 次计数器上限**：8 次 OK；若改小 `b`（见 §5.3）要重新核对。

#### 路径 B：每核写自己的 slot + 1 次 barrier + 各核全读

```text
[dev]   算 S_c（UB）
         DataCopy(S_gm[blockIdx], S_c_ub, 1024)      // 1 条，落到自己的 4 KB 槽
         barrier（同 A）
         DataCopy(8 个 4 KB 槽, …, DataCopyParams{blockCount=40, blockLen=4096, srcStride=0})
         // 或者轮转：第 j 步读槽 (blockIdx+j)%40，共 40 步 —— 官方推荐的"错开访问顺序"
         UB 内 40 项合并（4–8 个累加器打散依赖链）
```

| 项 | 值 | 依据 |
|---|---|---|
| barrier 次数 | **1** | — |
| GM 写 | **160 KB** | 无冲突（每核 4 KB 间隔 ⇒ 不同 512 B 窗口） |
| GM 读 | 40 核 × 160 KB = **6.55 MB** | 每核都必须读全量 |
| 额外向量语句 | 40 项 × 16 条（1024 float / 64 lane）= **640 条**；打散到 8 个累加器 ⇒ 依赖链长 5 | — |
| 回读耗时 | **6.7–10.3 µs** | 6.55 MB ÷ 983 GB/s = 6.67 µs（轮转，无冲突）；÷ 636 GB/s = 10.3 µs（不轮转，全核同序） |
| UB 内合并 | **1.4–3.7 µs** | 8 累加器：5×16 依赖语句 ×17.7 ns = 1.42 µs + 3 层合并 0.85 µs；4 累加器：链长 10 ⇒ 2.83 + 0.85 = 3.68 µs |
| UB 占用 | 8×4 KB 累加器 + 4 KB 暂存 = **36 KB**（可接受） | — |
| **合计** | **`L + 9.1–14.4` µs** | 0.4 + 6.7~10.3 + 1.4~3.7 |

**路径 B 的优点只有一个：完全确定性**（写入顺序固定 = 线程 id 顺序，UB 内合并在固定树序下做）。代价是**通信量是 A 的 20 倍**。

#### 路径 C：树形归约（40→20→10→5→3→2→1，6 层）

| 项 | 值 |
|---|---|
| barrier / 层 | **每层一次点对点同步**（`WriteGmBypassDCache` 标志 + 标量轮询，或 `NotifyNextBlock/WaitPreBlock`，或整核 `SyncAll`） |
| 层次 | `40→20→10→5→3→2→1` = **6 层** |
| GM 流量 | (20+10+5+3+2+1) × (4 KB 读 + 4 KB 写) = **328 KB** |
| 额外向量语句 | 6 层 × 16 条 = **96 条** |
| **合计** | **`6·L_p + 1.5` µs**（`L_p` = 点对点同步一轮的延迟） |

若用整核 barrier：`6L + 1.5`。若用 flag 轮询（`L_p ≈ 0.5–2 µs`）：`4.5–13.5 µs`。**但同步次数是 A 的 6 倍，任何一次同步抖动都放大 6 倍**；而且 6 层树里有 3 层是"3 个节点剩 2 个"的不规整层，实现复杂度高、正确性风险大。**判定：被 A 严格支配（A 的通信量只有它的 1/1.05，同步次数只有 1/6）。**

#### 路径 D：零通信，每核冗余重算全量 S

```text
[dev]   // 每个核都已经持有完整的 panel（n×b = 32 KB，这是「冗余 panel 分解」的既有代价）
        for k in 0..n-1:
            for i in 0..31:
                Axpy(S_ub[i*32], X_ub[k*32], v[k][i])   // S[i][:] += v[k][i] * X[k][:]
        // 无 barrier、无 GM 流量
```

| 项 | 值 | 依据 |
|---|---|---|
| barrier 次数 | **0** | — |
| GM 流量 | **0**（panel 本来就要在各核上） | — |
| 额外向量语句 | 256 × 32 = **8192 条**（n=256）；200 × 32 = **6400 条**（n=200） | — |
| 额外标量语句 | 8192 次 UB 标量读（与向量流水重叠） | — |
| **指令发射下限** | 8192 cycle ÷ 1.8 GHz = **4.55 µs**（n=256） / 3.56 µs（n=200） | 【推断】1 条向量指令/cycle |
| 依赖链 | 每条 S 输出行 256 项链，但 **32 条输出行互相独立** ⇒ 32 路并行，足以填满流水 | — |
| **合计** | **5.5–8 µs**（n=256）/ **4.3–6.3 µs**（n=200） | 发射下限 × 1.2–1.8 的现实系数 |

**路径 D 是唯一"不依赖 L"的方案**。它在 n 小的时候彻底胜利（§5.3）。

### 2.3 四条路径对比总表（每次归约，40 核）

| 路径 | 同步次数 | GM 流量 | 额外向量语句 | 估计耗时 | 确定性 | 实现风险 |
|---|---|---|---|---|---|---|
| **A** 原子+barrier+回读 | **1** | **320 KB** | **0** | **`L + t_at + 0.9`**（`t_at` 未知，0.5–18） | ✘（fp32 求和顺序随核调度变） | 中（原子状态管理、槽清零、pipe 语义） |
| **B** slot 写 + 全读 | 1 | **6.55 MB** | 640 | `L + 9.1–14.4` | ✔ | 低（无原子） |
| **C** 树 | 6 | 328 KB | 96 | `6·L_p + 1.5`（或 `6L+1.5`） | ✔ | **高**（不规整层、6 次同步） |
| **D** 冗余重算 | **0** | **0** | **8192** | **5.5–8**（n=256） | ✔ | 低（纯本地计算） |

**两者相减，L 是唯一裁判：**

- `A < D` ⟺ `L + t_at < 4.6–7.1 µs`（n=256）
- `A < B` ⟺ `t_at < 8.2–13.5 µs`（**几乎总是成立**，除非原子极慢）
- `D < B` ⟺ `L > -3.6~-6.4`（**恒成立**）⇒ **B 被 D 支配：只要不是零 barrier，B 永远打不过"零 barrier 的 D"。B 唯一的存在理由是确定性，而 C 也能给确定性且更便宜。**
- `C` 只在 `L_p < 0.7 µs` 且 `L > 6·L_p` 时赢 ⇒ **A2 上不现实**。

### 2.4 host 侧清零到底算不算时间

我们既有的判题协议结论是：`msprof op` 只统计 kernel 本身的执行耗时（`iterations=5` 取平均），**host 侧的 `aclrtMalloc` / `aclrtMemsetAsync` / `aclrtMemcpy` / launch 全不计入**。这条对路径 A 至关重要——它把"清 32 KB 累加槽"变成**免费**。

但这是**判题口径级别的承重假设**，必须做一次对照实验确认（§7 的 V3）。**如果它不成立**：核内 `InitGlobalMemory` 清 4 KB 要 ~0.2–0.5 µs，但**每轮清零都需要在"上一轮所有核读完"之后** ⇒ 每轮多一次 barrier ⇒ 路径 A 变成 `2L + t_at + 1.1`，n=256 时 16 次 barrier 直接判死 ⇒ **退路径 D**。

---

## §3 Q3：核实"512 B 同地址串行"，以及 40 核共读 160 KB 的真实带宽

### 3.1 官方原文（逐字）与适用范围

【官方文档】`docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.md`（页面标题《避免同地址访问》，HTML：<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html>）

> 【描述】MTE2、MTE3、Scalar 等单元访问 Global Memory 数据时，其地址请求会按照 **512 字节粒度对齐**后进行处理。当同时访问 Global Memory 的数据，且**地址处于连续的 512 字节范围内**时，由于数据一致性的原因，**多个请求会被串行处理**，进而影响数据搬运效率。
>
> 当前算子执行机制保证用户核函数（Kernel）入参（包括 Workspace/Tiling）的地址 **512 字节对齐**，因此开发者只需要根据地址的偏移量即可判断两个地址是否会落入连续的 512 字节范围内。
>
> ……同时发出读写请求，尽管 addr0~addr5 是多个不同的地址，但因为落在连续的 512 字节范围内，**被视为同一个地址请求**，此时这几个数据请求会被串行处理，数据访问效率会降低。**同地址访问的影响受同时访问的核数影响，同地址访问的核数越多时，串行导致的性能劣化越严重。**

**适用范围（官方 NOTE 逐字）**：`Ascend 950PR&950DT`、`Atlas A3 系列`、**`Atlas A2 系列`** —— 三个都适用，**我们踩得到**。

**为什么是 512 B**：因为 A2 的 **L2 Cache Line 就是 512 B**（§1.6 官方表），而"数据一致性的原因"指的就是同一 L2 line 的并发请求必须在 L2 控制器里排队做一致性检查。

**修复方法（官方给的唯一方法）**：**调整数据访问顺序**，让不同核在同一时刻访问不同的 GM 地址段：

```cpp
uint32_t blockGroupStart = (mBlockIdx / numBlocks) * numBlocks;
uint32_t curMBlockIdx = blockGroupStart + (mBlockIdx + blockIdx) % numBlocks;
```

**对我们直接的应用**：`S` 是 4 KB = **8 个 512 B 窗口**。40 个核如果同时读同一块 4 KB，每个窗口要被 40 个请求排队（理论 40 倍串行）；**按 `blockIdx % 8` 轮转 512 B 子块顺序**，可以把并发压到 5 个请求/窗口（理论 8 倍串行）。**这是一个几乎零成本的优化，必须做。**

### 3.2 官方实测数字（这是全库唯一能定量的东西）

【官方实测】`examples/01_simd_cpp_api/05_best_practices/04_memory_access/data_copy/README.md` §"优化点4：多核同地址访问冲突规避"（`README.md:336-390`）：

场景：`Tensor=[6144,512]` half（= **6,291,456 B = 6.29 MB**），`Tile=[128,64]`，**48 个核，每核完整载入一遍整个矩阵**（即 48 核**同址冗余读**），UB 路径（GM→UB）：

| 场景 | 配置 | Task Duration (µs) | `aiv_mte2_time` (µs) | 端到端提升 |
|---|---|---|---|---|
| 7 | 所有核**按相同顺序**完整载入 | **539.42** | **474.717** | 基线 |
| 8 | 所有核**错开分片顺序**完整载入 | **328.88** | **307.38** | **+64.0%** |

同表还给了 GM→L1（24 核）：278.56 µs → 221.34 µs（+25.8%）。

**换算成聚合带宽**（总流量 = 48 × 6.29 MB = **302.0 MB**）：

| 场景 | `aiv_mte2_time` | **聚合带宽** | 相对 GM 峰值 1.8 TB/s | **单核有效带宽** |
|---|---|---|---|---|
| 7 同序（同址冲突） | 474.717 µs | **636 GB/s** | 35.3% | **13.25 GB/s** |
| 8 错序（轮转后） | 307.38 µs | **983 GB/s** | 54.6% | **20.48 GB/s** |

**这张表是本报告最有价值的一条实验数据**，它一次性回答了三个问题：

1. **同址冲突是真的，量级约 1.55×**（474.7/307.4 = 1.54），端到端 1.64×。**不是 40 倍**——硬件不是傻排队，而是有合并/流水。
2. **48 核共读同一片数据的聚合带宽上界 ≈ 636–983 GB/s**（0.64–0.98 TB/s），**远低于 GM 峰值 1.8 TB/s**，也远低于 L2 的 5.2 TB/s。**这个数字才是"40 核共读一小块"应该用的带宽。**
3. **单核有效带宽 13–20 GB/s，远低于我们模型里的 35.6 GB/s**。这不是矛盾：35.6 GB/s 是**单核单条大块 DataCopy 的饱和值**，20 GB/s 是**48 核抢同一片数据时每核分到的**。

### 3.3 纠正 `W571_DATAFLOW.md` 的两处推论

`W571_DATAFLOW.md` 的原话是"GM 没有多核广播，同一 512 B 窗口的并发读会被串行"，**前半句结论对、后半句范围要收窄**：

| 原表述 | 核实结果 |
|---|---|
| "同一 512 B 窗口的并发读会被串行" | **对，官方逐字**（§3.1）。但"串行"的实测代价是 **1.54×**（同序 474.7 vs 错序 307.4 µs），不是 40× 或 8×。 |
| "40 核读同一份 160 KB 会撞带宽墙（6.4 MB ÷ 35.6 GB/s = 180 µs）" | **错，量级差 18 倍**。35.6 GB/s 是**单核**饱和带宽；40 核共读要用 **636–983 GB/s 聚合** ⇒ **6.67–10.3 µs**。 |
| "L2 = 192 MB 是假设" | **不是假设**：A2(2201) L2 = **192 MB**，Cache Line **512 B**，**核外共享**，官方表格（`cache_coherence.md:32`）。 |
| "L2 ≈ 7 TB/s" | 官方 A2/A3 建模取值是 **5.2 TB/s**（`data_copy/README.md:294`）。用 5.2 更保守。 |
| "512 B 对齐会掉到 70% 带宽" | 这条是另一页的（`transfer_larger_data_blocks`），与同址冲突是两件事，别混。 |

**另外一条被混淆的事实**：L2 是**核外共享**的，所以 40 个核读同一片数据**在一致性上没有代价**（"不考虑多个核之间的 Cache 副本不一致问题"）。160 KB 的工作集相对 192 MB 的 L2 是 0.08%，**首次 miss 之后全部命中 L2**。所以路径 B 的 6.55 MB 读**不是打 GM，是打 L2**——这解释了为什么它的实测等价带宽（983 GB/s）看起来"不高"：瓶颈不在介质，在**同址请求排队**（这正是官方那页说的事）。

### 3.4 对路径 A/B 的结论性数字

| 问题 | 答案 | 依据 |
|---|---|---|
| **40 核共读同一份 4 KB 要多久** | **0.3–0.8 µs**（160 KB 总量 ÷ 636 GB/s = 0.26 µs，但被单条 `DataCopy` 固定开销 0.16–0.35 µs 与链路延迟支配） | 【推断】基于 §3.2 官方实测 + §2.0 固定开销 |
| **40 核共读 160 KB（40 个 4 KB 槽）要多久** | **6.7 µs**（轮转，取 983 GB/s）/ **10.3 µs**（不轮转，取 636 GB/s） | 同上 |
| 有没有第三方对"多核共读同一片 GM"的独立测量 | **没有找到**。第三方材料只有单核数字（`MhcHeadCollapse` 仓库：单核 GM→UB **109 GB/s**、单核每条 DMA 1.3–1.9 µs），**没有任何多核争抢测量** | 【第三方实测】<https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B%E7%A1%AC%E4%BB%B6%E6%80%A7%E8%83%BD%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BB%B6%E8%BF%9F%E5%8F%82%E8%80%83.md> |
| "有没有读共享缓存的证据" | **有**：官方 L2 表 + 官方 L2Cache 复用实验（`data_copy/README.md` 优化点3：整块重复 vs 分片重复，模型 `301.99MB/1.8TB/s + 905.97MB/5.2TB/s`，实测贴合 L2 模型） | 【官方实测】 |
| 对路径 B 的最终含义 | B 的读回 **6.7–10.3 µs** + UB 合并 **1.4–3.7 µs**，合计 **9.1–14.4 µs**，是路径 A 的通信开销（`t_at + 0.9`）的 **1–20 倍** | §2.3 |

---

## §4 Q4：原子累加的坑（fp32、非确定性、DCCI）

### 4.1 `SetAtomicAdd<float>` 的硬限制（逐条）

| 限制 | 内容 | 后果 |
|---|---|---|
| **不清零** | 只做 `GM = GM + UB` | 累加槽必须预置 0（host `aclrtMemsetAsync`，不进计时） |
| **是状态不是参数** | 开后对所有 `UB→GM` 生效，直到 `DisableDmaAtomic()` | 忘了关 = 后面所有搬出都变累加。**官方示例前后都调** |
| **方向固定** | 只对 `UB/L1/L0C → GM` 生效 | GM→UB 方向没有原子 |
| **类型** | A2：`int8_t/int16_t/half/bfloat16_t/int32_t/float` | fp32 可用 |
| **不能与普通写混用** | 见 §4.3 | 非确定性"无条件"发生 |
| **A2 无标量原子** | `asc_atomic_add` 不支持 A2 | 想"每核加一个标量"也不行，只能走 DMA |
| **对齐** | `DataCopy` 的 GM 目标需 32 B 对齐（本场景 4096 B 天然满足） | 无实际影响 |

### 4.2 非确定性：官方给了**充要条件**

【官方文档】`docs/zh/api/SIMD-API/basic_api/atomic_operations/key_features.md`：**非确定性需要同时满足三个条件**：

1. 原子操作类型是 **add**；
2. 数据类型是 **float**；
3. **≥3 个 DMA 原子操作在飞**（in flight）。

另有一个**独立成因**（不需要任何条件）：**原子写与非原子写混用** ⇒ 一定非确定。

**我们用不用得着 Care？** 逐条对：

- 条件 1 ✔（add）、条件 2 ✔（float）、条件 3 ✔（40 核，每核 1 条，但全局 40 条在飞）。
- ⇒ **路径 A 是非确定的，这一点没有悬念。**

### 4.3 非确定性会不会威胁 `‖A − VΛVᵀ‖ ≤ 1e-4‖A‖` 这个判据

**先给结论：大概率安全，但这是本报告里最应该被实测盯住的一项，因为它不是"随机噪声"而是"系统性顺序误差"。**【推断，需实测】

定量估：

- 每个 `S[i][j]` 是 **40 项的 fp32 和**（40 个核各贡献一项，每项本身是 ~6.4 项的和）。
- fp32 eps = 1.19e-7。任意求和顺序的误差上界 ≈ `(m-1)·eps·Σ|s_k|`，m=40 ⇒ **≈ 4.6e-6 · (Σ|s_k| / |S|)**。
- 若各项**同号同量级**：`Σ|s|/|S| ≈ 1` ⇒ 相对误差 **~5e-6**。
- 若各项**正负强抵消**（`|S| ≪ Σ|s|`，即 `S` 接近奇异）：比例因子可以到 1e2–1e3 ⇒ 相对误差 **5e-4–5e-3** ⇒ **超过 1e-4 判据**。
- `S = VᵀX` 在 Householder 过程中，`V` 的列是反射向量，**不是**病态数据；但 `S` 有可能在某个 block 上接近低秩。**这是真正的风险点，不是理论杞忧。**

**放大链**：`S` → `C = TᵀST`（32×32，条件数通常温和）→ `X -= V·(T·S)`（这一步把误差乘上 `‖V‖`）→ 后续 7 个 block → 最终 `‖A − VΛVᵀ‖`。经验上这种链式放大约 10–100×。

**判定与缓解：**

| 方案 | 确定性 | 追加成本 |
|---|---|---|
| A（原子） | ✘ | 0 |
| **A′：8 条累加槽**（`blockIdx%8` 分组，每槽 5 核原子加；回读 8×4 KB = 32 KB，按固定树序合并） | ✘ 但**槽内只有 5 项** ⇒ 误差上界降到 `4·eps` ≈ **4.8e-7**，几乎无害；原子争抢同时降 5–8× | 回读从 160 KB → 40×32 KB = **1.28 MB** ⇒ **+1.3–2.0 µs** |
| B / C / D | ✔ | 见 §2 |

**如果实测发现误差贴边，A′ 是唯一"既保留原子性能又把误差压到 5e-7"的方案。** 建议默认就上 A′（32 KB workspace 而已），**用 1.3–2.0 µs 买掉一个 5e-4 量级的尾部风险**。

### 4.4 原子累加到 GM 之后，还要不要再 DCCI？

**不要。** 依据（【官方文档】`cache_coherence.md:619-627`，MTE3 随路原子与 DCache 一致性一节，逐字要点）：

> MTE3 随路原子的目标是 GM，**不会自动处理 Scalar DCache 中已有的副本**，因此需要关注以下关系：
> - 开启随路原子前，如果 GM 目标地址此前被**普通 Scalar** 写过，需要先确保 Scalar DCache 中的 Dirty 数据已经写回 GM；
> - 随路原子完成后，如果后续通过**普通 Scalar** 读取同一 GM 地址，需要处理读端 DCache 旧副本，并等待 MTE3 写 GM 完成。

也就是说：**只有"标量写过"或"标量要读"时才需要 `DataCacheCleanAndInvalid`。我们用 `DataCopy`（MTE2）回读 ⇒ 不需要任何 DCCI。** L2 与 GM 的一致性由硬件保证（`cache_coherence.md:459`："L2 Cache 与 GM 之间的数据一致性由硬件保证"）。

**但要注意一个"看起来无关"的坑**：软 `SyncAll` 的 `gmWorkspace`（官方要求"每个核 32 B，且初始化为 0"）如果用**标量**读写（`SoftSyncAllImpl` 就是标量写 1 + 标量轮询），就有 DCache 一致性问题——官方 `SyncAll.md:164-166` 明确要求 host 侧初始化或每核初始化全量。**用软 `SyncAll` 时不要偷偷用 `DataCopy` 去写那个 workspace**。

### 4.5 官方"确定性示例"的写法（可直接照抄的骨架）

官方确定性方案的核心是：**把"原子写"和"读回"用"跨核 flag + 核内流水同步"钉死，并且用 `WriteGmBypassDCache` 写标志**（绕开 DCache，避免 64 B 粒度随机覆盖）：

```cpp
WriteGmBypassDCache<int32_t>(flagGm + blockIdx * 32, 1);   // 每核 32 B 间隔，官方写法
SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
// 各核轮询其它核的 flag（标量读，需要时配 DataCacheCleanAndInvalid 或也走 Bypass）
```

⇒ **如果实测发现 `L_soft(SyncAll)` 太贵，`WriteGmBypassDCache` flag 轮询是合法的替代 barrier**（A2 支持，官方用它做跨核信号）。**但注意：每核 32 B 间隔 ⇒ 8 个核共用一个 512 B 窗口 ⇒ 20 个核会踩同址串行**。正确做法是**每核 512 B 间隔**（40 核 × 512 B = 20 KB，成本可忽略），这和官方示例的 32 B 有出入，是我们该改进的地方。

---

## §5 Q5：n=256 / n=200 的具体建议与 L 参数化决策规则

### 5.1 逐形状的总账（每次归约成本 × 迭代次数）

| n | b | 迭代次数 ⌈n/b⌉ | A: `L+t_at+0.9` ×次数 | B: `L+11.8` ×次数 | D: `5.5–8` ×次数 |
|---|---|---|---|---|---|
| 256 | 32 | **8** | `8L + 8t_at + 7.2` | `8L + 94` | **44–64** |
| 200 | 32 | **7** *(6 满 + 1 尾 8)* | `7L + 7t_at + 6.3` | `7L + 83` | **30–44** |
| 64 | 16 | **4** | `4L + 4t_at + 3.6` | `4L + 47` | **1.1–1.6** |
| 50 | 16 | **4** *(3 + 2)* | `4L + 4t_at + 3.6` | `4L + 47` | **0.9–1.3** |
| 16 | 16 | **1** | `L + t_at + 0.9` | `L + 11.8` | **0.14–0.2** |
| 15 | 15 | **1** | `L + t_at + 0.9` | `L + 11.8` | **0.12–0.18** |

（D 的重复次数按 `n·b²` 折到 n=256,b=32 的 8192 条上按比例缩放；b 变小时 b² 缩得更快。）

**读这张表的三个结论：**

1. **n ≤ 64 用 D，无脑用。** 0.1–1.6 µs 全核并行完成，**零 barrier、零 GM 流量、确定性**。任何 barrier 方案在这个量级都不可能赢（除非 L < 1 µs，而那要 `__mix__` 形态，反而更贵）。
2. **n = 200 / 256 才需要认真选 A 还是 D。** 分界线：`A < D` ⟺ `L + t_at < 4.6–7.1 µs`（n=256）、`< 3.4–5.6 µs`（n=200）。
3. **加大 b 是唯一能同时改善两者的旋钮**：`b=64` ⇒ n=256 只要 **4** 次归约，A 的 barrier 账单从 `8L` 砍到 `4L`，而 D 的指令数翻倍（16384 条 ⇒ 11–16 µs）⇒ **b 越大越偏向 A；b 越小越偏向 D**。

### 5.2 决策规则（L 参数化，可直接写进设计文档）

$$\boxed{\;
\text{选 A} \iff L + t_{at} \;\le\; 0.7\cdot T_D(n,b)\;-\;0.9
\qquad\text{否则选 D}
\;}$$

其中 `T_D(n,b) ≈ 1.2–1.8 × (n·b²/64) / 1.8\,\text{GHz}`，`L` = 一次 40-block 全核 barrier 的墙钟成本，`t_at` = 40 核向同一 4 KB 原子累加的串行化成本。

**分档表（直接查）：**

| 实测到的 `L` | 实测到的 `t_at` | 结论（n=256, b=32） | 结论（n=200, b=32） |
|---|---|---|---|
| ≤ 1 µs | ≤ 1 µs | **A**（`≤ 2.9 µs × 8 = 23 µs`，比 D 快 2–3×） | **A** |
| ≤ 1 µs | ≤ 4 µs | **A**（`≤ 5.9 × 8 = 47 µs`，与 D 持平） | **A**（与 D 持平） |
| 1–3 µs | ≤ 2 µs | **A**（`≤ 5.9 × 8 = 47 µs`，边界） | **A**（`≤ 5.9 × 7 = 41 µs`，边界） |
| 3–6 µs | ≤ 1 µs | **D**（`A = 8×(4~7) = 32–56 µs`，多数输） | **D**（略输） |
| **≥ 20 µs**（= 我们测到的 MIX 形态 23–92 µs） | 任意 | **D，且必须把算子保持在 `__vector__` 形态，禁止任何 barrier** | **D** |
| 任意 | **≥ 10 µs** | **D**（原子成为瓶颈） | **D** |

**一句话版本：`L + t_at ≤ 6 µs` 就走 A；否则走 D。中间地带（4–7 µs）优先选 D——因为 D 是确定性方案，省下的不只是时间，还有 §4.3 那个 5e-4 的尾部风险。**

### 5.3 其他必须一起决策的旋钮

| 旋钮 | 建议 | 理由 |
|---|---|---|
| **b 的取值** | 若走 A：**b 尽量大**（≥32，能到 64 就到 64），把 `⌈n/b⌉` 压到 4 | barrier 账单 ∝ ⌈n/b⌉ |
| | 若走 D：**b=32 是甜的**（b 减小省不下多少，b 增大会让 b² 爆炸） | T_D ∝ b² |
| **`__vector__` vs `__mix__(0,1)`** | **保持 `__vector__`**，除非实测证明 `L_hard < L_soft` | `__mix__` 才能开硬件调度模块，但我们测过的 MIX 形态同步是 23–92 µs；`__vector__` 下只能软 `SyncAll`，但至少没有 MIX 三段握手 |
| **原子槽数量** | 8 条（A′），除非实测 `t_at` 很小 | 见 §4.3 |
| **清零** | host 侧一次清 32 KB（A′） | 不进计时（需 V3 验证） |
| **回读顺序** | 按 `blockIdx % 8` 轮转 512 B 子块 | 官方推荐，零成本 |
| **barrier 前流水** | `PipeBarrier<PIPE_MTE3>()`（或 `SetFlag/WaitFlag<MTE3_S>`） | A2 不支持 `SyncAllConfig`，必须手动保证原子写先落地 |
| **计数器上限** | ⌈n/b⌉ ≤ 15 | 模式 0 官方硬限制 |

---

## §6 与既有 W571 结论的对齐与修正

| 既有文档 | 原结论 | 本次核实 | 处理 |
|---|---|---|---|
| `W571_SYNC_ORCH.md` | "**A2 无标量原子**" | **精确化为**：A2 无**标量原子接口**（`asc_atomic_add` 等不支持），但**有 DMA 随路原子** `SetAtomicAdd<float>`，且官方把它当跨 AIV 汇合的推荐做法 | **必改**：原表述会被误读成"A2 不能做原子归约"，方向性错误 |
| `W571_SYNC_ORCH.md` | "`SyncAll` 在 20 block 挂住" | **定位到官方成因**：硬 `SyncAll<true>()` / `asc_sync_inter_*` 要求核函数用 `__mix__(0,1)`，用 `__vector__` 时"硬件不会开启调度模块" ⇒ 死锁。另有官方约束"numBlocks 必须 ≤ 实际核数，否则多轮调度插入异常同步导致卡死" | **必改**：给出两条独立的死锁成因与解除条件 |
| `W571_SYNC_ORCH.md` | "b=32 ⇒ P=8 次 barrier" | **对**，且 **8 ≤ 15**（模式 0 计数器上限），安全 | 保持，补上 15 次上限 |
| `W571_DATAFLOW.md` | "GM 没有多核广播，同一 512 B 窗口的并发读会被串行" | **对（官方逐字）**，但实测代价是 **1.54×**（同序 474.7 vs 错序 307.4 µs），不是几十倍 | 保持结论，补量化 |
| `W571_DATAFLOW.md` | "40 核读 160 KB ⇒ 6.4 MB ÷ 35.6 GB/s = 180 µs" 式的外推 | **错**：35.6 GB/s 是单核饱和带宽；多核共读要用 **636–983 GB/s** ⇒ **6.7–10.3 µs** | **必改**（这条会直接导致错误的技术选型） |
| `W571_DATAFLOW.md` | "L2 ≈ 7 TB/s，192 MB 是假设" | **192 MB 是官方值**（`cache_coherence.md:32`）；官方 A2/A3 建模用 **5.2 TB/s** | **必改** |
| `W571_DATAFLOW.md` | 512 B 对齐掉到 70% 带宽 | 属实，但**是另一条优化规则**（`transfer_larger_data_blocks`），与同址访问冲突无关，**不要混用** | 加注 |
| `W571x_MTE2_OVERHEAD.md` | DataCopy 固定开销 0.16–0.35 µs/条、饱和 35.6/37.0 GB/s | **全部成立**，本次直接沿用 | 保持 |
| （新增） | — | **A2 L2 = 192 MB / 512 B Cache Line / 核外共享**；GM 峰值 **1.8 TB/s**；L2 **5.2 TB/s**；L2 Cache 复用实验模型 | 新增事实 |

---

## §7 未证实清单 + 验证计划（不改 kernel）

### 7.1 未证实清单（按风险排序）

| # | 未证实的事 | 为什么重要 | 现在的把握 |
|---|---|---|---|
| **U1** | **`L` = 40 block 软 `SyncAll` 的墙钟成本** | 它是 A/B/C 三条路径的公共加数；`8L` 直接决定总预算 | **零把握**。仅有 MIX 形态 23–92 µs 的旁证，跨 4 倍误差带 |
| **U2** | **`t_at` = 40 核向同一 4 KB 原子累加的串行化成本** | 决定 A 是否可行（`t_at ≥ 10 µs` ⇒ 直接判 D） | **零把握**，无任何公开数据 |
| U3 | host 侧 `aclrtMemsetAsync` 是否真的不进判题计时 | 若不计时 ⇒ A 的清零免费；若计时 ⇒ A 每轮多一次 barrier ⇒ **判 D** | 【推断，来自既有判题协议】需对照实验 |
| U4 | `L_hard`（`__mix__(0,1)` + 模式 0）是否比 `L_soft` 便宜 | 若便宜 3× 以上，值得为此改算子形态 | 零把握；MIX 形态的 23–92 µs 是**反向**证据 |
| U5 | fp32 原子累加的顺序误差在本问题上的实际量级 | 决定是否需要 A′（8 槽） | 上界算术已给（5e-6 ~ 5e-3），**实测值未知** |
| U6 | 40 核共读同一 4 KB 的真实耗时（0.3–0.8 µs 是外推） | 影响 A 的回读项 | 官方 48 核数据外推，误差 ~2× |
| U7 | `SyncAll` 软同步在 40 block 下是否真的不卡死（官方只给"numBlocks ≤ 实际核数"） | 卡死 = 0 分 | 需要实测；`GetBlockNum()=40` 时须确认实际 AIV 数 ≥ 40 |
| U8 | CANN 9.0.0 是否还导出 `WholeReduceSum`/`BlockReduce` 旧名 | 只影响 API 选型 | master 已删；9.0.0 大概率保留（hostsim 模型基于 9.0.0 给出了旧名）【未证实】 |
| U9 | `ReduceSum` Level 2 的 `count=1024` 实际指令数 | 只在需要标量时有影响 | 由官方实现推算 2–3 条 |
| U10 | A2 上 `SetStoreAtomicConfig` 支持但标量 `asc_atomic_add` 不支持，二者矛盾 | 里子是"A2 有原子硬件但没暴露标量接口"？ | **矛盾未解**，但两条官方表各自明确，按保守方向采用"标量原子不可用" |

### 7.2 验证计划（全部在 `%TEMP%` 下做微型 kernel，**不碰 `D:\cann2026\ref\big2\` 和任何 kernel 源码**）

**V1 · 测 `L`（软 `SyncAll` 在 40 block 的成本）** — 30 行
```
__vector__ kernel, block_num=40, batchmode
  loop K=1000 次:
      DataCopy 4 KB UB→GM（每核自己的槽，避免同址）
      SyncAll()                    // 软同步，gmWorkspace = 40*32 B，host 清零
      DataCopy 4 KB GM→UB
  用 msprof 取 Task Duration，与 K=0 的空转版本相减 ⇒ L = (T_with − T_without)/K
```
同时跑 `K=1` 与 `K=8` 两个变体，验证线性度（若非线性，说明有队列效应）。

**V2 · 测 `t_at`（40 核向同一 4 KB 原子累加的串行化）** — 25 行
```
__vector__ kernel, block_num=40, S_gm 由 host 清零
  变体 a: 每核 SetAtomicAdd<float>(); DataCopy(S_gm, ub4KB, 1024); DisableDmaAtomic();
          SyncAll(); DataCopy(ub, S_gm, 1024);
  变体 b: 同上但目标换成 8 条槽（blockIdx%8）         ⇒ 测槽数对 t_at 的影响
  变体 c: 同上但去掉 SetAtomicAdd（纯覆盖写）          ⇒ 得到"无原子"基线
  变体 d: 只 SyncAll 不搬运                            ⇒ 交叉验证 V1 的 L
  三者的差即 t_at 与同址串行化的净成本。
```
**变体 c 与 a 的差就是原子的代价；变体 b 与 a 的差就是"分槽"的收益。** 一次实验同时回答 U1/U2/U6。

**V3 · 验证 host 侧清零是否不计时** — 5 行
```
同一 kernel，两次 launch：一次前面带 aclrtMemsetAsync(32 KB)，一次不带。
若 op 耗时相同 ⇒ host memset 不计时（U3 成立）。
```

**V4 · 验证硬同步的形态门槛与死锁成因** — 20 行（危险，单独跑）
```
kernel A: __vector__  + SyncAll<true>()     ⇒ 预期卡死（复现既有现象，加超时 30 s）
kernel B: __mix__(0,1) + asc_sync_inter_arrive/wait(PIPE_MTE3)  ⇒ 预期正常
kernel C: __mix__(0,1) + SyncAll<true>()    ⇒ 预期正常，测 L_hard
```
**必须加超时**（既有事故就是挂住），并确认 `npu-smi info` 后进程能杀干净。

**V5 · 验证路径 D 的真实指令开销** — 40 行
```
单核 kernel：把 n=256,b=32 的 S=VᵀX 用 8192 条 Axpy 算出来（数据全在 UB），
外层循环 100 次，测单次耗时 ⇒ 校准"1 条向量指令多少 ns"。
再跑 32 项独立链 vs 1 项串行链两个变体 ⇒ 校准 ILP 收益。
```

**V6 · 验证误差（U5）** — 无需上板
```
用 numpy 模拟 40 项 fp32 求和在随机顺序 / 固定顺序 / 8 槽（5 项）下的差异，
把 S 的扰动灌进完整的 blocked Householder 参考实现，看 ‖A−VΛVᵀ‖/‖A‖ 的分布尾部。
（这一步能在补丁前就把 §4.3 的风险定量掉，成本最低，建议第一个做。）
```

**顺序建议：V6（纯 CPU，10 分钟）→ V3（5 分钟）→ V1+V2（一并做，1 小时）→ V5（30 分钟）→ V4（最后，有风险）。**

---

## §8 一页决策表

### 8.1 原语选型

| 需求 | 用什么 | 不要用什么 |
|---|---|---|
| 核内一片数→标量 | `ReduceSum(count)` | 别指望它是 1 条指令（2–3 条 + 2 barrier） |
| 核内**每个 32 B 块**各出一个和 | `ReduceDataBlock`（旧 `BlockReduce`） | — |
| 核内**每 repeat** 各出一个和 | `ReduceRepeat`（旧 `WholeReduceSum`） | 它**不做跨 repeat 合并** |
| 核内 1024 个数**逐元素**沿 40 槽求和 | 手写 `Add` 循环（4–8 个累加器打散链） | **没有任何原语能做** |
| 跨核汇合（只要结果对） | `SetAtomicAdd<float>` + 1 barrier | 别用标量原子（A2 不支持） |
| 跨核 barrier（`__vector__`） | **软 `SyncAll`**（`gmWorkspace ≥ blockNum*32 B`，**必须初始化为 0**） | 别用 `SyncAll<true>()` ⇒ 死锁 |
| 跨核 barrier（硬件） | `__mix__(0,1)` + `asc_sync_inter_arrive/wait(PIPE_MTE3, fid)`，**≤15 次** | 别在 `__vector__` 里用 |
| 便宜的跨核信号 | `WriteGmBypassDCache`（**512 B 间隔**，不是 32 B）+ 标量轮询 | 软 `SyncAll` 的每轮 1280 B 轮询 |
| 卡间 allreduce | `HcclAllReduce` + comm domain | **别想在单算子内用它** |
| 清 4 KB 累加槽 | host `aclrtMemsetAsync`（不计时）；退路 `InitGlobalMemory`（~0.3 µs） | — |
| 原子/标量混用后的一致性 | DMA 读**不用** DCCI；标量读要 `DataCacheCleanAndInvalid`（64 B 粒度，可能两次） | `DcciDst::CACHELINE_ATOMIC`（A2 不支持） |

### 8.2 路径选型（L 参数化）

| 条件 | 选择 | 预期成本（n=256） |
|---|---|---|
| `n ≤ 64` | **D（冗余重算）** | 0.1–1.6 µs，零 barrier |
| `L + t_at ≤ 6 µs` | **A′（8 槽原子 + 1 barrier + 32 KB 回读）** | `8L + 8t_at + 26` µs |
| `6 < L + t_at ≤ 12 µs` | **D** | 44–64 µs |
| `L + t_at > 12 µs`（含 MIX 23–92 µs 情形） | **D，且禁止任何 barrier** | 44–64 µs |
| `t_at ≥ 10 µs`（原子极慢） | **D** | 44–64 µs |
| 需要**绝对确定性**且 `L` 小 | **B**（只在 C 实现过重时才选；B 被 D 支配，慎用） | `8L + 94` µs |

### 8.3 落地顺序（不动 kernel 的 4 步）

1. **V6**：CPU 上把"40 项 fp32 非确定求和"对 `‖A−VΛVᵀ‖` 的影响跑出分布尾部（10 分钟，零风险）。→ 决定要不要 A′。
2. **V3 + V1 + V2**：一次上板拿 `L`、`t_at`、host 清零口径（1 小时）。→ 代入 §5.2 的分档表，确定 A 还是 D。
3. **V5**：校准 1 条向量指令的真实 ns（30 分钟）。→ 校准 D 的常数（5.5–8 这个区间的哪一端）。
4. **V4**：只在结论是 A、且必须用硬件 barrier 时才跑，**必须加超时**。

**在 1–2 完成之前，任何 kernel 改动都是赌博。** 【建议】

---

## 附录 · 引用清单

| # | 内容 | URL / 路径 |
|---|---|---|
| 1 | 同地址访问 512 B 串行（官方原文，适用 950/A3/A2） | <https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.md> |
| 2 | 官方 48 核同址冲突实测（474.717 / 307.38 µs）+ GM 1.8 TB/s + L2 5.2 TB/s + 分块/L2 复用实验 | `examples/01_simd_cpp_api/05_best_practices/04_memory_access/data_copy/README.md:144-390` |
| 3 | A2(2201) Cache 单元表：L2 192 MB / 512 B / 核外共享；DCache 64 B / 32 KB | `docs/zh/guide/programming_guide/advanced_programming/memory_model/cache_coherence.md:28-38` |
| 4 | 随路原子 vs Scalar 原子的分工与一致性分析（含 MTE3 随路原子一节） | `cache_coherence.md:606-640` |
| 5 | `asc_atomic_add` A2 **不支持** | `docs/zh/api/SIMD-API/c_api/atomic/scalar_atomic/asc_atomic_add.md:12` |
| 6 | `SetAtomicAdd` / `SetAtomicType` / `DisableDmaAtomic` 产品支持与约束 | `docs/zh/api/SIMD-API/basic_api/atomic_operations/{SetAtomicAdd,SetAtomicType,DisableDmaAtomic}.md` |
| 7 | 原子确定性的三条件 | `docs/zh/api/SIMD-API/basic_api/atomic_operations/key_features.md` |
| 8 | `SetAtomicAddImpl` 内部实现（`set_atomic_add` + `set_atomic_f32`） | `impl/basic_api/dav_c220/kernel_operator_set_atomic_impl.h:46-58` |
| 9 | `asc_set_atomic_add_float` 的 A2 官方测试 | `tests/api/c_api/npu_arch_2201/simd_atomic/test_set_atomic_add_float.cpp` |
| 10 | `SyncAll` 软/硬形态、A2 不支持 config 形态、`__mix__(0,1)` 强制、numBlocks 卡死约束 | `docs/zh/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.md:5-190` |
| 11 | 模式 0 全核同步（`asc_sync_inter_arrive/wait`）：调度模块计数器、`__mix__` 强制、≤15 次、A2 上 wait 的 pipe 不生效 | `docs/zh/api/SIMD-API/c_api/sync/inter_core_sync/{asc_sync_inter_arrive,asc_sync_inter_wait}.md` |
| 12 | 四种核间同步模式与接口总表；**开篇业务示例 = AIV 原子累加 + 跨核同步 + 读取** | `docs/zh/api/SIMD-API/c_api/sync/inter_core_sync/inter_core_sync_overview.md:5-35` |
| 13 | `InitGlobalMemory` 的 A2 实现（1 Duplicate + N DataCopyPad + PipeBarrier） | `include/adv_api/utils/init_global_memory.h` + `impl/adv_api/detail/utils/init_global_memory/init_global_memory_v220_impl.h` |
| 14 | A2 存储规格（UB 192 KB、L1 512 KB、L0A/B 64 KB、L0C 128 KB、可用 UB = 192 KB − 256 B − 8 KB） | `docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.md:43-59` |
| 15 | `ReduceSum` A2 实现（FirstStep/SecondStep/FinalStep，2 个 PipeBarrier） | `impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h:683-745` |
| 16 | 我们自己的 CANN 9.0.0 API 行为模型（语义对齐用） | `D:\cann2026\tools\hostsim\kernel_operator.h:880-1000` |
| 17 | DataCopy 固定开销 0.16–0.35 µs/条、饱和 35.6/37.0 GB/s、16 KB 门槛、512 B 对齐 70%、bank 8 拍 | `D:\cann2026\ref\research\W571x_MTE2_OVERHEAD.md` §1.2/§1.5/§1.6 |
| 18 | 第三方单核实测（109 GB/s、1.3–1.9 µs/条），**无多核争抢数据** | <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B%E7%A1%AC%E4%BB%B6%E6%80%A7%E8%83%BD%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BB%B6%E8%BF%9F%E5%8F%82%E8%80%83.md> |
| 19 | HCCL `AllReduce` 的 comm domain / AI CPU 服务端 / rankSize=卡数 | `docs/zh/api/SIMD-API/.../{HCCL_communication,HCCL_usage,HCCL_template_params}.md` |
| 20 | 既有结论（判题口径、时间预算、L 的双峰） | `D:\cann2026\ref\research\{W571_N256_MASTER_SYNTHESIS,W571_DATAFLOW,W571_SYNC_ORCH}.md` |

---

## 附录 B · 一句话取舍

- **官方没有 AIV 之间的 allreduce；只能"写 GM + barrier + 读回"。**
- **A2 有随路原子（`SetAtomicAdd<float>`）、没有标量原子。**
- **4 KB 归约的第一选择是"原子累加 + 1 次 barrier + 回读"，唯一门槛是 `L + t_at ≤ 6 µs`；过不去就退"零通信冗余重算"。**
- **40 核共读 160 KB 是 6.7–10.3 µs，不是 180 µs —— 别拿单核 35.6 GB/s 当聚合带宽。**
- **`__vector__` + 硬 `SyncAll` = 死锁；这是既有"挂住"事故的根因。**
