# W571 跨核同步代价专报：`L` 是多少，n=256 该取什么 `b`

> 范围：Ascend 910B / Atlas A2（`__NPU_ARCH__ == 2201`），CANN 9.0.0 / asc-devkit master，
> 40 × AIV（64 fp32 lane，1.8 GHz，1 cycle = 0.556 ns）。
> 本文只回答"屏障值多少、能省多少、怎么测"；**不重述** block-WY 的算法推导（见
> `W571_N256_MASTER_SYNTHESIS.md`、`W571_SYNC_ORCH.md`）。
> 纪律：只读仓库，未改任何 kernel 源码；§7 的测量方案是**文字方案**，未执行。

---

## §0 六行结论（每行一条可执行判断）

1. **跨核屏障只有两条路**：硬件 `AscendC::SyncAll<true>()`（3 条指令、零 GM 流量）与软同步三参
   `SyncAll<true>(gm, ub, usedCores)`（GM 单调计数器轮询）。官方同步目录里**不存在**
   `AscendC::Barrier()`；`PipeBarrier` / `DataSyncBarrier` / `Dcci` / `SetSyncBaseAddr` 一律**不是**跨核等待，
   把它们当屏障会让"屏障预算表"整张算错。【官方文档 + 源码】
2. **硬件屏障的入场券是 `MIX_AIV_1_0`，不是 `AIV_ONLY`**：官方明说 Kernel 类型为 `KERNEL_TYPE_AIC_ONLY`/
   `_AIV_ONLY` 时"硬件不会开启调度模块，也就无法正常进行核间同步"⇒ 想用硬件屏障就必须落在 MIX 键位上；
   但 `__mix__(0,1)` 在非耦合架构上"等价于 `__vector__`"，即**只启 AIV 核**。【官方文档】
3. **"纯 AIV 无 MIX 税"有官方依据、无第三方实测**：实测的 +45~75 µs/调用税来自 AIC 被真正拉起并进入
   三段式；`MIX_AIV_1_0` 不拉 AIC ⇒ 预期只付 `L`、不付那 45~75 µs。置信度中低（见 §2.3）。
4. **`L` 没有可信公开数字**。本项目唯一读数（MIX 三段式 23~33 µs）已被证明混入三段式与 ±2% 噪声；
   工程区间取 **`L ∈ [0.5, 5] µs`，中心 ≈ 2.5 µs**（与既有 `b=32` 假设自洽），必须用一次单变量探针钉死。
5. **n=256 的 `b` 只需两档**：WY 额外功模型 + batch 共享屏障下，crossover 落在 `L = 1.1 / 4.5 / 18 µs`；
   `L ∈ [0.5,5]` 只能落 `b=32` 或 `b=64`。**`b=16` 应当排除**（要 `L < 0.28 µs` 才赢，物理上不可能）。
6. **今天 47.3 ms 里屏障占比是 0%**（n=256 至今 `parOk=false`、`SyncAll` 调用 0 次）⇒ "少屏障"不是
   n=256 当下的第一优先级；第一优先级是算法并行化，以及那笔 **1 142 µs"宽 launch 税"到底有没有被
   `msprof op` 计入**（见 §6.4、§7-A2）。

---

## §1 Q1：AscendC 全部"同步"原语清单与真实语义

### 1.1 官方分级（三类，互不替代）

来源：`https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/api/SIMD-API/basic_api/sync_control/system_sync_overview.md`
（表 1/表 2/表 3 原文）：核内同步 8 个接口、核间同步 5 组、任务间同步 2 个。
**该目录下没有 `Barrier()`，也没有 `DataCacheCleanAndInvalid` / `Dcci`**
（后者在 `basic_api/cache_control/`，是缓存维护 API，不属于"同步控制"一章）。

### 1.2 逐条对照表

| # | 原语 | 作用域 | 是否产生**跨核等待** | 实现机制 | 代价量级 | 证据 |
|---|---|---|---|---|---|---|
| 1 | `SetFlag / WaitFlag<HardEvent>`（ISASI） | 同核，不同 pipe | ❌ | 片上硬件事件（eventId 0–7） | ~10 cycle | 【官方文档】表 1 |
| 2 | `PipeBarrier<PIPE_X>` | 同核，同 pipe | ❌ | 排空该 pipe 队列 | pto 成本模型：仅当 `PIPE_V` 有在飞任务时计 `kVectorDrainCycles = 16` cycle | 【源码】`hw-native-sys/pto-isa` `include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp` |
| 3 | `DataSyncBarrier`（ISASI） | 同核 | ❌ | 内存访问栅栏（CCE `dsb` 语义） | 阻塞到之前的内存访问完成 | 【官方文档】表 1 |
| 4 | `Lock / Unlock` / `Mutex` / `AllocMutexID` | 同核，异步 pipe 间 | ❌ | 片上互斥 id | 同 SetFlag 量级 | 【官方文档】表 1 |
| 5 | `TQueSync` | 同核 | ❌ | 队列封装 | 0（编译期消除） | 【官方文档】 |
| 6 | **`CrossCoreSetFlag<mode,pipe>(flagId)` / `CrossCoreWaitFlag(flagId)`** | **跨核** | ✅ | **FFTS 硬件计数器**：每个 flagId 一个 0–15 计数器，所有参与核到齐后 +1，Wait 侧减 1 并放行 | 2 条指令；`Wait` 在 2201 上**阻塞该核全部流水** | 【官方文档】`CrossCoreSetFlag_ISASI.md` 约束说明 |
| 7 | **`SyncAll<true>()`（无参硬同步）** | **跨核，全部 AIV** | ✅ | `PipeBarrier<PIPE_ALL>` + `ffts_cross_core_sync(PIPE_MTE3, msg(0x0, 14))` + `wait_flag_dev(14)` | 3 条指令，**0 B GM 流量** | 【源码】`impl/basic_api/dav_c220/kernel_operator_sync_impl.h:384-388` |
| 8 | `SyncAll<false>()`（MIX 硬同步） | 跨核，AIC+AIV | ✅ | 三段：AIC `wait(12)`+`set(11)`+`wait(11)`+`set(13,mode2)`；AIV `set(12,mode2)`+`wait(13)` | 5 条指令/核 + 3 次全核会合 | 【源码】`:391-402` |
| 9 | **`SyncAll<true>(gm, ub, usedCores)`（软同步）** | 跨核，**可指定子集** | ✅ | GM 单调计数器 + 轮询（详见 §5.2） | ≈1.5–3 µs/次（40 块，§3.3 推算） | 【源码】`:63-113` |
| 10 | `IBSet(gt, buf, blockIdx, eventID)` / `IBWait(...)` | 跨核，**1 对 1** | ✅ | 向 GM 写 1 / 轮询读 1 | 2 次 GM 往返级 | 【官方文档】表 2；【源码】`kernel_operator_block_sync_intf_impl.h:146-228`（`__ib_set_stub`） |
| 11 | `InitDetermineComputeWorkspace` / `NotifyNextBlock` / `WaitPreBlock` | 跨核，**强制 blockIdx 升序** | ✅ | GM 信号量 | 同 #10 | 【官方文档】表 2 |
| 12 | `SetNextTaskStart` / `WaitPreTaskEnd` | **任务间**（SuperKernel 子 kernel） | ✅（跨任务） | FFTS 任务级 flagId 11/14 与 11/12/13/14 | 与本工程无关 | 【官方文档】表 3 + key_features flagId 表 |
| 13 | `SetSyncBaseAddr(config)` | 配置 | ❌ | **就是 `set_ffts_base_addr(config)`** | 0（不等待） | 【源码】`:507-509` |
| 14 | `DataCacheCleanAndInvalid<T>`（= `Dcci`） | 缓存维护 | ❌ | 逐缓存行 flush/invalidate | 标量操作，频繁调用显著变慢 | 【官方文档】`cache_control/`；in-repo 文档明说"`dcci` 刷新缓存行是标量操作，频繁调用影响性能" |
| 15 | `WriteGmBypassDCache` / `ReadGmBypassDCache` | 标量访存 | ❌ | 绕过 DCache 直读 GM | 官方：**"不经过 DCache，性能会较差"**，但免除一致性问题 | 【官方文档】`atomic_operations/key_features.md` |

### 1.3 "有硬件全局屏障单元吗？"

**有，但只做会合，不做顺序。** 依据：

- 模式 0/1/2/4 的同步由**硬件计数器**完成：官方原话"每个 flagId 都对应一个计数器……当调度模块感知到
  所有参与同步的核完成（调用了 `CrossCoreSetFlag`）同步后，会将计数器的值增加 1"。计数器范围 **0–15**，
  "如果调用 `CrossCoreSetFlag` 的次数超过 15 次，计数器的值超出该范围，则会异常报错，中断流程"。
  【官方文档】`CrossCoreSetFlag_ISASI.md`
- 同一段官方文字又说"当核函数类型为 `KERNEL_TYPE_AIC_ONLY` 或 `_AIV_ONLY` 时，**硬件不会开启调度模块**，
  也就无法正常进行核间同步" ⇒ 屏障能力绑定在**调度模块（FFTS）是否被拉起**上，不是无条件存在。
- **只有 barrier 语义，没有任意点对点顺序**：原子操作文档原文"由于当前未提供用于控制不同核之间执行
  顺序的硬件同步接口，因此确定性计算场景下的核间同步需通过软件仿真实现"，随后给的是
  `IBSet/IBWait` 或 GM 信号量轮询。【官方文档】`atomic_operations/key_features.md`
- **软同步（#9）是纯 GM 轮询，无硬件参与**。所以"硬件屏障 / 软件轮询"这条二分法成立，但真正的硬件
  屏障只有 #6/#7/#8 三条，且都是"全员会合"，**无法表达"任意 10 个核会合"**（见 §6.5）。

### 1.4 `AscendC::Barrier()` 到底存不存在

**shim/第三方代码里出现的 `Barrier()` 不是官方跨核 API。** 官方"核内同步"目录只有
`TQueSync / SetFlag-WaitFlag / PipeBarrier / DataSyncBarrier / Mutex / Lock / Unlock / AllocMutexID /
ReleaseMutexID` 九项，**没有 `Barrier`**（`sync_control/intra_core_sync/intra_core_sync.md` 整页可核）。
若在某仓库看到 `Barrier()`，其来源只有两种：CCE 内建的 `barrier()/dsb` 宏，或作者自己写的自旋屏障。
本工程 `w387-par-canary` 用的就是**手写 epoch 自旋屏障**（`eigh/variants/README.md` 同段已言明），
它被批处理调度杀掉**不能**当作"`SyncAll` 不可用"的证据。【源码 + 官方文档】

---

## §2 Q2：`L` 的值——按证据等级分层

### 2.1 【官方文档明示】——只给机制，零数字

已翻遍 `asc.gitcode.com` 同步控制全章（7 页）+ `simd_builtin_keywords` + 原子/缓存两章：
**没有任何一处给出 SyncAll / CrossCoreSetFlag / wait_flag_dev 的 cycle 数或 µs 数**。官方只给：
语义、flagId 占用、计数器 0–15、`__mix__` 配置表、四条死锁前提。**这一条本身就是结论**：
`L` 不可能从文档里查到，只能测或推。

### 2.2 【第三方实测】——2016 年至今的公开语料里，没有一条 `SyncAll` 时延

检索路径与结果（全部记下来，避免后人重复劳动）：

| 来源 | 内容 | 能否给 `L` |
|---|---|---|
| arXiv 2505.15112《Parallel Scan on Ascend AI Accelerators》（910B4） | 明确使用"SyncAll: Synchronize all cube/vector cores"，MCScan 两相之间一次全局屏障 | ❌ 全文只出现 3 次 "barrier"，无任何时延数字 |
| 夜雨聆风《昇腾以 AICore 为中心的 DeepEP 细粒度并行实践》（A3） | 算子总 84 µs，AICore 实际传输仅 17 µs（20%），**"数据传输的 Flag 发送与校验耗时最高达 37.5 µs"** | ⚠️ 只能作**上界旁证**：多核 flag 往返在 A3 上是"几十 µs"级；但那是多 rank + 大规模 flag 阵列，不是 40 核 `SyncAll` |
| 昇腾社区 / CSDN / 知乎 / gitee / GitCode issue / b 站 | 反复出现"多核同步要小心""建议开 batchmode" | ❌ 无数字化实测 |
| `hw-native-sys/pto-isa`（华为自撰 ISA 文档仓） | `docs/isa/SYNCALL_zh.md` 给足语义（见 §5.1），`cce_costmodel_sync.hpp` 里 `ffts_cross_core_sync`/`wait_flag_dev` 直接 `EstimateConstCycles()`（**常数 1 cycle**） | ❌ 成本模型**根本没有建模跨核同步** |

> 结论：**"`L` 是 X µs"这句话目前没有任何可信公开出处。** 谁引用"25~35 µs"，请先看
> `work\w549\HANDSHAKE_LATENCY.md` M5：该区间的原始出处是"(父级给定，本报告一律用 30 µs)"，
> 差值"被 ±2% 抖动淹没"，**不是实测点估计**。

### 2.3 `KERNEL_TASK_TYPE_MIX_AIV_1_0`（纯 AIV）vs `KERNEL_TASK_TYPE_DEFAULT`（AIV_ONLY）——有没有 MIX 税

这一问的**机制**是清楚的，**数字**是缺的。三层证据：

**(a) 官方：AIV_ONLY 根本没有核间同步能力。**
> "由于当核函数类型为 `KERNEL_TYPE_AIC_ONLY` 或 `KERNEL_TYPE_AIV_ONLY` 时，硬件不会开启调度模块，
> 也就无法正常进行核间同步。"　【官方文档】`CrossCoreSetFlag_ISASI.md`

⇒ 所以"纯 AIV 屏障"和"MIX 屏障"不是两个可选档位：**AIV_ONLY 档不存在**。对照表（原文表 3）：

| 模式 | 支持的 `__mix__` | 支持的 Kernel 类型 |
|---|---|---|
| 0（全核） | `__mix__(0,1)` / `(1,0)` / `(1,1)` / `(1,2)` | `MIX_AIV_1_0` / `MIX_AIC_1_0` / `MIX_AIC_1_1` / `MIX_AIC_1_2` |
| 1 / 2（核内） | 只 `(1,1)` / `(1,2)` | 只 `MIX_AIC_1_1` / `_1_2` |
| 4（AIC↔单 AIV） | 只 `(1,2)` | 只 `MIX_AIC_1_2` |

**(b) 官方：`MIX_AIV_1_0` 不启 AIC。**
> "在该修饰符生效的**非耦合架构**上，`__mix__(1, 0)` 等价于 `__cube__`，`__mix__(0, 1)` 等价于 `__vector__`。"
> 　　　　——【官方文档】`simd_builtin_keywords.md:230`（本机缓存行号）

⇒ `MIX_AIV_1_0` = "只启 AIV + 调度模块打开"。这是**唯一**能满足"纯 Vector 全核硬件屏障"的形态，
官方 `SyncAll.md` 的硬同步约束第 1 条也要求"纯 Vector 算子需使用 `__mix__(0,1)` 修饰，而不是 `__vector__`"。

**(c) 实测：MIX 税是真的，但量级是"每次调用 45~75 µs"，不是"每屏障 45~75 µs"。**
本机项目实测（`cann-eigh-w27\AGENTS.md` §5.3）：把 n=64 从 `AIV_ONLY` 路由到 `MIX_AIC_1_2`（**AIC 全程空转、
零 flag**），tc02 601→646（+45 µs）、tc05 +71 µs、tc08 +75 µs。即"MIX 键位起手就是 45~75 µs"。

**(d) 综合判断（本项目结论，标注置信度）**

| 命题 | 判断 | 证据级 | 置信度 |
|---|---|---|---|
| AIV_ONLY 下 `SyncAll` 不可用（会挂） | **真** | 【官方文档】 | 高 |
| `MIX_AIV_1_0` 只启 AIV、不启 AIC | **真** | 【官方文档】`__mix__(0,1)≡__vector__` | 高 |
| `MIX_AIV_1_0` 下单次硬件屏障**不付** 45~75 µs 的 AIC 参与税 | **大概率真** | 【推断】（AIC 未被拉起，无处可税） | 中 |
| `MIX_AIV_1_0` 仍要付**别的**固定税（batchmode、40 块 launch） | **真，且比 L 大得多**（+1 142 µs，见 §6.4） | 【本项目实测】 | 中高 |
| 有人公开测过"纯 AIV 屏障 ≈ X µs" | **没有**（§2.2 全表为空） | — | — |

> **给下游的一句话**：不要把"纯 AIV 无 MIX 税"当成已证事实写进排期；它是官方可推、实测缺失。
> 而比它更值钱、更危险的那笔钱是 **+1 142 µs 的宽 launch 税**——见 §6.4，那才是 n=256 的真敌人。

### 2.4 本项目唯一的数字化读数，以及它为什么不能用

| 读数 | 出处 | 为什么不能用 |
|---|---|---|
| `L_SyncAll ≈ 23 µs`（n=16）、`≈33 µs`（n=50） | K=1 vs K=8 差分，**MIX 三段式全核 `SyncAll`** | ①测的是三段式合计不是单段；②n=15/200/256 的差分为**负**（落在噪声里）；③MIX 本身带 45~75 µs 起手税 |
| n=64 的 `≈92 µs` | 同上 | 已知双趟 chase split 污染（544 vs 854） |
| "满核 `SyncAll` 一次 25~35 µs（上限 90）" | `eigh/variants/README.md:742` | 非实测，父级给定数字，见 `HANDSHAKE_LATENCY.md` M5 |

**可用的工程区间**（本文后续所有表格都用它）：`L_AIV-only ∈ [0.5, 5] µs`，中心 2.5 µs。
理由：`SyncAll<true>()` 是 3 条指令 + 1 次 PFTS 汇聚 + 1 次 `wait_flag_dev` 轮询，无 GM 业务流量；
下限 0.5 µs ≈ 900 cycle（两次片上消息往返 + 一次轮询粒度），上限 5 µs 已把"调度模块本身很慢"算进去。
**此区间是推断，不是测量**——§7-A1 给出把它钉死的唯一探针。

---

## §3 Q3(a)：少屏障 / 无屏障的方案对比（含临界不等式）

场景固定：n=256，**40 个 AIV，每核算一部分列，需要跨核归约一个 b×b = 1024 float（4 KB）的矩阵**，
每个 panel 至少一次"全员对齐"。记 `P = 40`（核数）、`t_p` = 一个 panel 在**单核**上的耗时、
`t_r` = 每核在本 panel 上产出的归约块搬运耗时。

### 3.1 四个方案的硬指标（4 列 + 判据）

| 方案 | 同步次数 | 冗余代价 | 实现复杂度 | 风险 |
|---|---|---|---|---|
| **A. 硬件全核 `SyncAll<true>()`**（推荐基线） | `⌈(n−1)/b⌉` = **8**（b=32） | 0 | ★（一行调用） | 必须 `MIX_AIV_1_0` + 40 块 + batchmode +16 MB workspace（§5） |
| **B. 软 `SyncAll<true>(gm,ub,usedCores)`** | 同上 = 8 | 0 | ★★（要 2 KB GM + 2 KB UB，且要清零） | 只支持 blockIdx `0..usedCores−1` 做参与者（源码硬约束，§5.2）；每次 ≈1.5–3 µs |
| **C. 冗余重算（每核独立算完整 panel）** | **0** | panel 工作量 ×P，**墙钟只 ×1**（各核并行算同一份） | ★（删掉屏障即可） | 走位必须与参考实现**逐位一致**，否则 12 格全废；code size 涨，UB 变紧 |
| **D. `SetAtomicAdd` 随路归约 + 1 次屏障** | 仍 = 8（**只删归约级，不删屏障**） | 0 | ★★ | fp32 非确定性（官方三前提），与"逐位一致"直接冲突 |
| **E. 树形归约（log₂40 ≈ 6 级点对点）** | `6×8 = 48` | 0 | ★★★ | flagId 只有 16 个、单 flagId 连发 >15 次会**硬报错**；且 2201 上 `CrossCoreSetFlag` 连发**不保证顺序** |
| **F. GM 标志轮询 + `Dcci`（手写）** | 8 轮 × ≥2 次 GM 往返 | 0 | ★★ | 走 `GetValue/SetValue` 必须配 `DataCacheCleanAndInvalid`；走 `*BypassDCache` 官方说"性能会较差" |
| **G. 用 cube 做归约（AIC 读 40 份部分和）** | 8（AIC↔AIV 各 2 次 mode-2） | 0 | ★★★ | 一旦拉 AIC ⇒ **必付 MIX 税**（实测 45~75 µs 起手），且 2201 上 `CrossCoreWaitFlag` 阻塞全部流水 |
| **H. 异步/流水重叠** | 不减次数，试图把 `L` 藏进计算 | 0 | ★★★ | **2201 上做不到**：`CrossCoreWaitFlag` 的 `pipe` 参数无效，"无论取值为何都默认阻塞全部流水的后续指令"（官方原文）⇒ 屏障期间 MTE2 预取也被卡住 |

### 3.2 临界不等式：冗余重算 vs 屏障

把"每核重算整个 panel"记为一轮。则：

```
冗余一轮的墙钟      = t_p                      （P 个核各算一遍，同时进行，墙钟 = 单核耗时）
屏障一轮的墙钟      = t_p / P + L
⇒ 冗余胜  ⟺  t_p  >  t_p / P + L
        ⟺  L  >  t_p · (1 − 1/P)  ≈  t_p          （P = 40 时 (1−1/40) = 0.975）
```

**结论（可执行）**：只有当**一次屏障比"单核算完整个 panel"还贵**时，冗余才划算。
代入 b=32、n=256：panel 工作量 ≈ `2·n·b² = 524 kFLOP`；在 2201 上这块主要是**有依赖的向量语句**，
按 17.7 ns/条 × 约 6 条/列 × 32 列 ≈ **3.4 µs**（单核）。于是：

- 8 轮冗余总代价 ≈ `8 × 3.4 = 27 µs`（等于整个 FLOP 下界 24 µs！）
- 8 轮屏障总代价 ≈ `8 × L`，拿 `L = 2.5 µs` 算 = 20 µs

⇒ **`L=2.5 µs` 时两者打平；`L < 3.3 µs` 时屏障胜。** 用 `L ∈ [0.5,5]` 的区间说：
只有区间的**最上端**才让冗余重算有意义，而这最上端恰恰是 §2.4 里最不可能的那一端。
**结论：方案 A/B 优先，C 只作为"万一 L 真的 >5 µs"的后备。**

### 3.3 顺带推算软屏障 `L_soft`（本报告唯一"可算出来"的同步时延）

源码 `kernel_operator_sync_impl.h:63-113`，一次软屏障 = ：

```
① PipeBarrier<PIPE_ALL>()                                      (line 70)
② 本核槽位读改写：GM→UB(32B) → +1 → UB→GM(32B) + 4 个 pipe flag  (line 83-96)
③ while(true)：GM→UB 读 totalBlocks×32B → MTE2/S flag → totalBlocks 次"依赖型"UB 标量读(ClcSyncCount)
   → S/MTE2 flag → 比较                                  (line 97-112)
```

40 块时：③ 每轮读 1280 B，且 `count += ...` 是**串行依赖链**，40 次 × 2.83 cycle ≈ 113 cycle ≈ 63 ns；
真正的成本是**两次串行化的 GM 往返**（②一次、③至少一次，被 `SetFlag/WaitFlag` 强制全序）。
⇒ `L_soft ≈ 1.5–3 µs（40 块）`，且**随 totalBlocks 线性增长**（不同于硬件屏障）。
【推断，依据源码结构与 GM 往返量级】

---

## §4 Q3(b)：4 KB（b×b = 1024 float）跨核归约的具体落地

### 4.1 40 核各产出一份 4 KB 部分和，怎么合

| 做法 | 需要几次"等着别人" | GM 流量（每 panel） | 结论 |
|---|---|---|---|
| 40 份全写 GM，1 次屏障，然后**每核自己读全部 40 份**（160 KB） | **1 次**（屏障） | 写 160 KB + 每核读 160 KB | 读放大 40×，但 GM 带宽 1.6 TB/s ⇒ 160 KB/核 = 0.1 µs，**完全可接受**。**推荐**（最简单、逐位可控：按 blockIdx 顺序做加法即确定） |
| 40 份全写 GM，1 次屏障，**只让 block 0 合，再写回**，再来 1 次屏障 | **2 次** | 写 160 KB + 读 160 KB + 写 4 KB + 40×读 4 KB | 多一次屏障换掉 40× 读放大，不划算（读放大只值 0.1 µs） |
| `SetAtomicAdd` 随路累加 | 1 次（仍要，才能知道"累加完了"） | 写 160 KB（原子） | **省不了屏障**，只省归约级；且 fp32 加法不满足结合律 ⇒ 官方点名"非确定性"⇒ 与逐位一致冲突 |
| 树形 6 级 | 6 次 | 很小 | 6×L 换掉 0.1 µs 的读放大，**亏** |
| cube 归约 | 2 次 mode-2 + 1 次 mode-0 | 最小 | 拉 AIC ⇒ MIX 税 45~75 µs 起手，**亏** |

**判定**：`b×b` 只有 4 KB，**不值得为它做树形或原子**。归约用"全写 GM + 1 次屏障 + 每核自读 40 份"
（读放大 160 KB ≈ 0.1 µs 墙钟），或更好：**用 `vadd` 把 40 份累加搬进一次 4 KB 的向量归约**，40 个
`vadd`（每条 64 lane 需 16 repeat）≈ 40×16×2 cycle ≈ 1280 cycle ≈ 0.7 µs。都比一次屏障便宜一个量级。

### 4.2 因此，b 的选择**只**由"屏障轮数 × L"决定，不由归约代价决定

这是本节最重要的推论：归约（4 KB / 160 KB 量级）永远在**亚 µs**，而屏障在**µs**量级。
所以 §6 的 `b` 决策表**不需要**任何归约项，只需要 `W(b)`（额外做功）与 `⌈(n−1)/b⌉ · L` 两项。

---

## §5 Q4：`SyncAll` 的已知挂死条件（含官方原文与项目实测）

### 5.1 硬件路径（无参 `SyncAll()`）——4 条硬前提，缺一条**永久挂死**（不是变慢）

| 前提 | 内容 | 依据 |
|---|---|---|
| **P1** | `SetBlockDim == GetCoreNumAiv()`（= **40**） | 【本项目实测】40 块过（SID `6ae48bdc` 12/12）；**20 块 + 200 轮 `SyncAll` 挂死**（SID `6ae61001`：TLE、`termination=cpu_timeout`、`returncode=-9`）。`work\w525\n200mc\NOTE.md:272`、`eigh\variants\README.md:122-129` |
| **P2** | `SetScheduleMode(1)`（batchmode） | 【官方文档】`SyncAll.md` 约束："建议开启 batchmode 模式，使算子独占全部所需核资源，否则可能……导致死锁"，并给出 n−m 个核先跑、m 个核被别的流占住的完整死锁路径 |
| **P3** | 系统 workspace ≥ **16 MB** | 【本项目实测/官方文档】约束节要求 workspace 足够；本项目 `needGmWs = (n>64 && n<=256)` ⇒ n=200 拿 36 MB、n=256 拿 32 MB 才够 |
| **P4** | `KERNEL_TASK_TYPE(..., MIX_AIV_1_0)` 或 `KERNEL_TASK_TYPE_DEFAULT(MIX_AIC_1_2)` | 【官方文档】AIV_ONLY 下"硬件不会开启调度模块" |

> ⚠️ **P4 与工程纪律存在冲突，必须点名**：`cann-eigh-w27\AGENTS.md` §5.1 记载"按 key 写
> `KERNEL_TASK_TYPE(<literal key>, …)` 会被**静默忽略**，必须用整 TU 的 `KERNEL_TASK_TYPE_DEFAULT(...)`"，
> 而 P1–P4 的表述却是"per-key `KERNEL_TASK_TYPE(key, MIX_AIV_1_0)` 就能过"。⇒ **canary-4 那次 12/12
> 到底跑在 `MIX_AIV_1_0` 还是回落到 `AIV_ONLY`，从未验证**。若是后者，则"硬件屏障已在真机跑通"这个
> 结论的地基是空的（虽然它 12/12 通过是事实）。见 §7-A3。

### 5.2 软件路径（三参 `SyncAll`）——**单调计数器**，错一次就永不解除

源码 `kernel_operator_sync_impl.h:87-112` 的真实逻辑（不是"写 1 再读 1"）：

```
curValue = 自己槽位的旧值 + 1;             // 单调递增，永不归零
写回自己的槽位;
while (true) { sum = Σ(所有 totalBlocks 个槽位); if (sum >= totalBlocks * curValue) break; }
```

由此得到 4 条**源码级**硬约束：

| 约束 | 后果 | 依据 |
|---|---|---|
| **每个参与核必须调用完全相同的次数** | 少一次 ⇒ `sum` 永远差 `1`，`≥ totalBlocks*curValue` 永不成立 ⇒ **永久自旋** | 【源码】`:110` |
| **参与者必须是 `blockIdx ∈ [0, usedCores)`** | `sum` 只扫前 `usedCores` 个槽位；`blockIdx ≥ usedCores` 的核若也调用，会把自己的槽位写成非零但**没人读**，且自己永远等不到 ⇒ 挂死 | 【源码】`:49-58, 97-110`（`localSyncGM = gm + blockIdx*8`，`count` 只累加 `i < totalBlocks`） |
| GM 缓存 ≥ `GetBlockNum()*32 B` 且**必须初始化为 0**（host 侧或每核各自把**全部**槽位清零） | 初始非零 ⇒ 第一轮 `curValue` 就错位 | 【官方文档】`SyncAll.md` 约束 |
| `usedCores ≤ GetBlockNum()*GetTaskRatio()` | 否则同上第一行 | 【官方文档】`SyncAll.md` 约束 |

> **这条"参与者必须从 0 开始连续"是本次挖掘出的最有价值的实现细节**：它直接封死了
> "用官方软 `SyncAll` 做 4 组（blockIdx 10..19 之类）子集屏障"这条路（§6.5）。

### 5.3 公共约束（软硬通吃）

- **`numBlocks` 必须 ≤ 实际物理核数**，否则"框架进行多轮调度时会插入异常同步，导致核函数卡死"。
  【官方文档】`SyncAll.md` 约束节最后一条（软硬公共约束）
- **flagId 冲突**：硬 `SyncAll` 占用 `isAIVOnly=true` ⇒ **14**；`=false` ⇒ **11、12、13**。
  与 `SetNextTaskStart`(11,14)、`WaitPreTaskEnd`(11,12,13,14)、`Matmul`(`[0,2N−1]`)、
  Matmul+IBSHARE(15) 会撞。撞了不会报错，只会**随机挂**。【官方文档】`key_features.md` flagId 占用表
- **单 flagId 连发 >15 次 ⇒ 硬件报错中断**（计数器 0–15）。【官方文档】`CrossCoreSetFlag_ISASI.md`
- **同核连续 `CrossCoreSetFlag` 不保证顺序**（原文举 `flagId=1` 可能先于 `flagId=0` 执行）⇒ 不能用它编码顺序。
- **软硬都建议 batchmode**（多流并发 + 并发算子核数总和 > 物理核数 + ≥2 个算子都用核间同步 ⇒ 四条同时成立就死锁）。

### 5.4 有没有屏障超时机制

**没有。** 项目实测的失败签名就是"没有任何报错、直接 TLE"：
`termination=cpu_timeout`、`returncode=-9`（SID `6ae61001`）。
⇒ 任何屏障 bug 在判分口径下的表现都是**整行清零**（`latest` 模式 + `score_mode=1`），
不是"变慢"。这是 §7 所有方案都必须"探针末位提交"的原因。

---

## §6 Q5：n=256 的定量建议

### 6.1 模型与参数

| 量 | 取值 | 依据 |
|---|---|---|
| 40 AIV 的 FLOP 下界（n=256，全对称） | **24 µs** | 【推断·既有综合报告】`W571_N256_MASTER_SYNTHESIS.md`（≈9.2 TFLOP/s 峰值的 10%，已含 2201 无寄存器堆惩罚） |
| batch | **4** | 判分形状表 `(256,4)` |
| 判分顺序 | n=256 出现 2 次 / 12 格 | 同上 |
| blocked-WY 额外功 | `+2n²b` FLOP ⇒ 相对增量 `1.5b/n` | 【推断·标准 WY 定理】`W = I − VTVᵀ` 的 T 与 W 成形 |
| 屏障轮数 | `P(b) = ⌈(n−1)/b⌉` | 每 panel 1 次即够（`W571_SYNC_ORCH.md` 结论 4） |
| 参考实现耗时 | **1 096 µs** | 官方参考实测 |
| 我们当前耗时 | **47 300 µs** | 当前提交实测 |

```
T(b) = 4 · 24µs · (1 + 1.5b/256)  +  P(b) · L           ← 4 个矩阵共享同一组全核屏障
```

> **为什么可以"4 个矩阵共享屏障"**：模式 0 的硬件屏障本来就是"同步**所有** AIV 核"
> （官方原文，§1.3），那么"一次会合"的价钱与"几个矩阵在会合"无关。4 个矩阵的 n 相同、
> b 相同、panel 节奏相同 ⇒ 完全可以在每个 panel 里顺序处理 4 个矩阵，**只付一次 `L`**。
> UB 可行性：每核 256 行 × 32 列 × 4 B = 32 KB/矩阵，4 个 = 128 KB < 188 416 B 可用。
> 【推断，需 §7-A4 验证 UB 与 code size】

### 6.2 屏障预算表（`L` 为参数，单位 µs）

`W(b)` 与 `P(b)`：

| b | P | W（4 矩阵，µs） | L=0.5 | L=1 | L=2.5 | L=5 | L=10 | L=20 |
|---|---|---|---|---|---|---|---|---|
| 16 | 16 | 105.2 | 113.2 | 121.2 | 145.2 | 185.2 | 265.2 | 425.2 |
| **32** | **8** | **114.0** | **118.0** | **122.0** | **134.0** | **154.0** | **194.0** | **274.0** |
| **64** | **4** | **132.0** | **134.0** | **136.0** | **142.0** | **152.0** | **172.0** | **212.0** |
| 128 | 2 | 168.0 | 169.0 | 170.0 | 173.0 | 178.0 | 188.0 | 208.0 |
| 256 | 1 | 240.0 | 240.5 | 241.0 | 242.5 | 245.0 | 250.0 | 260.0 |

读法（对着表找最小列）：
- `L ≤ 1.1 µs` ⇒ **b=32**
- `1.1 < L ≤ 4.5 µs` ⇒ **b=64**
- `4.5 < L ≤ 18 µs` ⇒ **b=128**
- `b=16` 在任何 `L>0.28 µs` 下都输 ⇒ **排除**
- `b=256`（单 panel）只在 `L>18 µs` 且已经放弃追赶时才考虑

### 6.3 三个 `L` 区间 → `b` 与 n=256 策略（§8 决策表的正文推导）

| 区间 | 选 b | 预期 T | 策略 |
|---|---|---|---|
| **L < 1.1 µs**（乐观） | **32** | 118–122 µs | 直接上方案 A（硬件全核 `SyncAll`），4 矩阵共享屏障；这已经是参考实现的 9× |
| **1.1 ≤ L ≤ 4.5 µs**（现实区间，中心 2.5） | **64** | 134–152 µs | 同上但 b=64；panel 少、单 panel 重，反而不受 L 抖动影响（`L` 从 1 涨到 5，T 只涨 16 µs） |
| **L > 4.5 µs**（悲观，含"退化成软屏障"） | **128** | 178 µs 起 | 改走方案 B（软 `SyncAll`，2 次会合），并把"冗余重算 panel"重新提上桌（§3.2 的临界式此时才成立） |

**"若 L ≥ 20 µs，n=256 还能救吗？"——能，而且很轻松。**
即使按 `L=20 µs` 的极端悲观值，`b=128` 下 T ≈ **208 µs**，仍是参考实现 1 096 µs 的 **5.3×**，
更是当前 47 300 µs 的 **227×**。**n=256 的瓶颈从来不是屏障，而是 47.3 ms 里那 99.9% 的算法串行部分。**

### 6.4 真正会杀死 n=256 的那笔钱：**+1 142 µs 宽 launch 税**

- 实测来源：`work\w525\n200mc\NOTE.md:308` —「`w503-canary4` 实测：blockDim 40 + `MIX_AIV_1_0` 的任务税，
  n=200 那一格 = **+1 142 µs**」；`eigh\variants\README.md:136` 另记 n≤64 形态为
  「16 MB workspace 清零 +824 µs、满核 launch 税 +1 438~2 470 µs」。
- 量级对比：这笔税 **1 142 µs > 参考实现总耗时 1 096 µs**，是 §6.2 整张表里所有数字的 5~10 倍。
- **未解的关键疑点（§7-A2）**：这 1 142 µs 是**设备侧**时间（`msprof op` 会算）还是**host/dispatch** 时间
  （判分口径**不算**）？现有材料只有"保守照加"的推算，没有一次单变量实测。
  **如果它是 host 侧 dispatch，则整个"固定税"是不存在的假想敌**，§6.2 的表就是全部真相。
- 免费的验证路径：canary-4（SID `6ae48bdc`）在判分库里 12 格都有实测 `t` 值，把它与底座逐格相减即可，
  **不需要任何新提交**。

### 6.5 4 矩阵 × 10 核：这条路**走不通**（用官方 API 时）

题设方案："n=256 有 batch=4 ⇒ 4 个矩阵 × 10 核，而不是 1 矩阵 × 40 核"。三点判定：

1. **硬件模式 0 做不到子集**：模式 0 的定义就是"同步**所有**的 AIV 核"（官方原文），
   不存在"只同步 10 个"的硬件形态。
2. **软 `SyncAll` 也做不到任意子集**：它只对 `blockIdx ∈ [0, usedCores)` 求和（§5.2），
   所以只有"前 10 个核"能成组；第 2/3/4 组（blockIdx 10–19/20–29/30–39）**无法用官方接口表达**。
3. **收益也不对**：矩阵级并行的收益从来不是算力，而是"把 32 次屏障压成 8 次"——**这个收益
   §6.1 的"4 矩阵共享屏障"已经免费拿到了**（work 相同、屏障从 32 降到 8），而且不需要子集屏障。

⇒ **建议：不做子集屏障。** 用"全 40 核 + 4 个矩阵共享同一组 panel 屏障"，等价收益、零额外风险。
如果确实需要独立子集（例如 batch 之间 panel 节奏不同），唯一干净的办法是**手写 GM 信号量屏障**
（官方在原子操作文档里对 Mix/纯Cube 场景就是推荐这么干的），但那是 ★★ 复杂度 + 逐位风险，
在 `L ≤ 5 µs` 的前提下**没有收益**。

### 6.6 优先级重排（对既有结论的修正）

既有报告把"少屏障"列为最高优先级，其依据是"参考实现 1 096 µs 里 736–1 056 µs 是屏障"。
**该推理只对参考实现成立，对我们不成立**：

- 我们 n=256 的 47 300 µs 里，`SyncAll` 调用次数 = **0**（`parOk=false`，`eigh\variants\README.md` 实测
  "n=256 0 次"）⇒ 屏障占比 **0%**。
- n=200 是唯一打开过 40 核 + 1 次 `SyncAll` 的形状：14 922 → ≈8.0 ms（1.87×），
  其中 3 536 µs（24.3%）三对角化**完全串行**、QL 标量递推占 59%（`n200mc\NOTE.md` §9）。

⇒ **真实优先级**：①（算法）把 QL 标量递推与三对角化并行化 → ②（工程）搞清楚 1 142 µs 税是否计分
→ ③（同步）选 b。屏障是"并行化之后"的调参项，不是今天的瓶颈。

---

## §7 我不确定的（以及每个不确定怎么一次测掉）

> 全部方案都是**文字方案**。本报告未执行、未提交任何东西。项目纪律：判分为 `latest` 模式且
> `score_mode=1` ⇒ 任何一格非 Pass 会让整行归零，**所有探针只能在末位提交或纯本地跑**。
> 另：预测 Δ < 2% 在本平台不可测，下列方案都刻意把效应量做到 ≥ 20%。

### A1（最关键）：`L` 的真实值

**方案**（单变量，同一 kernel、同一 shape、只改 `K` 轮数）：
- 载体：n=200 的 40 核形态（**已知能 Pass 的唯一配方**：40 块 + `MIX_AIV_1_0` + batchmode）。
- 做法：`EighParSync()` 内改成 `for (int i = 0; i < K; ++i) AscendC::SyncAll();`，K ∈ {1, 4, 16, 64}。
- 取数：**必须取库里的实测 `t`，不能用 est 口径**；再对 `K` 做最小二乘，斜率即 `L`。
- 为什么比历史做法强：①单形状单变量（历史上是跨形状差分，噪声 ±2% 吞掉信号）；
  ②`ΔK=63` 时总效应 `63L ≈ 158 µs（若 L=2.5）` 对 8 ms 基线是 **2%**——**还是不够**，
  所以必须用 n=200 之外**更短的载体**，建议改用 n=64 或专门的 micro 变体（见 A1b）。
- **A1b（更好）**：做一个 `sync-bench` 微变体：空 kernel，只做 `K` 次 `SyncAll`，`K` 取 1 与 1001。
  斜率 = `L`，截距 = 起手税（顺带把 A2 一起测掉）。这是唯一能把 `L` 与固定税**分离**的实验设计。

### A2（第二关键）：+1 142 µs 宽 launch 税是否被计分、由什么构成

- **零成本路径**：查判分库里 canary-4（`6ae48bdc`）12 格实测 `t`，与底座同格相减。
  若差值 ≈ 0 ⇒ 税是 host 侧，不计分，§6 的表就是全部真相。
- **有成本路径**：A1b 的截距法——同一变体只改 `blockDim` 20 ↔ 40（并相应开关 `parOk`），
  斜率差即"每核 dispatch 成本"，截距差即"每启动税"。
- 顺带可分辨"16 MB workspace 清零"占比：把 `needGmWs` 强行开/关但**不做任何屏障**，
  若耗时跳 +800 µs 量级 ⇒ 是 memset；若不动 ⇒ 是 batchmode/调度。

### A3：canary-4 到底跑在哪个 KERNEL_TASK_TYPE 上

- 冲突：`AGENTS.md` §5.1 说 per-key `KERNEL_TASK_TYPE(<key>, …)` 被**静默忽略**；而 P1–P4 的 P4 写的正是
  per-key 写法。若实际生效的是 `KERNEL_TASK_TYPE_DEFAULT(MIX_AIC_1_2)`，那么它启动的是 **AIC+AIV**，
  §2"纯 AIV 屏障"的整条推理就没有真机证据。
- **判别实验（无提交成本）**：在本机 hostsim 里把 `KERNEL_TASK_TYPE_DEFAULT` 的值换成 `MIX_AIV_1_0`，
  编译产物里查 `GetTaskRatio()`/`blockDim` 语义；或直接在 kernel 里
  `if ASCEND_IS_AIC { printf("AIC ALIVE\n"); }` —— **AIC 是否被拉起一望即知**（打印不进判分，
  只本地/末位验证）。

### A4："4 个矩阵共享一组全核屏障"的 UB 与 code size 可行性

- UB：4 × (256×32×4 B) = 128 KB，加归约/中间量后是否仍 < 188 416 B，需实测 `TPipe` 分配。
- code size：编译悬崖约 **390 KB 源码 / 600 s**（`AGENTS.md`），4 份 loop 展开有撞崖风险。
- **方案**：先只把 batch 维做**串行循环**（不是模板展开），hostsim 跑 12/12 与逐位对拍，
  再看 `.o` 大小；真机只跑 n=256 一格（末位）。

### A5：纯 AIV 硬件屏障下"不付 45~75 µs MIX 税"

- A1b 的截距若 ≈ 45~75 µs ⇒ 税照付（则整个硬件屏障方案对 n=16/15 这类小形状**永久出局**）；
  若截距 ≈ 5~10 µs ⇒ 税务已被规避，小形状也能上多核。
- 这条**决定 n≤64 是否能重启多核**，比 `L` 本身对总分更值钱（小形状 8 格占 Σ 3.94~5.01）。

### A6：软屏障 `L_soft` 与"读放大 vs 屏障"的真实比例

§3.3 的 1.5–3 µs 是纯结构推算。若 A1b 也把 `usedCores` 从 40 降到 8 顺手测一遍，
就能拿到 `L_soft(totalBlocks)` 的斜率，从而验证"§4.1 读放大只值 0.1 µs"的判断。

### A7：n=256 的 25% NaN 悬崖

n=256 有一片"mode-1 聚类谱 ⇒ 25% NaN"的禁区，任何把 panel 结构改掉的方案都必须先在本地
12 格 + 逐位对拍上过关。**这一条不是同步问题，但它会让同步方案的收益归零，所以列在风险表里。**

---

## §8 一页决策表

### 8.1 主表：`L` 三区间 → `b` 与 n=256 打法

| `L`（单次 40 核 AIV 硬件屏障） | `b` | 屏障轮数 | 预期 T（4 矩阵共享屏障） | n=256 打法 | 备注 |
|---|---|---|---|---|---|
| **< 1.1 µs** | **32** | 8 | **118–122 µs** | 方案 A：`SyncAll<true>()` × 8，4 矩阵同 panel 共享 | 与既有 `b=32` 假设一致；参考实现的 9× |
| **1.1 – 4.5 µs**（中心 2.5） | **64** | 4 | **134–152 µs** | 同上，只换 `b`；**对 `L` 抖动最不敏感**（L:1→5 只涨 16 µs） | **推荐默认档** |
| **> 4.5 µs** | **128** | 2 | **178–208 µs** | 方案 B：软 `SyncAll`（2 次会合）；重新评估方案 C（冗余重算，§3.2 临界式此时成立） | 仍优于参考实现 5–6× |

**排除项**：`b=16`（需 `L<0.28 µs`）、`b=256`（需 `L>18 µs`）、子集屏障（§6.5）、
树形归约（§4.1）、原子归约（与逐位一致冲突）。

### 8.2 n=256 落地清单（按顺序做，每步都可单独回滚）

1. **先测 A2**（零成本：查 canary-4 判分库实测值）。若那 1 142 µs 是 host 侧 ⇒ 直接进第 3 步。
2. **再做 A1b 微变体**拿 `L` 与截距。**在这一步之前不要动 b**——既有报告的"先测 L 再定 b"依然成立。
3. 按 8.1 选 `b ∈ {32, 64}`，实现"4 矩阵共享一组全核屏障"的 panel 循环（batch 维先串行循环，不展开）。
4. 本地 hostsim 12/12 + 逐位对拍（含 n=256 的 NaN 悬崖格）。
5. 真机末位提交；单形状单变量；一次只改一个数。

### 8.3 一句话交接

> **`L` 未知但已被夹在 [0.5, 5] µs；`b=32/64` 二选一的差别只有 16 µs，两个都不会错到离谱；
> 真正需要先钉死的是那笔 1 142 µs 的宽 launch 税到底计不计分，以及 n=256 今天的 47.3 ms
> 里有 0 % 是屏障——所以同步不是 bottleneck，别再为它改算法。**

---

## 附录：证据索引（本文全部引用的原始位置）

**官方文档**（`https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/api/SIMD-API/basic_api/`）

| 文件 | 本文用到的内容 |
|---|---|
| `sync_control/system_sync_overview.md` | 三类同步总表；确认无 `Barrier()` |
| `sync_control/intra_core_sync/intra_core_sync.md` | 核内 9 个接口全清单 |
| `sync_control/inter_core_sync/SyncAll.md` | 三原型、软硬差异、约束（16 MB / usedCores / numBlocks≤物理核数 / batchmode 四条死锁前提） |
| `sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.md` | 模式-修饰符-类型对照表；**AIV_ONLY 无调度模块**；flagId 0–15 与计数溢出报错；单 flagId 连发不保序 |
| `sync_control/inter_core_sync/CrossCoreWaitFlag_ISASI.md` | 2201 上 `pipe` 参数无效、阻塞全部流水 |
| `sync_control/inter_core_sync/key_features.md` | flagId 占用表（11/12/13/14/15）；四种模式原理 |
| `atomic_operations/key_features.md` | **"未提供控制核间执行顺序的硬件接口"**；GM 信号量两种访问方式与"BypassDCache 性能较差"；fp32 原子累加非确定性三前提；`SetAtomicAdd` 流水为 `PIPE_S` |
| `cache_control/cache_control.md` | `DataCacheCleanAndInvalid` 属缓存维护，不属同步 |
| `guide/programming_guide/language_extension/simd_builtin_keywords.md`（`:230`、`:285-310`） | `__mix__(0,1) ≡ __vector__`；`__schedmode__(1)` = batchmode |

**CANN 源码**（`https://gitcode.com/cann/asc-devkit/blob/master/impl/basic_api/`）

| 位置 | 内容 |
|---|---|
| `dav_c220/kernel_operator_sync_impl.h:384-388` | 纯 AIV 硬屏障 = `PipeBarrier<PIPE_ALL>` + `ffts_cross_core_sync(PIPE_MTE3, GetffstMsg(0x0,14))` + `wait_flag_dev(14)` |
| `...:391-402` | MIX 硬屏障三段式 |
| `...:117-120` | `SYNC_AIC_FLAG=11 / SYNC_AIV_FLAG=12 / SYNC_AIC_AIV_FLAG=13 / SYNC_AIV_ONLY_ALL=14` |
| `...:63-113` | `SoftSyncAllImpl`：单调计数器 + `while(true)` + `count >= totalBlocks*curValue` |
| `...:494-505` | `NotifyEventImpl`/`WaitEventImpl`（`modeId` 被 `(void)` 丢弃，只用 flagId） |
| `...:507-509` | `SetSyncBaseAddr` = `set_ffts_base_addr` |
| `kernel_operator_block_sync_intf_impl.h:238-262` | 三参/无参 `SyncAll` 的分派 |

**第三方**

| 位置 | 内容 |
|---|---|
| `hw-native-sys/pto-isa` `docs/isa/SYNCALL_zh.md` | 屏障只保证"到达"，**不刷业务数据 cache**（须自己 `dcci`/`dsb`）；Soft 轮次必须严格对齐否则挂；参与者集合由编译/launch 决定，非参与者**不得调用** |
| 同上 `include/pto/npu/a2a3/SyncAll.hpp` | A2/A3 硬 AIV 屏障的三条指令（与 CANN 源码互证） |
| 同上 `include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp` | `ffts_cross_core_sync`/`wait_flag_dev` 记 `EstimateConstCycles()`（=1 cycle）⇒ **成本模型未建模跨核同步** |
| 同上 `agents/skills/pto-comm-performance-optimization/references/sync-algorithm-optimization.md` | "`dcci` 刷新缓存行是标量操作，频繁调用影响性能"；Barrier 合并/信号压缩等优化手法 |
| arXiv 2505.15112《Parallel Scan on Ascend AI Accelerators》 | 910B4 上"SyncAll: Synchronize all cube/vector cores"，MCScan 两相一次全局屏障；**全文无时延数字** |
| 夜雨聆风《昇腾以 AICore 为中心的 DeepEP 细粒度并行实践》 | 84 µs 总耗时中"Flag 发送与校验"最高 37.5 µs（多 rank，非 40 核 `SyncAll`） |

**本项目实测/文档**

| 位置 | 内容 |
|---|---|
| `work\w525\n200mc\NOTE.md:16` | 全 kernel 每核**恰好 1 次** `SyncAll`（n=200），其它形状 0 次 |
| `...:272` | 20 ≠ `GetCoreNumAiv()` ⇒ `SyncAll()` **永久挂死** |
| `...:308` | **+1 142 µs**：`blockDim 40 + MIX_AIV_1_0` 任务税（canary-4） |
| `...:191` | n=200 workspace `2×16 MB + min(batch,40)×2.004 MB = 36.01 MB` |
| `...:294-296` | 20 块 est 1.59× / 40 块 est 1.87× |
| `...:359-362` | 三对角化 3 536 µs（24.3%）完全串行；QL 8 594 µs（59%） |
| `cann-eigh-w27\eigh\variants\README.md:122-129` | P1–P4 四条硬前提；`6ae61001` 挂死 vs `6ae48bdc` 12/12 |
| `...:136` | n≤64 多核为负：16 MB 清零 +824 µs、满核 launch 税 +1 438~2 470 µs |
| `...:742` | "满核 `SyncAll` 一次 25~35 µs（上限 90）"= 非实测的坊间值 |
| `...:916-917` | `blockDim` 计的是 **AIV 块数**；n=200 零参 `SyncAll` 硬要求 40（间接自证、无单变量对照） |
| `cann-eigh-w27\AGENTS.md` §5.1 | per-key `KERNEL_TASK_TYPE` 被静默忽略（与 P4 冲突，见 §7-A3） |
| 同上 §5.3 | MIX 税实测 +45/+71/+75 µs（AIC 空转、零 flag） |
| `work\w549\HANDSHAKE_LATENCY.md` M3/M4/M5 | 23~33 µs 差分的可疑性；"25~35 µs"非点估计 |
| `CANNJudge-总库\01-核心资产\官方参考-cheevj\src\cheevj\kernel\cheevj_householder_n512_impl_part1.inc:100-105` | 官方参考的 `PanelBarrier` = `PipeBarrier<PIPE_ALL>` + **三参软 `SyncAll`** + `PipeBarrier<PIPE_ALL>`（每列一次） |
| 同上 `src/utils/kernel/c32/trsm.hpp:213-262` | 官方参考的点对点握手统一用 `<0x2, PIPE_MTE3>` 与 `<0x2, PIPE_FIX>`，**不同 flagId** |
| `ref\research\W571_N256_MASTER_SYNTHESIS.md` | 1 096 µs / 47 300 µs / FLOP 下界 24 µs / 全依赖下界 348 µs / 判分协议 |
| `ref\research\W571_SYNC_ORCH.md` | 既有同步结论（3 段式、flagId=14、P=⌈n/b⌉） |

---

*本报告只写了一个文件：`D:\cann2026\ref\research\W571_SYNC_COST.md`。未修改任何 kernel 源码，
未提交任何判分任务。*
