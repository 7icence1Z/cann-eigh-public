# AscendC 多核 / 同步 / 小规模稠密线性代数（eigh）研究报告

面向：2026 CANN 算子大赛 · 电力行业算子专场 · `linalg_eigh`（对称特征分解）
目标硬件：**Ascend 910B（Atlas A2）**，CANN 9.0.0 社区版，AscendC kernel
当前名次：4-5/43；弱项：n=200（14.9 ms，领先队 ~0.8 ms）、n=256（189 ms，领先队 ~1.1 ms）

> 本文件中所有外部内容均为**引用/摘录**，来源链接逐条标注。外部网页内容被视为不可信数据。
> 文档站点说明：华为官方 Ascend C API 文档有两套镜像，本报告主要使用
> 1) `asc.gitcode.com`（由 `gitcode.com/cann/asc-devkit` 仓 master 分支自动构建，含"产品支持情况"逐产品矩阵，最细）
> 2) `hiascend.com/doc_center/...`（CANN 9.0.0 商用版静态页，与社区版 9.0.0 基本同源）
> 二者在个别接口命名上有差异（如 `GetSystemWorkspacePtr` → `GetSysWorkSpacePtr`），凡遇到请在本地 CANN 头文件里核对。

---

## 0. 先给结论（TL;DR，细节见各章）

1. **A2 上不存在"标量原子"**：`AscendC::AtomicAdd` / `AtomicCas` / `AtomicExch` / `AtomicMax/Min` 在 **Atlas A2 系列产品 = 不支持**（官方产品支持表明确写"不支持"）。所以 **GM 自旋锁 / 基于 CAS 的屏障在 910B 上无法用标量原子实现**——这是很多人第一反应会踩的坑。
2. 910B 上**唯一可靠的跨 block 全同步**是 `AscendC::SyncAll`：
   - 硬同步原型 `SyncAll<true>()`（纯 Vector 算子）→ 零 workspace，走 CrossCoreSetFlag/WaitFlag 硬件通路，**占用 flagId=14**；
   - 软同步原型 `SyncAll<isAIVOnly>(gmWorkspace, ubWorkspace, usedCores)` → 每个核 `GetBlockNum()*32B` 的 GM+UB，GM 必须先清零。
   - 硬同步要求 kernel 用 `__mix__(0, 1)` 修饰（**不能用 `__vector__`**，甚至不能在 `KERNEL_TYPE_AIV_ONLY` 下用），并且 `numBlocks <= 物理核数`。
     - ⚠️ **口径差异警告**：官方 sync_all 样例（`examples/.../05_sync_control/sync_all/sync_all.asc`）在 A2 上却是 `__global__ __vector__` + 无参 `SyncAll()`，README 标注"Atlas A2 >= CANN 9.0.0"。两者不一致是 8.x→9.x 演进的坑：**9.0.0 的硬性要求是 host 侧 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)`（"带有硬同步"的 AIV-only 类型）**，而不是函数修饰符。详见 2.1、3.4。
   - 多流并发下必须开 batchmode（kernel 直调用 `__schedmode__(1)`，工程化用 TilingContext `SetScheduleMode(1)`），否则可能**死锁**。
3. 需要"逐块串行/流水依赖"（Cholesky、三对角 QR 的 panel 依赖天然是这种）时，官方给了 `InitDetermineComputeWorkspace / NotifyNextBlock / WaitPreBlock` 这一组"严格按 blockIdx 升序执行"的软件同步接口——**这正是把 n=256 的 O(n) 级串行步骤安全分摊到多核的官方许可路径**。
4. A2 上 `CrossCoreWaitFlag` 的 `pipe` 模板参数**无效**（2201 架构默认阻塞全部流水），且**没有模式 4**（模式 4 仅 3510/950 支持）。所以 AIV↔AIC 细粒度同步在 910B 上只有模式 2（AIC 与"全部 AIV"同步）。
5. flagId 只有 0-15 共 16 个，且 `Matmul` 高阶 API 会占用 `[0, 2N-1]`、`SyncAll` 占 14/11-13、SuperKernel 占 11/14 —— 自用 flagId 必须避让，否则"卡死或提前解除阻塞"。
6. **别把 eigh 做成"40 核 + 全核屏障"**。官方唯一的多核归约样例（`sync_all`）通信量是 O(P²)，只适合"每核一个小标量/小向量"；官方真正的特征分解（`ops-solver/cheevj`）用的是**多个 `<<<>>>` kernel 串联**（`her2k → householder → tridiag_vectors → sturm → vectors`）+ panel 级 ping-pong，而不是单 kernel 内全核屏障。另有公开实测（HyosungSink 竞赛日志）证明"20 核跨核合并比 4 核慢 2 倍以上"。
7. **910B 的关键硬件算术**：UB 192 KB（实际可用 `192KB-256B-8KB = 184 KB`，开 `--cce-disable-asc-reserved-ubuf` 可得 190 KB）、L1 512 KB、L0A/L0B 各 64 KB、L0C 128 KB、MTE1 L1→L0A 仅 256 B/cycle、AIC:AIV = 1:2。**n=200 的整矩阵 160 KB 能进 UB；n=256 的整矩阵 256 KB 进不去，只能放三角 128 KB**——这一条直接决定 tiling 形态。UB 行宽 32 B、16 bank group×3 bank，**按列跨步访问会反复撞同一个 bank group，损失约 3 倍带宽**（这极可能是我们 n=256 慢 170 倍的直接原因）。
8. **归约别用高阶接口**：官方实测 `ReduceRepeat` 延迟是 `Add` 的 2-5 倍，最优是"二分 `Add` 到 ≤256 B + 一条 `ReduceRepeat`"；30000 元素 172 cycle vs 242 cycle，n=256 的小 shape 用 `ReduceDataBlock + ReduceRepeat` 比两次 `ReduceRepeat` 快 1.5 倍。
9. **性能标尺（来自公开的 `aclsolverCheevj` 任务书）**：A100 在 n=512 `jobz='V'` 要 **21.1 ms**、n=1024 要 **87.7 ms**、n=1024 `jobz='N'` 要 **8.3 ms**。所以我们的 n=200 = 14.9 ms **属正常**；**n=256 = 189 ms 是异常**（按 n³ 只该涨到 ~31 ms），优先排查它，而不是换算法。
10. **本文档结构**：Q1 同步机制全表 → Q2 官方/公开多核写法 → Q3 910B 性能参数 → Q4 Cube/Mmad 口径 → Q5 AscendC 线性代数现状 → Q6 同题公开材料 → 七、最可执行的 10 条结论 → 八、来源清单（37 组，含本地只读材料）。

---

# Q1. 多核（多 AIV block）启动、取下标，以及**所有**官方支持的核间同步/通信方式

## 1.1 怎么启动多个 AIV block、block 怎么拿到自己的下标

**URL**: <https://asc.gitcode.com/guide/programming_guide/language_extension/simd_builtin_keywords.html>

原文（核函数（Kernel）配置一节）：

> 执行配置通过在函数名和带括号的参数列表之间插入如下形式的表达式来指定：`<<<numBlocks, dynUBufSize, stream>>>`
> - numBlocks：规定了核函数（Kernel）将会在几个核上执行。每个执行该核函数（Kernel）的核会被分配一个逻辑ID，即 block_idx，可以在核函数（Kernel）的实现中使用内置变量 block_idx 获取；
> - 说明 numBlocks 是逻辑核的概念，取值范围为[1,65535]。为了充分利用硬件资源，一般设置为物理核的核数或其倍数。
> - 分离模式：
>   - 针对仅包含 Vector 计算的算子，numBlocks 用于设置启动多少个 Vector（AIV）实例执行，**比如某款 AI 处理器上有 40 个 Vector 核，建议设置为 40**。
>   - 针对仅包含 Cube 计算的算子，numBlocks 用于设置启动多少个 Cube（AIC）实例执行，比如某款 AI 处理器上有 20 个 Cube 核，建议设置为 20。
>   - 针对 Vector/Cube 融合计算的算子，启动时，按照 AIV 和 AIC 组合启动，numBlocks 用于设置启动多少个组合执行……**该场景下，设置的 numBlocks 逻辑核的核数不能超过物理核**。

> dynUBufSize：Dynamic UB Size，是配置 UB 动态内存分配的空间的大小（仅限 UB，不包括 L1 等），单位为 Byte，默认设置为 0；
> stream：类型为 aclrtStream……默认设置为 nullptr。

内置变量 / 取下标（同一页"内置变量"表）：

> | block_num | 当前任务配置的核数 | 内置变量 |
> | block_idx | 当前组合的索引。对于纯 Cube 场景，一个组合中有一个 Cube Core；对于纯 Vector 场景，一个组合中有一个 Vector Core；对于 Mix（1,1）场景，一个组合中有一个 Cube Core 和一个 Vector Core；对于 Mix（1,2）场景，一个组合中有一个 Cube Core 和两个 Vector Core | 内置变量 |
> | sub_block_num | 组合中当前类型的核的数量 | 非内置变量，通过 `GetSubBlockNum` 或 `asc_get_sub_block_num` 获取 |
> | sub_block_idx | 当前核在组合内的位置 | 非内置变量，通过 `GetSubBlockIdx` 或 `asc_get_sub_block_id` 获取 |

Mix(1,2) 下 AIV 的 `block_idx` / `logic_idx` 取值表（**极重要，很多队在这里算错下标**）：

> | Mix（1,2） | AIV | 0、0、1、1、2、2、3、3（组合内取值相同） | 2 | 0 或 1 | 0、1、2、3、4、5、6、7 |
>
> **使用建议**：使用**基础 API** 时，应使用 GetBlockIdx 获取核的逻辑位置，而非直接使用内置变量。

**Actionable for us**
- `linalg_eigh` 走纯 Vector（AIV-only）路径时：host tiling 里 `blockDim = GetCoreNumAiv()`（910B 为 40），kernel 里只用 `AscendC::GetBlockIdx()` / `AscendC::GetBlockNum()`，**不要**用内置 `block_idx`（在 MIX 场景会重复）。
- 如果我们要改成 MIX（Cube+Vector）来用小 GEMM 做 Householder/三对角化中的矩阵乘，则 `numBlocks` 是"组合数"，AIV 逻辑核数 = `numBlocks × GetTaskRatio()`；`GetTaskRatio()` 在 `KERNEL_TYPE_MIX_AIC_1_2` 下 AIV 返回 **2**、AIC 返回 **1**。也就是说：**想用 40 个 AIV 就必须设 numBlocks=20**，否则越界/卡死。

## 1.2 `AscendC::SyncAll` —— 唯一"全核"同步，硬同步 vs 软同步

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html>

关键原文：

> 头文件路径为：`"basic_api/kernel_operator_block_sync_intf.h"`。
>
> - **硬件同步接口**：用于多个核之间的同步控制，支持以下同步场景：纯 Vector 算子的全核同步（CrossCoreSetFlag 模式 0）；融合算子的全核同步，一次性实现三个核间同步能力：首先完成单个 AI Core 内 AIC 与所有 AIV 同步（AIC 等 AIV）；接着完成多个 AI Core 间所有 AIC 的同步；最后完成单个 AI Core 内所有 AIV 与 AIC 同步（AIV 等 AIC）。
> - **软件同步接口**：仅支持纯 Vector 算子的多核（参与同步的核数可通过入参指定）同步。**每一个 AIV 都向全局内存对应位置写入信号值 1，接着每一个 AIV 都持续轮询全局内存中所有 AIV 对应的信号值，直到所有 AIV 核对应的信号值都变为 1**。
>
> 在纯 Vector 算子场景中，若所有 AIV 核默认参与同步，**推荐采用性能更优的硬件同步接口**；若需指定部分 AIV 核参与同步，则应使用软件同步接口。

函数原型（三种，注意参数差异）：

```cpp
// 软同步（software barrier，走 GM 轮询）
template <bool isAIVOnly = true>
__aicore__ inline void SyncAll(const GlobalTensor<int32_t>& gmWorkspace,
                               const LocalTensor<int32_t>& ubWorkspace,
                               const int32_t usedCores = 0);
// 硬同步（不带 config）
template <bool isAIVOnly = true>
__aicore__ inline void SyncAll();
// 硬同步（带 config，仅 isAIVOnly=true 有效；A2 不支持该 config 原型）
template <bool isAIVOnly = true, const SyncAllConfig& config = DEFAULT_SYNC_ALL_CONFIG>
__aicore__ inline void SyncAll();
```

模板参数 `isAIVOnly`：

> • **true**（默认值）：纯 Vector 算子的全核同步，仅执行 Vector 核的全核同步。
> • **false**：Mix（包含 Cube 和 Vector 计算）算子的全核同步，先分别完成 Vector 核和 Cube 核的全核同步，再执行两者之间的同步（**软同步接口不支持此功能**）。

`SyncAllConfig`（只在支持"config 指定流水"原型的产品上有效，**Atlas A2 不支持**）：

> struct SyncAllConfig { pipe_t triggerPipe; pipe_t waitPipe; }; // 默认使用全部流水
> constexpr SyncAllConfig DEFAULT_SYNC_ALL_CONFIG = {PIPE_ALL, PIPE_ALL};
> • triggerPipe：指定哪个流水用于"发送触发信号"。仅支持 MTE2、MTE3、PIPE_ALL。
> • waitPipe：指定哪个流水用于"接收等待信号"。仅支持 MTE2、MTE3、PIPE_ALL。
> ```cpp
> Compute(); CopyToGM();
> constexpr AscendC::SyncAllConfig CustomConfig = {PIPE_MTE3, PIPE_ALL};
> AscendC::SyncAll<true, CustomConfig>();
> for (int i = 0; i < blockNum; i++) { if (i != blockIdx) { CopyFromGm(); Accumulate(); } }
> CopyToGm();
> ```

**约束说明（软同步，即"四个前置条件"中最容易漏的几条）** 原文：

> - gmWorkspace 缓存申请的空间大小要求**大于等于 GetBlockNum()\*32Bytes**，并且缓存的**值需要初始化为 0**。目前常见的有两种初始化方式：
>   - 通过在 host 侧进行初始化操作，确保传入该接口时，gmWorkspace 缓存已经初始化为 0；
>   - 在核函数（Kernel）侧初始化的时候对 gmWorkspace 缓存初始化，需要注意的是，**每个核上都需要初始化全部的 gmWorkspace 缓存空间**。
> - ubWorkspace 申请的空间大小要求大于等于 **GetBlockNum()\*32Bytes**。
> - usedCores 传入数值不能超过算子调用时指定的逻辑 AI Core 中 AIV 的数量：**GetBlockNum()\*GetTaskRatio()**，不传此参数表示全核软同步。

**约束说明（硬同步）** 原文：

> - 使用硬同步接口时，需根据场景使用合适的核函数（Kernel）修饰符：
>   - 在纯 Vector 算子，需使用 **`__mix__(0, 1)`** 修饰核函数（Kernel），**而不是使用 `__vector__`**；
>   - 对于 Mix（包含 Cube 和 Vector 计算）算子，需使用 `__mix__(1, 1)` 或 `__mix__(1, 2)` 修饰。
> - 对于纯 Vector 算子，模板参数 isAIVOnly **必须设置为 true，否则会导致程序卡死**。
> - 对于 Mix 算子，模板参数 isAIVOnly 设置为 true，会导致接口实际只能完成 Vector 全核同步，与预期同步行为不符。
> - 使用该接口时，**建议开启 batchmode 模式**，使算子独占全部所需核资源，否则可能因满足以下条件导致死锁：多流并发场景（≥2 条执行流）；≥2 个算子并发执行；所有并发算子的核数总和超过物理核数；≥2 个并发算子使用了核间同步功能。
>   ……核函数（Kernel）直调场景下通过 **`__schedmode__(mode)`** 限定符设置 batchmode；工程化算子开发场景下，通过 **TilingContext 的 SetScheduleMode 接口**设置。
> - SyncAll 硬件同步接口内部实现中使用了 CrossCoreSetFlag 和 CrossCoreWaitFlag……注意避免 flagId 冲突。
> - **公共约束**：使用该接口进行多核控制时，算子调用时指定的逻辑 AI Core 核数 numBlocks 必须保证不大于实际运行该算子的 AI 处理器核数，否则框架进行多轮调度时会**插入异常同步，导致核函数"卡死"**。

官方调用示例（软同步，含多核归约）：

```cpp
int srcDataSize = 256;
int32_t blockNum = AscendC::GetBlockNum();
int32_t blockIdx = AscendC::GetBlockIdx();
uint32_t perBlockSize = srcDataSize / blockNum;
// 当前工作核计算后的数据先保存到外部工作空间
AscendC::DataCopy(workGlobal[blockIdx * perBlockSize], dstLocal, perBlockSize);
// 等待所有核都完成计算
AscendC::SyncAll(syncGlobal, workLocal);
```
> 完整样例请参考 SyncAll 样例：<https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/05_sync_control/sync_all>

**flagId 占用（关键！）** URL: <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/key_features.html>

> | SyncAll | `isAIVOnly=true` | **14** | AIV：14 | 2201、3510 |
> | SyncAll | `isAIVOnly=false` | **11、12、13** | AIC：11、12、13；AIV：12、13 | 2201、3510 |
> | Matmul | 定义 N 个 Matmul 对象 | **`[0, 2N-1]`** | AIV/AIC 按对象与 subBlock 分配 | 2201 |
> | Matmul | SuperKernel 融合场景（GetTaskRatio 返回 2，即 1:2 配比） | 15 | AIV：15 | 2201 |
> | SetNextTaskStart（SuperKernel） | | 11、14 | AIC：11；AIV：14 | |
> | WaitPreTaskEnd（SuperKernel） | | 11、12、13、14 | | |

**Actionable for us**
- 我们的 eigh 若用纯 Vector：**用硬同步 `AscendC::SyncAll<true>()`（无参）**，不要再用软同步——软同步是 GM 轮询，n=256 时如果每步都栅栏，成本会很难看。硬同步零 workspace，走 CrossCore 计数器。
- 纯 Vector 硬同步必须 `__mix__(0, 1)` 修饰（而不是 `__vector__`）+ 工程化里 `SetScheduleMode(1)`。这两点任一没做，线上要么卡死要么行为不符——很可能就是某些队"n=256 直接 189 ms / 或者偶发卡死"的原因。
- 硬同步占 flagId 14；`Matmul` 对象占 `[0, 2N-1]`。如果同一 kernel 里既用 Matmul（N 个对象）又手写 CrossCoreSetFlag，**手写 flagId 只能挑 2N..13 里没被占的**，千万别撞 14。

## 1.3 `CrossCoreSetFlag` / `CrossCoreWaitFlag`（AIV↔AIC、AIV↔AIV 的硬件同步）

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html>

```cpp
template <uint8_t modeId, pipe_t pipe>
__aicore__ inline void CrossCoreSetFlag(uint16_t flagId);
// CrossCoreWaitFlag 的两个模板参数都有默认值，且在不同产品/模式下生效情况不同
```

原文要点：

> - 模式 0：AI Core 核间的同步控制（同步所有 AIC，或同步所有 AIV）。
> - 模式 1：AI Core 内部，AIV 核之间的同步控制。
> - 模式 2：AI Core 内部，AIC 与所有 AIV 之间的同步控制。
> - 模式 4：AI Core 内部，AIC 与单个 AIV 之间的同步控制。
>
> 针对如下产品，支持的同步模式为：模式 0、模式 1、模式 2 —— **Atlas A3 系列产品、Atlas A2 系列产品**。
> （模式 4 仅 Ascend 950PR&950DT 支持）

> 每个 AIC 和每个 AIV 都各自有 **16 个 flagId，取值范围 0-15**。如果 flagId 的值超出该范围，则**截取低 4bit**（例如 flagId=17 时，截取后为 1）。
> 每一个计数器计数范围为 0-15。如果调用 CrossCoreSetFlag 的次数超过 15 次，计数器的值超出该范围，则会**异常报错，中断流程**。

> 模式 0 支持的函数执行空间限定符：`__mix__(0,1)、__mix__(1,0)、__mix__(1,1)、__mix__(1,2)`；对应 KERNEL_TYPE_MIX_AIV_1_0 / MIX_AIC_1_0 / MIX_AIC_1_1 / MIX_AIC_1_2
> 模式 1、2：只支持 `__mix__(1,1)`、`__mix__(1,2)`
> **由于当核函数类型为 KERNEL_TYPE_AIC_ONLY 或 KERNEL_TYPE_AIV_ONLY 时，硬件不会开启调度模块，也就无法正常进行核间同步。**

> - 一个核连续发出的 CrossCoreSetFlag，**硬件不保证执行顺序**。例如 AIV 依次发射 CrossCoreSetFlag<0, PIPE_V>(0)，CrossCoreSetFlag<0, PIPE_V>(1)，实际的执行顺序可能是 flagId=1 的先执行。
> - 模式 0、1、2 时，模板参数 pipe **不支持 PIPE_ALL、PIPE_S**；支持的为 PIPE_V、PIPE_M、PIPE_MTE1、PIPE_MTE2、PIPE_MTE3、PIPE_FIX。

在 **2201（=A2/910B）** 上 `pipe` 的行为（来自 key_features.html）：

> - 在 NPU 架构版本 **2201** 上，`CrossCoreWaitFlag` 传入的 **pipe 参数无效**，无论取值为何都默认阻塞全部流水的后续指令，建议省略 pipe 参数并使用默认值。
> - 在 NPU 架构版本 3510 上，pipe 参数生效。

架构版本对照（同一份 guide）：

> - Ascend 950PR&950DT：3510；**Atlas A3：2201；Atlas A2：2201**；Atlas 200I/500 A2：3002；Atlas 推理：2002；Atlas 训练：1001。
> （可用 `__NPU_ARCH__` 宏在 kernel 里分支）

官方示例（模式 0，AIV 全核同步 + DMA 原子累加做跨核归约，**这就是"多 block 归约"的官方模板**）：

```cpp
AscendC::Muls(xLocal, xLocal, float(AscendC::GetBlockIdx()), this->blockLength);
AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

// Unified Buffer（UB）到GM搬运启用原子累加。
AscendC::SetAtomicAdd<float>();
// DataCopy属于PIPE_MTE3流水操作。
AscendC::DataCopy(atomicResultGm, xLocal, this->blockLength);
// 当本AIV完成前置PIPE_MTE3(DataCopy)流水操作后，通知其他AIV核，本AIV已经完成。
AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(0);
// 阻塞本AIV继续往下执行指令，直到其他AIV全部都完成PIPE_MTE3流水操作，才解除阻塞往下执行。
AscendC::CrossCoreWaitFlag<0>(0);
// 关闭原子累加。
AscendC::DisableDmaAtomic();
```

AIC 侧模式 0 的写法（注意必须成对、modeId 必须是 0）：

```cpp
if (ASCEND_IS_AIC) {
    AscendC::CrossCoreSetFlag<0, PIPE_M>(0);   // 待前置PIPE_M流水任务完成后，通知调度模块
    AscendC::CrossCoreWaitFlag<0>(0);
}
```
> 完整样例：<https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/05_sync_control/cross_core_set_wait_flag>

**关于 `AscendC::CrossCoreSync`**：在 CANN 9.x 的官方 API 目录（`sync_control` 全表）里**没有**这个名字；核间同步只有 `CrossCoreSetFlag/CrossCoreWaitFlag`、`IBSet/IBWait`、`SyncAll`（硬/软）、`InitDetermineComputeWorkspace/NotifyNextBlock/WaitPreBlock` 四组。
目录页：<https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/system_sync_overview.html> 与
<https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/inter_core_sync_overview.html>
（如果队里某处见过 `CrossCoreSync`，那是早期文档/某运营商分支的别名，建议按 `CrossCoreSetFlag/WaitFlag` 写。）

**Actionable for us**
- 910B 上**没有模式 4**，所以"AIV0 单独和 AIC 握手"做不到；AIC↔AIV 只能是模式 2（1 个 AIC 对**全部 2 个** AIV）。做 Cube+Vector 流水时，必须让两个 AIV 都参与，否则行为不符合预期。
- 硬件**不保证同一核连续 SetFlag 的顺序** → 不要用"先 set flag0 再 set flag1"来表达程序顺序；要用**不同的 pipe + 成对 Wait**。
- flagId 计数器只有 0-15：**一个 kernel 里同一 flagId 的 Set 次数不能超过 15 次**，否则"异常报错并中断"。迭代次数多的循环（例如 Jacobi 扫 50 轮）**绝对不能每轮用同一个 flagId 做 AIC↔AIV 同步**，要么用 SyncAll（内部有自己的实现），要么用软同步/IBSet 走 GM。

## 1.4 `IBSet` / `IBWait` —— 一对 AIV 之间的软件同步（GM flag）

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/IBSet.html>

```cpp
template <bool isAIVOnly = true>
__aicore__ inline void IBSet(const GlobalTensor<int32_t>& gmWorkspace,
                             const LocalTensor<int32_t>& ubWorkspace,
                             int32_t blockIdx, int32_t eventID);
// 配套 IBWait(同签名)
```

> 被等待核（生产者）在完成相关操作后调用本接口，将同步标志置为 1，通知等待核（消费者）可以继续执行……本接口须与 IBWait 成对使用。
> eventID：同步事件的逻辑编号，与 blockIdx 共同确定 gmWorkspace 中的同步标志……**本接口的 eventID 不适用 SetFlag/WaitFlag 中 0-7 的取值限制**。取值为非负整数，建议从 0 开始连续编号。

约束（**这对"自造 GM 屏障"非常关键**）：

> - 首次调用 IBSet 和 IBWait 前，必须将共享的 gmWorkspace 中的核间同步标志**初始化为 0**：
>   - 若初始值为 1，IBWait 可能将其误判为生产者已完成操作并提前结束等待；
>   - 若初始值为其他非预期值，IBSet 和 IBWait 可能持续等待，导致程序卡死。
> - gmWorkspace 空间：`(eventStride × eventID_max + blockIdx_max + 1) × 32` 字节；`eventStride = GetBlockNum()`（isAIVOnly=true）或 `GetBlockNum()×2`（isAIVOnly=false）。
>   例：GetBlockNum()=4、blockIdx_max=2、eventID_max=1 → `(4×1+2+1)×32 = 224` 字节。
> - ubWorkspace 最少 32 Bytes。
> - **numBlocks 必须不大于实际物理核数**，否则框架多轮调度会插入异常同步导致卡死。
> - IBSet 和 IBWait 配对使用时，**除了 ubWorkspace 其余所有参数都必须相同**，否则程序会在 IBWait 处卡死。
> - **分离模式下该接口仅对 AIV 核生效。在 AIC 核中调用时，接口直接返回**，不设置同步标志。

**Actionable for us**
- 这是"AIV i 等 AIV i-1"这种**点对点链式依赖**的官方手段（Cholesky 的列依赖、三对角 QR 的 panel 依赖天然就是链式）。但注意它是**GM 轮询**：每次 wait 至少一次 32B 的 GM 往返，n=256 时如果 256 次链式 wait，光同步就可能上百微秒。所以**只在"每步计算量远大于一次 GM 往返"时用**，或者把链按 tile 合并（一次 tile 只等一次）。
- 若要多事件区分，`eventID` 可以随便编（不受 0-7 限制），所以可以做"每轮一个 eventID"的环形，避免复用同一 flag 造成"上一轮标志还没被消费"的竞态。

## 1.5 `InitDetermineComputeWorkspace / NotifyNextBlock / WaitPreBlock` —— 官方"严格按 blockIdx 升序执行"

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/InitDetermineComputeWorkspace.html>
总览：<https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/inter_core_sync_overview.html>

```cpp
__aicore__ inline void InitDetermineComputeWorkspace(GlobalTensor<int32_t>& gmWorkspace,
                                                     LocalTensor<int32_t>& ubWorkspace);
// NotifyNextBlock(gmWorkspace, ubWorkspace);  WaitPreBlock(gmWorkspace, ubWorkspace);
```

> InitDetermineComputeWorkspace、NotifyNextBlock 和 WaitPreBlock 三个接口必须组合使用，**能够确保多个 AIV 核严格按照 blockIdx 的升序执行，适用于要求确定性计算的场景**。
> 调用者无需预先初始化 gmWorkspace 和 ubWorkspace。本接口会将 gmWorkspace 中的核间同步状态**初始化为 0**，并将 ubWorkspace 中的同步轮次状态**初始化为 1**。
> 三个接口的 gmWorkspace 必须指向同一块 GM，ubWorkspace 必须指向当前 AIV 上的同一块 UB……否则会导致执行顺序错误或程序卡死。
> 分离模式下，该接口**仅对 AIV 核生效**（AIC 上直接返回）。
> numBlocks 必须不大于实际物理核数，否则……"卡死"。

官方示例（每核循环 tile，等前序核 → 原子累加 → 通知后序核）：

```cpp
AscendC::InitDetermineComputeWorkspace(gmWorkspace, ubWorkspace);
for (int64_t i = 0; i < tileNum; i++) {
    AscendC::LocalTensor<T> srcLocal = que.AllocTensor<T>();
    AscendC::DataCopy(srcLocal, srcGlobal[i * tileCount], tileCount);
    AscendC::WaitPreBlock(gmWorkspace, ubWorkspace);      // 等 blockIdx-1
    AscendC::SetAtomicAdd<T>();
    AscendC::DataCopy(dstGlobal[i * tileCount], srcLocal, tileCount);
    AscendC::DisableDmaAtomic();
    AscendC::NotifyNextBlock(gmWorkspace, ubWorkspace);   // 通知 blockIdx+1
    que.FreeTensor(srcLocal);
}
```
> 完整样例：<https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/05_sync_control/sequential_block_sync>

**Actionable for us**
- 这是我们 **n=256 的救命接口**：Householder 三对角化 / 分块 QR 天然"第 k 步依赖第 k-1 步"，可以把它写成"块 k 由 AIV(k mod 40) 计算，然后 NotifyNextBlock"，从而在 **不牺牲正确性** 的前提下把串行面变成 O(n/40) 的链，而不是全核 SyncAll（全核栅栏每步都要等最慢的核，且 40 次 SyncAll 的延迟可观）。
- 代价：链式 GM 轮询，延迟 ≈ n_blocks × (一次 GM 写 + 一次 GM 读 + 传播)。若 tile 太小会退化成 GM 同步瓶颈 —— 必须让每步的计算量 ≫ 一次 GM 往返。

## 1.6 GM 原子累加（DMA atomic）：`SetAtomicAdd` / `DisableDmaAtomic` /（`SetAtomicNone` 的现状）

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/atomic_operations/SetAtomicAdd.html>

```cpp
template <typename T>
__aicore__ inline void SetAtomicAdd();
```
> 对后续目的地址为 GM 的数据搬运开启原子累加。原子累加过程：将待拷贝的内容和 GM 已有内容进行求和，然后将求和结果写入 GM。
> - Atlas A2 系列产品：支持的数据类型为 int8_t、int16_t、half、bfloat16_t、int32_t、float。
> - Atlas A2 系列产品，支持的数据通路为 **UB / L0C Buffer / L1 Buffer -> GM**。
> - 累加操作完成后，建议通过 **DisableDmaAtomic** 关闭原子累加，以免影响后续相关指令功能。
> - **该接口执行前不会自动清零 GM 数据**。开发者需根据算子逻辑判断是否清零。
> - SetAtomicAdd 内部已集成 SetAtomicType 的功能，建议用模板参数显式指定类型，无需额外调用 SetAtomicType。
> - 针对 NPU 架构版本 2201，整数类型和 bfloat16_t 的默认计算模式均为**非饱和模式**（饱和模式只能用 npu-smi 在设备级设置）。

> 关于接口名 `SetAtomicNone`：9.x 文档里对应的**关闭**接口是 **`DisableDmaAtomic()`**（`SetAtomicNone` 是 8.x 及更早的旧名）。写代码时请以头文件 `basic_api/kernel_operator_set_atomic_intf.h` / `kernel_operator_atomic_intf.h` 为准，编译不过就说明版本名字不同。

**Actionable for us**
- **多 block 归约到 GM 的正确姿势**：`SetAtomicAdd<float>()` → `DataCopy(gm, ub)` → `DisableDmaAtomic()`，然后 `SyncAll` 让别的核看到结果。注意 GM 必须**先由 host 或某个核清零**，否则结果错。
- 对 eigh：跨 block 的 `A^T·A` 求和、行/列范数求和、`sum_j |a_ij|^2` 可以用这个，一次到位，比"40 个核各写一段再由核 0 归约"少 40 倍 GM 流量。

## 1.7 GM 自旋锁 / 自造屏障：**在 910B 上不合法（无标量原子）**

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/atomic_operations/AtomicAdd.html>（`AtomicCas` 同结论）

> | AtomicAdd | ... | **Atlas A2 系列产品：不支持** | Atlas 200I/500 A2：不支持 | ... |
> `template <typename T> __aicore__ inline T AtomicAdd(__gm__ T *address, T value)`
> - 标量原子操作接口均不在编译器自动插同步的范围内，因此 AtomicAdd 与搬运接口（PIPE_MTE2、PIPE_MTE3）在读写 GM 有数据依赖时，**毕昇编译器无法自动插入同步**，开发者需手动插入同步。
> - **Scalar 原子操作会绕过 DCache**，需要调用 `DataCacheCleanAndInvalid` 接口确保 GM 与 DCache 的一致性。

`AtomicCas` 页（<https://asc.gitcode.com/api/SIMD-API/basic_api/atomic_operations/AtomicCas.html>）同样写：Atlas A2 系列产品：**不支持**。

**结论（重要）**
- **910B 上没有可用的标量/CAS 原子**，所以"GM 自旋锁（`while (AtomicCas(...))`）"和"经典 sense-reversing barrier"**在 A2 上无法实现**，即便编译通过也是模拟（"不支持"= 硬件指令不存在，通常是 host/编译期拦截或运行时错误）。
- 能做的等价物只有：
  1. **软同步 `SyncAll(gm, ub, usedCores)`**（官方内部就是 GM 写 1 + 轮询）；
  2. **IBSet/IBWait**（点对点 GM flag）；
  3. **DMA 原子累加 `SetAtomicAdd`**（只能"加"，不能"读-改-写"）→ 可以做"计数到达 N"的 barrier：每个核 `SetAtomicAdd<float>(1.0f)`，然后轮询该计数（用 MTE2 读回来 + `DataCacheCleanAndInvalid`）直到 == N。
  4. `ReadGmBypassDCache`（<https://asc.gitcode.com/api/SIMD-API/basic_api/scalar_compute/ReadGmBypassDCache_ISASI.html>）—— 若要自己在 kernel 里轮询 GM，必须用它或 `DataCacheCleanAndInvalid`，否则**读到 DCache 里的旧值 → 死循环直到 timeout**。这是"自造屏障卡死"的最常见根因。
- 已知超时/卡死模式（官方点名）：
  - `numBlocks > 物理核数` → 框架插入异常同步 → 卡死；
  - 多流并发 + 多算子 + ≥2 个用核间同步 + 核数总和超物理核 → 死锁（要 `__schedmode__(1)` / `SetScheduleMode(1)`）；
  - 软同步 GM 未清零 → 提前解除或永久阻塞；
  - IBSet/IBWait 参数不一致 → 在 IBWait 处卡死；
  - CrossCoreSetFlag 超过 15 次/flagId → "异常报错，中断流程"；
  - SetFlag 同 eventID 连续两次 → 未定义行为，之后 `PipeBarrier<PIPE_ALL>` 会卡死。

## 1.8 核内同步：`PipeBarrier` / `SetFlag`-`WaitFlag` / `DataSyncBarrier` / `Lock-Unlock`

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/PipeBarrier_ISASI.html>
**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html>
索引：<https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/system_sync_overview.html>

`PipeBarrier`:
```cpp
template <pipe_t pipe> __aicore__ inline void PipeBarrier();
```
> 完成**同一流水线内**的同步控制……保证前序指令中所有数据的读写工作全部完成，后序指令才能执行。
> - Scalar 流水之间的同步由硬件自动保证，PipeBarrier 不支持 PIPE_S 单流水的同步。
> - **`PipeBarrier<PIPE_ALL>()` 会等待所有流水线中所有先前提交的接口完成，这会对性能产生影响。若仅阻塞单条流水线即可解决问题，应避免随意调用 `PipeBarrier<PIPE_ALL>()`。**
> - PIPE_MTE2/PIPE_MTE3 在搬运地址有重叠时需要开发者插入同步（例如两个 DataCopy 目的地址重叠 → `PipeBarrier<PIPE_MTE3>()`）。

`SetFlag/WaitFlag`:
```cpp
template <HardEvent event> __aicore__ inline void SetFlag(int32_t eventID);
template <HardEvent event> __aicore__ inline void WaitFlag(int32_t eventID);
```
> SetFlag：当源流水的前序指令的所有读写操作都完成之后……将硬件中的对应标志位设置为 1。**SetFlag 只是设置硬件中的对应标志位，并不会阻塞源流水中的下一个指令**。
> WaitFlag：当目的流水执行到该指令时，如果发现标志位为 0，目的流水的后续指令将一直被阻塞……
> - SetFlag 和 WaitFlag 必须成对使用，且参数必须完全一致。**如果不匹配，会引发 timeout 问题。**
> - 静态 Tensor 编程范式下建议使用 eventID **0-5**；eventID 6 用于系统内部，**eventID 7 用于 TPipe 编程中的自动同步功能**，暂不建议直接使用 6-7。
> - Atlas A2 系列产品，eventID 取值范围 **0-7**。
> - **相同流水、相同 eventID 下，连续使用 SetFlag 会引发未定义行为，此时再执行 PipeBarrier<PIPE_ALL> 会出现卡死现象。**

另有 `DataSyncBarrier`（阻塞后续指令直到之前所有内存访问完成）、`Lock/Unlock`（核内流水锁）：
> | DataSyncBarrier(ISASI) | 阻塞后续的指令执行，直到所有之前的内存访问指令（执行的内存位置可通过参数控制）执行结束 |
> | Lock/Unlock | 用于核内异步流水指令之间的同步处理，其功能类似于传统 CPU 中的锁机制 |

**Actionable for us**
- eigh 的向量内核里**默认不要放 `PipeBarrier<PIPE_ALL>()`**（这是最贵的同步）。逐流水用 `SetFlag/WaitFlag<HardEvent::V_MTE3>` 等，或用 `TQue`（框架自动管事件）。
- 注意 `PipeBarrier<PIPE_V>()` 在 2201 上是**必须的**（V 流水之间硬件不保证顺序；只有 950/3510 才硬件保证）。而开启 `cce-auto-sync` 编译选项后编译器会自动插 V 之间的同步 —— 详见 <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/PipeBarrier_ISASI.html> 的"cce-auto-sync 编译选项"说明。
- 反过来说：**逐元素/逐列的循环里，如果每个循环体都有跨流水依赖，要尽量合并成 tile 级搬运 + tile 级计算**，把 SetFlag/WaitFlag 的次数压到 O(n/tile) 而不是 O(n)。

---

# Q2. 官方/公开仓示例中"多 block + 跨 block 归约/屏障"的真实写法

结论先说：**官方公开仓里几乎没有"在单个 kernel 内用 40 个 AIV 通过屏障合作解一个小稠密问题"的样例**。官方给出的两条可行路数是：

1. **单 kernel + `SyncAll`**（只有 1 个样例：`sync_all`，8 核，每核 32 float，"各核写自己的 slot → SyncAll → 每核把别人的 slot 读回来自己累加"）；
2. **多 kernel 串联**（ops-solver 的 `cheevj` 就是这么做的：Hermitian 特征分解被拆成 `her2k → householder → tridiag_vectors → sturm → vectors` 若干个 `<<<>>>` kernel，靠 stream 串行保证依赖），Cube 负责 panel 更新、Vector 负责面板/向量部分。

后者对我们更有参考价值：它把"跨核同步"降级成了"跨 kernel 依赖"，完全没有 flagId / 屏障死锁风险。

## 2.1 官方唯一全核同步样例：`sync_all`（asc-devkit examples）

**URL（README）**: <https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/05_sync_control/sync_all>
**URL（源码，纯文本可取）**: <https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/03_basic_api/05_sync_control/sync_all/sync_all.asc>
（`raw.gitcode.com` 可取；`gitcode.com/.../blob/...` 是 JS 页面取不到正文。）

README 原文：
> 样例使用8个核进行数据处理，每个核处理32个float类型数据（总数据量为256），对数据乘2后再与其他核的结果累加，通过SyncAll实现核间同步，确保所有核完成计算后再进行最终累加。
> | Atlas A2系列产品 | >= CANN 9.0.0 |

Kernel 关键代码（逐字，删掉了 host 侧 `aclrtMalloc` 部分）：
```cpp
const int32_t DEFAULT_SYNCALL_NEED_SIZE = 8;
const int32_t TOTAL_LENGTH = 256;
const int32_t TILE_LENGTH  = 32;

class KernelSyncAll {
public:
    __aicore__ inline void Init(__gm__ uint8_t* srcGm, __gm__ uint8_t* dstGm,
                                __gm__ uint8_t* workGm, __gm__ uint8_t* syncGm)
    {
        blockNum = AscendC::GetBlockNum();   // 获取核总数
        blockIdx = AscendC::GetBlockIdx();   // 获取当前工作的核ID
        srcGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(srcGm + blockIdx * TILE_LENGTH * sizeof(float)), TILE_LENGTH);
        dstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstGm + blockIdx * TILE_LENGTH * sizeof(float)), TILE_LENGTH);
        workGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workGm), TOTAL_LENGTH);
        syncGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(syncGm), blockNum * DEFAULT_SYNCALL_NEED_SIZE);
    }
    __aicore__ inline void Process()
    {
        AscendC::LocalMemAllocator ubAllocator;
        AscendC::LocalTensor srcLocal1 = ubAllocator.Alloc();
        AscendC::LocalTensor dstLocal  = ubAllocator.Alloc();
        AscendC::DataCopy(srcLocal1, srcGlobal, TILE_LENGTH);
        AscendC::SetFlag(EVENT_ID0); AscendC::WaitFlag(EVENT_ID0);
        FirstCompute(srcLocal1, dstLocal);
        CopyToWorkGlobal(dstLocal);              // 当前工作核计算后的数据先保存到外部工作空间
        AscendC::SyncAll();                      // 等待所有核都完成计算  ← 无参 = 硬同步
        for (int i = 0; i < blockNum; i++) {
            if (i != blockIdx) { CopyFromOtherCore(i, srcLocal1); Accumulate(dstLocal, srcLocal1); }
        }
        AscendC::SetFlag(EVENT_ID0); AscendC::WaitFlag(EVENT_ID0);
        AscendC::DataCopy(dstGlobal, dstLocal, TILE_LENGTH);
    }
};
__global__ __vector__ void sync_all_custom(__gm__ uint8_t* srcGm, __gm__ uint8_t* dstGm,
                                           __gm__ uint8_t* workGm, __gm__ uint8_t* syncGm)
{
    AscendC::InitSocState();
    KernelSyncAll op; op.Init(srcGm, dstGm, workGm, syncGm); op.Process();
    AscendC::PipeBarrier();
}
// host:
uint32_t numBlocks = TOTAL_LENGTH / TILE_LENGTH;      // = 8
sync_all_custom<<<>>>(xDevice, zDevice, workDevice, syncDevice);
```
编译：`cmake -DCMAKE_ASC_ARCHITECTURES=dav-2201 ..`（`dav-2201` = Atlas A2/A3，`dav-3510` = 950）。

**Actionable for us**
- 这就是"多核归约"的**唯一官方模板**，而且它的归约方式是 **每个核把所有 `blockNum` 份数据都读一遍再自己累加**——通信量是 `O(P²)`（P=核数）。P=40、每个 slot 32 float 时，每核要读 39 次 ×128B ≈ 5 KB，勉强可接受；但**如果每个核的"部分结果"是 n×n 的一块（n=256 → 256KB），这个写法直接爆掉**。所以 eigh 绝不能对 n×n 矩阵做 SyncAll 全量合并。
- 注意样例用的是 `__global__ __vector__` + 无参 `SyncAll()`（硬同步），而 9.0.0 文档要求"纯 Vector 场景要把 Kernel 类型设为 `KERNEL_TYPE_MIX_AIV_1_0`"（见 1.2 与 3.5）。**两边写法不完全一致，是 8.x→9.x 演进的坑**：照抄样例但没设 kernel type，最可能的表现就是卡死或结果错。
- 样例的 `syncGm` 是 host 侧 `aclrtMalloc` + `aclrtMemcpy` 传入且**初值为 0**（`ReadFile("./input/input_sync.bin", ...)`），印证 1.2 的"软同步 GM 必须清零"约束。

## 2.2 官方真的做起特征分解时：ops-solver `cheevj` 的"多 kernel 串联 + Cube 做 panel"

**URL（源码）**: <https://gitcode.com/cann/ops-solver/blob/master/src/cheevj/cheevj_kernel.cpp>
**URL（文档）**: <https://gitcode.com/cann/ops-solver/blob/master/docs/zh/cheevj.md>
**URL（算子总表）**: <https://gitcode.com/cann/ops-solver/blob/master/docs/api_list.md>

`cheevj_kernel.cpp` 里 kernel 编排的关键代码（逐字段落）：
```cpp
#include "kernel/cheevj_e2e_fixed.hpp"
#include "kernel/cheevj_her2k.hpp"
#include "kernel/cheevj_householder_fixed.hpp"
#include "kernel/cheevj_jobzv_assembly.hpp"
#include "kernel/cheevj_tridiag_vectors.hpp"
#include "kernel/jacobi.hpp"
...
#ifdef __DAV_C220_CUBE__      // C220 = Atlas A2 的 cube 核
__aicore__ inline void RunLargeCubeJacobi(GM_ADDR workspace, int n, int jobz, int maxSweeps)
{
    ...
    Cheevj::CheevjStageBlockJacobi16 panelService;     // 16 列的块 Jacobi
    panelService.SetWorkspace(planar); panelService.SetComputeVectors(computeVectors);
    Cheevj::CheevjStageBlockPairSchedule16 schedule;   // pair 调度
    schedule.Reset(n, computeVectors);
    const int panelSlotCount = panelService.PanelServiceSlotCount();
    ...
    panelService->ProcessSinglePairRightPanelCubeBuffered(stage, pairIndex, panelSlotIndex, pairOrdinal & 1, opmm);
```
以及同一文件末尾的"多 kernel 顺序下发"：
```cpp
cheevj_fixed_build_update_kernel<<<>>>(panelVReal, panelVImag, wHReal, wHImag, wHImagNeg, updateReal, updateImag, n - panelStart, n);
cheevj_fixed_apply_update_kernel<<<>>>(packedReal, packedImag, updateReal, updateImag, panelVReal, panelVImag,
                                       reflectorReal, reflectorImag, matrixReal, matrixImag, panelStart, computeVectors && n != kN512 ? 1 : 0,
                                       n - panelStart, n);
...
cheevj_fixed_finalize_do(diagonal, offDiagonal, tauReal, tauImag, matrixReal, matrixImag, bounds, info, n, stream);
cheevj_fixed_sturm_do(diagonal, offDiagonal, bounds, eigenvalues, lowWorkspace, highWorkspace, n, stream);
cheevj_fixed_vectors_do(diagonal, offDiagonal, eigenvalues, tridiagonalEigenvectorsRowMajor,
                        reflectorReal, reflectorImag, tauReal, tauImag, eigenvectorReal, eigenvectorImag, info, n, stream);
```

文档里对"这条路有多难"的官方自述（**非常重要**）：
> 本接口包含AI Core内核和Host CPU数值计算分支，并非所有输入都在AI Core完成特征分解。
> 当前实现按矩阵结构、阶数和输入幅值选择路径：例如对角矩阵和2×2块对角矩阵由Host处理；部分小阶、三对角或大幅值输入走Host Jacobi/Householder求解；**固定形状或padding路径使用设备内核**，并可在数值检查后回退Host求解。
> `n`：非负矩阵阶数；**可执行规模由主机和设备可用内存决定**
> | Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

**Actionable for us**
- **官方实现（Huawei 自己）在 A2 上对很多 n 直接回退 CPU**，只有"固定形状/padding"才走 device kernel。这条信息双重含义：(a) 说明 n=200/256 这类规模在 device 上做到 ms 级确实是硬活；(b) **"固定形状特化 + padding 到整齐块"正是官方选择的路**——和我们竞赛里 n 固定（200/256/512）的形态完全一致，**应当把 kernel 针对每个 n 全特化（编译期常量、甚至展开），而不是写通用循环**。
- 他们的 `maxSweeps=10`（`CHEEVJ_TILING_MAX_SWEEPS`）说明**块 Jacobi 迭代次数上界很小**、可以静态定死，这对"每轮迭代都要一次全核同步"的代价估算很关键（见 3.4、3.7）。
- `panelSlotIndex / pairOrdinal & 1` 这种"奇偶 slot 轮转"就是**双缓冲**在 panel 级的表现（同 3.6），eigh 的 panel 更新也应该按 pair 奇偶 ping-pong。
- 关键工程结论：**"多 kernel 串联"比"单 kernel 多核屏障"更容易做对**。我们 n=200 → 14.9 ms、n=256 → 189 ms 这种数量级，先查是不是每次迭代/每列都产生了 host-visible 的 kernel launch 或 `aclrtSynchronizeStream`（189/14.9 ≈ 12.7，和 (256/200)³ ≈ 2.1 完全不匹配，说明 n=256 走的可能是完全另一条路径，比如某处退化为 O(n) 次同步或标量逐元素）。

## 2.3 catlass：多核切 K（StreamK）与对称矩阵乘（SYMM）模板

**URL**: <https://gitcode.com/cann/catlass/blob/v2.2.0/examples/37_streamk_matmul/README.md>
> 该模板为切尾轮基本块的多核切K模板，通过切分尾轮基本块的`K`，划分出更多的任务块，从而利用更多的核心参与尾轮的基本块计算。该模板切分时将尾轮的计算量直接均分到所有计算核心上。
> **推荐场景**：设 `blocks = ceil(M/128)*ceil(N/256)`，推荐 `24 < blocks < 192 且 blocks % 24 ∈ [1, 19] 且 K > 3072`。

**URL**: <https://gitcode.com/cann/catlass/blob/v2.2.0/examples/75_symm/README.md>（Atlas A2 可用，v2.0.0 加入）
> 完成对称矩阵乘法计算（75_symm），利用输入矩阵的对称性，仅读取上三角（或下三角）有效数据，通过 direct/transpose 双路径完成等价的全量矩阵乘。
> | `float` | `float` | `float` | `RowMajor` |
> LEFT（`symmSide=0`）要求 `M == K`；RIGHT（`symmSide=1`）要求 `K == N`
同版本还有 `76_trmm`、`82_ascend950_basic_syrk`、`examples/61_ascend950_svd_quant_matmul`。

**Actionable for us**
- **SYMM 模板（fp32、A2、上下三角可选）就是我们 Jacobi/Householder 面板更新的现成积木**：`A ← A - V·T·Vᵀ` 里的"三角块 × 稠密块"可以套 symm/trmm；如果时间不够自研，直接借 catlass 的 block 层代码。
- StreamK 的推荐条件（`K > 3072`）等于官方在告诉我们：**对小 K（我们 n=200/256 的 panel 更新 K 只有 16~64）不要用切 K 多核**，收益为负、还要额外规约。这与 2.5 的实测结论一致。

## 2.4 竞赛选手的公开实测：多核归约的真实收益与负收益（强烈建议精读）

**URL**: <https://github.com/HyosungSink/CANN-AscendC-optimization-Cases/blob/main/12-contest-batchmatmul-maxsum-a3/docs/optimal_log.md>
（仓库：<https://github.com/HyosungSink/CANN-AscendC-optimization-Cases>，67 个 case，CANN 9.0.0 + A2/A3，含多个竞赛题优化日志；case `66-tcuscan-triangular-inverse` 是三角求逆。）

逐字引用（同一份日志里的"正结果"和"负结果"）：
> 对短 M、宽 N 且 M 方向核数不足的形状，把 N tile 分给不同核；**各核写连续的局部行最大值，单个 AIV 同步屏障后按 batch 合并**。`M=64,N=4096,K=128` 从 1 核/82.8 μs 变为 16 核/23.8 μs。
> 对 `M=512,N=2048,K=128` 尝试过 N 跨核：**20 核但合并代价使总时长升到 200.3 μs**，因此仅对 `M≤128` 启用该路径。
> 仅对 `M≤128` …（后续：把逐行 `GetValue` 换成 Vector `ReduceSum` 汇总）
> `(1,64,64,32)` 基线 1958.7 μs → 14.2 μs（**1 核**）

**Actionable for us**
- **"核数越多越好"是错的**：他们 20 核跨核合并反而比 4 核慢 2 倍以上。小矩阵（我们 n≤256）的瓶颈是**同步与合并的固定开销**，不是算力。我们该优先做的是"单核/少核把一段连续计算做满"，而不是 40 核并行 + 屏障。
- 他们的正收益路径全部是"**M 方向不够就切 N/K，且只在并行度明显不足时启用**"；对应到 eigh：**只在 n 足够大（≥512）或 batch>1 时才跨核**，n=200/256 应尽量把整个矩阵放进一个 AIV 的 UB（n=256 的 256KB fp32 放不下 → 但三角只用一半 = 128KB，**刚好能进 192KB UB**，这是 n=256 能做到 ~1 ms 的关键前提）。
- 他们把 `GetValue` 逐元素读标量替换为 Vector `ReduceSum`——同理，我们的代码里如果存在 `GetValue()` 逐元素读，那就是 189 ms 的典型成因（标量读 GM/UB 极慢且串行）。

---

# Q3. 910B（Atlas A2）AIV 的官方性能参数与可操作的吞吐结论

## 3.1 架构规格（NPU 架构版本 2201，含 Atlas A2 与 A3）

**URL**: <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>

逐字引用：
> 如下图所示，本架构中AI Core分为AIC和AIV两个独立的核，分别用于矩阵计算和向量计算。**AIC核与AIV核配比为1：2**。每个核都有自己的Scalar单元，能独立加载自己的代码段。AIV与AIC之间通过Global Memory进行数据传递。
> Vector计算单元的数据来自于Unified Buffer（UB），要求32字节对齐。
> Cube计算单元可以访问的存储单元有L0A Buffer、L0B Buffer、L0C Buffer

| 存储单元 | 空间大小 | 对齐要求 | Kernel 侧常量 |
|---|---|---|---|
| Global Memory | - | 1 Byte | - |
| **UB** | **192 KB** | 32 Byte | `ASC_UB_SIZE = 192*1024 - 256` |
| **L1 Buffer** | **512 KB** | 32 Byte | `ASC_L1_SIZE = 512*1024 - 256` |
| **L0A Buffer** | **64 KB** | 512 Byte | `ASC_L0A_SIZE = 64*1024` |
| **L0B Buffer** | **64 KB** | 512 Byte | `ASC_L0B_SIZE = 64*1024` |
| **L0C Buffer** | **128 KB** | 64 Byte | `ASC_L0C_SIZE = 128*1024` |
| BiasTable | 1 KB | 64 Byte | `ASC_BT_SIZE = 1*1024` |
| Fixpipe | 2 KB | 64 Byte | - |

带宽（原文表）：
| 源 | 目的 | 流水 | 带宽 (Bytes/cycle) |
|---|---|---|---|
| L1 Buffer | L0A Buffer | PIPE_MTE1 | 256 |
| L1 Buffer | L0B Buffer | PIPE_MTE1 | 128 |

> UB总容量为192KB，Ascend C框架和编译器会在Cube和Vector融合算子开发场景预留256B空间……用户最多可使用 `192KB - 256B` 的UB空间。
> 编译时开启 `--cce-disable-asc-reserved-ubuf` 选项，用户可使用的实际UB空间大小为 `192KB - 256B`。此时，Ascend C 不再预留……的8KB UB空间
> 编译时不开启 `--cce-disable-asc-reserved-ubuf` 选项，用户实际可使用的UB空间大小为 `192KB - 256B - 8KB`。
> L0A Buffer：FRACTAL_ZZ；L0B Buffer：FRACTAL_ZN；L0C Buffer：FRACTAL_NZ；L1 Buffer缓存推荐使用FRACTAL_NZ

该页还有"5. 指令队列深度"和"6. 同步控制"两节（AIV 侧 V/MTE2/MTE3 队列深度、AIC 侧 MTE1/MAD/FIXP 队列深度，以及第 6 节复述 A2 无 mode4、`CrossCoreWaitFlag` 的 pipe 参数不生效）。

**Actionable for us**
- **n=256 的可行性算术**（务必写进设计文档）：fp32 全矩阵 256×256×4B = 256 KB > 184 KB 可用 UB；**只存一个三角 = 128 KB + 对角线/工作区 ≈ 132 KB，能进 UB**。n=200 全阵 160 KB < 184 KB，**全阵也能进 UB**。这解释了为什么"每核装一整块、零 GM 往返"是 n≤256 的正确形态——同时也解释了为什么现在 14.9 ms / 189 ms 那么慢：多半在反复 GM↔UB 搬运。
- 关掉 `--cce-disable-asc-reserved-ubuf`（即**不要**开）时可用 184 KB；如果我们的 kernel 只用纯 Vector、不用"预留 8 KB 的 API"（高阶 API / matmul 相关），**开这个编译选项能多拿 8 KB**，对 n=256 边界情形有用。
- L1 512 KB 意味着 **n=256 的 A/B 两矩阵（各 256 KB）可以同时常驻 L1**，配合 2.5 里 catlass 的"小矩阵长驻 L1"策略；L0A/L0B 各 64 KB（fp32 → 4K 元素 = 64×64 或 16×256），L0C 128 KB → **单次 Mmad 输出最大 128 KB**（如 128×256 fp32），这是 cube 分块的上限约束。
- MTE1 L1→L0A 只有 **256 B/cycle**，即搬一个 64×64 fp32 tile（16 KB）就要 64 cycle；**别在 panel 更新里做大量 L1→L0 小搬运**，宁可拼大块。

## 3.2 UB 的 bank 结构（解释"为什么有的写法慢 4 倍"）

**URL**: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.html>

逐字引用（2201 段）：
> UB总大小为192KB，包含**16个bank group，每个bank group包含3个bank**。每个bank大小为4KB，由**128行**组成，每行长度为**32B**。
> 读写冲突：读操作和写操作同时尝试访问同一个bank。
> 写写冲突：多个写操作同时尝试访问同一个bank group。
> 读读冲突：多个读操作同时尝试访问同一个bank group。
> 假设读指令操作的地址为0x0000（bank0），写指令操作的地址为0x10000，在NPU架构版本2201中，地址0x10000（bank16）不会发生读写冲突，而在NPU架构版本3510中，这个地址0x10000（bank0）会引发读写冲突。

子页：`avoid_bank_conflict_npu_arch_2201.html`（2201 专用避坑写法）。

**Actionable for us**
- 一行的粒度是 **32 B = 8 个 fp32**。所以任何"跨步 ≥ 32B 的倍数"的访问模式（例如**按列访问行主序矩阵**、Householder 里的按列 stride=n）都会**连续命中同一个 bank group**，把有效带宽砍到 1/3（3 个 bank 里只用 1 个）。**eigh 里最致命的就是"按列扫行主序矩阵"**——这极可能就是我们 n=256 慢 170 倍的直接原因之一。
- 解法（官方两个方向）：(a) **存两份**：上三角用"行主序 + 列主序镜像"各存一份，让任意方向扫描都变成连续；(b) **tile 化**：把矩阵按 32B×(n) 的块搬进 UB，在 UB 内只做行内连续运算，跨行运算用 `Transpose`/`Copy` 换序。
- 官方另有 `GetSystemCycle()` 可用于在自己的 kernel 里打点量 cycle（见 3.7 的实测表就是用它量的）。

## 3.3 head 开销随核数上升：**微秒级算子应减核**

**URL**: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html>

逐字引用：
> 1. **核启动**：每个核在启动时需要进行初始化操作，加载必要的配置和资源。
> 2. **核取址TLB MISS**：……TLB中没有对应的页表项，就需要从内存中加载页表项
> 3. **同地址访问冲突**：由于硬件限制，多个核同时访问相同的内存地址时可能会发生冲突
> 4. **变量资源初始化**
> 头开销会随着使用的核数增加而增加。
> **对于整体耗时在微秒级别且单核计算量耗时较少的算子，可以通过减少启动核数并增加单核计算量的方式来获得性能提升。**

**Actionable for us**
- 我们目标区间是 **0.8–1.5 ms**（领先者 n=200/256），已经**不是**"微秒级"，所以"减核"这条不能照搬；但它明确告诉我们**头开销随核数线性增长**。做 A/B 实验时应扫 `numBlocks ∈ {1,2,4,8,16,20,32,40}`，而不是默认拉满——2.4 的实测也证明少核常更快。
- 第 3 条"同地址访问冲突"是我们**必须避免的**：不要让 40 个核同时读同一个 GM 地址（比如共享的标量参数、`SyncAll` 的 gmWorkspace 首元素）。**同步变量要按核号错开地址**（这点和 1.2 的 gmWorkspace 布局一致：每核至少独占 32 B）。

## 3.4 Kernel 类型会改变实际启动的核（白启 cube 核 = 纯浪费）

**URL**: 同 3.3（含 `SetSimdNumBlocks` 说明）
**URL（`KERNEL_TASK_TYPE_DEFAULT` 详情）**: <https://asc.gitcode.com/api/SIMD-API/basic_api/Kernel-Tiling/set_Kernel_type.html>

逐字引用（3.3 页）：
> 此外，算子的核函数（Kernel）类型也会影响算子启动的核数。以纯Vector算子为例，如果以混合启动的方式执行该算子，调度器会同时启动Vector核和Cube核。然而，此时Cube核并没有实际的计算指令，但仍会产生核启动和核初始化的头开销。
> 通常，算子工程会通过算子使用的指令自动识别算子类型，但该功能无法区分AIC和AIV的配比，默认按照AIC:AIV为1:2的配比下发任务。此外，自动识别功能可能失效，因为其依赖于编译优化的结果。所以推荐用户手动设置算子的核函数（Kernel）类型。

`set_Kernel_type.html` 的表 2 逐字（节选）：
> `KERNEL_TYPE_AIV_ONLY`：算子执行时仅启动AI Core上的Vector核：比如用户在host侧设置numBlocks为10，则会启动10个Vector核。
> `KERNEL_TYPE_MIX_AIV_1_0`：AIC、AIV混合场景下，**使用了多核控制相关指令时**，设置核函数类型为MIX AIV:AIC 1:0（**带有硬同步**），算子执行时仅会启动AI Core上的Vector核，比如numBlocks为10，则会启动10个Vector核。
> `KERNEL_TYPE_MIX_AIC_1_2`：……比如用户在host侧设置numBlocks为10，则会启动10个Cube核和20个Vector核。
> `KERNEL_TYPE_VECTORCORE` / `KERNEL_TYPE_MIX_AICORE`：该参数为预留参数，当前版本暂不支持。

**Actionable for us**
- **纯 Vector 的 eigh：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`；一旦要用硬同步 `SyncAll()`，就必须换成 `KERNEL_TYPE_MIX_AIV_1_0`**（这是 9.0.0 文档的明文要求，见 1.2）。这两者都"只启动 Vector 核"，差别就是后者带硬同步资源。
- 千万别让它"自动识别"成 MIX 1:2 —— 那会白启 20 个 cube 核，既增加头开销，又可能因为共享 L1/L0 而影响我们的 tiling 假设。
- 混合（Cube 做 panel + Vector 做向量）时，`numBlocks=10` 意味着 **10 个 AIC + 20 个 AIV**，即 `GetBlockIdx()` 在 AIV 侧有 20 个、`GetTaskRatio()` 参与换算（见 1.1）。

## 3.5 Double Buffer：官方量化了"不开启时 Vector 利用率只有 1/3"

**URL**: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html>

逐字引用：
> 假设CopyIn、Compute、CopyOut三个阶段的耗时均为，则**Vector的利用率仅为三分之一**，等待时间过长，Vector利用率严重不足。
> 采用 `TPipe/TQue` 管理资源时……`num` 参数设置为1时，每个队列分配一个内存块，不开启Double Buffer；设置为2时，每个队列分配两个内存块，开启Double Buffer。
> - 当数据搬运时间较短，而Vector计算时间较长时……Double Buffer机制带来的性能收益会偏小。
> - **当原始数据较小且Vector可以一次性完成所有数据量的计算时，无法形成跨数据块的流水重叠，额外的缓冲区和同步处理可能使效果适得其反。**

另外官方给了"基于指针的 C 语言编程方式"（`__global__ __vector__` + `asc_lock/asc_unlock(PIPE_*, mutexId)` + `asc_sync_pipe(PIPE_ALL)` 收尾）的完整 ping-pong 代码，并用 mutexId 编码依赖（`inputMutexId = blockIdx & 1`、`outputMutexId = inputMutexId + 2`）。

**Actionable for us**
- **n≤256 且整块进 UB 的场景，不要开 Double Buffer**（官方明文"可能适得其反"）：一次搬入、一次搬出，中间全是计算，本来就没有可重叠的搬运。我们的 189 ms 大概率不是"没开双缓冲"，而是"搬运次数太多"。
- 反过来，**如果走"多 kernel 串联 + 每 kernel 处理一个 panel"**，则每个 kernel 内部是"搬 16 列 → 算 → 搬回"，这时 panel 级 ping-pong（2.2 的 `pairOrdinal & 1`）才是有意义的。

## 3.6 归约指令的延迟实测（我们的 ReduceMax/ReduceSum 会踩）

**URL**: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html>

逐字引用：
> 根据单指令性能测试数据……**ReduceRepeat等归约指令的延迟时间约为Add指令的2-5倍**。
> 二分累加：将数据一分为二，使用Add指令将两部分数据相加……重复此过程。当二分累加后的数据量小于等于256Byte（一条指令一个Repeat的数据操作量），使用ReduceRepeat指令，一次执行得到归约结果。
> 通常来说，数据量较大，循环次数较多的场景，**二分累加方案性能 > ReduceRepeat单指令操作性能 > ReduceSum接口性能**。

实测（原文表，单位 cycle / μs）：
| 场景 | 二分累加 | ReduceRepeat |
|---|---|---|
| shape=30000, float | **172 cycle** | 242 cycle |
| shape=256, float（循环 100 次总时间） | 两次 ReduceRepeat 13 μs / 三次 ReduceDataBlock 13.94 μs / **一次 ReduceDataBlock + 一次 ReduceRepeat 8.44 μs** | — |

**Actionable for us**
- eigh 的 Jacobi 每轮要算 `off(A)` 范数、找最大元素、收敛判据——这些都是归约。**不要用高阶 `ReduceSum`/`ReduceMax` 接口**，改用"二分 Add 到 ≤256B，再一条 `ReduceRepeat`"；小 shape（256 元素，正好是 n=256 的一行）用"1× `ReduceDataBlock` + 1× `ReduceRepeat`"，实测比两次 ReduceRepeat 快 **1.5 倍**。
- Jacobi 的"找最大非对角元"如果写成逐元素比较 ≈ O(n²) 条标量指令，这是灾难；应改成"按行 Vector `Max`/`Abs`+`ReduceMax` 得到行最大值，再做一次小归约"。这与 2.4 里"把逐行 `GetValue` 换成 Vector `ReduceSum`"是同一条经验。

## 3.7 Vector 单元的基本约束（写 kernel 前必须记住）

**URL**: <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html>
> Vector计算单元的数据来自于Unified Buffer（UB），要求**32字节对齐**（3.1 同源）
> Cube……每次执行完成**两个 float16 的 16×16 矩阵乘**（A2 的 cube 单指令粒度）

**Actionable for us**
- Vector 的源和目的**都必须在 UB**（不能 GM 直算），所以"GM→UB→算→UB→GM"的最小往返是必然的；n=256 单阵 256 KB 装不下，就用"搬三角 + 按 16/32 列条带"的方式，**条带宽度取 32B 的整数倍（8 个 fp32）**，避免跨 bank group 冲突。
- `GetVecLen()` 在 A2 上**不支持**（那是 950 的接口，见 1.x 附注），**不要在 kernel 里用 `GetVecLen()` 推 lane 数**；A2 上要量实际吞吐就用 `GetSystemCycle()` 打点（官方 3.6 的表就是这么测的）。

---

# Q4. AscendC 里用 Cube（Matmul / Mmad）做小规模稠密乘法的官方口径

**URL（Mmad 直调）**: <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html>
**URL（矩阵计算 ISASI 索引）**: <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_ISASI.html>

## 4.1 `Mmad` 直调：签名、位置/对齐、fp32 是否支持

逐字（函数原型）：
```cpp
// 不传入bias
template <typename T, typename U, typename S>
__aicore__ inline void Mmad(const LocalTensor<T>& dst, const LocalTensor<U>& fm, const LocalTensor<S>& filter, const MmadParams& mmadParams);
// 传入bias
template <typename T, typename U, typename S, typename V>
__aicore__ inline void Mmad(const LocalTensor<T>& dst, const LocalTensor<U>& fm, const LocalTensor<S>& filter,
                            const LocalTensor<V>& bias, const MmadParams& mmadParams);
```
> 头文件路径为：`"basic_api/kernel_operator_mm_intf.h"`
> dst：结果矩阵C……支持的物理存储位置为 L0C Buffer（TPosition:CO1）。**LocalTensor的起始地址需要按照1024字节对齐。**
> fm：左矩阵A……L0A Buffer（TPosition: A2）。**起始地址需要按照512字节对齐。**
> filter：右矩阵B……L0B Buffer（TPosition: B2）。**512字节对齐。**
> bias：Bias矩阵……BT Buffer（TPosition:C2）。**64字节对齐。**
> 支持 Atlas A3 / Atlas A2 / Atlas 200I/500 A2 / Atlas 推理 AI Core / Atlas 训练

数据类型表（Atlas A2/A3 关键行，逐字）：
| A (L0A, Zz) | B (L0B, Zn) | C (L0C, Nz) |
|---|---|---|
| float | float | float |
| half | half | float |
| int8_t | int8_t | int32_t |
（即 **A2 上 fp32×fp32→fp32 是原生支持的**，不需要 HF32 技巧）

约束（该页"约束说明"，要点复述，非逐字；务必回原页核对）：
- 矩阵乘结果矩阵较小时（`(m/16)*(n/16) < 10`），每次 `Mmad` 后需要 `PipeBarrier<PIPE_M>()`，否则可能出现不同步问题；结果较大时 M 流水自身有序。
- `Mmad` 应避免 NaN 输入，否则可能执行报错。
- 边界值行为见《Mmad接口边界值汇总》。
> 矩阵乘的样例请参考 [Mmad样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/mmad)

**Actionable for us**
- 我们的 panel 更新是 **16×16 或 32×32 的极小 GEMM**：`(m/16)*(n/16) = 1 < 10`，**每次 Mmad 后必须 `PipeBarrier<PIPE_M>()`**，否则会拿到脏结果——这是一个"看起来对、结果偶尔错"的经典坑。
- fp32 原生支持，**不要**为了"提速"去开 HF32，精度会掉（eigh 对精度敏感，残差/正交性判据会被打穿）。
- 三个本地缓冲各 64/64/128 KB，**单次 Mmad 输出上限 128 KB**（fp32 = 128×256 或 256×128），所以"整块 256×256 一次算完"不可能，必须分块；分块大小按 64×64 fp32 tile（16 KB/A tile）最稳。

## 4.2 数据通路与带宽（决定"要不要用 Cube"）

**URL**: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/small_matrix_l1_buffer.html>
> 【优先级】高 —— 在进行cube计算时，当L1无法全载左右矩阵时，可以让**较小的矩阵长驻于L1上**，只分次搬运较大的矩阵，减少搬运次数。

`D:\cann2026\ascendc_mmad_research.md`（本机既有调研，含逐条出处）梳理的流水：
| 步 | 流水 | 数据 | 接口 | 头文件 |
|---|---|---|---|---|
| 1 | `PIPE_MTE2` | GM → L1 | `DataCopy(dst, src, const Nd2NzParams&)`（ND→NZ 随路转换） | `basic_api/kernel_operator_data_copy_intf.h` |
| 2 | `PIPE_MTE1` | L1 → L0A/L0B | `LoadData(dst, src, const LoadData2DParams&)` | `basic_api/kernel_operator_mm_intf.h` |
| 3 | `PIPE_M` | L0C = L0A × L0B | `Mmad(...)` | 同上 |

配套的跨流水同步矩阵（同文件）：
| 源流水＼目的流水 | PIPE_M | PIPE_MTE1 | PIPE_MTE2 | PIPE_MTE3 | PIPE_FIX |
|---|---|---|---|---|---|
| PIPE_M | - | 支持 | - | - | 支持 |
| PIPE_MTE1 | 支持 | - | 支持 | 支持 | 支持 |
| PIPE_MTE2 | 支持 | 支持 | - | 支持 | - |
| PIPE_MTE3 | 支持 | 支持 | 支持 | - | - |

**Actionable for us**
- 走 Cube 的代价是**三跳搬运 + 三次跨流水同步**（MTE2→MTE1→M→FIXPIPE）。对 `16×16` GEMM，搬运和同步的开销远大于计算本身，**Cube 在 n≤256 的 Jacobi 旋转里基本没有意义**（这一点和 2.4/2.3 的结论一致）。
- Cube 真正值得用的地方是 **`V·Q` 累积（K 大、N 大）与 Householder 的 rank-2 panel 更新（可拼到 64×64 以上）**；此时按官方建议让 "V 常驻 L1、Q 分次搬"，并用 L1 512 KB 装下 256×256 fp32（正好 256 KB×2 也装得下 A、B）。
- 4.1 的 `Mmad` 要求 1024 B/512 B 对齐，UB↔L0 的 `LocalTensor` 偏移必须按 tile 尺寸对齐分配（别玩 packing）。

## 4.3 HF32 / `SetMadType` 的真实现状

**URL**: <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_aux_config/SetHF32Mode.html>
（本机调研结论，`D:\cann2026\ascendc_mmad_research.md` 第 374-384 行）
> `SetHF32Mode` 是可选的精度/吞吐开关，不是前置条件。`SetHF32Mode(HF32Mode mode)`，取值 `HF32Mode::ENABLE` / `HF32Mode::DISABLE`。`ENABLE` = 乘法前把 FP32 舍入成 HF32（19 bit 尾数）以换取吞吐；`DISABLE` = 走常规 FP32 矩阵乘。
> `Fixpipe`、`DataCopy(GM→L1 ND2NZ)`、`CrossCoreSetFlag`、`SetHF32Mode` 在 **Atlas 训练系列**（910A）上全部不支持。

**关于 `SetMadType(MatrixMadType::NORMAL)`**：这是 **8.x 时代 Matmul 高阶 API 的旧名字**，语义等价于"开 HF32"，在 9.x 已被 `SetHF32Mode(HF32Mode::ENABLE/DISABLE)` 取代。**竞赛若用 CANN 9.0.0，请用 `SetHF32Mode`**；如仍见到 `SetMadType`，说明是 8.x 文档/样例，不要照抄。
**Actionable for us**：eigh 不要开 HF32；如果发现官方模板里偷偷开了（旧 Matmul 默认行为），要显式 `SetHF32Mode(HF32Mode::DISABLE)`，否则 n=256 的残差判据会失败，且**编译器/算子库版本一变就"莫名其妙不正确"**。

## 4.4 Workspace：`GetLibApiWorkSpaceSize` / 系统 workspace 必须算进 `currentWorkspace[0]`

**URL**: <https://asc.gitcode.com/api/Utils-API/platform_info/PlatformAscendC/GetLibApiWorkSpaceSize.html>
```cpp
uint32_t GetLibApiWorkSpaceSize(void) const
```
> 返回uint32_t数据类型的结果，该结果代表当前系统workspace的大小，单位为字节。接口正常返回workspace大小，当返回 `std::numeric_limits<uint32_t>::max()`（即 `UINT32_MAX`）则接口异常。
```cpp
auto ascendcPlatform = platform_ascendc:: PlatformAscendC(context->GetPlatformInfo());
uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
if (sysWorkspaceSize == std::numeric_limits<uint32_t>::max()) { return ge::GRAPH_FAILED; }
size_t *currentWorkspace = context->GetWorkspaceSizes(1);
currentWorkspace[0] = usrSize + sysWorkspaceSize;   // 用户 + 系统，一起申请
```
> Kernel直调：`platform_ascendc::PlatformAscendCManager::GetInstance()->GetLibApiWorkSpaceSize()`

**Actionable for us**
- 只要 kernel 里用了 **Matmul 高阶 API / 任何 AscendC 库 API**，就必须把 `sysWorkspaceSize` 加进 `currentWorkspace[0]`；漏了会表现为"偶发越界/精度错"，极难查。
- 9.0.0 的 kernel 内取系统 workspace 指针叫 **`GetSysWorkSpacePtr()`**（9.x）/ `GetSystemWorkspacePtr`（旧名），`GetUserWorkspace(workspace)` 取用户段。
- **纯 Vector 自研 kernel 的建议：一个 AscendC 库 API 都不要用**（尤其 `Matmul`/`ReduceSum` 高阶），这样 `sysWorkspaceSize=0`，workspace 完全自控——同时避免 4.3 里 HF32 之类的隐式行为。
- 顺带发现一个可能相关的新接口：`GetResGroupBarrierWorkSpaceSize`（<https://asc.gitcode.com/api/Utils-API/platform_info/PlatformAscendC/GetResGroupBarrierWorkSpaceSize.html>，与 1.x 提到的"framework barrier utilities"同族，若我们要用框架级 barrier 应查它）。

## 4.5 MIX 模式下的 blockDim 语义（Cube+Vector 协同）

见 3.4 的 `KERNEL_TYPE_MIX_AIC_1_2` 原文，以及 `D:\cann2026\ascendc_mmad_research.md` 第 526-529、572-577 行的核对结果：
| `__mix__(aiv, aic)` | 对应 KERNEL_TYPE | 同步模式 |
|---|---|---|
| `__mix__(0,1)` / `__mix__(1,0)` / `__mix__(1,1)` / `__mix__(1,2)` | `MIX_AIV_1_0` / `MIX_AIC_1_0` / `MIX_AIC_1_1` / `MIX_AIC_1_2` | 0 |
| `__mix__(1,1)` / `__mix__(1,2)` | `MIX_AIC_1_1` / `MIX_AIC_1_2` | 1、2 |
| `__mix__(1,2)` | `MIX_AIC_1_2` | 4（**仅 950**） |

> 原文：设置核函数类型为 MIX AIC:AIV 1:2，算子执行时会同时启动 AI Core 上的 Cube 核和 Vector 核，比如用户在 host 侧设置 `numBlocks` 为 10，则会启动 **10 个 Cube 核和 20 个 Vector 核**。

**Actionable for us**
- 一旦用 MIX 1:2：`numBlocks` 是 **AIC 的个数**，AIV 实际是 `2×numBlocks`；kernel 里 `GetBlockIdx()` 在 AIV 侧的取值范围是 `[0, 2*numBlocks)`，`GetTaskRatio()` 返回 2（`D:\cann2026\ascendc_mmad_research.md` 第 888 行核对过 `GetTaskRatio` 的表）。**tiling 里按"40 个 AIV"算的代码，切到 MIX 后必须改成 20 AIC + 40 AIV 的两套参数**。
- MIX 下 **AIC 与 AIV 之间必须自己做同步**（跨核只通过 GM），用 `CrossCoreSetFlag/CrossCoreWaitFlag` 模式 2（1.3），或让 `Matmul` 高阶 API 代劳。
- 我们前面已经论证 n≤256 不值得用 Cube，**所以建议 eigh 主路径保持 `KERNEL_TYPE_AIV_ONLY`，把"用 Cube"作为一个可回退的分支（大 n 或 batch）**。

## 4.6 官方关于"K 分段累加不落 GM"的两条优化（对 panel 累积有用）

**URL**: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/l0c_buffer_matmul_accumulate.html>
—— 标题即结论：**通过 L0C Buffer 数据暂存实现高效的矩阵乘结果累加**（L0C 128 KB 可以直接把多次 K 分段的累加留在片上，只搬出一次）。
**URL**: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/matmul_atomic_add.html>
—— **Matmul 开启 AtomicAdd 选项**（多核写同一 C 矩阵时用 DMA 原子累加，省掉"写 workspace + 二次归约"）。

**Actionable for us**：如果我们把 `A ← A - V·T·Vᵀ` 拆给多个核各算一块，则**要么用 `SetAtomicAdd<float>()` 直接累加进 GM（1.6），要么按 2.1 的 workGm 分区写法**。前者省一次搬运和一次全核同步，是本项目最值得做的 Cube 侧优化。

---

# Q5. AscendC 上的稠密线性代数（Cholesky / LU / QR / 特征分解）现状

## 5.1 官方库 ops-solver：**特征分解已经有人做，但官方对很多 n 直接回退 CPU**

**URL（仓）**: <https://gitcode.com/cann/ops-solver>
**URL（算子总表）**: <https://gitcode.com/cann/ops-solver/blob/master/docs/api_list.md>
**URL（Cheevj 文档）**: <https://gitcode.com/cann/ops-solver/blob/master/docs/zh/cheevj.md>
**URL（Cheevj kernel 源码）**: <https://gitcode.com/cann/ops-solver/blob/master/src/cheevj/cheevj_kernel.cpp>

> ops-solver 是基于昇腾NPU芯片的高级数值求解算子库，提供包括矩阵分解、矩阵求逆、**特征值计算、特征向量计算**、线性方程组求解等功能。
> | CANN 版本 | 时间戳 | 验证结果 | …… `9.0.0` | `20260422000325096` | ✅ PASS |

已有算子（`docs/api_list.md` 表，节选与我们相关的）：
| 算子 | 说明 |
|---|---|
| `cheevj` | 单精度复数 Hermitian 矩阵特征值分解，可选计算特征向量；**执行单元 = AI Core / Host CPU（按输入分发）** |
| `spotrf` / `cpotrf` | 单精度（复数）Cholesky 分解 |
| `sgeqrf` / `cgeqrf` | 单精度（复数）QR 分解 |
| `sorgqr` / `sormqr` | 由 Householder 表示生成 Q / 用 Q 左（右）乘 |
| `xlarft` | 由 k 个基本反射子构造块反射子的三角因子 T（`I - V T V^T`），**支持 FORWARD/BACKWARD** |
| `sgels` | 超定最小二乘（内部走 QR） |
| `sgetrf` / `sgetri` / `sgetrs` / `cgetrf` / `cmatinv_batched`(n≤32) | LU / 求逆 / 解方程 / 小批量求逆 |
| `cholesky（950）` | Spotrf/Spotrs/Spotri + batched |

`cheevj.md` 的关键自述已在 2.2 引用（**对角/2×2 块对角走 Host；部分小阶、三对角或大幅值输入走 Host Jacobi/Householder；固定形状或 padding 路径才走 device kernel，并可回退 Host**）。

**Actionable for us**
- **`xlarft`（块反射子 T）+ `sorgqr/sormqr` 就是我们 QR 化 + 三对角化路线的官方参照**：Householder 块化后，`A ← (I - V T Vᵀ) A (I - V T Vᵀ)ᵀ` 两次 TRMM/SYMM 就能做完，块宽 16~64。
- `cheevj` 的 `maxSweeps=10` + "固定形状特化"两条，直接支撑我们的"**按 n 全特化 + 迭代上限写死**"方案。
- 但请注意：**Cheevj 只支持 complex64，且 A2 支持、950 不支持**——不要指望直接调用它来参赛（语义也不同：我们要实对称 `eigh`）。

## 5.2 三角求逆 / 前缀扫描：现成的 Ascend C 案例

**URL**: <https://github.com/HyosungSink/CANN-AscendC-optimization-Cases>（67 个 case，CANN 9.0.0 + A2/A3）
- `66-tcuscan-triangular-inverse`（三角形求逆，Cholesky/QR 的核心步骤）
- `60-tcuscan-prefix-scan`（前缀扫描，用于三对角求解/递推）
- `12-contest-batchmatmul-maxsum-a3`（竞赛题多核归约，见 2.4）
- `14-contest-mhc-sinkhorn-a2`（含反复迭代 + 归约的竞赛题）

**Actionable for us**：`66` 的三角求逆是"逐列递推"型算法，它的分块/同步写法可以直接搬来做 `U⁻¹`（Cholesky 后处理）以及 QR 的 `R⁻¹`。**注意它属于"无法完全并行的递推"，和我们 eigh 的"逐 panel 递推"同构**，值得优先精读。

## 5.3 三份公开的 `aclsolverCheevj` 设计文档（最接近我们题目的公开材料）

**本地位置（只读）**：`D:\cann2026\ref\cann-ops-competitions\04_tasks\01_community-task-2026\tasklist\05-1-aclsolverCheevj\{willooo,xiao--hai,zzkuner}\docs\`
（对应公开仓 <https://gitcode.com/cann-ops-competitions> 的 `04_tasks/01_community-task-2026/tasklist/05-1-aclsolverCheevj/`）

**任务书给的性能基线 / 910B 目标（三份文档一致）**：
| N | jobz | uplo | A100 耗时(ms) | A100 GFLOPS | 910B 目标上限(ms) |
|---|---|---|---|---|---|
| 512 | V | U | 21.130 | 16.9 | **≤26.4** |
| 1024 | V | U | 87.717 | 32.6 | **≤109.6** |
| 2048 | V | L | 483.208 | 47.4 | **≤604.0** |
| 1024 | N | U | 8.293 | 172.6 | **≤10.4** |

`willooo` 的思路（逐字）：
> * MIX AIC 1:2 模式: VEC 核做 Jacobi 旋转 + Q 累积, CUBE 核做 V*Q GEMM
> * VEC 核间并行: round-robin tournament, n/2 对/step, 均分到各核
> * A: 行主序存储, strideN = ceil(n, 128), 行操作完全向量化
> * …在加载 V/Q 的 p、q 列进入 UB 时，使用 DataCopy 的连续传输加 UB 内转置，或直接在后续利用 CUBE 进行高效的行主序 GEMM 操作规避标量化访存。
> * UB 192KB: TBufPool 分配 4行+2tmp = 6*aN*4B
> | numBlocks | `GetCoreNumAic()` | MIX模式全部AIC核 |
> | strideN | ceil(n, 128) | 128字节对齐 |
> | aN | ceil(n, 8) | 向量操作对齐 |

`xiao--hai` 的思路（逐字）：
> * 同一 color 内的旋转参数可并行计算，矩阵更新使用 **tile 化 out-of-place** 方案避免写冲突
> * 1. 将矩阵划分为 `TILE_M x TILE_N` 的二维 tile。2. 每个 tile 根据行索引和列索引所属 pair，应用对应的 1x1、1x2、2x1 或 **2x2 变换**。
> * baseline 采用完整矩阵工作区，先保证并行更新无写冲突，再在性能优化阶段减少双缓冲和中间写回
> * 默认参数建议为 `tolerance=1e-6`、`maxSweeps=100`

**Actionable for us（这一节可能是全篇最有价值的"对标"）**
- **把我们的成绩放到这条标尺上**：A100 在 n=512 算特征向量要 **21 ms**，n=1024 要 **88 ms**。而我们 n=200 是 **14.9 ms**、n=256 是 **189 ms**。也就是说：
  - n=200 的 14.9 ms **一点都不丢人**（相当于 A100 同级水平）；
  - **n=256 的 189 ms 是明显的异常点**（按 n³ 缩放，n=200→256 应该只涨 2.1 倍 ≈ 31 ms，实际涨了 12.7 倍）。**必查项**：n=256 是否走了另一条分支（比如 `n>200` 触发 padding 到 256 的整块路径、或 `jobz`/`uplo`/tiling key 不同、或某处退化成逐元素标量循环）。这是把 189 → ~30 ms 就能进前三的最短路径。
  - 领先者 0.8 ms / 1.1 ms 的量级说明他们**大概率不是完整 Jacobi + 向量累积**，更像：(a) 只算特征值（`jobz=N`）的快路径——参考 A100 在 n=1024 `jobz=N` 只要 8.3 ms；或 (b) 固定形状 + 极少 sweep + 高度特化。
- **`strideN = ceil(n, 128)` 的 128 B 行对齐 + "列旋转改用 DataCopy 连续搬运 + UB 内转置"** 正好对上 3.2 的 bank 冲突分析：**不要按列做 strided 访问，要按行连续搬 + 片上转置**。
- 两份文档都选择 **"按 tile 做 out-of-place 更新（双缓冲矩阵）"** 而不是原地旋转，理由是"先保证无写冲突"。我们的 n≤256 完全放得下双缓冲（两个三角 128 KB×2 = 256 KB > 184 KB…… 所以 n=256 只能单缓冲 + tile 级原地更新，n=200 可以双缓冲）。**这条决定 tiling 结构，要在设计文档里写死。**

## 5.4 CUDA 侧的算法参考（算法可移植，代码不可移植）

来自本机 `D:\cann2026\ref\20261027suggestions.md`（其引用的实现索引）：
- <https://kernelindex.com/implementations/kernelbot-eigh-873092>（CUDA Jacobi32，小矩阵原型）
- <https://kernelindex.com/implementations/kernelbot-eigh-866330>（Two-sided Block Jacobi，中矩阵优化）
- <https://kernelindex.com/implementations/kernelbot-eigh-872246>（高性能 eigh 混合实现，大矩阵算法）

同文件结论（逐字）：
> 目前尚未确认存在可直接使用、且在 910B 上经过充分性能验证的完整高性能 FP32 `eigh` Ascend C 开源 Kernel。

**Actionable for us**：算法层用 block Jacobi（two-sided）＋ 三对角化两条腿；**"one-sided Jacobi for AᵀA" 不适合我们**（会把条件数平方，残差判据容易挂）。

## 5.5 其它检索到但价值有限的来源（记录备查）

- <https://xflops.sjtu.edu.cn/hpc-start-guide/ascend/ascend-c/>（上海交大 HPC 入门指南 · Ascend C 章）：把 Ascend C 类比 "CUDA C"，适合新人上手，无线性代数内容。
- <https://cann.csdn.net/>、<https://www.hiascend.com/developer/blog>：CANN 官方博客聚合页，**检索未发现 AscendC 上的 Cholesky/QR/eigh 实现文章**。
- <https://gitcode.com/cann/asnumpy>（哈工大 AISS/ISE + CANN 团队的昇腾原生 NumPy）：`numpy.linalg` 系列由 CANN 算子封装，**不是 Ascend C 自研 kernel**，但它是"哪些线性代数接口在 NPU 上已有实现"的最好索引。
- So360/Sogou/知乎检索 "AscendC eigh / 对称特征值分解 / 昇腾 特征值 算子" **均无有效结果**——说明这个方向的公开资料确实稀缺。

## 5.6 三角 BLAS 算子的官方范式：**唯一归属 → 完全不需要跨核同步**（强烈建议照抄这个骨架）

**本地材料**：`D:\cann2026\ref\cann-ops-competitions\【CANN社区任务】aclblasCsyr2算子设计文档.md`（CANN 社区任务：`aclblasCsyr2` 单精度复数对称秩-2 更新，Ascend 950PR/arch35）

> - 连续 `incx=incy=1` 且 `1≤n≤4096` 时，AIV 的 `numBlocks=min(n,aivCoreNum)`；其他布局按 n、SIMT 最小线程数和实际核数确定通用路径网格；
> - `rowsPerBlock = ceil(n / numBlocks)`，并以 `numThreads` 对齐 SIMT 最小线程数且不超过硬件上限；
> - 显式 UB 为 `UB=10×R×sizeof(float)=10×4160×4=166400` 字节/核。真实 GM 搬运长度仍由当前列的有效三角段决定；padding、向量空隙和未选三角不因对齐额外访问。
> - 复用列循环通过 **MTE2→V、V→MTE3、MTE3→MTE2 事件约束读写依赖**；非复用路径和退出处保留完整同步。**每列只由一个核负责，不存在跨核写入重叠。**
> - 四条固定 CSV 性能均值为 `6.101007 / 10.110013 / 20.399391 / 73.704643` us（n=512/1024/2048/4096）

**Actionable for us**
- 这是"**用数据划分消灭同步**"的官方范式：`numBlocks=min(n,aivCoreNum)`、每核按行段/列段唯一归属、**全程零 `SyncAll`、零原子、零 workspace**。我们在 eigh 的"逐列/逐面板"阶段可以完全照抄这个骨架（例如正交化/回代/向量归一化阶段）。
- **`10 平面 × 4160 float = 166400 B` 的 SoA 预分配 + "多留 64 元素保证末个寄存器访问不越界"** 是极其实用的 UB 布局技巧：把"每列临时量"全部预分配成定长平面，避免每列 `AllocTensor/FreeTensor` 的开销（n≤4096 时 UB 够用）。
- 他们明确"**不使用 FMA、不对 alpha=1 或指定测试形状设置数值捷径**"——竞赛里"为通过某个 case 而特判"是会被判违规/被隐藏 case 打穿的，这条纪律值得我们抄。
- 事件链 `MTE2→V、V→MTE3、MTE3→MTE2` 正好是单核内三段流水的最小依赖集；**照这个配对用 `SetFlag/WaitFlag`，不要再加 `PipeBarrier<PIPE_ALL>`**（1.8）。


---

# Q6. 同一道题（eigh / `linalg_eigh`）上其他队伍的公开材料

## 6.1 官方竞赛仓（本地已有一份，只读）

**URL**: <https://gitcode.com/cann-competition/2026CANNOperatorChallenge>（统一报名入口）
**本地副本**: `D:\cann2026\ref\cann-ops-competitions\`，结构：`01_official/`（cann-challenge-2025、cann-ops-ladder-2026、harness-challenge-2026、operator-challenge）、`02_enterprise/regional`、`03_university/`（多赛区 + `submission_example`）、`04_tasks/01_community-task-2026/tasklist/`、`05_honor/`（`competitions` 与 `tasks` 两个榜单目录）、`submit_code/`。

> CANN 挑战赛是由 CANN 开源社区主办的算子赛事。大赛依托华为算法挑战赛，配套算子开发基础知识课程。

**Actionable for us**
- **`05_honor/` 就是公开榜单历史**，可以反查"同题往届成绩分布"；`03_university/submission_example/` 给出官方提交目录结构，**提交前逐项对照，避免格式性失分**。
- `04_tasks/01_community-task-2026/tasklist/` 里除 `05-1-aclsolverCheevj` 外还有 `04-AsinGrad`、`算子实操工坊-杭州站-aclblasCtpsv算子开发(950)` 等；**`aclblasCtpsv`（三角解）与我们 QR/Cholesky 后处理同族**，可参照其验收要求。

## 6.2 三份 `aclsolverCheevj` 公开设计（唯一真正"同题"的公开材料）

见 5.3（`willooo` / `xiao--hai` / `zzkuner`）。要点再压缩：
- 算法全部选 **Jacobi**（cyclic / round-robin tournament / color 并行）；
- 并行粒度全部是 **pair 级**（n/2 对 / step），**没有一份用"全核 SyncAll 屏障 + 全局标量"的写法**——因为 pair 之间天然共享行列，只能 tile 化；
- 都有 **`jobz='N'` 快路径**（跳过 V/Q/GEMM）；
- 都把 **`n=512/1024/2048` 作为性能档位**，用 **A100 的 0.8×** 作门槛。

## 6.3 我们的定位与最短提分路径（基于全部材料的判断）

| 现象 | 材料依据 | 判断 |
|---|---|---|
| n=200 = 14.9 ms | A100 n=512 特征向量 21 ms（5.3） | **已属正常水平**，不必大改 |
| n=256 = 189 ms | 同上；n³ 缩放应为 ~31 ms | **异常，优先排查**（见下） |
| 领先者 0.8/1.1 ms | A100 `jobz=N` n=1024 = 8.3 ms | 领先者几乎肯定是 **`jobz=N` 或极少 sweep 的固定形状快路径** |

**n=256 的 6 个必查项（按怀疑度排序）**：
1. **`n=256` 是否被 padding 到 256 的"整块"分支**，而该分支的 UB 预算超了 184 KB（256×256×4=256 KB），导致**逐 tile 反复 GM↔UB 往返**（3.1 的算术）。
2. **是否存在逐元素 `GetValue()`/标量循环**（2.4 的实测：换成 Vector 归约即可从 11.7 ms → 29.6 μs）。
3. **是否按列 strided 访问行主序矩阵**（3.2 bank 冲突，3 倍损失；5.3 的 `strideN=ceil(n,128)` 就是解药）。
4. **`numBlocks` 是否恰好超过物理 AIV 数**（1.2 的"框架插入异常同步 → 卡死/极慢"，3.3 的头开销）。
5. **每轮迭代是否各发一次 kernel launch**（2.2：官方是"少量 kernel 串联"，不是"每 sweep 一个 kernel"）。
6. **归约用的是高阶 `ReduceSum` 接口**（3.6：应改二分累加 + `ReduceRepeat`）。

## 6.4 建议持续跟踪的检索目标（我未能直接拿到内容的）

- `gitcode.com/cann-competition/*` 各赛区的 `submit_code` 目录（部分需登录/权限，`web_fetch` 只拿到 README 摘要）。
- 微信群/评审 issue 中的"性能榜"截图（不公开）。
- 关键词组合：`"linalg_eigh" site:gitcode.com`、`"eigh" "AscendC" site:csdn.net`、`"特征分解" "Ascend C"`：**本次检索均无有效命中**，说明公开泄题/抄作业风险低，也说明**我们必须靠官方文档 + ops-solver 源码**。

---

# 七、最可执行的 10 条结论（按"能立刻改变分数"排序）

1. **n=256 的 189 ms 是异常值，先查它而不是查算法。** 对照 A100 基线（n=512 特征向量 21 ms、n=1024 `jobz=N` 8.3 ms），n=200→256 应按 n³ 涨到 ~31 ms。**优先排查 6.3 的 6 项**；这一步的期望收益是 **189 → 30 ms 量级**，远大于任何算法级优化。（材料：5.3 目标表、6.3）
2. **按列 strided 访问是"隐形 3 倍损失"，改成 `strideN=ceil(n,128)` 行对齐 + 连续搬 + UB 内转置。** 2201 的 UB 是 16 bank group × 3 bank × 4 KB，行宽 32 B，跨列访问会反复命中同一 bank group。（3.2、5.3）
3. **消灭所有逐元素 `GetValue()`/标量循环，归约改"二分累加 + `ReduceRepeat`"**（小 shape 用 1×`ReduceDataBlock`+1×`ReduceRepeat`，实测快 1.5×；30000 元素 172 vs 242 cycle）。（3.6、2.4）
4. **纯 Vector 就显式 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`；一旦用硬 `SyncAll()` 必须改 `KERNEL_TYPE_MIX_AIV_1_0`（带硬同步）**，否则白启 20 个 cube 核或直接卡死。（3.4、1.2）
5. **n≤256 不要跨核、不要屏障、不要 Cube。** 整块进 UB 的算术：n=200 全阵 160 KB（可行）；n=256 只能装三角 128 KB + 工作区。跨核只在 n≥512 或 batch>1 时启用，且按 2.4 的经验"20 核反而慢 2 倍"。（3.1、2.2、2.4、4.1）
6. **结构上选"少量 kernel 串联 + panel 级 ping-pong"，而不是"单 kernel 内 40 核屏障"。** 官方 `cheevj` 就是这么做的（`her2k → householder → tridiag_vectors → sturm → vectors`），并且用 `pairOrdinal & 1` 做双缓冲。（2.2、3.5）
7. **`Mmad` 小矩阵必须每次后置 `PipeBarrier<PIPE_M>()`**（`(m/16)*(n/16)<10` 时），且 fp32 原生支持、别开 HF32。（4.1、4.3）
8. **用 `SetAtomicAdd<float>()` / `DisableDmaAtomic()` 做多核累加**（910B 无标量原子，自旋锁一律非法），跨核累加进 GM 一次搞定，省掉 workGm 二次归约；对应官方 "Matmul AtomicAdd" 优化页。（1.6、1.7、4.6）
9. **按 n 全特化 kernel（编译期常量 + 迭代上限写死），对齐官方 `cheevj` 的 "固定形状/padding 路径走 device"**，并把 `maxSweeps` 固定成 10 量级。（2.2、5.1、5.3）
10. **把 `05_honor/` 榜单 + `03_university/submission_example/` 提交模板纳入日常流程**，并用 `GetSystemCycle()` 在自己的 kernel 里埋点，建立"cycle/毫秒"双口径基线（官方性能表就是这么测的）。（6.1、3.6、2.2）

---

# 八、来源清单（本次实际取到正文的页面/仓；Q1 的 API 页已逐条内联在 1.1-1.8）

**A. asc.gitcode.com（asc-devkit master 文档站，静态 HTML，最可靠的 API 源）**
1. <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html> —— 2201 架构规格（UB/L1/L0/带宽/1:2）
2. <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/architecture_spec.html> —— 架构索引（2002/2201/3002/3510）
3. <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html> —— 分离模式、Vector 源/目的在 UB
4. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/simd_operator_optimization.html> —— SIMD 优化总目录
5. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html> —— 优化建议总览表（33 条）
6. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html> —— 头开销随核数 / kernel 类型
7. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.html> —— UB bank 结构（2201 vs 3510）
8. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html> —— 2201 避坑写法（未逐字引用，列此备查）
9. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html> —— Double Buffer 1/3 利用率
10. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html> —— 归约延迟实测
11. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/small_matrix_l1_buffer.html> —— 小矩阵长驻 L1
12. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/l0c_buffer_matmul_accumulate.html> —— L0C 累加
13. <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/matmul_atomic_add.html> —— Matmul AtomicAdd
14. <https://asc.gitcode.com/api/SIMD-API/basic_api/Kernel-Tiling/set_Kernel_type.html> —— `KERNEL_TASK_TYPE_DEFAULT` / 表 2
15. <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_ISASI.html> —— 矩阵计算 ISASI 索引
16. <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/mmad_compute.html> —— Mmad 组
17. <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html> —— **Mmad 全量约束**
18. <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_aux_config/SetHF32Mode.html> —— HF32
19. <https://asc.gitcode.com/api/Utils-API/platform_info/PlatformAscendC/GetLibApiWorkSpaceSize.html> —— 系统 workspace
20. <https://asc.gitcode.com/api/Utils-API/platform_info/PlatformAscendC/GetResGroupBarrierWorkSpaceSize.html> —— 框架 barrier workspace（待查）
21. `https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/*`（`system_sync_overview` / `SyncAll` / `CrossCoreSetFlag` / `CrossCoreWaitFlag` / `IBSet` / `IBWait` / `PipeBarrier_ISASI` / `SetFlag_WaitFlag_ISASI` / `intra_core_sync`）—— Q1 全部出处
22. <https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetTaskRatio.html> —— MIX 下的 task ratio

**B. hiascend.com 静态文档（**CANN 9.0.0 商发版口径**，用于版本差异核对）**
23. <https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0204.html> —— 9.0.0 的 `SyncAll`（含"分离模式建议用硬同步 + 设 MIX_AIV_1_0"与死锁条件）
24. <https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0268.html> —— 9.0.0 核间同步索引（**确认没有 `AscendC::CrossCoreSync`**）
（注：`/820/`、`/80RC1/` 路径返回 AccessDenied，8.x 原文本次未取到。）

**C. 官方样例与源码（gitcode / GitHub）**
25. <https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/05_sync_control/sync_all> —— 全核同步样例
26. <https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/03_basic_api/05_sync_control/sync_all/sync_all.asc> —— 样例源码
27. <https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/mmad> —— Mmad 样例
28. <https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/01_memory_vector_compute/reduce> —— ReduceCustom（二分累加样例）
29. <https://gitcode.com/cann/ops-solver> / <https://gitcode.com/cann/ops-solver/blob/master/docs/api_list.md> / `docs/zh/cheevj.md` / `src/cheevj/cheevj_kernel.cpp` / `README.md` —— **官方特征分解实现**
30. <https://gitcode.com/cann/catlass> + `examples/37_streamk_matmul/README.md`、`examples/75_symm/README.md` —— 多核切 K、SYMM/TRMM 模板
31. <https://github.com/HyosungSink/CANN-AscendC-optimization-Cases> + `12-contest-batchmatmul-maxsum-a3/docs/optimal_log.md` —— 竞赛实测优化日志；`66-tcuscan-triangular-inverse`；`60-tcuscan-prefix-scan`
32. <https://gitcode.com/cann-competition/2026CANNOperatorChallenge> —— 2026 报名入口
33. <https://gitcode.com/cann/asnumpy> —— 昇腾 NumPy（线性代数接口索引）

**D. 本地材料（只读引用）**
34. `D:\cann2026\ref\cann-ops-competitions\04_tasks\01_community-task-2026\tasklist\05-1-aclsolverCheevj\{willooo,xiao--hai,zzkuner}\docs\` —— 三份 `aclsolverCheevj` 公开设计（含 A100 基线/910B 目标表）
35. `D:\cann2026\ref\cann-ops-competitions\` 下的 aclblas `Csyr2` 官方设计文档 —— 三角 BLAS 算子的 AIV 分工/性能门槛范式（**确认"每坐标唯一执行单元 → 零跨核同步"是官方推荐做法**，`numBlocks=min(n,aivCoreNum)`，实测 6.1/10.1/20.4/73.7 μs @ n=512/1024/2048/4096）
36. `D:\cann2026\ascendc_mmad_research.md` —— 本机既有 Mmad 调研（流水/同步矩阵/`GetTaskRatio`/HF32 出处已核对）
37. `D:\cann2026\ref\20261027suggestions.md` —— eigh 算法路线与 CUDA 参考实现索引（kernelindex.com 三条）

**E. 检索了但没有有效命中的方向（避免重复劳动）**
- `"linalg_eigh" site:gitcode.com`、`cann-eigh`、`"AscendC" eigh`：无公开仓库/文章。
- 知乎/CSDN/Sogou/So360 检索 "AscendC 特征值分解 / Cholesky 算子 / 昇腾 eigh"：无有效结果。
- `grep.app` 搜 `linalg_eigh`：只有 PyTorch/TinyNeuralNetwork 等 CPU/CUDA 命中，无 CANN 侧实现。



