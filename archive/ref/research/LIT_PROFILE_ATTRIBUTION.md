# LIT_PROFILE_ATTRIBUTION —— kernel 内部分段耗时归因：文献与工具能力调研

- 检索日期：2026-11-04（网络检索 **45+ 次**：`advanced_search` 22 / `web_fetch` 12 / `web_search` 1 / `research` 1 / `multi_search` 1 / `domain_search` 1 / `platform_search` 1 / `gh` 命令 12 条 / 直连 `raw.githubusercontent.com` 等 8 次）
- 来源：**§9 共 64 条**（其中 12 条仅用于转引 DOI/页码，**独立来源 52 条**），均带 URL + 年份 + 类型
- 定位：本文只做**归因方法论 + 工具能力边界**的文献取证。工具机械细节（19 个 flag、`PipeUtilization.csv` 逐列、`KernelScale` 怎么改 CMake）已在同目录 `LIT_MSOPPROF_MANUAL.md` 写透，本文不重复，只交叉引用。
- 纪律：每个数字带 URL；派生计算标 `[推导]`；查不到的一律在 §8 明说。

---

## §0 七行摘要

1. 「`193 ms` 只归因 40% 是否正常，答案是**正常、且这在文献里是可预期的**；最可行的归因方法是**内核时间戳打点（`PrintTimeStamp`/`GetSystemCycle`）+ 代码段级指标（`KernelScale`）+ simulator 逐行 `cycles` 三方交叉校准**，而不是继续调那个 `24.6 → 43.8 ns` 的单价」。
2. 你说「未归因 55–63%」吓人——但文献里公开的 **naive roofline 基线误差 >95%**（arXiv:2605.04178），而 roofline 类模型被明确定性为"只给 bound、不给预测"（Tay, arXiv:2005.13144）。**你的 40% 覆盖率处在正常区间；但它不能推出"存在未知瓶颈"，只能推出"这个模型没被验证"**。
3. **GPU 上不存在"逐行耗时"这个量**。Nsight Compute 的 Source 页给的是 **PC 采样计数**（`函数地址(uint64) → 样本数(uint64)`），逐行时间是 `该行样本/总样本 × kernel时长` 的**估算**；而且 NVIDIA 官方明说：**软件补丁类指标"该 replay pass 内从不采集 workload duration"，且"因此不可能用 host timer / CUDA event 反推时长"**（ProfilingGuide §2.2.3 / §2.5）。
4. **你们不是没有工具，是没用到**。A2 上官方**明确支持**：`PrintTimeStamp`（内核内真实时间戳，50 MHz ⇒ **20 ns 分辨率**）、`KernelScale` + `MetricsProfStart/Stop`（代码段级指标）、`Occupancy`（逐核耗时均衡，z-score+sigmoid，阈值 0.6）。你确认的那个缺口只有一处、且是官方承认的：**Source 页的 `Stall Sampling` / `GPR Count` 是 Ascend 950PR/950DT 独占**。
5. 「分段探针 kernel + `TaskDuration` 差分」在文献里有名字：叫 **差分剖析（differential profiling）**（SPE 1999；eGprof, EuroPar 2007）——不是野路子。但在你的场景里**机时根本不是瓶颈**：K=8 全表约 **34 秒**机时 `[推导]`，真瓶颈是编译/维护成本，而这一项有更省的解法（单二进制 + 运行期标量开关，见 §3.4）。
6. 更关键的一条：`TaskDuration` 的官方定义**含"调度到 AI 处理器的时间"和"结束响应时间"**，且这份地板随 `blockDim` 从 2.72 µs 涨到 12.66 µs——所以差分法必须**固定 blockDim** 或**逐 blockDim 扣地板**（你手上那张表正好就是标定数据）。
7. 下一步唯一该做的实验：在 4 个天然分界点（D&C 各层 merge、三对角化起止、回变换起止）插 `PrintTimeStamp`，把 `193 ms` 切成 5 段**真墙钟**，然后拿它去**校准**那个 `×1.78` 的单价——方向必须是"从测量到常数"，不是"凑常数到测量"。

---

## §1 GPU 侧：Nsight Compute / rocprof / VTune 到底能给什么

### 1.1 一句话答案

**没有任何一家厂商工具能给你"某一行代码花了多少纳秒"。** 它们给的是三类东西，任选其一或组合：

| 你想要的 | 工具实际给的 | 换算关系 |
|---|---|---|
| 逐行耗时 | 逐行**采样计数**（PC sampling） | `时间 ≈ 样本占比 × kernel 总时长` |
| 逐行 stall 次数 | 逐行**stall 样本计数**，按 40+ 个 stall 原因分类 | 同上，且是"谁的 stall"有偏 |
| 逐行执行次数 | **确定性计数**（instrumentation，非采样） | 精确，但改写了代码 |

### 1.2 Nsight Compute：逐条取证

**(a) Source Counters 是什么。** 官方 Profiling Guide 说得很直白：采集 `SourceCounters` section 后，可以在 **Source Page** 上查看指令执行/predication 细节，"along with Sampling information"（[[1]](#src1)）。也就是"源码行 + 采样信息"，不是"源码行 + 时长"。

**(b) 采样指标的数据形状。** Warp stall 类指标官方定义：

> "Collected using warp scheduler state sampling. ... These metrics have **instance values mapping from the function address (uint64) to the number of samples (uint64)**."（[[1]](#src1)）

即：**每个 PC 地址上有多少个"样本"**。没有时间字段。

**(c) 归因方向——这是个大坑。** 官方原话：

> "Warp stall samples are attributed to the **consumer instruction that is waiting on a dependency, not the producer**; use source and SASS context to find the root cause."（[[1]](#src1)）

所以"某行 stall 多"不等于"某行慢"——它可能是被**下游**某行拖住的。这条直接决定了 stall 归因**必须配合 SASS/源码上下文读**，不能当耗时表看。

**(d) 为什么 NVIDIA 自己也不给逐行时长。** Profiling Guide 的 replay 一节：

> "Metrics collected using software-patching introduce significant overhead during the workload execution. For this reason, **the workload duration is never collected in such a replay pass**."（[[1]](#src1) §2.5）

> "It is important though to note that this makes it **impossible to derive the workload duration using host-side timers or CUDA events** when profiling with Nsight Compute, as such methods would include the overhead introduced by the tool."（[[1]](#src1)）

同时：

> "Software-patched metrics incur the highest overhead, as they require the kernel to be modified and all patched instructions to execute additional code. ... software-patched metrics are collected in **separate replay passes** and therefore don't interfere with the correctness or precision of other metrics."（[[1]](#src1)）

**推论（关键）**：在 Nsight Compute 里，"逐行的精确执行次数"和"这个 kernel 到底跑了多久"是**在两次不同的 replay pass 里分别得到的**，你只能把它们**乘起来估**，且这个乘积本身没有误差界声明。这正是"逐行耗时不可得"的机制性原因，不是产品没做好。

**(e) 还有一个与你 `193 ms` 有关的精度陷阱。** 官方：

> "A metric such as hit rate (hits / queries) can have significant error if hits and queries are collected on different passes and **the kernel does not saturate the GPU to reach a steady state (generally > 20 µs)**."（[[1]](#src1)）

即 <20 µs 的 kernel 会被采样口径坑。**你的 `193 ms` 远大于这个门槛** `[推导: 193 ms / 20 µs ≈ 9650×]`，所以这一点对你们有利——但反过来，你们那些微秒级的探针 kernel（空 kernel 2.72–12.66 µs）**恰恰落在危险区**，其读数不可信。

**(f) 新版给了什么。** Release Notes 12.9 起新增可选 `PmSampling_WarpStates` section，用于"understanding warp stall reasons over the workload duration"，并提供 PM 指标的时间线视图（[[3]](#src3), [[1]](#src1)）。最新 Release Notes 说 warp sampling **默认聚焦 `_not_issued` 变体**，"避免把 stall 归到那些已被足够 warp 掩盖掉的位置"（[[4]](#src4), [[5]](#src5)）；而 2023.1 版一度**默认隐藏** not-issued 变体（[[6]](#src6)）——**同一个指标在三个版本里默认语义变了**，跨版本比数会翻车。

### 1.3 stall reason 是不是"无需逐行计时"的替代归因法？

**是，而且这是 NVIDIA 官方推荐的读法。** Compute Triage Guide 给了明确判据：

> "A single line contributing **more than ~30% of total stall samples** ... is a clear primary target."（[[2]](#src2)）

也就是说：不需要知道每行多少 ns，只需知道**stall 样本的分布**，就能定位首要瓶颈。这条判据在你们身上有直接对应物——`PipeUtilization.csv` 的 `ai*_scalar_*_stall_time` 列（见 §4.3d）：**聚集口径的 stall 归因在 A2 上是有的**，缺的只是"逐行"。

**但前提是**：stall 归因回答的是"为什么慢"，不回答"慢了多少"。要把 stall 变成毫秒预算，仍然必须做 §3 的差分或 §4 的打点。

### 1.4 `-lineinfo` / `nvprof --print-gpu-trace` / `nsys` 的分工

三种东西常被混为一谈，实际分工是：

| 工具/选项 | 层级 | 给什么 | 归因能力 |
|---|---|---|---|
| `-lineinfo`（编译选项） | 元数据 | 把 SASS 地址映射回 `文件:行`（等价于昇腾侧的 `-g`） | **只是映射表**，本身不测任何东西 |
| `nsys`（Nsight Systems） | **应用级时间线** | 每个 kernel 何时启动、跑了多久、CPU/GPU 重叠、gap | 告诉你"哪个 kernel 慢"，**不含 kernel 内部** |
| `ncu`（Nsight Compute） | **kernel 内部** | 计数器 + PC 采样 + Source 页 | kernel 内逐行/逐指令的**计数** |
| `nvprof` | 已废弃（CUDA 11 起） | 旧版合一 | 被拆成上面两个（[[7]](#src7), [[8]](#src8)） |

**对你们的映射**：`msprof`（整网时间线）≈ `nsys`；`msopprof`（单算子）≈ `ncu`；`-g` ≈ `-lineinfo`。你们的工具箱里这三层**都齐**，缺的是把 `msopprof` 的口径用满。

### 1.5 AMD ROCm 的做法（三个正交能力）

ROCm 的工具选择表把"我想知道什么"和"用哪个工具"直接对上（[[9]](#src9)）：

> "Which instruction is causing the stall? → `rocprofv3 --att` + RCV"

三条能力：

1. **ATT（Advanced Thread Trace）**——"records the **complete instruction-level execution history** of GPU wavefronts on targeted compute units"（[[10]](#src10)）。这是**轨迹（trace）而非采样**，所以它是唯一能给出"逐指令实际执行时序"的路子（[[11]](#src11)）。代价是数据量巨大、只覆盖部分 CU 的 wavefront。
2. **PC sampling**——两种实现，且**看架构**：Host Trap PC sampling（MI200 起）、Stochastic 硬件 PC sampling（MI300 起）（[[12]](#src12)）。也就是说"能不能做 PC 采样"本身是硬件代际问题。
3. **rocprofiler-compute（原 omniperf）**——kernel 级：某个 kernel 为什么慢、卡在哪个硬件资源（[[9]](#src9)）。

**这里有一条对你直接有用的经验**：AMD 把"逐指令真实时序"和"逐指令 stall 采样"做成了**两个不同工具**（ATT vs PC sampling），因为二者不可兼得。NVIDIA 亦然（trace vs PC sampling）。**所以"既要逐行、又要真实耗时"在任何生态里都需要额外手段**——这就是 §3 存在的理由。

另有一条历史告诫，来自 2024 年的 ROCprof 讲义（[[13]](#src13)），描述**旧一代**工具的边界：

> "Coarse-grained information about GPU kernel execution ... Host-side API tracing: When kernel was launched, How long it executed, **No insights within kernel execution**"

这正是你们现在的处境。

### 1.6 Intel oneAPI / VTune GPU 版

- **硬件辅助 stall 采样**：Intel Data Center GPU Max 系列实现的能力，把 Xe-Vector Engine 的 stall 事件**统计关联到已执行指令**并按 stall 原因分解（[[14]](#src14)）。机制上与 NVIDIA PC sampling 同类。
- **VTune GPU Compute/Media Hotspots**：有 **Source Analysis mode** 用来"find the most expensive operations and explore instruction execution"（[[15]](#src15)），并提供 EU Array Active/Stalled/Idle 三分类（[[16]](#src16)）。

**共同点**：三家都是"采样 → 计数 → 按原因分类"，**没有一家给逐行时长**。这不是实现偷懒，是机制上不可得（§1.2d）。

### 1.7 论文怎么说：这个困难是被正式承认过的

**(a) 2012 年就有人把这句话写进论文了。**

> "This is **not possible with established tools from NVIDIA or other third party CUDA tools**, which can only generate information about entire CUDA kernels."
> —— Dietrich et al., *Phase-Based Profiling in GPGPU Kernels*, ICPPW 2012（[[17]](#src17)）

这篇论文的整个贡献就是"在 CUDA kernel 的源码区域级记录性能信息"，即**区域级归因**。⚠️ 引用注意：DOI `10.1109/ICPPW.2012.59` 与页码 `414–423` 我是从第三方论文的引文列表转引的（[[18]](#src18)），**未亲验 IEEE 页面**，标注为**转引**。

**(b) 2025 年 OSDI 说现有 profiler 仍然不行。**

> "existing GPU kernel profilers, typically kernel-exclusive or hardware-dependent, often fail to capture fine-grained measurements."
> —— NEUTRINO, OSDI'25（[[19]](#src19)）

NEUTRINO 的方案是"**programmable probing**"：在汇编层插探针，做到"instruction-level 细粒度"，并强调"直接作用于指令，映射到具体硬件单元"（[[20]](#src20)）。它把探针做成 eBPF 风格的可编程接口（[[21]](#src21)）。
⚠️ 页码 `331–355` 来自第三方书目（[[22]](#src22)），标注为**转引**。

**(c) 2026 年的 LEO 把"where vs why"讲得最清楚。**

> "Vendor-provided GPU profilers ... can report stall distributions measured using PC sampling per GPU instruction. However, these tools show **where** stalls occur but **not why**."
> —— LEO, arXiv:2604.20032（[[23]](#src23)）

LEO 的做法是"backward slicing"：沿 CCT 依赖图回溯，把 stall 归到**根因生产者**。这从反面印证了 §1.2c 那条"stall 归到 consumer 而非 producer"的官方告诫——**归因方向是这门技术真正的困难所在**，不是数据采集。

**(d) kernel 内追踪的开销已经被压下来了。** ACM TOPC 2024 提出一种"compartmentalizing tracing phases"的插桩法，利用 GPU 的并行性降低 kernel 内追踪开销（[[24]](#src24)）。这说明"kernel 内插桩"在学术上已经是可工程化的事，不是禁区。

### 1.8 对你们项目的映射

| 你想问的 | GPU 生态怎么答 | 昇腾 A2 上的对应物 | 可及性 |
|---|---|---|---|
| 逐行耗时 | 做不到（机制性） | 做不到（`InstrTimeline` 是 950 独占） | ❌ 两端都没有 |
| 逐行 stall 计数 | PC sampling | `PcSampling`（**950 独占**）；Source 页 Stall Sampling（**950 独占**） | ❌ A2 无 |
| 逐行执行次数 | instrumentation（确定） | Source 页"执行次数"（**A2 支持**） | ✅ |
| 逐行 cycles | 无（GPU 也没有） | simulator `core*_code_exe.csv` 的 `cycles` 列（**A2 支持**） | ✅ 仿真 |
| 聚集 stall 归因 | HW counters | `PipeUtilization` 的 8 个 `ai*_scalar_*_stall_time`（**A2 支持**） | ✅ |
| 代码段级指标 | 区域插桩（论文级） | `KernelScale` + `MetricsProfStart/Stop`（**A2 支持**） | ✅ |
| 内核内真实时间戳 | 无官方等价物 | `PrintTimeStamp` + `GetSystemCycle`（**A2 支持**） | ✅ **独有优势** |

**这张表就是全文的核心结论**：在"逐行"这一格上，你们和全世界一样拿不到；但在**逐行 cycles（仿真）**、**代码段指标**、**内核时间戳**这三格上，A2 给的东西比多数人以为的多。

---

## §2 CPU 侧：`perf annotate` 凭什么给"逐行 cycles"

### 2.1 答案：采样 + IP→行号映射，没有魔法

`perf annotate` 的手册原文只有两句话交代机制：

> "This command reads the input file and displays an annotated version of the code. **If the object file has debug symbols then the source code will be displayed alongside assembly code.** If there is no debug info in the object, then annotated assembly is displayed."（[[25]](#src25)）

以及一个关键选项：

> "`-n, --show-nr-samples`  Show the **number of samples** for each symbol"（[[25]](#src25)）

一手文档（内核源码树）同此（[[26]](#src26)）。所以链路是：

```
硬件 PMU 溢出中断  →  记录 (event, IP, period)
                  →  IP 用 DWARF 查成 文件:行
                  →  按行累加 period
```

**"逐行 cycles" = 该行地址上被采到的 period 之和**。它之所以"看起来像耗时"，是因为 `cycles` 事件按定义就与时间线性相关。**换成 `instructions` 事件，同一套 `perf annotate` 给的就是"逐行指令数"，不是"逐行耗时"**——这一点和 §1.2 里 NVIDIA 的"计数 ≠ 时间"是同一个道理，只是 CPU 上恰好有个与时间同构的事件。

`perf` 的讲义也把这件事定性得很清楚：采样剖析是 "Non-invasive / Low overhead"，产出是"事件热图"（heat map of events）（[[27]](#src27)）。

### 2.2 采样精度与插桩精度的边界，有硬数字

`perf` 的采样间隔决定了它的时间分辨率不可能太细。想更细，就得走硬件辅助。SHIM（ISCA 2015）把这条边界量化了：

> "SHIM ... samples at resolutions as fine as **15 cycles**; **three to five orders of magnitude finer** than current continuous profilers."
> （[[28]](#src28)）

即：常规连续采样器分辨率在 10⁴–10⁷ cycles 量级，SHIM 做到 15 cycles。**代价是它需要"利用另一个核/SMT 上未使用的硬件"来跑观察线程**（[[28]](#src28)）——即需要专用硬件资源。

**对你们的启示**：`GetSystemCycle` 的 20 ns 分辨率 `[推导: 1/50 MHz]` 相当于 1.8 GHz 下的 ~36 cycles，**比常规 profiler 细，比 SHIM 粗**，且是**插桩**（不是采样），所以没有采样偏差但会扰动。**这是一个相当好的折中点**。

### 2.3 VTune Source View / AMD uProf

- **VTune Source View**：本质上与 `perf annotate` 同源（PMU 采样 + 源码映射），但额外提供 GPU 侧 stall 采样的 Source Analysis（[[15]](#src15)）。
- **AMD uProf**：CPU 侧同构工具。本轮**未取得 uProf 的一手文档**，见 §8。

三家的 CPU 侧 Source View **机制完全一致**：采样 + 调试信息映射。**没有一家是"逐行打点计时"**。

### 2.4 `gprof` / `callgrind` / `valgrind`：插桩路线的代价与边界

它们走的是另一条路——**插桩（instrumentation）**，不是采样：

| 工具 | 机制 | 精度 | 代价 |
|---|---|---|---|
| `gprof` | 编译期 `-pg` 插入 `mcount` | 函数级调用计数**确定**；时间来自采样 | 插桩 + 采样混用，函数级 |
| `callgrind`（valgrind） | 动态二进制翻译 + 指令计数 | 指令数**确定**（可复现） | 慢 10–100× 量级（本轮未取一手数字，见 §8） |
| `perf` | PMU 采样 | 统计 | 低 |

**关键洞察**：`callgrind` 给的是**确定性指令数**，`perf` 给的是**统计时间**。二者**不能互相替代**——前者可复现但不能换算成时间，后者能换算成时间但不可复现。**你们的 `hostsim` 指令计数属于前者，`msopprof` 属于后者**，这正是你们面临的同一组张力。

### 2.5 插桩的"扰动"不是线性的——这是最重要的一条文献

这条直接关系到你们做 K 个变体是否可信。IPDPS 2007 的实测结论：

> "even with **minimal instrumentation overhead, which increased instructions executed by less than 3%**, high perturbation resulted, which prevented one from correctly reasoning about metrics within a trace or across traces."
> —— *Understanding Measurement Perturbation in Trace-based Data*（[[29]](#src29)）

同组的报告把结论提炼成三条（[[30]](#src30)）：

> - "**Low overhead ≠> low perturbation** — Minimal instrumentation overhead can result in significant perturbation"
> - "**Perturbation is application specific**"
> - "**Perturbation is not monotonic**"

**"非单调"是最致命的一条**：如果你的 K 个变体是"提前返回的 K 个截断点"，扰动随截断点**不单调**，那么 **`TaskDuration` 的差分可能为负，或出现"截掉更多反而更慢"**。这不是 bug，是探针效应的已知性质。

同一现象的另一种表述（probe effect，2014）：

> "Instrumentation overhead, **no matter how small it is**, may intrude and change the execution behavior of the program and, consequently, introduce probe effect."
> （[[31]](#src31)）

### 2.6 差分剖析是**标准做法**，有名字有工具

你的"K 个变体 + 差分"不是野路子，它有一个 1999 年就定名的术语：

> "The basic idea behind **differential profiling** is to collect measurements at multiple load levels (bucketed into sets of interest, e.g. by function or by machine instruction) and **compare corresponding buckets** of these data sets. The most common comparison methods are ratio, weighted differences, and percentage."
> —— *Differential profiling*, SPE 29(3), 1999（[[32]](#src32)）

以及 eGprof（EuroPar 2007）：

> "Comparing performance profiles from two runs is an essential performance analysis step that users routinely perform."
> （[[33]](#src33)；工具页见 [[34]](#src34)）

**但注意差别**：文献里的差分剖析是"**同一个程序，两次不同的输入/负载**"，而你们要做的是"**K 个不同的程序，同一输入**"。前者不改变代码，后者改变代码——**后者引入了 §2.5 的扰动，这正是文献差分剖析通过"不改代码"规避掉的东西**。这是你们方案与标准做法的**关键偏离**，必须承认。

---

## §3 「分段探针 kernel + `TaskDuration` 差分」：文献、坑、成本

### 3.1 它叫什么

- **正统名字**：差分剖析（differential profiling）。见 §2.6（[[32]](#src32), [[33]](#src33)）。
- **你们的具体变体**（按代码截断点生成 K 个变体、差分 `TaskDuration`）：本轮检索**没有**找到专门术语或专文。常见近似表述有"artificial truncation"、"partial execution"、"incremental timing"，但**均未在学术文献中形成定名**（详见 §8-1）。
- **结论**：可以说"这是差分剖析的一个变体"，**不能说"这是标准做法"**——标准做法是不改代码的差分剖析。

### 3.2 五个坑（每条都有源）

**坑 1｜编译器会把被截断的工作整段删掉。**
这是最直接的风险：你 `return` 掉后半段，后半段的输入计算就成了死代码，DCE 会连带删除**前半段**的部分逻辑，于是"截断"根本没截在你以为的地方。ICS 2020 的 *What Every Scientific Programmer Should Know About Compiler Optimizations?* 系统讨论了这类"编译器消除你以为会执行的计算"的问题（[[35]](#src35)）。ASPLOS'22 则专门用 DCE 的视角去找编译器漏掉的优化（[[36]](#src36)）——说明 DCE 的边界行为本身是研究对象，不能靠直觉预测。

**坑 2｜扰动非单调（§2.5）。** 截断改变寄存器/UB 压力、改变指令调度、改变 bank 冲突模式，效果**不可加**。`TaskDuration(A→B) + TaskDuration(B→C) ≠ TaskDuration(A→C)` 是**默认预期**，不是异常（[[29]](#src29), [[30]](#src30)）。

**坑 3｜L2 被清。** `msopprof` 官方：`--replay-mode` 的 `kernel` 模式和 `range` 模式**会清除 L2 cache 数据**，`application` 模式不会（[[37]](#src37)）。所以：
- 若用默认 `kernel` 模式重放，**每个变体都从冷 L2 开始**——这对"比较变体"反而是**好事**（口径一致）；
- 但若你混用 `application` 模式，冷热不一致，差分出负数不要惊讶。

**坑 4｜降频。** 官方把这件事写进了 `--warm-up` 的说明里：

> "当部分算子使用 msOpProf 采集时，会**达不到芯片提频的最小任务耗时产生降频**，从而会对交付件的结果产生一定影响。在该情况下，可用 `--warm-up` 指定预热次数，提前提升 **AI 处理器**的运行频率。"
> 默认值 **5**，取值范围 **[0, 500]**。（[[37]](#src37)）

注意官方默认是 **5**，不是 30——你说"要 ≥30"是你自己的实测结论，与官方默认不同，**这个差异本身就是一条未证实项**（§8-3）。

**坑 5｜`TaskDuration` 不是纯 kernel 时间。** 官方定义：

> "`Task Duration(us)`：Task 耗时，包含**调度到 AI 处理器的时间**、AI 处理器上的执行时间以及**结束响应时间**。"
> （[[38]](#src38)）

所以每个变体都带一个**与业务无关的常数项**，且这个常数项**随 blockDim 变**（你们的空 kernel 地板数据正好证明了这点）。**差分前必须扣地板，或全程固定 blockDim。**

### 3.3 机时估算：这不是瓶颈 `[推导]`

用你们自己的数字：

- 单次 `193 ms`；K 个变体平均时长按线性截断估 **≈ 96.5 ms**（半程）`[推导]`；
- 每变体 launch 数 = `--warm-up 30` + `iterations 5` = **35**；
- K = 8 ⇒ 总 launch = **280**；
- 总机时 ≈ `280 × 0.0965 s` ≈ **27 s**；按最坏的"每变体都跑满 193 ms"算 ≈ **54 s**。

**结论：K=8 全表 < 1 分钟机时。** 机时**完全不是**拒绝这个方案的理由。真正的成本是：
- **8 次重编译**（若走"每变体一个源码"路线）；
- **8 套变体代码的维护与正确性校验**（每套都得能编译、能跑、不 UB）；
- **§3.2 五个坑的逐个排查**。

### 3.4 更省的办法（这是本节最有价值的一条）

**不要做 K 个二进制，做一个二进制 + 运行期标量开关。**

```cpp
// 只示意结构，不是在改你们的代码
// stage 从 GM 读入（运行期），编译器无法静态求值 ⇒ 不会被 DCE
__gm__ int32_t* stage;            // 0..K-1
for (int lvl = 0; lvl < DC_LEVELS; ++lvl) {
    if (lvl > *stage) break;      // 截断点由运行期决定
    merge_level(lvl);
}
```

为什么这样更好，逐条对坑：

| 坑 | 单二进制 + 运行期开关 | K 个二进制 |
|---|---|---|
| 坑 1（DCE） | `*stage` 是运行期值，**编译器必须保留全部代码** | 每个变体都要人工检查 DCE |
| 坑 2（扰动非单调） | 寄存器/UB 压力/调度**全程完全一致**（同一份代码），扰动来源被消掉 | 每变体一套 codegen，扰动不可控 |
| 坑 3（L2） | 同一会话内一致 | 一致（但需逐变体重放） |
| 坑 4（降频） | 预热做**一次**即可，后续 K 次都在同一高频态 | 每变体都要重新预热 30 次 |
| 坑 5（地板） | blockDim 固定，地板常数恒定 | 若变体改了 blockDim，地板也变 |

**这是把"K 次重编译 + K×30 次预热"压缩成"1 次编译 + 1 次预热 + K 次 launch"**，并且顺手消掉了坑 1 和坑 2 的大半。代价：`if (lvl > *stage) break;` 本身引入一点点标量开销（每层一次比较），必须在 K=0 和 K=max 两端各测一次**同一构造**以扣除这个开销。

**关于"一次 launch 内扫完整张 K 表"**：**做不到**。因为 `TaskDuration` 是**每次 launch 一个标量**，你无法在一次 launch 里得到 K 个独立的时长读数。**但你可以做到"一次 profiling 会话内扫完 K 表"**（`--launch-count=K`，或外层 host 循环 K 次），这在工程上等价，成本已如 §3.3 所示可接受。

### 3.5 判决

| 维度 | 评价 |
|---|---|
| 是否有文献支撑 | ✅ 有（差分剖析，SPE'99 / eGprof EuroPar'07） |
| 是否"标准做法" | ❌ 不是标准形态（文献版不改代码） |
| 机时是否可接受 | ✅ 完全可接受（<1 min） |
| 工程成本 | ⚠️ 中高（必须用 §3.4 的单二进制版本才能降到"中"） |
| 精度 | ⚠️ 中（引入非单调扰动，且只能给"区间边界"不能给"区间内分布"） |
| **是否应为第一选择** | ❌ **不应**。见 §7：有成本更低、精度更高的路（内核时间戳） |

---

## §4 昇腾生态现状

### 4.1 `gh` 检索：我用的命令 + 结果（含 0 命中）

> 下面每条都是实际执行的命令，可复现。认证账号 `7icence1Z`（`gh` 2.102.0）。

| # | 命令 | 结果 |
|---|---|---|
| 1 | `gh search repos msopprof --limit 10` | **3 命中**：`Ascend/msopprof`（官方）、`PsycheLee/msopprof`、`xiaobingling93-pixel/Ascend-msopprof`（openlibing-ai 自动镜像） |
| 2 | `gh search repos msprof --limit 10` | **3 相关**：`Ascend/msprof`、`Ascend/msprof-analyze`、`chenzomi12/msprof_analyze`；其余为质谱分析等同名噪声 |
| 3 | `gh search code "msopprof" --limit 10` | 命中官方 docs、社区 skill `majiayu000/claude-skill-registry`、`kali20gakki/msAgent` |
| 4 | `gh api repos/Ascend/msopprof/contents/docs/zh/user_guide --jq '.[].name'` | 7 个文档：`attention / extended_functions / msopprof_performance_data / msopprof_simulator_performance_data / msopprof_simulator_user_guide / msopprof_usage / msopprof_user_guide` |
| 5 | `gh api repos/Ascend/msopprof/git/trees/master?recursive=1 --jq '.tree[].path'` | 拿到全树（含 `docs/zh/figures/warp_stall热点图.png`、`自定义打点图.png`） |
| 6 | `gh search code "TaskDuration" --limit 8` | **0 相关命中**（全是 Unity/Go/TS 业务代码里的同名枚举/类型） |
| 7 | `gh search code "aiv_time" --limit 8` | **命中 2 仓**：`chiro2001/deepseek-v4.1-flash-ascend910B`（大量 `aicore_time/aiv_time/aic_mac_time/...` 解析脚本）、`tile-ai/tilelang-ascend`（`aiv_time(us)` 使用） |
| 8 | `gh search repos "ascend profiling" --limit 8` | 3 命中，均为 vLLM/整网级 profiling（`MosCloud/skills`、`LiuLarry/vllm-ascend-profiling`、`ai-coding-zt/ascend-profiling-web`） |
| 9 | `gh search repos "ascend per-operator performance breakdown" --limit 6` | **0 命中** |
| 10 | `gh search code "MetricsProfStart" --limit 8` | **命中 5 仓**：`hicann/asc-devkit`、`ckorikov/asc-devkit`、`HHHzy0903/MiniCPM-V-Ascend-NPU`、`NJU-cerulean/AscendC`、`Ack508/codex-cannbot-ascendc-kernel-direct`——**证明这个 API 在开源 Ascend C 里是可用的、有实现头的** |
| 11 | `gh search code "aic-metrics=KernelScale" --limit 6` | 命中官方 docs + `yueliang13/cann-ops-adv-vllm`（实跑命令里带 `KernelScale,Roofline,TimelineDetail,Occupancy,MemoryDetail`）+ `yqsstudy/ms_rag` + `mindstudio-docs` |
| 12 | `gh search code "eigh AscendC" --limit 6` | **0 命中** —— 没有任何公开仓库把 `eigh` 和 Ascend C 放在一起 |

**这 12 条的整体图景**：昇腾性能工具链在 GitHub 上有**完整官方镜像**（`Ascend/msopprof`、`Ascend/msprof`、`Ascend/msprof-analyze`），文档齐全；但**社区层面几乎没人做过"单个算子的内部分段归因"**——`TaskDuration` 代码检索 0 相关命中、`per-operator breakdown` 仓库检索 0 命中、`eigh + AscendC` 0 命中。你们在这个问题上**没有可抄的作业**。

一个正面发现：`chiro2001/deepseek-v4.1-flash-ascend910B` 这个仓库写了大量脚本解析 `aicore_time / aic_scalar_time / aiv_time / aiv_scalar_time / aic_mac_time / aic_mte2_time / aiv_vec_time`（[[39]](#src39)）——这说明**"按 pipe 分列的时间"是社区实际在用的归因粒度**，而它远粗于"逐行"。

### 4.2 官方能力矩阵：你说法**完全准确**，且这是官方文档原文

`msopprof` 用户指南的**表 10（msOpProf 热点图的功能介绍）**（[[37]](#src37)）逐列给出各产品的支持情况。原文摘录（A2 列）：

| 列名 | Atlas A2 | A3 | 推理系列 | 950PR/950DT | 说明 |
|---|---|---|---|---|---|
| 源码 | **支持** | 支持 | 不支持 | 支持 | - |
| 指令 PC 地址 | **支持** | 支持 | 不支持 | 支持 | - |
| PIPE | **支持** | 支持 | 不支持 | 支持 | - |
| 执行次数 | **支持** | 支持 | 不支持 | 支持 | 查看算子源码与指令的执行次数 |
| GPR Count | **不支持** | 不支持 | 不支持 | 支持 | 寄存器使用情况 |
| GPR Status | **不支持** | 不支持 | 不支持 | 支持 | 寄存器使用状态 |
| L2Cache 命中率 | **支持** | 支持 | 不支持 | 不支持 | 模拟代码行和指令维度 |
| Process Bytes | **支持** | 支持 | 不支持 | 支持 | 与 GM 有关的数据搬运量 |
| Stall Sampling (All Samples) | **不支持** | 不支持 | 不支持 | 支持 | 等待次数，包含 active |
| Stall Sampling (Not Issue) | **不支持** | 不支持 | 不支持 | 支持 | 等待次数，不包含 active |

**你在任务描述里写的清单（源码/PC/PIPE/执行次数/L2 命中率(模拟)/Process Bytes 有，`GPR Count`/`GPR Status`/`Stall Sampling` 无）与这张表逐字吻合。** 这不是你们的观测失误，是官方登记的能力边界。

并且 `Stall Sampling` 的实现入口 `PcSampling` 明确写着：

> "`PcSampling`：展示 simt 算子上板运行的 stall 信息 ... **仅 Ascend 950PR&950DT 系列产品支持该功能**。"（[[37]](#src37)）

配套的 **Warp Stall 热点图** 同样：

> "仅 Ascend 950PR&950DT 系列产品支持该功能。该功能在开启参数 `--aic-metrics=PcSampling` 时生效。"（[[37]](#src37)）

`InstrTimeline`（"直观展示每条指令的**实际运行耗时**"）也是 950 独占（[[37]](#src37)）。**这正是"逐行真实耗时"在昇腾上的位置——2026 年的新硬件，不是 A2。**

### 4.3 但你漏掉的四件东西（都在 A2 上）

#### (a) `PrintTimeStamp` —— **内核内真实时间戳，A2 支持**

官方 API 文档（产品支持表里 **Atlas A2 训练/推理系列产品 = √**）（[[40]](#src40)）：

> "提供时间戳打点功能，用于在算子 Kernel 代码中标记关键执行点。调用后会打印：
> - `descId`：用户自定义标识符，用于区分不同打点位置；
> - `timeStamp`：**当前系统 cycle 数**，用于计算时间差 ...
> - `pcPtr`：pc 指针数值 ..."

```cpp
__aicore__ inline void PrintTimeStamp(uint32_t descId)
```

约束（同页）：

- **默认关闭**，需加编译选项 `-DASCENDC_TIME_STAMP_ON` 开启；
- "该功能主要用于**调试和性能分析**，开启后会对算子性能产生**一定影响**，**生产环境建议关闭**"；
- `descId` 的 `[0, 0xffff]` 留给 Ascend C 内部，用户建议 **> 0xffff**；
- **单次调用打印总量不可超 1 MB**（含框架头尾），超了就不打印；自定义算子工程下"一个算子所有 Dump 接口在**每个核上**的 Dump 总量不可超 1 MB"。

**这直接推翻了你们"kernel 内部没有计时点"的前提。** 而且 `[推导]` 按打印示例一行约 100 B 估，1 MB ≈ 10⁴ 条/核；K=8 个探针 × 6 次 launch 只有 48 条/核 ≈ 5 KB，**余量三个数量级**。

#### (b) `GetSystemCycle` —— 时间戳的换算基准，A2 支持

官方（[[41]](#src41)）：

> "获取当前系统 cycle 数，若换算成时间需要按照 **50 MHz** 的频率，时间单位为 us，换算公式为：**time = (cycle 数 / 50) us**"

```cpp
__aicore__ inline int64_t GetSystemCycle()
```

**约束（这条最容易被忽略、也最容易让读数错得离谱）**：

> "该接口是 **PIPE_S 流水**，若需要测试其他流水的指令时间，需要在调用该接口前通过 **PipeBarrier** 插入对应流水的同步。"

官方示例正是：

```cpp
PipeBarrier();
int64_t c0 = AscendC::GetSystemCycle();
AscendC::Add(dstLocal, src0Local, src1Local, 512);
PipeBarrier();
int64_t c1 = AscendC::GetSystemCycle();
// time(us) = (c1 - c0) / 50
```

`[推导]` 50 MHz ⇒ **20 ns / count**；193 ms = 9.65×10⁶ counts，**动态范围绰绰有余**；对单个 D&C 层（假定 ms 量级）也有 ≥10⁵ counts，相对误差可忽略。

#### (c) `KernelScale` + `MetricsProfStart/Stop` —— 代码段级指标，A2 支持

`--aic-metrics` 的 `KernelScale` 项（[[37]](#src37)）：

> "使能算子 Kernel 侧**指定代码段范围内**的性能指标采集（KernelScale）。KernelScale 可对算子 Kernel 侧指定代码段范围进行调优。需先配置 `--aic-metrics=KernelScale`，然后选其中的一项或多项算子性能指标 ... 指定代码段范围时，需要在算子 Kernel 侧对应的代码段前后进行设置，具体设置请参见 ... `MetricsProfStart` 和 `MetricsProfStop` 接口。**仅 Atlas A3 系列产品和 Atlas A2 系列产品以及 Ascend 950PR&950DT 系列产品支持该功能。**"

API 本身（[[42]](#src42)）：

> "用于设置性能数据采集信号启动，和 `MetricsProfStop` 配合使用。使用工具进行算子上板调优时，可在 kernel 侧代码段前后分别调用 `MetricsProfStart` 和 `MetricsProfStop` 来指定需要调优的代码段范围。"
> `__aicore__ inline void MetricsProfStart()`；产品支持表 A2 = √

**这是"官方推荐的 kernel 内分段归因做法"**——用一段代码界定一个区间，让 profiler 只报这个区间内的 pipe 指标。开源 Ascend C 里有实现头（`impl/basic_api/kernel_prof_trace_intf_impl.h`，`gh` 检索第 10 条命中），说明它是真能用的，不是纸面功能。

⚠️ **但要说清它给什么**：官方只说"性能指标采集"，**没有明确列出该区间是否有一个"耗时(us)"列**。这是本文的一条未证实项（§8-5）。从指标清单（`PipeUtilization`/`Memory`/`ArithmeticUtilization` 等）看，**它给的是区间内的 pipe 时间与占比**——如果 `PipeUtilization` 在区间内也输出 `aiv_time(us)`，那 `KernelScale` 就等于"分段耗时"，价值极高。**这一条必须上机确认，10 分钟的事。**

#### (d) `PipeUtilization.csv` 的 8 个 stall 列 —— **聚集 stall 归因在 A2 上是有的**

你写"Stall Sampling 全部不支持"——**在 Source 页确实不支持，但在 `PipeUtilization.csv` 里是支持的**。官方性能数据文档的 `aic_scalar_*` 系列字段（[[38]](#src38)）包括：

- `ai*_scalar_wait_time(us)`（标量等待总时间）
- `aic_scalar_mte1_stall_time(us)` / `aic_scalar_mte2_stall_time(us)` / `aic_scalar_mte3_stall_time(us)`
- `aic_scalar_cube_stall_time(us)` / `aic_scalar_fixp_stall_time(us)`
- `aiv_scalar_vector_stall_time(us)`
- `aiv_scalar_stall_by_ub_time(us)`

**这是"按等待队列分类的 stall 时间"，单位是 us**——正是 NVIDIA `stall_long_scoreboard` / `stall_mio_throttle` 那一类东西的昇腾对应物，只是粒度是**整核**而非逐行。

配合 `ResourceConflictRatio.csv` 的 `aiv_vec_wait_ratio` / `aic_cube_wait_ratio` / `aic_mte*_wait_ratio` / `aiv_vec_bankgroup_cflt_ratio` / `aiv_vec_resc_cflt_ratio`（同源，见 `LIT_MSOPPROF_MANUAL.md` §3），你们其实**已经能做"为什么慢"的归因**（§1.3 的 NVIDIA 判据），只是不能做"慢了多少、在哪一行"。

#### (e) 附赠：`Occupancy` —— 逐核耗时均衡，A2 支持

> "`Occupancy`：使能生成**核间负载分析图** ... 各物理核之间，会针对**耗时、数据吞吐量及 Cache 命中率**分别进行对比，采用 **z-score + sigmoid** 对负载数据进行归一化处理，并以 **0.6** 作为阈值判断核心负载是否处于均衡状态，命令行界面会给出相应的调优建议。**仅 Atlas A3 系列产品和 Atlas A2 系列产品以及 Ascend 950PR&950DT 系列产品支持该功能。**"（[[37]](#src37)）

这条直接回答你 §6 的 straggler 问题（详见 §6.4）。

#### (f) 附赠：`TimelineDetail` —— 上板 + 仿真流水图一起出，A2 支持

> "`TimelineDetail`：使能**采集上板运行数据的同时**，生成**仿真指令流水图**和**仿真代码热点图** ... 仅 Atlas A3 系列产品和 Atlas A2 系列产品以及 Ascend 950PR&950DT 系列产品支持该功能 ... 需使能 Default 才能生成 csv：`msopprof --aic-metrics=TimelineDetail,Default`"（[[37]](#src37)）

即：**一次采集同时拿到"真实上板读数"和"仿真逐指令流水"**，这正是"校准"所需要的形式（§7 路线 4）。

### 4.4 仿真侧：逐行 `cycles` 确实存在，而且分到 AIV 子核

官方仿真性能数据文档（[[43]](#src43)）：

> "代码行耗时数据文件为 `core*_code_exe.csv`，* 代表核编号（0~n），存放各计算单元上**每条代码行的执行耗时信息**，协助用户快速定位代码中最耗时的部分。"

字段：

> "`cycles`：该代码行所涉及的指令在 AI Vector Core/AI Cube Core 上执行的 **cycle 总数**。"

指令级是 `core*_instr_exe.csv`：

> "`cycles`：该指令在 AI Vector Core/AI Cube Core 上执行的 cycle 总数。"

**而且目录结构是 `core0.veccore0_*` 和 `core0.veccore1_*`**（[[43]](#src43) 的文件树示例）——即 A2 的 **AIC 与两个 AIV 子核分别出文件**。这对你们很关键：D&C/三对角化主要在 AIV 上，`veccore0` 和 `veccore1` 的耗时分布本身就是一个可归因维度。

⚠️ 但这是**仿真 cycles，不是设备频率下的时间**（你也点了这一点）。换算需要一个标定因子，而"标定因子怎么来"正是 §7 路线 1/2 能提供的。

### 4.5 中文检索：逐行/分段归因基本没人写过

- `sogou`（`domain_search`）：`昇腾 msprof 算子 耗时 分段 性能分析 逐行` → 5 条，最相关的只有博客园《昇腾性能分析工具体系》（工具综述），**无逐行/分段内容**（[[44]](#src44)）。
- `juejin`（`platform_search`）：`昇腾 Ascend C 算子 性能分析 msprof 耗时 拆解` → 20 条，最好的一条是《基于 Ascend C 的 Matmul 算子性能优化最佳实践》（[[45]](#src45)），讲的是**优化手法**而非**归因方法**；其余为环境搭建/调用入门。
- `multi_search`（中文）：`昇腾 算子 耗时 分阶段 msprof 性能分析 逐行 耗时拆解` → **结果完全跑偏**（电力汽车、OI 题库、词典页），`baidu`/`aliyun` 引擎无 key 被跳过。**这条检索实际上失败了**，如实记录。
- `gh` 仓库检索 `ascend per-operator performance breakdown` → **0 命中**（§4.1 第 9 条）。

**结论：中文互联网上，没有人公开写过"昇腾单算子内部分段耗时归因"**。`hiascend.com` 官方文档站有 `MetricsProfStart` / `PrintTimeStamp` 的条目（[[46]](#src46)），按你说的全站 JS 渲染、`web_fetch` 返回空，**我是通过搜索引擎摘要 + 开源镜像 `asc-devkit` 拿到同样内容的**——两条路内容一致，可互相印证。

### 4.6 镜像可达性（实测）

| URL | 状态 | 备注 |
|---|---|---|
| `https://gitcode.com/Ascend/msopprof` | **HTTP 200** | 可访问 |
| `https://asc.gitcode.com` | **HTTP 200** | 可访问 |
| `https://raw.githubusercontent.com/Ascend/msopprof/master/...` | **200** | 本文全部官方文档引用的实际来源 |
| `https://hiascend.com/...` | 可达但 HTML 空壳 | 与你判断一致，本轮未依赖它取正文 |

### 4.7 本节结论

1. **你的能力边界描述 100% 准确**，且能在官方表 10 里逐字对上（§4.2）。
2. **但"没有归因手段"这个推论是错的**。A2 上有三条你没用：内核时间戳（`PrintTimeStamp`）、代码段指标（`KernelScale`）、逐核均衡（`Occupancy`）；还有一条你误判为"没有"的：**聚集 stall 时间（`PipeUtilization` 的 8 个 `*_stall_time`）**。
3. **"官方推荐做法"是存在的**，就是 `KernelScale` + `MetricsProfStart/Stop`。它甚至被写进了官方 `--aic-metrics` 帮助里（§4.3c）。你们没用它，是因为文档把这条埋在 `--aic-metrics` 的一个 `<li>` 里，而不是单独成节。

---

## §5 「模型只覆盖 40–60%」是否正常：文献数字

### 5.1 先把你们的数字摆正 `[推导]`

| 量 | 值 | 占 `193 ms` |
|---|---|---|
| 模型可识别（下界） | 72 ms | **37.3%** |
| 模型可识别（上界） | 87 ms | **45.1%** |
| 未归因（上界） | 121 ms | **62.7%** |
| 未归因（下界） | 106 ms | **54.9%** |

即**覆盖率 37–45%**。你说的"40% 左右"是准确的。

### 5.2 文献里"静态模型 vs 实测"的偏差有多大

**最硬的数字（2026 年，Blackwell + MI300A）**：

> "Validation yields **1.31% MAE** on B200 (21 kernels) and **~0.09%** on MI300A (27 kernels), while **naive roofline baselines exceed 95% error** on the same kernels."
> —— arXiv:2605.04178（[[47]](#src47)）

注意这句话的两面：

- **naive roofline 误差 > 95%** → 即"预测值/实测值"可能差一倍以上。**你们的 193 vs 72–87（差 2.2–2.7×）正落在这个量级。**
- 但**微基准标定的模型能做到 1–5% MAE** → 说明"高精度"是可以达到的，**代价是逐架构、逐结构的微基准标定**（这篇论文为 Blackwell 单独建模 TMEM、TMA、5th-gen tensor core，为 CDNA3 单独建模 Infinity Cache、VGPR 约束、occupancy）。

**这正是你们 `24.6 → 43.8 ns` 那个动作在做什么**：用一个全局常数吸收所有未建模效应。文献的看法是：**这个方向对，但粒度错**——应该是**逐指令类别/逐 pipe** 的常数（`aic_mac_time`、`aiv_vec_time`、`mte2` 各有自己的价格），而不是一个统一的"向量单价"。

另一条支持的证据：定量 roofline 模型（JPDC 2017）明确说它需要"**micro-benchmarks and hardware metric profiling**"两者结合才能落地（[[48]](#src48)）——单靠静态算子是做不到的。

### 5.3 roofline / 解析模型的"accepted accuracy"

**没有公认的 ±20% / ±50% 这类行业标准。** 我检索到的权威表述是**定性**的：

> "It is powerful in that it requires very little information about the details in a system, but **it is also weak in that it offers only performance bounds**."
> —— Tay, *A review of analytical performance modeling*, arXiv:2005.13144（[[49]](#src49)）

也就是说：**roofline 是上界，不是预测器。** 实测落在上界之下 2× 完全正常——因为上界假设零停顿、满占用、无依赖。

同一综述还给了一条**判据**，我认为这是全文对你们最有用的方法论结论：

> "the final arbiter for whether the assumptions and approximations are acceptable lies **not in theory, but in the experimental validation of the model**."（[[49]](#src49)）

以及一个反面提醒：

> "the contribution of an analytical model often **does not necessarily lie in numerical accuracy**, but possibly in providing **insight** into system behavior."（[[49]](#src49)）

ICPE 2019 的教学论文给了"为什么中间地带难估"的机理（[[50]](#src50)）：

> "estimating its performance is usually easy at two extremes: when workload is light and no time is wasted on queueing for resources, and when workload is heavy and performance is determined by a bottleneck resource that is rarely idle."

你们的 kernel 既不是"轻载无争用"（有 40 核争用 UB/L2），也不是"单一瓶颈资源满负荷"（D&C + 三对角化 + GEMM 三段性质不同）——**正落在最难估的中间地带**。

### 5.4 所以「覆盖 40–60%」正常吗？

**答：正常，但不可接受——不是因为数字低，而是因为"用绝对误差下结论"这个用法错。**

分层判断：

| 判断 | 文献依据 | 结论 |
|---|---|---|
| 40% 覆盖率是否异常？ | naive roofline >95% 误差（[[47]](#src47)）；模型只给 bound（[[49]](#src49)） | **不异常**，属正常区间 |
| 能否推断"存在未知瓶颈"？ | 模型未被验证 ⇒ 不能（[[49]](#src49)） | **不能** |
| 能否说"模型是错的"？ | 静态语句计数模型天然不含依赖/停顿/串行（[[49]](#src49) 的 AVA 讨论；[[50]](#src50)） | **不能**，它只是"缺项"，不是"错项" |
| 那该怎么判断？ | 见下 | **改用增量预测** |

### 5.5 正确的判据：从"绝对预测"改成"增量预测"

Tay 的"final arbiter 是实验验证"落到工程上是一条可执行的判据：

> **不要问"模型能不能算出 193 ms"，要问"模型能不能算对 `193 → X` 这个变化量"。**

具体做法：

1. 取你们已有的两个实测点（例如 `blockDim` 变化、或某个 pipe 从串行改并行）。设实测变化 `ΔT_meas`。
2. 用模型预测同一变化 `ΔT_model`。
3. **判据：`|ΔT_model − ΔT_meas| / |ΔT_meas|` 是否 < 20%？**（这个 20% 阈值是我给工程建议 `[推导]`，不是文献数字——文献里能站住的只有"1–5% 可达"（[[47]](#src47)）和">95% 是 naive 基线"（[[47]](#src47)）两个锚点，中间没有公认阈值。）
4. 若增量对了但绝对值差 2×，**模型是可用的**——你只需要一个全局标定常数（这正是 `43.8/24.6 = 1.78` 在做的事 `[推导]`）。
5. 若增量也错了，**那才是"模型缺项"的硬证据**，此时再去查缺的是哪一项（我猜是**串行段**，见下）。

### 5.6 我猜你们的模型缺的那一项：串行/依赖，不是指令价格

理由（这是可检验的假设，不是结论）：

- 你们的模型形如 `t = 16.12 ns × 语句数 + 10.57 ns × repeat 数`——**纯吞吐模型，没有关键路径项**。
- kernel 里有一段 **254 步串行三对角化**。串行段的成本是 `254 × 单步延迟`，而"单步延迟"由**依赖链**决定，不由"语句数 × 单价"决定。
- NVIDIA 侧的对应教训：`stall_long_scoreboard`（等长延迟访存/依赖）这类 stall 恰恰是**吞吐模型完全看不见**的（[[1]](#src1)）。
- 一个旁证：Tay 综述里举的 GPUMech 例子明确指出，CPI stack 分解能解释一些反直觉现象，例如"在 DRAM 带宽上排队很多周期的负载，其 L2 miss 的 stall cycle 反而可忽略"（[[49]](#src49)）——**这类结论纯粹靠语句计数是得不出也修正不了的**。

**可检验的预测**：如果这个假设成立，那么把 254 步三对角化**截断到 127 步**，`TaskDuration` 应该下降约**一半的串行段时间**，而这个下降量**大于**模型预测的一半（因为模型按语句数算，串行段的语句占比低于其时间占比）。**这是一次 §3.4 单二进制实验就能验证的事。**

---

## §6 `193 ms` 的边界：warm-up、straggler、以及"不是 kernel"的部分

### 6.1 先划清 `TaskDuration` 的口径

官方定义（[[38]](#src38)）：

> "`Task Duration(us)`：Task 耗时，包含**调度到 AI 处理器的时间**、AI 处理器上的执行时间以及**结束响应时间**。"

所以 `193 ms` = 调度 + 执行 + 响应。**它确实含非 kernel 部分。**

但**量级上可以排除**：你们自己的空 kernel 地板（`blockDim` = 1/2/8/10/16/20/24 ⇒ `2.72/4.16/5.96/7.42/9.20/11.84/12.66 µs`）：

| blockDim | 地板 | 占 193 ms |
|---|---|---|
| 1 | 2.72 µs | 0.0014% |
| 24 | 12.66 µs | **0.0066%** |

`[推导]` 12.66 µs / 193 ms = 6.56×10⁻⁵。**你说 0.006% 是对的。** 所以"里面混了 launch 开销"这个假设**被你们自己的数据否掉了**。这条不用再花时间。

### 6.2 那 `193 ms` 含不含首次 warm-up？——**查不到，但可以推理**

**查不到**：榜面的 `time` 怎么算（是否含 warm-up、`iterations=5` 是取均值还是取最小、是否丢弃第一次）**没有公开文档**。见 §8-2。

**但可以推理，而且结论与直觉相反** `[推导]`：

- 提频需要"任务耗时达到芯片的最小提频门限"（`--warm-up` 的官方表述，[[37]](#src37)）。**一个 193 ms 的 kernel 单次运行就把芯片推满 193 ms**，远超声称的提频门限。
- 因此你们的 **3.3× 冷启动**几乎肯定是**小 kernel（µs 级）测得的现象**，**不适用于 `193 ms` 这个体量**。
- 反而要担心的是反向问题：**193 ms 的长 kernel 可能撞到功耗墙而降频**。业界实测：

> "**Clock speed cannot be truly locked under power constraints.** If a workload pushes into the power limit, hardware will throttle regardless of manual settings, so 'locked' frequencies are not guaranteed and runtime will vary accordingly."
> —— Standard Kernel, 2026（[[51]](#src51)）

**行动含义**：`iterations=5` 下的 5 个读数如果**单调上升**，说明是热降频；如果**第一个明显高**，说明是冷启动。**这 5 个数你们应该有——先看这 5 个数的形状，比任何模型都信息量大。** `[推导]`

同一条博客还有两条与你们直接相关的告诫：

> "**Sleeping between trials reduces dynamic clock effects but shifts the GPU out of steady state.** ... the measured runtime no longer reflects sustained, real-world throughput"（[[51]](#src51)）

> "Accurate kernel benchmarking requires more than just common-sense hygiene ... **warmup runs before timing**（首次运行因 JIT / cache 冷启动 / 电压爬坡而"dramatically slower"）（[[51]](#src51)）

NVIDIA 自己的 GTC'19 基准测试最佳实践里，预热就是用**空 kernel 循环 10 次**（[[52]](#src52)）；TensorRT-LLM 的 skill 文档给了一张 warmup 建议表（"GPU clock stabilization 5–10 iterations"、"Recommended default 5"）（[[53]](#src53)）。

**注意这个冲突**：官方/业界默认 **5–10** 次预热（[[37]](#src37), [[53]](#src53)），而你们实测要 **≥30** 次。**这个差异需要解释**——它是一条真实的未证实项（§8-3），但**不影响 `193 ms` 的读数**（理由见上）。

### 6.3 关于"是不是不是 kernel"的剩余可能

排除法后剩下的候选（按可能性排序）：

| 候选 | 判断 | 依据 |
|---|---|---|
| launch 开销 | ❌ 排除 | 空 kernel 地板 0.0066%（§6.1） |
| 内存分配（`aclrtMalloc`） | ⚠️ 未知 | 若榜面计时包住 malloc/free，412 个 256×256 fp32 矩阵 ≈ 108 MB `[推导: 4×256²×4B×4 份]`，首次分配可能进 ms 级。**查不到榜面是否包住** |
| host 侧调度 | ❌ 基本排除 | 同上，含在 `TaskDuration` 的"调度"项里，量级 µs |
| warm-up 污染 | ⚠️ 可能，但方向是**高估** | §6.2；且 193 ms 体量下影响小 |
| 降频 | ⚠️ 可能 | 功耗墙，[[51]](#src51) |
| 某个核是 straggler | ✅ **最可能** | §6.4 |

### 6.4 straggler / tail effect：文献 + 你们**今天就能量**

**文献**：

- NVIDIA 官方博客（2014）用一个金融 kernel 说明：`Achieved Occupancy` 41.52% vs `Theoretical` 50%，配合 IPC 看出 **SM 之间存在严重负载不均**（[[54]](#src54)）。
- wave quantization（波量化）：当 tile 数不能被 SM 数整除，最后一个 wave 只有部分 SM 有活干（[[55]](#src55), [[56]](#src56)）。
- 分布式侧的同构现象：ViBE（2026）"persistent stragglers under synchronized execution, **where the slowest GPU determines layer latency**"（[[57]](#src57)）——**这句话就是你们"最慢核决定总时间"的文献表述**。

**你们今天就能量**：

1. **`--aic-metrics=Occupancy`**（A2 支持，[[37]](#src37)）：直接出核间负载图，z-score+sigmoid 归一化，**0.6 阈值判定是否均衡**。
2. **`L2Cache.csv` 的 `block_id` / `sub_block_id` 逐核行**（[[38]](#src38)）：官方字段说明 `block_id` = "Task 运行切分数量，对应 Task 运行时配置的核数"，`sub_block_id` = "Task 运行使用的每个 block 名称和序号"，且每个副块都有 `aic_time(us)` / `aiv_time(us)`。**这就是逐核耗时表**。
3. **`aiv_time(us)` 的官方定义**本身就是逐核的：

> "`aiv_time(us)`：该 Task 被分配到**每个 AI Vector Core 计算单元上后，每个 AI Vector Core 计算单元上的执行时间**，单位 us。"（[[38]](#src38)）

**所以"最慢核决定总时间"这个问题，答案已经在你们已有的 CSV 里了**，不需要任何新实验。**先算 `max(aiv_time) / mean(aiv_time)`。**

**硬件背景**：910B4 是 **20 AIC + 40 AIV**（1:2，解耦）（[[58]](#src58)，转引 arXiv:2505.15112；该论文主体我未亲验，见 §8-4）。所以"40 个核"正好对应 40 个 AIV。若你们的 4 个矩阵不能均分成 10 个 AIV/矩阵，**第一个怀疑对象就是粒度不整除**（这正是 wave quantization 的昇腾版本）。

### 6.5 顺带一条：`--core-id` 范围说明核数

官方 `--core-id`：

> "核 id 的取值范围为 **[0,49]**"（[[37]](#src37)）

⇒ 逻辑核编号上限 50，与 A2 的 20 AIC + 40 AIV 组织相容（AIC 0–19 / AIV 0–39 或类似映射，**具体映射查不到**，见 §8-6）。**对你们的直接建议**：`--core-id` 逐核 dump 仿真数据时，**先确认 0–39 里哪些是 AIV**，否则会把 AIC 的空数据当异常。

---

## §7 给你们的推荐归因路线（排序 + 成本/精度）

### 排序原则

先做**已有数据里就能读出来的**，再做**一次采集能拿到最多的**，最后做**要改代码的**。**明确不推荐**先做 K 变体差分——它有更便宜的等价物（§3.4）。

---

### 🥇 路线 1：把已有 CSV 读满（**成本：0 次新采集**）

**动作**：对现有那一次 `msopprof` 输出，读四个东西：
1. `PipeUtilization.csv` 的 `aiv_time(us)` 逐核列 ⇒ `max/mean`（straggler）、`aiv_vec_ratio` / `aiv_scalar_ratio`（向量 vs 标量）
2. 同文件的 8 个 `ai*_scalar_*_stall_time(us)` ⇒ 按等待队列的 stall 时间（≈ NVIDIA stall reason）
3. `ResourceConflictRatio.csv` ⇒ `*_wait_ratio`、`bankgroup_cflt_ratio`（8× 冲突）
4. `L2Cache.csv` 的 `block_id`/`sub_block_id` ⇒ 逐核命中率

**成本**：0（数据在手）
**精度**：粗（整核 / 整 pipe），但**全部是实测，不是模型**
**能回答**：`193 ms` 里向量占多少、标量占多少、哪些核在拖、等哪个队列、有没有 bank 冲突
**不能回答**：行的粒度、时间段粒度
**依据**：[[37]](#src37), [[38]](#src38)，及同目录 `LIT_MSOPPROF_MANUAL.md` §2–§3

> **如果只做一件事，就做这个。** 它可能直接把"未归因 55–63%"里的一大块变成"归因到标量等待/UB 冲突/最慢核"。

---

### 🥈 路线 2：内核时间戳打点（**成本：1 次改代码 + 1 次采集**；**精度最高**）

**动作**：在 4–5 个天然分界点插 `PrintTimeStamp(descId)`，配合 `GetSystemCycle()` + `PipeBarrier`：

```
[入口] → [D&C 4 层 merge 各一层] → [三对角化 254 步 起/止] → [回变换 2n³ GEMM 起/止] → [出口]
```

**成本**：一处 `-DASCENDC_TIME_STAMP_ON`、5–8 行打点、1 次重编译、1 次 `--warm-up` ≥30 的采集
**精度**：**20 ns 分辨率**（50 MHz，[[41]](#src41)）；**真实墙钟**，不是采样、不是仿真
**坑（必须处理）**：
- `GetSystemCycle` 是 **PIPE_S**，测其他流水**必须先 `PipeBarrier()`**（[[41]](#src41)）——否则测到的是"标量流水什么时候看到这条指令"，不是"向量算完没有"
- 打印有性能影响，官方要求"生产环境建议关闭"（[[40]](#src40)）⇒ **只用来归因，不用来交付**
- 单核 1 MB 上限（[[40]](#src40)）；按你们的探针数完全够（§4.3a）
- **同一份二进制里既要打点又要测总时长会有干扰** ⇒ 打点版只用来**算比例**，绝对时长仍用无打点版

**能回答**：`193 ms` 精确切成 5–8 段，**每段多少毫秒**。这就是你们缺的那张表。
**不能回答**：段**内**的分布（例如三对角化 254 步里第几步最慢）
**依据**：[[40]](#src40), [[41]](#src41)（A2 支持，产品表 √）

> **这是"验证而非拟合"的唯一直接路径。** 拿到这 5 个数，你们那个 `×1.78` 就不再是拟合参数，而是"用 5 个独立测点反算出的标定值"——**可证伪、可复现**。

---

### 🥉 路线 3：`KernelScale` 代码段指标（**成本：1 次改代码 + 1 次采集**）

**动作**：在每段前后加 `MetricsProfStart()` / `MetricsProfStop()`，配 `--aic-metrics=KernelScale`（[[42]](#src42), [[37]](#src37)）。

**成本**：与路线 2 同级（同一批改动点，甚至可以和 `PrintTimeStamp` 插在同一处）
**精度**：区间内的 **pipe 级指标**（时间/占比/冲突），比路线 2 多一个"这段在等什么"的维度
**⚠️ 必须先确认**：区间内是否输出"耗时(us)"字段——**这一条我查不到**（§8-5），**上机 10 分钟能钉死**
**价值**：若输出 `aiv_time(us)`，则它 = "分段耗时 + 分段病因"，**一步到位，直接取代路线 2**

---

### 4️⃣ 路线 4：simulator 逐行 `cycles` + 标定（**成本：1 次仿真 + 1 个标定因子**）

**动作**：跑 `--aic-metrics=TimelineDetail,Default` 或纯仿真模式（[[37]](#src37), [[43]](#src43)），拿 `core*_code_exe.csv`：**逐行 `cycles`**；再用路线 2 的实测分段时长**反算标定因子** `f = T_meas_seg / Σcycles_seg`。

**成本**：仿真机时（`n=256` 可能不便宜，见 `LIT_MSOPPROF_MANUAL.md` §6.4）+ 标定所需的路线 2
**精度**：**逐行**（唯一能到行的路），但**相对**——只有加了标定因子才是时间
**关键点**：**标定因子必须用路线 2 的实测去标**，而不是用你们那个全局 `43.8 ns`。若 5 个分段的标定因子**彼此接近**（比如都在 ±15% 内），说明逐行仿真可信；**若彼此差 3 倍**，说明仿真没抓住真实瓶颈——**这本身就是一条诊断结论**。
**⚠️ 校验点**：`core0.veccore0_*` 与 `core0.veccore1_*` 分开出（[[43]](#src43)），要确认你们算子跑在哪个子核上
**依据**：[[43]](#src43)

---

### 5️⃣ 路线 5（不推荐先行）：K 变体 `TaskDuration` 差分

- **机时不是问题**：K=8 约 27–54 s `[推导]`（§3.3）
- **工程成本高**：K 套变体；且必须解决 §3.2 的五个坑
- **精度低**：非单调扰动（[[29]](#src29), [[30]](#src30)），只能给"截断区间边界"，给不出"区间内分布"
- **若一定要做**：**必须用 §3.4 的单二进制 + 运行期标量开关**，且两端各测一次同一构造扣开销
- **结论**：**它是路线 2 的劣化替代品**。已经能打点了，就没必要做截断。

---

### 汇总表

| 路线 | 新采集次数 | 改代码 | 粒度 | 精度 | 回答"逐行耗时" | 优先级 |
|---|---|---|---|---|---|---|
| 1 读满已有 CSV | **0** | 无 | 整核/整 pipe | 实测 | ❌ | **🥇 立即** |
| 2 `PrintTimeStamp` | 1 | 5–8 行 | 分段 | **20 ns 实测** | ❌（分段级） | **🥈 本周** |
| 3 `KernelScale` | 1 | 同批 | 分段 × pipe | 实测（待确认字段） | ❌ | **🥉 与 2 同批** |
| 4 simulator 逐行 | 1 | 无 | **逐行** | 相对（需标定） | ✅（仿真） | 4️⃣ 标定后 |
| 5 K 变体差分 | K | K 套 | 分段 | 差（扰动） | ❌ | ❌ 不建议 |

---

### 一句话给决策

**"未归因 55–63%"不是"有未知瓶颈"的证据，而是"静态语句模型只是一个上界"的证据。** 文献里 naive roofline 的误差 >95%（[[47]](#src47)），roofline 被明确定性为"只给 bound"（[[49]](#src49)）。**换掉那个 `×1.78` 的唯一正当方式，是用 5 段实测墙钟去反算标定因子——而不是调参数直到它对上。**

---

## §8 未证实清单（明确标"查不到"）

| # | 事项 | 状态 | 说明 |
|---|---|---|---|
| 1 | "artificial truncation profiling" / "time slicing by early return" / "incremental timing" 是否是有定名的学术技术 | **查不到** | 检索了 4 组关键词（中英），无定名文献。能站住的只有上位概念 **differential profiling**（[[32]](#src32), [[33]](#src33)）。**不应声称这是"标准做法"。** |
| 2 | 榜面 `time` 是否为 kernel 墙钟、是否含 warm-up、`iterations=5` 如何聚合 | **查不到** | 无公开文档。所有关于"193 ms 含不含 warm-up"的讨论都是 `[推导]`，需一次实验（看 5 个读数形状）钉死。 |
| 3 | "机升频要 ~25 次 launch、冷启动可高 3.3 倍"的原始出处 | **查不到公开文献** | 这是你们内部实测（`W571x_CLOCK_177.md` 一系）。注意它与官方 `--warm-up` 默认 **5**（[[37]](#src37)）和业界建议 5–10（[[53]](#src53)）**冲突**，需解释差异（我倾向于是"µs 级 kernel 才需要 25 次"）。 |
| 4 | 910B4 = 20 AIC + 40 AIV | **二手转引** | 出自第三方 datasheet 汇总页（[[58]](#src58)）转引 arXiv:2505.15112。**我读了汇总页和该论文摘要，但未在论文正文中亲验该数字。** |
| 5 | `KernelScale` 区间内是否输出"耗时(us)"字段 | **查不到** | 官方只写"性能指标采集"，未列字段清单（[[37]](#src37), [[42]](#src42)）。**这是本文最关键的一条缺口**，上机 10 分钟可钉死。 |
| 6 | `--core-id` 的 0–49 到 AIC/AIV 的具体映射 | **查不到** | 官方只给取值范围 [0,49]（[[37]](#src37)），未给映射表。 |
| 7 | AMD uProf 的一手文档 | **未取得** | 本轮未检索到 uProf 的 Source View 官方页，§2.3 中关于 uProf 的描述基于与 VTune/perf 的机制同构推断，**标注为推断，非取证**。 |
| 8 | `callgrind` / `valgrind` 的具体 slowdown 倍数 | **未取证** | §2.4 表中写"10–100× 量级"是我的经验值，**本轮没有检索到一手数字**，不应引用。 |
| 9 | `ncu` 的 source-metrics 是否另有"duration"列 | **未逐页确认** | 我读了 Profiling Guide 的 §2.2–§2.5 与 stall 指标定义（[[1]](#src1)），未通读 Source 页 UI 章节。§1.2 的结论建立在"SW-patched 指标不采 duration"这条官方明文上，**这条是硬证据**。 |
| 10 | 本算子（`eigh`, n=256, batch=4）在昇腾上的任何公开性能拆解 | **0 命中** | `gh search code "eigh AscendC"` = 0；中文检索无。**这个问题上没有可抄的作业。** |
| 11 | 逐行 `cycles` 到设备时间的**官方**换算公式 | **查不到** | 官方只给 `cycles` 定义（[[43]](#src43)），未给"仿真 cycles → 设备 ns"的官方因子。必须自行标定（§7 路线 4）。 |
| 12 | `PrintTimeStamp` 的 `1 MB` 限制是"每核总量"还是"每次调用" | **部分明确** | 原文说"单次调用本接口打印的数据总量不可超过 1MB"，又补"一个算子所有使用 Dump 功能的接口**在每个核上** Dump 的数据总量不可超过 1MB"（[[40]](#src40)）。**两句口径不同，工程上按更严的（每核总量）规划。** |

---

## §9 来源表

> 类型缩写：`DOC`=官方文档 / `PAPER`=会议或期刊论文 / `PRE`=预印本 / `BLOG`=技术博客 / `REPO`=代码仓库 / `MAN`=手册 / `SITE`=站点页
> 「支持了什么」列只写它在本文中支撑的那一个结论。

| # | 来源 | 年份 | 类型 | 支持了什么 |
|---|---|---|---|---|
| <a id="src1"></a>1 | [NVIDIA Nsight Compute Profiling Guide v2026.3.1](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | 2026 | DOC | **§1 核心**：stall 指标是 `地址(uint64)→样本数(uint64)`；stall 归因到 consumer 非 producer；SW-patched 指标"该 pass 从不采集 duration"且"不可能用 host timer 反推"；稳态需 >20 µs；`PmSampling` 时间线；`InstructionStats` 是 SASS 统计 |
| <a id="src2"></a>2 | [Nsight Compute Compute Triage Guide (13.4)](https://docs.nvidia.com/cuda/developer-preview/13.4/nsight-compute/ComputeTriage) | 2026 | DOC | §1.3 "单行 >~30% stall samples 即首要目标"——stall 归因无需逐行计时的官方判据 |
| <a id="src3"></a>3 | [Nsight Compute 12.9 Release Notes](https://docs.nvidia.com/nsight-compute/2025.2/ReleaseNotes) | 2025 | DOC | §1.2f 新增 `PmSampling_WarpStates`；Source Statistics 表曾缺 warp stall 采样均值 |
| <a id="src4"></a>4 | [Nsight Compute 2026.1 Release Notes](https://docs.nvidia.com/nsight-compute/2026.1/ReleaseNotes) | 2026 | DOC | §1.2f warp sampling 默认转向 `_not_issued` 变体 |
| <a id="src5"></a>5 | [Nsight Compute 13.4 Release Notes](https://docs.nvidia.com/cuda/developer-preview/13.4/nsight-compute/ReleaseNotes) | 2026 | DOC | §1.2f Instruction Statistics 按 HW warp slot 展示 stall 样本 |
| <a id="src6"></a>6 | [Nsight Compute 2023.1.1 Release Notes](https://docs.nvidia.com/nsight-compute/2023.1.1/ReleaseNotes) | 2023 | DOC | §1.2f not-issued 变体曾默认从 Source Counters 表移除——跨版本语义漂移 |
| <a id="src7"></a>7 | [Purdue RCAC Profilers 页面](https://rcac.purdue.edu/knowledge/profilers?all=true) | 2026 | DOC | §1.4 `nvprof`/`nvvp` 已废弃、被 Nsight Compute + Nsight Systems 取代 |
| <a id="src8"></a>8 | [StackOverflow: Get nvprof default behavior with ncu](https://stackoverflow.com/questions/66647723/get-nvprof-default-behavior-with-ncu-nsightcomputecli) | 2021 | BLOG | §1.4 nvprof 功能被拆成 ncu（kernel 内部）+ nsys（时间线）两个工具 |
| <a id="src9"></a>9 | [ROCm: Choosing the right profiling tool](https://rocm.docs.amd.com/en/latest/components/profiling-tools-selection.html) | 2026 | DOC | §1.5 "哪个指令在造成 stall → `rocprofv3 --att` + RCV"；rocprofiler-compute = kernel 级 |
| <a id="src10"></a>10 | [ROCprofiler-SDK: What is ROCprofiler-SDK](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/develop/what-is-rocprofiler-sdk.html) | 2026 | DOC | §1.5 ATT 记录 wavefront 的**完整指令级执行历史**；ATT/PC sampling/SPM 三能力 |
| <a id="src11"></a>11 | [AMD blog: Performance Profiling on AMD GPUs Part 6 — ATT](https://rocm.blogs.amd.com/software-tools-optimization/profiling-guide/att/README.html) | 2026 | BLOG | §1.5 ATT 是"单 kernel 内 wavefront 逐指令"的显微镜 |
| <a id="src12"></a>12 | [Using PC sampling in ROCm Compute Profiler](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/how-to/pc_sampling.html) | 2026 | DOC | §1.5 PC 采样分 Host Trap（MI200+）/ Stochastic 硬件（MI300+）——可采性取决于架构代际 |
| <a id="src13"></a>13 | [TU Dresden: Rocprofiler Rewrite Status (slides)](https://tu-dresden.de/zih/das-department/ressourcen/dateien/toolsworkshop/2024_09_20-VladimirIndic.pdf) | 2024 | PAPER | §1.5 旧一代工具"无 kernel 内洞察，只知道何时启动、跑多久" |
| <a id="src14"></a>14 | [Intel oneAPI GPU Optimization Guide: Hardware-assisted Stall Sampling](https://intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2023-2/hardware-assisted-stall-sampling.html) | 2023 | DOC | §1.6 把 XVE stall 事件统计关联到已执行指令并按原因分解 |
| <a id="src15"></a>15 | [VTune GPU Compute/Media Hotspots View](https://intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/gpu-compute-media-hotspots-view.html) | 2026 | DOC | §1.6 / §2.3 Source Analysis mode 分析 GPU 指令执行 |
| <a id="src16"></a>16 | [VTune gpu-hotspots Command Line Analysis](https://intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2024-2/run-gpu-hotspots-analysis-command-line.html) | 2024 | DOC | §1.6 EU Array Active/Stalled/Idle 三分类 preset |
| <a id="src17"></a>17 | [Dietrich et al., Phase-Based Profiling in GPGPU Kernels, ICPPW 2012](https://ieeexplore.ieee.org/document/6337509) | 2012 | PAPER | §1.7a **厂商工具"只能给整个 kernel 的信息"、区域级归因"不可能"**（DOI/页码为转引） |
| <a id="src18"></a>18 | [arXiv:2104.11385 — In-Situ Assessment of Device-Side Compute Work](https://arxiv.org/html/2104.11385v1) | 2021 | PRE | §1.7a 提供 Dietrich 2012 的 DOI `10.1109/ICPPW.2012.59` 与页码 414–423（转引来源） |
| <a id="src19"></a>19 | [NEUTRINO, OSDI'25 (USENIX 全文)](https://www.usenix.org/system/files/osdi25-huang-songlin.pdf) | 2025 | PAPER | §1.7b 现有 GPU kernel profiler "kernel-exclusive 或 hardware-dependent，常无法细粒度测量" |
| <a id="src20"></a>20 | [NEUTRINO 预印本](https://open-neutrino.github.io/Neutrino-Preprint.pdf) | 2025 | PRE | §1.7b 汇编层探针做到 instruction-level 细粒度 |
| <a id="src21"></a>21 | [github.com/open-neutrino/neutrino](https://github.com/open-neutrino/neutrino) | 2026 | REPO | §1.7b eBPF 风格可编程探针，直接作用于指令并映射到硬件单元 |
| <a id="src22"></a>22 | [eurekamag 书目条目：NEUTRINO OSDI'25](https://eurekamag.com/research/093/988/093988292.php) | 2025 | SITE | §1.7b 页码 331–355（转引） |
| <a id="src23"></a>23 | [LEO: Tracing GPU Stall Root Causes via Cross-Vendor Backward Slicing](https://arxiv.org/html/2604.20032) | 2026 | PRE | §1.7c 厂商 profiler"给 **where** 不给 **why**" |
| <a id="src24"></a>24 | [Low-Overhead Trace Collection and Profiling on GPU Compute Kernels, ACM TOPC](https://dl.acm.org/doi/full/10.1145/3649510) | 2024 | PAPER | §1.7d kernel 内追踪可通过"分阶段追踪"降开销 |
| <a id="src25"></a>25 | [perf-annotate(1) man page (Debian experimental, linux-perf 7.3.1)](https://manpages.debian.org/experimental/linux-perf/perf-annotate.1) | 2026 | MAN | §2.1 `perf annotate` 靠调试符号映射源码；`-n/--show-nr-samples` 显示**样本数** |
| <a id="src26"></a>26 | [linux/tools/perf/Documentation/perf-annotate.txt](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-annotate.txt) | 2026 | REPO | §2.1 同上，一手源码树文档 |
| <a id="src27"></a>27 | [Performance Analysis Using the perf Suite (slides)](https://elinux.org/images/7/7e/Performance_Analysis_Using_the_perf_Suite.pdf) | 年份不明 | PAPER | §2.1 采样剖析定性为"非侵入、低开销、产出事件热图"（**年份未能从页面确定**） |
| <a id="src28"></a>28 | [Computer performance microscopy with Shim, ISCA 2015, DOI 10.1145/2749469.2750401](https://doi.org/10.1145/2749469.2750401) | 2015 | PAPER | §2.2 采样分辨率可细到 **15 cycles**，比常规连续采样器细 3–5 个数量级；需借另一核/SMT 硬件 |
| <a id="src29"></a>29 | [Understanding Measurement Perturbation in Trace-based Data, IPDPS 2007, DOI 10.1109/ipdps.2007.370515](https://doi.org/10.1109/ipdps.2007.370515) | 2007 | PAPER | §2.5 **指令增量 <3% 仍造成高扰动**，导致无法在轨迹内/跨轨迹正确推理指标 |
| <a id="src30"></a>30 | [Sweeney, Understanding Measurement Perturbation (NGS'07 slides)](http://cs.umd.edu/users/als/NGS07/Presentations/8am-Monday-Session/Sweeney.pdf) | 2007 | PAPER | §2.5 "low overhead ≠> low perturbation"；**扰动非单调、与应用相关** |
| <a id="src31"></a>31 | [On the existence of probe effect in multi-threaded embedded programs, DOI 10.1145/2656045.2656062](https://dl.acm.org/doi/10.1145/2656045.2656062) | 2014 | PAPER | §2.5 插桩开销"无论多小"都可能改变执行行为——probe effect |
| <a id="src32"></a>32 | [Differential profiling, Software: Practice and Experience 29(3), 1999](https://onlinelibrary.wiley.com/doi/10.1002/(sici)1097-024x(199903)29:3%3C219::aid-spe230%3E3.0.co;2-0) | 1999 | PAPER | §2.6 / §3.1 **差分剖析的定义**：多负载水平采集 + 比较对应桶 |
| <a id="src33"></a>33 | [Schulz & de Supinski, Practical Differential Profiling, EuroPar 2007, DOI 10.1007/978-3-540-74466-5_12](https://link.springer.com/doi/10.1007/978-3-540-74466-5_12) | 2007 | PAPER | §2.6 "比较两次运行的剖面是必备步骤"；eGprof 实现 |
| <a id="src34"></a>34 | [LLNL: eGProf — Extending the gprof Utility](https://computing.llnl.gov/code/egprof) | 2018 | SITE | §2.6 工具页：比较两次执行的性能 |
| <a id="src35"></a>35 | [What Every Scientific Programmer Should Know About Compiler Optimizations?, ICS 2020, DOI 10.1145/3392717.3392754](https://dl.acm.org/doi/pdf/10.1145/3392717.3392754) | 2020 | PAPER | §3.2 坑1 DCE 等优化会消除"程序员以为会执行"的计算 |
| <a id="src36"></a>36 | [Finding Missed Optimizations through the Lens of Dead Code Elimination, ASPLOS'22](https://ethz.ch/content/dam/ethz/special-interest/infk/ast-dam/documents/Theodoridis-ASPLOS22-DCE-Paper.pdf) | 2022 | PAPER | §3.2 坑1 DCE 的边界行为本身是研究对象，不能靠直觉预测 |
| <a id="src37"></a>37 | [Ascend/msopprof 用户指南（zh）](https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_user_guide.md) | 2026 | DOC | **§4 核心**：`--warm-up` 默认5/范围[0,500]/降频原话；`--aic-metrics` 全量能力；**`KernelScale` A2 支持**；Source 表10（A2 逐列支持/不支持）；`PcSampling`/`Warp Stall热点图`/`InstrTimeline` **950 独占**；`Occupancy` A2 支持 + 0.6 阈值；`TimelineDetail` A2 支持；`--replay-mode` kernel 清 L2；`--core-id` [0,49] |
| <a id="src38"></a>38 | [Ascend/msopprof 性能数据（zh）](https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_performance_data.md) | 2026 | DOC | **§4.3d/§6.1 核心**：`Task Duration` 含调度+执行+响应；`aiv_time(us)`/`aic_time(us)` 为**逐核**执行时间；`L2Cache.csv` 有 `block_id`/`sub_block_id` 逐核行；`PipeUtilization` 的 8 个 `ai*_scalar_*_stall_time` 与 `ai*_icache_miss_rate` |
| <a id="src39"></a>39 | [chiro2001/deepseek-v4.1-flash-ascend910B（`gh search code "aiv_time"` 命中）](https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B) | 2026 | REPO | §4.1 社区实际在用的归因粒度 = `aicore_time/aiv_time/aic_mac_time/aic_mte2_time/aiv_vec_time` 解析脚本 |
| <a id="src40"></a>40 | [Ascend C API: PrintTimeStamp（asc-devkit 镜像）](https://raw.githubusercontent.com/ckorikov/asc-devkit/master/docs/api/context/PrintTimeStamp.md) | 2026 | DOC | **§4.3a 核心**：**A2 支持**；打印 `timeStamp`=当前系统 cycle；`-DASCENDC_TIME_STAMP_ON` 开启；有性能影响、生产建议关闭；`descId` >0xffff；**每核 1 MB 上限** |
| <a id="src41"></a>41 | [Ascend C API: GetSystemCycle(ISASI)（asc-devkit 镜像）](https://raw.githubusercontent.com/ckorikov/asc-devkit/master/docs/api/context/GetSystemCycle(ISASI).md) | 2026 | DOC | **§4.3b/§6.2 核心**：**A2 支持**；**50 MHz ⇒ time=(cycle/50) us**；是 **PIPE_S** 流水，测其他流水须先 `PipeBarrier` |
| <a id="src42"></a>42 | [Ascend C API: MetricsProfStart（asc-devkit 镜像）](https://raw.githubusercontent.com/ckorikov/asc-devkit/master/docs/api/context/MetricsProfStart.md) | 2026 | DOC | §4.3c 代码段打点 API；产品表 A2=√；与 `MetricsProfStop` 配对界定 kernel 侧代码段范围 |
| <a id="src43"></a>43 | [Ascend/msopprof 仿真模式性能数据（zh）](https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_simulator_performance_data.md) | 2026 | DOC | §4.4 **`core*_code_exe.csv` = "代码行耗时"数据文件，`cycles` 列为该行指令 cycle 总数**；`core*_instr_exe.csv` 指令级 cycles；`core0.veccore0/veccore1` 分子核 |
| <a id="src44"></a>44 | 《昇腾性能分析工具体系》（博客园，经 `domain_search/sogou` 命中；以下为**搜狗跳转链接，非原站直链**，原站 URL 未能稳定还原）— [sogou 跳转](https://www.sogou.com/link?url=hedJjaC291P3yGwc7N55kLSc2ls_Ks2xor66ffwSJR5_6LrwUJk9R63mlRzfPLR2) | 年份不明 | BLOG | §4.5 中文侧只有工具综述，无逐行/分段归因内容 |
| <a id="src45"></a>45 | [掘金《基于 Ascend C 的 Matmul 算子性能优化最佳实践》](https://juejin.cn/post/7425890090431660068) | 2024 | BLOG | §4.5 中文侧最好的一篇讲**优化手法**，不涉**归因方法** |
| <a id="src46"></a>46 | [hiascend: MetricsProfStart（CANN 8.0.0 官方页）](https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_1214.html) | 2026 | DOC | §4.5 / §4.3c 官方页与开源镜像内容一致；"与 msProf 联用，在代码段前后调用" |
| <a id="src47"></a>47 | [Microbenchmark-Driven Analytical Performance Modeling Across Modern GPU Architectures, arXiv:2605.04178](https://arxiv.org/abs/2605.04178) | 2026 | PRE | **§5 核心**：微基准标定模型 1.31%/0.09% MAE；**naive roofline 基线误差 >95%** |
| <a id="src48"></a>48 | [A quantitative roofline model ... (JPDC 2017)](https://sciencedirect.com/science/article/abs/pii/S0743731517301247) | 2017 | PAPER | §5.2 定量 roofline 需"微基准 + 硬件指标剖析"两者结合才落地 |
| <a id="src49"></a>49 | [Y.C. Tay, A review of analytical performance modeling, arXiv:2005.13144 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2005.13144) | 2020 | PRE | **§5 核心**：roofline "只给性能上界"；"最终裁判不是理论而是实验验证"；模型价值常在 insight 而非数值精度；AVA 近似 |
| <a id="src50"></a>50 | [Lessons from Teaching Analytical Performance Modeling, ICPE 2019 companion pp.79–84](https://research.spec.org/icpe_proceedings/2019/companion/p79.pdf) | 2019 | PAPER | §5.3 性能在"轻载无争用"与"单瓶颈满负荷"两端易估，中间地带难估 |
| <a id="src51"></a>51 | [Standard Kernel: "This Kernel Was Faster Yesterday" — In Pursuit of High-Fidelity GPU Kernel Benchmarking](https://standardkernel.com/blog/in-pursuit-of-high-fidelity-gpu-kernel-benchmarking) | 2026 | BLOG | §6.2 时钟在功耗墙下无法真正锁定；休眠使 GPU 离开稳态；首次运行"dramatically slower"须丢弃 |
| <a id="src52"></a>52 | [NVIDIA GTC'19: Best Practices When Benchmarking CUDA Applications](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9956-best-practices-when-benchmarking-cuda-applications_V2.pdf) | 2019 | PAPER | §6.2 预热阶段用**空 kernel 循环 10 次** |
| <a id="src53"></a>53 | [NVIDIA/TensorRT-LLM: benchmarking-patterns（perf-workload-profiling skill）](https://github.com/nvidia/tensorrt-llm/blob/HEAD/.claude/skills/perf-workload-profiling/references/benchmarking-patterns.md) | 2026 | REPO | §6.2 warmup 建议表：GPU 时钟稳定 5–10 iter；**推荐默认 5** |
| <a id="src54"></a>54 | [NVIDIA blog: CUDA Pro Tip — Minimize the Tail Effect](https://developer.nvidia.com/blog/cuda-pro-tip-minimize-the-tail-effect) | 2014 | BLOG | §6.4 负载不均会体现在 Achieved vs Theoretical Occupancy 与 SM 间 IPC 差异 |
| <a id="src55"></a>55 | [Stream-K: Work-Centric Parallel Decomposition (arXiv:2301.03598 相关)](https://researchgate.net/publication/368809830_Stream-K_Work-Centric_Parallel_Decomposition_for_Dense_Matrix-Matrix_Multiplication_on_the_GPU) | 2023 | PAPER | §6.4 **wave quantization 定义**：TB 数不能被 SM 数整除造成负载不均 |
| <a id="src56"></a>56 | [CUTLASS Tutorial: Persistent Kernels and Stream-K](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k) | 2024 | BLOG | §6.4 wave quantization 的工程解释（最后一个 wave 只有部分 SM 有活） |
| <a id="src57"></a>57 | [ViBE: Co-Optimizing Workload Skew and Hardware Variability for MoE Serving, arXiv:2606.00735](https://arxiv.org/html/2606.00735v1) | 2026 | PRE | §6.4 "**最慢的 GPU 决定层延迟**"——straggler 决定总时间的文献表述 |
| <a id="src58"></a>58 | [OminiX-Ascend: ascend_910b4_datasheet.md](https://github.com/OminiX-ai/OminiX-Ascend/blob/main/docs/ascend_910b4_datasheet.md) | 2026 | SITE | §6.4 910B4 = **20 AIC + 40 AIV**（转引 arXiv:2505.15112；论文正文未亲验） |
| <a id="src59"></a>59 | [Parallel Scan on Ascend AI Accelerators, arXiv:2505.15112](https://arxiv.org/abs/2505.15112) | 2025/2026 | PRE | §6.4 Ascend 的 cube/vector 双单元结构（摘要；20/40 数字在该文正文，未亲验） |
| <a id="src60"></a>60 | [ROCm profiling tools overview](https://rocm.docs.amd.com/en/latest/components/profiling-tools-overview.html) | 2026 | DOC | §1.5 ROCm 三层结构（runtime / ROCprofiler-SDK / 工具） |
| <a id="src61"></a>61 | [facebookresearch/HolisticTraceAnalysis: breakdown_analysis.py](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/f9b24371/hta/analyzers/breakdown_analysis.py) | 2026 | REPO | §1.8 工业界的 "kernel breakdown" 实际是**按 kernel 名聚合计时长**，不是 kernel 内分段 |
| <a id="src62"></a>62 | [KREX: Concurrent Kernel Benchmarking on Shared GPUs, arXiv:2609.30057](https://arxiv.org/pdf/2609.30057) | 2026 | PRE | §3.3 GPU kernel 时长测量的保真度本身是研究问题 |
| <a id="src63"></a>63 | [gitcode.com/Ascend/msopprof（本仓文档里的官方 clone 地址）](https://gitcode.com/Ascend/msopprof) | 2026 | REPO | §4.6 镜像可达（实测 HTTP 200）；`msopprof_install_guide` 指定的 clone 源 |
| <a id="src64"></a>64 | [asc.gitcode.com](https://asc.gitcode.com) | 2026 | SITE | §4.6 可达（实测 HTTP 200）；Ascend C 文档镜像站 |

**来源统计**：`DOC` 24 条 / `PAPER` 17 条 / `PRE` 8 条 / `BLOG` 6 条 / `REPO` 7 条 / `MAN` 1 条 / `SITE` 4 条（合计 64 条，其中 12 条仅用于转引页码/DOI，实际独立来源 **52 条**）。

---

## §10 与已有文档的关系（避免重复，请交叉阅读）

| 已有文档 | 本文如何用它 |
|---|---|
| `LIT_MSOPPROF_MANUAL.md` | **工具机械细节的权威来源**。本文 §4.3d/§4.4 只引结论，逐列解释、19 个 flag、`KernelScale` 改法、`trace.json` 通道名全部在那个文件里。该文件 §5（KernelScale）与 §4.5（simulator 逐行）**与本文 §7 路线 3/4 是同一件事**，请合并执行。 |
| `LIT_ROOFLINE_N256.md` | **硬件数字与地板计算的权威来源**。本文 §5 只补"模型精度在文献里的位置"，不重算 roofline。 |
| `W571y_LAUNCH_TAX.md` / `W571y_LAUNCH_TAX_PROBE.md` | 本文 §6.1 的空 kernel 地板数据来源；本文只做"占 193 ms 比例"的换算，不重复测量。 |
| `W571x_CLOCK_177.md` | 本文 §8-3 指出的"25 次提频 vs 官方默认 5"的冲突，需在该文件里找原始实测条件。 |
| `w571y_hostsim` / `W571x_HOSTSIM_ORACLE.md` | hostsim 指令计数属"确定性计数"（§2.4 表），与 `msopprof` 的"统计时间"不可互换，本文 §2.4 给了这个区分的依据。 |

---

*本文所有派生计算均已标 `[推导]`；所有未能取证项已列入 §8；未编造任何 DOI、页码或卷期——转引者已注明"转引"。*
