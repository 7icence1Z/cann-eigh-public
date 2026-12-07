# LIT_ASCEND_STMT_COST — 为什么"每条 AscendC 向量语句 = 111 cycles"而不是 31 cycles

> 检索日期：**2026-11-04**。目标平台：**昇腾 910B / Atlas A2（NPU 架构版本 2201）**。
> 被测事实（本组实测，非文献）：n=16 kernel 共 **830 条 AscendC 语句**，总耗时 **52.85 µs**，折算 **63.7 ns/语句 @1.75 GHz = 111.5 cycles/语句**；官方模型（外部转述，本次未能溯源到原文）为 **17.7 ns/语句 = 31 cycles**，差 3.6 倍。
> 本文所有官方结论均给出原文引述 + URL + 年份；**查不到的写"官方文档无此数字"**，绝不补数。

---

## §0 七行摘要

1. **111 cycles/语句最可能的原因排序**：①**"语句 ≠ 指令"**——每条 AscendC 语句编译出**多条 ISA 指令**（掩码设置 4 条 + 地址/步长标量装载 + 1 条 VECTOR 计算），830 条 C++ 语句实际约 **3000~6000 条 ISA 指令**，按每条 ISA ≈ 17~22 拍算，52.85 µs 完全解释得通；②**标量串行 + 标量↔向量强制同步**（AIV 上 PIPE_S 与 PIPE_V 的唯一合法同步就是 `SetFlag/WaitFlag`，且 **PipeBarrier 不支持 PIPE_S**），我们 34% 的纯标量语句每次都要占发射槽甚至触发一对阻塞同步；③**Membase 架构**——A2 上每条向量语句都是"UB 读→算→UB 写"，RAW 依赖链一长，64 深 Vector 队列就失效；④**UB bank 冲突**（8 个 DataBlock 落同一 bank group ⇒ 一个 Repeat 从 1 拍拉长到 **8 拍**，官方明说）；⑤**头开销 + ICache/IB 等待**（A2 官方"满核头开销约 20~21 µs"，830 条语句的代码量已超出 ~16~32 KB 的 ICache）。
2. **官方没有公布过"单条 Vector 指令 latency/throughput = N cycles"**。能查到的最硬的官方数字只有：1 个 Repeat = **256 B**（=8×32 B DataBlock）、**ReduceRepeat 延迟 ≈ Add 的 2~5 倍**、一次 shape=30000 fp32 归约**二分累加 172 拍 vs ReduceRepeat 单指令 242 拍**、掩码类接口**每条约 1 cycle**、**AIV Vector 指令队列深度 64**。
3. **标量能双发射，官方用指标直接坐实**：`ai*_scalar_single_time`（"单发，一拍发射一条指令"）与 `ai*_scalar_dual_time`（"双发，一拍发射两条指令"）并列出现在 PipeUtilization.csv 字段表里——但这**只在有独立标量指令对时成立**，我们的 QL 迭代是长依赖链，享受不到。
4. **软件流水的官方范式只有一套且已有成熟收益**：`InitBuffer(que, 2, size)` 开 Ping/Pong（Double Buffer）、`Iterate/IterateAll` 异步化避免 AIC/AIV 同步、`TQue` 深度=2 即够；官方"头开销 281 µs→236 µs（**−17%**）"与本组实测的 TPipe 结论吻合，机制是**TPipe 进类会让编译器放弃 Scalar 常量折叠**。
5. **`msprof`/`msopprof` 对 A2 的归因粒度足够回答本问题**：`PipeUtilization.csv` 直给 `aiv_time / aiv_total_cycles / aiv_vec_time / aiv_vec_ratio / ai*_scalar_time / ai*_scalar_single_time / ai*_scalar_dual_time / aiv_scalar_vector_stall_time / aiv_scalar_stall_by_ub_time / ai*_scalar_wait_ib_time / ai*_icache_miss_rate`——**"Vector 队列满导致标量阻塞"这一条正是我们最想看的**；再配 `msopprof simulator` 的 `core*_instr_exe.csv`（**逐指令**）与 `core*_code_exe.csv`（**逐代码行**）可以做到语句级归因。**A2 不支持** `InstrTimeline/PipeTimeline/PcSampling`（那三条是 950PR/950DT 专属），所以"stall 原因采样"在 A2 上**没有**硬件级手段。
6. **固定开销有明确官方清单**：满核头开销 **20~21 µs（A2，官方）**、TPipe 初始化 **"约数百纳秒"（官方术语表）**、TilingData 从 GM 拷到栈 **"us 级别"（官方）**、核启动/TLB MISS/同地址访问/变量资源初始化（官方 4 项）；我们实测的 **3.9~4.0 µs** 地板与之相容——**因为官方那个 20~21 µs 是"满核"口径，头开销随核数增长**，我们 n=16 用了 20 个 block，很可能已经吃进了可观的头开销。
7. **最大不确定性**：①"句 = 1 条指令"这个前提本身没被验证（本文把它列为第一嫌疑，因为它可被 `core*_instr_exe.csv` 一次性证伪/证实）；②"17.7 ns/语句 = 31 cycles"**找不到任何官方或公开文献原文**，无法核对它的口径与前提。

---

## §1 Q1 — AscendC 向量指令的真实延迟与吞吐

### 1.1 先纠正一个版本口径（重要）

任务里说的"**3510 与 2201 两版文档**"，实际是 **NPU 架构版本号**，不是 CANN 软件版本号：

| 架构版本 | 对应产品 | 出处 |
|---|---|---|
| **2201** | **Atlas A2 系列**、Atlas A3 系列 | 官方《NPU架构版本2201》 https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html （2026） |
| **3510** | Ascend 950PR & 950DT 系列 | 官方《NPU架构版本3510》 https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html （2026） |

> **所以我们的 910B/A2 只看 2201 页；3510 页上的很多"优化建议"（VF/Reg、DCI、SIMT）在 A2 上根本不存在**。本文所有建议都会标注适用性。这一点必须写进结论，否则会把 950 的方案当成 A2 的方案。

### 1.2 ① 单条 Vector 指令的 latency 与 throughput 是多少 cycles？——**官方只给吞吐上限，不给延迟**

**官方明确写了的（2201，A2/A3）：**

- **1 个 Repeat = 8 个 DataBlock**（`VectorRepeatTimes` 定义）→ 官方《术语表》：`DataBlock` = "矢量计算指令处理的数据单元，大小通常为 **32 字节**"；`Repeat` = "矢量计算指令的**一次迭代**处理的数据大小，一次迭代的**处理量是8个DataBlock**"；`VL` = "矢量计算指令的**最大向量长度**，**一个VL表示为256Byte**"。URL: https://asc.gitcode.com/guide/technical_appendix/concepts_and_terms/glossary.html （2026）
  ⇒ **对 fp32，一条指令一个 Repeat 只能吃 64 个元素**。这与本组"64 lane fp32"的硬件常数一致。
- **Vector 计算单元的数据来自 UB，要求 32 字节对齐**（2201 页原文："Vector计算单元的数据来自于Unified Buffer（UB），要求32字节对齐"）。
- **AIV 的 Vector 指令队列深度 = 64**（2201 页《指令队列深度》表，逐字）：

| 指令序列 | AIC 核内队列深度 | AIV 核内队列深度 |
|---|---|---|
| Vector 指令序列 | 0 | **64** |
| Cube 指令序列 | 16 | 0 |
| MTE1 指令序列 | 32 | 0 |
| MTE2 指令序列 | **32** | **16** |
| MTE3 指令序列 | 32 | 16 |
| FixPipe 指令序列 | 32 | 0 |

  ⚠️ **本组内部旧笔记（`LIT_CN_CONTEST.md`/`W571y_HW_BASELINE_MINED.md`）记的 "Vector 32 / MTE2 16 / MTE3 16" 是 3510（950）的规格**；**2201（A2）的 Vector 队列深度是 64**。3510 页表逐字为：Vector AIV=**32**、Cube AIC=16、MTE1=32、MTE2 AIC=**16**/AIV=16、MTE3 AIC=**0**/AIV=16、FixPipe=32。本项为**对内部结论的更正**。

- **官方从没给"单条 Vector 指令 latency = N 拍"**。查遍 2201/3510 架构页、术语表、基本架构、性能调优全部章节，只有"每拍能搬多少字节/队列多深"，**没有 pipeline depth、没有 latency 表**。→ **官方文档无此数字。**

**最接近"延迟"的三个官方数字（这是本文最有用的间接证据）：**

1. **ReduceRepeat 等归约指令的延迟 ≈ Add 的 2~5 倍**
   官方原文（2026，https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html ）：
   > "根据单指令性能测试数据（开发者可以自行测试）分析，**ReduceRepeat等归约指令的延迟时间约为Add指令的2-5倍**。"
   ⚠️ 注意官方用了"开发者可以自行测试"——即**官方不给绝对值，只给比值**。
2. **一次 shape=30000、fp32 的归约：二分累加方案 172 cycles vs ReduceRepeat 单指令 242 cycles**（同上页【性能数据】，"数据单位为cycle，使用GetSystemCycle接口获取"）。
   **本文反算（标注为推算）**：二分累加从 30000 元素砍到 ≤64 元素（一条 Repeat 的量）大约要 **9~10 次 Add**，且每次的输入都依赖上一次的输出（`srcTmp = dstTmp`）⇒ 172 拍 / 约 9.5 步 ≈ **每条"依赖链上的 Add"≈ 17~19 拍**。**这是目前能拿到的最可靠的 A2 系"依赖向量运算延迟"数量级**。
3. **掩码类接口"每个接口调用耗时1cycle"**
   官方原文（2026，https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/mask_reuse_optimization.html ）：
   > "SetMaskCount、SetMask、ResetMask、SetMaskNorm 四个接口，**每个接口调用耗时1cycle**，连续调用180次Adds计算接口，共节省 4×180 = 720 cycles。"
   ⇒ 这是**吞吐口径的 1 拍/条**（不是延迟）。

**吞吐侧唯一带"每拍字节"的官方原文在 3510 页**（不适用 A2，仅作参照）：
> "Vector计算单元**每拍可处理256字节**的数据。Vector计算单元处理的数据来源来自于**Register**。"（npu_arch_3510，2026）
> 2201 页对应的句子只写"数据来自于 UB，32字节对齐"，**没有"每拍 256 字节"这一句** ⇒ **2201 官方无 Vector 每拍字节数**。

**结论（Q1 ①）**：官方口径是"**1 条指令 1~∞ 个 Repeat，1 拍发射 1 条，每拍最多算 256 B**"；**延迟官方无数字**，能用的推算值是**依赖链上 17~19 拍/条**。**我们的 111 cycles/语句是这条线的 6 倍**——单靠向量运算本身解释不了。

### 1.3 ② 相邻语句之间的 RAW/WAR 依赖要等几拍？——官方无拍数，但给了"机制"与"后果"

**官方明确写了机制（逐字，2026，https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html ）：**

> "**其他指令会被Scalar单元顺序发射到独立的分类队列**（Vector指令队列、Cube指令队列、MTE1/MTE2/MTE3指令队列等），然后再被对应的执行单元执行。"
> "各指令队列存在队列深度限制……当其中任一待执行指令……数量达到队列深度时，**对应的Scalar单元如果再次向该指令队列发射指令会被阻塞**，导致Scalar单元无法继续顺序发射后续指令，可能影响整体流水并行效率。"
> "**同一个指令队列中的指令是按照进入指令队列的顺序执行的**，不同指令队列之间可以并行执行。"
> "- **PipeBarrier** 本身是一条指令，用于在队列内部约束执行顺序（**虽然指令是顺序执行，但并不意味着后一条指令开始执行时前一条指令执行结束**）。PipeBarrier指令可以保证前序指令中所有数据读写全部完成，后序指令才开始执行。
> - **SetFlag/WaitFlag** 为两条指令……表示两个队列之间完成一组"锁"机制。"

⇒ 三条硬事实：
- **Scalar 是唯一的发射者**（"Scalar计算单元是核内的调度单元，承担了核内的指令发射等功能"）；**向量语句再多，也要一条条从 Scalar 出去**。
- **队列按入队顺序执行（in-order）**，所以**一条长依赖链会把队列堵成串行**——深度 64 只对"独立指令"才有价值。
- **官方没有给 RAW/WAR 的具体拍数，也没有给"依赖距离"建议值**（→ **官方文档无此数字**）。官方在 950 的 VF 页给的是**"队列里要尽量有足够多且无依赖的并发指令"**这种定性建议（见 §2）。

### 1.4 ③ UB 的 bank 结构 + double buffer 官方用法

**A2/A3（2201）的 UB bank 结构（官方逐字，2026，https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html ）：**

> "UB总大小为 **192K**，划分为 **48个bank**。每个bank由 **128行** 组成，每行长度为 **32B**。这48个bank进一步组织为 **16个bank group**，每个bank group包含 **3个bank**（例如 bank15、bank31、bank47 组成一个 bank group）。"
> "**Vector计算单元每拍（一个指令周期）能够从每个bank group中读取或写入一行数据。** 如果同一个API中的多个操作试图同时访问同一个bank或bank group，Vector计算单元无法在同一个周期内处理所有请求，导致这些请求排队等待。"

**官方给的冲突惩罚是 8 倍**（同页表2/表4）：
> 反例 `dst=0x1FE00, blk_stride=16`：block0~block7 依次 0x1FE00/0x20000/0x20200… ⇒ "**8个DataBlock均在一个bank group下，故全部冲突，8拍完成一个Repeat的写入。**"
> 正例 `blk_stride=8` ⇒ "block0和block2在一个bank group，存在冲突，**4拍完成一个Repeat**。"

**冲突类型三分**：读写冲突、写写冲突、读读冲突；**优化两条路**：①改计算逻辑（"跳读连续写"→"连续读跳写"）；②改地址分配（给 buffer 多申请 256 B、把步长从 144 改成 **145**，让 8 个 DataBlock 分散到不同 bank group，"**单条Copy在一拍内完成**"）。

**3510（950）完全不同的结构**（对比用）：UB **256KB / 8 个 bank group × 2 个 bank**、每 bank 16KB/512 行/32B、**低位地址交织**、每 bank 4 个 subbank（8B 宽，"仅在 gather/scatter 场景被感知"）、"同一个bank group单拍支持两次读操作，或者一次读操作和一次写操作；**不支持同一个bank group单拍完成两次写操作**"。URL: .../avoid_bank_conflict_npu_arch_3510.html （2026）

**double buffer 官方用法**：见 §2.1（`InitBuffer(que, 2, size)`）。

### 1.5 ④ 标量指令的代价？能双发吗？

- **能双发的官方证据（指标层面，最硬）** — `msopprof` PipeUtilization.csv（A2/A3 表，2026，https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md ）：
  > `ai*_scalar_single_time(us)`｜"代表scalar类型指令（标量类运算指令）的**单发（一拍发射一条指令）**指令时间。"
  > `ai*_scalar_dual_time(us)`｜"代表scalar类型指令（标量类运算指令）的**双发（一拍发射两条指令）**指令时间。"
  ⇒ **官方承认 AIV 的标量可以一拍发两条**（前提是两条之间无依赖，同 §2.2 的双发条件）。所以"标量一定是串行毒药"的说法**不成立**；成立的是"**长依赖的标量链**是毒药"。
- **标量指令的单条代价：官方无 cycle 数字**（→ **官方文档无此数字**）。但官方给了三个约束：
  1. **Scalar 是唯一发射者**，"重点用于发射指令"⇒ **它的发射带宽（1~2 条/拍）就是整个 kernel 的指令吞吐上限**。
  2. **ICache/DCache 规格**（官方，basic_architecture）："ICache用于缓存代码段，缓存大小与硬件规格相关，**比如为16K或32K**，以2K为单位加载；DCache……**比如为16K**，以Cache Line（**64Byte**）为单位加载。"
  3. 官方明确表态（同页）："相对于Host CPU，AI Core中的Scalar计算能力较弱，重点用于发射指令，**所以在实际应用场景中应尽量减少Scalar计算，比如性能调优时尽量减少if/else等分支判断及变量运算**。"
- **标量访问 UB 的隐藏成本（这条对我们极关键）**：官方《Scalar读写数据》https://asc.gitcode.com/guide/technical_appendix/concepts_and_terms/memory_access/scalar_read_write.html （2026）：
  > "Scalar读写Global Memory和UB时**属于PIPE_S（Scalar流水）操作**"；示例中 `GetValue` 后接 `Duplicate` 必须 `SetFlag(eventID1); WaitFlag(eventID1);`，`SetValue` 后接 `DataCopy` 必须 `SetFlag/WaitFlag`。
  ⇒ **任何 `LocalTensor::GetValue/SetValue` 都是一次跨流水同步**，且我们看见的"QL 迭代 15.5%"极可能就是这种模式。

### 1.6 ⑤ "每语句 17.7 ns = 31 cycles"的官方原文？——**没找到，且大概率不存在**

- 检索过的位置：2201/3510 架构页、术语表、基本架构、`simd_operator_optimization` 全树（Tiling/头尾开销/流水编排/内存访问/矢量计算/矩阵计算）、`performance_analysis` 全树、`msopprof` 用户指南/性能数据/simulator 三册、华为云社区流水优化专题。**没有任何一处出现"每语句 ns"或"每语句 cycle"的模型**。→ **官方文档无此数字。**
- **官方唯一给出的"理论耗时"模型是另一个**（2026，https://asc.gitcode.com/guide/operator_practice/performance_analysis/analyze_performance_data.html ）：
  > "搬运相关流水的理论耗时 = 搬运数据量（Byte）/ 理论带宽"
  > "计算相关流水的理论耗时 = **计算数据量（Element）/ 理论算力**。例如：某款AI处理器对float数据类型的Vector理论峰值算力为 **11.06 TOPS**，想要进行一次 **32K float** 类型的 Element 单指令计算，计算的理论耗时是 32K / 11.06TOPS = **0.003 us**"
  ⇒ 官方模型是**按元素数/算力**，不是"按语句条数"。**"17.7 ns/语句"是外部转述口径，我们无法溯源，不能当作官方基准**（→ 列入 §8）。
- **但 31 cycles 这个数量级是自洽的**：按本组反算的"依赖 Add ≈17~19 拍"（§1.2-#2）+ 发射/地址设置开销，一条"带最小前置标量"的向量语句落在 **30 拍上下**完全合理。所以我们把 31 cycles 当作**"1 条语句 ≈ 1 条 ISA 指令、无停顿"的理想值**来用（并明确标注这是本文的解释，不是官方定义）。

---

## §2 Q2 — 怎么让语句真正并行（ILP / 双缓冲 / 软件流水）

### 2.1 ① 官方软件流水模板与收益量级

**官方范式（2026，https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html ）：**

> "不同指令队列间的相互独立性和可并行执行特性，是Double Buffer优化机制的基石。"
> "假设CopyIn、Compute、CopyOut三个阶段的耗时均为 t，则 **Vector的利用率仅为三分之一**。"
> "`num` 参数设置为1时，每个队列分配一个内存块，**不开启Double Buffer**；设置为2时，每个队列分配两个内存块，**开启Double Buffer**。"

**收益量级的官方口径是"分情况"，且官方明确警告会适得其反**（同页）：
> "当数据搬运时间较短，而Vector计算时间较长时……**Double Buffer机制带来的性能收益会偏小**。"
> "**当原始数据较小且Vector可以一次性完成所有数据量的计算时，无法形成跨数据块的流水重叠，额外的缓冲区和同步处理可能使效果适得其反。**"

⇒ **对我们 n=16 这种"数据小到一次算完"的场景，官方原文直接说 DB 可能负收益**。这一条必须写进结论：**n=16 不是 Double Buffer 的适用场景**（呼应本组 `W571_DATAFLOW.md` 的"n=256 上 DB 最多值 13%"）。
**官方没有给 Double Buffer 的百分比收益数字**（→ 该页无数字，仅定性）。

**第二条官方流水范式：`Iterate/IterateAll` 异步接口**（`enable_iterate_avoid_sync.md`，2026）——用于消除 AIC/AIV 之间的同步依赖。**适用性**：混合算子；我们是纯 Vector（AIV-only），收益主要在**避免启动 Cube 核**（见 §5.4）。

**社区/官方转载的写法**（华为云社区"昇腾CANN"官方账号，2024，https://bbs.huaweicloud.com/blogs/433234 ）：
```cpp
TPipe pipe;
TQue<VecIn, 1> queIn;
pipe.InitBuffer(queIn, 2, 1024);  // 开启double buffer, 将待处理的数据一分为二
```
> 该文为官方内容转载，**没有给出量化收益**，只讲机制。

### 2.2 ② `TQue` 深度 / 队列深度对性能的影响与官方建议值

- **官方建议值就是 2**（Ping/Pong）：`InitBuffer` 的 `num=2`（§2.1）。**官方没有"深度 >2 更好"的建议**；对 Deep 建议只出现在 MTE 侧（PIPE_MTE2 队列深度 16，超出纯浪费——见本组 `W571x_MTE2_OVERHEAD.md` 的推导，属**本组推断非官方**）。
- **官方对"队列深度"的正式定义在架构页，且它限制的是 *Vector 指令* 而不是 buffer**：
  AIV Vector 队列 **64** 深；"当……数量达到队列深度时，对应的Scalar单元如果再次向该指令队列发射指令**会被阻塞**"（basic_architecture，2026）。
  ⇒ **TQue 深度（UB 缓冲块数）与 IQ 队列深度是两件事**。前者管 DMA 与计算的流水，后者管"能压多少条指令在飞"。我们的瓶颈更可能在后者。

### 2.3 ③ 纯计算语句之间的流水（不涉及 DMA）——官方范式**存在但 A2 用不了**

**官方给出的"纯计算 ILP 范式"就是《指令双发优化》**（2026，https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/dual_issue_optimization.html ）。原文逐字：

> "指令双发指的是处理器在同一个时钟周期内，能够同时发射两条指令到执行单元进行处理。这种能力需要满足以下两个条件：
> - **两条指令之间没有数据上的依赖关系**
> - **硬件中拥有足够的执行资源**"
> "如下示例中，VLoop-1循环16次，由于每个循环内的4条指令有数据依赖，所以**执行队列的深度是64**，循环内指令无法实现双发。"
> "**如果循环内存在依赖关系过多的指令，队列没有办法同时加载进 for(i=n) 和 for(i=n+1) 的所有指令，那么即使循环之间没有依赖关系，也无法启用双发特性**，指令无法并发执行。可以通过**手动展开循环**……"
> "开发者在编程时应**尽可能保证队列里存在数目充足且无依赖的并发指令**，从而高效的利用硬件双发特性。"

同页还给了 **"手工展开 + 寄存器轮转"的官方范式**（这正是 Q2 ③ 问的东西）：
- 寄存器上限（950 的 Reg 编程）："**硬件可以同时处理的最大RegTensor寄存器个数为32**，如果超出，编译器会进行数据的换入换出并加入同步指令，严重拖慢算子的执行效率"；MaskReg ≤8、AddrReg ≤8、UnalignRegForLoad/Store 各 ≤4。
- 展开手段：`手动展开VF循环`（自主可控，能处理 src/dst 寄存器复用）或 `#pragma unroll number`（"**src/dst寄存器复用时无法展开**"）。
- 官方警告："**循环展开……不保证产生收益**。展开时，若寄存器超出数量上限，可能会造成性能劣化。"

**⚠️ 致命适用性限制**：这套范式的载体是 `AscendC::Reg::RegTensor` / `__simd_vf__`（Reg 矢量计算 API）。官方产品支持矩阵（2026，https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/sync_control/LocalMemBar.html ）：
> "Ascend 950PR&950DT系列产品：**支持**；**Atlas A3系列产品：不支持**；**Atlas A2系列产品：不支持**；Atlas 200I/500 A2推理产品：不支持；Atlas推理系列：不支持；Atlas训练系列产品：不支持。"

⇒ **A2 上没有任何寄存器级 API，也没有 VF/双发编程范式**。官方术语表把这件事说得很直白：
> "**membase**：……所有操作均基于内存进行，这意味着**每次计算都需要从Local Memory加载数据，计算完成后将结果搬回Local Memory，中间计算结果都需要暂存在Local Memory上**。"
> "**Reg矢量计算**：Reg矢量计算API是面向**RegBase架构**开发的API，用户可以通过该类API直接对芯片中涉及Vector计算的**寄存器**进行操作。"
> （https://asc.gitcode.com/guide/technical_appendix/concepts_and_terms/glossary.html ，2026）

⇒ **在 A2（membase）上，"纯计算语句之间的流水"只能靠：把代码改写成"多条互不依赖的向量语句"（靠数据分块/多列并行提供独立语句流），让它们填满 64 深 Vector 队列**。**没有寄存器轮转可用**——这就是我们与"31 cycles 理想值"的结构性差距。

### 2.4 ④ `SetAtomicAdd` / `WholeReduceSum` 等跨 lane 指令的代价

- **归约类（Reduce 系列）有官方相对数字**：`ReduceRepeat` 的延迟 ≈ **Add 的 2~5 倍**；shape=30000 fp32 时 `二分累加 172 拍` < `ReduceRepeat 单指令 242 拍` < `ReduceSum 接口`（官方排序："数据量较大，循环次数较多的场景，**二分累加方案性能 > ReduceRepeat单指令操作性能 > ReduceSum接口性能**"）。
  URL: https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html （2026）
- 官方还给了"**改用 Add 做二分累加**"的完整代码范式（`BinaryReduceSumImpl`），核心是 `SetVectorMask<..., MaskMode::COUNTER>(0, totalNum - halfNum)` + 一次 `Add` + 最后一次 `ReduceRepeat`。
- **`SetAtomicAdd` 的 cycle 代价：官方文档无此数字**（→ §8）。它属于跨核原子累加（MTE3 侧的 atomic），我们小 kernel 不该用；本组 n=16 若用它做多核归约会引入额外同步，**建议避免**（属推断）。

### 2.5 Q2 的净结论

| 官方手段 | A2 可用？ | 官方是否给收益数字 |
|---|---|---|
| Double Buffer（`InitBuffer num=2`） | ✅ 可用 | ❌ 定性，且明说小数据会适得其反 |
| `Iterate/IterateAll` 异步 | ✅（混合算子） | ❌ |
| TQue 深度 >2 | 官方无建议 | ❌ |
| 指令双发 / VF 循环展开 / 寄存器轮转 | ❌ **A2 不支持 Reg API** | ❌ |
| 减少指令条数（Counter 模式/掩码复用/大 Repeat） | ✅ 可用 | ✅ **部分有**（720 cycles、172 vs 242） |
| 消除 UB bank 冲突 | ✅ 可用 | ✅ **8 拍 vs 1 拍（8×）** |

---

## §3 Q3 — 标量语句的替代：怎么把标量运算向量化

### 3.1 ① 官方惯用法清单（A2 可用）

1. **`Counter` 掩码模式**（官方优先级：**高**，无产品限制 ⇒ A2 可用，2026，https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/vector_counter_mode.html ）：
   > "Normal模式下……**在此过程中涉及大量Scalar计算**。"
   > "Counter模式下，用户不需要计算迭代次数以及判断是否存在尾块，将mask模式设置为Counter模式后，只需要设置mask为{0,总元素个数}，然后调用相应的API……**减少了指令数量和Scalar计算量**，同时更加高效地利用了指令单次执行的并发能力。"
   ```cpp
   AscendC::SetMaskCount();
   AscendC::SetVectorMask(ELE_SIZE);      // 一次吃 15000 个元素
   AscendC::Add(zLocal, xLocal, yLocal, AscendC::MASK_PLACEHOLDER, 1, binaryParams);
   AscendC::ResetMask();
   ```
   官方性能对比图文字："使用Counter模式能够大幅度简化代码……同时能够**降低Scalar和Vector计算耗时**"（**官方未给百分比数字**，只给曲线图 `scalar_time.png` / `vector_time.png`）。
   ⇒ **这是"把标量算主块/尾块"直接消灭的最直接官方手段**；对我们 830 语句里那些"算偏移、算 repeatTimes、判尾块"的标量极有效。
2. **全局掩码复用（`isSetMask=false`）**（官方优先级：**高**，明确适用 **Atlas A2**，2026，mask_reuse_optimization.html）：
   官方算出"每次 Adds 白送 4 条掩码指令"，180 次 = **720 cycles**；并给出适用边界："**在计算规模较小时，由于实际计算耗时短，而掩码配置的固定开销占总耗时比例较高，优化策略能显著降低相对开销，实现高比例性能提升**"——**这句几乎是为我们 n=16 写的**。
3. **`Duplicate` / `Broadcast` 把标量常量变成向量**：官方在 VF 循环优化里示范"`Duplicate` 提出循环外只执行一次"（`vf_loop_optimization.md`，2026，950 语境），但 `Duplicate`/`Broadcast` 本身是**基础 API、A2 可用**。术语表定义：`Broadcast` = "广播，一种张量操作机制"。
4. **`GatherMask`（压缩/条件复制）**：官方支持矩阵明确 **Atlas A2 系列 √**（CANN 8.2.RC1 官方页，2025，https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/API/ascendcopapi/atlasascendc_api_07_0071.html ）；功能为"以内置固定模式对应的二进制或者用户自定义输入的Tensor数值对应的二进制为gather mask，**从源操作数中选取元素写入目的操作数**"。
   **效率/cycle 代价：官方文档无此数字**（→ §8）。可用 `GatherMask` 做"按条件压缩"，但**先量成本**：它属于高维切分+复杂寻址，A2 上还叠加 `subbank` 概念缺失（2201 无 subbank，3510 才有）的问题，建议实测。
5. **`Select` / `Compare` 系列**（掩码化分支）：`SelectWithBytesMask` 等"比较选择"高阶 API 官方支持矩阵含 **Atlas A2 √**（CANN 8.2.RC1 官方页，2025，https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/API/ascendcopapi/atlasascendc_api_07_0859.html ）。**无 cycle 数字**。

### 3.2 ② 消除 `if` 分支的官方推荐做法

- **A2 可用的官方表述**（basic_architecture，2026）："**应尽量减少Scalar计算，比如性能调优时尽量减少if/else等分支判断及变量运算**"。**没有给"掩码化"的具体官方模板** → 官方只在 950 的 VF 页给了替代写法。
- **950 的官方替代写法（供参考，A2 不保证生效）**（vf_loop_optimization.md，2026）：
  > "if控制流可使用 `if constexpr` 或者 `for(1)` 替换。`if constexpr` 在编译时已经完成，无运行时开销……`for(1)` 可以触发编译器的循环优化，**在当前硬件条件下，Vector侧执行Loop的性能是远远优于条件分支跳转的**。"
  ⇒ **可迁移的思想**：把"运行时 if"改成"编译期 if constexpr"（A2 上纯 C++ 层面同样成立，因为它是模板期消除，与后端无关）。**这条对 A2 一定有效**，建议直接照搬：把我们 kernel 里 `if (tail != 0)`、`if (dtype==...)` 之类全改成 `if constexpr`。

### 3.3 ③ "标量控制流向量化"的案例与收益数字

- **官方给的唯一"标量降下去"的量化案例**是 **TPipe 移出类**：`平均时间 281 µs → 236 µs（−17%）`，`平均 scalar_time 时延占比 21% → 17%`（2026，avoid_tpipe_init_in_object.html）。**这是"减少标量"的直接收益证据，且是官方数字。**
- **我们自己的实测对照**：34% 纯标量语句。若按官方 21%→17% 的比例外推，把标量砍掉一半大约能省 **5~10%**——**远不足以把 111 降到 31**。⇒ 标量向量化是"必要条件"，不是"充分条件"。
- **官方无"控制流向量化"的案例数字**（→ §8）。

### 3.4 ④ `GatherMask` 的效率

- 支持 A2 ✅；用途"按 mask 选取/压缩"✅；**效率：官方无 cycle / 无吞吐数字**。官方在 3510 的 bank 冲突页特别提到 gather/scatter 与 subbank 的关系，**2201 页没有 subbank 概念** ⇒ 在 A2 上 gather 的寻址开销机制**官方未公开**。
- **建议**：拿它当"条件复制"的最后手段，且必须先用 `msopprof simulator` 的 `core*_instr_exe.csv` 量它实际拆成几条 ISA 指令（很可能不是 1 条）。

---

## §4 Q4 — `msprof` 能给到什么粒度的归因

> 术语对齐：任务里说的 `msprof op summary`、`msprof --ai-core=on` 是**旧口径**；当前官方单算子调优工具叫 **`msopprof`**（MindStudio Ops Profiler），文档与 CANN 包一起发布，上板模式命令即 `msopprof --output=... ./app`（2026，https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md ）。`op_summary_*.csv` 是**整网 profiling** 的产物，单算子用它替代不了 `PipeUtilization.csv`。

### 4.1 ① `PipeUtilization` / `aiv_*` 指标的确切含义与采样粒度

**官方字段表（Atlas A2/A3 版，逐字，2026，https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md ）——这些全部对 A2 可用：**

| 字段 | 官方解释 |
|---|---|
| `aiv_time(us)` | 该 Task 分配到每个 AI Vector Core 后的**执行时间** |
| `aiv_total_cycles` | 同上，执行的 **cycle 总数**（⇒ `aiv_total_cycles/aiv_time` 可反算**真实主频**） |
| `aiv_vec_time(us)` | **vec 类型指令（向量类运算指令）耗时** |
| `aiv_vec_ratio` | vec 指令 cycle 数在 total cycle 中的占比 |
| `ai*_scalar_time(us)` | **scalar 类型指令耗时** |
| `ai*_scalar_single_time(us)` | **单发（一拍发射一条指令）** 指令时间 |
| `ai*_scalar_dual_time(us)` | **双发（一拍发射两条指令）** 指令时间 |
| `ai*_scalar_wait_time(us)` | scalar 的**核内 wait 指令阻塞**时间 |
| `ai*_scalar_wait_id*_time(us)` | 核间 wait（id0~id15）阻塞时间 |
| `ai*_scalar_mte2_stall_time(us)` | scalar 因 **MTE2 IQ 队列已满**造成的阻塞时间 |
| `ai*_scalar_mte3_stall_time(us)` | scalar 因 **MTE3 IQ 队列已满**造成的阻塞时间 |
| **`aiv_scalar_vector_stall_time(us)`** | **scalar 因 VECTOR IQ 队列已满所造成的阻塞时间** ★ |
| `ai*_scalar_wait_ib_time(us)` | scalar 的 **IB 等待 ICache** 时间 ★ |
| **`aiv_scalar_stall_by_ub_time(us)`** | **scalar 被 UB 阻塞的时间** ★ |
| `ai*_icache_miss_rate` | ICache 缺失率（未命中 instruction 的 L1 cache） |
| `ai*_mte2_time/ratio`、`ai*_mte3_time/ratio` | MTE2/MTE3 耗时与占比 |

**`ResourceConflictRatio.csv`（A2/A3 版）——直接对应"为什么慢"：**

| 字段 | 官方解释 |
|---|---|
| `aiv_vec_total_cflt_ratio` | 所有 Vector 指令**被阻塞**的 cycle 占比 |
| `aiv_vec_bankgroup_cflt_ratio` | 被 **bankgroup 冲突**阻塞占比；"由于Vector指令的 **block stride 的值设置不合理**，造成bankgroup冲突" |
| `aiv_vec_bank_cflt_ratio` | 被 **bank 冲突**阻塞占比；"由于Vector指令**操作数的读写指针地址不合理**" |
| `aiv_vec_resc_cflt_ratio` | 被**执行单元资源冲突**阻塞占比 |
| `aiv_vec_mte_cflt_ratio` | 被 **MTE 冲突**阻塞占比 |
| `aiv_vec_wait_ratio` | Vector 单元被阻塞的 cycle 占比 |

**采样粒度**：上板模式是**按 Task/按核（block_id / sub_block_id）聚合的统计值**，**不能归因到单条语句**（→ 想归因到语句必须走 4.3）。这是官方口径的硬边界，别指望 `PipeUtilization.csv` 出语句级。

### 4.2 ② 有没有"指令 stall 原因"的指标？——A2 上**没有硬件采样级 stall**，但**有队列满/被 UB 阻塞的分解**

- ✅ **有**（A2 可用）：`aiv_scalar_vector_stall_time`（Vector IQ 满）、`aiv_scalar_stall_by_ub_time`（被 UB 阻塞）、`aiv_scalar_wait_ib_time`（等 ICache）、`aiv_scalar_wait_time`（核内 wait）。
  ⇒ **这四条合起来，正好是我们"111 cycles 到底停在哪"的官方答案框架**。
- ❌ **没有**（A2）：`PcSampling`（Warp Stall 热点图，含 `Nop_Cycles / IBuf_Empty / Register_bank_conflict / Resource_conflict / Scoreboard_Not_Ready / Warp_Level_Sync / active / Others`），官方支持矩阵明确 **"仅Ascend 950PR&950DT系列产品支持该功能"**（msopprof_user_guide，2026）。

### 4.3 ③ 有没有"按代码行归因"的手段？——**有，而且 A2 支持**

1. **`--aic-metrics=Source`（算子代码热点图）** ——"仅Atlas A3系列产品和**Atlas A2系列产品**以及Ascend 950PR&950DT系列产品支持"；"若需要查看代码调用栈，需在编译算子时添加 **`-g`**"（2026，msopprof_user_guide.md）。
2. **`--aic-metrics=TimelineDetail`（仿真指令流水图 + 仿真代码热点图）** ——同样 **A2 支持**，但**限制**："此功能**仅支持第三方框架算子调用：PyTorch框架的场景且内部使用单算子API方式调起算子**"。⇒ 我们的 AscendC 直调 kernel **走不通这条路**（除非包装成 PyTorch 单算子调用）。
3. **`msopprof simulator`（A2 支持）** ——产出真正的**逐指令/逐行**文件（2026，https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md ）：
   > 目录树含 **`core0.veccore0_code_exe.csv`** 与 **`core0.veccore0_instr_exe.csv`**（每核每 veccore 各一份）。
   热点图列（A2 全支持）：`源码`、`指令PC`、`PIPE`、`耗时cycle`、`执行次数`、**`GPR Count`（寄存器使用情况）**、**`UB Bank冲突`**、`vec计算单元利用率`、`Process Bytes`。
   同步事件在 A2 上"展示为 **SET_FLAG/WAIT_FLAG 指令**"。
   ⇒ **这是回答"830 条语句到底编译成多少条 ISA 指令、每条几拍"的唯一官方途径**（§7 的第 1 步）。
4. **`KernelScale` / `TRACE_START-STOP`（按代码段归因）** ——
   `--aic-metrics=KernelScale`："使能算子Kernel侧**指定代码段范围内**的性能指标采集……需先配置 `--aic-metrics=KernelScale`，然后选其中的一项或多项算子性能指标"，在 kernel 侧用 `MetricsProfStart/MetricsProfStop` 包裹代码段；**"仅Atlas A3系列产品和Atlas A2系列产品以及Ascend 950PR&950DT系列产品支持"**（msopprof_user_guide，2026）。
   simulator 侧等价物：`TRACE_START/TRACE_STOP` + 编译加 `-DASCENDC_TRACE_ON`，**A2 支持**。
   ⇒ **这是"把 830 条语句切成若干段、逐段量 PipeUtilization"的官方手段**，比逐指令仿真便宜得多。

### 4.4 ④ 官方推荐的归因流程（先看哪个、再看哪个）

官方给的是**四步法**（2026，analyze_performance_data.html），原文骨架：

1. **算理论值**：搬运耗时 = 数据量/带宽；计算耗时 = 元素数/算力（见 §1.6）。
2. **方法一：上板 Profiling 看流水** ——"查看上板Profiling解析后的 `op_summary_*.csv` 文件分析流水情况"；"**每条流水线的利用率理想情况下应为100%，没有达到100%的流水就可能有提升空间**"；判定谁是瓶颈："`aic_mac_ratio` 在80%左右……`aic_mte2_ratio` 已经在95%左右，判断MTE2是最长的流水"。
3. **方法二：看 Tiling** ——"通过硬件平台可以查看该AI处理器有48个Vector核，Mul算子是一个纯Vector算子，但是有些场景没有用满所有Vector核（**Block Dim < 48**），造成算力浪费"。
4. **方法三：仿真流水图** ——"可以看到Vector核的相关流水……**有规律性的断流现象**……是否存在数据依赖等因素导致断流"。
5. **方法四：看头开销** ——"通过**上板Profiling数据（空核函数（Kernel）时的TaskDuration数据）**可以看到每个核的启动开销耗时"。

**本文给 A2 的落地顺序（基于以上官方四步法 + 我们的具体问题重排）**：
`aiv_total_cycles/aiv_time`（校频）→ `aiv_vec_ratio` + `aiv_scalar_ratio`（谁占大头）→ `aiv_vec_total_cflt_ratio` + `bankgroup/bank_cflt_ratio`（Vector 在等什么）→ `aiv_scalar_vector_stall_time` / `stall_by_ub_time` / `wait_ib_time` / `icache_miss_rate`（标量在等什么）→ `msopprof simulator` 的 `core*_instr_exe.csv`（**真正的逐指令账单**）。

---

## §5 Q5 — 小 kernel 的固定开销到底花在哪

### 5.1 ① 空 kernel 最短时间 / 官方有没有地板数字

**官方给的是"满核头开销 20~21 µs（A2）"**（逐字，2026，analyze_performance_data.html）：
> "**头开销**是算子执行计算前产生的时延，包含核启动、核取址TLB MISS、同地址访问（由于硬件限制，多核同时访问相同内存地址冲突带来额外的时延）以及变量资源初始化带来的时延。以**Atlas A2系列产品为例，满核头开销约为20~21微秒**。对于推理领域等本身延迟为微秒级别的算子，**头开销是一个值得优化的对象**。"
> "通过上板Profiling数据（**空核函数（Kernel）时的TaskDuration数据**）可以看到每个核的启动开销耗时。"

**官方明确说头开销随核数增长**（core_count_kernel_type.md，2026）：
> "**头开销会随着使用的核数增加而增加。** 下图展示了这部分头开销随启动核数的变化情况。"
> "对于整体耗时在微秒级别且单核计算量耗时较少的算子，**可以通过减少启动核数并增加单核计算量的方式来获得性能提升**。"

⇒ **关键推论（本文）**：我们的 **3.9~4.0 µs 地板与 20~21 µs 不矛盾**——后者是"满核（A2 48 个 Vector 核）"口径。**我们 n=16 若用了 20 个 block，按 0.42 µs/核 的粗线性外推约 8 µs 量级**，占 52.85 µs 的 **15% 左右**。**这是一条便宜且高确定性的收益**，但**必须实测**：`空 kernel + blockdim=1/8/20/40/48` 扫一遍 TaskDuration（官方推荐做法）。
（注：0.42 µs/核 是本文从 20~21 µs ÷ 48 核做的**粗估，非官方**。）

### 5.2 ② 3.9~4.0 µs 地板是不是框架固有

- **官方没有"3.9~4.0 µs"这个数字**（→ 官方文档无此数字）。
- 但官方给了**两块可加和的固定成本**：
  - **TPipe 初始化"约数百纳秒"**：术语表 `静态Tensor编程` 条："静态Tensor编程……**避免了TPipe内存管理初始化过程（约数百纳秒）**"（2026，glossary.html）。
  - **TilingData 拷贝"us 级别"**：`限制TilingData结构大小`："调用`GET_TILING_DATA`宏后，会将Tiling信息从GM拷贝到AI处理器的栈空间上，期间会有拷贝开销，由于GM访问效率较低……**拷贝耗时为us级别，在小shape的场景下，进行此类优化收益会更加明显**"（2026）。
  ⇒ **"数百 ns（TPipe）+ us 级（TilingData 拷贝）+ 核启动头开销"** 三者足以解释一个 3~4 µs 的框架地板。**我们的地板是真实的，但它是可压缩的**（§5.4）。

### 5.3 ③ TPipe 移出 kernel 类为何能省 17%（官方机制原文）

**官方（2026，https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/avoid_tpipe_init_in_object.html ）：**

> "【编译器背景知识】……Scalar常量折叠和常量传播是编译器编译时的优化方式……若满足此编译优化的前提条件，**变量值将会尽量驻留在寄存器中**，从而在后续使用变量时，将减少读取内存的操作。"
> "当TPipe对象在KernelExample类的实现中定义并初始化时，TPipe对象的内存空间在整个KernelExample对象的内存空间之中；需要注意的是，**创建TPipe对象时，对象初始化会设置全局变量的TPipe指针，这导致KernelExample对象的内存有被外部污染的风险，此时编译器的编译优化将采取保守策略，不会对KernelExample对象中的Scalar变量进行常量折叠和常量传播**。因此，在任何场景下，我们都建议将TPipe对象创建于KernelExample类外部……**减少算子Scalar指令耗时**。"
> "【性能对比】……**平均时间从281us减少到236us，下降17%；平均scalar_time时延占比从21%下降到17%**。因此在 **Scalar bound（达到上限）** 的场景下可以使用此优化措施。"

⇒ **机制 = "指针别名风险 ⇒ 编译器放弃常量折叠 ⇒ Scalar 指令暴增"**，不是"TPipe 构造慢"。**与 §5.2 的"数百纳秒"是两个不同的成本，别混为一谈。**
**这条与我们实测的 17% 完全对上**，说明本组此前的实测是可靠的。

### 5.4 ④ "减少 kernel 入口/退出开销"的官方清单（带 A2 适用性）

| # | 官方建议 | A2 适用 | 官方是否给数字 |
|---|---|---|---|
| 1 | **设置合适的核数**（减少启动核数换单核计算量；`SetSimdNumBlocks`；直调工程用 `<<<>>>` 指定） | ✅ | ✅ 头开销随核数增长（曲线图，无单值） |
| 2 | **设置合适的 Kernel 类型**（纯 Vector 算子不要混启，否则 Cube 核空转也产生核启动与初始化头开销；默认 AIC:AIV=1:2 下发） | ✅ | ❌ 定性 |
| 3 | **限制 TilingData 结构大小**（减变量/选小类型/合理排布/8 字节补齐；`NumBlocks` 用 `GetBlockNum()` 取，不必走 TilingData） | ✅ | ✅ "拷贝耗时为 us 级别" |
| 4 | **避免 TPipe 在对象内创建和初始化** | ✅ | ✅ **−17%，scalar 21%→17%** |
| 5 | **删除 Workspace 冗余操作**（`workspace` 已是用户 workspace，不必判空、不必 `SetSysWorkspace`/`GetUserWorkspace`） | ✅ | ❌ 定性 |
| 6 | **设置 DCI 编译选项**（`--cce-no-dcache-flush`，用 DCI 替代 DCCI 减少尾开销） | ❌ **仅 950PR/950DT** | ❌ 定性 |
| 7 | **`SuperKernel` / `Kernel Launch` 合并**（任务调度开销侧，官方在术语表/概念中提及） | 视版本 | ❌ |
| 8 | **静态Tensor编程避开 TPipe 初始化** | ✅ | ✅ "约数百纳秒" |

> 引用：第 1/2 项 core_count_kernel_type.md；第 3 项 limit_tiling_data_size.md；第 4 项 avoid_tpipe_init_in_object.md；第 5 项 remove_workspace_redundancy.md；第 6 项 dci_compile_option.md（显式标注"适用于 Ascend 950PR&950DT系列产品"）；第 8 项 glossary.md。URL 见 §9。

**§5 净结论**：**52.85 µs 里，框架地板 + 头开销大概率是 5~10 µs 量级（我们用 20 block，官方满核 20~21 µs）**；剩下的 ~43 µs 才是"语句本身"。所以"111 cycles/语句"这个折算里其实**混进了头开销**——真实语句成本可能比 111 更低一些（比如 90 拍），但仍然是 31 拍的 3 倍。**这也意味着：把 blockdim 降下来，会同时改善"每语句 cycles"这个折算值，别把这个收益记到算法或向量化头上。**

---

## §6 总表：语句类型 × 官方 latency/throughput × 我们能怎么降

> 口径说明：**"官方无数字"= 本文检索范围内官方文档确无此项**；"本文推算"= 由官方公开数据反算，不属官方结论。

| 语句类型（AscendC） | 官方 latency（拍/条） | 官方 throughput / 上限 | 官方出处（年） | 我们能怎么降 | 对"111→31"的贡献 |
|---|---|---|---|---|---|
| **元素级二元向量运算**（`Add/Sub/Mul/Max/Min`，LocalTensor） | **官方无数字**；本文由"172 拍 / 约 9 步依赖归约"反算 ≈ **17~19 拍/依赖步** | **1 条/拍发射**；1 Repeat = **256 B（8×32 B DataBlock）**；AIV Vector IQ 深度 **64** | 术语表(2026)、2201(2026)、low_latency(2026) | ①提高每语句 Repeat 数（把多条合成一条）；②**isSetMask=false 复用掩码**（省 4 条/次）；③多路独立语句填队列；④消 UB bank 冲突 | **主战场**：把"每语句 1 Repeat"变成"每语句 N Repeat"直接除 N |
| **一元向量**（`Adds/Muls/Exp/Abs`） | 同上 | 同上 | 同上 | `Exp/Abs` 类尽量与 Add 用 **UB 融合**串起来，别落 GM 再搬回（官方 UB fusion） | 中（省 MTE，不省 V） |
| **归约类**（`ReduceSum/ReduceMax/WholeReduceSum/ReduceRepeat`） | **≈ Add 的 2~5 倍**（官方比值） | 官方案例：shape=30000 fp32 时 **二分累加 172 拍 < ReduceRepeat 242 拍 < ReduceSum 接口** | low_latency_instruction(2026) | 用官方**二分累加 + 最后一次 ReduceRepeat**（省 ~30%） | 中（若我们有多处 Reduce） |
| **掩码设置**（`SetVectorMask/SetMaskCount/ResetMask/SetMaskNorm`） | "**每个接口调用耗时 1 cycle**"（官方理论分析口径） | 180 次 Adds 多付 **720 cycles** | mask_reuse_optimization(2026) | **全局掩码一次性设置 + `isSetMask=false`** | **高性价比**：直接削指令条数 ~4/语句 |
| **标量算术 / 索引计算**（`uint32_t i=...`、`/`、`%`、条件表达式） | **官方无数字** | **Scalar 是唯一发射者**，1~2 条/拍（`scalar_dual_time` 证明可双发） | basic_architecture(2026)、msopprof 字段表(2026) | **Counter 模式消除主/尾块计算**；`if constexpr` 消分支；常量折叠（TPipe 移出类） | **高**（我们 34% 是纯标量） |
| **`GetValue` / `SetValue`（读/写 UB 的单个元素）** | **官方无数字** | 属 **PIPE\_S**；与 V 交互**必须 `SetFlag/WaitFlag`**；**AIV 上 PIPE\_S 不支持 PipeBarrier** | Scalar读写数据(2026)、核内同步能力概述(2026) | **彻底删掉**：改用 `Duplicate/Broadcast/Select/Compare` + `Reduce` 把"读单个 λ"变成"读整向量" | **最高**（每次都是一对阻塞同步） |
| **同步**（`SetFlag/WaitFlag`、`PipeBarrier`） | **官方无数字** | AIV 合法组合表：S↔V 只能 `SetFlag<S_V>/WaitFlag<S_V>`；`PipeBarrier` **不支持 PIPE\_S**；同 flagId 计数器**最多设置 15 次** | 核内同步能力概述(2026)、2201(2026) | 合并同步点（一次同步护一段），把 S/V 交替改成"整段标量→整段向量" | **高** |
| **`DataCopy`（MTE2/MTE3）** | **官方无数字**（"每条 DataCopy 固定开销"官方从未公布） | AIV 侧 MTE2/MTE3 IQ 深度各 **16** | 2201(2026) | 大块搬运；GM 512 B 对齐；避免同地址访问 | 低（我们总数据量太小） |
| **跨 lane / 原子**（`SetAtomicAdd`） | **官方无数字** | — | — | 小 kernel **避免**使用（多核归约改用单核或 tree） | 低 |
| **`GatherMask`（条件压缩）** | **官方无数字** | A2 支持 √ | hiascend API 页(2025) | 仅当确实需要压缩/条件复制时用，**必须先量它拆成几条 ISA** | 待测 |
| **UB 访问本身（所有向量语句的隐含成本）** | — | **每个 bank group 每拍 1 行 = 32 B**；16 group ⇒ 理论上限 512 B/拍；**同 group 8 个 DataBlock ⇒ 8 拍**（8× 惩罚） | bank冲突2201(2026) | `blk_stride` 调 8/16 之外的步长；给 buffer 多申请 256 B（步长 144→**145**）；连续读跳着写 | **高**（最多 8×） |

---

## §7 把 111 cycles/语句 降到 31 cycles 的 5 条路径（按 确定性 × 收益 × 代价 排序）

> 前置：111 → 31 需要**削掉 80 拍/语句（−72%）**。**没有任何单条路径能做到**，下表给的是"组合拳"，并标注每条能贡献多少。**排序原则：先做"能一次量清楚账单"的动作，再做收益最大的动作，成本低的永远先做。**

### P0（不是优化，但必须最先做）· **量出"语句 → ISA 指令"的放大倍数**
- **做什么**：`msopprof simulator` 跑一次，看 `core*_instr_exe.csv` 的**总指令数 ÷ 830**；同时用 `PipeUtilization.csv` 的 `aiv_total_cycles / aiv_time` 校准真实主频（很可能不是 1.75 GHz，官方满载口径是 **1650 MHz**）。
- **为什么第一**：如果放大倍数是 5~7（很可能），那么"111 cycles/语句"其实是"16~22 cycles/ISA 指令"——**我们的 kernel 根本不慢，是语句太碎**，后续所有优化都应改成"减少 ISA 指令条数 + 提高独立性"，而不是"降低单条延迟"。
- **确定性 100% · 代价 ≈ 半天 · 收益 = 决定后面 4 条路径的权重**。
- 依据：simulator 产出 `core*_instr_exe.csv` / `core*_code_exe.csv`（官方，2026）；`aiv_total_cycles`/`aiv_time` 字段（官方，2026）。

### P1 · **消灭"标量↔向量强制同步对"**（含 QL 迭代里的 `GetValue`）
- **做什么**：把 QL 迭代中"读一个 λ 标量 → 标量算 → 喂给向量"的模式，改成**整向量 `Reduce`/`Duplicate`/`Select`**；把 `GetValue/SetValue` 全部删掉；把"标量段/向量段"各自聚成连续块，减少 S↔V 交替次数。
- **确定性 高**（官方：`GetValue/SetValue` 属 PIPE_S，跨流水必须 `SetFlag/WaitFlag`；AIV 上 PIPE_S 连 PipeBarrier 都不支持 ⇒ 只能是阻塞式锁）；**收益 大**（我们 34% 纯标量 + 15.5% QL 迭代都压在这上面）；**代价 中**（要重写局部算法）。
- 度量：`aiv_scalar_wait_time`、`aiv_scalar_single_time`、`ResourceConflictRatio` 里的 SET_FLAG/WAIT_FLAG 明细。

### P2 · **削指令条数：Counter 模式 + 全局掩码复用 + 大 Repeat 打包 + UB 融合**
- **做什么**：①`SetMaskCount()` 让一条指令吃下整个 tile（官方："减少指令数量和 Scalar 计算量"）；②`isSetMask=false` 全局掩码（官方 720 cycles/180 次）；③把多次小 `Adds` 合成一次带 `repeatTimes` 的调用；④中间结果留 UB 不落 GM（官方 UB fusion，搬运次数 2n → 2）。
- **确定性 高**（全部官方明确、A2 可用）；**收益 中~大**（官方优先级全是"高"，且官方明说"**计算规模较小时掩码固定开销占比较高，优化能显著降低相对开销**"——正是我们）；**代价 低**（改调用方式，不动算法）。
- 度量：`aiv_vec_time / (aiv_total_cycles × 单条拍数)` 反算指令条数；`aiv_scalar_ratio`。

### P3 · **消除 UB bank 冲突**（官方 8× 惩罚）
- **做什么**：查每类语句的 `blk_stride/repeat_stride`；对 8 个 DataBlock 落同一 bank group 的用例，改"连续读跳写"或**给 buffer 多申请 256 B、步长 +1**（官方 144→145 范式）。
- **确定性 高**（官方机制 + 官方 8 拍/1 拍实测对比）；**收益 视情况（最多 8×，实际可能 0）**；**代价 低**（改地址/步长）。
- 度量：`aiv_vec_bankgroup_cflt_ratio`、`aiv_vec_bank_cflt_ratio`、`aiv_vec_total_cflt_ratio`；simulator 热点图的"**UB Bank冲突**"列（A2 支持）。

### P4 · **制造独立语句流填满 64 深 Vector 队列（ILP）**
- **做什么**：n=16 天然有 **16 列/16 行**可并行。把"一条长依赖链"改成"**M 条互不依赖的子链交替发射**"（例如同时处理 4~8 个列，每列一个独立 UB 缓冲），使 Vector 队列里常驻数十条无依赖指令。
- **确定性 中**（官方机制明确："队列里要有数目充足且无依赖的并发指令"；但 **A2 无 Reg/VF/双发编程范式**，只能靠"独立语句流"这一条路，官方没有 A2 上的成功案例数字）；**收益 大**（这是唯一能把"依赖链 17~19 拍"变成"1 拍/条"的手段）；**代价 高**（数据流重排、UB 预算翻倍、n=16 的 16 列 × 64 lane 内存布局要重设计）。
- 度量：`aiv_scalar_vector_stall_time`（Queue full 说明并行度够了但算力不够；反之说明不够）。

### P5 · **砍头开销（把"每语句 cycles"的分母里的固定项先拿掉）**
- **做什么**：①**降 blockdim**（扫 1/4/8/16/20/40，官方："头开销随核数增加"、"减少启动核数并增加单核计算量"）；②**KERNEL_TYPE_AIV_ONLY**（纯 Vector 算子别混启 Cube，否则空转核也吞启动开销）；③**TPipe 移出类**（官方 −17%）；④**TilingData 瘦身**（官方 us 级拷贝）；⑤**删 workspace 冗余**。
- **确定性 高**（全部官方明文，其中 TPipe 有 17% 实测）；**收益 中**（我们可能吃进 5~10 µs）；**代价 低**（改几行）。
- 度量：空 kernel 的 `TaskDuration` 随 blockdim 的曲线；`aiv_scalar_ratio`（TPipe 类优化直接压它）。

### 组合主张
**P0 → P5+P2+P3（便宜确定，先拿 20~35%）→ P1（最高性价比的结构性改动）→ P4（唯一能真正逼近 31 的路径）。**
**只做便宜的（P2/P3/P5）预计 111 → 70~85；加上 P1 约 111 → 50~65；要真正到 31 必须做 P4，且需要接受"UB 预算翻倍 + 数据流重写"。**

---

## §8 未证实 / 查不到清单

1. **"每语句 17.7 ns = 31 cycles"的官方原文与前提：查不到。** 官方文档体系里没有任何"按语句条数"的性能模型；官方模型是按"元素数/算力"与"字节数/带宽"。**该数字不能当官方基准引用。**
2. **单条 Vector 指令的 latency（拍数）：官方无此数字。** 全网（官方站 + 华为云社区 + 可检索的第三方）均未找到 A2/910B 的公开 latency 表或微基准论文（arxiv 上 2026 年的 Ascend 相关工作如 *Ascend-SpMM* 讨论的是 decoupled 架构与访存瓶颈，**没有给单指令延迟数字**）。
3. **RAW/WAR 依赖的等待拍数、"依赖距离"建议值：官方无此数字。** 官方只给机制（队列 in-order、依赖阻碍双发、队列满则 Scalar 阻塞）。
4. **我们 830 条语句实际编译成多少条 ISA 指令：未知（这是 P0 要测的）。** 本文的"3~7 倍放大"是假设，**未观测**。
5. **`SetAtomicAdd`、`GatherMask`、`Select/Compare` 的 cycle 代价：官方无此数字。**
6. **每核头开销的精确模型**：官方只有"满核 20~21 µs"一个点 + 一条曲线图（图未取到数值）；"0.42 µs/核"是本文粗估，**未证实**。
7. **"3.9~4.0 µs 地板"没有任何官方或公开数字支持**，只与"TPipe 数百 ns + TilingData us 级 + 核启动"相容；**它是本组实测值**。
8. **A2 上是否支持 `TimelineDetail` 用于 AscendC 直调 kernel：不支持**（官方限定"仅 PyTorch 单算子 API 场景"）⇒ 我们不包装成 PyTorch 就用不了逐指令上板 timeline，只能用 **simulator**。
9. **`aiv_time` 与真实主频的换算**：官方未声明 `aiv_time` 是否含头开销/是否核内计时；本组用 1.75 GHz 折算 111.5 cycles，**若真实主频是 1.65 GHz 则为 105 cycles**。**建议用 `aiv_total_cycles/aiv_time` 反算后再定口径。**
10. **hiascend.com 全站页面为 JS 动态渲染，`web_fetch` 取不到正文**；本文所用官方原文均来自**同源自动构建镜像 `asc.gitcode.com`（asc-devkit 仓 master，2026-11-03 构建）** 与 `gitcode.com/Ascend/msopprof` master。**若需引用可发布的官方链接，请把本文 URL 换成 hiascend 对应页**（页面标题一致，例如《避免bank冲突（NPU架构版本2201）》《设置合适的核数和算子Kernel函数（Kernel）类型》在 hiascend 的 CANN 8.5.0.alpha002 / 9.0.0 均有同文）。
11. **本组旧笔记的"Vector 指令队列深度 = 32"是 3510（950）的数字，A2 应为 64**（§1.2 已更正）。同理，**A2 上"双发/寄存器轮转/VF"全部不适用**——若其他内部文档基于这两点做过 ILP 推断，需一并复核。

---

## §9 来源清单（URL + 年份 + 性质）

### 官方文档（A = 官方明确写了；全部为 2026 年 master 构建镜像，正文与 hiascend 社区版同源）

| 编号 | 文档 | URL | 年 | 性质 |
|---|---|---|---|---|
| A1 | NPU架构版本2201（**A2/A3 硬件规格、指令队列深度、UB 192K**） | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html | 2026 | 官方 |
| A2 | NPU架构版本3510（950PR/950DT：Vector 32 队列、每拍 256B、Register） | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html | 2026 | 官方 |
| A3 | 基本架构（Scalar 唯一发射、队列满阻塞、ICache/DCache、减少 if/else） | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html | 2026 | 官方 |
| A4 | 术语表（membase/Regbase、Repeat=8 DataBlock=256B、静态Tensor 省 TPipe 数百ns） | https://asc.gitcode.com/guide/technical_appendix/concepts_and_terms/glossary.html | 2026 | 官方 |
| A5 | 避免bank冲突（2201，48 bank/16 group/8 拍惩罚/步长 145） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html | 2026 | 官方 |
| A6 | 避免bank冲突（3510，256K/8 group/2 bank/subbank） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_3510.html | 2026 | 官方 |
| A7 | 选择低延迟指令（ReduceRepeat 2~5×、172 vs 242 拍） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html | 2026 | 官方 |
| A8 | 基于全局掩码复用（每接口 1 cycle、720 cycles、A2 适用、小规模收益高） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/mask_reuse_optimization.html | 2026 | 官方 |
| A9 | Vector算子灵活运用Counter模式（减少指令数与 Scalar） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/vector_counter_mode.html | 2026 | 官方 |
| A10 | 通过UB融合实现连续vector计算（搬运 2n→2） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/ub_fusion_vector_compute.html | 2026 | 官方 |
| A11 | 指令双发优化（双发两条件、执行队列深度 64、RegTensor≤32/MaskReg≤8/AddrReg≤8/UnalignReg≤4、展开范式） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/dual_issue_optimization.html | 2026 | 官方（**950 语境**） |
| A12 | VF循环优化（Hardware Loop、if→`if constexpr`/`for(1)`、AddrReg） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/vf_loop_optimization.html | 2026 | 官方（950） |
| A13 | 开启Double Buffer（Ping/Pong、num=1/2、小数据适得其反） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html | 2026 | 官方 |
| A14 | 避免TPipe在对象内创建和初始化（**281→236 µs，−17%，scalar 21%→17%**） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/avoid_tpipe_init_in_object.html | 2026 | 官方 |
| A15 | 设置合适的核数和算子Kernel类型（头开销 4 来源、随核数增长、AIC:AIV=1:2） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html | 2026 | 官方 |
| A16 | 限制TilingData结构大小（**拷贝 us 级**、8 字节补齐） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/limit_tiling_data_size.html | 2026 | 官方 |
| A17 | 核函数内删除Workspace相关冗余操作 | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/remove_workspace_redundancy.html | 2026 | 官方 |
| A18 | 设置DCI编译选项（**仅 950PR/950DT**） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/dci_compile_option.html | 2026 | 官方 |
| A19 | 优化建议总览表（官方分类与优先级） | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html | 2026 | 官方 |
| A20 | 分析性能数据（**A2 满核头开销 20~21 µs**、四步归因法、11.06 TOPS 例、48 Vector 核） | https://asc.gitcode.com/guide/operator_practice/performance_analysis/analyze_performance_data.html | 2026 | 官方 |
| A21 | 获取性能数据（msopprof、PipeUtilization.csv、trace.json） | https://asc.gitcode.com/guide/operator_practice/performance_analysis/collect_performance_data.html | 2026 | 官方 |
| A22 | Scalar读写数据（**GetValue/SetValue 属 PIPE_S，需 SetFlag/WaitFlag**；DCache 64B line） | https://asc.gitcode.com/guide/technical_appendix/concepts_and_terms/memory_access/scalar_read_write.html | 2026 | 官方 |
| A23 | 核内同步能力概述（**AIV 合法同步组合表；PipeBarrier 不支持 PIPE_S**） | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html | 2026 | 官方 |
| A24 | 如何使用掩码操作API（Normal/Counter、isSetMask） | https://asc.gitcode.com/guide/programming_guide/library_api/basic_api/quick_reference/how_to_use_mask_api.html | 2026 | 官方 |
| A25 | Reg API 产品支持矩阵（**LocalMemBar：A2 不支持**） | https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/sync_control/LocalMemBar.html | 2026 | 官方 |
| A26 | msOpProf 用户指南（`--aic-metrics` 全表；KernelScale/TimelineDetail/Source **A2 支持**；InstrTimeline/PipeTimeline/PcSampling **仅 950**） | https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md | 2026 | 官方 |
| A27 | msopprof 性能数据（**PipeUtilization/ResourceConflictRatio/MemoryUB 字段定义，A2 版**） | https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md | 2026 | 官方 |
| A28 | msopprof simulator 用户指南（**`core*_code_exe.csv` / `core*_instr_exe.csv`**；Overhead 的 cache_time/ccu_time；GPR/UB Bank冲突列；SET_FLAG/WAIT_FLAG；TRACE_START/STOP） | https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md | 2026 | 官方 |
| A29 | GatherMask 产品支持情况（**Atlas A2 √**） | https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/API/ascendcopapi/atlasascendc_api_07_0071.html | 2025 | 官方（hiascend） |
| A30 | SelectWithBytesMask 产品支持情况（Atlas A2 √） | https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/API/ascendcopapi/atlasascendc_api_07_0859.html | 2025 | 官方（hiascend） |

### 社区 / 官方账号转载

| 编号 | 来源 | URL | 年 | 性质 |
|---|---|---|---|---|
| C1 | 华为云社区"昇腾CANN"《Ascend C算子性能优化实用技巧01——流水优化》（`InitBuffer(que,2,N)` 开 DB） | https://bbs.huaweicloud.com/blogs/433234 | 2024 | **官方内容转载，无量化数字** |
| C2 | arxiv *Ascend-SpMM*（2026）——仅证明"公开文献中未给单指令延迟" | http://arxiv.org/abs/2611.01936v1 | 2026 | 学术，**本文仅用于"查不到"的举证** |

### 本组内部交叉参照（非外部来源，仅用于对齐/更正）

- `ref/research/LIT_ASCEND_PERF.md`（前序：Vector 吞吐与 17.7 ns 的对照分析）
- `ref/research/LIT_CN_CONTEST.md`、`W571y_HW_BASELINE_MINED.md`（**其"队列深度 32/16/16"需按 §1.2 更正为 A2=64/16/16**）
- `ref/research/W571_DATAFLOW.md`（DB 在 n=256 上最多 13%）
- `ref/research/W571x_MTE2_OVERHEAD.md`（MTE2 队列 16 的含义）
