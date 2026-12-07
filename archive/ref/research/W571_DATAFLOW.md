# W571 · n=256 特征分解在 Ascend 910B/A2 上的数据搬运与流水优化

> 检索型研究。**只读官方文档与公开开源资料，未实现/修改任何 kernel 源码，未编译，未上板。**
> 标注约定：**事实**＝有 URL 或官方原文可追溯；**【推断】**＝由事实推出的算术/工程结论；**【未证实】**＝检索不到一手来源，或来源可信度不足。
> 目标机型：Atlas A2 / 910B（NPU 架构版本 **2201**），CANN 9.0.0，Ascend C，40 × AIV，UB 可用 188416 B（47104 float）。
> 基准：现状 189 ms，参考最好 1096 µs；现状最大单块开销 ≈ 5.6 M 次 GM 标量读 × 11.8 ns ≈ 66 ms。

---

## 0. 结论摘要（6 行）

1. **瓶颈不是带宽，是"逐元素 GM 标量读"**：官方 2201 架构文档的带宽表只有 L1→L0A/L0B 两行，**单核 GM↔UB 的 B/cycle 从未公布**（仅 [L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html) 以"假设"口吻给出聚合口径 GM≈1.6 TB/s、L2≈7 TB/s）；但本问题的 1 MB 工作集必然常驻 L2，DMA 在数据流层面只占 **µs 级**，66 ms 的 GM 标量读是纯指令级浪费。
2. **把 5.6 M 次 GM 标量读改成"整块 DataCopy 到 UB + UB 标量读"，可把 66 ms 压到 ≈12 ms**（11.8 ns → 2.15 ns，5.5×），追加 DMA 仅 ≈5 µs，几乎免费。
3. **多个核同时读同一段 GM 不是广播、是串行**：官方明确"落在连续 512 B 范围内的并发请求会被串行处理"，核越多越差 —— "冗余读同一面板几乎免费"这个假设**是错的**。
4. **UB bank group 周期是 512 B**：n=256 float 行宽 1024 B 恰是 512 B 的整数倍，**任何按列跨步的向量访问都会 8 个 DataBlock 撞同一 bank group，退化 8 拍**。这极可能是"依赖式向量语句 17.7 ns"被放大的隐藏原因，也是 123 ms 余项里最值得先打的一枪。
5. **Double Buffer 在 n=256 上最多只值 ~13%**：每 pass 的 DMA(≈0.47 µs) 已远小于计算(≈1.8 µs)，`num=2` 就 100% 藏住 DMA，更深缓冲没有意义（且 AIV 的 MTE2 队列深度只有 16）。
6. **数据流最优形态**：先把每个矩阵转置成列主序副本（一次性 2 MB 流量），此后每核持有一块 **8 KB 连续 slab**，一次 `DataCopy` 进、一次出，全程无对齐损失、无 bank 冲突、无同地址串行；**总墙钟 ≈ 4 µs + P × 1.8 µs**，P 是算法 pass 数 —— 即使 P=600 也只有 1096 µs，数据搬运有 ~170× 余量。

---

## 1. GM ↔ UB 带宽：单核、多核、固定开销、256 KB 要多久

### 1.1 事实（带来源）

**(a) 官方从不给 GM↔UB 的绝对带宽。** 2201 架构规格里"不同数据通路的带宽"表**只有两行**，都是 L1→L0：

| 源 | 目的 | 流水 | 带宽 (Bytes/cycle) |
|---|---|---|---|
| L1 Buffer | L0A Buffer | PIPE_MTE1 | 256 |
| L1 Buffer | L0B Buffer | PIPE_MTE1 | 128 |

来源：[NPU架构版本2201 · 存储单元 · 不同数据通路的带宽](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)。**MTE2（GM→UB）/ MTE3（UB→GM）不在表内。**

**(b) 官方只给相对口径，且给的是"多大算大"：**
- 「单次搬运数据长度 **16 KB 以上**时，通常能较好地发挥出带宽的最佳性能」——[尽量一次搬运较大的数据块](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html)（优先级：高）。原文另注「测试数据与处理器型号及 HBM 频率相关」。
- 「从 GM 向 Local Memory 搬运数据时，保证 GM 地址 **512 B 对齐**可以最有效的发挥出带宽的效率……带宽差距最大的情况，**32 B 对齐场景只能达到 512 B 对齐场景的 70%**」，且明确「该性能优化手段适用于 …… **Atlas A2 系列产品**」——[GM地址尽量512B对齐](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.html)。同一结论在官方技术文章 [Ascend C算子性能优化实用技巧03——搬运优化](https://www.hiascend.com/developer/techArticles/20240906-1) 中重复出现，并注明「仅针对 Atlas A2 训练系列产品/Atlas 800I A2 推理产品生效」。
- 官方技术文章同一篇还给了"用 for 循环 vs 用 `DataCopyParams` 一次搬完"的对照：16 行 × 每行取 2 KB，循环版每次搬 2 KB，参数版一次搬 **32 KB**，并明说「二者效率差距极大」。

**(b') 官方唯一一次给出 GM / L2 的绝对带宽量级**（以"假设"口吻，但数值与实测 d2d 完全吻合）：
> 「假设，AI处理器的 L2 Cache 大小为 192MB，**L2 Cache 读写混合带宽约为 7 TB/s**，而 **GM 的带宽约为 1.6 TB/s**，两者之间存在较大差距。搬入或搬出相同数据量的情况下，访问 L2 Cache 读写数据比 GM 更快。」

来源：[L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html)（优先级：高）。
→ 这是**全芯片聚合口径**（多核共享），不是单核口径。**交叉验证**：910B3 `ascend-dmi --bw -t d2d` 实测 **1538 GB/s**，与 1.6 TB/s 吻合；`L2/GM ≈ 4.4×`，与官方"L2 带宽相比 GM 有数倍提升"的定性一致。**单核 MTE2 仍只有 109 GB/s 量级（见 (d)），说明真正的瓶颈在单核 MTE2 通路，而不是 L2/HBM。**

**(c) 指令队列深度（官方，2201）：**

| 指令序列 | AIC 核内队列深度 | **AIV 核内队列深度** |
|---|---|---|
| Vector | 0 | **64** |
| Cube | 16 | 0 |
| MTE1 | 32 | **0** |
| MTE2 | 32 | **16** |
| MTE3 | 32 | **16** |
| FixPipe | 32 | 0 |

来源同上（[npu_arch_2201 · 指令队列深度](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)）。
→ 两条硬约束：**AIV 侧 MTE2 最多 16 个在飞请求**（缓冲深度 >16 无意义）；**AIV 的 MTE1 深度为 0**，即 AIV 没有 L1→L0 通路，**"把矩阵常驻 L1 当暂存"对 AIV 不成立**（[较小矩阵长驻L1 Buffer](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/small_matrix_l1_buffer.html) 讲的是 Cube 侧 TPosition A1/A2/B1/B2）。

**(d) 第三方实测（910B4 / CANN 8.5.0，GitCode Notebook 实机）：**

| 项 | 实测值 | 说明 |
|---|---|---|
| 单核 GM→UB 有效带宽 | **109 GB/s** | Case5：384 KB / 3.611 µs |
| 小数据量 MTE2 时间 | **≈1.72 µs（288 B）** | 与数据量几乎无关，判为启动/排空开销主导 |
| HBM d2d 带宽（910B3） | **1538 GB/s** | `ascend-dmi --bw -t d2d` |

来源：[Ascend 910B 硬件性能模型与延迟参考](https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B%E7%A1%AC%E4%BB%B6%E6%80%A7%E8%83%BD%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BB%B6%E8%BF%9F%E5%8F%82%E8%80%83.md)（第三方团队自测，非官方）。910B3 HBM 实测 ≈1.54 TB/s 另见 [AI-fundamentals · 昇腾硬件架构](https://github.com/ForceInjection/AI-fundamentals/blob/main/02_npu_programming/02_ascend_architecture/01_davinci_architecture.md)（`ascend-dmi --bw -t d2d` 1538 GB/s）。
**注意**：该文档把 910B 的 UB 写成 256 KB，与官方 2201 文档的 192 KB 冲突，说明它混用了 950 系规格 —— 其**实测数字**可用，**规格表**不可用。

### 1.2 对 n=256 的含义（算术）

一个 256×256 float 矩阵 = 65536 × 4 B = **262144 B = 256 KB**。

用上面两个实测点做两点线性拟合 `t = a + b·bytes`：
- 点1：288 B → 1.72 µs；点2：393216 B → 3.611 µs
- `b = (3.611−1.72)/(393216−288) = 4.8126e−6 µs/B` ⇒ 等效流式带宽 **≈207.8 GB/s**
- `a ≈ 1.72 µs`（与数据量无关的固定项）

于是 **t(µs) ≈ 1.72 + bytes / 207800**：

| 单次搬运量 | 拟合耗时 | 备注 |
|---|---|---|
| 32 B（1 DataBlock） | 1.72 µs | 纯开销，带宽项 0.0002 µs |
| 1 KB | 1.72 µs | 纯开销 |
| **8 KB** | **1.76 µs** | 固定项仍占 97.6% |
| 32 KB | 1.88 µs | 固定项占 91% |
| **256 KB（一个矩阵）** | **2.98 µs** | 固定项占 58% |

- **「搬运 256 KB 要多少 µs」的答案：单核带宽受限口径 ≈2.4 µs（256 KB ÷ 109 GB/s），两点拟合口径 ≈3.0 µs。** 取 **2.4–3.0 µs**。
- **多核并发总带宽**：三层天花板逐级收紧 ——
  ① 单核 MTE2 请求侧：40 × 109 GB/s = **4.36 TB/s**；
  ② L2 聚合（官方 ≈7 TB/s）：40 核各搬 256 KB（共 10 MB）最少 **1.4 µs**；
  ③ GM 聚合（官方 ≈1.6 TB/s）：全 miss 时最少 **6.5 µs**。
  **本问题工作集 1 MB 必然常驻 L2 ⇒ 实际受 ① 约束，即 40 核并行搬 10 MB 约 2.3 µs（10 MB ÷ 4.36 TB/s）**。这也说明：**优化单核 MTE2 效率（对齐、块大小、避免同地址串行）比担心总带宽重要得多。**
- **DMA 固定开销**：官方**没有**给"每发起一次 DataCopy 多少 ns/cycle"。第三方 op 级实测的 1.72 µs 是**算子级 MTE2 分项**（含流水排空），**不能直接当作单条 DataCopy 的固定开销** —— 若真是每条 1.72 µs，一核发 32 条就要 55 µs，与"16 KB 以上能跑满带宽"的官方口径矛盾。**【未证实】每条 DataCopy 的固定开销**，量级推断在 **几十 ns ~ 数百 ns**（依据：MTE2 队列深度 16，若单条开销是 µs 级则队列永远排不满）。这是待实测清单第 1、4 项。

### 1.3 动作项

- **A1-1**：任何 GM↔UB 搬运都按 **≥16 KB 单次**设计（官方硬口径）。n=256 里最小搬运单元取 **8 KB 是最低可接受值**，能取 32 KB 就不要取 8 KB —— 但注意 1.2 的拟合说明：**8 KB 时固定项占 97.6%**，所以真正要优化的是"**每条 DataCopy 的固定开销**"，不是"每次搬多大"。
- **A1-2**：GM 侧起点必须 **512 B 对齐**（不是 32 B）。n=256 一个矩阵 256 KB 天然 512 B 对齐；**但按列切 8 float（32 B）为一块时，第 k 块的偏移 = k×32 B，只有偶数 k 才 512 B 对齐** —— 这直接决定了 §6 要选"先转置"而不是"直接按列切"。
- **A1-3**：不要用 for 循环逐行 `DataCopy`，用 `DataCopyParams` 一次搬完（官方优先级：高）。n=256 取一个面板时 `blockCount` 可到 4095，足够一次覆盖 256 行。
- **A1-4**：缓冲深度上限按 **16**（AIV MTE2/MTE3 队列深度）设计，超过 16 深度纯属浪费 UB。

---

## 2. L2 行为：容量、带宽、多核同地址、写回一致性

### 2.1 事实（带来源）

**(a) Cache 规格（官方，NPU 架构版本 2201 = Atlas A2/A3）：**

| 存储单元 | 位置 | 一致性 | Cache Line | 容量 |
|---|---|---|---|---|
| L2 Cache | 核外共享 | 多核共享，**不考虑核间副本不一致** | **512 B** | **192 MB** |
| AIC ICache | Scalar 取指 | 只读 | 128 B | 32 KB |
| AIV ICache | Scalar 取指 | 只读 | 128 B | **16 KB** |
| AIC DCache | Scalar 数据 | 每核独立，**需考虑不一致** | 64 B | 16 KB |
| AIV DCache | Scalar 数据 | 每核独立，**需考虑不一致** | 64 B | **32 KB** |

来源：[缓存一致性 · NPU架构版本2201 Cache单元信息](https://asc.gitcode.com/guide/programming_guide/advanced_programming/memory_model/cache_coherence.html)。
（192 MB 这个数值在官方文档中**出现两处**——本页的 Cache 单元表，以及 [L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html) 的场景假设；但对单 die 仍明显偏大，疑为整机/多 die 口径，故保留【未证实】标记。**本问题工作集只有 1 MB，32 MB 还是 192 MB 都不影响结论**。）
同一份 [L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html) 还给出 **L2 读写混合带宽 ≈7 TB/s vs GM ≈1.6 TB/s（≈4.4×）**，这正是官方"L2 带宽有数倍提升"那句话的具体倍数。

**(b) 走不走 L2：** 「所有通过搬运单元读写 GM 的数据都缺省被缓存在 L2 Cache」；「MTE2：GM→UB，基于 Cache Line 大小搬运性能更优」——[基本架构](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html)。L2 访问流程与替换写回见 [设置合理的L2 CacheMode](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_mode_config.html)：「当数据访问总量超出 L2 Cache 容量时……替换过程中旧数据需要先写回 GM（此过程中会占用 GM 带宽）」。

**(c) 多核读同一段 GM —— 没有广播，只有串行（关键）：**
> 「MTE2、MTE3、Scalar 等单元访问 Global Memory 数据时，其地址请求会按照 **512 字节粒度**对齐后进行处理。当同时访问 Global Memory 的数据，且地址处于**连续的 512 字节范围内**时，由于数据一致性的原因，**多个请求会被串行处理**，进而影响数据搬运效率。……**同地址访问的影响受同时访问的核数影响，同地址访问的核数越多时，串行导致的性能劣化越严重。**」

来源：[避免同地址访问](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html)（优先级：高；适用于 Atlas A2/A3/950）。官方给的解法是**调整数据访问顺序**：每个核按 `(mBlockIdx + blockIdx) % numBlocks` 轮转，避免同一时刻访问同一 GM 段。该文样例即 48 核、Atlas A2/A3。

**(d) 写回后再读是否需要 DCCI：**
> 「DMA 搬运单元读写 GM，数据通过 DataCopy 等接口在 UB 等 Local Memory 和 GM 间交互，**没有 Cache 一致性问题**。」

来源：[DataCacheCleanAndInvalid](https://asc.gitcode.com/api/SIMD-API/basic_api/cache_control/DataCacheCleanAndInvalid.html)。同一页给出 DCCI 的两种模式：`SINGLE_CACHE_LINE`（只刷传入地址所在的 64 B Cache Line；**地址非 64 B 对齐时只会刷到 64 B 对齐为止，需要再调一次**）与 `ENTIRE_DATA_CACHE`（刷整个 DCache，**"耗时较大，性能敏感的场景慎用"**）。**官方未给 DCCI 的 cycle 数 ⇒【未证实】代价**。
DCCI 的正确使用场景只有两个（[system_cache_overview](https://asc.gitcode.com/api/SIMD-API/basic_api/cache_control/system_cache_overview.html)）：① Scalar 读 GM 而该数据可能被别的核改过；② Scalar 写 GM 希望立刻写出。另有 `ReadGmBypassDCache`/`WriteGmBypassDCache` 可绕开 DCache 直接按操作数大小读写 GM，专治"多核写同一条 Cache Line 被 64 B 粒度随机覆盖"。

### 2.2 对 n=256 的含义

1. **工作集 1 MB（4 × 256 KB）≪ L2，首次触碰后永不回 HBM。** 所以"GM↔UB 带宽"在本问题里实际是"L2↔UB 带宽"，§1 的 109 GB/s 单核数字是**保守下界**（那是含 HBM miss 的 384 KB 场景）。
2. **"40 个核各读一遍完整面板，靠 L2 广播"是错的。** 40 核读同一矩阵、且**同一时刻读到同一 512 B 窗口**时，请求被串行。n=256 一个矩阵只有 256 KB = 512 个 512 B 窗口；40 核若同步推进，每次都有 40 个请求挤在同一个窗口 → 串行度 40。**【推断】** 这正是"参考最好 1096 µs"与"我们 189 ms"之间可能存在的一部分差距来源。

   > ### ⚠️ r10 更正（W3 报告）：上面这条【推断】说得**太重了**，而且原文里用它外推出的数字是错的
   > **官方 48 核同址实测**（`W571y_ALLREDUCE.md` §4）：同序读 **474.717 µs（聚合 636 GB/s）**、
   > 错序轮转 **307.38 µs（聚合 983 GB/s）**，总流量 302 MB
   > ⇒ **同址串行的实际代价只有 1.54×（474.7 / 307.4），不是数量级灾难。**
   > 更关键：**40 核共读 160 KB 的真实代价是 6.7~10.3 µs，不是 180 µs（差 17~27 倍）。**
   > **错在哪**：用 **35.6 GB/s**（这是**单核单条 `DataCopy` 的饱和带宽**）去乘 40 核当聚合带宽。
   > **聚合带宽实测是 636~983 GB/s**（≈18~28× 于单核）。
   > ⇒ **结论方向不变（仍然应该错峰、按 `blockIdx` 轮转），但"同址读是主要瓶颈"这个归因不成立**，
   > 我们慢 183× 的主因是**逐元素 GM 标量读**（§1），不是同址串行。
3. **按列切 slab 时同地址冲突更严重**：若 32 核各取 8 列（32 B），同一行的 16 个 slab 全部落在**同一条 512 B Cache Line** 里 → 16 核串行。**这是 n=256 最隐蔽的坑。**
4. **写回后再读，DataCopy 路径不需要 DCCI。** 现在的"40 个 AIV 往 GM 写 1 然后轮询 GM 直到全为 1"（见内部 `EIGH_N256_DESIGN.md` §互斥）是**纯 Scalar 路径**，每轮轮询都要过 DCache，且 AIV DCache 只有 **32 KB**、Cache Line 64 B —— 40 核轮询同一行 = 同一条 64 B Cache Line 的 40 份独立副本 + 一致性问题。代价按 11.8 ns/次 GM 标量读外推是 **1–3 µs/次**，并且**这才是真正需要 DCCI 的地方**。

### 2.3 动作项

- **A2-1**：**禁止"所有核同步读同一面板"**。改为按 `blockIdx` 轮转起始行（官方正例写法：`curBlock = groupStart + (i + blockIdx) % numBlocks`）。
- **A2-2**：**优先让各核读不相交的 GM 区间**（数据并行切分），从根上消灭同地址；只有算法确实需要全量副本时才用轮转错峰。
- **A2-3**：**删掉 GM 轮询屏障**，改用官方核间同步 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 模式 1（AIV↔AIV）。硬约束（官方 2201 页原文）：必须成对、`flagId` 相同、**同一 flagId 计数器最多设置 15 次**、不允许连续设置同一 flagId。这样 DCCI 和 DCache 抖动一起消失。
- **A2-4**：若某矩阵确实只被访问 1 次，用 `SetL2CacheHint(CACHE_MODE_DISABLE)` 让它别占 L2；但本问题**恰恰相反**——4 个矩阵应全部保持默认（进 L2），让 21+ 次重复访问都命中。

---

## 3. 流水重叠：四条流水、Double Buffer 深度、需要多深

### 3.1 事实（带来源）

**(a) 流水划分：** Vector（V）、Cube（M）、Scalar（S）、MTE1/MTE2/MTE3。「不同指令队列之间可以并行执行」，队列内顺序执行；依赖用 `PipeBarrier`（队列内）或 `SetFlag/WaitFlag`（队列间）约束——[基本架构](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html)。

**(b) Double Buffer 的收益模型（官方原文）：**
> 「假设 CopyIn、Compute、CopyOut 三个阶段的耗时均为 t，则 Vector 的利用率仅为**三分之一**」；开 Ping/Pong 后 t2 时刻「MTE2 将数据块 2 搬入 Ping，Vector 使用 Pong 计算数据块 1，MTE3 同时从 Ping 搬出数据块 0 的结果」。

来源：[开启Double Buffer](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html)（优先级：中）。同一页明确**收益不是必然**：
> 「当数据搬运时间较短，而 Vector 计算时间较长时，由于数据搬运在整个计算过程中的时间占比较低，Double Buffer 机制带来的性能收益会偏小。」
> 「当原始数据较小且 Vector 可以一次性完成所有数据量的计算时，无法形成跨数据块的流水重叠，额外的缓冲区和同步处理可能使效果适得其反。」

实现方式：`InitBuffer(queue, num, size)`，`num=1` 不开启，`num=2` 开启 Ping/Pong。

**(c) 同步语义：** `EnQue/DeQue` → 底层发射 `Set`/`Wait` 保证 RAW；`AllocTensor/FreeTensor` → 保证 WAR。见 [TPipe-TQue编程原理](https://asc.gitcode.com/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_principles.html)。

**(d) 深度上限：** AIV MTE2 队列 16、MTE3 队列 16（§1.1c）。

### 3.2 对 n=256 的含义（把深度算出来）

设每核每 pass 处理一块 **8 KB slab**（256 行 × 8 float）：

| 量 | 算式 | 结果 |
|---|---|---|
| 该 slab 的元素数 | 256 × 8 | 2048 float |
| 向量语句数（64 lane/条） | 2048 / 64 | **32 条** |
| 计算耗时（依赖式口径） | 32 × 17.7 ns | **566 ns** |
| DMA 耗时（载入 8 KB） | 8192 B ÷ 207800 B/µs | **39 ns** |
| DMA 耗时（载入+回写 16 KB） | 16384 ÷ 207800 | **79 ns** |
| `t_dma / t_compute` | 79 / 566 | **0.14** |
| 需要的缓冲深度 | `ceil(0.14) + 1` | **2** |

**结论：`num=2`（Ping/Pong）就够了，DMA 100% 被藏住。** 更深的缓冲没有收益，因为 AIV MTE2 队列深度只有 16 且 DMA 只占计算时间的 14%。
**Double Buffer 的理论收益上限** = `(566+79)/566 = 1.14×`，即 **最多 13%**。这与官方"搬运占比低时收益偏小"的警告完全吻合。

**反过来算"把 DMA 完全藏进计算需要多深的缓冲"**（一般式）：
> `D = ceil(t_dma / t_compute) + 1`
> 当前 n=256 形态：`D = ceil(0.14) + 1 = 2`。
> 只有当单核单 pass 的 slab 大到 `t_dma ≈ t_compute` 时（即 slab ≈ 566 ns × 207800 B/µs ≈ 118 KB），才需要 `D = 2`；slab 再大就切不动了（UB 只有 184 KB）。
> 换句话说：**在 n=256 上，缓冲深度从来不是杠杆**。

**关于"依赖式向量语句 17.7 ns"：** 17.7 ns 若按 1.8 GHz 折算 ≈ 32 cycle，与"一条依赖链上的向量指令延迟"量级相符（**【推断】**，官方未给 cycle→ns 换算）。官方唯一给的 cycle 级对照在 [选择低延迟指令](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html)：同一归约，二分累加 172 cycle vs `ReduceRepeat` 242 cycle（float，shape=30000）；另一组 256 元素的三种归约方案 13 µs / 13.94 µs / **8.44 µs**（循环 100 次）。→ **指令选择本身能带来 1.4–1.65× 差异**，这是比 Double Buffer 大得多的杠杆。

### 3.3 动作项

- **A3-1**：`InitBuffer(..., 2, size)` 开 Ping/Pong 即可，**不要花时间做 4/8 深度**。收益上限 13%。
- **A3-2**：真正该做的是**把"依赖式"语句变成"独立式"**：把 32 条语句拆成 2–4 条互不依赖的链（不同 slab / 不同列），让 V 队列的 64 深度发挥作用 —— 这一条能拿到接近 `17.7 ns → 发射间隔` 的收益，远大于 13%。
- **A3-3**：归约/点积按官方建议用 **`ReduceDataBlock` + `ReduceRepeat` 组合**，不要用 `ReduceSum` 高阶接口（官方：数据量大时"二分累加 > ReduceRepeat 单指令 > ReduceSum 接口"）。
- **A3-4**：每 pass 的 `EnQue/DeQue` 对数是主要同步开销源；把 pass 内的多次小搬运合并成 1 次 `DataCopy` + 1 次 `DeQue`。

---

## 4. 消除 GM 标量读的量化收益：66 ms 能降到多少

### 4.1 事实与账

已知（内部实测，本任务给定）：GM 标量读 **11.8 ns/次**；UB 标量读 **2.15–2.70 ns/次**；依赖式向量语句 **17.7 ns/条**；现状 **5,605,852 次** GM 标量读。
校验：`5,605,852 × 11.8 ns = 66.15 ms` ✓（与"≈66 ms、占 189 ms 三分之一"一致）。

**关键结构观察【推断】**：`5,605,852 / 4 阵 / 65536 = 21.4`，即**每个元素平均被从 GM 读了 21.4 次**。这说明代码不是"读一遍算完"，而是**在 21+ 个 pass 里反复逐元素回 GM 取数**。这决定了改造的形态：不是"少读几次"，而是"**一个 pass 只把该 pass 需要的整块搬进 UB 一次**"。

**T1 —— 只换读源（保底方案，算法不动）**

| 项 | 算式 | 结果 |
|---|---|---|
| 现状 | 5,605,852 × 11.8 ns | **66.15 ms** |
| 改成 UB 标量读（快口径） | 5,605,852 × 2.15 ns | **12.05 ms** |
| 改成 UB 标量读（慢口径） | 5,605,852 × 2.70 ns | **15.14 ms** |
| **净收益** | 66.15 − 12.05 | **省 54.1 ms（5.5×）** |
| 追加 DMA 流量 | 21.4 pass × 256 KB × 4 阵 | 21.9 MB |
| 追加 DMA 时间（40 核均摊） | 21.9 MB / 40 = 0.55 MB/核 ÷ 109 GB/s | **≈5.0 µs** |

→ **T1 答案：66 ms → ≈12 ms（12.05–15.14 ms），追加 DMA 只花 ≈5 µs，可忽略。**
（即使按 §1.2 的悲观拟合 `1.72 µs/条`，只要把 21.4 次搬运合并成 ~22 条 DataCopy，也只要 ≈38 µs，仍是噪声级。）

**T2 —— 再向量化（理论上限）**

| 项 | 算式 | 结果 |
|---|---|---|
| 等价的 64-lane 向量语句数 | 5,605,852 / 64 | 87,591 条 |
| 40 核均摊 | 87,591 / 40 | 2,190 条/核 |
| 时间（依赖式口径，保守） | 2,190 × 17.7 ns | **38.8 µs** |

→ **T2 答案：≈0.04 ms**。但**这是上限**：点积、归约、pivot 搜索并非全部可向量化。

**T3 —— 折中（可落地预期）**：假设 70% 的标量读可向量化：

| 项 | 算式 | 结果 |
|---|---|---|
| 剩余标量读 | 30% × 5,605,852 × 2.15 ns | 3.62 ms |
| 向量化部分 | 38.8 µs × 0.7 | 0.03 ms |
| **合计** | | **≈3.6 ms** |

### 4.2 对 n=256 的含义

- **66 ms → 12 ms 是"机械可完成"的收益，不依赖任何算法洞察**（只是把 `GetValue(GlobalTensor)` 换成"先 `DataCopy` 到 UB，再 `GetValue(LocalTensor)`"）。
- **66 ms → 3.6 ms** 是加上向量化后的现实预期；**66 ms → 0.04 ms** 是上限。
- 三项叠加后：189 ms − 66 ms = 123 ms 余项，若其中"依赖式向量语句"占大头（`123 ms / 17.7 ns = 6.95 M 条`），**再叠加 §5 的 bank 冲突修复（潜在 8×）与 §3 的独立化（潜在数倍）**，进入 1 ms 量级在算术上是通的。

### 4.3 动作项

- **A4-1**：全局搜索 `GlobalTensor` 上的 `GetValue`/`SetValue`，**逐个改为 UB 版**。这是最高性价比的单点改造（66 ms → 12 ms）。
- **A4-2**：把"每元素一读"重构成"**每 pass 一块**"：一个 pass 内只 `DataCopy` 一次（该 pass 需要的整块），循环体内不再碰 GM。
- **A4-3**：`SetValue` 写 GM 同样要改：改为写 UB，pass 末 `DataCopy` 回写（顺带消灭 DCCI 需求，见 A2-3）。
- **A4-4**：优先向量化"点积/范数/列内归约"这类规整模式（占标量读的大头），pivot 搜索这类分支逻辑保留标量但改成 UB 读。

---

## 5. 官方性能优化指南逐条摘录 × n=256 映射

总目录来源：[SIMD算子性能优化](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/simd_operator_optimization.html) / [优化建议总览表](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html)。下表只摘**适用于"大矩阵分块计算"**的条目。

### 5.1 搬运 / 内存访问

| # | 官方条目（优先级） | 官方要点原文 | n=256 怎么用 |
|---|---|---|---|
| 1 | [尽量一次搬运较大的数据块](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html)（**高**） | 「单次搬运数据长度 **16 KB 以上**时，通常能较好地发挥出带宽的最佳性能」 | 一个 8 列 slab 只有 8 KB，**踩在门槛下**。要么把 slab 加宽到 32 KB（32 列 × 256 行），要么接受固定开销占比高 |
| 2 | [GM地址尽量512B对齐](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.html)（**高**，仅 A2/800I A2） | 「32 B 对齐场景只能达到 512 B 对齐场景的 **70%**」 | 列 slab 的起点 `k×32 B` **只有偶数 k 才 512 B 对齐** ⇒ 直接按列切必踩 70%。**这是选"先转置"的决定性理由** |
| 3 | [高效的使用搬运API](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html)（**高**） | 「尽可能通过配置搬运控制参数实现连续搬运或固定间隔搬运，**避免使用 for 循环，二者效率差距极大**」；示例 2 KB×16 次 → 一次 32 KB | 面板搬运一律用 `DataCopyParams`，`blockCount=行数`、`blockLen=列宽/8`、`srcGap=行宽/32 − blockLen` |
| 4 | [避免同地址访问](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html)（**高**） | 「连续的 512 字节范围内……多个请求会被**串行处理**……核数越多劣化越严重」 | §2 已详述。40 核必须错峰或切不相交区间 |
| 5 | [设置合理的L2 CacheMode](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_mode_config.html)（**高**） | 只访问一次的数据设 `CACHE_MODE_DISABLE`；「L2 Cache 的带宽相比 GM 的带宽有数倍的提升」 | 4 个矩阵要**重复读 21+ 次** ⇒ 全部保持默认（进 L2），**不要** disable。转置产生的临时副本若只读一次可 disable |
| 6 | [L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html)（**高**） | 「当输入和输出数据的数据量**超过 L2 Cache 大小**时，Tiling 中开启 L2 Cache 切分策略」；循环层级从 `Round -> Whole Data` 改为 **`L2 Batch -> Round`**；并给出「L2 Cache ≈7 TB/s，GM ≈1.6 TB/s」 | **本问题明确不需要**：适用条件是"算子总数据量超过 L2 有效阈值"，而 4 阵仅 1 MB。反而要保证**循环层级是 `Pass -> 4 阵` 而不是 `阵 -> 全部 Pass`**——但 1 MB 无论哪种层级都留在 L2，故无收益。**这是一条"确认不用做"的条目** |
| 7 | [避免UB的bank冲突（2201）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)（**高**） | 见 §5.2 | 见 §5.2，**本任务最高价值条目** |
| 8 | [非连续搬运场景减少搬运次数](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_non_contiguous_transfer.html)（中） | Loop 模式 / 多维 `DataCopy` 减少指令条数 | ⚠️ 该页明确「适用于 Ascend 950PR&950DT 系列产品」，**A2 不适用**，不要在 910B 上照抄 `LoopModeParams` |
| 9 | [纯搬运类算子VECIN和VECOUT建议复用](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/vecin_vecout_reuse.html) | 原地算子可复用同一块 UB | 若某 pass 是"读 slab → 原地改写 → 写回"，VECIN/VECOUT 用同一块，省一半 UB |

### 5.2 UB bank 冲突（2201）—— 本任务最高价值发现

**官方结构（原文）**：
> 「UB 总大小为 **192 K**，划分为 **48 个 bank**。每个 bank 由 **128 行**组成，每行长度为 **32 B**。这 48 个 bank 进一步组织为 **16 个 bank group**，每个 bank group 包含 3 个 bank。」
> 「Vector 计算单元**每拍能够从每个 bank group 中读取或写入一行数据**。」
> 校验：48 × 128 × 32 B = 196608 B = 192 KB ✓

**官方给出的退化实证**（`blk_stride` 单位为 DataBlock = 32 B）：

| 官方示例 | dst 地址 | blk_stride | 结论 |
|---|---|---|---|
| 写写冲突 例1 | 0x1FE00 | **16**（=512 B） | 「8 个 DataBlock 均在一个 bank group 下，故全部冲突，**8 拍**完成一个 Repeat 的写入」 |
| 写写冲突 例2 | 0x1FE00 | **8**（=256 B） | 「block0 和 block2 在一个 bank group，存在冲突，**4 拍**」 |
| 读读冲突 例1 | 0x1FE00 | **16** | 「全部冲突，**8 拍**」 |
| 读读冲突 例2 | 0x1FE00 | **8** | 「**4 拍**」 |

→ **反推 bank group 周期 = 512 B**【推断，与上表三行完全自洽】：`bank_group = (addr / 32 B) mod 16`。
- 连续 32 B 跨步 → 8 个 block 落在 8 个不同 group → **1 拍**；
- 256 B 跨步 → 2 个 group 交替 → **4 拍**；
- **512 B 及 512 B 的整数倍跨步 → 全部同 group → 8 拍**。

**n=256 的致命命中【推断】**：float 矩阵行宽 = 256 × 4 B = **1024 B = 2 × 512 B**，行跨步 = **32 DataBlock**。`32 mod 16 = 0` ⇒ **按列访问行主序矩阵时，一个 Repeat 的 8 个 DataBlock 全落在同一 bank group，退化 8 拍**。这与官方 `blk_stride=16` 的反例是同一类失效。

**官方给的两个解法（可直接照抄）**：
1. **优化计算逻辑**：把「跳读，连续写」改成「连续读，跳写」。官方 transpose 样例：原实现 `dstBlkStride=1, srcBlkStride=16` → 改成 `dstBlkStride=8, srcBlkStride=1`。
2. **优化地址分配**：**多申请一块 padding，把步长 +1**。官方原文：「为 NZ 矩阵多申请 **256 字节**（即多申请一行 UB 内存空间），Copy 时步长 **145**……避免 Copy 搬运时 8 个 Datablock 同时写一个 bank group，**单条 Copy 在一拍内完成**」。

**套到 n=256**：行宽从 32 DataBlock 改成 **33 DataBlock**（每行加 8 个 float = 32 B padding），`33 mod 16 = 1` ⇒ 相邻 block 前进 1 个 bank group ⇒ 8 个 block 落在 8 个不同 group ⇒ **8 拍 → 1 拍**。
UB 代价：256 行 × 264 float × 4 B = 270336 B > 188416 B（装不下整阵），但一个 **176 行面板** = 185856 B ✓ 可装。
配套：官方提供了 `examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub` 与 `bank_conflict_nd2nz` 两个样例；用 msopprof 的 `ResourceConflictRatio.csv` 验证（[性能调优](https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html)：「UB 上的 bank group、bank conflict 和资源冲突率在所有指令中的占比」）。

### 5.3 搬运接口参数单位（最容易写错的地方，逐字摘官方表）

**`DataCopyParams`（GM↔UB 高维切分搬运）** —— 来源 [DataCopy（GM与UB高维切分数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html)：

| 字段 | 类型 | 取值范围 | **单位** | 语义 |
|---|---|---|---|---|
| `blockCount` | uint16_t | [0, 4095] | 个 | 搬运的数据块个数，默认 1 |
| `blockLen` | uint16_t | [0, 65535] | **DataBlock（32 B）** | 每个数据块长度 |
| `srcGap` | uint16_t | [0, 65535] | **DataBlock（32 B）** | 前一块**结束地址**与后一块**起始地址**之差 |
| `dstGap` | uint16_t | [0, 65535] | **DataBlock（32 B）** | 同上（目的侧） |

- `blockCount = 1` 时 `srcGap`/`dstGap` 无意义，置 0。
- 官方陷阱：**`blockCount`、`blockLen` 任一为 0 时接口被视为 NOP（空操作）**，且该规则对 A2/A3/950 生效 —— **静默什么都不做**，不报错。
- 地址约束：UB 侧 32 B 对齐；GM 侧按**数据类型字节数**对齐。
- 目的地址重叠的连续多条 DataCopy 之间需 `PipeBarrier`（UB 重叠 → MTE2 屏障；GM 重叠 → MTE3 屏障）。

**`DataCopyExtParams`（`DataCopyPad`）** —— 来源 [DataCopyPad（GMToUB非对齐数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html)。**A2/A3 用表 4，与 950 的表 3 不同，注意别抄错**：

| 字段 | 类型 | 取值范围（A2/A3） | **单位（A2/A3）** | 语义 |
|---|---|---|---|---|
| `blockCount` | uint16_t | [0, 4095] | 个 | 数据块个数 |
| `blockLen` | uint32_t | [0, 2²¹−1] | **1 B（字节）** | 每块长度，**必须是 sizeof(T) 的整数倍** |
| `srcStride` | int64_t | 见原文 | **1 B（字节）** | 前块结束到后块起始之差；**可取负**，`srcStride = −blockLen` 表示重复搬第一块 |
| `dstStride` | int64_t | [0, 65535] | **dataBlock（32 B）** | 目的侧间隔 |
| `rsv` | — | 置 0 | — | 预留 |

> **单位不对称是本接口最大的坑：`srcStride` 以字节计，`dstStride` 以 32 B 计，`blockLen` 以字节计。** 三者混用是最常见的越界来源。
> 另有 `DataCopyPadExtParams`：`isPad`、`leftPadding`、`rightPadding`、`paddingValue`；或用 `SetPadValue` 在外部设填充值（此时 `isPad=false`）。

**`DataCopy`（连续搬运）** —— 来源 [DataCopy（GM与UB连续数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_continuous.html)：
> 「`count * sizeof(T)` 需要 32 字节对齐，**若未对齐，搬运量会向下取整到 32 字节对齐**。」

→ 与"向量写目标非对齐会**静默上移**到下一个 32 B 边界"是**两个不同机制**（一个是长度向下取整，一个是地址上移），二者都不报错。n=256 里 `count=2048`（8 KB）天然对齐；一旦 slab 宽度不是 8 的整数倍就会静默少搬。

**`DataCopyPad` 的关键行为**：
- GM→UB：「当每个搬运的数据块长度（blockLen）非 32 字节对齐时，**每一个数据块都需要填充数据至 32 字节对齐**」——即 **A2 上每个 block 各自补到 32 B**，UB 里的布局会被撑开。
- **Compact 模式（整块只在末尾补一次）仅 950PR/950DT 支持，A2 不支持**（原文产品支持情况表）。
- UB→GM：「在读取 UB 数据时会填入 dummy 假数据对齐到 32 B，搬入 Global Memory 时会将 dummy 空数据丢弃」——所以**非对齐回写用 `DataCopyPad` 是安全的**，不需要手动补齐。
- 源地址只要求 **1 字节对齐**（比 `DataCopy` 宽松）。

### 5.4 头尾开销 / Tiling / 矢量计算

| # | 官方条目 | 要点 | n=256 怎么用 |
|---|---|---|---|
| 10 | [设置合适的核数和算子Kernel类型](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html) | 纯向量算子声明 AIV-only，别启动空转的 Cube 核 | 4 个独立矩阵 + 40 AIV ⇒ 用 `KERNEL_TYPE_AIV_ONLY`；但 256 列 / 8 列 = **32 块**，40 核用不满（见 §6） |
| 11 | [限制TilingData结构大小](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/limit_tiling_data_size.html) | TilingData 越小越好 | n=256 只需 n、numBlocks、pass 数等几个字段，压到几十字节 |
| 12 | [避免TPipe在对象内创建和初始化](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/avoid_tpipe_init_in_object.html) | TPipe 作成员，避免重复构造 | 直接照做 |
| 13 | [核间负载均衡](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/tiling_strategy/inter_core_load_balance.html) | 各核工作量均衡 | 128 个 slab / 40 核 = 3.2，**负载不均 1.33×**（见 §6） |
| 14 | [通过UB融合实现连续vector计算](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/ub_fusion_vector_compute.html)（**高**） | 「当需要进行的 vector 计算为 n 次时，从 GM 搬进搬出共需要 **2n 次**」；融合后「只需在开始计算时将源操作数搬运到 UB，以及全部计算结束后将最终结果从 UB 搬运到 GM，共 **2 次**搬进搬出」 | **n=256 的核心结构性依据**：一个 pass 内的 k 步运算必须串在 UB 上做，否则 GM 往返 = 2k 次/阵/pass。现状"每元素 21.4 次回 GM 取数"正是反例的放大版 |
| 15 | [选择低延迟指令，优化归约操作性能](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html)（**高**） | 二分累加 172 cycle vs `ReduceRepeat` 242 cycle；256 元素归约 8.44 µs vs 13 µs | 列范数/点积用 `ReduceDataBlock`+`ReduceRepeat` 组合 |
| 16 | [启用Iterate或IterateAll异步接口避免AIC/AIV同步依赖](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_iterate_avoid_sync.html) | 避免 AIC/AIV 同步依赖 | 本算法纯 AIV，**用不上**，明确跳过 |

---

## 6. n=256 的数据流最优形态

### 6.1 设计约束回顾（全部来自上文事实）

| 约束 | 数值 | 后果 |
|---|---|---|
| UB 可用 | 188416 B = 47104 float = 184 行 × 256 | 整阵 256 KB 装不下；**184/256 = 72%** 可装 |
| UB bank group 周期 | 512 B | 行主序 256 float（1024 B）按列访问 → 8 拍退化 |
| GM 512 B 对齐 | 32 B 对齐只有 70% 带宽 | 按列切 32 B 的起点一半不对齐 |
| 同地址串行 | 512 B 窗口内并发即串行 | 32 核读同一行 = 16 核串行 |
| AIV MTE2 队列 | 16 | 缓冲深度上限 |
| L2 | ≥ 数十 MB（官方 192 MB） | 1 MB 工作集常驻，永不回 HBM |
| 单核 GM→UB | 109 GB/s（实测，保守） | 8 KB = 39 ns；256 KB = 2.4 µs |

### 6.2 方案：**先转置一次，之后全程 8 KB 连续 slab**

**为什么不直接按列切？** 因为三个约束会同时踩：① 列 slab 起点 32 B 步进 → 一半不满足 512 B 对齐（70% 带宽）；② 32 核同时读同一行的 16 个 32 B 块 → 全在同一条 512 B Cache Line 内 → 串行；③ 若在 UB 里保持行主序 1024 B 行宽，按列向量访问 → 8 拍 bank 冲突。

**转置一次，三个问题一起消失：**

- **阶段 A（每阵一次）**：把 A（行主序）转置成 Aᵀ（行主序）。此后"A 的第 c 列"= "Aᵀ 的第 c 行"，**完全连续**。
  - 转置本身要用官方"连续读、跳写"或 padding 步长技巧避免 bank 冲突。
  - 代价：每阵 256 KB 读 + 256 KB 写；4 阵共 **2 MB**。
- **阶段 B（每 pass）**：每核持有**一块 8 KB 连续 slab**（8 行 × 256 float，或 8 列 × 256 行，取决于视角）。
  - 载入：`DataCopy(dstLocal, srcGlobal, 2048)` —— 一条指令、8 KB、起点 8 KB 对齐 ⇒ **512 B 对齐 ✓、连续 ✓、无 bank 冲突 ✓、无同地址冲突 ✓**（各核 slab 起点相差 8 KB，远超 512 B 窗口）。
  - 计算：UB 内 2048 float 连续 ⇒ 32 条 64-lane 向量语句，**无 bank 冲突**。
  - 回写：`DataCopy(dstGlobal, srcLocal, 2048)` 一条指令。
- **阶段 C（收尾）**：特征值（256 float/阵）+ 特征向量（256×256/阵），≈1 MB。

**核分配**：4 阵 × 32 slab = **128 个 slab 任务**，40 核 → 3.2 个/核（8 个核拿 4 个，32 个核拿 3 个），**负载不均 4/3 = 1.33×**。
（若改成"一核一阵、每核 32 slab 全包"，则只能用 4 个核，浪费 36 个核 —— 不可取。）

**为什么不用 L1 暂存？** AIV 的 MTE1 队列深度为 **0**（官方表），AIV 没有 L1→L0 通路；L1 512 KB 只对 AIC/Cube 侧有意义。**本方案不碰 L1。**

### 6.3 每 pass 的账（P = pass 数）

| 量 | 算式 | 结果 |
|---|---|---|
| 每 pass 载入 | 4 阵 × 256 KB | **1 MB** |
| 每 pass 回写 | 4 阵 × 256 KB | **1 MB** |
| 每 pass 总 DMA | 1 + 1 | **2 MB** |
| 每核每 pass DMA | 2 MB / 40 核 = 51.2 KB | **≈0.47 µs**（@109 GB/s） |
| 每核每 pass 计算 | 128 slab × 32 语句 / 40 核 = 102.4 条 × 17.7 ns | **≈1.81 µs** |
| `t_dma / t_compute` | 0.47 / 1.81 | **0.26** |
| 所需缓冲深度 | `ceil(0.26)+1` | **2**（Ping/Pong 足够） |
| **每 pass 墙钟（DMA 全藏）** | max(1.81, 0.47) | **≈1.8 µs** |

**墙钟预估**：`T ≈ 4 µs（框架地板，第三方实测 910B4 ≈3.9–4.0 µs）+ 2 µs（转置 2 MB）+ P × 1.8 µs`

| P | 预估墙钟 | 对照 |
|---|---|---|
| 100 | **≈186 µs** | 比参考最好还快 5.9× |
| 300 | ≈546 µs | 比参考快 2× |
| **605** | **≈1096 µs** | **正好等于参考最好** |
| 21.4（现状的"每元素 21.4 次"口径） | ≈44 µs | — |
| 104,000（现状 189 ms 反推） | ≈187 ms | **≈现状** |

→ **结论：数据搬运从来不是 1096 µs 的约束。要打进 1096 µs，允许的 pass 数是 605 —— 现在的代码等效执行了约 10 万 pass 的向量语句量。差距在算法与语句数，不在数据流。**

### 6.4 n=256 数据流形态表

| 阶段 | 谁持有哪块数据 | 搬运动作 | 单次搬运量 | 总搬运量 | 预估时间 |
|---|---|---|---|---|---|
| **0 就位** | GM / L2：4 阵共 1 MB | 首次 HBM→L2（后续永不回 HBM） | 1 MB | 1 MB | ≈0.65 µs @1.54 TB/s |
| **1 转置** | 每核分 3.2 个 8 KB 块 | 行主序 → 列主序副本；用"连续读、跳写"避 bank 冲突 | 8 KB/次 | **2 MB**（4 阵 × 512 KB） | **≈0.5 µs**（51 KB/核 @109 GB/s） |
| **2 载入（每 pass）** | 每核 3.2 块连续 8 KB slab | `DataCopy(local, global, 2048)` ×1 | 8 KB | 1 MB/pass | 0.47 µs/pass |
| **3 计算（每 pass）** | UB 内连续 2048 float | 无搬运；32 条 64-lane 向量语句/slab，**无 bank 冲突** | — | — | **1.81 µs/pass** |
| **4 回写（每 pass）** | 同上 | `DataCopy(global, local, 2048)` ×1 | 8 KB | 1 MB/pass | **已藏在阶段 3 内**（D=2） |
| **5 收尾** | GM：λ（4×256）+ V（4×256×256） | 2 次整块搬运 | — | ≈1 MB | ≈0.7 µs |
| **合计** | | | | **≈2 MB + P×2 MB + 1 MB** | **≈4 µs + P × 1.8 µs** |

**如果坚持"不转置、保持行主序"的退路**（供对照）：改用 `DataCopyParams{blockCount=256, blockLen=1, srcGap=31, dstGap=0}` 一指令搬 8 列 slab（8 KB，over-fetch 0），并**必须**：① 每核起始行按 `blockIdx` 错峰；② UB 内行宽补 padding 到 33 DataBlock 消 bank 冲突（176 行面板 185856 B 可装）。代价是 512 B 对齐只有 50% 命中率（70% 带宽）+ 同地址串行风险，**不推荐**。

---

## 附录 A · 待实测清单（按性价比排序）

| # | 待测量 | 为什么必须测 | 方法 | 期望/判据 |
|---|---|---|---|---|
| 1 | **单条 `DataCopy` 的固定开销** | 官方未公布；第三方 1.72 µs 是 op 级口径，不能当指令级用。§1.2 拟合显示 8 KB 时固定项占 97.6% —— 这个数决定 slab 该切多大 | 单核循环发 N 条 32 B / 1 KB / 8 KB / 64 KB `DataCopy`，`GetSystemCycle` 取斜率与截距；**N 从 1 扫到 64**（跨过 MTE2 队列深度 16 看拐点） | 若截距 ≪1.72 µs ⇒ 可放心用 8 KB slab；若接近 µs ⇒ 必须合并到 ≥16 KB |
| 2 | **40 核同读 vs 错峰读的 MTE2 时间比** | 官方只说"会串行、核越多越差"，**没给量化**。这是 §2 结论的唯一硬缺口 | 两版 kernel：A 版所有核读同一矩阵同一起点；B 版按 `blockIdx` 轮转。对比 `msopprof` 的 `aiv_mte2_time` | 若 B/A < 0.5 ⇒ 同地址串行是主因之一，A2-1/A2-2 立即生效 |
| 3 | **UB bank 冲突：列跨步 32 vs 33 DataBlock** | 【推断】8 拍退化是本任务最大杠杆（潜在 8×），但**没有在 n=256 上验证过** | 同一条向量语句，行宽分别取 256 float 与 264 float，对比 `ResourceConflictRatio.csv` 与 `core*_instr_exe.csv` 单指令 cycle | 若 33 版快 4–8× ⇒ 123 ms 余项有大幅可挖 |
| 4 | **17.7 ns 的构成** | 不知道它含不含 bank 冲突/对齐惩罚，就无法判断 §4 T2 能否达成 | 用官方 `low_latency_instruction` 的方法（`GetSystemCycle`）在"连续/跨步/对齐/非对齐"四种布局下分别测同一条向量语句 | 若跨步版 ≈8× 连续版 ⇒ 17.7 ns 是冲突态，可降到 ~2–4 ns |
| 5 | **单核 GM→UB 有效带宽（本机本 SKU）** | 109 GB/s 来自第三方 910B4/CANN 8.5.0，我们跑 CANN 9.0.0 + 910B/A2，可能不同 | 1 MB 单块 `DataCopy` 循环 1000 次取稳态 | 校准 §6.3 全部 DMA 数字 |
| 6 | **多核聚合带宽上限** | 40 × 109 GB/s = 4.36 TB/s 是请求侧，实际受 L2/HBM 限制 | 40 核各搬**不同**的 256 KB（共 10 MB），测总时间 | 若 ≈6.5 µs ⇒ 撞 HBM 1.54 TB/s；若更小 ⇒ 撞 L2 |
| 7 | **Double Buffer 实际收益（num=1/2/4）** | 官方说"搬运占比低时收益偏小"，我们算的是 13% 上限，需验证 | 同一 kernel 三版，`msopprof` `PipeUtilization.csv` | 若 num=4 无提升 ⇒ 确认 D=2 足够，别浪费 UB |
| 8 | **`DataCopyPad` 在 A2 上每块补 32 B 的代价** | A2 **不支持 Compact 模式**，非对齐时每块各自补 32 B，UB 布局被撑开、带宽被稀释 | 对比 `DataCopy`+手动对齐 vs `DataCopyPad` 同样有效数据的搬运时间与 UB 占用 | 若损失 >30% ⇒ 宁可在 GM 侧补齐也不用 Pad |
| 9 | **DCCI 单次代价** | 官方只写"`ENTIRE_DATA_CACHE` 耗时较大，性能敏感慎用"，无 cycle 数 | `SINGLE_CACHE_LINE` vs `ENTIRE_DATA_CACHE` 各循环 N 次计时 | 用来量化"删掉 GM 轮询屏障"能省多少 |
| 10 | **L2 命中率** | 确认 1 MB 工作集真的常驻 | `msopprof` `L2Cache.csv` | 应接近 100%；若低 ⇒ 有 SetL2CacheHint 误用 |
| 11 | **转置阶段本身的 bank 冲突** | 阶段 1 若写不好会把 0.5 µs 变成 4 µs | 对比"连续读跳写"与朴素转置 | 差 4× 以上 ⇒ 必须用官方写法 |

---

## 附录 B · 一句话取舍表

| 优化手段 | 官方优先级 | n=256 上的实际收益 | 是否值得先做 |
|---|---|---|---|
| 消除 GM 标量读（改 UB） | 无此条目（属反模式） | **66 ms → 12 ms（5.5×）** | ✅ **第一优先** |
| 修 UB bank 冲突（行宽 +1 DataBlock / 先转置） | 高 | 潜在 **4–8×**（针对 123 ms 余项） | ✅ **第二优先** |
| 向量语句独立化（打散依赖链） | 无此条目 | 17.7 ns → 发射间隔，潜在数倍 | ✅ 第三优先 |
| 删 GM 轮询屏障，改 `CrossCoreSetFlag/WaitFlag` | 无此条目 | 每次屏障 ~1–3 µs → 硬件 flag | ✅ 第四优先 |
| `DataCopyParams` 一次搬完（禁 for 循环） | 高 | 2 KB×N → 一次 32 KB，官方"差距极大" | ✅ 顺手做 |
| GM 512 B 对齐 | 高 | 32 B 对齐只 70% 带宽 | ✅ 靠转置天然满足 |
| 避免同地址访问（核间错峰） | 高 | 消除 512 B 窗口串行 | ✅ 靠不相交 slab 天然满足 |
| 保持数据进 L2（别 disable） | 高 | 21+ 次重复读全命中 | ✅ 默认即是 |
| Double Buffer `num=2` | 中 | **≤13%** | 🟡 顺手做，别投入 |
| 更深缓冲（num=4/8） | — | **0**（AIV MTE2 队列深度 16、DMA 仅占 14%） | ❌ 不做 |
| 矩阵常驻 L1 当暂存 | 高（但仅 Cube 侧） | **AIV 的 MTE1 深度 = 0，不成立** | ❌ 不做 |
| `LoopModeParams` 减少搬运次数 | 中 | **A2 不支持** | ❌ 不做 |
| `DataCopyPad` Compact 模式 | — | **A2 不支持** | ❌ 不做 |
| `Iterate/IterateAll` 异步接口 | 中 | 纯 AIV 算法用不上 | ❌ 不做 |

---

## 附录 C · 来源清单

**官方（asc-devkit，master @ bda6ad46，构建于 2026/11/03）**
1. [NPU架构版本2201](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html) —— UB 192KB/L1 512KB/带宽表/指令队列深度/DataBlock 对齐
2. [缓存一致性](https://asc.gitcode.com/guide/programming_guide/advanced_programming/memory_model/cache_coherence.html) —— 2201 五类 Cache 的 Line 与容量
3. [基本架构](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html) —— 四类指令队列、Scalar 的 ICache/DCache、L2 缺省缓存、基于 Cache Line 搬运
4. [系统缓存概述](https://asc.gitcode.com/api/SIMD-API/basic_api/cache_control/system_cache_overview.html) —— Cache 写策略、一致性、`SetL2CacheHint`、`ReadGmBypassDCache`
5. [DataCacheCleanAndInvalid](https://asc.gitcode.com/api/SIMD-API/basic_api/cache_control/DataCacheCleanAndInvalid.html) —— DCCI 场景/两种模式/对齐限制
6. [DataCopy（GM与UB连续数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_continuous.html) —— count×sizeof(T) 向下取整
7. [DataCopy（GM与UB高维切分数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html) —— `DataCopyParams` 单位与范围、NOP 陷阱
8. [DataCopyPad（GMToUB非对齐数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html) —— `DataCopyExtParams` 单位不对称、A2 不支持 Compact
9. [数据搬运导览](https://asc.gitcode.com/api/SIMD-API/basic_api/data_move_guide/data_move_guide.html) —— `DataCopyPad` UB→GM 丢弃 dummy
10. [SIMD算子性能优化（目录）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/simd_operator_optimization.html) / [优化建议总览表](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html)
11. [尽量一次搬运较大的数据块](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html)（16 KB）
12. [GM地址尽量512B对齐](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.html)（70%）
13. [高效的使用搬运API](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html)
14. [避免同地址访问](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html)（512 B 串行）
15. [设置合理的L2 CacheMode](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_mode_config.html)
16. [避免bank冲突（NPU架构版本2201）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)（48 bank/16 group/128 行/32 B）
17. [非连续搬运场景减少搬运次数](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_non_contiguous_transfer.html)（仅 950 适用）
18. [开启Double Buffer](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html)（1/3 利用率、收益边界）
19. [选择低延迟指令，优化归约操作性能](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html)（172/242 cycle、13/13.94/8.44 µs）
20. [较小矩阵长驻L1 Buffer](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/matrix_compute/small_matrix_l1_buffer.html)（Cube 侧 TPosition）
21. [头尾开销优化（目录）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/overhead_optimization.html)
22. [性能调优（msopprof 指标定义）](https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html) —— `L2Cache.csv`/`Memory.csv`/`MemoryUB.csv`/`PipeUtilization.csv`/`ResourceConflictRatio.csv`
23. [TPipe-TQue编程原理](https://asc.gitcode.com/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_principles.html)
24. [Ascend C算子性能优化实用技巧03——搬运优化](https://www.hiascend.com/developer/techArticles/20240906-1)（昇腾社区官方技术文章，2024/09/06）
25. [L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html)（**高**）—— 官方唯一给出绝对带宽量级之处：**L2 ≈7 TB/s、GM ≈1.6 TB/s、L2 = 192MB**；`L2 Batch -> Round` 循环层级；样例 `examples/01_simd_cpp_api/03_basic_api/10_cache_control/add_l2_cache_split`
26. [通过Unified Buffer融合实现连续vector计算](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/ub_fusion_vector_compute.html)（**高**）—— 「n 次 vector 计算 = 2n 次 GM 搬进搬出，融合后 = 2 次」，含完整 TQue 正/反例代码

**第三方（仅用于"官方没有的实测数字"，均已在正文标注可信度）**
27. [Ascend 910B 硬件性能模型与延迟参考](https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B%E7%A1%AC%E4%BB%B6%E6%80%A7%E8%83%BD%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BB%B6%E8%BF%9F%E5%8F%82%E8%80%83.md) —— 109 GB/s、1.72 µs、1538 GB/s、框架地板 ≈4 µs（910B4/CANN 8.5.0）。**其规格表混用 950 系，规格数字不可用，仅实测数字可用**
28. [AI-fundamentals · 昇腾硬件架构与 CANN 软件栈](https://github.com/ForceInjection/AI-fundamentals/blob/main/02_npu_programming/02_ascend_architecture/01_davinci_architecture.md) —— 910B3 HBM d2d 1538 GB/s
29. [面向AI的华为昇腾NPU参数汇总整理](https://blog.ailemon.net/2025/05/24/huawei-ascend-npu-params-for-ai/) —— 910B1–B4 显存带宽标注 392 GB/s 与 1.6 Tbps 并列，**表格列疑似错位，未能确证**，故正文未采用

---

## 附录 D · 明确未能证实的点

1. **910B/A2 的 GM↔UB 单核带宽**：官方 2201 架构文档的"不同数据通路的带宽"表**只有 L1→L0A/L0B 两行**，**单核 GM↔UB 的 B/cycle 官方从未公布**。本文全部单核 DMA 时间基于第三方实测 109 GB/s / 两点拟合 207.8 GB/s，**不是官方数字**。
   （**已部分补上**：官方在 [L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html) 中以"假设"口吻给出了**全芯片聚合**口径 `L2 ≈7 TB/s、GM ≈1.6 TB/s`，与实测 d2d 1538 GB/s 吻合；但它不是单核口径，不能用于单核 DMA 估算。）
2. **单条 `DataCopy` 的固定开销**：官方无任何 cycle/ns 数字；第三方的 1.72 µs 是 op 级 MTE2 分项（含排空），**是否按"每条指令"计无法证实**。
3. **L2 容量 192 MB**：官方在**两处**独立标注（[缓存一致性](https://asc.gitcode.com/guide/programming_guide/advanced_programming/memory_model/cache_coherence.html) 的 Cache 单元表、[L2 Cache切分](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_split.html) 的场景假设），可信度提升为"官方原文"；但该数值对单 die 仍明显偏大，疑为整机/多 die 口径。**不影响本文结论**（工作集 1 MB）。
4. **910B 的 HBM 峰值带宽**：官方未在规格表公布（1.6 TB/s 只出现在"假设"句里）；社区来源互相矛盾（392 GB/s / 1.2–1.6 TB/s / 实测 d2d 1538 GB/s）。本文以 **1.6 TB/s（官方假设口径）+ 1538 GB/s（实测）** 互证后作为**聚合上限参考**，未用于任何单核结论。
5. **`bank_group = (addr/32B) mod 16` 的精确映射**：官方示例中的 bank 编号是"假设"（原文用词），本文的映射是由**三行官方示例（stride 16→8 拍、stride 8→4 拍、连续→1 拍）反推**的【推断】，未在 n=256 上实测。这是待实测第 3 项。
6. **DCCI 的实际 cycle 代价**：官方只说"`ENTIRE_DATA_CACHE` 耗时较大"，无数字。
7. **17.7 ns 是否已含 bank 冲突/对齐惩罚**：未知，直接决定 §4 T2 能否从 38.8 µs 兑现。
8. **1.8 GHz 主频**：官方未公布 A2 的 AIV 频率；本文的 17.7 ns ≈ 32 cycle 折算来自社区口径（1.5–1.8 GHz），仅作量级校验，未用于任何关键结论。
9. **`asc-devkit` 的 `Vector 每拍 256 B`**：该数字出自 950/3510 的社区转述，**2201 文档未给 Vector 吞吐**，故本文未使用。
10. **未检索到正文的条目**：`memory_access/memory_access.md`、`memory_access/reduce_invalid_data_transfer.md`、`pipeline_scheduling/enable_iterate_avoid_sync.md`、`memory_access/vecin_vecout_reuse.html` 的正文未取到（403 或仅有目录），附录 5.4 中相关行按标题引用，**未读正文**。`pipeline_scheduling/pipeline_scheduling.md` 本身是纯目录页，无正文。（`vector_compute/ub_fusion_vector_compute.md` 原先 403，**已改走 `.html` 取得全文**，其"2n → 2 次搬进搬出"的原文已引用在 §5.4 第 14 条。）
