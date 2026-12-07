# W571x · A2(2201) 上 `DataCopy` 固定开销「按条计 / 按字节计」判定 + `DataCopyExtParams` 参数语义核实

> **检索型文档。本文件之外未写任何文件；未实现、未修改、未编译任何 kernel 源码；未上板。**
> 目标平台：Atlas A2 / 910B（NPU 架构版本 **2201**），CANN 9.0.0，Ascend C（SIMD-API / ascendc）。
> 场景：n=256 实对称矩阵特征分解，4 个矩阵，40 × AIV，每核 7 列，方案为「转置成列主序 → 每核一块连续 slab → 一次 `DataCopy` 进 UB → 算完一次搬出」。
>
> 标注约定：
> - **【官方】**＝asc-devkit 官方文档站 / 官方 md 源原文，附 URL（逐字引用，含错别字一并保留）。
> - **【文献·第三方】**＝公开仓库里第三方团队的记录（可靠度低于官方，标注是否给出测量方法）。
> - **【实测·第三方】**＝第三方给出的上板实测数字（本文件未复现）。
> - **【推断】**＝由事实做的算术/工程推演，不是引用。
> - **【未证实】**＝检索不到一手来源，或来源与结论之间缺关键环节。
>
> 官方文档站基线提交：`cann/asc-devkit@bda6ad46daf4`（构建于 2026/11/03 11:11:06）。

---

## §0 结论摘要（6 行）

1. **判定：固定开销按「条（指令/描述符）」计，不按字节计 —— 置信度中高。** 但它的量级**不是 1.72 µs**：官方「带宽 vs 单次搬运量」实测曲线的截距只有 **≈0.16–0.35 µs/条**（≈290–630 cycle @1.8 GHz），饱和带宽 ≈35.6 GB/s（GM→UB）/ ≈37.0 GB/s（UB→GM）。官方从不给"每条 DataCopy 多少 ns/cycle"的绝对数【官方图表 + 我的读图拟合 = 推断】。
2. **「8 KB 时固定项占 97.6%」是单位错配的产物，可以直接判为不成立。** 那个 1.72 µs 是某算子 **`aiv_mte2_time` 分项**（整 kernel、总数据量仅 288 B）【第三方】，拿它当"每条指令的固定开销"再去除 8 KB 的载荷，等于用"算子级排空时间"除以"单条指令的数据量"。按官方曲线，8 KB 时固定项占 **42%–68%**（口径见 §1.3）。
3. **所以"每核发一条 8 KB `DataCopy`"的方案不会崩。** 按最悲观的第三方口径 1.9 µs/条，每核 4 条也就 **7.6 µs**，占 1096 µs 预算的 **0.7%**；按官方曲线口径每核 4 条 ≈ **1.0–1.6 µs**。真正会崩的是"每行一条"（1024 条 ⇒ 1.9 ms）。
4. **官方量化门槛已逐字核实**：「单次搬运数据长度**16KB以上**时，通常能较好地发挥出带宽的最佳性能」（§1.2 给了 URL 与原文）；另有两条同类量化：「GM 地址 512 B 对齐 vs 32 B 对齐，最差只有 **70%** 带宽」、「bank 冲突时单条 Copy 从 **1 拍拉长为 8 拍**」（§1.6）。
5. **AIV 的 MTE2 / MTE3 队列深度 = 16 已核实**（官方表，AIC 侧 MTE2 = 32）。含义：每个 AIV 最多 **16 条在飞 DMA 描述符** ⇒ 缓冲深度 >16 纯浪费；且「16 × 8 KB ÷ ~1.2 µs 延迟 ≈ 109 GB/s」与第三方实测的单核 109 GB/s 吻合（§1.5）。
6. **`DataCopyExtParams` 的单位跟着「哪一侧」走，不跟 src/dst 角色走 —— 这条与我们前一份文档 `W571_DATAFLOW.md` 的表述不同，以本文为准。** 官方原文+官方示例：**GM 侧 stride 单位 = 1 B；UB（VECIN/VECOUT）侧 stride 单位 = 1 DataBlock = 32 B**。所以 GM→UB 是 `srcStride`(1B)=0 / `dstStride`(32B)=1；**UB→GM 必须反着写 `srcStride`(32B)=1 / `dstStride`(1B)=0**。而且我们那个"每行插 32 B 空隙"的需求，用**普通 `DataCopy` + `DataCopyParams{dstGap=1}`** 就能做（`dstGap` 单位就是 32 B），根本不需要 `DataCopyPad`，也就不吃 A2「每块各自补到 32 B」的亏（§2）。

---

## §1 问题 1：`DataCopy` 的固定开销按条计还是按字节计？

### 1.1 结论先行

| 子问题 | 判定 | 置信度 | 依据 |
|---|---|---|---|
| 单条 `DataCopy` 有没有固定开销 | **有**，且明确存在 | 高 | 官方「带宽 vs 单次搬运量」曲线在 16 KB 以下掉头（§1.2）；官方另有"减少搬运指令条数即提升性能"的原话（§1.6） |
| 固定开销的量级 | **≈0.16–0.35 µs/条**（官方曲线截距）；**≤1.9 µs/条**（第三方经验上限，含锁频 800 MHz 的放大） | 中 | §1.2 我做的最小二乘拟合；§1.3 第三方数字 |
| 随指令条数增长，还是随字节数增长 | **随「条」增长**（每条一份），字节项另有一份线性项 | 中高 | 拟合模型 `t = a₀ + s/B` 中 `a₀` 与 `s` 独立可辨；小尺寸端 `t` 趋于平台（§1.2 表） |
| 官方是否给出"每次至少多大才划算" | **给了**：≥16 KB（唯一硬口径）；另加 512 B 对齐（70%）、bank group（8 拍→1 拍） | 高 | §1.2 / §1.6 |
| AIV MTE2 队列深度 | **16**（MTE3 也是 16，AIC 侧 32） | 高 | 官方 2201 架构页（§1.5） |

### 1.2 官方唯一可反推固定项的证据：那条「带宽 vs 单次搬运量」曲线【官方图表 + 推断】

**原文（逐字，含原文标点）**：

> 【优先级】高
> 【描述】搬运不同大小的数据块时，对带宽的利用率（有效带宽/理论带宽）不一样。根据实测经验，**单次搬运数据长度16KB以上时，通常能较好地发挥出带宽的最佳性能**。因此对于单次搬运，应考虑尽可能的搬运较大的数据块。下图展示了某款AI处理器上实测的不同搬运数据量下带宽的变化图。
> 说明：测试数据与处理器型号相关，且实际测试时可能会存在略微抖动，具体带宽数值并不一定和下文的测试数据严格一致。
> **图1** UB->GM方向不同单次搬运数据量下实际占用带宽的变化
> **图2** GM->UB方向不同单次搬运数据量下实际占用带宽的变化

- 出处（HTML）：<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html>
- 出处（md 源）：<https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.md>
- 图 2（GM→UB）原图直链：<https://asc.gitcode.com/assets/gm_ub_bw.D238Ga1G.png>（394×335）
- 图 1（UB→GM）原图直链：<https://asc.gitcode.com/assets/ub_gm_bw.BxcEzh4M.png>（394×339）

**这两张图是全部官方材料里唯一能定量反推"单条搬运固定开销"的东西**，横轴就是"**单次**搬运数据量（KB）"，纵轴是"实际占用带宽（GB/s）"。我把两张图的折线像素提取出来（坐标轴刻度：x 0–250 KB、y 0–40 GB/s），并用 `t = s / BW(s)` 换算成时间后做最小二乘 `t = a₀ + s/B`：

**图 2 · GM→UB（官方原图直链见上）**

| 单次搬运量 s | 曲线读出 BW | 换算 t = s/BW | 说明 |
|---|---|---|---|
| 2.2 KB | 6.5 GB/s | ≈335 ns | 小尺寸端 t 已接近平台 ⇒ 固定项主导 |
| 4.4 KB | 12.7 GB/s | ≈344 ns | 同上，**t 几乎不随 s 变** |
| 8 KB | ≈16.5 GB/s | ≈497 ns | 曲线仍在陡升段 |
| 12 KB | ≈24.5 GB/s | ≈500 ns | |
| **16 KB** | **29.1 GB/s** | ≈563 ns | 官方口径的"够大"门槛 |
| 32 KB | 27.7 GB/s | ≈1184 ns | 原图在此处有个**回落坑**（非单调，官方图自身抖动） |
| 64 KB | 33.4 GB/s | ≈1963 ns | 已进入平台 |
| 96 KB | 34.7 GB/s | ≈2833 ns | 平台 ≈35 GB/s |
| 192 KB | 35.2 GB/s | ≈5588 ns | 平台 |

**拟合结果（多窗口交叉验证，全部收敛）**

| 拟合窗口 | a₀（固定项/条） | 等效流式带宽 B | 8 KB 时固定项占比 | 16 KB 时占比 |
|---|---|---|---|---|
| 1–64 KB（87 点） | **212 ns** | 36.0 GB/s | 48.3% | 31.8% |
| 16–256 KB（244 点） | **165 ns** | 35.6 GB/s | 41.7% | 26.3% |
| 24–256 KB（233 点） | **173 ns** | 35.7 GB/s | 43.0% | 27.4% |

**图 1 · UB→GM**（同一方法）：a₀ = **224 / 236 / 265 ns**（1–64 / 12–256 / 24–256 KB 窗口），B = **35.5–37.2 GB/s**；8 KB 固定项占比 49–55%，16 KB 占 33–38%。

**据图得出的三条硬结论**

1. **固定项按「条」收，不按字节收。** 证据是小尺寸端：2.2 KB 与 4.4 KB 的 `t` 都是 ≈0.34 µs（几乎相同），而字节数差 2 倍；把这两点放进 `t = a₀ + s/B`，`a₀` 只能解释为"每一次搬运一次性的开销"，字节项则由斜率 `1/B` 单独贡献。
2. **量级是百 ns 级，不是 µs 级。** 截距 0.16–0.35 µs ≈ 290–630 cycle @1.8 GHz。要让固定项占比降到 ~30%，单次要搬 **≥16 KB** —— 这正好解释了官方那条 16 KB 口径的来历（**它其实就是 `a₀/(a₀+16KB/B) ≈ 26%–32%` 的工程表述**）。
3. **饱和带宽只有 ≈35.6 GB/s（GM→UB）/ 37.0 GB/s（UB→GM），远低于第三方在 910B4 上测到的 109 GB/s。** 说明这张图的机型不是 A2 顶配（官方已声明"测试数据与处理器型号相关"）。⇒ **a₀ 的绝对值不能直接搬到 A2 上，只有"按条计 + 门槛在 16 KB 量级"这个结构可以搬。** 这是本文最重要的一条不确定性。

### 1.3 「8 KB 时固定项占 97.6%」的来源解剖 —— 它是单位错配，不是实测

追到源头，那个 97.6% 是这么算出来的（见前一份文档 `D:\cann2026\ref\research\W571_DATAFLOW.md` 第 60–95 行）：

1. 第三方团队在 910B4 上对某个小算子做 profiling，取 msopprof 的 **`aiv_mte2_time`（MTE2 分项耗时）**：Case1 的数据量只有 **288 B**，该分项 = **1.72 µs**；Case5 的数据量 384 KB，该分项 = 3.611 µs。
2. 用这两点做两点拟合 `t = a + b·bytes` ⇒ `a = 1.72 µs`、等效带宽 207.8 GB/s。
3. 再拿 `a = 1.72 µs` 去除 8 KB 的载荷 ⇒ "固定项占 97.6%""32 KB 时占 91%""256 KB 时占 58%"。

来源：<https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B%E7%A1%AC%E4%BB%B6%E6%80%A7%E8%83%BD%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BB%B6%E8%BF%9F%E5%8F%82%E8%80%83.md>（原始表述："DMA 启动固定开销 **~1.72 μs**（288B 数据）｜Case1 mte2 分项：288B/1.72μs = 0.17GB/s，荒谬→纯启动延迟"）。

**为什么这个数字不能用来判我们的方案：**

- **口径不同**：`aiv_mte2_time(us)` 的官方定义是「**代表 MTE2 类型指令（GM->AICORE搬运类指令）耗时**」——这是**整个算子**在该 pipe 上的累计占用时间（含首笔搬运的访存延迟、流水填充/排空、以及与 Scalar 同步的等待），**不是"发射一条 DataCopy 要多少 ns"**。官方字段定义见 [msopprof 性能数据文件说明](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md)：字段 `ai*_mte2_time(us)`「代表 MTE2 类型指令（GM->AICORE搬运类指令）耗时」、`ai*_mte2_instructions`「代表MTE2类型指令条数」、`ai*_mte2_ratio`「代表MTE2类型指令的cycle数在total cycle数中的占用比」三者并列 —— **官方把"条数"和"耗时"分开给，正说明耗时不是按条计的固定值。**
- **288 B 的算子里，1.72 µs 里的大部分是"访存延迟 + 排空"，而不是"描述符手续费"**：一笔 GM→UB 搬运的 HBM/L2 往返本身就在几百 ns ~ µs 量级，`mte2` pipe 在这段时间里是 busy 的，于是全被记进分项。把它当 per-instruction 固定费，会把"延迟"重复计费 N 次。
- **一旦按 per-instruction 解释，会与官方口径自相矛盾**：1.72 µs/条 × 32 条 = 55 µs，而官方说"16 KB 以上就能跑满带宽"——若每条都有 1.72 µs 手续费，单次 16 KB（理想 0.46 µs）根本不可能跑满带宽。
- **同一个数字换个口径就自洽了**：把它当"算子级 MTE2 分项"，1.72 µs 完全正常（39 万 cycle 量级的 pipe busy，含延迟与排空）。

**⇒ 结论：**【未证实】"每条 DataCopy 自带 1.72 µs 固定开销"；**【成立】**"8 KB 单条搬运的固定项占比约 42%–68%"（官方曲线口径：拟合 42%–48%，小尺寸平台口径 68%）。97.6% 这个数**应当从决策链里删掉**。

### 1.4 「按条计」还是「按字节计」——最终判定与它的正确用法

- **结构上按条计**：`T_total ≈ N_inst · a₀ + Bytes / B`，`a₀ ≈ 0.16–0.35 µs`（官方曲线），`B ≈ 35.6–37.0 GB/s`（官方曲线）。
- **官方侧还有两条"按条计"的旁证**（都在 API 层面而不是性能数字上）：
  > 「…通过配置搬运控制参数实现连续搬运或者固定间隔搬运，**避免使用for循环，二者效率差距极大**。」——[高效的使用搬运API](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html)（官方示例：16 行 × 2 KB，for 循环每次 2 KB ⇒ 参数版一次 32 KB）
  > 「【总结】使用多维数据搬运在部分场景下能够**减少搬运指令的条数**，从而提升性能。」——[非连续搬运场景减少搬运次数](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_non_contiguous_transfer.html)
  两条都在**字节数不变**的前提下，只靠"少发几条指令"就提升性能 ⇒ 官方认可"存在按条计的固定成本"。
- **但它对我们的杀伤力被 payload 摊薄了**，见 §3 的算术：每核 4 条指令 × 最悲观 1.9 µs = 7.6 µs，占 1096 µs 的 0.7%。

### 1.5 AIV 的 MTE2 队列深度 = 16：核实与含义

**官方原文表**（[NPU架构版本2201 · 指令队列深度](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)，md 源 `docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.md` §指令队列深度）：

> 以下是计算单元和搬运单元的指令队列深度：

| 指令序列 | AIC 核内队列深度 | **AIV 核内队列深度** |
|---|---|---|
| Vector 指令序列 | 0 | **64** |
| Cube 指令序列 | 16 | 0 |
| MTE1 指令序列 | 32 | **0** |
| **MTE2 指令序列** | 32 | **16** |
| **MTE3 指令序列** | 32 | **16** |
| FixPipe 指令序列 | 32 | 0 |

**这意味着什么（官方只给数字，以下为【推断】）**

1. **每个 AIV 最多 16 条在飞 DMA 描述符**：第 17 条要么等前面某条完成，要么被 issue 单元顶住。⇒ **双缓冲/多缓冲深度做到 16 就到顶了**，`num=32` 不会有额外收益（比之前文档写的"深度上限 16"是同一件事，此处给出了官方表作为直接依据）。
2. **队列深度 × 单条 payload ÷ 单次延迟 ≈ 单核可持续带宽**（Little 定律）。代入 depth=16、payload=8 KB、延迟≈1.2 µs：`16 × 8192 B / 1.2 µs ≈ 109 GB/s` —— 与第三方实测的**单核 GM→UB 有效带宽 109 GB/s**（384 KB / 3.611 µs）几乎完全吻合。这条吻合说明了三件事：(a) 第三方那个 109 GB/s 很可能就是"16 深度 × 8 KB 载荷"打满的结果；(b) 想要更高单核带宽，唯一办法是**加大单条 payload**（16 KB ⇒ 理论上限 ~213 GB/s），这与官方 16 KB 口径同向；(c) **8 KB/条 刚好能把我们观测到的单核上限打满**，不算浪费。
3. **AIV 的 MTE1 深度 = 0**：AIV 没有 L1→L0 通路，"把矩阵常驻 L1 当暂存"对 AIV 不成立，L1 512 KB 只对 AIC/Cube 侧有意义。⇒ 我们的数据流只能在 **GM ↔ UB** 之间组织（本方案的 28 KB/核常驻 UB 是唯一正确选择）。
4. 队列深度 16 **不是**"每条指令 16 拍手续费"的意思 —— 它是并发度上限，不是成本。

### 1.6 更多同类官方量化建议（逐条核实，可直接进评审材料）

| # | 官方条目 | 原文关键句 | 量化含义 | 对我们的用途 |
|---|---|---|---|---|
| 1 | [尽量一次搬运较大的数据块](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html)（优先级 高） | 「单次搬运数据长度**16KB以上**时，通常能较好地发挥出带宽的最佳性能」 | 门槛 16 KB；对应固定项占比降到 ~30% | 我们的 7–8 KB slab **踩在门槛下**，但见 §3：每核只有 4 条，摊薄后无所谓 |
| 2 | [GM地址尽量512B对齐](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.html)（优先级 高；**明确适用 Atlas A2 系列**） | 「保证GM地址512B对齐可以最有效的发挥出带宽的效率……带宽差距最大的情况，**32B对齐场景只能达到512B对齐场景的70%**」 | 非 512 B 对齐 ⇒ 最多只拿到 **70%** 带宽 | 列主序 slab 起点 = `col×1024 B` ⇒ **恒 512 B 对齐**（这是"先转置"方案的隐藏红利）；行主序按列切则奇数块只有 32 B 对齐 |
| 3 | [避免UB的bank冲突（2201）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)（优先级 高；**适用 A2/A3**） | 「8个Datablock均在一个bank group下，故全部冲突，**8拍完成一个Repeat**的写入」；优化后「**单条Copy在一拍内完成**」 | bank group 周期 = 16×32 B = **512 B**；`blk_stride=16` 或 32 都 ≡0 mod 16 ⇒ 8 拍 | n=256 行主序行宽 1024 B = 32 DataBlock ≡ 0 mod 16 ⇒ **按列访问必 8 拍**；这就是我们"行宽撑到 n+8"的动机 |
| 4 | [高效的使用搬运API](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html)（优先级 高） | 「避免使用for循环，**二者效率差距极大**」；官方示例 16 次 × 2 KB vs 1 次 × 32 KB | 指令条数 16 → 1 | **最该抄的一条**：任何按行/按块的循环搬运都要参数化成一条 |
| 5 | [非连续搬运场景减少搬运次数](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_non_contiguous_transfer.html) | 「能够**减少搬运指令的条数**，从而提升性能」 | 只减条数（字节不变）即有收益 | "按条计"的官方旁证 |
| 6 | [避免同地址访问](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html)（优先级 高；**适用 Atlas A2**） | 「地址请求会按照**512字节粒度**对齐后进行处理。当同时访问……地址处于连续的512字节范围内时……**多个请求会被串行处理**」；「同地址访问的核数越多时，串行导致的性能劣化越严重」 | 多核读同一段 GM **不是广播** | 40 核各读自己 7 列 ⇒ 列主序下天然不重叠；行主序下 40 核会同时扫同一行 |
| 7 | 同上（官方样例自带的一个"16 KB"实例） | 「该场景使用**48个核**参与搬运……Tile中为(128, 64)……**单次搬运数据量为128 * 64 * 2字节**」 | 官方自己的同地址样例里，单条 DataCopy = **16 KB** | 佐证 16 KB 是官方默认的"单条"粒度 |

---

## §2 问题 2：`DataCopyExtParams` 的 `blockLen / srcStride / dstStride / blockCount` 在 2201 上的确切语义

### 2.1 单位：跟着「哪一侧」走（本文修正前一份文档的错误）

**官方原文（GMToUB，表 4 = Atlas A2/A3/200I/500 A2 专用）** —— 源：<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html>（md：`docs/zh/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.md` 第 152–160 行）

| 字段 | A2 数据类型 | A2 取值范围 | **A2 单位** |
|---|---|---|---|
| `blockCount` | `uint16_t` | **[0, 4095]** | 个 |
| `blockLen` | `uint32_t` | [0, 2²¹−1] | **1 B**（必须是 `sizeof(T)` 整数倍） |
| `srcStride` | `uint32_t` | [0, 2³²−1] | **1 B** |
| `dstStride` | `uint32_t` | **[0, 2³²−1]** | **dataBlock（32 B）** |
| `rsv` | — | 置 0 | — |

**官方示例散文（同一文档，第 183 行）——这是判定单位归属的关键句**：

> 「`blockLen` 为 64……`srcStride` 为 1，**因为源操作数的逻辑位置为 GM，`srcStride` 的单位为字节**，即源操作数中前一个数据块结束地址与后一个数据块起始地址的差值为 1 字节；`dstStride` 为 1，**因为目的操作数的逻辑位置为 VECIN/VECOUT，`dstStride` 的单位为 DataBlock 数量（每 DataBlock 为 32 字节）**，即目的操作数相邻数据块之间间隔 1 个 dataBlock。」

**官方原文（UBToGM，表 4 = A2 专用）** —— 源：<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_UBToGM.html>

> 「`srcStride`：源操作数，相邻连续数据块的间隔……**源操作数的逻辑位置为 VECIN/VECOUT，单位为 dataBlock（32 字节）**。数据类型为 `uint32_t`，取值范围为 [0, 2³²−1]。」
> 「`dstStride`：目的操作数，相邻连续数据块间的间隔……**目的操作数的逻辑位置为 GM，单位为字节**。数据类型为 `uint32_t`，取值范围为 [0, 2³²−1]。」

**并且官方示例的散文把两处 1 字节/32 字节的差别直说了**（UBToGM 第 183–193 行）：`srcStride=1` 表示「源操作数相邻数据块之间间隔 1 个 dataBlock」，`dstStride=1` 表示「目的操作数相邻数据块之间间隔 **1 字节**」。

**⇒ 判定（【官方】，高置信度）：单位规则是「按 TPosition 分」，不是「按 src/dst 角色分」：**

| 操作数所在位置 | stride 单位 | 覆盖字段 |
|---|---|---|
| **GM（Global Memory）** | **1 B** | GM→UB 的 `srcStride`；UB→GM 的 `dstStride` |
| **UB（VECIN / VECOUT / VECCALC）** | **1 DataBlock = 32 B** | GM→UB 的 `dstStride`；UB→GM 的 `srcStride` |
| `blockLen` | **恒为 1 B**（与方向无关） | 两个方向 |

**对前一份文档的更正**：`W571_DATAFLOW.md` §5.3 写成「`srcStride` 以字节计，`dstStride` 以 32 B 计」——这只在 **GM→UB** 方向成立；**UB→GM 方向正好反过来**。同时那里把 A2 的 `dstStride` 类型/范围写成 `int64_t [0, 65535]`，那是**950 的表 3/表 5**，A2 是 `uint32_t [0, 2³²−1]`。两处都按本文更正（我们的回写路径正好是 UB→GM，写错就是越界或数据错位）。

### 2.2 我们模板的官方出处：「为 NZ 矩阵多申请 256 字节，Copy 时步长 145」

**官方原文**（[避免bank冲突（NPU架构版本2201）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)，md 源 `docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.md` §如何避免bank冲突 → 优化地址分配）：

> 「**优化地址分配**：实现 `8192 × 8192` half ND矩阵到全局紧凑NZ布局的转换，切分后，每个Tile块完成 `144 × 128` half数据的转换。通过在内存分配时适当扩大内存，调整单次搬运内相邻Datablock的地址步长，保证在同一个Copy搬运操作内，不同Datablock的写操作不会同时出现在一个bank group内。」
> - 原始实现：…「在每个Copy搬运操作内，8个Datablock同时写一个bank group，**单条Copy从一拍拉长为8拍**。」
> - 优化实现：「优化地址及搬运步长，**为NZ矩阵多申请256字节**（即多申请一行UB内存空间），**Copy时步长为145**……NZ矩阵多申请256字节，且将Copy时步长增大1，**避免Copy搬运时8个Datablock同时写一个bank group，单条Copy在一拍内完成**。」

配套代码（官方原文，注意这里是 `Copy` + `CopyRepeatParams`，属 Vector 侧的 ND2NZ）：
```cpp
// 原始：dstStride = 144
AscendC::CopyRepeatParams copyParams; copyParams.dstStride = 144; copyParams.srcStride = 1; ...
// 优化：dstStride = 145，多申请 256 字节
AscendC::LocalTensor nz(AscendC::TPosition::VECOUT, 2*144*128*sizeof(half), 145*128); // 多申请256字节
copyParams.dstStride = 145; // 搬运时地址步长增加1
```
样例目录：`examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz`（另有 `bank_conflict_ub`）。

**bank 结构官方原文（同一页，用来算我们的步长）**：
> 「UB总大小为192K，划分为**48个bank**。每个bank由**128行**组成，每行长度为**32B**。这48个bank进一步组织为**16个bank group**，每个bank group包含3个bank，例如bank15、bank31和bank47组成一个bank group。」
> 「Vector计算单元**每拍能够从每个bank group中读取或写入一行数据**……如果同一个API中的多个操作试图同时访问同一个bank或bank group，Vector计算单元无法在同一个周期内处理所有请求。」

⇒ bank group 地址周期 = 16 group × 32 B = **512 B**；官方反例 `blk_stride=16`（16×32 B = 512 B）⇒ 8 个 DataBlock 全撞同一 group ⇒ **8 拍**。`blk_stride=32`（1024 B = 2×512 B）同理 ⇒ **也是 8 拍**（这正是 n=256 行主序行宽的处境）。撑到 33 DataBlock（1056 B）后 `33 mod 16 = 1` ⇒ 8 个 block 落在 8 个不同 group ⇒ **1 拍**。

> ⚠️ **必须诚实标注的适用范围差别**：官方这个 145/256 B 技巧的受益方是 **Vector 单元（UB 的读/写 bank 冲突）**，示例用的是 `Copy`（VECIN→VECOUT 的 ND2NZ）。它**没有**声称能降低 MTE2 的搬运时间。我们把它用到「`DataCopy` GM→UB 时把 UB 行宽撑到 1056 B」，收益应落在**后续 Vector 按列访问**上，而不是搬入本身。这条推论在 §4 待实测清单第 5 项。

### 2.3 `blockLen` 非 32 B 对齐时的行为

**官方（GMToUB 功能说明，A2 适用，因为无 mode 原型在 A2 上"支持"）**：

> 「当每个搬运的数据块长度（`blockLen`）非32字节对齐时，**每一个数据块都需要填充数据至32字节对齐**。特别地，针对Ascend 950PR&950DT系列产品，支持Compact模式，该模式支持单个数据块非32字节对齐，**将所有数据块合并成一个连续数据块，在该数据块右侧填充数据至32字节对齐**。」

**产品支持情况表（同一文档开头，逐字）**：

| 原型 | 950PR/950DT | A3 | **A2** |
|---|---|---|---|
| 不含 mode 模板参数的 `DataCopyPad` | 不支持 | 支持 | **支持** |
| 含 mode 模板参数的 `DataCopyPad`（即 `PaddingMode::Compact`） | 支持 | 不支持 | **不支持** |

⇒ **判定【官方】：A2 只有 Normal 模式 —— 每个 block 各自补到 32 B，UB 布局被撑开（有效带宽被稀释）；Compact（整块只在末尾补一次）是 950PR/950DT 专属。**

**官方给的量化例子**（[非对齐场景减少无效数据的搬运](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_invalid_data_transfer.html)，**注意该页标注只适用 950**）：
> 「假设需要搬运三个数据块，每块数据块大小为48B……由于每块数据块为48B，非32B对齐，因此搬运每块数据块时需要插入16B大小的padding数据使得数据32B对齐，最终**搬运192B大小的数据到UB，其中包含48B的无效数据**。」（3 × 64 B = 192 B，有效 144 B）
> Compact 模式下「最终**搬运了160B**大小的数据，其中包含16B的无效数据。」

⇒ **对 n=256 的直接含义**：我们 `blockLen = 256×4 B = 1024 B = 32 DataBlock`，**本身 32 B 对齐，A2 的"每块补 32 B"根本不触发**。只要 slab 宽度取 8 的整数倍（8 float = 32 B），就永远不进这个坑；一旦列宽不是 8 的倍数（例如 7 列 = 28 B），走 `DataCopyPad` 会被每块补到 32 B（7 列变 8 列，**白搬 14%**），走 `DataCopy` 则 `dstGap` 天然只能以 32 B 为单位、无法表达 28 B 间隔。**这是我们"每核 7 列"设计里唯一的硬约束：若要按列切块，列数必须凑成 8 的倍数，或改用整块连续搬运。**

### 2.4 一次搬运的上限：`blockCount` / 总字节数

| 接口 | A2 `blockCount` | A2 `blockLen` | 理论单条上限 | 实际上限 |
|---|---|---|---|---|
| `DataCopy`＋`DataCopyParams`（高维切分） | **[0, 4095]** | `uint16_t`，单位 DataBlock，**[0, 65535]** ⇒ ≤ 65535×32 B = **2,097,120 B ≈ 2 MB** | 描述符层面可远大于 UB | **UB 容量**（见下）+ L2/GM 带宽 |
| `DataCopyPad`＋`DataCopyExtParams` | **[0, 4095]** | `uint32_t`，单位 1 B，[0, 2²¹−1] ⇒ ≤ **2,097,151 B ≈ 2 MB** | 同上 | 同上 |

来源：[DataCopy（GM与UB高维切分）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html) 表 3/表 4；[DataCopyPad GMToUB](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html) 表 4/表 6。
- 陷阱（官方，A2/A3/950 均生效）：**`blockCount`、`blockLen` 任一为 0 时接口被视为 NOP（空操作），不报错、静默什么都不做。**
- `DataCopy`（连续版）另有约束：**`count * sizeof(T)` 需 32 字节对齐，未对齐则搬运量向下取整到 32 B**（[DataCopy（连续搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_continuous.html)）。我们 2048 float = 8192 B 天然对齐。

**UB 容量（官方 2201 表 + 说明）**：
> UB 192 KB，32 Byte 对齐，`ASC_UB_SIZE = 192*1024 − 256`；「UB总容量为192KB，Ascend C框架和编译器会在Cube和Vector融合算子开发场景预留256B空间……用户最多可使用 `192KB − 256B` 的UB空间。」；不开 `--cce-disable-asc-reserved-ubuf` 时实际可再扣 8 KB（部分高阶 API 预留）⇒ **192KB − 256B − 8KB = 188160 B**；开了该选项则 196352 B 但部分 API 不可用。

⇒ **「n=256 行 × 1024 B = 256 KB 一次搬完」不可行的唯一原因是 UB 装不下，不是 `blockCount` 上限。** 具体：`blockCount=256 ≤ 4095` ✓、`blockLen=32 DataBlock ≤ 65535` ✓、总字节 262144 B > 188160 B ✗。
⇒ 若再加 32 B/行 padding：`256 × 1056 = 270336 B` 更不可能 ⇒ **必须切段**（176 行 × 1056 B = 185856 B ✓，是能塞满 UB 的最大行数）。

### 2.5 我们那三套参数该怎么写（参数示意，非 kernel 实现）

| 场景 | 接口 | 参数 | 说明 |
|---|---|---|---|
| **① 列主序连续 slab（推荐主路径）** | `DataCopy(ubLocal, gmColMajor[coreOffset], count)` | `count = 256×7 = 1792` float = **7168 B** | 起点 512 B 对齐（`coreOffset×1024 B`）；单条指令；无需任何 stride |
| ② 行主序、每行插 32 B（消 bank 冲突） | `DataCopy` ＋ `DataCopyParams` | `blockCount=176`、`blockLen=1024/32=32`、`srcGap=0`、`dstGap=1` | `dstGap` 单位 = 32 B ⇒ `dstGap=1` 正是"每行插 32 B"，行距变 1056 B；**不需要 `DataCopyPad`**，也不触发"每块补 32 B"；UB 需求 176×1056 = 185856 B ✓ |
| ③ 回写（UB 有 padding → GM 紧凑） | `DataCopy` ＋ `DataCopyParams` | `blockCount=176`、`blockLen=32`、**`srcGap=1`**、`dstGap=0` | `DataCopyParams` 两个 gap 都是 32 B 单位，**没有单位陷阱**，回写方向无需反写单位 |
| ④ 万一非用 `DataCopyPad` 不可 | `DataCopyPad` ＋ `DataCopyExtParams` | GM→UB：`{blockCount=n行, blockLen=1024, srcStride=0, dstStride=1, rsv=0}`；UB→GM：`{blockCount=n行, blockLen=1024, srcStride=1, dstStride=0, rsv=0}` | `blockLen` 用**字节**；`srcStride`/`dstStride` 按 §2.1 的"侧"给单位 —— **UB→GM 两个字段的角色互换** |

> **给设计评审的一句话**：我们那个 `{blockCount=行数, blockLen=n×4B, srcStride=0, dstStride=1}` 的意图正确，但**接口选错了**——用 `DataCopyPad` 就进了 A2「Normal 模式每块补 32 B + 单位不对称」的坑；用 `DataCopy`＋`DataCopyParams{dstGap=1}` 同样语义、单位统一为 32 B、且不吃 padding 惩罚。**除非需要 `leftPadding/rightPadding` 填值，否则不要用 `DataCopyPad`。**

---

## §3 对我们 n=256 数据流方案的直接影响（给明确建议）

### 3.1 先把量算清楚

| 项 | 数 |
|---|---|
| 每核列数 | 7（40 × 7 = 280 ≥ 256） |
| 每矩阵每核字节 | 7 × 256 × 4 B = **7168 B ≈ 7 KB** |
| 4 个矩阵每核总字节 | **28672 B = 28 KB** |
| 全局总流量（转置 + 4 矩阵进出） | ≈ 1 MB×2 ~ 3 MB 量级 |
| UB 余量 | 188160 − 2×28672（双缓冲）= **130816 B 空闲** |

### 3.2 三条口径下的 DMA 指令成本

| 口径 | a₀（每条） | 每核 4 条 | 每核 8 条（双缓冲各一份） | 每核 1024 条（每行一条） |
|---|---|---|---|---|
| 官方曲线拟合（GM→UB） | 0.20 µs | **1.0 µs**（+28KB/35.6GB/s≈0.8 µs ⇒ 1.8 µs） | 2.4 µs | **0.20 ms** |
| 第三方 A2 实测（`mte2` 分项 1.72 µs） | 1.72 µs | **6.9 µs** | 13.8 µs | **1.72 ms** |
| 第三方 cher2k 经验上限（1.9 µs/条，锁频 800 MHz） | 1.9 µs | **7.6 µs** | 15.2 µs | **1.90 ms** |
| 参照：整 kernel 预算 | — | 1096 µs（参考最好）| 同 | 同 |
| ⇒ 占比 | — | **0.09%–0.7%** | 0.2%–1.4% | **16%–174%（崩）** |

来源：1.72 µs / 109 GB/s 见 §1.3 的第三方文档；1.9 µs/条见 `D:\cann2026\ref\cann-ops-competitions\04_tasks\01_community-task-2026\tasklist\08-27-blasCher2k\dengdeng122\design.md` **第 154 行**（原文：「经验结论：AIV 上每条 DMA 指令有约 **1.3~1.9us** 固定开销，与数据量无关，必须用大粒度拷贝合并」）；同文件 **第 177 行** 注明该团队实测时「芯片 Aicore **锁频 800MHz（额定 1800MHz）**」——因此 1.9 µs 若折算到额定频率约 **0.58–0.84 µs/条**，与官方曲线拟合的 0.2 µs 同量级（差 3–4 倍，可理解为含同步/延迟分摊）。

### 3.3 明确建议：**不该改 slab 大小（不需要把 8 KB 放大到 16/32 KB），该改的是"每核只发几条指令 + 常驻 UB"**

**建议 1（结论，直接回答"该不该改 slab 大小"）：维持 7–8 KB 连续 slab，不放大。**
理由：每核总 payload 只有 28 KB。把 slab 放大到 16 KB 以上的唯一收益是"固定项占比从 ~47% 降到 ~30%"，换算成绝对时间只有 **每核 0.2–0.4 µs（官方口径）/ 1–2 µs（悲观口径）**，在 1096 µs 预算里是 **0.02%–0.2%**。为了这个去改 slab 形状（进而牺牲列主序连续性、破坏 512 B 对齐、加剧 40 核同地址竞争）是**净亏**。

**建议 2（真正该做的事）：把"4 个矩阵 × 7 列 = 28 KB"一次性搬入并常驻 UB，整 kernel 每核只发 4 条 DataCopy。**
28 KB 常驻 + 双缓冲 = 57344 B，UB 还有 130 KB 余量，完全装得下。这样 DMA 固定开销被摊到 **4 × a₀ ≤ 7.6 µs（最悲观）**，且与计算完全重叠后趋近于 0（官方：搬运占比低时 double buffer 收益即 100%）。
**这是本方案里"按条计"唯一真正咬人的地方：不是 slab 太小，而是"每 pass 重载"会把 N_inst 乘上 pass 数 P。**

**建议 3（红线公式，给评审做闸门）：**

```
每核 DMA 固定开销 T_fix ≈ N_inst_per_core × a₀，  a₀ ∈ [0.2 µs, 1.9 µs]
闸门1： N_inst_per_core ≤ 28        （相当于官方口径下 0.2% 预算 / 悲观口径下 4.8% 预算）
闸门2： N_inst_per_core × 1.9 µs ≤ 5% × T_target
      T_target = 1096 µs ⇒ N_inst ≤ 28；T_target 若压到 50 µs ⇒ N_inst ≤ 1.3（必须完全常驻）
闸门3： 单条 payload ≥ 7 KB（低于 4 KB 就该合并；低于 1 KB 一定合并）
```

- 我们当前方案 `N_inst = 4`（常驻）⇒ **三道闸门全过，余量 7 倍。**
- 若被改成"每个 pass 重载 4 条"，P=600 ⇒ `N_inst = 2400` ⇒ 悲观口径 **4.6 ms**（超过 1096 µs 预算 4 倍）⇒ **必须常驻**。这是本文最需要传达给算法侧的一条。
- 若"每行一条"（极端反例，256 行 × 4 矩阵 = 1024 条）⇒ **1.9 ms**，与本项目"现状 189 ms / 目标 1096 µs"的量级对比说明：**它能单独吃掉全部预算**。官方"避免 for 循环"那条（§1.6 第 4 项）就是冲着这个来的。

**建议 4（关于 padding 消 bank 冲突这笔账）**：如果最终还是想用"行主序 + 每行插 32 B"来消 Vector 侧 8 拍，请按下面三点做取舍：
- 用 `DataCopy`＋`DataCopyParams{dstGap=1}`，**不要用 `DataCopyPad`**（§2.5）。
- UB 预算逼迫切段：256 行 × 1056 B = 270336 B 装不下 ⇒ 每矩阵切成 176 行 + 80 行两段 ⇒ `N_inst` 从 4 变 8，固定开销翻倍（仍 < 1.4% 预算，可接受）；代价是**行主序下 40 核会同时扫同一矩阵的同一批行**（§1.6 第 6 项的"512 B 串行"），收益可能被吃掉。
- 相比之下，列主序方案（每核 7 KB 连续、512 B 对齐、无 padding、无 bank 冲突、无同地址）**在四个维度同时最优**，且 `N_inst` 最小 ⇒ **维持列主序方案，把"撑行宽"只当作退路（见 §4 第 5 项）。**

---

## §4 待实测清单（按性价比排序；本文件一律未做）

| # | 要测什么 | 方法 | 判据 / 决策阈值 |
|---|---|---|---|
| 1 | **单条 DataCopy 的固定开销 a₀（A2 上）** | 固定 payload=8 KB，扫指令数 N=1,2,4,8,16,32,64（跨过队列深度 16 看拐点），用 `GetSystemCycle` 取斜率与截距；再加一个"固定 N、扫 payload 32 B/1 KB/8 KB/16 KB/32 KB"的二维面 | 若 a₀ ≤ 0.3 µs ⇒ 8 KB slab 直接定案；若 a₀ ≥ 1.5 µs ⇒ 按 §3 建议 2 常驻 + 合并，并复算闸门 |
| 2 | **官方曲线那张图到底是哪颗芯片** | 无法从文档得知；用 #1 的结果反推（若我们的 GM→UB 平台带宽 ≈109 GB/s 而非 35.6 GB/s，说明官方图来自更早/更低频机型，a₀ 也不同） | 决定 §1.2 的 a₀ 是否可直接引用 |
| 3 | **16 KB 门槛在 A2 上是否真的存在** | 扫 payload 4/8/16/32/64 KB 的单条搬运有效带宽，画自己的"带宽-搬运量"曲线 | 若 8 KB 已达平台带宽 ⇒ 官方 16 KB 口径在 A2 上不适用，slab 大小彻底自由 |
| 4 | **MTE2 队列深度 16 的实际表现** | 用 msopprof `PipeUtilization.csv` 的 `ai*_mte2_time` / `ai*_mte2_instructions` 算"每条平均 cycle"，与 #1 的截距对照；并在 N=16/17/32 时看是否出现台阶 | 出现台阶 ⇒ 16 是硬并发上限，缓冲深度封顶 16 |
| 5 | **`dstGap` 在我们路径上是否真的生效** | 单核 `DataCopy{blockCount=8, blockLen=32, srcGap=0, dstGap=1}`，把 UB dump 出来检查行距是否 1056 B；再对比"无 padding"版跑同一个按列的 Vector 用例 | ⚠️ 第三方警告：「**UB→UB 跨步 DataCopy 的 `dstGap` 在 c220 被静默忽略**」（`...\08-27-blasCher2k\dengdeng122\design.md:154`）——**GM→UB 方向是否同样有此问题必须实测**，否则 padding 方案在 CU 上静默失效。这是 2201 上最值得先打的一枪 |
| 6 | **padding 是否真的降低了 Vector 侧 bank 冲突** | `ResourceConflictRatio.csv`（官方：UB bank group / bank conflict 占比）对比 1024 B vs 1056 B 行距 | 冲突占比不降 ⇒ 132 B 撑宽没用，回到列主序 |
| 7 | **A2 的 `DataCopyPad` 每块补 32 B 的代价** | 同有效数据量下对比 `DataCopy`（对齐）与 `DataCopyPad`（非对齐 7 列=28 B）的搬运时间与 UB 占用 | 损失 >30% ⇒ 列数一律凑 8 的倍数 |
| 8 | **单核/多核实际带宽（对照 35.6 GB/s 与 109 GB/s）** | 单核连续搬 384 KB 计时；再 40 核各搬不同 28 KB，看聚合上限 | 若单核 ≈109 GB/s ⇒ 官方图来自其它机型，§1.2 的 a₀ 只作结构参考 |
| 9 | **`aiv_mte2_time` 的构成** | 同一个 kernel，只改"数据量"不改"指令数"、以及只改"指令数"不改"数据量"，各取一次分项 | 分离出"按条"与"按字节"两部分 —— 这是唯一能把 §1.3 那个 1.72 µs 彻底拆开的实验 |

---

## §5 未证实清单（查不到 / 只有二手）

1. **【未证实】单条 `DataCopy` 在 A2(2201) 上的固定延迟（ns / cycle）官方数值。** asc-devkit 全站（guide + SIMD-API）没有任何"每条搬运 X ns"的说法；2201 架构页的"不同数据通路的带宽"表**只有 L1→L0A(256 B/cyc)、L1→L0B(128 B/cyc) 两行**，MTE2/MTE3 完全不在表内（已逐字核对）。本文的 0.16–0.35 µs 是**从官方图表像素反推的拟合值**，不是官方文字。
2. **【未证实】官方那张"带宽-搬运量"曲线的机型/频率。** 官方只写「某款AI处理器」「测试数据与处理器型号相关」。其饱和带宽 ≈35.6 GB/s 与第三方在 910B4 测到的 109 GB/s 差 3 倍，**因此其 a₀ 不能无条件搬到 A2**。
3. **【未证实】"每条 DMA 指令 1.3~1.9 µs"（cher2k 团队经验值）。** 原文只写"经验结论"，未给测量方法、样本数、指令形态；且该团队测试时锁频 800 MHz。已按【文献·第三方】标注，不作为决策依据。
4. **【未证实】"每条 DataCopy 1.72 µs 固定开销"** —— 已判定为口径误用（§1.3），不成立。
5. **【未证实】`dstGap` / `dstStride` 在 2201 的 GM→UB 方向是否被硬件完整支持。** 官方文档说支持；但第三方报告 UB→UB 跨步 DataCopy 的 `dstGap` 在 c220 被静默忽略，且 A2 的 `DataCopyPad` 在 `PaddingMode::Compact` 下 `dstStride` 无效（官方原文）——两者叠加让人无法排除"某些路径静默忽略"。**必须实测（§4 第 5 项）。**
6. **【未证实】官方是否提供"单次搬运上限（字节）"的独立说明。** 只能从 `blockCount ≤ 4095`、`blockLen ≤ 2²¹−1 B`、UB 188160 B 三条推出实际上限；没有"单条最多搬 X MB"的官方结论句。
7. **【未证实】A2 上 UB 可用容量到底是 188160 B 还是 188416 B。** 官方原文是 `192KB − 256B − 8KB = 188160 B`（不开 `--cce-disable-asc-reserved-ubuf`）；任务书给的 188416 B = 192KB − 8KB（未扣 256 B）。差 256 B，不影响任何结论，但写 tiling 常量时要用 `ASC_UB_SIZE` 或 `GetCoreMemSize` 查，不要硬编码。
8. **【未证实】"`DataCopy` 与 `DataCopyPad` 在对齐场景下是否有性能差异"。** 官方"高效的使用搬运API"只比较循环 vs 参数化，没比较 Pad vs 非 Pad；我们建议非对齐时才用 Pad 属工程惯例，无官方量化背书。

---

## 附录 A · 本次核实的全部一手来源

| # | 内容 | 出处 |
|---|---|---|
| 1 | 16 KB 门槛原文 + 两张带宽曲线图 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html> ；md：<https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.md> ；图：<https://asc.gitcode.com/assets/gm_ub_bw.D238Ga1G.png> / <https://asc.gitcode.com/assets/ub_gm_bw.BxcEzh4M.png> |
| 2 | 512 B 对齐 = 70% 带宽（适用 A2） | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.html> |
| 3 | 避免 for 循环 / 16×2KB → 1×32KB | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html> |
| 4 | 减少搬运指令条数 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_non_contiguous_transfer.html> |
| 5 | A2 Normal 每块补 32 B / Compact 仅 950 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_invalid_data_transfer.html> |
| 6 | 同地址 512 B 串行（适用 A2）+ 官方 16 KB tile 样例 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html> |
| 7 | bank 结构 / blk_stride=16 的 8 拍 / 145-256B 技巧 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html> |
| 8 | 2201 架构：UB/L1/L0 容量、带宽表、**指令队列深度表** | <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html> |
| 9 | `DataCopyPad` GM→UB：A2 表 4 单位/范围、单位归属散文、每块补 32 B | <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html> |
| 10 | `DataCopyPad` UB→GM：`srcStride`(32B) / `dstStride`(1B) 的官方表述 | <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_UBToGM.html> |
| 11 | `DataCopy` 高维切分：`DataCopyParams` 表 + NOP 陷阱 + 上限 | <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html> |
| 12 | `DataCopy` 连续：`count*sizeof(T)` 向下取整到 32 B | <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_continuous.html> |
| 13 | msopprof 字段定义（`ai*_mte2_time/instructions/ratio`、`PipeUtilization`、`ResourceConflictRatio`） | <https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md> ；<https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html> |
| 14 | 第三方：`aiv_mte2_time` 288 B→1.72 µs、109 GB/s@384 KB 的原始记录 | <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B%E7%A1%AC%E4%BB%B6%E6%80%A7%E8%83%BD%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BB%B6%E8%BF%9F%E5%8F%82%E8%80%83.md> |
| 15 | 第三方：AIV 每条 DMA 1.3–1.9 µs 经验值 + 800 MHz 锁频说明 | `D:\cann2026\ref\cann-ops-competitions\04_tasks\01_community-task-2026\tasklist\08-27-blasCher2k\dengdeng122\design.md` 第 154、177 行 |
| 16 | 前一份文档里 97.6% 的推导链（本文判定其口径错误） | `D:\cann2026\ref\research\W571_DATAFLOW.md` 第 60–99 行 |

## 附录 B · 一句话取舍

- **「按条计」成立，但它是百 ns 级的；8 KB slab 不用改，只要每核指令数 ≤ 28。**
- **真正会崩的是"每行一条 DataCopy"，不是"8 KB 一条"。**
- **`DataCopyExtParams` 的单位看"哪一侧"：GM = 1 B，UB = 32 B；UB→GM 要把两个 stride 角色反过来。**
- **"每行插 32 B"用 `DataCopy`+`dstGap=1` 就够，别上 `DataCopyPad`（A2 会每块补齐）。**
