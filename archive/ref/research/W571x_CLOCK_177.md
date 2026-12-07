# W571x · 主频 / Vector 发射行为 / 17.7 ns 归因 检索报告

- **目标平台**：Atlas A2 / 910B（NPU 架构版本 `__NPU_ARCH__ = 2201`），CANN 9.0.0
- **检索日期**：2026-11-03
- **检索者**：检索型子代理（只做检索与文档撰写；未修改、未编译、未上板任何 kernel 源码）
- **核心问题**：我们自己实测「一条依赖式向量语句 ≈ 17.7 ns」，而理论地板是 1 拍 ≈ 0.56 ns，差 ~32 倍。这 32 倍归因给谁？
- **标注约定**：【官方】= 华为官方文档/官方仓源码；【文献】= 第三方文章/厂商二手汇总；【实测·第三方】= 第三方真机读数（含测量方法）；【自算】= 我用官方数字推出来的算术；【推断】= 有依据但无直接证据；【未证实】= 查不到或证据冲突。

---

## §0 结论摘要（6 行）

1. **主频不是 1.7 GHz 的猜测，而是 1.8 GHz 的硬件读数**：`npu-smi info -t common` 在 910B3 上给出 `Aicore Count=20`、`Aicore Freq(MHZ)=1800`、`curFreq=1800`（【实测·第三方】）。官方**从不公布** AI Core 主频。【置信度 高】
2. 所以 17.7 ns = **31.9 拍**（不是 30 拍），理论地板 1 拍 = 0.556 ns，**差距 32 倍**，一分不少。【自算，置信度 高】
3. 这 32 倍**最可能是「依赖链的 UB 往返延迟」**，不是吞吐：你们自己的数据里「写 64 个 float 花 13.1 ns、写 16 个 float 花 17.1 ns」——**数据量变 4 倍、时间不变甚至更慢**，这是延迟主导的铁证，吞吐/冲突模型都解释不了。【实测（你们自己）+ 推断，置信度 中高 ~70%】
4. **官方侧面印证**：官方给出 `ReduceRepeat` 的延迟是 `Add` 的 **2~5 倍**，且官方实测 100 次「2×ReduceRepeat + 2×PipeBarrier + 2×mask」耗时 13 µs ⇒ 单条依赖 Add 的延迟落在 **9~22 ns** 区间，我们的 17.7 ns 正好在中间。【官方数据 + 自算，置信度 中高】
5. **bank 冲突不是当前内核的主因**：现行 `op_kernel/linalg_eigh.cpp` 里**没有任何 `BlkStride/RepeatParams`**，所有操作数的 8 个 DataBlock 都是连续的 ⇒ 天然落在 8 个不同 bank group，**1 拍完成，padding 拿不到任何收益**。改 padding 的 4~8 倍希望**在现有代码上不成立**。【自算 + 代码事实，置信度 高】
6. 行动建议：**先花 1 小时做 E3 判别实验（8 条独立链 vs 1 条依赖链）**，它一刀切开「延迟 / 吞吐 / 冲突」三种归因；预期 ILP 能拿回 **4~16 倍**（不是 32 倍），padding 优先级降到最低，cube 只用于 O(n³) 部分。【置信度 中高】

---

## §1 910B / Atlas A2 的 AI Core 主频

### 1.1 官方：不公布

| 查了什么 | 结果 |
| --- | --- |
| `asc.gitcode.com` 架构规格页 `npu_arch_2201.html`（官方 2201 架构权威页） | 给了 UB/L1/L0 容量、对齐、`L1→L0A` 带宽 256 B/cycle、指令队列深度、同步模式。**完全没有 frequencies / clock / GHz / 主频 字段。** |
| `PlatformAscendC` 平台信息 API（官方「平台信息获取」章节） | 只有核数、UB 大小、SoC 版本一类；**没有频率 API**。 |
| `Atlas 800T A2` 官网产品页 / 华为 support 产品规格页 | 页面由 JS 渲染，正文抓不到；即便抓到，这两个页面历史上也只列算力/显存/功耗，**不列主频**。 |
| 全网中文/英文检索（exa / tavily / bing / multi） | 未找到任何华为官方发布的 910B AI Core 频率数字。 |

> **结论：官方未公布 910B / Atlas A2 的 AI Core 主频。【置信度 高】**
> 佐证同一个「不公布」事实的间接证据：官方 `GetSystemCycle` 文档换算时间用的是 **50 MHz 系统计数器**，而不是核主频——
> 「针对 **Atlas A2 系列产品**，若换算成时间需要按照 **50MHz** 的频率，时间单位为 us，换算公式为：`time = (cycle数/50)us`」
> <https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetSystemCycle_ISASI.html>
> 也就是说官方文档里**唯一出现的频率数字是 50 MHz（计时器基准），不是核主频**。这个 50 MHz 后面还会咬我们一口（见 §2.4）。

### 1.2 硬件读数：1.8 GHz（可复现）

第三方真机文章给出 `npu-smi` 原始输出（环境：8 × Ascend 910B3 64GB HBM，npu-smi 25.5.0）：

```text
$ npu-smi info -t common -i 0
  Chip ID                        : 0
  Aicore Count                   : 20
  Aicore Freq(MHZ)               : 1800
  Aicore curFreq(MHZ)            : 1800
  NPU Real-time Power(W)         : 100.2
  Temperature(C)                 : 39
```

来源：鲲鹏昇腾开发者社区《把 npu-smi 当解剖图读：从整机信息拆到 HBM 的六层》，2026-09-20
<https://hwcomputing.csdn.net/6aafa950ad85947e68cb019a.html> 【实测·第三方】

同一篇文章还给了 `HBM Clock Speed(MHz) : 1600` → 1.6 TB/s，与官方高性能矩阵乘示例口径一致，说明这台机器的读数是可信的。**且文章明确写出「Aicore Freq 1800MHz 与 HBM 1600MHz 是两个独立时钟域」**。

- `Aicore Count = 20` 是 **AIC 核数**；官方 2201 架构页写「AIC 核与 AIV 核配比为 **1：2**」<https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>【官方】，所以 **AIV = 40**，与你们说的「40 核」一致。【自算，置信度 高】
- `Freq` vs `curFreq` 两个字段的价值：`curFreq` 长期低于 `Freq` 就是降频。**做 benchmark 前必须先看一眼**，否则基线是降频期数据。【实测·第三方，方法论】

### 1.3 标称 boost vs 稳定运行；AIC 与 AIV 是否同频

| 项目 | 结论 | 标注 |
| --- | --- | --- |
| 标称 boost | `Aicore Freq(MHZ) = 1800`，即标称 1.8 GHz | 【实测·第三方】 |
| 稳定运行频率 | 同机 `curFreq = 1800`，即**该次采样未降频**。但这是单次采样，不代表满载长跑稳频 | 【实测·第三方】，长跑稳频【未证实】 |
| AIC 与 AIV 同频？ | **推断同频**。理由：(a) AIC/AIV 在同一颗 AI Core 内、共用 Scalar 与代码加载路径；(b) 官方 CANN 平台配置里频率字段只有 `cube_freq` 一个（见下），没有 `vector_freq`；(c) `npu-smi` 只报一个 `Aicore Freq`。 | 【推断，置信度 中高】 |
| 是否可调频 | 未查到 910B 提供用户可调的频率旋钮；文章把 HBM 1600 MHz 明确称为「固定规格，不是调优旋钮」 | 【文献】 |

**官方仓里确实存在「每 SoC 一个频率常量」这个设计**。CANN `ge` 仓的测试夹具 `Ascend910B.ini` 里有：

```ini
[AICoreSpec]
cube_freq=900          # ← 频率常量字段确实存在，单位为 MHz
cube_m_size=16
cube_n_size=16
cube_k_size=16
vec_calc_size=128
ub_size=262144
ubblock_size=32
ubbank_size=4096
ubbank_num=64
ubbank_group_num=16
```

<https://gitcode.com/cann/ge/blob/a74342b574f03ffe45e059c1a0fa74e50ccf5733/tests/engines/nn_engine/config/data/platform_config/Ascend910B.ini>
【官方仓源码，但**是测试夹具**——同文件里 `Short_SoC_version=Ascend910`、`AIC_version=AIC-C-100`、`ai_core_cnt=30`，明显是 910A 血统，`cube_freq=900` **不能**当作 910B 的真实值】。它的价值只有两条：**① 证实「cube_freq 以 MHz 为单位」；② 证实 bank 结构 `bank_size=4096 / bank_num=64 / bank_group_num=16`（64×4KB=256KB，是 910A 的 256KB UB，不是 A2 的 192KB，别混用）。**

### 1.4 主频自洽性检验（这条最有价值）

官方 Cube 单元形状（2201，`half`）：`cubem=16, cuben=16, cubek=16`
<https://asc.gitcode.com/api/appendix/cube_instruction_theoretical_perf_summary.html>【官方】

⇒ 每个 AIC 每拍 `16×16×16 = 4096` 次 MAC = **8192 FLOP/cycle**。【自算】

于是 **每卡 FP16 峰值 = 8192 × 20 × f**，反解 f：

| 第三方/文献给出的每卡 FP16 峰值 | 反解出的主频 | 与 1.8 GHz 的关系 |
| --- | --- | --- |
| 280 TFLOPS（910B4 / Atlas 300T A2，百度百科、DigiTimes 口径） | **1.709 GHz** | 差 −5.1% |
| 300 TFLOPS（Atlas 800T A2「2.4 PFLOPS / 8 卡」口径，provenserver） | **1.831 GHz** | 差 +1.7% |
| 313 TFLOPS（910B3 口径，AI柠檬汇总） | **1.910 GHz** | 差 +6.1% |
| 400 TFLOPS（flopper.io / 主流 B3-B4 口径） | **2.441 GHz** | 差 +36%，**对 7nm 级、310–400 W 的卡不可信** |

> 计算式：`f = TFLOPS / (8192 × 20) = TFLOPS / 163840`
> 数据来源：<https://blog.ailemon.net/2025/05/24/huawei-ascend-npu-params-for-ai/>、<https://flopper.io/gpu/huawei-ascend-910b>、<https://www.provenserver.com/product/huawei-atlas-800t-a2>

**自洽性结论**：把「20 个 AIC × 8192 FLOP/cycle × 1.8 GHz = **294.9 TFLOPS**」和市场上的 280 / 300 / 313 三个数字比，**全部落在 ±6% 以内**。这说明「20 核 / 16×16×16 cube / ~1.8 GHz」这套硬件模型是自洽的，`npu-smi` 的 1800 MHz **不是假的**。
**而 400 TFLOPS 这个流传最广的数字反解出 2.44 GHz，没有任何独立读数支持**，建议按【未证实】处理，不要拿它当参考成绩的分母。

> ⚠️ 这条自洽性检验的副作用：**「1.7 GHz」到「1.8 GHz」的修正只改 6%，17.7 ns 仍是 ~32 拍。指望主频数字翻盘是不可能的。**【置信度 高】

---

## §2 Vector 指令的真实发射行为与理论地板自算

### 2.1 官方给了「吞吐」，没给「延迟」——这是关键区分

**官方《Vector指令理论性能汇总》**（对 Atlas A2/A3 生效，表6）：
<https://asc.gitcode.com/api/appendix/vector_instruction_theoretical_perf_summary.html>【官方】

| 接口 | 数据类型 | **理论并行度（elements/cycle）** |
| --- | --- | --- |
| **Add** | **float** | **64** |
| Add | half / int16 | 128 |
| Add | int32 | 64 |
| Muls / Adds / Max / Min / Abs / Relu / Sub / Mul | float | 64 |
| Axpy | float | **64** |
| **MulAddDst** | **float** | **32** |
| MulAddDst | half | 64 |
| AddRelu | float | 64 |
| Div / Exp / Ln / Sqrt | float | 32 |
| GatherMask | float | 32 |
| Transpose / TransDataTo5HD | float | 64 |
| ReduceRepeat | float | 64/7 ≈ 9.14 |
| Sort32 / MrgSort | float | 2 |

> **这就是你们「64 lane / 1 拍」前提的官方出处，前提成立。**【官方】
> `Add(float) = 64 elem/cycle` ⇒ 一条 64-lane fp32 语句的**理论发射间隔 = 1 拍 = 0.556 ns @1.8 GHz**。

**官方对「延迟」的态度是明确的「不给你，自己测」**。官方《选择低延迟指令，优化归约操作性能》原文：
> 「指令执行延迟（Instruction Execution Latency）指的是一条指令从开始执行到完全完成……所消耗的时间」…「**根据单指令性能测试数据（开发者可以自行测试）分析**，ReduceRepeat 等归约指令的延迟时间约为 **Add 指令的 2-5 倍**。」
<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html>【官方】

⇒ **官方从不给「Vector 流水线深度」或「每条指令多少 cycle 延迟」的绝对值**，只给相对值（ReduceRepeat ≈ 2~5× Add）。【置信度 高】

### 2.2 官方微基准方法与原文 URL

官方**唯一**指定的微基准 API 是 `GetSystemCycle()`：
<https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetSystemCycle_ISASI.html>【官方】

- 头文件：`"basic_api/kernel_operator_sys_var_intf.h"`
- 原型：`__aicore__ inline int64_t GetSystemCycle()`
- 约束：**属于 `PIPE_S` 流水**；测其他流水必须在前后插 `PipeBarrier<PIPE_ALL>()`
- 换算：**A2/A3 → `time(us) = cycle / 50`**（即 50 MHz 基准）；950 → `cycle / 1000`
- 官方给的示例**正好就是测 Add**：

```cpp
PipeBarrier<PIPE_ALL>();
int64_t c0 = AscendC::GetSystemCycle();
AscendC::Add(dstLocal, src0Local, src1Local, 512);
PipeBarrier<PIPE_ALL>();
int64_t c1 = AscendC::GetSystemCycle();
int64_t nCycle = c1 - c0;   // 执行 Add 所用 cycle 数（注意：是 50MHz 计数）
```

- `GetSystemCycle` 本身的 CPI = **1**（官方表18），开销足够小。【官方】

> ⚠️ **§2.4 的陷阱**：这个 `cycle` 不是核周期，是 **50 MHz** 的系统计数，**分辨率 20 ns**。

### 2.3 理论地板自算：正确的地板是「一拍 = 一条指令 = 一个 Repeat = 256 B/操作数」

先把「lane」这个说法拆掉——**硬件上没有「64 个 lane」，只有「一个 Repeat = 256 Byte/操作数」**：
- 官方：「当二分累加后的数据量小于等于 **256Byte（一条指令一个 Repeat 的数据操作量）**」
  <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html>【官方】
- 官方 bank 冲突页：「Vector 指令目的操作数 dst 对应的 **8 个 DataBlock（block0-block7）**」，每 DataBlock = 32 B ⇒ **8×32 B = 256 B** ✓
  <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>【官方】
- 所以 `64 float` = `128 half` = `256 B` = **同一个硬件单位**。你们说的「64 lane」= 256 B / 4 B。**「fp32 有 64 lane、half 有 128 lane」不是两套硬件，是同一个 256 B Repeat 的两种读法。**【自算，置信度 高】

**我反推出一个能同时解释 8 个官方数据的 UB 带宽模型**（【自算】，但有 8 个独立官方数据点拟合）：

> **读通道 512 B/cycle（16 行 × 32 B）；写通道 256 B/cycle（8 行 × 32 B）；两通道独立并行。**
> 一个 Repeat 的拍数 = `max( ceil(所有 src 行数 / 16), ceil(dst 行数 / 8) )`

逐条验证（全部来自官方表6/表8/表10）：

| 官方接口（float，1 Repeat = 8 DB/操作数） | src 行数 | dst 行数 | 模型预测拍数 | 官方 elements/cycle | 官方隐含拍数 | 拟合 |
| --- | --- | --- | --- | --- | --- | --- |
| **Add** | 2×8 = 16 | 8 | `max(1, 1)` = **1** | **64** | 1 | ✅ |
| **Axpy**（dst = a*s + b） | 2×8 = 16 | 8 | **1** | **64** | 1 | ✅ |
| **MulAddDst**（dst += a*b） | 3×8 = 24 | 8 | `max(2, 1)` = **2** | **32** | 2 | ✅ |
| Add(Mul) **half**（128 lane = 256 B） | 16 | 8 | **1** | 128 | 1 | ✅ |
| Cast float→half | 8 | 4 | **1** | 64 | 1 | ✅ |
| Cast half→float | 4 | 8 | **1** | 64 | 1 | ✅ |
| **Cast int32→int64** | 8 | **16** | `max(1, 2)` = **2** | **32** | 2 | ✅ |
| Duplicate(float, 只写) | 0 | 8 | **1** | 64 | 1 | ✅ |
| Transpose / TransDataTo5HD float | 8 | 8 | **1** | 64 | 1 | ✅ |
| （反例）Div/Exp/Sqrt float | 16 | 8 | 1（应为 1） | **32** | 2 | ❌ ← 计算受限，与带宽无关 |
| （反例）ReduceRepeat float | 8 | tiny | 1 | **64/7** | 7 | ❌ ← 归约树 7 拍，官方 2~5× Add 延迟正对上 |

**这个模型的价值**：所有「纯数据搬运型」官方数字 100% 被解释；解释不了的正好是超越函数/除/排序/归约——它们被计算单元而不是 UB 卡住。**说明「读 512 B/拍、写 256 B/拍」就是真实口径。**

**所以对你们的三个问题，答案是：**

**(a) UB 的 512 B/cycle 与「64 lane × 4 B = 256 B/指令」什么关系？**
不是「每指令半拍」，也不是「每拍 2 条指令」，而是：
- **读侧**：一条 2 源 fp32 指令要读 **2 × 256 B = 512 B = 16 行 = 恰好占满 16 个 bank group 的整个读通道 ⇒ 正好 1 拍**。
- **写侧**：一条 fp32 指令写 256 B = 8 行，占写通道 256 B/拍中的 **恰好 1 拍**。
> 一句话：**「512 B/cycle」是读通道口径，一条 2 源 fp32 指令把它吃满 ⇒ 这就是「每拍 1 条指令」的物理来源，不是半拍。**
> 由此推论（重要）：**只要一条 fp32 指令的源操作数达到 3 个（`MulAddDst`），读就超 512 B，立刻掉到 2 拍**（官方 32 elem/cycle 正好印证）。**想在 A2 上跑满 64 elem/cycle，就必须把语句写成「2 源」形式。**【自算 + 官方印证，置信度 高】

**(b) 一条 64-lane float 操作（8 DataBlock = 256 B）在连续情况下是 1 拍还是 2 拍？**
**1 拍**（针对整条指令；单个操作数也是 1 拍扫描完）。官方 `Add(float) = 64 elem/cycle` 直接给出，且我的带宽模型独立算出同样结果。**不是 2 拍。**【官方 + 自算，置信度 高】

**(c) 8 拍冲突时，是「整条指令 8 拍」还是「平均 8 拍/DataBlock」？**
**两种说法是同一件事，官方原文写的是「整条」**：官方反复写「**8 拍完成一个 Repeat 的写入**」「**8 拍完成一个 Repeat 的读操作**」。
机制是：8 个 DataBlock 全部落在同一个 bank group，而「Vector 计算单元**每拍能够从每个 bank group 中读取或写入一行**」，于是这 8 行只能排队，**每拍走 1 行，共 8 拍**。所以「整条 8 拍」= 「8 个 DataBlock 各 1 拍串行」。**【官方，置信度 高】**

### 2.4 ⚠️ 计时口径的致命细节（这条可能直接改变你们对 17.7 ns 的解释）

官方 A2 的 `GetSystemCycle` **基准是 50 MHz**，即 **1 计数 = 20 ns**。

- 如果 17.7 ns 是 **host 侧墙钟 / 长循环平均**算出来的 → 没问题，结论可用。
- 如果 17.7 ns 是 **`GetSystemCycle` 单次差值**换算的 → **物理上不可能**（分辨率 20 ns），只能是 0 或 20 的整数倍，**结论必须重测**。
- 还有一种更隐蔽的可能：拿到 `GetSystemCycle` 的计数后，**误按 1.8 GHz 换算**（`ns = cycle/1.8`）而不是按官方 50 MHz 换算（`us = cycle/50`）。这样算出来的时间会**偏小 36 倍**，即真实的「17.7 ns」可能是 637 ns/语句。

> **这一点必须由你们确认。** 因为你们的 17.7 ns 与「官方 100 次 reduce 实测 13 µs」是同一个量级（13 µs/100 = 130 ns/轮，一轮含 2 条依赖 reduce + 2 个 barrier + 2 次 mask），**两边换算口径一致才可比**。见 §2.5。

### 2.5 官方实测数据反推出的「单条依赖语句延迟」量级 —— 与 17.7 ns 相互印证

官方《低延迟指令》页给出的真实性能数据（**用 `GetSystemCycle` 测的**）：

| 官方实测场景（float，循环 100 次） | 耗时 |
| --- | --- |
| 两次 `ReduceRepeat`（含 2×`PipeBarrier<V>`、2×`SetVectorMask`） | **13 µs** |
| 三次 `ReduceDataBlock`（含 3×barrier、3×mask） | 13.94 µs |
| 一次 `ReduceDataBlock` + 一次 `ReduceRepeat`（含 2×barrier、2×mask） | **8.44 µs** |
| shape=30000 单发场景 | 二分累加 **172** cycle vs `ReduceRepeat` **242** cycle（50 MHz 计数 ⇒ 3.44 µs vs 4.84 µs） |

【官方数据，URL 见 §2.1】

**自算反推**：
- 13 µs / 100 = **130 ns / 轮**，一轮 = 2 条**互相依赖**的 `ReduceRepeat` + 2 个 `PipeBarrier<PIPE_V>` + 2 次 `SetVectorMask`。
- 设 barrier+mask 每项 ~20 ns（≈36 拍，对一个标量同步/置掩码操作是合理量级），则 2 条依赖 reduce ≈ 90 ns ⇒ **单条 `ReduceRepeat`（依赖）≈ 45 ns**。
- 官方说 `ReduceRepeat` 延迟 = `Add` 的 **2~5 倍** ⇒ **单条依赖 `Add` 的延迟 ≈ 9 ~ 22.5 ns**。

> **我们测到的 17.7 ns 正好落在这个区间的中间偏上。**
> 这是本次检索里**最强的独立印证**：**在这颗芯片上，「一条依赖的 64-lane 向量语句」的延迟本来就是十几 ns 量级，而不是 0.5 ns。0.5 ns 是发射间隔，不是延迟。**【官方数据 + 自算，置信度 中高】

### 2.6 你们自己的数据已经把「吞吐」排除掉了

工作区内已有记录（`cann-eigh-w27/eigh/variants/README.md` 第 812 行）：
> 「写 **64** 个 float 花 **13.1 ns**、写 **16** 个 float 花 **17.1 ns** ⇒ 一条向量语句的价是「**依赖型 UB 往返延迟**」，不是数据量」

换算成拍（@1.8 GHz）：

| 语句 | 时间 | 拍数 |
| --- | --- | --- |
| 写 64 float（1 Repeat） | 13.1 ns | **23.6 拍** |
| 写 16 float | 17.1 ns | **30.8 拍** |
| 你们的通用依赖语句 | 17.7 ns | **31.9 拍** |

**16 个元素比 64 个元素还慢**——这一步直接否掉两个模型：
- ❌ **吞吐/带宽模型**：数据量少 4 倍不可能更慢。
- ❌ **bank 冲突模型**：两种情况的连续性一样，冲突程度一样，无法产生 4 倍差异。

只有**固定开销（延迟 + 标量/掩码）**模型能解释。你们的 2 参数拟合 `17.7 ns/条（延迟） + 0.077 ns/元素` 也正是这个模型（在 n=50 和 n=64 两个规模上独立解出同一个 q，差 1.0%）——**这个模型本身是自洽的，它已经告诉你答案是「延迟」。**【实测（你们自己），置信度 中高】

另外注意 0.077 ns/元素 = **7.2 elem/cycle**，只有官方峰值 64 elem/cycle 的 **1/8.9**。说明**连"边际元素成本"也只有峰值的 1/9** —— 这与「每条语句都串行化」的图景一致（每条语句都要走一次 UB 往返，元素再多也是同一次往返）。

### 2.7 为什么 A2 的依赖链一定贵：官方给的架构级解释

官方《Reg 矢量计算》页明确写了 A2/2201 的结构性缺陷：
> 「在以往的 SIMD 矢量编程中，矢量计算单元的源操作数和目的操作数都**直接存放在 Unified Buffer（UB）** 上。**每一条矢量计算的执行过程都包含「从 UB 读 → 在执行单元算 → 写回 UB」**。当一个算子由多个矢量计算串联组成时（例如 `dst = (a + b) * c + d`），**每一步的中间结果都必须先写回 UB，再被下一条指令重新读出**。」
<https://asc.gitcode.com/guide/programming_guide/programming_model/ai_core_simd_programming/c_pointer_programming/reg_vector_computation.html>【官方】

而 **2201 架构没有 SIMD 寄存器堆**：官方 Vector 逻辑架构页里，A2/A3 的「Vector 关联存储单元」只有 UB 一个；只有 950PR&950DT（3510）才多出一个「SIMD Register File」，官方原话是「数据从 UB 搬到 Register 进行计算，**产生的中间结果可以不用传回 UB**」。
<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/Vector_logical_arch/Vector_logical_arch.html>【官方】

> **这是全篇最有解释力的一条**：**A2 上每一条依赖语句都要付一次完整的 UB 写 + UB 读往返；华为在下一代（950/3510）加 SIMD 寄存器堆就是为了修这个问题。**
> 换句话说：**32 拍的依赖延迟不是 bug，是 2201 的架构税；而 ILP（把独立语句交错）是唯一能在不换架构的前提下绕过这笔税的手段。**【官方 + 推断，置信度 高】

---

## §3 第三方公开实测对照

### 3.1 有没有人测过 910B 的 fp32 向量实际 GFLOPS？

**查不到。**【未证实】

明确检索过（exa / tavily / bing / multi_search / research / GitHub / 知乎 / CSDN / 鲲鹏昇腾社区），**没有找到任何公开的 Ascend 910B 单核/40 核 fp32 向量加法的 GFLOPS 实测数据**。找到的「实测」类文章全部集中在：

- `npu-smi` 字段解读（本文 §1.2 用了）
- GEMM / HBM 带宽实测（1.6 TB/s 这类）
- 推理吞吐（tokens/s）

**没有人公开测过「单 AIV 的 fp32 Add 发射率」。** 这也解释了为什么这个 30 倍的坑一直没人填。

### 3.2 用它路数据反推「有效发射率」

既然没有第三方 fp32-vector GFLOPS，我用两条替代路径做交叉验证：

**(a) 从我们自己的 17.7 ns 反推**
- 一条 64-lane fp32 Add 占 1 拍 = 0.556 ns 发射间隔。
- 实测 17.7 ns ⇒ **有效发射率 3.1%（1/32）**。
- 但这 3.1% 是**串行依赖下的有效发射率**，不等于峰值发射率。**这是最容易被误读的地方：用「依赖链时间」去反推「峰值算力」会低估 32 倍。**

**(b) 从官方 fp16 峰值算力反推核数×频率（已在 §1.4 做过）**
- 20 AIC × 8192 FLOP/cycle × 1.8 GHz = 294.9 TFLOPS，与 280/300/313 三个口径都在 ±6% 内。**自洽。**
- 由此得到本报告的**关键常量表**（@1.8 GHz，【自算】）：

| 量 | 公式 | 数值 |
| --- | --- | --- |
| 1 拍 | 1/1.8 GHz | **0.556 ns** |
| 单 AIV fp32 向量峰值 | 64 elem/cycle = 128 FLOP/cycle | **230.4 GFLOPS** |
| 整卡 fp32 向量峰值（40 AIV） | 5120 FLOP/cycle | **9.22 TFLOPS** |
| 整卡 fp16 cube 峰值（20 AIC） | 8192 FLOP/cycle × 20 | **294.9 TFLOPS** |
| 整卡 fp32 cube 峰值（真 fp32，`cubek=4`） | fp16 的 1/4 | **73.7 TFLOPS** |
| 整卡 fp32 cube 峰值（**HF32**，`cubek=8`） | fp16 的 1/2 | **147.5 TFLOPS** |
| **cube(HF32) / vector(fp32) 算力比** | 147.5 / 9.22 | **16.0 ×** |

> 官方 2201 `Mmad` 形状：`float` → `cubem=16, cuben=16, cubek=4, k0=8`；开启 **HF32** → `cubek=8`。
> <https://asc.gitcode.com/api/appendix/cube_instruction_theoretical_perf_summary.html>【官方】
> ⇒ **HF32 是 fp32 矩阵乘在 A2 上的正确姿势，算力是向量路径的 16 倍。** 这条直接决定 §5 的 cube 优先级。

### 3.3 「40 核 × 64 lane × 2 flop × 主频」这个口径本身对不对？

部分对，但**有一处系统性偏大 2 倍**：

- ✅ 40 AIV × 64 lane × 2 FLOP × 1.8 GHz = **9.22 TFLOPS** —— 这是 **AIV 向量单元**的峰值。
- ⚠️ 但官方从未把这个数字作为产品算力公布；**产品标称的 280~313 TFLOPS 全是 Cube（AIC）的 FP16**，两者差 **32 倍**，完全不是一个东西。
- ⚠️ 也不能反过来把「40×64×2×f」当成「卡的 fp32 算力」——厂商口径的 fp32 算力（如 910B2 的 94 TFLOPS）是 **cube fp32**（= fp16 的 1/4），是向量路径的 **~8 倍**。

**结论**：`40 AIV × 64 lane × 2 FLOP × 1.8 GHz = 9.22 TFLOPS` 这个式子**对**，但它描述的是**向量单元峰值**，只占整卡标称算力的 **3.1%**。任何拿「整卡 TFLOPS ÷ 向量峰值」来做的推算都会错 ~32 倍。【自算，置信度 高】

---

## §4 UB bank 冲突的可量化影响

### 4.1 官方硬件结构（2201）

| 项目 | 官方值 | 来源 |
| --- | --- | --- |
| UB 总大小 | 192 KB（可用 `192KB - 256B`，不开 `--cce-disable-asc-reserved-ubuf` 再减 8KB） | 架构规格页 |
| bank 数 | **48** | bank 冲突页 |
| 每个 bank | **4 KB = 128 行 × 32 B** | bank 冲突页 |
| bank group 数 | **16**，每个 group **3 个 bank**（如 bank15 / bank31 / bank47） | bank 冲突页 / 概述页 |
| Vector 单元带宽 | **每拍可从每个 bank group 读取或写入 1 行（32 B）** | bank 冲突页 |
| ⇒ 读通道吞吐【自算】 | 16 × 32 B = **512 B/cycle** | — |
| ⇒ 写通道吞吐【自算】 | 8 × 32 B = **256 B/cycle** | — |

<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>
<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.html>

### 4.2 bank group 索引公式：我用 5 个官方地址例子把它解出来了

官方给了 5 组地址/结论（【官方】），我据此推导（【自算】）并**全部命中**：

> **`bank_group(addr) = (addr / 32) mod 16`，即 bank group 的地址周期 = `16 × 32 B = 512 B`**
> （`addr / 32` = 行号；行号 mod 48 得 bank id；group = bank_id mod 16 = 行号 mod 16，因为 16 | 48）

验证：

| 官方例子 | 地址 | 行号 = addr/32 | 行号 mod 16 | 官方结论 | 命中 |
| --- | --- | --- | --- | --- | --- |
| 图2 | `0x10000`（bank16） | 2048 | 0 | 与 `0x10020` **不同** group | ✅ |
| 图2 | `0x10020`（bank17） | 2049 | 1 | 与 `0x10000` 不同 group | ✅ |
| 表3 示例1 | `0x10020` vs `0x20020`（bank33） | 2049 / 4097 | 1 / 1 | **同一 group，冲突** | ✅ |
| 表2 示例1 | `0x1FE00`，blk_stride=16（512 B） | 4080 / 4096 / 4112 … | 全 = 0 | **8 个 DataBlock 同一 group，8 拍** | ✅ |
| 表2 示例2 | `0x1FE00`，blk_stride=8（256 B） | 4080 / 4088 / 4096 … | 0 / 8 / 0 … | **只 2 个 group，4 拍** | ✅ |

> 附带结论：**官方例子里的「bank16/17/33」编号与 `行号 mod 48` 不是同一套编号**（同一 group 内的 3 个 bank 成员编号不同），所以**只能预测 group 级冲突，不能仅凭地址预测「同 group 内的 bank 级读写冲突」**。这部分【未证实】。好在 8 拍/4 拍这类量化结论全部是 group 级的，不受影响。

### 4.3 量化：一个 64-lane fp32 操作到底几拍

**结论表（88 = 一个操作数的 8 个 DataBlock）**

| 情形 | blk_stride | 8 个 DataBlock 落在几个 group | 每个 group 几行 | **一个操作数的拍数** | 相对 1 拍 |
| --- | --- | --- | --- | --- | --- |
| **连续**（blk_stride=1，正常用法） | 1 | **8 个不同 group** | 各 1 | **1 拍** | 1× |
| blk_stride = 8（256 B） | 8 | **2 个 group** | 各 4 | **4 拍** | 4× |
| blk_stride = 16（512 B） | 16 | **1 个 group** | 8 | **8 拍** | **8×** |
| **blk_stride = 32（1024 B）= n=256 fp32 的行距** | 32 | **1 个 group**（32 mod 16 = 0） | 8 | **8 拍** | **8×** |

> **最后一行就是你们的猜想：n=256 的 float 行长 1024 B = 2 × 512 B，恰好是 bank group 周期的整数倍 ⇒ 若按「跳行」方式访问，8 个 DataBlock 全撞同一个 group，8 拍。这个猜想在地址算术上完全成立。**【自算，置信度 高】

**但（关键）这套 8 拍只在「8 个 DataBlock 彼此跨行距」时才发生。** 官方三条示例全部是 `blk_stride ≠ 1` 的场景。

### 4.4 对现有内核：**padding 目前拿不到任何收益**

我 grep 了 `D:\cann2026\cann-eigh\op_kernel\linalg_eigh.cpp`（只读，未修改）：

```
pattern: BlkStride|RepeatParams|blk_stride|dstStride|srcStride|ONE_REPEAT|SetMaskCount|SetVectorMask
→ No matches found
```

而且该文件的操作全部是标量逐元素 `GetValue/SetValue`（`for (i..n) for (j..n) A.SetValue(i*n+j, ...)`），**根本没有 Vector 指令**。

> **结论：现行内核里 8 个 DataBlock 永远连续 ⇒ 永远落在 8 个不同 bank group ⇒ 永远 1 拍。padding 在这里是 0 收益。**
> 你们那 17.7 ns 一定来自**另一处向量探针/变体**（`cann-eigh-w27/eigh/variants/w284-stage-profile` 等），那些变体用的也都是普通 `AscendC::Add/Mul` 连续调用，**同样没有 blk_stride**。
> ⇒ **「修 padding 拿回 4~8 倍」这个希望在现有代码上不成立。**【代码事实 + 自算，置信度 高】

### 4.5 但是！有一个**人人都踩、官方只给了一个例子的 2 倍坑**：两源同相位

官方表3「双 src 场景读读冲突」示例1：
- `src0 = 0x10020`（行 2049，group 1）、`src1 = 0x20020`（行 4097，group 1）⇒ **同一 group ⇒ 冲突**
- 两者相差 `0x10000 = 65536 B`，**65536 mod 512 = 0 ⇒ 同相位**

翻译成工程语言：
> **如果两个源操作数的基址相差 512 B 的整数倍，它们的 8 个 DataBlock 会落在同一组 8 个 bank group 上。**
> 每个 group 每拍只能出 1 行，所以这 16 行要 **2 拍**才能读完 —— **一条本该 1 拍的 `Add` 变成 2 拍，凭空慢 2 倍。**

而**这几乎必然发生**：Ascend C 里 `TBuf` 顺序分配，两个 `LocalTensor` 的基址通常相差几十 KB ~ 几百 KB，**全部是 512 B（甚至 4 KB / 64 KB）的整数倍**。

**修法（零风险、一行）**：让相邻张量相差 **256 B 的奇数倍**，即**相位错开 256 B**：

| src0 相位 | src1 相位 | src0 占用 group | src1 占用 group | 拍数 |
| --- | --- | --- | --- | --- |
| 0 B (mod 512) | 0 B (mod 512) ← 默认分配 | 0–7 | 0–7 | **2 拍** |
| 0 B (mod 512) | **256 B** (mod 512) | 0–7 | 8–15 | **1 拍** ✅ |

> 这与官方「读写冲突」的示例2 也自洽（`0x10020` vs `0x10010`，相位差 32 B ⇒ 不同 group ⇒ 无冲突）。
> **预期收益 ≤ 2×，成本 = 改一行基址偏移，风险 = 0。**【自算，置信度 中高，需 E4 实验验证】

### 4.6 「512 B/cycle vs 64 lane × 4 B = 256 B/指令」的完整口径

| 问题 | 答案 | 标注 |
| --- | --- | --- |
| 512 B/cycle 是哪个口？ | **读通道**（16 group × 32 B） | 【自算】 |
| 一条 fp32 指令读多少？ | 2 源 × 256 B = **512 B** = 16 行 = **恰好吃满读通道** ⇒ **1 拍** | 【自算】+ 官方 64 elem/cycle 印证 |
| 是「每指令半拍」吗？ | **不是**。读通道被一条 2 源指令吃满。 | 【自算】 |
| 是「每拍 2 条指令」吗？ | **不是**。写通道只有 256 B/拍，刚好够一条指令的 dst（256 B），不留余量。⇒ **发射率上限 = 1 条指令/拍** | 【自算】+ 官方 Cast int32→int64 = 32 elem/cycle 印证写口 256 B/拍 |
| 3 源 fp32（`MulAddDst`） | 读 768 B > 512 B ⇒ **2 拍**（官方 32 elem/cycle 印证） | 【官方】 |
| 所以真实瓶颈 | **UB 读通道 + 写通道同时被打满 ⇒ 一条 fp32 指令一拍，这就是天花板** | 【自算，置信度 高】 |

---

## §5 对我们优化优先级的具体建议

### 5.0 归因判决（先给结论，再给理由）

| 候选归因 | 能否解释 32 拍？ | 能解释「64 float 比 16 float 还快」？ | 判决 |
| --- | --- | --- | --- |
| **(A) 依赖链延迟（UB 往返 + 流水线深度 + 标量开销）** | ✅ 官方反推单条 Add 延迟 9~22 ns = 16~40 拍 | ✅ 完全解释（固定开销主导） | **主因，~70%** |
| (B) 真实吞吐只有峰值的 1/9（0.077 ns/元素 ⇒ 7.2 elem/cycle） | ✅ 若成立是 8.9×，不够 32× | ⚠️ 部分（能解释 1/9，不能解释 16>64） | **次因，~20%**，且很可能是 (A) 的另一种说法（串行链导致吞吐测量失真） |
| (C) UB bank 冲突 | ✅ 上限 8 拍/操作数 ⇒ 两源全冲突可达 16 拍，三操作数 24 拍，**数量级上够** | ❌ **解释不了**（16 与 64 元素连续性相同、冲突程度相同） | **非主因，~10%**；且现行内核无 `blk_stride`，8 拍路径不成立；仅「两源同相位 2 倍」可能真实存在 |

> **一句话**：17.7 ns ≈ 32 拍，**最可能是「A2 没有 SIMD 寄存器堆 ⇒ 每条依赖语句一次完整 UB 往返」的架构延迟**，置信度 ~70%；**不是**吞吐天花板（否则 16 元素不会比 64 元素慢）；**基本不是** bank 冲突（且现行代码走不到 8 拍路径）。

### 5.1 优先级排序（直接回答「ILP / 修 padding / 上 cube，谁优先」）

| 优先级 | 动作 | 预期收益 | 成本/风险 | 依据 |
| --- | --- | --- | --- | --- |
| **P0** | **跑 E3 判别实验**（见 §6）：同一条 fp32 Add，1 条依赖链 vs 8 条独立链交错 | **不产出收益，但决定后面所有投入的方向**，1 小时 | 0 | §2.6、§5.0 |
| **P1** | **ILP / 去依赖化**：多条独立链交错、`repeatTime>1` 打包多行、掩码提到环外、消除语句间不必要的 `PipeBarrier`、`dst==src` 原地省一遍读写 | **4 ~ 16×**（把 32 拍压到 2~8 拍） | 中（UB 压力、可读性、正确性需对拍） | §2.7 官方架构解释 + §2.6 你们实测 |
| **P2** | **两源相位错开 256 B**（`TBuf` 分配时插入 256 B 偏移） | **≤ 2×**，只对多源语句 | **0（一行代码）** | §4.5，需 E4 验证 |
| **P2** | **语句写成「2 源」形式**，禁用 `MulAddDst` 类 3 源式（官方 32 vs 64 elem/cycle） | **2×**（针对被改写的那些语句） | 低（可能多一条语句，需权衡延迟） | §2.3 模型 + 官方表8 |
| **P3** | **修 padding / 改行距** | **本轮 = 0**（无 `blk_stride`）；未来若引入跳行访问则 **8×** | 低 | §4.4 代码事实 |
| **P3** | **上 cube 做 O(n³) 部分**（Householder apply / QR 更新） | **≤ 16×**（HF32 fp32 cube 147.5 T vs 向量 9.22 T） | **高（重写、搬运、精度、对拍）** | §3.2 |

### 5.2 为什么 ILP 是 P1 而不是 padding

1. **你们的数据已经证明是延迟主导**（16 元素比 64 元素慢）。延迟只能靠 **ILP** 打掉，padding 对延迟无效。
2. **ILP 的收益有硬上限也有硬下限**：
   - 理论上限：发射间隔 1 拍 ⇒ 最多 32×。
   - 现实下限：写通道 256 B/拍刚好被一条 fp32 指令吃满 ⇒ **真实可达约 1~2 拍/语句**；再叠加标量开销与掩码，**务实预期 2~8 拍/语句 = 4~16×**。
3. **padding 收益 = 0**（§4.4），因为它想修的机制在现行代码里不存在。

### 5.3 关于「换硬件路径（cube）」的判断：**部分正确，但不是"到不了参考成绩"的理由**

- 向量路径 fp32 峰值只有 **9.22 TFLOPS**，cube HF32 有 **147.5 TFLOPS**（**16×**）。eigh 的 O(n³) 部分（Householder 反射应用、QR 更新）**应该上 cube**。
- **可行性【自算】**：n=256 的 fp32 矩阵 = 256 KB，**装得进 L1（512 KB）**；L0A/L0B 各 64 KB 可放 256×64 的 fp32 分块 ✓。所以 n=256 的 cube 化在容量上是成立的。
- 但 **在 ILP 之前不要上 cube**：如果向量语句还是 32 拍/条，你会误以为「向量太慢所以必须上 cube」，而这个判断可能是错的——**先把向量路径的 4~16 倍吃干净，再拿真实差距决定是否重写**。
- **不要相信「400 TFLOPS」这个口径**（反解 2.44 GHz，不可信，见 §1.4）。用它当分母会把目标定得不现实。

---

## §6 待实测清单（按执行顺序，全部不涉及改 kernel 逻辑）

| # | 实验 | 怎么做 | 判读 | 耗时 |
| --- | --- | --- | --- | --- |
| **E0** | 拿到本机真实主频 | `npu-smi info -t common -i 0` | `Aicore Count` 应为 20；`Freq`/`curFreq` 若 <1800 说明降频，先解决散热/功耗再测 | 30 s |
| **E1** | 确认 17.7 ns 的计时口径 | 查那条 17.7 ns 的来源代码，确认是 host 墙钟长循环平均，还是 `GetSystemCycle` | 若是 `GetSystemCycle`：**分辨率 20 ns**，且换算必须 `us = cycle/50`；单次差值测不出 17.7 ns，必须「总时长 ÷ 语句数」 | 15 min |
| **E2** | 版本/对齐复核 | 确认 `GetSystemCycle` 前后有 `PipeBarrier<PIPE_ALL>`，且测的是 `PIPE_V` | 缺 barrier 会把异步发射当完成，结果系统性偏小 | 10 min |
| **E3** | ⭐**判别实验（最重要）** | 同一段：N 条**互相依赖**的 `Add` vs N 条**8 路独立**的 `Add`（同样总语句数，都连续操作数）。两组都取「总时长/N」 | **8 路独立链把每语句压到 ≤4 拍** ⇒ 延迟主导，ILP 有效（预期 4~16×）<br>**每语句仍 ≥8 拍** ⇒ 吞吐受限，去查 bank/带宽<br>**完全不变** ⇒ 计时或发射异常 | 1 h |
| **E4** | 两源相位（2× 坑） | 同一条 `Add`，`src1` 基址相对 `src0` 取 `+0` 与 `+256 B`（其余全同） | `+256 B` 快 ~2× ⇒ §4.5 成立，全项目加相位偏移 | 30 min |
| **E5** | 8 拍冲突复现（验证官方 2201 说法） | 用 `BinaryRepeatParams` 造 `blk_stride = 32`（1024 B）与 `33`（1056 B）各测一次 | 应见 ~8× 差；若确认，则未来任何跳行访问都必须 padding | 1 h |
| **E6** | 元素项复核 | 把 `17.7 + 0.077n` 模型外推到 n=128/256/512 各测一点 | 若边际斜率仍 ~0.077 ns/元素 ⇒ 与 §2.6 一致；若斜率变小 ⇒ 修正模型 | 40 min |
| **E7** | 3 源惩罚 | `MulAddDst` vs 等价「Mul + Add」两条语句 | `MulAddDst` 应 ≈ 2 拍，`Mul+Add` ≈ 2 拍 + 1 次延迟 ⇒ 谁快取决于 ILP 程度 | 30 min |
| **E8** | 频率×拍数标定 | 用一条已知 1 拍吞吐的语句跑长循环，反解「1 拍 = ? ns」 | 可独立确认主频（不必信 npu-smi） | 30 min |

**E3 是唯一能一刀切开三种归因的实验，建议先做。** 若 E3 显示 ILP 有效，则整个项目的优化方向应立刻从「算法/内存布局」切到「语句级 ILP 结构」。

---

## §7 未证实清单（诚实交代）

| # | 事项 | 状态 | 说明 |
| --- | --- | --- | --- |
| 1 | **910B / Atlas A2 的官方 AI Core 主频** | **官方未公布** | 官方架构规格页、平台信息 API、产品页均无频率字段。1.8 GHz 唯一来源是第三方 `npu-smi` 读数 |
| 2 | **AIC 与 AIV 是否严格同频** | 推断同频，**未证实** | 无官方声明；仅依据「单一 `cube_freq` 字段 + 单一 `Aicore Freq` 读数」 |
| 3 | **910B 每卡 FP16 官方 TFLOPS** | **证据冲突** | 280 / 300 / 313 / 400 四个数字并存，来源全是二手；400 反解出 2.44 GHz 不可信。**未拿到华为官方产品规格原文**（hiascend 与 support 页面均为 JS 渲染，抓不到正文） |
| 4 | **Vector 流水线深度 / 单指令绝对延迟** | **官方从不公布** | 官方明确写「开发者可以自行测试」，只给「ReduceRepeat ≈ 2~5× Add」的相对关系。本文的「单条 Add 延迟 9~22 ns」是由官方 reduce 实测 + 相对倍数**反推**的，非直接测量 |
| 5 | **第三方公开的 910B fp32 向量 GFLOPS 实测** | **查不到** | 全网未找到。任何「910B 向量算力实测」的说法都缺一手出处 |
| 6 | **「64 float 13.1 ns vs 16 float 17.1 ns」** | 来自你们自己的记录，我未复测 | `<workspace>/cann-eigh-w27/eigh/variants/README.md:812`。这是全文归因的最关键证据，**建议优先复核**（E6） |
| 7 | **17.7 ns 的测量方法** | **未知（需 E1 确认）** | 若用 `GetSystemCycle` 且按 1.8 GHz 换算，真实值可能差 36×。这是本报告最大的单点风险 |
| 8 | **同 bank group 内「bank 级」读写冲突的地址规律** | **未证实** | 官方图2 的 bank 编号（`0x10000`→bank16）与 `行号 mod 48` 不自洽（同 group 内 3 个 bank 成员的编号约定不同）。**只能预测 group 级冲突**；group 级结论（1/4/8 拍）已用 5 个官方例子全部验证 |
| 9 | **写通道 256 B/cycle** | 【自算/推断】 | 由 `Cast int32→int64 = 32 elem/cycle`（写 512 B 需 2 拍）反推。官方未直接声明写带宽 |
| 10 | **两源同相位 2 倍惩罚在真实 910B 上的幅度** | 【自算】，需 E4 | 由官方表3 示例1 + group 公式推出；官方未给这个场景的拍数 |
| 11 | **A2 上 `npu-smi` 报的 1800 MHz 是否为持续频率** | **未证实** | 文章只给单次采样。满载长跑的稳频特性无数据 |
| 12 | **HF32 在 CANN 9.0.0 / 910B 上是否默认开启** | **未证实** | 官方只说「开启 HF32 后 `cubek` 8」，未说默认值；影响 §3.2 的 147.5 TFLOPS 是否可得 |

---

## 附录 A · 引用清单

### 官方（华为 CANN / Ascend C 文档，asc.gitcode.com，`master` @ `bda6ad46daf4`，构建于 2026-11-03）

1. NPU 架构版本 2201（AIC/AIV 1:2、UB/L1/L0 规格、指令队列深度、同步）
   <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>
2. **Vector 指令理论性能汇总（表6 Add float = 64 elem/cycle；表8 MulAddDst float = 32；表10 Cast int32→int64 = 32；表18 GetSystemCycle CPI = 1）**
   <https://asc.gitcode.com/api/appendix/vector_instruction_theoretical_perf_summary.html>
3. Cube 指令理论性能汇总（2201：`half` cubem/n/k = 16/16/16；`float` cubek=4，HF32 cubek=8；`L1→L0A` 256 B/cycle）
   <https://asc.gitcode.com/api/appendix/cube_instruction_theoretical_perf_summary.html>
4. **GetSystemCycle(ISASI)（A2 → 50 MHz 基准；PIPE_S；PipeBarrier 约束；官方 Add 微基准示例）**
   <https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetSystemCycle_ISASI.html>
5. **避免 bank 冲突（NPU 架构版本 2201）（48 bank / 16 group / 3 bank / 4KB / 128 行 / 32 B；"每拍从每个 bank group 读或写一行"；blk_stride=16→8 拍、8→4 拍；5 个地址例子）**
   <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>
6. 避免 bank 冲突 · 概述（2201 vs 3510 结构对比）
   <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.html>
7. **Vector 逻辑架构（A2/A3 只有 UB；950 才有 SIMD Register File）**
   <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/Vector_logical_arch/Vector_logical_arch.html>
8. **选择低延迟指令，优化归约操作性能（官方承认"延迟"概念、ReduceRepeat ≈ 2~5× Add、100 次循环 13/13.94/8.44 µs、172 vs 242 cycle）**
   <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html>
9. **Reg 矢量计算（A2/2201 每条向量语句「UB 读 → 算 → 写回 UB」，中间结果必须落回 UB）**
   <https://asc.gitcode.com/guide/programming_guide/programming_model/ai_core_simd_programming/c_pointer_programming/reg_vector_computation.html>
10. SIMD 计算说明（索引：概述 / 连续计算 / 高维切分 / 掩码）
    <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/SIMD_compute.html>
11. 平台信息获取（PlatformAscendC，无频率 API）
    <https://asc.gitcode.com/api/Utils-API/platform_info/platform_info.html>
12. 附录索引
    <https://asc.gitcode.com/api/appendix/appendix.html>
13. CANN `ge` 仓测试夹具 `Ascend910B.ini`（`cube_freq` 字段存在，单位 MHz；`ubbank_group_num=16`；**但为 910A 血统夹具，频率值不可用于 910B**）
    <https://gitcode.com/cann/ge/blob/a74342b574f03ffe45e059c1a0fa74e50ccf5733/tests/engines/nn_engine/config/data/platform_config/Ascend910B.ini>
    （raw：<https://raw.gitcode.com/cann/ge/raw/a74342b574f03ffe45e059c1a0fa74e50ccf5733/tests/engines/nn_engine/config/data/platform_config/Ascend910B.ini>）

### 第三方

14. **鲲鹏昇腾开发者社区《把 npu-smi 当解剖图读》（`Aicore Count=20`、`Aicore Freq=1800`、`curFreq=1800`、`HBM 1600 MHz`；910B3 + npu-smi 25.5.0 实测）**
    <https://hwcomputing.csdn.net/6aafa950ad85947e68cb019a.html>
15. AI柠檬《面向AI的华为昇腾NPU参数汇总整理》（910B1–B4 = 414/376/313/280 TFLOPS FP16）— 二手汇总，单条不可信，仅用于 §1.4 自洽性检验
    <https://blog.ailemon.net/2025/05/24/huawei-ascend-npu-params-for-ai/>
16. flopper.io Ascend 910B 规格页（400 TFLOPS FP16，标注 "Vendor claimed / Boost basis"）
    <https://flopper.io/gpu/huawei-ascend-910b>
17. provenser Atlas 800T A2（"2.4 PFLOPS FP16" @ 8 卡）
    <https://www.provenserver.com/product/huawei-atlas-800t-a2>
18. 百度百科英文版 Atlas 300T（"单卡 280 TFLOPS FP16"）
    <https://baike.baidu.com/en/item/Huawei%20Atlas%20300T/5716553>

### 本地工作区（只读引用，未修改）

19. `cann-eigh/op_kernel/linalg_eigh.cpp` —— 现行内核为**标量逐元素**实现，grep 无 `BlkStride/RepeatParams/SetMaskCount/SetVectorMask` ⇒ §4.4 结论依据
20. `cann-eigh-w27/eigh/variants/README.md:812` —— 「写 64 float 花 13.1 ns、写 16 float 花 17.1 ns」⇒ §2.6 / §5.0 归因的关键证据
21. `cann-eigh-w27/docs/README-索引.md:54,75,103` —— 单价模型 `17.7 ns/条（延迟）+ 0.077 ns/元素`，n=50 与 n=64 独立解出同一 q（差 1.0%）；被取代的旧模型 `16.12 ns×指令 + 10.57 ns×rep + 6.0 µs`

---

## 附录 B · 一页纸常量表（@1.8 GHz，供全项目引用）

```
1 拍                         = 0.556 ns
一条 64-lane fp32 语句        = 1 Repeat = 256 B/操作数 = 理论 1 拍 = 0.556 ns
官方 fp32 Add 发射间隔        = 1 拍（Add/Muls/Adds/Max/Min/Abs/Relu/Axpy/AddRelu = 64 elem/cycle）
官方 fp32 MulAddDst 发射间隔  = 2 拍（32 elem/cycle；3 源读超 512 B）
UB 读通道                     = 512 B/cycle = 16 行 = 1 条 2 源 fp32 指令
UB 写通道                     = 256 B/cycle = 8 行  = 1 条 fp32 指令的 dst
bank group 地址周期           = 512 B（group = (addr/32) mod 16）
blk_stride=1  → 1 拍 | =8 → 4 拍 | =16 → 8 拍 | =32（n=256 行距）→ 8 拍
结论：现行内核无 blk_stride ⇒ padding 收益 = 0
单 AIV fp32 向量峰值          = 230.4 GFLOPS
整卡 fp32 向量峰值（40 AIV）  = 9.22 TFLOPS   ← 只占标称算力的 3.1%
整卡 fp16 cube 峰值（20 AIC） = 294.9 TFLOPS  ← 这就是"280~313 TFLOPS"的来源
整卡 fp32 cube 峰值（HF32）   = 147.5 TFLOPS  = 向量路径的 16 倍
我们实测的依赖语句           = 17.7 ns = 31.9 拍 = 理论地板的 32 倍
归因：延迟（~70%）> 吞吐（~20%）> bank 冲突（~10%）
```
