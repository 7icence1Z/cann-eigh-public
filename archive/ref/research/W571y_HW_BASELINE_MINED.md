# W571y · 一手资料挖掘：910B 硬件基线 + CANNJudge 判分规则定论 + 三条官方优化条目

> **性质**：一手资料逐字挖掘笔记（不是综述，不做推测；无原文者一律写"原文无此数据"）。
> **挖掘日期**：2026-11-03（北京时间 23:58 采样）
> **挖掘对象（全部读原文）**
> 1. `github.com/SOLECA794/MhcHeadCollapse` @ HEAD —— 根目录 `Ascend910B硬件性能模型与延迟参考.md`（359 行）、`CANNJudge计时与得分规则.md`（354 行），及交叉核验用的 `FACTS.md`（1185 行）、`PITFALLS.md`、`docs/PLAYBOOK.md`、`docs/archive/实测结果汇总.md`、`迭代优化记录.md`、`赛题.md`、`cannjudge-submit-plaintext/`
> 2. **★ 本轮新增一手源（比上面两份仓库文档更硬）**：CANNJudge **官方 API，免登录直取原始 JSON** —— 题目详情与排行榜，见 §2.2
> 3. 官方 NPU 架构版本 3510 规格页 <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html>
> 4. 官方博客《API 使用优化》<https://bbs.huaweicloud.com/blogs/438903>
> 5. 官方博客《搬运优化》<https://bbs.huaweicloud.com/blogs/434779>
> 6. 《基于 Ascend C 的 Matmul 算子性能优化最佳实践》<https://www.cnblogs.com/huaweiyun/p/18469484>（= 华为云 blogs/433080 转载）
>
> **禁令遵守**：只写了本文件；未改任何 kernel 源码；未提交任何东西；未安装任何 Python PDF 库；未用 Acrobat（本轮资料全为 HTML/Markdown/JSON，无 PDF）。

---

# ★ 最终交付物：一句话定论

> **「一次坏的提交，会不会把榜单分数从 36.46 打成 0.00 且无法恢复？」**
>
> **会打成 0.00，但【可以恢复】—— 所以答案是否定的：不是"无法恢复"。**
>
> 拆成三句，每句都有实时 API 硬证据：
> 1. **坏提交确实变 0.00 并占据榜位**：eigh 榜 rank 22「Purs / 致远队」，submission `6ae1b0521dac5d235b37b68a`，`status: "Runtime Error"`，第 1 个 testcase `Runtime Error`、**其余 11 个 `Skipped`**、12 个 `time` 全 0、`score: 0`，`create_time 2026-10-28T08:20:34Z` —— **至今（11-03）仍以 0 分挂在榜上**。
> 2. **但它会被下一次成功提交直接替换**：`ranking_submission_mode = "latest"`（两道题都是）。硬证据双份：① 仓库自己的表 `实测结果汇总.md:29-32` 记 CE `6aa4ec50` → 榜显示 0 分 → 下一次 `6aa4f15a` → **33.82 回到在榜**；② 我们自己的 kkio- 在榜条目已从 09-08 的提交**被 09-14 的新提交覆盖**（§2.6）。
> 3. **真正不可逆的是另一件事**：`tbest` 只降不升，历史成绩被**追溯重算**且**无法恢复**。kkio- 在榜时间从 5.72/4.56/4.28/4.32/7.74 优化到 5.56/5.44/4.22/4.40/7.94，分数却从 **37.97 → 37.02 → 现值 29.78**，纯粹因为全榜 tbest 掉到 1.52/1.52/2.06/2.12/2.96。**这部分掉下去就再也回不来。**
>
> **唯一真正的"事实性不可恢复"情形**：坏提交发生在**赛题截止前的那一次**、且来不及再交。
> eigh 的 `end_time = 2026-11-06T04:00:00Z`（≈ 北京时间 **11-06 12:00**），距采样时刻**还有约 2.5 天**，足够 2~3 轮"提交→验证→再提交"的恢复窗口（按 429 冷却 45~80 s 计，瓶颈是每次评测 60~90 s，不是限流）。
> → **操作结论：可以放心提交试验版，但不要把最后一次提交留给未验证的版本；提交后必须立刻 `GET /api/submissions/{id}` 确认 `score` 与 `testcase_status`。**

---

## §0 七行摘要

1. **这批资料里最有用的一条硬件常数**：AIV 核内 **Vector 指令队列深度 = 32、MTE2 = 16、MTE3 = 16**（官方 3510 规格页「指令队列深度」表；AIC 侧则是 Cube 16 / MTE1 32 / FixPipe 32 / Vector 0），这是"手动展开提高 ILP"的**硬上限**，不是经验值。
2. 仓库两份文档确实是**一手实测**（910B4 / `/dev/davinci6` / CANN 8.5.0 / host nproc=1），但**全部是单核或 ≤8 核口径**（BlockDim=1 或 8），**没有一条是 20 核/40 AIV 满载**——"109 GB/s""1.72 µs 启动开销"是**单 AIV 核**常数。
3. `scalar 地板 ≈ 4 µs` 是**框架固有**（TinyH4 3.9 / PATH2 4.0 两路径互证），探针已证明**不在算子代码里**，可削上限仅 ~1.3 µs。
4. **判分公式已被我用实时官方 API 逐位复现 5 次（误差 0.00）**：`score = (1/n)·Σᵢ 100/(1+log₁.₅(tᵢ/tbestᵢ))`，n = 该题 testcase 数。仓库 F2.1s 的"6 族公式全部失败"是**拟合族选错**（它试的全是"幂/log 求和再线性"，没有一族是"对数倒数"），**不是公式错**。
5. **`ranking_submission_mode = "latest"` 已实测确认为"最新覆盖"，F2.1s 的"计分取历史最优提交"被证伪**：kkio- 在榜条目从 09-08 的提交 → 09-14 的新提交，分数由 33.82 级掉到 29.78，**更差的分覆盖了更好的分**。
6. `SyncAll` / `CrossCoreSetFlag` 跨核同步时延：**原文无任何数据**（官方页只给语义与计数器上限 15，零时间数字；仓库只测了**核内** 6 对 SetFlag/WaitFlag ≈ 0 µs）。
7. `DataCopyPad`/`DataCopy` 固定开销：**只有间接数据**——GM→UB 启动开销实测 **1.72 µs**（288 B 时），官方博客只给"单次 ≥16 KB 才接近峰值""512 B 对齐最坏差 30%"两条定性阈值，**没有任何 µs 级常数表**。

---

## §1 硬件常数总表 ★

**读表约定**
- **出处 A** = 官方 NPU 架构 3510 规格页（章节名给出）
- **出处 B** = 仓库 `Ascend910B硬件性能模型与延迟参考.md`（`L<行号>`）
- **出处 C** = 仓库 `FACTS.md`（`F<条目> L<行号>`）
- **可信度**：🟢 官方原文 ｜ 🟡 一手实测（本项目自测） ｜ 🟠 官方估算/经验值 ｜ 🔴 换算/推导 ｜ ⚫ 未核实

### 1.1 芯片级

| 量 | 值 | 单位 | 出处 | 可信度 | 备注 |
|---|---|---|---|---|---|
| 架构 | Da Vinci，`__NPU_ARCH__` = 3510（DAV_2201 系列） | — | B L18；A 全页 | 🟢 | |
| AIC : AIV 核配比 | **1 : 2** | — | A「硬件架构图」原文"**AIC核与AIV核配比为1：2**"；B L19 | 🟢 | 每个核有**自己的 Scalar 单元**，能独立加载代码段 |
| 实测机器 | **910B4**，`/dev/davinci6`（**不是 0**） | — | C F2.1d L136-137；B L276；`实测结果汇总.md` L131 | 🟡 | |
| 实测 AI Core 数（npu-smi 口径） | **20** | 个 | C F2.1d L137；`实测结果汇总.md` L132 | 🟡 | ⚠ C F3.10 L138-140 修正：**20 不是硬上限**，`block_dim=32` 有效、正确性 PASS，但 Case5 反而慢（12.70 vs 11.13 µs） |
| 实测频率 | 空闲 **800 MHz** / 满载 **1650 MHz** | MHz | `实测结果汇总.md` L133；B L285；C F3.8 L1103 | 🟡 | |
| 主频（型号范围） | 1.5–1.8 GHz（Atlas A2 约 1.8） | GHz | B L20 | ⚫ | 标🟡社区来源，**与实测 1.65 GHz 冲突，见 §7-C7** |
| 实测 HBM 容量 | **32768 MB** | MB | `实测结果汇总.md` L134；C F2.1d L141 | 🟡 | 仓库另一处写"64 GB"（B L22）是 SKU 规格表值 |
| HBM 容量（规格表） | 64 GB | GB | B L22 | ⚫ | |
| HBM 带宽（全芯片） | 1.2–1.6 TB/s | — | B L23 | ⚫ | B L301 自判"对单核算子无参考意义" |
| FP16 总算力 | 约 320–400 TFLOPS（SemiAnalysis 376） | — | B L21 | ⚫ | |
| 制程 | 7 nm（中芯 N+2） | — | B L24 | ⚫ | |
| 实测 PCIe 带宽 | H2D **23.5** / D2H **21.0**（64 MB 块） | GB/s | C F2.1d L182 | 🟡 | 原文强调"**不是** HBM 带宽" |

### 1.2 计算单元

| 量 | 值 | 单位 | 出处 | 可信度 | 备注 |
|---|---|---|---|---|---|
| Vector 吞吐 | **256 字节 / 拍** | B/cycle | A「计算单元>Vector计算单元」"每拍可处理256字节的数据"；B L34 | 🟢 | 256 B × 1.8 GHz = **460.8 GB/s**（**计算**吞吐，非访存带宽）B L42 |
| Vector 数据来源 | **SIMD Register File**（不直读 UB） | — | A 同节"数据来源来自于Register"；B L35 | 🟢 | |
| Vector 类型 | U8/U16/U32/S8/S16/S32/BF16/FP16/FP32 | — | A 同；B L36 | 🟢 | |
| Vector 掩码传递（3510 特有） | 高维切分接口掩码值转为 **MaskReg** 传入；2201 从掩码寄存器读 | — | A 同节 | 🟢 | 仓库**漏了**这条 |
| Cube 吞吐 | 一拍 **16×16×16** fp16；int8 为 **16×32 × 32×16** | — | A「计算单元>Cube计算单元」 | 🟢 | |
| Cube 可访问存储 | 仅 L0A / L0B / L0C | — | A 同节 | 🟢 | |
| Scalar 类型 | U16/S16/U32/S32/U64/S64/FP64 | — | A「Scalar单元」；B L38 | 🟢 | 官方补充：Aux Scalar 处理 `SIMD_VF` **函数内**标量，主 Scalar 处理**函数外**标量 |
| Scalar 功能 | 循环控制、分支、地址/参数计算、基本算术 | — | B L37 | 🟢 | 仓库为归纳 |
| **Scalar 指令延迟/吞吐** | **原文无此数据** | — | B L132 自列缺口；A 全页无 | — | 🔴 **§8 缺口 1** |

### 1.3 存储单元（官方完整表；仓库漏了 5 项）

| 存储 | 容量 | 对齐 | 核函数侧常量 | 出处 | 可信度 |
|---|---|---|---|---|---|
| Global Memory | — | 1 Byte | — | A「存储单元>参数规格」 | 🟢 |
| **UB (Unified Buffer)** | **256 KB** | **32 Byte** | `ASC_UB_SIZE = 248*1024 + BISHENG_VF_STACK + ASC_UB_RESERVE` | A；B L50 | 🟢 |
| L1 Buffer | **512 KB** | 32 Byte | `ASC_L1_SIZE = 512*1024` | A；B L51 | 🟢 |
| **L0A Buffer** | **64 KB** | **512 Byte** | `ASC_L0A_SIZE = 64*1024` | A | 🟢 ⬅ 仓库漏 |
| **L0B Buffer** | **64 KB** | **512 Byte** | `ASC_L0B_SIZE = 64*1024` | A | 🟢 ⬅ 仓库漏 |
| **L0C Buffer** | **256 KB** | **64 Byte** | `ASC_L0C_SIZE = 256*1024` | A | 🟢 ⬅ 仓库漏 |
| **BiasTable Buffer** | **4 KB** | 64 Byte | `ASC_BT_SIZE = 4*1024` | A | 🟢 ⬅ 仓库漏 |
| **Fixpipe Buffer** | **4 KB** | 64 Byte | — | A | 🟢 ⬅ 仓库漏 |

**寄存器规格（官方表，与仓库逐项一致）**

| 寄存器 | 大小 | 数量 | 出处 | 可信度 |
|---|---|---|---|---|
| 矢量数据寄存器（RegTensor，VL = 256 B） | 256 B | **32** | A「存储单元>寄存器规格」；B L52 | 🟢 |
| 掩码寄存器（MaskReg，VL/8 = 32 B） | 32 B | **8** | A；B L53 | 🟢 |
| 地址寄存器（AddrReg） | 4 B | **8** | A；B L54 | 🟢 |
| 非对齐搬入寄存器（UnalignRegForLoad） | 32 B | **4** | A；B L55 | 🟢 |
| 非对齐搬**入出**寄存器（UnalignRegForStore） | 32 B | **4** | A；B L56（仓库误写"搬出"） | 🟢 |

**UB 可用量编译选项（官方原文）**

| 选项 | 效果 | 常量 | 代价（官方原文） |
|---|---|---|---|
| `--cce-disable-vf-stack-reserved-ubuf` | 释放 6 KB SIMD VF 栈空间 | `BISHENG_VF_STACK = 6K` | "编译器无法再使用该空间缓存寄存器溢出数据，开发者需确保不发生寄存器溢出" |
| `--cce-disable-asc-reserved-ubuf` | 释放 2 KB 系统 UB | `ASC_UB_RESERVE = 2K` | "上述 API 不可用，调用时会产生编译错误" |

> **可算出的精确上限（官方，比仓库精确）**
> - SIMD 全开：`248 + 6 + 2 = **256 KB**`
> - SIMD+SIMT 全开：`248 + 6 + 2 − 32 = **224 KB**`（需划 32~128 KB 作 Data Cache）
> - 仓库 B L66 写"**224 KB 以下**" → 官方是**正好 224 KB**，仓库偏保守。

### 1.4 数据通路带宽（官方表，仓库复制正确）

| 源 → 目的 | 流水 | B/cycle | @1.8 GHz | 出处 | 可信度 |
|---|---|---|---|---|---|
| L1 → L0A | `PIPE_MTE1` | **256** | 460.8 GB/s | A「不同数据通路的带宽」；B L74 | 🟢 |
| L1 → L0B | `PIPE_MTE1` | **256** | 460.8 GB/s | A；B L75 | 🟢 |
| **L1 → UB** | `PIPE_MTE1` | **128** | **230.4 GB/s** | A；B L76 | 🟢 |
| **UB → L1** | `PIPE_MTE3` | **128** | **230.4 GB/s** | A；B L77 | 🟢 |
| L0C → UB | `PIPE_FIX` | **128** | 230.4 GB/s | A；B L78 | 🟢 |
| L0C → L1 | `PIPE_FIX` | **128** | 230.4 GB/s | A；B L79 | 🟢 |
| **GM ↔ UB** | MTE2 / MTE3 | **官方表无此行** | — | A（表仅 6 行）；B L83 已指出 | — |
| GM 访问延迟（社区估算） | ~1 μs | — | B L85 | ⚫ | 非官方 |
| UB 访问延迟（社区估算） | ~1 ns | — | B L85 | ⚫ | 非官方 |

### 1.5 ★ 指令队列深度（回答"ILP 展开上限"）

**官方原文表（A「指令队列深度」节，引导语："以下是计算单元和搬运单元的指令队列深度："）**

| 指令序列 | **AIC 核内** | **AIV 核内** |
|---|---|---|
| Vector 指令序列 | **0** | **32** |
| Cube 指令序列 | **16** | 0 |
| MTE1 指令序列 | **32** | 0 |
| MTE2 指令序列 | **16** | **16** |
| MTE3 指令序列 | 0 | **16** |
| FixPipe 指令序列 | **32** | 0 |

- 仓库 B L93-95 只抄了 AIV 三行，**漏了 AIC 整张表** → 外人易误以为 AIC 也是 32/16/16。
- 仓库的解读（B L97，**非官方原文**）："Vector 队列 32 意味着最多可预取 32 条向量指令；MTE2 队列 16 意味着最多 16 个并发 DMA 请求。小算子优化时，**指令数是否超过队列深度**是判断'是否受发射带宽限制'的依据。"

### 1.6 UB bank 冲突规则（官方 vs 仓库）

| 项 | 官方原文 | 仓库 | 一致？ |
|---|---|---|---|
| 单拍能力 | "同一个 bank group 单拍支持**两次读操作**，或**一次读+一次写**；**不支持**同一 bank group 单拍两次写" | B L107"最多 2读0写 或 1读1写" | ✅ 等价 |
| 端口数量 | 官方**未说**端口数 | B L106"每个 bank group 有**两组读口和两组写口**" | ⚠ 仓库多写了端口数 |
| 读读冲突 | 两个读操作访问同一 bank，**或两个以上读操作**访问同一 bank group | B L115 同 | ✅ |
| 写写冲突 | 多个写操作同时访问同一 bank group | B L114 同 | ✅ |
| 读写冲突 | 读+写同时访问同一 bank | B L113 同 | ✅ |

> 3510 相对 2201 的差异（官方新信息）：**同一 bank group 单拍支持两次读**，2201 不支持。

### 1.7 ★ 实测常数（一手 microbenchmark，最可复用）

> **测试环境（必须一起引用）**：实机 **910B4，`/dev/davinci6`，CANN 8.5.0，host `nproc=1`（单核 CPU）**。出处 B L276-278；`实测结果汇总.md` L5。
> **方法**：`msprof --ai-core=on --task-time=on` 采 `op_summary_*.csv` 的 `aiv_scalar_time(us)` 等列 + **探针阶梯差分**（逐层掏空代码看某列变化）+ `aclrtEventElapsedTime` 双口径 bench（streamed / percall）+ **OJ NOP 标定**（插空循环五连提交）。出处 B L282-286/L296-310；C F2.1e L208-209；C F2.1p L563-569；C F3.8 L1090-1091。

| 量 | 值 | 出处 | 可信度 | 完整上下文 |
|---|---|---|---|---|
| **框架 scalar 地板** | **~3.9 ~ 4.0 μs** | B L284；C F2.1p L568-574；C F2.1q L607-608 | 🟡 | 掏空全部自有标量后的 `aiv_scalar_time`（TinyH4 3.9 / PATH2 4.0，**与路径/shape 无关**）。探针阶梯：v116 5.13 → 探针1 4.45（−0.77）→ 探针2 **3.90**（−0.55）→ 探针3 4.00（±0），8 次采样取中位 |
| ↳ 该地板性质 | **不在算子代码里** | C F2.1p L575-577 | 🟡 | "探针3 已掏空：标量访问、FMA、同步 flag 全无，剩余只有 DMA + 向量指令发射 + 框架调度。这 ~3.9μs 是**向量指令发射开销/框架固有的 scalar 计数**，代码层不可削" |
| ↳ 可削上限 | **~1.3 μs**（= x-unpack+FMA 0.77 + gate 读 0.55） | C F2.1p L573-574 | 🟡 | 仅 TinyH4 路径 |
| **DMA 启动固定开销** | **~1.72 μs**（288 B） | B L297；C F2.1f L231-232 | 🟡 | "Case1 mte2 = 1.721μs 但数据仅 288B → 该 1.72μs 是**固定启动开销**，不是带宽受限"（288B/1.72µs = 0.17 GB/s，荒谬） |
| **单 AIV 核 GM→UB 有效带宽** | **109 GB/s** | B L298；C F2.1f L215-222 | 🟡 | Case5：x(128KB)+w(256KB)=**384 KB**，mte2 **3.611 μs** → 109 GB/s。**分母是 8 个 block 合计总量 ÷ 单核 mte2 时间** |
| ↳ 与旧估算偏差 | 旧值 200 GB/s **高估 83%** | C F2.1f L222 | 🟡 | "F2.6 用的 200GB/s 是估算值，实测只有 109" |
| **小数据量搬运时间与数据量无关** | mte2 **1.7~3.6 μs** 几乎不随数据量变 | B L299 | 🟡 | "**小数据量（≤384KB）**：mte2 时间几乎与数据量无关，**启动开销主导**，带宽远未饱和" |
| ↳ 决策含义 | 目标是**减少 DMA 启动次数**，不是提高带宽利用率 | B L301-302 | 🟡 | |
| **msprof 分项（v116，Case1 4,4,1，BD=1）** | TaskDur **7.82**；**scalar 3.319（46%）**；vec 0.554（8%）；mte2 **1.721（24%）**；mte3 0.003 | C F2.1e L193-196；`实测结果汇总.md` L52 | 🟡 | µs；`--task-time=on --ai-core=on` |
| **msprof 分项（v116，Case5 8,128,8，BD=8）** | TaskDur **15.14**；**scalar 5.473（39%）**；vec 2.231（16%）；mte2 **3.611（26%）**；mte3 0.153 | C F2.1e L193-196；`实测结果汇总.md` L53 | 🟡 | |
| **msprof 分项（v119 @8.5，Case5 8,128,32）** | **scalar 38.6~40.3%**；**mte2 32.5~33.0%**；**vec 仅 9.5%**；icache_miss 6.3~6.4% | C F3.10 L1161-1165 | 🟡 | "⚠️ 受限（验证 F2.1e 历史'39~46%'）" |
| ↳ 汇总区间 | scalar **38~46%** / mte2 **24~33%** / vec **8~16%** / icache_miss **6.3~6.4%** | 上三行合并 | 🟡 | ⚠ "mte2 **33%** / vec **9.5%**"只对应 **F3.10 那一次**（Case5 8,128,32）；F2.1e 两次是 mte2 24~26% / vec 8~16%。**不同 shape/版本，不能拼成一行** |
| **标量→向量优化实测** | **Case5 OJ 8.58 → 7.94 μs**，Case3 **4.46 → 4.22** | C F3.11 L1172-1182；`STATUS.md` L8/L33 | 🟡 | **是 v121"向量 sigmoid 批处理"**，不是泛指"标量→向量"。改动："group 路径 phase 3，单处：n 次 `ScalarSigmoid`（各含 ~10 条标量乘加泰勒 exp）→ gate 打包进 UB 后 **1 次向量 `Exp`**（Muls 取负 + Exp + 标量读回）"。提交 `6aa7ea06`，5/5 Pass。msprof：scalar **40.3%→34.8%**，但 **mte2 33%→39.9%** 成新第一瓶颈 |
| **频率热身** | 前 ~25 次慢 2~3 倍（**14 → 4.4 μs**），**800 → 1650 MHz** 升频 | B L285；`实测结果汇总.md` L84-89 | 🟡 | 1220 次序列：1~5 次 14.0~14.9；6~21 次 7.2~7.5；22~25 陡降；26~1220 次 **4.3~4.5（99.5%）** |
| **Task Duration 抖动** | 同一二进制 **±2 μs 双峰（7.5 / 10.9）** | B L286 | 🟡 | "对比实验必须多采样取稳态" |
| ↳ 双峰勘误 | "mte2 双峰（0.85/3.5）实为该**热身曲线的采样切片**" | `实测结果汇总.md` L91-92 | 🟡 | ⚠ **推翻** FACTS F2.1q 的"mte2 双峰是独立机制问题" |
| **核内同步 flag 对（6 对）** | **≈ 0 µs** | B L311；C F2.1p L569 | 🟡 | 探针3 差分（3.90 → 4.00，反而 +0.1）；"与社区'同步有固定开销'认知相反——小数量时可能被流水掩盖" |
| **TinyH4 x-unpack + FMA** | **0.77 μs/批** | B L309；C F2.1p L567 | 🟡 | 探针1 差分 |
| **TinyH4 gate GetValue（4 次/行）** | **0.55 μs/批** | B L310；C F2.1p L568 | 🟡 | 探针2 差分 |
| **TinyH4 sigmoid 段标量（9 次 UB 访问/行）** | **≈ 0 μs** | B L308；C F2.1p L566 | 🟡 | v117 实验 9→1 次/行**无收益**："'GetValue/SetValue 延迟高'的原则在**总量小时不成立**" |
| **host 侧 launch+sync** | **12.2~16.3 μs**（单核 CPU） | B L321；C F2.1g L240-248 | 🟡 | per-call 减 streamed |
| **per_call 抖动** | **±6.5%**（极差 2.19 µs） | B L322；`汇总` L122 | 🟡 | |
| **streamed 抖动** | **±1.4%**（极差 0.12 µs） | B L323；`汇总` L123 | 🟡 | "推荐用于 A/B 对比" |
| **streamed 固定底噪** | **~4.4 µs** | B L324；`汇总` L124 | 🟡 | 小 shape 恒定；5.2 MB 才增到 11.09 |
| **OJ NOP 标定斜率** | **4.94/4.95/4.83 ns/iter**（Case3/4/5），≈ **8.2 cyc/iter @1.65 GHz** | C F3.8 L1094-1104 | 🟡 | 五连提交（0/100/500/1000/5000 iter），**R²=0.998~1.000**。Case1/2 斜率≈0（R²=0.72/0.42），NOP 只插主类 `Process()`，而 Case1/2 走 TinyH4 独立类 |
| **OJ 单次评测噪声** | **±0.6 µs** | C F3.8 L1109-1110；`PLAYBOOK.md` L26 | 🟡 | "小幅优化（<1μs）的单次提交不可分辨" |

### 1.8 吞吐一览（把上面拆开，方便算理论下限）

| 单元/通路 | 吞吐 | @1.65 GHz（实测频率） | @1.8 GHz | 出处 |
|---|---|---|---|---|
| AIV Vector 计算 | 256 B/cycle | 422.4 GB/s | 460.8 GB/s | A / B L42 |
| AIC Cube 计算 | 16×16×16 fp16 / cycle（8192 MAC/cycle） | — | — | A |
| L1 → L0A / L0B（MTE1） | 256 B/cycle | 422.4 GB/s | 460.8 GB/s | A / B |
| L1 → UB（MTE1） | 128 B/cycle | 211.2 GB/s | 230.4 GB/s | A / B |
| UB → L1（MTE3） | 128 B/cycle | 211.2 GB/s | 230.4 GB/s | A / B |
| L0C → UB（FIX） | 128 B/cycle | 211.2 GB/s | 230.4 GB/s | A / B |
| L0C → L1（FIX） | 128 B/cycle | 211.2 GB/s | 230.4 GB/s | A / B |
| **GM → UB（实测，单核）** | **109 GB/s** | 109 GB/s | 109 GB/s | C F2.1f |

> ⚠ **量级悖论（原文未解释）**：实测 GM→UB 仅 109 GB/s，而 L1→UB 官方就有 211~230 GB/s。若数据来自 HBM，109 GB/s 略高于"全芯片 1.2~1.6 TB/s ÷ 20 核 ≈ 60~80 GB/s/核"的均分值——说明这 8 个 block 抢到了高于平均的 HBM 带宽。**此段为推导，非原文。**

---

## §2 ★ 判分规则定论（目标 6，本轮最高优先级）

### 2.1 先说结论：所有"冲突"其实分属三个不同层次

之前看到的矛盾之所以混乱，是因为把**三件不同的事**当成了一件事：

| 层次 | 谁定的 | 是否随题变化 | 我们的证据 |
|---|---|---|---|
| **① 平台聚合语义**（公式、等权平均、tbest 动态、全过才计分） | CANNJudge 平台代码 | ❌ 全站统一 | 实时 API，5 次逐位复现（§2.7） |
| **② 题目元数据**（`score_mode`、`iterations`、`ranking_submission_mode`、testcase 个数） | 每题配置 | ✅ 逐题不同 | 实时 API 原始 JSON（§2.2） |
| **③ 赛事规则**（晋级、决赛名额、赛程） | 赛事组委会文件 | ❌ 赛事级 | **本仓库无任何依据**（§2.8） |

**大部分"冲突"落在第 ② 层 —— 是两道路号不同的题被拼到了一起，因此并不矛盾。**

### 2.2 一手铁证：CANNJudge 官方 API 免登录原始 JSON

> 获取方式：直接 `GET`，**无需登录、无需 token**。两条命令即可复现：
> ```
> https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19            # eigh 题目详情
> https://cannjudge.cn/api/problems/6a7c23a6a52e0f540a8a1779            # MhcHeadCollapse 题目详情
> https://cannjudge.cn/api/problems/{pid}/ranking?page=N&size=M          # 排行榜（分页参数是 page/size，current 会被忽略）
> ```

#### A. eigh —— `problemId = 6ae1a7d01dac5d235b315a19`

| 字段 | 值（逐字） |
|---|---|
| `_id` | `6ae1a7d01dac5d235b315a19` |
| `ID` | `2913` |
| `name` / `canonical_name` | `eigh__v2` / `eigh` |
| `title` | 实对称矩阵谱分解算子 eigh |
| `version_no` / `version_label` | `2` / `v2` |
| `cloned_from_problem_id` | `6ab0ff0ab0477ec41e34ea53` |
| `contest_id` | `6aa3bb4f2d3dd2c5aeab7eef` |
| **`score_mode`** | **`1`** |
| **`iterations`** | **`5`** |
| **`ranking_submission_mode`** | **`"latest"`** |
| **`testcases` 数组长度** | **12**（ID `23889`~`23900`，全部 `"type":"default"`、`"baseline":null`） |
| `cann_version` | `"9.0.0"` |
| `use_baseline` / `enable_cannlab` | `false` / `false` |
| `difficulty` | `4` |
| `start_time` / `end_time` | `2026-10-28T07:40:00.000Z` / **`2026-11-06T04:00:00.000Z`** |
| 精度要求（原文） | 特征值 `atol ≤ 1e-4`、`rtol ≤ 1e-4`；`‖QᵀQ − I‖_F ≤ 1e-4`；`‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F` |
| 维度约束（原文） | `n ∈ [1, 512]`，batch 维大小 `∈ [1, 64]`；特征值互不相同（最小间隔 ≥ 1e-4·‖A_eff‖₂） |

#### B. MhcHeadCollapse —— `problemId = 6a7c23a6a52e0f540a8a1779`

| 字段 | 值（逐字） |
|---|---|
| `_id` | `6a7c23a6a52e0f540a8a1779` |
| `ID` | `305` |
| `name` / `canonical_name` | `mhcheadcollapse` / `mhcheadcollapse` |
| `title` | 【C组中等题】MhcHeadCollapse 算子（mHC四路归一） |
| `version_no` | `1` |
| `contest_id` | `6a7bf0c0a52e0f540a88e260` |
| **`score_mode`** | **`0`** |
| **`ranking_submission_mode`** | **`"latest"`** |
| **`testcases` 数组长度** | **5**（ID `8213`~`8217`） |
| `cann_version` | `"8.5.0"` |
| `difficulty` | `1` |
| `create_time` | `2026-08-12T07:41:26.089Z` |

> ⚠ **`iterations` 字段**：eigh 明确 `5`；MhcHeadCollapse 的该字段落在本次抓取的截断区，**未直接看到**（同在 `use_baseline` 附近），标记为未确认 —— 不要猜。

### 2.3 对照表：「我方官方证据」vs「仓库证据」

| # | 我方官方证据（来源：官方站 `docs/功能参考/07-赛事与题单管理.md` L171/L173/L340 + API） | 仓库证据（文件:行） | 判定 | 依据 | 置信度 |
|---|---|---|---|---|---|
| 1 | 「全量测试：所有测试点必须全部通过才得分，否则 0 分」 | `CANNJudge计时与得分规则.md:34` 「**所有测试点精度全部通过**才会计入性能分」 | ✅ **一致** | 两边同义；且被 API 实测佐证：eigh `Purs` 第 1 case RE，其余 11 个 `Skipped`，`score: 0`（§2.7-D） | 高 |
| 2 | 该题 `score_mode = 1` | `迭代优化记录.md:72` 「5 个测试用例，`score_mode=0`」 | 🟡 **题号不同 → 不矛盾** | 官方 API：eigh = `1`，MhcHeadCollapse = `0`。两个值**都对**，只是属于不同题 | 高 |
| 3 | `ranking_submission_mode = latest` | `迭代优化记录.md:72` 同字段 `latest`；但 `FACTS.md` F2.1s L697 结论「**取历史最优提交的分数（非最新覆盖）**」 | ⚠️ **冲突（且仓库内部自相矛盾）→ 已实测判死：`latest` 胜** | 见 §2.6，有 kkio- 直接时间序列证据 | **高** |
| 4 | 官方站「晋级：每题有效提交按性能耗时排名，前三名进入决赛。本届赛事共设 10 道赛题。」 | **仓库零命中**（grep 晋级/前三/决赛/advanced/threshold/入围/名次/赛区/复赛，规则语境 0 命中） | ⚠️ **仓库无依据（不是冲突）** | 见 §2.8 | 高 |
| 5 | 本题全站 `attemptCount = 53`、`passUserCount = 24`、46 支队伍 | `FACTS.md` F2.1i L296「ranking 返回 ~60 entries」；`迭代记录.md` L101-115 榜 2026-09-03 | 🟡 **数量代不同 → 不矛盾** | 我实测 eigh `total: 47`、MhcHeadCollapse `total: 86`；都是随时间增长的**动态值**，任何静态引用都必须带日期戳 | 高 |
| 6 | 官方站：全量测试 → 全过才得分 | `实测结果汇总.md:31`「Compile Error → 榜显示 0 分」 | ✅ **一致**（且比官方文档更细：CE 也会记账） | 同上；另有 `PITFALLS.md:134`「CE 会浪费提交次数且输出 `time=0` 无法用于归因」 | 高 |
| 7 | （我方未提公式形式） | `CANNJudge计时与得分规则.md:63-67` `得分 = 100/(1+log₁.₅(t/T))` | ✅ **公式正确** | **我用实时 API 逐位复现 5 次，误差 0.00**（§2.7） | **高** |
| 8 | （我方未提） | `FACTS.md` F2.1s L688「6 族公式**全部失败**（残差 5~11 分）」 | ❌ **已被推翻** | 它试的 6 族全是"幂/log 求和再线性"，**没有一族是"对数倒数"**；真实形式逐位吻合 → 是拟合族选错，不是公式错 | **高** |
| 9 | 12 个测试点（6 形状 × 2 种 UPLO） | `CANNJudge计时与得分规则.md:28`「**15 个测试点**」 | 🟡 **题号不同 → 不矛盾**（仓库自己也标注该数来自另一题） | API：eigh `testcases` 长度 **12** ✅；MhcHeadCollapse **5**。**两个都不是 15** | 高 |
| 10 | （我方未提） | `迭代记录.md:72`「`score_mode=0`（**按性能加权**）」 | 🟡 **描述不准确** | 实测 `score_mode=0` 与 `=1` **用的是同一个公式 + 同一个等权算术平均**（§2.7 两条都逐位复现）。mode 值的语义差异**在本轮证据中无法区分**，仓库那句括注是猜测 | 中 |

### 2.4 定论 1：`score_mode` 到底是什么值？属于哪道题？

**仓库里 `score_mode` 的原文出处只有 3 处（全量 grep 结果）：**

| 文件:行 | 逐字原文 | 属于哪道题 | 题 id / 题名 |
|---|---|---|---|
| `迭代优化记录.md:72` | 「\| 题目描述 \| 见赛题.md；**5 个测试用例，score_mode=0（按性能加权），ranking_submission_mode=latest** \|」 | **MhcHeadCollapse** | `6a7c23a6a52e0f540a8a1779` / 【C组中等题】MhcHeadCollapse 算子（mHC四路归一） |
| `CANNJudge计时与得分规则.md:332` | 「\| score_mode=0 的精确含义 \| ❓ 部分已知 \| 迭代记录标注为"按性能加权"，与附件公式吻合，但 mode=0 是否对应此公式需确认 \|」 | 同上（转述 `迭代记录:72`） | 同上 |
| `cannjudge-submit-plaintext/docs/会话记录与经验沉淀_20260914.md:249` | 「- 题目 ID `6a9a9ec4bf41025d6014adbe`，**15 testcase**，iterations=5，**score_mode=1**」 | **第三道题** | `6a9a9ec4bf41025d6014adbe` / `quantmatmulreluquant` |

**定论**：
- 仓库记的 `score_mode = 0` **只属于 MhcHeadCollapse（C 组中等题）**，与 eigh **完全不是一道题**。
- eigh 的官方 API 明确是 **`score_mode = 1`** —— 我方证据正确。
- 仓库里那条 "15 testcase / score_mode=1" 属于**第三道题** `quantmatmulreluquant`（题 id `6a9a9ec4bf41025d6014adbe`），**既不是 eigh 也不是 MhcHeadCollapse**。
- **⟹ "score_mode 到底是 0 还是 1"这个问题本身问错了：三道题分别是 0 / 1 / 1。**
- 关键补充：**`score_mode` 的取值差异不影响任何操作**，因为 `=0` 和 `=1` 实测走同一个公式和同一个平均（§2.7）。**不要再在 score_mode 上花时间。**

### 2.5 定论 2：eigh 是 12 个还是 5 个测试点？

**官方 API 直接回答：`"testcases": [ ... ]` 数组长度 = 12，ID 为 23889, 23890, ..., 23900（连续 12 个，逐个 type 都是 `"default"`、baseline 都是 `null`）。**

- **12 个 ✅ 我方证据正确。**
- 「6 形状 × 2 种 UPLO」这个**分解方式**：API 只暴露 testcase 的 `_id` / `ID` / `type` / `baseline`，**不暴露 shape 与 UPLO 属性**。我尝试 `GET /api/testcases/6ae1a7d01dac5d235b315a20` → **HTTP 403（需登录）**。所以：
  - **"12 个" = 已证实（高置信度）**
  - **"= 6 形状 × 2 UPLO" = 与 12 相容，但本轮无法证实（中置信度）**；需要 testcase 详情权限或题目附件才能确认。
- 仓库的「5 个测试点」属于 MhcHeadCollapse（API 实测 `testcases` 长度 = 5，ID 8213~8217），**与 eigh 无关**。
- ⚠ 另外：`CANNJudge计时与得分规则.md:28` 的「**15 个测试点**」是第三个数字，属于 `quantmatmulreluquant`（第三道题），**三道题是 12 / 5 / 15**。

### 2.6 定论 3：`ranking_submission_mode` —— `latest`，即"最新覆盖"

**字段值（官方 API，两道题一致）：`"ranking_submission_mode": "latest"`。**

**但字段名 ≠ 实际行为，所以必须用行为验证。仓库内部先自相矛盾：**

| 说法 | 出处 |
|---|---|
| 「`ranking_submission_mode = latest`：排行榜取**最新提交**的分数计分，不是最高分 … 每次提交都会覆盖排行榜上的分数，即使新版本更差」 | `CANNJudge计时与得分规则.md:211-213` |
| 「排行榜只保留最新提交（**含 Compile Error 覆盖**）」 | `docs/PLAYBOOK.md:25`；`实测结果汇总.md:31` |
| **「计分取历史最优提交的分数（非最新覆盖）」** | **`FACTS.md` F2.1s L697** |

#### 🎯 可复核证据链（用我们的队伍 kkio- 判死）

**F2.1s 的原始断言（L697 逐字）**：
> 「榜上第一 15 名 kkio- 的在榜 submission 是 **2026-09-08 的 239076**，之后（9-09）还有 v093 等提交**未覆盖它**」

**我 2026-11-03 从 `/api/problems/6a7c23a6a52e0f540a8a1779/ranking?page=7&size=5` 抓到的 kkio- 行（逐字）**：

| 字段 | 值 |
|---|---|
| `rank` | **33**（当时 F2.1s 记的是 15） |
| `user.nickname` | `kkio-`（`ID: 1292`, `user_id: 6a5053c0eb903bac17aed836`） |
| `team.team_name` | `TensorCaft`（`team_id: 2088569997156528129`） |
| **`submission_id`** | **`6aa7ea062d3dd2c5aeed5dcf`**（`ID: 305375`） |
| **`submission.create_time`** | **`2026-09-14T12:35:18.663Z`** |
| `submission.status` | `Pass` |
| **`score`** | **`29.78`** |
| `result` 逐 case time | **5.56 / 5.44 / 4.22 / 4.40 / 7.94** |

**判死逻辑（三条，任一条即足够）**：
1. **在榜 submission 已经变了**：从 `239076`（2026-09-08）变成 `6aa7ea062d3dd2c5aeed5dcf`（**2026-09-14**）。F2.1s 说的"之后提交未覆盖它"**在 09-14 就被推翻了**——它只是没观察到 09-14 那次（v121）。
2. **覆盖者是一个 Pass 提交，不是 CE**：`6aa7ea06` 就是仓库 F3.11 / `STATUS.md:8` 记的 v121（5/5 Pass，Case5 8.58→7.94）。所以覆盖不是"CE 特例"。
3. **覆盖后分数变差了**：被覆盖的 `6aa4f15a` 是 **33.82（5/5 Pass，`实测结果汇总.md:32` 记"当前在榜"）**；覆盖它的 `6aa7ea06` 现值 **29.78**。**一个更低的分数替换了更高的分数** —— 这正是 `latest` 的定义。若真是"取历史最优"，33.82 应该被保留。
   （注：29.78 < 33.82 的一部分原因是 tbest 从 09-12 到 11-03 又降了，见 §2.7-B；但**在榜 submission_id 从 `6aa4f15a` 换成 `6aa7ea06` 这个事实本身**已经与"取最优"互斥。）

**定论：`ranking_submission_mode = "latest"` 是真实生效的 —— 最新提交（无论好坏）覆盖在榜记录。**
F2.1s L697 的"取历史最优"**是错误结论**，应作废；其正确部分只有"tbest 动态刷新会导致历史分数被追溯重算"（那部分被 §2.7 完全证实）。

**F2.1s 为什么会错（可复用的方法论教训）**：它把"分数从 37.97 掉到 37.02"归因为"tbest 刷新"，同时又观察到"在榜 submission 还是 09-08 那个"，于是推论"新提交不覆盖"。**但真实情况是两者同时发生**：tbest 在降（分数缩水）、提交在换（latest 覆盖）。只查了 submission_id 一次、没有再查第二次，就无法区分「没覆盖」与「覆盖了但我看的是旧快照」。

### 2.7 定论 4：公式之争 —— 公式是对的，"拟合失败"是拟合族选错

#### A. 正确的形式（已被逐位复现）

$$\text{score} = \frac{1}{n}\sum_{i=1}^{n}\frac{100}{1+\log_{1.5}\!\left(\dfrac{t_i}{T_i}\right)},\qquad T_i = \text{tbest}_i,\; n = \#\text{testcases}$$

- `T_i` = **该 testcase 的全榜历史最优**（排行榜 JSON 的 `testcases[].tbest` 字段直接给出，免登录可读）
- `t_i` = 本次提交在该 testcase 的耗时（`result[].time`，单位 **µs**）
- `t_i / T_i ≥ 1`，**无上界、不截断**（"ratio 上限为 1"是误读；`precision_ratio` 才是 1.0=完全匹配，两个 ratio 别混）
- 单 case 上限 100（当 `t_i = T_i` 时），下界**永远 > 0**（对数增长，永不归零）

#### B. 五次逐位复现（误差全部 0.00）

**① eigh rank 1「只想放假」（`score_mode=1`, n=12）→ 榜上 `84.22`**

tbest（本题 12 个）：`30.83, 145.95, 1046.65, 29.7, 108.08, 752.51, 30.71, 141.95, 1048.16, 29.74, 108.3, 757.99`
该行 time：`31.82, 185.83, 1046.65, 30.77, 146.07, 752.51, 31.7, 187.58, 1048.16, 30.38, 143.83, 757.99`
逐 case 得分：`92.77, 62.67, 100.00, 91.98, 57.38, 100.00, 92.75, 59.29, 100.00, 95.01, 58.85, 100.00`
Σ = `1010.70` → /12 = **`84.225`** vs 榜上 **`84.22`** ✅

**② eigh rank 3「awaw_a」→ 榜上 `43.97`**
time：`58.09, 216.54, 1614.11, 56.46, 180.48, 1259.39, 58.23, 219.23, 1613.54, 56.59, 180.79, 1260.55`
逐 case：`39.02, 50.69, 48.33, 38.69, 44.15, 44.07, 38.78, 48.26, 48.44, 38.66, 44.17, 44.36`
Σ = `527.62` → /12 = **`43.968`** vs `43.97` ✅

**③ eigh rank 4「spot_1Z」→ 榜上 `36.29`（★这一条同时证明"慢不等于 0"）**
time：`52.95, 186.14, 190045.94, 50.06, 154.12, 12750.09, 53.95, 200.41, 185623.09, 49.37, 154.45, 13122.65`
注意第 3/6/9/12 个 case 是 **190 ms / 12.7 ms / 185 ms / 13.1 ms**（比榜首慢 **181 倍**）
逐 case：`42.85, 62.51, 7.23, 43.71, 53.32, 12.53, 41.84, 54.04, 7.26, 44.45, 53.32, 12.45`
Σ = `435.51` → /12 = **`36.29`** vs `36.29` ✅
→ **单 case 慢 181 倍，该 case 仍拿 7.23 分，总分 36.29，排第 4。永远不会被打到 0。**

**④ MhcHeadCollapse rank 1「Lesem1221」（`score_mode=0`, n=5）→ 榜上 `86.75`**
tbest：`1.52, 1.52, 2.06, 2.12, 2.96`
time：`1.52, 1.52, 2.28, 2.22, 3.72`
逐 case：`100.00, 100.00, 79.99, 89.79, 63.95`
Σ = `433.73` → /5 = **`86.746`** vs `86.75` ✅

**⑤ 我们自己「kkio-」→ 榜上 `29.78`（★证明公式在**我们自己的在榜条目**上成立）**
time：`5.56, 5.44, 4.22, 4.40, 7.94`
逐 case：`23.82, 24.13, 36.12, 35.71, 29.12`
Σ = `148.90` → /5 = **`29.78`** vs `29.78` ✅

> **5 次独立复现，跨 2 道题（`score_mode` 0 与 1 各一）、跨 2 个 n（12 与 5）、跨 12 行真实数据，误差全部 0.00。公式定死。**

#### C. 为什么 F2.1s"6 族公式全部失败"

F2.1s L684-686 逐字列了它试过哪 6 族：
> 「`Σcᵢ/tᵢ`、`Σ20·(tbestᵢ/tᵢ)^p`（扫 p）、`a+b·Σln(tbest/t)`、每 case 独立系数的 log/ln/线性模型」

**问题一目了然**：这 6 族全部是「**先对每 case 做幂/log 变换 → 再求和 → 再线性组合**」的结构。而真实形式是「**每 case 取对数倒数 → 再等权平均**」——`1/(1+log₁.₅ r)` 是**关于 log r 的倒数**，**不是任何一族参数化能表达的**（除非做完整的基函数展开）。所以"全部失败、残差 5~11 分"是**模型类（model class）缺失**的必然结果，与数据无关。

**它自己记的那个"异常"也因此有解**：L689「`38.34 vs 40.7` 两用户时间高度相似却差 2.4 分」—— 在倒数-对数结构下，**两个人时间"相似"完全可以在分数上拉开**：只要有一人在某个 `tbest` 极小的 case 上比值从 1.05 变到 1.30，log 就跳 0.45、该 case 得分从 90 掉到 57（差 33 分 / 12 case ≈ 2.75 分），正好是量级 2.4 分。**不是异常，是曲率。**

#### D. "全过才计分"被反过来佐证

eigh 榜 rank 22「Purs / 致远队」，`submission_id 6ae1b0521dac5d235b37b68a`，`status: "Runtime Error"`：
- 第 1 个 case：`{"time":0,"precision_ratio":0,"testcase_status":"Runtime Error","msg":"[Execution failed] returncode=2 ... ACL error 507057"}`
- 第 2~12 个 case：`{"time":0,"precision_ratio":0,"testcase_status":"Skipped"}`
- **`score: 0`**，且**这一行确实占据榜上 rank 22**
→ 与我们官方证据「所有测试点必须全部通过才得分，否则 0 分」**逐字对上**；也证明**第一个 case 失败后平台就不再跑后续 case**（Skipped）。

#### E. tbest 是动态的、只降不升、且**追溯重算**

**(a) tbest 字段本身就是全榜历史最优**：MhcHeadCollapse 现 tbest = `1.52/1.52/2.06/2.12/2.96`；09-12 时是 `2.12/2.12/2.48/2.48/4.36`（`FACTS.md` F2.1b L73-79）——**四个 case 都降了**（Case1 2.12→1.52，降 28%）。

**(b) 同一批时间，分数随 tbest 一起缩水（不可逆）**：

| 时刻 | 在榜提交 | 逐 case time | 当时的榜上 score |
|---|---|---|---|
| 2026-09-08 | `239076` | 5.72 / 4.56 / 4.28 / 4.32 / 7.74 | **37.97** |
| 2026-09-12 | 同一提交 | 不变 | **37.02**（`FACTS.md` F2.1s L673） |
| 2026-11-03 | （已覆盖） | （不变） | *若仍按现 tbest 重算 = **30.40***（我算的） |

→ 这就是"不可逆缩水"：**你什么都没改，分数自己掉了 7.57 分。** 这才是真正的、无法恢复的损失。

### 2.8 定论 5：晋级规则 —— **仓库无任何依据**

**grep 结果（全仓库，排除 `.rivet` 备份）：**

| 关键词 | 命中 | 说明 |
|---|---|---|
| `决赛` | **1** | `赛题.md:126` 标题「## 4. 决赛任务要求」—— 是**决赛的任务技术要求**（精度/性能/切分），**不是晋级规则** |
| `前三` / `晋级` / `入围` / `名次` / `赛区` / `复赛` / `advanced` / `threshold` | **0** | `advanced`/`threshold` 仅命中代码路径 `04_advanced_api` 与 `msprof_report.py` 的数值阈值，与赛事无关 |
| `全量测试` / `赛事与题单` / `有效提交` / `进入决赛` / `attemptCount` / `passUserCount` | **0** | 我方那份官方站文档 `docs/功能参考/07-赛事与题单管理.md` **不在此仓库内** |

**定论：**
- 仓库里**唯一**存在的排序依据是**排行榜 `score` 降序**（同分按提交时间早，`CANNJudge计时与得分规则.md:202`）—— 这是平台的榜，不是赛事晋级。
- **"晋级按分数还是按名次"这个问题，本仓库无法回答，一个字都没有。** 我方的官方站证据「每题有效提交按性能耗时排名，前三名进入决赛」是**我方一手、且更权威** —— 应以我方为准。
- 注意一个语义细节：官方原话是「按**性能耗时**排名」——即按 `t`（耗时）**升序**，不是按 `score`。在**同一道题、同一个 tbest** 下两者等价（score 是 t 的严格单调减函数，我已验证），所以**实操上无差别**；但严格表述应以"耗时排名"为准。
- `赛题.md:126` 的「决赛任务要求」暗示 **MhcHeadCollapse 本身可能就是决赛阶段题**（C 组），与我们/eigh 的赛程关系**未知**，不要自行推断。

### 2.9 ★ 最终一句话（再次强调，因为它是本次交付物）

> **不会「无法恢复」。坏提交会把在榜分数打成 0.00 并占榜位，但任何一次后续通过评测的提交都会按 `latest` 把它覆盖掉（我们自己的 kkio- 已被 09-14 的提交覆盖过；仓库自己也有 CE→0→下一次→33.82 的记录）。真正不可逆的只有 tbest 下移导致的分数缩水，那不是"打成 0"。**
>
> **可执行纪律（3 条）**
> 1. 提交前**本地编译必须通过**（CE 也占榜、也给 0，白烧一次提交 + 60~90 s + 429 冷却）。
> 2. 提交后**立刻** `GET https://cannjudge.cn/api/submissions/{id}` 看 `data.result[].testcase_status` 与 `score`；发现是 0 就**马上再交**一个已验证的通过版。
> 3. **不要卡在截止前最后一次提交**。eigh `end_time = 2026-11-06T04:00:00Z`（≈ 北京 11-06 12:00），留出 ≥2 轮恢复窗口。

---

## §3 `TPipe` / 归约 API 两个优化的完整还原

> 出处：官方博客《Ascend C 算子性能优化实用技巧05——API 使用优化》<https://bbs.huaweicloud.com/blogs/438903>（2024/11/05，作者"昇腾CANN"）。全文 5 条技巧：①TPipe 移出类 ②TQueBind 复用 VECIN/VECOUT ③SetMaskCount 开 Counter 模式 ④Matmul 使能 AtomicAdd ⑤合理组合归约指令。

### 3.1 `TPipe` 移出 kernel 类 → `aiv_scalar_time` 281 → 236 µs（−17%）✅ 逐字核实

**性能数字（原文逐字）**
> "通过性能数据对比可以看出，scalar time 优化明显，**平均时间从 281us 减少到 236us，下降 17%**；平均 scalar_time 时延占比从 **21% 下降到 17%**。**因此在 scalar bound 的场景下可以使用此优化措施**。"

- 用户记忆「281→236 µs（−17%）」**完全准确**（(281−236)/281 = 16.0%，原文说 17%，量级一致）。
- ⚠ 单位是 **µs**，且是"**平均**时间 / 平均占比"。

**为什么有效（原文机制，逐字）**
> "Scalar 常量折叠和常量传播是编译器编译时的优化方式，优化前编译器会判断变量是否只初始化过一次或只赋值过一次，若满足此编译优化的前提条件，变量值将会尽量驻留在寄存器中，从而在后续使用变量时，将减少读取内存的操作，提升运行性能。"
>
> "TPipe 是用来管理全局内存和同步的框架 … 当 TPipe 对象在 KernelExample 类的实现中定义并初始化时，TPipe 对象的内存空间在整个 KernelExample 对象的内存空间之中；需要注意的是，**创建 TPipe 对象时，对象初始化会设置全局变量的 TPipe 指针，这导致 KernelExample 对象的内存有被外部污染的风险**，此时编译器的编译优化将采取保守策略，**不会对 KernelExample 对象中的 Scalar 变量进行常量折叠和常量传播**。"

→ **一句话**：TPipe 构造会把"全局 TPipe 指针"指到自己身上 ⇒ 编译器判定"类对象内存可能被外部篡改" ⇒ **放弃对该类内所有 Scalar 变量的常量折叠/传播** ⇒ Scalar 反复 load/store。

**改之前（原文【反例】逐字）**
```cpp
template <typename ComputeT> class KernelExample {
 public:
     __aicore__ inline KernelExample() {}
     __aicore__ inline void Init(...)
     {
         ...
         pipe.InitBuffer(xxxBuf, BUFFER_NUM, xxxSize);
         ...
     }
 private:
     ...
     TPipe pipe;                      // ← 问题：TPipe 是类的成员
     ...
 };

extern "C" __global__ __aicore__ void example_kernel(...)
{
     ...
     KernelExample<float> op;
     op.Init(...);
     ...
}
```

**改之后（原文【正例】逐字）**
```cpp
template <typename ComputeT> class KernelExample {
 public:
     __aicore__ inline KernelExample() {}
     __aicore__ inline void Init(..., TPipe* pipeIn)
     {
         ...
         pipe = pipeIn;               // ← 只存指针
         pipe->InitBuffer(xxxBuf, BUFFER_NUM, xxxSize);
         ...
     }
 private:
     ...
     TPipe* pipe;                     // ← 变成指针
     ...
 };

extern "C" __global__ __aicore__ void example_kernel(...)
{
     ...
     TPipe pipe;                      // ← TPipe 建在 kernel 入口（类外）
     KernelExample<float> op;
     op.Init(..., &pipe);
     ...
}
```

**适用条件（原文，逐字）**
> "因此，在**任何场景下**，我们都建议将 TPipe 对象创建于 KernelExample 类外部，使得 TPipe 对象的内存空间独立于 KernelExample 类对象的内存空间，触发编译器对 KernelExample 类内 Scalar 的编译优化，减少算子 Scalar 指令耗时。"

→ 官方口径**无条件适用**；但**收益条件**是末句"**在 scalar bound 的场景下**"。

**可复现条件清单（落地必须满足的 4 条）**
1. `TPipe` 实例必须是 **kernel 入口函数（`extern "C" __global__ __aicore__`）的局部变量**（或全局/静态对象），**不能**是 kernel 类的成员。
2. kernel 类里只留 `TPipe* pipe;`；`Init()` 增加 `TPipe* pipeIn` 形参，内部改 `pipe->InitBuffer(...)`。
3. **类内所有 `pipe.` 调用都要改成 `pipe->`** —— 唯一机械风险点（漏改 = 编译失败，不会静默错）。
4. 收益只在 `aiv_scalar_time` 占比高时可测；验证手段 = `msprof --ai-core=on` 对比 `aiv_scalar_time(us)` 与 `aiv_scalar_ratio` 两列（原文就是拿这两张图对比的）。

> ⚠ **边界**：这条**只作用于"类内 Scalar 变量的折叠/传播"**，与 §1.5 的**指令队列深度 32/16/16 完全无关**。队列深度限的是"能预取多少条指令"（ILP 上限），TPipe 这条限的是"编译器敢不敢把常量放进寄存器"。**不要把两者混成一条"ILP 优化"。**

### 3.2 归约 API：13.94 → 8.44 µs ⚠️ **方向与常见记忆相反**

**原文逐字（第 6 节「合理使用归约指令，兼顾累加效率和执行性能」）**
> "对于需要将一段连续 buffer 上的元素全部累加到一个元素上的场景。使用 **WholeReduceSum** 的累加效率较高，但是**单条指令的执行速度不如 BlockReduceSum**，因此，为了兼顾累加的效率以及尽量使用执行较快的指令，需要根据不同的 shape，通过不同的指令组合达到最佳的性能。"
>
> "例如在 float 类型输入，shape 大小为 **256** 时，使用**两次 WholeReduceSum** 或者**三次 BlockReduceSum** 都可以得到 256 个 float 的累加结果。考虑规约指令之间的组合，**一次 BlockReduceSum 加一次 WholeReduceSum** 也可以完成上述累加效果。由于单条指令，BlockReduceSum 执行速度更快，所以性能更优于两次 WholeReduceSum，并且由于只使用了两次规约指令，所以性能同样优于三次 BlockReduceSum 的方案。"

**性能表（原文表 6-1，逐字）**

| | 反例1 | 反例2 | 正例 |
|---|---|---|---|
| 方案 | 两次 `WholeReduceSum` | 三次 `BlockReduceSum` | 一次 `BlockReduceSum` + 一次 `WholeReduceSum` |
| 时间 | **13 us** | **13.94 us** | **8.44 us** |

> 表注（原文）："输入 shape 为 **256**，数据类型为 **float**…（**循环 100 次的时间总和**）"

**⚠️ 纠正常见记忆**：若记成"**用块归约换掉归约 API** 得 8.44"，方向是反的：
- **13.94 = 纯 `BlockReduceSum` ×3（反例，最慢之一）**
- **8.44 = `BlockReduceSum` ×1 + `WholeReduceSum` ×1（混合，最快）**
- 纯 `WholeReduceSum` ×2 = **13 µs**（也慢）
- **−39%** 的算法：(13.94−8.44)/13.94 = **39.5%** ✅ 百分比对、方向错。
- **正确结论**：不是"换块归约"，而是「**块归约打头把 N 个元素压成 ≤32 个 block 头，再用一条 WholeReduceSum 收尾**」——省的是**指令条数**（3→2）。且原文强调"**单条指令 BlockReduceSum 执行速度更快**"（所以第一步必须用 BlockReduceSum，不能反过来）。

**可复现条件**：shape=256 float，Counter 模式（`SetMaskCount()` + `SetVectorMask<float>(0, totalLength)`）；第一步 `BlockReduceSum`（mask=totalLength，输出到 `tempTensor1`）；中间必须 `PipeBarrier<PIPE_V>()`；第二步 `WholeReduceSum`（mask 重设为 `blockNum0 = ceil(totalLength / (32/sizeof(float)))` = ceil(256/8) = 32）；收尾 `SetMaskNorm()`。

### 3.3 官方 ILP 硬约束：Vector / MTE2 / MTE3 = 32 / 16 / 16

**⚠️ 关键更正：这条不在《API 使用优化》博客里。** 通读 blogs/438903 全文（5 小节、所有代码块与性能表），**没有任何一句提到"指令队列深度"或 32/16/16**。

**真正出处是官方架构规格页**（§1.5 已给完整表，原文只有一句引导语）。它对"手动展开循环提 ILP"意味着什么（**以下 5 点是推导**，官方无解读；仓库 B L97 给了一版解读）：

1. **AIV 侧单流水最多在飞 32 条 Vector 指令**。展开层数 > 32 收益归零，只增 icache 压力（F3.10 实测 icache_miss 已占 6.3~6.4%）。
2. **DMA 侧最多 16 个并发 MTE2 请求**。"多缓冲/多批 DataCopy 并发"甜点区 **≤16 路**。
3. **三条流水深度不等（32/16/16）** ⇒ Vector:MTE2 最优并发比**不是 1:1**；要喂满 Vector 需 32 深，喂满 MTE2 只要 16 深 ⇒ 搬运侧应做**双缓冲×倍数**而非对称展开。
4. **AIC 侧 Vector 队列 = 0、MTE3 = 0** ⇒ 在 AIC 上谈"Vector ILP 展开"无意义；AIC 能展开的是 Cube 16 / MTE1 32 / FixPipe 32。
5. 仓库解读（B L97，非官方）："队列深度决定了指令级并行的上限…小算子优化时，**指令数是否超过队列深度**是判断'是否受发射带宽限制'的依据。"

### 3.4 该博客另外 3 条（同属一手）

| 技巧 | 原文关键数字/机制 | 状态 |
|---|---|---|
| ② `TQueBind` 复用 VECIN/VECOUT | 把 `LocalTensor -> LocalTensor` 的 `DataCopy`（仅为同步）换成 `TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM>`，**"aiv_vec_time 几乎缩减为 0"** | ✅ 定性，无具体数字 |
| ③ `SetMaskCount()` Counter 模式 | Normal 模式算 15000 元素 half：主块 `15000/128 = 117` 次迭代 + 尾块 24 元素，"这些过程均涉及 **Scalar 计算**"；Counter 模式只需 `SetVectorMask<DTYPE_X, MaskMode::COUNTER>(15000)`。原文结论"能够降低 Scalar 和 Vector 计算耗时" | ✅ **与 F3.10"削标量"结论同向，可直接搬** |
| ④ Matmul 使能 AtomicAdd | `IterateAll(gm_d, 1)` / `GetTensorC(gm_d, 1)` 的 `enAtomic=1`，省掉"C 搬入 UB + D 搬入 UB + Add + 搬出"三次搬运。实测 **M=64, N=256, K=256**：cycle **154181 → 135054**，**+12.4%** | ✅ 有硬数字 |

---

## §4 搬运优化条目（官方博客 03）

> 出处：<https://bbs.huaweicloud.com/blogs/434779>（2024/09/13）。全文只有 **3 条**：①一次搬较大数据块 ②GM 地址尽量 512B 对齐 ③高效使用搬运 API。

### 4.1 512 B 对齐 vs 32 B 对齐：**原文是"70%"，1.43× 是换算出来的**

**原文逐字（全部）**
> "## GM地址尽量512B对齐
> 由于AI处理器内部设计约束，从GM向Local Memory搬运数据时，保证GM地址512B对齐可以最高效的发挥出带宽的效率。如下图示例，展示了在512B对齐以及32B对齐情况下单核的带宽效率：**搬运同等数据量，带宽差距最大的情况，32B对齐场景只能达到512B对齐场景的70%**。
>
> 注意事项：
> - 本性能优化手段**仅针对 Atlas A2 训练系列产品 / Atlas 800I A2 推理产品**生效。
> - 测试数据与处理器型号相关，且实际测试时可能会存在略微抖动，具体带宽数值并不一定和下文的测试数据严格一致。
>
> 图1-3 GM->UB方向512B对齐和32B对齐实测带宽的差异对比
> 图1-4 UB->GM方向512B对齐和32B对齐实测带宽的差异对比"

**⚠️ 核实结果**
- **原文没有"1.43 倍"**。原文是"32B 只能达到 512B 的 **70%**"；**1/0.70 = 1.4286 是换算值，不是原文**。
- **"A2 专属"✅ 原文明确**。910B 属于 Atlas A2 训练系列，所以**大概率适用**——但原文没写"910B"四个字，这是型号映射（§8-3）。
- **"带宽差距最大的情况"是限定语**——70% 是**最坏情况**，不是普遍情况。
- **方向**：文字只承诺"从 GM **向** Local Memory"；但原文**同时给了图 1-4 = UB→GM 方向**的对齐对比图 ⇒ 两方向官方都测了图。**保守用法：只对 GM→UB 讲究 512B 对齐。**

**哪些搬运要 512 B 对齐（分三档）**

| 搬运 | 起点/终点 | 要不要 512B | 依据 |
|---|---|---|---|
| **x（输入）GM → UB** | GM 地址 | **要** | 正文直接承诺；且是最大 mte2 项 |
| **weight GM → UB** | GM 地址 | **要** | 同上；32 KB/block，Case5 第二大搬运项（C F2.1f L217） |
| **base / scale GM → UB** | GM 地址 | 想对齐也做不到 | 只有 36 B，远小于 512 B，只能靠"合并进同一对齐块"蹭 |
| **y（输出）UB → GM** | GM 地址 | **建议要**（原文有图无数） | 图 1-4 存在，正文未承诺 |
| 中间量 UB→L1 / L1→UB | 片上 | 不需要 512B，用 **32B（DataBlock）** | 官方 3510「搬运单元>搬运时的对齐要求」："搬运到 UB 的数据大小需要按照 **DataBlock 对齐**" |
| Matmul 结果 L0C → GM（Fixpipe） | GM 地址 | **要** | 见 §5.3 原文："导致 fixpipe 搬出时 Global Memory 地址**非 512byte 对齐**，那么需要设置更优的基本块" |

> **务实结论**：这条**成本极低、收益明确**（把 `x`/`weight`/`y` 的 GM 起始地址 pad 到 512 B 倍数，或让 tiling 保证 row stride 是 512 B 的倍数），**应该直接做**。这也是 F3.11 之后"mte2 39.9% 成新第一瓶颈"时成本最低的一刀。
> ⚠ **仓库里 grep `512B` = 0 命中，`16KB` 仅 1 处无关**（`EXPERIMENTS.md:36`）——**项目从未应用过这条**。

### 4.2 单次搬运 ≥ 16 KB 才接近峰值带宽 ✅ 逐字

> "## 尽量一次搬运较大的数据块
> 搬运不同大小的数据块时，对带宽的利用率（有效带宽/理论带宽）不一样。根据实测经验，**单次搬运数据长度 16KB 以上时，通常能较好地发挥出带宽的最佳性能**。因此对于单次搬运，应考虑尽可能的搬运较大的数据块。下图展示了某款AI处理器上实测的不同搬运数据量下带宽的变化图。
>
> **注意**：测试数据与处理器型号相关，且实际测试时可能会存在略微抖动，具体带宽数值并不一定和下文的测试数据严格一致。"

- 「≥16 KB 才接近峰值带宽」✅ **准确**。
- ⚠ 但是"**实测经验**"+"**通常能较好**"，是**定性阈值**，**原文没给任何带宽数字**（图在 PNG 里）。
- **与实测的关系（推导）**：单 block 搬 48 KB、单核 109 GB/s（C F2.1f），**已 >16 KB** ⇒ "再增大单次搬运"边际收益有限；**真正大头是 1.72 µs 启动开销**。两条结论分开用，别拿 16 KB 阈值去解释 1.72 µs。

### 4.3 用 stride 参数替代 `for` 循环 ✅ 逐字 + 完整 API 形状

**原文逐字**
> "## 高效使用搬运API
> 使用搬运API时，应该尽可能地使用API 的 **srcStride/dstStride/blockLen/blockCount** 等参数实现连续搬运或者固定间隔搬运，而不是使用for循环，**二者效率差距极大**。如下图示例，图片的每一行为 16KB，需要从每一行中搬运前 2KB，针对这种场景，使用 srcStride/dstStride/blockLen/blockCount 等参数可以达到一次搬完的效果，**每次搬运 32KB**；如果使用 for 循环遍历每行，每次仅能搬运 2KB。参考'尽量一次搬运较大的数据块'章节介绍的搬运数据量和实际带宽的关系，建议通过 DataCopy 包含 srcStride/dstStride/blockLen/blockCount 的接口一次搬完。"

**反例（原文逐字，含原文笔误）**
```cpp
// 搬运数据存在间隔，从GM上每行16KB中搬运2KB数据, 共16行
LocalTensor<float> tensorIn;
GlobalTensor<float> tensorGM;
...
constexpr int32_t copyWidth = 2 * 1024 / sizeof(float);
constexpr int32_t imgWidth  = 16 * 1024 / sizeof(float);
constexpr int32_t imgHeight = 16;
// 使用for循环，每次只能搬运2K，重复16次
for (int i = 0, i < imgHeight; i++) {          // ← 原文此处是逗号，应为分号
    DataCopy(tensorIn[i * copyWidth], tensorGM[i * imgWidth], copyWidth);
}
```

**正例（原文逐字）**
```cpp
constexpr int32_t copyWidth = 2 * 1024 / sizeof(float);
constexpr int32_t imgWidth  = 16 * 1024 / sizeof(float);
constexpr int32_t imgHeight = 16;
// 通过DataCopy包含srcStride/dstStride/blockLen/blockCount的接口一次搬完
DataCopyParams copyParams;
copyParams.blockCount = imgHeight;
copyParams.blockLen   = copyWidth / 8;                  // 单位为DataBlock(32Byte)，每个DataBlock内有8个float
copyParams.srcStride  = (imgWidth - copyWidth) / 8;     // 两次搬运src之间的间隔，单位DataBlock
copyParams.dstStride  = 0;                              // 连续写，间隔为0，单位DataBlock
DataCopy(tensorGM, tensorIn, copyParams);
```

**`DataCopyParams` 四字段含义（原文给出的单位定义）**

| 字段 | 含义 | 单位 | 原文依据 |
|---|---|---|---|
| `blockCount` | 搬几块 | 块数 | 例中 = 16（= imgHeight） |
| `blockLen` | 每块多长 | **DataBlock = 32 Byte** | 原文明写"单位为DataBlock(32Byte)，每个DataBlock内有8个float"；例中 `copyWidth/8` = `2KB/4B/8` = 64 个 DataBlock = 2048 B |
| `srcStride` | 两次搬运之间 **src** 的间隔 | DataBlock | 例中 `(imgWidth−copyWidth)/8` = `(16KB−2KB)/4B/8` = 448 个 DataBlock = 14336 B |
| `dstStride` | 两次搬运之间 **dst** 的间隔 | DataBlock | 例中 0（连续写） |

> ⚠ **原文该代码块 `DataCopy` 参数顺序疑似写反**：正例给 `DataCopy(tensorGM, tensorIn, copyParams)`，而 Ascend C 约定是 `DataCopy(dstLocal, srcGm, params)`（反例里也是 `DataCopy(tensorIn[...], tensorGM[...], ...)` = dst 在前）。**照抄会报错，按 `DataCopy(dst, src, params)` 用。** 原文笔误，如实记录。

**`DataCopyExtParams`**：⚠️ **该博客全文没有出现**（grep = 0）。原文只用了 `DataCopyParams`。`DataCopyExtParams` 的字段定义（尤其 stride 单位是 Byte 还是 DataBlock）**在本轮所有一手资料中均无描述** → §8。

### 4.4 还有别的可操作条目吗

该博客**只有 3 条**。同系列另两篇给了可直接用的（§3 已详述：TPipe / TQueBind / SetMaskCount / AtomicAdd / 归约组合）。

| 来源 | 条目 | 状态 |
|---|---|---|
| blogs/434779 | ①≥16 KB ②GM 512B 对齐（A2 专属）③stride 替代 for | ✅ 本轮已读全文 |
| blogs/438903（05 篇） | ④TPipe 移出类 ⑤TQueBind ⑥SetMaskCount ⑦AtomicAdd ⑧归约组合 | ✅ 本轮已读全文 |
| 未读 | 01 流水优化（blogs/433234）、02 内存优化（blogs/433889）、04 Tiling 优化（blogs/435547） | ❌ **未读，不编** |

---

## §5 强扩展数据（4 核 → 20 核：12045 → 2532 µs）

> 出处：《基于 Ascend C 的 Matmul 算子性能优化最佳实践》<https://www.cnblogs.com/huaweiyun/p/18469484>（2024-10-16，转自 blogs/433080，作者"昇腾CANN"）。

### 5.1 是什么算子（逐字）

> "本案例以矩阵维度 **M = 4096，N = 5120，K = 4096**，输入数据类型 **half**，输出数据类型 **float**，输出格式是 **ND** 为例，性能验证平台为 **Atlas A2 训练系列产品 / Atlas 800I A2 推理产品**，介绍针对 Matmul 算子的主要优化手段，包括优化分核逻辑、优化基本块、开启大包搬运。"

- 算子类型：**Matmul（Cube 类）**，不是向量算子。
- 优化前基本块：`[baseM, baseN, baseK] = [64, 64, 256]`。

### 5.2 数字（逐字）

| 项 | 优化前 | 优化后 | 原文表述 |
|---|---|---|---|
| `blockDim`（Cube 核数） | **4** | **20** | `uint32_t blockDim = 20; // 优化前blockDim为4` |
| `usedCoreNum`（Tiling 切分核数） | **8** | **40** | `int usedCoreNum = 40; // 优化前usedCoreNum是8` |
| 算子执行时间 `aicore_time` | **12045 us** | **2532 us** | "算子执行时间（对应 aicore_time）从 **12045us 下降到 2532us**" |
| 原文给的加速比 | — | — | "**约等于(20核 / 4核) = 5倍的性能提升**" |
| 原文"实际收益" | — | — | "优化分核逻辑，**实际收益75倍**，约等于(20核/4核)=5倍收益，并且考虑到核的启动开销，可以认为两者基本一致" ← ⚠ 原文"75倍"是 **4.75 倍** 的小数点丢失 |

**强扩展效率（我们自己算）**
- 实测加速比 = 12045 / 2532 = **4.758×**
- 理想加速比 = 20 / 4 = **5.000×**
- **强扩展效率 = 4.758 / 5.000 = 95.2%**
- 原文自己解释损失："**并且考虑到核的启动开销**，可以认为两者基本一致" → 4.8% 缺口归因**核启动开销**（20 核 launch 摊薄）。
- 原文"实际收益75倍"是**明显排版错误**（4.75 丢失小数点）；按 4.758× 反推确定为 **4.75 倍**。

### 5.3 瓶颈归因（逐字）

**优化前诊断**
> "从图上 Profiling 数据来看，**aic_mte2_ratio 数值是 0.973**，这表明 MTE2 类型指令的 cycle 数在 total cycle 数中的占比过大，这意味着当前性能瓶颈点可能在于 **MTE2 流水**。此外，从图中的 **Block Dim 数值 4** 也可以看到，参与计算的 AI 处理器核并没有用满，这里**假设**当前案例使用的 AI 处理器上共有 20 个核。"

→ 双瓶颈：①MTE2 Bound（0.973）②**只用 4/20 核（并行度损失 5×）**。注意官方用的是"**假设**"语气。

**三步优化链**

| 步骤 | 动作 | 关键指标变化 | 原文 |
|---|---|---|---|
| ①优化分核逻辑 | blockDim 4→20，usedCoreNum 8→40 | `aicore_time` **12045 → 2532 µs**（4.758×） | 见 5.2 |
| ②优化基本块 | `[64,64,256]` → `[128,256,64]`（`SetFixSplit(128,256,-1)`，baseK 自动算得 64） | **MTE2 耗时 2452 → 808 µs，MTE2 性能提升 3 倍** | "MTE2耗时（对应 aic_mte2_time）从 2452us 降低到 808us，MTE2 性能提升 3 倍" |
| ③使能大包搬运 | 模板参数加 `CFG_MDL` | **MTE2 808 → 591 µs**；带宽利用率 **2491 → 3406 GB/s**（"利用率提升 36%+"）；`aic_mac_ratio` 达 **80%+** | "MTE2耗时从 808us 下降到 591us，带宽利用率代入数据计算为 3406GB/s，利用率提升36%+，Cube利用率（对应 aic_mac_ratio）达到 80%+" |

**为什么基本块要 512 B 对齐（原文逐字，与 §4.1 互为印证）**
> "搬出一次 Matmul 结果到 Global Memory 的 base 块是 64 * 64，由于输出格式是 ND，数据类型是 float，搬出下一次 Matmul 结果的起始地址需要偏移一个 baseN 的大小，即 **64 * 4 = 256 字节**，导致 **fixpipe 搬出时 Global Memory 地址非 512byte 对齐**，那么需要设置更优的基本块。"

> "`[baseM, baseN, baseK] = [128, 256, 64]` 和 `[128, 128, 128]` 两种切分方案均满足搬出时 Global Memory 地址 **512Byte 对齐**（每搬出一次 Matmul 结果时，地址分别偏移 **256 * 4byte** 和 **128 * 4byte**），Cube 计算 cycle 数一致，为 `(128*64*256)/(16*16*16) = (128*128*128)/(16*16*16) = 512 cycle`。"

> 计算访存比：`[128,256,64]` → `512 cycle / (128*64*2 + 256*64*2) = 512 cycle / 48 KB`；`[128,128,128]` → `512 cycle / 64 KB` → **前者更优**。

> **对本赛题的直接含义**：我们是**向量算子**（不是 Cube），但"**输出 GM 起始地址要 512 B 对齐**"完全通用——`y` 每次写出起始地址若落在 256 B 偏移就会掉到 32B 档。**这是 F3.11 之后 mte2 成新瓶颈时零风险的一刀。**

### 5.4 原文的适用范围声明（逐字，别越界）

> "但需要注意的是，优化分核逻辑和基本块一般在**输入数据 shape 足够大、数据量足够多**时，才能分满核和使能最优的基本块。因此，**大 shape 场景下 MTE2 Bound 算子**可参考此案例的优化手段。"

—— 我们的 Case1/2（312 字节级）**明确不属于"shape 足够大"**，不能直接套；Case5 才勉强够。

---

## §6 AIC / AIV 结构与 MIX 协同

### 6.1 「20 核 × (1 Cube + 2 Vector)」原文核实 ✅

**出处 A（官方最佳实践）逐字**
> "在当前案例使用的 AI 处理器上**共 20 个核，每个核中包含 1 个 Cube Core 和 2 个 Vector Core**。程序中设置 blockDim 为实际使用的核数 20。"

> "由于 **Matmul API 都是从 Vector 侧发起的**，按照 Cube Core 和 Vector Core 的配比 **1：2**，在 Matmul tiling 计算中需要**按照 2 倍的 blockDim 数切分**，因此 Tiling 代码中，设置 Tiling API 按照 **40 个核**进行数据切分"

→ **AIC = 20、AIV = 40 的结构 ✅ 确认**，推导链：
1. 物理核（"核"）= 20 个 AI Core；
2. 每个 AI Core = 1 × AIC + 2 × AIV ⇒ AIC = 20，AIV = 40；
3. `blockDim`（Cube 视角）= 20，`usedCoreNum`（Vector/Tiling 视角）= 40 = 2 × blockDim。

**出处 B（官方 3510 页）逐字**
> "本架构中 AI Core 分为 AIC 和 AIV 两个独立的核，分别用于矩阵计算和向量计算。**AIC核与AIV核配比为1：2**。每个核都有自己的 Scalar 单元，能独立加载自己的代码段。"

**⚠️ 与 910B4 实测的张力**：npu-smi 只报 **AI Core = 20**（C F2.1d L137）；仓库修正（F3.10 L138-140）"**AIV 可用数 >20（910B4 常见 40+）**"，并实测 `block_dim=32` 可跑通。
- "20 个物理 AI Core" 与 "AIV 可用 40" **不矛盾**（20 × (1+2) 里 AIV 就是 40）；
- 但 **npu-smi 的 20 到底是 AIC 数还是"AI Core 组"数，无法确认** —— §8-5。

### 6.2 AIC ↔ AIV 的通路：**同步走 SSBuffer，数据走 GM** ★

**官方 3510 页原文（「AIC AIV核间通信」节，全文两段）**
> "该架构支持 **AIC: AIV 为 1:1 和 1:2 的核间通信**，核间通信通过 **SSBuf** 进行，**这一点和 NPU220 架构有所不同，NPU220 架构中核间通信通过 GM 来完成**。"

**「硬件架构图」节关键特点（逐字，共 6 条）**
> - 增加 **L0C Buffer -> UB、UB <-> L1 Buffer** 的数据通路。
> - **删除** Global Memory -> L0A Buffer、Global Memory -> L0B Buffer 的数据通路。
> - **删除** L1 Buffer -> Global Memory 的数据通路。
> - **SSBuffer，用于 AIC 和 AIV 的核间通信**。
> - 增加 SIMD Register File 存储层次（数据从 UB 搬到 Register 计算，中间结果不回 UB）。
> - 新增 SIMT 相关硬件单元。

**结论（把"同步通路"和"数据通路"分开，这是最容易搞混的地方）**

| 走的是什么 | 物理通路 | 依据 |
|---|---|---|
| **同步信号 / flag**（`CrossCoreSetFlag`/`CrossCoreWaitFlag`） | **SSBuffer** | 官方「AIC AIV核间通信」明写"通过 SSBuf 进行"；「硬件架构图」第 4 条 |
| **实际数据**（AIC 算完给 AIV 用） | **GM**（`L0C→GM` 走 FIX，再 `GM→UB` 走 MTE2） | 官方「同步控制>核间同步」模式 2 原文示例 |
| 片上直连（**不经 GM**） | **L0C → UB**（`PIPE_FIX`，128 B/cycle） | 官方带宽表有一行 `L0C Buffer → UB, PIPE_FIX, 128`；「硬件架构图」第 1 条 |
| L1 ↔ UB（同核内 AIV 自己的搬运） | **UB ↔ L1**（MTE1 128 / MTE3 128） | 官方带宽表；「搬运单元>MTE硬通道」"AIV 新增 UB 和 L1 Buffer 之间的硬通道" |

> ⚠ **纠正常见误解**：常有人说"MIX 下 AIC 与 AIV 通过 GM 协同"——**对 3510（910B）不完整**：flag 走 SSBuffer（2201 才是走 GM）；数据在官方示例里确实走 GM，但架构上**新增了 L0C→UB 直连**（不经 GM），这是 3510 相对 2201 的增量能力。

### 6.3 MIX 模式怎么协同：官方 4 种模式 + 逐字示例

**官方「同步控制 > 核间同步」原文（四个模式）**
> - **模式0**：AI Core 核间的同步控制。对于 AIC 场景，同步所有的 AIC 核，直到所有 AIC 核都执行到 `CrossCoreSetFlag` 时，`CrossCoreWaitFlag` 后续指令才执行；AIV 场景同步所有 AIV 核 …
> - **模式1**：AI Core 内部，**AIV 核之间**的同步。如果两个 AIV 核都运行了 `CrossCoreSetFlag`，`CrossCoreWaitFlag` 后续指令才执行。
> - **模式2**：AI Core 内部，**AIC 与 AIV 之间**（**1:2**）。AIC 执行 `CrossCoreSetFlag` 后，两个 AIV 上 `CrossCoreWaitFlag` 后续指令才继续；两个 AIV 都执行 `CrossCoreSetFlag` 后，AIC 上 `CrossCoreWaitFlag` 后续指令才能执行。
> - **模式4**：AI Core 内部，**AIC 与 AIV 之间**（**1:1**）。AIV0 与 AIV1 可单独触发 AIC 等待…

**模式 2 的官方完整示例（逐字，这就是"20×(1 Cube + 2 Vector) 协同"的标准写法）**
> "下面以模式 2 为例说明 AIC 与同一 AI Core 内 AIV 之间的同步过程：**AIC 将 L0C 的计算结果搬运到 GM 后，调用 `CrossCoreSetFlag<0x2, PIPE_FIX>(ID1)`；两个 AIV 通过 `CrossCoreWaitFlag<0x2, PIPE_MTE2>(ID1)` 等待同步标记，再将 GM 的数据搬运到 UB**。其中，`0x2` 表示模式 2，`PIPE_FIX` 和 `PIPE_MTE2` 表示流水类型，`ID1` 为同步标记 ID。CrossCoreSetFlag 之前 PIPE_FIX 流水的指令完成后，CrossCoreWaitFlag 后续 MTE2 流水的指令才执行，**其他流水不受阻塞**。"

**语义细则（官方原文，全部是硬约束）**
> "使用时需传入核间同步的标记 ID(flagId) … **每个 ID 对应一个初始值为 0 的计数器**。执行 CrossCoreSetFlag 后 ID 对应计数器**增 1**；执行 CrossCoreWaitFlag 时若计数器为 **0 则阻塞不执行**；若 **>0 则减一**，同时后续指令开始执行。"

约束清单：
1. `CrossCoreSetFlag` 与 `CrossCoreWaitFlag` **必须成对使用**，否则**可能导致算子超时**。
2. `modeId`：建议 `CrossCoreWaitFlag` **显式配置**与 SetFlag 相同的 modeId。
3. `pipe`：SetFlag 的 pipe = 调用前需完成的流水；WaitFlag 的 pipe = 需阻塞的流水；**两者无需一致**。
4. `flagId`：模式 0/1/2 下必须**相同**；模式 4 下须符合对应关系。
5. "**不允许连续设置同一个 flagId**，以防止计数器状态混乱。"
6. "**同一 flagId 的计数器最多可以设置 15 次。**"
7. 默认：`modeId` = 0；`pipe` = `PIPE_S`（阻塞 PIPE_S 后续指令），"需要阻塞其它流水时，必须显式配置对应的 pipe"。
8. 部分接口内部实现会占用 flagId，需避免冲突（官方另页「核间同步flagId占用说明」）。

### 6.4 `SyncAll` 时延：**原文无任何数据**

| 找过的地方 | 结果 |
|---|---|
| 官方 3510 架构页（同步控制整节） | ❌ 只有语义、计数器规则、模式定义，**零时间数字** |
| 官方 3510 页全文 | ❌ 无 `SyncAll` 字样（讲的是 `CrossCoreSetFlag/WaitFlag` + `Mutex`） |
| 仓库 `Ascend910B硬件性能模型与延迟参考.md` | ❌ 全文无 `SyncAll`；第七章「官方未公开的延迟模型」把"同步"类延迟整体列为缺口（L133） |
| 仓库 FACTS / PITFALLS / PLAYBOOK / 实测汇总 / 迭代记录（全量 grep） | ❌ 0 命中 |
| 仓库唯一的同步相关实测 | 🟡 **核内** 6 对 `SetFlag/WaitFlag` ≈ **0 µs**（B L311 / C F2.1p L569）——**核内，不是跨核，不能替代** |

**唯一间接相关的数字**：`CrossCoreSetFlag/WaitFlag` 计数器**上限 15 次/flagId**（**数量**约束，非时间）。OJ NOP 标定（F3.8）**没做同步类探针**，它插的是标量空转（4.94 ns/iter）。

→ 只能说一句：**我们手上没有任何跨核同步时延的一手数字；任何估算都必须先做一次 NOP 式标定（插 N 次 `SyncAll`，五连提交取斜率）**，这正是 F3.8 那套方法可直接复用的地方（注意计数器 15 次上限，插 >15 次要换 flagId）。

---

## §7 冲突清单

> C1~C4 是**本轮被直接推翻/坐实**的；C5~C14 是口径级修正。

### C1 ❌ **F2.1s「计分取历史最优提交，非最新覆盖」→ 被实时 API 证伪**
见 §2.6。kkio- 在榜 submission 已从 `239076`(09-08) 变为 `6aa7ea062d3dd2c5aeed5dcf`(09-14)，且新分（29.78）**低于**被覆盖的分（`6aa4f15a` 33.82 级）。**`latest` 成立。** 置信度：**高**。

### C2 ❌ **F2.1s「6 族公式全部失败」→ 拟合族选错，公式本身正确**
见 §2.7。真实形式 `(1/n)Σ 100/(1+log₁.₅(tᵢ/Tᵢ))` 在 5 行真实数据上**逐位复现，误差 0.00**。F2.1s 试的 6 族全是"幂/log 求和再线性"，**没有一族是对数倒数**。置信度：**高**。

### C3 ✅ **「15 个测试点」→ 三道题分别 12 / 5 / 15，仓库把三题串了**
- eigh（`6ae1a7d0…`）= **12**（API `testcases` 长度）
- MhcHeadCollapse（`6a7c23a6…`）= **5**（ID 8213~8217）
- quantmatmulreluquant（`6a9a9ec4…`）= **15**（`会话记录_20260914.md:249`）
`CANNJudge计时与得分规则.md:28` 的 15、L195 的分母 15、L234 的"其余 10 个隐藏测试点"、§6.2 的"+1.2 分（=18/15）"**全部要按所在题重算**。置信度：**高**。

### C4 ✅ **`score_mode` 0 vs 1 → 两道不同的题，且不影响任何操作**
见 §2.4。eigh = 1，MhcHeadCollapse = 0，quantmatmulreluquant = 1。且实测两者走**同一公式 + 同一等权平均**，故 mode 差异**对行动无影响**。置信度：**高**（取值）/ **中**（语义差异）。

### C5 ⚠️ **`ratio` 不是"上限为 1"，是"下界为 1"**
`ratio = t / best_time ≥ 1.0`（L79-81、L172），**无上限**（t/T 可到 10，得分 14.97）。真正的"封顶"在**得分**：`t=T` 时取最大 100。混淆来源是 `precision_ratio`（那个确实 1.0 = 完全匹配）——**两个 ratio 别混**。

### C6 ⚠️ **`launch` 开销"只占 5~10%"是错的（本地实测是 kernel 的 3~4 倍）**
`CANNJudge计时与得分规则.md:150/152/159` 说 launch 5~10%、计算 90%+；F2.1g L238-250 实测 per-call 16.28/21.11/18.02/22.87/19.82 vs streamed 4.69/4.96/4.60/4.99/4.50，**launch+sync = 11.6~17.9 µs**，原文结论"**launch+sync 开销是 kernel 本身的 3~4 倍**"。
后来 F3.8（NOP 五连提交，Case3/4/5 **R²=0.998~1.000**）彻底解决：**OJ 计时 = 纯 kernel 执行时间**。
**含义**：①抠 kernel 有效，抠 host 侧在 Case3/4/5 上无效；②**本地 per-call 数字绝不能和 OJ 比**（差 3~4 倍），本地只准用 streamed 做 A/B。

### C7 ⚠️ **主频：规格表 1.5–1.8 GHz vs 实测 1650 MHz 满载 / 800 MHz 空闲**
所有"B/cycle → GB/s"换算若用 1.8 GHz **高估 9%**；本机真值 **1.65 GHz**。且**前 ~25 次只有 800 MHz**（14 → 4.4 µs），**任何首次测量都必须丢弃前 25 次**。仓库自己也有这条告诫（B L26）："做理论下限计算时应取**实测环境的实际值**"。

### C8 ⚠️ **UB 可用量：248 KB（官方默认）/ 256 KB（全开）/ 224 KB（SIMD+SIMT）vs 仓库 192 KB**
`FACTS.md` F3.6 L1044 写"256KB 物理 / **192KB 可用**（ascend-kg）"，与官方 **224/248/256 都对不上**。建议按官方 248 KB 重做 UB 预算——**可能直接解锁 `nH > 4096` 区域**（F3.6 的流式降级可取消）。

### C9 ⚠️ **"msprof scalar 38~46% / mte2 33% / vec 9.5%" 是跨两次实验拼的**
mte2 33% 与 vec 9.5% **只在 F3.10 那一次**（Case5 8,128,32）成立；F2.1e 两次是 mte2 24~26% / vec 8~16%。**且 F3.11 后 mte2 已涨到 39.9% > scalar 34.8%** ⇒ **Case5 的瓶颈已从 scalar 换成 mte2，"削标量"对 Case5 已过期。**

### C10 ⚠️ **"同步有固定开销"在小数量下不成立**
B L355 说"SetFlag/WaitFlag 有固定开销"；探针3 实测 **6 对 ≈ 0 µs**（3.90 → 掏空后 4.00，反而 +0.1）。B L313-315："**关键反直觉发现** … 'GetValue/SetValue 延迟高'的原则在**总量小时不成立**"。→ "减少同步"在本量级预期收益 ≈ 0；但**跨核**同步完全没测过（§6.4），不能一起否定。

### C11 ⚠️ **"mte2 双峰 = 独立机制问题" → 实为频率热身曲线的采样切片**
`实测结果汇总.md` L91-92："**此前观察的'mte2 双峰'（0.85/3.5μs）实为该热身曲线的采样切片**"。→ ①测量必须热身 ≥25 次；②"取快峰为可达成值"**在物理上是错的**（稳态才是真值）；③**S2「mte2 双峰机制探测」工单可取消**——要探的机制不存在。

### C12 ⚠️ **`kMaxCores = 20` 不是硬件上限；"加大核数"已被实测否决**
`block_dim=32` 有效、正确性 PASS，但 Case5 **12.70 vs v119 11.13 µs（+1.57 更慢）**。原文："**负载均衡假设被实测否定**——20 核×2 行比 32 核×1 行快，因单核 group 流水效率 > 多核启动开销 + 单行小批量损失。" → 别再为"20 核分 32 行不均"做负载均衡。

### C13 ⚠️ **429 冷却：仓库里有三个互不相同的值**

| 出处 | 值 | 原文 |
|---|---|---|
| `迭代优化记录.md:60` | **30 秒 ~ 5 分钟** | "需要等待 30 秒到 5 分钟不等" |
| `PITFALLS.md:132`；`README.md:158`；`MhcHeadCollapse_优化全记录_2026-09-08.md:322,496` | **70~80 秒** | "OJ 提交限流 429，需冷却 **70-80 秒**" |
| `docs/PLAYBOOK.md:21-22` | **45~60 秒**（提示 15~53 不等） | "**限流 45~60s** … 捕获 429 后按提示秒数退避重试（**实测提示 15~53s 不等**，一律 sleep 提示值+5）" |
| 另一题 `会话记录_20260914.md:81,179` | **~60 秒** | "login 有频率限制（429），需等约 60s 重试" |

→ **"70~80 s" ✅ 有原文，但最保守且最老**。**最新（PLAYBOOK）的"按平台提示秒数 +5 退避"是唯一自适应做法，建议采信。** 另注意：**`login` 也 429**（与 submit 分开限流），而 `query`/`rank`/`problem`/`download` **免登录 → 不吃 login 限流**（`PITFALLS.md` L243）。

### C14 ⚠️ **`time` 字段单位：同一份材料里自己打自己**

| 出处 | 说法 |
|---|---|
| `Ascend910B硬件性能模型与延迟参考.md:150` | "OJ 框架总开销（含 launch）\| 约 **4.5 ms/call**" ← **未修正** |
| `CANNJudge计时与得分规则.md:9,136,178` | "**μs**（脚本打印标注为 ms 实为 µs）" ✅ |
| `cannjudge-submit-plaintext/SKILL.md:218` | "`time`（**毫秒**）" ← **未修正** |
| `cannjudge_cli.py:224-227` | "平台返回的 time 是裸数字，单位是**微秒（μs）**，非毫秒"；打印 `time_us` + `us` ✅ |
| `迭代优化记录.md:82-86` | 表格仍写 `2.94ms / 4.48ms…`（该文件 L73-78 自己加了"下表写 ms，实际是 μs"的警告） |

**判断：µs 是唯一正确单位**，证据链完整（v031 kernel 4.18 vs OJ 4.48，差 7%；若 ms 则 launch 占 99.9%）。凡见 `ms` 一律按 µs 读。⚠ 但 `迭代优化记录.md:97` 的"11.56ms"这类**本地**大 shape 计时可能是真毫秒——**只有 OJ 返回的 time/best_time 是 µs**。

---

## §8 未证实清单

### 8-1 **eigh 的 12 个测试点是否 = 6 形状 × 2 UPLO**
- `testcases` 数组长度 **12 已证实**；但 API 只暴露 `_id`/`ID`/`type`/`baseline`，**不含 shape 与 UPLO**。`GET /api/testcases/{id}` → **HTTP 403（需登录）**。
- 「6×2」**与 12 相容但不能由本轮证据证实**（中置信度）。需 testcase 详情权限或题目附件。

### 8-2 **跨核同步 `SyncAll` / `CrossCoreSetFlag` 的时延**
- **零一手数据**（§6.4 逐处排除）。官方只给语义与计数器上限 15。
- **证伪方案**：kernel 里插 N 次（1/5/20/100）`CrossCoreSetFlag+WaitFlag`（模式 1，AIV 之间），用 F3.8 的 NOP 五连提交法取斜率（OJ 单次噪声 ±0.6 µs，故斜率要跨数量级）。**注意 flagId 计数器上限 15，插 >15 次必须换 flagId。**

### 8-3 **`DataCopyPad` / `DataCopy` 的固定开销（权威常数）**
- 只有**一个间接实测**：Case1 的 mte2 = **1.721 µs @ 288 B**（C F2.1e / F2.1f L231-232）→ "纯启动延迟"。但这是"该 case 的 mte2 总时间"，**不是受控的 `DataCopy` 单指令延迟**（可能含 DataCopy + 同步 + 描述符构建）。
- 原文明确列为缺口（B L133）："GM↔UB DMA 突发行为 \| 只有'32B 对齐''Loop 模式'等接口描述 \| **无法估算小数据量 DMA 的固定启动开销**"。
- 官方博客全文**无任何 µs/cycle 数字**；官方 3510 页只讲 `DataCopyPad` 的 Loop 模式（Normal / Compact）与 32B 对齐插 Padding 规则，**零时间数字**。
- **证伪方案（最该补、最便宜）**：写只做 `DataCopy` 的微基准，扫 16 B → 64 KB（16 点，每点 ≥25 次热身 + 1000 次采样取中位），拟合 `t = a + b·bytes`，**a 即固定开销**。
- **另注**：`DataCopyExtParams` 的字段定义（stride 单位是 Byte 还是 DataBlock）**在本轮所有一手资料中全部缺席**。

### 8-4 **`iterations` 字段的含义**
- **eigh 的 API 明确给 `"iterations": 5`**（本轮新证据，此前仓库任何材料都没有此题的这个值）。
- 仓库里唯一出现该字段的是**另一题**（`quantmatmulreluquant`，`会话记录_20260914.md:249` "15 testcase，iterations=5，score_mode=1"）。
- **含义仍未知**：可能是"评测重复次数"。若真是重复次数，F3.8 观察到的 ±0.6 µs 单次噪声说明它可能不取最小值（否则噪声应更小）——**纯推测，无原文**。
- MhcHeadCollapse 的 `iterations` **落在本次抓取的截断区，未直接看到**（不猜）。

### 8-5 **npu-smi 的 "AI Core = 20" 是 AIC 数还是 AI Core 组数**
- 若 20 = "AI Core 组"数 ⇒ AIV = 40；若 20 已是 AIV 上限 ⇒ 1:2 在 910B4 上不成立。
- 仓库自评（F2.1d L140）："npu-smi 显示的 20 可能是 AIC 数或资源视图口径；AIV 可用数 >20（910B4 常见 40+）"——**"常见 40+" 无来源**。官方 3510 页只说"配比 1:2"，**不说单卡多少核**。
- 间接支持：cnblogs 原文"共 20 个核，每个核中包含 1 个 Cube Core 和 2 个 Vector Core"——但同句前用"**假设**"，且未写明是 910B。
- **证伪方案**：`npu-smi info -t topo` / `-t board` 看 AIC/AIV 分解；或实测 `block_dim=40` 纯 AIV kernel 能否跑通且正确。

### 8-6 **`score_mode` 的精确语义**
- 已知取值：eigh = **1**，MhcHeadCollapse = **0**，quantmatmulreluquant = **1**（三题）。
- 已实测：**0 与 1 走同一公式 + 同一等权平均**（§2.7）。
- **仍未证实**：mode 值到底区分什么（是否影响 `use_baseline`、是否影响并列处理、是否有别的分支）。**但已证明它对我们的操作无影响**，可以不再追。

### 8-7 **F2.1s 的「20 个用户各自的分数与耗时」原始数据 —— 仓库里没有**
- F2.1s L683-691 只写了结论段落 + "拟合脚本留存路径 `.rivet/scratch/`（本轮 python 会话，输出见会话记录）"。
- 我在 clone 的 `.rivet` 全量搜 `best_time`/`wangyue`/`ranking`，命中文件为 `HANDOFF.md`、`backups/*/FACTS.md` 多份历史快照、`artifacts/.../starflow-*.raw` 会话日志 —— **没有那张 20 用户逐 case 表**。
- **结论：原文无此数据（未随仓库提交）。**
- **替代（更好）**：我用免登录 API 直接抓了完整榜单（eigh `total: 47`、MhcHeadCollapse `total: 86`），并已给出 **5 行可直接复核的完整样本**（§2.7-B），足以把公式钉死。需要更多行可随时 `GET /api/problems/{pid}/ranking?page=N&size=M` 导出。
- ⚠ 抓取注意：Web 抓取工具会**截断长 JSON 的中间段**（保留头部与尾部），所以单页 20 行时中间行会丢。**要逐行取证请用 `size=5` 分页。**

### 8-8 **仓库硬件文档的社区来源可信度**
- `Ascend910B硬件性能模型与延迟参考.md` L253-264 列了 8 条外部来源（arXiv `2607.20120`、`aiwiki.ai`、`agent.blog.csdn.net`、`awesomeagents.ai` 等）。
- **本轮全部未访问核实**；本轮已用官方 3510 页覆盖了其中所有 🟢 级数据。**这些来源的 HBM 容量/带宽/主频/算力，本文件一律不采信为事实**，只作"仓库声称"记录在 §1.1 并标 ⚫。
- 特别地：仓库"主频 1.5–1.8 GHz"与本机实测 1.65 GHz/800 MHz 冲突 → **一律取本机实测**（§7-C7）。

### 8-9 **`L0C → UB` 直连是否可用于我们的算子**
- 官方明确"增加 L0C Buffer → UB 的数据通路"（`PIPE_FIX`，128 B/cycle），是 3510 相对 2201 的增量。
- **但无证据表明 Ascend C 语言层在 CANN 8.5 上暴露了这条通路**——官方架构页讲的是**硬件能力**，不是 API 可用性。
- **状态：硬件存在，软件可用性未证实。**

### 8-10 **MhcHeadCollapse 的 `iterations` 值**
- 见 8-4。抓取截断，未看到。**不猜。**

### 8-11 **我们没读的官方材料（明确列出，避免越界引用）**
- 01 流水优化 blogs/433234、02 内存优化 blogs/433889、04 Tiling 优化 blogs/435547、FlashAttention 最佳实践 blogs/428641
- 官方「核间同步 flagId 占用说明」`key_features.html#inter_core_sync_flagid_usage`
- 官方 `DataCopyPad(ISASI)` API 页、`DataCopyExtParams` 定义页、`SyncAll` API 页
- 我方官方站 `docs/功能参考/07-赛事与题单管理.md`（**在本仓库中不存在**，我只能引用我方转述的行号）

---

## 附录 A：可复现命令

```powershell
# ===== 1) 仓库侧 =====
gh api "repos/SOLECA794/MhcHeadCollapse/git/trees/HEAD?recursive=1" --jq '.tree[].path'
git clone --depth 1 https://github.com/SOLECA794/MhcHeadCollapse.git "$env:TEMP\mhc_gh"

# 单文件取（中文路径必须 percent-encode；PowerShell 重定向会产生 UTF-16，要转码）
$enc = [uri]::EscapeDataString("Ascend910B硬件性能模型与延迟参考.md")
gh api "repos/SOLECA794/MhcHeadCollapse/contents/$enc" -H "Accept: application/vnd.github.raw" > out.md
$txt = [System.IO.File]::ReadAllText("out.md", [System.Text.Encoding]::Unicode)
[System.IO.File]::WriteAllText("out.utf8.md", $txt, (New-Object System.Text.UTF8Encoding($false)))

# ===== 2) OJ 侧（全部免登录，本轮核心证据来源）=====
# 题目详情（含 score_mode / iterations / ranking_submission_mode / testcases 长度）
#   https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19        # eigh
#   https://cannjudge.cn/api/problems/6a7c23a6a52e0f540a8a1779        # MhcHeadCollapse
# 排行榜（分页参数是 page / size；current 会被忽略）
#   https://cannjudge.cn/api/problems/{pid}/ranking?page=1&size=20
# 单次提交详情（含逐 case time / best_time / precision_ratio / testcase_status）
#   https://cannjudge.cn/api/submissions/{submission_id}
```

**PowerShell / 抓取踩坑记录**
1. `gh api "url?recursive=1" --jq '.tree[] | select(...)'` 里 `|` 与 `==` 会被 PS 解析器吞掉 → `function not defined: blob/0`。**只用最简单的 `.tree[].path`，过滤交给 PS。**
2. `gh api ... > file.md` 写出 **UTF-16LE with BOM**，`read` 判为 binary。必须显式转码。
3. `gh repo clone` 走 graphql 易 TLS 超时；`git clone --depth 1` 走 https 才稳。
4. **OJ ranking 分页参数是 `page`，不是 `current`**（传 `current` 会静默返回第 1 页）。
5. **Web 抓取会截断长 JSON 中间段**（保头保尾）→ 逐行取证必须用 `size=5` 小分页。
6. `/api/testcases/{id}` 需登录（403）；`/api/problems/*`、`/api/problems/*/ranking`、`/api/submissions/{id}` 免登录。

---

## 附录 B：一句话决策建议（8 条）

1. **判分公式已定死**：`score = (1/n)·Σ 100/(1+log₁.₅(tᵢ/tbestᵢ))`，n = 题目的 testcase 数（eigh = 12，MhcHeadCollapse = 5）。**不要再怀疑它，也不要再试图从榜上反推别的形式。**
2. **坏提交 = 0 分但可恢复**；`latest` 覆盖。**提交后必须立刻拉 `/api/submissions/{id}` 确认，发现 0 就马上重交。** 别把最后一次提交留给未验证版本（eigh 截止 11-06 04:00Z）。
3. **真正不可逆的是 tbest 缩水**：你什么都没改，分数也会掉（37.97 → 29.78）。**所以"早提交占位"没有意义——分数按提交那一刻的 tbest 算，早交不会锁定高分。**
4. **用量级判断时用 1.65 GHz，不用 1.8 GHz**（本机满载实测 1650 MHz）；换算表见 §1.8。
5. **小 shape 的 mte2 优化目标是"减少启动次数"**（1.72 µs/次），不是提高带宽（109 GB/s 已够用，且 ≤384 KB 与数据量无关）。
6. **ILP 展开上限：AIV Vector 32 / MTE2 16 / MTE3 16**（官方表），超过没有收益还要付 icache 代价。
7. **TPipe 移到 kernel 类外是零成本、无条件、官方推荐**（−17% scalar），只需把 `pipe.` 改 `pipe->`。
8. **512 B 对齐要做**（A2 专属、最坏差 30%、成本近零），**16 KB 阈值对我们已满足别再当解释**；**Case5 的瓶颈已从 scalar 换成 mte2（39.9% > 34.8%），"削标量"对 Case5 已过期，下一步是搬运。**
