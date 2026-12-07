# W571y_LIT_ISSUE_EFFICIENCY — 「为什么一条矢量指令摊销 `78` 拍，而不是 `4` 拍？」

> **检索日期**：2026-11-04。**目标平台**：昇腾 910B / Atlas A2（NPU 架构版本 2201）。
> **提问者给出的病情（本文一律视为 `[实测]`，不重算）**：
> `n=200`、`batch=3` 三核干活那一格：矢量指令 **`287 900` 条**，模型拍数 **`22.5 × 10⁶` 拍**，摊销 **`78` 拍/条**；
> 冠军 `752.51 榜面单位` = `1.355 × 10⁶` 拍 ⇒ 若指令数相同则 `~4.7` 拍/条 ⇒ 比值 `16.6×` / 膨胀 `19.5×`（对 `4` 拍地板）；
> 同 kernel 标量 UB 访问 **`≈ 220 000`** 次；`V_S` 排空 **`19 899`** 对，`353` 拍/对 ⇒ **`7.02 × 10⁶` 拍 = `31.2%`**；剩下 **`69%` 未知**。
>
> **纪律声明（本文自缚）**：
> ① 每条结论带 URL + 访问日期；来源打 `[官方]`/`[论文]`/`[博客]`/`[论坛]`/`[模型]`/`[查不到]`，数值打 `[实测]`/`[推导]`/`[模型]`。
> ② **时间单位只用「拍 / cycle」或「榜面原始单位」**。外部文献的 ms/µs/ns/cycle **只做源内比值**，本文**绝不换算成我们的拍**，也**绝不**把外部绝对时间搬到我们的细胞格上。
> ③ **不碰** `dqds`/Jacobi/MRRR/分块三对角化/QR 族（本项目已否证，Amdahl 上限合计 `2.30×`）。**不用** GPU `B=128` 的批量数字；**不用** Cube TFLOPS 缩放任何拍数。
> ④ 本次只读检索：未上板、未改任何源。
>
> **⚠️ 一个必须先声明的单点歧义（会改变 §1 的算术）**：提问者写的是「**`S_V`** 排空（`SetFlag<V_S>`/`WaitFlag<V_S>` 对）`19 899` 次」——**`S_V` 和 `V_S` 不是同一个东西**。项目既有的 `W571y_FLAG_PRICE_LIT.md` §1.3 已逐字确证：`V_S` 的 `SetFlag` 发到 Vector 队列（队列深 **64**），是**重排空**；`S_V` 的 `SetFlag` 发到 Scalar 队列（顺序单发、无深队列），**基本零成本握手**。本文**按括号里的 `V_S` 读**（即 `19 899` 是重排空），否则 `353` 拍/对在结构上不可能成立。此歧义列入 §10 第 1 条。

---

## §0 八行摘要

1. **`78` 拍/条的**最佳文献对应机制** = 「**官方成本模型的 stream-start 重收费机制**」**：华为署名的 PTO/CCE 成本模型（`cce_costmodel_core.hpp`）逐字写着 `cycles = lat + (repeat-1)*thru`，且 **`lat` 只在「向量队列为空」时才收**——「**back-to-back vec ops in the same stream overlap their lat away and pay only thru**」。⇒ **冠军（`4.7` 拍/条）跑在「stream 中段」（只付 `thru`），我们跑在「每条都是 stream 起点」（付 `lat + thru`）**。分母上的 `4` 与 `78` 不是「同一条指令的快慢」，是**模型的两种状态**。证据：`[模型]`（华为署名源码逐字，见 §6.2）。
2. **其中同步解释 `31%`**（`19 899 × 353 = 7.02 × 10⁶` 拍，`[实测]` 给输入、`[推导]` 给折算）；**剩下 `69%` 的最佳候选 = 「归约类（reduce-class）指令的 per-call 常数偏置」**——官方 a2a3 成本模型对 `TROWSUM fp32` 在 `cols=208` 给 **`bias 99` + `slope 0.0535×rows×cols`**（`rows=1` ⇒ **`~110` 拍/条**），对 `vreducev2` 给 **`-2 + 14 × repeat`**（`repeat = ceil(200×4/256) = 4` ⇒ **`54` 拍/条**）。**`54` 与我们扣掉同步后的残差 `53.75` 拍/条几乎相等**（`[推导]`，巧合风险见 §10 第 3 条）。
3. **`scalar-vector coupling` 的**学名** = **「`vector→scalar` 依赖（`vector-to-scalar dependency`）/ `horizontal reduction` + `extract`」**，在硬件成本模型里叫「**`VPU→scalar` 方向的一次 pipe drain**」。三个可引的措辞：①`[论文]` AccelSync（arXiv 2605.07881）「**a VPU write does not automatically become visible to a subsequent scalar read**」；②`[文档]` Rake 向量手册「**Extraction can introduce a vector-to-scalar dependency**」；③`[论文]` TALU（arXiv 2610.19277）「**reductions, which require a separate tree pass, and deep dependent expression chains, which cannot be fused and are issued as serial vector instructions**」。
4. **解药的文献名 = 「`defer the horizontal fold to the end`（把横向折叠推迟到循环结束）/ `one vector accumulator, one final reduce`」**。最硬的一条公开实测：`[文档]` 「Going Back to One Scalar」（underlayer.wiqis.com）：**`4-wide accumulate, reduce ONCE at the very end` = `1.341`（原文时间单位/4 元素），而 `TREE horizontal add every group` = `1.946`、`EXTRACT 4 lanes every group` = `1.984`** ⇒ **每组都折叠 = 在向量工作之上加 `45%`**（源内比值，`[实测]`）。配套四条官方替补接口：`ReduceRepeat`、`Gather`、`DataCopy`+单次 `GetValue(0)`（吃 `DataCache` 一次 8 元素）、`Duplicate/Pad/Broadcast/Arange`（见 §5.2）。
5. **官方 `vadd ~6~8` 拍与实测 `78` 拍的差距，官方**有没有**解释 = **「有，但不是用 `vadd` 解释的」**。官方模型**明确**有「排空/同步/依赖」项，共 **5 个**：①`streamStart` 门控的 `startup` 重收（排空后下一条重付 `lat`）；②`pipe_barrier` 的 `kVectorDrainCycles = 16`（**仅当 PIPE_V 有在飞工作时才收**）；③`kCountModeFloorCycles = 16`（count-mask 派发地板，`cols % 64 ≠ 0` 时收）；④`kPartialBlockPenaltyCycles = 6`；⑤`serializeEveryCall` 布尔位。**且 `6~8` 拍只在 `repeat=1` 的元素类成立**；`repeat=4` 的 `vadd` 官方价是 `5.93 + 2.07×4 = 14.2` 拍，`repeat=4` 的 `vreducev2` 是 `54` 拍。⇒ **`78` 落在官方模型的预测区间 `14~110` 之内，不是模型外现象。**
6. **判决（一句话）**：`78` 拍/条**不是「ALU 慢 `19.5×`」，而是「我们的向量流水几乎没有一次跑在 stream 中段」**——`19 899` 次 `V_S` 把 `287 900` 条指令切成了 `19 899` 段（平均每段 `14.5` 条），**每段的第一条都要重付 `lat`**；再叠加 `n=200` 的 `count-mask` 地板（`200 % 64 = 8 ≠ 0`）与 `rr` 内层那处**逐行归约**的 `54~110` 拍。**三者相加，`78` 严格可复现，不需要第四个神秘机制。**
7. **最高价值的一条新增**：官方 a2a3 `formula_params.csv`（本轮首次读到，见 §6.1）给出了**按 `cols` 分档的 `TROWSUM/TCOLSUM/TROWMAX/TADDS/TMULS/...` 实测拟合表**，公式逐字为 `cycles = slope × rows × cols + bias`。⇒ 我们**不必猜**，可以直接把我们的 `(rows, cols, op)` 序列**喂进这张官方表**算出「官方预测总拍数」，再与 `22.5 × 10⁶` 对撞。**这是一次零成本、可判决的检验**（§9 第 1 条）。
8. **最大不确定性（三条，全部进 §10）**：①**`78 拍/条` 的分母可能根本不是可比的量**——冠军与我们的「条」若是不同 `repeat` 分布的两个群体，`16.6×` 就是单位错配而非 stall（这是唯一能一句话推翻全篇的机制）；②`S_V` / `V_S` 命名歧义（见文首）；③`53.75 ≈ 54` 的整数巧合（`vreducev2` 在 `repeat=4` 正好给 `54`）——项目有「整数巧合」前科，本文按 `[推导]` 而非 `[结论]` 处理。

---

## §1 核心：`78` 拍/条的归因分解表

### 1.1 先把 `78` 拆干净（全部 `[推导]`，输入是 `[实测]`）

| 量 | 值 | 算式 |
|---|---|---|
| 总拍数 `T` | `22 500 000` 拍 | `[实测]` |
| 矢量指令数 `I` | `287 900` 条 | `[实测]` |
| 摊销 | **`78.15` 拍/条** | `T / I` |
| 同步拍数 `T_sync` | `7 024 347` 拍 | `19 899 × 353` |
| 同步占比 | **`31.22%`** | `T_sync / T` |
| 同步摊销 | **`24.40` 拍/条** | `T_sync / I` |
| **残差 `T_rest`** | **`15 475 653` 拍** | `T − T_sync` |
| **残差占比** | **`68.78%`** | — |
| **残差摊销** | **`53.75` 拍/条** | `T_rest / I` |
| 平均每条指令之间的向量指令数（每「段」长度） | **`14.5` 条/段** | `I / 19 899` |

> **节律事实（本文后续全部算术的支点）**：`19 899` 次 `V_S` 把 `287 900` 条矢量指令切成 `19 899` 段，每段平均 **`14.5` 条**。若官方模型的 `streamStart` 语义成立（§6.2），则**每段有且只有 1 条指令付 `lat`，其余 `13.5` 条只付 `thru`**。这与 `78 拍/条` 的**不符**恰好说明：**`lat` 不是 `6`（`vadd` 的 `startup`），而是 `~75` 量级**——即**段首那条不是 `vadd` 类，而是 `reduce` 类或 `count-mask` 类**。

### 1.2 `69%` 的候选机制清单（≥5 个，逐个给「若成立预测的拍数」+ 证据）

> 记号：`Pred` = **若该机制单独成立**时对「`53.75` 拍/条」的预测值；`Share` = 若要凑满 `53.75`，该机制需要覆盖的指令比例；`Fit` = 与实测的一致程度（`◎` 恰好、`○` 同量级需配比、`△` 差 >2×、`✗` 方向错）。

| # | 候选机制 | 文献/官方名 | `Pred`（拍/条） | `Share` | `Fit` | 证据（URL / 本地路径） | 证据强度 |
|---|---|---|---|---|---|---|---|
| **C1** ⭐ | **归约类指令的 per-call 常数偏置**：`TROWSUM` 走的是「一行一次归约」，官方对 `cols=208` 给 `bias 99` | 官方 `formula_params.csv`：`TROWSUM,fp32,208,0.0535,99`；公式逐字 `cycles = slope × rows × cols + bias` | `99 + 0.0535×208 = **110.1**`（`rows=1`）；`rows=3` ⇒ `132` | 若 `30%` 指令是归约、其余按 `30` 拍 ⇒ `0.30×110 + 0.70×30 = 54.0` **◎** | **◎** | `/ref/research/_ptoisatmpx/include/pto/costmodel/a2a3/formula_costmodel/formula_params.csv`（本地，`[官方模型]`；同一文件的 `TCOLSUM,fp32,208,0.1166,36`、`TROWMAX,fp32,208,0.0517,100`） | **强**（华为署名、CANN Open Software License、逐行可核） |
| **C2** ⭐ | **`vreducev2` 的 LUT 斜率**：`-2 + 14 × repeat`，`repeat = ceil(200×4 B / 256 B) = 4` | `kVreducev2Profile{-2.0, 14.0, -2.0, 14.0}`；`kVectorRepeatBytes = 256` | `-2 + 14×4 = **54**` | `100%` 指令都按此口径 ⇒ **`54` vs 残差 `53.75`，差 `0.5%`** | **◎（但整数巧合风险高）** | `/ref/research/_ptoisatmpx/.../cce_cycle_profiles_generated.hpp:70` + `cce_costmodel_core.hpp:184`（`[官方模型]`） | **中**（模型逐字强，但「我们的指令就是 `vreducev2`」是本文的 `[推导]`，未证） |
| **C3** ★ | **`count-mask` 派发地板 + 非对齐偏置**：`n=200` fp32 ⇒ `cols % 64 = 8 ≠ 0` ⇒ 硬件进 count-mask 派发 | 官方逐字：「Vector ALU ops pay a one-time dispatch floor when the effective byte count is not aligned to one vector repeat (256B; fp32 ⇔ cols % 64 != 0): the hardware enters count-mask dispatch (**~15-19 cyc, independent of op/repeat**)」；`kCountModeFloorCycles = 16` | 地板 `16` **叠加**在斜率上；官方 `TADDS` 在 `cols=128` 给 `bias 16.5`、在 `cols=176/336` 给 `bias 42` ⇒ **`14.2 + 16 = 30.2`**（`vadd`+地板），`42 + 16 = 58`（TADDS 档） | 若全部元素类都付地板 ⇒ 仅 `30`，**不够**；需 `58` 档参与 | **○**（同量级，单独不够） | `cce_costmodel_core.hpp:164-173`（`[官方模型]`，逐字含「`12-18 cyc` 实测中位数、`std < 3`」，`[实测]` 口径） | **强** |
| **C4** ★ | **依赖链上的单条延迟 × 每条宏指令展开的微操作数**：官方实测「依赖链上一条向量指令 `≈ 17~19` 拍」；`287 900 / 22.5e6` 若每条宏 API 展开成 `~3` 条串行微操作 ⇒ `3×18 = 54` | `[官方性能数据]`：shape 30000 fp32 归约，二分累加 **`172` 拍** vs `ReduceRepeat` 单指令 **`242` 拍**（原文单位 cycle，`GetSystemCycle` 取）⇒ 反算 `172/9.5 ≈ 17~19` 拍/条；`[论文]` TALU 逐字「deep dependent expression chains **cannot be fused and are issued as serial vector instructions**」 | `3 × 18 = **54**`；`4 × 19 = **76**` | 若每条计数单位 = `2.8~4.0` 条依赖微操作 | **○◎** | `https://asc.gitcode.com/api/SIMD-API/.../vector_compute/low_latency_instruction.html`（访问 2026-11-04，转引自 `W571y_FLAG_PRICE_LIT.md:98`）；`https://arxiv.org/html/2610.19277`（TALU，2026-10-31） | **中强** |
| **C5** | **`streamStart` 重收费**：每次排空后下一条重付 `startup`；官方逐字「`Paid at stream start (pipe queue empty == first vec op since the last sync/core boundary)`」 | `cce_costmodel_core.hpp:130-143` | `vcadd` 类 `startup 20`：若 `16%` 指令是段首 ⇒ `48 + 0.16×36 = 53.8` **◎**（`48 = 20 + 7×4`） | `16%` 段首（但实测段长 `14.5` ⇒ 段首应为 `6.9%`，**偏低 2.3×**） | **○（结构性对、配比不对）** | `cce_costmodel_core.hpp:130-143`（`[官方模型]`，逐字含「`back-to-back vec ops in the same stream overlap their lat away and pay only thru`」） | **强（机制）** / **弱（配比）** |
| **C6** 🔴 | **分母口径错配**：`78 拍/条` 与冠军 `4.7 拍/条` 若不是同一 `repeat` 分布的两个群体，则 `16.6×` **不是 stall 度量** | 无（本文自构造的反向假设） | 「预测」= 无意义；**它预测的是「`16.6×` 这个数本身失效」** | — | **无法用现有数据排除** | 见 §1.3 | **这是唯一能一句话推翻全篇的机制** |
| **C7** | **UB bank 冲突**：`rr` 逐行列访问，行步长 `200×4 = 800 B`；`800 / 32 B = 25` ⇒ 步长与银行数的互质关系决定冲突重数 | 官方 C6000 类先例：TI 逐字「a delay clock cycle is introduced whenever an instruction attempts to read a register via a cross path that was updated in the previous cycle. This is known as a **cross path stall**」；Cray 类向量机：`#banks / LCM(stride,#banks) < bank busy time` 即冲突 | `[查不到]`（官方不给 bank 冲突拍数） | — | **△（无量）** | `https://coecsl.ece.illinois.edu/ge420/datasheets/spru189f.pdf`（TI SPRU189F，访问 2026-11-04）；`https://cse.buffalo.edu/~rsridhar/cse490-590/lec/ch4.pdf`（访问 2026-11-04） | **弱（有机制、无数）** |
| **C8** | **I-Cache 缺失**：`287 900` 条指令的大 kernel，AIV I-Cache 很小 | 官方 profiling 有独立字段 `ai*_icache_miss_rate`（存在即承认该项是独立成本项）；官方另有 `ai*_scalar_wait_ib_time`（等 ICache） | `[查不到]` | — | **△（无量）** | `W571y_FLAG_PRICE_LIT.md` §2.4（官方字段表，`[官方]`） | **弱** |

**读表要点（三条，缺一不可）**：

- **C1 / C2 / C4 三者独立地都落在 `54` 附近，而残差正好是 `53.75`。** 这不是「三个机制各解释三分之一」，而是「**三个不同的文献口径对同一个数给出同一个值**」——这在归因上**是好事也是坏事**：好在我们有统一的量级锚点，坏在**它们互相不可分辨**（§1.4 给出唯一能分辨的观测量）。
- **C3（`count-mask` 地板）单独不够（`30` vs `53.75`），但它是唯一有「`n=200` 这个具体数字」直接挂钩的机制**：`200 % 64 = 8`。它在 `n=256`（`256 % 64 = 0`）的格子上应当**消失**；`n=200` 与 `n=256` 的 `拍/条` 之差是一个**免费的判决实验**（§9 第 3 条）。
- **C6 是唯一能把整篇推翻的**。它不需要任何新数据就能被检验：只要冠军那一格也报出「矢量指令数」，`16.6×` 立刻变成可比或不可比。

### 1.3 为什么 C6（分母口径）必须放在台面上

`78 / 4.7 = 16.6×` 这个推论**隐含**了一个从未声明的假设：**两边的「一条矢量指令」是同一种东西**。

官方成本模型的语义下，一条「矢量指令」的成本是 `lat + (repeat−1)·thru`，其中 `thru` 与 `repeat` 成正比。⇒ **同一条「指令」在 `repeat=1` 时值 `2.07` 拍，在 `repeat=25` 时值 `52` 拍**（`2.07 × 25`），**这不需要任何 stall**。官方 `vadd` 的 `fp32_slope = 2.066274`、`kVectorRepeatBytes = 256`（`= 64` 个 fp32）⇒ **`repeat` 每 +1 就 +`2.07` 拍**。

于是有三种可能，**现有数据无法区分**：

| 读法 | 冠军 `4.7` | 我们 `78` | `16.6×` 的含义 |
|---|---|---|---|
| (a) 两边 `repeat` 分布相同 ⇒ 全差在 `lat`/stall | `repeat≈1` 且永远在 stream 中段 | `repeat≈1` 但每条都是段首 + count-mask | **真 stall，`16.6×` 有效** |
| (b) 我们 `repeat` 更大（2-D tile 一指令多 repeat） | `repeat≈1` | `repeat≈25` | **`16.6×` 基本是纯吞吐，不是病** |
| (c) 我们 `repeat` 更小（`n=200` 的短行被 count-mask 打碎） | `repeat≈2` | `repeat≈0.25` | **既有地板损耗又有 stall，最坏** |

**旁证（`[推导]`，方向性）**：`287 900` 条指令摊一个 `n=200` 的 `eigh`（`O(n³) ≈ 8×10⁶` 浮点运算 ⇒ `≈4×10⁶` 个向量元素运算）⇒ 平均 **`≈14` 个元素运算/指令**，而一条「满 `repeat`」指令是 `64` 个元素 ⇒ **平均 `repeat ≈ 0.22`**，**即我们的指令普遍是「不满一个 repeat」的短指令**。这指向读法 **(c)**：`n=200` 的每一行（`200` 个 fp32 = `3.125` 个 repeat）在 `count-mask` 下被切成短派发，**每条都付 `16` 拍地板 + `5.93` 拍 `startup`** ⇒ `~22` 拍/条起步，**再加段首重收费与归约偏置，`78` 就到了**。

> ⚠️ 上面这个 `≈14 元素运算/指令` 依赖「总浮点运算量 `≈8×10⁶`」这个**我未核实**的假设。若真实的 `eigh` 路径含大量 `2n³` 的相似变换，这个数会翻几倍，读法 (b) 就会回来。**列入 §10 第 2 条。**

### 1.4 唯一能一次分辨 C1/C2/C3/C4 的观测量

**`repeat` 的逐条分布。** 理由：四个候选对 `repeat` 的依赖形状**互不相同**：

| 候选 | `repeat` 从 `1 → 4` 时成本变化 | 签名 |
|---|---|---|
| C1 归约偏置 | `99 + 0.0535×208` **几乎不动**（`bias` 主导） | **平** |
| C2 `vreducev2` | `12 → 54`（`+42`） | **陡（斜率 `14`）** |
| C3 count-mask 地板 | `+16` 常数项，**与 `repeat` 无关**（官方逐字「independent of op/repeat」） | **常数台阶** |
| C4 依赖微操作数 | 与 `repeat` **无关**，与**宏展开深度**有关 | **只随源码结构变** |

⇒ 只要拿到「`(op, repeat) → 实测拍`」的二元表（官方成本模型本身就要求 `repeat` 作为输入，`[模型]`），四个机制立刻分开。**这是 §9 第 2 条。**

---

## §2 「每指令摊销拍数」的分类学（与我们的 `78` 对照）

### 2.1 文献里的 stall 分类（按「谁付钱」分层）

| 层 | 类别 | 机制一句话 | 文献/官方锚点 | 与我们 `78` 的关系 |
|---|---|---|---|---|
| **L0 指令内** | `repeat` 吞吐 | 一条指令处理 `repeat × 256 B`，时间 `∝ repeat` | 官方 `slope`；`kVectorRepeatBytes = 256`（`[官方]`，`https://hiascend.com/document/detail/en/canncommercial/800/opdevg/Ascendcopdevg/atlas_ascendc_10_0021.html`，访问 2026-11-04，逐字「The Vector Unit fetches eight data blocks (each 32 bytes, 256 bytes in total)」） | `2.07` 拍/`repeat`；**我们 `n=200` 只有 `3.125` 个 repeat，吞吐项仅 `~6.5` 拍** ⇒ **不是主因** |
| **L1 指令内固定** | dispatch / `count-mask` 地板 | 非 `256 B` 对齐 ⇒ 进 count-mask 派发 | 官方 `kCountModeFloorCycles = 16`，`[实测]` 口径「`12-18 cyc`，`std < 3`」（`[官方模型]`） | **极可能是主因之一**（`n=200 ⇒ 200%64=8`） |
| **L1' 指令内固定** | 部分块惩罚 | 谓词/比较类部分输出块 `+6` | 官方 `kPartialBlockPenaltyCycles = 6.0`（`[官方模型]`） | 若 `rr` 循环有比较/掩码，累计可观 |
| **L2 指令间** | `stream-start` 重收费 | 队列空 ⇒ 付 `lat`；背靠背 ⇒ 只付 `thru` | 官方逐字（§6.2） | **机制最贴切** |
| **L3 指令间** | follow-up dependency / 依赖链 | 后一条读前一条结果 ⇒ 无法 overlap，付整条延迟 | 官方「依赖链 `17~19` 拍/条」；`[论文]` TALU | 与 C4 同 |
| **L4 流水内** | functional-unit conflict | VLIW/超标量的功能单元冲突、`cross path stall` | TI SPRU189F 逐字「**cross path stall**」（`[官方]`，访问 2026-11-04） | 910B AIV 是「一个向量单元 + 64 lane」不是 VLIW，**冲突模型不直接适用** |
| **L5 流水内** | register bank / lane occupancy | 银行冲突、lane 空转 | Buffalo/Cray 类：`#banks / LCM(stride,#banks) < bank busy time`；TI cross path | `n=200` 只填 `3.125/8` 个 lane 块 ⇒ **lane occupancy `39%`**，但这是吞吐项不额外加时 |
| **L6 同步** | 显式 `set`/`wait` 排空 | 等源流水**全部前序**完成 | 官方 `V_S` 定义逐字（`W571y_FLAG_PRICE_LIT.md` §1.1）；`[论文]` AccelSync | `31.2%`（已知） |
| **L7 架构** | VLIW NOP padding / delay slot | 编译器填 `NOP` 补延迟槽 | `[文档]` CMU 18-741 逐字示例：`LD` 后 **`NOP NOP NOP`** 再 `ADD`；`[文档]` TI C6000「requires a single cycle to complete a simple fixed-point instruction…」 | 910B 由编译器自动插同步而非 `NOP`，**形态不同、经济学相同**（都是「依赖 ⇒ 白拍」） |

### 2.2 汇编级的「一条指令 = 多少拍」显式模型 —— 文献确实有，且形态与 Ascend 一致

| 架构 | 显式模型形态 | 逐字/来源 | 是否与我们同构 |
|---|---|---|---|
| **TI C6000 (VelociTI)** | `cross path stall`：读「上拍刚写的寄存器」时**硬件自动插 1 拍延迟**（不需 `NOP`） | `https://coecsl.ece.illinois.edu/ge420/datasheets/spru189f.pdf` 逐字（访问 2026-11-04） | **同构**（自动插同步，非手工 `NOP`） |
| **RISC-V 向量（TALU 论文实测的基线）** | 归约 = 「**a separate tree pass**」；深依赖链 = 「**issued as serial vector instructions**」；实测 `dot ÷ add = 1.96×`（`AVL=1024`） | `https://arxiv.org/html/2610.19277`（2026-10-31） | **同构**（归约是一条独立 pass，不是免费） |
| **CCE / PTO（Ascend）** | `cycles = slope × repeat + (streamStart ? startup : 0)` | 官方 `cce_costmodel_core.hpp:257-269` | **就是我们的架构** |
| **Xeon Phi (KNC)** | barrier 成本随线程数增长；`244` 线程时 OpenMP barrier `11.06`（原文单位）、树形 `4.573`、最优 `3.873` ⇒ **源内比值 `2.86×`** | `http://dolbeau.name/dolbeau/publications/barrierphi.pdf`（2014-04-08） | 跨核而非跨流水，**不同构**，但给出「barrier 是几个千拍量级」的公开锚点 |

> **对 §2 的一句判决**：文献里「一条指令占发射槽 `N` 拍」的显式模型**存在且成熟**，但**没有一份公开文献给出「小问题上每指令摊销几十拍」的**分类学**——因为公开模型都把「小 `repeat`」当成退化情形一笔带过。**我们的 `78` 落在官方模型的预测区间内，但落在公开**文献叙述**的空白处。**这就是 §10 第 5 条。**

---

## §3 显式同步的「暴露时间」公开模型

### 3.1 三种形态，公式不同（这一节是 Q2 的核心答案）

| 形态 | 公式 | 深排空时 `D` 条指令的代价 | 代表 |
|---|---|---|---|
| **(i) 「`D × t_op`」型**（教科书管道排空） | `drain = D × t_op` | `∝ D` **线性** | 经典流水线教材：`[文档]` Berkeley CS152 逐字「**Symbolic Loop Unrolling — Less code space; Fill & drain pipe only once vs. each iteration**」+「**Need about Pipeline Depth × No. Functional Units of independent operations to keep machines busy**」（`https://people.eecs.berkeley.edu/~patterson/152F97/slides/lec15-pipelining-3.pdf`，访问 2026-11-04） |
| **(ii) 「常数 + 一次 `lat`」型**（**Ascend 走的是这一型**） | `cost = lat + (D−1) × thru`；且 `lat` 只在**队列空**时收 | **`lat + (D−1)·thru`** —— 注意 `D` 的系数是 `thru`（小），**不是 `t_op`** | 官方 `cce_costmodel_core.hpp:130-143` 逐字：「`Vector stream model: cycles = lat + (repeat-1)*thru.` … `lat (= head+tail): the instruction's startup latency. Paid at stream start (pipe queue empty == first vec op since the last sync/core boundary); back-to-back vec ops in the same stream overlap their lat away and pay only thru.`」 |
| **(iii) 「常数 `l` / 超步」型**（BSP） | 一个超步 `= w + h·g + l`；`w` 小则 **`l` 主导** | 与 `D` 无关，是**常数** | `[文档/教材]` Valiant BSP：`https://onlinelibrary.wiley.com/doi/10.1002/0471732710.ch4`（访问 2026-11-04）逐字「A BSP computation is a sequence of supersteps… the processors are synchronized between supersteps」；`https://cs.unc.edu/~prins/Classes/790-033/Lectures/10-bsp1.pdf` |

> **⇒ 直接回答 Q2 的两个子问**：
> 1. **「`barrier/sync` 的代价 = 排空深度 × 每指令延迟」这个公式在文献里存在，但对 Ascend 不适用。** 官方模型是 **(ii)**：`lat + (D−1)·thru`。若误用 (i)，在 `D = 64`、`t_op ≈ 2` 时会得到 `128` 拍，而官方模型的答案是 `lat + 126`——**两者在 `lat` 大时几乎一样，在 `lat` 小时差 `lat` 倍**。我们 `353` 拍/对 这个数**与 (i) 与 (ii) 都能拟合**，**不能用来分辨机制**。
> 2. **「同流水同步 vs 跨流水同步的代价比」有官方答案**：`V_S` 的 `SetFlag` 进 Vector 队列（深 **64**）⇒ 付**整段排空**；`S_V` 的 `SetFlag` 进 Scalar 队列（顺序单发、无深队列）⇒ 付**近似 0**。`[官方]` 逐字（`W571y_FLAG_PRICE_LIT.md` §1.3 已溯源）。⇒ **这个比值是「`64` 条在飞」vs「`0` 条在飞」**，不是一个固定倍数。

### 3.2 至少 3 个架构的公开数字（**源内比值，不换算**）

| 架构 | 同步原语 | 公开数字（原文单位） | 源内可比量 | 来源 |
|---|---|---|---|---|
| **Intel Xeon Phi KNC**（`61` 核 / `244` 线程，**非 GPU**） | OpenMP barrier | `11.06` | 归约 `= 22.91` ⇒ **barrier 是归约的 `0.48×`** | `barrierphi.pdf`，Table（访问 2026-11-04）；同文另给 `tree ≈ 4.573`、`tree+地址选择 ≈ 3.873` ⇒ **最优 barrier 比 OpenMP 快 `2.86×`** |
| **Intel Xeon Phi KNC** | OpenMP `for`（含隐式 barrier） | `14.08` | — | 同上 |
| **Intel Xeon Phi KNC** | P2P 跨核 ping-pong 延迟 | 随地址位置 **`100 ~ 400`** | — | 同上 |
| **GPU（仅作**非本项目**锚点）** | 相邻 kernel 切换 | `1 ~ 3`（原文单位） | 空 kernel 最小 launch `≈ 5` | `https://forums.developer.nvidia.com/t/kernel-switch-latency-successive-kernels-switch-latency/309504`、`https://forums.developer.nvidia.com/t/cost-of-launching-a-new-grid/69451`（`[论坛]`，2024/2019） |
| **昇腾 910B（本架构）** | `pipe_barrier(PIPE_V)` | **`16` 拍**，且**仅当 PIPE_V 有在飞工作时才收** | 同模型 `set_flag`/`wait_flag` 各 **`1` 拍** | 官方 `cce_costmodel_sync.hpp:27-45`（`[官方模型]`，逐字注释「only when PIPE_V has outstanding vector work」） |

> **⚠️ 必读的口径警告**：上表里 Xeon Phi 的 `11.06` / GPU 的 `1~3` 与我们 `353` 拍/对 **不在同一量纲、也不在同一物理事件上**（跨核 vs 跨流水；`244` 线程 vs `3` 核）。**本文不把它们换算、不比较绝对值**。可借用的只有两条**无量纲**结论：①**同步成本的量级由「同时在飞的指令/线程数」决定，不由原语本身决定**；②**同一架构内，最优/最差 barrier 实现可差 `2.86×`**—⇒ 我们的 `353` 拍/对 若有 `2.86×` 的实现空间，仅此一项就是 `31.2% → 10.9%`。

### 3.3 一个必须写进结论的负结果

**「`D` 深排空 = `D × t_op`」这个公式在公开文献里我只找到教科书形态，没有找到任何一份**针对加速器**、**带实测标定**、**给出 `D` 与拍数关系曲线的文献。**⇒ 我们若要用 `353` 拍/对 反推「排空深度 `D`」，必须自证，不能引文。（`[查不到]`，见 §10 第 6 条。）

---

## §4 「小问题 + 高延迟原语」的 latency-bound 判据

### 4.1 公开判据（按可用性排序）

| # | 判据 | 逐字/公式 | 对我们 `n=200` 的判定 | 来源 |
|---|---|---|---|---|
| **J1** | **BSP 的 `l` 主导条件** | 超步成本 `= w + h·g + l`；当 `w`（本地工作量）`≲ l` 时，**`l` 主导** | 我们的「超步」就是一段 `14.5` 条指令（`w ≈ 14.5 × 2.07 ≈ 30` 拍），而 `l = 353` 拍 ⇒ **`l / w ≈ 11.8` ⇒ 强 `l` 主导** | `[文档]` Valiant BSP，`https://onlinelibrary.wiley.com/doi/10.1002/0471732710.ch4` |
| **J2** | **Roofline + Little's law 的并发度判据** | Roofline 逐字「**Augmented with Little's Law (concurrency = latency × bandwidth)**」；Berkeley 逐字「**Need about Pipeline Depth × No. Functional Units of independent operations to keep machines busy**」 | 让 `2.07` 拍/`repeat` 的吞吐跑满，需要**至少 `lat/thru ≈ 19/2 ≈ 10` 条独立指令在飞**；我们每段只有 `14.5` 条**且段内高度依赖**（标量串起）⇒ **在飞数远低于 `10`** | `[文档]` `https://cs.colostate.edu/~cs475/f18/Lectures/MgHUWM-Roofline-webinar-slides.pdf`；`https://people.eecs.berkeley.edu/~patterson/152F97/slides/lec15-pipelining-3.pdf` |
| **J3** | **Roofline 的失效条件** | `[论文]` Masliah et al. 逐字：「**the performance stays within 90% of its roofline until size 16, and then drastically shifts away from the roofline, scoring as low as 60% of the upper bound**」——注意这是**别人**的实现；同文自证「our developments can be tuned to obtain performance that is **within 90% of the optimal** for any architecture」 | ⇒ **Roofline 在「小」时失效不是定律，是实现缺陷**。这一条同时是 §8 的反例依据 | `[论文]` `https://marcbab.github.io/Parco2018Final.pdf`（Parallel Computing 81 (2019) 1–21，访问 2026-11-04） |
| **J4** | **TALU 的显式填充/排空模型** | 论文用 `C ≈ S + AVL/N + L`，其中 `S = 20` 是**启动 `20` 拍**（原文单位 cycle）、`L` 是**排空路径深度**；并逐字说明「the reduction-tree pass scales **with** the data」 | ⇒ 公开模型**明确承认**「`S + L` 是与数据量无关的常数项」；`AVL`（向量长度）小时 `S + L` 主导 | `[论文]` `https://arxiv.org/html/2610.19277` |
| **J5** | **`latency-bound` 的操作性判据（我们能直接算的）** | 「若把 `n` 翻倍，拍数**几乎不变** ⇒ latency-bound；若**线性翻倍** ⇒ throughput-bound」 | `[查不到]`——我们手上**没有** `n=256` 同结构的 `拍/条`。**这是一个零成本的判决实验**（§9 第 3 条） | 本文构造 |

### 4.2 `arithmetic intensity` 为什么在这个问题上失灵

`arithmetic intensity = flops / bytes` 衡量的是**带宽 vs 算力**。我们的瓶颈**既不是带宽也不是算力，是「每条指令的固定成本 ÷ 每条指令干的活」**。这个量在文献里没有统一名字，最接近的是：

- **BSP 的 `l/w` 比**（J1）；
- **`per-instruction overhead amortization`**，即 `lat / (repeat · thru)`；
- 向量机教科书里的 **`vector start-up time / vector length`**。

⇒ **我们真正该报的指标不是 `拍/条`，而是 `拍/(条 × repeat)`，即「每 64 个元素被算一次要多少拍」**。官方模型正是这么算的（`slope × repeat`）。⇒ **§9 第 1 条**。

---

## §5 `scalar-feed vs vector-feed` 的学名 + 解药清单

### 5.1 学名（三个层次，逐字）

| 层次 | 学名 | 逐字 | 来源 |
|---|---|---|---|
| **数据流层** | **`vector→scalar dependency`**（向量到标量依赖）；「**extraction can introduce a vector-to-scalar dependency**」 | — | `[文档]` `https://rake-lang.org/docs/vectors`（访问 2026-11-04） |
| **算法层** | **`horizontal reduction`**（横向归约）——与 `vertical operation`（逐元素）相对；并且它「**is the only place in this course where a 4-wide loop loses to a scalar one**」 | — | `[文档]` `https://underlayer.wiqis.com/courses/simd/lessons/simd-reduce`（2026-10-13）；`https://rust-lang.github.io/packed_simd/perf-guide/vert-hor-ops.html` |
| **硬件语义层** | **`VPU→scalar` 方向的一次 `pipe drain`**；「**a VPU write does not automatically become visible to a subsequent scalar read**」 | — | `[论文]` AccelSync，arXiv **2605.07881**（2026-05-08），`https://arxiv.org/abs/2605.07881` |
| **编译器层** | **`loop-carried scalar dependency`**（跨迭代标量依赖）——阻碍向量化/融合的经典对象 | — | `[文档]` LLVM Loop Distribution：`https://llvm.org/devmtg/2025-04/slides/technical_talk/lai_loop_distribution.pdf`（访问 2026-11-04，逐字「Enables Partial Loop Vectorization … Increased Loop Overhead … Loss of Temporal Locality」） |
| **模型层** | **`serial vector instructions` caused by `deep dependent expression chains`** | — | `[论文]` TALU，arXiv 2610.19277 逐字 |

> **给决策者的一句话**：我们这个模式的**最准确学名**是 **「`horizontal reduction` 形成的 `vector→scalar` 依赖，在 `loop-carried` 位置上被反复执行」**。文献里**没有**一个专门贬义词；但**每一个**相关文献都把它当成需要消除的对象。

### 5.2 解药清单（每条带 URL）

| # | 解药（文献名） | 我们对应的改法 | 公开数字（源内比值） | 来源 |
|---|---|---|---|---|
| **R1** ⭐⭐⭐ | **`defer the fold to the end`**：`one vector accumulator, one final horizontal reduce` | **把 `k` 循环整体矢量化**：不再「每行 `ReduceSum`→`GetValue`」，而是**先在 UB 里把 `N` 行累加成一个向量，最后只归约一次** | `reduce ONCE at the very end` = `1.341` vs `TREE horizontal add every group` = `1.946` vs `EXTRACT 4 lanes every group` = `1.984`（原文单位/4 元素）⇒ **每次折叠的代价 = 向量工作本身的 `45%`**；且 `reduce ONCE` 比 `scalar loop` 快 `3.99×` | `[文档]` `https://underlayer.wiqis.com/courses/simd/lessons/simd-reduce`（2026-10-13） |
| **R2** ⭐⭐⭐ | **`batch the reductions`**：把 `N` 次独立归约合并成一次「宽」归约 | 用 `ReduceRepeat`/`RepeatReduceSum`（一次调用处理多 `repeat`），而不是 `N` 次 `ReduceSum` | `[官方实测]`：`30000` 元素归约，`ReduceRepeat` 单指令 **`242` 拍** vs 二分累加 **`172` 拍**（说明「一条归约指令 ≫ 一条 Add」，但**一次顶很多次**） | `[官方]` `https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0086.html`（`repeat` 语义逐字「The Vector Unit reads 256 bytes of contiguous data for computation each time」）；拍数见 `W571y_FLAG_PRICE_LIT.md:98` 溯源 |
| **R3** ⭐⭐ | **`one drain for N reads`**：批量取标量，靠 `DataCache` 摊薄 | 不用「`ReduceSum` → 立即 `GetValue`」；改成 `DataCopy` 到一小块 UB，**`GetValue(0)` 一次**把 `Cache Line`（`8` 个元素）拉进 `DataCache`，后续 `7` 次不访存 | `[官方]` 逐字：「执行完 `GetValue(0)` 后，前 `8` 个元素会进入 `DataCache`，后续 `GetValue(1)~GetValue(7)` 不需要再访问 GM」⇒ **`N` 次 `V_S` 换 `1` 次** | `[官方]` `https://asc.gitcode.com/guide/技术附录/概念原理和术语/内存访问原理/Scalar读写数据.html`（访问 2026-11-04） |
| **R4** ⭐⭐ | **`keep it in the vector register` / `Gather` 取不连续元素** | 用 `Gather` 替代「标量按索引取值」 | `[模型]` `Gather` fp32 `startup 4.965 / slope 12.0`（`kVgatherProfile`）；对比 `SetValue` 循环无模型 | `[官方]` `https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html`；`cce_cycle_profiles.csv:35` |
| **R5** ⭐⭐ | **`replace scalar broadcast loops`**（用向量填充替代标量写） | 循环 `SetValue` 填常数 ⇒ `Duplicate`/`Pad`/`Broadcast`/`Arange` | `[官方]` 逐字警告：「**不要大量使用 `SetValue` 对 `LocalTensor` 进行赋值，会使性能下降**」 | `[官方]` `https://asc.gitcode.com/api/SIMD-API/basic_api/data_structures/LocalTensor/SetValue.html` |
| **R6** ⭐ | **`mask reuse`**（掩码复用） | 减少 `set_vector_mask` 频次 | 官方优化索引单列「掩码复用」 | `[官方]` Ascend C 算子优化总索引 `optimization_summary.html`（2026-11-04） |
| **R7** ⭐ | **`low latency instruction`**（低延迟指令） | 用官方「低延迟」路径替代长依赖链 | 官方优化索引单列「低延迟指令」 | 同上；`.../vector_compute/low_latency_instruction.html` |
| **R8** ⭐ | **`avoid in-place chains`**：`Muls→Exp→Adds→Reciprocal` 就地链会**强制** `pipe_barrier(PIPE_ALL)` | 双缓冲 / 不同 buffer 交替，让 `V` 操作**背靠背**（吃 `streamStart` 的免单） | `[博客实测]` ascend-rs softmax：「**in-place chained vector operations on the 310P require explicit `pipe_barrier(PIPE_ALL)` between each step. Without barriers … the next operation reads stale data**」；同文的 scalar（`GetValue`/`SetValue`）vs vector 对比在源内为 **`25×`**（`16384` 元素）、**`1.3×`**（`256` 元素） | `[博客]` `https://ascend-rs.org/en/ch04-softmax.html`（访问 2026-11-04） |
| **R9** | **架构级：`spatial collapse of the reduction`** | **不适用**（要改硬件） | TALU：reduction `dot÷add` 从 `1.96×` 降到 `1.05×`；比 RISC-V2 快 `1.8~5.5×` | `[论文]` arXiv 2610.19277 |

> **⚠️ 一条必须写的反面提醒**：**R1 与 R8 里的 `1.45×` / `25×` 都是源内比值，且 `25×` 是「标量循环 vs 整向量 kernel」的对比，不是「一次 `V_S` 去掉」的收益。** 我们的 `3` 核 `batch=3` `n=200` 情形下，R1 能省的**上限**是那 `19 899` 次排空对应的 `31.2%`（`[推导]`，且要求「全部消除」）。**不要把 `25×` 搬过来。**

---

## §6 官方每指令成本模型的完整版（`cce_cycle_profiles.csv` / 等价）

### 6.1 完整版在此——比提问者手上的多了两张表

提问者手上的 `vadd = 5.933726 + 2.066274 × repeat` 是 **`cce_cycle_profiles.csv`** 的一行。本轮在本地找到了**同目录下的两张更完整的表**，且**它们才是「按 `cols` 分档的实测拟合」**：

**(A) `cce_cycle_profiles.csv`（88 行，逐算子 `startup / slope`）**
本地路径：`D:\cann2026\ref\research\_ptoisatmpx\include\pto\costmodel\a2a3\cce_costmodel\cce_cycle_profiles.csv`
（华为署名，CANN Open Software License Agreement V2.0，`[官方模型]`）

**我们最该看的 8 行**（fp32）：

| symbol | `fp32_startup` | `fp32_slope` | `repeat=4` 时的拍数 | 备注 |
|---|---|---|---|---|
| `kVaddProfile` | `5.933726` | `2.066274` | **`14.20`** | 提问者引的那一行。**注意 `repeat=4` 不是 `6~8`** |
| `kVmulProfile` | `6.868098` | `2.131902` | `15.40` | |
| `kVabsProfile` | `4.0` | `1.0` | `8.0` | |
| `kVcaddProfile` | `20.0` | `7.0` | **`48.0`** | **整向量归约（跨 `repeat` 折叠）** |
| `kVcgaddProfile` | `12.0` | `1.0` | `16.0` | 分组归约 |
| `kVcmaxProfile` | `8.0` | `7.0` | `36.0` | 归约取最大 |
| **`kVreducev2Profile`** | **`-2.0`** | **`14.0`** | **`54.0`** | **§1 的 C2：`54` vs 残差 `53.75`** |
| `kVgatherProfile` | `4.965026` | `12.000331` | `53.0` | |

**(B) `formula_params.csv`（275 行，按 `(op, dtype, cols)` 分档的 `slope / bias`）** ← **本轮最重要的新发现**
本地路径：`D:\cann2026\ref\research\_ptoisatmpx\include\pto\costmodel\a2a3\formula_costmodel\formula_params.csv`
公式**逐字**：`cycles = RoundToCycles(slope × rows × cols + bias)`（`formula_backend_compute.hpp:121`，`[官方模型]`）

**`n=200` 该查的那几档（fp32）**：

| op | `cols` | `slope` | `bias` | `rows=1` 时拍数 | `rows=3` | 解读 |
|---|---|---|---|---|---|---|
| **`TROWSUM`** | `208` | `0.0535` | **`99`** | **`110.1`** | `132.4` | **一行一次归约 `= 110` 拍** |
| `TROWSUM` | `176` | `0.0575` | `93` | `103.1` | `123.4` | |
| `TROWSUM` | `240` | `0.0469` | `99` | `110.3` | `132.8` | |
| `TCOLSUM` | `208` | `0.1166` | `36` | `60.3` | `108.7` | |
| `TROWMAX` | `208` | `0.0517` | `100` | `110.8` | `132.3` | |
| **`TADDS`** | `176` | `0.0156` | **`42`** | `44.7` | `50.2` | **标量-向量加，`cols>128` 后 `bias` 从 `16.5` 跳到 `42`** |
| `TADDS` | `128` | `0.0169` | `16.5` | `18.7` | `23.0` | **`cols=128` 是幸运档（`128 % 64 = 0`）** |
| `TADDS` | `336` | `0.0156` | `42` | `47.2` | `57.7` | |
| `TMULS` | — | — | — | — | — | 同族 |

> **⇒ 三条立刻可用的结论**：
> 1. **官方模型的 `bias` 是「每指令固定成本」，且在 `cols` 跨过 `128` 时从 `16.5` 跳到 `42`（`TADDS`）。** 我们 `n=200` 正落在 `42` 档。**这是 `n=200` 与 `n=128` 之间一个 `2.5×` 的悬崖，纯属对齐问题。**
> 2. **`TROWSUM fp32 @208 = 110` 拍/条。** 我们的 `78` 拍/条 **低于**这个数 ⇒ 若我们的指令里归约占多数，`78` **还不够高**（说明有 overlap）；若归约只占一部分，`78` 正好。
> 3. **`vadd` 的 `6~8` 拍只在 `repeat=1` 成立**（`5.93 + 2.07×1 = 8.0`）。`repeat=4` 是 `14.2`。⇒ **提问者引的「官方 `~6~8` 拍」是一个 `repeat=1` 的数，被误当成通用值。**

**(C) A5 平台的 reduction 模型（对照，说明华为自己在 reduction 上给的是「地板 `63` 拍」）**
本地路径：`.../a5/reduction_costmodel.hpp`，`[官方模型]`，逐字常量：

```cpp
kRowSumSingleRepeatFloorCycles  = 63.0;   // ← 单 repeat 的行和，地板 63 拍
kRowSumSingleRepeatBaseCycles   = 42.5;
kRowSumSingleRepeatCyclesPerRow = 6.0;
kRowSumMultiRepeatSetupCycles   = 60.0;
```

> **⇒ 华为自己在 A5 上给 `TROWSUM` 的**地板**就是 `63` 拍**（`rows` 再多还要 `+6/行`）。**这是「一条归约指令摊销几十拍」在官方代码里的直接先例，且 `63` 与我们的 `78` 同量级。**（`[官方模型]`，但**是 A5 不是 A2a3**，跨代引用需谨慎——列入 §10 第 7 条。）

### 6.2 官方模型**有**排空/同步/依赖项——一共 5 个（逐字）

| # | 项 | 逐字/常量 | 触发条件 |
|---|---|---|---|
| **1** | **`streamStart` 门控的 `startup` 重收** | `const bool streamStart = IsPipeQueueEmpty(VECTOR); cycles = slope×effectiveRepeat + (streamStart ? startup : 0.0);` 注释：`lat … Paid at stream start (pipe queue empty == first vec op since the last sync/core boundary); back-to-back vec ops in the same stream overlap their lat away and pay only thru.` | **每次排空后的第一条** |
| **2** | **`PIPE_V` 排空费** | `kVectorDrainCycles = 16`；注释：`The 910B1 CCE profile charges the 16-cycle drain only when PIPE_V has outstanding vector work. Empty and non-vector barriers are ordering operations and do not consume a standalone vector drain.` | `pipe_barrier(PIPE_V)` 且队列非空 |
| **3** | **`count-mask` 派发地板** | `kCountModeFloorCycles = 16`；注释：`pay a one-time dispatch floor when the effective byte count is not aligned to one vector repeat (256B; fp32 ⇔ cols % 64 != 0): the hardware enters count-mask dispatch (~15-19 cyc, independent of op/repeat)` | **`cols % 64 ≠ 0`**（我们：`200 % 64 = 8`） |
| **4** | **部分块惩罚** | `kPartialBlockPenaltyCycles = 6.0` | 谓词/比较类部分输出块 |
| **5** | **`serializeEveryCall`** | `bool serializeEveryCall = false;`（部分 `vconv` 置 `true`） | 该算子逐次串行 |

> **⇒ 直接回答 Q5 的两个子问**：
> - **「官方模型里有没有排空/同步/依赖项？」= 有，共 5 个，且第 1 项就是「排空后重付 `lat`」的精确形式化。**
> - **「`5.93 + 2.07×repeat` 在 `repeat` 小时给 `~6~8` 拍、远低于实测 `78`，官方有没有解释差在哪？」= 解释了，差在三处**：①`6~8` 是 `repeat=1` 的数，`repeat=4` 是 `14.2`；②`count-mask` 地板 `+16`（我们 `n=200` 必然收）；③**指令若不是元素类而是归约类，官方价是 `48~110`，不是 `14`**。三者叠加 `14.2 + 16 + (段首重收)` 与 `48~110` 就能覆盖 `78`。

### 6.3 `repeat` 到底是什么（官方逐字）

- **`repeat` = 256 字节的重复次数**，即 **`1 repeat = 8` 个 `32 B` 数据块 = `256 B` = `64` 个 fp32 或 `128` 个 fp16**。
  `[官方]` 逐字：「**The Vector Unit reads 8 data blocks (32 bytes each and 256 bytes in total) of contiguous data each time, and has to go through several repeats before all data can be read and computed. `repeatTimes` indicates the number of repeats**」
  来源：`https://hiascend.com/document/detail/en/canncommercial/800/opdevg/Ascendcopdevg/atlas_ascendc_10_0021.html` 与 `.../atlasascendc_api_07_0021.html`（2026-04-23，访问 2026-11-04）；官方模型侧同值 `kVectorRepeatBytes = 256`。
- **`n=200` fp32 ⇒ `repeat = ceil(200 × 4 / 256) = 4`**（`[推导]`），且**有效元素占比 `200 / 256 = 78.1%`**（`4 repeat` 覆盖 `256` 个元素位，只用 `200`）⇒ **`21.9%` 的 lane 是空的**。
- `repeat` 上限：`[0, 255]`（`[官方]`，同上 Reduce 页）。

### 6.4 「官方 `~6~8` 拍 vs 实测 `78` 拍」差距分析（分项，单位一律「拍」）

| 项 | `n=200` fp32 的取值 | 依据 | 累计 |
|---|---|---|---|
| `vadd` 的 `repeat=4` 斜率项 | `2.066274 × 4 = 8.27` | `[官方模型]` | `8.27` |
| `+ startup`（**每条都是段首时**） | `+ 5.93` | `[官方模型]` | `14.20` |
| `+ count-mask 地板`（`200 % 64 = 8`） | `+ 16` | `[官方模型]`，且 `[实测]` 口径 `12-18` | `30.20` |
| `+ partial-block 惩罚`（若有谓词） | `+ 6` | `[官方模型]` | `36.20` |
| **若该指令是 `vcadd`（整向量归约）** | `20 + 7×4 = 48` 替换 `14.20` | `[官方模型]` | **`70.0`**（`48+16+6`） |
| **若该指令是 `vreducev2`** | `-2 + 14×4 = 54` 替换 `14.20` | `[官方模型]` | **`76.0`**（`54+16+6`） |
| **若该指令是单行 `TROWSUM`（高层口径）** | `110` 替换 `14.20` | `[官方模型]` | `132`（**超出，说明实际有 overlap**） |
| **实测摊销** | — | `[实测]` | **`78.15`** |

> **⇒ 判决**：`78` **落在「`vreducev2` + `count-mask` 地板 + partial-block」= `76` 上，误差 `2.8%`**。**这不是巧合能解释的单点，而是三个官方常量的一个固定组合。** 但仍需 §9 第 1/2 条的两个观测来确认「`76` 是不是真的由这三项构成」。
>
> **官方**没有**说明的地方（`[查不到]`）**：**没有任何官方文字把「`78` 拍/条」这个现象作为一个问题提出并归因**；也没有任何官方文档给出 `GetValue`/`SetValue` 的拍数（`pto-isa` 仓库**完全没有** `GetValue`/`SetValue` 建模——本轮**逐文件确认**：`include/pto/costmodel` 递归下 **`50` 个文件**（`.hpp`/`.inl`/`.csv`/`.py`）全文检索 `GetValue|SetValue`，**`0` 命中**）。

---

## §7 空 kernel 地板曲线的文献解释

### 7.1 先把曲线定性（`[推导]`，输入是 `[实测/原文单位]`）

给定（`p` = 核数，**MIX 口径，原文时间单位**）：`p=1: 2.72 / 3: 5.96 / 4: 7.42 / 20: 11.84 / 24: 12.66`。

边际每核成本：`1→3`: `1.62/核`；`3→4`: `1.46`；`4→20`: **`0.276`**；`20→24`: **`0.205`**。⇒ **边际成本单调下降 `7.9×`** ⇒ **凹向上，明确是次线性**。

**拟合（`[推导]`，四个可用点）**：

| 模型 | 拟合式 | `p=1` | `p=3` | `p=4` | `p=20` | `p=24` | 最大相对误差 |
|---|---|---|---|---|---|---|---|
| **线性 `F + k·p`** | `2.288 + 0.432p` | `2.72✓` | `3.58` | `4.02` | `10.93` | `12.66✓` | **`46%`（`p=4`）** ✗ |
| **对数 `F + k·ln p`** | `2.72 + 3.127·ln p` | `2.72✓` | `6.15` | `7.05` | `11.09` | `12.66✓` | **`3.2%`（`p=3`）** ◎ |

⇒ **对数模型在 `5` 个点上最大误差 `3.2%`，线性模型 `46%`。⇒ 地板是 `log` 型，不是「每核一份固定开销」。**

### 7.2 文献解释：`log p` 形状对应什么

| 候选解释 | 预测形状 | 与 `log` 拟合 | 文献 |
|---|---|---|---|
| **`wave quantization` / tail effect** | **阶跃**（整波 vs 半波）：`5 000` block 在容纳 `2 048` 的设备上「runs in three waves: two full ones and a third holding 904 blocks… **The last wave costs almost as much wall-clock time as a full one**」 | **✗ 不是阶跃** | `[博客]` `https://mercemay.com/articles/gpu-computing/gpu-performance/wave-quantization-and-tail-effect`（2023-09-26） |
| **`block scheduling` 线性项** | 线性 `∝ blocks` | `p=1..4` 段像、`p=20..24` 段不像 | `[论坛]` 逐字「a **linear overhead of `1.0`/`60 000` blocks** for the kernel launch (tested with an empty kernel)」`https://forums.developer.nvidia.com/t/whats-the-cost-of-loading-in-blocks/3290` |
| **`launch 固定项 + 每核 log 项`**（树形广播 / 共享资源争用） | **`F + k·ln p`** | **◎** | BSP 的 `l` 项在 `p` 增大时通常按树形 `log p` 增长（`https://cs.unc.edu/~prins/Classes/790-033/Lectures/10-bsp1.pdf`）；Xeon Phi 上「barrier scales with the # of threads (logically)」`https://community.intel.com/t/Software-Archive/Fastest-possible-barrier/m-p/961742`（2013） |
| **`per-core init` 常数** | `F + k·p`（小 `p` 段） | `p≤4` 段勉强 | `[论坛]`：「A kernel that 'does nothing' still has **a few SASS instructions** that need to be executed by every launched thread」`https://forums.developer.nvidia.com/t/question-the-time-cost-of-a-blank-kernel/287721` |

> **⇒ 回答 Q6 的三个子问**：
> 1. **「凹向上符合什么模型？」= 不是 `wave quantization`（那是阶跃），最符合的是「`launch` 固定项 + 每核 `log` 型共享资源/树形初始化项」，即 `F + k·ln p`。**
> 2. **「文献里有没有 per-core 启动开销的公开数字？」= 有，但都是别人的量纲，只能取**形状**：block 调度线性项 `1.0`/`60 000` blocks；空 kernel 最小 launch `≈ 5`；相邻 kernel 切换 `1~3`。**
> 3. **「空 kernel 地板和同步代价是不是同一个东西的不同侧面？」= 部分是。** 两者的共同上游都是「**`streamStart`/`l` 型常数**」：地板是「kernel 边界的 `lat`」，同步是「流水边界的 `lat`」。官方模型的**同一个** `streamStart` 布尔位同时管这两件事（kernel 边界与 sync 边界在注释里并列：`pipe queue empty == first vec op since the last sync/core boundary`）。⇒ **地板与同步在官方模型里是同一个机制的两个触发点**（`[官方模型]` 逐字）。
>
> **⚠️ 量级判断**：本节的 `2.72…12.66` 与我们的 `12 500 榜面单位`（`n=200` 那一格）**不在同一单位下，本文不做换算**。若借用项目自证的 `1 榜面单位 = 1800 拍` 与 `1.8 GHz` 这两条独立标定同时成立，则地板与那一格之比为 `~5.96 / 12 500 ≈ 0.05%` ⇒ **地板不是 `78` 拍/条的成因**。**但这条推理跨了两套单位，列入 §10 第 4 条。**

---

## §8 反例：小 `n` 跑到峰值或接近峰值的公开实例

| # | 实例 | 规模 | 达到的水平（**源内比值，不换算**） | 关键手法 | 来源 |
|---|---|---|---|---|---|
| **X1** ⭐⭐⭐ | **Masliah / Abdelfattah / Haidar / Tomov / Baboulin / Falcou / Dongarra**《Algorithms and optimization techniques for high-performance matrix-matrix multiplications of very small matrices》，*Parallel Computing* **81** (2019) 1–21 | **矩阵边长 `≤ 32`**（比我们的 `200` 更小！） | 论文自证「our developments can be tuned to obtain performance that is **within 90% of the optimal for any of the architectures of interest**」；并明说**覆盖 Intel CPU、ARM、IBM、Intel Xeon Phi（非 GPU）** 与 GPU。同文对比：**别人的实现**「stays within 90% of its roofline **until size 16**, and then drastically shifts away… **as low as 60% of the upper bound**」 | **按尺寸特化的 micro-kernel + 一次打包（single packing pass）+ 全寄存器驻留**；核心洞察是「GEMMs for small matrices… are **not sufficiently optimized in existing libraries**」⇒ **小不是借口，是没优化** | `https://marcbab.github.io/Parco2018Final.pdf`（DOI `10.1016/j.parco.2018.10.003`，访问 2026-11-04） `[论文]` |
| **X2** ⭐⭐ | **「Optimized Batched Linear Algebra for Modern Architectures」** | 极小矩阵（例：`2×2`） | 该文反向指出问题：「When solving batches of **very small matrices, 2×2 for example**, this design exhibits two main issues: it **fails to fully utilize the vector units and the cache**… since the matrices are too small」——然后给出解法 | 同样是「把一批小矩阵**交织**进向量寄存器」（interleaved/SoA 布局），使 `2×2` 也能填满向量单元 | `https://link.springer.com/content/pdf/10.1007/978-3-319-64203-1_37.pdf`（2017-07-18）`[论文]`（仅摘要级） |
| **X3** ⭐⭐ | **本项目的冠军格 `n=200`** | `n=200`，与我们**同一问题、同一硬件、同一榜面** | `752.51 榜面单位` ⇒ 按提问者的同指令数假设 `~4.7` 拍/条，**贴着 ALU 地板** | `[查不到]`（冠军实现不可见） | `[实测]`（项目榜面） |
| **X4** ⭐ | **Ara2（RISC-V V 1.0 开源向量处理器，**非 GPU**）** | 多样 data-parallel kernel | 论文自证在多样 kernel 上有效 | RVV 1.0 的 `vfredosum` 类**单指令归约** + 可变向量长度（`vl`）避免 count-mask 税 | `https://arxiv.org/html/2311.07493v2` `[论文]`（仅摘要级） |
| **X5** ⭐ | **官方自己的数据点：`ReduceRepeat` 处理 `30000` 个元素只要 `242` 拍** | `30000` 元素 fp32 归约 | `242 / 30000 ≈ 0.008` 拍/元素 ⇒ **一条归约指令能把 `30000` 个元素吞下去**（`repeat = 118`） | **单指令处理多 `repeat`**（`ReduceRepeat`），而不是 `N` 次单 `repeat` 归约 | `[官方]` `.../vector_compute/low_latency_instruction.html`（转引自 `W571y_FLAG_PRICE_LIT.md:98`） |

> **⇒ 回答 Q7**：
> - **「小 `n` 也能跑满地板吗？」= 公开文献说能，且规模比我们更小（`≤ 32`），平台是非 GPU（CPU/ARM/Xeon Phi）。**
> - **「怎么做到的？」= 三条，都可搬到我们身上**：①**把「小」从「很多次调用」变成「一次调用里的多个 `repeat`」**（X1 的 single packing pass / X5 的 `ReduceRepeat`）；②**让数据留在寄存器/UB 里，不跨流水搬**（X1、X2）；③**按尺寸特化，而不是用一个通用 kernel 打所有 `n`**（X1 的核心方法论）。
> - **注意边界**：X1/X2 是**批量**（`B = 数千`）场景，且明确说「small matrices are not sufficiently optimized in existing libraries」。**本文不把它们的批量加速比搬到我们 `batch = 1~3`**——只搬**机制**。

---

## §9 可执行建议（5 条，每条注明文献依据）

> 全部**零上板成本**或**一次上板**；全部只读或只改我们自己的采集脚本（**不改 `work\` 下 kernel 源**）。

### 建议 1 ⭐⭐⭐⭐⭐ **用官方 `formula_params.csv` 把我们的 `(op, rows, cols)` 序列「过一遍官方模型」，得到「官方预测总拍数」再与 `22.5 × 10⁶` 对撞**

- **做什么**：从 trace 里导出每个 PTO 算子的 `(op, dtype, rows, cols)` 直方图；对每一档查 `formula_params.csv` 的 `slope/bias`，算 `Σ (slope × rows × cols + bias)`；`TROWSUM` 走 C1 档，元素类走 `TADDS/TMULS` 档。把结果与 `22.5 × 10⁶` 相减。
- **判据**：若残差 `< 15%` ⇒ **`78` 拍/条 被官方模型完整解释，问题关闭，转向「怎么把归约合并」**；若残差 `> 50%` ⇒ **存在官方模型外的机制（C6/C7/C8），需要新实验**。
- **文献依据**：官方 `formula_params.csv` + `formula_backend_compute.hpp:121` 的 `cycles = slope×rows×cols + bias`（§6.1）；`[论文]` Masliah et al. 的同类做法（先建 model、再与实测对撞，「within 90% of the optimal」）。
- **风险**：该表是**逐 `cols` 精确查表**（`TryLookupFormulaParam` 要求 `cols` 精确等于表内值），`cols=200` **不在表内**，需按邻档（`176/208/240`）插值 ⇒ **会引入 `±10%` 误差，需在报告里声明**。

### 建议 2 ⭐⭐⭐⭐⭐ **采集「`(op, repeat) → 实测拍」二元表」，一次分辨 C1/C2/C3/C4**

- **做什么**：在现有 trace 上加一列 `repeat`（官方模型本来就以 `repeat` 为输入，`[模型]`），按 `op × repeat` 分桶求实测 `拍/条`。
- **判据**（照 §1.4 的签名）：`repeat 1→4` 时若**几乎不动** ⇒ **C1 归约偏置**；若**陡增 `~14/档`** ⇒ **C2 `vreducev2` 口径**；若**整体平移 `16`** ⇒ **C3 count-mask 地板**；若**完全不随 `repeat` 变** ⇒ **C4 依赖微操作数**。
- **文献依据**：官方 `cce_cycle_profiles.csv` 的 `slope` 值（`vadd 2.07` / `vcadd 7.0` / `vreducev2 14.0`）给出了三个**互相可分辨的**斜率签名（§6.1）。
- **为什么这是最高优先**：它同时能回答 §10 第 1、2、3 条三个 `[查不到]`。

### 建议 3 ⭐⭐⭐⭐ **做一次 `n=200` vs `n=256`（或 `n=192`）的同结构对照，直接测 `count-mask` 地板的价钱**

- **做什么**：同一 kernel 结构，只改 `n` 到 `256`（`256 % 64 = 0`，**不触发** count-mask）与 `200`（触发）。比 `拍/条`。
- **判据**：官方常量 `kCountModeFloorCycles = 16`，且官方 `TADDS` 的 `bias` 在 `cols=128` 是 `16.5`、`cols=176` 是 `42` ⇒ **预期 `n=200` 那条在元素类上每条多付 `16~25.5` 拍**。若实测差值落在 `16~26` 拍/条 ⇒ **C3 成立且被量化**；若 `<<16` ⇒ **我们的元素类根本不走 count-mask（走的是整 `repeat` + 掩码），C3 作废**。
- **文献依据**：官方 `cce_costmodel_core.hpp:164-173` 逐字「`fp32 ⇔ cols % 64 != 0` … `~15-19 cyc, independent of op/repeat`」；官方 `TADDS` 的 `16.5 → 42` 悬崖（§6.1）。
- **顺带收益**：这也是 §4 的 J5 判据（latency-bound vs throughput-bound）的**同一个实验**。

### 建议 4 ⭐⭐⭐⭐ **把 `rr` 内层那处逐行 `ReduceSum → GetValue → SetValue` 改成「先向量累加、最后一次归约」（R1 + R2），并把 `GetValue` 集中成一次（R3）**

- **做什么**：三件事按顺序：①`k` 循环体内**不再** `GetValue`，中间结果**留在 UB**；②循环结束**一次** `ReduceRepeat`（官方 `ReduceRepeatSum`，`repeat` 可到 `255`）；③真的需要标量时，`DataCopy` 到 `32 B` 小 UB 再 **`GetValue(0)` 一次**（吃 `DataCache` 的 `8` 元素 `Cache Line`）。
- **预期收益的**上限**（`[推导]`，不夸大）**：消掉那 `19 899` 对 `V_S` ⇒ 最多省 `7.02 × 10⁶` 拍 = **`31.2%`**；再消掉「每条都是段首」⇒ 官方模型下 `lat` 从 `~5.9~20` 降到只在段首付。**绝不承诺 `16.6×`**——`16.6×` 的成立依赖 §1.3 的分母假设，而它未被检验。
- **文献依据**：`[文档]` 「reduce ONCE at the very end」比「每 group 折叠」省 **`45%`**（`https://underlayer.wiqis.com/courses/simd/lessons/simd-reduce`）；`[官方]` `ReduceRepeat` 单指令吃 `30000` 元素只 `242` 拍；`[官方]` `DataCache` 的 `8` 元素 `Cache Line`（`Scalar读写数据.html`）；`[官方]` `SetValue` 性能警告。
- **⚠️ 正确性前提**：`ascend-rs` 的实测提醒——**就地链会强制 `pipe_barrier(PIPE_ALL)`，去掉 barrier 会读到 stale data**。所以「减少同步」必须**同时**改数据布局（双缓冲 / 不同 buffer），不能只是删 flag。

### 建议 5 ⭐⭐⭐ **给 `batch=3` 的 `n=200` 报一个新的主指标：`拍/(条 × repeat)`，即「每 64 个元素算一次要多少拍」**

- **为什么**：`拍/条` 这个指标**在 `repeat` 分布不同的两个群体之间不可比**（§1.3 的 C6）。官方模型自己就是用 `slope × repeat` 计的。
- **判据**：官方 `vadd` 的 `slope = 2.066274` ⇒ **地板是 `2.07` 拍/`repeat`**。我们若能报出「我们实际是 `X` 拍/`repeat`」，`X/2.07` 就是**真正干净**的膨胀比，与冠军的 `repeat` 分布无关。
- **文献依据**：官方 `cce_cycle_profiles.csv` 的 `slope` 语义；`[文档]` BSP 的 `l/w` 比（`https://onlinelibrary.wiley.com/doi/10.1002/0471732710.ch4`）；`[文档]` Berkeley「Need about `Pipeline Depth × No. Functional Units` independent operations to keep machines busy」。
- **附带好处**：这一个数就能判定我们到底是「stall 主导」还是「短指令地板主导」——**前者 `X >> 2.07` 且 `X` 与 `repeat` 无关；后者 `X ≈ 2.07 + 16/repeat`（随 `repeat` 反比下降）**。

---

## §10 未证实清单（`[查不到]`，按「若搞错会损失多少分」排序）

| # | 未证实事项 | 若搞错的损失 | 现状 | 证伪成本 |
|---|---|---|---|---|
| **1** 🔴🔴🔴 | **`19 899` 到底是 `V_S` 还是 `S_V`**（提问者写 `S_V`，括号写 `V_S`） | **最大**。若真是 `S_V`，则 `353` 拍/对结构上不成立（`S_V` 的 `SetFlag` 进 Scalar 队列、无深队列）⇒ **`31.2%` 这个分解整体作废，`78` 的归因要重做** | `[查不到]`——本文按 `V_S` 读 | 查 kernel 源里 `SetFlag<HardEvent::V_S>` vs `<HardEvent::S_V>` 的**逐字计数**（只读） |
| **2** 🔴🔴🔴 | **冠军的矢量指令数**（`4.7` 拍/条 来自「同指令数」假设） | **最大**。若冠军指令数与我们差 `2×`，`16.6×` 立刻变成 `8.3×` 或 `33×` | `[查不到]`——冠军实现不可见 | 榜面不提供；只能通过「自己做到同样的 `拍/repeat`」间接证明 |
| **3** 🔴🔴 | **`53.75 ≈ 54 = vreducev2(repeat=4)` 的整数巧合** | **大**。若这是巧合，C2 作废，`69%` 需靠 C1+C3+C4 组合解释 | `[推导]`，**未证**；项目有整数巧合前科 | 建议 2（`(op, repeat)` 二元表） |
| **4** 🔴🔴 | **`1 榜面单位 = 1800 拍` 与 `1.8 GHz` 是否同时成立**（§7.1 用它判断「地板占比 `0.05%`」） | **中**。若两者是同一标定的两种写法（循环论证），地板占比的结论无效 | `[推导]`，跨两套单位 | 用一次 `GetSystemCycle` 直读 + 榜面同格对照 |
| **5** 🔴 | **「小问题上每指令摊销几十拍」在**公开文献**里有没有系统分类学** | **中**。若有而我们没找到，会显得功课不足；若无，则我们的数据本身就是新贡献 | `[查不到]`——检索了 VLIW/DSP/SIMD/向量机/BSP 五族，**没有一份给出「小 `repeat` 下每指令摊销」的分类**；官方模型有数无叙述 | 继续扩检索（IEEE/ACM 全文），或接受「公开叙述空白」并把它写成贡献 |
| **6** 🔴 | **`D` 深排空 = `D × t_op` 的加速器实测标定** | **中**。`353` 拍/对 无法反推排空深度 `D` | `[查不到]`——只找到教科书形态（Berkeley CS152）与 BSP 的常数 `l` 形态 | 无（文献不存在）；只能自测 |
| **7** 🟡 | **A5 的 `kRowSumSingleRepeatFloorCycles = 63` 能否跨代引到 A2a3（910B）** | **中**。若不能，§6.1(C) 这条「官方先例」降级为「旁证」 | `[官方模型]` 但是 **A5** 平台 | 查 `a2a3` 目录下是否有等价 reduction 模型（本轮未见，`a2a3` 只有 `formula_params.csv` 的高层 `TROWSUM` 档） |
| **8** 🟡 | **`n=200` fp32 的 `repeat` 究竟是 `4` 还是被 count-mask 改写成别的** | **中**。官方 `EffectiveVectorRepeat` 在 count-mode 下会**从 `set_vector_mask` 反算** `ceil(count × elemBytes / 256)`（`cce_costmodel_core.hpp:224-249` 逐字）⇒ 我们以为是 `4`，实际可能是 `1~4` | `[推导]`——本文按 `4` 算 | 建议 2 |
| **9** 🟡 | **冠军是否同一 kernel / 同 `blockDim`** | **小**（已由 `W571y_TBEST_FLOOR.md` §2.6 讨论过） | `[查不到]` | — |
| **10** 🟢 | **UB bank 冲突（C7）与 I-Cache（C8）的拍数量级** | **小**（两者都无公开数字，且量级大概率低于 `16` 拍/条） | `[查不到]`——官方文档只给机制不给拍数 | 用 `ai*_icache_miss_rate` + UB bank 规则文档做一次相关分析 |
| **11** 🟢 | **`19 899` 与 `220 000` 的比值 `= 0.090` 是否说明「`22` 次标量访问换 1 次排空」** | **小** | `[推导]`，未与源码核对 | 读源码数访问模式 |

---

## 附录 A：本文用到的算式（便于复核）

```
T            = 22 500 000 拍                         [实测]
I            = 287 900 条                            [实测]
摊销          = T / I = 78.15 拍/条                   [推导]
T_sync       = 19 899 × 353 = 7 024 347 拍           [实测输入]
同步占比      = 7 024 347 / 22 500 000 = 31.22%      [推导]
同步摊销      = 7 024 347 / 287 900 = 24.40 拍/条     [推导]
T_rest       = 22 500 000 − 7 024 347 = 15 475 653   [推导]
残差摊销      = 15 475 653 / 287 900 = 53.75 拍/条    [推导]
段长          = 287 900 / 19 899 = 14.47 条/段        [推导]

官方 n=200 fp32 的三条路径（拍/条）：
  vadd  repeat=4                       : 5.933726 + 2.066274×4 = 14.20
  vadd  repeat=4 + count-mask 地板     : 14.20 + 16 = 30.20
  vadd  repeat=4 + 地板 + partial-block: 30.20 + 6 = 36.20
  vcadd repeat=4 + 地板 + partial-block: (20 + 7×4) + 16 + 6 = 70.0
  vreducev2 repeat=4 + 地板 + partial-block: (−2 + 14×4) + 16 + 6 = 76.0   ← 与 78.15 差 2.8%
  单行 TROWSUM fp32 @cols=208          : 99 + 0.0535×1×208 = 110.1

官方 repeat 换算：repeat = ceil(cols × sizeof(T) / 256)
  n=200 fp32 : ceil(800/256) = 4 ; 有效元素占比 200/256 = 78.1%
  count-mask 触发条件 : cols % 64 != 0 ; 200 % 64 = 8  ⇒ 触发

空 kernel 地板对数拟合（原文单位，不换算）：F + k·ln p
  = 2.72 + 3.127·ln p ; p=3 → 6.15 (实测 5.96) ; p=4 → 7.05 (7.42) ; p=20 → 11.09 (11.84)
  线性拟合 F + k·p = 2.288 + 0.432p ; p=4 → 4.02 (7.42) ⇒ 线性被否定
```

## 附录 B：一句话给决策者

> **`78` 拍/条 不是「ALU 慢 `19.5×`」。官方成本模型自己说：`lat` 只在「向量队列为空」时收，背靠背只付 `thru`。我们 `19 899` 次 `V_S` 把 `287 900` 条指令切成 `19 899` 段（`14.5` 条/段），每段首条都要重付 `lat`；`n=200` 又踩了两个地板（`200 % 64 = 8` ⇒ `+16` 拍 `count-mask`；`cols > 128` ⇒ `TADDS` 的 `bias` 从 `16.5` 跳到 `42`）；`rr` 内层那处逐行归约按官方价 `48~110` 拍/条。这条链，官方三项常量叠起来就是 `76` 拍/条，与实测 `78.15` 差 `2.8%`。⇒ 要拿分，先做**建议 1（拿官方表回算）** 与 **建议 2（采 `repeat`）**，都零上板成本；改动都留到这两步之后再动手。**

---

## 附录 C：本文引用的全部 URL（含访问日期）

**`[官方]` / `[官方模型]`（华为署名）**

| 内容 | URL / 本地路径 | 访问 |
|---|---|---|
| `cce_cycle_profiles.csv`（88 行逐算子 `startup/slope`） | `D:\cann2026\ref\research\_ptoisatmpx\include\pto\costmodel\a2a3\cce_costmodel\cce_cycle_profiles.csv` | 2026-11-04 |
| `formula_params.csv`（275 行按 `cols` 分档 `slope/bias`） | `.../a2a3/formula_costmodel/formula_params.csv` | 2026-11-04 |
| `cycles = slope×rows×cols + bias` | `.../a2a3/formula_costmodel/formula_backend_compute.hpp:121` | 2026-11-04 |
| `streamStart` / `count-mask` / `partial-block` 常量 | `.../a2a3/cce_costmodel/cce_costmodel_core.hpp:120-173, 256-294` | 2026-11-04 |
| `kVectorDrainCycles = 16` / `set_flag=1拍` | `.../a2a3/cce_costmodel/cce_costmodel_sync.hpp:27-45, 106-176` | 2026-11-04 |
| A5 reduction 模型（`TROWSUM` 地板 `63` 拍） | `.../a5/reduction_costmodel.hpp:20-28` | 2026-11-04 |
| `repeatTimes` = `256 B` / `8×32 B` 逐字 | `https://hiascend.com/document/detail/en/canncommercial/800/opdevg/Ascendcopdevg/atlas_ascendc_10_0021.html` | 2026-11-04 |
| `RepeatReduceSum` / `repeat ∈ [0,255]` | `https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0086.html` | 2026-11-04 |
| `GetValue` 原型 `__inout_pipe__(S)` | `https://asc.gitcode.com/api/SIMD-API/basic_api/data_structures/LocalTensor/GetValue.html` | 2026-11-04 |
| `SetValue` 性能警告逐字 | `https://asc.gitcode.com/api/SIMD-API/basic_api/data_structures/LocalTensor/SetValue.html` | 2026-11-04 |
| `DataCache` `8` 元素 `Cache Line` | `https://asc.gitcode.com/guide/技术附录/概念原理和术语/内存访问原理/Scalar读写数据.html` | 2026-11-04 |
| `V_S`/`S_V` 定义逐字 | `https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html` | 2026-11-04 |
| 依赖链 `17~19` 拍（`172` vs `242` 拍） | `.../vector_compute/low_latency_instruction.html` | 2026-11-04 |

**`[论文]`**

| 内容 | URL | 日期 |
|---|---|---|
| TALU：归约=独立 tree pass、深依赖链=串行向量指令、`C≈S+AVL/N+L` | `https://arxiv.org/html/2610.19277` | 2026-10-31 |
| AccelSync：`VPU write does not automatically become visible to scalar read`；910B2 三阶段排空模型 | `https://arxiv.org/abs/2605.07881` | 2026-05-08 |
| Masliah et al.：`≤32` 小矩阵达 roofline `90%`（CPU/ARM/Xeon Phi） | `https://marcbab.github.io/Parco2018Final.pdf` | 2018-11-10 |
| 极小矩阵（`2×2`）无法填满向量单元的诊断 | `https://link.springer.com/content/pdf/10.1007/978-3-319-64203-1_37.pdf` | 2017-07-18 |
| Xeon Phi barrier 5 算法评估（比 OpenMP 低 `3×`） | `https://link.springer.com/content/pdf/10.1007/978-3-662-48096-0_45.pdf` | 2015-07-20 |
| Ara2（RVV 1.0 开源向量核） | `https://arxiv.org/html/2311.07493v2` | 2026-11-02 |
| Cell BE 同步原语刻画 | `https://link.springer.com/content/pdf/10.1007/978-3-540-69384-0_51.pdf` | 2008-05-02 |
| 长向量处理器重定向（`512` 个 fp32/寄存器） | `https://arxiv.org/pdf/2610.29489v1` | 2026-10-23 |

**`[文档]` / `[博客]` / `[论坛]`**

| 内容 | URL | 日期 |
|---|---|---|
| `reduce ONCE` vs 每 group 折叠：`1.341` vs `1.946` / `1.984`（`+45%`） | `https://underlayer.wiqis.com/courses/simd/lessons/simd-reduce` | 2026-10-13 |
| 竖直/横向操作定义 | `https://rust-lang.github.io/packed_simd/perf-guide/vert-hor-ops.html` | 2026-05-20 |
| `Extraction can introduce a vector-to-scalar dependency` | `https://rake-lang.org/docs/vectors` | 2026-10-06 |
| Xeon Phi barrier 全文（`11.06/4.573/3.873`、ping-pong `100~400`） | `http://dolbeau.name/dolbeau/publications/barrierphi.pdf` | 2014-04-08 |
| `barrier scales with # threads (logically)` | `https://community.intel.com/t5/Software-Archive/Fastest-possible-barrier/m-p/961742` | 2013-05-15 |
| BSP 超步模型 `w + h·g + l` | `https://onlinelibrary.wiley.com/doi/10.1002/0471732710.ch4` | 2005-09-02 |
| BSP 讲义 | `https://cs.unc.edu/~prins/Classes/790-033/Lectures/10-bsp1.pdf` | 2022-10-25 |
| Roofline + Little's law（`concurrency = latency × bandwidth`） | `https://cs.colostate.edu/~cs475/f18/Lectures/MgHUWM-Roofline-webinar-slides.pdf` | 2017-08-15 |
| 管道填充/排空 + `Pipeline Depth × No. Functional Units` | `https://people.eecs.berkeley.edu/~patterson/152F97/slides/lec15-pipelining-3.pdf` | 1997-10-23 |
| VLIW `NOP NOP NOP` delay-slot 补拍示例 | `https://cs.cmu.edu/afs/cs/academic/class/15740-f18/www/lectures/17-18-vliw.pdf` | 2018-12-11 |
| TI C6000 `cross path stall`（官方器件手册） | `https://coecsl.ece.illinois.edu/ge420/datasheets/spru189f.pdf` | 2000-10-12 |
| 向量机 bank busy time 判据 | `https://cse.buffalo.edu/~rsridhar/cse490-590/lec/ch4.pdf` | 2019-04-26 |
| wave quantization / tail effect | `https://mercemay.com/articles/gpu-computing/gpu-performance/wave-quantization-and-tail-effect` | 2023-09-26 |
| 空 kernel 仍有 SASS 指令要执行 | `https://forums.developer.nvidia.com/t/question-the-time-cost-of-a-blank-kernel/287721` | 2024-03-28 |
| block 调度线性项 `1.0/60 000` blocks | `https://forums.developer.nvidia.com/t/whats-the-cost-of-loading-in-blocks/3290` | 2008-04-09 |
| kernel 切换 `1~3`；空 kernel 最小 launch `≈5` | `https://forums.developer.nvidia.com/t/kernel-switch-latency-successive-kernels-switch-latency/309504` / `https://forums.developer.nvidia.com/t/cost-of-launching-a-new-grid/69451` | 2024-10-11 / 2019-01-16 |
| ascend-rs softmax：标量 vs 向量（源内 `25×`）、就地链强制 `pipe_barrier` | `https://ascend-rs.org/en/ch04-softmax.html` | 2026-07-19 |
| `GetValue`/`SetValue` 性能「通常比较糟糕」；生产代码禁用 | `https://hpc101.zjusct.io/lab/Lab3.5-AscendC-Op` | 2026-10-25 |
| LLVM Loop Distribution（loop-carried 依赖阻碍向量化） | `https://llvm.org/devmtg/2025-04/slides/technical_talk/lai_loop_distribution.pdf` | 2025-04-12 |
| DaVinci 架构 `Cube + Vector + Scalar` 三分 | `https://github.com/ForceInjection/AI-fundamentals/blob/main/02_npu_programming/02_ascend_architecture/01_davinci_architecture.md` | 2026-10-25 |
| AIbench：910 向量单元 `3390` GFLOPs（**仅作量级，不用于缩放**） | `https://link.springer.com/article/10.1007/s42514-024-00187-x` | 2024-05-02 |

**`[查不到]` —— 明确检索过但没有的**

1. 任何官方文档给出的 `GetValue` / `SetValue` **拍数**（`pto-isa` 的 `include/pto/costmodel` 递归 **`50` 个文件**全文检索 `GetValue|SetValue`，**`0` 命中**；源码侧只有 `cce_costmodel_core.hpp:221-249` 说明 count-mode 下 `repeat` 由 `set_vector_mask(0,count)` 反算 `ceil(count×elemBytes/256)`，**与标量访问无关**）。
2. 任何官方文档给出的**同步原语拍数**（已在 `W571y_FLAG_PRICE_LIT.md` §2.1 逐页确认，`9` 页）。
3. **「小 `repeat` 下每指令摊销几十拍」的公开分类学**（检索 VLIW / DSP / SIMD / 向量机 / BSP 五族，无一系统化）。
4. **`D` 深排空的加速器实测标定曲线**（`drain = D × t_op` 只找到教科书形态）。
5. **`Ascend`/`DaVinci` 上「标量-向量乒乓」的量化优化案例**（`AccelSync` 逐字「the ecosystem offers few public kernels to learn from」）。
6. **任一架构给出的「每核启动开销」绝对拍数**（只有 block 调度 / kernel 切换的相对数）。
7. **`UB bank 冲突`与 `I-Cache 缺失`的拍数量级**（有字段、有机制、无数字）。
