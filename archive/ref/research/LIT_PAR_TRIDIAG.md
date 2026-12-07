# LIT_PAR_TRIDIAG — 并行三对角化/回变换的**同步次数**与**屏障代价**文献检索

- **检索日期**：2026-11-04
- **目标平台（固定上下文）**：昇腾 910B，**40 个 AIV 向量核**（= 20 AI Core × 2 Vector Core，见 [arXiv 2607.20120](https://arxiv.org/html/2607.20120v1) 表 "910B: AI Cores 20 / Vector Cores 40"），fp32
- **任务**：实数对称 `eigh`，n=256，**单矩阵**；批量 4 个矩阵（40÷4 ⇒ 每矩阵 10 核）
- **已实测（父级给定，本文直接沿用）**：三对角化（Householder）**单步 W = 35 µs**（254 步），理想吞吐 **2.26 µs/步** ⇒ 慢 15×；回变换 **单步 10.8 µs**（508 步）；`p* = W/τ`，τ ≤ 3.5 µs 时每矩阵用满 10 核
- **证据等级**：`[A]` = 我本次 `pdftotext` / `web_fetch` 读到原文正文并逐字核对；`[B]` = 读到摘要或官方文档正文；`[C]` = 仅有检索摘要，正文未取到
- **铁律**：本文件是本次任务唯一写出的文件。未修改任何 kernel 源码，未提交。PDF 全部用 `pdftotext -layout -enc UTF-8` 提取（本机 `C:\texlive\2025\bin\windows\pdftotext.exe`），未使用 Adobe Acrobat。

> **一致性警告（读前必看）**：本文 §7 会算出一个**与"τ∈[0.5,5] µs"这条工程假设直接冲突**的结论：若真有 254 次屏障且 τ ≥ 0.14 µs，**光屏障就超过 35 µs 的整个单步预算**。所以要么 τ 实际远小于 0.5 µs，要么"35 µs/步"是在**没有 254 次屏障**的实现上测的。**这个矛盾比任何一篇论文都重要，请先测 τ。**

---

## §0 七行摘要

1. **n=256/p=10 并行三对角化最少几次同步**：**理论地板 3~4 次**（消息下界 `Ω(√p)`，√10 = 3.16，[Ballard–Demmel–Knight, UCB/EECS-2013-131 §2](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf)，2013）。**分段看**：带→三对角这一段最好约 **20 次**（`√p·log(n/√p) = 3.16×6.34`，离下界只差 `Θ(log(n/√p))`，[同上 Table IV](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf)）；**整条流水线**最好 **35~60 次**（`p^δ log²p` = 35~51、`√p(log²p+log n)` = 60，[Solomonik–Demmel–Hoefler, SPAA'17 Table 1](https://spcl.inf.ethz.ch/Publications/.pdf/solomonik-commav-symm-eigenvalue.pdf)，2017）；**经典 ScaLAPACK PDSYTRD 是 254~850 次**（`n log p`）。**文献里没有任何一份给出 n=256/p=10 的"同步微秒数"实测**——所有的 S 都是渐进消息计数，没有 µs 级墙钟。
2. **两阶段法的同步常数**：第一阶段（满→带）`S₁ = O(√p log²p)`（TSQR-HR，p=10 ⇒ ≈35）；第二阶段**用一冲程 bulge chasing（Lang）则是 `O(n)` 次、完全没省**（p=10, n=256 ⇒ ≈256）。所以"两阶段省同步"只在**第二段也用 CA-SBR（`O(p log b)`）**时才成立，否则两阶段合起来 ≈283 次，比单阶段只省 3 倍而非数量级。
3. **SBR / CA-SBR 实际几次**：带矩阵→三对角（只要特征值）`O(p log b)`（p=10, b≈81 ⇒ ≈63 次）；**要特征向量时** Table IV 给出 `O(√p log b + √p log b)`（2D 冗余带约简，p=10 ⇒ ≈40 次）。代价是**回变换的运算量涨 `O(log b)` 倍**。实测只有"共享内存/串行上 2~6× 加速"（Ballard et al., PPoPP'12），**且那次实测不含回变换**。
4. **回变换的并行度与常数**：运算是 **4/3 n³（边算边累积 Q，只碰三角半）到 2 n³（把 Q 作用到完整 n×n 特征向量矩阵）**；三对角化 4/3n³ + 累积 Q 4/3n³ = **8/3 n³** 是教科书写法。同步次数 `O(n/b)`（Lang）或 `O(√p log b)`（CA-SBR），**比三对角化少但同一数量级**；与三对角求解重叠只有 ~10%（tile 任务化实现）。
5. **τ 的标准测法与 τ(p)**：标准做法是**背靠背插 K 次屏障取斜率**（Hoefler 用 LogP 拟合，见 ICPP'05）；`τ ∝ ⌈log₂P⌉`（dissemination / tournament，`rt = max{t_r,t_s}·⌈log₂P⌉`），中央计数器是 `O(P)`。p 从 10 到 40 只涨 **1.5 倍**（⌈log₂10⌉=4 → ⌈log₂40⌉=6）。**文献里没有"单芯片 40 个向量核"这类架构的屏障代价模型**——最接近的是 SW26010 的寄存器通信与 Hoefler 的分布式屏障模型，两者都不能直接套。
6. **最可靠的 2~3 个来源**：① [Solomonik–Demmel–Hoefler, SPAA'17（Table 1 四种方法的 W/Q/S 三方对比）](https://spcl.inf.ethz.ch/Publications/.pdf/solomonik-commav-symm-eigenvalue.pdf)；② [Ballard–Demmel–Knight, UCB/EECS-2013-131 / ACM TOMS 2015（带约简的并行消息数，含特征向量版 Table IV）](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf)；③ [Hoefler, ICPP'05（屏障算法的 LogP 代价模型 + 实测）](https://www.open-mpi.org/papers/icpp-2005/icpp-2005.pdf)。
7. **最大不确定性**：**n=256 这种规模没有任何一篇文献给出"同步次数 × µs"的实测墙钟**。所有 S 都是临界路径上的渐近消息数，常数未知、对数因子被吞掉；`τ` 在我们这台机器上**完全没有实测点**。因此 §7 的加速比表是**模型推演，不是实测**，其结论对 τ 极度敏感（τ 从 0.5 到 5 µs，p=10 的加速比从 8.8× 掉到 4.1×）。

---

## §1 Q1 — 并行对称三对角化的同步次数

### 1.0 三种"次数"必须分清（否则会算错一个数量级）

文献里的"同步次数"其实是三个不同的量，混用会差 100 倍：

| 记号 | 含义 | 我们机器上的对应物 |
|---|---|---|
| **S（BSP superstep 数）** | 全局屏障次数，`α` 计价 | `SyncAll()` 次数 |
| **消息数（messages / latency cost）** | 处理器间点对点/集合消息条数 | 核间 flag / DataCopy 条数 |
| **阶段数（stages / sweeps）** | 算法外层轮数 | 每轮 1 次屏障，但一轮内还有子同步 |

Solomonik 论文把 `α` 明确定义为"time to perform a (global) synchronization"、`S` 为"number of BSP supersteps (synchronization cost)"【[A] SPAA'17 §2】。**本文统一用 S，并明确它等于屏障次数。**

### 1.1 ① `PDSYTRD`（ScaLAPACK）的实际消息数/同步数

**算法结构（一手来源，逐字核对）**【[A] Choi, Dongarra, Pozo, Walker, *The design of a parallel dense linear algebra software library: Reduction to Hessenberg, tridiagonal, and bidiagonal form*, 1995/1996】<https://netlib.org/utk/people/JackDongarra/PAPERS/070_1995_the-design-of-a-parallel-dense-linear-algebra-software-library.pdf>

> "The conversion of the sequential routine for reduction to tridiagonal form DSYTRD to the parallel version PDSYTRD is quite straightforward. The parallel routine calls **PDLATRD** to reduce a panel and to evaluate the corresponding matrices V and W. Then the routine **PDSYR2K** uses V and W to apply the Householder transformations for the panel to the unprocessed part of the matrix."

> "The routine DLATRD is parallelized by replacing the calls to the Level 2 BLAS routines, DSYMV, GEMV, SCAL, DOT, and AXPY by calls to the corresponding PBLAS routines, **PDSYMV, PDGEMV, PDSCAL, PDDOT, and PDAXPY**."

> "This requires the process containing the diagonal block of the matrix A to communicate the **nb values of d** evaluated by a call to PDLATRD to the other process in the template column before returning from PDLATRD. This is done by calls to the BLACS routines **DGEBS2D and DGEBR2D**."

**⇒ 结构结论**：每一个 panel 内是 **nb 个串行的 reflector**，每个 reflector 一次 `PDSYMV`（沿进程列广播 + 归约）+ 一次广播；panel 结束后一次 `PDSYR2K`（2D 网格上的行/列广播）+ 一次 d 向量广播。**每步一次广播 ⇒ 每反射一次同步**，这就是"254 次屏障"在并行实现里的原型。

**同步次数的形式**（一手，表格）

| 方法 | 带宽 W (β) | 垂直通信 Q (ν) | **同步 S (α)** |
|---|---|---|---|
| **ScaLAPACK PDSYTRD** | `n²/√p` | `n³/p` | **`n log p`** |
| ELPA（两阶段） | `n²/√p` | — | **`n log p`** |
| CA-SBR | `n²/√p` | `n² log n/√p` | **`√p (log²p + log n)`** |
| Solomonik Thm 4.4（2.5D） | `n²/p^δ` | `n² log p/p^δ` | **`p^δ log²p`** |

【[A] Solomonik, Demmel, Hoefler, *A Communication-Avoiding Parallel Algorithm for the Symmetric Eigenvalue Problem*, SPAA'17, **Table 1**，我逐字读到的原文表格】<https://spcl.inf.ethz.ch/Publications/.pdf/solomonik-commav-symm-eigenvalue.pdf>（2017）

**⚠️ 三个必须同时读的脚注**：
1. 这张表的标题是 *"Asymptotic costs for **computing eigenvalues**"*——**不含特征向量**。要特征向量时结论会变（见 §2）。
2. 表头注明 `δ ∈ [1/2, 2/3]`。
3. 这些都是**渐近上界**，对数因子里的常数被吞掉了；`n log p` 在 n=256/p=10 给出 850，但真实实现的下限是 `n−2 = 254`（一个反射一次同步），所以**工程区间是 254~850**。

**PDSYTRD 把消息合并（piggyback）试过吗？——试过，被判"不值"**【[A] 同上, §3.1】

> "Rather than sending two messages, it would be more efficient to combine them... This situation arises in the parallel algorithm for reduction to Hessenberg form... **In this instance, however, we have found the performance gain to be small**, and so have chosen to use calls to the PBLAS for these operations, rather than piggybacking messages."

这说明"靠手工合并消息来减少同步"在 1995 年的机器平衡下收益很小。**但这是在分布式内存 + 昂贵消息的语境下的结论；在我们"屏障 1 µs、单步 35 µs"的语境下，比值完全不同，不能照搬这个否定结论。**

> **n=256 / p=10 折合**：`n log₂p = 256 × 3.32 ≈ 850`；绝对下限 `n−2 = 254`。**即 254~850 次。**

### 1.2 ② 两阶段法（满 → 带 → 三对角）的同步数：`O(n/b)` 和 `O(b)` 到底指什么

**先纠正一个容易踩的坑**：`O(n/b)` 是**第一阶段的面板数**（= 串行依赖深度），`O(b)` 是**第二阶段的 sweep 数**，但它们各自还要乘上"每个面板/每轮 sweep 内部的核间同步"，**不是直接等于屏障次数**。文献里"每面板一次归约"才是屏障：

**第一阶段（满→带）：每个 panel 一次树形归约**

| panel 分解方式 | Flops | Words | **Messages** |
|---|---|---|---|
| Householder QR | `O(n²/√p)` | `O(n²/√p)` | **`O(n log p)`** |
| TSQR | `4/3·n³/p` | `O(n²/√p · log p)` | **`O(√p log³ p)`** |
| TSQR-HR | `O(n²/√p)` | `O(n²/√p)` | **`O(√p log² p)`** |

【[A] Ballard, *Algorithmic Improvements for Dense Symmetric Tridiagonalization*, 报告 slides, 2015, "Leading Order Costs for Full-to-Band" 表】<http://users.wfu.edu/ballard/pdfs/EPASA15.pdf>

同一份 slides 里有一句直接印证我们痛点的原文：

> "Full-to-band communicates less than direct tridiagonalization... **However, tall-skinny QR can still be a latency bottleneck — Householder QR requires a synchronization for every column** (and we still have to reduce the band matrix to tridiagonal form)."
> "**Key benefit of TSQR: one parallel reduction.** Householder QR: **one reduction per column**."【[A] EPASA15, slides 11–12】

**⇒ 这就是"把 n−2 次反射的屏障，换成 n/b 次面板的屏障"的那一步**：TSQR 一次归约做掉一整块面板的 b 个反射。这正是 Q1④ 问的"一次同步做完一批反射"的**文献标准答案**，且它的代价是带宽 `×log p`。

**第二阶段（带→三对角）：这才是决定成败的地方**

| 方法 | Flops | Words | **Messages** |
|---|---|---|---|
| Lang（一冲程，传统） | `O(n²b/p)` | `O(nb)` | **`O(n)`** |
| CA-SBR | `O(n²b/p)` | `O(nb)` | **`O(p log b)`** |

【[A] Ballard–Demmel–Knight, *Avoiding Communication in Successive Band Reduction*, UCB/EECS-2013-131, **Table III**（原句："for symmetric band matrices of n columns and b+1 subdiagonals on a machine with p processors... The first row assumes p ≲ n/b")】<https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf>

**为什么一冲程下不来 `O(n)`？原文给了硬理由**【[A] 同上 §5.1.1】：

> "Because **there is a communication step for every column in the band**, the latency cost is `O(n)` messages. **Unless multiple bulges are chased at a time, the latency cost of O(n) cannot be asymptotically reduced.** That is, if a message is sent along the critical path for every parallelogram annihilated, then **the last sweep, which has one parallelogram for each column, will incur O(n) latency cost.**"

**⇒ 关键结论（本文最重要的一条之一）**：**"两阶段"本身并不降低同步次数**。第一阶段省了（`n log p → √p log²p`），但第二阶段若照常用 LAPACK 的一冲程 bulge chasing，同步数回到 `O(n) = 256`。**两阶段要真正减少同步，第二段必须换成 CA-SBR（多 bulge 同时追）**。

**n=256 / p=10 折合**

| 组成 | 公式 | 折合 |
|---|---|---|
| 第一阶段 TSQR-HR | `√p log²p` = 3.16 × 11.06 | **35** |
| 第一阶段（朴素，按面板数） | `(n/b)·log p`，b=32 ⇒ 8 panel × 3.32 | **27** |
| 第二阶段 Lang 一冲程 | `n` | **256** |
| 第二阶段 CA-SBR（1D） | `p log₂b`，b≈81 ⇒ 10 × 6.34 | **63** |
| 第二阶段 CA-SBR（2D 冗余） | `√p log₂b` ⇒ 3.16 × 6.34 | **20** |
| **两阶段合计（Lang 二段）** | 35 + 256 | **≈291** |
| **两阶段合计（CA-SBR 二段）** | 35 + 20~63 | **≈55~98** |

> **⇒ 回答"第一阶段 O(n/b)、第二阶段 O(b)"**：`n/b` 和 `b` 是**串行依赖深度**（panel 数、sweep 数），最优取 `b = √n = 16` 时 `n/b + b = 32`；**但这只是"深度"，每个单元还要乘一次内核树归约的 `log p`**。文献里没有给出把两者合并成一个"屏障次数 = C₁·n/b + C₂·b"形式的显式常数的论文——**这是 §8 的一条未证实项**。

### 1.3 ③ SBR / CA-SBR 的同步常数：`O(√p)` 的"具体常数"是多少

**先看两条原文，它们决定了 CA-SBR 到底是"几十次"还是"几次"：**

**（a）CA-SBR 为什么要多轮 sweep**【[A] Ballard, EPASA15, slide 42，逐字】：

> "If only eigenvalues are desired, CA-SBR gives a theoretical net win, but... **what if we want eigenvectors?** we must accumulate all the orthogonal transformations from the band-to-tridiagonal reduction; we generate `O(n²)` data per sweep; naively, we need `O(n³)` computation per sweep. **In order to achieve `O(p log b) ≪ O(n)` messages, we need to take `O(log b)` sweeps instead of 1 sweep — tradeoff between latency cost and flops/bandwidth cost.**"

**（b）带约简的并行消息数**【[A] UCB/EECS-2013-131, Table III】

- CA-SBR = `O(p log b)` messages（1D，p 个处理器各拥有 `C = n/p` contiguous 列）；
- Lang = `O(n)` messages。

**⇒ 具体常数**：`p log b` 里**没有隐藏常数可挖**——它就是 "每条 sweep 每个处理器发一次"× "`log b` 轮"。对 n=256, p=10：
- 若 `b = n/√p ≈ 81` ⇒ `p log₂b = 10 × 6.34 ≈ 63`
- 若 `b = 32` ⇒ `10 × 5 = 50`
- 若 `b = 16` ⇒ `10 × 4 = 40`

**⇒ 所以"`O(√p)` ≈ 3~10 次"这个说法在 n=256/p=10 上不成立。** 它来自**整条流水线**的 `√p(log²p + log n)` 里的那个 `√p` 因子（=3.16），但**同一行里还有 `log²p + log n = 11.06 + 8 = 19.06` 的乘子**，乘完是 **60**。Solomonik Table 1 原文如此【[A]】：

| CA-SBR 全流水线（只要特征值） | `S = √p(log²p + log n)` |
|---|---|
| p=10, n=256 | `3.16 × (11.06 + 8) = ` **60.3** |
| p=10, n=256（2.5D Thm 4.4, δ=1/2） | `10^0.5 × 11.06 = ` **35.0** |
| p=10, n=256（δ=2/3） | `10^0.667 × 11.06 = ` **51.4** |

**⇒ 结论**：n=256/p=10 的 CA-SBR 全流水线同步数，**由算法分析给出的最好值是 35~60 次，不是 3~10 次**。3~4 次是**纯 `Ω(√p)` 消息下界**（[A] UCB-131 §2 原文："lower bounds simplify to `Ω(n²/√p)` words and `Ω(√p)` messages"），是理论地板，**不代表任何已知算法能取到**。

**再看实测**：CA-SBR 的**并行**同步次数**没有任何实测**。【[A] UCB/EECS-2013-131 §1，逐字】：

> "A preliminary version of this work appeared in [Ballard et al. 2012]. ... We also showed how to extend the sequential algorithm to a **shared-memory parallel** environment. Our implementations obtained **2−6× speedups** over state-of-the-art library implementations. **This paper extends those results in two ways** ... However, **we do not give implementation details or performance results in this work.**"

以及【[A] 同上, §6 Conclusions】：

> "The performance results in [Ballard et al. 2012] **focused on the case of computing eigenvalues only and did not include the cost of the back-transformation phase.**"

> **⇒ 那 2~6× 是共享内存、只要特征值、不含回变换的实测。对我们（要特征向量）不可直接引用。**

### 1.4 ④ "一次同步做一批反射"的实践：blocked reflector / `DLARFB` / `DLARFT` 形态

**有，而且是现代实现的主流做法**，只是它不叫"减少屏障"，而叫**"把 BLAS-2 换成 BLAS-3"**。

**（a）LAPACK 分块形态本身**：`DSYTRD` → `DLATRD`（算 V、W）+ `DSYR2K`（秩 2k 更新）。`DLATRD` 内部用 `DLARFT`/`DLARFB` 的 WY 表示：**b 个反射合成 `(I − Y T Yᵀ)`，一次 BLAS-3 更新做完**。原文【[A] Choi et al. 1995】：

> "V and W are passed to the routine DSYR2K which applies **a block rank 2 update** to the unprocessed panels of A. This update is a Level 3 BLAS operation, and is the main computational task in the reduction to tridiagonal form."

**但注意**：`DLARFT` 只是把**一次 trailing update** 的 b 个反射批量应用，**panel 内部生成这 b 个反射仍然是串行的**（经典 LAPACK 实现里 panel 因子化不并行）。所以**屏障数从 `n−2` 降到 `(n−2)/b` 是对的**，但 panel 内这 b 步要么单核串行、要么仍是 b 次同步。

**（b）现代实现把这层壁垒拆掉了：DAG 任务调度代替屏障**【[A] Luszczek, Ltaief, Dongarra, LAPACK Working Note 244, 2011】<https://netlib.org/lapack/lawnspdf/lawn244.pdf>

> "**The common, strong synchronization point between both stages is then dramatically weakened.** The fine granularity tasks are simply scheduled as soon as their data dependencies are satisfied and this is ensured through the **DTL (Dependence Translation Layer)**. As a result, **the tasks from both stages can potentially overlap** and our experiments show that they in fact do so. As a consequence, the upper left corner of the matrix attains its final tridiagonal form, while the lower right corner of the matrix is still being worked on by the first stage of the reduction."

**⇒ 这是对我们最有价值的一条路线**：**"批大小 vs 同步数"的权衡在任务化实现里被换成了"依赖图深度"，不是"批大小"。** 但我们的 AIV 架构只有**一个全局屏障**、没有细粒度 flag 网络的话，就只能走"批大小 b"这条老路。

**批大小与同步数的权衡曲线（推演，非文献实测）**

| 批大小 b | panel 数 `(n−2)/b` | 每 panel 同步（假设 1 次内核同步） | **总同步 S** | 相对 b=1 |
|---|---|---|---|---|
| 1（不分块） | 254 | 1 | **254** | 1× |
| 8 | 32 | 1 | **32** | 7.9× |
| 16 | 16 | 1 | **16** | 15.9× |
| 32 | 8 | 1 | **8** | 31.8× |
| 64 | 4 | 1 | **4** | 63.5× |
| 128 | 2 | 1 | **2** | 127× |

> **⚠️ 这张表是"如果 panel 内能零同步"的乐观上限**，且**没有计入带宽代价**（TSQR 的 `O(n²/√p log p)`）。更重要的：**b 越大，panel 内那 b 个反射的工作越难在 10 个核上分摊**（panel 只有 `b×n` 数据，b=32 时 32×256，10 核平均 3 行/核——并行度不够）。**所以批大小的实际上限由"panel 内并行度"而非"同步次数"决定。** 这一点文献里我没有找到量化结论（§8）。

---

## §2 Q2 — 回变换（`DORMTR` / 累积 Q）的并行度

### 2.1 ① 回变换是 `2n³` 还是 `4/3 n³`？——**两个都对，看你怎么做**

| 做法 | 运算量 | 出处 |
|---|---|---|
| **边算边累积 Q**（把每个 `H_k` 只作用到已算出的前 `k` 列上） | `4/3 n³`（+ 三对角化 `4/3 n³` = **总计 `8/3 n³`**） | UCLA MA128B 讲义，Vandenberghe：「reduction to tridiagonal form and **accumulating orthogonal matrix costs (8/3)n³**」<http://www.seas.ucla.edu/~vandenbe/133B/lectures/qr.pdf>【[B] 讲义 PDF】 |
| **事后把 Q 作用到完整 n×n 特征向量矩阵**（`DORMTR` 形态，C 是 n×n） | **`2n³`** | Bischof & Sun, *Parallel tridiagonalization through two-step band reduction*, 1994，摘要原句「...of A and **2n³** for ... of Q」（经 UNT 数字图书馆检索片段【[C]，正文被反爬挡住】） |
| 三对角化本身 | `4/3 n³` | Choi et al. 1995「4N³/3 for reduction to tridiagonal form」【[A]】；ICL-UTK-576「xSYTRD requires about `4/3 n³` flops... about **50% of these flops are performed using the BLAS-2 xSYMV**」【[A】<https://icl.utk.edu/files/publications/2013/icl-utk-576-2013.pdf>】 |

**我自己做的量纲核对**（这个推导不引用文献，供交叉验证）：`H_k = I − τ v vᵀ`，`v` 长度 `n−k+1`。
- 作用到 n×n 的 C 上：`w = Cᵀv`（`2n(n−k+1)`）+ `C −= v wᵀ`（`2n(n−k+1)`）= `4n(n−k+1)`；Σ_{k=1}^{n−2} ≈ `4n · n²/2` = **`2n³`** ✓
- 作用到已算的 k 列上：`4k(n−k)`；Σ ≈ `4 · n³/6` = **`2/3 n³`**（≈ 与三对角化的 `4/3n³` 合计 `2n³`，与上面的 `8/3n³` 因定义差一位整数）

> **⇒ 对我们的直接含义**：**边算边累积（只碰三角半）比事后作用到完整矩阵便宜约 1.5~3 倍。**
> **⚠️ 但这条与我们的实测严重不符**：三对角化 `4/3n³ = 22.4 MFLOP` 用 35 µs；回变换若按 `2n³ = 33.6 MFLOP` 应该 ~52 µs，实测却只有 **10.8 µs**（快 3 倍）。这说明：① 我们的三对角化每步效率远低于回变换（更可能是 BLAS-2 逐列串行），或 ② 回变换实际只做了三角半/部分。**这是一条应当核实的账**（内部文档 `W571_N256_MASTER_SYNTHESIS.md:4236` 也标了同一观察："它实测只花 10.8 µs（比三对角化的 35 µs 快 3 倍）——因为它是纯 GEMM"）。

### 2.2 ② 能否避免显式构造 Q（反射子就地应用）？收益多少

**能，而且这是最优实践**——但收益要看"要多少特征向量"。

**（a）文献的明确说法**【[A] UCB/EECS-2013-131, §5.2.1】：

> "The approach in [Auckenthaler et al. 2011a] **stores Q implicitly (as a sequence of Householder transformations) and then applies Q to V in a blocked fashion.** The authors give three algorithms to compute QV, with different parallel layouts of the matrix V — we consider only their best approach, based on a 2D layout which is dynamically rebalanced. ... Along the critical path, the additional costs for the back-transformation are **`O(n³/p)` flops, `O(n²/√p)` words moved, and `O(n/b)` messages.**"

**（b）CA-SBR 反而必须显式构造 Q**【[A] 同上 §5.2.2】：

> "As in the sequential case (Section 4.2.2), **we construct Q explicitly rather than storing it implicitly.** The extra cost of the matrix multiplication QV is dominated by the cost of constructing Q... Again, in practice, this cost can be avoided by storing and applying Q to V as a sequence of Householder transformations."

**（c）收益量化：只在要部分特征向量时才大**【[A] UCB/EECS-2013-131 §6，逐字】：

> "the cost of the back-transformation, which **dominates that of the band reduction when eigenvectors are requested**, increases with the number of sweeps. For example, for the successive halving approach, **the increase in arithmetic was a factor of `O(log b)`**. Thus, there exists an **important tradeoff between reducing communication in the band reduction phase and the resulting increased costs in the back-transformation phase.** Note that **when computing partial eigensystems, the costs of the back-transformation can be reduced to be proportional to the number of eigenvectors desired**, improving this tradeoff."

**⇒ 对我们的含义**：我们要**全部** n=256 个特征向量 ⇒ **部分特征向量那条优化用不上**；回变换必须按 `O(n³)` 全额付。**"避免显式构造 Q"能省的只是内存和一次 n×n 的 GEMM，不能省掉 `2n³` 的算术量。**

### 2.3 ③ 回变换的同步数与三对角化比：多还是少

| 方法 | 回变换消息数 | 三对角化消息数 | 比值 |
|---|---|---|---|
| Lang（隐式 Q，`O(n/b)`） | **`O(n/b)`** | `O(n)` | **少 `b` 倍** |
| CA-SBR（显式 Q，冗余带约简） | **`O(√p log b)`** | `O(√p log b)` | **同一量级** |

【[A] UCB/EECS-2013-131, **Table IV**（"for tridiagonalization (for eigenvalues and eigenvectors)... The two terms in each cost correspond to the band reduction and the back transformation, respectively"）】

Table IV 原文两行（我逐字读到的排版，`√p`/`n/b` 等被 PDF 字形打散，已按上下文复原）：

| Algorithm | Flops | Words | **Messages** |
|---|---|---|---|
| Lang [Auckenthaler 2012] | `O(n²b/√p + n³/√p)` | `O(nb + n²/√p)` | **`O(n + n/b)`** |
| CA-SBR | `O(n²b/√p + n³/√p·log b)` | `O(nb + n²/√p·log b)` | **`O(√p log b + √p log b)`** |

> **⇒ 结论**：**回变换的同步数比三对角化少（Lang 形态少 `b` 倍；CA-SBR 形态同量级）。** 换句话说，**同步问题在三对角化，不在回变换。** 但**算术量的负担在回变换**——这正是我们的实测特征（三对角化 35 µs 慢、回变换 10.8 µs 快），只是方向相反：我们慢在算术效率而非同步。

> **n=256, p=10, b≈81 折合**：Lang 回变换消息 `n/b = 256/81 ≈ 3`；CA-SBR 回变换 `√10·log₂81 = 3.16×6.34 ≈ 20`。

### 2.4 ④ 回变换与特征值求解能否重叠

**能，但量级只有 ~10%。**【[A] LWN244, 2011】原文只给了这一句量化：

> "The possible **overlap between both stages (up to 10%)** also helps toward that direction."

（该句上下文是两阶段三对角化的两个 stage，同一份文档的 DTL 依赖图机制也适用于 `st2sb` 回变换与 `sb2st`。）**没有找到"回变换与三对角特征值求解器（D&C/MRRR）重叠"的直接量化论文**——列 §8。

---

## §3 Q3 — n=256 用 10 个核到底划算吗

### 3.1 ① n=256 在 p=10~40 上的实测强扩展数据

**⚠️ 这是全文最大空白：我没有找到任何一份"n=256 级、p=10~40"的并行 eigensolver 实测强扩展表。** 原因很实在——分布式的文献起点就是 n=10000：

【[A] *Eigensolver Performance Comparison on Cray XC Systems*, CUG 2018】<https://cug.org/proceedings/cug2018_proceedings/includes/files/pap170s2-file1.pdf>

> "**We only consider matrices larger than N = 10000** as ..."

同一份论文的 Table III 给了一组"**固定总进程数（144 ranks），节点越多反而越慢**"的原始数据（ELPA，`OMP_NUM_THREADS=1`，Skylake）：

| nodes | ranks/node | 时间（两种设置，s） |
|---|---|---|
| 3 | 48 | 600.12 / 989.70 |
| 4 | 36 | 579.62 / 914.85 |
| 6 | 24 | 544.87 / 887.56 |
| 8 | 18 | 552.19 / 839.23 |
| 9 | 16 | 579.21 / 819.93 |
| 16 | 9 | 600.16 / 783.72 |
| 18 | 8 | 581.08 / 866.30 |
| 24 | 6 | 599.62 / 979.10 |
| 36 | 4 | 602.15 / 1075.34 |
| 48 | 3 | 850.71 / 1168.19 |
| 72 | 2 | 1019.38 / 1369.65 |
| 144 | 1 | 930.02 / 1798.52 |

【[A] CUG 2018 **Table III**，caption 逐字："Data corresponding to Figure 7, for ELPA. We also have extra dimensions of the matrix N included in the table. All runs are using OMP_NUM_THREADS=1. Runs are on Skylake…"。**注意：`nodes × ranks/node = 144` 恒定**，所以这不是"加核"，而是"**同样 144 个进程，摊到更多节点上**"。】

> **⇒ 正确读法是**：**总进程数不变时，把进程分散到更多节点，时间从 545 s 涨到 1019 s（1.9×）**。这说明**每节点内的共享内存并行远比跨节点有效**——与我们的场景（单芯片 40 核，全部共享 UB/L2，无跨节点）**结构上相似，方向对我们有利**。
> **⚠️ 它不能用来支持"核数加倍反而更慢"**——那是我初读时的误判，此处已更正。**"加核变慢"在本文中没有任何实测支撑**，列 §8。

**唯一接近我们规模的定量线索（定性结论，一手）**：
- 【[B] *ELPA: A Parallel Solver for the Generalized Eigenvalue Problem*（MPG 预印本）】"**ELPA 1-stage CPU is the best option for very small matrices**, ELPA 2-stage CPU for larger..."
- 【[B] *Solvers for Large-Scale Electronic Structure Theory: ELPA and ELSI*, arXiv:2502.02460 (2025)】<https://arxiv.org/html/2502.02460v1> "On CPUs, **as a rule of thumb, the ELPA2 solver is preferable** and it is also typically up to 1.5-2 times faster than MKL's ScaLAPACK. However, **on GPUs, the ELPA1 solver is typically faster** ... **if the local matrices per GPU are not extremely small.**"

> **⇒ 两条独立来源一致指出：在"小矩阵"区间两阶段法输给一阶段法。** 但"小"的边界它们都没给数字。

**有一条我们自己体系内的旧结论可以复用（非本次检索所得，标注来源）**：`ref/research/LIT_TWO_STAGE_TRIDIAG.md` §0.2 记录「ELPA 在 40 核 Skylake 上，n=1024 时两阶段（0.13 s）比单阶段（0.11 s）慢 18%；n=8192 才反超」。**该数字我本次未独立复核，按内部记录转引，不作为文献证据使用。**

### 3.2 ② "n 小到某值并行就亏"的定量结论（isoefficiency）

**没有找到针对 eigensolver 的 isoefficiency 分析。** 检索到的 isoefficiency 文献全是通用教科书材料（Grama 等；Kumar 等）：

- 【[B] Grama, Gupta, Kumar, *Isoefficiency: Measuring the Scalability of Parallel Algorithms and Architectures*, IEEE Parallel & Distributed Technology, 1993】<https://www.cs.wustl.edu/~roger/569M.s09/Isoefficiency.pdf> —— 定义 `W = f(p)` 使效率恒定；给出 `Θ(p log p)`（如归约类算法）、`Θ(p²)`（如全交换类）等分类。

**把通用公式套到我们的问题上**（这是我做的推演，非文献结论）：三对角化的通信项是 `S·τ`，算术项是 `W_total`。要保持效率恒定需

```
W_total(p) / (W_total(p)/p + S·τ) = const  ⇒  W_total ≥ C · p · S · τ
```

三对角化 `W_total ≈ (4/3)n³·γ`，单阶段 `S = n log p`，于是

```
(4/3) n³ γ  ≥  C · p · n log p · τ   ⇒   n²  ≳  (3C/4) · (p log p) · (τ/γ)
```

**⇒ 这就是 `n/p ≳ 常数` 这类经验律的**形状**来源：因为左边是 `n³`，右边是 `p·n log p`，约掉一个 `n` 后得到 `n² ∝ p log p`，即 `n ∝ √(p log p)`。**

### 3.3 ③ `n/p ≳ 250` 这条经验律的原始出处与适用范围

**⚠️ 我找不到它的原始出处。** 检索（含 `ScaLAPACK Parallel Efficiency` 官方页 <https://netlib.org/scalapack/slug/node112.html>）没有得到任何"n/p ≥ 250"形式的表述。这条式子在我们的内部文档里被当成"文献（峰值实现）"的判据（`W571y_TWO_LEVERS_AUDIT.md:446`：「n/p ≥ 250 ⇒ **p\* = 1.02**」），但**给出该式的上游来源我未能定位**。

**按 §3.2 的推演，它只可能成立于一个非常特定的点**：把 `n² ≳ k·p log p` 里的 `k` 和 `log p` 同时当成常数，再反解 `n/p`。这**只在"通信/算术比固定、且实现已达峰值"时成立**：

| 前提 | 成立时 | 不成立时 |
|---|---|---|
| 实现已达 fp32 峰值（`2.26 µs/步`） | `n/p ≳ 250` 可作为粗筛 | — |
| **实现差 15×（`35 µs/步`，我们）** | — | **该式完全失效**：我们 `p* = W/τ = 35/τ`，τ=1 时 p*=35，一条"n/p≥250 ⇒ p=1"的规则会把我们直接锁死在单核 |

> **⇒ 这就是你要的"反例/修正版"**：`n/p ≳ 250` **不是一个关于问题规模的定律，而是一个关于"实现效率已接近峰值"的隐含假设的推论**。它把 `W`（单步工作量）当成了常数（峰值实现的 `2.26 µs`），一旦 `W` 因为实现低效而放大 15 倍，最优核数 `p* = W/τ` 就同比例放大 15 倍。**正确的形式应该是 `p* = W/τ`，不是 `n/p ≥ 250`。**

---

## §4 Q4 — `τ` 在文献里怎么被测/被建模

### 4.1 ① 测量全核屏障单价的标准方法

**文献标准做法 = 背靠背重复 K 次取斜率 / 用代价模型拟合**，不是测一次。

**（a）Hoefler 的方法（最接近我们需要的）**【[A] Hoefler, *A practical Approach to the Rating of Barrier Algorithms using the LogP Model and Open MPI*, ICPP 2005】<https://www.open-mpi.org/papers/icpp-2005/icpp-2005.pdf>

他把每个屏障算法写成 LogP 代价式，再用**拟合函数**去匹配实测曲线：

- **Dissemination Barrier**（`O(log²P)` 类，原文）：
  ```
  rt = max{t_r, t_s} · ⌈log₂ P⌉
  简化后： rt = (2o + L) · ⌈log₂ P⌉
  ```
- **Tournament Barrier**：`≈ (t_r + t_s)·⌈log₂P⌉ + o_s + L + o_r`
- **Combining Tree**：`O(n · log_P)` 类
- **Central Counter**：`O(P)`

他并明确说拟合的**渐近标准误差 < 5%**（脚注 4："the asymptotic standard error has been less than 5% for every fitting"）。

**⇒ 标准测法（可照搬到我们的 `SyncAll`）**：把 `K` 次屏障**背靠背**放在一个 kernel 里（中间不插计算），测 `T(K)`，取 `T(K)/K` 或对 `K` 做**线性拟合取斜率**——斜率就是单次屏障的纯代价。**这正是我们内部文档 `W571_SYNC_ORCH.md:127` 提出的动作项 A1**（"用**背靠背**（中间不插计算）的 `SyncAll<true>()` 循环 K=1/8/64 做差分，取多次运行的最小值"），与文献做法一致。

**（b）BSP/α-β 建模**【[A] Solomonik SPAA'17 §2】：

> "• β – time to send or receive a word,
> • **α – time to perform a (global) synchronization**,
> • **S – number of BSP supersteps (synchronization cost)**"

> **⇒ 我们的 `S·τ` 就是 BSP 里的 `α·S`，`p* = W/τ` 就是"让算术项 `W/p` 与同步项 `α` 同阶"的平衡点。** 这套建模在文献里是标准件，我们的公式**与文献完全一致**，不是自创。

### 4.2 ② `τ` 与 `p` 的关系：`O(log p)` 还是 `O(1)`？

**取决于屏障算法，文献给的是明确的四档**【[A] Hoefler ICPP'05 §4.5, 逐字】：

| 复杂度类 | 算法 | 含义 |
|---|---|---|
| `O(1)` | （理论最优，实际不存在于大 P） | — |
| `O(P)` | **Central Counter** | **线性** |
| `O(n · log_n P)` | **Combining Tree / f-way Tournament** | — |
| `O(log² P)` | **Tournament, BST** | 带 broadcast |
| **`O(log P)`** | **Dissemination**（原文称"optimal solution to the barrier problem"） | **对数** |

**实测（128/256 节点，单位 µs）**【[A] Hoefler ICPP'05 **Table 1 "Big Numbers of Processors"**】：

| Algorithm | 128 nodes | 256 nodes |
|---|---|---|
| Central Counter | 4594.50 µs | 4909.67 µs |
| Combining Tree | 4009.79 µs | 4343.63 µs |
| Tournament | 3642.54 µs | 4378.77 µs |
| **Dissemination** | **1904.57 µs** | **1977.12 µs** |
| Open MPI | 3559.88 µs | 4226.88 µs |

> **⇒ 三条可用的定量事实**：
> 1. **`τ ∝ ⌈log₂p⌉`**（Dissemination / Tournament），**不是 `O(1)`**；
> 2. **节点数加倍（128→256），Dissemination 只涨 3.8%**（1904→1977 µs）——因为 `⌈log₂P⌉` 只从 7 变 8。**这直接支撑"p 从 10 增到 40 时屏障只贵 1.5 倍"的判断**（`⌈log₂10⌉=4 → ⌈log₂40⌉=6`）；
> 3. **Turnaround：Tournament 在 128 节点比 Dissemination 慢 1.9 倍，在 256 节点慢 2.2 倍**——Barrier 的常数项差异极大，**选错屏障算法比换算法更伤**。

### 4.3 ③ 屏障比点对点便宜还是贵？

**文献一致：屏障比单条点对点消息贵，且贵在"要凑齐"而不是"要传数据"。**

- 从 Hoefler 的模型看：Dissemination 的 `rt = (2o + L)·⌈log₂P⌉`，即**一次屏障 ≈ `log₂P` 次完整往返**（每次往返 = `2o + L`）。p=10 时 ≈4 次往返。
- 原文对屏障延迟的分解【[B] Hoefler, *Adding Low-Cost Hardware Barrier Support to..., ARCS 2006】<https://htor.inf.ethz.ch/publications/img/hoefler-arcs06.pdf>：「The overall latency of the barrier essentially consists of two parts: the **synchronization** [part and the communication part]」。
- **⇒ 对我们的含义**：`τ` 至少是"一次核间往返"的 `log₂p` 倍。如果我们的核间 flag + DataCopy 单次是 **0.16~0.35 µs**（内部实测拟合值 `W571x_MTE2_OVERHEAD.md` §1.2，**非官方数字**），那么 `τ ≈ 4 × (0.2~0.7) = 0.8~2.8 µs`——**落在父级给的 [0.5, 5] µs 区间内，自洽**。

### 4.4 ④ "单芯片多向量核"架构的屏障代价模型

**⚠️ 文献里没有现成的。** 我检索到的最接近的两个体系：

**（a）SW26010（神威，4 CPG × 64 CPE + 1 MPE，寄存器通信）** —— 与我们的"40 个向量核共享 UB/L2"最像：

- 【[B] *Sunway TaihuLight: The System and Benchmarks*, SPEC'19 slides】<https://static.sched.com/hosted_files/spec19/16/09_Liu_sunway-intro-SPEC19.pdf>：cluster 内 "**synchronization control: fast hardware synchronization for CPEs**"，CPE 间通过 **row/column buses**（行列总线）通信。
- 【[B] *swSpTRSV*, PPoPP 2018】<https://doi.org/10.1145/3178487.3178513>：「As for fast synchronization, we best exploit the **inter-core communication** of the SW26010 many-core processor」。
- 【[C] *Towards a Peta-scale Unstructured CFD Acceleration Toolkit based on Sunway*, GPPS 2019】提到 "register communication technique. The CPEs of one CG are designed as ... same row/column. The **access latency comparison between register communication and discrete memory**"（正文未取到，只有检索片段）。

**（b）升腾 910B 自身的硬件结构**【[A] arXiv 2607.20120, *Ascend to Science*, 2026】<https://arxiv.org/html/2607.20120v1>：

> "Each AI Core contains both a **Cube Core and two Vector Cores**, which share access to on-chip storage through explicit data-movement mechanisms. ... The **UB** is a software-managed on-chip buffer used by Vector/Scalar execution and by MTE-staged data movement. ... At the chip level, **AI Cores are connected through a shared L2 buffer** and high-bandwidth paths to global memory and HCCS."

**⇒ 关键架构含义（本文推演，非文献结论）**：**我们的"40 核屏障"其实是两级屏障**：
1. **AI Core 内 2 个 Vector Core 之间**（共享同一 UB，代价应极低）；
2. **20 个 AI Core 之间**（经共享 L2，代价高得多）。

Hoefler 的 `⌈log₂P⌉` 只对第 2 级成立（`⌈log₂20⌉ = 5`）。**所以 τ 的有效 `p` 是 20 而非 40**，且如果我们能只在 AI Core 内同步（2 核）就完成算法的一步，代价会低一个数量级。**这是文献没有覆盖、但对我们可能是最大杠杆的一条。**

---

## §5 Q5 — 替代路线：能不能让三对角化也要很少同步

### 5.1 ① 有没有"只 `O(log p)` 次同步就完成三对角化"的方法

**严格答案：有，但都不给你特征向量，或者代价是开问题。**

**（a）`O(p log b)` / `O(√p log b)` 是已知最好（CA-SBR）**，见 §1.3。**取 `p log b` 形式时它随 p 线性增长**——只有在 2D 冗余带约简（Table IV）里才降到 `√p log b`，而那个版本**对特征向量要显式构造 Q 并付 `O(log b)` 倍的算术**。

**（b）`Ω(√p)` 消息下界是硬的**【[A] UCB/EECS-2013-131 §2 / Table IV 下方正文，逐字】：

> "...lower bounds simplify to `Ω(n²/√p)` words and `Ω(√p)` messages, if `b = Θ(n/√p)`."

> "Asymptotically, both algorithms attain the bandwidth lower bound, up to a factor of `Θ(log(n/√p))` in the case of CA-SBR. However, **only CA-SBR attains the latency lower bound of `Ω(√p)`, again up to a factor of `Θ(log(n/√p))`.**"

**⇒ 这句话给出了"离地板多远"的精确答案：`Θ(log(n/√p))`。** 对 n=256, p=10：

```
CA-SBR 带约简阶段消息数 ≈ √p · log₂(n/√p) = 3.16 × log₂(256/3.16) = 3.16 × 6.34 ≈ 20 次
```

> **⚠️ 这条 20 次很可能就是流传的"现实 ~24 次"的来源**（同一量级、同一公式形状）。但必须说清它的**适用范围**：它是**"带矩阵 → 三对角"这一段、且用 2D 冗余带约简（Table IV 形态）**的消息数，**不含**满矩阵→带的第一阶段（那要再加 `√p log²p ≈ 35`）。**所以"24 次"不能当成"n=256 完整三对角化的同步数"来用。**

> **⇒ `O(log p)` 级别的同步（p=10 时 ≈3~4 次）在消息下界意义上不是禁止的**（`√10 = 3.16` 与 `log₂10 = 3.32` 同量级），**但没有任何一篇已知论文给出"三对角化 + 特征向量 + 只 `O(√p)` 消息"的算法**。CA-SBR 的 `√p log b` 与下界差了 `log b` 因子，而**该 `log b` 是为了回变换不爆炸而必须付的**（§2.2c）。

### 5.2 ② 一步式（one-stage）vs 两阶段，n=256 谁快

**文献的一致答案：n=256 用一步式。** 三重理由，全部有一手支撑：

1. **两阶段的全部收益来自 BLAS-3 化，而 n=256 太小，GEMM 摊不开**——需 n 足够大；文献实测起点是 n≥1000（ELPA 两阶段 vs 一阶段）甚至 n≥10000（分布式）。
2. **两阶段要付 `O(log b)` 倍的回变换算术**（§2.2c）——我们要**全部**特征向量，这一项全额付。
3. **两阶段的第二阶段如果沿用一冲程，同步数回到 `O(n)`**（§1.2）——那第一阶段省下的 `n log p → √p log²p` 几乎白省。

> **⇒ n=256 / p=10 的判断：一步式（分块 Householder/WY）是文献支持的选择，两阶段不划算。** 这与我们内部 `LIT_TWO_STAGE_TRIDIAG.md` 的结论一致，但**该结论由"机器平衡低"给出，本文由"同步数 + 回变换 log b 罚"给出，是两条独立路径到达同一结论**。

### 5.3 ③ 有没有完全避免三对角化的 eigh 路线？代价？

**有，叫谱分治（randomized spectral divide-and-conquer），但它的并行延迟是公开的开放问题。**

【[A] Ballard, Demmel, Dumitriu, *Minimizing Communication for Eigenproblems and the Singular Value Decomposition*, arXiv:1011.3077】<https://ar5iv.labs.arxiv.org/html/1011.3077>

原文摘要（逐字）：

> "Most of our algorithms, however, **do not rely on reduction to these condensed forms**; instead they rely on explicit QR factorization (which is also subject to these lower bounds)."

> "for the symmetric eigenproblem (or SVD), it is possible to compute **just the eigenvalues** (or singular values) with very little extra arithmetic, or **the eigenvectors** (or singular vectors) with just **2x the arithmetic cost for sufficiently large matrices (or 2.6x for somewhat smaller matrices)** while **minimizing bandwidth cost in the sequential case**. **Minimizing bandwidth costs of these algorithms in the parallel case and minimizing latency in either case are open problems.**"

> **⇒ 这是对 Q5① 最硬的回答：完全避免三对角化的路线，其"并行最小延迟"是 2011/2013 年就公开的 open problem，至今我没检索到解决的论文。** 并且它天然"更多算术"（2×~2.6×），在我们要全部特征向量时反而更贵。

**其他已检索到的替代路线（均为摘要级，正文未取到 → §8）**：

| 路线 | 出处 | 状态 |
|---|---|---|
| Cholesky 因子化 + 旋转作用在因子上（one-sided 变体） | *A Parallel Algorithm for the Reduction to Tridiagonal Form for Eigendecomposition*, SIAM J. Sci. Comput. 1999, doi:10.1137/s1064827595296719【[C]】摘要称 "uses little communication, accesses data with stride one" | 正文未取到 |
| **CAHTR**（Communication-Avoiding Householder TRidiagonalization） | doi:10.3233/978-1-61499-621-7-381, 2016【[C]】摘要："an efficient communication optimization technique for Householder tridiagonalization called CAHTR and evaluates its parallel performance. CAHTR is intended to **reduce the number of [messages] in collective [communication]**" | **正文完全未取到**（IOS Press 付费墙），这是本文最想补的一篇 |

---

## §6 总表：方法 × 同步次数（公式） × n=256/p=10 折合 × 实测 × 来源

| # | 方法 | 同步次数公式 S | **n=256, p=10 折合** | 实测数据 | 来源 |
|---|---|---|---|---|---|
| 0 | **消息下界 `Ω(√p)`** | `√p` | **3.16** | 无（下界） | UCB/EECS-2013-131 §2（2013）[A] |
| 1 | 单阶段 Householder，不分块 | `n−2` | **254** | 无（本文推得的绝对下限） | Choi et al. 1995 结构 [A] |
| 2 | **ScaLAPACK PDSYTRD** | `n log p` | **254~850** | **无 µs 级实测**（只有渐近） | Solomonik SPAA'17 Table 1（2017）[A] |
| 3 | 单阶段 + WY 分块（批 b=32） | `(n/b)·log p` | **≈27~35** | 无数值（LAPACK/LWN244 只有定性） | Ballard EPASA15 [A]；LWN244 2011 [A] |
| 4 | 两阶段：TSQR-HR 满→带 | `√p log²p` | **35** | 无 | Ballard EPASA15 slide 31 [A] |
| 5 | 两阶段：带→三对角（Lang 一冲程） | `n` | **256** | 无 | UCB-131 Table III [A] |
| 6 | 两阶段：带→三对角（CA-SBR，1D） | `p log b` | **50~63**（b=32~81） | 共享内存 2~6×（不含回变换） | UCB-131 Table III [A]；Ballard PPoPP'12 |
| 6b | **CA-SBR 带约简（2D 冗余，特征向量版）** | `√p · log(n/√p)`（达到 `Ω(√p)` 下界，仅差 `Θ(log(n/√p))`） | **≈20** | 无 | UCB-131 Table IV 正文 [A] |
| 7 | **两阶段合计（Lang 二段）** | `√p log²p + n` | **≈291** | 无 | 推演（4+5） |
| 8 | **两阶段合计（CA-SBR 二段）** | `√p log²p + √p log b` | **≈55~98** | 无 | 推演（4+6） |
| 9 | **CA-SBR 全流水线** | `√p(log²p + log n)` | **60** | 见 #6 | Solomonik SPAA'17 Table 1 [A] |
| 10 | **2.5D（Thm 4.4），δ=1/2** | `p^δ log²p` | **35** | 无 | Solomonik SPAA'17 Thm 4.4 [A] |
| 11 | 2.5D，δ=2/3 | `p^δ log²p` | **51** | 无 | 同上 |
| 12 | **回变换（Lang，隐式 Q）** | `n/b` | **≈3** | 无 | UCB-131 Table IV [A] |
| 13 | **回变换（CA-SBR，显式 Q）** | `√p log b`（×2 项） | **≈20~40** | 无 | UCB-131 Table IV [A] |
| 14 | 谱分治（不做三对角化） | **open problem** | — | 无 | arXiv:1011.3077（2011）[A] |
| 15 | 任务化 DAG（PLASMA/LWN244） | 非"次数"，是**依赖图深度** | — | 两 stage 重叠 **≈10%** | LWN244 2011 [A] |

> **读表须知**：**第 0 行是下界，第 3/10 行是最乐观的可实现值，第 2 行是我们若照搬 ScaLAPACK 会落到的位置。** 全部 `S` 都是临界路径上的**渐近消息计数**，常数与对数常数均未知。

---

## §7 我们的 35 µs/步：τ=1 与 τ=5 下 p=10 能拿多少加速

### 7.1 模型（与文献 BSP 一致，不是我自创）

```
T(p, S, τ) = W_total / p  +  S · τ
```

- `W_total` = 254 步 × 35 µs = **8890 µs**（父级给定：三对角化单步 35 µs，共 n−2=254 步）
- 基准：`T₀ = 8890 µs`（p=1，无屏障）
- **注意：`S` 与 `W_total` 独立**——减少 S 是"把多步合成一批"，总算术量不变。这正是 §1.4 的批处理语义。

> 这个式子就是文献的 `T = γ·F/p + α·S + β·W`（Solomonik SPAA'17 §2）在"忽略带宽项"下的特例。

### 7.2 主表：加速比 = 8890 / T

**p = 10（每矩阵 10 核，batch=4，即当前唯一可行配置）**

| 同步次数 S | 场景 | τ=1 µs | τ=3.5 µs | τ=5 µs |
|---|---|---|---|---|
| **254** | 单阶段 Householder（现状） | 1143 µs → **7.8×** | 1778 µs → **5.0×** | 2159 µs → **4.1×** |
| **60** | CA-SBR 全流水线 | 949 µs → **9.4×** | 1099 µs → **8.1×** | 1189 µs → **7.5×** |
| **35** | 2.5D δ=1/2 / WY 分块 b=32 | 924 µs → **9.6×** | 1012 µs → **8.8×** | 1064 µs → **8.4×** |
| **4** | 纯消息下界（不可达） | 893 µs → **9.95×** | 903 µs → **9.8×** | 909 µs → **9.8×** |

**p = 40（单矩阵吃满全部 AIV，不做批）**

| 同步次数 S | τ=1 µs | τ=3.5 µs | τ=5 µs |
|---|---|---|---|
| **254** | 476 µs → **18.7×** | 1111 µs → **8.0×** | 1492 µs → **6.0×** |
| **60** | 282 µs → **31.5×** | 432 µs → **20.6×** | 522 µs → **17.0×** |
| **35** | 257 µs → **34.6×** | 345 µs → **25.8×** | 397 µs → **22.4×** |
| **4** | 226 µs → **39.3×** | 236 µs → **37.7×** | 242 µs → **36.7×** |

### 7.3 要拿到 10× 需要把同步压到几次

**先算上限**：

- **p=10 的线性上限恰好是 10.0×**（8890/889 = 10.0）。所以 **p=10 在 `τ>0` 时永远拿不到 10×**，最好也就是 9.95×（S=4, τ=1）。**这不是同步没压够，是核数不够。**
- **p=20**（若把 4 个矩阵改成 2+2 或串行流式）：算术项 444.5 µs，要 `T ≤ 889` ⇒ **`S·τ ≤ 444.5`**
- **p=40**：算术项 222.25 µs，要 `T ≤ 889` ⇒ **`S·τ ≤ 667`**

**⇒ 10× 所需的同步次数上界**

| 配置 | τ = 1 µs | τ = 3.5 µs | τ = 5 µs |
|---|---|---|---|
| **p = 10** | **不可能**（上限 10.0×） | 不可能 | 不可能 |
| p = 10（退一步要 **9.5×**） | `S ≤ 47` | `S ≤ 13` | `S ≤ 9` |
| **p = 20** | **`S ≤ 444`** | `S ≤ 127` | **`S ≤ 89`** |
| **p = 40** | **`S ≤ 667`** | `S ≤ 190` | **`S ≤ 133`** |

> **⇒ 直接回答**：
> - **p=10 想拿 10×：做不到，无论同步压到几次。** 现实最好 9.4×（S=60, τ=1）；要 9.5× 需 `S ≤ 47`（τ=1）/ `S ≤ 9`（τ=5）。
> - **只要允许 p ≥ 20，10× 就很容易**：τ=5 时只需 `S ≤ 89`，而 §6 表里第 3/8/10 行都满足（S=35~98）。**换句话说：把 batch 从 4 降到 2、每矩阵用 20 核，比"继续压同步"划算得多。**

### 7.4 ⚠️ 一致性问题：35 µs/步 与 τ ∈ [0.5,5] µs **不能同时成立**

这是一个必须报告的量纲矛盾：

- 254 次屏障 × τ=1 µs = **254 µs**，是 35 µs 单步预算的 **7.3 倍**。
- 即使 τ = 0.5 µs：254 × 0.5 = **127 µs**，仍是 35 µs 的 **3.6 倍**。
- 要让 254 次屏障只占 35 µs 的 20%（7 µs），需要 **τ ≤ 0.028 µs**。

**⇒ 三种可能的解释，请父级判定**：
1. **τ 实际 ≪ 0.5 µs**（例如 AI Core 内 2 个 Vector Core 之间的同步，见 §4.4）。那 `p*=W/τ` 会给出远大于 10 的值，**应该把 40 核全用在一个矩阵上**。
2. **"35 µs/步"是在没有 254 次屏障的实现上测的**（例如单核、或每步不跨核同步）。那么现状的 35 µs 与并行版是**两套不同的时间**，加速比不能直接相除。
3. **τ 真的在 0.5~5 µs**。那么**现状的三对角化根本不可能以 254 次屏障跑进 35 µs**；反过来说，**任何"每步一次屏障"的方案（含 ScaLAPACK 形态）都会立刻慢 4~7 倍**，必须先把 S 从 254 压到个位数。

**⇒ 最重要的行动项：一次 `SyncAll` 微基准（K=1/8/64 背靠背差分，取多次最小值）就能判定上面三种情形中的哪一种。** 内部文档 `W571_SYNC_COST.md:108` 的结论是「"L 是 X µs"这句话目前没有任何可信公开出处」，`W571_SYNC_ORCH.md:14` 也把它列为"全项目性价比最高的一次实验"。

### 7.5 另一半账：**效率（15×）比并行度更值钱**

若把每步从 35 µs 优化到理想的 2.26 µs（总 574 µs），则 p=10、S=254、τ=1：

```
T = 574/10 + 254×1 = 57.4 + 254 = 311 µs   ⇒  相对 574 µs 只有 1.85×
```

**⇒ 即使内核做到峰值，254 次屏障仍然吃掉 82% 的时间。** 这从另一面证明：**同步次数不是"顺手优化"，而是 n=256 尺度上的前置条件。** 反过来说，**若 S 能到 35 且每步达峰：`T = 57.4 + 35 = 92 µs`，相对现状 8890 µs 是 96×。** 两个杠杆都拉，收益是乘出来的。

---

## §8 未证实 / 查不到清单（绝不编造）

| # | 事项 | 状态 | 我做了什么 |
|---|---|---|---|
| 1 | **n=256（或 n≤1024）、p=10~40 的并行 eigensolver 强扩展实测表** | **完全没找到** | 检索 5 轮；CUG'18 明确写 "only consider N > 10000"；ELPA 系列只给"small matrices"定性 |
| 2 | **三对角化在具体硬件上的"同步次数 × µs"墙钟数据** | **完全没找到** | 所有 S 都是临界路径渐近消息数 |
| 3 | `n/p ≳ 250` 经验律的**原始出处** | **找不到** | ScaLAPACK 官方 Parallel Efficiency 页、ELPA 文档、ScaLAPACK Users' Guide 检索均无此式；本文 §3.3 给的是我自己的反推，**不是文献** |
| 4 | **两阶段法"同步数 = C₁·n/b + C₂·b"的显式常数** | 未找到 | 只找到 `n/b` 与 `b` 作为**串行深度**的定性描述；把两者合成"屏障次数"的论文没找到 |
| 5 | **CAHTR 论文正文**（最想补的一篇） | **付费墙，未取到** | doi:10.3233/978-1-61499-621-7-381；只有检索摘要 |
| 6 | **Bischof & Sun 1994 论文正文**（`2n³` 的原始出处） | 未取到 | UNT 数字图书馆有全文但被 Altcha 反爬挡；只有摘要片段 "2n³ for ... of Q" |
| 7 | **单芯片多向量核（40 AIV）的屏障代价模型** | **文献不存在** | 最接近：SW26010 寄存器通信（只有定性/摘要）、Hoefler 分布式屏障模型（`⌈log₂P⌉`）；**两者都不能直接套** |
| 8 | **AIV `SyncAll` 的实测 µs** | **我们自己也还没有** | 内部 `W571_SYNC_COST.md` 明说无可信出处；唯一旧读数 23/33 µs 且多尺寸差分为负（噪声） |
| 9 | **回变换与三对角特征值求解器重叠的量化** | 未找到 | 只有 LWN244 的 "overlap between both stages (up to 10%)"，指两阶段三对角化，不是回变换 |
| 10 | **批大小 b 的"panel 内并行度上限"量化** | 未找到 | §1.4 那张表的 b>32 区间是**我的推演**，没有文献支撑 |
| 11 | **CA-SBR 的并行实测（含特征向量）** | 不存在 | 原作者明说 "we do not give implementation details or performance results in this work" |
| 12 | **35 µs/步 与 10.8 µs/步 的口径** | **存疑（见 §2.1）** | 回变换理论 `2n³=33.6 MFLOP` 应比三对角化 `4/3n³=22.4 MFLOP` 慢 1.5 倍，实测却快 3 倍；要么两者口径不同，要么回变换只做了三角半/部分。**建议父级核账。** |
| 13 | **"并行 eigensolver 加核反而变慢"的直接实测** | **未找到** | CUG'18 Table III 初读像此结论，**经复核是"固定 144 进程、节点越多越慢"**（Stub/共享内存效应），已在 §3.1 更正。**真·"加核变慢"没有任何实测支撑。** |

---

## §9 参考来源汇总（本文实际读到的）

| 来源 | 年份 | 证据 | URL |
|---|---|---|---|
| Solomonik, Demmel, Hoefler, *A Communication-Avoiding Parallel Algorithm for the Symmetric Eigenvalue Problem*, SPAA'17 | 2017 | **[A]** Table 1 / Thm 4.4 逐字 | https://spcl.inf.ethz.ch/Publications/.pdf/solomonik-commav-symm-eigenvalue.pdf |
| Ballard, Demmel, Knight, *Avoiding Communication in Successive Band Reduction*, UCB/EECS-2013-131（= ACM TOMS 2015, doi:10.1145/2686877） | 2013 / 2015 | **[A]** Table III/IV、§2 下界、§5.1.1、§6 逐字 | https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf |
| Ballard, *Algorithmic Improvements for Dense Symmetric Tridiagonalization*, slides | 2015 | **[A]** 成本表、slide 42 逐字 | http://users.wfu.edu/ballard/pdfs/EPASA15.pdf |
| Choi, Dongarra, Pozo, Walker, *The design of a parallel dense LAPACK: reduction to Hessenberg/tridiagonal/bidiagonal* | 1995/96 | **[A]** PDSYTRD 结构、piggyback 结论、4N³/3 | https://netlib.org/utk/people/JackDongarra/PAPERS/070_1995_the-design-of-a-parallel-dense-linear-algebra-software-library.pdf |
| Luszczek, Ltaief, Dongarra, LAPACK Working Note 244 | 2011 | **[A]** DTL/DAG、两阶段重叠 10% | https://netlib.org/lapack/lawnspdf/lawn244.pdf |
| Hoefler, *A practical Approach to the Rating of Barrier Algorithms using the LogP Model and Open MPI*, ICPP'05 | 2005 | **[A]** 四档复杂度、Table 1 实测、拟合标准 | https://www.open-mpi.org/papers/icpp-2005/icpp-2005.pdf |
| Hoefler, *Adding Low-Cost Hardware Barrier Support...*, ARCS'06 | 2006 | **[B]** 屏障延迟两段分解 | https://htor.inf.ethz.ch/publications/img/hoefler-arcs06.pdf |
| *Ascend to Science: Exploration of AI Chips for Scientific Computing*, arXiv:2607.20120 | 2026 | **[A]** 910B=20 AIC/40 AIV、UB/L2 结构 | https://arxiv.org/html/2607.20120v1 |
| Ballard, Demmel, Dumitriu, *Minimizing Communication for Eigenproblems and the SVD*, arXiv:1011.3077 | 2011 | **[A]** 谱分治、2×/2.6×、并行延迟 open problem | https://ar5iv.labs.arxiv.org/html/1011.3077 |
| *Eigensolver Performance Comparison on Cray XC Systems*, CUG | 2018 | **[A]** "N>10000"、Table III | https://cug.org/proceedings/cug2018_proceedings/includes/files/pap170s2-file1.pdf |
| *Solvers for Large-Scale Electronic Structure Theory: ELPA and ELSI*, arXiv:2502.02460 | 2025 | **[B]** CPU 上 ELPA2 规则、GPU 上 ELPA1 更快 | https://arxiv.org/html/2502.02460v1 |
| *ELPA: A Parallel Solver for the Generalized Eigenvalue Problem*（MPG 预印本） | — | **[B]** "1-stage best for very small matrices" | https://pure.mpg.de/rest/items/item_3221243_8/component/file_3221686/content |
| Trefethen/Vandenberghe MA128B 讲义（UCLA/UC Berkeley） | — | **[B]** 三对角化+累积 Q = 8/3 n³ | http://www.seas.ucla.edu/~vandenbe/133B/lectures/qr.pdf |
| ICL-UTK-576, *Tridiagonalization of a dense symmetric matrix on multiple GPUs* | 2013 | **[A]** 4/3n³、50% 在 BLAS-2 xSYMV | https://icl.utk.edu/files/publications/2013/icl-utk-576-2013.pdf |
| *Sunway TaihuLight: The System and Benchmarks*, SPEC'19 | 2019 | **[B]** CPE 硬件同步、行列总线 | https://static.sched.com/hosted_files/spec19/16/09_Liu_sunway-intro-SPEC19.pdf |
| CAHTR, doi:10.3233/978-1-61499-621-7-381 | 2016 | **[C]** 摘要 | https://doi.org/10.3233/978-1-61499-621-7-381 |
| *A Parallel Algorithm for the Reduction to Tridiagonal Form for Eigendecomposition*, SICOMP | 1999 | **[C]** 摘要 | https://doi.org/10.1137/s1064827595296719 |
| Bischof & Sun, *Parallel tridiagonalization through two-step band reduction* | 1994 | **[C]** 摘要（含 2n³） | https://doi.org/10.1109/shpcc.1994.296622 |

**方法说明**：PDF 一律 `pdftotext -layout -enc UTF-8` 提取（`C:\texlive\2025\bin\windows\pdftotext.exe`），全程未使用 Adobe Acrobat；`gh` CLI 未使用（本任务无 GitHub 检索需求）。`exa` 引擎在检索中途出现 HTTP 429，后半程改用 `tavily`，已在对应条目注明。
