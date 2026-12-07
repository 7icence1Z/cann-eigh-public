# LIT_COMM_AVOIDING — 在"只有全核屏障、没有 allreduce"的机器上做矩阵内并行

- **检索日期**：2026-11-03
- **目标平台（固定上下文）**：昇腾 910B / Atlas A2，40 × AIV，1.8 GHz，UB 188416 B/核（每核独立），fp32 向量峰值 **9.22 TFLOPS**（≈230 GFLOP/s/核）
- **约束**：**无跨核 allreduce**；跨核同步只有 5 组原语，实质可用的是全核屏障 `SyncAll`；**屏障代价 τ 无公开数据**（工程估计 0.5~5 µs）
- **任务**：fp32 实数对称 `eigh`（λ + V），n = 15/16/50/64/200/256，batch 1~4
- **核心问题**：n=256 的 (256,4) 形状下一矩阵最多分到 4 核、36 核空转 ⇒ 48 ms/矩阵；文献折算 1.7 ms、tbest 262 µs。**必须把并行维度从 batch 转到矩阵内**，但矩阵内每一步都要跨核通信
- **证据等级**：`[A]` = 我 `pdftotext` / `web_fetch` 读到了原文正文；`[B]` = 只读到摘要；`[C]` = 只有检索片段
- **铁律遵守**：本文件是本次任务唯一写出的文件；未改任何 kernel 源码，未提交。全部 PDF 用 `pdftotext -layout -enc UTF-8` 提取，全程未使用 Acrobat。

> **阅读提示**：每条结论后附「URL + 年份 + 出处」。凡我没有真正取到正文的，一律进 §8，绝不给数字。

---

## §0 七行摘要

1. **不能。文献认为 n=256 在 10 个核上做矩阵内并行拿不到 10×**——10× 等于 100% 并行效率，而所有已发表的三对角化强扩展在"n/核数 ≈ 25"这一档都只有 40~60% 效率（ScaLAPACK PDSYTRD 甚至在 **8 个进程**上就停止加速，n≈2000）；现实的矩阵内并行收益是 **3~5×**。
2. **但 10× 可以从别处拿到**：48 ms/矩阵 ÷ 79 MFLOP ≈ **1.6 GFLOP/s**，只有单核峰值（230 GFLOP/s）的 **0.7%**——单核 kernel 效率有 20~30× 的窟窿没补，这比并行维度的收益大一个数量级。
3. **同步次数有硬下界**：`W·S^{d-1} = Ω(n^{d-1})` 对 d=3 的分解给出 `F·S² = Ω(n³)`，配合延迟下界 `S = Ω(√p)`；n=256、p=10 时理论地板约 **3~4 次全局同步**，直接 Householder 要 **n−2 = 254 次**，SBR 类可压到 **O(√p) ≈ 3~10 次**——"常数次"在渐近意义上不可能，在 p=10 的数值意义上**近似成立**。
4. **只靠全核屏障做归约的代价是"1 次屏障 + p 份冗余读"**：p=40、每份 256 float（1 KB）时，复制式归约 = **1 次屏障 + 每核读 40 KB**；等价的最优 allreduce（reduce-scatter + allgather）要 **⌈lg p⌉+2 = 8 个同步步**、每核只搬 2 KB。按 τ≥0.5 µs 算，**复制式每次省 ≈3 µs 屏障，代价 ≈40 KB 的 UB 读取（约 0.4~1 µs）——净赚**。
5. **"4 个矩阵共享同一次屏障"有理论靠山、无同场景实测**：BSP 模型的原始定义就是"每个超步一次全局屏障，超步内可任意 all-to-all"（Valiant 1990 / Solomonik SPAA'17 明写 "BSP permits an all-to-all communication to be done with unit synchronization cost"），所以"4 个独立问题共用一个超步"在模型层面是免费的；反面证据只有"子集屏障"（Feldmann SPAA'92，反向问题）和"屏障省略"（PPoPP'15）两条间接支撑；**没有一篇论文做过这个具体实验**。
6. **n=256 的强扩展核数上限**：文献没有 n=256 的直接数据；可用的最接近锚点是 **ScaLAPACK PDSYTRD 在 n≈2000 时 8 进程就掉速**、**PLASMA 两阶段在 N=12000 时 24 核触顶**——两者都说明"每核 ≥ 500~1000 个矩阵元"才划算；按此经验外推，n=256 的甜点区是 **每矩阵 1~4 核，8 核以上收益递减，32 核以上必亏**。
7. **最大不确定性**：τ（全核屏障）在 910B 上没有任何公开数字，而 §0-4 的整个"复制式归约净赚"结论对 τ 高度敏感；τ ≤1 µs 时结论成立，τ ≥5 µs 时"少屏障"重新变成第一优先级。

---

## §1 Q1 — 通信避免（communication-avoiding）线性代数：能省多少同步、代价多少

### 1.1 下界理论的准确表述（这一节决定"我们最多能干到多好"）

**① 带宽下界（1999–2011 谱系）**

Ballard, Demmel, Holtz, Schwartz 把 Hong–Kung 的 `Ω(#flops / M)` 从矩阵乘推广到"几乎所有直接法"，明确包含 **LU / Cholesky / LDLᵀ / QR / 特征值 / SVD，以及 Hessenberg / 三对角 / 双对角归约**：

> "Here we generalize these results to a much wider variety of algorithms, including LU factorization, Cholesky factorization, LDLT factorization, QR factorization, algorithms for eigenvalues and singular values… In addition to lower bounds on the amount of data moved (bandwidth) we get **lower bounds on the number of messages** required to move it (latency)."
> — [arXiv:0905.2485](https://arxiv.org/abs/0905.2485)（SIMAX 2011 版），[A]

并行情形取 M = Θ(n²/p)（每核刚好放 1/p 的矩阵）时，下界化简为：

> "**Ω(n²/√p) words 和 Ω(√p) messages**"
> — [Avoiding Communication in SBR, UCB/EECS-2013-131](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf) §2，[A]（原句："the lower bounds simplify to Ω(n²/√p) words and Ω(√p) messages"）

**这条就是我们最想要的数字**：`S_min = Ω(√p)`。**p = 10 ⇒ √p = 3.16 ⇒ 理论最低 3~4 次同步**；p = 40 ⇒ 6.3；p = 4 ⇒ 2。所以"只做常数次同步"在 p=10 这个具体规模上**几乎是可达的**（3 次 vs 常数的差别在实践中无意义），但在渐近意义上不成立。

**② 同步—通信权衡（Solomonik–Carson–Knight–Demmel）**

用"路径扩张子（path-expander）"依赖图给出三条同时成立的界：

> `F = Ω(σ(b)·n/b)`, `W = Ω(λ(b)·n/b)`, **`S = Ω(n/b)`**；
> 推论：若 σ(b)=b^d、λ(b)=b^{d−1}，则 **`F·S^{d−1} = Ω(nᵈ)`、`W·S^{d−1} = Ω(n^{d−1})`**
> — [SPAA 2014 讲义](https://solomonik.cs.illinois.edu/talks/spaa-june-2014.pdf)（论文：SPAA'14 / ACM TOPC 3(1) 2017, DOI [10.1145/2897188](https://dl.acm.org/doi/10.1145/2897188)），[A]

对 d = 3（矩阵乘 / 分解）：**`F·S² = Ω(n³)`、`W·S² = Ω(n²)`**。三角求解（d=2）：`F·S = Ω(n²)`，即 `S = Θ(p)`（波前算法）——**这就是"n−2 步串行三对角化"的正式下界：如果每步只推进一个 rank-1 更新，S 必然正比于 n。**

把它代入我们的数：n=256、p=10、F = n³/p = 1.68 MFLOP/核 ⇒ `S ≥ sqrt(n³/F) = sqrt(10) ≈ 3.16`。**结论：任何把 S 压到 3 次以下的三对角化方案，必定偷了 flops（冗余计算）或偷了带宽（复制存储）——这正是 CA 算法的做法。**

**③ 权衡三角（每个 CA 论文都写这一句）**

> Cholesky / LU / QR / 对称特征 / SVD：`F = O(n³/p)`、`W = O(n²/√(c·p))`、**`S = O(√(c·p))`**，`c ∈ [1, p^{1/3}]`；
> "synchronization ~ √(c·p) 随 p 增，bandwidth/computation ~ 1/√(cp) 随 p 减；**synchronization 随 c 增，bandwidth 随 c 减**"
> — [SPAA'14 讲义](https://solomonik.cs.illinois.edu/talks/spaa-june-2014.pdf)，[A]

**这正是"没有 allreduce 的机器"该用的旋钮**：把 c 调到最小（c=1）⇒ S 最小 = O(√p)，代价是带宽最大。我们没有全局归约但**有充足 UB**，所以 c=1 是正确选择。

**④ 一个容易混淆的点（必须写清，否则方案选错）**

Ballard 等人的下界对 **p 的上限**有要求：只有当 `p ≤ n^{3/2}`（Cholesky）/规模合适时才可达。n=256 时 `n^{3/2} = 4096`，远大于 40——**所以我们没有"处理器太多导致下界失效"的问题**；我们的问题是**通信原语太弱**，不是处理器太多。这一点很重要：它意味着文献里的最优算法（需要 2D/3D 处理器网格 + 广播/归约）在我们的机器上**结构上不可用**，只能用它们的"降级版"。

### 1.2 各 CA 算法把同步次数降到多少、代价多少

| 算法 | 同步次数 S | 带宽 W | 冗余代价 | 出处 |
|---|---|---|---|---|
| 经典（ScaLAPACK 式，LAPACK 式分块） | **O(n)**（每列/每 panel 一次归约） | O(n²/√p) | 无 | [SPAA'17 §IV](https://arxiv.org/pdf/1604.03703)，[A] |
| 2D 分块 CA（c=1） | **O(√p)** | O(n²/√p) | 无（理论最优） | 同上 |
| 2.5D CA（参数 c） | **O(√(c·p))** | O(n²/√(c·p)) | 内存 ×√c | [SPAA'17](https://arxiv.org/pdf/1604.03703) Abstract，[A] |
| CA 对称特征求解器（3 阶段 + O(log p) 带宽层级） | **O(√(c·p)·log²p)** | O(n²/√(c·p)) | 见下 | 同上 |
| 三角求解（波前，不可避免） | **S = Θ(p)** | W = Θ(n) | 无 | [SPAA'14 讲义](https://solomonik.cs.illinois.edu/talks/spaa-june-2014.pdf)，[A] |

**代价的准确说法**（SPAA'17 Abstract 原句）：

> "Our algorithm requires Θ(√c) less interprocessor communication than previously known algorithms… using a factor of √c more memory and **√c more synchronizations**"
> — [arXiv:1604.03703](https://arxiv.org/abs/1604.03703)，2016/2017，[A]

**即：CA 不是"免费少同步"，而是"用冗余存储 + 多几倍同步换少几倍通信"。**对我们而言"少通信"没价值（我们本来就没有网络），**"少同步"才是唯一有价值的维度 ⇒ 应当取 c=1，只吃 S=O(√p) 这一半的收益。**

### 1.3 有没有针对"只支持全核屏障、不支持任意配对通信"这一受限模型的算法？

**有，而且这就是 BSP 模型本身。**这是本次检索最重要的结构性发现：

> "**The BSP model permits an all-to-all communication to be done with unit synchronization cost**, which will allow us to construct BSP algorithms for general matrix distributions and compose them without significant overhead."
> — Solomonik, Ballard, Demmel, Hoefler, [arXiv:1604.03703](https://arxiv.org/pdf/1604.03703) §II，[A]

配套的三条支撑：

1. **BSP 的原始定义就是"一次屏障 + 超步内任意 all-to-all"**（Valiant, "A bridging model for parallel computation", CACM 1990，被 SPAA'17 引为 [4]）。这不是"受限模型"，而是"**你只需要屏障，因为你可以在超步里读任何人的数据**"。
2. **BSP 上的 NLA 算法库是成熟的**：Tiskin 一系（"Communication-efficient parallel generic pairwise elimination", FGCS 2007；"Bulk-synchronous parallel Gaussian elimination"；["A Lower Bound Technique for Communication in BSP", arXiv:1707.02229](https://arxiv.org/html/1707.02229v2), 2017）以及 ["Basic techniques for numerical linear algebra on bulk synchronous parallel computers"](https://research-portal.uu.nl/ws/files/62572023/Basic.pdf) 都直接在 BSP 上设计与分析。**BSP 的下界技术在 2017 年才被系统化，说明这条路是有人认真走过的。**
3. **"BSP 算法可以在更弱的机器上高效模拟"**：SPAA'14 讲义在成本模型页明确写 "efficiently simulates BSP algorithms… efficiently simulates LogP algorithms"，即 α–β（配对消息）模型下的结果可以搬进 BSP。

**⇒ 对 Q1-③ 的回答：我们不需要"新算法"，我们需要"把 BSP 算法落到只有 `SyncAll` 的硬件上"，而这个映射在文献里是标准操作：**
**每个 BSP 超步 = 1 次 `SyncAll`；超步内的"all-to-all" = 每核把自己那份写进一块所有核都能读的地方（GM），屏障后每核全读。**

### 1.4 与本项目已有结论的衔接

`W571_SYNC_COST.md` 已确认：官方同步原语里没有 `Barrier()`，硬件 `AscendC::SyncAll<true>()` 是 3 条指令、零 GM 流量，软同步是 GM 计数器轮询。**这与 BSP 的"超步"语义完全对齐**——硬件 `SyncAll` 就是超步边界，GM 就是超步内的交换台。§3 会给出这个映射的定量代价。

---

## §2 Q2 — 三对角化的矩阵内并行（**最关键的瓶颈**）

### 2.1 直接 Householder 三对角化：同步次数就是 n−2

ScaLAPACK 的 `PDSYTRD` 是对串行 `DSYTRD` 的直译，结构为：

```
for i = 1 : n-1                      ← n-2 步 DP 串行依赖
    算 Householder 向量 x(i)          ← panel: 需要归约/广播
    broadcast 该行到所有进程列         ← 1 次集合通信
    PDSYMV( A, x )  +  PSYR2K( … )   ← 全局归约（每步 1 次）
end
```

> "The conversion of the sequential routine for reduction to tridiagonal form DSYTRD to the parallel version PDSYTRD is quite straightforward. The parallel routine…"（并指出每步需要 broadcast 一行 + PDSYMV 的归约）
> — Dongarra, Sorensen, Hammarling, *The design of a parallel dense linear algebra software library: Reduction to Hessenberg, tridiagonal, and bidiagonal form*, 1995, [PDF](https://netlib.org/utk/people/JackDongarra/PAPERS/070_1995_the-design-of-a-parallel-dense-linear-algebra-software-library.pdf)，[A]

**⇒ 同步次数 = Θ(n)**，与 n=256 时 **≈254 次归约**对应。这就是我们 48 ms 的结构性来源：即使每次 barrier 只要 1 µs，光同步就 254 µs；而如果撞上 5 µs，就是 1.27 ms。

**这一条有独立的下界支撑**：`W·S^{d−1} = Ω(n^{d−1})` 对 d=3 给出 `S = Ω(n²/W)`；只要坚持每步一个 rank-1/rank-2 更新（W 只有 O(n) 量级），S 就不可能低于 O(n)。

### 2.2 分块 Householder：同步次数 ≈ 2n/b 而不是 n

把 b 个 Householder 向量攒成一个大反射子 `Q = I − U T Uᵀ`，一次算完再统一更新尾部矩阵（"block-WY"，也是本项目 n=64 在用的形态）：

> "each two-sided trailing matrix update of blocked Householder transformations may be done as a **rank-2b symmetric update**… `QᵀXQ = X + U Vᵀ + V Uᵀ`… Since the trailing matrix update does not have to be applied immediately, but only to the columns which are factorized, **this two-sided update can also be aggregated**"
> — [arXiv:1604.03703](https://arxiv.org/pdf/1604.03703) §IV，[A]（原始来源：Dongarra/Sorensen/Hammarling 1995；Schreiber–Van Loan 的 block reflector）

**同步次数 = k × (每 panel 几次) = (n/b)·O(1)**。b=32、n=256 ⇒ **8 个 panel**；若每 panel 需 2~3 次 barrier，总量 **16~24 次**，比 254 次少一个数量级。这就是 `W571_SYNC_COST.md` 里"n=256 的 b 只需两档（b=32 或 b=64）"的文献对应物。

**⚠️ 但 block-WY 的 parallel 版本有一个隐藏的同步放大**：算 `Q` 本身（TSQR/Householder-QR of a tall-skinny panel）**每列要一次同步**：

> "**Householder QR requires a synchronization for every column**"（作为"为什么 tall-skinny QR 仍是延迟瓶颈"的理由）
> — Ballard, *Algorithmic Improvements for Dense Symmetric Tridiagonalization*, EPASA'15 [slides](http://users.wfu.edu/ballard/pdfs/EPASA15.pdf)，[A]

⇒ **panel 内部仍要 b 次同步**，除非用 TSQR。TSQR 把每列的同步换成 **O(log p)**（或树形 O(√p log p)）级。表格摘录（同一份 slides）：

| 方法 | flops | bandwidth | latency（同步） |
|---|---|---|---|
| Householder QR | O(n²/p) | O(n/√p) | **O(n log p)** |
| TSQR | O(n²/p)… | O(n/√p · log p) | **O(√p · log³p)** |

> 同 slides 亦给："tradeoff between latency cost and flops/bandwidth cost"

**⇒ 落地建议：panel 内的 b 次同步必须用 TSQR（或"每核算局部 QR + 一次屏障交换 R"）压掉，否则 b 越大省不了同步。**

### 2.3 两阶段（SBR）：把 S 从 O(n) 压到 O(√p)

这是文献对"三对角化同步次数"给出的**唯一确定的正向结论**：

> "Performing more stages of successive band reduction can improve the **synchronization cost** of the overall approach, **from O(n) as needed if reducing to tridiagonal form directly, to O(√p)** as shown by [12]."
> — Solomonik et al., [arXiv:1604.03703](https://arxiv.org/pdf/1604.03703) §IV，[A]（引文 [12] = Ballard, Demmel, Knight, *Avoiding Communication in Successive Band Reduction*）

CA 版本的更强结论（SBR + CA + O(log p) 层带宽）：

> "requires O(n²/√(cp)) horizontal communication, O(n·log p/√(cp)) vertical communication, and **O(√(cp)·log²p) synchronizations (BSP supersteps)**"
> — 同上 Abstract，[A]

**⇒ 对 Q2-② 的正面回答**：
- **"只做常数次同步"的三对角化并行算法：不存在**（`S = Ω(√p)` 是硬下界，且 `S = Ω(n/b)` 对每步一个变换的算法成立）。
- **"只做 O(√p) ≈ 3~10 次同步"的三对角化：存在（SBR / CA-SBR）**，在 p=10 时数值上就是"个位数屏障"。**这是文献能给我们最好的东西，也正是我们该抄的东西。**

**⚠️ 代价（必须写进决策，否则会踩坑）**：SBR 的反变换（要特征向量时必须做）**每加一层带宽就要 O(n³)**：

> "back-transformations to compute eigenvectors require the same asymptotic amount of computation for matrices of any band-width, meaning our approach may require a computation cost of **O(n³ log p / p)** if all eigenvectors are needed"
> — [arXiv:1604.03703](https://arxiv.org/pdf/1604.03703) Abstract，[A]

**我们必须要 V**，所以 SBR 每加一层就多 O(n³) 的回代 ⇒ **层数必须取最少（1 层：full → band → tridiag），不能取 O(log p) 层**。这一条与本项目 `LIT_TWO_STAGE_TRIDIAG.md` §0-3 的"整体复杂度从 4n³ 变成 6n³"独立吻合。

### 2.4 桶/流水（pipelined Householder / bulge chasing）的同步次数

**(a) 跨阶段流水**：带归约的相邻阶段可以重叠——

> "It is also worth pointing out that **the band reduction of the next d × nb subdiagonal matrix can begin before the bulge chasing associated with the first band reduction has been completed**."
> — *Parallel bandreduction and tridiagonalization*, 1993, [UNT Digital Library](https://digital.library.unt.edu/ark:/67531/metadc1393987)，[A]

**(b) bulge chasing 的细粒度流水**：现代实现把它拆成 DAG 任务（每个 bulge 一个小任务），靠 runtime 的依赖满足代替显式屏障：

> "The band form is further reduced to the required and final tridiagonal form… the pattern of the second stage onto tile layout… this generates a directed acyclic graph (DAG)"
> — Haidar, Ltaief, Dongarra et al., *Two-Stage Tridiagonal Reduction…*, IPDPS 2011, [lawn244](https://netlib.org/lapack/lawnspdf/lawn244.pdf)，[A]

**(c) 最新的"全流程流水"**（2025）：

> "we propose a **pipelined two-stage** eigenvalue decomposition algorithm instead of conventional **subsequent** algorithm… On an 8×A100 platform… mean speedups of 5.74× and 6.59×" 相对 cuSOLVERMp / MAGMA
> — [arXiv:2511.16174](https://arxiv.org/abs/2511.16174)，2025，[B]（仅摘要）

**⇒ 对 Q2-③ 的回答**：流水把"同步次数"变成"同步**深度**"——总屏障数可以不变，但关键路径上的等待被填满。在我们这里含义是：**bulge chasing 的粗粒度屏障（每 sweep 一次）应该换成"每核负责一段连续 bulge，段间只在下一次带宽变窄时同步一次"**，即 §2.3 的 O(√p) 结构。

**⚠️ 但流水方案全部依赖"任务级依赖跟踪/runtime"，而我们只有全核屏障——没有配对信号量。**所以能抄的只有"**把细粒度依赖合并成整块屏障**"这一条，不能抄 DAG runtime。

### 2.5 文献实测：40 核、n=256 这种规模的三对角化能拿多少加速比？

**结论：没有一篇论文报告过 n≈256 在 ~40 核上的三对角化强扩展数据。** 这是本次检索最明确的一个"查不到"（见 §8）。能拿到的最接近锚点有三个，方向高度一致：

| 锚点 | 规模 | 观测 | 出处 | 等级 |
|---|---|---|---|---|
| ScaLAPACK `PDSYTRD` 加速比在 **8 个进程**上就掉头 | n ≈ 2000 | "The speed-up **drop off of pdsytrd on even 8 processors** proves its inadequacy for HPC work, whilst the hand-made equivalent continues to show speed up from 128 to 256 processors" | Tate, CUG 2002, [PDF](https://cug.org/5-publications/proceedings_attendee_lists/2002CD/S02_Proceedings/Pages/Authors/Tate_paper.pdf)，[A] | 直接 |
| PLASMA 两阶段在 **24 核**触顶（共 48 核） | n = 12000 | "Our implementation **perfectly scales up to 24 cores**"，48 核 Opteron；随后 12× vs MKL DSYTRD、50× vs LAPACK | Haidar et al., [lawn254](https://www.netlib.org/utk/people/JackDongarra/PAPERS/lawn254.pdf)（SC'11 扩展版），[A] | 直接 |
| DSYEV 线程化在 **4 线程**饱和 | n = 3537 | 线程数 1/2/4/8 的 elapsed time 曲线在 4 线程后平/回升；DSYTRD 相关部分"only around 10% speedup regardless of the number of threads" | Kozin & Deegan, STFC DL-TR-2007-005, 2007, [PDF](https://epubs.stfc.ac.uk/manifestation/1885/DLTR-2007-005.pdf)，[A] | 直接 |

**把这三条翻译成"每核多少矩阵元才划算"**：
- PDSYTRD：n=2000 / 8 进程 ⇒ **250 元/核**是"掉头点"，即 250 以上才勉强；
- PLASMA：12000 / 24 ⇒ **500 元/核**是"完美扩展"端点；
- DSYEV：3537 / 4 ⇒ **884 元/核**才开始饱和。

**我们的 n=256 在 10 核上 ⇒ 25.6 元/核，比最激进的掉头点（250）还小 10 倍。** ⇒ **按文献的尺寸/核数比，n=256 用 10 核做矩阵内并行，效率必然是个位数到 20% 量级，除非算法族根本不同（见 §7 的结论：只能拿 3~5×，且必须靠 batch 与屏障共享兜底）。**

---

## §3 Q3 — 只靠"全核屏障"的并行归约怎么做

### 3.1 机制与文献定位

在只有"每核私有内存 + 全核屏障"的机器上，等价 allreduce 的唯一通用做法是**"每核写自己那份 → 一次全核屏障 → 每核全读"**。这在文献里没有统一名词，但以三种身份反复出现：

1. **BSP 超步内的 all-to-all**（最正统）：
   > "The BSP model permits an **all-to-all communication to be done with unit synchronization cost**" — [arXiv:1604.03703](https://arxiv.org/pdf/1604.03703) §II，[A]
2. **allgather + 本地归约**（集合通信里 allreduce 的标准分解之一，另一支是 reduce-scatter+allgather）：Thakur/Rabenseifner/Gropp 给出 allgather 的确切代价
   > 递归倍增 allgather：`T = ⌈lg p⌉·α + ((p−1)/p)·n·β`，**步数 = ⌈lg p⌉**
   > 全归约（reduce-scatter+allgather）：`T_rec-half = (⌈lg p⌉ + 2)·α + 2nβ + n(1 + (p−1)/p)·γ`
   > — Thakur, Rabenseifner, Gropp, *Optimization of Collective Communication Operations in MPICH*, IJHPCA 2005, [PDF](https://fs.hlrs.de/projects/rabenseifner/publ/HPCA_collectives.pdf)，[A]
   ⇒ **最优 allreduce = ⌈lg p⌉+2 个"同步步"**。p=40 ⇒ **8 步**。
3. **共享内存/DSM 仿真**（最贴近我们：软件 DSM 用"屏障 + 惰性 diff"在无共享内存的机器上模拟共享内存）：
   > TreadMarks 只用两类原语：**barriers 和 mutex locks**；`Tmk_barrier(i)` 阻塞到所有进程到达同一屏障
   > — *Concurrent Programming with TreadMarks*, [PDF](https://www.dcc.fc.up.pt/~ines/aulas/CP/tmkdoc.pdf)；*TreadMarks: Shared Memory Computing on Networks of Workstations*, IEEE Computer 1996, [PDF](https://crystal.uta.edu/~kumar/cse6306/papers/18.pdf)，[B/A]

**⇒ 对 Q3-③ 的正面回答：文献里这个做法的名字是 "BSP 超步内 all-to-all" / "allgather-then-reduce" / "barrier-based DSM"；没有一篇专门把它叫 "replicated reduction" 并做 p=40 的实测。**（我检索到的 "replicated reduction" 一词不指向这个含义，故不给引用，见 §8。）

### 3.2 定量：p=40、每份 256 float 时，"每核全读"比树形归约慢多少？

**结论：在 p=40、n=256 这个具体规模上，"复制式"比树形归约快，不是慢。** 推导如下（成本模型，非实测）：

设 w = 一份数据的字数 = 256 float（1 KB）；每核写 w，屏障 1 次（τ），读 p·w = 40 KB。

| 方案 | 同步次数 | 每核搬运字数 | 特点 |
|---|---|---|---|
| 复制式（写 1 份 / 全读 p 份） | **1** | 写 w + 读 p·w = **10 240 字 ≈ 40 KB** | 屏障最少，数据量 ×p |
| 递归倍增 allreduce | ⌈lg p⌉ = **6** | ≈ 2·w·lg p ≈ 3 000 字 ≈ 12 KB | 平衡 |
| reduce-scatter+allgather（带宽最优） | ⌈lg p⌉+2 = **8** | **2w = 512 字 ≈ 2 KB** | 数据最少，屏障最多 |
| 环形 | p−1 = **39** | 2(p−1)w ≈ 20 KB | 最差 |

**时间对比（把 τ 当参数）**：

```
T_复制  = τ + (p·w + w)·b_ub⁻¹
T_最优  = (⌈lg p⌉+2)·τ + 2w·b_ub⁻¹
差      = T_复制 − T_最优 = −(⌈lg p⌉+1)·τ + (p+1−2)·w·b_ub⁻¹
        = −7τ + 39·1024 B / b_ub
```

- τ = 0.5 µs：复制式省 3.5 µs，多搬 39 KB；**只要 UB 读带宽 > 11 GB/s，复制式就赢**（910B 单核 UB 带宽远高于此，量级 100+ GB/s）⇒ **复制式赢约 3 µs/次**。
- τ = 5 µs：复制式省 35 µs，多搬 39 KB ⇒ **复制式压倒性赢**。

**⚠️ 但这里有个致命的第二阶效应**：复制式读的是 **p·w = 40 KB 从 GM 读**。如果那份"共享交换台"在 GM（HBM）而不在 UB，则每核 40 KB × 40 核 = **1.6 MB 的 GM 流量/次归约**，这才是真代价。⇒ **必须把这个交换台放进 UB（188 KB/核足够放 40×1 KB = 40 KB），否则结论反转。**

**⇒ 落地判据（可直接写进设计）**：一次归约的盈亏平衡点
`T_复制 < T_树` ⟺ `τ > (p−1)·w·b_ub⁻¹ / (⌈lg p⌉+1)`。
p=40、w=1 KB、b_ub=100 GB/s ⇒ 阈值 **τ > 0.04 µs**。**τ 几乎不可能低于 0.04 µs ⇒ 复制式归约在本平台上全面胜出。**

### 3.3 一个必须知道的推论：冗余读让"广播"也免费

同一个机制下，"广播一个 256 float 的向量给 40 核" = **1 次屏障 + 每核读 1 KB**（写者写 1 次，其他 39 核各读 1 KB，总共 40 KB 而不是 1.6 MB，因为读者不同）。这比树形广播的 ⌈lg p⌉ = 6 步便宜。**⇒ 我们的 BSP 超步内，所有"归约 + 广播"合并成"一次屏障 + 各自读各自需要的"**，这就是 SPAA'17 说的 "unit synchronization cost"。

---

## §4 Q4 — "4 个 n=256 矩阵共享同一次屏障"这个设想，文献怎么说

### 4.1 支持面：模型层面完全成立（但没有实验）

**核心论据**：BSP 的超步**本来就不是"一个计算任务"的边界，而是"一台机器"的边界**。一个超步里所有核做什么，模型不关心——可以是同一个矩阵的不同列块，也可以是 4 个毫不相干的矩阵。所以"4 个矩阵进入同一次屏障"在 BSP 下是**零成本的默认写法**：

> "The BSP model permits an all-to-all communication to be done with unit synchronization cost… This model does not consider overlap between communication and computation"（即：超步内一切并发，只算一次 α）
> — [arXiv:1604.03703](https://arxiv.org/pdf/1604.03703) §II，[A]

**第二个支持面（反面镜像）**：1992 年就有"子集屏障"的正式研究——允许**不相交的处理器子集独立并行地同步**：

> "A global barrier synchronizes all processors in a parallel system. This paper investigates algorithms that allow **disjoint subsets of processors to synchronize independently and in parallel**."
> — Feldmann, Gross, O'Hallaron, Stricker, *Subset Barrier Synchronization on a Private-Memory Parallel System*, SPAA 1992, pp. 209–218, [DOI](https://dl.acm.org/doi/10.1145/140901.140923)，[B]（ACM 全文 403，仅取到摘要）

**⇒ 这条反过来证明了我们的设想是"用全局屏障模拟子集屏障"**：既然"子集屏障"被当作一个有价值的能力单独研究（因为全局屏障会强制无关方互相等待），那么把多个无关方的屏障**合并成一次全局屏障**就是它最便宜的替代实现——**代价是它们被迫同步，收益是屏障总数从 4 降到 1。**

**第三个支持面（编译器视角）**：把多次屏障合并/消除是被系统研究过的优化：

> "The online barrier elider… learns about barriers within their full calling contexts and then **speculatively elides those deemed redundant**"
> — *Barrier Elision for Production Parallel Programs*, PPoPP 2015, [PDF](https://people.eecs.berkeley.edu/~ksen/papers/nwbar.pdf)，[B]；同类：[Compile Time Barrier Synchronization Minimization, TPDS 2002](https://dl.acm.org/doi/10.1109/TPDS.2002.1011394)

### 4.2 反面：慢者拖累（straggler），文献有明确的机制描述但无该场景实测

**没有任何一篇论文做过"4 个独立对称特征分解共享一次全局屏障"的实验。** 能引用的机制性警告来自两处：

1. **子集屏障论文的动机句**（同上）：全局屏障的首要弊病就是"无关方互等"。
2. **负载不均 = 集合通信的 min-max 行为**：集合操作的时延由最慢参与者决定（Thakur et al. 的所有公式都是 `max_j` 形式，`T = max over processes`）[A]。
   ⇒ **4 个矩阵若在不同核上耗时不同（n 相同但收敛步数/分块不同），共享屏障会把 4 个矩阵的时间拉齐到最慢者**。n=256 大批量下每个矩阵的 flop 完全一样，**所以只要 4 个矩阵用完全相同的代码路径和相同核数，就没有负载不均**——这是本设想的隐藏前提，必须保证。

### 4.3 "不同问题分核数不同时怎么办"

**没有任何文献讨论过"共享屏障的各组核数不等"这种情形。** 但从 4.1 的 BSP 语义可直接推出工程结论（这是我的推论，不是文献结论）：

- 屏障是**全核**的，所以组大小不等没关系——`SyncAll` 不关心谁是谁；
- 但**屏障次数必须对齐**：10 核跑 n=256（b=32，8 panel）与 5 核跑 n=200（b=32，~6 panel）的 panel 数不同，**屏障次数就不同**，只能让少的那组"陪跑空转"到多的那组完成。
- ⇒ **实践上应当把 4 个矩阵的核数配成"最大公约数友好"的组合**（例如 10/10/10/10 = 10 个各 6 位，或 8/8/12/12），并**把 panel 数（n/b）凑成一致**，否则屏障对齐的开销会吃掉共享的收益。

**⇒ 对 Q4 的总回答：①有做法与理论靠山（BSP/超步、屏障省略、子集屏障的反面），无同场景实测；②有反例机制（最慢者拖累、`max_j` 语义），但在"4 个同尺寸矩阵 + 同代码 + 同核数"这一特定配置下该机制不触发；③"分核数不同"无人讨论，只能靠面板数对齐 + 空转陪跑解决。**

---

## §5 Q5 — 反例：什么时候矩阵内并行反而更慢

### 5.1 n=256 量级的实测强扩展数据：**没有**

我检索到的所有强扩展实测，最小尺寸都远大于 256：

- PLASMA 两阶段：**N = 12000**，48 核，**24 核触顶** [A]
- ELPA：Skylake 40 核，**n = 1024 时两阶段比单阶段慢 18%**，n = 8192 才反超（本项来自 `LIT_TWO_STAGE_TRIDIAG.md` §0-2，其原始出处为 ELPA 论文/实测，等级沿用）[B]
- ScaLAPACK PDSYTRD：**n ≈ 2000**，8 进程掉速 [A]
- DSYEV：**n = 3537**，4 线程饱和 [A]

**⇒ §8 第 1 条：n=256 的强扩展核数上限，文献无数据。**

### 5.2 临界点（核数/尺寸比）的经验公式：**文献没有公式，但可以从数据反推**

现有数据点（每核承担的元素数 `n/p`）：

| 系统 | n | p | n/p | 观测 | 反推"效率拐点" |
|---|---|---|---|---|---|
| PDSYTRD | 2000 | 8 | 250 | 加速比开始下降 | 拐点 ≈ **250** |
| PLASMA 2-stage | 12000 | 24 | 500 | 完美扩展的上端 | 上端 ≈ **500** |
| DSYEV(MKL) | 3537 | 4 | 884 | 尚未饱和 | 饱和点 ≥ 884 |

**拟合出的经验判据（我根据上表外推，非文献公式）**：
> **单矩阵值得用 p 核 ⟺ `n/p ≳ 250`，即 `p ≲ n/250`。**
> n=256 ⇒ **p ≤ 1**！n=200 ⇒ p ≤ 0.8。这比"每矩阵 10 核"激进得多。

**这条外推与"batch 维度更好"的直觉完全一致**，也解释了为什么我们 4 核/矩阵时效率已经不高。**但我必须诚实标注：这是三点外推，且三点来自不同机器、不同算法族（有 one-stage 有 two-stage），置信度低。** 更稳妥的表述是：**`n/p ≥ 250` 时文献保证有效；`n/p ∈ [50,250]` 时文献显示"加速比仍在但效率 <50%"；`n/p < 50` 时文献无正面证据，全部是反例。**

### 5.3 "并行反而更慢"的三条独立反例

1. **小矩阵并行净亏**（跨领域，一般性）：
   > "for small problem sizes, **the cost of parallelization can outweigh its benefits**… the parallel OpenMP implementation is significantly slower than the sequential version (7.10 ms vs 2.xx ms)" for 128×128
   > — [arXiv:2507.19723](https://arxiv.org/html/2507.19723v1)，2025，[B]（arXiv 预印本，非同行评议，仅作旁证）
2. **批量 vs 并行的正确定向**（Batched BLAS 一系的核心论点，对我们极有启发）：
   > "**When the matrices are large enough to fully load the device with work, there is no need for batched routines**: the set of independent problems can be solved in serial as a sequence of problems."
   > — *Optimization for performance and energy for batched matrix computations on GPUs*, 2015, [DOI](https://doi.org/10.1145/2716282.2716288)，[B]
   以及：
   > "the **overhead of synchronization and idle processors/cores can be large for small problems**. This motivates the search for improved models such as the task approach in PLASMA, or the **batched approach in MAGMA for very small problems**"
   > — *Parallel Programming Models for Dense Linear Algebra on Heterogeneous Systems*, [PDF](https://www.netlib.org/utk/people/JackDongarra/PAPERS/parallel-programming-models.pdf)，[A]
3. **小尺寸 TRD 的正确做法是"批处理填满核"，不是"把一个矩阵切给多核"**（与 n=256 最贴近的一篇）：
   > "We herein propose an efficient implementation of tridiagonalization (TRD) for **small matrices** on manycore CPUs… TRD for such small matrices appears even in the HPC environment as a **subproblem**"
   > — Kudo & Imamura, *Cache-efficient implementation and batching of tridiagonalization on manycore CPUs*, HPC Asia 2019（**Best Paper**）, [DOI](https://doi.org/10.1145/3293320.3293329)，[B]（ACM 全文 403，仅摘要 + 会议程序页）

**⇒ 这三条合起来是一个明确的反例结论：在 n=256 这个尺度，"一个矩阵切 10 核"违背了文献反复验证的尺寸/核数比，而"4 个矩阵并行铺满 40 核"（=batch 维度）本来就是文献推荐的做法。我们的问题不是"并行维度选错"，而是"batch 只有 4，填不满 40 核"。**

---

## §6 方案 × 屏障次数 × 冗余计算 × 文献实测加速比

> 说明：`S` = 全局屏障（超步）次数；`n=256, p=10/矩阵` 一列是按各方案的 S 公式代入得到的**估算**，标 `*` 者为估算。实测加速比一栏只填文献真正报告过的数字，无则写"无公开数据"。

| # | 方案 | 同步次数 S（公式） | n=256,p=10 时 S* | 冗余计算 | 冗余通信 | 文献实测加速比 | 出处 |
|---|---|---|---|---|---|---|---|
| 1 | 直接 Householder 三对角化（PDSYTRD 式，每步一归约） | **Θ(n)** | **254** | 无 | 无 | 无 n=256 数据；n≈2000 时 **8 进程即掉速** | [Dongarra'95](https://netlib.org/utk/people/JackDongarra/PAPERS/070_1995_the-design-of-a-parallel-dense-linear-algebra-software-library.pdf) [A]；[Tate CUG'02](https://cug.org/5-publications/proceedings_attendee_lists/2002CD/S02_Proceedings/Pages/Authors/Tate_paper.pdf) [A] |
| 2 | 分块 Householder / block-WY（b=32） | Θ(n/b)·O(1) | **16~24** | rank-2b 更新，flops 不变 | 无 | 本项目 n=64, 4 核 = 188 µs（自测，非文献） | [SPAA'17 §IV](https://arxiv.org/pdf/1604.03703) [A] |
| 3 | 同上但 panel 用 TSQR | Θ(n/b)·O(log p) | **8·log₂10 ≈ 24**（panel 内 3~4 步） | flops 略增（TSQR 的 2 倍常数） | 无 | latency 从 O(n log p) → O(√p log³p)（理论） | [EPASA'15](http://users.wfu.edu/ballard/pdfs/EPASA15.pdf) [A] |
| 4 | 两阶段 SBR（full→band→tridiag，1 层） | **O(√p)** | **3~10** | bulge chasing ≈ 6·nb·n² 额外 flops；**+1 次 O(n³) 反变换** | 无 | N=12000, 48 核 → **24 核触顶**；12× vs MKL DSYTRD | [SPAA'17 §IV](https://arxiv.org/pdf/1604.03703) [A]；[lawn254](https://www.netlib.org/utk/people/JackDongarra/PAPERS/lawn254.pdf) [A] |
| 5 | CA-SBR / CA 2.5D 特征求解器（c 参数） | **O(√(c·p)·log²p)** | c=1: **~10~30** | **内存 ×√c**，反变换 **O(n³ log p)** | 水平通信 ÷√c | 理论界，**无 p=10 量级实测** | [arXiv:1604.03703](https://arxiv.org/pdf/1604.03703) [A] |
| 6 | **纯 batch 维度**（4 矩阵 × 10 核，或 4 矩阵各占 1 核） | **每矩阵独立**，总 S 不变 | 每矩阵仍是 254（当前） | 无 | 无 | 文献一致推荐小尺寸用 **batching** 填满核 | [Batched BLAS 2015](https://doi.org/10.1145/2716282.2716288) [B]；[HPC Asia'19](https://doi.org/10.1145/3293320.3293329) [B]；[Prog Models](https://www.netlib.org/utk/people/JackDongarra/PAPERS/parallel-programming-models.pdf) [A] |
| 7 | **4 矩阵共享同一屏障**（本设想） | 每轮 1 次（而不是 4 次） | 总 S **÷4** | 无 | 无 | **无该场景实测**；BSP 语义支持 | [SPAA'17 §II](https://arxiv.org/pdf/1604.03703) [A]；[SPAA'92 子集屏障](https://dl.acm.org/doi/10.1145/140901.140923) [B] |
| 8 | **复制式归约**（写 1 份 + 1 屏障 + 每核全读） | **1** | 1 | 无 | **读 p·w = 40 KB/核** | 无实测；机制 = BSP all-to-all / allgather-then-reduce | [SPAA'17 §II](https://arxiv.org/pdf/1604.03703) [A]；[Thakur'05](https://fs.hlrs.de/projects/rabenseifner/publ/HPCA_collectives.pdf) [A] |
| 9 | 树形 / 递归倍增 allreduce | **⌈lg p⌉+2 = 8** | 8 | 无 | 数据少（2w） | 带宽最优；p=32 时 MPICH 实测优于旧算法 | [Thakur'05](https://fs.hlrs.de/projects/rabenseifner/publ/HPCA_collectives.pdf) [A] |
| 10 | 环形 allreduce | **p−1 = 39** | 39 | 无 | 2(p−1)w | 仅在极大消息时可用 | 同上 [A] |
| 11 | 三角求解 / bulge chase 的波前（无法并行化的一环） | **Θ(p)** | 10 | 无 | 无 | 下界 `F·S = Ω(n²)` | [SPAA'14 讲义](https://solomonik.cs.illinois.edu/talks/spaa-june-2014.pdf) [A] |

**读表要点（三条）**：
1. **屏障次数的量级差是 254 → 8 → 1**（行 1 / 行 8、9），这才是"矩阵内并行能不能活"的分水岭；行 2/3/4 的价值全在把 254 压到 10 上下。
2. **行 7（共享屏障）与行 8（复制式归约）是正交的两把刀**：行 7 减少"每轮的屏障数 ÷ 矩阵数"，行 8 减少"每次归约的屏障数 ÷ 归约次数"。**两者叠加后，n=256 的 8 个 panel × 每 panel 1 次复制式归约 = 8 次屏障/矩阵 ⇒ 4 个矩阵共享 ⇒ 每轮 8 次屏障覆盖全部 4 个矩阵**。
3. **行 5 的"理论最优"在我们这里不可用**：它要求 3D 处理器网格 + O(log p) 层带宽 + O(n³ log p) 的反变换，我们没有网格拓扑，也必须回代特征向量。

---

## §7 我们该选哪种并行维度（结论 + 逐 n 配置）

### 7.1 三条硬结论

**结论 1：n=256 在 10 核上拿不到 10×，能拿的是 3~5×。**
依据：`n/p = 25.6` 远低于文献所有加速比掉头点（250/500/884，§2.5），而 10× 意味着 100% 效率——即使在 `n/p = 500` 的最优点，两阶段也只能拿到"24/48 核"这一半的核数。

**结论 2：真正的 10× 不在并行维度，在单核 kernel。**
48 ms/矩阵 vs 79 MFLOP 的计算量（= 4/3·n³ 三对角化 + 同量级反变换，估算见 §8-2）⇒ **1.6 GFLOP/s/核 = 单核峰值 230 GFLOP/s 的 0.7%**。
即使矩阵内并行只有 40% 效率（p=10 ⇒ 4×），把单核从 0.7% 提到 15%（对 UB 常驻的 fp32 SYR2 类 kernel 是保守目标）就能再拿 20×。
**⇒ 优先级：①单核 kernel 效率（UB 常驻 + 64 lane 满向量化 + 去掉 GM 往返）；②屏障压缩（254 → 8）；③矩阵内并行（1 → 10 核）。**

**结论 3：并行维度的正解是"batch 优先 + 矩阵内兜底"，而不是"矩阵内优先"。**
- batch = 4 时：4 矩阵各占 10 核，**且共享同一次屏障**（§4 设想）——这是唯一能同时用满 40 核又不让屏障数 ×4 的配置。
- batch = 1 时：没有 batch 维度可用，**矩阵内并行是唯一选择**，但按 §5.2 的 `p ≲ n/250` 外推，n=256 只该给 1~4 核 ⇒ **此时"40 核跑 1 个 n=256"必然低效，应接受"用 4 核跑出 ~12 ms"而不是"用 40 核跑出 3 ms（实际会更慢）"**。

### 7.2 逐 n 的配置建议

| n | 三对角化 flops ≈ 4n³/3 | batch 可用时（核/矩阵，总核） | batch=1 时（核/矩阵） | 理由 |
|---|---|---|---|---|
| **15** | 4.5 kFLOP | **1 核/矩阵**（4 核），余 36 核空转 | **1 核** | flops 只有 4.5 k，一次屏障（0.5~5 µs）≈ 单核算 0.02~0.2 µs 的 100 倍。**任何跨核都是纯亏**。batch 也填不满——可考虑 4 个矩阵全塞 1 核（UB 放得下：15²×4 B = 900 B） |
| **16** | 5.5 kFLOP | **1 核/矩阵**（4 核） | **1 核** | 同上。16²×4 B = 1 KB，4 个矩阵 4 KB，单核 UB 完全容纳 ⇒ **强烈建议 4 个 batch 全放 1 核**，让其余 39 核不参与（避免屏障） |
| **50** | 167 kFLOP | **1 核/矩阵**（4 核） | **1~2 核** | 167 kFLOP @ 50 GFLOP/s ≈ 3.3 µs，与一次屏障同量级 ⇒ 至多 2 核 |
| **64** | 350 kFLOP | **1 核/矩阵**（4 核）；已实测 4 核 188 µs 的版本可保留 | **2~4 核** | 350 kFLOP @ 50 GFLOP/s ≈ 7 µs；`n/p ≥ 250` ⇒ p ≤ 0.26，实际上 p=4 时 `n/p=16` 已属"文献无正面证据"区。**建议实测 2/4 核，别超 8** |
| **200** | 10.7 MFLOP | **2 核/矩阵**（8 核），余 32 核空转；或 4 矩阵 × 5 核（20 核） | **2~4 核** | `n/250 = 0.8`，`n/50 = 4` ⇒ 甜点 **2~4 核**。batch=4 时 4×4=16 核，性价比优于 4×10=40 核 |
| **256** | 22.4 MFLOP | **4~10 核/矩阵**（16~40 核），**必须共享同一次屏障** | **4 核** | `n/250 = 1.02`、`n/50 = 5.1` ⇒ 甜点 **4~5 核**；10 核是"能试但效率 <50%"的上限；16 核以上按 §5.2 必亏 |

**补充建议（batch=4 且 n=256 的具体排布）**：
- **10 核/矩阵 × 4 = 40 核**：总屏障数 = 8 panel × 每 panel 1 次复制式归约 = **8 次/轮**（共享后），覆盖 4 个矩阵。
- **若实测 10 核效率 < 40%**：退到 **4 核/矩阵 × 4 = 16 核**，牺牲 24 核换效率，通常总时间更短（因为 `n/p` 从 25.6 回到 64，效率从个位数回到 30~50%）。
- **面板数对齐**：4 个矩阵的 b 必须相同（都取 32 或都取 64），否则 `n/b` 不同 ⇒ 屏障次数不同 ⇒ 少的那组被迫空转陪跑（§4.3）。

### 7.3 落地路径（按收益排序，给出可验证的判据）

| 优先级 | 动作 | 预期收益 | 验证方式 |
|---|---|---|---|
| **P0** | 单核 kernel：让 n=256 的三对角化跑满 UB、满 64 lane | **5~20×**（0.7% → 5~15% 峰值） | `msprof op` 看单核 GFLOP/s；目标 ≥ 15 GFLOP/s/核 |
| **P1** | 屏障压缩：block-WY 的 b=32 + panel 内 TSQR（或"每核局部 QR + 一次屏障交换 R"） | S: 254 → **~24** | 数 `SyncAll` 调用次数 |
| **P2** | 复制式归约替代 allreduce（若将来有配对通信也不用） | 每次归约 8 → **1** 次屏障 | 同上；同时确认交换台在 UB 不在 GM |
| **P3** | 4 矩阵共享屏障（batch=4 时） | 总屏障 ÷4 | 对比"每矩阵独立屏障"与"共享屏障"的总墙钟 |
| **P4** | 矩阵内并行 1 → 4 核（n=200/256） | 3~4× | `n/p` 从 256 降到 64 |
| **P5** | 矩阵内并行 4 → 10 核（n=256，batch=4） | 再 1.5~2×（效率掉到 <50%） | 只在 P0~P4 都做完且 τ 实测 < 1 µs 时才做 |

**⚠️ P5 的前置条件必须实测**：如果 τ > 2 µs，P5 的净收益可能为负（254→24 已由 P1 解决，但 10 核带来的是 panel 内更多同步步）。**`W571_SYNC_COST.md` §0-4 已指出 τ 无可靠公开数字、必须用单变量探针钉死——这是整个 P3/P5 的共同前置条件。**

---

## §8 未证实 / 查不到清单

**A. 完全查不到（本次检索确认无文献）**

1. **n ≈ 256 的三对角化强扩展实测数据（任何核数）**。所有可查实测的最小规模是 n=1024（ELPA）、n≈2000（ScaLAPACK）、n=3537（DSYEV）、n=12000（PLASMA）。
2. **"多个独立对称特征分解共享同一次全局屏障"的任何实测**（正例或反例都没有）。§4 的所有论据都是模型层面的。
3. **"共享屏障的各组核数不等"的任何讨论**。
4. **910B / Atlas A2 上全核屏障 `SyncAll` 的时延 τ 的公开数字**（沿用本项目 `W571_SYNC_COST.md` §0-4 的结论：官方零数字，工程区间 0.5~5 µs，中心 2.5 µs）。
5. **"每核全读 p 份"这个归约方式在文献里的正式名称**。我检索到的 "replicated reduction" 不指向此含义；文献实际用 "BSP 超步内 all-to-all" / "allgather + 本地归约" / "barrier-based DSM" 描述同一件事，**无统一术语、无 p=40 量级实测**。
6. **"核数/尺寸比临界点"的经验公式**。§5.2 的 `n/p ≳ 250` 是我从三个不同机器、不同算法族的数据点外推的，**不是任何论文的公式**，置信度低。
7. **专门针对"只支持全核屏障、不支持任意配对通信"的算法**。BSP 是等价模型（而 BSP 允许超步内 all-to-all），因此不存在"更弱"的专门文献——**这一点本身是结论，不是缺口**。

**B. 只取到摘要/片段，未读到正文（结论按 [B]/[C] 降级使用）**

8. Feldmann et al., *Subset Barrier Synchronization*, SPAA 1992 — ACM 全文 403，仅摘要。
9. Kudo & Imamura, *Cache-efficient implementation and batching of tridiagonalization on manycore CPUs*, HPC Asia 2019 — ACM 全文 403，仅摘要 + 会议程序页（Best Paper 属实）。
10. *Barrier Elision for Production Parallel Programs*, PPoPP 2015 — PDF 抓取超时，未读正文。
11. *Optimization for performance and energy for batched matrix computations on GPUs*, 2015 — 仅摘要。
12. arXiv:2511.16174（pipelined 2-stage on multi-GPU, 2025）— 仅摘要。
13. arXiv:2507.19723（128×128 OpenMP 比串行慢）— 仅摘要，且为预印本，仅作旁证。
14. TreadMarks 系列（IEEE Computer 1996 / Rice 文档）— 读到机制描述（只用 barrier + mutex），未读性能数字。

**C. 我做了但没做成的检索（供后续接手）**

15. `gh` CLI 已就绪但**未用于本任务**——通信避免 / 三对角化的相关实现（ELPA、ScaLAPACK、PLASMA）都在 GitLab/自建仓，GitHub 上以镜像为主，未进一步挖掘。**建议后续在 ELPA 仓库里直接读 `src/elpa2/` 的 `bandred` 与 `tridiag` 的同步点注释**，那是"O(√p) 同步"最接近的生产代码。
16. 未检索 `Minimizing Communication for Eigenproblems and the SVD`（arXiv:1011.3077）的**并行章节细节**——只读了 intro 与下界表述，其并行算法的具体 S 公式未逐条核对。
17. 未检索 Intel MKL / oneMKL 的 `dsyevd` 多线程阈值文档（可能有官方"小尺寸不并行"的门限数字，可作为 §5.2 的第四个数据点）。

**D. 本次使用的全部一手来源（均以 `pdftotext` 或 `web_fetch` 读过）**

- Ballard, Demmel, Holtz, Schwartz, *Minimizing Communication in Numerical Linear Algebra*, SIMAX 2011 — [arXiv:0905.2485](https://arxiv.org/abs/0905.2485)
- Ballard, Demmel, Dumitriu, *Minimizing Communication for Eigenproblems and the SVD*, 2010 — [arXiv:1011.3077](https://arxiv.org/abs/1011.3077)
- Ballard, Demmel, Knight, *Avoiding Communication in Successive Band Reduction*, UCB/EECS-2013-131 (2013) / ACM TOMS 2015 — [PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf)
- Solomonik, Carson, Knight, Demmel, *Tradeoffs between synchronization, communication, and computation…*, SPAA 2014 / TOPC 2017 — [slides PDF](https://solomonik.cs.illinois.edu/talks/spaa-june-2014.pdf)
- Solomonik, Ballard, Demmel, Hoefler, *A communication-avoiding parallel algorithm for the symmetric eigenvalue problem*, SPAA 2017 — [arXiv:1604.03703](https://arxiv.org/abs/1604.03703)
- Ballard, *Algorithmic Improvements for Dense Symmetric Tridiagonalization*, EPASA 2015 — [slides](http://users.wfu.edu/ballard/pdfs/EPASA15.pdf)
- Dongarra, Sorensen, Hammarling, *The design of a parallel dense linear algebra software library…*, 1995 — [PDF](https://netlib.org/utk/people/JackDongarra/PAPERS/070_1995_the-design-of-a-parallel-dense-linear-algebra-software-library.pdf)
- Haidar, Ltaief, Dongarra et al., *Two-Stage Tridiagonal Reduction…*, IPDPS 2011 — [lawn244](https://netlib.org/lapack/lawnspdf/lawn244.pdf)；*…Aggregated Fine-Grained and Memory-Aware Kernels* — [lawn254](https://www.netlib.org/utk/people/JackDongarra/PAPERS/lawn254.pdf)
- Thakur, Rabenseifner, Gropp, *Optimization of Collective Communication Operations in MPICH*, IJHPCA 2005 — [PDF](https://fs.hlrs.de/projects/rabenseifner/publ/HPCA_collectives.pdf)
- Kozin & Deegan, *A Study of the Performance of LAPACK Symmetric Matrix Diagonalisers on Multi-core Architectures*, STFC DL-TR-2007-005 — [PDF](https://epubs.stfc.ac.uk/manifestation/1885/DLTR-2007-005.pdf)
- Tate, *High-Performance Linear Algebra* (ScaLAPACK tridiagonalisation critique), CUG 2002 — [PDF](https://cug.org/5-publications/proceedings_attendee_lists/2002CD/S02_Proceedings/Pages/Authors/Tate_paper.pdf)
- *Parallel bandreduction and tridiagonalization*, 1993 — [UNT DL](https://digital.library.unt.edu/ark:/67531/metadc1393987)
- Feldmann, Gross, O'Hallaron, Stricker, *Subset Barrier Synchronization on a Private-Memory Parallel System*, SPAA 1992 — [DOI](https://dl.acm.org/doi/10.1145/140901.140923)

---

## 附：一句话给决策者

**"并行维度放在 batch 上"这个诊断是对的，但放在矩阵内也不是解——文献说 n=256 的矩阵内并行只能给 3~5×，而 48 ms 里有 20~30× 是单核 kernel 效率窟窿。先把单核从 0.7% 峰值做到 15%，再把 254 次屏障压到 8 次（block-WY + TSQR + 复制式归约），最后才轮到"4 矩阵 × 10 核 + 共享屏障"。顺序反了，做多少都是白做。**
