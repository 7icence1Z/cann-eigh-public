# W571y_LIT_SMALLN_SOLVER_ENGINEERING —— 小 `n` 对称特征分解的**工程实现**文献检索（七问）

- **目标平台（固定上下文）**：Ascend 910B，40 个 AIV 向量核，fp32；榜面单位 = 1800 拍。
- **本次性质**：只读检索（不上板、不改 `work\` 下任何 kernel 源、不提交）。唯一写入路径 `D:\cann2026\ref\research\`。
- **纪律**：每条结论带 URL 与标签 `[官方]`（源码/官方文档逐字）/ `[实测]`（本项目实测）/ `[推导]`（我从已读材料推的）/ `[查不到]`。外部文献数字**只作源内比值**看，不换算成本项目单位。全文**不出现 ms/µs/ns**。

---

## §0 八行摘要

1. **小 `n` 工程实践里我们最该抄的一条** = **LAPACK 无分块三对角化 `DSYTD2` 的「每列 2 次标量归约、其余全是矢量 BLAS-2 更新」结构**：每列只做 **1 次 `DLARFG`（内含唯一一次 `DNRM2`，`tau` 由该范数解析给出，不需要第二次归约）+ 1 次 `DDOT`**，然后 `DSYMV`/`DAXPY`/`DSYR2` 全部是作用在尾块上的矢量运算 ⇒ 每列排空 **2 次**，而我们每列 **3 次**（`197/64 = 3.08`、`155/50 = 3.10`、`48/16 = 3.00`、`45/15 = 3.00`）。源码：[`dlarfg.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlarfg.f) + [`dsytd2.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsytd2.f)【官方源码，本次逐行读过】。—— **这是唯一一条既「不改算法族」又「能直接换算成排空次数」的公开做法。**
2. **三对角化「`O(1)` 同步」的公开做法** = **无**（论文：无）。Householder 一族里最省的是 **`O(n/b)` 次屏障的两阶段/逐带约简（SBR）**（[Ballard–Demmel–Knight, UCB/EECS-2013-131](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf)），而最现代的实现（**SLATE**）干脆把第二阶段**收回到单个进程**做（源码逐字：*"Currently, hb2st and sterf are run on a single node"*，[`heev.cc`](https://raw.githubusercontent.com/icl-utk-edu/slate/master/src/heev.cc)【官方源码】）。真正做到「每次扫描 `O(1)` 次全局同步」的只有 **Jacobi 一族**——**已被本项目否证**（`n=64` 单核慢 `1.28×`、fp32 正交性余量只剩 `1.05×`）。
3. **`n ≤ 16` 的专用做法** = **无**（论文：无）。产业界的 `n ≤ 32` 分支不是「更聪明的三对角化」，而是「**把三对角化整条删掉、改批量 Jacobi**」（cuSOLVER `syevjBatched`，[cuSOLVER 13.4 文档](https://docs.nvidia.com/cuda/cusolver/index.html)【官方文档，逐字："syevjBatched performs syevj on each matrix … packed in contiguous way"】）；而 LAPACK 在 `n ≤ 25` 时连分治都不进（`SMLSIZ = ILAENV(9) = 25`，[`ilaenv.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f)【官方源码】），直接 `DSTEQR` 纯标量迭代。
4. **`A`（固定/串行项）的学名** = **Hockney 双参数模型里的启动项 `t₀`**，等价可比的指标是**半性能长度 `n½ = t₀/t∞`**（[PARKBENCH/GBIS 描述](https://netlib.org/parkbench/gbis/html/descriptions/rinf1.html)【官方基准文档】；Hockney, *Performance parameters and benchmarking of supercomputers*, Parallel Computing 1991，[DOI](https://doi.org/10.1016/s0167-8191(05)80029-8)【B，仅摘要】）。我们的 `n½ = 111.3/0.00264 ≈ 4.22×10⁴` 指令，冠军 `n½′ = 58.4/0.00313 ≈ 1.87×10⁴`，**我们的半性能长度是冠军的 `2.26×`**【推导，用给定拟合值】。
5. **判决（结构性）**：三对角化「`n` 步串行」在文献里是**公认地板**，没有人消掉它——能消的是**每步的价格**。所以我们的 `1.2~1.3×` 只能从「每列 3 次排空 → 2 次 → 1 次」这条阶梯上拿，不能从「步数从 `n` 变 `O(1)`」上拿。
6. **判决（并行路线）**：`n = 64`/`batch = 4` 用 4 个核（10% 占用）。**文献里最能对上我们的一条源内比值**：BatchED 作者的仓库给了固定 `batch = 512` 下两组耗时——`512×4×4` 是 `0.012`、`512×32×32` 是 `0.36`（**README 没写单位，本文只取比值**）。即 **`n` 涨 8 倍，耗时只涨 `30×`**，而 `n³` 该涨 `512×` ⇒ **存在很强的非 `n³` 项（固定/串行项）**。同一份数字还给：`n=4` 时批量法比 `torch.svd` 快 `0.46/0.012 ≈ 38×`，`n=32` 时只快 `0.59/0.36 ≈ 1.64×`（DC 版 `0.59/0.22 ≈ 2.68×`）⇒ **批量的优势随 `n` 崩塌**（[BatchED README](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md)【官方作者仓库，逐字，本次读取】；论文 [arXiv 2207.04228](https://arxiv.org/abs/2207.04228)【A，摘要+引言已读】）。⇒ **把预算投到「单核串行链变短」，不要投到「更好的多核切分」。**
7. **判决（`n ≤ 16`）**：`n=15/16` 四格 `r = 1.61~1.71` 最差，但文献里**没有任何 `n ≤ 16` 专用工程做法**（除 `2×2`/`3×3` 闭式，[Eigen `computeDirect`](https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1SelfAdjointEigenSolver.html)、[Kopp 3×3](https://arxiv.org/abs/physics/0610206)）。这一格的差距只能靠「排空次数」解释：`45/15 = 3.00` 次/列，与 `n=64` 的 `3.08` 同构，但 `A` 在总时间里的占比按 `n` 变小而**变大** ⇒ `r` 更大。
8. **判决（`A` 的 `n^0.62`）**：`A ∝ n^0.620` 这种非整数指数**没有公开先例**（[查不到]）；但 `n½` 模型本身就允许「固定项随规模亚线性增长」（多个固定子项叠加）——文献里没有现成公式，别引用别人，引 Hockney 的 `n½` 定义即可【推导】。

---

## §1 七份库/框架的小 `n` 分支对照表

**列说明**：「切换点」= 该实现里真正按 `n` 改代码路径的门槛；「切成什么」= 换掉的算法/内核；「同步几次」= **若把这段代码搬到一台 40 核向量机上，每算完一个矩阵需要几次「设备级排空」**（这一列全部是 `[推导]`，文献里没有人这么计数——这正是本表的价值所在）。

| 库/框架 | 切换点（`n`） | 切成什么 | 同步几次（`[推导]`） | 依据 |
|---|---|---|---|---|
| **LAPACK `dsyev`** | `n < NX = 32` | `DSYTD2`（**无分块**）；`n ≥ 32` 走 `DSYTRD`（`NB = 32`） | 无分块路径 **`2` 次/列**（`DNRM2` + `DDOT`）；分块路径每列仍 ≥ `2` 次（`DLARFG` + `DGEMV` 内归约） | [`ilaenv.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f)：`ISPEC=1 SY/TRD → NB=32`、`ISPEC=3 → NX=32`（`ISPEC=3` 的语义逐字："the crossover point (in a block routine, for N less than this value, an unblocked routine should be used)"）【官方源码】 |
| **LAPACK 三对角阶段** | `n ≤ SMLSIZ = 25` | `DSTEQR`（隐式位移 QL/QR，纯标量） | 叶子内部 **`O(n)` 步、每步 2 个标量**，但**不跨核**⇒ 0 次设备级同步（单核内） | [`ilaenv.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f)：`ISPEC=9 → 25`（逐字："maximum size of the subproblems at the bottom of the computation tree in the divide-and-conquer algorithm"）【官方源码】 |
| **LAPACK 分治**（`DSTEDC`） | `n > 25` | `DLAED0`：`n1 = ⌈n/2⌉`、`n2 = ⌊n/2⌋`，切点做**秩 1 修改**后递归，再 `DLAED1` 归并 | `O(log(n/25))` 层归并，**每层 `O(1)`**（归并是 BLAS-3）；叶子间**完全独立**⇒ 可并行 | [`dlaed0.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed0.f)【官方源码，本次逐行读过】 |
| **cuSOLVER `syevjBatched`** | 无硬上界（官方文档没给 `n` 上限；`n ≤ 32` 是**性能拐点**不是 API 限制） | 每矩阵一次 Jacobi（`tau`/`tol` 参数化，批量紧排） | **`O(#sweeps)` ≈ `O(1)`~`O(log n)`**，不是 `O(n)` | [cuSOLVER 13.4 文档](https://docs.nvidia.com/cuda/cusolver/index.html)【官方文档，逐字】；`n ≤ 32` 为拐点的旁证：[tenferro-rs #1852](https://github.com/tensor4all/tenferro-rs/issues/1852)【B，2026 第三方 crate issue，标题即"`syevjBatched` n <= 32 guard is a performance knee, not a cuSOLVER limit"】 |
| **cuSOLVER `gesvdjBatched`** | **`n ≤ 32` 硬边界**（SVD，不是 `syev`） | 批量 Jacobi；超过 32 退回非批量 API | 同上 | [PyTorch #158444](https://github.com/pytorch/pytorch/issues/158444)【A，PyTorch 源码注释逐字："The m <= 32 && n <= 32 restrictions come from the limitations of the cusolver"】。**⚠️ 这就是那条红线的直接证据：把 SVD 的 32 串到 `syev` 上是错的。** |
| **MAGMA `magma_dsyevdx`** | **`n ≤ 128`** | **根本不上 GPU**：拷回主机直接调 LAPACK `DSYEVD` | `n ≤ 128` 时「同步」= 一次 D2H + 一次 H2D（**最贵的固定项**）；`n > 128` 走 `magma_dsytrd2_gpu` + `magma_dstedx` + `dormtr` | [`dsyevdx_gpu.cpp`](https://raw.githubusercontent.com/icl-utk-edu/magma/master/src/dsyevdx_gpu.cpp)【官方源码，逐字：`/* If matrix is very small, then just call LAPACK on CPU, no need for GPU */` … `if ( n <= 128 )` … `lapackf77_dsyevd`】 |
| **Eigen `SelfAdjointEigenSolver`** | **只有 `2×2`/`3×3`**（`computeDirect`） | `n ≥ 4` 一律：Householder 三对角化 → 隐式位移 QR（`tridiagonal_qr_step`）；**`n ≤ 32` 无专门分支** | 三对角化 **`O(n)` 次标量归约**（与 LAPACK 同构） | [Eigen 文档](https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1SelfAdjointEigenSolver.html) + 源码 [`SelfAdjointEigenSolver.h`](https://raw.githubusercontent.com/eigenteam/eigen-git-mirror/master/Eigen/src/Eigenvalues/SelfAdjointEigenSolver.h)【B：本仓库前次已逐行核查（见 `LIT_SMALLN_OPTIMAL.md` 第 345 行），本次未重读】 |
| **SLATE `heev`** | 无 `n` 门槛，但有**结构门槛** | 两阶段：`he2hb`（满→带）+ `hb2st`（带→三对角），**然后把带矩阵 gather 到 `rank 0`，`hb2st` 与 `stedc`/`sterf` 全在单进程跑**，最后 `unmtr_hb2st`/`unmtr_he2hb` 成批回乘 | 第二阶段 **`O(n)` 步全在单点**（等价于我们现在的结构）；省同步的是「回乘成批做」 | [`heev.cc`](https://raw.githubusercontent.com/icl-utk-edu/slate/master/src/heev.cc)【官方源码，逐字："Currently, gathers band matrix to rank 0"、"Currently, hb2st and sterf are run on a single node"】 |
| **PLASMA `plasma_dsyev`** | 无小 `n` 门槛 | 两阶段：「First stage: reduction to band tridiagonal form; Second stage: reduction from band to tridiagonal form」 | 同 SLATE 的量级 | [PLASMA doxygen `plasma_dsyev`](https://icl.utk.edu/projectsfiles/plasma/html/doxygen/group__double_gac7ea19b1441c1325f45c0f6a9cfd8a8a.html)【官方文档，逐字】 |
| **Spectra / LOBPCG / SLEPc** | **不适用** | 都是**迭代**求部分谱（Lanczos/Arnoldi/LOBPCG），不产全谱全向量 ⇒ 与「`n ≤ 64` 全特征分解」不是同一问题 | — | 【推导】；未逐行读源码，见 §9 第 3 条 |

**三条读数（这是 §1 真正的结论）：**

- **工业界的两种「小 `n` 策略」只有两种：①退回无分块（LAPACK `NX=32`）；②换算法族（cuSOLVER 批量 Jacobi）。** 没有第三种「更聪明的无同步 Householder」。
- **最强的反例是 MAGMA**：它对 `n ≤ 128` 干脆不上 GPU——极端但诚实的证据是「小 `n` 的并行收益小于搬运固定项」。
- **最像我们的反例是 SLATE**：2023 年的分布式实现，第二阶段仍然收回到**单个进程**跑，省下来的只有「回乘成批」。**这直接反驳了「三对角化的 `n` 步串行可以被消除」这个期待。**

---

## §2 「`O(1)` 同步三对角化」的公开做法清单

**先给结论：对「Householder 一族 + 单设备 + 要稠密 `V`」这个组合，公开文献里没有 `O(1)` 同步的做法。** 下面 7 条是逐族核对的清单，每条都给「同步次数 / 能否用于 `n ≤ 64` / 为什么不能直接抄」。

| # | 族 / 学名 | 论文（URL） | 同步次数（源内） | 能否用于 `n ≤ 64` | 为什么不能直接抄 |
|---|---|---|---|---|---|
| 1 | **逐带约简 SBR / bulge chasing**（successive band reduction） | [Ballard–Demmel–Knight, UCB/EECS-2013-131](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf)【A】；[Bischof–Sun, two-step band reduction, 1994](https://doi.org/10.1109/shpcc.1994.296622)【C，仅摘要】 | 每层 `O(n/b)` 次屏障；带→三对角是 `n` 次「扫」（每次扫 `b+1` 宽） | 能（`n=64`、`b=8` 时每层 8 次） | **两次「减半」不够还账**：带→三对角这一段的**串行深度是 `O(n·b)` 个小步**，屏障少 ≠ 关键路径短；而且 SLATE 的实测结构（`hb2st` 单节点）说明业界并不指望它的并行性 |
| 2 | **两阶段（`he2hb` + `hb2st`）** | [SLATE `heev.cc`](https://raw.githubusercontent.com/icl-utk-edu/slate/master/src/heev.cc)【官方源码】；[PLASMA doxygen](https://icl.utk.edu/projectsfiles/plasma/html/doxygen/group__double_gac7ea19b1441c1325f45c0f6a9cfd8a8a.html)【官方文档】 | 第二阶段被**收回到单点** ⇒ 等价于我们的 `n` 步串行 | 能跑，但**不省同步** | **这是本项目已否证的「分块/WY 三对角化」的直系**：`dlatrd.f` 每列仍一次 `DDOT` + 一次 `DLARFG`，减不了排空次数。**这是已被本项目否证的那族，不要投。** |
| 3 | **Parlett–Reid / Aasen / partitioned `L T Lᵀ`** | Rozložník, Shklarski, Toledo, *Partitioned triangular tridiagonalization*, ACM TOMS 37(4), 2011，[DOI](https://doi.org/10.1145/1916461.1916462) / [摘要](https://cris.tau.ac.il/en/publications/partitioned-triangular-tridiagonalization)【A，摘要逐字读过】；[Ballard 等, Communication-Avoiding Symmetric-Indefinite Factorization](https://www.osti.gov/servlets/purl/1237467)【B】 | 每步**选主元**⇒**严格 `n` 步顺序依赖**，比 Householder 更差 | 能算 `n ≤ 64`，但**同步次数不可能更低** | ① 它产的是 `PAPᵀ = LTLᵀ`，**不给稠密正交 `Q`**，我们还要再乘 `L`（额外 `O(n³)`）；② 选主元本身就是一次「读标量再决定」的回合 ⇒ 与我们想消掉的东西同构 |
| 4 | **twisted factorization** | Vömel & Slemons, *Twisted factorization of a banded matrix*, BIT 49(2):433–447, 2009，[DOI](https://doi.org/10.1007/s10543-009-0217-0) / [ETH 全文 PDF](https://research-collection.ethz.ch/handle/20.500.11850/88351)【A，摘要读过，正文未读】 | 两端各扫一次、在中途「扭曲列」会合 ⇒ **关键路径减半，不是 `O(1)`** | 概念上可用于任意 `n` | **它不是三对角化**：它是对**已经是三对角/带状**的矩阵做 `LDLᵀ` 分解（逆迭代 / MRRR 用）。**红线：MRRR 已被本项目否证**，而 twisted factorization 是 MRRR 的部件 ⇒ **不要投** |
| 5 | **通信避免（CA）分布式算法** | [Solomonik–Demmel–Hoefler, SPAA'17](https://spcl.inf.ethz.ch/Publications/.pdf/solomonik-commav-symm-eigenvalue.pdf)【A】；[Ballard–Demmel–Knight](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf)【A】 | 全流水线 `35~60` 次消息（`p` 个处理器），下界 `Ω(√p)` | **不能**：`p = 1`（我们一个矩阵一个核）时代价模型退化，`√p = 1` 给不出任何东西 | 它的「同步」是**处理器间消息**，我们的「同步」是**同一核内 UB↔标量寄存器的排空**——两者不是同一个量，**数字不可搬** |
| 6 | **Jacobi 一族（two-sided / one-sided / cyclic）** | 结构综述（作者未核实，只按题名引）：*An overview of parallel algorithms for the singular value and symmetric eigenvalue problems*, 1989，[DOI](https://doi.org/10.1016/0377-0427%2889%2990366-x)【C，仅命中题名+摘要片段，作者名未读到】；阵列实现：[Brent–Luk 1985 摘要](https://maths-people.anu.edu.au/~brent/pub084.html)【A，摘要逐字读过】 | **每 sweep `O(1)`**（循环 Jacobi 的旋转角度只依赖 3 个矩阵元素，**不需要任何归约**） | **这是唯一真正 `O(1)` 的族** | **已被本项目否证**：我方模型 `n=64` 单核慢 `1.28×`；fp32 正交性余量只剩 `1.05×`。**不要投。** |
| 7 | **unblocked but batched（`n−2` 步串行 + 每步用批量矩阵乘表达）** | [BatchED README](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md)【官方作者仓库，逐字，本次读取】+ [arXiv 2207.04228](https://arxiv.org/abs/2207.04228)（ECCV'22）【A，摘要+引言已读】 | **与我们同构：`n` 步串行**；它的「同步」发生在 batch 之外；README 逐字："performs the ED entirely via batched matrix-matrix multiplication, which processes all the matrices simultaneously" | 能跑 `dim<32`（QR 版）/ `dim<64`（DC 版） | **`batch = 1` 时它就是我们现在这套**：它是「用 batch 摊薄 `t₀`」，我们是 `batch = 1/3/4`，**摊不动**。价值只在「证明这条路是业界标准做法」，不在「给我们省同步」。**⚠️ 红线：它的加速比分母是「逐矩阵 launch 循环」，不能当 `t₀` 证据。** |

**§2 的净结论（写进判决）：** 我们能拿到的**唯一**同步台阶是 **「每列 3 → 2 → 1」**（§8 建议 A/B），不是「`n` → `O(1)`」。

---

## §3 `SMLSIZ` / `DLAED0` 的实际行为（含 `n = 64` 的递归节点数）

### 3.1 `SMLSIZ` 是什么、谁定的

- **`SMLSIZ = ILAENV(9, 'DLAED0'/'DSTEDC', …)`，默认值 `25`**。逐字：*"ISPEC = 9: maximum size of the subproblems at the bottom of the computation tree in the divide-and-conquer algorithm (used by xGELSD and xGESDD)"*，实现 `ILAENV = 25`（**无条件、无分支**）。来源：[`ilaenv.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f)【官方源码，本次逐行读过】。
- **它是「可以改」的旋钮**，`ilaenv.f` 头部逐字：*"Users are encouraged to modify this subroutine to set the tuning parameters for their particular machine using the option and problem size information in the arguments."*【同上】
- **除 `25` 之外，LAPACK 里没有任何关于 `SMLSIZ` 的「为什么是 25」的说明**——`[查不到]` 「`SMLSIZ=25` 的 rational」。文档里只有「usually 25」这种措辞（`dstedc.f` 逐字：*"if N is less than or equal to the minimum divide size, usually 25"*，[`dstedc.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dstedc.f)【官方源码】）。

### 3.2 `n ≤ SMLSIZ` 时走什么

**走 `DSTEQR`（隐式位移 QL/QR，纯标量旋转），不进分治。** 两条证据：

1. `dstedc.f` 有 `IF( N.LE.SMLSIZ ) THEN … DSTEQR … ELSE … DLAED0` 的分支；且 `LWORK` 说明逐字：*"if N is less than or equal to the minimum divide size, usually 25, then LWORK need only be max(1,2*(N-1))"*（即**不需要分治的 `O(N²)` 工作区**）【官方源码】。
2. `dlaed0.f` 内部的叶子也是 `DSTEQR`：`ICOMPQ=2` 时 `DSTEQR('I', M, D(START), E(START), Z(START,START), …)`；`ICOMPQ≠2` 时 `DSTERF(M, …)`（只要特征值）【官方源码】。

> **对我们的直接含义（`[实测]` 对齐）**：我们 kernel 里 `kSmlsiz = 25` + `kSmallALineMaxN = kSmallUbMaxN = 64`（`work\research\r1-invit1\op_kernel\linalg_eigh.cpp` L3014/L3342/L3629【静态计数】）已经**镜像了 LAPACK 的这条分支**。所以 §3 不是在建议换算法，而是在给「我们的结构 = LAPACK 的结构」这件事盖章 —— 也就是说，**我们和三对角化冠军的差距不在分治层，而在三对角化的每列价格**（§8）。

### 3.3 `DLAED0` 的划分逻辑（逐行核实）

`dlaed0.f` 里划分不是 `n1 = n/2` 这么写的，实际是**按「层」批量切**：

- 初始 `IWORK(1) = N`，`SUBPBS = 1`。
- `WHILE (IWORK(SUBPBS) > SMLSIZ)`：对 `J = 1..SUBPBS` 做
  - `IWORK(2*J)   = (IWORK(J)+1)/2`  ← **`n` 为奇数时，右半是 `⌈n/2⌉`**（大的那半拿 `2J` 槽）
  - `IWORK(2*J-1) =  IWORK(J)/2`      ← 左半 `⌊n/2⌋`
  - `SUBPBS = 2*SUBPBS`，`TLVLS = TLVLS + 1`
- 切点做**秩 1 修改**（`[推导]`：`D(cut) -= |E(cut)|`、`D(cut+1) -= |E(cut)|` 的经典做法；`dlaed1.f` 逐字给了等价形式 `T = Q(in) ( D(in) + RHO * Z*Zᵀ ) Qᵀ(in)`）⇒ **两个子问题完全独立、零通信**。
- 叶子：`DSTEQR`（要向量）或 `DSTERF`（只要值）。
- 归并：`ICOMPQ=2` 调 `DLAED1`（→ `DLAED2` 收缩 + `DLAED3` 解长期方程，见 3.4）；`ICOMPQ=1` 调 `DLAED7`；最后按 `INDXQ` 重排。
- **注意 `ICOMPQ=1` 的叶子会做 `DGEMM`**：`DLACPY` 出 `N×M` 的 `QSTORE` 段，再 `DGEMM('N','N', N, M, M, …)` 一次性把 `M` 个特征向量回乘到 `Z` 上——**这就是「成批回乘、不要一个旋转一个旋转地转」的官方写法**（`[官方]`）。

### 3.4 `DLAED1 / DLAED2 / DLAED3` 在小 `n` 上会不会退化

- `dlaed1.f` 逐字：三阶段 = **`DLAED2` 收缩（重特征值或 `Z` 有 0 就降一维）** → **`DLAED3` 里由 `DLAED4` 解长期方程（每根一次标量迭代）** → **直接算更新后的特征向量**（`Q(out) = Q(in)·V`，BLAS-3）【官方源码】。
- **`z` 向量极便宜**：`z` = `Q₁` 的最后一行 + `Q₂` 的第一行，两次 `DCOPY`（`dlaed1.f` 逐字 `Form the z-vector which consists of the last row of Q_1 and the first row of Q_2`）【官方源码】。
- **「退化」的真实形态是「`K` 变小」**：`DLAED3` 只对**收缩后**的 `K` 维做长期方程；`K = 0` 时整段跳过（`dlaed1.f` 里 `IF( K.NE.0 )`）⇒ **小 `n` 上归并不会变慢，反而经常近似免费**。但**根求解 `DLAED4` 是「每个根一次标量迭代」**⇒ 若照搬到向量机上，这就是一条 `O(n)` 长的**标量链**（`[推导]`）。好消息是**各根之间彼此独立**⇒ 可以整批一起迭代（向量化友好）——这一点文献里没写，是我们自己的机会（`[推导]`）。

### 3.5 五个 `n` 的实际递归节点数（`SMLSIZ = 25`，按 3.3 的规则逐格算）

| `n` | `TLVLS`（切分层数） | 叶子 | 叶子大小 | 归并次数（`DLAED1`） | 节点总数 |
|---|---|---|---|---|---|
| **15 / 16** | **0** | `DSTEQR(15/16)`，**不进 `DLAED0`** | — | **0** | 1 |
| **50** | **1** | **2** | **25, 25**（恰好卡在 `SMLSIZ` 上，不再切） | **1** | 3 |
| **64** | **2** | **4** | **16, 16, 16, 16** | **3**（2 + 1） | 7 |
| **200** | 3 | 8 | 25×8 | 7 | 15 |
| **256** | 4 | 16 | 16×16 | 15 | 31 |

**这张表最重要的两个读数（都可以直接进判决）：**

1. **`n = 50` 是 `SMLSIZ = 25` 的「完美卡点」**：正好 `2 × 25`，只有 **1 层归并**。我们的 `c5`/`c11`（`n=50`）与 `c2`/`c8`（`n=64`）在榜面上只差 `1.35×`（`145.95 / 108.08`），而 `n` 只差 `1.28×` —— **`tbest` 对 `n` 近似线性，这对「每列一次串行步」是强证据**（如果是 `n³` 主导，比值该是 `2.1×`）【推导，用给定 `tbest`】。
2. **`n = 15/16` 连分治都不进**：这意味着**我们和冠军在这一格都只有「无分块三对角化 + 纯标量 `DSTEQR`」**。`n ≤ 25` 的格子里，**没有任何「分治/归并」的优化空间**——只有「每列价格」。

---

## §4 非 GPU 架构上「减少同步次数」的公开案例

我们的结构是「标量读矢量结果 ⇒ 排空」。下面按「能对上几句」排序。

### 4.1 学名对照表（这是本节最实用的部分）

| 我们的说法 | 文献/学名 | 出处 | 代价模型 |
|---|---|---|---|
| 「把同步提到循环外」 | **software pipelining / modulo scheduling**（VLIW 时代的标准答案：**不是消掉依赖，是把依赖的延迟摊到多轮迭代上**） | Lam, *Software Pipelining: An Effective Scheduling Technique for VLIW Machines*, PLDI'88，[全文 PDF](https://suif.stanford.edu/papers/lam-sp.pdf)【A，原文可读】 | 依赖链长度不变，**吞吐**变成每 `II`（initiation interval）一轮 |
| 「用掩码选，避免标量提取」 | **if-conversion / predicated execution**（把控制依赖转成数据依赖，用 select 代替分支与「先去标量再回来」） | Allen, Kennedy, Porterfield, Warren, *Conversion of control dependence to data dependence*, POPL'83，[DOI](https://doi.org/10.1145/567067.567085)【B，未读原文】 | 一条 `select` ≈ 一条 ALU，**没有排空** |
| 「归约结果留在向量域」 | **reduce-to-all（all-reduce）而不是 reduce + broadcast**；在 GPU 上叫 warp-level all-reduce，代价是 `log₂(width)` 步 shuffle，**每步一次同步** | 【推导】：GPU 归约的标准形态（见 `[查不到]` 说明，§9 第 6 条） | `log₂(64) = 6` 步 vs 「1 次标量往返」——**谁便宜取决于架构，必须探针** |
| 「固定/串行项」 | **Hockney `t₀`**（启动项）与 **`n½ = t₀/t∞`**（半性能长度） | [PARKBENCH/GBIS](https://netlib.org/parkbench/gbis/html/descriptions/rinf1.html)【官方基准文档，逐字："the asymptotic performance, R-infinity (RINF), and the half-performance length, N-half (N1/2)"】 | 见 §6 |

### 4.2 有实测/结构性证据的案例

- **VLIW（Lam PLDI'88）**：这是唯一「和我们场景同构」的经典——VLIW 的循环里每一步都要等一个结果（功能单元延迟），**解法不是消同步，而是让下一轮先跑**。映射到我们：**`n` 步闭环不可能变短，但第 `k+1` 列的「与标量无关的那部分」（例如 `DSYMV` 预取、尾块更新的前半）可以和第 `k` 列的排空重叠**。这是「把 3 次排空压成 2 次**有效**」之外的第二种收益（`[推导]`）。
- **Sunway（众核 + 从核）**：`swSpTRSV`（PPoPP'18，[DOI](https://doi.org/10.1145/3178487.3178513)）的核心是**用从核间的硬件同步/行通信替代全局屏障**，把「每步一次全局同步」降成「每步一次点对点」。**它证明「换同步粒度」比「换算法」更现实**；但它依赖 Sunway 的 CPE 消息机制，**我们 910B 单核内没有对应机制**⇒ 只能借思想（**把「设备级排空」换成「核内矢量→矢量的往返」**），不能借实现（`[B]`，见本仓库 `LIT_PAR_TRIDIAG.md` 第 626 行同源引用）。
- **`[查不到]`「把同步从 `O(n)` 降到 `O(1)`」的 DSP/NPU/Cell SPE 实测案例**：我按 `reducing synchronization count DSP loop`、`hoist barrier out of loop safety condition`、`masked selection avoid scalar extraction`、`register-only reduction loop` 检索，**没有找到任何一篇给出「同步次数 `O(n) → O(1)`」并附实测的公开论文**。找到的全是「**单轮延迟隐藏**」（software pipelining）或「**同步粒度变细**」（点对点 vs 屏障）——两者都**不改同步次数**。这条结论本身很重要：**别指望文献里有现成的 `O(1)` 魔法**。

### 4.3 「hoist sync out of loop」的安全条件（文献里没有统一条款，这是我从三份材料拼的）

`[推导]`，但每条都能落到一个来源：

1. **归约结果只被用作「全局标量乘子」** ⇒ 可以换成 all-reduce / 掩码广播（if-conversion 条件，§4.1 第 2 行）。
2. **归约结果参与分支判断** ⇒ **不能**提到循环外（这是控制依赖，POPL'83 那篇的前提就是「先把控制依赖转成数据依赖」才允许重排）。
3. **归约结果写入全局/标量内存并被下一步读回** ⇒ 这才是产生排空的那一步；**如果读写可以在同一矢量寄存器组内完成，排空就消失**（Lam 的 `II` 论据）。
4. **跨迭代依赖是「真依赖」** ⇒ 只能**重叠**（software pipelining），**不能消除**。我们的 `n` 步闭环属于这一类。

---

## §5 `n ≤ 16` 的特殊做法

### 5.1 NVIDIA 在 `n ≤ 16` 到底用什么

**答：和 `n = 32` 用的是同一个东西——批量 Jacobi。** 证据链：

- cuSOLVER 的批量特征路径是 `syevjBatched`，官方文档逐字：*"syevjBatched performs syevj on each matrix. It requires that all matrices are of the same size n and are packed in contiguous way"*，**没有给出 `n` 上限**（[cuSOLVER 13.4 文档](https://docs.nvidia.com/cuda/cusolver/index.html)【官方文档】）。
- **`n ≤ 32` 是「性能拐点」，不是「API 限制」**：[tenferro-rs #1852](https://github.com/tensor4all/tenferro-rs/issues/1852)【B，2026】标题与正文都指出，把 32 当硬限制是误读，且 `cusolverDnXsyevBatched` 在 `n ≥ 32` 更快。
- **`32` 这个数字的真正来源是 SVD**：`gesvdjBatched` 的 `m,n ≤ 32`（[PyTorch #158444](https://github.com/pytorch/pytorch/issues/158444)【A，源码注释逐字】）。**⚠️ 红线：不要把 SVD 的边界串到 `syev` 上。**
- **`n ≤ 16` 有没有更专门的？没有。** `[查不到]` 任何 NVIDIA/MAGMA/cuSOLVER 的 `n ≤ 16` 专用内核、专用布局或闭式解。最接近的是学界批量 EVD 工作（BatchED），README 逐字：*"We implement a Pytorch-based batch-efficient ED solver for small and medium matrices (dim<32) … The core part of the algorithm is based on the QR iteration with Double Wilkinson shifts"*，并另有 *"a Divide-and-Conquer based batch-efficient ED solver for relatively larger matrices (dim<64)"*——**它的 `n = 4` 与 `n = 32` 用同一族算法，只是 QR 版 / DC 版之分**（[BatchED README](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md)【官方作者仓库，本次读取】）。**注意：README 没有说它用 Householder 三对角化**，所以「它怎么降三对角」我标 `[查不到]`（见 §9 第 10 条）。

### 5.2 `n = 16` 的 SIMD 友好布局（`4×4` / `8×2`？）

- **`[查不到]`** 「`16×16` 专用 SIMD 布局」的公开论文。检索 `16x16 eigen decomposition fast` / `small matrix eigenvalues SIMD register` / `n=16 symmetric eigenvalue analytic` / `tiny eigensolver GPU` / `batched 16x16 eigenvectors`，**没有命中任何一份给出 16 阶专用数据布局的工程文献**。
- **最接近的三条（都是「布局无关、只换作用范围」的技巧，不是布局技巧）**：
  1. **BatchED 的 QR 版与 DC 版在 `n=4`/`n=32` 上互有胜负，且 DC 在大 `n` 一侧赢**：README 给了固定 `batch = 512` 下的四组耗时 —— `512×4×4`：SVD `0.46` / QR `0.012` / DC `0.017`；`512×32×32`：SVD `0.59` / QR `0.36` / DC `0.22`（**README 未写单位，本文只取比值**）。⇒ **源内比值**：`n=4` 时 QR 比 DC 快 `0.017/0.012 ≈ 1.42×`；`n=32` 时 DC 反过来比 QR 快 `0.36/0.22 ≈ 1.64×`（[README](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md)【官方作者仓库】）。**读法：分治的交叉点在 `4 ~ 32` 之间，`n = 15/16` 正好落在这个「谁都不明显」的带里** ⇒ 对我们 `n=15/16` 四格，**没有任何一边有压倒性证据**。
  2. **`n` 涨 8 倍、耗时只涨 `30×`（`0.36/0.012`）而 `n³` 该涨 `512×`** ⇒ 同一份 README 数字本身就是「小 `n` 由非 `n³` 项主导」的**最硬的公开数值证据**（`[推导]`，比值取自源内）——**这比任何「`n ≤ 16` 专用做法」都更有用**。
  3. **Brent–Luk 的方形阵列**：`O(n²)` 个处理器、最近邻通信、时间 `O(n·S)`（`S` = sweep 数，通常 `< 10`）；[摘要逐字可读](https://maths-people.anu.edu.au/~brent/pub084.html)【A，摘要】。**注意：这是 Jacobi 族 ⇒ 已被否证，不要投。**

### 5.3 `n ≤ 16` 时「`O(n³)` 常量项主导」的公开分析

- **没有一份公开文献专门分析「`n ≤ 16` 的常量项主导」**（`[查不到]`）。**但 LAPACK 用两个门槛把这件事「用代码说了」**：
  - `NX = 32`（`SY/TRD`）：**`n < 32` 时「分块还不如不分块」**——这是 LAPACK 对「常量项主导」最硬的表态（[`ilaenv.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f)【官方源码】）。
  - `SMLSIZ = 25`：**`n ≤ 25` 时「分治还不如不分治」**——同样是对常量项的表态。
- **对我们的含义**：`n = 15/16` 已经**同时落在两个门槛之内**⇒ 文献层面「没有任何现成的更快分支可用」。`r = 1.61~1.71` 的差距**不来自算法选择，而来自每步价格与固定项**（见 §6、§8）。

### 5.4 闭式解只到 `3×3`

- Eigen 的 `computeDirect` 只覆盖 `2×2` / `3×3`（[Eigen 文档](https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1SelfAdjointEigenSolver.html)【官方文档，本仓库前次核查】）。
- `3×3` 的公认稳健闭式：Kopp, *Efficient numerical diagonalization of Hermitian 3×3 matrices*，[arXiv:physics/0610206](https://arxiv.org/abs/physics/0610206)【A，摘要逐字】。
- **`n = 4` 及以上没有可用的闭式解**（四次方程闭式在数值上不稳定）⇒ `[推导]`。**`n = 15/16` 没有解析解路线。**

---

## §6 `A`（固定/串行项）的学名与对策

### 6.1 学名：**Hockney 的启动项 `t₀`，等价指标 `n½`（半性能长度）**

- **定义**（官方基准文档逐字）：*"The performance of vector operations on a processor can be characterised by two parameters: the asymptotic performance, R-infinity (RINF), and the half-performance length, N-half (N1/2)."* —— [PARKBENCH / GBIS](https://netlib.org/parkbench/gbis/html/descriptions/rinf1.html)【官方基准文档】。
- **原始出处**：Hockney, *Performance parameters and benchmarking of supercomputers*, Parallel Computing 18(10), 1991，[DOI](https://doi.org/10.1016/s0167-8191(05)80029-8)【B，仅摘要】；书：Hockney & Jesshope, *Parallel Computers 2*, 1988（无 URL，`[查不到]` 开放全文）。
- **为什么这个学名最贴我们**：Hockney 模型的拟合形式就是 **`t = t₀ + n·t∞`**，其中 `t₀` **与「运算量」无关、只与「启动/串行」有关**——这正是我们拟合出的 `A`。**`n½ = t₀/t∞` 的单位是「元素个数」，可以直接和「指令条数」对齐**：我们的 `n½ ≈ 4.22×10⁴` 指令、冠军 `n½′ ≈ 1.87×10⁴` 指令（用给定 `A`、`s` 算，`[推导]`）。
- **工程实现里的同义词**（同义但定义更松）：`fixed overhead`（固定开销）、`per-matrix setup`（每矩阵装配）、`prologue/epilogue`（进/出内核的壳）、`launch/setup tax`（启动税）。**若要在文档里只说一个词：`t₀`。**

### 6.2 公开对策与量级

| 对策 | 文献依据 | 量级（源内） | 对我们可用性 |
|---|---|---|---|
| **整段改到别的引擎** | MAGMA：`n ≤ 128` 直接调 CPU LAPACK（[`dsyevdx_gpu.cpp`](https://raw.githubusercontent.com/icl-utk-edu/magma/master/src/dsyevdx_gpu.cpp)【官方源码】） | 「固定项」被换成「一次搬运」 | **不可用**（我们只有一个设备） |
| **把串行部分收回到单点、只把成批部分并行** | SLATE：`hb2st`/`sterf` 单进程（[`heev.cc`](https://raw.githubusercontent.com/icl-utk-edu/slate/master/src/heev.cc)【官方源码】） | 省掉的是「跨节点同步」，**不是 `t₀` 本身** | 思路可用：**把「每矩阵固定项」压到单核的 1 次进/出** |
| **用 batch 摊薄 `t₀`** | BatchED README：`512×4×4` 用 `0.012`、`512×32×32` 用 `0.36`（**源内比值 `30×`，而 `n³` 该是 `512×`**）⇒ 固定项被 `batch` 摊薄【[README](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md) 官方作者仓库】 | `t₀` 被 `batch` 除 | **`batch = 1~4` 摊不动**（红线：不许拿批量 API 的加速比当 `t₀` 的证据） |
| **成批回乘（把 `O(n)` 次小旋转换成 1 次 GEMM）** | LAPACK `ICOMPQ=1` 叶子：`DLACPY` + `DGEMM`（[`dlaed0.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed0.f)【官方源码】）；SLATE `unmtr_hb2st`/`unmtr_he2hb` 成批回乘【同上】 | 每次回乘 1 次同步 | **可用**：这是「压 `A`」最直接的一条 |
| **把「每列一次的标量往返」换成「每列零次」** | if-conversion / all-reduce（§4.1） | 每列省 1 次排空 | **可用但需探针**（§9 第 2 条） |

### 6.3 「`A ∝ n^0.62` 这种非整数指数」有先例吗

- **`[查不到]`**。我按 `setup cost scaling non-integer exponent` / `fixed overhead batched linear algebra` 等检索，**没有任何公开文献给出「固定项随 `n` 以非整数指数增长」的拟合**。
- **能站得住的解释（`[推导]`）**：`A` 不是一个物理量，而是**若干个固定子项的叠加**（`t₀ = t_launch + t_prologue + k·t_perSync(n)`），其中 `t_perSync(n)` 本身随 `n` 缓变（例如每列排空的次数 `3n` 被摊进「每矩阵固定段」时就会造出亚线性幂）。**报告时用「`A` = 多个固定子项之和」，不要引用任何「`n^0.62` 定律」。**

---

## §7 「`batch` 太小 ⇒ 并行度不足」的公开判据 + `n=64`/`batch=4` 的效率区间

### 7.1 公开判据（能找到的三条，按可用性排序）

1. **「批量优势随 `n` 崩塌」判据（最有用，且是我唯一拿到的**成对**数字）**：BatchED README 在**固定 `batch = 512`** 下给的四组耗时（**未写单位，只取比值**）：`n=4` 时批量法 `0.012` vs `torch.svd` `0.46`（`≈38×`）；`n=32` 时 `0.36` vs `0.59`（`≈1.64×`）、DC 版 `0.22` vs `0.59`（`≈2.68×`）。**读法**：在同一个 `batch` 下，`n` 从 4 到 32，批量带来的优势从 `38×` 掉到 `1.6~2.7×` ⇒ **要维持批量优势必须继续加 `batch`；`batch` 不够时，`n` 越大越吃亏**。我们 `n = 50/64` 且 `batch = 4` ⇒ **批量这条路对我们是关着的**（[README](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md)【官方作者仓库，本次读取】）。
2. **「`n` 涨 8 倍、耗时只涨 30 倍」判据**：同上数字，`0.36/0.012 = 30`，而 `n³` 是 `512×` ⇒ **固定/串行项占了绝大部分**。**这条直接支持「我们的问题就是 `t₀` 问题」**（`[推导]`，比值取自源内）。
3. **「每个矩阵占 1 个工作单元 ⇒ 填满需要 `batch ≥ 单元数`」判据**（`[推导]`，无公开论文直接写）：我们是 **40 核 / `batch = 4` ⇒ 每矩阵 10 核**——**从「并行度」角度看我们是「过度切分」而不是「并行不足」**（4 个矩阵已铺到 4 个核，剩余 36 核空转）。**这才是真实矛盾：不是 `batch` 太小，是 `n` 太小、一个矩阵撑不满一个核。**

> **⚠️ 一条我必须撤回的说法**：我原本想引用「批量方法耗时对 `batch` 近似平坦、SVD 随 `batch` 线性增长」这句话，**但我这次只读到论文的摘要+引言+参考文献，正文（含该句所在段落）被工具截断，未能逐字核对** ⇒ 该句我标 `[查不到]`，不写进结论（见 §9 第 11 条）。上面第 1、2 条用的是**作者仓库里的四组数字**，可逐字复核。

### 7.2 `n = 64`/`batch = 4` 的效率区间（文献里有吗）

- **`[查不到]`** 任何公开文献报告「`n = 64`、`batch = 4` 的 batched eigensolver 达到峰值 `X%`」。原因很直接：**这个规模的 `flops` 总量本身小于一次内核启动的量级**，所以没有人把它当「效率」问题报（`[推导]`）。
- **能给的源内比值（不换算）**：
  - 我们的 `tbest = 145.95` 榜面单位，只要求 40 核峰值的 **`2.05%`**【`[实测]`，本项目自算】。
  - 作为对照，BatchED 报的是**加速比**（相对 `torch.svd`）而非峰值占比，且它的 `batch` 固定取 `512`（[README 日志](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md) / [原文 Fig.1 说明](https://arxiv.org/abs/2207.04228)）——**它的分母是「逐矩阵 launch 循环」，不是我们的单核串行链**（**红线：不许把它当 `t₀` 证据**）。
- **判决**：`2.05%` 这个数字**不是「我们写得差」的证据**，而是「`batch = 4` 的固有形态」。**提分只能靠缩短单核串行链，不能靠提高并行占用**——这一点和第 7.1 的第 3 条互相印证。

---

## §8 可执行建议（最重要）

> **对齐声明**：以下 5 条**全部在「Householder 三对角化 + 标量 QL/DC」这一族内部**，不碰已被否证的四族（`dqds` / Jacobi / MRRR / 分块-WY 三对角化），也不碰「`n=32` 是 `syev` 上限」这条错读。

### 建议 A（最高优先）：把「每列 3 次排空」降到「每列 2 次」——抄 `DLARFG` 的单范数解析 `tau`

- **文献依据**：
  - [`dlarfg.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlarfg.f)【官方源码，逐行读过】：`XNORM = DNRM2(N-1, X, INCX)` → `BETA = -SIGN(DLAPY2(ALPHA,XNORM), ALPHA)` → **`TAU = (BETA-ALPHA)/BETA`**。**`tau` 是 `XNORM` 的解析函数，不需要第二次归约去算 `vᵀv`。**
  - [`dsytd2.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsytd2.f)【官方源码，逐行读过】：每列 = `DLARFG`（1 次 `DNRM2`）+ `DSYMV`（纯矢量）+ `DDOT`（第 2 次归约）+ `DAXPY` + `DSYR2`（纯矢量）⇒ **恰好 2 次标量归约/列**。
- **预计减少什么**：排空对数 **`3n → 2n`**：
  - `n = 64`：`197 → ~128`（`-35%`）
  - `n = 50`：`155 → ~100`（`-35%`）
  - `n = 16`：`48 → ~32`
  - `n = 15`：`45 → ~30`
  - `[推导]`，按 `197 ≈ 3n+5`、`155 ≈ 3n+5`、`48 = 3n`、`45 = 3n` 展开。
- **与已知约束是否冲突**：**不冲突**。① 不改算法族（还是 Householder）；② 数值上 `tau` 的算法**与 LAPACK 完全一致**（不是「近似」）；③ 需要先做**一次静态核对**：确认我们那 3 次排空里**确实有 2 次是在分别算 `‖x‖` 和 `vᵀv`**（若第 3 次其实是「`DSYMV` 结果的某个标量」则本条收益为 0，见 §9 第 1 条）。
- **风险**：`[推导]` 若我们的 Householder 用的是 `v(1)=1` 归一化且 `tau` 由 `2/‖v‖²` 现算，则「`‖x‖` + `‖v‖`」确实是两次独立归约 ⇒ 本条成立且收益最大。

### 建议 B：把第 2 次归约（`DDOT`）的结果**留在矢量域**，不落标量

- **文献依据**：if-conversion / predicated execution（[POPL'83](https://doi.org/10.1145/567067.567085)【B】）；software pipelining 的「延迟摊薄」论据（[Lam, PLDI'88](https://suif.stanford.edu/papers/lam-sp.pdf)【A】）；LAPACK 侧的证据是 `DSYTD2` 里 `DDOT` 的结果**只被用作 `DAXPY` 的乘子**（`ALPHA = -HALF*TAUI*DDOT(...)`，然后 `DAXPY(N-I, ALPHA, v, 1, w, 1)`）——**它从不用来分支**⇒ 满足 §4.3 的第 1 条安全条件【`[官方]` 源码逐字】。
- **预计减少什么**：再砍掉 **`n` 次**排空（`n=64: 128 → 64`；`n=50: 100 → 50`；`n=16: 32 → 16`；`n=15: 30 → 15`）。**与建议 A 叠加后是 `197 → 64`（`-67%`）**【推导】。
- **与已知约束是否冲突**：**不冲突**（不换算法）。**但有一个未证实前提**：需要确认 910B 上「归约结果能否以「全 lane 复制」的矢量形式留在 UB，而不必走标量寄存器」——`[查不到]` 官方文档明确说这一点，**必须先做探针**（本项目已有 `W571y_SYNC_PROBE` / `W571y_ALLREDUCE` 线）。
- **风险**：若 all-reduce 的代价是 `log₂(64)=6` 步 shuffle + 每步同步，则「6 次轻同步」可能比「1 次重排空」更贵 ⇒ **必须 A/B 测，不要直接全量改。**

### 建议 C：把「特征向量回乘」从「逐旋转」改成「成批 `DGEMM`」

- **文献依据**：LAPACK `DLAED0` 的 `ICOMPQ=1` 叶子：`DLACPY` + `DGEMM('N','N', N, M, M, …)`（[`dlaed0.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed0.f)【官方源码逐字】）；`DSTEDC` 叶子同样 `DLACPY` + `DGEMM`（[`dstedc.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dstedc.f)【官方源码逐字】）；SLATE 把它做成 `unmtr_hb2st` + `unmtr_he2hb` 两段成批回乘（[`heev.cc`](https://raw.githubusercontent.com/icl-utk-edu/slate/master/src/heev.cc)【官方源码】）。
- **预计减少什么**：把叶子里 `M` 次小旋转（`M` 次标量往返）压成 **1 次 GEMM**（1 次同步）。`n = 50` 时有 2 个 `25` 的叶子、`n = 64` 时有 4 个 `16` 的叶子 ⇒ **省 `2×(25-1)` 与 `4×(16-1)` 次量级的标量往返**（若我们当前是逐旋转回乘）。
- **与已知约束是否冲突**：**不冲突**（这是 LAPACK 自己的写法，且**恰好是「分块/WY 三对角化」的反面**——WY 是在**降约简**里分块（已被否证），这里是在**回乘**里分块（被 LAPACK/SLATE 双重背书））。**要在文档里把这两件事分开写，别被红线的语义连坐。**
- **风险**：需要一次 `n×M×M` 的额外 workspace 与一次 `DLACPY`；`n = 15/16` 时 `M = 16`，GEMM 太小，可能不如直接展开（`[推导]`）。

### 建议 D：`SMLSIZ` 是**官方认可的调参旋钮**——但它是「三对角之后」的旋钮，不是三对角化的旋钮

- **文献依据**：[`ilaenv.f`](https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f)【官方源码逐字】：*"Users are encouraged to modify this subroutine to set the tuning parameters for their particular machine"*，而 `SMLSIZ` 就是 `ISPEC = 9`。
- **预测**：按 §3.5 的表，`n = 50` 在 `SMLSIZ = 25` 时是「2 叶 + 1 归并」，把 `SMLSIZ` 调小（如 `12`）会变成「4 叶 + 3 归并」——**叶子内串行长度减半，归并层数翻倍**。净收益**取决于「叶子内每步价格」与「归并每层次数」的比**，必须试。
- **与已知约束是否冲突**：**不冲突，但已被探索过**（项目里 `w441` 已试 `kSmlsiz = 8/20/32`）。**本条的价值只是「文献确认它是自由参数」，不要重复劳动。**
- **⚠️ 关键判断**：**我们的 197 次排空全部在三对角化相、不在 QL 相**【`[实测]`】⇒ **D 对八小格的直接贡献应当接近 0。列在这里是为了防止有人误把「分治调参」当成主攻方向。**

### 建议 E（负向建议，省预算用）：不要投入「多核切分三对角化」

- **文献依据**：SLATE 把第二阶段收回到单进程（[源码](https://raw.githubusercontent.com/icl-utk-edu/slate/master/src/heev.cc)）；MAGMA 对 `n ≤ 128` 直接不上 GPU（[源码](https://raw.githubusercontent.com/icl-utk-edu/magma/master/src/dsyevdx_gpu.cpp)）；LAPACK 在 `n ≤ 25` 连分治都不进（§3.2）；BatchED 的批量优势在 `n` 从 4 到 32 时从 `38×` 掉到 `1.6~2.7×`（[README](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md)）；我们 `batch = 4` 已铺 4 核、剩 36 核空转【`[实测]`】。
- **结论**：`n ≤ 64` 上「把一条 `n` 步串行链切到 `k` 个核」的净收益 ≈ `1/k` 的理论上限，但要多付 `k-1` 倍的跨核同步，而文献里**没有任何一份在 `n ≤ 64` 上做成过**。**把这份预算全部投到 A/B/C。**

---

## §9 未证实清单（按「若搞错会损失多少分」排序）

| # | 未证实的事 | 若搞错会损失什么 | 我查到哪一步 | 建议怎么证 |
|---|---|---|---|---|
| 1 | **我们「每列 3 次排空」的构成**：到底是「`‖x‖` + `vᵀv` + 1 次别的」还是「3 次都是真 UB→标量」 | **直接把建议 A 的 `-35%` 归零**；若第 3 次是 `DSYMV` 相关的标量，砍法完全不同 | `[实测]` 只有总数（`197/155/48/45`）与「都在三对角化相」；**没有任何一次逐点的归约位置清单** | 在 kernel 里对每个 `SetFlag/WaitFlag` 打点、打印所在的循环变量 `i` 与该步的算子名；或用 host-sim 静态扫（本项目已有 hostsim 技能线） |
| 2 | **910B 上「归约结果能否留在矢量域（all-reduce）」** | 建议 B 的 `-33%` 归零，且可能**变慢**（6 步 shuffle vs 1 次排空） | `[查不到]` 官方文档点名；本仓库有 `W571y_ALLREDUCE` / `W571y_SYNC_PROBE` 线但**未在本次检索范围内** | 一个最小内核：`ReduceSum` → 全 lane 复制 → 乘矢量，与「`ReduceSum` → `GetValue` → `Duplicate`」对比测；用榜面单位 |
| 3 | **`n ≤ 16` 是否存在我们没找到的专用工程做法** | `n=15/16` 四格 `r = 1.61~1.71`（占总榜面权重大），若真有专用做法而错过，是**本轮最大的单点损失** | 我检索了 `16x16 eigen decomposition fast` / `small matrix eigenvalues SIMD register` / `n=16 symmetric eigenvalue analytic` / `tiny eigensolver GPU` / `batched 16x16 eigenvectors` 五组词，**零命中**；最接近的是 BatchED 的 QR/DC 双版本（`dim<32`/`dim<64`）与 Brent–Luk 阵列（后者是 Jacobi，已否证） | 换关键词再打一轮：建议改查「Warp-level eigensolver」「persistent kernel small EVD」「register-blocked symmetric eigen」；或直接查 ESSL/MKL 的 `?syev` 小 `n` 分支文档 |
| 4 | **`batch = 1~4` 上 batched eigensolver 的峰值占比数据** | 只影响 §7 的论证强度，**不影响任何行动**（因为行动由 §8 A/B/C 决定） | `[查不到]`；文献一律给加速比，**没有一份给「`batch = 1~4` 的峰值占比」** | 不必再查；改为引用我们自己的 `2.05%`【`[实测]`】 |
| 5 | **`A ∝ n^0.62` 的公开先例** | **不影响行动**（§6.3 已给出自洽解释） | `[查不到]` | 不必再查 |
| 6 | **`twisted factorization` 是否有「用于三对角化」而非「用于三对角求解」的变体** | 若真有，是本轮唯一一条「`O(n)`→更快」的候选（但要和 MRRR 红线切割清楚） | 我读到的两处（BIT 2009 摘要、Springer 摘要）都明确是**带状矩阵的 `LDLᵀ` 分解 + 逆迭代/MRRR**；**没有找到任何「twisted tridiagonalization」的论文** | 若要查，用 `twisted factorization tridiagonalization` 的精确短语在 Google Scholar / dblp 上打；**但注意 MRRR 已被否证，这条大概率白干** |
| 7 | **DSP/VLIW/NPU/Cell SPE 上「同步 `O(n)`→`O(1)`」的实测案例** | 若真有，是本轮第二大的杠杆（但 §4.2 的三组检索词全部零命中，我倾向于「不存在」） | `[查不到]`；找到的全是「延迟隐藏」或「同步粒度变细」 | 若要查，改用 `barrier elimination` / `synchronization removal compiler` / `phase folding` 这三个编译器术语 |
| 8 | **`cuSOLVER syevjBatched` 的线程映射（是否 1 warp/matrix）与 `max_sweeps` 默认值** | 只影响 §1/§5 的描述精度，**不影响行动**（我们的 `batch = 1~4` 用不上批量） | `[查不到]` 官方文档明确语句；我只有「`syevjBatched` = 逐矩阵 `syevj`、紧排、无 `n` 上限」这三条逐字 | 若真要，读 `cusolverDn.h` 的 doxygen 注释或 PyTorch `BatchLinearAlgebraLib.cpp` 的调用点 |
| 9 | **Spectra / LOBPCG / SLEPc 是否有我们没想到的小 `n` 分支** | 极小（它们只求部分谱） | 只按定位判断（迭代法求部分谱），**未逐行读源码** | 不值得查 |
| 10 | **BatchED 的三对角化阶段用的是哪一族**（README 只说了 "QR iteration with Double Wilkinson shifts" 和 "DC"，**没说怎么降到三对角**） | 若它其实是「批量 Jacobi」则 §2 第 7 行要重写；若它是「批量 Householder」则坐实「业界也走 `n` 步串行」 | `[查不到]`：论文正文被工具截断；README 未提；`utils_ed.py` 未读 | 读 [`utils_ed.py`](https://raw.githubusercontent.com/KingJamesSong/BatchED/main/utils_ed.py) 的前 100 行即可判定 |
| 11 | **BatchED 正文里「耗时 vs batch」的原话**（我曾在草稿里引「耗时对 batch 只有轻微变化」，**未能逐字核对，已从结论中撤回**） | 不影响行动（§7 已改用 README 的可复核数字） | 只读到摘要+引言+文献表；正文段落被截断 | 读 [`BatchED` 的 `BatchEfficient_ED.pdf`](https://github.com/KingJamesSong/BatchED/blob/main/BatchEfficient_ED.pdf) 的实验节 |

---

## 附录 A 来源总表

| # | 来源 | 类型 | 关键点 | URL |
|---|---|---|---|---|
| 1 | LAPACK `dlarfg.f` | `[官方]` 源码，本次逐行 | 单次 `DNRM2` + 解析 `tau` | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlarfg.f |
| 2 | LAPACK `dsytd2.f` | `[官方]` 源码，本次逐行 | 无分块三对角化 = **2 次归约/列** | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsytd2.f |
| 3 | LAPACK `ilaenv.f` | `[官方]` 源码，本次逐行 | `NB=32`、`NX=32`（`SY/TRD`）、`SMLSIZ=25`、「鼓励用户改」 | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f |
| 4 | LAPACK `dlaed0.f` | `[官方]` 源码，本次逐行 | 分层切分 + 秩 1 切点 + `DSTEQR` 叶 + `DGEMM` 回乘 | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed0.f |
| 5 | LAPACK `dstedc.f` | `[官方]` 源码，本次逐行 | `N ≤ SMLSIZ` 走 `DSTEQR`；叶 `DGEMM` | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dstedc.f |
| 6 | LAPACK `dlaed1.f` | `[官方]` 源码，本次逐行 | `DLAED2`→`DLAED3`，`T = Q(D+ρzzᵀ)Qᵀ` | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed1.f |
| 7 | MAGMA `dsyevdx_gpu.cpp` | `[官方]` 源码，本次读取 | **`n ≤ 128` 走 CPU LAPACK** | https://raw.githubusercontent.com/icl-utk-edu/magma/master/src/dsyevdx_gpu.cpp |
| 8 | SLATE `heev.cc` | `[官方]` 源码，本次读取 | 两阶段 + **带 gather 到 `rank 0`、`hb2st`/`sterf` 单进程** | https://raw.githubusercontent.com/icl-utk-edu/slate/master/src/heev.cc |
| 9 | PLASMA `plasma_dsyev` doxygen | `[官方]` 文档 | 两阶段（带→三对角） | https://icl.utk.edu/projectsfiles/plasma/html/doxygen/group__double_gac7ea19b1441c1325f45c0f6a9cfd8a8a.html |
| 10 | cuSOLVER 13.4 文档 | `[官方]` 文档，逐字 | `syevjBatched` = 逐矩阵 `syevj`、紧排、**无 `n` 上限** | https://docs.nvidia.com/cuda/cusolver/index.html |
| 11 | PyTorch #158444 | `[A]` 源码注释 | **SVD** 的 `m,n ≤ 32` 限制来源 | https://github.com/pytorch/pytorch/issues/158444 |
| 12 | tenferro-rs #1852 | `[B]` 2026 issue | `syevjBatched` 的 `n ≤ 32` 是**性能拐点**不是 API 限制 | https://github.com/tensor4all/tenferro-rs/issues/1852 |
| 13 | BatchED（README + 论文） | `[官方作者仓库]`（本次读取）+ `[A]` 摘要 | README 逐字给出的四组耗时；`dim<32` QR 版 / `dim<64` DC 版 | https://raw.githubusercontent.com/KingJamesSong/BatchED/main/README.md （论文 https://arxiv.org/abs/2207.04228） |
| 14 | Ballard–Demmel–Knight, SBR | `[A]` | 逐带约简的消息数，`O(n/b)` | https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/Archive/EECS-2013-131.pdf |
| 15 | Solomonik–Demmel–Hoefler, SPAA'17 | `[A]` | CA 分布式全流水线 35~60 次消息 | https://spcl.inf.ethz.ch/Publications/.pdf/solomonik-commav-symm-eigenvalue.pdf |
| 16 | Rozložník–Shklarski–Toledo, TOMS 2011 | `[A]` 摘要 | 分区 `LTLᵀ`（Parlett–Reid/Aasen 系） | https://doi.org/10.1145/1916461.1916462 |
| 17 | Vömel–Slemons, BIT 2009 | `[A]` 摘要 | twisted factorization（**求解用，非三对角化**） | https://doi.org/10.1007/s10543-009-0217-0 |
| 18 | Lam, PLDI'88 | `[A]` 全文可读 | software pipelining = **延迟摊薄不是消同步** | https://suif.stanford.edu/papers/lam-sp.pdf |
| 19 | Allen 等, POPL'83 | `[B]` 未读原文 | if-conversion / predication 学名 | https://doi.org/10.1145/567067.567085 |
| 20 | PARKBENCH/GBIS `RINF`/`N1/2` | `[官方]` 基准文档 | **半性能长度 `n½`** 定义 | https://netlib.org/parkbench/gbis/html/descriptions/rinf1.html |
| 21 | Hockney, Parallel Computing 1991 | `[B]` 仅摘要 | Hockney 双参数模型原始文献 | https://doi.org/10.1016/s0167-8191(05)80029-8 |
| 22 | Brent–Luk 1985 摘要页 | `[A]` 摘要 | Jacobi 阵列 `O(n·S)`（**已否证族**） | https://maths-people.anu.edu.au/~brent/pub084.html |
| 23 | Kopp, arXiv physics/0610206 | `[A]` 摘要 | `3×3` 闭式对角化 | https://arxiv.org/abs/physics/0610206 |
| 24 | Eigen `SelfAdjointEigenSolver` | `[B]` 文档 + 前次源码核查 | 只有 `2×2`/`3×3` 闭式，`n ≤ 32` 无分支 | https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1SelfAdjointEigenSolver.html |
| 25 | swSpTRSV, PPoPP'18 | `[B]` 见本仓库 `LIT_PAR_TRIDIAG.md` | Sunway 从核同步粒度（结构性类比） | https://doi.org/10.1145/3178487.3178513 |

---

### 附：本次检索的「负结果」清单（同样是情报）

按题目给的检索词逐一打过，**以下组合零命中**（都在 §9 里记了）：`cuSOLVER syevjBatched implementation warps per matrix` / `Eigen SelfAdjointEigenSolver small n algorithm`（只回到文档，没有实现笔记）/ `pipelined tridiagonalization bulk synchronous` / `tridiagonalization O(1) messages` / `SMLSIZ 25 rationale` / `reducing synchronization count DSP loop` / `hoist barrier out of loop safety condition` / `masked selection avoid scalar extraction` / `register-only reduction loop` / `16x16 eigen decomposition fast` / `small matrix eigenvalues SIMD register` / `n=16 symmetric eigenvalue analytic` / `tiny eigensolver GPU` / `batched 16x16 eigenvectors` / `setup cost scaling non-integer exponent` / `minimum batch to fill GPU` / `small batch underutilization linear algebra`。

**这不是检索失败，这是文献现状：`n ≤ 64` 的对称特征分解，工程界只做了「小 `n` 就退化成无分块」和「上批量化」两件事，没有人公开做过「把 `n` 步串行闭环的同步次数压下来」——这恰好说明我们的方向（§8 A/B）是没人走过、但代价可算的路。**
