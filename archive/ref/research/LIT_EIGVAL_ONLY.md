# LIT_EIGVAL_ONLY — "只求特征值"专用算法，与"先求 λ 再独立求向量"这条路的文献检验

> 平台前提（来自任务书，不再复核）：昇腾 910B / AIV×40 / 1.8 GHz / fp32 / UB 188416 B；
> **无跨核 allreduce，跨核同步只有全价全核屏障**；目标 eigh（n=15/16/50/64/200/256，batch 1~4）；
> 判据 `|Δλ|≤1e-4+1e-4|λ|`、`‖VᵀV−I‖_F≤1e-4`、`‖A−VΛVᵀ‖_F≤1e-4‖A‖_F`。
> 已探明（引用时视为前提）：λ 相占 n=16 的 29%、n=50/64 的 45%；n≤64 时 64 lane 已装下全部 λ，分核 = s 倍冗余；Householder 三对角化不可零通信切分；n=256 上 Sturm 二分+反迭代的 `‖VᵀV−I‖_F` 崩到 1.8e5，D&C 为 0.102。
>
> 证据标注约定：
> `[源码]` 直接读到官方源码/头文件；`[官方文档]` 直接读到官方手册页；`[论文正文]` 直接读到论文正文片段；
> `[论文摘要]` 只读到摘要；`[二手片段]` 只读到搜索引擎返回的正文片段（原 PDF 被墙）；`[本报告推算]` 是我按已引用的复杂度/常数做的算术，**不是文献结论**。
> 本报告所有 URL 均于 2026-11-03 会话中实际请求过；PDF 直链在本会话普遍被阻断（见 §7）。

---

## §0 七行摘要

1. **"先求 λ 再独立求向量"文献上可行——但只对 λ 相成立，对向量相是半可行**：λ 相有现成的"每核独立、零同步"算法（Sturm 惯性计数/二分），LAPACK 自己的 `?stebz(range='I')` 与 MKL 的 `?syevr` 部分谱分支就是这条路 [S5][S12]。
2. 向量相**不能**用"每核一个 λ、独立反迭代、零同步"——LAPACK/MKL 官方明确写：`?stein` 算出的**一组**特征向量"可能不如 `?steqr` 那样正交" [S11]，且 `dstein` 内部必须**按 λ 顺序**做滑动窗口 MGS [S6源码]，天然串行。
3. dqds（`dlasq1/2`）**只求值**，达到**高相对精度**（不是绝对精度），是 LAPACK `?stegr/?stemr` 的求值内核 [S1][S3]；文献中唯一可核实的加速数字是 **dqds 比 Demmel–Kahan QR 求奇异值平均快 5×** [S20 论文正文]，**dqds 对 `dsteqr` 在 n≤256 的墙钟比查不到**。
4. Sturm 二分的总代价是 **O(n·k·b)**（b≈二分步数），本判据下 b≈14（abstol=1e-4、区间宽≈‖T‖）[本报告推算]；`‖T‖` 的 O(n) 数据每核复制一份（≤2 KB）后，**每核可以完全独立地跑完整条 Sturm 链，零同步**——这一点被 1987 年的 Lo–Philippe–Sameh 多处理器算法（isolation 阶段）与 `?stebz` 的 `range='I'` 支持 [S21][S5]。
5. **正交性是这条路的死穴**：fp32 下反迭代两向量之间因舍入产生的耦合 ≈ `ε‖T‖/gap`，要压到 1e-4 需 `gap ≳ 1.2e-3‖T‖`；`dstein` 自己用的重正交阈值恰好是 `ORTOL = 1e-3·‖T‖` [S6源码]——**在 fp32 里这个阈值刚好卡在我们的判据线上**。
6. 事后两遍 MGS 能把 `‖VᵀV−I‖` 拉回 O(ε)（Giraud–Langou–Rozložník "两遍就够" [S19]），**但对"已经塌成同一个方向"的两列无效**：正交化只修 Gram 矩阵，不修残差；且全量 MGS 的代价 ≈ `n³`（n=256 约 1.7e7 flop），在我们的全价屏障平台上必须单核串行做。
7. **最稳的可落地顺序**：①n=200/256 把 λ 相按索引切 4 组（净增 ≤2 次屏障，λ 相最多 4×，向量相不动，正交性风险 0）；②向量相沿用现有正交化方法（QL 累积/D&C）；③只有在"簇内 MGS"意义上才允许反迭代并行；④纯独立反迭代零同步 = 已知会炸（与 n=256 实测 1.8e5 吻合）。

---

## §1 Q1 — dqds / 差分 qd / twisted factorization 求三对角特征值

### 1.1 dqds 是什么、算什么、什么精度

- `[源码]` **DLASQ2**："computes all the eigenvalues of the symmetric positive definite tridiagonal matrix associated with the qd Array Z **to high relative accuracy** … Used by **sbdsqr and sstegr**"（[S1] LAPACK 3.12.1 doxygen，2025-01-20 生成）。
- `[源码]` **DLASQ1**（`dlasq1.f`）注释：算的是**双对角矩阵的奇异值**，"computed to high relative accuracy, in the absence of denormalization, underflow and overflow"，并给出算法出处：K. V. Fernando & B. N. Parlett, *"Accurate singular values and differential qd algorithms"*, Numer. Math. 67(2):191–230, 1994；实现描述为 "An implementation of the dqds Algorithm (Positive Case)", LAPACK Working Note（[S2]）。
  - ⇒ **注意一个常见混淆**：`dlasq1/dlasq2` 的原始舞台是**双对角 SVD**，"三对角特征值"是通过 `L·U`（qd 阵列）与 `T` 的相似关系套过来的；LAPACK 里给三对角用的入口是 `?stegr/?stemr`（`dlasq2` 被 `sstegr` 调用）。
- `[源码]` **DSTEMR**（`?stegr` 的真正实现）："Depending on the number of desired eigenvalues, these are computed **either by bisection or the dqds algorithm**. Numerically orthogonal eigenvectors are computed by the use of various suitable **L D L^T factorizations near clusters** of close eigenvalues (referred to as **RRRs**…)"（[S3]）。同一段给出算法四步：(a) 算 `T−σI = LDLᵀ` 使目标 λ 高相对精度；(b) 算到"合适精度"；(c) 对每个簇换 shift 重新分解；(d) 对**相对间隔足够大**的 λ 用 **rank-revealing twisted factorization** 直接出向量，剩下的回 (c)。
- `[论文正文]` **dqds 的内循环与顺序性**（Li–Gu–Parlett, arXiv:1209.5462v2, 2014）：dqds 一步是
  `q̂_k = d_k + e_k; t = q_{k+1}/q̂_k; ê_k = e_k·t; d_{k+1} = d_k·t − s`，
  即**沿阵列从头到尾的单链递推**，且数据放在**一条线性数组**里做 ping-pong（`Z = {q1,q̂1,e1,ê1,…}`）；文中明确："the shift s must obey `s < λ_min(BBᵀ)` … This constraint means that **the singular values must be found in monotone increasing order**"（[S20]）。
  - ⇒ **对 Q1④（能否按特征值切分并行）的直接回答：不能。** dqds 的值必须**从小到大**依次"挤"出来（非复原位移 s 不归还，靠累计和 `S` 记账），是**本质串行**的；唯一的结构性并行来自运行期**分裂（splitting）/收缩（deflation）**产生的独立子问题，而那是**数据相关、不可预先按索引切**的。
- `[论文正文]` 复杂度：Li–Gu–Parlett 的改进版 V5 保证"worst case **linear** complexity"（即总 O(n²)）、"V5 is typically **1.2x–4x faster than DLASQ**（LAPACK 3.4.0 的 dqds），在 DLASQ 收敛极慢的矩阵上可快 **3x–10x**"（[S20] 摘要+正文）。

### 1.2 dqds 相对隐式 QL（`dsteqr`）到底快多少？

- `[论文正文]` **唯一可核实的横向数字**："The algorithm presented in [16]（即 dqds/LASQ 实现）… was **on average 5x faster than the Demmel–Kahan QR code for computing singular values**"（[S20] §3）。这是**双对角奇异值**语境（对手是 Demmel–Kahan 的 QR 型 `dbdsqr` 路线），**不是** 三对角 + `dsteqr`。
- `[论文正文]` 同一篇也点出 dqds 相对 QR 的**精度**优势根因："This is in contrast to the QR algorithm with shifts but **the QR algorithm does not claim to compute the eigenvalues to high relative accuracy** except when the shifts are zero"（[S20] §2）。
- `[官方文档]` MKL `?syevr`：`?stemr` "computes eigenvalues **by the dqds algorithm**, while orthogonal eigenvectors are computed from various 'good' L*D*Lᵀ representations… **Gram-Schmidt orthogonalization is avoided as far as possible**"（[S12]）。MKL `?syevd`：**只求值时改用** "the **Pal-Walker-Kahan variant of the QL or QR** algorithm"，且 workspace 需求从 `2n²+6n+1` 掉到 `2n+1`（[S13]）——这是"求值路径换了算法"的官方证据，但**没有给倍率**。
- `[源码]` LAPACK 侧对应事实：`?stegr` 的 `JOBZ='N'` 分支只跑 `?stemr`，**不再调 `dlarrv`**（没有向量就没有 twisted factorization），`?stegr` 只是 `?stemr` 的兼容壳（[S4]）。
- **结论（Q1①~③）**：
  - ① **精度**：dqds 是**相对精度**（`|λ̂−λ| = O(ε|λ|)`），条件是 `{q,e}` 全正、无下溢/上溢；这条性质来自 Kahan 对双对角矩阵的经典结论（[S20] §2 引用 Kahan；[S1][S2] 源码注释）。**它不是**"绝对精度 1e-4"意义上的保证，但对我们的相对判据 `1e-4+1e-4|λ|` 而言相对精度是**更强**的性质，方向正确。
  - ② **LAPACK 路线**：`?stegr/?stemr JOBZ='N'` = bisection 或 dqds，两者**都不产生向量**，这是 LAPACK 官方的"只求值"快路径（[S3][S4]）。
  - ③ **比隐式 QL 快多少**：**没有可核实的、n≤256 的三对角 `dqds vs dsteqr` 墙钟比**。可引用的只有"dqds 对 QR 求奇异值平均 5×"（[S20]）。按渐近阶，二者都是 O(n²)（[S24] 片段 + [S10]），差别在**常数**与**是否累积旋转**；`dsteqr` 只求值时同样不累积向量，所以**两者都可能很接近**。这一点 §7 列为未证实。
  - ④ **按特征值切分并行**：**不可行**（§1.1 末，[S20] 的顺序性约束）。

### 1.3 twisted factorization 在这一节的位置

- twisted factorization 出现在**两处**，且都不是"求值"，而是"**在已有 λ 的前提下出正交向量**"：
  1. `?stemr` 步骤 (d)：对相对间隔够大的 λ，用 twisted 分解**直接读出**向量（[S3]）；
  2. `dstein` 之外，`dlasq1` 的 dqds 实现里也用"twisted shift"（限制在最后 p 行）选位移（[S20] §4.4）。
- ⇒ 对我们最有价值的一点：**twisted factorization 是"已知 λ → 向量"的文献正解，而且是免 MGS 的**（见 §3.4）。

---

## §2 Q2 — Sturm 二分 / 惯性计数求全部特征值

### 2.1 原理与文献位置

- `[论文摘要]` LAWN 172（Marques, Riedy, Vömel, *Benefits of IEEE-754 Features in Modern Symmetric Tridiagonal Eigensolvers*, SIAM J. Sci. Comput. 28(5):1613–1633, 2006）："Bisection is one of the most common methods … Bisection relies on the **Sturm count**: for a given shift σ, the number of **negative pivots in the factorization `T − σI = LDLᵀ`** equals the number of eigenvalues of T that are smaller than σ. In IEEE-754 arithmetic…"（[S26]）。这就是我们要用的**惯性计数**（Sylvester 惯性定律）。
- `[源码]` LAPACK `DSTEBZ`：`RANGE='A'/'V'/'I'`（全部 / 区间 `(VL,VU]` / **索引 `IL..IU`**），`ABSTOL` 语义为"an eigenvalue (or cluster) is considered to have converged if it lies in an interval of width `abstol`"；算法出处注明 Kahan, *Accurate Eigenvalues of a Symmetric Tridiagonal Matrix*, Report CS41, Stanford, 1966（[S5]）。MKL 同页补充：`abstol ≤ 0` 时取 `eps·‖T‖₁`（[S14]）。
- `[官方文档]` LAPACK Users' Guide 的 routine 表：`xSTEBZ` = "eigenvalues only **via bisection**"，`xSTEIN` = "eigenvectors by **inverse iteration**"，`xSTEQR` = 隐式位移 QR/QL，`xSTEDC` = D&C，`xSTEMR/xSTEGR` = RRR（[S7]）。

### 2.2 总工作量：是 O(n²) 还是 O(n²log)？

- `[论文正文]` **最权威的一条**：Demmel–Marques–Parlett–Vömel（SIAM J. Sci. Comput. 30(5), 2008 = LAWN 183）在算法描述里写："Bisection based on Sturm sequences requires **O(nk) operations to compute k eigenvalues** of T."（[S10]）
- 这条 O(nk) **隐含了 b（迭代步数）这个常数**：每次惯性计数是 O(n)，而每个 λ 需要 b 次计数。
  - `[本报告推算]` 取 Gershgorin 区间宽 ≈ ‖T‖₁，要 `abstol = 1e-4·‖T‖` 量级，则 `b ≈ log2(‖T‖/1e-4‖T‖) ≈ 13.3 → 14 步`。于是**全部 n 个特征值 ≈ 14·n² 个标量 flop 量级**（n=256 约 0.92 M flop）。如果把 abstol 压到 `eps·‖T‖`（fp32 约 1.2e-7‖T‖），b≈23，代价线性增长。
  - ⇒ **结论：总代价 O(n²·b)，b≈14（我们的判据）~23（到 fp32 machine precision）**；文献的 "O(nk)" 把它折进了常数里。**不是 O(n² log n)**（log 因子就是 b，且 b 与 n 无关）。
- `[二手片段]` 反面意见也要记录：*"Bisection is not Optimal on Vector Processors"*（SIAM J. Sci. Stat. Comput. 10(1), 1989, DOI 10.1137/0910015）："Recently there has been revived interest in the bisection method … since this method lends itself easily to a parallel implementation. A natural extension … **multisection** …"（[S22]，只拿到摘要片段）。即：**二分在向量机上往往打不过 QR/QL**，这正好解释我们"λ 相占 29–45%"这件事——**我们的 λ 相慢，可能不是算法选错，而是二分本身的常数就大**。

### 2.3 能不能每核一批 λ、完全零同步？

- **机制上：能。** 惯性计数的输入只有 `(d, e)`（n + n−1 个浮点）。`[本报告推算]` n=256 fp32 → 2044 B，UB 188416 B 完全放得下，每核**复制一份**即可。之后每核算 `#negative pivots(σ)` 只需**自己扫一遍这 n 行**，不产生任何核间数据交换。
  - 分核方式：核组 g 负责索引集合 `I_g ⊂ {1..n}`；对每个 `i ∈ I_g`，在 `[lo, hi]` 上二分，判据用 `count(σ) ≥ i`。**不需要隔离（isolation）步骤**，因为"第 i 个"已经由计数不等号唯一确定；不同核组之间**没有共享变量**。
- `[论文摘要]` 文献背书：Lo, Philippe, Sameh, *A Multiprocessor Algorithm for the Symmetric Tridiagonal Eigenvalue Problem*, SIAM J. Sci. Stat. Comput. 8(1), 1987："a **pipelined variation of EISPACK routines—BISECT and TINVIT** which consists of the three steps: **isolation, extraction-i**…"（[S21]）。这就是"把谱按索引切开、各处理器独立做二分/反迭代"的原始文献。
- `[论文正文]` 更近的工程证据：Ishigami, Hasegawa, Kimura, Nakamura, *A Parallel Bisection and Inverse Iteration Solver for a Subset of Eigenpairs of Symmetric Band Matrices*："the desired eigenvalues … are computed directly by using **parallel Murata's bisection** algorithm. The corresponding eigenvectors are computed by using **block inverse iteration algorithm with reorthogonalization** … Numerical experiments on shared-memory multi-core processors show that the proposed eigensolver **is faster than the conventional solvers**"（[S23]）。（**注意**：它的向量相用了 **reorthogonalization**，见 §3。）
- `[官方文档]` LAPACK/MKL 的默认路由本身就在用这个思路：MKL `?syevr` 文档明说"`?syevr` calls `?stemr` when the **full spectrum** is requested on IEEE-754 machines. `?syevr` calls **`?stebz` and `?stein`** on non-IEEE machines and **when partial spectrum requests are made**"（[S12]）。⇒ **"按索引取子谱 → 走 stebz+stein"是被工业库正式采纳的路径**，只是它们还没把它跨核并行化。

### 2.4 精度够不够 1e-4 绝对？

- `[源码]` `DSTEBZ`：收敛判据就是"λ 落在宽度 `abstol` 的区间内"（[S5]）；MKL 同义（[S14]）。⇒ **把 `abstol` 设成 1e-5 或 1e-6（绝对），输出误差就被这个宽度框住**，`1e-4` 的绝对判据轻松满足，且**远低于 fp32 的 `eps·‖T‖₁`（若 ‖T‖₁~10 则 ≈ 1.2e-6）**。
- `[源码/官方文档]` 精度红利：`?stebz` 用**带缩放的 LDLᵀ 递推**，MKL 明写"eigenvalues of T are computed **to high relative accuracy**"（[S14]）；LAWN 172 的主题正是"用 IEEE-754 的 ∞/NaN 让 Sturm 递推**不做分支**、溢出后继续"（[S26]）。
- `[本报告推算]` **fp32 风险点**：递推 `d_i = a_i − σ − b_{i−1}²/d_{i−1}` 在 `d_{i−1}→0` 时会爆炸；fp64 里靠 ∞/NaN 继续 + 事后判号，**fp32 的 `eps` 大 8 个数量级**，`b²/d` 的抵消更早失效。我们的 n=256 实测崩到 1.8e5（名字叫"列碰撞"，但触发链**可能先在 Sturm 计数上就烂掉**）——**这条只是怀疑，未证实**（§7）。
- `[源码]` **密集簇的失效模式**：`DSTEBZ` 用 `range='I'` 时，若两个 λ 靠得比最终区间还近，计数会一步跳 2，LAPACK 的处理是**返回 INFO=2 并让你改用 `range='A'`**（[S5]）；`dstein` 则用**扰动特征值**处理（§3.2）。⇒ 二分在簇上**会给出重复/未分离的 λ**，必须配 fallback。

### 2.5 小结（Q2 四问）

| 问 | 答 | 依据 |
|---|---|---|
| ① 总工作量 | `O(n·k·b)`，b≈14（abstol=1e-4）~23（fp32 eps）；全谱 ≈ `14n²` flop | [S10] + [本报告推算] |
| ② 每核一批 λ、零同步 | **可以**，只需复制 `(d,e)`（≤2 KB），无核间通信；`?stebz(range='I')` 就是官方形态 | [S5][S12][S21] |
| ③ 精度 | 绝对精度由 `abstol` 直接框定，1e-4 有余量；另有高相对精度红利 | [S5][S14][S26] |
| ④ 实测速度 | 只找到定性结论（多核上比传统解算器快 [S23]）；**无我们 n 区间的数值** | §7 |

---

## §3 Q3 — 已知 λ 求特征向量：反迭代 vs Rayleigh 商迭代，以及**正交性**（本节为重点）

### 3.1 文献立场一：官方文档直接承认"不保证正交"

- `[官方文档]` **MKL `?stein`（= LAPACK `dstein`）Application Notes 原文**：
  > "Each computed eigenvector `z_i` is an exact eigenvector of a matrix `T+E_i`, where `‖E_i‖₂ = O(ε)‖T‖₂`. **However, a set of eigenvectors computed by this routine may not be orthogonal to so high a degree of accuracy as those computed by `?steqr`.**"
  （[S11]，Intel MKL Reference Manual 镜像页，2010 版权）
  ⇒ 这是**最硬的一条**：单条向量残差漂亮（`O(ε)‖T‖`），**但"一组"向量不保证同样好的正交性**，参照系是 `?steqr`（隐式 QL，天生正交）。
- `[二手片段]` Ipsen, *Computing an Eigenvector with Inverse Iteration*, SIAM Review 39(2), 1997："When the eigenvalues are **well separated**, inverse iteration computes numerically orthogonal eigenvectors. But when the eigenvalues are **poorly separated, it may not be**."（[S16]，PDF 被墙，仅得片段）
- `[二手片段]` Dhillon 博士论文（*A New O(n²) Algorithm for the Symmetric Tridiagonal Eigenvalue/Eigenvector Problem*, UC Berkeley, 1997, DTIC ADA637073）："…it is **unlikely that we would be able to compute numerically orthogonal eigenvectors by inverse iteration without taking recourse to explicit orthogonalization**."（[S17]，PDF 被墙，仅得片段）
- `[论文正文]` Demmel–Marques–Parlett–Vömel 的定量描述："If the distance between the eigenvalues is large enough (relative to ‖T‖), then computing the corresponding eigenvector by inverse iteration also is a **O(nk)** process. **If however the eigenvalues are not well separated, Gram-Schmidt orthogonalization is employed to try to achieve numerically orthogonal eigenvectors. In this case the complexity … increases to O(nk²). In the worst case … almost all eigenvalues … 'clustered', the complexity can increase to O(n³). Furthermore, from the accuracy point of view this procedure is not guaranteed to be reliable**"（[S10]）。

### 3.2 文献立场二：`dstein` 到底靠什么"尽量"正交（**源码级**）

`[源码]` 直接读 Reference-LAPACK `SRC/dstein.f`（[S6]）。关键三处：

```fortran
DOUBLE PRECISION ZERO, ONE, TEN, ODM3, ODM1
PARAMETER ( ZERO = 0.0D+0, ONE = 1.0D+0, TEN = 1.0D+1, ODM3 = 1.0D-3, ODM1 = 1.0D-1 )
INTEGER MAXITS, EXTRA
PARAMETER ( MAXITS = 5, EXTRA = 2 )
...
ORTOL = ODM3*ONENRM          ! ONENRM ≈ max_i(|d_i|+|e_{i-1}|+|e_i|)，即 ‖T‖ 型范数
DTPCRT = SQRT( ODM1 / BLKSIZ )
...
IF( JBLK.GT.1 ) THEN
   EPS1 = ABS( EPS*XJ )
   PERTOL = TEN*EPS1
   SEP = XJ - XJM
   IF( SEP.LT.PERTOL ) XJ = XJM + PERTOL      ! ← 把太近的 λ 强行推开
END IF
...
IF( ABS( XJ-XJM ).GT.ORTOL ) GPIND = J        ! ← 只有"近邻"才进入重正交窗口
IF( GPIND.NE.J ) THEN
   DO 80 I = GPIND, J - 1                     ! ← 对该窗口内所有已算向量做 MGS
      ZTR = -DDOT( BLKSIZ, WORK( INDRV1+1 ), 1, Z( B1, I ), 1 )
      CALL DAXPY( BLKSIZ, ZTR, Z( B1, I ), 1, WORK( INDRV1+1 ), 1 )
80 CONTINUE
END IF
```

由此得到**五条确定的事实**（全部 `[源码]`）：

1. **`dstein` 确实做 MGS，但是"滑动窗口 + 阈值触发"**：只有当 `|λ_j − λ_{j−1}| ≤ ORTOL = 1e-3·‖T‖` 时，才对该簇内的向量逐个做 MGS；一旦间隔大于 `ORTOL`，`GPIND` 前移，**窗口丢弃**（不再和更早的向量正交化）。⇒ **LAPACK 对"多近算近"给出的官方阈值是 `1e-3‖T‖`**。
2. **MGS 是嵌在迭代里的**：每次迭代（最多 `MAXITS=5`，再多做 `EXTRA=2` 次）都重新正交化一次。⇒ 天生**比单次事后 MGS 强**（每步都投影），但也天生**串行**。
3. **串行性来自数据结构本身**：`v_j` 的计算需要 `Z(:,GPIND..j−1)`。⇒ **"每核一个 λ、零同步独立反迭代"在 LAPACK 的官方做法里不存在**——只存在"按簇切成若干条独立的链，链内串行"。
4. **它会为了正交性牺牲 λ**：`SEP < 10·eps·|λ|` 时把 `XJ` 改成 `XJM + PERTOL`。fp64 下扰动量 `~2e-15|λ|`，无关痛痒；**fp32 下 `10·eps·|λ| ≈ 1.2e-6|λ|`**，仍在我们的 `1e-4` 预算内，但已经是"不可忽略的第三位"。
5. **起始向量是随机数**（`DLARNV` + `ISEED=1..4`）：⇒ **逐核独立跑出来的向量不可复现、彼此不相关**，这正是"独立反迭代会给出几乎平行的列"的机制来源之一（同一个簇里两个随机起点都收敛到同一个方向）。

### 3.3 定量：为什么 fp32 下这件事特别危险（`[本报告推算]`，但只用已引用的事实）

- 反迭代解 `(T−σI)x = b` 的解是 `x = Σ_k c_k/(λ_k−σ)·v_k`。取 `σ = λ̂_i`，误差 `δ = |λ̂_i − λ_i|`：
  - 主项 `c_i/δ`；
  - 污染项 `c_k/gap_{ik}`。
  - ⇒ **`v_i` 里含 `v_j` 方向的杂质 ≈ `δ/gap_{ij}`**（`δ ≪ gap` 时）。
- 要 `|⟨v_i,v_j⟩| ≤ 1e-4`，需要 `gap_{ij} ≥ 1e4·δ`。
  - 若二分把 λ 打到 `δ = 1e-6`（fp32 下这已经很紧），需 `gap ≥ 1e-2`（以 ‖T‖=1 计）。
  - **随机对称矩阵的最小间隔量级 ~ ‖T‖/n²**：n=16 → ~4e-3；n=64 → ~2.4e-4；**n=256 → ~1.5e-5**。
  - ⇒ **n=256 必然出现 `gap < 1e-2` 的邻对**，独立反迭代在该对上必然互相污染；n=64 也在边缘。这与"n=256 上 `‖VᵀV−I‖_F = 1.8e5`"的实测**方向完全一致**。
- 再看 `dstein` 的阈值为什么在 fp64 里够用、在 fp32 里不够：`ORTOL = 1e-3‖T‖` 意味着"窗口外"的最近间隔也 ≥ 1e-3‖T‖，其舍入耦合 ≈ `ε‖T‖/1e-3‖T‖ = 1e3·ε`。
  - fp64：`1e3·2.2e-16 = 2.2e-13` ⇒ 远优于任何合理判据。
  - **fp32：`1e3·1.19e-7 = 1.2e-4`** ⇒ **恰好骑在 `1e-4` 判据线上**。
  - ⇒ 想在 fp32 里让"窗口外"的耦合降到 1e-6，阈值要放大到 `ε/1e-6 ≈ 0.12‖T‖`，即**几乎和所有向量正交化**——**这正是"独立反迭代"在 fp32 + 1e-4 判据下失效的定量原因**。
- 补充一条 `[论文正文]` 的量级参考（MRRR 语境）：LAPACK 的 `dstemr` 用"相对间隔 > 1e-3"作为"可以直接用 twisted 分解、不用 GS"的门槛（[S3] 的算法描述与 [S19] 引用的 gap 定理），**和 `dstein` 的 `ORTOL=1e-3` 是同一个数**——说明这个 1e-3 是领域内长期沉淀的经验阈值，**它对应的是 fp64**。

### 3.4 文献立场三：要"零同步 + 正交"，正解是 MRRR / twisted factorization

- `[论文摘要]` ACM TOMS（ScaLAPACK MRRR）："The (sequential) algorithm of Multiple Relatively Robust Representations, MRRR, is a **more efficient variant of inverse iteration that does not require reorthogonalization**. It solves the eigenproblem of an unreduced symmetric tridiagonal matrix `T ∈ R^{n×n}` **at O(n²) cost**. The computed normalized e…"（[S26]）。
- `[源码]` `DSTEMR` 的官方描述给出机制：正交性来自"**所有向量都是同一个（或同几个）良态 `LDLᵀ` 表示的精确特征向量**"，对相对间隔大的 λ 用 **rank-revealing twisted factorization** 直接读出向量，只对簇回退换 shift 重分解（[S3]）。引文为该路线三篇原始文献（Dhillon & Parlett LAA 387(1):1–28, 2004；Dhillon & Parlett SIMAX 25, 2004 = LAWN 154；Dhillon 博士论文）。
- `[论文正文]` LAWN 183 的对比结论（可直接引用）："MR is a sophisticated variant of inverse iteration that **avoids Gram-Schmidt orthogonalization** and thus becomes an **O(n²)** algorithm";"if some eigenvalues of T agree to d digits on average, then the algorithm has to do work proportional to **d·n²**";"**DC and QR are the most accurate** algorithms with observed accuracy `O(√n ε)`. **The accuracy of BI and MR is generally `O(nε)`**";"**MR is preferable to BI for subset computations**"（[S10]）。
- `[官方文档]` MKL `?syevr` 的 `abstol` 语义对我们**极有参考价值**："If `jobz='V'`, the eigenvalues and eigenvectors output have **residual norms bounded by abstol**, and the **dot products between different eigenvectors are bounded by abstol**"（[S12]）。
  - ⇒ MRRR 的官方正交性承诺是**逐对点积 ≤ abstol**，而默认 `abstol ≈ n·eps·‖T‖`。
  - `[本报告推算]` fp32、n=256：`n·eps·‖T‖ = 3.0e-5‖T‖`；若真实点在 `3e-5` 量级，则 `‖VᵀV−I‖_F ≈ sqrt(n²)·3e-5 = 256·3e-5 = 7.7e-3`，**超标 ~77×**。当然这是**上界**而非实测；但它说明：**"MRRR 免 MGS"这条在 fp64 里是免费午餐，在 fp32 + Frobenius 判据下并不自动成立**。
  - ⇒ 若走 MRRR 路线，**必须实测**（§7 未证实项）。

### 3.5 事后正交化（2 遍 GS / Löwdin）到底够不够？

- `[论文摘要]` Giraud, Langou, Rozložník, *On the round-off error analysis of the Gram-Schmidt algorithm with reorthogonalization*（2002；期刊版 *The loss of orthogonality in the Gram-Schmidt orthogonalization process*, Comput. Math. Appl. 50(7):1069–1075, 2005）："Assuming **numerical nonsingularity** of the matrix we prove that **two steps of iterative Gram-Schmidt process are enough for preserving the orthogonality of computed vectors close to machine precision**"（[S19]）。
  - 关键限定词是 **numerically nonsingular**（即列还没有线性相关到 `~ε`）。这是"twice is enough"的现代严格版本。
- `[本报告推算]` 把这条翻译成我们的判据：
  - **只要两列还没塌成同一方向（夹角 ≥ ~1e-3），2 遍 MGS 能把 `|⟨v_i,v_j⟩|` 压回 `O(ε)`，Frobenius 和 `≈ n·ε = 3e-5 < 1e-4`，判据 2 可以过。**
  - **但若两列已经塌了（`δ/gap ≳ 1`）**：MGS 仍能把第 2 列正交化（Gram 矩阵变好），**但第 2 列从此不再是任何特征向量**——`‖A−VΛVᵀ‖_F` 会立刻爆掉（判据 3 死）。⇒ **正交化只能治"脏"，不能治"错"。**
  - 这与我们的实测吻合：n=256 崩到 1.8e5 是**列碰撞**（治不了），而 D&C 的 0.102 是**另一种病**（D&C 的 `‖VᵀV−I‖_F` 也不小，说明 fp32 下正交性预算是全局性紧张，不只是反迭代的问题）。
- `[本报告推算]` **代价**：
  - 全量 2 遍 MGS（n 列）：`2 × Σ_j (j−1)·n·2 ≈ 2n³` flop；n=256 → **3.4e7 flop**，≈ **1.5× 一次三对角化（4/3 n³ = 2.2e7）**。这不是小数。
  - 组织形态：外层 j=1..n **串行**（MGS 的本质），每步是"n 个点积（长 n）+ 1 个 axpy（长 n）"，在 64 lane 上每步 ≈ 8 条向量语句 ⇒ 总量 ≈ `2 × n × 8 = 4096` 条向量语句（n=256）。**注意：同步瓶颈不是语句数，而是这 n 步之间没有并行度**——若放在 40 核上，**每步都要一次全核屏障**（n=256 → 512 次全价屏障）。⇒ **在我们的平台上，全量 MGS 只能单核（或单核组）串行做**，与"每核独立求向量"互斥。
  - 只对簇做 MGS（`dstein` 路线）：代价 `O(nk²)`，簇小时接近 `O(nk)`（[S10]）；n=256 随机谱，`ORTOL=1e-3‖T‖` 下的簇通常 ≤ 3 列 ⇒ 实际代价接近 `O(nk)`，**这是唯一"便宜"的选项**。
- `[论文正文/摘要]` Löwdin（对称）正交化 `V(VᵀV)^{-1/2}`：需要一次 `n×n` 的 `VᵀV` + 一个 n=256 的对称 eigh（自举！）+ 一次 `n×n×n` 乘法。**本会话没有检索到任何"用 Löwdin 修 eigh 特征向量"的文献**——**不建议**（§7）。

### 3.6 反迭代 vs Rayleigh 商迭代（RQI）

- `[官方文档]` `dstein` 固定 `MAXITS = 5`（+`EXTRA=2`）次**反迭代**，位移全程锁定在输入 λ 上（[S6]）。⇒ LAPACK 的工程选择是：**λ 已经够准，就不要再动位移**（RQI 会改 λ，破坏"λ 已定"的前提，并且把单次 O(n) 的三角求解变成 O(n) 求解 + 更新 λ，收敛阶从线性升到立方但每次迭代更贵）。
- `[本报告推算]` 对我们的任务：λ 相已经把 λ 打到 1e-6（bisection/QL 都能做到），RQI 的立方收敛**换不到什么**（反迭代 2~3 次就到 `ε` 级），却**引入额外的 λ 修正与收敛判定**。⇒ **在"先求 λ"这条路上，应该用固定位移反迭代，不用 RQI**。
- `[二手片段]` 综述性佐证：MDPI *Mathematics* 10(19):3636 (2022) *A Modified Inverse Iteration Method for Computing the Symmetric Tridiagonal Eigenvectors*："Once an accurate eigenvalue approximation is known, the Inverse Iteration method **always computes an accurate eigenvector with an acceptable time cost. However, it does not guarantee the orthogonality when eigenvalues are close.** A commonly used remedy is to **reorthogonalize** each approximate eigenvector…"（[S27]，MDPI 页面被 Akamai 403，仅得摘要片段）。⇒ 与 §3.1~3.3 完全一致。

### 3.7 Q3 结论（一句话版）

> **"每核一个特征值、独立反迭代、零同步"在文献里没有先例，且被官方文档明确否定**（[S11]）；LAPACK 自己的做法是**按 λ 顺序、阈值 1e-3‖T‖、簇内滑动窗口 MGS**（[S6]），**天生串行**；要做到"零同步 + 正交"，唯一被文献支持的机制是 **MRRR/twisted factorization**（O(n²)、免 MGS，[S3][S10][S26]），但它在 **fp32 + Frobenius 1e-4** 下的正交性余量**没有实测数据**，且 `n·eps` 上界已经越线。

---

## §4 Q4 — 文献里"λ 与向量分开求"是不是标准做法

### 4.1 是标准做法：三种工业形态

| 库 | "只求值"的形态 | 用的是什么算法 | 证据 |
|---|---|---|---|
| LAPACK | `?stegr / ?stemr` 传 `JOBZ='N'` | bisection 或 **dqds**；**不调 `dlarrv`**，无 twisted 分解、无 MGS | `[源码]` [S3][S4] |
| LAPACK | `?stebz` + `?stein`（`?stevx/?syevx` 内部） | **二分求值 → 再按 λ 求向量**（两步彻底分离） | `[官方文档]` [S7][S12] |
| MKL | `?syevd` 传 `jobz='N'` | 换算法分支：**Pal-Walker-Kahan QL/QR**；workspace `2n+1`（对比 `2n²+6n+1`） | `[官方文档]` [S13] |
| MKL | `?syevr` 传 `jobz='N'` / 部分谱 | 全谱→`?stemr`(dqds+RRR)；**部分谱→`?stebz`+`?stein`** | `[官方文档]` [S12] |
| Eigen | `compute(matrix, Eigen::EigenvaluesOnly)` | 同一个 QL 步进函数，但 **`matrixQ` 传 `nullptr`，不累积 Givens** | `[源码]` [S15]（`tridiagonal_qr_step(..., computeEigenvectors ? eivec.data() : (Scalar*)0, n)`） |

- `[官方文档]` LAPACK Users' Guide 对驱动的定位：simple `-EV` / expert `-EVX`（"**If few enough eigenvalues or eigenvectors are desired, the expert driver is faster than the simple driver**"）/ D&C `-EVD` / RRR `-EVR`（"**It is the fastest algorithm of all (except for a few cases), and uses the least workspace**"）（[S8]）。⇒ **"求值/求向量可以走不同路径"是 LAPACK 的设计原则之一，写在手册里**。

### 4.2 "求值便宜、求向量贵"的定量比例

- `[二手片段]` Lessig, *An Implementation of the MRRR Algorithm on a Data-Parallel Coprocessor*（Toronto TR）："**The QR algorithm requires O(n²) operations to determine all eigenvalues and O(n³) operations to compute all eigenvectors.**"（[S24]）
- `[论文正文]` LAWN 183 给出的三档代价：QR 求全部特征对 `3bn³+O(n²)`；二分 `O(nk)`；反迭代 + GS `O(nk²)`，最坏 `O(n³)`（[S10]）。
- `[论文正文]` ELPA 的**阶段耗时**（真实测量，n=8192，Kůs et al., arXiv:1811.01277, 2019, Table 2）：`TRIDIAGONAL = 9.5 s`、`SOLVE（三对角求特征对）= 1.9 s`、`BACKTRANSFORM = 2.9 s`；n=4096 为 `0.79 / 0.30 / 0.42`（[S25]）。
  - ⇒ **在 ELPA 里，三对角"解"阶段只占 1.9/(9.5+1.9+2.9) ≈ 13%**（n=4096 时 ≈ 20%）。
  - ⚠️ **但这条不能直接搬**：ELPA 的 SOLVE 是**求特征对**（含向量），且它的三对角化/回代在这个规模下被通信主导。**它只说明"三对角阶段不是大头"，不说明"只求值能省多少"**。
- `[本报告推算]` 在我们 n≤256 的规模，用上面三条复杂度做量级账（‖A‖~1）：
  - 三对角化 `4/3 n³`：n=256 → **2.24e7 flop**（大…**头**，且不可切分）；
  - λ-only `c·n²`（c≈15~25）→ **1.0~1.6e6 flop**（≈ 三对角化的 5~7%）；
  - 向量（隐式 QL 累积旋转）`n³` → **1.68e7 flop**（≈ 三对角化的 75%）；MRRR 路线 `~d·n²`。
  - ⇒ **理论上 λ-only 应该是"三对角化 + 向量相"之外的小尾巴**。**我们实测 λ 相占 29%~45%，说明我们的 λ 相实现比理论常数差了 5~10 倍**（这正好是二分 `b≈14~23` 的常数 + 逐 lane 无 BLAS 的代价）。
  - **这条推论对策略的含义**：**优化 λ 相的收益上限是"把 29~45% 压到 10% 以内"**，不是"消掉一半时间"。

### 4.3 反例（按要求不复用）

- 已知反例（本题给定，**不引用**）：arXiv 2410.02170 的"iterative 只占 Dsyevd 3%"是 n=65536 的结论，O(n³) 淹没 O(n²)，**对我们 n≤256 不适用**。本报告不引用它。

---

## §5 Q5 — n=200/256：按索引切 4 组，每组独立做完整 Sturm

### 5.1 文献是不是公认有效？

- `[论文摘要]` **是**。Lo–Philippe–Sameh 1987 的三段式（**isolation / extraction / …**）就是"把谱按索引切给不同处理器、各自独立二分"的原始形式（[S21]）。其后续工作（*Optimizing Givens' Algorithm for Multiprocessors*, SIAM 1988, DOI 10.1137/0909039）明确处理"**要算的特征值数远多于处理器数**"的情形——正是我们的场景（n=256 个 λ，40 核）：
  > "Lo, Philippe, and Sameh have presented a version of **Givens' bisection** algorithm … addressed to the case in which **the number of eigenvalues to be found is significantly more than the number of processors**. The algorithm combines **multisection**…"（[S28]，SIAM 摘要片段）
- `[论文正文]` Ishigami 等把"并行二分"落到共享内存多核上，报"比传统解算器快"（定性）（[S23]）。
- `[官方文档]` 工业库的"部分谱 = 走二分"路由见 §4.1（[S12]）；`?stebz` 的 `RANGE='I'`（索引区间）是这条路的一等公民接口（[S5][S14]）。
- `[论文正文]` LAWN 183 对**子集计算**的结论："**MR is preferable to BI for subset computations**"，并指出 BI 在子集上也要付 `O(nk²)` 的 GS 代价（[S10]）。
  - ⇒ 文献同时给出警告：**"按索引切"对 λ 相是加分的，但把对应的向量相也切了，就会回到 BI 的簇问题**。

### 5.2 代价与收益（`[本报告推算]`，参数取自本任务前提）

设载体是"一条向量语句 = 64 lane"，`b = 14`（abstol=1e-4），一次惯性计数 = n 个**串行**位置。

| n | `⌈n/64⌉` | 一组核跑全部 λ 的语句数 ≈ `b·n·⌈n/64⌉` | 切 4 组后每组 ≈ `b·n·⌈n/64⌉/4` | 理论加速 |
|---|---|---|---|---|
| 15/16 | 1 | `14·16·1 = 224` | 同（50 条也只用 16 lane，**冗余 4 倍**） | **1.0×** |
| 50/64 | 1 | `14·64·1 = 896` | 同 | **1.0×** |
| 200 | 4 | `14·200·4 = 11200` | `2800`（每组 50 个 λ / 64 lane，**22% lane 浪费**） | **≈3.6×** |
| 256 | 4 | `14·256·4 = 14336` | `3584` | **≈4.0×** |

- **整体时间收益**（用实测占比 45%）：`1/(0.55 + 0.45/4) = 1.51×`；若 λ 相 29%（n=16，但 n=16 拿不到 4×，只 1.0×）——**所以只有 n=200/256 吃得到这 1.5×**。
- **同步代价**：`(d,e)` 广播（可并入现有三对角化后的屏障）+ λ 相结束后的 1 次屏障（若"向量由算它的那个核组自己用"，**连 gather 都不需要**）⇒ **净增 ≤ 2 次全核屏障**。
- **关键前提**：这条**不改变向量相**。若向量相维持现有（QL 累积 / D&C），**正交性风险 = 0**——这是它相对其他方案最大的优势。

### 5.3 需要注意的三个坑

1. `[源码]` **簇不分离**：`range='I'` 在簇上会给出重复 λ / `INFO=2`，LAPACK 的兜底是改用 `range='A'`（[S5]）。⇒ 索引切分必须允许"某组发现自己的区间里有两列重合 → 组内再把区间收窄"，这是**组内**逻辑，不破坏零同步。
2. `[本报告推算]` **负载不均**：按索引等分不等于按计算量等分。惯性计数每次 O(n) 与 λ 位置无关，所以**等分索引其实很均衡**；但如果加上"簇内加一步验证"，最坏组会长一点。
3. `[二手片段]` **multisection 反而可能更差**：*Bisection is not Optimal on Vector Processors*（SIAM 1989）指出二分/多分在向量机上打不过 QR/QL（[S22]）。⇒ 切 4 组是"用并行度换单核效率"，**只有当 40 核确实闲置时才有净收益**。

---

## §6 我们平台上的可行性排序

排序原则：**先在"不动向量相"的前提下拿收益**，再考虑动向量相。所有"语句量级"以 `n=256`、`64 lane/语句`、`b=14` 计；`[本报告推算]`。

### 6.1 方案表

| # | 方案 | 全核屏障次数（净增） | 语句量级（n=256） | 正交性风险 | 文献支持 | 结论 |
|---|---|---|---|---|---|---|
| **①（推荐）** | **λ 相按索引切 4 组 + 二分/Sturm；向量相不动** | **≤ 2** | λ 相 `14336 → 3584`（4×）；向量相不变 | **无**（向量相没动） | [S5][S12][S21][S28] | **先做这个**。12 格里 n=200/256 有望整体 1.5× |
| ② | λ 切 4 组 + 反迭代向量，但**簇内 MGS**（复刻 `dstein`，阈值抬到 `~1e-2‖T‖` 以适配 fp32） | 2 + `1/簇`（若簇跨核组） | λ 相 4×；向量 `~6n²·⌈n/64⌉`；簇内 MGS 追加 `O(nk_c)` | 中（依赖簇结构；fp32 下阈值须放大 10×） | [S6][S10][S11] | 可做，但**必须先看簇统计**；正交性靠"族内顺序"而非零同步 |
| ③ | 同上 + **全量 2 遍 MGS** 兜底 | 2 + （MGS 若串行则 0 额外屏障；若并行则 2n 次） | 追加 `2n³ = 3.4e7 flop ≈ 4096 语句`，但**n 步串行** | 低（正交性）；**残差风险**：塌列救不回来 | [S19] | 代价 ≈ 1.5 次三对角化，**只在①收益不够时做** |
| ④ | MRRR / twisted factorization（`dstemr` 路线） | 2（簇重分解若跨组需额外） | `O(n²)`，d 位数主导（`d·n²`） | **unknown**（fp32 下 `n·eps` 上界 3e-5 已逼近 1e-4 的 Frobenius 预算） | [S3][S10][S26] | **研究级**，AscendC 实现复杂度最高；先做数值验证再谈 |
| ⑤（不推荐） | 纯独立反迭代、每核一个 λ、零同步 | 2 | 最省（`~6n²`） | **高**：fp32 需 `gap ≥ 1.2e-3‖T‖`，n=256 最小间隔 ~1.5e-5 ⇒ 必崩 | [S11][S16][S17] | **与实测 1.8e5 一致，不要再试** |

### 6.2 为什么①最稳（三条硬理由）

1. **正交性风险为零**：完全不动向量相 ⇒ `‖VᵀV−I‖_F` 与今天相同（D&C 的 0.102 是另一个待解决问题，但**不会被①恶化**）。
2. **同步代价最小**：`(d,e)` 只有 `2n−1` 个 fp32（n=256 → 2044 B < 188416 B），复制到每核 UB 是一次广播；之后**没有任何核间数据流**，直到 λ 相全部结束。
3. **负载天然均衡**：惯性计数代价与 λ 的索引位置无关（每次 O(n)，不看 λ 值），等分索引 ≈ 等分时间。

### 6.3 为什么⑤必须放弃（把 §3.3 的话说死）

- 判据 2 要求 `‖VᵀV−I‖_F ≤ 1e-4`。fp32 下，独立反迭代的逐对耦合 ≈ `max(δ, ε‖T‖)/gap`。要在 n=256 上对所有 `n(n−1)/2 = 32640` 对都压到 1e-4 以下，需要**所有** `gap ≳ 1e-2‖T‖`；而随机谱的最小间隔量级是 `‖T‖/n² ≈ 1.5e-5‖T‖`。**差三个数量级**。文献（[S11][S16][S17]）与我们自己的 1.8e5 实测**同向且同量级**。
- **唯一的活路**是把"独立"降级为"**簇内串行 + 簇间独立**"：簇外的对靠"天然大间隔"过关，簇内的对靠 MGS，簇与簇之间零同步。这正是②，也是 `dstein` 的结构（[S6]）。**阈值必须从 `1e-3‖T‖` 放大到 `~1e-2‖T‖`（fp32）**。

### 6.4 一个额外的观察（可能比 Q5 更值钱）

- `[本报告推算]` 方案①的理论上限是"λ 相 45% → 11%"，整体 **1.5×**。但如果 §4.2 的账是对的（λ-only 理论上只占三对角化的 5~7%），那 **λ 相真正的浪费在于"常数"而不是"并行度"**：
  - `b≈14` 次惯性计数 × **每个位置 4~5 个标量 op** × **无 BLAS/Broadcast 复用**；
  - 若把二分次数从 14 压到 8（abstol 放宽到 1e-3，再用**一步 Newton/割线法向下修**），或把 Sturm 递推改成**批量 64 λ + 一次算完的向量化形态**，可能拿到比 4× 更稳的收益，且**不需要额外屏障**。
  - ⇒ **建议并行推进：①（切 4 组）与"λ 相常数优化"两条，二者正交**。

---

## §7 未证实 / 查不到清单（**不编造**）

### 7.1 环境限制（影响所有 PDF 类证据）

- 本会话对 **PDF 直链的抓取全部失败**，实测包括：
  `netlib.org/lapack/lawnspdf/lawn154.pdf`（3 次，超时）、`lawn172.pdf`（超时）、`lawn183.pdf`（超时）、
  `r.jina.ai` 代理同两条（超时）、`escholarship.org/.../qt1xb5f86q.pdf`（CloudFront 403）、
  `apps.dtic.mil/.../ADA637073.pdf`（blocked）、`irisa.fr/.../TREPS87.pdf`（403）、`mdpi.com/2227-7390/10/19/3636`（Akamai 403）。
- ⇒ 因此凡标 `[二手片段]` 的结论**只来自搜索引擎返回的正文片段**，**未能核对原文上下文**。
- `epubs.siam.org` 被 Cloudflare 拦截（Lo–Philippe–Sameh 1987 只有摘要）。

### 7.2 具体未证实项

| # | 未证实内容 | 现状 |
|---|---|---|
| U1 | **`dlasq`(dqds) vs `dsteqr`(隐式 QL) 在 n≤256 的墙钟倍率** | 查不到。唯一可引数字是"dqds 比 Demmel–Kahan QR 求**奇异值**平均快 5×"（[S20] §3），**语境不同**。本报告 §1.2 只做了复杂度比较，**没有倍率**。 |
| U2 | LAWN 172 / LAWN 183 的**计时表原值** | PDF 取不回；`docslib` 上 LAWN 183 的 HTML 渲染只露出前 3 页（摘要 + §1），**表格未见**。 |
| U3 | **MRRR 在 fp32 下的 `‖VᵀV−I‖_F` 实测** | 完全查不到。§3.4 的 7.7e-3 是**用官方 `abstol` 语义做的上界推算**，不是实测。 |
| U4 | "**2 遍 MGS 把 `‖VᵀV−I‖_F` 压到 1e-4 以下**"在我们的数据上的**实测** | 文献（[S19]）给的是"列数值非奇异"前提下的 `O(ε)` 结论；**具体到 fp32 + 我们的谱，无数据**。§3.5 的 3e-5 是推算。 |
| U5 | **按索引切 4 组的实测加速比** | 只找到**定性**结论（Ishigami 等"faster than conventional" [S23]；Lo 等摘要 [S21]）；**没有任何可核实的数值**。§5.2 的 3.6×/4.0×/1.51× 全是我按语句数算的。 |
| U6 | **dqds 能否按特征值切分** 的**官方明文** | 我是从 [S20] 的"`s < λ_min` ⇒ 必须单调递增"**推出来的**（算法性质决定），**没有找到任何一篇明文说"dqds 不可按 λ 并行"**。 |
| U7 | `dstein` 的 `ORTOL=1e-3` 是**为 fp64 选的** | 这是我的**推断**（源码里只有常数，没有 rationale 注释）；[S3] 中 `?stemr` 用同类 1e-3 相对间隔门槛是**旁证**，不是证明。 |
| U8 | **Löwdin / 对称正交化修 eigh 特征向量** 的文献 | **检索为零**。§3.5 的否定是"查不到 + 会自举一个 n=256 的 eigh"，**不是"文献证明它不行"**。 |
| U9 | 我们的 n=256 失败（1.8e5）**根因是 Sturm 计数在 fp32 下先烂，还是反迭代列碰撞** | 未知。§2.4 只是**怀疑**。这条必须靠 hostsim 复现来定，不能靠文献。 |
| U10 | `dstemr` 在 fp32 下"`{q,e}` 必须全正"这一前提是否还成立 | 未查到 fp32 的 dqds 实证；[S20] 的所有实验都是 double。 |
| U11 | **RQI（Rayleigh 商迭代）** 与反迭代在本任务上的**实测对比** | 只做了机理判断（§3.6），**没有找到针对"已知 λ 精度 1e-6"场景的对比实验**。 |
| U12 | ELPA 是否有"只求 λ"的专用快速路径与倍率 | 未查到；[S25] 的 Table 2 是**含向量**的 SOLVE 阶段。 |

### 7.3 下一步应该实测的三件事（按性价比）

1. **hostsim 复现 n=256 的 1.8e5**，把失败拆成 `λ 误差 / 列碰撞 / Sturm 溢出` 三个来源（对应 U9）。
2. **在 fp32 下量 `‖VᵀV−I‖_F` 随 `gap` 的曲线**：验证 `≈ ε‖T‖/gap` 这条标度（对应 U4）。
3. **把 λ 相切 4 组**，只测 n=200/256，验证 §5.2 的 4× 与 §6.1 的 ≤2 次屏障（对应 U5）。

---

## 附录 A — 源清单（S1…S28）

| ID | 来源 | 年 | URL | 证据强度 |
|---|---|---|---|---|
| S1 | LAPACK 3.12.1 doxygen：`dlasq2`（"high relative accuracy… Used by sbdsqr and sstegr"） | 2025 生成 | https://www.netlib.org/lapack/explore-html/d4/d4b/group__lasq2_gad2bd91b6a5e4dcc4614d319951f11109.html | 源码文档 |
| S2 | LAPACK `dlasq1.f` 源文件（含 Fernando–Parlett 1994 出处） | 3.12 | https://www.netlib.org/lapack/lapack_routine/dlasq1.f | 源码 |
| S3 | LAPACK `dstemr.f` 源文件（dqds/bisection 二选一、RRR、twisted 分解四步 + 三篇原始文献） | 3.12 | https://www.netlib.org/lapack/lapack_routine/dstemr.f | 源码 |
| S4 | LAPACK `dstegr.f` 源文件（`JOBZ='N'`；`?stemr` 的兼容壳） | 3.12 | https://www.netlib.org/lapack/lapack_routine/dstegr.f | 源码 |
| S5 | LAPACK `dstebz.f` 源文件（二分、`RANGE='I'`、`ABSTOL`、Kahan 1966） | 3.12 | https://www.netlib.org/lapack/lapack_routine/dstebz.f | 源码 |
| S6 | Reference-LAPACK `SRC/dstein.f`（`ORTOL=1e-3`、`PERTOL=10·eps·|λ|`、滑窗 MGS、`MAXITS=5`） | master | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dstein.f | 源码 |
| S7 | LAPACK Users' Guide §2.4.4 对称特征问题 routine 表（xSTEBZ/xSTEIN/xSTEQR/xSTEDC） | 1999 | https://netlib.org/lapack/lug/node48.html | 官方文档 |
| S8 | LAPACK Users' Guide 驱动分类（EV/EVX/EVD/EVR；EVR "fastest… least workspace"） | 1999 | https://netlib.org/lapack/lug/node30.html | 官方文档 |
| S9 | LAPACK Users' Guide §3.4.3 分块特征算法（xSTEGR 原型） | 1999 | https://netlib.org/lapack/lug/node70.html | 官方文档 |
| S10 | Demmel, Marques, Parlett, Vömel, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*, SIAM J. Sci. Comput. 30(5)（= LAWN 183） | 2008 | https://netlib.org/lapack/lawnspdf/lawn183.pdf（PDF 取不回）；正文渲染：https://docslib.org/doc/4619963/performance-and-accuracy-of-lapacks-symmetric-tridiagonal | 论文正文（前 3 页） |
| S11 | Intel MKL `?stein` 手册（"**may not be orthogonal** to so high a degree of accuracy as … `?steqr`"） | 2010 版权 | https://www.smcm.iqfr.csic.es/docs/intel/mkl/mkl_manual/lse/functn_stein.htm | 官方文档 |
| S12 | Intel MKL `?syevr` 手册（dqds + RRR；部分谱走 stebz+stein；`abstol` 约束点积） | 2010 版权 | https://www.smcm.iqfr.csic.es/docs/intel/mkl/mkl_manual/lse/functn_syevr.htm | 官方文档 |
| S13 | Intel MKL `?syevd` 手册（`jobz='N'` → Pal-Walker-Kahan QL/QR；workspace 2n+1） | 2010 版权 | https://www.smcm.iqfr.csic.es/docs/intel/mkl/mkl_manual/lse/functn_syevd.htm | 官方文档 |
| S14 | Intel MKL `?stebz` 手册（abstol 语义；high relative accuracy） | 2010 版权 | https://www.smcm.iqfr.csic.es/docs/intel/mkl/mkl_manual/lse/functn_stebz.htm | 官方文档 |
| S15 | Eigen `SelfAdjointEigenSolver.h` 源码（`matrixQ` 传 `nullptr` 的只求值分支） | 5.0.1-dev | https://libeigen.gitlab.io/eigen/docs-nightly/SelfAdjointEigenSolver_8h_source.html | 源码 |
| S16 | Ipsen, *Computing an Eigenvector with Inverse Iteration*, SIAM Review 39(2) | 1997 | https://ipsen.math.ncsu.edu/ps/sirev_invit.pdf（PDF 被墙） | 二手片段 |
| S17 | Dhillon, *A New O(n²) Algorithm for the Symmetric Tridiagonal Eigenvalue/Eigenvector Problem*, PhD thesis, UC Berkeley（DTIC ADA637073） | 1997 | https://apps.dtic.mil/sti/tr/pdf/ADA637073.pdf（blocked） | 二手片段 |
| S18 | Dhillon & Parlett, *Orthogonal Eigenvectors and Relative Gaps*, SIAM J. Matrix Anal. Appl. 25(3):858–899（LAWN 154） | 2004 | https://doi.org/10.1137/S0895479800370111 ；https://netlib.org/lapack/lawnspdf/lawn154.pdf（超时） | 摘要/片段 |
| S19 | Giraud, Langou, Rozložník, *On the round-off error analysis of the Gram-Schmidt algorithm with reorthogonalization*（期刊版 CAMWA 50(7):1069–1075, 2005） | 2002/2005 | http://citeseerx.ist.psu.edu/viewdoc/summary?doi=10.1.1.8.1048 | 摘要 |
| S20 | Li, Gu, Parlett, *An Improved dqds algorithm*, arXiv:1209.5462v2 | 2014 | https://arxiv.org/abs/1209.5462 ；https://arxiv.org/html/1209.5462v2 | 论文正文 |
| S21 | Lo, Philippe, Sameh, *A Multiprocessor Algorithm for the Symmetric Tridiagonal Eigenvalue Problem*, SIAM J. Sci. Stat. Comput. 8(1) | 1987 | https://doi.org/10.1137/0908019（Cloudflare） | 摘要 |
| S22 | *Bisection is not Optimal on Vector Processors*, SIAM J. Sci. Stat. Comput. 10(1) | 1989 | https://epubs.siam.org/doi/10.1137/0910015 | 摘要片段 |
| S23 | Ishigami, Hasegawa, Kimura, Nakamura, *A Parallel Bisection and Inverse Iteration Solver for a Subset of Eigenpairs of Symmetric Band Matrices* | 2011 前后 | https://docslib.org/doc/3297230/a-parallel-bisection-and-inverse-iteration-solver-for-a-subset-of-eigenpairs-of-symmetric-band-matrices | 论文正文（前 4 页） |
| S24 | Lessig, *An Implementation of the MRRR Algorithm on a Data-Parallel Coprocessor*（Toronto TR） | — | https://www.dgp.toronto.edu/public_user/lessig/mrrr/data/mrrr_tr.pdf（PDF 被墙） | 二手片段 |
| S25 | Kůs et al., *Optimizations of the Eigensolvers in the ELPA Library*, arXiv:1811.01277（Table 2 阶段耗时） | 2019 | https://ar5iv.labs.arxiv.org/html/1811.01277 | 论文正文 |
| S26 | LAWN 172 摘要（Marques, Riedy, Vömel, SIAM J. Sci. Comput. 28(5):1613–1633）；ScaLAPACK MRRR, ACM TOMS 36(2), 2010（DOI 10.1145/1644001.1644002） | 2006 / 2010 | https://www.netlib.org/lapack/lawnspdf/lawn172.pdf（超时）；https://doi.org/10.1145/1644001.1644002 | 摘要 |
| S27 | *A Modified Inverse Iteration Method for Computing the Symmetric Tridiagonal Eigenvectors*, Mathematics 10(19):3636 | 2022 | https://www.mdpi.com/2227-7390/10/19/3636（403） | 二手片段 |
| S28 | *Optimizing Givens' Algorithm for Multiprocessors*, SIAM J. Sci. Stat. Comput. 9(5) | 1988 | https://doi.org/10.1137/0909039 | 摘要片段 |

---

## 附录 B — 给实现侧的三条硬约束（从文献直接落下来的）

1. **不要**把"每核一个 λ、独立反迭代"写进 kernel：`[官方文档]` [S11] 明确否定；`[源码]` [S6] 显示 LAPACK 自己必须按 λ 顺序做滑窗 MGS；与 n=256 的 1.8e5 实测一致。
2. **要**做"λ 相按索引切分"：`[源码]` [S5] 的 `RANGE='I'` + `[论文摘要]` [S21] 的 isolation 阶段 + `[论文正文]` [S23] 的多核并行二分，是同一条路；**`(d,e)` 只需 2044 B**（n=256 fp32），每核一份，零通信。
3. **如果**将来要动向量相：优先 **簇内 MGS（`dstein` 结构）+ 阈值按 fp32 放大到 ~1e-2‖T‖**，而不是全量 MGS（`2n³` ≈ 1.5 次三对角化，且 n 步串行）或 MRRR（`O(n²)` 但 fp32 正交性余量未知，[S3][S10][S26]）。
