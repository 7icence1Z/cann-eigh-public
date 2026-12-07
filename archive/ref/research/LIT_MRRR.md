# LIT_MRRR — MRRR / `dstegr` 文献检索报告

- 检索日期：2026-11-03
- 目标平台前提（由任务给出，未再验证）：昇腾 910B，40 AIV，1.8 GHz，UB 188416 B，**fp32**，**无跨核 allreduce，只有全价屏障**
- 判据：`|Δλ| ≤ 1e-4 + 1e-4|λ|`；`‖VᵀV−I‖_F ≤ 1e-4`；`‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`
- 本报告所有数字都标了来源。凡是我自己跑出来的，一律标 **[实测·本机]** 并给环境；凡是我只看到搜索摘要、没读到原文的，一律进 §7，**不写进结论**。

---

## §0 七行摘要

1. **MRRR 在 fp32 + 40 核无 allreduce 平台上"能用但不该用"**：它的并行结构（按特征值切分、零通信）几乎完美匹配你的硬件，但 fp32 下 `‖VᵀV−I‖_F` 在 n=256 会顶到 1e-4~3e-4，直接踩穿判据。
2. **它凭什么自动正交**：靠"相对精度"而不是 Gram–Schmidt——每个特征对的残差满足 `‖(T−λ̂I)v̂‖ = O(nε|λ̂|)`（相对残差，不是 `O(nε‖T‖)`），再配合表示树保证每个单例的**相对间隙** `relgap ≥ gaptol`，于是 Davis–Kahan 型估计给出 `sin∠ ≲ 1000·nε`，向量自动正交；列碰撞在这个机制下根本不发生。
3. **复杂度**：全部 n 个特征对 `O(n²)`、k 个 `O(nk)`、工作区 `O(n)`（对比 D&C 的 `O(n³)` + `O(n²)` 内存）。这是它唯一对 D&C 的**结构性**优势，在小 n 上体现不出来。
4. **能否按特征值切分零通信并行**：**能，但不是"任意切"**。表示树的每个节点内含一个全局 `LDLᵀ`（2n−1 个数）；只要每核冗余持有这份 (d,l)，则该节点下**每个特征对的求向量彼此零通信**。生成新表示（`dstqds`）和初始特征值近似是 O(n) 串行步，需要一次屏障；树深 `dmax` 决定屏障次数。
5. **与 D&C 的实测对比**：LAPACK 3.1 四算法基准（Demmel 2008）结论是"MR 几乎总是浮点运算最少，但 MFlop/s 最低，且**精度只有 O(nε)，DC/QR 是 O(√nε)**"；速度上 MR 在 n≥363 平均比 DC 快约 2×（比值中位数 2.0），但强依赖矩阵分布。
6. **三对角化占比**：文献数字是"**70–80%**"（QR/BI 时代，`O(n³)` 特征求解）；一旦换 `O(n²)` 求解器，n=8000 时三对角阶段只占 **1.2%**（17.6s / 1446s）。你测的 n=16 占 34% 属于小 n 正常现象，见 §5.3。
7. **最大不确定性**：LAPACK 官方文档**没有**任何"单精度不要用 MRRR"的明文警告；"fp32 不可靠"这个判断来自理论界 `1000nε` + Demmel 2008 的 `O(nε)` 与我的实测，**没有**官方背书。另外我给你的一手 fp32 数字是**在 CPU 上跑 LAPACK `sstemr`**，不是昇腾上跑你的 kernel。

---

## §1 Q1 — MRRR 的算法本质，以及它凭什么正交

### 1.1 三个部件

MRRR（Multiple Relatively Robust Representations，Dhillon & Parlett 1998–2004）是三件东西的组合，缺一不可：

**(a) 相对鲁棒表示 RRR（Relatively Robust Representation）**
把 `T − σI` 做 **不带开方的 `LDLᵀ` 分解**（即 `L` 单位下三角、`D` 对角）：`T − σI = LDLᵀ`。
它"相对鲁棒"的意思是：`L、D` 的**每一个元素**都能以**相对精度**算出来（向后误差与元素自身大小成比例，而不是与 `‖T‖` 成比例）。这一点是 qd 类算法（`dqds`/`dstqds`）的性质，不是一般 Cholesky 的性质。
来源：Parlett & Vömel, LWN 163, 2004, §2.1，<https://netlib.org/lapack/lawnspdf/lawn163.pdf>

**(b) 用 twisted factorization 求"FP 向量"（Fernando–Parlett vector）**
这是 MRRR 相对普通反迭代的**唯一实质改动**，也是"列碰撞"被消灭的地方。
对 `T − λ̂I` 做**扭结分解（twisted factorization）**：在第 `r` 行"扭"一下，
`T − λ̂I = L D Lᵀ` 被拆成前后两个 `LDLᵀ` 在一个**指定的 twist index r** 处拼接。取
`v̂ = (e_rᵀ (T−λ̂I)⁻¹)`（未归一化），则 `v̂` 可以用两次 O(n) 的三角回代直接得到，**O(n) 次运算、O(n) 内存**。
关键点：**第 r 个方程被"忽略"**——因为在 `T−λ̂I` 近奇异时，只有第 `r` 行那个方程是可以合法丢掉的，丢掉它之后剩下的方程组条件数良好，解出的 `v̂` 满足相对残差 `O(nε|λ̂|)`。
文献原话（Bientinesi–Dhillon–van de Geijn 2005, §3.1.2）："solving this equation is not straightforward: the trick is to figure out what equation to ignore in this nearly singular system. Unable to find a solution to this problem, current implementations of inverse iteration in LAPACK …"
<https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf>

**(c) 表示树（representation tree）**
算法对整谱反复做：给定表示 `LDLᵀ` 与索引集 `Γ` →
1. 用二分（bisection）把 `Γ` 内每个特征值精化到**相对精度** `|λ̂ᵢ − λᵢ| = O(ε|λ̂ᵢ|)`；
2. 按**相对间隙** `relgap(λ̂ᵢ) = min_{j≠i, j∈Γ} |λ̂ⱼ−λ̂ᵢ| / |λ̂ᵢ|` 分类：`relgap ≥ gaptol` 的是 **singleton**，否则归入 **cluster**；
3. singleton 直接出特征对（O(n) 一个）；cluster 则**平移** `σ ← μ`（μ 取在簇内部靠近簇的一端）后重新算一个 RRR，把簇递归下去。

表示树每往下一层，簇一定被"劈开"——因为平移后簇里至少有一个特征值贴近 0，它的**相对**间隙被放大，于是必然分裂出 singleton。
来源：Parlett & Vömel 2004 §2；Petschow–Bientinesi MR³-SMP 2010 §3（算法伪码 + 树图），<https://hpac.cs.umu.se/~pauldj/pubs/MR3-SMP-TR.pdf>

### 1.2 它凭什么自动正交（关键问答）

**不是**靠 Gram–Schmidt。文献把因果链写得很清楚：

> "The superior time complexity of the algorithm is achieved by **avoiding Gram–Schmidt orthogonalization, which in turn is the result of high relative accuracy in intermediate computations**."
> — Bientinesi, Dhillon, van de Geijn, SIAM J. Sci. Comput. 27(1):43–66, 2005, §3.1
> <https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf>

> "The difficulty of this task is that **each computed eigenvector tends to be corrupted by components from its neighbors**, leading to non-orthogonal vectors. One way to overcome this obstacle is to achieve highly accurate eigenpairs satisfying `‖(T−λᵢI)vᵢ‖ = O(nε|λᵢ|)`; the eigenpairs have a **relatively small residual norm with respect to |λᵢ|**. For a small eigenvalue λ, this is a much stronger demand on accuracy than the common condition `‖(T−λᵢI)vᵢ‖ = O(nε‖T‖)`."
> — Parlett & Vömel, LWN 163, 2004, §2
> <https://netlib.org/lapack/lawnspdf/lawn163.pdf>

逻辑链（四步，第 2/4 步有文献明文，第 3 步是标准扰动论）：

1. **相对残差**：twisted factorization 给出的 `v̂` 满足 `‖r‖ = ‖(T−λ̂I)v̂‖ = O(nε|λ̂|)`（相对残差）。
2. **相对间隙有下界**：表示树保证每个最终 singleton 的 `relgap ≥ gaptol`（LAPACK 取 1e-3 量级）。注意这是**相对**间隙，即间隙除以 `|λ̂|`——这正是"必须用 RRR 而不是用 `‖T‖` 缩放的绝对间隙"的原因；大矩阵里即使特征值均匀分布，绝对间隙在 n>1000 时也会小于 `1e-3‖T‖`（Bientinesi 2005 §3.1 有此论述）。
3. **Davis–Kahan 角度定理**：`sin∠(vᵢ, v̂ᵢ) ≲ ‖rᵢ‖ / (relgap·|λᵢ|) = O(nε/gaptol)`。即**每个向量自身的误差就小**，所以任意两个向量之间的内积自动小——正交性是**副产品**，不需要事后正交化。
4. **量化界**（唯一一处给出常数的地方）：
   > "the bounds on the residual norm and on the orthogonality are `nε` and **`1000 nε`**, respectively. In order to obtain accuracy similar to that of the best available methods, we need to trade the dependence on `n` by a dependence on `√n`. Furthermore, it is necessary to reduce the orthogonality by about three orders of magnitude."
   > — Petschow, Quintana-Ortí, Bientinesi, *Improved Accuracy and Parallelism for MRRR-based Eigensolvers — A Mixed Precision Approach*, SIAM J. Sci. Comput. 2014；arXiv:1304.1864 §3
   > <https://arxiv.org/abs/1304.1864>

**所以"列碰撞"为什么不会发生**：Sturm 二分 + 反迭代之所以在近特征值簇上产生近线性相关的列，是因为反迭代的向量由 `(T−λI)⁻¹` 的奇异方向主导，而截断误差由 `‖T‖` 缩放——两个相邻的 `λ` 只要相距远小于 `ε‖T‖`，反迭代给出的两个向量就被同一个奇异方向"吸"成同一个向量。MRRR 的做法是：**先平移，让簇里至少一个特征值贴近 0，从而其相对间隙被放大到 ≥ gaptol；再用相对精度求这个特征值（`|Δλ| = O(ε|λ|)`，而不是 `O(ε‖T‖)`）；再用 twisted factorization 只丢一个方程、保住 O(nε|λ|) 的相对残差**。只要 `nε/gaptol` 远小于 1，两个向量的夹角就远小于 1，内积 ≪ 1。

**注意这个机制的脆弱点**：整条链的分母是 `gaptol`，分子是 `nε`。
- 双精度：`nε/gaptol = 256·2.2e-16/1e-3 ≈ 5.6e-11`，乘上常数 1000 仍是 1e-8 量级 → 完美。
- 单精度：`nε/gaptol = 256·6e-8/1e-3 ≈ 1.5e-2`，量级直接进入 `1e-2`——这就是 §3 全部问题的根源。

### 1.3 复杂度：O(n²) 还是 O(n³)？

**O(n²)**，来自三篇互不依赖的来源：

- "Algorithm MR³ has a complexity of **O(n²)** operations for computing all eigenvalues and eigenvectors of a symmetric tridiagonal problem. Moreover the algorithm requires only **O(n)** extra workspace and can be adapted to compute any subset of k eigenpairs in **O(nk)** time."
  — Bientinesi et al. 2005，摘要，<https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf>
- "The Method of Multiple Relative Robust Representations (MRRR) computes the eigenvalues and eigenvectors of a m×m tridiagonal matrix in **O(m²)** time. It can be argued that this is within a constant factor of the lower bound…"
  — van de Geijn & Myers, *Advanced Linear Algebra: Foundations to Frontiers (ALAFF)*, Ch.10 enrichment, <https://www.cs.utexas.edu/~flame/laff/alaff/chapter10-MRRR.html>
- LAPACK `dstegr` 文档：兼容封装 `dstemr`，"The spectrum may be computed either completely or partially"（支持区间/索引子集）。
  <https://www.netlib.org/lapack/explore-html/d3/dbe/group__stegr_ga4e141f431b7b1d85b109fa904e35d4be.html>

对 D&C：**最坏 O(n³)**，且需要 `O(n²)` 额外内存；MRRR 是 `O(n)`。
> "all earlier stable parallel algorithms for the tridiagonal eigenproblem require O(n³) operations in the worst case, while some implementations, such as divide and conquer, have an extra O(n²) memory requirement."
> — Bientinesi et al. 2005，摘要

**对你的 n 范围的含义**：n ≤ 256 时 `O(n²)` 与 `O(n³)` 的差别只体现为常数因子（256³/256² = 256，但两边都在毫秒级）。**复杂度不是选择 MRRR 的理由，在这 6 个 n 上不是。**

### 1.4 `dstegr` / `dsteqr` / `dstedc` 的实测速度对比

**(a) 串行、2.4 GHz Pentium 4（Bientinesi et al. 2005, §4.2）**

| n | QR (`dsteqr`) | 二分+反迭代 (`dstebz`+`dstein`) | D&C (`dstedc`) | MRRR (MR³) |
|---|---|---|---|---|
| 2000 | 86 s | 106 s | 4 s | **0.8 s** |
| 4000 | 1099 s | 821 s | 24 s | **3.1 s** |

原文："…86 seconds for the QR algorithm, 106 seconds for bisection and inverse iteration, 4 seconds for the divide and conquer algorithm, but only .8 seconds for MR³. The timings for a matrix of size 4000 are 290 seconds for reduction and backtransformation, 1099 seconds for QR, 821 for bisection and inverse iteration… (24 s DC, 3.1 s MR³)"
<https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf>

**(b) 并行版（PMR³ vs ScaLAPACK PDSTEDC），同论文 Table 3/4**
n=15000、16 进程时，"算法花在三对角问题上的时间相对于 reduction+backtransformation **可以忽略**"。
n=8000、1 进程：reduction 1081 s + 三对角 **17.6 s** + backtransformation 348 s。

**(c) 精度（双精度，dense PMR³，Table 4，max 元素级）**

| n | RANDOM | UNIFORM | GEOMETRIC | CLUSTERED |
|---|---|---|---|---|
| 8000 正交性 | 7.7e-11 | 2.0e-11 | 7.7e-12 | 2.5e-15 |
| 8000 残差 | 3.7e-11 | 1.1e-11 | 1.5e-13 | 8.4e-16 |
| 15000 正交性 | 1.2e-10 | 1.0e-11 | 1.5e-11 | 1.7e-15 |
| 15000 残差 | 1.9e-10 | 5.2e-12 | 6.8e-14 | 2.3e-16 |

（双精度下 MRRR 的正交性漂亮得离谱——**这正是它在 fp32 下崩掉的反面证据**：这套机制全靠"寄存器里的 `ε`"。）

### 1.5 已知失败案例（文献里说得非常明确）

**失败模式 1：紧簇上无法保证正交（LWN 163，2004）**
> "We have discovered that **the MRRR algorithm can fail in extreme cases**. Roundoff error does not always come to rescue and **clusters of eigenvalues can agree to working accuracy**. In this paper, we describe and analyze these failures and various remedies."
> — Parlett & Vömel, LAPACK Working Note 163, UCB/CSD-04-1367, 2004
> <https://netlib.org/lapack/lawnspdf/lawn163.pdf> ／ 摘要页 <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2004/6206.html>

失败机理（该文 §4 的"被默认成立但在有限精度下会失效的假设"）：
- 假设"平移后簇内的最小特征值一定可分辨"——**不一定**；若簇内特征值在**工作精度下完全相等**，则任何平移都无法给出一个大相对间隙，表示树无法把簇劈开。
- 假设"twisted factorization 中 `D` 的元素不会下溢/损失"——**会**；`D` 中某个元下溢到 0 会让 FP 向量退化成只支撑在半个矩阵上的向量（这正是"两个近邻特征值算出同一个 twist index r ⇒ 得到同一个（近似）向量 ⇒ 列之间内积 → 1"的机制）。
- 补救方案：该文 §5 推荐**注入小的随机扰动**（"an approach that is based on small random perturbations and introduces artificial roundoff effects. This approach preserves the complexity of the original algorithm"）。LAPACK 里对应的就是 `DSTEMR` 的 `TRYRAC` 参数与 `DLARRR` 的鲁棒性判定。

**失败模式 2：`DSYEVR` 返回非正交向量（LAPACK bug report #151，2017）**
> "This bug is related to the splitting criterion used in DSTEMR… Based on the input variable TRYRAC, the subroutine DLARRR returns INFO=1 (this seems to contradict the expected behavior of DLARRR), which subsequently trigger[s]…"
> — Reference-LAPACK issue #151, <https://github.com/Reference-LAPACK/lapack/issues/151>
（我只读到检索摘要与页面开头，未读完整讨论线程 → §7）

**失败模式 3（本报告新增，[实测·本机]）：fp32 下的"正常失败"——不报错、静默超差。**
见 §3.4。`info = 0`，残差 `~5e-7`（很好），但 `‖VᵀV−I‖_F` 在 n=256 的结构化矩阵上到 `1.1e-4 ~ 3.3e-4`。**它不会告诉你它失败了。**

---

## §2 Q2 — MRRR 的并行性（对你最关键的一节）

### 2.1 并行度在哪：表示树就是任务图

MR³-SMP（Petschow & Bientinesi 2010/2011）把表示树的**每个节点当成一个任务**，任务分两类：

- **C-task**（cluster node）：输入 `(Γ_c, RRR)`，用 `dstqds` 生成子节点的新 RRR，再二分精化簇内特征值，输出子节点的 S-task / C-task。
- **S-task**（singleton node）：输入 `(Γ_s, RRR)`，为 `Γ_s` 里每个特征值算 FP 向量（每个 O(n)），写进 `Z` 的对应列。

> "Since the index sets `Γ_j` — associated to C-tasks and S-tasks that can be executed in parallel — are **disjoint, no data dependencies** [exist]…"
> "the output of Algorithm 1 forms a vector of k eigenvalues and a matrix of eigenvectors `Z ∈ R^{n×k}`. These data structures are **shared among all the tasks**…"
> — Petschow & Bientinesi, MR³-SMP, AICES-2010/10-2, §4.3.1
> <https://hpac.cs.umu.se/~pauldj/pubs/MR3-SMP-TR.pdf>

### 2.2 "一个核能不能独立算一个（或一批）特征对、完全不需要跟别人通信？"

**能。而且这是 MRRR 在你这个硬件上最强的性质。**

具体到数据依赖，一个 S-task 需要且只需要：
1. **该节点的那一份 RRR**：`d(1..n)` 与 `l(2..n)`，共 **2n−1 个数**；
2. **该节点负责的 Z 的列**（`n × |Γ_s|`）；
3. 自己那几个 `λ̂ᵢ`。

除此之外**不需要任何别的核的数据**。求一个特征对的 FP 向量是两次三角回代 = O(n)、纯前向/后向依赖、**零通信**。

对 n=256：一份 RRR 是 511 个 fp32 = **2044 B**。你要 40 个核各自冗余一份，总共 80 KB ——**远小于你的 188416 B UB**。也就是说：

> **"每核持一份全矩阵表示 + 各算各的列" 在内存上完全可行（2 KB/核），且这个广播只发生一次（每个树节点一次）。**

这正是 MRRR 相对于任何需要全局正交化（Gram–Schmidt / 全矩阵 `QR` / `SVD`）的方法的根本优势：**正交性来自每个核自己算的向量的相对精度，而不是来自核间的相互投影。**

### 2.3 哪些步骤需要"全局信息"？（你的核心疑问，直接回答）

你认为"`LDLᵀ` 分解是全局的，所以不能按特征值切分"——**这个担心方向对，但结论不对**。准确的说法是：

| 步骤 | 作用域 | 能否按特征值切分 | 通信 |
|---|---|---|---|
| 初始 RRR（`d`、`e` → `dstqds`/`dqds`） | **整矩阵 O(n)** | **不能**（一次性、串行 qd 递推） | 0（单核算完广播 2n 个数） |
| 初始特征值近似（bisection 全体） | **整谱** | **能**（每个 λ 独立 O(n)） | 0 |
| 分类 singleton / cluster（看 `relgap`） | **需要邻居的 λ** | 需要"本地排序 + 相邻间隙" | 一次屏障后各核读同一份 λ 数组即可 |
| 簇的平移 + 新 RRR（`dstqds`） | **整矩阵 O(n)** | **不能**（`dstqds` 是串行递推） | 0（单核算完广播） |
| 簇内特征值精化（bisection） | 簇内 | **能**（每个 λ 独立） | 0 |
| singleton 求 FP 向量 | 单个特征值 | **能**（完全独立） | **0** |
| 后处理（Z 归一化、符号） | 单列 | 能 | 0 |

**所以答案是：**
- **不能**"在算法开始前就把 n 个特征值任意切成 40 份、让 40 个核从头各跑一套 MRRR"——因为**每个核都需要同一个 `LDLᵀ`**，而那个 `LDLᵀ` 是由整条 `d,e` 递推算出来的、属于"全局表示"。如果让 40 个核各自只拿一段 `d,e` 去独立做，那它们解的是 40 个**不同的、互相耦合**的子问题，得到的向量不构成一个正交系。
- **能**"每个树节点做一次 `LDLᵀ` 广播（2n 个数），然后该节点下所有 singleton 的特征对完全按特征值切给 40 个核，零通信"。这正是 MR³-SMP 和 ParEig 的做法（ParEig 更进一步：**每个核冗余算全部特征值**，以避开通信）。

**文献对"全局信息"的明确态度（PGAS/分布式版本）**：
> "The tridiagonal matrix is **duplicated on all processors** and the **O(n²) eigenvalue computation is redundantly performed on all processors**, while the Givens rotations are directly applied on each processor to its part of Z. This accumu[lates]…"
> — Bientinesi et al. 2005, §2（描述 ScaLAPACK 的 `PDSTEBZ` 路线，同样思路）
>
> "The distributed-memory versions of MRRR aim at minimizing communication among processors while attaining an optimal balance of memory requirement. This approach comes at the expense of work load balancing, as **the division of work is performed statically**."
> — MR³-SMP §4.1

**对你的平台的直接映射**：你的痛点是"跨核同步只有全价屏障"。MRRR 的同步模式恰好是**每树层一次屏障**（把 2n 个数的 RRR 广播出去），层与层之间是树的结构。这一点比 D&C 的递归合并（每层都要合并子问题的正交基）**不差**，甚至更好。**问题不在同步，在精度。**

### 2.4 需要多少次同步？树深 `dmax` 是关键

屏障次数 = 表示树的**深度** `dmax` + 常数。

- 最坏情况（LAPACK 原生 `DSTEMR`，双精度）：**`dmax` 高达 21**，簇化率 ρ 平均 **0.7**。
  > "For DSTEMR, `dmax` was as high as 21 and clustering ρ was about 0.7 on average, which should be compared with the value of about 1.6·10⁻⁴ for the mixed precision solver."
- 改进参数后（扰动根表示 + 调小 `gaptol`）：**"For all but the Wilkinson type matrices, we have `dmax = 0` and as a consequence: no danger of failing to find suitable representations and embarrassingly parallel computation."**
  > — Petschow et al. 2014, §5.2，<https://arxiv.org/abs/1304.1864>

**含义**：`dmax = 0` 意味着**整棵树只有一层 ⇒ 一次表示生成 + 一次屏障，然后 n 个特征对全部并行**。这对 40 核是理想的。但 `dmax = 0` 的前提是"扰动 + 小 `gaptol`"，而小 `gaptol` 又会**放大** `nε/gaptol` 这个正交性误差项——**并行度和精度在 MRRR 里是同一个旋钮的两端**。这是本报告最重要的结构性发现之一。

### 2.5 文献里"按特征值分组、各组独立"的并行方案

有的，而且不止一个：

1. **MR³-SMP**（多核，task queue + bundling）：把节点映射成任务；`smax = ⌈#left / #threads⌉` 控制粒度；用"bundling"把多个 singleton 合成一个任务以避免粒度过细。报告了在 n=12,387 和 n=20,000 上 24 线程仍近线性加速，且**特征向量阶段加速比接近完美**。
   <https://hpac.cs.umu.se/~pauldj/pubs/MR3-SMP-TR.pdf>
2. **ParEig / PMR³**（分布式，MPI）：按叶子节点均分任务，"each processor will compute k/p eigenvectors"；"Due to communication overheads, we will not attempt to parallelize O(n) procedures, such as computing a single eigenvector or computing a new representation. Our strategy … will be to **divide the leaf nodes equally among** …"
   <https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf> §3.1.3
3. **GPU / 数据并行协处理器**（Lessig & Bientinesi, PPAM 2009）——**这个和 AIV 最像**：把"每个特征值一个 CUDA 线程"做映射，对 `sstemr` 取得 **10× 加速**。
   <https://hpac.cs.umu.se/~pauldj/pubs/MRRR-GPU.pdf>

   > 该文的对你的直接价值：它证明了"**一个特征对一个执行单元、零通信**"这个映射在数据并行加速器上是能落地的，不需要 allreduce。

4. **ScaLAPACK 的 MRRR**（Vömel, ACM TOMS 37(1), 2010）——我没读到原文，见 §7。

---

## §3 Q3 — fp32 下的 MRRR（决定性问题）

### 3.1 官方立场：**没有"单精度不要用 MRRR"的明文警告**

我把三个官方文档都读了：

- `SSTEGR` 文档（LAPACK 3.12.1）：**没有任何关于单精度精度的警告**。只有两句技术说明：① "SSTEGR is a compatibility wrapper around the improved SSTEMR routine"；② "the `ABSTOL` parameter no longer provides any benefit and hence is no longer used"；③ 要求 IEEE-754 的 Inf/NaN 语义。
  <https://www.netlib.org/lapack/explore-html/d3/dbe/group__stegr_gac1a2eeec27e6a2879e4fd3c8d880ee4a.html>
- `DSTEGR` 文档：同上（"compatibility wrapper around the improved DSTEMR"）。
  <https://www.netlib.org/lapack/explore-html/d3/dbe/group__stegr_ga4e141f431b7b1d85b109fa904e35d4be.html>
- LAPACK Users' Guide, "Symmetric Eigenproblems (SEP)"：对 RRR 驱动的评价是**正面的**——
  > "A **relatively robust representation** (RRR) driver (name ending -EVR) … It is **the fastest algorithm of all** (except for a few cases), and **uses the least workspace**."
  <https://www.netlib.org/lapack/lug/node30.html>

**所以：不能用"官方说单精度不能用"来支撑结论。** 官方唯一的暗示是参数层面的：

> LAPACK 对 `gaptol` 的默认值，**双精度用 1e-3，单精度用 3·10⁻³**。
> — Petschow et al. 2014, 脚注 9："For instance, LAPACK's DSTEMR uses 10⁻³, while SSTEMR uses 3·10⁻³." <https://arxiv.org/abs/1304.1864>

即 LAPACK 的作者们知道单精度需要不同调参，但**没有写进文档说它不可靠**。

### 3.2 理论界：`1000·n·ε`

唯一给出常数的地方就是 §1.2 引的那句：正交性界是 **`1000 nε`**。
代入 `ε_fp32 = 5.96e-8`：

| n | `1000·n·ε` (理论界) | 判据 `‖VᵀV−I‖_F ≤ 1e-4` | 比值 |
|---|---|---|---|
| 15 | 8.9e-4 | 1e-4 | 8.9× 超标 |
| 16 | 9.5e-4 | 1e-4 | 9.5× 超标 |
| 50 | 3.0e-3 | 1e-4 | 30× 超标 |
| 64 | 3.8e-3 | 1e-4 | 38× 超标 |
| 200 | 1.2e-2 | 1e-4 | 119× 超标 |
| 256 | 1.5e-2 | 1e-4 | 153× 超标 |

**注意这是理论上界，非常悲观**（标准做法：`nε` 的界在实测中通常被高估 1–3 个数量级）。但它说明：**fp32 下判据 1e-4 与 MRRR 的设计精度是"同一量级"，没有余量。** 这已经是"不能用同一套机制"的信号。

对照 D&C 的界：**`O(√n ε)`**（Demmel 2008 结论(4)：DC 与 QR 是 `O(√n ε)`，BI 与 MR 是 `O(nε)`）。`√256·6e-8 = 9.5e-7`，比 `1e-4` 小 100 倍。

### 3.3 文献实测：双精度很漂亮，单精度没人系统测过

Demmel–Marques–Parlett–Vömel (2008) 的综合评测只做了**双精度**：

> "(4) DC and QR are the most accurate algorithms with observed accuracy `O(√n ε)`. The accuracy of BI and MR is generally `O(n ε)`. (5) MR is preferable to BI for subset computations."
> — *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*, SIAM J. Sci. Comput. 30(3), 2008
> <https://escholarship.org/content/qt1xb5f86q/qt1xb5f86q_noSplash_46ddcac0cd3b9807057ee89f5f45654b.pdf>

明确点名"MRRR 精度不如 D&C/QR"的还有：
> "Like the MRRR algorithm, the me[thods]… Although fast, the solvers based on MRRR **do not deliver the same accuracy as competing methods like Divide & Conquer or the QR algorithm**."
> — Petschow et al. 2014, 摘要

单精度唯一可查的实测，是 GPU 那篇对 `sstemr` 的对比（n=128…1024，随机矩阵，**max 元素级正交性约 1e-5**）。该数字与我的实测在同一量级（见下），所以我采信其量级；但表头已丢，不引用具体单元格（→ §7）。
<https://hpac.cs.umu.se/~pauldj/pubs/MRRR-GPU.pdf>

### 3.4 **[实测·本机] fp32 `sstemr` 的真实行为**

> 这是本报告最直接的证据。环境：Windows x64 / Python 3 / numpy 2.5.3 / scipy 1.18.1（自带 LAPACK，单线程）/ `scipy.linalg.lapack.sstemr`（= `SSTEMR`，即 MRRR）与 `sstevd`（= `SSTEDC`，即 D&C），全程 **float32** 输入/输出。**这是 CPU 上的 LAPACK，不是昇腾上的你的 kernel**，但算法本身相同。

**(a) 三对角阶段：`‖ZᵀZ−I‖_F`（就是你判据 2 的那个量）**

随机三对角，6 个种子取**最差**：

| n | MRRR (fp32) 最差 | D&C (fp32) 最差 | 余量 |
|---|---|---|---|
| 15 | 1.14e-5 | 2.05e-6 | MRRR 有 8.8× 余量 |
| 50 | 3.62e-5 | 4.76e-6 | 2.8× |
| 64 | 3.32e-5 | 4.99e-6 | 3.0× |
| 200 | 3.21e-5 | 9.72e-6 | 3.1× |
| **256** | **6.77e-5** | 9.02e-6 | **1.5×**（贴近红线） |

(另一次独立取样的 6 个种子，n=256 的 MRRR 最差是 7.9e-5、4.3e-5、1.5e-5… 波动 3–4 倍，说明它**不稳定**，靠运气。)

**(b) 结构化矩阵才是真正的坑（fp32，n=64 / 256）**

| 矩阵族 | n | MRRR `‖ZᵀZ−I‖_F` | D&C | 判据 |
|---|---|---|---|---|
| `1-2-1`（`d=2, e=−1`，Clement/Laurent 型） | 64 | 6.9e-5 | 4.6e-6 | 过 |
| `1-2-1` | **256** | **1.10e-4** | 1.31e-5 | **不过** |
| graded（`d_i=10^{-3i/(n-1)}`，条件数 1e3） | 64 | 1.2e-5 | 4.1e-6 | 过 |
| graded | **256** | **1.25e-4** | 1.07e-5 | **不过** |
| Wilkinson 型（`d_i=|i−m|`） | 256 | 2.4e-5 | 7.8e-6 | 过（余量 4×） |
| **近退化簇**（`d≡1, e=1e-4`，256 个特征值挤在一起） | **256** | **2.72e-4** | 1.11e-5 | **不过，超 2.7×** |
| 近退化簇（`d≡1, e=1e-6`） | 256 | 9.65e-5 | 7.7e-6 | 勉强过 |

**(c) `info` 全为 0，残差极好**
所有 case 的 `‖TZ − ZΛ‖_F/‖T‖_F` 都在 `2e-7 ~ 8e-7`，`info = 0`。
**即：MRRR 在 fp32 下"成功地"给出了残差极好、但正交性超差的答案，且不报错。**

**(d) 速度（单线程 CPU，仅供量级参考，不可外推）**
n=256：MRRR 3.4–5.0 ms vs D&C 3.6–5.5 ms（**打平**）；n=64：MRRR 0.19 ms vs D&C 0.60 ms（MRRR 快 3×）；n=50：0.12 vs 0.26 ms。
**在你的 n 范围内，fp32 的 MRRR 没有明显的速度优势。**

### 3.5 §3 结论

1. **官方没禁止，但机制上 fp32 没有余量**：正交性界 `1000nε` 在 n=256 时是 `1.5e-2`，比判据松 150 倍；实测值 `1e-5~3e-4` 比界好 2 个量级，但**恰好横跨判据**。
2. **实测判定**：随机矩阵 n≤256 能过（余量 1.5–9×）；**结构化/近退化矩阵在 n=256 会过不去**（1.1e-4 ~ 2.7e-4）。判据是 12 格全过，**只要有一格不过就是 0 分**——这个风险不可接受。
3. **它与你的痛点恰好对位**：困扰你的场景（`o2=1.8e5` 的列碰撞）正是"近特征值簇"；而**近特征值簇恰恰是 fp32 MRRR 最弱的地方**（实测 2.72e-4，最差）。**MRRR 在小 n 的好矩阵上很好，在你最需要它的那个场景上最差。**
4. 文献给出的唯一解法是**混合精度**：输出用 fp32，内部（表示、二分、扭结回代）用双精度。
   > "For single precision input/output arguments, we obtain a solver that is **more accurate and faster than the original single precision solver**."（指 `SSTEMR`）
   > "our solver remains up to an order of magnitude faster than `SSTEDC`."
   > — Petschow et al. 2014, §5
   这在 910B 上意味着"fp32 硬件上跑 double/模拟双精度"，**代价未知且大概率吃掉全部收益**（该文的 quadruple 版本是"software-simulated"，比 `DSTEMR` 慢）。

---

## §4 Q4 — 与已知最优方案（D&C）的对比

### 4.1 权威对比：LAPACK 3.1 四算法基准（Demmel, Marques, Parlett, Vömel 2008）

这是**唯一一篇**在统一测试集（含"实践矩阵"和"合成刁钻矩阵"两类）、多种硬件上系统比较 QR / BI / DC / MR 的论文。
<https://escholarship.org/content/qt1xb5f86q/qt1xb5f86q_noSplash_46ddcac0cd3b9807057ee89f5f45654b.pdf>

其摘要的五条结论（原文）：
1. "DC and MR are generally much faster than QR and BI on large matrices."
2. "MR almost always does the **fewest floating point operations**, but at a **lower MFlop rate** than all the other algorithms."
3. "The exact performance of MR and DC **strongly depends on the matrix at hand**."
4. "DC and QR are the most accurate algorithms with observed accuracy `O(√n ε)`. The accuracy of BI and MR is generally `O(n ε)`."
5. "MR is preferable to BI for subset computations."

补充（该文正文的复杂度拟合）：MR 约 `O(n^2.2)`、DC 约 `O(n^2.5)`、QR 约 `O(n^2.9)`、BI 约 `O(n^2.9)`；DC/MR 时间比在 n≥363 的矩阵上 **最小 0.18、中位数 2.0、最大 12**（即**中位数上 DC 比 MR 慢 2×**，但最好情况下 DC 快 5×，最坏慢 12×）。

工作区（该文 Table）：MR 实数 `18n` / 整数 `10n`；DC 实数 `1+4n+n²` / 整数 `3+5n`。**DC 是 O(n²) 内存，MRRR 是 O(n)。** 这一条对 UB=188416 B 有实际意义：n=256 时 DC 要 `256²×4 = 262144 B` 的 `Z` 之外的额外工作区，**超过你的 UB**；MRRR 只要 `18×256×4 ≈ 18 KB`。

### 4.2 并行版本对比（Bientinesi et al. 2005，dense PMR³ vs ScaLAPACK）

| n | 进程数 | reduction | 三对角 (MR³) | backtransform | 总时间 | ScaLAPACK QR |
|---|---|---|---|---|---|---|
| 8000 | 1 | 1081 s | 17.6 s | 348 s | 24.1 min | 100 min |
| 15000 | 16 | — | — | — | 546 s（含 reduction+backtrans） | — |

<https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf> Table 3 / §4.2
（该文还给出 n=128,000、256 进程、每进程 2 GB 上 8 小时跑完的纪录。）

### 4.3 混合精度 MRRR vs `SSTEDC`（fp32 输入/输出，最贴近你的场景）

> "for all but the Wilkinson type matrices, our solver is faster than `SSTEMR`… For all other matrices, which do not allow such extensive deflation, our solver is faster than `SSTEDC`."
> "our solver remains **up to an order of magnitude faster than `SSTEDC`**."
> "As depicted in Figs. 5.1(c)–(d), our routine is not only as accurate as desired but it is **the most accurate one**."
> — Petschow et al. 2014, §5，<https://arxiv.org/abs/1304.1864>
（硬件：4×8 核 Intel Xeon X7550 @2.0 GHz，MKL BLAS 12，LAPACK 3.4.2）

**注意这个结论的适用条件**：它是"**用双精度内部算 fp32 输出**"的定制实现，不是 LAPACK 的 `sstegr`。它同时在速度和精度上超过 `sstegr` 和 `sstedc`——说明 **`sstegr` 是这条技术路线里最差的那个配置**（纯 fp32 + LAPACK 的 `gaptol=3e-3`）。

### 4.4 **[实测·本机] fp32 下 D&C 与 MRRR 的直接对拍**（n 范围和硬件同 §3.4）

| 指标 | MRRR (fp32) | D&C (fp32) | 谁赢 |
|---|---|---|---|
| 正交性 `‖ZᵀZ−I‖_F`，随机 n=256 | 1.5e-5 ~ 7.9e-5（不稳） | 8.5e-6 ~ 9.7e-6（稳） | **D&C 赢 5–10×** |
| 正交性，结构化 n=256 | **1.1e-4 ~ 2.7e-4（超判据）** | 7.8e-6 ~ 1.3e-5 | **D&C 决定性胜出** |
| 残差 `‖TZ−ZΛ‖/‖T‖` | 2e-7 ~ 8e-7 | 1.6e-7 ~ 6e-7 | 平 |
| 时间 n=256（单线程 CPU） | 3.4–5.0 ms | 3.6–5.5 ms | 平 |
| 时间 n=64 | 0.19 ms | 0.60 ms | **MRRR 赢 3×** |
| 额外工作区 | O(n)（`18n` 实数） | O(n²) | **MRRR 决定性赢出** |

**结论**：在你的 6 个 n 上，**fp32 的 MRRR 相对 D&C 的唯一硬优势是 O(n) 内存**；精度输，速度打平或小 n 略赢。而你已经有的 D&C 实测 `o2 = 0.102`（虽然我不确定这个 `o2` 的定义，见 §7）——若它对应 `‖VᵀV−I‖_F`，那说明你当前 D&C 的正交性比 LAPACK `sstedc` 的 9e-6 差 4 个量级，**那是你的 D&C 实现/三对角化的问题，换 MRRR 治不了**（见 §6）。

---

## §5 Q5 — 三对角矩阵本身的求法（TRIDIAG 之前）

### 5.1 标度律：为什么占比强烈依赖 n

对称（非 Hermitian）情形：
- Householder 三对角化：**`4/3 n³`** flops（约一半能进 BLAS-3）
- 反变换（backtransformation）：**`2n²k`** flops（k=n 时 `2n³`，BLAS-3）
- 三对角特征求解：QR/BI 是 `O(n³)`；**DC 是 `O(n³)` 但常数小且有 deflation**；**MRRR 是 `O(n²)`**

> "For an n×n matrix, the reduction and backtransformation phases require `O(n³)` arithmetic operations **each**."
> — Bientinesi et al. 2005, §1

于是"三对角阶段占比" = `STE成本 / (4/3 n³ + 2n³k + STE)`：
- 用 MRRR（`O(n²)`）：占比 ∝ `n²/n³ = 1/n` → n 越大占比越小；
- 用 QR/BI（`O(n³)`）：占比趋于常数（且可能 > 50%）；
- **在小 n（16 这种）**：分子分母都是几千 flops，常数因子决定一切，占比可以任意大。

### 5.2 文献数字

| 情形 | 三对角阶段占比 | 来源 |
|---|---|---|
| 大 n，用 **QR 或 BI** 做三对角求解 | **"nearly 70–80% of the total time"** | Bientinesi et al. 2005 §1 |
| n=8000，用 **MR³** | **1.2%**（17.6 s / 1446 s） | 同上 Table 3 |
| n=15000，16 进程，**PMR³** | "**negligible**"（可忽略） | 同上 §4.2 |
| 一般论述 | "for computing eigenvectors, QR exhibits a true `O(n³)` complexity … **the solution of the tridiagonal problem using QR can outweigh the reduction phase by far**" | Willems & Lang, *A Framework for the MR³ Algorithm*, TR 11/21, Wuppertal 2011（**搜索摘要，未读原文 → §7**） |

还有一条对你很重要的旁证（表明这不是理论玩具）：
> "on a 2.4 GHz Intel Pentium 4 processor the tridiagonal reduction and backtransformation of a 2000×2000 dense matrix takes about 32 seconds"（而 QR 求三对角要 86 s）
> — Bientinesi et al. 2005 §1

### 5.3 为什么你测到 n=16 占 34%（这个数字是合理的）

- n=16：三对角化 `4/3·16³ ≈ 5458` flops；反变换 `2·16³ = 8192` flops；一个 n=16 的 D&C 三对角求解总共也就 `~10⁴` flops 量级。**34% 完全在正常范围内**，不需要解释成"实现有 bug"。
- 但**这个 34% 不能作为"平台特性"外推到 n=256**：按 `1/n` 律，n=256 时若三对角求解是 `O(n²)·c`，占比会降到几个百分点。**你真正的问题不是三对角化占比，而是三对角求解在 fp32 下的正交性。**
- 反过来看：**三对角化占 34% 这件事本身是"好消息"**——它说明你的三对角求解阶段只花了 2/3 的时间，而文献里大 n 用 MRRR 时这个比例是 98.8%。也就是说**你的 kernel 的时间分布与"大 n + O(n²) 求解器"的文献图像相反**，这是小 n 的必然结果，不是病。

---

## §6 落地建议

### 6.1 明确回答："能否按特征值切分给不同核"

**分三层回答，请直接采信：**

1. **"把 n 个特征值切成 40 段，每核独立跑一套 MRRR"——不能。**
   理由：MRRR 的每个特征向量都依赖**同一个** `T−σI = LDLᵀ`（2n−1 个数），这个 `LDLᵀ` 是从**整条** `d,e` 用串行 qd 递推算出的（`dstqds` 是"fast but inherently sequential O(n) algorithm"，MR³-SMP §3 原文）。拿一段 `d,e` 去独立算，解的是不同的子问题，向量之间不构成正交系。

2. **"每核冗余持有一份 2n 个数的 `LDLᵀ`，然后按特征值切分特征对"——能，且零通信。**
   这是文献里所有并行 MRRR（PMR³ / MR³-SMP / GPU 版）的实际做法。对 n=256，每核 2 KB，40 核 80 KB，你的 188416 B UB 装得下。
   **步数**：`dmax+1` 次"生成表示 + 广播 2n 个数"（一次全价屏障/层），其余全部零通信。

3. **但（2）对你没用，因为 fp32 会踩穿判据。** 见 §3.5 与 §6.2。

### 6.2 推荐的路线（按优先级）

**路线 A（推荐，成本最低）：保住 D&C，把力气花在三个具体缺陷上。**

理由链：
- 你的 D&C 已经在 n=256 上有 `o2 = 0.102`（按你的说法"很好"），而 D&C 在 fp32 的文献实测正交性是 `O(√n ε)`，`sstedc` 实测 `9e-6`。[实测·本机]
- MRRR 换不来精度（§3.5），换不来速度（§4.4 打平），**只换来 O(n) 内存**。
- 而你的 UB 是 188 KB，n=256 的 D&C 工作区需求 `n²·4 = 256 KB` **超出 UB** ——这是你唯一真实需要 MRRR 的地方。**如果 D&C 的 O(n²) 工作区真的装不下，才值得为 MRRR 付代价。**

三个具体缺陷，按收益排序：
1. **近退化簇的正交性**：这是你 `o2=1.8e5` 的根源。D&C 的正交性来自"子问题基正交 + 合并用正交变换"，本身不会退化；若退化，几乎一定是**合并步骤的 deflation 判据**用错了（用 `‖T‖` 缩放而不是相对判据），或者**排序/符号**处理有 bug。**先用 LAPACK `sstedc` 在 n=256 上复算一遍你对拍的同一个矩阵**，把 `9e-6` 和你的 `o2` 对齐，就能定位是判据还是实现。
2. **三对角化占 34%**：n=16 时这是正常值，别优化它。
3. **12 格全过**：把 n=15/16/50/64/200/256 的 `o2` 逐格打表，找出**哪一格**最先破线；如果破线的是 n=200/256 而 n≤64 都过，那说明误差随 n 增长——正好是 `√n·ε` 的形状，**可以从判据反推你还能承受多大的 n**。

**路线 B（若必须更省内存 / 若 n 要涨到 1000+）：MRRR + 混合精度，但只在必要处用双精度。**
- 只把 `dstqds` 生成表示、bisection 精化、twisted 回代这三处用 fp64（或 fp32 双字/Dekker 补偿），`Z` 的存储与后处理仍用 fp32。
- 文献依据：`SSTEMR` 的失败正是"内部精度 = 输出精度"；抬高内部精度后 "more accurate and faster than the original single precision solver"。<https://arxiv.org/abs/1304.1864>
- **代价必须先在 host 上估**：在 n=256 上把三处换成 fp64 跑一遍，看时间涨多少。如果涨 3× 以上，这条路在你的 1.8 GHz / 40 核上就打不过 D&C 了。

**路线 C（不推荐）：照搬 LAPACK `sstemr` 的纯 fp32。**
- 实测在 n=256 的近退化/结构化矩阵上 `‖VᵀV−I‖_F = 1.1e-4 ~ 2.7e-4`，**12 格必然破线**。
- 而且 `info = 0`，不会报错——你会得到一个"看起来对、判据不过"的 kernel，排查成本极高。

### 6.3 若你决定试 MRRR，参数该取什么（有文献依据的）

| 参数 | 建议值 | 依据 |
|---|---|---|
| `gaptol` | fp32 输出 + fp64 内部时取 `1e-3`；纯 fp32 时 LAPACK 用 `3e-3` | Petschow 2014 脚注 9 |
| 根表示扰动 ξ | `ξ ≈ ε_out`（即 fp32 的 6e-8） | Petschow 2014 §3.2："about half of the digits in each entry of the representation are chosen randomly" |
| `dmax` 期望 | 若扰动+调 `gaptol` 到位，**大部分矩阵 `dmax = 0`**（一层屏障搞定） | Petschow 2014 §5.2 |
| 精度自检 | 不要信 `info`；**必须在 kernel 里算 `‖VᵀV−I‖_F` 并回读** | 本报告 §3.4(c) |
| 双向安全网 | 若 `‖VᵀV−I‖_F > 3e-5`（判据的 1/3），回退到 D&C 或做一次 MGS 重正交 | **本报告推论，无文献依据 → §7** |

---

## §7 未证实 / 查不到 / 需你确认

1. **"官方说单精度不要用 MRRR"——查不到。** 我把 `SSTEGR`/`DSTEGR` 文档和 LAPACK Users' Guide 的 SEP 章节都读了，**没有这句或等价的话**。唯一的暗示是 `gaptol` 默认值不同（`SSTEMR` 用 3e-3，`DSTEMR` 用 1e-3），出自 Petschow 2014 脚注 9。**如果你的决策依赖"官方警告"这个前提，该前提不成立。**
2. **Dhillon 的博士论文与 Dhillon–Parlett 的 LAA 2004 原文没读到。** `https://www.cs.utexas.edu/~inderjit/public_papers/reptree.pdf` 抓取返回空正文（HTTP 200 但无内容），`r.jina.ai` 也未取到。§1 中所有来自该文的论断我都改标为 Bientinesi 2005 / Parlett–Vömel 2004 的转述。**RRR 的正式定义、twist index 的选取规则、相对鲁棒性的定理形式，我都没有一手确认。**
3. **twisted factorization 的具体构造（如何"扭"、`D` 的元素如何拼）我没读到一手推导**，只有 Bientinesi 2005 §3.1 与 MR³-SMP §3 的定性描述。§1.1(b) 的公式是我基于这些描述复述的，**符号约定可能与原文不同**。相关一手文献：Willems & Lang, *Twisted Factorizations and qd-Type Transformations for the MR³ Algorithm*, SIMA 33(2):523–553, 2012 — **未读**。
4. **Vömel, "ScaLAPACK's MRRR Algorithm", ACM TOMS 37(1):1–35, 2010 — 未读**，只在 MR³-SMP 与 Petschow 2014 的参考文献与引用句中出现。§2 关于分布式通信模式的说法来自 MR³-SMP 的转述。
5. **Willems & Lang 的技术报告（TR 11/21, Wuppertal 2011）只看到搜索摘要**，§5.2 表格最后一行是摘要级引用。
6. **Reference-LAPACK issue #151 只读到摘要与前 200 行**（GitHub 页面正文被截断）。"`DLARRR` 返回 `INFO=1` 触发该 bug"这个机理来自摘要文字，**修复状态与影响版本未知**。
7. **GPU 论文 Table 1 的单元格没有可靠读出**（markdown 提取丢表头，列含义无法确定）。我采用的只有两个量级结论：`sstemr` 单精度正交性 ~1e-5（n=128…1024 随机阵）、对 `sstemr` 的 10× 加速。
8. **你自己的 `o2` 指标定义我不知道。** D&C 的 0.102 与 BI 的 1.8e5 看起来不是 `‖VᵀV−I‖_F`（LAPACK D&C 在 n=256 上实测是 9e-6）。**请确认 `o2` 是否已归一化/取过 log/除以了列数**，否则 §4.4 与 §6.2 的对齐方式需要重算。
9. **§6.3 表格最后一行（3e-5 的自检阈值）是我的工程推论，不是文献结论。**
10. **我没有在昇腾 910B 上跑过任何东西。** 本报告所有 [实测·本机] 数字来自 x86 CPU + LAPACK（OpenBLAS），指令集、舍入模式（是否 FTZ/DAZ）、`fp32` 是否真的走 FMA 都与 AIV 不同。**AIV 若默认 flush-to-zero，§3.4 的下溢类失败会比 CPU 上更早出现**（LWN 163 §4 的失败模式之一就是 `D` 元素下溢）。
11. **未检索**：MRRR 在 ARM/其他 NPU 上的移植；`stemr` 的 WGMMA/向量化实现；你所在比赛的往年题解。这几条不影响主结论。

---

## 附录 A — [实测·本机] 的复现方法

环境：Windows x64，Python 3，numpy 2.5.3，scipy 1.18.1（内置 LAPACK，**单线程**），无 BLAS 多线程。

调用：`scipy.linalg.lapack.sstemr(d32, e32_padded, range=0, ...)` 对应 `SSTEMR`（MRRR）；
`scipy.linalg.lapack.sstevd(d32, e32, 1)` 对应 `SSTEDC`（D&C）。
所有输入 `d,e` 与输出 `w,z` 均为 `float32`；度量在 `float64` 中累加。

度量定义（与你判据 2 一致）：
```
orthF = ‖ZᵀZ − I‖_F          # 这就是判据 ‖VᵀV−I‖_F
orthMax = max_{i≠j} |(ZᵀZ)_ij|
resid  = ‖T Z − Z diag(w)‖_F / ‖T‖_F
evcheck= max |Zᵀ T Z − diag(w)| / ‖T‖     # 交叉校验，确认 Z 与 w 配对正确
```
矩阵族：`rand`（`d,e ~ U(−1,1)`，6 个种子）、`1-2-1`（`d=2,e=−1`）、`wilk`（`d_i=|i−m|, e=1`）、`graded`（`d_i=10^{−3i/(n−1)}, e=1e-2`）、`clustered`（`d≡1, e=1e-4 或 1e-6`）。

正确性自检：`dstemr`、`sstev`、`sstevd` 三者在同一 `(d,e)` 上给出的特征值与 `numpy.linalg.eigvalsh` 一致到 1e-8 相对，确认调用约定无误；`evcheck` 全程 ≤1.1e-6，确认 `Z` 的列与 `w` 正确配对。

---

## 附录 B — 一手来源清单（我实际读过的）

| # | 文献 | 年 | 作者 | URL | 读法 |
|---|---|---|---|---|---|
| 1 | LAPACK Working Note 163: How the MRRR Algorithm Can Fail on Tight Eigenvalue Clusters | 2004 | Parlett & Vömel | <https://netlib.org/lapack/lawnspdf/lawn163.pdf> | 全文 |
| 2 | A Parallel Eigensolver for Dense Symmetric Matrices Based on MRRR | 2005 | Bientinesi, Dhillon, van de Geijn | <https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf> | 全文 |
| 3 | Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers | 2008 | Demmel, Marques, Parlett, Vömel | <https://escholarship.org/content/qt1xb5f86q/qt1xb5f86q_noSplash_46ddcac0cd3b9807057ee89f5f45654b.pdf> | 摘要+结论+表 |
| 4 | Improved Accuracy and Parallelism for MRRR-based Eigensolvers — A Mixed Precision Approach | 2014 | Petschow, Quintana-Ortí, Bientinesi | <https://arxiv.org/abs/1304.1864> | 全文 |
| 5 | MR³-SMP: A Symmetric Tridiagonal Eigensolver for Multi-Core Architectures | 2010/2011 | Petschow, Bientinesi | <https://hpac.cs.umu.se/~pauldj/pubs/MR3-SMP-TR.pdf> | 全文 |
| 6 | On Parallelizing the MRRR Algorithm for Data-Parallel Coprocessors | 2009 | Lessig, Bientinesi | <https://hpac.cs.umu.se/~pauldj/pubs/MRRR-GPU.pdf> | 全文（表头丢失） |
| 7 | LAPACK `DSTEGR` 文档 (3.12.1) | 2025 | netlib | <https://www.netlib.org/lapack/explore-html/d3/dbe/group__stegr_ga4e141f431b7b1d85b109fa904e35d4be.html> | 全文 |
| 8 | LAPACK `SSTEGR` 文档 (3.12.1) | 2025 | netlib | <https://www.netlib.org/lapack/explore-html/d3/dbe/group__stegr_gac1a2eeec27e6a2879e4fd3c8d880ee4a.html> | 全文 |
| 9 | LAPACK Users' Guide — Symmetric Eigenproblems (SEP) | 1999 | netlib | <https://www.netlib.org/lapack/lug/node30.html> | 全文 |
| 10 | ALAFF Ch.10 enrichment: MRRR | 2018 | van de Geijn, Myers | <https://www.cs.utexas.edu/~flame/laff/alaff/chapter10-MRRR.html> | 全文 |
| 11 | Reference-LAPACK issue #151: DSYEVR returns non-orthogonal vectors | 2017 | GitHub | <https://github.com/Reference-LAPACK/lapack/issues/151> | 部分 |
