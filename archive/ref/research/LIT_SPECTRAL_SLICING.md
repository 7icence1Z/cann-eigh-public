# LIT_SPECTRAL_SLICING —— "高并行、几乎零同步"的特征值算法文献检索

> 检索日期：2026-11-03　｜　检索人：文献检索型研究代理
> 目标平台：昇腾 910B，40 AIV @1.8 GHz，UB 188416 B，fp32
> 平台硬约束（本题设定）：**无跨核 allreduce；跨核同步只有全核屏障（0.5~5 µs，代价未公开）；无跨核归约原语**
> 任务：实数对称 eigh，n = 15/16/50/64/200/256，batch 1~4
> 判据：`|Δλ| ≤ 1e-4 + 1e-4|λ|`；`‖VᵀV−I‖_F ≤ 1e-4`；`‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`

**引用规则**：本文每条结论都标注来源 URL + 年份 + 作者/机构；带 `[原文]` 的是逐字抄录，带 `[推导]` 的是本文基于文献的推算（已标明），带 `[未证实]` 的进 §6。**没有编造任何论文、DOI 或数字。**

---

## §0 七行摘要

1. **有。** 最契合"高并行 + 几乎零同步"的是 **"三对角化 → Sturm 二分只求 λ（按特征值完全并行、零同步）→ 已知 λ 做独立移位反迭代求 v（按特征向量完全并行、零同步）"** 这条路线——它不是什么冷门新算法，而是 **LAPACK 官方 `xSTEBZ` + `xSTEIN` 的现成设计**（Reference-LAPACK，1970s–2006）。
2. **FEAST 并行度最高（L1 区间 / L2 轮廓点 / L3 右端项三级），但每轮必须解 8 个复数移位稠密线性方程组**，其代价与串行深度在"无 allreduce、无归约原语"的平台上不可接受，fp32 下更是要 4 倍复数膨胀。
3. **谱切片 + 多项式滤波在计算形状上是纯 `A·X`（GEMM）**，对 Cube 单元最友好，但它为保正交性必须每轮做 2~3 次全局内积归约（EVSL 用 2 步 CGS + DGKS），归约 = 屏障。
4. **"先求 λ 再独立求向量"是 LAPACK 的标准做法**，但独立反迭代的正交性只能保证到 `|ẑᵢᵀẑⱼ| = O(ε‖A‖/gap)`，谱簇内会崩——LAPACK 自己就是靠"按 gap 阈值局部再正交"（`ORTOL = 1e-3·‖T‖₁`）来兜底。
5. **Sturm 二分的每个特征值都可以完全独立**（每个核自持一份 2 KB 的三对角 T，零同步），n=256 全谱在 1e-4 判据下只需 **≈15 次二分迭代**（[推导]，见 §4.4）。
6. **可行性排序（§5）**：P0 = 二分 λ + 独立反迭代 v（同步 0~2 次）；P1 = 三对角 Rayleigh 商迭代（同步 0~2 次 + 更多串行步）；P2 = 多项式滤波子空间迭代（同步 ~20~60 次）；P3 = FEAST（同步 ≥10×Nc 次且需稠密复 LU，判死）。
7. **最大不确定性**：n=256 时 `Q`（256×256 fp32 = 262144 B）**装不进 UB 188416 B**，回代 `V = Q·Y` 这一段的搬运/带宽代价，文献里没有任何 fp32 实测可供引用。

---

## §1 Q1 — FEAST 特征值求解器

### 1.1 算法结构：contour integration + 子空间迭代（是）

FEAST 的原始出处是 Eric Polizzi（UMass Amherst）2009 年的物理论文：

> **E. Polizzi, "Density-matrix-based algorithm for solving eigenvalue problems", Phys. Rev. B 79, 115112 (2009)**
> DOI: <https://doi.org/10.1103/PhysRevB.79.115112>
> 摘要（[原文]，经 APS 页面）："A fast and stable numerical algorithm for solving the symmetric eigenvalue problem is presented. The technique deviates fundamentally from the traditional Krylov subspace iteration based techniques (Arnoldi and Lanczos algorithms) or other Davidson-Jacobi techniques..."

理论分析（这是回答"它到底是什么算法"的最权威一篇）：

> **P. T. P. Tang, E. Polizzi, "FEAST as a Subspace Iteration Eigensolver Accelerated by Approximate Spectral Projection", SIAM J. Matrix Anal. Appl. 35(2), 354–390 (2014)**；预印本 arXiv:1302.0432（2013-02 提交，2014-01 修订）
> <https://arxiv.org/abs/1302.0432>
> `[原文]` "we show that the FEAST algorithm can be understood as an **accelerated subspace iteration algorithm in conjunction with the Rayleigh-Ritz procedure**. The novelty of FEAST lies in its accelerator which is a **rational matrix function that approximates the spectral projector** onto the eigenspace in question. ... This paper shows that **FEAST is resilient against rounding errors**..."

所以结构是三层：

| 层 | 内容 | 数学 |
|---|---|---|
| ① 谱投影 | `P = (1/2πi) ∮_Γ (zI−A)⁻¹ dz` | Cauchy 积分公式（密度矩阵/预解式） |
| ② 数值求积 | 沿复围线 Γ 取 Nc 个求积节点 z_j，权重 w_j | Gauss / Trapezoidal / **Zolotarev** |
| ③ 子空间迭代 | `Y = Σ_j w_j (z_j I − A)⁻¹ X`；`[V,Λ] = RayleighRitz(Y)`；`X ← V` | 加速子空间迭代 |

关键实现细节（`[原文]`，FEAST v4.0 User Guide，见下）：

> "FEAST's main computational task consists of a **numerical quadrature computation that involves solving independent linear systems along a complex contour, each with multiple right hand sides**."

### 1.2 并行度来源：三级，其中 L1/L2 确实是"完全独立"

最直接的证据来自 FEAST 官方 features 页（逐字抄录）：

> **FEAST Eigenvalue Solver — Features**, Eric Polizzi's Research Lab, UMass Amherst
> <https://feast-solver.org/features.htm>（访问于 2026-11-03）
>
> `[原文]` "Can exploit natural parallelism at three different levels:
> - **L1. search intervals can be treated separately (no overlap);**
> - **L2. linear systems can be solved independently across the quadrature nodes of the complex contour;**
> - **L3. each linear system with multiple right-hand-sides can be solved in parallel.**
> Parallel resources can be placed at all three levels simultaneously in order to achieve scalability and optimal use of the computing platform."

同一结论在 SC'16 论文里再次确认：

> **J. Kestyn, V. Kalantzis, E. Polizzi, Y. Saad, "PFEAST: A High Performance Sparse Eigenvalue Solver Using Distributed-Memory Linear Solvers", SC'16 (2016)**
> DOI: <https://doi.org/10.1109/SC.2016.15>
> `[原文]` "The FEAST algorithm and eigensolver for interior eigenvalue problems **naturally possesses three distinct levels of parallelism**."

**所以"多个 contour 点可以完全独立算"是对的，而且这是 FEAST 的立身之本。** 题设里的直觉完全成立。

默认参数（`[原文]`，FEAST v4.0 User Guide §4.2 "Search contour"）：

- 默认 **Nc = 8 个半轮廓点**（`fpm(2)=8`），Gauss 求积，椭圆比 `fpm(9)=0.30`；
- `[原文]` "Scalability performances will be optimal here when the number of MPI processes `<np>` reaches the **number of contour points**（provided by the default value `fpm(2)=8`）"

即：**FEAST 的自然并行度 ≈ Nc ≈ 8~16**。它有 40 个核，L2 只能喂饱 8~16 个，剩下的要靠 L3（按右端项分）继续切。

### 1.3 需要多少次同步？

文献里 **没有任何一篇给出 FEAST 的 barrier 计数**（这是 §6 的明确缺口）。但从结构可以精确推导 `[推导]`：

- 一次 FEAST 外迭代 = 1 次"沿轮廓求和" = 需要把 Nc 个 `(z_jI−A)⁻¹X_j` **加起来** → **1 次全局归约**（= 1 次屏障，若用"写 GM + 屏障 + 各核冗余求和"实现）；
- 然后 Rayleigh-Ritz：`H = YᵀAY`（n×m），`H = UΘUᵀ`，`V = YU` → `YᵀAY` 至少 **2 次全局归约**（先 `AY` 再 `Yᵀ(AY)`；若 A 复制在各核则 `Yᵀ` 那两个内积仍是归约）；
- 每个线性方程组解 `(z_jI−A)X_j = B` 本身：若用**稠密直接法**（LU/部分主元），面板分解是串行的、且主元选择需要跨"面板"通信；若用**迭代法**（IFEAST / BiCGStab），每次迭代就是 1 次 matvec，**每次 matvec 若 A 按行分布 = 1 次全局归约；若 A 全核复制 = 0 次**（只需在换 X 时 1 次屏障）。

粗算：`同步次数 ≈ T_iter × (1 + 2 + Nc × n_inner)`，T_iter ≈ 10~30，n_inner ≈ 20~100。**保守估计 10²~10⁴ 次屏障**。按 2 µs/次算是 0.2~20 ms —— 对 n=64（现状 188 µs）是**灾难性**的。

### 1.4 求特征向量准不准？

**准，而且这是 FEAST 相对 Krylov 方法的招牌优点。** 因为是"子空间迭代 + Rayleigh-Ritz"，Ritz 向量由**正交基**线性组合而来，正交性由构造保证，不依赖事后修正：

> <https://feast-solver.org/features.htm>（同上）
> `[原文]` "**No-(explicit) orthogonalization procedure on long vectors**"；"**Naturally captures all multiplicities**"；"**High robustness with fast convergence to very high accuracy**"

> Tang & Polizzi 2014（同上）：`[原文]` "FEAST is **resilient against rounding errors**"

这一点对我们极重要：**FEAST 类方法的 `‖VᵀV−I‖` 天然是 O(ε) 量级，不需要"事后正交化"这种额外归约**。

### 1.5 有没有 fp32 的实测精度/性能数据？

**有，但是"混合精度"而不是"纯 fp32"。** 这是本题最关键的结论之一：

> **E. Polizzi, "FEAST Eigenvalue Solver v4.0 User Guide", arXiv:2002.04807 (2020-02-12)**
> <https://arxiv.org/abs/2002.04807>
> `[原文]` "In v4.0, FEAST has been reimplemented using an **inverse residual iteration** algorithm which enables the **linear systems to be solved with very low accuracy (in single precision) with no impact on the FEAST double precision convergence rate**. As a result, v4.0 is on average **3-4 times faster** than v2.1 and v3.0 using new default optimization parameters (v2.1 has been featured as Intel-MKL's principal HPC eigensolver since 2013)."

> <https://feast-solver.org/features.htm>：`[原文]` "Real/Complex arithmetic and **mixed precision (single precision operations leading to double precision final results)**"

**翻译成我们的语言**：FEAST 的"fp32"是指**内层线性方程组用 fp32 解**，而**收敛判据、Rayleigh-Ritz、最终残差仍在 fp64**。文献里 **没有**"全链路 fp32 的 FEAST 精度实测"—— 这条进 §6。

另有一篇 2024 年的混合精度改进（**只读到摘要，全文未获取**）：

> "An improved mixed-precision FEAST algorithm for solving symmetric eigenvalue problems", **HPCC 2024**（2024-12-13）
> DOI: <https://doi.org/10.1109/hpcc64274.2024.00100>
> `[摘要]` "FEAST is a well-known package designed for large-scale eigenvalue problems, incorporating mixed-precision techniques to accelerate linear equation solving. Unlike FEAST's approach, this work introduces a new mixed-..."
> → **具体数字未读到，不引用。**

### 1.6 已知缺点（题设列的 4 条，逐条核实）

| 缺点 | 是否成立 | 证据 |
|---|---|---|
| **必须估计区间内特征值个数** | **完全成立，且是硬前提** | 见下 |
| 收敛慢 | **部分成立**：谱宽/谱簇会拖慢；有 Zolotarev 改进 | 见下 |
| 需要解大量线性方程组 | **完全成立，且是主要成本** | `[原文]` FEAST docs "main computational task consists of ... solving independent linear systems along a complex contour" |
| （补充）必须给出围线，且围线内特征值必须被完全包住 | 成立 | v4.0 §4.2 "Search contour" |

**① 特征值个数估计（这是 FEAST 最难受的地方）**：

> **E. Di Napoli, E. Polizzi, Y. Saad, "Efficient estimation of eigenvalue counts in an interval", Numer. Linear Algebra Appl. 23(4), 674–692 (2016)**
> DOI: <https://doi.org/10.1002/nla.2048>；预印本 <https://arxiv.org/abs/1308.4275>
> `[原文]` "Estimating the number of eigenvalues located in a given interval of a large sparse Hermitian matrix is an important problem ... and it is **a prerequisite of eigensolvers based on a divide-and-conquer paradigm**. Often, an exact count is not necessary, and methods based on stochastic estimates can be utilized to yield rough approximations."
> `[原文]` "In order to be efficient, this strategy requires an **approximate knowledge of the number of eigenvalues included in each of these intervals**. In general, any algorithm based on a form of subspace iteration for computing eigenvalues in a given interval **benefits from the knowledge of the approximate number of eigenvalues inside that interval so as to select the dimension of the subspace to use in the iteration**."

   同一篇给出的"精确计数"标准手段正是 **Sylvester 惯性律 + Sturm 计数**：
> `[原文]` "The standard way of computing the number of eigenvalues of a Hermitian matrix A located inside an interval [a,b] is to resort to the **Sylvester law of inertia**. If A is nonsingular, it admits the decomposition A = LDLᵀ ... the number of eigenvalues of A that are positive is the same as the number of positive entries in the diagonal of D (**Sturm count**). Thus, the LDLᵀ factorizations for the shifted matrices A−aI and A−bI ... yield respectively the number of eigenvalues larger than a and b. The difference between these two numbers gives the eigenvalue count μ[a,b] in [a,b]."

   **注意这句话对我们是双刃剑**：它说明"惯性计数"是 FEAST 的前置依赖 —— 也就是说 **FEAST 本身就承认了"Sturm 计数"是不可绕过的**。我们完全可以把这一块单独拿出来当主算法（见 §4），而不必付 FEAST 的代价。

**② 收敛性**：

> **S. Güttel, E. Polizzi, P. T. P. Tang, G. Viaud, "Zolotarev Quadrature Rules and Load Balancing for the FEAST Eigensolver", SIAM J. Sci. Comput. 37(4), 2100–2122 (2015)**；预印本 arXiv:1407.8078（2014-07-30）
> <https://arxiv.org/abs/1407.8078>
> `[原文]` "The FEAST method ... is **equivalent to subspace iteration with an approximate spectral projector and implicit orthogonalization**. This relation allows to characterize the convergence of this method in terms of the **error of a certain rational approximant to an indicator function**. We propose improved rational approximants leading to FEAST variants with faster convergence, in particular, when using rational approximants based on the work of **Zolotarev**. Numerical experiments demonstrate the possible computational savings **especially for pencils whose eigenvalues are not well separated** and when the dimension of the search space is only slightly larger than the number of wanted eigenvalues."

   → 收敛速率 = 有理逼近对指示函数的误差 → **只取决于"想求的特征值集合 / 不要的特征值集合"之间的分离度，与条件数无关**。这是 FEAST 相对 Krylov 的真正优势（Krylov 要 gap，FEAST 只要围线里外分开）。

**③ 代价量级**（`[原文]`，RA-FEAST 2025 预印本 Table 1，稠密 n=16000、m₀=40、区间 [0.001,5.0]）：

| 方法 | 时间 | 相对误差 |
|---|---|---|
| Standard FEAST (Nc=8) | **2450.5 s** | 9.0e-17 |
| Randomized-Accel. FEAST (Nc=2) | **72.4 s** | 1.6e-16 |
| RSpectra (ARPACK, Implicitly Restarted Lanczos) | 88.6 s | 7.3e-16 |
| Chebyshev-Davidson | 106.1 s | 3.1e-16 |
| LOBPCG | 304.0 s | 1.1e-16 |

> 出处：**"Randomized-Accelerated FEAST: A Hybrid Approach for Large-Scale Eigenvalue Problems", arXiv:2512.01257（2025-12）**
> <https://arxiv.org/html/2512.01257>
> **⚠️ 这是 2025-12 的预印本，未确认同行评审，作者/机构未在抓取内容中完整呈现 → 归入 §6 的"低置信"类别。** 但它是**唯一找到的、把 FEAST 与 ARPACK 放在同一张 fp64 表里对比**的资料，故抄录于此供参考，不作为决策依据。

  这张表最重要的信息不是加速比，而是：**标准 FEAST（Nc=8）比 ARPACK 慢 27 倍**（2450.5 s vs 88.6 s）。FEAST 的优势在于"求区间内大量特征值 + 可扩展性"，不在于"小规模快"。

### 1.7 FEAST on GPU —— **没找到可靠文献**（见 §6）

---

## §2 Q2 — 谱切片（spectrum slicing）/ 多项式滤波

### 2.1 这是目前文献里最系统化的"零同步友好"算法族

权威实现是 **EVSL**（EigenValues Slicing Library）：

> **R. Li, Y. Xi, L. Erlandson, Y. Saad, "The Eigenvalues Slicing Library (EVSL): Algorithms, Implementation, and Software", SIAM J. Sci. Comput. 41(4), C393–C415 (2019)**
> DOI: <https://doi.org/10.1137/18M1170935>；预印本 arXiv:1802.05215（2018-02-14，Univ. of Minnesota）
> <https://arxiv.org/abs/1802.05215>
> `[原文]` "the package exploits **spectrum slicing**, a strategy that consists of **dividing the spectrum into a number of subintervals and extracting eigenpairs from each subinterval independently**. In order to enable such a strategy, the methods implemented in EVSL rely on a **quick calculation of the spectral density** of a given matrix ... What distinguishes EVSL from other currently available packages is that **EVSL relies entirely on filtering techniques. Polynomial and rational filtering are both implemented and are coupled with Krylov subspace methods and the subspace iteration algorithm.**"

**"dividing the spectrum into a number of subintervals and extracting eigenpairs from each subinterval independently"** —— 这句话就是题设想要的"大量独立的小计算"的最强文献背书。

同期文献脉络：

- **Sakurai–Sugiura 法（SS 法）**：`T. Sakurai, H. Sugiura, "A projection method for generalized eigenvalue problems using numerical integration", J. Comput. Appl. Math. 159(1), 119–128 (2003)`
  <https://www.sciencedirect.com/science/article/pii/S037704270300565X>
  → 基于**复矩（complex moments）**的轮廓积分投影法，z-Pares 软件包即其实现。
- **z-Pares**（Univ. of Tsukuba，CREST 项目）：
  `[原文]` "z-Pares is an app for obtaining the eigenvalues and eigenvectors for general sparse matrices using the **contour integrals** in the complex plane, i.e., the **Sakurai-Sugiura method**. ... supports the large scale parallelization via the **two-level MPI distributed parallelism**."
  <https://ma.issp.u-tokyo.ac.jp/en/app/1710>
- **多项式滤波 Thick-Restart Lanczos**：`SIAM J. Sci. Comput. (2016)`，DOI <https://doi.org/10.1137/15M1054493>
- **EVSL 对 FEAST 的定位**（`[原文]`，arXiv:1802.05215 §1）：
  "FEAST has been designed with the same motivation as EVSL, namely to solve the kind of eigenvalue problems that are prevalent in solid state physics. ... **Written in Fortran, it exploits the well-known Cauchy integral formula to express the eigenprojector. This formula is approximated via numerical integration and this leads to a rational filter to which subspace iteration is applied.** ... The idea of using Cauchy integral formulas has also been exploited by **Sakurai and co-authors**. A related software package called **z-Pares** ..."

  → **Sakurai-Sugiura / z-Pares / FEAST / EVSL-rational 是同一个数学家族（轮廓积分 + 有理滤波 + 投影）。EVSL-polynomial 是纯多项式滤波。**

### 2.2 计算形状：是不是"矩阵 × 一批向量"（GEMM）？—— 多项式滤波是，有理滤波不是

| 滤波类型 | 一次滤波的核心运算 | 是不是 GEMM | 平台友好度 |
|---|---|---|---|
| **多项式滤波**（Chebyshev / Jackson） | `Y = p(A)X = c₀X + c₁AX + c₂A²X + ...`，用三项递推 `Y_{k+1} = (2/β)(A−α)Y_k − (γ/β)Y_{k-1}` | **是**，纯 `A·Y`（n×n 乘 n×m），**零内积、零归约** | **极好**（Cube 单元） |
| **有理滤波**（FEAST / SS / EVSL-rational） | 解 `(A − z_jI) X_j = X` | **否**，是线性方程组求解 | 差（LU 串行 + 主元通信） |

`[推导]` 多项式滤波的单步 `Z = A·Y`（Y 为 n×m）若 **A 在每个核都有完整副本**，则**完全不需要任何跨核归约**：每个核算自己负责的行块，或者干脆每个核冗余算整块。n=256 的 `A` 是 262144 B，**装不进 UB 188416 B**（见 §5.4 讨论），但 n ≤ 200 时 `A` = 160000 B **可以整块放进 UB**。

### 2.3 同步次数

- **滤波本身：0 次**（多项式情形；A 复制时）。
- **但保住正交性必须付同步**。EVSL 的做法（`[原文]`，arXiv:1802.05215）：
  > "In exact arithmetic, the 3-term recurrence would deliver an orthonormal basis of the Krylov subspace K_m but in the presence of rounding, orthogonality between the qᵢ's is quickly lost, and a form of reorthogonalization is needed in practice. **EVSL uses full reorthogonalization to enforce the orthogonality to working precision, which is performed by no more than two steps of the classical Gram-Schmidt algorithm with the DGKS correction.**"

  即：**滤波 Lanczos / 子空间迭代的每一步正交化 = 一批内积 = 一次全局归约 = 一次屏障**。
  粗算：外层迭代 10~20 次 × 每轮 2~3 次归约 = **20~60 次屏障**。

`[推导]` 还有一条零同步的变通路子：**把每个切片分给不同的核组，切片之间完全独立，切片内部用"复制 A + 局部正交"**。代价是每个核组都要跑完整个切片，核数利用率 = 切片数 / 40。

### 2.4 精度（尤其特征向量正交性）—— **比独立反迭代强**

这是 §2 与 §3 的核心张力，值得单独强调：

- **子空间迭代 / 滤波 Lanczos 的特征向量来自"正交基的线性组合"** → Rayleigh-Ritz 之后 `‖VᵀV−I‖` 由**构造**保证是 O(ε)，**不需要事后修正**。
- LAPACK Users' Guide 的权威表述（见 §3.2 的 `[原文]`）："**except for eigenvectors computed by computational routine xSTEIN ... the computed eigenvectors are always nearly orthogonal to working precision, independent of how much they differ from the true eigenvectors**"，即 `|ẑᵢᵀẑⱼ| = O(ε)`。
- 反例：**`xSTEIN` 是这句话唯一的例外** —— 而 `xSTEIN` 恰恰是"独立反迭代"。

**所以：要"零同步"就得放弃"正交性由构造保证"；要"正交性由构造保证"就得付归约。这是本题最本质的 trade-off。**

### 2.5 有没有实测数据？

- EVSL 论文 §4 有完整的数值实验（Laplacian / Hamiltonian / Maxwell 广义特征值），但 **抓取时正文被截断，未读到具体计时数字**（见 §6）。
- **没有任何一篇给出 fp32 的谱切片实测**（见 §6）。

---

## §3 Q3 — "只求特征值" vs "特征值 + 特征向量"，以及"先 λ 后独立求 v"的可靠性

### 3.1 结论先行：**这是文献里的标准做法，而且是 LAPACK 的官方设计**

**证据链（最硬的一条）**：LAPACK 把这两件事拆成两个独立子程序：

| LAPACK 例程 | 干什么 | 输入/输出 |
|---|---|---|
| `xSTEBZ` | 只用 **bisection** 求三对角矩阵的**特征值** | 出 `W`（特征值） |
| `xSTEIN` | 只用 **inverse iteration** 求**特征向量** | **入参就是 `xSTEBZ` 出的 `W`** |

> `[原文]`，`DSTEIN` 的 W 参数文档：
> "The first M elements of W contain the eigenvalues for which eigenvectors are to be computed. ... ( **The output array W from DSTEBZ with ORDER = 'B' is expected here.** )"
> 出处：Reference-LAPACK `SRC/dstein.f`，<https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dstein.f>（LAPACK 3.2 起，2006-11）
> 同源：<https://www.netlib.org/lapack/double/dstein.f>、<https://www.netlib.org/lapack/double/dstebz.f>

→ **"用二分法把 λ 全求出来，再对每个 λ 独立做反迭代求 v"不是我们的发明，是 LAPACK 沿用了 40 年的标准流水线。**

`xSTEBZ` 的定位（`[原文]`）：
> "DSTEBZ computes the eigenvalues of a real symmetric tridiagonal matrix T. The user may ask for all eigenvalues, all eigenvalues in the half-open interval (VL, VU], or the IL-th through IU-th eigenvalues."

`xSTEIN` 的定位（`[原文]`）：
> "DSTEIN computes the eigenvectors of a real symmetric tridiagonal matrix T corresponding to specified eigenvalues, **using inverse iteration**."

### 3.2 正交性够不够？—— **`xSTEIN` 是 LAPACK 里唯一的例外，这就是答案**

这是全部检索中**最有价值的一段原文**：

> **LAPACK Users' Guide, "Further Details: Error Bounds for the Symmetric Eigenproblem"**，Susan Blackford, 1999-10-01
> <https://netlib.org/lapack/lug/node90.html>
>
> `[原文]` "There are two questions to ask about the computed eigenvectors: 'Are they orthogonal?' and 'How much do they differ from the true eigenvectors?' **The answer to the first question is that except for eigenvectors computed by computational routine xSTEIN (which is called by drivers with names ending in -EVX when only a subset of the eigenvalues and eigenvectors are requested), the computed eigenvectors are always nearly orthogonal to working precision, independent of how much they differ from the true eigenvectors.** In other words
> `|ẑᵢᵀẑⱼ| = O(ε)`  for i ≠ j.
> **xSTEIN almost always returns orthogonal eigenvectors, but can occasionally fail when eigenvalues are tightly clustered.**"
>
> `[原文]` 特征向量角度误差界：
> `θ(ẑᵢ, zᵢ) ≲ p(n)·ε·‖A‖₂ / gapᵢ`
> "Here `gapᵢ = min_{j≠i} |λᵢ − λⱼ|` is the **absolute gap** between λᵢ and the nearest other eigenvalue. Thus, if λᵢ is close to other eigenvalues, its corresponding eigenvector zᵢ may be inaccurate."

**把这段话翻译成我们的判据** `[推导]`：

- fp32 的 `ε = 2⁻²⁴ ≈ 5.96e-8`（unit roundoff），`p(n) ≈ 1`（LAPACK UG 明说 "We take p(n)=1"）。
- 角度误差 `θ ≈ ε‖A‖/gap`。
- 若 `‖A‖ = 1`，要保证 `θ ≤ 1e-4`，需要 `gap ≳ ε/1e-4 = 5.96e-8/1e-4 ≈ 6e-4`。
- **即：只有当两个特征值的间隔小于 ≈ 1e-3·‖A‖ 时，独立反迭代才可能破坏 1e-4 的正交性。**

**这正是 LAPACK 自己写死的那个常数。** `DSTEIN` 源码里：

```fortran
DOUBLE PRECISION ZERO, ONE, TEN, ODM3, ODM1
PARAMETER ( ZERO = 0.0D+0, ONE = 1.0D+0, TEN = 1.0D+1,
$           ODM3 = 1.0D-3, ODM1 = 1.0D-1 )
...
ORTOL = ODM3*ONENRM          ! ONENRM = ‖T‖₁ 的 Gershgorin 型最大行范数
...
IF( ABS( XJ-XJM ).GT.ORTOL ) GPIND = J     ! 间隔够大 → 不做再正交
IF( GPIND.NE.J ) THEN
   DO 80 I = GPIND, J - 1                  ! 只对"近邻簇"做 Gram-Schmidt
      ZTR = -DDOT( BLKSIZ, WORK( INDRV1+1 ), 1, Z( B1, I ), 1 )
      CALL DAXPY( BLKSIZ, ZTR, Z( B1, I ), 1, WORK( INDRV1+1 ), 1 )
80 CONTINUE
```

> `[原文]` 源码注释："**Reorthogonalize by modified Gram-Schmidt if eigenvalues are close enough.**"
> 出处：Reference-LAPACK `SRC/dstein.f`（同上 URL）

**所以文献给出的答案非常干净：**

1. **默认不做事后正交化** —— 每个向量独立算，零同步；
2. **只对"gap ≤ 1e-3·‖T‖₁ 的簇"做局部 MGS** —— 这个簇是**局部的**，且 LAPACK 是**按 λ 顺序串行扫**并只对相邻簇正交；
3. 对**并行**版本可以这样改造 `[推导]`：先按 `ORTOL` 把 λ 分成若干"簇"，簇内串行 MGS（簇内通常 1~3 个向量，串行代价可忽略），**簇与簇之间完全独立 = 零同步**。

**对 `‖VᵀV−I‖_F ≤ 1e-4` 的判断** `[推导]`：若谱的最小相对间隔 `min_gap/‖A‖ > 1e-3`，则独立反迭代的 `|vᵢᵀvⱼ| ~ ε‖A‖/gap < 1e-4`，**达标**；若存在更小的簇，必须按 `ORTOL` 做局部再正交，否则**会失败**。
**建议的工程判据**：把 `ORTOL` 从 `1e-3·‖A‖` 提到 `2e-3·‖A‖` 左右留余量（fp32 下 `ε/1e-4 ≈ 6e-4`，取 2e-3 有 3× 余量）。

### 3.3 精度够不够求 λ？—— 反迭代**不需要** λ 很准

`DSTEIN` 源码显示两个保护机制：

```fortran
! If eigenvalues j and j-1 are too close, add a relatively small perturbation.
IF( JBLK.GT.1 ) THEN
   EPS1   = ABS( EPS*XJ )
   PERTOL = TEN*EPS1
   SEP    = XJ - XJM
   IF( SEP.LT.PERTOL )  XJ = XJM + PERTOL
END IF
...
CALL DLARNV( 2, ISEED, BLKSIZ, WORK( INDRV1+1 ) )   ! 随机初值，种子固定 ISEED=1
! Compute LU factors with partial pivoting ( PT = LU )
CALL DLAGTF( BLKSIZ, WORK( INDRV4+1 ), XJ, ... )
```

`[推导]` 要点：

- **反迭代只需要"移位落在正确的一侧"**，不需要 λ 精确。判据 `1e-4 + 1e-4|λ|` 给出的 λ 精度**远超**反迭代的收敛需求。
- **初值是随机向量**（`DLARNV(2,...)`，`ISEED=1` 固定 → **可复现**），保证与真特征向量在概率上不正交。
- **LU 部分主元**（不是 LDLᵀ）：这对移位后出现零对角的 `T − xj·I` 是必要的。
- **`MAXITS = 5`、`EXTRA = 2`**：最多 5 次反迭代，再额外做 2 次以保证范数增长确实稳定。`[原文]` "The maximum number of iterations allowed for each eigenvector is specified by an internal parameter MAXITS (currently set to 5)."
- **收敛判据**：`DTPCRT = SQRT( ODM1 / BLKSIZ )`，即 `sqrt(0.1/n)`，检查迭代向量的 ∞-范数是否超过该阈值。

→ **每个特征向量 = 1 次 O(n) 的 LU 分解 + ≤5 次 O(n) 的三角回代。这是 O(n) 而不是 O(n²) 或 O(n³)，因为 T 是三对角的。** 这是整条路线效率的根源。

### 3.4 代价对比

`[推导]`（基于上文的算法结构；**文献没有给出"特征值-only vs +特征向量"的量化比**，这条进 §6）：

| 阶段 | 复杂度 | n=256 的量级 |
|---|---|---|
| 三对角化（已有） | O(n³) | 1.68e7 flop |
| λ only：Sturm 二分 | O(n²·n_iter)（对全部 n 个 λ） | ~1.6e6 flop |
| λ only：QL/implicit QR on T | O(n²)~O(n³) | ~1.7e7 flop |
| **+ 特征向量：独立反迭代** | **O(n²)** 总计（每向量 O(n)） | **~6.6e5 flop** |
| **+ 回代 V = Q·Y** | **O(n³)** | **1.68e7 flop** |

→ **反迭代本身（0.66 Mflop）比三对角化（16.8 Mflop）便宜 25 倍。** 真正的成本在**回代**和**三对角化**，不在求向量。

---

## §4 Q4 — 惯性计数 / Sturm 二分求特征值的最快实现

### 4.1 算法基础：`xSTEBZ` 的 bisection + Sturm 计数

> `[原文]`，`DSTEBZ` 源码注释：
> "**DSTEBZ computes the eigenvalues of a real symmetric tridiagonal matrix T. The user may ask for all eigenvalues, all eigenvalues in the half-open interval (VL, VU], or the IL-th through IU-th eigenvalues.**"
> "To avoid overflow, the matrix must be scaled so that its largest element is no greater than `overflow**(1/2) * underflow**(1/4)` in absolute value ... See W. Kahan, 'Accurate Eigenvalues of a Symmetric Tridiagonal Matrix', Report CS41, Computer Science Dept., Stanford University, July 21, 1966."
> 出处：<https://www.netlib.org/lapack/double/dstebz.f>（LAPACK 3.3.1，2011-04）

内部依赖 `DLAEBZ`（"the actual bisection routine"），并支持 **vectorized bisection**（一次处理一批试探值）：

> `[原文]`，`DLAEBZ` 的 `NB` 参数（经 `ILAENV` 查询）：
> "`NB` is the minimum vector length for **vector bisection**, or 0 if only scalar is to be done."

`[推导]` 这句话极重要：**LAPACK 早在 1990 年代就把二分做成了"批量/向量化"形式**。所谓 vector bisection = 把 m 个待求特征值的试探区间放在一起，**沿三对角做一遍 Sturm 递推，同时给所有 m 个试探值计数**。这样：
- 递推的**顺序依赖长度 = n**（不受 m 影响）；
- 计算的**并行宽度 = m**；
- **m 个特征值之间零同步。**

### 4.2 并行化文献

> **S.-S. Lo, B. Philippe, A. H. Sameh, "A Multiprocessor Algorithm for the Symmetric Tridiagonal Eigenvalue Problem", SIAM J. Sci. Stat. Comput. 8(2), 1987**
> DOI: <https://doi.org/10.1137/0908019>
> `[摘要]`（经 IRISA 作者自存版标题页）"**A multiprocessor algorithm for finding few or all eigenvalues and the corresponding eigenve...**"
> 作者自存 PDF：<https://www.irisa.fr/sage/bernard/publis/TREPS87.pdf>（**抓取被 403 拦截，正文未读到** → §6）

> **"Optimizing Givens' Algorithm for Multiprocessors", SIAM J. Sci. Stat. Comput. 9(3), 1988**
> DOI: <https://doi.org/10.1137/0909039>
> `[摘要]` "**Lo, Philippe, and Sameh have presented a version of Givens' bisection algorithm for the symmetric tridiagonal eigenvalue problem, addressed to the case in which the number of eigenvalues to be found is significantly more than the number of processors. The algorithm combines multisection**..."

   → 关键结论：**当"要算的特征值个数 >> 处理器个数"时，bisection/multisection 的并行方式是"按特征值切分"，这正是我们的情形（256 个 λ 对 40 个核）。**

> 反向证据（必须记录）：**"Bisection is not Optimal on Vector Processors", SIAM J. Sci. Stat. Comput. 11(1), 1990**
> DOI: <https://doi.org/10.1137/0910015>
> `[摘要]` "Recently there has been revived interest in the bisection method for computing eigenvalues of symmetric tridiagonal matrices, since this method lends itself easily to a parallel implementation. A natural extension of the bisection method is the multisection method. The relative advantage..."
> （**作者未能获取，SIAM 页面被 Cloudflare 拦截** → §6）
>
> → **这条提醒很重要：在向量机上，纯二分（每次只取中点）不如 multisection（一次取 k 个分点）**，因为二分浪费了向量宽度。对 910B 这种向量/立方体架构，应该考虑 **multisection** 而不是二分。

### 4.3 最快的实测：GPU 上的 bisection

> **V. Volkov, J. W. Demmel, "Using GPUs to Accelerate the Bisection Algorithm for Finding Eigenvalues of Symmetric Tridiagonal Matrices", UC Berkeley EECS Technical Report No. UCB/EECS-2007-179, 2007-12-29**（同时是 LAPACK Working Note #197）
> <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2007/EECS-2007-179.html>
> `[原文]` Abstract："Here we show how to make the bisection algorithm for eigenvalues of symmetric tridiagonal matrices (**sstebz from LAPACK**) run both **fast and correctly on an ATI Radeon X1900 GPU**. Our fastest algorithm takes **up to 156x less time than Intel's Math Kernel Library version of sstebz running on the CPU**, but does so by **doing many redundant floating point operations** compared to the CPU version. We use an **automatic tuning procedure analogous to ATLAS or PHiPAC to decide the optimal redundancy**. Correctness despite **partial IEEE floating point arithmetic** required explicitly adding 0 in the inner loop."

**这条数据的三个要点（对我们直接可迁移）：**

1. **156× 提速**来自"**故意做冗余浮点运算**"——即把同一个 Sturm 递推在多条 SIMD lane 上重复/并行算，换取向量利用率。**这正是 910B 向量单元的用法**。
2. 硬件是 **ATI Radeon X1900，2007 年，单精度（"partial IEEE floating point arithmetic"）** —— 与我们的 fp32 场景同构。
3. **"correctness required explicitly adding 0 in the inner loop"** —— 精度修正的坑（GPU fp32 无 correctly-rounded 语义）。910B 的 fp32 乘加行为需要单独验证（§6）。

### 4.4 n=256 全谱的工作量（`[推导]`，非文献数字）

**前提**：判据只要 `|Δλ| ≤ 1e-4 + 1e-4|λ|`，**不需要 ULP 精度**。这是巨大的便宜。

**二分迭代次数**：
`n_iter = log₂( 区间宽度 / 目标精度 ) = log₂( 2‖A‖ / (1e-4·‖A‖) ) = log₂(2e4) ≈ 14.3` → **≈ 15 次**。

（对比：若要做到 fp32 的 ULP，`log₂(2/1.2e-7) ≈ 24` 次。判据宽松省了 40% 的迭代。）

**每次迭代的 Sturm 计数**：沿三对角做一递推，`dᵢ = aᵢ − σ − eᵢ₋₁²/dᵢ₋₁`，计 `dᵢ < 0` 的个数。每步 ≈ 1 除 + 2 乘加 + 1 比较 ≈ 4~5 flop，**顺序依赖长度 n = 256**。

**总算术量**：15 × 256(λ) × 256(n) × 5 = **≈ 4.9 Mflop**。

**时间估计（40 核，1.8 GHz）**：

| 映射方式 | 顺序步数 | 估计时间 |
|---|---|---|
| 每核算 6.4 个 λ，纯标量 | 6.4 × 15 × 256 = 24.6k 步 | 24.6k × 4 cyc / 1.8e9 ≈ **55 µs** |
| **向量二分（每核 8 lane 覆盖 6~7 个 λ）** | 15 × 256 = 3.84k 步 | 3.84k × 2 cyc / 1.8e9 ≈ **4 µs** |
| 单核标量（对照） | 256 × 15 × 256 = 983k 步 | ≈ **2.2 ms** |

**结论：n=256 全部 256 个特征值，用 Sturm 二分可以在几十 µs 量级算完，且跨核同步 = 0。** 对比现状 193 ms，这是 3~4 个数量级的差距 —— 但注意现状的 193 ms 里绝大部分应该是回代/三对角化，不是 λ（见 §3.4）。

**二分法的零同步切分**（回答题设第⑤问）：
- 每个核需要：完整的三对角 `T`（`2n` 个 fp32 = **2048 B @ n=256**，全部 40 个核各存一份毫无压力）；
- 每个核独立跑自己负责的那批 λ 的二分；
- **中途完全不需要任何通信**；
- 全部结束后用 **1 次屏障** 或干脆让每个核把结果写到 GM 的固定偏移（甚至可以做到 **0 次屏障**，因为各核写的是不重叠的区域，只要最后有 1 次屏障保证可见性）。

### 4.5 惯性计数本身

Sylvester 惯性律 + `LDLᵀ` 的 Sturm 计数是**精确**计数手段（Di Napoli/Polizzi/Saad 2016，`[原文]` 见 §1.6）。但对**三对角**矩阵，Sturm 序列递推本身就是 O(n) 且**不需要真正做 LDLᵀ 分解**——这就是 `xSTEBZ` 的做法。

`[推导]` 对我们：三对角 Sturm 计数是 O(n) 且**完全无跨核归约**（每个核自己数）。这是全篇**唯一一个"零同步 + 零归约 + 纯本核算术"**的构件。

---

## §5 在我们平台上的可行性排序

### 5.0 同步代价模型（本文统一口径）

`[推导]`，基于题设"没有跨核 allreduce、没有归约原语、只有全核屏障"：

- **屏障**：0.5~5 µs/次（题设估计，未公开）。
- **"伪归约"**：因为无 allreduce，任何全局归约必须展开为 **写 GM → 屏障 → 各核冗余读回求和** → 计 **1 次屏障**（+GM 往返延迟）。
- **复制计算**：若某个量每个核都能独立算出来（例如 `A` 全核复制时的 `A·X`），则 **0 次屏障**。
- UB 容量 **188416 B = 46 个 256×256 的 1/... **（实际：`188416 / 4 = 47104` 个 fp32）。

**UB 能否放下 n×n 的 fp32 矩阵：**

| n | n²·4 B | 放进 UB 188416 B？ |
|---|---|---|
| 15 | 900 | ✅ |
| 16 | 1024 | ✅ |
| 50 | 10000 | ✅ |
| 64 | 16384 | ✅ |
| 200 | 160000 | ✅（余 28416 B，紧） |
| **256** | **262144** | ❌ **差 73728 B，放不下** |

→ **n=256 是唯一需要跨核切分矩阵的规格，也是唯一有真实同步风险的地方。**

### 5.1 P0（推荐）：三对角 Sturm 二分求 λ + 独立移位反迭代求 v

**结构**：
```
[已有 Stage 1] Householder 分块 WY 三对角化 → T (2n 个 fp32) 与 Q
[新 Stage 2] 每核自持 T 副本，独立 Sturm 二分求自己那批 λ      ← 0 屏障
[新 Stage 3] 每核独立对自己那批 λ 做移位反迭代（DLAGTF/DLAGTS 套路）← 0 屏障
             仅对 gap ≤ ORTOL 的簇做局部 MGS（簇内串行，簇间零同步）
[新 Stage 4] 回代 V = Q·Y                                     ← 0~1 屏障（按列块读 Y）
[可选 Stage 5] 若判据不过，再算一次残差 ‖A−VΛVᵀ‖              ← 1~2 屏障
```

| 指标 | 估计 |
|---|---|
| **同步次数** | **0 ~ 2 次**（阶段边界），可压到 0（T 全核复制） |
| **屏障代价 @2 µs** | **≤ 4 µs** |
| **新增代码量** | Stage 2：`DSTEBZ` 的 Sturm 递推 + 二分循环 ≈ **150~250 行 AscendC**；Stage 3：三对角 LU（Thomas/`DLAGTF` 等价）+ 回代 + MGS ≈ **200~300 行**；Stage 4 复用已有 GEMM |
| **总增量** | **≈ 350~550 行**，且 **不改动已有 Stage 1** |
| **文献支撑强度** | **极强**（LAPACK 官方路线，40 年生产验证） |
| **风险** | ① 谱簇的正交性（有 LAPACK 的 `ORTOL` 现成方案）；② n=256 回代的内存布局 |

**为什么排 P0**：它是**唯一**同时满足"零同步"（除阶段边界外）、"复用现有三对角化"、"有 LAPACK 级别权威背书"、"增量代码最小"的选项。而且 §4.4 的分析显示 λ 这一半的代价几乎可以忽略 —— **现有 193 ms 的瓶颈必然不在 λ，而在别处**，换掉 λ 算法不会有大收益；**真正的收益在"不再用 QL 求向量"**（QL 在 256 阶三对角上累积变换需要 O(n³) 且强串行）。

### 5.2 P1：三对角 Rayleigh 商迭代（RQI）

**结构**：Stage 1 同 P0；**Stage 2 直接对每个 λ 做 RQI**（用 §4.4 的二分值做初值，3~5 步立方收敛），跳过独立的"先 λ 后 v"两段。

| 指标 | 估计 |
|---|---|
| **同步次数** | **0 ~ 2 次**（同 P0） |
| **代码量** | ≈ **250~350 行**（少一段，但每步要重做 LU） |
| **优势** | 免除"λ 精度不够导致反迭代跑到邻特征向量"的风险 |
| **劣势** | RQI 每步要重分解 LU（O(n) 对三对角，仍便宜），但**串行深度比纯反迭代大**；立方收敛对"λ 初值已经 1e-4"的情形是过设计 |
| **文献支撑** | 中（Rayleigh 商迭代是标准方法，但**本次检索未找到专门针对"三对角 + 并行 RQI"的好引用** → §6） |

### 5.3 P2：谱切片 + 多项式（Chebyshev）滤波子空间迭代

**结构**：
```
每个"切片"独立：Y ← p(A)X  （p 步 A·X，纯 GEMM）→ Rayleigh-Ritz → 迭代
```

| 指标 | 估计 |
|---|---|
| **同步次数** | **≈ 20~60 次**（外层 10~20 轮 × 每轮 2~3 次归约；归约 = 1 屏障） |
| **屏障代价 @2 µs** | **40~120 µs** ← 对 n=64（现状 188 µs）**已经吃掉一半预算** |
| **代码量** | 滤波递推 ≈ 100 行；Rayleigh-Ritz（小 m×m 的 eigh）≈ 复用现有；归约/屏障编排 ≈ 100 行 → **≈ 250~400 行**，但要 **100+ 处屏障调用** |
| **优势** | 计算形状是 GEMM，**对 Cube 单元最友好**；切片间天然独立；正交性由构造保证 |
| **致命问题（n=256）** | **A 装不进 UB**（262144 > 188416 B），`A·Y` 必须跨核 → **每次 matvec 都要归约**，同步次数再乘 p（Chebyshev 阶数 20~50）→ **变成 400~3000 次屏障** |
| **可行的规避** | n ≤ 200 时 A 能整块进 UB → 全核复制 → `A·Y` **零同步**。**所以 P2 只对 n ≤ 200 成立，n=256 直接失效** |
| **文献支撑** | 强（EVSL、SISC 2016 polynomial-filtered TR Lanczos、Sakurai-Sugiura） |

### 5.4 P3（判死）：FEAST

| 指标 | 估计 |
|---|---|
| **同步次数** | **≥ 10 × Nc ≈ 80~160 次**（每个外迭代至少 1 次轮廓求和归约 + 2 次 RR 归约；Nc=8） |
| **每次线性方程组求解** | 稠密 `(z_jI−A)` 复 LU：**复数 → 4× fp32 膨胀**；n=256 单次 LU ≈ `(2/3)n³ = 1.1e7` flop × 4（复数）× 4（实/虚两路）= **≈ 4.5e7 flop/轮廓点**；×8 轮廓点 × 15 外迭代 = **≈ 5.4 Gflop** |
| **平台关键缺陷** | ① **LU 面板分解是串行的**，Cube 单元帮不上；② **部分主元选择需要跨面板通信** = 额外屏障；③ **复数**在向量单元上是 4 路膨胀；④ **必须预知区间内特征值个数**（否则要给 m₀ 打富余，直接放大代价） |
| **代码量** | 复 LU + 主元通信 + 轮廓求和 + RR ≈ **800~1500 行**，且是**最难调**的一类 |
| **唯一优势** | 只需"围线内外可分"，不要求谱分离；对**求部分特征值**（不是全谱）极强 |

**FEAST 的核心价值用不上**：FEAST 的立身之本是"**只需要谱区间，不需要谱分离**"和"**只要区间内少数特征值**"。**我们是全谱 eigh（求全部 n 个）**，FEAST 的优势完全落空，只剩劣势。

### 5.5 排序总表

| 排序 | 方案 | 同步次数 | 屏障代价@2µs | 代码量 | n=256 可行？ | 文献强度 |
|---|---|---|---|---|---|---|
| **P0** | **Sturm 二分 λ + 独立反迭代 v** | **0~2** | **≤4 µs** | **350~550 行** | ✅ | ⭐⭐⭐⭐⭐ |
| P1 | 三对角 RQI | 0~2 | ≤4 µs | 250~350 行 | ✅ | ⭐⭐⭐ |
| P2 | 多项式滤波切片（n≤200） | 20~60 | 40~120 µs | 250~400 行 | ❌（A 不进 UB） | ⭐⭐⭐⭐ |
| P3 | FEAST | 80~160 | 160~320 µs | 800~1500 行 | ⚠️ 勉强 | ⭐⭐⭐⭐（但错配） |

**一句话结论**：**"零同步"不是靠找新算法，而是靠"把算法切成按特征值编号的独立任务"。二分和反迭代都天然可按特征值编号切分；FEAST 和滤波法天然按"区间/轮廓点"切分，切完每个切片内部仍需全局归约。**

---

## §6 未证实 / 查不到的清单（**绝不编造**）

| # | 缺口 | 详情 |
|---|---|---|
| 1 | **FEAST 的 barrier 计数** | 检索了 `FEAST eigenvalue solver`、`FEAST contour integration eigensolver`、`Polizzi FEAST`、`FEAST GPU implementation`、`FEAST vs ARPACK comparison` 等；**没有任何一篇论文给出 FEAST 的同步次数/通信次数实测**。§1.3 的数字全部是我按结构推导的，不是引用。 |
| 2 | **FEAST on GPU 的实现与 fp32 实测** | **未找到任何经同行评审的"FEAST on GPU"论文**。找到的最接近的是：① NVIDIA cuSOLVER 多卡 `MgSyevd`（分治，**不是 FEAST**）<https://github.com/NVIDIA/CUDALibrarySamples/tree/main/cuSOLVER>；② "A Distributed Hybrid CPU-GPU Eigensolver" arXiv:2205.02491（**不是 FEAST**）；③ "Efficient Contour Integral-based Eigenvalue Computation Using an Iterative Linear Solver with Shift-Invert Preconditioning"（2021，DOI 10.1145/3432261.3432269，**未确认是否在 GPU 上**）。→ **不得声称"FEAST 有 GPU 实现"。** |
| 3 | **全链路 fp32 的 FEAST 精度数据** | FEAST v4.0 只做了"内层线性方程组 fp32 + 外层 fp64"的混合精度（v4.0 User Guide 明文）。**没有找到纯 fp32 端到端的 FEAST 精度实测**。HPCC 2024 那篇混合精度改进的**具体数字未读到**（只拿到摘要）。 |
| 4 | **"特征值-only vs +特征向量"的量化代价比** | 检索 `eigenvalue only vs eigenvectors cost`、`computing eigenvectors from eigenvalues`；**没有找到给出具体倍数/计时的论文**。§3.4 的对照表是我按复杂度推的，不是实测。 |
| 5 | **"eigenvectors from eigenvalues" 的专门文献** | 检索命中的是 **Denton–Parke–Tao–Zhang** 那条纯数学恒等式路线（用**子矩阵**的特征值反推特征向量），与本题的"数值反迭代"**不是一回事**，未纳入 §3。**未获取该文，不作引用。** |
| 6 | **Peters–Wilkinson 反迭代误差界原文** | 未能获取 Peters & Wilkinson (1971) 或 Parlett《The Symmetric Eigenvalue Problem》原文。§3.2 的角度界 `θ ≲ ε‖A‖/gap` **改引 LAPACK Users' Guide node90**（该页明确标注 "\[85\] parlett" 为出处），**未直接引用 Parlett 原书**。 |
| 7 | **Rayleigh 商迭代的并行化文献** | 检索未找到好的引用；§5.2 的 RQI 方案**缺少文献支撑**，仅作为备选。 |
| 8 | **EVSL 的具体计时数字** | 抓取 arXiv:1802.05215 的 HTML 时正文被截断，**§4 Numerical experiments 的表格未读到**。EVSL 的**算法与并行结构**（§2）已充分核实，**但没有抄录任何 EVSL 计时**。 |
| 9 | **Lo–Philippe–Sameh 1987 正文** | 作者自存 PDF <https://www.irisa.fr/sage/bernard/publis/TREPS87.pdf> **返回 403**；只拿到标题与摘要首句。multisection 的具体算法细节**未读到原文**。 |
| 10 | **"Bisection is not Optimal on Vector Processors"（DOI 10.1137/0910015, 1990）的作者** | SIAM 页面被 Cloudflare 拦截，**作者姓名未获取**。只拿到摘要片段，引作"对纯二分的警告"这一条论据。 |
| 11 | **Volkov–Demmel 的精度实测细节** | 156× 这个数字**是从 Berkeley 官方摘要页逐字抄的**（可靠）。但"加了什么 0、精度掉了多少、测试矩阵规模"这些细节**在 PDF 里，PDF 抓取超时（netlib lawn197.pdf / Berkeley Archive PDF 两次均 30 s 超时）**，未读到。 |
| 12 | **n=256 回代 `V = Q·Y` 的实测代价** | **无任何文献或本组实测数据**。这是 §5 P0 方案**最大的未量化风险**：Q 262144 B 装不进 UB 188416 B，必须流式。 |
| 13 | **910B 的 fp32 乘法/加法的 IEEE 语义** | Volkov–Demmel 明确指出 GPU fp32 存在"partial IEEE floating point arithmetic"，需要在内层循环显式加 0 修正。**昇腾 AIV 的 fp32 是否等价、是否需要同样修正，本次未查证。** |
| 14 | **RA-FEAST (arXiv:2512.01257) 的作者与评审状态** | 抓取内容中作者/机构信息不完整，arxiv id 2512 表明是 2025-12 的预印本。§1.6 的对比表**只能作为量级参考**。 |
| 15 | **AAAI/NeurIPS 式的"零同步 eigh"专门综述** | 未找到。本题的"零同步"答案是**从 LAPACK 的串行设计里读出来的并行性**，不是某篇论文的主题。 |

---

## §7 参考文献（URL + 年份 + 作者/机构，全部实际访问过）

### 原始算法 / 核心论文

1. **E. Polizzi**（UMass Amherst），"Density-matrix-based algorithm for solving eigenvalue problems", *Phys. Rev. B* **79**, 115112, **2009**.
   <https://doi.org/10.1103/PhysRevB.79.115112>　（DOI 经 Crossref 核实）

2. **P. T. P. Tang, E. Polizzi**，"FEAST as a Subspace Iteration Eigensolver Accelerated by Approximate Spectral Projection", *SIAM J. Matrix Anal. Appl.* **35**(2), 354–390, **2014**；预印本 **arXiv:1302.0432**（2013-02-02，v4 2014-01-20）。
   <https://arxiv.org/abs/1302.0432>

3. **S. Güttel, E. Polizzi, P. T. P. Tang, G. Viaud**，"Zolotarev Quadrature Rules and Load Balancing for the FEAST Eigensolver", *SIAM J. Sci. Comput.* **37**(4), 2100–2122, **2015**；预印本 **arXiv:1407.8078**（2014-07-30）。
   <https://arxiv.org/abs/1407.8078>

4. **E. Polizzi**，"FEAST Eigenvalue Solver v4.0 User Guide", **arXiv:2002.04807**（2020-02-12）。
   <https://arxiv.org/abs/2002.04807>　｜ 全文 HTML：<https://arxiv.org/html/2002.04807v1>

5. **E. Polizzi, J. Kestyn**，"FEAST Eigenvalue Solver v3.0 User Guide", **arXiv:1203.4031**（2012-03-19，v3 2015-06-16）。
   <https://arxiv.org/abs/1203.4031>

6. **J. Kestyn, V. Kalantzis, E. Polizzi, Y. Saad**，"PFEAST: A High Performance Sparse Eigenvalue Solver Using Distributed-Memory Linear Solvers", *SC'16*, **2016**.
   <https://doi.org/10.1109/SC.2016.15>

7. **E. Di Napoli, E. Polizzi, Y. Saad**，"Efficient estimation of eigenvalue counts in an interval", *Numer. Linear Algebra Appl.* **23**(4), 674–692, **2016**；预印本 **arXiv:1308.4275**。
   <https://doi.org/10.1002/nla.2048>　｜ <https://arxiv.org/abs/1308.4275>

8. **FEAST 官方站点（Eric Polizzi's Research Lab, UMass Amherst）**，Features 页，访问于 2026-11-03。
   <https://feast-solver.org/features.htm>　｜ <https://www.feast-solver.org>

### 谱切片 / 多项式滤波

9. **R. Li, Y. Xi, L. Erlandson, Y. Saad**（Univ. of Minnesota），"The Eigenvalues Slicing Library (EVSL): Algorithms, Implementation, and Software", *SIAM J. Sci. Comput.* **41**(4), C393–C415, **2019**；预印本 **arXiv:1802.05215**（2018-02-14）。
   <https://doi.org/10.1137/18M1170935>　｜ <https://arxiv.org/abs/1802.05215>　｜ 全文 HTML：<https://arxiv.org/html/1802.05215v1>

10. **T. Sakurai, H. Sugiura**（Univ. of Tsukuba），"A projection method for generalized eigenvalue problems using numerical integration", *J. Comput. Appl. Math.* **159**(1), 119–128, **2003**.
    <https://www.sciencedirect.com/science/article/pii/S037704270300565X>

11. **z-Pares**（Sakurai 组，Univ. of Tsukuba，CREST 项目），MateriApps 条目。
    <https://ma.issp.u-tokyo.ac.jp/en/app/1710>　｜ 讲稿：<https://www.ccs.tsukuba.ac.jp/wp-content/uploads/sites/14/2012/03/CCS-LBNL2012_sakurai.pdf>

12. "A Thick-Restart Lanczos Algorithm with Polynomial Filtering for Hermitian Eigenvalue Problems", *SIAM J. Sci. Comput.*, **2016**.
    <https://doi.org/10.1137/15M1054493>

### 反迭代 / 正交性 / LAPACK

13. **LAPACK Users' Guide**, "Further Details: Error Bounds for the Symmetric Eigenproblem"，**Susan Blackford**，1999-10-01。
    <https://netlib.org/lapack/lug/node90.html>
    → 本文 §3.2 全部原文引自此页（`xSTEIN` 正交性例外、`θ ≲ ε‖A‖/gap` 角度界）。

14. **Reference-LAPACK**，`SRC/dstein.f`（`DSTEIN`，LAPACK 3.2，2006-11）。
    <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dstein.f>　｜ <https://www.netlib.org/lapack/double/dstein.f>
    → `ORTOL = 1e-3·‖T‖₁`、`PERTOL = 10|ελ|`、`MAXITS=5`、`EXTRA=2`、随机初值 `DLARNV`、`DLAGTF/DLAGTS` LU 部分主元、MGS 局部再正交，全部原文。

15. **Reference-LAPACK**，`dstebz.f`（`DSTEBZ`，LAPACK 3.3.1，2011-04）。
    <https://www.netlib.org/lapack/double/dstebz.f>
    → 二分求特征值；引用 **W. Kahan, "Accurate Eigenvalues of a Symmetric Tridiagonal Matrix", Report CS41, Stanford, 1966-07-21**。

### 二分 / 惯性 / 并行

16. **S.-S. Lo, B. Philippe, A. H. Sameh**，"A Multiprocessor Algorithm for the Symmetric Tridiagonal Eigenvalue Problem", *SIAM J. Sci. Stat. Comput.* **8**(2), **1987**。
    <https://doi.org/10.1137/0908019>　｜ 作者自存版（403，未读到）：<https://www.irisa.fr/sage/bernard/publis/TREPS87.pdf>

17. **V. Volkov, J. W. Demmel**（UC Berkeley），"Using GPUs to Accelerate the Bisection Algorithm for Finding Eigenvalues of Symmetric Tridiagonal Matrices", **UCB/EECS-2007-179**，2007-12-29（= LAPACK Working Note #197）。
    <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2007/EECS-2007-179.html>　｜ PDF：<https://www2.eecs.berkeley.edu/Pubs/TechRpts/2007/Archive/EECS-2007-179.pdf>　｜ LAWN 索引：<https://www.netlib.org/lapack/lawnspdf/>
    → **156× vs MKL `sstebz`** 原文出自此页摘要。

18. "Optimizing Givens' Algorithm for Multiprocessors", *SIAM J. Sci. Stat. Comput.* **9**(3), **1988**。
    <https://doi.org/10.1137/0909039>

19. "Bisection is not Optimal on Vector Processors", *SIAM J. Sci. Stat. Comput.* **11**(1), **1990**（**作者未获取**，见 §6）。
    <https://doi.org/10.1137/0910015>

### 其他

20. **Intel oneMKL**，"The FEAST Algorithm"（Developer Reference）。
    <https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-2/the-feast-algorithm.html>
    （页面抓取被 JS 遮挡，仅确认存在；**未抄录其参数**）

21. "Randomized-Accelerated FEAST: A Hybrid Approach for Large-Scale Eigenvalue Problems", **arXiv:2512.01257**（2025-12）。
    <https://arxiv.org/html/2512.01257>
    → §1.6 的 FEAST/ARPACK 对比表；**预印本，低置信，见 §6 #14**。

22. "An improved mixed-precision FEAST algorithm for solving symmetric eigenvalue problems", *HPCC* **2024**。
    <https://doi.org/10.1109/hpcc64274.2024.00100>（**仅摘要**）

---

## 附：对本组具体规格的直接建议（`[推导]`）

1. **n = 15/16/50/64**（A 完全放进 UB，甚至整个 Q 也放得下）：
   - Q @ n=64 是 16384 B，**UB 里能装 11 份**。
   - 可以彻底"单核算完 + 全核复制 A"→ **0 次屏障**。
   - P0 路线的 Stage 2/3 完全是**核内串行**，不需要跨核。**这是最稳的 12 格里的一大半。**

2. **n = 200**（A = 160000 B，占 UB 的 85%）：
   - A 仍能整块放，但**没有余量放 Q 或 Y**。
   - 必须分离"持有 A 的核"与"持有 T/Q 的核"，或流式。
   - 建议：**只把三对角 T（2n = 1600 B）留在 UB，A 用完即弃** —— 这正是 P0 路线的好处：Stage 2/3 只碰 T。

3. **n = 256**（A = 262144 B > UB）：
   - **这是唯一必须认真设计的规格。**
   - 关键判断：Stage 2/3 **只需要 `T`（2048 B）和 `Q`**。如果 Stage 1 的三对角化已经把 `Q` 切分到各核（现有 Householder 分块 WY 应该是这么做的），那么 **Stage 2/3 依然零同步**。
   - **风险集中在 Stage 4 回代**：`V = Q·Y`，`Q` 与 `Y` 都是 262144 B。
     可行布局（`[推导]`）：每核持有 `Q` 的 7 行（7168 B）+ 从 GM 流式读 `Y` 的列块（如 16 列 = 16384 B），每次产 7×16 的输出块。**全程 0 次屏障**（各核写不重叠区域，末尾 1 次屏障保证可见性）。
   - **需要实测**：这个流式回代的 GM 带宽代价。**这是 12 格里唯一可能需要放弃 P0、退回分块 WY 的地方。**

4. **优先做的一件事**：先量一下"现状 193 ms（n=256）"在 Stage 1（三对角化）/ Stage 2（Sturm/QL 求 λ）/ QL 累积变换求 Q 三段之间怎么分配。**如果 λ 那一段已经很小，那么 P0 换掉它对总分帮助有限；真正的杠杆在"用反迭代替代 QL 累积"这一段。** 这个测量决定 P0 值不值得做。
