# 分治合并段（secular 方程）的并行化：文献调研

> 场景：fp32 实对称 `eigh`，n=256，昇腾 910B（40 AIV），Cuppen D&C 已正确但 193 ms（`tbest` 1047 µs，慢 184×；单核等效效率 0.178%；仅 4/40 核在跑；secular 段 35 ms ≈ 18%）。
> 本文只回答一件事：**合并段（尤其 secular 求根）在文献里怎么并行、最快能多快、我们 184× 的差距怎么拆。**
> 所有数字均给出出处；凡属"按题给数字推算"的，明确标注 `[推算]`，不算文献结论。

---

## §0 七行摘要

1. **secular 求根最快的实用实现**：Li(1994) 的 Hybrid（Middle Way + Fixed Weight + Gragg 切换）与 LAPACK `dlaed4`（Gu–Eisenstat 1995 的原点平移 + 三极点切换），**每根典型 1–2 次迭代、最坏 15–16 次**（Li 表 4，n=30 glued Wilkinson，判据 (52)），LAPACK 硬上限 `MAXIT=30`；单根代价 O(K)。**根之间零依赖，文献里确实就是"一根一线程/一进程"地铺开**（Gates 2018 Alg.4 `parallel for i=1..m`；Tisseur–Dongarra 1998 把根摊到各进程），因此**按根并到 40 核在原理与实现上都成立**，上限 = min(根数, 核数)。
2. 但**按根并行的收益天花板由"最长根"决定**：Tisseur & Dongarra 明说"这部分执行时间由迭代次数最多的那个特征值决定"（LAWN132 §4.2），所以并行前必须先压低**峰值**迭代数（这正是 Li Hybrid 的设计目的），否则 40 核里最慢那根决定整段墙钟。
3. **合并段在 D&C 里是绝对大头，且越靠根越重**：merge 总 flop = `4/3·n³`，其中**最顶层一次合并就占 `n³`（约 75%）**，倒数第二层占 1/4，其余只占 1/12（Pichon 2015, ICL-UT-776, 式(8)）；Gates 2018 的 profile 直接说"时间几乎都在 merge、在 `W̃U` 与 `Q̃V` 两个矩阵乘、且集中在树顶两层"。
4. **顶层合并同时是并行度的瓶颈**：顶节点只有 n 个根 + 一个 n×n GEMM，n=256 时该 GEMM 仅 16.8 MFLOP，**40 个核分不到有意义的活**；文献里所有"高并行"实现（ScaLAPACK/ELPA/PSDC）都靠 n≥数万才摊得开。
5. **secular 段本身几乎不耗 flop、只耗延迟**：顶节点解全部 K 个根是 O(K²)≈0.3–2×10⁵ FLOP，只占该节点 n³ 的 **0.4%–2%**；我们实测它占 18% 墙钟 ⇒ **约 10–40× 的延迟放大**，这是向量化/访存/分支问题，不是算力问题。`[推算，基于 ICL Table I 的 Θ(k²) 与本题 n=256]`
6. **单核效率的标杆**：Tisseur–Dongarra 的并行 D&C 跑到**矩阵乘峰值的 50%（SP2）/40%（PII 集群）**，并注明该比例已含排序开销 —— 也就是说"优秀 D&C ≈ GEMM 峰值的一半"，这是我们该对齐的效率锚点，而不是 100% 峰值。
7. **184× 的拆法**（详见 §7）：若 `tbest` 是单核成绩（最可能），则 184× ≈ **单核效率 737×** ÷ **我们多用了 4 个核**；要摸到 41 µs 需 **每核 21% 峰值 × 40 核**（= 4707×，其中 10× 来自加核、470× 来自单核效率）。

---

## §1 Q1 — secular 方程求根的高效 / 并行实现

### 1.1 每个分量方程的最快求根算法与迭代次数

**问题形态**：`f(λ) = 1 + Σ_j z_j²/(d_j − λ) = 0`，第 i 个根落在 `(d_i, d_{i+1})`，共 K 个根。

**结论（按年代演进，均有原文）**：

| 方法 | 迭代次数（实测） | 出处 |
|---|---|---|
| Newton（朴素） | 局部线性化，`f` 有极点，切线与实轴交点可能跑出区间；文献直接判"不是好方法" | Li 1994, LAWN89 §2 |
| BNS 有理密切插值（"从左侧逼近"） | 贴近极点时爆炸：λ₃ 在 ε=1e-3/1e-6/1e-10 下需 **13 / 24 / 37** 次 | Li 1994, LAWN89 表 1 |
| "从右侧逼近" | 对称地坏（λ₁ 需 13/23/36 次） | 同上 表 2 |
| **Middle Way（Li 新）** | λ₃ 降到 **5 / 6 / 5**；n=30 glued Wilkinson 上多数根 **2 次**，最坏 **16–17** | 同上 表 2、表 4 |
| **Middle Way + 判据 (52)** | 多数根 **1 次**，n=30 上最坏 **16**（另一根 15）；(52) 比 (49) 普遍早停 1–2 次 | 同上 表 3、表 4 |
| Sorensen–Tang 早期 D&C 代码 | 同一批根上 **2–37 次**（如 18/18 根 37 次、15/15 根 27 次） | 同上 表 4 第 5 列 |
| **Hybrid（Li 推荐，工程采用）** | 峰值迭代数被压到"相对小"，且"区域二次收敛"更大 | Li 1994 §5–6；Tisseur–Dongarra 1998 §4.2 采用 |
| **LAPACK `dlaed4`（Gu–Eisenstat）** | `MAXIT = 30` 硬上限；三极点切换 `SWTCH3`、原点切换 `ORGATI` | LAPACK 3.12 `SRC/dlaed4.f` |

要点：
- **每根 1–2 次迭代是可达的**，前提是 ①初值取区间内合适点、②用有理（而非线性）模型、③停止判据用相对量 `(52)` 而非绝对量 `(49)`（Li 表 3：判据 (52) 普遍省 1–2 次）。
- **"最坏根"才是并行墙钟**：n=30 的例子最坏 16 次，是典型值的 8–16 倍。40 核按根切分时，如果某根要 16 次，其它 39 核全部空等。
- 每根每次迭代是 O(K)（一次 `f` + 一次 `f'` 的扫描），所以**单根 O(K)、全部根 O(K²)**；LAPACK `dlaed3` 里就是

  ```fortran
  DO 20 J = 1, K
     CALL DLAED4( K, J, DLAMBDA, W, Q( 1, J ), RHO, D( J ), INFO )
  ```
  （LAPACK 3.12 `SRC/dlaed3.f`）——**参考实现是"一根一根顺序解"**，这就是我们现在的做法。

来源：
- Li, R.-C., *Solving Secular Equations Stably and Efficiently*, LAPACK Working Note 89 / UT-CS-94-260, 1994 — https://netlib.org/lapack/lawnspdf/lawn89.pdf
- LAPACK 3.12 `dlaed4.f` — https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed4.f
- LAPACK 3.12 `dlaed3.f` — https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed3.f

### 1.2 多根同时求（SIMD / 向量化）：文献能做到什么程度

**已证实的做法（有原文）：**

1. **"一根一线程/一进程"，即根级并行**——这是文献里唯一成体系的做法，且 GPU 上就是 `parallel for`：
   > Algorithm 4 Merge step of divide and conquer algorithm (lasd3) … `parallel for i = 1 to m: compute ωi by solving (5)` … `parallel for i = 1 to m: compute zi by (6)`
   —— Gates, Haidar, Dongarra et al., *Parallel Computing* 74 (2018) 3–18, §7.2 Alg.4
   https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf

2. **分布式下把根摊到各进程**：Tisseur–Dongarra 的 ScaLAPACK 版 D&C 用二维块循环分布，把"每个特征值的求根"分到各进程，且**用二维分布来缓解 deflation 不均导致的负载失衡**：
   > "…the computation is distributed among the 4 processes. This solves some of the load balancing problems that may appear when deflations are not evenly distributed…"
   —— Tisseur & Dongarra, LAWN132 (1998) §4.1
   https://netlib.org/lapack/lawnspdf/lawn132.pdf

3. **线程级"按特征向量面板"切分**（面板 = 一组根）：PLASMA 版 D&C 把 merge 切成 `PermuteV / LAED4 / ComputeLocalW / ReduceW / CopyBackDeflated / ComputeVect / UpdateVect` 七类任务，`LAED4` 按面板并行提交给 QUARK 运行时：
   > "…allows us to directly call LAPACK internal subroutines such as LAED4 for computing the solution of the secular equation on each eigenvector."
   —— Pichon et al., *Divide and Conquer Symmetric Tridiagonal Eigensolver for Multicore Architectures*, ICL-UT-776-2015, §IV
   https://icl.utk.edu/files/publications/2015/icl-utk-776-2015.pdf

4. **"多个 merge 一起批处理"**：2026 年的 GPU 值-only D&C 明确用 "batched CUDA kernels over all active merges" 把同一层的多个合并（以及其中的 secular 根）打包发射：
   —— Zhan & Zhang, arXiv:2605.26599 (2026-05-26) https://arxiv.org/html/2605.26599v1

**文献里没有找到的（诚实结论，见 §8）：**
- 没有找到"把 32/64 个根打进一个 SIMD 向量、锁步迭代"的**公开实现 + 迭代次数实测**。所有已发表实现都是**标量根 + 线程/进程并行**（每根仍走完整的 Newton/有理迭代，分支不可预测）。
- 因此"SIMD 批量求根"在**原理上可行**（根彼此独立、迭代格式相同、K 固定），但**没有可引用的先例数据**；任何"能快 N 倍"的说法都必须自己实测。

**对我们（40 AIV）的直接含义**：
- 根数足够：顶节点 256 根 ≥ 40 核，**按根铺满 40 核是"有活可干"的**；
- 但每根迭代次数**离散度大（1–16）**，若各核独立跑各自的根，墙钟 = 最慢根；若改"锁步向量化"（每轮所有根一起迭代，直到全部收敛），墙钟 = 最慢根的迭代数 × 每轮代价，**没有本质改善**，除非把"最慢根"单独拎出来做尾处理（长尾 = 少数根，正好可以串行收尾）。

### 1.3 `dlaed4` 的"保证收敛"策略：具体怎么做、原文给多少

**核心问题**：`d_j − λ` 在 λ 贴近极点时会灾难性抵消，算出 O(ε|d_j|) 而非 O(ε|d_j−λ|) 的误差 ⇒ 特征向量不正交（表 5.1：β=1e-8 时 `‖QᵀQ−I‖ = 8.3e-8`）。

**Gu–Eisenstat 的做法（Arbenz 讲义 §5.8 复述得最清楚）：**

1. **原点平移**：把坐标原点从 0 移到 `d_i` 或 `d_{i+1}`（哪个近移哪个，判据 `f((d_i+d_{i+1})/2) > 0`），于是"最小的那个 `d_j − λ`"被表示成 `Δ`，**不再做减法抵消**。
2. 方程改写为（Arbenz 式 5.36）：
   `(c₁Δ_{i+1} + c₂Δ_i + c₃Δ_iΔ_{i+1}) − (c₁+c₂+c₃(Δ_i+Δ_{i+1}))·η + c₃η² = 0`
   对 `η` 解二次方程——**一次插值就有闭式解，不需要迭代到收敛**。
3. **三极点切换**（LAPACK 里叫 `SWTCH3`）：当区间两侧权重都不可忽略时，用 3 个极点做有理插值；否则退回 2 极点。
4. 结论：**不需要扩展精度**，且算出的特征向量是"某个轻微扰动矩阵的精确特征向量"（后向稳定）。
   > "…a stable implementation of this latter algorithm is available in LAPACK."
   —— Arbenz, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, Ch.5 §5.8
   https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf
5. 原始论文的自我定位：
   > "The key elements are a new, stable method for finding the spectral decomposition of a symmetric arrowhead matrix and a new implementation of deflation."
   —— Gu & Eisenstat, *A Divide-and-Conquer Algorithm for the Symmetric Tridiagonal Eigenproblem*, SIAM J. Matrix Anal. Appl. 16(1):172–191, 1995, doi:10.1137/S0895479892241287

6. **Li 一侧的"保证"是收敛速度保证，不是精度保证**：Hybrid 在两种插值间切换，切换判据是
   > "…switch is made … if `f_new · f_pre > 0` and `|f_new| > 0.1·|f_pre|`"
   （即"同号且几乎没改进"就换格式），并证明 Hybrid 的二次收敛区域更大、峰值迭代数更小（Li 1994 §5–6）。

**给我们的两条硬约束**（来自 LAPACK 源码，可直接抄）：
- `MAXIT = 30`：任何根的迭代上限，超了置 `INFO=1`（失败）；
- 必须同时输出 `DELTA(j) = d_j − λ_i`（`dlaed4` 的 `DELTA` 参数），因为**特征向量列 = z ∘ 1/Δ 再归一化**，这是稳定性的关键，不是可选优化。

### 1.4 有没有"避免求根"的替代

有，而且是一个**理论上更优但工程上少见**的方向：

- **把 N 个根一次性算到 O(CN)**（而不是逐个 O(N²)）：
  > "We present a novel multilevel algorithm which computes N roots of the secular equation in O(CN) computer operations, where C depends on the desired accuracy. Since current methods of solution require O(N²) operations…"
  —— Livne & Brandt, *N Roots of the Secular Equation in O(N) Operations*, SIAM J. Matrix Anal. Appl. 24(2):439–453, 2002, doi:10.1137/S0895479801383695
  它用**多层（multigrid 式）求和**批量求全部根，并明确说可作为 D&C 类三对角求解器的替代。**但**：常数 C 依赖精度、实现复杂、且没有见到在 GPU/向量核上的成熟实现（§8）。
- **结构化的合并**：利用合并矩阵 `Q̂ = (u_i v_j/(d_i−λ_j))` 是 **Cauchy-like / 非对角低秩**，把 O(n³) 的 merge GEMM 降到近 O(n²)：
  —— PSDC（arXiv:2008.01990 / IEEE TPDS 2020, doi:10.1109/TPDS.2020.3019471）用 PSMMA；同源的 HSS/"superfast D&C" 见其引文 [13,16]。
  这条路**同时绕过"逐个求根"和"稠密 GEMM"**，是唯一能把 n=256 的 22 MFLOP 合并段实质降下来的方向；但对 n=256 而言秩结构阈值（PSDC 在 n=30000 时才在 K>20000 启用）**远大于 256**，不适用。

---

## §2 Q2 — D&C 合并的整体并行度

### 2.1 总并行剖面：合并是"层内并行 + 节点内串行"的混合

**结构事实（有公式）**：D&C 在 n 的三对角上递归二分，第 ℓ 层有 `2^ℓ` 个节点、每个规模 `n/2^ℓ`，**同层节点彼此独立**（可并行），**单个节点的合并内部是"解 K 个根 → 生成 K 列 → 一个 GEMM"的三段流水**。

总 flop（Pichon 2015 式 (8)，原文）：
```
n³ + 2(n/2)³ + 4(n/4)³ + … = Σ_{i=0}^{log n} 2^i (n/2^i)³ = 4n³/3 + Θ(n²)
```
并且原文明确：
> "…the overall complexity is dominated by the cost of the last merge which is about n³ operations. The two penultimate merges require n³/4 operations and the rest of the algorithm only requires n³/12 operations. Considering this result, computing both independent subproblems and merging steps in parallel seems to be important."
—— ICL-UT-776-2015, §III/式(8)

⇒ **最顶层一次合并 = 全部合并 flop 的 75%，且它是一个串行节点。** 这直接决定了 D&C 的"可并行上限"：跨层并行只能拿到 25%，剩下 75% 必须在**单节点内部**（根 + GEMM）找并行。

实际 profile 也印证"重心在顶层"：
> "Most of the time is spent in the merge step, in particular, in the matrix multiplies W̃U and Q̃V. Further, most time is spent in the top couple levels of the recursion tree, near the root, rather than in the leaf nodes."
—— Gates et al. 2018, *Parallel Computing* 74:3–18, §7.2

### 2.2 ELPA / PLASMA / ScaLAPACK 里合并段占多少（实测百分比）

文献里**直接给"merge 占 D&C 内部百分比"的数字很少**，能确证的是下面这些，按可信度排列：

| 实现 | 实测数字 | 口径 | 来源 |
|---|---|---|---|
| ScaLAPACK 并行 D&C（Tisseur–Dongarra） | D&C 整体跑到**矩阵乘峰值的 50%（IBM SP2）/ 40%（PII 集群）**，且"已含最后排序开销" | 效率而非占比；说明 D&C 的天花板 ≈ GEMM 峰值的一半 | LAWN132 §6 |
| 同一实现的定性结论 | "**D&C 的主要开销在计算 `QU`**，整个实现的效率取决于这个 back transformation 的实现" | 合并 GEMM 是主项 | LAWN132 §4.3 |
| GPU SVD-D&C（lasd3 同构） | "时间几乎都在 merge，尤其是 `W̃U`、`Q̃V` 两个矩阵乘；且集中在树顶两层" | 定性 + Fig.8 profile | Gates 2018 §7.2 |
| PLASMA D&C vs MKL | 比 MKL `dsyevd` **快 2–5×**；比 MR3-SMP **最多快 25×**（极少数慢 1.8×） | 端到端 | ICL-UT-776 Abstract / §VI |
| 16 进程、n=15000 的 D&C | 三对角求解 **92.4 s**，同问题 QR 是 **2054 s**（22×） | 绝对时间 | Bientinesi, Dhillon, van de Geijn, SISC 27(1), 2005 |
| 同上、n=32000、16 进程（MRRR 对照） | reduction 4876 s / **三对角 118 s** / backtransform 1388 s | 分阶段绝对时间；说明"三对角段"在大 n 时可以只占 ~2% | 同上 |
| ELPA 三步流水 | 变换到三对角 → 三对角求解（**D&C**）→ back-transform 三步分别计时；**ELPA2 里 back-transform 是最贵的一步**，ELPA1 里它只占小头 | 定性 + 图 | Yu et al., *Comput. Phys. Commun.* 262:107808 (2021) https://www.osti.gov/servlets/purl/1773653 |

**怎么读这些数字**：三对角段（含 merge）占端到端比例**强烈依赖 n 和并行度**——n 越大、核越多，reduction/back-transform 的 O(n³) GEMM 越能吃满硬件，D&C 段占比反而被压小（n=32000 时 118/6382 ≈ 1.8%）。**n=256 恰好相反**：三对角化只有 22 MFLOP、back-transform 33 MFLOP，全是小 GEMM，三段都吃不满 ⇒ **D&C 合并段的相对占比会显著高于大 n 场景**，这与我们实测 18%（secular 单段）方向一致。

> **⚠ 未能证实**：ELPA/PLASMA 论文里"merge 占 D&C 段 X%"这种精确百分比，本次检索没有拿到原文数字（ELPA 的相关图是位图，正文只给定性结论）。见 §8。

### 2.3 有没有"把合并段按根并到 p 个核"的实现？给数字

**有，而且就是主流做法**，但都没有单独报告"按根并行带来的加速比"：

1. **ScaLAPACK**：根随二维块循环分布摊到各进程（LAWN132 §4.1），并行效率由图 6.6/6.7 给出（问题规模随进程数线性增长，弱扩展），**没有给"仅按根并行"的分离加速比**。
2. **PLASMA**：`LAED4` 按"特征向量面板"批量提交（面板大小 = tile，典型 nb=... 量级），任务化后由 QUARK 调度；相对 MKL 的端到端收益 **2–5×**（ICL-UT-776）。
3. **GPU（lasd3）**：`parallel for i=1..m` 直接一根一线程/一块，配套 batched GEMM；相对 CPU LAPACK 的端到端收益见 Gates 2018 的 Fig.8/§7（数倍量级）。
4. **值-only GPU D&C（2026）**：把同层所有活跃合并 + 其 secular 根打成 batch 发射，主打"省掉 O(n²) 特征向量状态"而非求根加速。

**结论**：按根铺到 p 核在**工程上是成熟套路**，但文献从没把它当作独立优化点量化；能引用的是端到端 2–5×（PLASMA vs MKL）和 22×（D&C vs QR @ n=15000）。

### 2.4 40 核、n=256 的 D&C 实际加速比：文献有没有强扩展数据

**没有。** 检索到的所有强/弱扩展数据都在 n ≥ 1500（LAWN132 固定每进程规模）、n=20000–100000（ELPA）、n=30000（PSDC，4096 进程）量级；**没有任何论文报告 n≤256 在 40 核上的 D&C 强扩展**（§8）。

只能给结构性推算 `[推算]`：
- 顶节点可并行单元：256 个根（阶段 A）+ 一个 256×256×256 的 GEMM（阶段 B，16.8 MFLOP）；
- 40 核分 16.8 MFLOP ⇒ **每核 0.42 MFLOP**，即每核约 2 个 64×64×256 的块 ⇒ GEMM 的面体比极差，按经验只能跑到峰值的个位数百分比；
- 因此**n=256 的 D&C 在 40 核上不可能接近线性**；合理预期是"根阶段接近线性（256/40≈6.4 路，扣掉最长根后 3–4×），GEMM 阶段 2–5×"。

---

## §3 Q3 — 分块 / 分层合并（batched merge）

### 3.1 "一层里同时合并多个节点"（batched merge）

**有，两条路线：**

1. **同层批量发射（kernel batching）**：2026 的值-only D&C 把"同一层所有活跃 merge"的 secular 根、deflation、GEMM 打包成 batched kernel 一次发射（"batched CUDA kernels over all active merges"），主要收益是**消除每层多次 kernel launch 与 O(n²) 中间态**，而不是提高单节点效率。
   —— arXiv:2605.26599 (2026)
2. **同层结构化 GEMM（算法级 batching）**：PSDC 把"整个 D&C 的 back-transform"重写成**结构化矩阵乘 PSMMA**（利用 Cauchy-like 生成元，本地直接构造子块、免通信），相对 ScaLAPACK `PDSTEDC` **1.4–1.6×**（deflation 少的矩阵），并可扩展到 4096 进程。
   —— arXiv:2008.01990 / IEEE TPDS 2020, doi:10.1109/TPDS.2020.3019471

**收益量级**：1.4–1.6×（PSDC）、2–6×（CA-SBR，见下）。没有"同层批量合并"单独带来的 >2× 报告。

### 3.2 SBR / CA-SBR 能不能用于 n=256；同步次数降多少

- **SBR（successive band reduction）** 是把稠密矩阵先降到**带宽 b**、再降到三对角的两阶段归约，为的是把 O(n³) 的归约变成 BLAS-3；CA-SBR（Ballard–Demmel–Knight）进一步用"多 bulge 同时 chase"把**消息数**渐近降低。
  > "We also introduce a new algorithm, CA-SBR, which communicates asymptotically less than all other approaches." … "Our implementations obtained 2−6× speedups over state-of-the-art library implementations."
  —— Ballard, Demmel, Knight, *Avoiding Communication in Successive Band Reduction*, UCB/EECS-2013-131 (2013)；会议版 PPoPP'12 pp.35–44
  https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/EECS-2013-131.pdf
- **对 n=256 不适用**：SBR 的收益来自"band 宽度 b 与 cache/消息的权衡"，其渐近优势要 n 远大于 b 才显现；n=256 的整个归约只有 22 MFLOP，**阶段本身就不是瓶颈**（我们 193 ms 里归约远小于合并）。把 SBR 搬进来只会增加同步与代码复杂度。
- **同步次数的定量**：CA-SBR 的贡献是"消息数从 Θ(n) 级降到 Θ(√·) 级"这类渐近结论 + 实测 2–6×；**具体到 n=256、40 核的同步次数，文献没有给**（§8）。对我们更相关的"同步"其实是 **AIV 核间同步**，而这属于实现层，文献无对应数据。

### 3.3 有没有"合并段的 GEMM 化"

**合并段本来就已经是 GEMM 化的**，这一点常被误解：
- LAPACK `dlaed3` 的注释直说："…then updates the eigenvectors by multiplying the matrix of eigenvectors of the pair of eigensystems being combined by the matrix of eigenvectors of the K-by-K system"（`SRC/dlaed3.f`），实际调用 `DGEMM`。
- PLASMA/TD&C/Gates 的全部优化都围绕"把这个 GEMM 切块、批量、上加速器"。
- 更进一步的是**结构化 GEMM**（PSDC 的 PSMMA）与**多层求和**（Livne–Brandt），前者 1.4–1.6×，后者理论 O(CN)。

⇒ 对我们：**"把合并写成批量小 GEMM"不是新想法，而是标准做法**；真正非标准的是"n=256 时这些小 GEMM 在 Cube 上效率极低"，需要用 batching（把同层多个节点/多个根的 GEMM 拼成大 GEMM）来抬高面体比——这正是 §3.1 两条路线在做的事。

---

## §4 Q4 — 单核效率：563× 的空洞怎么填

### 4.1 D&C 里最耗时的三个内核与 flop 占比

| 内核 | 复杂度（K = 非 deflated 秩） | 在 n=256 的 flop（`[推算]`） | 占比 |
|---|---|---|---|
| **合并 GEMM** `V = Ṽ·X`（dlaed3 尾部） | Θ(n·k²)，顶节点 ≈ n³ | 16.8 MFLOP（顶节点） | 顶节点内 ~100%；全 merge 22.4 MFLOP |
| deflation + 置换（dlaed2） | Θ(n²) 判据 + Θ(n(n−k)) 拷贝 | ~0.1–0.5 MFLOP | 小 flop、大访存 |
| **secular 求根**（dlaed4×K） | Θ(k²) | 0.03–0.2 MFLOP | **0.4%–2%** |
| 稠密 back-transform（端到端） | ~2n³ | 33.6 MFLOP | 端到端第二大 |
| tridiagonalization（端到端） | 4/3·n³ | 22.4 MFLOP | 端到端第一/第二 |

来源：ICL-UT-776 Table I（"Permute eigenvectors Θ(n²) / Solve the secular equation Θ(k²) / Compute stabilization values Θ(k²) / Permute copy-back Θ(n(n−k)) / Compute eigenvectors X of R Θ(k²) / Compute eigenvectors V = ṼX Θ(nk²)"）；Gates 2018 §7.2；Arbenz Ch.5。

**注意 deflation 的杠杆**：总 flop 可降到 `(4/3)(1−δ)²n³`（δ = 可 deflate 的比例，MRRR 综述 arXiv:1401.4950 引 [136]）。δ=0.5 时合并 flop 降到 1/4 —— 这比"把 40 核用满"更省事。

### 4.2 rank-one update（`A + ZZᵀ`）的最快实现：能不能上 Cube

- D&C 的"rank-one update"有两层含义，**别混**：
  1. **数学上的 rank-one 修改** `D + ρzzᵀ`（要解 secular 方程）——这部分**本质是标量/超长依赖**，不能 GEMM 化；
  2. **特征向量更新** `V = [Q₁;Q₂]·Û` ——这是**纯 GEMM**，`dlaed3` 用 `DGEMM` 做，**可以且应该上 Cube**。
- 没有"用 `syr2k` 做 D&C 合并"的文献——因为合并的更新对象是**特征向量矩阵**（n×k），不是矩阵本身；`syr2k` 适用的是"矩阵被 rank-2k 修改"的场景，不是这里。
- **Cube 上的正确形态**：把同层所有节点的 `[Q₁;Q₂]·Û` 拼成一个 batched GEMM；顶节点单独一个 256×256×256 GEMM（16.8 MFLOP），在 Cube 上属于"极小 GEMM"，必须靠 batching 才有面体比。

### 4.3 有没有"用 GEMM 重写 D&C 合并"的实践，收益多少

- PLASMA：把 merge 拆成 7 类任务、GEMM 化 + 任务调度 ⇒ 比 MKL `dsyevd` 快 **2–5×**（ICL-UT-776）。
- Gates 2018（GPU）：把 `W̃U`、`Q̃V` 两个 GEMM 搬到加速器 + batched ⇒ 数倍（同文 Fig.8）。
- PSDC：把 GEMM 换成**结构化** GEMM ⇒ 比 ScaLAPACK 快 **1.4–1.6×**、可扩到 4096 进程。
- TD&C：先把稠密矩阵降到 band 再 D&C，"把 level-2 BLAS 的面板分解转成 level-3 BLAS"（paper_DnC.pdf §1）。

### 4.4 D&C 的 flop 下界：n=256 理论最快多少

- **合并**：`4/3·n³ = 22.4 MFLOP`（n=256，ICL 式(8)）；
- **三对角化**：`4/3·n³ = 22.4 MFLOP`；
- **稠密 back-transform**：`≈2n³ = 33.6 MFLOP`；
- 合计 `≈ 4.67n³ = 78.4 MFLOP` —— **与题给 79 MFLOP 几乎完全吻合** `[推算]`，说明 79 MFLOP 是"整条 eigh 流水（含 back-transform）"的量级，而不是只有 D&C。
- **下界时间**：79 MFLOP ÷ 40×230.5 GFLOP/s = **8.6 µs**（100% 峰值，零开销）；
- 按 Tisseur–Dongarra 的"优秀 D&C ≈ GEMM 峰值 50%"，现实下界 ≈ **17 µs**；按每核 21% 则 **41 µs**。
⇒ **"41 µs 级"不是玄学，它正好等于"40 核 × 每核 21% 峰值"**。

---

## §5 Q5 — 小规模（n≤256）到底值不值得用 D&C

### 5.1 n=256 时 D&C / QR / MRRR / 二分反迭代谁最快

**证据链（按 n 从小到大）：**
- **串行、各种 n**：早期 LAPACK 串行 Cuppen 实现"divide and conquer was uniformly the fastest algorithm"（对 QR、bisection/inverse iteration 的比较，DEC Alpha + 优化 BLAS）—— LAWN69 摘要（https://netlib.org/lapack/lawnspdf/lawn69.pdf，仅摘要级引用，未通读全文）。
- **串行**：MRRR flop 最少，但"由于数值 deflation 与更高的 flop 率，**D&C 可以更快**"；n=4289 时**线程越多 D&C 越占优**，直到超过 MRRR —— arXiv:1401.4950（MRRR 综述, 2014）§1。
- **多核**：PLASMA D&C 比 MKL（`dsyevd`）快 2–5×、比 MR3-SMP 最多快 25×（ICL-UT-776）。
- **大 n/GPU**：D&C 对 QR 的优势是数量级的（n=15000：92.4 s vs 2054 s）。

**n=256 的诚实结论**：**没有一篇论文给出"n=256、多核、D&C vs QR vs MRRR"的实测对比**（现有基准的 n 要么 ≤ 几十（教科书例子），要么 ≥ 1500）。可推断的是：
- n=256 时全部算法都在 10⁸ FLOP 以下，**瓶颈是延迟/访存/并行粒度，而非 flop**；
- D&C 的优势来自"把工作转成 GEMM"，**n=256 的 GEMM 太小、优势被削弱**；MRRR 的 O(n²) 优势在 n=256 也无意义；
- **在 40 核上，谁先把并行粒度做细（根级/块级）谁赢**，算法选择反而是次要的。

### 5.2 "n 小于某阈值就换算法"的定量结论

- 文献只给了**方向性**结论，没有 n=256 附近的阈值：QR/BI 在"特征值 only"场景是 LAPACK 默认（`stedc` 注释明确因 O(n²) 内存而把 values-only 默认设为 `steqr`）—— arXiv:2605.26599 引 LAPACK 文档。
- D&C 的**内存**是 O(n²)、QR 是 O(n)，这是"小 n 换算法"的真实动因之一（缓存/内存带宽），而不是 flop。
- 我们的场景（n=256、要全部特征向量、40 核）**D&C 仍是正确选择**；要换的不是算法，是**并行粒度**。

### 5.3 "41 µs 级"的实现靠什么做到

`[推算，基于题给数字]` 41 µs 对应 **1.93 TFLOP/s = 40 核 × 48.2 GFLOP/s/核 = 每核 20.9% 峰值**。
对照：
- Tisseur–Dongarra 的并行 D&C 在 SP2 上达到**矩阵乘峰值的 50%**（含排序）；
- 我们的 GEMM 若能在 Cube 上跑到 40–50%（n=256 的小 GEMM 现实值），再叠加根阶段的向量化，**21%/核 是可达的**；
- 关键不是"更聪明的数学"，而是：**① 40 核都用上；② 合并段不出现逐元素标量热点；③ 小 GEMM 批量拼大**。

---

## §6 总表：D&C 合并段各子步骤 × flop 占比 × 并行度 × 最快实现 × 来源

以 n=256、顶节点 K=256 为例；flop 占比以"顶节点总 flop ≈ n³ = 16.8 MFLOP"为分母。

| # | 子步骤（LAPACK 对应） | 复杂度 | flop 占比（顶节点） | 可并行度（顶节点） | 文献中最快实现 | 来源 |
|---|---|---|---|---|---|---|
| 1 | deflation 判据 + 压缩（`dlaed2`） | Θ(n²) 判据 / Θ(n(n−k)) 拷贝 | <3%（访存主导） | K 个根独立判定；拷贝按行并行 | 向量化判据 + Gu 置换把零分量压到底部 | ICL-UT-776 Table I；LAWN132 §4.3 |
| 2 | **secular 求根**（`dlaed4`×K） | Θ(k²) | **0.4%–2%** | **K 路（根完全独立）**；受最长根迭代支配 | Li Hybrid / Gu–Eisenstat 原点平移+三极点；1–2 iter/根 | Li 1994 表 2–4；Gu–Eisenstat 1995；LAPACK `dlaed4` `MAXIT=30` |
| 3 | 生成 Q 的列 `z/(d−λ)`（`dlaed3` 内） | Θ(k²) | ~1% | 与 (2) 同粒度，可融合 | 与求根融合，避免二次扫描 `Δ` | LAPACK `dlaed3`/`dlaed4`（`DELTA` 输出） |
| 4 | **特征向量 GEMM** `V=ṼX`（`dlaed3`→`DGEMM`） | Θ(n·k²) | **≈95%**（k≈n 时） | GEMM 块并行；n=256 时只有 ~16 个 64³ 块 | batched DGEMM（PLASMA/GPU） | ICL-UT-776；Gates 2018 §7.2；LAWN132 §4.3 |
| 5 | 置换 / 写回（gather/compact） | Θ(n²) | <5%（纯访存） | 全并行（带宽受限） | 折叠进 GEMM 的 B 矩阵，消除独立 write-back | LAWN132 §4.3（Gu 置换策略） |
| 6 | 稠密 back-transform（端到端） | ~2n³ | 端到端 42% | GEMM | 两阶段归约 + GEMM（ELPA2） | Yu et al. 2021 |

**读表要点**：
- **算术上 95% 在 #4（GEMM），#2 只占 0.4%–2%**；我们实测 #2 占 18% ⇒ **#2 的时间/算术比被放大了 ~10–40×**，这就是"563× 空洞"的主要来源之一。
- #4 的并行度在 n=256 时**天然不足**（块太少），所以真正的加速必须来自"**把同层多个节点的 #4 拼成一个大 batched GEMM**"，而不是把 #4 切得更碎。
- #5 是我们实测 8–10 ms 的那个"伪 GEMM gather + 写回"；文献里它是**可被消除**的（Gu 置换把零分量压到底部，使 GEMM 变窄；拷贝 Θ(n²) 只在 deflation 少时才显著）。

---

## §7 184× 差距的量化拆分：多少靠加核、多少靠单核效率、多少靠换算法

### 7.1 先把题给数字变成恒等式

```
我们的吞吐 = 79 MFLOP / 0.193 s      = 0.4093 GFLOP/s
tbest 吞吐 = 79 MFLOP / 1.047e-3 s   = 75.45  GFLOP/s
比值                                  = 184.3×          ← 与"184 倍"吻合
40 核峰值  = 40 × 230.5 GFLOP/s       = 9.22  TFLOP/s
100% 峰值地板 = 79 MFLOP / 9.22 TFLOP/s = 8.6 µs
41 µs 对应吞吐 = 1.93 TFLOP/s          = 40 核 × 48.2 GFLOP/s/核 = 每核 20.9% 峰值
```

### 7.2 关键未知：`tbest` 用了几个核？

题给只有 1047 µs，没有核数。两种自洽解释：

| 假设 | `tbest` 每核吞吐 | 每核效率 | 是否合理 |
|---|---|---|---|
| **A：`tbest` ≈ 单核** | 75.45 GFLOP/s | **32.7%** | 非常合理：接近"优秀 D&C = GEMM 峰值一半"的锚点（LAWN132 50%） |
| B：`tbest` = 40 核 | 1.89 GFLOP/s | 0.82% | 偏低：榜首只跑到硬件的 0.8% 不合常理 |

**本文取 A 为主结论，B 作为备选**（§8 列为最大不确定性）。

### 7.3 拆分（假设 A）

我们的 4 个 AIV 实际每核吞吐 = 0.4093/4 = **0.1023 GFLOP/s = 0.044% 峰值**。

```
184×  = 738×（单核效率：0.1023 → 75.45 GFLOP/s）
        ÷  4×（我们比 tbest 多用了 4 个核）
```
⇒ **184 倍差距几乎 100% 是"单核效率"，不是"核数"**；我们甚至已经靠 4 核占了便宜。

若目标 41 µs：
```
193 ms / 41 µs = 4707×
= 470×（每核 0.044% → 20.9%）
× 10×（4 核 → 40 核）
= 4700×   ✔
```

### 7.4 三者的量化配比（假设 A，带依据）

| 杠杆 | 倍数 | 占 184× 的比例 | 依据 |
|---|---|---|---|
| **单核效率**（0.044%→32.7%，对齐 `tbest`） | **738×** | **≈400%**（超过总差距，被核数抵消） | 题给 0.409 GFLOP/s ÷ 4 核；LAWN132 "D&C = GEMM 峰值 50%" |
| **核数**（4→40，对齐 41 µs 目标） | 10× | 只贡献 10×，且在 184× 里是**负贡献**（我们已多 4 核） | 题给"4/40 核在跑" |
| **换算法 / 降 flop**（deflation、结构化） | 1.3–2.5× | 小头 | deflation 使 merge flop ×(1−δ)²（arXiv:1401.4950 引 [136]）；PSDC 结构化 1.4–1.6× |
| **消除 gather/write-back** | 1.04–1.05×（8–10 ms / 193 ms） | ~4% | 题给实测；LAWN132 §4.3 说明它可被折叠 |

**一句话**：**184× 里，约 10× 属于"没开满核"，约 18–19× 属于"每核算得慢"（在 40 核口径下）；若按单核口径，则是 738× 的单核效率差距，被我们多用 4 核抵消成 184×。** 想从 193 ms 到 41 µs，加法是 `470× 单核效率 × 10× 核数`，算法改动只值 1.3–2.5×。

### 7.5 由此得到的三个可执行方向（按杠杆排序）

1. **把合并段拆成"根阶段 / GEMM 阶段"两段流水**：根阶段 256 路并行铺满 40 核（文献标准做法：Gates Alg.4、PLASMA 面板、ScaLAPACK 根分布），GEMM 阶段单独 batched。**当前 18% 的 secular 只要从"1 核顺序 1024 根"变成"40 核并行"，理论上就是 10× 量级**。
2. **消灭 gather**：用 Gu 的置换把 deflated 列压到底部，让 GEMM 直接在压缩后的 B 上做（LAWN132 §4.3），省掉 8–10 ms 的逐元素搬运。
3. **把同层多个节点的 GEMM 拼成一个大 batched GEMM**（§3.1），这是 n=256 唯一能把 Cube 面体比拉起来的手段。

---

## §8 未证实 / 查不到清单（绝不编造）

1. **`tbest = 1047 µs` 的核数未知** —— 这是 §7 拆分里唯一的量级不确定源。若它是 40 核成绩，则 184× = 10×（核）× 18.4×（每核），结论会从"纯单核效率问题"变成"核数 + 单核效率各占一半"。**必须去榜面/提交记录里确认。**
2. **"每核 230.5 GFLOP/s" 未在公开规格中核对**（按题给直接使用）。若该值含 Cube 或为标量+向量混合峰值，§7 的"每核 21%"要相应换算。
3. **ELPA / PLASMA 论文里"merge 占 D&C 段 X%"的精确百分比未取得**（ELPA 相关图为位图；正文只给定性"back-transform 在 ELPA2 最贵"）。已引用的只有绝对时间（Bientinesi 2005）与定性 profile（Gates 2018）。
4. **没有找到 n≤256、多核（尤其 40 核）的 D&C 强扩展实测数据**；§2.4 的加速比是结构性推算，非文献。
5. **没有找到"32/64 个根 SIMD 锁步求根"的公开实现与迭代次数实测**；"能按根并行"有实现证据（Gates/PLASMA/ScaLAPACK），"SIMD 打包多根"只有原理可行性，无先例数据。
6. **没有找到 D&C 合并的下界常数**（如"n=256 至少 X µs"的严格证明）；§4.4 的 8.6 µs 是"79 MFLOP ÷ 峰值"的朴素下界，不含访存/同步。
7. **CA-SBR 的同步次数具体公式未逐条核对**（只确认了"消息数渐近更少"与"2–6× 实测"）；SBR 对 n=256 的适用性判断依据的是其渐近前提，非实测。
8. **Livne–Brandt 的 O(CN) 求根**只核实了摘要级结论（SIAM 24(2):439–453, 2002），其常数 C、并行化细节与是否有后续实现未核实。
9. **arXiv:2605.26599 (Zhan & Zhang, 2026-05-26)** 为预印本，未经同行评审；本文仅用它佐证"batched merge / 值-only D&C"的工程事实，不引用其性能数字作结论。
10. **LAWN69（串行 Cuppen）"uniformly the fastest"** 只读到了摘要级表述，未通读全文的基准表。

---

## 附录：本文引用的来源清单

| 编号 | 来源 | 年份 | URL |
|---|---|---|---|
| S1 | Li, R.-C., *Solving Secular Equations Stably and Efficiently*, LAWN89 / UT-CS-94-260 | 1994 | https://netlib.org/lapack/lawnspdf/lawn89.pdf |
| S2 | Arbenz, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, Ch.5 "Cuppen's D&C" | — | https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf |
| S3 | LAPACK 3.12 `SRC/dlaed4.f`（`MAXIT=30`, `ORGATI`, `SWTCH3`） | 2006– | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed4.f |
| S4 | LAPACK 3.12 `SRC/dlaed3.f`（逐根调 `DLAED4` + `DGEMM`） | 2006– | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed3.f |
| S5 | Tisseur & Dongarra, *Parallelizing the D&C Algorithm … on Distributed Memory Architectures*, LAWN132 | 1998 | https://netlib.org/lapack/lawnspdf/lawn132.pdf |
| S6 | Pichon et al., *D&C Symmetric Tridiagonal Eigensolver for Multicore Architectures*, ICL-UT-776 | 2015 | https://icl.utk.edu/files/publications/2015/icl-utk-776-2015.pdf |
| S7 | Gates, Haidar, Dongarra et al., *Accelerating the SVD two stage bidiagonal reduction and D&C using GPUs*, Parallel Computing 74:3–18 | 2018 | https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf |
| S8 | Bientinesi, Dhillon, van de Geijn, *A Parallel Eigensolver for Dense Symmetric Matrices…*, SISC 27(1) | 2005 | https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf |
| S9 | *PSDC: A parallel structured D&C algorithm*, arXiv:2008.01990 / IEEE TPDS | 2020 | https://ar5iv.labs.arxiv.org/html/2008.01990 |
| S10 | Ballard, Demmel, Knight, *Avoiding Communication in Successive Band Reduction*, UCB/EECS-2013-131；PPoPP'12 pp.35–44 | 2013 | https://www2.eecs.berkeley.edu/Pubs/TechRpts/2013/EECS-2013-131.pdf |
| S11 | *MRRR-based Eigensolvers for Multi-core Processors and Supercomputers*, arXiv:1401.4950 | 2014 | https://ar5iv.labs.arxiv.org/html/1401.4950 |
| S12 | Zhan & Zhang, *Reducing Internal State in Eigenvalue-Only D&C Tridiagonal Eigensolvers*, arXiv:2605.26599（预印本） | 2026 | https://arxiv.org/html/2605.26599v1 |
| S13 | Gu & Eisenstat, *A D&C Algorithm for the Symmetric Tridiagonal Eigenproblem*, SIMAX 16(1):172–191 | 1995 | https://doi.org/10.1137/S0895479892241287 |
| S14 | Livne & Brandt, *N Roots of the Secular Equation in O(N) Operations*, SIMAX 24(2):439–453 | 2002 | https://doi.org/10.1137/S0895479801383695 |
| S15 | Cuppen, *A D&C method for the symmetric tridiagonal eigenproblem*, Numer. Math. 36(2):177–195 | 1981 | https://doi.org/10.1007/BF01396757 |
| S16 | Yu et al., *GPU-Acceleration of the ELPA2 Distributed Eigensolver*, CPC 262:107808 | 2021 | https://www.osti.gov/servlets/purl/1773653 |
| S17 | ELPA README（Marek et al. 2014 JPCM 26:213201；Küs et al. 2019 Parallel Comput. 85:167–177） | 2014–2021 | https://raw.githubusercontent.com/marekandreas/elpa/master/README.md |
| S18 | *Toward High Performance D&C Eigensolver for Dense Symmetric Matrices*（TD&C） | — | https://www.netlib.org/utk/people/JackDongarra/PAPERS/paper_DnC.pdf |
| S19 | Pichon, *D&C: a symmetric tridiagonal eigensolver in PLASMA*（slides，含各算法代价表） | 2014 | https://icl.utk.edu/newsletter/presentations/2014/Pichon-Divide-and-Conquer-a-symmetric-tridiagonal-eigensolver-in-PLASMA-2014-08-29.pdf |
| S20 | LAWN69, *A Serial Implementation of Cuppen's D&C Algorithm*（仅摘要级） | 1994 | https://netlib.org/lapack/lawnspdf/lawn69.pdf |
