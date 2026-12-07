# 文献检索报告：Rayleigh 商迭代 / 特征向量精修的精度极限与失效条件

> 任务：回答「RQ 迭代/特征向量精修在 fp32 下的精度下限在哪、什么时候反而更坏」，并为我们 fp32 实对称 `eigh`
> 的判据②（`‖VᵀV−I‖_F ≤ 1e-4`）与判据③（`‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`）给出文献依据、预算口径与 n=65..200 的
> RQ 加固方案。
>
> 检索方法：`advanced_search`（exa/tavily）→ 尽量 `pdftotext -layout -enc UTF-8` 提取原文（**未使用 Adobe Acrobat**），
> 少数 PDF 字体损坏或仅 http 可达的，改走 HTML/arXiv abs/官方 `.md`/`gh api` 读源码。所有 PDF 文本提取均落在
> `%TEMP%`，**未写入本仓库任何其它路径**。每条结论后面标注 `[S#]`，编号见 §9 来源表（含 URL + 年份 + 类型）。
> 凡本报告自行推导、文献未直接给出的，一律标记 **〔本报告推导〕**；查不到的一律进 §8，**不编造论文/作者/数字**。

---

## §0 七行摘要

1. **RQ 在 fp32 下的精度下限：残差只能到 `O(u‖A‖₂)`（≈1.2e-7‖A‖₂）而不是 `O(u|λ|)`；特征向量角误差只能到 `O(u‖A‖₂/gap)`，正交性缺陷同理 `|vᵀw| ≲ c·u‖A‖₂/gap`。也就是说 RQ 不是"收敛到 u 就完事"——它收敛到的那个不动点本身只有 `u‖A‖/gap` 的相对精度** `[S5][S8]`。
2. 立方收敛是真的（几乎处处），且"移位矩阵近奇异"在**精确算术**下是**可去奇异**——这是 RQ 能用近奇异求解的根本原因 `[S1][S2][S3]`；但浮点下奇异**不可去**，可去性退化为 `u‖A‖/gap` 的误差泄漏。
3. 近奇异线性系统：`‖x̂−x‖/‖x‖ ≲ κ(A)u`（前向），而残差 `≈u`（后向稳定）——**残差小不等于解对**，识别手段只有算 `κ`/`cond(A,x)`；fp32 迭代精修要有效需 `κ < u⁻¹ ≈ 8.4e6`，误差界形式需 `κ < 1/(max{10,√n}u)` `[S11][S12]`。
4. 2 遍 MGS 在 `gap ≤ 3e-5` 的簇上失效**不是遍数不够**：两遍已经把正交性压到 `κ(A)` 决定的下限，输入向量若已"数值线性相关"（`κ(V) ≳ 1/u`）或本身带 `u‖A‖/gap` 级误差，**再加遍数没有理论收益**；正确出路是"按簇做子空间 Rayleigh–Ritz + 平移放大相对 gap + 用恒正交构造（Householder/Givens/极分解）收口" `[S9][S10][S8][S6]`。
5. 判据②每对预算：`‖E‖_F² = ΣE_ii² + 2Σ_{i<j}E_ij²`，故**均匀化后 `e ≤ 1e-4/√(n(n−1))`（n=256 → 3.91e-7 = 3.28u）**，**没有 √2 因子**；`5.5e-7` 那个数正好是漏掉三角形外那份 `2` 的结果（`=√2×3.91e-7`），是错的。但 Frobenius 口径只给出"均匀化"预算，**单个配对最大可到 7.07e-5 而不违反 1e-4**。
6. 工业界顺序（可从 LAPACK/MRRR/精确 EVD 精修三线归纳）：**先让"子空间"对（用 Q 恒正交的变换收口）→ 再在簇内用平移放大相对 gap → 再逐个做逆迭代/RQ → 每步用残差+正交性双判据验收，不过关就回退**；LAPACK 自己的 BI（二分+逆迭代+GS 正交，即 `*stein` 路线）**在单精度机器上**的最坏正交性亏损是 `70–140·n·u`（n=256 约 2.1e-3~4.3e-3），而同一批机器上的 QR/DC 只有 `0.25–0.39·n·u`（约 7.6e-6~1.2e-5）`[S7]`；双精度机器上 BI 更差（最坏 `440·n·u`）`[S7]`。
7. **`min|λ|/‖A‖₂ ≲ 1.2e-3` 可以从理论推出来，而且是 n 无关的**：它就是"前向误差界 `κu` 恰好等于容差 `τ=1e-4`"的临界点，`ε* = u/τ = 1.19e-7/1e-4 = 1.19e-3`〔本报告推导；用 S5 的主公式与 S11 的 `κu` 界〕。这条同时解释了"阈值与 n 基本无关"。

---

## §1 Q1：RQ 迭代的收敛性与最终精度

### 1.1 收敛阶：立方，且是"r-立方"不是"q-立方"的争议点

- **立方收敛**是 RQ 的经典结论。Trefethen–Bau 体系（Utah MATH 6610 Lecture 19，2020）给出的定理形式是
  `|λ_j − λ^(k+1)| ≲ |λ_j − λ^(k)|³`、`‖v_j − v^(k+1)‖ ≲ ‖v_j − v^(k)‖³`，原话 "**Convergence is cubic!**" `[S2]`。
- 原始理论归属 Parlett, *The Rayleigh Quotient Iteration and Some Generalizations for Nonnormal Matrices*,
  **Math. Comp. 28 (1974) 679–693** `[S4]`（书目信息经二次来源核对，见 §8）。Ostrowski 1958/59 是更早的收敛性工作
  （Dennis–Tapia 历史回顾中提及）`[S1]`。
- Dennis & Tapia（SIAM Review 2015）把 RQ 严格写成"二范数归一化 Newton 法"，并解释**为什么是立方而不是二次**；
  同一篇也给了本文最需要的一句话：这些算法"**despite the possible need to solve systems with nearly singular
  coefficient matrices; the algorithms have what can be viewed as removable singularities**" `[S1]`。
- 注意一个易踩的坑：Dennis–Tapia 明确指出立方性是 **r-阶**（每步误差按 3 次幂下降）而非严格 q-阶，Ostrowski 对此有
  专门讨论 `[S1]`（原文 4.8 式之后）。对我们工程判断没有影响（都意味着 2~3 步到底），但写论文时别写成 "q-cubic"。

**结论**：收敛阶立方；对我们的实际意义是——**RQ 只要 1~2 步就到达不动点，所以"迭代次数"从来不是瓶颈，瓶颈是不动点本身的精度**。

### 1.2 近奇异求解 `(A−ρI)w = v`：文献怎么说

- 精确算术下可去：`[S1]`（removable singularities）；模板书也直说 "**this matrix will be singular when [ρ] hits an
  eigenvalue**"，并因此说 RQ 只有在"每步分解都很便宜"时才实用 `[S3]`。
- 浮点下**不可去**，并且文献给出了泄漏量的**主公式**（本文最关键的一条，来自 MRRR 的 LAPACK Working Note 162 §2.1.1）：

  > (1A) "Small residuals, in the sense of (2.1), are **not enough** to guarantee orthogonality to working precision
  > when the eigenvalues are close."
  > 推导：`‖r‖,‖s‖ ≈ K n ε ‖A‖` ⇒ `|vᵀw| ≤ 2Knε‖A‖ / |μ−λ|` `[S5]`

  即 **两个近似特征向量的内积 ≈ `u‖A‖/gap` 量级**。这正是"移位矩阵近奇异 ⇒ 精度塌"的定量形式：gap 越小，塌得越狠，
  而且**残差再小也救不了**。
- (1C) 同一节还给了**残差下限**："`δλ := |λ − λ̂|` is an **attainable lower bound** for `‖r(v̂,λ̂)‖`" —— 也就是
  **残差永远不可能小于特征值误差本身** `[S5]`。这直接回答"RQ 迭代下不动点后残差能到多少"。
- 相对残差版：(1B) 若能做到"相对小残差"`‖(T−λ_iI)v_i‖ = O(nε|λ_i|)`，则 `|vᵀw| = O(nε(|λ|+|μ|)/|μ−λ|)`，此时只要簇间
  分离不太小于 `|λ|` 就自动正交 `[S5]`。→ **能到 `u|λ|` 还是只能到 `u‖A‖`，取决于"λ 是否相对精确"**，不是 RQ 本身能决定的。

### 1.3 fp32 下的正交性/残差水平（把我们自己的数据放进文献坐标）

- 文献"工作精度正交"的标准写法是**每对绝对值** `|v_iᵀv_j| = O(nε)` `[S5]`，LAPACK 基准测试的度量是
  `O(Z) = max_{i≠j} |z_iᵀz_j| / (nε)`、`R(Λ,Z) = max_i ‖Tz_i−λ_iz_i‖/(‖T‖nε)` `[S7]`。**注意归一化因子是 `nε`**。
- LAPACK 自己测到的最坏值（×nε，lawn183 Table 6.1，全部矩阵 × 全部平台）`[S7]`。
  **注意该表把单精度机器（SP3, SP5）和双精度机器（SUN/SGI/ITN2/P4/X1/OPT）混在一起，`ε` 各自取本机精度**，
  所以不能把整列当成同一个精度的结论，必须分行看：

  | 精度 | 算法 | 残差（×nε） | 正交性亏损（×nε） |
  |---|---|---|---|
  | 单精度 SP3/SP5 | QR | 0.23–0.30 | 0.34–0.39 |
  | 单精度 SP3/SP5 | BI（二分+逆迭代，即 LAPACK 的 `*stein` 路线） | **59–100** | **70–140** |
  | 单精度 SP3/SP5 | DC（分治） | 0.13 | 0.25 |
  | 单精度 SP3/SP5 | MR（MRRR） | 18–22 | 70–163 |
  | 双精度（6 台） | QR / DC | 0.20–0.30 / 0.11–0.13 | 0.38–0.46 / 0.19–0.25 |
  | 双精度（6 台） | BI | 34–331 | 45–**440** |
  | 双精度（6 台） | MR | 14–80 | 70–190 |

  关键对照（**取同一精度的行比较**）：
  - 单精度下 BI 的正交性亏损 `70–140 nε`，n=256、`u=1.19e-7` 时 **2.1e-3 ~ 4.3e-3**；
    同机 QR/DC 只有 `0.25–0.39 nε ≈ 7.6e-6 ~ 1.2e-5`。**差 2 个量级以上。**
  - 双精度下 BI 最坏可到 `440 nε`（SUN 机），即"再高精度也救不了逆迭代+GS 的近简并"，量级结论不随精度变。
  - → 在 fp32 里"靠逆迭代/RQ 收口正交性"是**风险最高的一条路**；这也解释了为什么我们 n≤64 只靠 2 遍 GS
    会在簇上被打穿。
- 我们实测的 2 遍 GS 正常精度 `‖VᵀV−I‖_F ≈ (0.77~1.9)·n·u`（n=256 → 2.3e-5~5.8e-5）**正好落在 QR/DC 的
  `O(nu)` 常数区间**，与 `[S9]` 的 CGS2 界、`[S7]` 的 QR/DC 实测一致 —— 说明我们的 GS 实现本身没问题，
  问题在"簇"和"每对预算过紧"（见 §3、§4）。

### 1.4 有没有"RQ 只在某条件下才安全"的定量判据？——有，而且分三层

| 层 | 判据（定量） | 依据 |
|---|---|---|
| (a) **解本身可信** | `min_j\|λ_j − ρ\| ≥ c·u‖A‖₂`（c=1~10）。低于此，`κ(A−ρI)=‖A‖₂/min\|λ−ρ\|` 使 `κu ≳ 1`，矩阵在 fp32 下**数值奇异**，解与舍入噪声同量级 | `[S10]`（"unless `cκ₂(A)u<1` the matrix is numerically rank deficient"）、`[S11]`（IR 需 `κ<u⁻¹`）、`[S13]`（`δ=c‖A‖u`，c=10 的取法） |
| (b) **结果能过判据②** | `gap ≥ u‖A‖₂/τ`，τ=1e-4 → `gap/‖A‖₂ ≥ 1.2e-3` | 〔本报告推导〕用 `[S5]` 的 `\|vᵀw\|≈u‖A‖/gap` |
| (c) **结果能达到"相对小残差"** | `relgap(λ)=gap(λ)/|λ|` 不能远小于 1（否则只能到 `u‖A‖` 级残差，到不了 `u|λ|`） | `[S5]` (1B)(1C) |

---

## §2 Q2：近奇异线性系统的求解精度

### 2.1 相对误差与残差分别是什么量级

- **后向稳定 ⇒ 残差 `≈u`；前向只有 `κu`**。Higham 的标准写法（2023 博文，即教科书结论的凝练）：

  > 后向稳定 LU 下初解满足 `‖x−x̂‖/‖x‖ ≲ κ_∞(A)·u` (1)；固定精度迭代精修后可同时得到
  > `‖b−Ax̂‖ ≈ u`（相对残差，式(3)）与 `‖x−x̂‖/‖x‖ ≲ cond(A,x)·u`（式(4)），**前提 `κ(A) < u⁻¹`** `[S11]`
- Demmel–Hida–Kahan–Li–Mukherjee–Riedy（ACM TOMS 2006）给了"能反推误差界"的严格版本：
  **只要算出的 `κ` 满足 `κ < 1/(max{10,√n}·u_w)`，则误差界不超过 `2·max{10,√n}·u_w`** `[S12]`。
  → 换算到我们的场景：`1/κ ≈ min|λ|/‖A‖₂`，fp32 下 `1/(max{10,√n}u) = 1/(16·1.19e-7) ≈ 5.3e5`。
  我们的边界 `1/κ* = ε* = 1.2e-3` **远在安全区内**（相差约 3 个量级，`5.3e5/840 ≈ 630`），所以边界**不是**"求解器崩了"，而是
  "求解器的**前向精度** `κu` 恰好等于容差"。这一点很重要，决定了加固方向是"提高有效精度/换构造"，不是"加强求解器稳定性"。

### 2.2 "残差小但解错"如何识别

文献给的答案很统一：**残差无法区分，只有条件数能区分**。

- `‖r‖/(‖A‖‖x̂‖) ≈ u` 是后向稳定的定义式，`κ` 大时它依然成立 `[S11]`；
- 所以识别手段是：① 算 `κ`（或至少算 `min|λ−ρ|/‖A‖`，我们已经有了）；② 用**残差型精修 + 误差界公式**反推
  （`[S12]` 的整套方法论就是"用精修顺便算出可信误差界"）；③ 在特征问题里用 `[S8]` 的 `sinθ ≤ ‖Az−μz‖/gap`——
  残差和 gap 一起才能界定角度误差。
- 我们的实测正好是教科书场景：**判据③（残差型）在边界附近仍然能过，而判据②（夹角型）先挂**〔本报告根据 §1.2 公式推算，
  与用户给的"③/② 谁先击穿"需现场核对，见 §8-6〕。

### 2.3 "用残差换精度"的技巧：迭代精修

- 经典迭代精修（残差在更高精度算）能把前向误差降到 `≈u`，前提 `κ < u⁻¹` `[S11]`；三精度版本把条件放宽到
  `κ < u_f⁻¹·u⁻¹` 量级（Carson & Higham, SISC 2018）`[S11]` 引用；GMRES-IR 再放宽两个量级 `[S11]`。
- 对我们最有用的变体是**特征分解级精修**（不是解单个线性系统，而是更新整个 `X`）：
  Ogita & Aishima（JJIAM 2019，**开放获取**）的 `RefSyEv`：`X ← X̃(I+H)`，`H` 由残差/ Rayleigh 商近似构造，
  **二次收敛**（Newton 型），前提是初始 `X` 足够准 `[S8]`。簇上原始版本会除以 `λ̂_i−λ̂_j` 而失稳 `[S14]`，
  他们用"子空间精修 + 分簇 + 对角平移放大相对 gap"解决 `[S8]`。
- 2026 年新预印本把这个思路做到"只精修 k 列"且主开销是 GEMM：给出**分离条件**下的线性收敛因子
  `γ = min_j|μ_j| / min_{i≠j}|μ_i−μ_j|`，**γ<1 是收敛的必要条件**；簇检测阈值取 `δ = c‖A‖u`（c=10）；
  并明确"对紧簇有局限，**预处理能恢复收敛**" `[S13]`。这条对我们的 Ascend 移植价值很高（纯 GEMM、无逐列同步）。

### 2.4 `min|λ|/‖A‖₂ ≲ 1.2e-3` 能不能推出来？——能

**〔本报告推导〕** 两条独立路线给出同一个数，这大概不是巧合：

1. **条件数路线**：解 `(A−ρI)w=v` 时 `κ = ‖A−ρI‖₂/σ_min ≈ ‖A‖₂/min_j|λ_j−ρ| ≈ ‖A‖₂/ε‖A‖₂ = 1/ε`
   （ε := `min|λ|/‖A‖₂`）。后向稳定求解给出相对误差 `≈κu = u/ε`。要求 ≤ 容差 τ=1e-4：
   `u/ε ≤ τ ⇒ ε* = u/τ = 1.19e-7/1e-4 = **1.19e-3**`。文献支撑：`[S11]`(1)、`[S12]`。
2. **正交性路线**：`[S5]` 的主公式 `|vᵀw| ≈ 2Knε‖A‖/gap`，取 `K n ε → u`（我们实测正好是这个常数档，见 §1.3），
   要求 `|vᵀw| ≤ τ` ⇒ `gap/‖A‖ ≥ 2u/τ = 2.4e-3`，与 1.19e-3 同阶（差一个因子 2，来自"两个向量各带一份误差"）。

**为什么与 n 无关**：`τ` 与 `u` 都是与 n 无关的数，`ε*=u/τ` 自然与 n 无关。反过来，如果有效残差真是 `n·u‖A‖` 档，
阈值会随 n 上漂（n=256 时 `ε*` 会到 0.3，荒谬），实测的 n 无关性本身就在告诉我们：**我们的每向量残差常数是 O(1)·u‖A‖，
不是 n·u‖A‖**。这条可以作为内核自检的旁证。

**系数不确定性**：路线 1 给 1.19e-3，路线 2 给 2.4e-3，实测穿越点在 `3e-4`（挂）与 `1e-3`（过）之间——
落在两者之间，说明常数 `c∈[1,2]`。若把 `u` 取严格单位舍入 `2^-24=5.96e-8`，则 `ε*=5.96e-4`，
恰好落在实测穿越点两侧。**所以"1.2e-3"这个数最好写成 `ε* = c·u_fp32/τ`（c≈1~2），而不要写成一个绝对常数。**

---

## §3 Q3："越精修越坏"——2 遍 MGS 为什么在近共线簇上失效

### 3.1 文献对"两遍够不够"的定量结论

- **MGS 单遍**：`‖I−Q̄_jᵀQ̄_j‖ ≲ c·κ(A_j)·u`（Björck 1967；Björck–Paige 1992）`[S9]`(2.1)。
- **CGS 单遍**：`∝ κ₂(A)²·u`（Giraud–Langou–Rozložník–van den Eshof 2005）`[S9]`；CGS 在 `κ > 1/√u` 时就可能
  完全丢线性无关（fp32：`1/√u ≈ 2900`）`[S9]`。
- **两遍（CGS2/MGS2）**：在**数值非奇异**假设 `ε₂(m,j)·κ(A_j) < 1` 下，把正交性压到"小数倍机器精度"水平 `[S9]`(2.3)、
  Björck 综述的表述 "**once reorthogonalization suffices … twice is enough was proved for MGS and CGS and arbitrary n
  by Giraud et al. 2005**" `[S10]`。注意 `[S9]` 还给了这个结论的**证明支点**：

  > "the proof of this fact is based on the observation that even the norm of the computed projection `‖ã^{(1)}‖`
  > cannot be infinitely small and essentially it is **bounded from below by `σ_min(A_j)`**" `[S9]`

  **这就是失效机理的入口**：两遍法的保证依赖"第一遍投影残余 `‖ã^{(1)}‖ ≳ σ_min`"。近共线簇里
  `‖ã^{(1)}‖/‖a_j‖ = sinθ ≈ gap/‖A‖`，而这一遍的**绝对**舍入误差是 `u‖a_j‖`，于是残余方向的**相对**误差
  被放大 `1/sinθ`。`[S9]` 的假设 `κ·u<1` 仍成立（`3.3e4·1.19e-7=4e-3`），但 `κ²u = 1.4e2 ≫ 1`，
  **CGS2 的理论前提已经是坏的**；MGS2 在"输入已数值相关"时同样失效。
- 独立佐证（Dhillon 的 inverse-iteration-failure 讲义，仅取到搜索摘要原文一句）：
  "**orthogonalization can fail to give the desired answer if the vectors are nearly linearly dependent prior to the
  orthogonalization**" `[S19]`（PDF 字体损坏，pdftotext 无法出字，故只引摘要句，见 §8）。

### 3.2 结论：遍数不是解药

- 两遍之后正交性上限由 `κ(V)` 决定，不是由遍数决定。把它写成可操作判据：
  - `κ(V)·u ≪ 1` ⇒ 1 遍就够，2 遍是"保险"；
  - `κ(V)·u ~ 1` ⇒ 2 遍只能到 `~κu` 而**到不了 u**；
  - `κ(V) ≳ 1/u` ⇒ 输入已**数值线性相关**，**没有有限遍数能救**。
- 我们实测 `gap ≤ 3e-5` 时退化到 402~507 倍预算（按每对预算 3.9e-7 折算，即每对 `|vᵀw| ≈ 1.6~2.0e-4 ≈ 1.3~1.7e-3` 相对）
  ——与 `[S5]` 的 `u‖A‖/gap` 主公式（`gap_rel=3e-5` 时给出 ~1e-2 上限）相比已改善约 1~2 个量级（这正是 2 遍的功劳），
  但距 `u` 档还差 2 个量级（这是 2 遍的上限，不是 bug）。**跟我们"再多做一遍"的直觉正好相反**。

### 3.3 Householder QR 与 MGS 在近共线时谁更稳

- **看指标**：
  - 想要 `Q` 的**正交性**（我们的判据②）⇒ **Householder/Givens 完胜**：`Q` 是恒正交反射之积，正交性亏损
    `~O(nu)`，**与 `κ` 无关**；MGS/CGS2 只能到 `~κu`（`[S9]`(2.1)(2.3)）。Householder QR 的**后向稳定性**由
    Wilkinson 1965 给出："存在**精确正交**的 `Q` 使 `R̄` 是 `A+ΔA` 的精确 QR 因子" `[S10]`。
  - 想要 **`R` 的精度**（等价于最小二乘解）⇒ **MGS 并不输**：Paige–Björck 证明 MGS 算出的 `R` 与 Householder 的 `R`
    同样好 `[S9][S10]`。这就是"不能只看 `Q` 正交性就判 MGS 死刑"的文献立场。
- **代价**：MGS2/CGS2 是 `2mn²` flops，与 Householder 的 `2(mn²−n³/3)` 同量级 `[S9]`；但 CGS2 可以组织成 GEMM/BLAS3，
  并行度远高于 Householder（逐列依赖）`[S9][S10]`。→ **在 Ascend 上，CGS2（块化 GEMM）比 Householder 更好搬，
  但正交性保证弱一档，需要额外兜底。**
- **恒正交的第三条路（最适合纯 GEMM 硬件）**：极分解/Newton–Schulz 型的 `X ← 1.5X − 0.5X(XᵀX)`。
  它每次都是 GEMM，天然无逐列同步，收敛后 `‖XᵀX−I‖` 直接到 u 档。文献里 `[S9][S10]` 没直接测它，但它的
  正交化性质是标准的（Nearest-orthogonal / polar factor 理论，Higham 的专著），**我们把它作为工程选项列出、并标注"未取到针对本指标的原始对比数据"**（§8）。

### 3.4 "先把簇变成良态再正交化"的技巧——文献里确实有，而且是主流做法

- **平移放大相对 gap**：Ogita & Aishima 的簇算法明确写 "**expand eigenvalue gaps in each subproblem by using a
  diagonal shift**"，并指出 "the MRRR algorithm also employs a shift strategy to increase relative gaps between
  clustered eigenvalues" `[S8]`。
- **按簇做子空间 Rayleigh–Ritz**：`[S8]` 用 Davis–Kahan sinθ 定理说明"簇子空间"是良态的：
  `|sinΘ(X_J, Z_J)| ≤ ‖AZ_J − Z_J(Z_JᵀAZ_J)‖ / Gap`，其中 `Gap` 是簇与**簇外**特征值的间隙。
  **→ 单个特征向量超敏感，但整个簇子空间不敏感**（这是我们整套加固的理论基石）。
- **deflation / 延后正交化**：MRRR 的整个设计就是"不在最后一次性 GS，而是每个簇在自己的表示里做逆迭代，
  并用相对 gap 判据保证正交" `[S5]`；MRRR 也明确承认在"glued/tight cluster"上会挂，补救办法是
  **对根表示做微小相对扰动 + 随机右端项**（扰动幅度与舍入误差同量级，k≈4 个 ULP）`[S6]`。

---

## §4 Q4：判据②的每对预算（Frobenius 口径）

### 4.1 换算：没有 √2 因子的正确公式

设 `E = VᵀV − I` 对称。按 Frobenius 定义

```
‖E‖_F² = Σ_i E_ii² + 2·Σ_{i<j} E_ij²
```

- 若列已精确归一（`E_ii = 0`）且每对满足 `|E_ij| ≤ e`，则
  `‖E‖_F² ≤ 2·(n(n−1)/2)·e² = n(n−1)e²` ⇒ **`e ≤ 1e-4/√(n(n−1))`**。
  n=256：`√(256·255)=255.50` ⇒ `e = 3.914e-7 = 3.28u`（u=1.19e-7）—— 与用户原有算法**一致**。
- 另一个数 `1e-4/√(n(n−1)/2) = 5.535e-7` 恰是上式的 `√2` 倍，**它的来源就是把 `‖E‖_F²` 里的因子 2 漏掉**
  （即只数了上三角、忘了对称矩阵下三角还有一份）。**所以答案是 `1e-4/√(n(n−1))`，没有 √2 因子。**
- 交叉验证（用同一逻辑算另一种分布）：若误差是"随机、每对 RMS = ē"，则
  `E‖E‖_F² ≈ 2·(n(n−1)/2)·ē²` ⇒ `‖E‖_F ≈ ē√(n(n−1))`，**RMS 预算与"均匀每对上界"数值相同**（3.91e-7）。
  这也解释了为什么我们实测的 `‖VᵀV−I‖_F ≈ (0.77~1.9)nu` 折算成"每对 RMS"正好是 `0.9~2.3 u`。

### 4.2 但 Frobenius 口径的"每对预算"只在均匀化假设下成立

- Frobenius 是**聚合**量：若只有一对坏了，`‖E‖_F = √2·e`，于是**单对可以到 `1e-4/√2 = 7.07e-5` 而仍满足总预算**。
  换句话说 `e=3.9e-7` 是"所有对都一样大"时的均分预算，不是"每对必须 ≤ 3.9e-7"的严格上界。
- 因此文献里更常见的做法是**直接用每对绝对值**（Chebyshev 型）：`|v_iᵀv_j| = O(nε)` `[S5]`(2.2)，
  LAPACK 基准就用 `max_{i≠j}|z_iᵀz_j|/(nε)` `[S7]`(3.1)。Giraud 等的图则用 **Frobenius** 度量
  "measured by Frobenius norm" `[S9]`。→ **两种范数文献里都在用，没有唯一标准**。
- **口径对照（重要，直接影响"我们是不是要求太严"的判断）**：
  - 文献标准（每对 max）：`nε`。n=256、fp32：`n·u = 3.05e-5`。
  - 我们的预算（每对均匀上界）：`3.91e-7 = 3.28u`。
  - ⇒ 我们的判据②在 n=256 上**比文献"工作精度正交"的每对口径严约 78 倍**；换算成 Frobenius，
    文献口径允许的典型总亏损是 `3.05e-5·√(n(n−1)) ≈ 7.8e-3`（均匀化最坏情形），比 1e-4 宽 78 倍。
  - **这不是说我们的判据错**——1e-4 是我们自定的质量门；只是要知道：**它比"LAPACK 单精度 QR/DC 的典型质量"还严 1~2 个量级**，
    所以用"再做一遍 GS/RQ"去凑是**结构性凑不上**的，必须换恒正交构造或提高累加精度。

### 4.3 由此得到的可实现性判断〔本报告推导〕

- 预算 `3.28u`（每对）vs 我们实测正常档 `0.9~2.3u`（每对 RMS）⇒ **余量只有 1.7~4.3 倍**。
  这就是"真失败率仅 0.5%~8%、最坏 seed 才挂"的定量解释：**判据②在 n=256 fp32 下本来就贴着刀锋**。
- 而 fp32 顺序累加的内积误差约为 `n·u = 256u`（n=256）——**远大于 3.28u 的每对预算**。
  ⇒ **若 GS 的内积用顺序 fp32 累加，判据②在 n=256 下不可能稳定通过**；把内积改成成对（pairwise/分块树形）求和
  可把误差降到 `~u·log₂n = 8u`，再用 CGS2 的两遍，才谈得上过 3.3u 的预算。
  （此项是标准求和误差分析的直接推论，非某篇论文对本文指标的结论，标注 **〔本报告推导〕**。）

---

## §5 Q5：最优的"精修 + 兜底"组合

### 5.1 工业界在近奇异/近简并时的顺序（三线归纳）

**线 1：LAPACK 三角对角的演进（最权威的工程样本）** `[S5][S6][S7]`
1. 早期/简单路线：二分定 λ，逐特征对做逆迭代，**簇内用 Gram–Schmidt 强行正交**（`*stein`，`MAXITS=5`，
   源码注释里就是 "reorthogonalize"）`[S16]`。代价：大簇时 `O(n²m)`，最坏正交性亏损 `440nε`（单精度）`[S7]`。
2. 现役主力：QR / 分治（DC）——**后向稳定、正交性 `0.19–0.46nε`**，n 越大相对越好 `[S7]`。
3. 精细路线：MRRR——`O(n²)`，靠"多个相对稳健表示 + 相对 gap 判据"**避免显式 GS** `[S5]`；
   在 tight/glued 簇上仍会挂，兜底是"对根表示做 k≈4 ULP 相对扰动 + 随机右端项"`[S6]`。

**线 2：精确特征分解精修（Ogita–Aishima 系列）** `[S8][S14][S13]`
1. 先整体精修一次（`RefSyEv`，二次收敛）——**它精的是子空间**；
2. 对簇做**分簇子问题 + 对角平移放大相对 gap**；
3. 在子问题上再做精修/求解，回填到整体；
4. 2026 版把它做成"只做 k 列 + 全 GEMM"：分离条件 `γ<1`、`δ=c‖A‖u` 检测簇、**紧簇需预处理** `[S13]`。

**线 3：迭代精修（线性系统口径，可直接借用其误差界方法论）** `[S11][S12]`
- 固定精度 IR 把残差压到 `u`、把误差压到 `cond(A,x)u`；三精度/GMRES-IR 把可用 `κ` 上限抬 2~4 个量级；
- `[S12]` 的关键工程价值：**精修过程本身可以顺带算出可信误差界**，这正是"精修后验证，不过关就换路"需要的验收器。

**共同模式（可以当设计范式抄）**：
> 先用"Q 恒正交"的手段把**子空间**做对 → 在簇内部用**平移/重表示**把相对 gap 放大 → 才做逐对精修（RQ/逆迭代）
> → **每一步都用「残差 + 正交性」双判据验收**，不过关就回退到上一步的保守结果（回退代价只有 O(n²) 的验证）。

### 5.2 "精修后验证，不过关就换路"的文献依据

- 有，而且都写得很直白：MRRR 的整个设计就是"只在相对 gap 满足判据时才做逆迭代，否则换表示"`[S5]`；
- `[S13]` 明确给出"分离条件不满足 ⇒ 精修不收敛（`γ<1` 是必要条件）"，并给了"预处理恢复收敛"的对策；
- `[S12]` 提供了"精修即误差界"的现成机制（`κ < 1/(max{10,√n}u)` 就敢给界，否则不给）。

### 5.3 代价与并行度对比（相对 n×n 稠密、全特征对）

| 手段 | flop | 同步/依赖 | Ascend 友好度 | 精度（正交性） |
|---|---|---|---|---|
| CGS2/MGS2（两遍） | `4n³`（`2mn²`×2，m=n）`[S9]` | 逐列依赖；CGS2 可块化成 GEMM/BLAS3 | 中（块大则好） | `~κu`，簇上到不了 u `[S9]` |
| Householder QR | `2(mn²−n³/3) ≈ 1.33n³` `[S9]` | 逐列、强依赖 | 差（但可块化） | **`~nu`，与 κ 无关** `[S10]` |
| 极分解/Newton–Schulz | `2n³`/次 × 6~10 次 | **纯 GEMM，无逐列同步** | **最好** | `~u` 档（收敛后）〔本报告判断〕 |
| 单特征对 RQ/逆迭代 | `O(n³)`/次（稠密分解）或 `O(n)`~`O(n²)`（三对角/结构化） | 每次一个 solve，串行度高 | 差（延迟受限） | 残差 `O(u‖A‖)`；角度 `u‖A‖/gap` `[S5]` |
| MRRR | `O(n²)` 总量 `[S5]` | 复杂、需 twisted factorization | 很难 | 由相对 gap 判据保证 `[S5]`；tight 簇会挂 `[S6]` |
| 子集 EVD 精修（2026） | `/次`：`O(nnz·k)` + `4nk²+2k³` `[S13]` | 主开销 GEMM/WY | 好 | 分离条件下线性收敛 `[S13]` |
| 扰动+随机右端兜底 | `O(n²)`/对 | 低 | 好 | 只保"不崩"，不保 u `[S6]` |

---

## §6 总表：精修手段 × 精度下限 × 近简并表现 × 代价 × 并行度

| 手段 | 精度下限（fp32, ‖A‖₂ 归一） | 近简并（gap ≤ 3e-5‖A‖）表现 | 代价 | 并行度 / 同步 | 关键文献 |
|---|---|---|---|---|---|
| **RQ 迭代（单对）** | 残差 `≥\|λ−λ̂\|`，实际 `O(u‖A‖₂)≈1.2e-7‖A‖₂` `[S5]`(1C)；角度 `u‖A‖/gap` | **恶化**：`\|vᵀw\|≈u‖A‖/gap`，gap=3e-5 时上限 ~1e-2 `[S5]`(1A)；只能靠"相对精确 λ"救 `[S5]`(1B) | `O(n³)`/次（分解）；三对角 `O(n)` | 低（逐对串行、每步一次 solve） | S1,S2,S3,S5 |
| **逆迭代+GS 正交（LAPACK BI/`*stein`）** | 同上；实测最坏正交性 `70–140nε`（单精度机）/`440nε`（双精度机） `[S7]` | **最坏项**：`O(n²m)` 正交化开销，仍可能不达标 `[S5][S7]` | `O(n³)+O(n²m)` | 中 | S7,S16,S17 |
| **2 遍 MGS/CGS2** | `c·κ(A)·u`（单遍）；2 遍在 `κu<1` 下到 `~u` `[S9]` | `κ²u≫1` 时 CGS2 前提崩；输入数值相关时**无解** `[S9]`；实测 402~507× 超预算 | `4n³` | 高（CGS2 全 GEMM） | S9,S10 |
| **Householder/Givens QR** | **`~n·u`，与 κ 无关**（恒正交构造）`[S10]` | 正交性稳；但**子空间若错，判据③挂**（它不改子空间） | `1.33n³` | 中（逐列反射，可块化） | S10 |
| **极分解 / Newton–Schulz** | `~u` 档（收敛后）〔本报告判断〕 | 同上：只修正交性，不修子空间 | `~2n³`×6~10 | **最高（纯 GEMM）** | （无直接对比文献，§8） |
| **子空间 Rayleigh–Ritz（按簇）+ 平移放大 gap** | 子空间 `sinΘ ≤ ‖R‖/Gap`（Gap 对**簇外**）`[S8]` | **推荐主力**：单个向量不准但簇子空间准 `[S8]` | 小（`k×k` 问题） | 高 | S8 |
| **EVD 级精修（RefSyEv / 2026 子集版）** | 二次/线性收敛到 `~u`；需分离条件 `γ<1` `[S8][S13]` | 原始版在多重特征值处除零不稳 `[S14]`；2026 版需预处理 `[S13]` | `O(n³)`/次；子集版 `O(nnz·k)+4nk²` | 高（GEMM/WY） | S8,S13,S14 |
| **MRRR** | 相对 gap 判据保证 `O(nu)` 正交 `[S5][S7]` | tight/glued 簇会**失败** `[S6]` | `O(n²)` | 低（复杂数据结构） | S5,S6,S7 |
| **兜底：k≈4 ULP 相对扰动 + 随机右端** | 只保"能出向量"，不保 u `[S6]` | **专治 glued 簇** `[S6]` | `O(n²)`/对 | 高 | S6 |

---

## §7 明确回答：阈值可推性 + n=65..200 的 RQ 该不该留、怎么加固

### 7.1 `min|λ|/‖A‖₂ ≲ 1.2e-3` 能否从理论上推出

**能，而且它不该被当成经验常数，应写成 `ε* = c·u_fp32/τ`（c≈1~2，τ=1e-4）。** 依据与推导见 §2.4：
- 路线 1（条件数）：`κ(A−ρI) ≈ ‖A‖₂/min|λ|` ⇒ 前向误差 `κu`，令 `κu=τ` 得 `ε*=u/τ=1.19e-3` `[S11][S12]`；
- 路线 2（正交性主公式）：`|vᵀw|≈u‖A‖/gap ≤ τ` ⇒ `ε*≥u/τ` `[S5]`；
- **n 无关性是这个推论的必然结果**，与实测"与 n 基本无关"自洽。
- 诚实边界：系数 `c` 未定（1 vs 2），且 `u` 取 `2^-23` 还是 `2^-24` 会整体平移 2 倍。**不要把它写成精确常数。**

### 7.2 n=65..200 的 RQ：**保留，但必须加"守卫 + 兜底"，不能裸跑**

理由：RQ 在我们关心的**良分离**区间（`gap ≳ 1.2e-3‖A‖₂`）里是净收益——它把残差从 2 遍 GS 档推到
`O(u‖A‖)` 档 `[S5]`(2.1)，并且不需要额外全局正交化。它的问题只在**近简并/近奇异**区。

**建议的加固顺序（可直接落成 kernel 分支）**：

1. **前置守卫（O(n²)，几乎免费）**：算完 `Λ` 后，对每个待精修对求
   `d_i = min_{j≠i}|λ_i−λ_j|`、`‖A‖₂` 估计（用 `max|λ|` 或已有范数）。
   - `d_i < c₁·u‖A‖₂`（c₁=10，取 `[S13]` 的 `δ=c‖A‖u`）⇒ **禁止对该对做 RQ**（矩阵在 fp32 下数值奇异）；
   - `d_i < u‖A‖₂/τ = 1.2e-3‖A‖₂` ⇒ 允许 RQ（能改善残差），但**不得把判据②是否通过的责任押在 RQ 上**，
     必须同时走步骤 3 的簇路径。
2. **RQ 步骤本身的安全化**：解 `(A−ρI)w=v` 时，若 `|λ_min(A−ρI)|` 的相对量级 `<u‖A‖₂`，改用
   "对 `A−ρI` 做一次**位移修正**（`ρ' = ρ + c·u‖A‖₂` 或直接跳到簇路径）"，避免求解器在数值奇异矩阵上返回噪声 `[S10][S11]`。
3. **簇路径（这是真正的兜底，也是文献主流）**：
   a. 把 `d_i ≤ 1.2e-3‖A‖₂` 的对**并成簇** `J`（`|J|=k≤8` 常见）；
   b. 取 `Z_J = V[:,J]`，做一次 **子空间 Rayleigh–Ritz**：`S = Z_JᵀAZ_J`（k×k），`S` 上做小规模 Jacobi/QR；
      **理论上这一步是良态的**，因为决定它的是"簇与簇外"的 `Gap`，不是簇内 gap `[S8]`；
   c. 用小规模 `S` 的特征向量 `U` 更新 `V[:,J] = Z_J U`（正交性天然保持，因为 `U` 正交）；
   d. 若簇内仍分不开（`gap/S‖ ≈ u` 档），用 **平移放大相对 gap**（`[S8]`）或 **k≈4 ULP 扰动 + 随机右端**（`[S6]`）兜底；
   e. 最后用**恒正交构造**收口（Householder/Givens 或 Newton–Schulz 极分解），使判据② 的重心落在"构造"而不是"迭代"上。
4. **内积精度（最便宜、收益最大的一条）**：把 GS/投影里的 ddot 从"顺序 fp32 累加"改为**分块/成对求和**
   （误差 `n·u → ~u·log₂n`），否则 n=256 时每对预算 3.3u 在顺序累加下**原理上不可达**〔本报告推导，见 §4.3〕。
5. **验收-回退**：每步精修后用一对 O(n²) 检查：`‖VᵀV−I‖_F`、`max_i‖Av_i−λ_iv_i‖/(‖A‖n u)`
   （照 `[S7]`(3.1)(3.2) 的度量），**只保留不劣化的结果**；这等价于 `[S12]` 的"精修即验证"思想。

**明确不要做的三件事**：
- ❌ **加到 3 遍 MGS**：`[S9][S10]` 两遍已达证据上限，失败来自输入条件而非遍数，第三遍无理论收益、纯烧 2n³；
- ❌ **靠"多迭代几次 RQ"救近简并对**：残差下限是 `|λ−λ̂|` `[S5]`(1C)，迭代无法突破；
- ❌ **把判据②的重心放在 RQ 上**：RQ 只改善"每个向量对不对"，不改善"两列之间是否正交"（反而在簇上放大
  `u‖A‖/gap` 的串扰）`[S5]`(1A)。

### 7.3 附带结论：n ≤ 64 没有 RQ 是**风险点**

既然 `gap ≤ 3e-5‖A‖` 的簇在"2 遍 MGS"下会 402~507× 超预算，而 n≤64 完全没有 RQ 路径，
**建议至少给 n≤64 补一条"按簇 Rayleigh–Ritz + 恒正交收口"的分支**（步骤 3a–3c 与 n 无关，k×k 小问题在 n≤64 只会更便宜）。

---

## §8 未证实 / 查不到清单（**不编造，逐条登记**）

1. **Parlett 1974 原文未取到全文**。`Math. Comp. 28 (1974) 679–693` 的书目信息来自二手参考文献列表
   （optimization-online PDF 的参考文献，见 §9 `[S4]` 的行），立方收敛的定理陈述改用 `[S1][S2]` 的一手/教学表述。
   `[S3]` 的模板书对 RQ 的详细分析指向 Parlett 的书（SIAM 1998），该书为付费墙，**未读正文**。
2. **Peters & Wilkinson 1979（SIAM Review 21(3):339–360）原文未取到可读全文**。多个来源（`[S5]` 的 Varah/Wilkinson 引述、
   §9 `[S18]` 的检索命中）指向"移位精度与可达精度"的结论，但**本报告没有引用它的具体数值**，凡涉及之处均改引 `[S5]`/`[S8]`。
3. **Ipsen 1997（SIAM Review 39(2):254–291，"Computing an Eigenvector with Inverse Iteration"）全文未取到**
   （NCSU 站点上我猜的两个 PDF 路径均 404，ResearchGate 拿不到直链）。仅取到摘要转述：
   "residuals 的行为由**非正规性**而非特征向量条件数决定"。**因此本报告没有用它支撑"对称情形残差好"的定量结论**，
   该论点改由 `[S5]`(2.1)/(1C) 支撑。
4. **`invit_fail.pdf`（Dhillon，逆迭代失效讲义）只能引摘要句**：pdftotext 对该 PDF 报 "Embedded font file may be invalid"
   且不出字，按 PDF 硬规则改走 HTML/摘要，非 Acrobat。只引到一句关键论断，**未引其具体算法或数字**。
5. **极分解 / Newton–Schulz 正交化**：本报告把它列为"最适合 Ascend（纯 GEMM）"的选项，但**没有取到针对
   `‖VᵀV−I‖_F` 这一指标的原始对比数据**；其精度档位（"收敛后 ~u"）是**本报告判断**，非引用。
6. **判据②与判据③谁先击穿，本报告算出来是②先挂**（因为③ 是绝对 `u‖A‖` 级，n=256 时约 `√n·u ≈1.9e-6 ≪ 1e-4`）。
   若实测是③先挂（用户背景里写"两个关键阈值…是判据击穿的边界"，未指明哪条），则说明**我们的残差常数远大于 1**
   或 `Λ` 的精度低于后向稳定档，**需要用现场数据核对**——这一条我没有文献可直接裁决，**登记为不确定**。
7. **Giraud 2005 的式 (2.3) 右端在 PDF 里被排版截断**（`Ils- Q JT QJll -<` 后面缺项），只能确认其**定性结论**
   （"两遍 ⇒ 小数倍机器精度"）与**假设**（`ε₂(m,j)·κ(A_j)<1`），**具体常数未取到**。
8. **Matrix norm equivalence（`‖·‖_F` vs `‖·‖₂` vs `max`）未引原文**：本报告 §4.1 的换算完全由
   Frobenius 定义 + 对称性**代数推出**（`‖E‖_F² = ΣE_ii² + 2Σ_{i<j}E_ij²`），不依赖教科书；故不列具体出处。
   Golub & Van Loan §2.3 只是常规背景，**未读原文，故不引为证据**。
9. **"2 遍 MGS 在 gap≤3e-5 上 402~507×"的"×"基准口径**：我按"每对预算 3.9e-7"折算（得到每对 ~1.6~2.0e-4）才与
   `[S5]` 的 `u‖A‖/gap` 上限自洽。**若用户实际是相对 Frobenius 1e-4 计的，则每对会到 4e-2，与文献公式差 1 个量级以上**——
   需要现场确认口径（登记为不确定，但 §3.2 的定性结论"2 遍改善 1~2 量级仍差 2 量级"两种口径下都成立）。
10. **`lawn167`（子集 MRRR）只引到搜索摘要**（"avoids explicit orthogonalization even for tightly clustered"），
    未读正文。

---

## §9 来源表（URL + 年份 + 类型）

| 编号 | 来源 | 年份 | 类型 / 取读方式 |
|---|---|---|---|
| S1 | Dennis & Tapia, *Inverse, Shifted Inverse, and Rayleigh Quotient Iteration as Newton's Method*, SIAM Review 57(1)（DOI 10.1137/15M1049956）；作者版 PDF：https://www.cmor-faculty.rice.edu/~rat/cv/RQI.pdf | 2015 | 期刊论文；pdftotext 全文 |
| S2 | MATH 6610 Lecture 19 *Eigenvalue algorithms: Rayleigh iteration*（Trefethen & Bau Lecture 27 体系），U. Utah：https://www.sci.utah.edu/~akil/docs/courses/2020fall/math6610/lec19.pdf | 2020 | 课程讲义；pdftotext 全文 |
| S3 | Bai, Demmel, Dongarra, Ruhe, van der Vorst（eds.）, *Templates for the Solution of Algebraic Eigenvalue Problems*, SIAM 2000，在线版 RQI 节：https://netlib.org/utk/people/JackDongarra/etemplates/node97.html | 2000 | 教材（在线 HTML）；直接读 HTML |
| S4 | Parlett, *The Rayleigh Quotient Iteration and Some Generalizations for Nonnormal Matrices*, Math. Comp. 28:679–693 | 1974 | 期刊论文；**仅书目核对（二手参考文献列表）**，见 §8-1 |
| S5 | Dhillon, Parlett, Vömel, *The Design and Implementation of the MRRR Algorithm*（ACM TOMS 2006 / LAPACK Working Note 162）：https://www.netlib.org/lapack/lawnspdf/lawn162.pdf | 2004/2006 | 技术报告(LWN)+期刊；pdftotext 全文（含 (2.1)(2.2)(2.3)、(1A)(1B)(1C)、`\|vᵀw\|` 主公式） |
| S6 | Parlett & Vömel, *How the MRRR Algorithm Can Fail on Tight Eigenvalue Clusters*（LAPACK Working Note 163）：https://www.netlib.org/lapack/lawnspdf/lawn163.pdf | 2005 | 技术报告；pdftotext 全文（簇失效 + 微扰兜底 §5.4） |
| S7 | Demmel, Marques, Parlett, Vömel, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*（LAPACK Working Note 183）：https://www.netlib.org/lapack/lawnspdf/lawn183.pdf | 2008 | 技术报告；pdftotext 全文（度量 (3.1)(3.2)、Table 6.1 单精度数据） |
| S8 | Ogita & Aishima, *Iterative refinement for symmetric eigenvalue decomposition II: clustered eigenvalues*, JJIAM 36:435–459（开放获取）：https://link.springer.com/article/10.1007/s13160-019-00348-4 | 2019 | 期刊论文；pdftotext 全文（sinθ/gap 界、子空间 sinΘ 界、平移放大 gap） |
| S9 | Giraud, Langou, Rozložník, van den Eshof, *The loss of orthogonality in the Gram–Schmidt orthogonalization process*, Computers & Math. with Applications 50:1069–1075：https://disciplinas.ime.unicamp.br/ms993/wp-content/uploads/sites/8/2023/08/2005-CMA-giraud-langou-rozloznik.pdf ；另见 CERFACS 版摘要 https://webhome.auburn.edu/~tamtiny/CGS-MGS.pdf | 2005 | 期刊论文；pdftotext 全文（MGS `κu`、CGS `κ²u`、两遍假设 `ε₂κ<1`、Frobenius 度量、Householder flop） |
| S10 | Leon, Björck, Gander, *Gram–Schmidt Orthogonalization: 100 Years and More*（SIAM Review 2013 投稿版幻灯片）：https://www.cis.upenn.edu/~cis6100/Gram-Schmidt-Bjorck.pdf | 2010s | 综述/讲义；pdftotext 全文（"twice is enough"、`cκu<1` 数值奇异判据、Wilkinson 1965 Householder 后向稳定定理、Wilkinson 矩阵 κ vs 亏损表） |
| S11 | Higham, *What Is Iterative Refinement?*：https://nhigham.com/2023/03/13/what-is-iterative-refinement/ | 2023 | 权威博文（教科书结论凝练）；HTML 全文（式(1)(3)(4)、`κ<u⁻¹`） |
| S12 | Demmel, Hida, Kahan, Li, Mukherjee, Riedy, *Error Bounds from Extra-Precise Iterative Refinement*, ACM TOMS 32(2):325–351：https://people.eecs.berkeley.edu/~wkahan/p325-demmel.pdf | 2006 | 期刊论文；pdftotext 全文（`κ<1/(max{10,√n}ε_w)` ⇒ 界 ≤ `2max{10,√n}ε_w`） |
| S13 | Terao, Ozaki, Imamura, Ogita, *Iterative Refinement for a Subset of Eigenvectors of Symmetric Matrices via Matrix Multiplications*, arXiv:2602.23778：https://arxiv.org/abs/2602.23778 | 2026 | **预印本**；pdftotext 全文（分离条件 `γ<1`、`δ=c‖A‖u`、紧簇需预处理、WY/GEMM 代价） |
| S14 | Shiroma & Yamamoto, *Fixed-point analysis of Ogita–Aishima's symmetric eigendecomposition refinement algorithm for multiple eigenvalues*, arXiv:1909.13709：https://arxiv.org/abs/1909.13709 | 2019 | **预印本**；abs 页（"除以近似特征值之差，多重特征值时不稳定"） |
| S15 | Higham, *What Is the Sylvester Equation?*：https://nhigham.com/2020/09/01/what-is-the-sylvester-equation | 2020 | 博文；HTML（块对角化要求两侧特征值互异 ⇒ Sylvester 型精修在簇上必然退化） |
| S16 | Reference-LAPACK `SRC/dstein.f`（逆迭代 + reorthogonalization，`MAXITS=5`）：经 `gh api repos/Reference-LAPACK/lapack/contents/SRC/dstein.f` 读取 | 现役 | 源码；直接读 |
| S17 | LAPACK Working Note 167（子集 MRRR）：https://www.netlib.org/lapack/lawnspdf/lawn167.pdf | 2005 | **仅摘要**（"avoids explicit orthogonalization even for tightly clustered"），见 §8-10 |
| S18 | Peters & Wilkinson, *Inverse Iteration, Ill-Conditioned Equations and Newton's Method*, SIAM Review 21(3)：https://doi.org/10.1137/1021052 | 1979 | 期刊论文；**未取到全文**，仅书目，见 §8-2 |
| S19 | Dhillon, *Inverse Iteration Failure*（讲义）：https://www.cs.utexas.edu/~inderjit/public_papers/invit_fail.pdf | n.d. | **仅搜索摘要一句**，PDF 字体损坏无法提取，见 §8-4 |

---

## §10 给内核作者的三句话

1. **判据② 在 n=256、fp32 下是"刀锋判据"**（预算每对 3.28u vs 典型 0.9~2.3u），不要再指望"多迭代/多正交化一遍"
   把它救回来；要么**改内积累加精度**（顺序→分块/成对），要么**改用恒正交构造**（Householder/Givens/极分解）收口。
2. **RQ 要留，但只能在 `gap ≳ 1.2e-3‖A‖₂` 时裸跑**；低于此必须走"按簇 Rayleigh–Ritz（子空间是良态的）+ 平移放大
   + 恒正交收口 + 双判据验收回退"。这个 1.2e-3 就是 `u/τ`，不是玄学常数。
3. **`n ≤ 64` 无 RQ 是当前最大的暴露面**：簇路径与 n 无关，补上它的成本远低于让 0.5%~8% 的坏 seed 去撞运气。
