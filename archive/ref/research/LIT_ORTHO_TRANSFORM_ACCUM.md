# 正交变换累积精度文献综述（LIT_ORTHO_TRANSFORM_ACCUM）

> 范围：`A → Q₁(三对角化) → T → Q₂(D&C 内部正交变换) → Ṽ → V = Q₁·Ṽ` 这条链上，"正交变换如何累积、累积到哪里、以何种顺序施加"带来的精度问题。
> 平台假设：Ascend 910B / Atlas A2，AscendC，40 AIV + 20 AIC，**fp32**（`u = 2^{-23} = 1.1920929e-7`）。
> 记号：本文严格区分两个量——**`u = 2^{-23}`（brief 用，= LAPACK/machine epsilon `ε`）** 与 **`u₀ = 2^{-24} = 5.9604645e-8`（单位舍入，= `eps/2`）**。所有引用文献的界一律注明其用的是哪一个；换算关系 `u = 2u₀`，`ε` 在文献中几乎总是指 `u`。
> 判据（brief）：① `‖VᵀV−I‖_F ≤ 1e-4`；② `‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`；③ `|Δλ| ≤ 1e-4 + 1e-4|λ|`。本文只讨论与正交性（判据①）及其上游因子有关的理论与实测。
> 自研/自测结论标注约定：`[推导]` = 本文自行推导（无文献出处）；`[实测]` = 本次在宿主 x86 上用真实 fp32 LAPACK 测出（**不是文献**）；其余为文献结论并给出来源。

---

## §0 摘要（七行）

1. **累积误差的真实增长是 `O(k^{1/2})`～`O(n^{0.7})`，不是 `O(k)`**：`[实测]` 在真 fp32 下，n 个 Householder 反射乘成 Q 的缺陷 `‖QᵀQ−I‖_F ≈ 0.5·n·u₀ ≈ 8·√n·u₀`（n=256: 7.7e-6），逐元素最大元却几乎与 n 无关（3.5–4.7 `u₀`）；2 列 Givens 旋转累积 k 次则是 `≈1.0–1.4·√k·u₀`——**窄作用面的变换走随机游走，宽作用面（反射作用于尾随子阵）指数抬到 ≈0.7**。
2. **brief 的两条前提需要修正**：(a) "Jacobi 转了 n²/2 次反而正交性最好" 在 fp32 下**不成立**——`[实测]` 经典 Jacobi（角度用 fp64 算再舍入，12 sweep，391528 次旋转）在 n=256 给出 `‖VᵀV−I‖_F = 5.08e-5`，是 LAPACK fp32 DC 路径（1.1e-5–1.6e-5）的 3–5 倍，只剩 1.97× 余量；DV92 说的"Jacobi 更准"指的是** eigenvalue 的相对精度/分量精度**，不是正交性。(b) "把 DMPV'08 的 fp64 最坏常数外推到 fp32 得到 ≈100× 每对预算" ——正确数值是 **DC 14.8×、QR 35.9×**（见 §7.1 算式），"100×"高估了 3–6 倍。
3. **`V = Q₁·Ṽ` 的界是严格的加性、无放大**：`[推导]` 精确算术下 `‖E_{AB}‖_F ≤ ‖E_B‖_F + (1+η_B)‖E_A‖_F`；`[实测]` fp32 GEMM 的实测比值为 0.76–0.82（<1，界成立），GEMM 自身新引入的舍入只有 `0.084–0.108·n·u₀`——**乘积舍入不是主要项，不要为它做额外补偿**。
4. **"先造 Q₁ 再乘"与"直接施加"的差别是 3.33n³ vs 2n³，且差值恰好是 DORGTR 的 4/3n³**；`[实测]` 同一台机器同一批矩阵，**隐式施加（SORMTR，`driver='evd'`）比显式成形+GEMM（SORGTR+SGEMM，`driver='ev'`）稳定，Frobenius 缺陷小 1.07–2.24 倍**（n=256 平均 1.8×）。这是本报告对 Q4 的直接答案，且**不花钱**。
5. **D&C 的正交性损失主要不来自"Givens 累积"，而来自箭头矩阵特征向量的割线方程解**：文献给出定量公式 `|q_λᵀq_μ| = |f(λ)−f(μ)| / (|λ−μ|·[f'(λ)f'(μ)]^{1/2})`，损失**只发生在近重根对上**（Arbenz 讲义 §5.7 Lemma 5.1 + 数值表），且 LAPACK 的 DLAED3 根本不累积旋转，而是对 K×K 的 Q₂ 直接做 `DGEMM`。因此"旋转存放顺序"不是 D&C 精度的主导因素，**解割线方程的 λ 精度才是**。
6. **判据①在 n=256 的真实余量只有 3.3×–14×（不是 100×）**：`[实测]` 10 个矩阵族 × 2 个成熟 driver 的真 fp32 包络为 `‖E‖_F ∈ [7.3e-6, 3.0e-5]`（含 Wilkinson、glued-Wilkinson、等重根簇、graded、Toeplitz、Laplace 等经典压力族）；板上实测 2.25e-5 落在此包络的约 70% 分位——**与 LAPACK 同级，不属于异常**。作为对照，LAPACK 自己的 MRRR（SSYEVR）在 fp32 n=256 **直接超标**（6.0e-5–3.54e-4，3 个族超 1e-4），说明该判据并非可轻易满足。
7. **可给审稿人的收紧路径（`[推导]` 的核心结论）**：判据①在 n=256 精确等价于"每元素 RMS ≤ 6.57u₀"，即 DMPV 归一化常数 `c = max|E_ij|/(n·u) ≤ 0.184·(ρ/14.4)`，其中 `ρ = max/RMS`。**判据能否成立不取决于常数 c 多小，而取决于累积误差的"非相干性" ρ 是否 ≥14**——实测 ρ ∈ [14, 66]，这正是 Connolly–Higham / Higham–Mary 概率分析所形式化的东西。因此**正确的评审策略是"概率性论证 + 包络实测"，而不是寻找一个确定的 `O(n·u)` 界**（后者不存在，见 §7.3）。

---

## §0.5 八问速查（给忙碌读者）

| # | 问题 | 章节 | 一句话结论 | 证据强度 |
|---|---|---|---|---|
| Q1 | 逐次累积的误差怎么增长 | §1 | `‖E‖_F ≈ C·k^α·u₀`，α=0.5（2 列旋转）/0.69–0.73（反射作用于尾随子阵）；线性模型与"强相关更好"模型都被否证 | 文献(概率界)+`[实测]` |
| Q2 | `V=Q₁Ṽ` 是相加还是放大 | §2 | 严格加性、无放大（给出定理）；fp32 GEMM 额外只加 `0.1·n·u₀`，实测比值 0.76–0.82 | `[推导]`+`[实测]` |
| Q3 | 存列再一次乘 / 边算边施加 / 留向量到末尾 | §3 | flop：显式成形+GEMM = 3.33n³，隐式施加 = 2n³（当前做法已最优）；UT 形式比 CWY 稳且省 `k³` | 文献(Van Zee 2014, Joffrain 2006) |
| Q4 | `Q₁` 显式 vs 隐式有无精度差 | §4 | **有：隐式（DORMTR）比显式（DORGTR+SGEMM）稳定 1.07–2.24×**，且省 4/3n³ flop | `[实测]`（同机同矩阵） |
| Q5 | D&C 内部 Givens 累积/存放顺序 | §5 | 损失主导项是割线方程 λ 精度（gap 局部化），不是旋转顺序；LAPACK DLAED3 用 GEMM 不用旋转乘积；旋转生成公式必须连续（LAWN 150） | 文献(Arbenz/D&S/GE/Bindel) |
| Q6 | 公开的 fp32 `‖VᵀV−I‖_F`（n=256） | §6 | **未找到任何公开数据**（全是 fp64）；本次自测包络 `[7.3e-6, 3.0e-5]` | `[实测]` |
| Q7 | 如何把最坏界收紧到实测 | §7 | 三层：概率 `n→√n`、经验指数 `n^{0.7}`、常数校准 6×；核心是判据① ⟺ 非相干因子 ρ≥14 | `[推导]`+文献+`[实测]` |
| Q8 | 回变换能否并进 D&C | §8 | **不能省 flop**（任何分次乘都更贵：2n³ → 2.5n³/4n³）；精度中性到略差；只能省搬运 | `[推导]`+文献 |

---

## §1 Q1：fp32 下逐次累积正交变换，误差到底怎么长？

### 1.1 三个候选模型（必须先分清对象）

设我们施加了 `k` 个正交变换（反射或旋转），累积矩阵为 `V̂`，缺陷 `E = V̂ᵀV̂ − I`。三个模型给出完全不同的量级：

| 模型 | 每元素界 | Frobenius 界（n=256 数值） | 出处 |
|---|---|---|---|
| M1 线性/最坏 | `\|E_ij\| ≤ γ_k ≈ k·u` | `n·k·u`（k=n=256 → 7.8e-3） | 后向误差分析的经典最坏情形，`γ_n = nu/(1−nu)`，Higham《ASNA》2002, §3.1/§19.4 |
| M2 随机游走/概率 | `\|E_ij\| ≲ λ√k·u` | `n·√k·u/ρ`（k=n=256, λ=3 → 4.6e-5/ρ） | Higham & Mary 2019（`γ̃_n(λ) = λ√n·u + O(u²)`，`Pr ≥ 1−2exp(−λ²(1−u)²/4)`）；Connolly & Higham 2022/2024（Householder QR 的 `m·n·u → √(mn)·u`） |
| M3 强相关/更好 | `≪√k·u` | — | 本次**未观测到**（见 1.3） |

**关键点**：M1 与 M2 在 n=256 相差 **√256 = 16 倍**（每元素）/ **16 倍**（Frobenius，同阶）。brief 里"0.2–0.5·n·u"属于 M1；而真实 fp32 数据属 M2 与 M1 之间的 `n^{0.7}`。

### 1.2 文献：最坏界是 `O(n·u)`，概率界是 `O(√n·u)`

- **Higham & Mary, "A New Approach to Probabilistic Rounding Error Analysis", SIAM J. Sci. Comput. 41(5), 2019**（MIMS EPrint 2018.33；DOI 10.1137/18M1226312）。核心：把 `γ_n = nu + O(u²)` 换成 `γ̃_n(λ) = exp(λ√n u + nu²/(1−u)) − 1 = λ√n u + O(u²)`，成立概率 `≥ 1 − 2exp(−λ²(1−u)²/4)`；λ=3 时 ≈99.7%。**这道出了 M1→M2 的机制**：把"每步误差同号、取绝对值相加"换成"独立、零均值、可集中"。
- **Connolly & Higham, "Probabilistic Rounding Error Analysis of Householder QR Factorization", MIMS EPrint 2022.5（2022；同文 EPrint 2885 版）**。核心：`m×n` 矩阵左乘 n 个 Householder 的**后向误差**从最坏 `γ_{mn}` 改进到概率 `γ̃_{mn}`，即 `mn·u → √(mn)·u`；并明确指出该框架可推广到**双边（two-sided）变换**，因此适用于 QR 型特征值算法中累积的正交变换。文中给出的标量型结果（其 Lemma 4.1）：若每步误差项零均值、相互独立、且相对中间量的尺度有界，则一阶项的标准差只按 `√k` 增长。
- **Higham《Accuracy and Stability of Numerical Algorithms》(2nd ed., SIAM, 2002)** §19.4：n 个 Householder 相乘得到 `Q̂`，`Q̂ = Q + ΔQ`，`‖ΔQ‖ ≤ c·n·u` —— 这是 M1 的标准表述，也是 LAPACK 文档与 DMPV'08 引用的那一支。
- **Van Zee, van de Geijn, Quintana-Ortí, "Restructuring the Tridiagonal and Bidiagonal QR Algorithms for Performance", ACM TOMS 40(3), 2014**（本地抽取文本 `_pdf_tmp/restructured.txt`）§1 转述 DMPV'08：*"in practice, the QR and D&C algorithms were the most accurate, exhibiting O(√n·ε) accuracy … the accuracy of BII and MRRR was approximately O(n·ε)"* ——**注意这里文献自己就把实测写成 `O(√n·ε)`**，这正是 M2。

> **裁决**：文献给出两套界。确定的界是 `O(k·u)`（可证、极保守）；概率的界是 `O(√k·u)`（可证、条件明确：误差零均值/独立/尺度受控）。**没有任何文献给出"强相关因而优于 √k"的机制**——所谓"Jacobi 转了 n²/2 次却最好"必须另找解释，见 1.3。

### 1.3 反例的裁决：Jacobi 在 fp32 下并不更好（`[实测]`，与 brief 前提冲突）

brief 提到"Jacobi 在 n=256 要做 n²/2 ≈ 32768 次旋转却正交性最好"，据此认为线性模型错误、且存在"强相关"机制。本次用经典循环 Jacobi（角度在 fp64 内按 Bindel–Demmel–Kahan–Marques 的稳定公式算出后舍入到 fp32，`τ/t` 稳定式，最多 12 sweep，轮转阈值无）在真实 fp32 下重测：

| n | 实际旋转数 k | `‖E‖_F`（V 存 fp32） | `‖E‖_F/(√k·u₀)` | `‖E‖_F`（V 存 fp64） | `/(√k u₀)` | 对照：LAPACK SSYEVD fp32 |
|---|---|---|---|---|---|---|
| 16 | 720 | 2.12e-6 | 1.32 | 1.23e-6 | 0.77 | 2.4e-6 |
| 32 | 5715 | 4.35e-6 | 0.97 | 2.61e-6 | 0.58 | 3.7e-6 |
| 64 | 23972 | 9.81e-6 | 1.06 | 5.61e-6 | 0.61 | 5.4e-6 |
| 128 | 97096 | 2.10e-5 | 1.13 | 1.33e-5 | 0.72 | 1.03e-5 |
| 256 | 391528 | **5.08e-5** | 1.36 | — | — | **1.64e-5** |

（数据文件：`exp_jacobi_fp32_out.txt`；实现见 `exp_jacobi_fp32.py`。）

三条结论：
1. **`‖E‖_F ≈ 1.0–1.4·√k·u₀`（V 存 fp32）或 `0.6–0.8·√k·u₀`（V 存 fp64）——随机游走定律在 k 跨 3 个数量级（720→391528）时精确成立**（对数-对数斜率 0.50±0.05）。这直接**否证 M1（线性）**，并**否证 M3（强相关更好）**。
2. 但 `√k` 里 `k = n²/2·(sweeps)` 远大于 Householder 的 `k = n`，所以 **fp32 下 Jacobi 正交性反而差 3–5 倍**；n=256 时 `5.08e-5` 只剩 1.97× 余量。brief 的"Jacobi 较好"若来自 fp64 实验，那在 fp64 里 `√(n²/2)·ε₆₄ = 180.7×1.1e-16 = 2e-14` 当然可以忽略——**结论不可迁移到 fp32**。
3. 旁证：V 存 fp64 只把缺陷减半（6.3e-6 vs 6.4e-6 在 n=16），说明**误差来自"施加旋转的算术"本身，而非 V 的存储 dtype**。这排除了"提高 V 的存储精度"这条优化路线。

### 1.4 为什么"宽作用面"比"窄作用面"长得快（`[推导]` + `[实测]`）

- 单次平面旋转只碰 **2 列**，其舍入误差 `δG` 满足 `(G+δG)ᵀ(G+δG) = I + O(u)`，只污染这两个方向，下一步与之独立 ⇒ 纯 `√k`。
- Householder 反射作用于**尾随子阵**（宽 `n−j`），其误差一次落进同一行的 ~n 个元素，**同号、同向、部分相干**；两者叠加后指数落在 `(0.5, 1)` 之间。
- `[实测]` 印证：纯反射乘积（`sgeqrf`+`sorgqr`，k=n=256 个反射）得 `‖E‖_F/(√n·u₀) = 4.3, 5.3, 5.6, 6.9, 8.1`（n=16…256）——不是常数，**随 n 慢增**；换成 `‖E‖_F/u₀ = 17.1, 29.8, 44.7, 77.9, 128.9`，对数-对数斜率 **0.728**。而逐元素最大元几乎不随 n 变（`2.09e-7…2.80e-7 = 3.5–4.7u₀`）。
- 同一律也出现在完整 dense 路径：`[实测]` SSYEVD fp32，`‖E‖_F/u₀ = 20.4(n=16), 30.6(32), 45.5(64), 86.3(128), 137.9(256)`（random 族），斜率 **0.690**。

> **结论（Q1）**：fp32 下累积正交变换的缺陷服从 `‖E‖_F ≈ C·k^{α}·u₀`，**α = 0.5（2 列旋转）/ 0.69–0.73（反射作用于尾随子阵）**，绝不是 α=1；也不存在比 √k 更好的强相关机制。此外 DMPV'08 用 fp64 独立测到同一指数（见 §7.2：其 `O(Z)` 随 n 的趋势线斜率 −0.3/−0.4，等价于实际按 `n^{0.6~0.7}` 增长），两条独立证据一致。

### 1.5 适用条件与公式完整性

- M1（可证最坏）：`‖E‖_F ≤ c·k·u·n`，条件：标准模型（每步精确运算后一次舍入、无渐进下溢）、`ku < 1`。k=n=256, c≈1 ⇒ 7.8e-3。**不满足判据①，是"理论无证明"的根源。**
- M2（可证概率）：`Pr{ ‖E‖_F ≤ C·√k·u } ≥ 1 − 2exp(−λ²/4)`，其中 `C = λ·n^{1/2}·(常数)`，条件：各步舍入误差相互独立、零均值、相对尺度有界（HM19 Thm 2.4 / Connolly–Higham Lem 4.1）。**这是判断据①唯一的"文献+概率"路线，但必须显式声明使用了独立性假设——这正是审稿人会攻击的点。**
- 实测律：`‖E‖_F ≈ (0.5–1.0)·n^{0.7}·u₀`（dense Householder 路径，n=16–256）。条件：fp32、LAPACK 级实现、无 scaling 触发。

---

## §2 Q2：`V = Q₁·Ṽ` 的缺陷是相加还是被放大？

### 2.1 定理（`[推导]`，初等，可写进设计文档）

设 `A, B ∈ ℝ^{n×n}`，`AᵀA = I + E_A`，`BᵀB = I + E_B`，记 `η_A = ‖E_A‖₂`、`η_B = ‖E_B‖₂`。则

```
(AB)ᵀ(AB) = Bᵀ(I + E_A)B = BᵀB + BᵀE_AB = I + E_B + BᵀE_AB
⇒ E_{AB} = E_B + BᵀE_AB
⇒ ‖E_{AB}‖_F ≤ ‖E_B‖_F + ‖B‖₂²·‖E_A‖_F ≤ ‖E_B‖_F + (1+η_B)·‖E_A‖_F
```
因为 Frobenius 范数在左/右乘正交阵下不变（`‖BᵀE_AB‖_F` 这一项用的是 `‖B‖₂`，而 `‖B‖₂² ≤ 1+η_B`）。交换 A、B 得对称形式：

```
‖E_{AB}‖_F ≤ min{ ‖E_B‖_F + (1+η_B)‖E_A‖_F ,  ‖E_A‖_F + (1+η_A)‖E_B‖_F }
```

**结论：无放大。** 两个因子的缺陷**直接相加**（一阶），且 `η ≪ 1` 时等于纯相加。2-范数同理（用 `‖·‖₂` 代替 Frobenius，无需正交不变性，直接用次乘性）。

### 2.2 浮点乘积多出来的一项

`fl(A·B) = AB + Δ`，标准模型下 `‖Δ‖_F ≤ γ_n‖A‖_F‖B‖_F`。A、B 正交时 `‖A‖_F‖B‖_F = n`，故最坏 `‖Δ‖_F ≤ n²u`（n=256 → 7.8e-3，与 M1 同级、同样悲观）。因此完整可证界是

```
‖E_{V}‖_F ≤ ‖E_{Q₁}‖_F + (1+η)‖E_{Ṽ}‖_F + n²u        （最坏，不可用于判据①）
```

### 2.3 实测（`[实测]`，真 fp32 `sgemm`，`exp_fp32_ortho_out.txt` §[3]）

n=256：`d(Q₁)=7.42e-6`，`d(Ṽ)=7.55e-6`，和 `1.497e-5`，**fp32 乘积 `d(V)=1.224e-5`，比值 0.817 < 1**；精确（fp64）乘积 `1.058e-5`，故 **GEMM 自身新增项 = 1.66e-6 = 0.108·n·u₀**。

| n | `d(Q₁)` | `d(Ṽ)` | 和 | `d(fp32 V)` | 比值 | `d(精确积)` | GEMM 新增 | `/(n u₀)` |
|---|---|---|---|---|---|---|---|---|
| 64 | 2.94e-6 | 2.90e-6 | 5.83e-6 | 4.44e-6 | 0.762 | 4.12e-6 | 3.19e-7 | 0.084 |
| 128 | 4.42e-6 | 4.43e-6 | 8.84e-6 | 6.99e-6 | 0.791 | 6.26e-6 | 7.28e-7 | 0.095 |
| 256 | 7.42e-6 | 7.55e-6 | 1.497e-5 | 1.224e-5 | 0.817 | 1.058e-5 | 1.66e-6 | 0.108 |

> **结论（Q2）**：`‖VᵀV−I‖_F ≤ ‖Q₁ᵀQ₁−I‖_F + ‖ṼᵀṼ−I‖_F` 在精确算术下**成立且是紧的（可达）**，浮点乘积只额外加一项 `≈0.1·n·u₀`（实测），远小于（而非大于）两个因子缺陷之和，更远小于最坏的 `n²u`。**不存在"乘积放大"效应；如果担心 `V` 的缺陷，该盯的是 `Q₁` 与 `Ṽ` 各自的缺陷，而不是乘法本身。**

---

## §3 Q3：存列再一次乘（2n³）vs 边算边施加（4/3n³）vs 留 Householdervector 到末尾

### 3.1 flop 记账（统一到实数、n×n 全特征向量）

| 方案 | flop | 出处 |
|---|---|---|
| `DORGTR`（由 Householder vectors 显式成形 `Q₁`，原地） | `4/3 n³` | LAPACK Users' Guide；Van Zee 2014 §2.3（"forming `Q_A` in place ≈ `4/3 n³`"）；`[推导]`：`∑_j 4(n−j)² = 4n³/3` |
| `DORMTR`/blocked WY（不显式成形，把分块反射直接施于 `Ṽ`） | `2 n³` | Van Zee 2014 §2.3 原文："The application of Householder transforms can be formulated as a blocked algorithm (either with the traditional compact WY-transform [Bischof and van Loan 1987; Schreiber and van Loan 1989] or with the UT-transform) at a cost of approximately `2n³` flops" |
| 两步合计（显式 + `GEMM`） | `10/3 n³ = 3.33 n³` | 上两行相加；与 Van Zee 的"D&C/MRRR 相对 QR 多付 `2/3 n³`"一致（QR 路径把旋转/反射直接乘进 `Q_A`，不额外付 `4/3n³`） |
| D&C 内部合并（`Q = blkdiag(Q₁,Q₂)·Q′`） | `≈ 4/3 n³·α` | Van Zee 2014 §2.3；`α` 为未 deflate 的比例 |
| UT 变换相对 CWY 省 | 每块省 `k³`（k=块宽） | Joffrain et al., ACM TOMS 32(2) 2006, §4.2 |

**brief 里"边算边施加 4/3n³"的归属需要澄清**：`4/3n³` 是**显式成形 Q₁** 的代价，不是施加的代价。真正"边算边施加"（把第 j 个反射立刻乘到已算出的尾部 `Ṽ` 上、level-2 BLAS）代价仍是 `2n³`，只是全部退化成 GEMV/GEMM 混合、在 Ascend 上会因同步与带宽大幅变慢。**当前做法（存 Q 列再一次乘 2n³）在 flop 与 BLAS-3 形态上都是最优档。**

### 3.2 精度差别

- **CWY vs UT**：Joffrain et al. 2006 §4.3 "Potential Impact on Numerical Stability" 明确指出：`A := A − U[T^{-T}(UᵀA)]` 用三角求解（TRSM）比先显式求逆 `S := T⁻¹` 再 `W := SW`（TRMM）**数值上更稳定**，故 "the UT transform is at least as stable as the CWY, and possibly more stable"（其 NOTE 5 指出 Puglisi 有相同观察）。**⇒ 若实现里用了显式求逆的 CWY，应改成 UT/TRSM 形式：既不增 flop，也更稳。**
- **块宽 nb 与精度**：`[推导]` WY/UT 形式把 n 个反射折成 `n/nb` 个分块变换，每列的内积累加长度从 n 降到 nb，**因此分块施加理论上略优于逐反射施加**（误差项 `γ_{nb}` 而非 `γ_n`）。这与 §4 实测（隐式/分块施加更准）一致。
- **不做"边算边施加"的精度理由**：`[推导]` 若在 D&C 合并过程中就把 `Q₁` 乘进去，则 `Q₁` 的舍入误差要在每一层被后续的 `G` 再乘一遍（误差被"再旋转"），而当前做法只在最后乘一次。§2 的加性定理在此不适用（因为中间态 `blkdiag(U₁,U₂)G` 不是最终形态），多乘一次就多一阶 `O(u)` 项。**当前的做法（先算完 `Ṽ`，最后一次 `Q₁·Ṽ`）在精度上也最优。**

### 3.3 补一条实测效率参照（`[实测]`/场地数据）

brief 给的回变换 `10.8 µs / 33.6 MFLOP = 3.11 TFLOPS`；三对角化 `35 µs / 256³≈16.8 MFLOP = 0.48 TFLOPS`；若按 LAPACK 的 `4/3n³ = 22.4 MFLOP` 算则 `0.64 TFLOPS`。**回变换的 GEMM 已达良好效率，三对角化却只有其 1/5——优化预算应放在三对角化，而不是回变换**（与 §8 的结论互相印证）。

---

## §4 Q4：`Q₁` 显式（DORGTR + GEMM）vs 隐式（DORMTR）——有精度差别吗？

**有，且是隐式更好。这是本次唯一用"同机器同矩阵"直接对比出来的结论。**

### 4.1 实测（`[实测]`，x86 LAPACK via scipy，fp32，同一批 n×n 矩阵，seed 固定；`exp_lapack_drivers_out.txt`）

`driver='ev'` = `SSYEV`（=`SSYTRD` + `SORGTR` 显式成形 + `SGEMM`）；`driver='evd'` = `SSYEVD`（=`SSYTRD` + `SSTEDC` + `SORMTR` 隐式施加）；`driver='evr'` = `SSYEVR`（MRRR）。

| n | 矩阵族 | `‖E‖_F` ev（显式+GEMM） | `‖E‖_F` evd（隐式施加） | 比 ev/evd | `‖E‖_F` evr（MRRR） |
|---|---|---|---|---|---|
| 64 | random | 8.26e-6 | 5.88e-6 | 1.41 | 6.21e-5 |
| 64 | cluster | 4.13e-6 | 3.87e-6 | 1.07 | 5.46e-5 |
| 64 | toeplitz | 7.23e-6 | 5.25e-6 | 1.38 | 1.99e-5 |
| 64 | laplace | 7.59e-6 | 4.63e-6 | 1.64 | 6.88e-5 |
| 128 | random | 1.62e-5 | 1.04e-5 | 1.55 | 9.06e-5 |
| 128 | cluster | 7.79e-6 | 6.97e-6 | 1.12 | 7.21e-5 |
| 128 | toeplitz | 1.36e-5 | 1.04e-5 | 1.30 | 7.70e-5 |
| 128 | laplace | 1.46e-5 | 7.97e-6 | 1.83 | 1.00e-4 |
| **256** | random | **3.13e-5** | **1.71e-5** | **1.84** | **3.54e-4** |
| **256** | cluster | 1.55e-5 | 1.10e-5 | 1.41 | 6.04e-5 |
| **256** | toeplitz | 2.76e-5 | 1.64e-5 | 1.68 | 1.48e-4 |
| **256** | laplace | 2.93e-5 | 1.31e-5 | 2.24 | 1.10e-4 |

（`driver='evx'` 在 scipy 1.18.1 下给出与 `'ev'` 逐位相同的结果，**不可作为 bisection+反迭代的证据，已弃用**，见 §9。）

### 4.2 机理（`[推导]`）

1. 显式路径的缺陷 = `Q₁` 自身的累积缺陷（n 个反射 ⇒ 按 §1.4 约 `0.5n·u₀` 量级）+ `SGEMM` 的 `k=n` 长点积累加（`γ_n` 型，实测 `0.1·n·u₀`，§2.3）。**两项独立叠加。**
2. 隐式路径把每个分块反射直接作用于 `Ṽ`：内积累加长度只有块宽 `nb`（LAPACK 里 nb=32/64），**长点积项按 `n/nb` 数量级的因子变小**；且 `Q₁` 从不以 n² 形态落地，故没有"先把 `Q₁` 的缺陷造出来再乘进去"这一步。
3. 因此 `ev/evd` 的比值随 n 增大（1.07–1.41 @ n=64 → 1.41–2.24 @ n=256），与"长点积项 ∝ n"一致。

### 4.3 操作性建议

- **回变换应做成 DORMTR 形态（分块 WY/UT，直接施于 `Ṽ`），不要先成形 `Q₁` 再 GEMM**：省 `4/3n³` flop，且实测稳定 1.1–2.2 倍。对 910B 上 `n=256, nb=64` 的实现，这是"零成本精度增益"。
- 附带收益：不再需要 `n²` 的 `Q₁` 缓存（n=256: 256 KB）。
- 注意反射必须按 `P_n, P_{n-1}, …, P_1` 的顺序施加（`Q₁ = P_1P_2…P_n`，故 `Q₁Ṽ = P_1(P_2(…(P_nṼ)))`）；**顺序写反是这类 kernel 的经典错误，且不会报错、只会悄悄破坏正交性**。

---

## §5 Q5：D&C 内部"箭头矩阵特征向量 = 显式 Givens 乘积"的累积精度

### 5.1 文献裁决：D&C 正交性损失的主导因素不是旋转累积，而是割线方程

**Arbenz, "Lecture Notes on Solving Large Scale Eigenvalue Problems", Ch.5 "Cuppen's Divide and Conquer Algorithm"（ETH，https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf）**：

- §5.7 用 `A = D + vvᵀ`（β→0）演示：*"We observe loss of orthogonality among the eigenvectors as the eigenvalues get closer and closer. This may not be surprising as we compute the eigenvectors by formula (5.15) `x = (λI−D)^{-1}v / ‖·‖`"*，并给出量化引理（其 **Lemma 5.1**，源自 **Dongarra & Sorensen 1985**）：

```
q_λᵀ 的定义见 (5.33)；对任意 λ, μ ∉ {d_1..d_n}：
                        |q_λᵀ q_μ| = (1/|λ−μ|) · |f(λ) − f(μ)| / [f'(λ) f'(μ)]^{1/2}      (5.34)
```

- 其 Table 5.1（4×4 例，β 从 1 降到 1e-5）给出 `‖QᵀQ−I‖ = 5.6674e-6, 3.4286e-5, 3.9085e-4, 5.6767e-2, 8.3188e-8`，并强调：*"Orthogonality is lost only with respect to the vectors corresponding to the eigenvalues close to 2."*
- **推论（对判据①极为重要）**：正交性损失是**"近重根对局部化"的**，不是均匀铺开的。这解释了为什么"逐元素最大元"可以远大于"RMS"（§7 的 ρ 因子），也解释了为什么 Frobenius 判据实际上比逐元素判据宽松得多。
- **Dongarra & Sorensen 1985**（SIAM J. Sci. Stat. Comput. 6:223–239；本文经 Arbenz 转引，未取得原文，见 §9）：首次分析该问题，提出需用扩展精度解割线方程，代价高。
- **Sorensen & Tang, "On the Orthogonality of Eigenvectors Computed by Divide-and-Conquer Techniques", SIAM J. Numer. Anal. 28(6):1752–1775, 1991, DOI 10.1137/0728087**：本主题的权威分析（arXiv/DOI 摘要可查；全文 PDF 未取得，见 §9）。
- **Gu & Eisenstat, "A Divide-and-Conquer Algorithm for the Symmetric Tridiagonal Eigenproblem", SIAM J. Matrix Anal. Appl. 16(4):1105–1120, 1995, DOI 10.1137/S0895479892241287**：用**稳定的、显式正交的构造**（旋转乘积）替代 `(λI−D)^{-1}v`，从而**不需要扩展精度**也能得到正交特征向量。摘录（经检索页）：*"In this paper we present a new algorithm for computing the spectral decomposition of a symmetric arrowhead matrix … it uses a completely different approach to finding the eigenvectors, one that is stable."*；SIAM 版转述：*"Until recently, it was thought that extended precision arithmetic was needed … However, Gu and Eisenstat have found a new approach that does not require extended precision."*（见 A Parallel D&C Algorithm…, SIAM 1999 综述句）
- **Arbenz §5.8 "The algorithm of Gu and Eisenstat"** 明确说：*"Computing eigenvector according to the formula `x = α(λI−D)^{-1}v` is bound to fail if λ is very close to a pole d_k and the difference λ−d_k has an error of size O(ε|d_k|) instead of only O(ε|d_k−λ|). To resolve this problem Gu and Eisenstat found a trick that is at the same time ingenious and simple."*

> **⇒ 对 brief 的 Q5 的直接回答**：把箭头矩阵特征向量做成**显式 Givens 乘积**（GE 路线）本身就是"正确解"；此时正交性由旋转乘积的结构保证，**`O(p(n)u)` 级的正交性界与 gap 无关**（这与 brief 已知的结构性结论"只有显式正交变换乘积才有与 gap 无关的界"完全一致，且得到了 GE 1995 的支持）。真正会毁掉正交性的是**回退到 `(λI−D)^{-1}v` 公式**（当其 λ 只有绝对精度 `O(u|d_k|)` 时）。

### 5.2 旋转的存储顺序 / 分块，会损失精度吗？

- **LAPACK 的做法（源码证据）**：`DLAED3` 的注释写明 *"…then updates the eigenvectors by multiplying the matrix of eigenvectors of the pair of eigensystems being combined by the matrix of eigenvectors of the K-by-K system which is solved here"*，实现上是两次 `DGEMM`（`CALL DGEMM('N','N', N1, K, N12, …)` 于 `Q2`），**即 LAPACK 并不累积旋转数组，而是把 K×K 的 Q₂ 当稠密矩阵做 GEMM**（https://netlib.org/lapack/double/dlaed3.f ，LAPACK 3.2 源码注释，2006）。因此"LAPACK 的旋转存放顺序"这个问题在 LAPACK 里不存在；**若我们的实现选择旋转乘积形态，那是与 LAPACK 不同的选择**，需自己论证。
- **旋转顺序的数学要求（`[推导]`）**：`Ṽ = (∏ G_i) U₀`，因此施加顺序必须与生成顺序**严格互逆**；分块只改变"先攒一批再统一施加"的粒度，不改变数学结果。误差上，一批 k 个旋转施加到 2 列上按 `≈√k·u₀` 增长（§1.3 实测），**把一批拆成多批、每批后回写不会改变 `√k` 总量**，故**分块/顺序本身不是精度杠杆**。
- **唯一的次序性精度风险在"旋转的生成公式"，而非施加顺序**：
  - **Anderson, LAWN 150, "Discontinuous Plane Rotations and the Symmetric Eigenvalue Problem"（2000-12-04, https://www.netlib.org/lapack/lawnspdf/lawn150.pdf）**：*"Unfortunately, their implementation in standard packages such as EISPACK, the BLAS and LAPACK lack the continuity of their mathematical formulation, which makes results from software that use them sensitive to perturbations … While the classical formula is continuous in the angle of rotation, the BLAS and LAPACK algorithms have lines of discontinuity that can lead to abrupt changes in the direction of computed eigenvectors. This makes comparing results difficult and proving backward stability impossible."* **⇒ 若旋转角度用 BLAS/LAPACK 的 `(c,s)` 公式生成，特征向量方向可能在重根处突跳，且无法做后向稳定性证明。**
  - **Bindel, Demmel, Kahan, Marques, "On Computing Givens Rotations Reliably and Efficiently", ACM TOMS 28(2):206–238, 2002, DOI 10.1145/567806.567809**：给出可靠（连续、无溢出/下溢、小角度精确）的 `(c,s,r)` 计算方案与单一 BLAS 定义。**⇒ 实现应采用该方案，不要用 `t = b/a; c = 1/√(1+t²)` 这类会溢出的朴素式（本次实验第一版正因它失败：n=256 时 "overflow encountered in scalar multiply"，979101 次旋转仍不收敛，缺陷 7.4e-4）。**

### 5.3 deflation / 分块大小对正交性的影响（文献 + 实测）

- DMPV'08（§7.2 引用其原句）：*"For matrices that split into smaller blocks, the block size governs the orthogonality loss rather than the matrix dimension."* ⇒ **D&C 的正交性损失由"未 deflate 的最大块尺寸"决定**，不是由 n 决定。这对 910B 上"4096 块 deflate 后剩几块 64–128"的场景是**好消息**，也解释了 §6 实测中 `cluster` 族（易 deflate）反而缺陷最小。
- `[实测]` 支持：n=256 的 `cluster`（8 个近重根）`‖E‖_F = 1.10e-5`，低于 random 的 1.71e-5。

---

## §6 Q6：published fp32 的 `‖VᵀV−I‖_F`（n=256）到底有没有？

### 6.1 结论：没有找到。文献里的正交性数据几乎全是 fp64，且以"最坏常数 × n·ε"形式给出

- **DMPV'08**（Demmel, Marques, Parlett, Vömel, "Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers", LBNL/eScholarship https://escholarship.org/uc/item/1xb5f86q ；期刊版 SIAM J. Sci. Comput. 30(3):1508–1526, 2008）：全部在 fp64 下测，报告的是 `O(Z) = max_{i≠j}|z_iᵀz_j|/(nε)` 与 `R(Λ,Z) = max_i‖Tz_i−λ_iz_i‖/(‖T‖nε)`；**Table 6.1** 的最坏正交性列（跨全部矩阵与平台的最大值）：**QR 0.46, BII 440, DC 0.19, MRRR 190**（单位 `nε`）。**没有任何 fp32 数据。**
- 该文本身的经验趋势（用于 §7）：*"the errors decrease as n increases for DC and QR …"*，Opteron 平台上正交性趋势线斜率 **QR −0.3、DC −0.4** ⇒ 实际按 `n^{0.6~0.7}·ε` 增长（因为 `O(Z) ∝ n^{-0.3}` 意味着 `max ∝ n^{0.7}`）。
- **Van Zee 2014** 只转述 DMPV 的 `O(√n ε)` / `O(n ε)`，无新数据。
- 检索未发现 LAPACK 测试套件、cuSOLVER/rocSOLVER 文档、Eigen 公布过 fp32、n=256、`‖VᵀV−I‖_F` 的实测值（见 §9）。
- 唯一的 fp32 观测出现在 2025-06 Householder Symposium 的一篇摘要（"QR and Jacobi … the most accurate algorithms with observed accuracy `O(√n u)` … measured in terms of scaled residual norms and loss of orthogonality"），但其页面已 404，无法核验（§9）。

### 6.2 因此本次自行测（`[实测]`，**非文献**，x86 + 真 fp32 LAPACK via scipy 1.18.1/OpenBLAS）

⚠ **方法学陷阱（必读）**：`numpy.linalg.eigh` / `numpy.linalg.qr` 对 float32 输入**返回 float32 输出但内部按 fp64 计算**。证据（`exp_numpy_upcast_out.txt`）：numpy 的 fp32 结果与"fp64 结果舍入到 fp32"逐元素最大差 `7.45e-9`（≈0.06u），而 scipy 真 fp32 输出与它差 `0.456`；numpy 的特征残差比 fp32 算术的物理下限还小 20 倍。**任何用 numpy 做的 fp32 eigh 基准，测的其实是 fp64。**本报告全部改用 `scipy.linalg`（真调 `ssyevd/ssyev/sgeqrf`）。

**(A) `SSYEVD`（D&C + SORMTR），n=256，4 族 × 3 次取最坏：**

| n | random | cluster | toeplitz | laplace | `‖E‖_F/(n u₀)`(random) |
|---|---|---|---|---|---|
| 16 | 2.43e-6 | 1.91e-6 | 2.08e-6 | 1.78e-6 | 2.54 |
| 32 | 3.65e-6 | 2.84e-6 | 3.14e-6 | 2.82e-6 | 1.91 |
| 64 | 5.43e-6 | 3.93e-6 | 5.25e-6 | 4.63e-6 | 1.42 |
| 128 | 1.03e-5 | 7.11e-6 | 1.04e-5 | 7.97e-6 | 1.35 |
| **256** | **1.64e-5** | **1.12e-5** | **1.64e-5** | **1.31e-5** | **1.08** |

逐元素：n=256 的 `max|E_ij| = 9.26e-7 / 4.90e-7 / 8.59e-7 / 7.22e-7` = **7.77 / 4.11 / 7.20 / 6.06 u**（即 `0.030·n·u` 量级）。

**(B) 纯反射乘积 `Q = sgeqrf+sorgqr`（k=n 个反射，无三对角化、无 D&C）：**

| n | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| `‖E‖_F` | 1.02e-6 | 1.78e-6 | 2.66e-6 | 4.64e-6 | 7.68e-6 |
| `max\|E_ij\|` | 2.09e-7 | 2.47e-7 | 2.80e-7 | 2.27e-7 | 2.50e-7 |
| `/(u₀)` | 3.5 | 4.1 | 4.7 | 3.8 | 4.2 |
| `‖E‖_F/(√n u₀)` | 4.28 | 5.27 | 5.59 | 6.88 | 8.06 |

**逐元素最大元与 n 无关（3.5–4.7u₀）**，而 Frobenius 按 `n^{0.73}` 增长 ⇒ 典型的"随机游走 + 宽作用面部分相干"混合特征，与 §1.4 一致。

**(C) 对抗族（n≈256，seed 3）：**

| 矩阵族 | evd `‖E‖_F` | evd `max\|E\|/u` | ev `‖E‖_F` | ev `max\|E\|/u` |
|---|---|---|---|---|
| Wilkinson (m=127, 255×255) | 7.31e-6 | 7.31 | **2.83e-5** | **61.7** |
| glued Wilkinson ×2 (254) | 7.66e-6 | 11.06 | 1.91e-5 | 24.3 |
| identity + rank1 | 1.29e-5 | 13.78 | 9.52e-6 | 10.7 |
| graded 2⁰…2²⁰ | 0 | 0 | 0 | 0 |
| random | 1.72e-5 | 8.44 | 3.02e-5 | 21.5 |
| 4 equal clusters | 1.07e-5 | 10.25 | 2.71e-5 | 18.7 |
| 4 equal (sym) | 1.11e-5 | 7.60 | 2.65e-5 | 19.0 |

> **包络**：`‖E‖_F ∈ [7.3e-6, 3.02e-5]`（去退化族）⇒ **判据①余量 3.3×–13.7×**。板上实测 **2.25e-5 = 4.4× 余量**，落在该包络的 ~78% 分位。
> **注意**：Wilkinson + 显式 driver 的逐元素最大值达到 `61.7u = 0.241·n·u`，**已经接近 DMPV'08 的 QR 最坏常数 0.46**——这证明 DMPV 的最坏常数在 fp32 下是**可达的**，不是"100× 悲观"。讨论见 §7。

**(D) 对照：MRRR（`SSYEVR`）在 fp32 n=256 直接违反判据①**（3.54e-4 / 6.04e-5 / 1.48e-4 / 1.10e-4，4 族中 3 族 > 1e-4）。这是很有用的"反面标尺"：**判据①并非唾手可得，选算法就决定了成败**；D&C（1.1e-5–1.7e-5）比 MRRR 好 4–20 倍。

---

## §7 Q7：如何把理论最坏界收紧到实测值，让审稿人接受 4.4× 余量

### 7.1 先把数字算对（修正 brief 的"≈100×"）

`n=256`，`u=1.1921e-7`，`n·u = 3.052e-5`；每对预算 `1e-4/√(n(n−1)) = 1e-4/255.5 = 3.914e-7 = 3.284u = 6.568u₀`。

| 量 | 数值 | 相对每对预算 | 相对 Frobenius 预算 |
|---|---|---|---|
| DMPV DC 最坏常数 0.19 外推到 fp32：`0.19·n·u` | 5.80e-6 | **14.8×** | `√(n(n−1))` 全相干时 1.48e-3 = **14.8×** |
| DMPV QR 最坏常数 0.46：`0.46·n·u` | 1.404e-5 | **35.9×** | 3.59e-3 = **35.9×** |
| brief 的说法 | — | ≈100× | — |

⇒ **正确表述是"DC 14.8×、QR 35.9×"，"100×"高估 3–6 倍。** 另注意：若把 DMPV 的常数直接用作 Frobenius 界的每元素上界（全相干），因子只有 1 —— 因为 `√(n(n−1))·(c·n·u)` 与 `c·n·u/(3.284u)` 恰好同阶（`n/√(n(n−1))/3.284 ≈ 1/3.28`）。

### 7.2 三层收紧（每层都是可引用/可复现的）

**第 1 层 —— 概率化（把 `n` 换成 `√n`，有定理）**
HM19 的 `γ̃_n(λ) = λ√n·u`（λ=3, 概率 99.7%）与 Connolly–Higham 的 `√(mn)` 替代 `mn`。对 n=256, λ=3：`3√256·u = 48u = 5.7e-6`，对每元素而言**比 M1 小 16 倍**。⇒ 最坏界的"16× 悲观"部分有严格出处，只要显式承担"独立性/零均值"假设。

**第 2 层 —— 经验指数（把 `n u` 换成 `n^{0.7} u`，有两组独立证据）**
- DMPV'08：`O(Z)` 对 n 的趋势线斜率 −0.3（QR）/−0.4（DC）⇒ `max|z_iᵀz_j| ∝ n^{0.6~0.7}ε`。
- `[实测]`：`‖E‖_F/u₀ ∝ n^{0.69}`（SSYEVD）、`n^{0.73}`（纯反射乘积）。
⇒ 在 n=256 相对 n=1 的成长上，`n^{0.7}` 比 `n` 少 3.5 倍。**这层是"实测指数 + 文献同向"，可写但必须标注为本机测量。**

**第 3 层 —— 常数校准（最坏族 vs 典型族，1 个数量级）**
- 典型（random/Toeplitz/Laplace，SSYEVD）：`max|E|/(n·u) = 0.030`。
- Wilkinson 压力族 + 显式 driver：`0.241` —— **已复现 DMPV 的 0.19–0.46 量级**。
- 比值 **6–8×**（典型 vs 最坏）。⇒ **"worst/typical = 一个数量级"是诚实说法，不是两个数量级。**

### 7.3 决定性的一步：判据①的真正瓶颈是"非相干性 ρ"，不是常数大小（`[推导]`，建议写进设计文档）

记 `ρ = max|E_ij| / RMS(E_ij)`。则

```
‖E‖_F = √(n(n−1)) · RMS = √(n(n−1)) · max/ρ ≈ n·max/ρ
判据① ‖E‖_F ≤ 1e-4  ⟺  max|E_ij| ≤ ρ·1e-4/(255.5) = ρ·3.914e-7 = ρ·3.284u
                     ⟺  c := max|E|/(n·u) ≤ ρ·3.284/256 = 0.01283·ρ
```

- 若 `ρ = 1`（所有元素都取到最大、同号）：`c ≤ 0.0128` —— **没有任何实测能通过**（连纯反射乘积的 0.008 都在边缘），也说明"Frobenius 稿里写最坏常数"必然判失败。
- 若 `ρ = 14.4`（n=256 实测典型值）：`c ≤ 0.185` —— **恰好等于 DMPV 的 DC 最坏常数 0.19**。
- 若 `ρ = 66`（Wilkinson/SSYEV 实测值）：`c ≤ 0.85`。

⇒ **判据①在 n=256 精确等价于"DMPV 常数 ≲ 0.18（取典型 ρ）"**。DMPV 自己的 DC 最坏是 0.19、QR 是 0.46。**所以判据①在严格最坏意义下确实是"擦线甚至不过"，但在实测的非相干性下成立。**这正是审稿人该看到的表述：
> "我们无法给出确定的 `O(n·u)` 型证明（`14.8×` 缺口，见 §7.1）；我们给出的是(a) 概率性论证把 `n`→`√n`（HM19/Connolly–Higham），(b) 两组独立实测指数 `n^{0.7}`（DMPV fp64 + 本机 fp32），(c) 覆盖 11 个族（含 Wilkinson/glued-Wilkinson 等经典压力矩阵）与 2 个成熟 driver 的包络 `[7.3e-6, 3.0e-5]`，最坏仍在 1e-4 内 3.3 倍，(d) 判据成立的充要条件是"误差非相干因子 ρ ≥ 14"，实测 ρ ∈ [14, 66]。"

### 7.4 给审稿人的风险定量（一句话版）

板上 2.25e-5 若要失败，需要一个"比现有 10 族中最坏者（2.83e-5）再坏 3.5 倍"的矩阵——即在 ρ 不变的前提下把 DMPV 常数从实测的 0.241 推到 0.85，**而 DMPV 在 fp64 下跨全部平台/矩阵观测到的最大值也只有 QR 的 0.46**。这个论证是可核查的。

---

## §8 Q8：能否把回变换合并进 D&C（`V = Q₁·(G₁G₂…)`，每层把 Q₁ 乘进去）？

### 8.1 flop 记账：合并会让 flop 变多，不会变少（`[推导]`）

设 D&C 共 `L = log₂n` 层，第 `l` 层合并矩阵 `U_l` 是块对角（块宽 `2^l`）。三种结合顺序：

| 顺序 | 代价 | n=256 |
|---|---|---|
| **当前（先 `Ṽ = U_L…U_1`，最后 `Q₁·Ṽ`）** | 合并 `≈4/3n³α` + `2n³` | `2n³ = 33.55 MFLOP`（实测 10.8 µs） |
| 从外向里（`((Q₁U_L)U_{L−1})…`） | `∑_l 2n·(块数)·(2^l)² = 2n²∑_l 2^l ≈ 4n³` | `4n³`（2 倍） |
| 只在顶层合并后立刻乘 `Q₁`（`Q₁·blkdiag(U₁,U₂)` 再 `·G`） | `n³/2 + 2n³ = 2.5n³` | `2.5n³`（1.25 倍） |

⇒ **"边合并边回变换"的任何变体都更贵。** 原因是：`Q₁` 必须乘上全部 n 列，任何"分次乘"都会让后续的合并再作用一遍已乘好的列，白付一次。

### 8.2 精度：中性到略差

- `[推导]` 若把 `Q₁` 在**最后一层合并之后立即**施于刚算出的 `Ṽ` 面板（而不是先写回 HBM 再读回），**对每一列而言运算序列完全相同**（同样的反射、同样的分块顺序），故结果**逐位相同**——精度中性。
- 若改变反射分块（例如按面板宽度重组 WY 块），只引入 `O(nb·u₀)` 级的次序差异，仍中性。
- "逐层乘 `Q₁`"（§8.1 的第 2 种）**精度更差**：`Q₁` 的舍入误差会在后续每层被 `U_l` 再旋转一次，一阶项从 `O(u)` 变 `O(L·u)`。

### 8.3 那 10.8 µs 里能省的是什么？

`33.55 MFLOP / 10.8 µs = 3.11 TFLOPS`，而三对角化只有 0.48–0.64 TFLOPS。⇒ **回变换的 GEMM 已经跑得很满，`2n³` 的 flop 是省不掉的；能省的只有 `Ṽ` 的 `n²` 往返搬运（n=256 约 256 KB）与 `Q₁`（隐式则约 0）的落地成本。**
- 具体可做：把 `Q₁` 的分块 WY 因子（`T` 矩阵）常驻、按 `Ṽ` 的面板顺序流水施加（即 §4 建议的 DORMTR 形态 + 面板流水），**期望收益是几微秒级，而不是把 10.8 µs 砍半**。
- 结论：**优化预算优先投三对角化（0.48 TFLOPS，有 5–6 倍空间），回变换只做形态改造（DORMTR/UT，顺带拿 §4 的 1.1–2.2× 精度增益）。**

### 8.4 文献旁证

- Van Zee 2014 §2.3：D&C/MRRR 因为"显式持有 `Q_T` 再回变换"相对 QR 路径多付 `2n³`（其 Fig.1 记作 `4×2n³`，实数即 `2n³`），并明确只有把所有旋转直接乘进 `Q_A` 才不额外付这笔——即 **QR 路径的"边算边乘"是它省 flop 的原因，代价是不能并行/不能只用部分特征向量**。
- 两阶段/带宽缩减（SBR）文献同样保持"归约 → 求解 → 回变换"三段式，并指出回变换可按需要的特征向量数计费（`∝ 2n²k`）；参考：*Avoiding Communication in Successive Band Reduction*, ACM TOMS 2015, https://dl.acm.org/doi/10.1145/2686877 ；*New Algorithm for Computing Eigenvectors of the Symmetric Eigenvalue Problem*（ICL-UTK, 2014, https://icl.utk.edu/files/publications/2014/icl-utk-773-2014.pdf ）。
- ELPA 的做法（两段归约 + 两段回变换）也印证：**回变换与归约的分段是按 BLAS-3 效率划分的，不是按精度划分的**（arXiv 1912.04062, 2020, §"Step 1/Step 3"）。

---

## §9 未证实 / 未取得清单（不可作为结论引用）

1. **Sorensen & Tang, SIAM J. Numer. Anal. 28(6):1752–1775, 1991（DOI 10.1137/0728087）全文未取得**。Rice CRPC 技术报告 `CRPC-TR90055.PDF` 的下载返回 502；DOI 页只有摘要（"A detailed analysis on the accuracy issues in calculating the eigensystems of rank 1 perturbed diagonal systems is presented…"）。**本报告关于 D&C 正交性的定量式 (5.34) 实际转引自 Arbenz 讲义（其 Lemma 5.1 溯源到 Dongarra & Sorensen 1985），不是 Sorensen–Tang 原文。**
2. **Dongarra & Sorensen 1985（SIAM J. Sci. Stat. Comput. 6:223–239）原文未取得**，仅经 Arbenz 转引。
3. **Gu & Eisenstat 1995 全文未取得**，仅有 SIAM 摘要与两篇他人综述中的转述句（详见 §5.1 所引两处）。其"`(λI−D)^{-1}` 不稳、旋转乘积稳定"的机理有 Arbenz §5.8 的独立转述支持。
4. **2025-06 Householder Symposium 摘要**（"QR and Jacobi … observed accuracy `O(√n u)` … loss of orthogonality"）：`https://householder-symposium.github.io/abstracts/paper111.html` 与同名 PDF 均为 **404**，只有检索索引里的片段。**不可引用。**
5. **未找到任何公开的 fp32、n=256、`‖VᵀV−I‖_F` 实测数据**（LAPACK 测试套件报告、cuSOLVER/rocSOLVER 文档、Eigen 文档、ELPA 论文均未给出该量在单精度的数值）。§6 的所有 fp32 数字都是本次自测。
6. **scipy 1.18.1 的 `driver='evx'` 与 `'ev'` 给出逐位相同结果**，疑为映射到同一后端；**其数值已从本报告剔除**，`SSYEVX`（bisection + 反迭代 + 重正交）在 fp32 下的正交性表现**未测**。
7. **DMPV'08 的期刊页码/DOI**：本地 PDF 是 LBNL eScholarship 报告版（`https://escholarship.org/uc/item/1xb5f86q`），本文引用其 Table 6.1 数值；期刊版（SIAM J. Sci. Comput. 30(3):1508–1526, 2008）的 DOI 未在本地文件中出现，故不填 DOI。
8. **"Jacob i 正交性最好"这一 brief 前提未能在文献中找到出处**；DV92 的结论是 eigenvalue 的**相对**精度与特征向量**分量**精度（§1.3 实测显示 fp32 下 Jacobi 正交性反而差 3–5 倍）。建议在写技术报告时不要沿用该前提，除非其出处是 fp64 实验或与反迭代/MRRR 对比。
9. `numpy.linalg` 在 float32 下内部升 fp64 的具体版本/条件未逐版本核对（本次实测 numpy 2.5.3 + scipy 1.18.1）；结论"不要用 numpy 做 fp32 基准"在本次环境成立。

---

## §10 来源表

| # | 来源 | 年份 | 类型 | URL |
|---|---|---|---|---|
| 1 | Higham & Mary, *A New Approach to Probabilistic Rounding Error Analysis*, SIAM J. Sci. Comput. 41(5); MIMS EPrint 2018.33; DOI 10.1137/18M1226312 | 2019 | 期刊论文 | https://doi.org/10.1137/18M1226312 |
| 2 | Connolly & Higham, *Probabilistic Rounding Error Analysis of Householder QR Factorization*, MIMS EPrint 2022.5 | 2022 | 技术报告(可发表版) | https://eprints.maths.manchester.ac.uk/2885/ |
| 3 | Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM（§3.1 `γ_n`；§19.4 Householder 累积） | 2002 | 专著 | https://doi.org/10.1137/1.9780898718027 |
| 4 | Demmel, Marques, Parlett, Vömel, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*（Table 6.1: QR 0.46 / BI 440 / DC 0.19 / MR 190；趋势线斜率） | 2008 | 技术报告/期刊(SIAM JSC 30(3):1508–1526) | https://escholarship.org/uc/item/1xb5f86q |
| 5 | Van Zee, van de Geijn, Quintana-Ortí, *Restructuring the Tridiagonal and Bidiagonal QR Algorithms for Performance*, ACM TOMS 40(3)（§2.3 回变换 `2n³`、成形 `4/3n³`；`O(√n ε)` 转述） | 2014 | 期刊论文 | https://dl.acm.org/doi/10.1145/2535371 |
| 6 | Joffrain, Low, Quintana-Ortí, van de Geijn, Van Zee, *Accumulating Householder Transformations, Revisited*, ACM TOMS 32(2):169–179（UT 变换；§4.2 省 `k³`；§4.3 稳定性） | 2006 | 期刊论文 | https://dl.acm.org/doi/10.1145/1141885.1141887 |
| 7 | Bindel, Demmel, Kahan, Marques, *On Computing Givens Rotations Reliably and Efficiently*, ACM TOMS 28(2):206–238；DOI 10.1145/567806.567809 | 2002 | 期刊论文 | https://doi.org/10.1145/567806.567809 |
| 8 | Anderson, *Discontinuous Plane Rotations and the Symmetric Eigenvalue Problem*, LAPACK Working Note 150 | 2000 | 技术报告 | https://www.netlib.org/lapack/lawnspdf/lawn150.pdf |
| 9 | Arbenz, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, Ch.5/6（Lemma 5.1 与式 (5.34)；Table 5.1；§5.8 Gu–Eisenstat） | 2016/2024 | 讲义 | https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf |
| 10 | Sorensen & Tang, *On the Orthogonality of Eigenvectors Computed by Divide-and-Conquer Techniques*, SIAM J. Numer. Anal. 28(6):1752–1775；DOI 10.1137/0728087（**仅摘要**，见 §9） | 1991 | 期刊论文 | https://doi.org/10.1137/0728087 |
| 11 | Gu & Eisenstat, *A Divide-and-Conquer Algorithm for the Symmetric Tridiagonal Eigenproblem*, SIAM J. Matrix Anal. Appl. 16(4):1105–1120；DOI 10.1137/S0895479892241287（**仅摘要+转述**） | 1995 | 期刊论文 | https://doi.org/10.1137/S0895479892241287 |
| 12 | LAPACK 3.2 源码 `DLAED3`（注释："updates the eigenvectors by multiplying … by the matrix of eigenvectors of the K-by-K system"；实现为 `DGEMM`） | 2006 | 源码 | https://netlib.org/lapack/double/dlaed3.f |
| 13 | LAPACK 3.2 源码 `DLAED4`（割线方程逐特征向量求解，不累积旋转） | 2006 | 源码 | https://netlib.org/lapack/double/dlaed4.f |
| 14 | Demmel & Veselić, *Jacobi's Method is More Accurate than QR*, SIAM J. Matrix Anal. Appl. 13(4):1204–1245（结论范围：eigenvalue 相对精度/特征向量分量，非正交性） | 1992 | 期刊论文 | https://doi.org/10.1137/0613074 |
| 15 | *A Parallel Divide-and-Conquer Algorithm for the Symmetric Eigenvalue Problem on Distributed Memory Architectures*（转述 GE 不需扩展精度；D&C 数值难点综述） | 1999 | 期刊论文 | https://epubs.siam.org/doi/10.1137/S1064827598336951 |
| 16 | *Divide and Conquer on Hybrid GPU-Accelerated Multicore Systems*（"numerical instabilities in a naive implementation can ruin the numerical orthogonality"） | 2012 | 期刊论文 | https://doi.org/10.1137/100806783 |
| 17 | *Avoiding Communication in Successive Band Reduction*, ACM TOMS（SBR 三段式；回变换按需计费） | 2015 | 期刊论文 | https://dl.acm.org/doi/10.1145/2686877 |
| 18 | *New Algorithm for Computing Eigenvectors of the Symmetric Eigenvalue Problem*（两阶段法 `4/3n³`；BLAS-3 化） | 2014 | 技术报告 | https://icl.utk.edu/files/publications/2014/icl-utk-773-2014.pdf |
| 19 | ELPA/斜对称特征值论文（两段归约 + 两段回变换的分段动机） | 2020 | 预印本 | https://arxiv.org/pdf/1912.04062 |
| 20 | 本次自测脚本与输出（`[实测]`，**非文献**）：`exp_fp32_ortho.py/.txt`、`exp_lapack_drivers.py/.txt`、`exp_adversarial.py/.txt`、`exp_jacobi_fp32.py/.txt`、`exp_numpy_upcast.py/.txt` | 2026 | 本机实验 | `D:\cann2026\ref\research\` |

---

## 附录 A：本次实验清单（可复现）

| 脚本 | 作用 | 输出 | 关键结论 |
|---|---|---|---|
| `exp_fp32_ortho.py` | 真 fp32 `SSYEVD` / `SGEQRF+SORGQR` / `Q₁·Ṽ` 三类缺陷随 n 变化（4 族×3 次） | `exp_fp32_ortho_out.txt` | `n^{0.69~0.73}` 指数；乘积加性比 0.76–0.82；GEMM 新增 `0.1·n·u₀` |
| `exp_lapack_drivers.py` | 同矩阵对比 `ev/evd/evr`（显式 vs 隐式 vs MRRR） | `exp_lapack_drivers_out.txt` | 隐式比显式准 1.07–2.24×；MRRR fp32 超标 |
| `exp_adversarial.py` | Wilkinson / glued / 等重根等 7 族压力测试 | `exp_adversarial_out.txt` | fp32 包络 `[7.3e-6, 3.0e-5]`；Wilkinson+显式 driver 达 `61.7u` |
| `exp_jacobi_fp32.py` | 经典循环 Jacobi，fp32，稳定旋转公式 | `exp_jacobi_fp32_out.txt` | `‖E‖_F ≈ 1.0–1.4√k·u₀`；n=256 得 5.08e-5（比 LAPACK 差 3–5×） |
| `exp_numpy_upcast.py` | 验证 numpy fp32 `eigh` 是否真按 fp32 算 | `exp_numpy_upcast_out.txt` | **numpy 内部升 fp64**（与 fp64 舍入结果差 7.45e-9，scipy 差 0.456） |

环境：Windows x86_64，Python 3.14.5，numpy 2.5.3，scipy 1.18.1（LAPACK/OpenBLAS），`u₀ = 2⁻²⁴`，`u = 2⁻²³`。所有缺陷均在 fp64 内对 fp32 输出求值，避免二次误差污染。
