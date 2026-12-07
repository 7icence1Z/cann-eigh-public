# LIT_ACC_GUARANTEE — fp32 对称 eigh 三条判据的**可证明保证**与可行性边界

> 文献检索型产出。检索日期 **2026-11-04**。
> 三条判据（题面）：① `|Δλ| ≤ 1e-4 + 1e-4|λ|`；② `‖VᵀV−I‖_F ≤ 1e-4`；③ `‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`。
> 题面保证：`n ∈ [1,512]`、`batch ∈ [1,64]`、特征值最小间隔 `gap ≥ 1e-4·‖A‖₂`。
> fp32 机器精度 `u = 2⁻²³ = 1.1920929e-7`。
>
> **本文件只写这一个文件；未改动任何 kernel 源码；未提交。**
> **PDF 全部用 `pdftotext -layout -enc UTF-8` 提取，未使用 Adobe Acrobat。**
> 凡"原文没给常数"处，一律写 **原文无常数**；凡无法核实处，进 §8。

---

## 符号与约定

| 记号 | 含义 |
|---|---|
| `u` | 单位舍入 = 机器 ε（fp32: `1.19e-7`；fp64: `1.11e-16`） |
| `ε` | 与 `u` 同义（多数被引文献用 `ε`） |
| `ε_M` | 同上 |
| `gap(λ)` | `min{|μ−λ| : μ ≠ λ, μ ∈ spec(A)}`（**绝对**间隔） |
| `relgap(λ)` | `gap(λ)/|λ|`（**相对**间隔；Dhillon–Parlett 与 LAPACK STEGR 的定义） |
| `tol` | 文献中"间隔阈值"的通用记号，常取 `10⁻³`，含义为 `gap ≥ tol·(λ_max−λ_min)` |
| `‖·‖` | 2-范数（除特别标注 `‖·‖_F`） |
| `p(n)` | 关于 `n` 的**低次**多项式因子（backward-stable 界里的"常数因子"） |

**关键量纲换算（本文件反复用到）**：在 `‖A‖₂ ≈ 1` 的归一化下，题面的 `gap ≥ 1e-4‖A‖₂` 等价于 `tol ≈ 1e-4`；而文献里的常数通常以 `nε` 为单位报告，于是"判据预算 → 允许的常数"为

```
判据①： p_max = 1e-4/(n·u)                 （Weyl 直接给 |Δλ| ≤ ‖E‖₂ ≤ p·n·u·‖A‖₂）
判据②： 每个非对角元预算 = 1e-4/√(n(n−1))   （因为 ‖·‖_F 汇总 n(n−1) 个元素）
判据③： 残差预算 ≈ 1e-4·√n 的松弛          （具体见 §1.4）
```

---

## §0 七行摘要

1. **fp32 下判据②"可保证"的算法只有一类：把 `V` 显式做成正交变换乘积的算法 —— Householder 三对角化 + 隐式 QL/QR（Givens 累积）、经典 Jacobi、Cuppen D&C（Gu–Eisenstat 定标）。** 它们给出**与 gap 无关**的 `O(p(n)u)` 正交性损失（实测常数 0.19~0.46 `nε`）；但要注意：**把最坏情况常数折算到 `‖·‖_F` 后，n≳100 就连这三个也"无法证明"、只剩实测支撑**（详见 §6 与末尾附表）。二分+反迭代与 MRRR 的"逐向量相对 gap"路径**结构性不能**。
2. **正交性误差界没有单一"标准公式"**：算法无关的路线只有 `|sin∠(v,z)| ≤ ‖Az−zμ‖/gap`（Temple/Davis–Kahan），配上 backward-stable 残差 `‖r‖ ≤ n·u·(λ_max−λ_min)` 得 `|sin∠| ≤ n·u/tol`；在 `tol = 1e-4`、fp32 下这个界等于 **0.3~0.6（完全失效）**。只有"正交变换乘积"路线绕开了这个分母。
3. **D&C 免疫的原因**：deflation 在 `‖E‖₂ ≤ c·u`（`c=O(1)`）的相似变换下把近简并分量**从 rank-1 更新中移走**（`z_i→0` 时 `d_i` 直接成为特征值、`e_i` 成为特征向量），剩余的箭头矩阵用 **Givens 乘积 `G`** 与 Löwner 反特征值定标构造 `U`，**不再依赖 `z_i/(d_i−λ)` 除法** —— 正交性成为结构性副产品。
4. **`gap ≥ 1e-4‖A‖` 对应的可行算法集**：`{QR/QL、Jacobi、D&C}`；**不可行**：`{二分+反迭代、MRRR、任何"先算 λ 再逐向量反迭代"的路径}`（fp32 下它们连判据①都可能失守，见 §6）。
5. **重特征值（gap=0）**：能。**唯一可靠路线是"不构造个别特征向量"**——用正交变换乘积（D&C 的 deflation 天然把重根拆成 `e_i`；Jacobi 天然保持重根子空间；QR 累积天然正交）。凡"先定 λ 再解 `(A−λI)v=0`"的路线在 gap=0 处**结构上**无解；补救只能是"簇内整块子空间 + 簇间逐向量"（Davis–Kahan 子空间版 / Ogita–Aishima 2019 的 cluster 策略）。
6. **最可靠的三个来源**：（a）Dhillon & Parlett, *Orthogonal Eigenvectors and Relative Gaps*, SIMAX 2004（`nε/tol`、`nε/relgap`、`relgap>tol` 判据的原始出处）；（b）Demmel, Marques, Parlett, Vömel 2008（四种算法在**同一实测台**上的 `nε` 常数表：DC 0.19 / QR 0.46 / MR 190 / BI 440）；（c）Bai–Demmel–Dongarra–Ruhe–van der Vorst《Templates》2000 第 4.4 节（Weyl / `‖r‖²/δ` / `sinθ≤‖r‖/δ` / 子空间版的规范陈述）。
7. **最大不确定性**：**没有任何文献给出"fp32 下 `‖VᵀV−I‖_F ≤ 1e-4` 的充分条件表"**。把已发表的**最坏情况**常数（DMPV 2008，且是 fp64 实测）折算到 fp32 + `‖·‖_F`，判据②在 `n ≳ 100` 就**无法证明**（预算只有每对 `1.6~3.3u`，而最坏情况界是 `0.2~0.5·n·u`）；实测却仍有 ~10× 余量。**"可保证"与"实测通过"之间在判据②上存在 2 个数量级的理论鸿沟**，这是本题最大的未解风险。

---

## §1 Q1 — 对称特征值问题的标准误差界

### 1.1 特征值：绝对误差界

**（1）Weyl 界（绝对误差的黄金标准）**
`A`、`A+E` 皆 Hermite ⇒ 第 `i` 大特征值之差不超过 `‖E‖₂`：

```
|λ_i(A) − λ_i(A+E)| ≤ ‖E‖₂      （对每个 i，匹配排序）
```

- 来源：Demmel, *MA221 Lecture 28*（UC Berkeley 课程讲义，年份未标注，页内标注 "Weyl's Theorem"）— <https://people.eecs.berkeley.edu/~demmel/ma221_Fall11/Lectures/Lecture_28.html>
- 规范化陈述：Bai & Li，《Templates for the Solution of Algebraic Eigenvalue Problems》(SIAM, 2000) §4.4 式 (4.54)："the `i`th largest eigenvalue of `A` differs from the `i`th largest eigenvalue of `A+E` by at most `‖E‖₂`"，并给出 `|λ̃ − λ| ≤ ‖E₂‖₂ = ‖r‖₂` — <https://netlib.org/utk/people/JackDongarra/etemplates/node151.html>
- **对判据①的直接含义**：只要算法 **backward stable 且保持对称性**，则 `|Δλ| ≤ p(n)·u·‖A‖₂`。题面 `‖A‖₂` 量级归一后，判据①要求 **`p(n) ≤ 1e-4/(n·u)`**。

**（2）带 gap 的特征值改进界**
以 Rayleigh 商为 `λ̃`，`δ = min_{λ_j≠λ}|λ̃−λ_j|`，则

```
|λ̃ − λ| ≤ ‖r‖₂² / δ
```

- 来源：Bai & Li, Templates 2000, §4.4 式 (4.55) — <https://netlib.org/utk/people/JackDongarra/etemplates/node151.html>
- 含义：**残差是二阶的**。这条对判据①很重要：它说明"只要残差小，特征值精度远好于 `‖r‖`"，但对**特征向量**无效（见 1.2）。

**（3）Hoffman–Wielandt（Frobenius 整体版）**
对称矩阵的谱在 Frobenius 范数下是 1-Lipschitz：
`‖λ(A) − λ(B)‖₂ ≤ ‖A − B‖_F`（排序后逐分量）。
- 出处：Hoffman & Wielandt, *The variation of the spectrum of a normal matrix*, Duke Math. J. 20 (1953) 37–39。
- **本轮未取到原文 PDF**（见 §8）。可用的替代规范陈述：Templates 2000 给出 `‖E₂‖₂ = ‖r‖₂` 与 `‖E_F‖_F = sqrt(‖r‖₂² − (x̃*Ax̃ − λ̃)²)`（式 4.52/4.53），这是 Hoffman–Wielandt 在"单对特征向量"上的对应形式 — <https://netlib.org/utk/people/JackDongarra/etemplates/node150.html>
- 实务建议：**判据①用 Weyl 就够**，不必绕 Hoffman–Wielandt；后者只在"要整体谱的 F 范数误差"时有用。

**（4）Kahan / Barlow 型"高相对精度"（HRA）**
高相对精度指的是：`|λ̂_i − λ_i| = O(n u |λ_i|)`，而不是 `O(n u ‖A‖)`。对**判据①的"1e-4 + 1e-4|λ|"形式**极有价值（小特征值有相对界）。
文献中的可用陈述（均已核对原文页面）：
- Templates 2000 §4.4.6 列举了 HRA 的算法族：Demmel–Kahan 双对角 QR；**正定矩阵的双边 Jacobi**；**sdd（scaled diagonally dominant）三对角用二分法 [Barlow–Demmel 1990]**；acyclic 图矩阵；qd 法 — <https://netlib.org/utk/people/JackDongarra/etemplates/node154.html>（该页称 "bisection method for scaled diagonally dominant matrices [40]"，[40] 即 Barlow–Demmel）
- Demmel & Veselić, *Jacobi's Method is More Accurate than QR*, SIAM J. Matrix Anal. Appl. 13(4):1204–1245, 1992 — 给出了**新扰动定理**（Thm 2.3 特征值版、Thm 2.5 特征向量版、Cor. 2.6），核心结论："Jacobi（配适当停机准则）对小特征值的**相对**精度一致优于 QR/D&C/传统二分/任何先三对角化的算法"，且"若矩阵条目的小相对误差只引起特征值的小相对误差，Jacobi 能算到几乎这个精度（模 `n` 的多项式因子）"。（已读原文 PDF，来自工作区缓存 `demmel1992.txt`，文件头为 SIAM 1992 Vol.13 No.4 pp.1204-1245）
  - 原文给出的相对界形式：`Thm 2.3` 以 `D A D`（`D` 正对角）表述，界为 `|λ̂_i − λ_i| ≲ cond·ε···|λ_i|`（**原文的具体常数在 PDF 文本层被字形损坏，未能逐字摘出，见 §8**）。
- **Barlow 的相对误差界**：Barlow & Demmel, *Computing Accurate Eigensystems of Scaled Diagonally Dominant Matrices*, SIAM J. Numer. Anal. 27(3), 1990 —— 本轮只核到题录（经 Templates 2000 转引），未取到原文。

> **对本题的结论**：题目矩阵是**一般实对称**（非 sdd、非 acyclic、非正定），因此 **HRA 定理不适用**。判据①只能用**绝对界 Weyl**，即 `p(n)u‖A‖₂`。这一点必须在 §6/§7 中如实反映。

### 1.2 特征向量：Davis–Kahan `sinθ` 族（分母是 gap）

**（1）单向量（Temple 引理形式，文献中最常用）**

```
|sin∠(v, z)| ≤ ‖A z − z μ‖ / gap(μ),      gap(μ) = min{|ν−μ| : ν ≠ λ, ν ∈ spec(A)}
```

- 出处：Dhillon & Parlett, *Orthogonal Eigenvectors and Relative Gaps*, SIAM J. Matrix Anal. Appl. 25(3):858–899, 2004, **Theorem 1**（原文明确"goes back to Temple in the 1930s"，并引 Parlett 书 [28, Ch.10–11] 作为证明）— <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>
- 同一形式：Bai & Li, Templates 2000, 式 (4.56)：`sinθ(x, x̃) ≤ ‖r‖₂/δ`，引 **[Davis–Kahan 1970]** 与 **[Stewart–Sun 1990]** — <https://netlib.org/utk/people/JackDongarra/etemplates/node152.html>
- 原始出处：C. Davis & W. M. Kahan, *The rotation of eigenvectors by a perturbation. III*, SIAM J. Numer. Anal. 7 (1970)；专著：G. W. Stewart & J.-G. Sun, *Matrix Perturbation Theory*, Academic Press, 1990。

**（2）tanθ 形式（分母再减 `‖E‖`）**
`tan θ_i ≤ 2‖E‖₂/(gap(i,A) − ‖E‖₂)`。
- 出处：Demmel, MA221 Lecture 28 — <https://people.eecs.berkeley.edu/~demmel/ma221_Fall11/Lectures/Lecture_28.html>

**（3）子空间版（分母变成"簇外 gap"，这是 Q4 的关键）**
设 `X̃` 的列正交、`Λ̃` 是簇内近似谱，`R = A X̃ − X̃ Λ̃`，`δ` 是"簇内近似特征值与簇外所有特征值的最小差"，则

```
‖sin Θ(X, X̃)‖_F ≤ ‖R‖_F / δ
```

- 出处：Bai & Li, Templates 2000, §4.4.4 "Remarks on Clustered Eigenvalues" — <https://netlib.org/utk/people/JackDongarra/etemplates/node153.html>（引 Davis–Kahan 1970）
- 同一不等式亦见 Ogita & Aishima 2019 对 Davis–Kahan 的引用（`|sinθ(X_J, Z_J)| ≤ ‖AZ_J − Z_J(Z_JᵀA Z_J)‖/Gap`）— <https://link.springer.com/article/10.1007/s13160-019-00348-4>
- **要点**：分母从"**簇内**最近邻"变成"**簇外**最近邻"。若一个簇本身很紧（`gap` 极小），但簇与其余谱相隔很远（`δ` 大），则**子空间**仍然极准 —— 这就是 §4④ 混合策略的理论依据。

**（4）"精度 ⇒ 正交性"桥（判据②的钥匙）**
若 `|sin∠(u,y)| < nε` 且 `|sin∠(v,z)| < nε`（`u⊥v` 是另外两个真特征向量），则
`|cos∠(y,z)| ≤ |sin∠(u,y)| + |sin∠(v,z)| < 2nε`。
- 出处：Dhillon–Parlett 2004, §2 式 (2) 及其后的推导 — <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>
- **原文紧接着的关键限定**："In the QR algorithm the computed eigenvectors are acceptable because they are orthogonal (numerically) and their residuals are small **but they are not always accurate in the sense of (2)**." ⇒ **QR 的正交性不来自"精度"，而来自"正交变换的累积"**。这是本文档最重要的一句文献依据。

### 1.3 正交性 `‖VᵀV−I‖` 的标准界 —— 准确形式是什么？

**先说结论（有文献支撑的部分）**：

**(a) 不存在"算法无关"的正交性定理。** 文献里能写下来的只有两条路线：

- **路线 A（残差 ⇒ 角度 ⇒ 正交性）**：`|sin∠| ≤ ‖r‖/gap`，再由 `‖r‖ ≤ nε(λ_max−λ_min)` 得
  ```
  |sin∠(v,z)| ≤ nε / tol        （当 gap ≥ tol·(λ_max−λ_min)）
  ⟹ |cos∠(y,z)| ≤ 2nε/tol
  ```
  出处：Dhillon & Parlett 2004, §2 式 (3) 及其后一段**原文**："By (1) and (3), if `gap(μ) ≥ tol·(λ_max−λ_min)`, where `tol` is the gap threshold (**say 10⁻³**), then `|sin∠(v,z)| ≤ nε/tol`"，且贯穿全篇假设 `n³ε ≤ 1` — <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>
  **⇒ 这是 `~n·u·(1/tol)` 形式，即用户说的"`n·u·κ`"，其中 `κ = 1/tol` 是"倒数间隔"。**

- **路线 B（相对 gap）**：若能把残差压到 `‖r‖ ≤ K n ε |λ̂|`，则
  ```
  |sin∠(v,z)| ≤ K n ε / relgap(λ̂)
  ```
  出处：同上，式 (4) 及其后 — <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>；MRRR 的对应形式 `|sin∠(q,q̄)| = O(nε/relgap(λ))` 见 Willems–Lang–Vömel, LAWN 166 (2005) 式 (2.5) — <https://www.netlib.org/lapack/lawnspdf/lawn166.pdf>

**(b) 对"显式正交变换乘积"类算法，实务上的界就是 `O(p(n)u)`，与 gap 无关。** 依据：
- Dhillon–Parlett 2004 原文："it is this accumulation [of `O(n²)` plane rotations] that **guarantees numerically orthogonal eigenvectors, however close some of the eigenvalues may be**, and that is a beautiful feature of the QR algorithm" — <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>
- Demmel–Marques–Parlett–Vömel 2008 的实测：三种算法的**正交性损失最坏值**（跨 8 平台 × 数十类矩阵，单位 `nε`，指标为 `max_{i≠j}|z_iᵀz_j|/(nε)`）：**DC ≤ 0.19、QR ≤ 0.46、MR ≤ 190、BI ≤ 440**；并指出 "the errors **decrease as n increases** for DC and QR"、"For matrices that split into smaller blocks, **the block size governs the orthogonality loss rather than the matrix dimension**" — <https://escholarship.org/uc/item/1xb5f86q>（SIAM J. Sci. Comput. 30(3), 2008；本节数据取自工作区缓存 `lapacktrid.txt` 的 Table 6.1 与 §6.1/结论 §7）

**(c) 所以"准确形式"要分三种算法类回答：**

| 算法类 | `‖VᵀV−I‖` 的界 | 是否依赖 gap |
|---|---|---|
| 显式正交变换乘积（QR/QL、Jacobi、D&C） | `O(p(n)·u)`（`p` 线性；实测常数 0.19~0.46 乘 `n·u`） | **否**（实测与 gap 无关；见 §2②） |
| 反迭代 / MRRR（逐向量、靠残差） | `O(n·u/tol)` 或 `O(n·u/relgap)` | **是**，且 `1/tol` 放大 |
| 事后 Gram–Schmidt 补救（MGS/CGS/CGS2） | CGS: `c₃uκ²/(1−c₂uκ²)`；CGS2: `c₅u`（`c₅=O(mn^{3/2})`），条件 `c₄uκ<1` | 是（经 `κ(V)`） |

- CGS/CGS2 常数出处：Giraud, Langou, Rozložník, van den Eshof, *Rounding error analysis of the classical Gram–Schmidt orthogonalization process*, CERFACS TR-PA-04-77（2004，投 Numer. Math.），**Theorem 1**：`Assuming c₂uκ²(A)<1, ‖I−Q̄ᵀQ̄‖ ≤ c₃uκ²(A)/(1−c₂uκ²(A))`, `c₃(m,n)=O(mn²)`；**Theorem 2**：`Assuming c₄uκ(A)<1, ‖I−Q̄ᵀQ̄‖ ≤ c₅u`, `c₄=O(m²n³)`, `c₅=O(mn^{3/2})` — <https://www.cerfacs.fr/algor/reports/2004/TR_PA_04_77.pdf>（已 `pdftotext` 读原文 (2.14)/(3.15)）

> **对用户推导的校正**：用户写 `‖VᵀV−I‖ ~ k·u ⇒ 深度 k ≤ 1e-4/u ≈ 840`。
> 这个"深度预算"是**最坏情况**估计，方向正确，但**严重保守**：Jacobi 需要 `~n²/2` 次旋转（n=256 时 ≈ 32 768 ≫ 840），实测正交性却最好（Demmel–Veselić 1992 明确指出 Jacobi 的特征向量比以往认为的更准；DMPV 2008 中 QR 的旋转累积量也是 `O(n²)` 级而常数仅 0.46）。原因是旋转误差高度相关、在乘法链中部分抵消，worst-case 的线性累加不成立。**所以"k·u"不能当作设计约束，"p(n)·u 的实测常数"才是。**

### 1.4 残差 `‖AV−VΛ‖` 的标准界：`p(n)` 是多少

**（1）单对特征向量的 backward error（精确等式，非不等式）**
存在 Hermite `E` 使 `(A+E)x̃ = λ̃x̃`，且最优的
```
‖E₂‖₂ = ‖r‖₂,     ‖E_F‖_F = sqrt(‖r‖₂² − (x̃*Ax̃ − λ̃)²)
```
- 出处：Bai & Li, Templates 2000, 式 (4.52)/(4.53) — <https://netlib.org/utk/people/JackDongarra/etemplates/node150.html>
- 定义："an algorithm is called **backward stable** if `τ = O(ε_M‖A‖)`" —— 同一页面。

**（2）整体（全谱）残差：实测常数**（单位 `‖T‖·nε`，`max_i‖T z_i − λ_i z_i‖/(‖T‖nε)`，DMPV 2008 Table 6.1，跨 8 平台最坏值）
| 算法 | 残差常数 |
|---|---|
| D&C (STEVD) | **0.13** |
| QR (STEV) | **0.30** |
| MRRR (STEVR) | **80** |
| 二分+反迭代 (STEVX) | **440**（且"may completely fail to guarantee orthogonal eigenvectors"） |

- 出处：Demmel–Marques–Parlett–Vömel 2008 — <https://escholarship.org/uc/item/1xb5f86q>；结论 §7 原文："MR is less accurate but still achieves errors of size `O(nε)` … **never more than `190nε` loss of orthogonality and `80nε` residuals** for any matrix on any platform."
- **`p(n)` 的经验答案**：`p(n) ≈ 0.1~0.5`（QR/DC），即"`p(n)·n·u` 中的 `p` 几乎就是 `O(1)`"。理论上一般写 `p(n) = O(n)`（即 `‖r‖ = O(nu‖A‖)`），文献多写成 `p(n)u‖A‖`，`p` 的具体幂次**随算法而异，原文多以 `O(·)` 形式给出，无显式常数**（这是本领域的普遍状况）。

**（3）判据③的严格换算（本文件自行推导，非文献常数）**
若 `V̂` 列正交（判据②已过），则 `‖A − V̂Λ̂V̂ᵀ‖_F = ‖AV̂ − V̂Λ̂‖_F ≤ √n · max_i‖r_i‖`。
用 DMPV 的 `max_i‖r_i‖ ≤ c_res·n·u·‖A‖₂`（`c_res` 见上表），并注意 `‖A‖_F ≥ ‖A‖₂`：

```
左端 ≤ √n · c_res · n · u · ‖A‖₂  =  c_res · n^{3/2} · u · ‖A‖₂
右端 = 1e-4 · ‖A‖_F  ≥  1e-4 · ‖A‖₂
⇒ 最保守（取 ‖A‖_F = ‖A‖₂）的充分条件：  c_res · n^{3/2} · u ≤ 1e-4
⇒ 若谱满布（‖A‖_F = √n‖A‖₂，最常见）：  c_res · n · u ≤ 1e-4
```

数值（`c_res·n·u/1e-4`，即"占预算比例"）：
| `c_res` | n=256 | n=512 |
|---|---|---|
| 0.13（D&C） | **0.040**（25× 余量） | **0.079**（13× 余量） |
| 0.30（QR） | 0.092（11×） | 0.183（5.5×） |
| 80（MRRR 最坏） | 24（**失守**） | 49（**失守**） |
| 440（BI 最坏） | 134（**失守**） | 268（**失守**） |

**⇒ 判据③ 是三条中最容易的**，只要残差常数 `c_res ≲ 1`（QR/DC 满足）就稳过；`c_res ≥ 80` 则失守。

### 1.5 哪些算法 backward stable，哪些不是

| 算法 | backward stable？ | 依据（原文） |
|---|---|---|
| Householder 三对角化 + **QR/QL 迭代** | **是** | Demmel–Veselić 1992 §1："Both [Jacobi and QR] are backward stable, and so compute all eigenvalues … with an absolute error bound equal to `p(n)ε‖H‖₂`" — 缓存 `demmel1992.txt`（SIAM SIMAX 13(4) 1992） |
| **Jacobi**（双边，配适当停机） | **是**（且额外有 HRA） | 同上；另 Thm 2.3/2.5 给出相对精度 |
| **Cuppen D&C**（配正确 deflation 准则） | **是** | Tisseur–Dongarra 1999 式 (2.5)："with suitable deflation criteria … `‖E‖₂ ≤ c·u`, `c` a constant of order unity" — <https://netlib.org/utk/people/JackDongarra/PAPERS/104_1999_a-parallel-divide-and-conquer-algorithm.pdf>；LAPACK 采用 Gu–Eisenstat Löwner 定标，只用工作精度 |
| **二分 + 反迭代** | **特征值稳定，特征向量不保证** | DMPV 2008 §2.2："from an accuracy point of view this procedure is **not guaranteed to be reliable**"；Dhillon 1998 给出**理论 + 实证反例**："the implementations in EISPACK and LAPACK may fail" — <https://www.cs.utexas.edu/~inderjit/public_papers/invit_fail.pdf> |
| **MRRR** | 相对 gap 足够大时稳定；否则可靠性下降 | Dhillon–Parlett 2004 主定理（Thm 15）："within `O(nε)` of the true eigenvector whenever the eigenvalue has a relative separation from its neighbors that exceeds a threshold `tol`, say `10⁻³`" — <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>；DMPV 2008 实测最坏 `190nε` |
| **迭代精修（Newton 型）** | 局部二次收敛，**不是**无条件 backward stable | Ogita–Aishima 2019 Thm 1（见 §3②） |

---

## §2 Q2 — 各算法在 fp32 下"能保证哪一条判据"

### 2.1 逐算法定性

#### (a) Householder 三对角化 + 隐式 QL/QR（Wilkinson 位移，Givens 累积）
- **判据①**：**能**。backward stable，`|Δλ| ≤ p(n)u‖A‖`；实测常数 **0.30 `nε`**（残差口径，Weyl 直接转成特征值误差）。
- **判据②**：**能**（结构性）。`Z` 是 `O(n²)` 个**平面旋转的乘积**，正交性不依赖 gap。实测 **0.46 `nε`**（DMPV Table 6.1）；原文："DC and QR are the most accurate algorithms, measured both in terms of producing pairwise orthogonal eigenvectors and small residuals"。
- **判据③**：**能**，`c_res = 0.30`。
- **代价**：`O(n³)` + 无法 BLAS3 化（DMPV：QR 只有 1.5 flops/memory reference，缓存不友好）。对 batch=64、n 至 512 的 kernel 来说，这条是**性能上最差但保证最全**的路线。

#### (b) 经典 Jacobi（双边，循环或阈值策略）
- **判据①**：**能**，且**额外**给 HRA（Demmel–Veselić 1992 主定理）。对判据①的"`1e-4 + 1e-4|λ|`"这种**混合绝对/相对**形式，Jacobi 是唯一有理论加成的算法（小 `|λ|` 也有相对精度）。
- **判据②**：**能**（结构性：每一步是正交相似 `GᵀAG`，`G` 由 `(c,s)` 给出，`c²+s²=1+O(u)`）。
- **判据③**：**能**。
- **代价**：旋转次数 `~n²/2`（串行）；但**并行/批量友好**（Brent–Luk 1984 的并行 Jacobi 排序网络；cuSOLVER 的 `syevj` 就是 Jacobi 批处理）。对 `batch=64` 是最自然的并行结构。
- **注意**：Demmel–Veselić 的结论带**"modulo an assumption based on extensive numerical tests"**——即"最优相对精度"这一点在原文中是**基于大量数值实验的假设**，不是纯定理。引用时必须带上这个限定。

#### (c) Cuppen D&C（分治 + 低秩修正 + deflation + 反特征值定标）
- **判据①**：**能**（残差常数 0.13，最小）。
- **判据②**：**能，且对 gap 完全免疫**（详见 2.2）。
- **判据③**：**能**（0.13）。
- **代价**：`2n²~3n²` 内存（DMPV）；`O(n³)` 最坏、`O(n²)` 最好；递归深度 `log n`；batch 并行性天然。

#### (d) 二分 + 反迭代（STEVX 类）
- **判据①**：**勉强/不稳**：残差常数 440 `nε`（最坏），fp32 n=256 时 `440·256·1.19e-7 = 1.34e-2 ≫ 1e-4`。
- **判据②**：**不能**。Dhillon 1998 给出**理论与实证的失败案例**，明确指出 LAPACK/EISPACK 的"三有效数字内就 reorthogonalize"策略会失效 — <https://www.cs.utexas.edu/~inderjit/public_papers/invit_fail.pdf>。原因正是 §1.2 的分母：残差小 ⇏ 正交，`gap` 小则 `sin∠` 大。
- **判据③**：**能**（残差本身可以很小——这正是陷阱：**残差小但正交性崩**）。
- **结论**：**在题面的 `gap ≥ 1e-4‖A‖` 下，这条路线的特征向量**不可用**。用户的实测（谱间隔 ≤1.2e-3‖T‖ 比例升高时崩到 1e2~1e4）与此完全一致。

#### (e) MRRR（STEGR 类）
- **判据①**：**有条件**：最坏 `80 nε` 残差（fp32 n=256：2.4e-3）——超预算。
- **判据②**：**仅当 `relgap(λ) > tol`（文献常取 `10⁻³`）**。fp32 下需 `n·u/relgap ≤ 目标`；题面 `gap = 1e-4‖A‖` 在 `|λ| ~ ‖A‖` 时给 `relgap ≈ 1e-4 < 10⁻³` ⇒ **前提不成立**。
- **判据③**：条件同上。
- **原文对阈值的明说**：Willems–Lang–Vömel LAWN 166："An eigenvalue is (relatively) isolated or a singleton, if its relative gap exceeds some threshold (**for example 10⁻³**)" — <https://www.netlib.org/lapack/lawnspdf/lawn166.pdf>；Dhillon–Parlett 2004 亦写 "**say 10⁻³**"。

#### (f) 迭代精修 / 混合精度（不属于"独立 eigensolver"，是外挂层）
- 见 §3。**结论先行**：精修能把 `λ` 和 `S = XᵀAX` 的对角性推到 `u²` 级（Ogita–Aishima 的 R/S 表），**但会破坏正交性**，除非专门处理簇（见 §3②）。

### 2.2 D&C 的 deflation 对正交性有什么理论保证？（重点）

**机制（有原文支撑）**

1. **deflation 是 O(u) 精度的相似变换。** Tisseur–Dongarra 1999 式 (2.5)：存在置换 `P`、旋转乘积 `G`，使
   ```
   P G (D + ρ z zᵀ) Gᵀ Pᵀ = diag(D̃ + ρ z̃ z̃ᵀ, Λ̃) + E,   ‖E‖₂ ≤ c·u, c = O(1)
   ```
   出处：<https://netlib.org/utk/people/JackDongarra/PAPERS/104_1999_a-parallel-divide-and-conquer-algorithm.pdf>（已读 §2 原文）
   **因为 `P`、`G` 都是显式正交变换，"把近简并分量移走"这个动作本身不引入 gap 相关的误差。**

2. **被 deflate 掉的分量直接变成坐标向量。** 当 `z_i` 足够小（准则保证 `‖E‖≤cu`）时，`d_i` 就是特征值、`e_i` 就是特征向量。**`e_i` 与其它向量正交是恒等式，与 `d_i` 与别的 `d_j` 有多近无关。** 这是"免疫"的第一层。
   - 原文：Tisseur–Dongarra §2："If `z_i = 0` for some `i`, then `d_i` is an eigenvalue with eigenvector the `i`th unit eigenvector `e_i`, and if there are equal `d_i`'s, then the eigenvector basis can be rotated in order to zero out the components of `z` corresponding to the repeated diagonal entries."（Dongarra–Sorensen 的原始观察）

3. **未 deflate 的部分用 Givens 乘积 + Löwner 反特征值定标构造，而不是 `z_i/(d_i−λ)` 除法。** 这是"免疫"的第二层，也是它与反迭代的**本质差别**。
   - 原文（问题陈述）：Tisseur–Dongarra §3.3："If `λ̂` is an approximate root … then when `d_j ≈ λ`, even if `λ̂` is close to `λ`, **the ratio `z_i/(d_j − λ̂)` can be very far from the exact one**. As a consequence, the computed eigenvector is very far from the true one and **the resulting eigenvector matrix is far from being orthogonal**."
   - 原文（两条解法）：(i) Sorensen–Tang 用**扩展精度**算 `d_j − λ̂`；(ii) **Gu–Eisenstat 用 Löwner 定理**："they consider that the computed eigenvalues are the exact eigenvalues of a **new** rank-one update, leading to an inverse eigenvalue problem whose solution is easy to obtain … implemented portably on IEEE machines … **using only working precision arithmetic throughout**"。LAPACK 用 (ii)。

4. **实证：不经 deflation 的 D&C 确实会在近简并处丢正交性，deflation 一开就好。** Arbenz 的 ETH 讲义第 5 章给了可直接复现的 4×4 例子：用 `x = (λI−D)⁻¹v/‖·‖` 构造时
   ```
   ‖QᵀQ − I₄‖ 的非对角元达 4.4e-3 / 1.8e-3 / 5.5e-3 量级
   ```
   并注明 "Orthogonality is lost **only** with respect to the vectors corresponding to the eigenvalues close to 2"，随后给出"deflation 后表 5.2 恢复"的对照实验 — <https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf>（ETH《Lecture Notes on Solving Large Scale Eigenvalue Problems》第 5–6 章）

5. **理论分析文献**（本轮**未取到全文**，仅题录，见 §8）：Sorensen & Tang, *On the orthogonality of eigenvectors computed by divide-and-conquer techniques*, SIAM J. Numer. Anal. 28(6), 1991（Arbenz 讲义参考文献 [8] 明确列出）；Barlow, *Error Analysis of Update Methods for the Symmetric Eigenvalue Problem*, SIAM J. Matrix Anal. Appl. 14(2), 1993（题录与摘要片段见 <https://epubs.siam.org/doi/10.1137/0614042>，摘要称"the method is shown to be stable…"）。

> **⇒ 回答"为什么对谱间隔免疫"**：因为 D&C **从不在近简并处做除法**。近简并被 deflation 判据**识别并移出**（移走的动作是 `O(u)` 精度的正交相似，`e_i` 的近正交性是恒等式）；剩下的部分由**显式 Givens 乘积**与**只依赖"计算出的特征值集合"的 Löwner 定标**给出特征向量。整条链路里没有 `1/gap`。反迭代类恰恰相反：它的每一步都在放大 `1/(d_j−λ)`，`gap→0` 时必然失控。**这与用户实测"D&C 正交性占用率恒 0.099~0.103、与谱间隔无关"完全吻合。**

### 2.3 Jacobi 的正交性为什么特别好？代价？

- **结构性原因**：每步 `A ← GᵀAG`，`G` 是 `2×2` 正交阵。累积矩阵 `V = G₁G₂⋯G_m` 是**正交阵的乘积**，与 QR/D&C 同理：**正交性是构造出来的，不是算出来的**。
- **额外的相对精度加成**：Demmel–Veselić 1992 证明 Jacobi（配适当停机）对小特征值给**一致更好的相对精度**，且特征向量**比以往认为的更准**（原文摘要 + Thm 2.5/Cor 2.6）。对判据①的"`1e-4 + 1e-4|λ|`"形式有独特价值。
- **代价**：(i) `~n²/2` 次旋转、串行 `O(n³)`；(ii) 每次旋转访存稀疏（一度被认为不适合大矩阵）；(iii) Demmel–Veselić 的最优性带"基于大量数值测试的假设"这一限定。
- **对本题的正向因素**：批量 Jacobi 天然适合 `batch=64`（cuSOLVER 的 `syevj` 系列即 Jacobi 批处理；见工作区缓存 `cusolver.txt`）；Demmel–Luo–Schneider–Wang（arXiv:2506.03466, 2025/2026 修订）正在重新评估 Jacobi 的算术/通信复杂度，说明该路线仍有工程活力 — <https://arxiv.org/abs/2506.03466>（只读了摘要与前几页，**未通读**）。

### 2.4 二分+反迭代为什么近简并时不行？有没有例外（MGS 补救）？

- **为什么不行**：`(A−σI)v = b` 在 `σ` 接近两个特征值时，解向量由**两个几乎相同的方向**混合；舍入误差把"混合系数"完全打乱。Dhillon 1998 的核心贡献就是给出**这不是数值巧合而是结构性失败**，并指出 LAPACK/EISPACK 的"三有效数字内就 reorthogonalize"的补丁**会失效**（原文摘要："Such reorthogonalization can have unexpected consequences … the implementations in EISPACK and LAPACK may fail. We illustrate with both theoretical and empirical failures."）— <https://www.cs.utexas.edu/~inderjit/public_papers/invit_fail.pdf>
- **例外/补救**：
  - **MGS 补救的代价**：把 `O(n)` 每向量的成本变成 `O(n·k)`（`k` 为已算向量数），最坏 `O(n²)`/向量 ⇒ 总 `O(n³)`，且**正交性只到 `κ(V)u` 级**（见 §1.3(c) 的 GS 常数）。用户实测"补做全量 MGS 只到 6.73e4"（相对 1e-4 阈值），与"GS 的界是 `c·u·κ²` 或 `c·u·κ`"完全一致 —— **`κ` 在近简并簇里爆炸，GS 救不回来**。
  - **真正的例外是"换表示"**：MRRR 把 `T` 换成 `LDLᵀ`（RRR），用 twisted factorization 得到**保证良好的起始向量**，从而 `|sin∠| = O(nε/relgap)`；但**前提仍是 `relgap` 够大**。所以对题面的 `tol=1e-4`，MRRR 也救不回来。
  - **Ogita–Aishima 2019 的 cluster 策略**是第三条路（见 §3），它显式使用 Davis–Kahan 子空间版，把"簇内"当子空间处理。

### 2.5 有没有"fp32 下达到 `‖VᵀV−I‖≤1e-4` 的充分条件表"？

**没有。** 本轮检索（含 `exa`/`bing` 多引擎、LAPACK LAWN 全系列、Dhillon/Parlett/Vömel 全部可得 PDF、Templates 全书在线版、ETH 讲义、Giraud CERFACS 报告）**未发现任何文献给出以"fp32 + `‖·‖_F ≤ 1e-4`"为目标的充分条件表**。文献里的表都是：
- 以 `nε` 为单位的**实测常数表**（DMPV 2008 Table 6.1）；
- 或"`relgap > tol`（`tol` 取 `10⁻³`）⇒ `O(nε)`"的**定性**判据（Dhillon–Parlett 2004；Willems–Lang–Vömel LAWN 166）。

本文件 §7 的 12 格表是**用这些常数 + 题面阈值现算出来的**，不是抄来的。

---

## §3 Q3 — 混合/精修能否把 fp32 拉到"可保证"

### ① 有没有"只对关键几段用额外精度"的算法？哪几段关键？

有，而且文献明确点名了**关键段**：

1. **`d_j − λ̂` 的相减**（D&C 的 secular equation 求根后的特征向量构造）。Sorensen–Tang 的方案就是"用扩展精度算 `d_j − λ̂_i`"；Tisseur–Dongarra 对此的评价是"hard to implement portably"，LAPACK 最终选了 Gu–Eisenstat 的 Löwner 定标（**纯工作精度**）— <https://netlib.org/utk/people/JackDongarra/PAPERS/104_1999_a-parallel-divide-and-conquer-algorithm.pdf>
2. **残差/内积的累加**：Dhillon–Parlett 2004 原文："**In general we see no possibility for reducing the residuals without using higher precision arithmetic in parts of the computation.**" — <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>
3. **正交化步骤**：Bujanović–Kressner–Schröder 2022 的 Newton 型 Schur 精修每步需要"一次三角矩阵方程求解 + 一次**近似正交化**"，并讨论三种正交化（QR / 极分解 / Newton–Schulz）的取舍 — <https://arxiv.org/abs/2203.10879>
4. **`XᵀAX` 与 `XᵀX` 的累加**：Ogita–Aishima 的精修里 `S = XᵀAX`（对角化度量）与 `R = I − XᵀX`（正交性度量）都必须用**高精度内积**才能体现二阶收敛 — <https://link.springer.com/article/10.1007/s13160-019-00348-4>

### ② 迭代精修对 `λ`/`V` 的收敛性与最终精度

**Ogita–Aishima 2018/2019（对称特征分解精修）**：
- **Thm 1（[17] 转载，本文件读到原文）**：设 `X = X̂(I+E)`、`X̃ = X(I+Ẽ)`，若
  ```
  ‖E‖ < min( min_{i≠j}|λ_i−λ_j| / (10 n ‖A‖),  1/100 )
  ```
  则 `‖Ẽ‖ < (5/7)‖E‖`，且
  ```
  limsup ‖Ẽ‖/‖E‖² ≤ 6 n ‖A‖ / min_{i≠j}|λ_i−λ_j|
  ```
  出处：Ogita & Aishima, *Iterative refinement for symmetric eigenvalue decomposition II: clustered eigenvalues*, JJIAM 36:435–459, 2019, §2 Thm 1 — <https://link.springer.com/article/10.1007/s13160-019-00348-4>
- **这是"二次收敛"的精确含义**：收缩因子 `5/7`，渐近常数 `6n‖A‖/gap`。
- **对 fp32 + 题面 gap 的直接后果（本文件自行代入）**：`gap = 1e-4‖A‖`、`n=256` ⇒ 收敛前提要求
  ```
  ‖E‖ < 1e-4/(10·256) = 3.9e-8   <   u_fp32 = 1.19e-7
  ```
  **⇒ 前提在 fp32 下不可能满足。** 即使是 fp64（`u=1.11e-16`）也只剩 `3.9e-8/1.11e-16 ≈ 3.5e8` 倍余量，但**收敛后的极限精度** `‖Ẽ‖ ≈ (6n‖A‖/gap)·‖E‖²`：以 `‖E‖=u_fp32` 计，`6·256/1e-4 · (1.19e-7)² = 1.54e7·1.42e-14 = 2.2e-7` —— **仍大于 1e-4？不，2.2e-7 < 1e-4，但注意这只是 `‖Ẽ‖`（相对特征向量矩阵误差）的一步估计**。要点是：**前提不成立时无保证**，实测可能更好也可能更差。
- **Ogita–Aishima 2019 §5.1 给出的失败实例（原文表格，本文件读到）**：3×3、`ε = 2⁻¹⁰`，`λ₂,λ₃` 近重。用 `eig` 的 `X⁽⁰⁾`：
  - `R⁽⁰⁾ = I − (X⁽⁰⁾)ᵀX⁽⁰⁾` 非对角元 `~1.3e-16`；
  - 一次（实数算术）迭代后 `R⁽¹⁾` 非对角 `~9.1e-33 / 2.6e-32`；
  - 二次迭代后 `R⁽²⁾` 出现 **`−2.2e-3`**（对应 `λ₂,λ₃` 的位置）—— **正交性被打破**，同时 `S⁽²⁾` 的对角化停滞。
  - 原文解释："In the second iteration … `‖E‖ ≈ 4.69e-? > 1/100`，i.e., the assumption (3) in Theorem 1 is not satisfied. As a result, **the orthogonality of `X⁽²⁾` corresponding to `λ₂` and `λ₃` is badly broken**."
  - **⇒ 这就是"精修能修对角性、不能自动修正交性"的实证。** 正交性与对角性必须**分开**精修（原文的 `(24)/(25)` 两种更新选择）。
- **Bujanović–Kressner–Schröder 2022（Schur 版）**：Newton 型，**局部二次收敛**（Thm 5，要求特征值两两互异），mixed low-high precision 下每步只需 **4 次高精度矩阵乘**；double→quadruple 通常 3–5 次迭代，把四倍精度 Schur 的时间降 10–20 倍 — <https://arxiv.org/abs/2203.10879>
  - **注意其前提**："for matrices with **mutually distinct** eigenvalues" —— 与本题的 `gap→0` 情形正面冲突。

### ③ 补偿求和把 `n·u` 降到多少？

**Ogita–Rump–Oishi 2005（Accurate Sum and Dot Product, SISC 26(6):1955–1988）**：
- **求和**（Algorithm 4.4，基于 TwoSum 的无误差变换）：误差界
  ```
  |res − s| ≤ ε|s| + γ_{n−1}·Σ|p_i|        （原文 (4.8)）
  ```
  原文 Remark 1："the quality of the result `res` is **as if computed in doubled working precision** and rounded to working precision."
- **点积**（Algorithm 5.1）：`|res − xᵀy| ≤ (ε + 3γ_{2n−1}²)|xᵀy| + γ_{4n}^K |x|ᵀ|y|`（Thm 5.2），即**同样"等价于 2 倍工作精度"**；成本 `31n−7` flops（`K=2`，纯 TwoSum/TwoProduct），用 FMA 版 `TwoProduct` 降到 `8n−3` flops。
- 出处：<https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf>（已 `pdftotext` 读 Thm 5.2 / (4.8) / Remark 1）

**⇒ 回答"降到 `O(u)` 还是 `O(u²)`"**：
- **相对误差的"首项"仍是 `u`**（因为结果最后要舍入成一个浮点数，`ε|s|` 项不可去除，原文 Remark 1 明确说了"cannot expect better than `eps|s|`"）；
- **但 `Σ|p_i|` 前的系数从 `γ_n = nu` 变成 `γ_{n−1}² ≈ (nε)²`（求和）或 `γ_{2n−1}²`（点积）** —— 即**误差的"爆炸项"从 `O(nu)` 掉到 `O((nu)²)`**。
- **对判据②的意义**：若把 `VᵀV` 的每个内积用 Dot2 算，则"求和放大因子"从 `n·u` 变成 `(nu)²`；但 `V` 本身的**列误差**没有改善（Dot2 只改"把乘积加起来"这一步）。所以 **Dot2 能让"测量正交性"变准，不能让"正交性"变好**。这是一个容易踩的坑，应写进设计约束。

### ④ 有没有"fp32 算 + fp64 精修"的实测数据？

- **直接对口的实测**：本轮**没有**找到"fp32 初值 + fp64 精修、报告 `‖VᵀV−I‖`"的公开实验数据。
- **最接近的**：
  - Ogita–Aishima 2019 的 R/S 矩阵序列（用"实数算术"模拟高精度，`ε=2⁻¹⁰` 模拟低精度），显示 **`R` 从 `1e-16` → `1e-32` → 崩溃到 `2.2e-3`**（簇内）。这是"低精度初值 + 更高精度精修"的最直接公开数据，但**是模拟的、且规模仅 3×3**。
  - Bujanović et al. 2022 的 double→quadruple 实验（3–5 次迭代，加速 10–20×），但报告的是**时间**与收敛，不是 `‖VᵀV−I‖`。
- **⇒ 结论**：这一格是**文献空白**，只能靠自测（§8 记录）。

---

## §4 Q4 — 判据②的可行性边界：`gap` 要多大

### ① 有没有"`gap ≥ c·u` 或 `gap ≥ c·√u` 才能保证正交性到某精度"的定量结论？`c` 多少？

**有的，而且是绝对间隔形式（不是 `√u`）：**

```
若 gap(μ) ≥ tol·(λ_max − λ_min)  且  ‖r‖ ≤ nε(λ_max − λ_min)
则 |sin∠(v,z)| ≤ nε/tol
```

- **`tol` 的建议值：`10⁻³`**（原文 "say `10⁻³`"，Dhillon–Parlett 2004 §2；Willems–Lang–Vömel LAWN 166 同样取 "for example `10⁻³`"）。
- **门槛的准确形状是 `gap ≳ tol·‖A‖`，即 `c = tol` 是"相对谱宽的比例"，不是 `√u`。** 文献中**没有** `gap ≥ c√u` 这种形式（`√u` 只在"Newton 型迭代的二次收敛域"里以 `√u` 出现，不是正交性门槛）。
- **换成 `u` 的语言（用 `‖r‖ ≤ nε‖A‖`）**：要 `|sin∠| ≤ 1e-4`，需 `n·u/tol ≤ 1e-4`，即
  ```
  tol ≥ n·u/1e-4
  ```
  fp32：`n=64 → 0.076`；`n=256 → 0.305`；`n=512 → 0.61`。
  **⇒ 只要走"残差 ⇒ 角度"路线，fp32 下要求 `gap ≳ 0.08~0.6 ‖A‖`**，这比题面保证的 `1e-4‖A‖` 大 **3~4 个数量级**。
- **换成 `relgap` 语言（MRRR 路线）**：`|sin∠| ≤ K n ε/relgap`，要 `≤1e-4` 需 `relgap ≥ K n u/1e-4`，fp32 n=256、K≈1 ⇒ `relgap ≥ 0.3`。**⇒ MRRR 在 fp32 下要 `relgap ≳ 0.3` 才能给 1e-4 的正交性保证**（远严于其 O(nε) 定理的 `relgap > 1/n = 3.9e-3` 门槛）。

> **这是本题最重要的定量结论**：**任何"逐向量 + 残差/gap"的路线，在 fp32 + `gap=1e-4‖A‖` 下给不出判据②的任何非平凡保证。** 只有"显式正交变换乘积"路线能给出（且只在实测意义下，见 §6 的边界）。

### ② `gap_rel = 1e-4`（题面保证）对应的可行算法集

`gap = 1e-4‖A‖` ⇒ 若 `|λ| ~ ‖A‖` 则 `relgap ~ 1e-4`。

| 算法 | 可行性 | 依据 |
|---|---|---|
| QR/QL（Givens 累积） | **可行**（结构性，与 gap 无关） | Dhillon–Parlett 2004 "however close some of the eigenvalues may be"；DMPV 2008 实测 0.46nε |
| Jacobi | **可行** | 同上 + Demmel–Veselić 1992 |
| D&C | **可行** | §2.2（deflation + Löwner） |
| 二分+反迭代 | **不可行** | Dhillon 1998；DMPV 2008（"not guaranteed to be reliable"） |
| MRRR | **不可行**（`relgap = 1e-4 < tol=1e-3`，且远小于 fp32 所需的 0.3） | Dhillon–Parlett 2004；LAWN 166 |
| 精修外挂 | **前提不成立**（`‖E‖ < 3.9e-8 < u`） | Ogita–Aishima 2019 Thm 1 |

### ③ 重特征值（gap=0）能否做到 `‖VᵀV−I‖ ≤ 1e-4`？靠什么？

**能，但只能靠"不构造个别特征向量"的路线。**

- **结构性可行**：
  - **D&C**：deflation 把重根直接变成 `e_i`（正交是恒等式），且"if there are equal `d_i`'s, then the eigenvector basis can be **rotated** in order to zero out the components of `z`"（Tisseur–Dongarra §2 引 Dongarra–Sorensen）—— **重根处 D&C 反而最简单**。
  - **Jacobi**：重根子空间在正交相似下被保持，累积 `V` 仍是正交乘积。
  - **QR**：`Z` 是旋转乘积，重根不影响正交性（但**个别特征向量**不确定，这正是 Dhillon–Parlett 说的"acceptable because they are orthogonal … but they are not always accurate"）。
- **结构性不可行**：任何"先定 `λ` 再解 `(A−λI)v=0`"的路线 —— 重根时解空间是 `k` 维，任何两个解都可能不正交，**必须**在解空间内做正交化，而正交化的精度又是 `κ u` 级（§1.3(c)）。
- **补救**：**簇内整块子空间 + 簇间逐向量**（见 ④）。

### ④ 有没有"簇内子空间算法 + 簇间逐向量算法"的混合策略文献？

**有，而且正是 Ogita–Aishima 2019 的核心贡献。**

原文的算法框架（§1 与 §5.2，已读）：
1. 用 Davis–Kahan **子空间**版说明"簇对应的子空间不敏感"：`|sinθ(X_J,Z_J)| ≤ ‖A Z_J − Z_J(Z_JᵀA Z_J)‖/Gap`，其中 `Gap` 是**簇外**间隔；
2. 先对**整个近似特征向量矩阵**跑一次 RefSyEv（改进子空间）；
3. **按簇把问题拆成子问题**，每个子问题用**对角位移扩大间隔**，再在子问题内算特征向量（这一步把"簇内 gap"人为放大）；
4. 用子问题的结果精修全局特征向量。

- 出处：<https://link.springer.com/article/10.1007/s13160-019-00348-4>（§1 末尾、§5.2）；原文并指出该策略"similar to the classical shift-invert technique … the MRRR algorithm also employs a shift strategy to increase relative gaps"
- **同一思想在子空间表述下的规范出处**：Bai & Li, Templates 2000 §4.4.4 —— "for the clustered eigenvalues, we should instead **compute the entire eigenspace**"，并给 `‖sinΘ(X,X̃)‖_F ≤ ‖R‖_F/δ` — <https://netlib.org/utk/people/JackDongarra/etemplates/node153.html>
- **另一个同族策略**：Dhillon–Parlett–Vömel 的 "**glued matrices**"（把簇 glue 起来整体处理），题录见 SIAM J. Matrix Anal. Appl. 27(2), 2006；本轮只读了同组论文的摘要 — <https://www.cs.utexas.edu/~inderjit/public_papers/glued_mrr.pdf>（**未通读**）

> **对本题的实践含义**：若 kernel 里出现"必然成簇"的结构（例如构造性测试矩阵、或 `n` 很大时的谱聚集），**簇内必须整块处理**（子空间级），不能逐向量。这正是"D&C 天然免疫"的另一种说法：D&C 的 deflation 就是在做"整块识别 + 整块移出"。

---

## §5 Q5 — 以正交性为设计目标的算法

### ① 有没有以正交性为"第一目标"的算法？

**有，但要分清"第一目标"与"副产品"：**

1. **MRRR 是显式以正交性为目标的。** Dhillon–Parlett 2004 的摘要第一句就是："all the eigenvectors computed by the algorithm come out **numerically orthogonal to each other without making use of any reorthogonalization process**"；LAWN 166 亦称 MRRR "computes `k` **numerically orthogonal** eigenvectors"。**但它的正交性保证被 `relgap` 绑死**（§4①）。— <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>、<https://www.netlib.org/lapack/lawnspdf/lawn166.pdf>
2. **"精度 ⇒ 正交性"路线**（Dhillon–Parlett §2 式 (2)）：`|cos∠(y,z)| ≤ 2nε` 只要两个向量各自准到 `nε`。这条把"正交性"化归为"精度"，但**受 gap 限制**（`sin∠ ≤ nε/tol`）。
3. **正交化子程序**（CGS2 / 极分解 / Newton–Schulz）：把"给一组近似正交的向量，输出严格正交的一组"作为独立问题。这是**唯一能把"已有 `V` 拉回正交"的手段**，常数见 ②。
4. **D&C / QR / Jacobi 的正交性是"构造副产品"，不是设计目标**——但恰恰是**最可靠**的那一类。这一点值得在报告里强调：**以正交性为"显式目标"的算法（MRRR）反而在 gap 小时最脆弱；把正交性做成"构造副产品"的算法（D&C/QR/Jacobi）反而免疫。**

### ② CGS2 / 极分解 / Newton–Schulz 的正交性保证常数

**（a）CGS2（两次 Classical Gram–Schmidt）—— 用户提到的 Giraud 结果，需校正**
- **CGS（一遍）**：Thm 1，`c₂uκ²(A) < 1` 时
  ```
  ‖I − Q̄ᵀQ̄‖ ≤ c₃uκ²(A)/(1 − c₂uκ²(A)),   c₃(m,n) = O(mn²)
  ```
- **CGS2（两遍）**：Thm 2，`c₄uκ(A) < 1` 时
  ```
  ‖I − Q̄ᵀQ̄‖ ≤ c₅u,   c₄ = O(m²n³), c₅ = O(mn^{3/2})
  ```
  原文："two steps are enough for preserving the orthogonality of computed vectors close to the machine precision level."
- 出处：Giraud–Langou–Rozložník–van den Eshof, CERFACS TR-PA-04-77 (2004)，(2.14) 与 (3.15) — <https://www.cerfacs.fr/algor/reports/2004/TR_PA_04_77.pdf>
- **⇒ 校正用户表述**：`O(εκ²)<1` 是 **CGS（一遍）** 的条件；**CGS2 只需 `O(εκ)<1`，且界 `c₅u` 与 `κ` 无关**。这是 CGS2 的核心价值。**但**：`c₅ = O(mn^{3/2})` 的常数极大，形式上 `c₄uκ<1` 在 fp32 下几乎不可能被"理论"满足（`c₄ = O(m²n³)` 已经天文数字）；实践上 CGS2 在 `κ` 中等时确实工作良好（原文 Table 2 的实测）。
- **对本题**：若 `V` 已接近正交（`κ(V) ≈ 1`），CGS2 能把 `‖I−VᵀV‖` 压到 `c₅u`；但**若 `V` 已经因近简并而 `κ` 爆炸，CGS2 救不回来**（这正是用户实测"MGS 只到 6.73e4"的原因模式）。

**（b）极分解 / Newton–Schulz**
- Nakatsukasa & Higham, *Backward Stability of Iterations for Computing the Polar Decomposition*, SIAM J. Matrix Anal. Appl. 33(2), 2012。核心结果（Thm 4.2）：一般迭代 `X_{k+1}=f_k(X_k)` 要 **backward stable**，需两个条件：
  (a) 每步以 **mixed backward–forward stable** 方式计算（存在 `X_k` 使 `X̂_{k+1} = f_k(X_k) + ΔX_{k+1}`，`‖ΔX_{k+1}‖ ≤ ε‖X̂_{k+1}‖` 且 `X_k = X̂_k + ΔX_k`，`‖ΔX_k‖ ≤ ε‖X_k‖`）；
  (b) 映射 `f` **不得显著缩小任何奇异值相对于最大奇异值的比例**。
  在该框架下：**QDWH（动态加权 Halley）用 Householder QR + 列主元（再加行主元或行排序）时 backward stable**；**scaled Newton backward stable**；**Newton–Schulz 只是有条件稳定（only conditionally stable）**。
  — <https://eprints.maths.manchester.ac.uk/1839/1/SML000460%281%29.pdf>
- **原文的常数**：该文以 `ε` 记号给条件，**未给出形如 "`‖ŨᵀŨ−I‖ ≤ c·n·u`" 的显式常数表**（原文无常数，只有条件 (4.10)/(4.11) 与 "`d` of order 1"）。
- **对本题**：**极分解可以作为"最后一公里"的正交化**（`V ← UV`），前提是 `V` 的条件数不失控；且 `Newton–Schulz` 在 fp32 下**不能**保证（原文明确"only conditionally stable"）。

### ③ 正交化对残差的影响（定量）

- **无成本的部分**：若 `V ← V·(VᵀV)^{-1/2}`（极分解），则新的 `Ṽ` 与 `V` 张成同个子空间，**子空间残差不变**，但**个别特征值残差会变**（因为列被混合）。
- **文献中的显式权衡**：Bujanović et al. 2022 §2.2 明确列出"正交化步骤需要同时满足两个目标：改善正交性 + 不破坏残差"，并给了三种正交化方式（QR / 极分解 / Newton–Schulz）的取舍 — <https://arxiv.org/abs/2203.10879>
- **Ogita–Aishima 2019 的 `(24)/(25)` 选择**是更直接的证据：他们必须在"改进对角性"与"改进正交性"之间**按簇选择更新式**，并且**证明了**选错会打破正交性（`R⁽²⁾` 出现 `−2.2e-3`） — <https://link.springer.com/article/10.1007/s13160-019-00348-4>
- **定量结论（由 Davis–Kahan 推出，本文件推导）**：把 `V` 换成 `Ṽ = V·W`（`W` 正交）后，`‖A Ṽ − Ṽ Λ̂‖_F ≤ ‖AV − VΛ̂‖_F + ‖V‖·‖Λ̂W − WΛ̂‖_F`。**若 `Λ̂` 有重根/近重根，`W` 可以在特征子空间内任意旋转而不改变残差；若 `Λ̂` 分辨良好，正交化会引入 `‖[Λ̂,W]‖` 量级的残差。**
  ⇒ **正交化的"残差代价"正比于 `Λ̂` 的内部耦合，即正比于 `1/gap`。** 这解释了为什么"事后正交化"在近简并时既救不了正交性、又毁残差。

---

## §6 三条判据 × 六种算法 的「可保证 / 不可保证」矩阵

**说明**
- 表中"**保证**"= 有文献定理或结构性论证，且把**已发表的最坏情况常数**代入 fp32、题面 `gap` 后仍满足阈值。
- "**实测**"= 文献有实测常数但**不能**从最坏情况界推出（需要经验假设）。
- "**不能**"= 结构性失败（有反例文献）。
- DMPV 2008 的常数是 **fp64 实测**（以 `nε` 为单位）；本表按"常数与 `ε` 成比例"外推到 fp32 —— **这是一个假设，见 §8**。
- 判据②的预算换算：`1e-4/√(n(n−1))`，n=256 时 `3.9e-7 = 3.3u`。

| | **① `|Δλ| ≤ 1e-4+1e-4|λ|`** | **② `‖VᵀV−I‖_F ≤ 1e-4`** | **③ `‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`** |
|---|---|---|---|
| **QR/QL**（Householder + 隐式 QL，Givens 累积） | **保证**（Weyl + backward stable；实测常数 0.30nε ⟹ n=512 时 1.8e-5，**5.5× 余量**）〔S: DMPV'08；Demmel–Veselić'92〕 | **实测（不可证）**（结构性：旋转乘积，与 gap 无关；实测 0.46nε，单对口径 n=512 时 2.8e-5 < 1e-4 ✓；但 `‖·‖_F` 最坏折算 `√(n(n−1))×2.8e-5 = 1.4e-2` ≫ 1e-4 ⇒ **最坏界在 n≳50 即失效**）〔S: Dhillon–Parlett'04 "however close"；DMPV'08 Table 6.1〕 | **保证**（`c_res=0.30`，n=512 时占预算 0.183，5.5× 余量）〔S: DMPV'08；Templates 式(4.52/53)〕 |
| **Jacobi**（双边，循环/阈值） | **保证**（且**额外给 HRA**，小 `|λ|` 有相对精度，正对判据①的 `1e-4|λ|` 项）〔S: Demmel–Veselić'92 摘要+Thm2.3/2.5，带"基于大量数值测试的假设"限定〕 | **实测**（结构性：`GᵀAG`，`c²+s²=1+O(u)`；旋转数 `~n²/2` 但误差强相关）〔S: 同上；DMPV'08 结论 §7 "QR and DC are the most accurate"（Jacobi 未在其测试集内，*原文无 Jacobi 常数*）〕 | **保证/实测**（`c_res` 与 Jacobi 的停机准则绑定，**DMPV 未测 Jacobi，原文无常数**） |
| **Cuppen D&C**（deflation + Löwner 定标） | **保证**（实测常数 **0.13nε**，三者最小；n=512 时 7.9e-6，**12× 余量**）〔S: DMPV'08 Table 6.1；Tisseur–Dongarra'99 式(2.5)〕 | **实测（不可证，但最优）**（结构性：deflation 后 `‖E‖₂≤cu` + Givens 乘积 `G` + `e_i` 恒等正交；实测 **0.19nε**，与 gap **无关**；单对口径 n=512 时 1.16e-5 ✓，但 F 最坏折算 `√(n(n−1))×1.16e-5 = 5.9e-3` ≫ 1e-4 ⇒ 最坏界在 `n≈64` 后失效）〔S: Tisseur–Dongarra'99 §2/§3.3；Arbenz 讲义 §5（deflation 前后对照实验）；DMPV'08〕 | **保证**（`c_res=0.13` 最小；n=512 时占预算 0.079，13× 余量）〔S: DMPV'08〕 |
| **二分 + 反迭代**（STEVX 类） | **不能**（实测最坏 440nε ⟹ n=256 时 1.3e-2，超 130×；且"not guaranteed to be reliable"）〔S: DMPV'08；Dhillon'98〕 | **不能**（有理论 + 实证反例：`z_i/(d_j−λ)` 在 `d_j≈λ` 时失效；reorthogonalize 补丁也失效）〔S: Dhillon'98；Tisseur–Dongarra'99 §3.3；Arbenz 讲义 §5 数值例 `4.4e-3`〕 | **能**（残差可以很小 —— **这正是陷阱**：残差小 ⇏ 正交）〔S: Dhillon–Parlett'04 Thm 1 的反面〕 |
| **MRRR**（LDLᵀ RRR + twisted） | **条件不能**（最坏 80nε ⟹ n=256 时 2.4e-3，超 24×）〔S: DMPV'08〕 | **仅在 `relgap > 10⁻³` 时保证**；题面 `gap=1e-4‖A‖` 给 `relgap≈1e-4`，**前提不成立**；fp32 要 `relgap≳0.3` 才能给 1e-4 保证〔S: Dhillon–Parlett'04 Thm 15；LAWN 166 式(2.5)〕 | **条件不能**（同上；最坏 80nε） |
| **迭代精修 / 混合精度（外挂层）** | **能**（`λ` 与 `XᵀAX` 对角性可推到 `u²` 级：`R`/`S` 从 `1e-16→1e-32`）〔S: Ogita–Aishima'19 §5.1〕 | **不能自动**（会**打破**正交性：`R⁽²⁾` 出现 `−2.2e-3`；且收敛前提 `‖E‖<gap/(10n‖A‖)=3.9e-8 < u_fp32`，**前提不成立**）〔S: Ogita–Aishima'19 Thm 1 + §5.1；Bujanović'22 要求"特征值互异"〕 | **能/部分**（残差可改善，但正交化会以 `‖[Λ̂,W]‖ ~ 1/gap` 的代价回灌残差）〔S: Bujanović'22 §2.2；§5③ 的推导〕 |

**矩阵的读法（一句话）**：
- **② 是真正的分水岭**：`{QR/QL, Jacobi, D&C}` 过，`{二分+反迭代, MRRR, 纯精修}` 不过。
- **① 的分水岭在"残差常数"**：`c_res ≤ 1e-4/(n·u)`（n=256 时 3.3；n=512 时 1.6）⇒ 只有 QR(0.30)/DC(0.13) 达标，MRRR(80)/BI(440) 不达标。
- **③ 是最容易的**：只要 `c_res ≲ 1` 就过。

---

## §7 给定 `gap ≥ 1e-4‖A‖` 的 12 格：每格该用哪个算法才能"三条全过"

**格子的定义**：`3 判据 × 4 个谱间隙档`。每格给"能保证该判据的算法"，最后一行给"三条全过"的组合。
四档：**(A)** `gap ≥ 1e-2‖A‖`（宽松）；**(B)** `gap ≥ 1e-3‖A‖`；**(C)** `gap ≥ 1e-4‖A‖`（**题面最坏**）；**(D)** `gap = 0`（重根）。

| | (A) `gap≥1e-2‖A‖` | (B) `gap≥1e-3‖A‖` | (C) `gap≥1e-4‖A‖` **题面** | (D) `gap=0` 重根 |
|---|---|---|---|---|
| **① 特征值** | QR / Jacobi / D&C / **MRRR** / **BI** 全部可用（`tol=1e-2` 时 `n·u/tol` 都很小） | QR / Jacobi / D&C / MRRR（BI 已临界） | **只用 QR / Jacobi / D&C**（`c_res ≤ 3.3`；MRRR 80、BI 440 均超预算） | **QR / Jacobi / D&C**（重根对 Weyl 无影响；不准的只是"个别特征向量"） |
| **② 正交性** | QR / Jacobi / D&C；**MRRR 勉强**（`relgap≈1e-2 > 1e-3` 满足 Dhillon–Parlett 前提，但 fp32 要 `relgap≳0.3` 才能保证 1e-4，**仍不达标**） | QR / Jacobi / D&C；MRRR 前提已不满足 | **只用 QR / Jacobi / D&C**（且仅"实测保证"，最坏情况界折算 `n≳50` 就超） | **只用 QR / Jacobi / D&C**（D&C 最优：deflation 把重根变成 `e_i`，正交是恒等式） |
| **③ 残差** | QR / Jacobi / D&C / MRRR（勉强）；BI 临界 | QR / Jacobi / D&C | **只用 QR / Jacobi / D&C**（`c_res` 须 ≲1） | **QR / Jacobi / D&C**（重根不恶化残差） |
| **⇒ 三条全过** | **QR / Jacobi / D&C 任一** | **QR / Jacobi / D&C 任一** | **D&C（首选）或 QR/QL（次选）；Jacobi 需自测确认残差常数** | **D&C（首选，deflation 天然处理重根）；QR/Jacobi 亦可** |

**为什么 (C) 列只留这三个 —— 三条独立的量化理由**
1. **① 的预算**：`p(n) ≤ 1e-4/(n·u)` = 3.3（n=256）/ 1.6（n=512）。只有 `c_res ∈ {0.13, 0.30}` 的算法过。
2. **② 的预算**：每对非对角元 ≤ `1e-4/√(n(n−1))` = `3.3u`（n=256）/ `1.6u`（n=512）。**任何走"残差⇒角度"路线的算法在此彻底失效**（`n·u/tol = 0.305`），只有"正交变换乘积"路线的"实测常数"（每对 `~0.19u~0.46u`）过。
3. **③ 的预算**：`c_res·n·u ≤ 1e-4`（折算后），`c_res ≲ 1` 即可。这一条不构成筛选力。

**给 kernel 实现的三条硬约束（由上面的分析直接推出）**
1. **`V` 只允许由正交变换累积得到**（Givens 乘积 / Householder 乘积 / Jacobi 旋转乘积）。**任何形如 `v ← (D−λ)⁻¹z` 再归一化的构造都禁止**（`1/(d_j−λ)` 是 gap 敏感的放大器）。
2. **禁止用 Gram–Schmidt 作为"主"正交化手段**；若必须事后补救，用 **CGS2**（界 `c₅u`，与 `κ` 无关）而**不是** MGS/CGS，且必须在 `κ(V)` 受控时使用。
3. **禁止把"精修"当正交性修复手段**：精修修对角性（`XᵀAX`），**不修**正交性；在近简并簇上精修会**主动破坏**正交性（Ogita–Aishima 2019 §5.1 的 `−2.2e-3`）。若要用，必须按"簇内子空间 + 簇间逐向量"分区处理。

---

## §8 未证实 / 查不到清单（诚实边界）

**A. 论文/原文未取到（只到题录或摘要，文中未引其定理内容）**
1. **Barlow, *On the Orthogonality of Eigenvectors Computed by Divide-and-Conquer Techniques*, SIAM J. Numer. Anal. 26(2), 1989**（DOI 10.1137/0728087）。SIAM 页面 403；Rice CRPC 扫描件 `CRPC-TR90055.PDF` 三次下载均只得 196 字节（网关返回空）。**⇒ 未读到原文，本文未引用其定理。**
2. **Sorensen & Tang, *On the orthogonality of eigenvectors computed by divide-and-conquer techniques*, SIAM J. Numer. Anal. 28(6), 1991**。经 Arbenz 讲义参考文献 [8] 与 Tisseur–Dongarra §3.3 转引，**未读原文**。
3. **Barlow, *Error Analysis of Update Methods for the Symmetric Eigenvalue Problem*, SIMAX 14(2), 1993**（DOI 10.1137/0614042）。只拿到 exa 的摘要片段。
4. **Kahan, *Accurate eigenvalues of a symmetric tridiagonal matrix*, Stanford CS-TR-66-41 (1966)**。`http`/`https` 两次请求：一次 502、一次 curl 无输出。**⇒ 未读原文，本文不给 Kahan 定理的任何具体陈述**（只在 §1.1(4) 通过 Templates 2000 的转引提到"HRA 算法族"）。
5. **Hoffman & Wielandt, Duke Math. J. 20 (1953)**。未取原文；§1.1(3) 的陈述标为"标准事实"，并给了可核实的替代（Templates 式 4.52/53）。
6. **Barlow & Demmel, sdd 矩阵 HRA，SINUM 27(3) 1990**。经 Templates 2000 转引，未读原文。
7. **Bujanović–Kressner–Schröder 只读了 arXiv:2203.10879v1**；正式发表版（若有）未核。
8. **Demmel–Luo–Schneider–Wang, arXiv:2506.03466** 只读了前 10 行，**未通读**。
9. **Dhillon–Parlett–Vömel "glued matrices"（SIMAX 27(2), 2006）** 只读了摘要页，未通读。
10. **CholeskyQR2（ETNA 44:435–454, 2015）** 下载两次均 0 字节，未读，**未引用**。
11. **Hegedűs, *Reorthogonalization Methods Revisited*, Acta Polytechnica Hungarica 12(8), 2015** —— 曾出现在前序工作区的缓存里，但该缓存目录在本轮进行中被删除；本轮**未重读**，因此**不在正文中引用**。

**B. 数值/常数层面的不确定性（必须写进风险清单）**
1. **DMPV 2008 的常数（0.19/0.46/190/440/0.13/0.30/80）是 fp64 实测**（`ε = 1.11e-16`）。本文把它们当作"以 `nε` 为单位的无量纲常数"外推到 fp32。**这个外推是假设，不是定理**：fp32 下 `nε` 与 `1` 的比值放大 2¹⁰ 倍，某些"次要项"可能改变常数量级。**⇒ 判据②/① 的通过必须用 fp32 实测复核。**
2. **没有任何文献给出"fp32 下 `‖VᵀV−I‖_F ≤ 1e-4` 的充分条件表"**（§2.5）。本文 §7 的 12 格是**用已发表常数 + 题面阈值现算**的，不是文献直接给的。
3. **判据②用 `‖·‖_F`**，而文献的实测常数是"`max_{i≠j}|z_iᵀz_j|`"口径。从 max 到 F 的最坏折算会放大 `√(n(n−1))` 倍（n=256 → 255×），**这一步使"最坏情况可证明性"在 n≳50 就丢失**。真实误差不是所有元素同时取极大，所以实测仍有 ~10× 余量 —— **理论界与实测之间存在约 2 个数量级的鸿沟，这是本题最大的未解风险。**
4. **Householder 三对角化的 `Q` 本身的正交性损失常数**：文献里对"`Q` 由 Householder 反射累积"的 `‖I−QᵀQ‖` **未找到显式定理与常数**（原文无常数）。若 dense 路径是 `A = QTQᵀ` 再 `V = QZ`，则判据②的总损失是 `‖I−QᵀQ‖ + ‖I−ZᵀZ‖` 量级，**前一项没有文献常数可引**。
5. **`gap` 的定义口径**：题面给 `gap ≥ 1e-4‖A‖₂`（绝对），文献的 MRRR 判据用 `relgap = gap/|λ|`（相对）。两者在 `|λ| ≪ ‖A‖` 时差很多。**本文所有"MRRR 不可行"的结论都建立在 `|λ| ~ ‖A‖` 的假设上**；若谱整体远离 0，MRRR 的 `relgap` 可能远大于 `1e-4`，结论需重估。
6. **Ogita–Aishima Thm 1 的 `‖E‖` 是"相对特征向量矩阵 `X` 的误差"**，与"数值精修的实际误差"之间还有一个 `κ(X)` 的换算，本文未展开。
7. **`‖A‖_F` vs `‖A‖₂` 的折算**：判据③的余量（25×）依赖 `‖A‖_F ≈ √n‖A‖₂` 的假设。若 `A` 的谱高度集中（`‖A‖_F ≈ ‖A‖₂`），余量降到 `0.13·n^{1.5}u/1e-4 = 1.6e-3/1e-4 = 16`（n=256）—— 仍过，但需注意。

**C. 与用户已确证实验的对接（未重验，仅记录一致性）**
| 用户的实测 | 本文能找到的文献对应 |
|---|---|
| D&C 正交性占用率恒 0.099~0.103、与谱间隔无关 | **一致**：Tisseur–Dongarra'99（deflation 是 `O(u)` 正交相似、特征向量由 Givens 乘积给出）；DMPV'08（"block size governs the orthogonality loss rather than the matrix dimension"）；Dhillon–Parlett'04（"however close some of the eigenvalues may be"） |
| "有限遍数二分+位移反迭代" 在近间隔比例升高时崩到 1e2~1e4 | **一致**：Dhillon'98（结构性失败）；DMPV'08（BI 最坏 440nε 且"may completely fail"） |
| 反迭代类残差底结构性存在（R=32、精确 λ、fp64 都不行；补 MGS 只到 6.73e4） | **一致**：残差小 ⇏ 正交（Dhillon–Parlett Thm 1 的反面）；MGS/CGS 的界是 `c₃uκ²/(1−c₂uκ²)`，`κ` 爆炸时无解（Giraud 2004） |
| 推导 `‖VᵀV−I‖ ~ k·u ⇒ k ≤ 840` | **方向一致但过于保守**：Jacobi 需 `~n²/2 ≫ 840` 次旋转而正交性最好 ⇒ 旋转误差强相关，最坏线性累加不成立（§1.3 的说明） |

---

## 参考文献（全部为本轮实际打开/读取过的来源）

1. **Z. Bai, J. Demmel, J. Dongarra, A. Ruhe, H. van der Vorst (eds.)**, *Templates for the Solution of Algebraic Eigenvalue Problems: A Practical Guide*, SIAM, **2000**；第 4 章 §4.4 "Stability and Accuracy Assessments"（Z. Bai & R. Li）。在线版节点：
   - 目录 <https://netlib.org/utk/people/JackDongarra/etemplates/node5.html>
   - §4.4 首页 node148 <https://netlib.org/utk/people/JackDongarra/etemplates/node148.html>
   - 残差→backward error（式 4.52/4.53）node150 <https://netlib.org/utk/people/JackDongarra/etemplates/node150.html>
   - 特征值界（式 4.54/4.55）node151 <https://netlib.org/utk/people/JackDongarra/etemplates/node151.html>
   - 特征向量界（式 4.56，Davis–Kahan/Stewart–Sun）node152 <https://netlib.org/utk/people/JackDongarra/etemplates/node152.html>
   - 簇特征值 / 子空间界 node153 <https://netlib.org/utk/people/JackDongarra/etemplates/node153.html>
   - HRA 算法族 node154 <https://netlib.org/utk/people/JackDongarra/etemplates/node154.html>
2. **J. W. Demmel, O. A. Marques, B. N. Parlett, C. Vömel**, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*, SIAM J. Sci. Comput. 30(3), **2008**。Permalink <https://escholarship.org/uc/item/1xb5f86q>（Table 6.1、§6.1、结论 §7）
3. **I. S. Dhillon, B. N. Parlett**, *Orthogonal Eigenvectors and Relative Gaps*, SIAM J. Matrix Anal. Appl. 25(3):858–899, **2004**（DOI 10.1137/S0895479800370111）。PDF <https://www.cs.utexas.edu/~inderjit/public_papers/relgaps.pdf>（Thm 1、式 (2)(3)(4)(5)(6)、§2）
4. **P. R. Willems, B. Lang, C. Vömel**, *Computing the Bidiagonal SVD Using Multiple Relatively Robust Representations*, LAPACK Working Note **166** (UCB//CSD-05-1376, **2005**)。<https://www.netlib.org/lapack/lawnspdf/lawn166.pdf>（式 (2.3)(2.4)(2.5)、`relgap` 阈值 `10⁻³`）
5. **F. Tisseur, J. Dongarra**, *A Parallel Divide and Conquer Algorithm for the Symmetric Eigenvalue Problem on Distributed Memory Architectures*, SIAM J. Sci. Comput. 20(6), **1999**。PDF <https://netlib.org/utk/people/JackDongarra/PAPERS/104_1999_a-parallel-divide-and-conquer-algorithm.pdf>（§2 式 (2.3)(2.4)(2.5)、§3.3 "Orthogonal eigenvectors"）
6. **P. Arbenz**, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, ETH Zürich（第 5–6 章，年份未标注；讲义 PDF 头未见日期）。<https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf>（§5.3 未 deflate 的 `‖QᵀQ−I‖` 数值例、Table 5.1/5.2、deflation 前后对照）
7. **J. Demmel, K. Veselić**, *Jacobi's Method is More Accurate than QR*, SIAM J. Matrix Anal. Appl. 13(4):1204–1245, **1992**（工作区缓存 `demmel1992.txt`，文件头含卷期页）
8. **I. S. Dhillon**, *Current Inverse Iteration Software Can Fail*, BIT 38(4), **1998**。PDF <https://www.cs.utexas.edu/~inderjit/public_papers/invit_fail.pdf>
9. **T. Ogita, K. Aishima**, *Iterative refinement for symmetric eigenvalue decomposition II: clustered eigenvalues*, Japan J. Indust. Appl. Math. 36:435–459, **2019**（DOI 10.1007/s13160-019-00348-4）。<https://link.springer.com/article/10.1007/s13160-019-00348-4>（Thm 1、式 (3)(4)(5)、§5.1 R/S 表、§5.2 算法框架）
10. **Z. Bujanović, D. Kressner, C. Schröder**, *Iterative Refinement of Schur Decompositions*, arXiv:**2203.10879**, **2022**。<https://arxiv.org/abs/2203.10879>（摘要、Thm 5、§2.2 正交化）
11. **L. Giraud, J. Langou, M. Rozložník, J. van den Eshof**, *Rounding error analysis of the classical Gram–Schmidt orthogonalization process*, CERFACS TR-PA-04-77, **2004**（投 Numer. Math.）。<https://www.cerfacs.fr/algor/reports/2004/TR_PA_04_77.pdf>（Thm 1 式 (2.14)、Thm 2 式 (3.15)）
12. **Y. Nakatsukasa, N. J. Higham**, *Backward Stability of Iterations for Computing the Polar Decomposition*, SIAM J. Matrix Anal. Appl. 33(2), **2012**。PDF <https://eprints.maths.manchester.ac.uk/1839/1/SML000460%281%29.pdf>（Thm 4.2、条件 (4.10)(4.11)、QDWH/scaled Newton/Newton–Schulz 的结论）
13. **T. Ogita, S. M. Rump, S. Oishi**, *Accurate Sum and Dot Product*, SIAM J. Sci. Comput. 26(6):1955–1988, **2005**。PDF <https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf>（式 (4.8)、Remark 1、Thm 5.2）
14. **J. Demmel**, *MA221 Lecture 28*（Weyl 定理与 Davis–Kahan `tanθ` 形式的课程陈述），UC Berkeley，年份未标注。<https://people.eecs.berkeley.edu/~demmel/ma221_Fall11/Lectures/Lecture_28.html>
15. **J. Rutter**, *A Serial Implementation of Cuppen's Divide and Conquer Algorithm for the Symmetric Eigenvalue Problem*, LAPACK Working Note **69** / UCB/CSD 94/799, **1994**。<https://www.netlib.org/lapack/lawnspdf/lawn69.pdf>（仅用于确认 D&C 实现与 deflation 的工程细节；未从中摘取常数）

---

## 附：fp32 量化换算表（本文件所有数字的来源，`u = 1.1920929e-7`）

| `n` | `n·u` | `√(n(n−1))` | 判据① 允许的 `p_max = 1e-4/(n·u)` | 判据② 每对预算 `1e-4/√(n(n−1))` | 以 `u` 计的每对预算 | 判据② 允许的 max 常数 `= 预算/(n·u)` |
|---|---|---|---|---|---|---|
| 15 | 1.79e-6 | 14.49 | 55.9 | 6.90e-6 | **57.9 u** | 3.86 |
| 16 | 1.91e-6 | 15.49 | 52.4 | 6.46e-6 | **54.2 u** | 3.38 |
| 50 | 5.96e-6 | 49.49 | 16.8 | 2.02e-6 | **16.9 u** | 0.339 |
| 64 | 7.63e-6 | 63.50 | 13.1 | 1.57e-6 | **13.2 u** | 0.206 |
| 200 | 2.38e-5 | 199.50 | 4.19 | 5.01e-7 | **4.2 u** | 0.0210 |
| 256 | 3.05e-5 | 255.50 | 3.28 | 3.91e-7 | **3.3 u** | 0.0128 |
| 512 | 6.10e-5 | 511.50 | 1.64 | 1.96e-7 | **1.6 u** | 0.00320 |

**对照 DMPV 2008 的最坏实测常数**（`max_{i≠j}|z_iᵀz_j|/(nε)`）：

| 算法 | 常数 `c_orth` | 判据②最坏情况可证明的最大 `n` | 结论 |
|---|---|---|---|
| D&C | **0.19** | `n ≈ 64`（预算 0.206 > 0.19；n=200 时预算 0.021 < 0.19） | 实测过、最坏界 `n≳64` 后不可证 |
| QR/QL | **0.46** | `n ≈ 16~50`（n=50 预算 0.339 < 0.46） | 实测过、最坏界 `n≳50` 后不可证 |
| MRRR | **190** | 无（`n=15` 预算 3.86 ≪ 190） | 最坏界**处处**不达标 |
| 二分+反迭代 | **440** | 无 | 同上，且有反例 |

**⇒ 这张表就是"边界"的定量答案：判据② 在 fp32 下，用已发表的**最坏情况**常数，只有 D&C 能支撑到 `n ≈ 64`；`n = 200~512` 区间**没有任何算法能给出最坏情况证明**，只能依赖"每对误差 ~`u`"的实测事实（用户实测 `~0.1u`，与"每对 ~`u`"一致）。**

---

*文件结束。本文件为唯一产出；未修改任何其他路径。*
