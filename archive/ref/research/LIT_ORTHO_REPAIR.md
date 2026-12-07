# LIT_ORTHO_REPAIR — 把「不够正交」的特征向量修到 `‖VᵀV−I‖_F ≤ 1e-4` 的文献调研

> 场景：昇腾 910B / fp32 / 40 AIV / 1.75 GHz，对称 `eigh`，n ∈ {15,16,50,64,200,256}，
> 判据 ① `|Δλ|≤1e-4+1e-4|λ|`　② `‖VᵀV−I‖_F≤1e-4`　③ `‖A−VΛVᵀ‖_F≤1e-4‖A‖_F`。
> 本文只做文献检索与结论汇总，**未修改任何 kernel 源码**。
>
> 约定：`u = 2⁻²⁴ = 5.96e-8`（unit roundoff，就近舍入）；文中同时给出用户惯用的
> `eps = 2⁻²³ = 1.192e-7` 口径。n=256 时 `n·u = 1.53e-5`（`n·eps = 3.05e-5`），
> `√n·u = 9.5e-7`（`√n·eps = 1.9e-6`）。
> 所有引用见文末 [R1]–[R23]，均附 URL + 年份 + 出处；本文**未读到的原文一律列入 §8**。

---

## §0 七行摘要

1. **最省钱又能到 `1e-4` 的手段：对 V 直接做分块 Householder QR，取 Q。** 它的正交性误差是 `c₂(m,n)·u`、**与 κ(V) 完全无关**（[R3] 2020），代价 `4/3·n³`（n=256 时 ≈2.2e7 flop），是所有「κ 无关」方案里 flop 最低的；分块 WY 形式把同步压到 `n/b` 个阶段。
2. 若已把 κ(V) 压到 ≲3e3，**CholeskyQR2** 更划算：整个分解只要 **1 次 reduce + 1 次 broadcast**（[R4] 2015），flop ≈2n³，是同步最少的正交化器。
3. **但 `1.8e5` 不是「正交化器选错了」—— 是 V 本身数值秩亏。** 只要 `c·κ(V)·u ≥ 1`，V 在浮点意义上就没有满列秩，**任何**正交化器都输出垃圾（[R2] Björck 讲义原话：`Unless cκ₂(A)u<1 … A is numerically rank deficient`）。这时正确的动作是重算向量，不是更努力地正交化。
4. **修正交性确实会毁残差，而且有文献把这件事钉死了**：Dhillon 1998 证明 EISPACK/LAPACK 的「反迭代 + 逐步正交化」**在精确算术下也会失败**（配对错位），原文点明「最难的错误几乎都来自特征值接近时的显式正交化」（[R7]）。
5. **唯一「同时改善两者」的成型方法是 Ogita–Aishima 的 (X, D) 联合精修**（[R8] 2018 / [R9] 2019）：解一个逐元素的 2×2 线性系统，正交约束与对角化约束同时线性化，二次收敛；代价每轮 ~4n³，全向量化、无分支。
6. **簇/简并的标准做法是两步**：先精修得到**簇子空间**的正交基（子空间对扰动不敏感，Davis–Kahan），再对 `X_JᵀAX_J` 加**对角 shift** 拉开簇内间隔，再在子空间内精修（[R9] §1）。完全简并时子空间内任意正交基都合法 —— 只需要正交性，不需要分辨方向。
7. **并行形态上，同步次数才是瓶颈**：未分块 Householder 要 n 个顺序阶段；CGS2 逐列要 3 次全局归约/列（DCGS2 降到 1 次，[R10] 2021）；CholeskyQR2/TSQR 整个分解只要 1 次归约 + 1 次广播（[R4] 2015、[R11] 2008）。

---

## §1 Q1 — 一次性正交化的各种手段：精度、代价、陷阱

### 1.1 先把「手段」分成四族

| 族 | 代表 | 本质 |
|---|---|---|
| 投影类（GS 家族） | CGS / MGS / CGS2 / ICWY / block-GS | 逐列减投影，**正交性靠算法结构保证** |
| 正交变换类 | Householder QR / Givens QR / TSQR | Q 是（数值）正交矩阵之积，**正交性由构造保证** |
| 根类（矩阵函数） | CholeskyQR / CholeskyQR2 / shifted-CholeskyQR3 | `Q = X(XᵀX)^{-1/2}` 的 Cholesky 变体 |
| 极分解 / 对称正交化 | Newton、scaled Newton、Newton–Schulz、QDWH、Polar Express、Löwdin | `U = X(XᵀX)^{-1/2}` 的直接迭代 |

关键认知：**这四族不是「同一件事的不同写法」，而是不同精度等级**。同一个矩阵进去，MGS 出来可能 `1e-2`，Householder 出来 `1e-7`，差别是 κ 的量级。

### 1.2 精度一览（每条都给可核对的式子）

| 方法 | 正交性损失 `‖I−Q̂ᵀQ̂‖` | 出处 |
|---|---|---|
| **MGS**（一遍） | `≤ c₁·u·κ₂(A) / (1 − c₁·u·κ₂(A))`，需 `c₁uκ<1` | [R2] Björck，p.15 定理（MGS 1967 界） |
| **CGS**（一遍） | 损失**与 κ² 成正比**（`c·u·κ₂²`） | [R1] 2005 Theorem 1 |
| **CGS2**（两遍） | `O(u)`，**只要 `c₄·u·κ(A) < 1`**（"two iterations are enough"） | [R1] 2005 Theorem 2 |
| MGS 二阶 vs. CGS2 | 文献综论口径：MGS 为 `O(ε)κ(A)`，CGS2 为 `O(ε)` | [R10] 2021 §1（引 Björck） |
| BMGS∘MGS / BMGS∘MGS+ | `ε·κ²(X)` / `ε·κ(X)` | [R18] Carson 幻灯片（引 Jalby–Philippe 1991） |
| **Householder / Givens QR** | `‖Q̂ᵀQ̂−I‖_F ≤ c₂(m,n)·u`，**与 κ(A) 无关** | [R3] Higham 2020 |
| MGS（对照） | `‖Q̂ᵀQ̂−I‖_F ≤ c₁(m,n)·κ₂(A)·u` | [R3] Higham 2020 |
| **CholeskyQR**（一遍） | `O((κ₂(X))²·u)` | [R4] 2015 摘要 |
| **CholeskyQR2**（两遍） | `O(u)`（残差与正交性同时 O(u)），**只要 `κ₂(X) ≤ O(u^{-1/2})`** | [R4] 2015 摘要 |
| 极分解（Newton / QDWH） | 混合前后向稳定，**但分析/实验集排除 `κ > u^{-1/2}`** | [R5] 2012/2013 §5.3 |
| Newton–Schulz | **只是条件稳定**：`‖X₀‖₂` 安全小于 √3 时 backward stable，接近 √3 时可能不稳定 | [R5] 摘要与 §1 |

**换算到 fp32**：`u^{-1/2} = (5.96e-8)^{-1/2} ≈ 4.1e3`（用 `eps` 口径 ≈2.9e3）。
所以 **CholeskyQR2 与极分解类在 fp32 上只在 `κ(V) ≲ 3~4×10³` 时有保证**；CGS2 的容忍度高一到两个数量级（`κ ≲ 1/(c₄u)`，`c₄` 未拿到具体值，见 §8）；**只有 Householder QR 完全不看 κ**。

### 1.3 Newton–Schulz 专项（`X_{k+1} = X_k(3I − X_kᵀX_k)/2`）

**(a) 收敛机理与速度。** 逐奇异值映射 `σ ← σ(3−σ²)/2`，收敛域 `σ ∈ (0, √3)`，二次收敛（[R6] 1986 对 Newton 的二次收敛分析；[R5] §6 对 NS 的处理）。设 `E_k = I − X_kᵀX_k`，把 `X` 用其极因子代入可得闭式传播：

```
X_{k+1}ᵀX_{k+1} = (I + E_k/2)(I − E_k)(I + E_k/2) = I − (3/4)E_k²
⇒  E_{k+1} = (3/4)·E_k²          （常数 3/4，不是 3/2）
```

于是从不同初值到 `1e-13` 需要的迭代数：

| `‖E₀‖` | 迭代序列 | 到 `≤1e-13` 需 |
|---|---|---|
| 5e-1 | 1.9e-1 → 2.6e-2 → 5.2e-4 → 2.0e-7 → 3e-14 | **5 遍** |
| 1e-1 | 7.5e-3 → 4.2e-5 → 1.3e-9 → 1e-18 | **4 遍** |
| 1e-3 | 7.5e-7 → 4.2e-13 | **2 遍** |

**(b) fp32 精度下限 —— 能到 `1e-4`，但只是「刚好」。**
- 每步注入的舍入误差：`G = XᵀX` 的相对误差 ~ `n·u`（长度 n 的点积），经 `E ← (3/4)E²` 映射后**不复利放大**，所以迭代地板 ≈ 几倍 `n·u`。
- n=256：地板 ≈ `(2~4)·n·u ≈ 3e-5 ~ 6e-5`（`eps` 口径下到 ~1e-4 边缘）。
  对 `1e-4` 的余量只有 **1.5~3×**，与用户已知的「原生 fp32 只有约 3× 余量」完全一致 —— 这不是巧合，是同一个表示精度地板。
- 文献侧证：Chen & Chow (2014) 观察到 NS 存在「numerical instability that prevents the method from converging all the way to machine precision」，Nakatsukasa–Higham 给出机理（多项式非单调性）与修补（前几轮用较不振荡的多项式）—— 见 [R17] 2025/2026 §1 的转述与 §3.4 的处理。
- **决定性限制：NS 救不了秩亏。** `σ_min ≈ 0` 的列在 `σ(3−σ²)/2` 下依然是 ~0，永远修不回来。所以 NS 只能「精修」，不能「挽救」。

**(c) 代价。** 每步 2 个 gemm = `2n³`；4 遍 = `8n³`（n=256 时 1.3e8 flop），比 Householder QR（`4/3n³ = 2.2e7`）**贵 6 倍**。对比之下带求逆的 Newton 是 `(s+1)n³`（[R6] 1986 §3 的代价统计），但每步要解线性方程组，同步代价高得多。

**结论**：NS 在 fp32 上「能达到 `1e-4`，但地板 ~3e-5，余量 3×，且不能修秩亏，还比 QR 贵 6 倍」。**它适合作最后一步抛光（1 步就够），不适合作主正交化器。**

### 1.4 polar decomposition 与 Newton–Schulz 的关系

- **极分解 `U = X(XᵀX)^{-1/2}` 就是 Löwdin 对称正交化**（量子化学口径），且 `U` 是任意酉不变范数下**离 X 最近的（半）正交矩阵**（[R3] 2020；[R22] Naidu 2011 摘要："the polar decomposition is presented in the symmetric orthogonalization"）。
- **NS 是极分解的一种无需求逆的迭代解法**（[R5] §6；[R6] §3 的 Newton 是其带逆版本）。
- 精度：NS **只是条件稳定**（[R5]）；Newton/QDWH 在 `κ ≤ u^{-1/2}` 下 backward stable，但 QDWH 需要 **带列主元的 Householder QR + 行排序**（[R5] 摘要），这比直接做一次 QR 贵得多。
- **所以：「先算极分解再当正交化用」= 绕远路且更贵**（[R3] 原话：polar factor "is more expensive to compute than the Q factor"）。

### 1.5 QR 做正交化，fp32 下精度如何

- Householder/Givens：`‖Q̂ᵀQ̂−I‖_F ≤ c₂(m,n)·u`，**κ 无关**（[R3]）。理由是可以自证的：`Q̂ = P̂₁P̂₂…P̂ₙ`，每个反射器满足 `‖P̂ᵀP̂ − I‖ = O(u)`，n 个相乘后误差按 n 线性累积，**与 A 的元素毫无关系**。
- n=256 fp32：`c₂·n·u` 量级 → 上界 ~1e-5 ~ 3e-5，实测通常 `√n·u ≈ 1e-6`。**对 `1e-4` 有 3~100× 余量。**
- TSQR（分块树形 QR）"just as stable as Householder QR"（[R11] 2008 摘要），且 #messages 从 `2n log P`（ScaLAPACK PDGEQRF）降到 `log P`（[R11] §13/§15 与 Table）。
- **代价**：`4/3·n³`（n=256：2.2e7 flop）；**未分块时 n 个顺序阶段**，这是它唯一的缺点。

### 1.6 数值稳定性陷阱清单（会不会放大原误差 / 会不会毁判据③）

1. **正交化降低不了 κ。** 任何以 V 为输入的算法，输出 Q 的**前向**（子空间）误差 ≥ ~`κ(V)·u`。这意味着：判据②能被修绿，但「Q 的列空间 ≠ span(V)」—— 直接对应用户观察到的「只修 Gram，判据③死」。**（该前向界的原始定理出处未拿到，见 §8。）**
2. **`c·κ(V)·u ≥ 1` 时 V 数值秩亏**，正交化输出无意义（[R2] 原话）。这是 `1.8e5` 最可能的解释：投影后某列范数掉到 ~1e-20，归一化放大成 ~1e20 级条目。
3. **相消检测信号**：MGS 中若 `‖a_j^{(k+1)}‖ ≪ ‖a_j^{(k)}‖`，表示发生相消，必须重正交化（[R2]）。不检测就是 `1.8e5`。
4. **列均衡（equilibration）能降低进入误差界的有效 κ**：MGS 界里的 `κ₂(A)` 可换成 `min_{D>0} κ₂(AD)`，而「各列等范数」近似取到该最小值（van der Sluis 定理，[R2]）。**这是几乎所有文献都没强调、但对我们最便宜的一招**：反迭代出来的向量范数差异巨大，先归一化再正交化，MGS 可能从「必挂」变「能过」。
5. **Householder QR 不毁②但会毁③**（若 V 的 σ_min ≪ u·σ_max）：它给一个漂亮的正交基，但基的**张成空间**是错的。见 §2 的判决性诊断。
6. **BCGS（分块 CGS）不可当 CGS2 的免费替代**：Carson 明确写 "No existing proof of the loss of orthogonality in BCGS"，且实验显示 BCGS 可能只到 `O(εκ²)` 而不是 `O(εκ)`（[R18]）。要安全就用 **BCGS2**（块级迭代两次）或块内直接用 CholeskyQR2 当 muscle。

---

## §2 Q2 — 「修正交性」会不会毁「残差」：跷跷板与同时改善的方法

### 2.1 文献确实正面讨论了这个跷跷板（而且是「最硬」的一篇）

**Dhillon 1998, "Current inverse iteration software can fail"（[R7]）** 是唯一一篇把这件事写进标题与摘要的：

- 开篇即说：判据有两套，`‖r_i‖ ≤ O(nε‖A‖)`（小残差）与 `|v̂_iᵀv̂_j| ≤ O(nε)`（正交性），而「使任务复杂得多的是第二个要求」。
- §3.V 给出两条机理（原文）：
  > "orthogonalization can fail to give the desired answer if the vectors are nearly linearly dependent prior to the orthogonalization. Two difficulties arise: (i) The orthogonalized vectors may not provide an orthogonal basis of the desired subspace. (ii) Orthogonalization may lead to cancellation and a decrease in norm of the iterate."
- **§4.1 Example 4.1（Chandrasekaran 的配对错误）**：在**精确算术**下，逐步正交化的反迭代会得到 `v̂_j = v_{j+1}`（j=1..n−1）、最后 `v̂_n = v_1`，于是最后一步残差巨大。这正是「只修 Gram 不修残差 ⇒ 判据③死」的严格版本，而且说明它**不是浮点误差问题**。
- §5 结论原话：
  > "Most of the 'difficult' errors in the EISPACK and LAPACK implementations arise due to the explicit orthogonalization of iterates when eigenvalues are close."
- **Dhillon 给的便宜补救（关键）**：用 **Rayleigh 商**给特征向量配对 —— "an easy cure, that would correctly pair up the eigenvalues and eigenvectors, would be to associate each computed eigenvector with its Rayleigh Quotient, which is available at a modest cost."
- 另引 Wilkinson 的判断：特征值重合/病理接近时「reliably full digital information in the subspace … has never been satisfactorily solved」（[R7] 引 Wilkinson 1965 p.344）。

对照到我们：`1.8e5` 之后如果只重正交化，**残差不但不会恢复，还可能按 Chandrasekaran 的机制被进一步打乱**。

### 2.2 「同时改善两者」的方法：Ogita–Aishima 的 (X, D) 联合精修（唯一成型方案）

**来源**：[R8] Ogita & Aishima 2018（Jpn J. Ind. Appl. Math. 35(3):1007–1035；免费 preprint METR 2016-11）；[R9] 同作者 2019 第二部分（簇情形）。

**思想（原文 1.3 节）**：设 `X = X̂(I + E)`，要同时满足

```
XᵀX = I        （orthogonality）
XᵀA X = D      （diagonality）
```

把两式都对 E 线性化（丢掉 `O(E²)`），得到**逐元素的 2×2 线性系统**（原文 (25)(26)）：

```
ẽ_ij + ẽ_ji = r_ij                     ← 来自正交约束（Newton–Schulz 味道）
λ̃_i·ẽ_ij + λ̃_j·ẽ_ji = −s_ij           ← 来自对角化约束（Sylvester 味道）
其中 R = I − X̂ᵀX̂,  S = X̂ᵀAX̂
```

**闭式解**（原文 (27) 及其后）：

```
λ̃_i = s_ii / (1 − r_ii)                          ← 就是 Rayleigh 商
若 |λ̃_i − λ̃_j| ≥ δ:   ẽ_ij = (s_ij + λ̃_j·r_ij) / (λ̃_j − λ̃_i)
否则（判为簇）:        ẽ_ij = ẽ_ji = r_ij / 2      ← 退化为纯 Newton–Schulz 一步
```

然后 `X̂ ← X̂(I + E)`（一次 gemm）。

**为什么这是「同时改善」**：第一式只修正交（会把 `E` 的对称部分拉平），第二式只修残差（会把 `E` 的反对称部分拉平）；两式联立后，**一次更新同时把两边的二次项消掉**。原文明确：正交性的二次收敛"since Algorithm 1 has an aspect of the Newton–Schulz iteration [16, Section 8.3]"，而残差侧是 Newton 型二次收敛。

**精度**（原文 1.3 节结果）：`‖X̃_K − X_K‖ = O(u²)`、`‖X̃_KᵀX̃_K − I‖ = O(u²)`，即「到计算精度极限」。
**代价**：每轮 = `XᵀX`(≈n³/2·2) + `XᵀAX`（两个 gemm ≈2n³）+ 解 E（O(n²)）+ `X(I+E)`（n³）≈ **4n³**；n=256 一轮 ≈6.7e7 flop，两轮 ≈1.3e8 —— 和 4 遍 NS 相当，但**同时修两个判据**。
**前提（必须记牢）**：原文强调 "it is indispensable to **double the working precision** in each iteration"，否则有限精度下二次收敛不保。910B 无 fp64 ⇒ 必须用**双字 fp32（误差自由变换 EFT）** 模拟：`Sum2/Dot2/TwoProd` 可用一个工作精度达到「两倍工作精度」的效果（[R12] Ogita–Rump–Oishi 2005 摘要：结果精度"as if computed in twice or K-fold working precision"，且**只需一个工作精度**）。

**簇分支的后果**：当 `|λ̃_i−λ̃_j| < δ` 时算法退化到 `ẽ = r/2`，**只修正交不修残差**（原文承认："this does not improve the accuracy of x̂(i) or x̂(j), unless λ_i and λ_j are exactly multiple eigenvalues"）。这正好对上用户「`kmax==2` 的两元素簇会塌成平行」的观察 —— 在那个分支里没有残差信息可用。解法见 §3。

### 2.3 更便宜、且能干净解耦②③的做法：正交化 + Rayleigh–Ritz

这是本文最推荐工程路径，理由是一个**两行就能验证的恒等式**：

设 `Q` 是 V 的正交化结果（任意方法），`H = QᵀAQ`（n×n），`H = ZΘZᵀ`（小规模 eigh），`V := QZ`。则

```
判据②：  VᵀV − I = Zᵀ(QᵀQ − I)Z   ⇒  ‖VᵀV−I‖_F = ‖QᵀQ−I‖_F
         （Frobenius 范数酉不变；②完全由「正交化那一步」决定，与 RR 无关）
判据③：  A V − V Θ = A Q Z − Q Z Θ = (A Q − Q H) Z = (I − QQᵀ) A Q · Z
         ⇒  ‖A−VΘVᵀ‖_F = ‖(I − QQᵀ)AQ‖_F
         （即 A 在子空间正交补上的投影 —— 这是该子空间能达到的**最小**残差）
```

这两行给出**判决性诊断**（比任何估计器都好用）：

> **RR 之后的残差 `‖(I−QQᵀ)AQ‖_F` 已经是「用这个子空间能达到的最好结果」。若它仍 > `1e-4‖A‖_F`，说明子空间本身错了 —— 此时再正交化、再抛光、再迭代精修都不可能救 ③，只能重算子空间。**

同时也说明②③**不是耦合的**：②交给正交化器（选 Householder/CGS2 就够），③交给子空间质量（选做法就够）。RR 本身对②**零影响**（酉变换），对③是**最优投影**（[R19] Knyazev–Osborn 2002 给 RR 的 a priori 最优误差界，仅 DOI 级引用，见 §8）。

### 2.4 「迭代精修能否把残差拉回来而不破坏正交性」

- **能**，但要用 2.2 的联合更新，不能用「重跑一步反迭代」：反迭代 `(A−σI)w = v` 要求解大规模线性方程组（910B 上同步代价高），而且 Dhillon 证明**在特征值接近时它 + 正交化会在精确算术下失败**（[R7] Example 4.1）。用户已排除的「独立反迭代 / MRRR」路线正是这一类。
- 若坚持用反迭代类：必须配 **Rayleigh 商配对**（[R7] 的 easy cure），且 shift 要用「保证落在真特征值左侧」的扰动版（Chandrasekaran 的建议，[R7] §4.1 末）。
- 便宜的替代：**不重算残差，只把残差信息投影掉** —— 即 2.3 的 `H = QᵀAQ`。它不改变子空间，但把「子空间内的最优特征对」取出来，代价只是 2 个 gemm + 一个小 eigh。

---

## §3 Q3 — 特征值簇 / 简并的正交化

### 3.1 机理：单个向量不准，子空间准

Davis–Kahan sinθ 定理（[R8] 式 (3)(4) 转述 Parlett Thm 11.7.1 / 11.7.2）：

```
单特征向量： |sin∠(x, x̂)| ≤ ‖Ax̂ − μx̂‖ / gap(μ)          ；gap 小 ⇒ 必然不准
簇子空间：   sin Θ_max(X̂_J, X_J) ≤ ‖AX̂_J − X̂_J S_J‖ / gap_J ；gap_J 是簇与簇外的间隔
```

结论：**簇内的单个特征向量没有「正确答案」可言（任何正交基都行），但簇子空间本身是良态的**。所以正确做法是把问题降到子空间层面。

### 3.2 标准两步法（先算子空间正交基，再在子空间内对角化）

[R9]（Ogita–Aishima 2019）把这个流程写成了算法（Algorithm 2: RefSyEvCL，原文 §1 概述）：

1. **识别簇**：`|λ̃_i − λ̃_j| ≤ δ`，其中 `δ := ρ·max_{i≠j}|s_ij|`，`s_ij = (X̂ᵀAX̂)_ij`，`ρ ≥ 1`（原文用 `ρ=10³` 做数值实验）。用 `S = X̂ᵀAX̂` 的量级当阈值，天然适配 `‖A‖`。
2. **第一步精修（全向量）**：跑联合精修，得到 `X'`。对簇外的向量收敛到 `O(u²)`；对簇内的向量只保证 `‖X'ᵀX' − I‖ = O(u²)`（**正交性好了，但方向还是簇内的混**）。
3. **子空间提取**：取簇对应的 p 列 `X'_J`，形成 `S_J = (X'_J)ᵀ A X'_J`（p×p）。
4. **对角 shift 拉开间隔**：对 `S_J` 加对角 shift，使簇内的相对间隔变大（作者明说这跟 MRRR 的 shift 策略同源，但**不依赖 MRRR**）。
5. **第二步精修**：在拉开的间隔下再跑一次联合精修，得到簇内的精确特征向量。

**这正是用户问的「先算子空间正交基、再在子空间内对角化」的两步法，而且论文给了精度**：全过程可到 `O(u²)`，代价是每轮 4n³ 级的 gemm。

### 3.3 完全简并 / 重特征值

- 数学上：p 重特征值的特征空间是 p 维子空间，**任意正交基都是合法的特征向量组**。判据①只看 λ（与取向无关），判据②只看正交性，判据③ `‖A − VΛVᵀ‖ = ‖A − VΛVᵀ‖` 对子空间内的正交变换不变（因为 `VΛVᵀ = (VZ)(ZᵀΛZ)(VZ)ᵀ` 只在 `Λ = θI` 时完全不变；对**严格简并**成立）。
  ⇒ **简并簇里只需要「一个正交基」，不需要分辨单个方向。** 这是最省事的结论：p 重简并只要保证 `‖X_JᵀX_J − I_p‖` 小即可。
- 做法：`H = X_Jᵀ A X_J`（p×p，p 通常很小），对 H 做小规模 eigh，`X_J ← X_J Z`。结构上自动正交（只要 `X_J` 已经正交）。
- 「`kmax==2` 塌成平行」的机制：在联合精修的公式里，`|λ̃_i−λ̃_j| < δ` 时 `ẽ_ij = ẽ_ji = r_ij/2`，这一步只把 `r_ij` 抹平（正交），**完全不用 `s_ij`**（残差信息）—— 于是两个向量的**和/差**硬化在某个人为选的对称基上，看起来「塌了」。补救就是 §3.2 的 shift。

### 3.4 谱投影 / 子空间迭代类路线（我们暂不推荐，但记录）

- 谱投影 `P = (1/2πi)∮(zI−A)^{-1}dz` 在实对称情形可写成 `P = f(A)` 的多项式/有理逼近；得到 `range(P)` 的正交基后再 RR。优点：子空间精度只依赖簇 gap（Davis–Kahan）。缺点：**需要解大量线性方程组或高阶多项式**，在 910B 上是同步灾难。用户已排除的「两阶段三对角化」也属于这类重子空间路线。
- 对 910B 的现实建议：**优先 §3.2（联合精修 + shift）**，其次「块子空间迭代（`Q ← orth(AQ)` 迭代几次）+ RR」。

---

## §4 Q4 — 昇腾 / GPU 上可向量化的实现形态

### 4.1 同步次数对比（n×n，P 核）

| 方法 | 全局归约/同步次数 | 依据 |
|---|---|---|
| Householder QR（**未分块**） | Θ(n) 个顺序阶段，每阶段 ≥1 次归约/广播 | 结构决定；[R11] 记录 ScaLAPACK PDGEQRF 的 #messages ≈ `2n·log P` |
| Householder QR（**分块 WY**） | `n/b` 个阶段（b=块宽） | 结构决定 |
| **TSQR** | **#messages = `log P`**（比 ScaLAPACK 少 `2n` 倍） | [R11] 2008 Table（"TSQR requires fewer messages: log P, which is both optimal, and a factor 2n fewer messages than ScaLAPACK"） |
| CGS（逐列 left-looking） | 1 次/列 | [R10] 2021 §1 |
| **CGS2**（逐列） | **3 次全局归约/列** | [R10] 2021 摘要 |
| **DCGS2**（delayed reorth） | **1 次/列**（一列一次算法的最小值） | [R10] 2021 摘要 |
| **CholeskyQR2** | **整个分解 1 次 reduce + 1 次 broadcast**（X 按行分块时） | [R4] 2015 §1 |

**关键判断：CholeskyQR2 是同步最少的正交化器，代价是 `κ ≤ O(u^{-1/2})` 的苛刻前提。**

### 4.2 「不需要全局归约」的正交化形态

- **分块/局部化**：把 V 按列分成 s 块，**块内**用 intra-block 正交化（单核内做 CGS2/MGS，**零跨核通信**），**块间**用 block GS 的 skeleton，归约次数从「列数 n」降到「块数 s」。
- 但 block CGS 有理论缺口：Carson 明确 "No existing proof of the loss of orthogonality in BCGS"，并给出实验：BCGS 的损失**不是** `O(εκ²)`、也不保证 `O(εκ)`（[R18]）。**要安全 ⇒ 块级必须迭代两次（BCGS2），或块内用 CholeskyQR2 当 muscle。**
- 40 核的建议形态（我们的推演，非文献）：V 按行分块到 40 核 → 块数 s = 4~8（每块 32~64 列）→ 归约 4~8 次；块内 `256×64` 的 gemm 在 40 核上 1~2 次同步。总量级 <20 次同步，远优于未分块 Householder 的 256 次。

### 4.3 成本量级（n=256，40 AIV，1.75 GHz，fp32 走 Vector 不走 Cube）

- 一个 `256³` gemm = 1.7e7 flop。按 40 核 × 1.75GHz × 32 flop/cycle ≈ 2.2 TFLOP/s 峰值估算，实际（vector core 效率 10%~30%）约 0.2~0.7 TFLOP/s ⇒ **单 gemm ≈ 25~85 µs**。
- CholeskyQR2 ≈ 4 个 gemm 级 ⇒ 0.1~0.35 ms；一次 cross-core barrier（1~3 µs）× 20 次 ⇒ 20~60 µs。
- 结论：**在 n≤256 时，flop 与同步都在百微秒级，量级完全可接受**；真正的风险是「用错了正交化器导致判据②或③直接崩」，而不是性能。
- 一个反面结论值得写进设计：**未分块 Householder 的 256 个顺序阶段，每阶段只更新尾部 `(n−k)×(n−k)` 的小块**，在 40 核上是典型的「同步次数多、每步并行度低」形态 —— 要用就用分块 WY 或 TSQR 结构。

---

## §5 Q5 — 最便宜的后验检查 + 兜底

### 5.1 有没有「便宜的上界估计」？

**先算个账就明白了：直接检查比任何估计器都简单。**
- 完整 `G = VᵀV`（syrk）在 n=256 只要 ≈`n³ = 1.7e7` flop，**和一次 Householder QR（2.2e7）同量级**。
- 判据②只需要 Frobenius 范数：`‖G−I‖_F = sqrt(Σ_{ij}(g_ij−δ_ij)²)`，逐元素平方和，**不需要特征分解、不需要开方前的任何估计**。
- ⇒ **结论：不要估计，直接算。** 只有在「连 n³ 都不想付」的极端场景下才用估计器。

**真要估计的话（哨兵用，不能当验收）**：
- 取 r 个随机向量 z（`E[zzᵀ]=I`），`‖G−I‖_F² ≈ (1/r)Σ‖Vᵀ(Vz) − z‖²`。这是 Girard–Hutchinson 型估计；少量矩阵-向量乘就能得到**数量级**级别的估计，但方差大、需要多样本（[R23] arXiv:2004.06433 摘要："A few matrix-vector multiplications with random vectors are often sufficient to obtain reasonably good estimates for the norm"）。**不要用它做通过/不通过判决**。

**算法内免费哨兵（推荐，零额外代价）**：
- MGS/CGS 中累积 `η = max_j |r_ij|`（或投影前后列范数比），`η` 超阈值就重正交化。这就是 Parlett–Kahan「twice is enough」的判据；原始判据 `η < 1/√2` 出自 **DGKS 1976**（[R13]，Math. Comp. 30:772–795，DOI 10.1090/S0025-5718-1976-0431641-8），Hegedüs 2015 用 Rutishauser 的 `η` 重新推导并给出「重正交化后还剩几位有效数字」的算法（[R14]）。
- 更精细的选列准则：Giraud–Langou 2003 的 robust criterion（[R15]，SIAM J. Matrix Anal. Appl.，DOI 10.1137/S106482750340783X），并给出反例说明**标准准则可能失效**。
- **事后修补**（真的检测到坏，且只坏一点点时）：rank-k 更新重正交化 MGS 的 Q（[R16]，SIMAX 2004，DOI 10.1137/S0895479803424347，标题即 "a posteriori"）。但 k 稍大成本就逼近重做，价值有限。

### 5.2 fallback 策略（三级 + 一个「不要再修」的判断）

```
L0  CholeskyQR2            κ(V) ≲ 3e3        最省同步（1 reduce + 1 broadcast）
     │  测 ‖VᵀV−I‖_F
L1  CGS2 或 DCGS2          κ(V) ≲ 1/(c₄u)    仍便宜，容忍度高 2~3 个数量级
     │  测 ‖VᵀV−I‖_F
L2  分块 Householder QR    κ 无关            最后的正交化手段
     │  测 ‖VᵀV−I‖_F 与 ‖(I−QQᵀ)AQ‖_F
L3  **停止正交化**：若 L2 之后 ‖(I−QQᵀ)AQ‖_F 仍 > 1e-4‖A‖_F
    ⇒ 子空间错了，任何后处理都无效 ⇒ 回退到「重算子空间」（RR 精修 / 联合精修 / 子空间迭代）
```

**为什么 L3 要写成「停止」而不是「继续修」**：§2.3 的两个恒等式给出上界 —— 给定 Q，`‖A−VΘVᵀ‖` 的最小值就是 `‖(I−QQᵀ)AQ‖`。**这个量只依赖 Q 的列空间，不依赖 Q 有多正交。** 换句话说：判据②已由 L2 修到 `~1e-6`，若③还超标，那一定是 Q 的**空间**错了，继续正交化只会让 Q 距离 V 更远（前向误差 ~κu），把③弄得更糟。这是把 Dhillon 的定性教训变成可执行的判决条件。

**代价**：每级检查 = 1 次 syrk（1.7e7）+ 1 次 `AQ`（1.7e7）+ 1 次残差 Frobenius（2.2e7）≈ 5.6e7 flop ≈ 0.1~0.3 ms。相对一次 eigh 的主成本可以忽略。

---

## §6 总表：手段 × 精度 × 代价 × 同步 × 会不会毁残差

n = 256、fp32 口径（`n·u=1.53e-5`，`n·eps=3.05e-5`，目标 `1e-4`）。flop 里 `n³ ≈ 1.7e7`。

| 手段 | 正交性精度（`‖I−QᵀQ‖`） | 代价（flop） | 同步需求 | 会不会毁判据③残差 |
|---|---|---|---|---|
| MGS 一遍 | `c₁uκ/(1−c₁uκ)`：κ=1e4 时 ~1e-3（**挂**） | ~2n³ (3.4e7) | 1 归约/列 | 会（且可能配对错位） |
| CGS 一遍 | `~c·u·κ²`：κ=1e3 时 ~1e-1（**必挂**） | ~2n³ | 1 归约/列（可批量） | 会 |
| **CGS2（两遍）** | `O(u)`，需 `c₄uκ<1`；**κ 容忍度最高的廉价法** | ~4n³ (6.7e7) | 3 归约/列（**DCGS2 降到 1**） | 会（正交化本身不改空间，但也不改残差） |
| **CholeskyQR2** | `O(u)`，**仅 κ ≲ 3~4e3** | ~2n³ (3.4e7) | **1 reduce + 1 broadcast 全程** | 会 |
| **分块 Householder QR** | `c₂(m,n)u`，**κ 无关** ← 最稳 | **4/3n³ (2.2e7)** ← 最省 | n/b 阶段，每阶段 1~2 次 | 会（②绿③可能红） |
| TSQR（树形 QR） | 与 Householder 同级（"just as stable"） | ~2n³ | **#msg = log P** | 同上 |
| Newton–Schulz（4 遍） | 地板 ~`n·u`≈3e-5（余量仅 3×），**不能修秩亏** | ~8n³ (1.3e8) | 每遍 2 个 gemm ⇒ 2~4 次 | 会（纯正交，残差不动） |
| Newton / QDWH（极分解） | backward stable **仅 κ ≤ u^{-1/2}≈4e3**；QDWH 还要列主元 QR | ≳ (s+1)n³，s~4 ⇒ 8.5e8 | 高（每步解线性系统） | 会 |
| Löwdin / 对称正交化 | ≡ 极分解（[R22]），精度同极分解 | 同极分解 | 同极分解 | 会 |
| **正交化 + Rayleigh–Ritz** | **②完全由正交化决定，RR 零影响** | +2n³ (3.4e7) | 2~3 次 | **不会——它是把③做到该子空间的最优** |
| **Ogita–Aishima 联合精修 (X,D)** | 正交性到 `O(u²)`（需双倍精度） | ~4n³ / 轮 (6.7e7) | 每轮 3~4 次 | **不会——同时把③拉回** |
| 簇两步法（精修→shift→精修） | 子空间到 `O(u²)`，簇内靠 shift 拉开 | ~2×(4n³) | 视实现 | **不会** |
| 1 步 NS 抛光（`G=VᵀV` 用 EFT 算） | 把 1e-6 → ~1e-12（地板 √n·u≈1e-6） | 2 个 gemm (3.4e7) | 2 次 | 不会（极小的正交内变换） |

---

## §7 我们 n = 15/16/50/64/200/256 分别该用哪种

前提：判据②的硬约束是 `√(Σ(g_ij−δ_ij)²) ≤ 1e-4`；fp32 表示本身的地板是 `~√n·u`（n=256 时 ≈1e-6），最坏解析界 `n·u`（≈1.5e-5，`eps` 口径 3.05e-5）。

| n | `n·u`（余量） | 推荐正交化 | 推荐流程 | 说明 |
|---|---|---|---|---|
| **15** | 8.9e-7（112×） | **CGS2**（或直接 MGS 一遍也行） | `V` 列均衡 → CGS2 → RR → 归一化 | 余量巨大，任何方法都过；选 CGS2 只为「零思考」 |
| **16** | 9.5e-7（105×） | **CGS2** | 同上 | 同上；n≤16 时 Householder 的 16 阶段也无所谓，但没必要 |
| **50** | 3.0e-6（33×） | **CGS2**（默认）/ 分块 Householder（若 κ>1e4） | 列均衡 → 测 κ → CGS2 → RR | κ(V) 一般不会失控；先归一化列是关键一招 |
| **64** | 3.8e-6（26×） | **CGS2** / 分块 Householder | 同上 | 同上 |
| **200** | 1.2e-5（8.3×） | **分块 Householder QR**（安全默认）或 CGS2 | 列均衡 → 分块 Householder → RR → 1 步 NS 抛光 | 余量已到 8×，不要再赌 MGS |
| **256** | **1.5e-5（6.5×）**；`eps` 口径 3.05e-5（**3.3×**） | **分块 Householder QR**（唯一 κ 无关）+ **1 步 EFT-NS 抛光** | 见下 | 余量 3~6×，**必须**用最稳的那一个 |

**n=200/256 的完整流程（建议写进 kernel）**

```
1) 列均衡：v_j ← v_j / ‖v_j‖                 （van der Sluis，[R2]；把 MGS/CGS2 界里的 κ 换成 min_D κ(AD)）
2) 测一次 ‖I − VᵀV‖_F 与 σ_min/σ_max 的粗估计（用 G=VᵀV 的对角/极小特征值）
3) 分块 Householder QR（块宽 b=32~64，WY 形式）→ Q          ② 由 c₂·n·u 保证，κ 无关 [R3]
4) H = QᵀAQ（2 gemm）；eigh(H) → Z,Θ；V = QZ              ③ 变成 ‖(I−QQᵀ)AQ‖（该子空间最优）
5) 判据③检查：若 ‖(I−QQᵀ)AQ‖_F > 1e-4‖A‖_F ⇒ 子空间错了，走 L3（重算子空间）
6) 1 步 NS 抛光（可选，为了余量）：
      G = VᵀV 用 Dot2（EFT 双字 fp32，[R12]）算 → V ← V·(3I − G)/2
      把 1e-6 拉到 ~1e-12；地板受 V 的 fp32 表示限制 ≈ √n·u/2 ≈ 1e-6
7) 若还想要 10× 余量：把 V 存成双字 fp32（2 个 word，256² × 8B = 512 KB）
   ⇒ ②的有效 u 从 6e-8 降到 ~3.6e-15，②彻底不再是问题（代价：gemm flop ×4~9）
```

**两句话总结 §7**：
- **n ≤ 64：CGS2 + RR 就够，随便过**（余量 26~112×）。
- **n ≥ 200：必须换 κ 无关的正交化器（分块 Householder），并且不要再指望「只修 Gram」**——②能修到 1e-6，但③必须靠 RR 的投影恒等式来判定，超标就是子空间错了。

---

## §8 未证实 / 查不到清单（严禁当成结论使用）

**A. 查不到（明确空缺）**
1. **没有任何昇腾 / Ascend 910B / CANN 上的正交化 kernel 文献**。检索到的相关结果全是 FHE 算子库、算子竞赛复盘、架构说明文档（例如 gitcode/AtomW 上的算子仓库、Huawei CANN Kit 架构页），**没有一篇讲 eigenvector 正交化**。§4.3 的 AIV 成本/同步估算是我的推演，**不是文献**。
2. **没找到「正交化会放大原始误差」的显式定理原文**（Sun 1991 BIT 的 QR 舍入界 / Stewart 的 QR 扰动理论）。§1.6 第 1 条只有二手依据（[R3] 的不等式 + [R2] 的秩亏判据），**前向误差 `~κ(V)u` 这个具体式子我没有拿到原始定理**。
3. **没找到「特征向量正交化 vs 残差」的定量折中理论**。只有 Dhillon 1998 的定性/构造性讨论（[R7]）。「是否存在某种 Pareto 最优」这个问题文献里没答案。
4. **没找到专门的「Sylvester 方程精修特征向量」单篇**（我搜到的都是 Ogita 系列的 2×2 逐元素形式，它等价但不是标准 Sylvester 求解器）。§2.2 我只写「逐元素 Sylvester 型约束」，不写「解 Sylvester 方程」。

**B. 有元数据但**没有读全文**
5. [R13] DGKS 1976：AMS 的 PDF 下载失败（连接被重置），只有 DOI + 二次文献对 `η<1/√2` 判据的转述。
6. [R15] Giraud–Langou 2003、[R16] rank-k 2004：只有 DOI/摘要级。**[R16] 的作者名单我没查到**（S2 API 429、SIAM 页 403），因此文中只按标题+DOI+年份引用。
7. [R19] Knyazev–Osborn 2002（RR 最优误差界）、[R20] arXiv:2203.10879（Schur 精修）、[R21] Higham–Mary 2022（Acta Numerica 混合精度综述）：都只有标题/摘要级，**未读正文**。
8. [R17] Polar Express 我读的是 arXiv v5（2026-05-04）；**ICLR 2026 的正式版页面未取**。

**C. 数字/常数的置信度**
9. **Householder QR 的常数 `c₂(m,n)` 具体形式未拿到**。我只确认了「`‖Q̂ᵀQ̂−I‖_F ≤ c₂(m,n)u`、与 κ 无关」这个形式（[R3] 2020），**没有** Higham ASNA 第 19 章的显式多项式（书没在手边）。
10. **Giraud Thm 2 的常数 `c₄` 大小未拿到** ⇒ 我**无法**给出 fp32 下 CGS2 的确切 κ 阈值（只写「≈1/(c₄u)，比 CholeskyQR2 高一到两个数量级」）。§7 表格里 `κ ≲ 1/(c₄u)` 只是形式表达。
11. **`‖VᵀV−I‖ = 1.8e5` 的诊断是我的推断**（依据 [R2] 的秩亏判据 + [R7] 的相消机理），**没有在 910B 上复现验证**。
12. NS 地板「几倍 `n·u`」是我用 `E←(3/4)E²` 的传播 + 每步注入 `O(nu)` 推的；**没有找到直接测量 fp32 NS 地板的论文**。文献只给到定性（Chen–Chow 2014 的"not converge all the way to machine precision"，经 [R17] 转述）。
13. Ogita 联合精修**要求每轮双倍工作精度**（原文明确）。用 EFT 双字 fp32 在 AIV 上模拟的**实际精度与成本我未验证**；[R12] 保证的是「一个工作精度达到两倍工作精度的误差界」，但那是针对 sum/dot 的，**整条精修链的误差传播我没验**。
14. §2.3 的两个恒等式是我自己推的（Frobenius 酉不变 + `(I−QQᵀ)AQ` 投影），**不是引用**；它们在数学上可直接验证，但若要与文献对齐需补一条 RR 的 a posteriori 界（[R19] 本可担此任，但我没读正文）。

---

## 参考文献（按出现顺序）

- **[R1]** L. Giraud, J. Langou, M. Rozložník, J. van den Eshof, *Rounding error analysis of the classical Gram-Schmidt orthogonalization process*, Numerische Mathematik（CERFACS TR-PA-04-77, 2004-08 投稿；期刊版 2005）— Theorem 1（CGS 损失 ~κ²）、Theorem 2（两遍即够，前提 `c₄uκ<1`）。PDF: https://icl.utk.edu/files/publications/2005/icl-utk-250-2005.pdf
- **[R2]** Å. Björck, *Gram-Schmidt Orthogonalization: 100 Years and More*（Householder Symposium 讲义版，2008）— MGS 界 `‖I−Q̄ᵀQ̄‖₂ ≤ c₁uκ₂(A)/(1−c₁uκ₂(A))`；「`cκ₂(A)u<1` 否则数值秩亏」；van der Sluis 列均衡定理。PDF: https://www.cis.upenn.edu/~cis6100/Gram-Schmidt-Bjorck.pdf
- **[R3]** N. J. Higham, *What Is a QR Factorization?*（博客，2020-11-10）— MGS: `c₁(m,n)κ₂(A)u`；Householder/Givens: `c₂(m,n)u`（κ 无关）；CholeskyQR 不推荐；polar factor 比 Q 贵。URL: https://nhigham.com/2020/11/10/what-is-a-qr-factorization/
- **[R4]** Y. Yamamoto, Y. Nakatsukasa, Y. Yanagisawa, T. Fukaya, *Roundoff error analysis of the CholeskyQR2 algorithm*, ETNA 44 (2015) 306–326 — 一遍 CholeskyQR 为 `O(κ²u)`；两遍在 `κ ≤ O(u^{-1/2})` 时两者皆 `O(u)`；「整个分解只需一次 reduce 与 broadcast」。PDF: https://etna.ricam.oeaw.ac.at/vol.44.2015/pp306-326.dir/pp306-326.pdf
- **[R5]** Y. Nakatsukasa, N. J. Higham, *Backward stability of iterations for computing the polar decomposition*, SIAM J. Matrix Anal. Appl. 33(2):460–479（2012/2013）— NS 只是条件稳定（`‖X₀‖₂` 安全小于 √3 才 backward stable）；QDWH 需带列主元 Householder QR + 行排序；数值实验集排除 `κ>u^{-1/2}`。PDF: https://eprints.maths.manchester.ac.uk/1839/1/SML000460%281%29.pdf
- **[R6]** N. J. Higham, *Computing the polar decomposition — with applications*, SIAM J. Sci. Stat. Comput.（1986）— Newton 迭代二次收敛、加速参数、收敛判据用「u 的小倍数」、代价 `(s+1)n³`。PDF: https://eprints.maths.manchester.ac.uk/694/1/high86p.pdf
- **[R7]** I. S. Dhillon, *Current inverse iteration software can fail*（1998-02-15）— 双目标（小残差 vs 正交性）；精确算术下的配对失败（Example 4.1, Chandrasekaran）；正交化导致相消；Rayleigh 商配对补救；Wilkinson 引语。PDF: https://www.cs.utexas.edu/users/inderjit/public_papers/invit_fail.pdf
- **[R8]** T. Ogita, K. Aishima, *Iterative refinement for symmetric eigenvalue decomposition*, Jpn. J. Ind. Appl. Math. 35(3):1007–1035（2018）；preprint METR 2016-11（2016-06）— `X=X̂(I+E)` 的联合线性化、逐元素 2×2 系统与闭式解、`λ̃_i = s_ii/(1−r_ii)`、二次收敛、**每轮需双倍工作精度**、与 Newton–Schulz 的关系（Remark 2）。PDF: https://www.keisu.t.u-tokyo.ac.jp/data/2016/METR16-11.pdf
- **[R9]** T. Ogita, K. Aishima, *Iterative refinement for symmetric eigenvalue decomposition II: clustered eigenvalues*, Jpn. J. Ind. Appl. Math.（2019，DOI 10.1007/s13160-019-00348-4）— 簇识别阈值 `δ=ρ·max|s_ij|`、两步法（精修 → 对角 shift 拉开间隔 → 精修）、Davis–Kahan 单向量/子空间两版。开放获取 PDF: https://d-nb.info/1181304709/34
- **[R10]** D. Bielich, J. Langou, S. Thomas, K. Świrydowicz, I. Yamazaki, E. G. Boman, *Low-Synch Gram-Schmidt with Delayed Reorthogonalization for Krylov Solvers*, arXiv:2104.01253（2021）— CGS2 需 3 次全局归约/迭代，DCGS2 仅 1 次；flop: CGS=`2mn²`、CGS2=`4mn²`；MGS 损失 `O(ε)κ(A)`，CGS2 为 `O(ε)`。URL: https://arxiv.org/abs/2104.01253
- **[R11]** J. Demmel, L. Grigori, M. Hoemmen, J. Langou, *Communication-optimal parallel and sequential QR and LU factorizations*, arXiv:0806.2159（2008；SIAM J. Sci. Comput. 2012）— TSQR「just as stable as Householder QR」；#messages = `log P`，比 ScaLAPACK PDGEQRF 少 `2n` 倍。URL: https://arxiv.org/abs/0806.2159
- **[R12]** T. Ogita, S. M. Rump, S. Oishi, *Accurate Sum and Dot Product*, SIAM J. Matrix Anal. Appl. 26(5)（2005）— EFT（TwoSum/TwoProduct/Dot2）：仅用一个工作精度即达到「两倍或 K 倍工作精度」的误差界。PDF: https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf
- **[R13]** J. W. Daniel, W. B. Gragg, L. Kaufman, G. W. Stewart, *Reorthogonalization and stable algorithms for updating the Gram-Schmidt QR factorization*, Math. Comp. 30 (1976) 772–795，DOI 10.1090/S0025-5718-1976-0431641-8 — **仅 DOI 级，未读全文**（PDF 下载失败）
- **[R14]** Cs. J. Hegedüs, *Reorthogonalization Methods Revisited*, Acta Polytechnica Hungarica 12(8)（2015）— 用 Rutishauser 的 `η` 重建「twice is enough」证明、给出重正交化后有效位数估计。PDF: https://acta.uni-obuda.hu/Hegedus_64.pdf
- **[R15]** L. Giraud, J. Langou, *A Robust Criterion for the Modified Gram–Schmidt Algorithm with Selective Reorthogonalization*, SIAM J. Matrix Anal. Appl.（2003），DOI 10.1137/S106482750340783X — **仅 DOI/摘要级**
- **[R16]** *A Rank-k Update Procedure for Reorthogonalizing the Orthogonal Factor from Modified Gram–Schmidt*, SIAM J. Matrix Anal. Appl.（2004），DOI 10.1137/S0895479803424347 — **仅 DOI/摘要级，作者名单未查到**
- **[R17]** N. Amsel, D. Persson, C. Musco, R. M. Gower, *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm*, arXiv:2505.16932（v1 2025-05-22，v5 2026-05-04；ICLR 2026）— §3.4 有限精度处理；§1 转述 Chen & Chow 2014 的「NS 无法收敛到机器精度」观察；§4.3 抛光精度消融（5~6 遍之后收益饱和）。URL: https://arxiv.org/abs/2505.16932
- **[R18]** E. Carson, *What do we know about block Gram-Schmidt?*（讲义幻灯片，ENLA/seminar）— Jalby–Philippe 1991：BMGS∘MGS 为 `εκ²`、BMGS∘MGS+ 为 `εκ`；"No existing proof of the loss of orthogonality in BCGS"；BCGS 实测不保证 `O(εκ)`；低同步版本「每列一次同步」。PDF: https://www2.karlin.mff.cuni.cz/~carson/ppt/ENLA_Carson.pdf
- **[R19]** A. V. Knyazev, J. E. Osborn, *Optimal a priori error bounds for the Rayleigh–Ritz method*, Math. Comp.（2002），DOI 10.1090/S0025-5718-02-01435-7 — **仅 DOI 级，未读正文**
- **[R20]** *Iterative Refinement of Schur decompositions*, arXiv:2203.10879 — **仅标题/摘要级，未读正文**（只作为「Newton 型精修」存在性的旁证，正文未引用）
- **[R21]** N. J. Higham, T. Mary, *Mixed precision algorithms in numerical linear algebra*, Acta Numerica 31 (2022) 347–414 — **仅元数据级，未读正文**
- **[R22]** A. R. Naidu, *Centrality of Löwdin orthogonalizations*, arXiv:1105.3571（2011）— 摘要明确「the polar decomposition is presented in the symmetric orthogonalization」。URL: https://arxiv.org/abs/1105.3571
- **[R23]** *Norm and trace estimation with random rank-one vectors*, arXiv:2004.06433（2020）— 摘要：「少量矩阵-向量乘通常足以获得范数的相当好的估计」；用于 §5.1 的哨兵估计器。URL: https://arxiv.org/abs/2004.06433

---

*文件生成：2026-11-04（Asia/Shanghai）。所有 URL 均在本次会话中实际访问；PDF 一律用 `pdftotext -layout -enc UTF-8` 提取，未使用 Adobe Acrobat。*
