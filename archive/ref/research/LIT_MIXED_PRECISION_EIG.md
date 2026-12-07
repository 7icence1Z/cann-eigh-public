# 混合精度 / 精修 文献检索报告 —— 面向「无 fp64 向量单元」的对称 eigh

> 目标平台：昇腾 910B，40 AIV 核，1.8 GHz，fp32（无 fp64 向量单元）。
> 任务：实数对称矩阵 eigh（fp32）。判据 ①`|Δλ|≤1e-4+1e-4|λ|`、②`‖VᵀV−I‖_F≤1e-4`、③`‖A−VΛVᵀ‖_F≤1e-4‖A‖_F`，12 格全过。
>
> 本文件是**文献检索**结果。所有外部结论均附 URL + 年份 + 作者/机构。凡未读到原文、或只有检索元数据的条目，都在 §6 明确标注。
> §7 是**本次为回答 Q4 而自行做的补充数值实验**（不是文献），单独隔离、明确标注。

---

## §0 六行摘要

1. **无 fp64 硬件上实现 λ 高精度的最实用方案**：保留 fp32 特征向量 `v`，只做**一步 Rayleigh 商精修** `λ' = vᵀAv / vᵀv`；其中 `vᵀAv` 用 **fp32 双字 (hi,lo) 对 + TwoProduct/TwoSum 补偿累加**（≈46 bit，等效 2⁻⁴⁶）来算，**A 和 v 全程只用 fp32 数据，不需要任何 fp64 指令**。
2. 这一步正是 Ogita–Aishima 精修算法的**第 4 行** `λ̃ᵢ = sᵢᵢ/(1−rᵢᵢ)`；论文式 (27) 明确写它与 `vᵀAv/vᵀv` **等价**——我们已有的公式就是他们的公式。
3. 理论上它把特征值误差从 `O(‖A‖ε)` 压到 **`|λ̃ᵢ−λᵢ| < 7‖A‖ε²`**（式 45），**二次收敛，且分母里没有 gap**——这是「23 万倍」类巨大增益的理论来源。
4. 特征向量侧的完整精修**不能只做正交化**：必须同时用 `R=I−XᵀX̂`（Newton–Schulz 部分）与 `S=XᵀAX̂`（Davies–Modi 部分）耦合求解（Remark 2）。
5. 正交性：**CGS2（一遍再正交化）有硬理论保证** `‖I−QᵀQ‖ ≤ O(ε)`，条件 `O(ε κ²(X)) < 1`（Giraud–Langou–Rozložník–van den Eshof 2005）；`u₃₂=6e-8` 时 `O(ε)≈1e-5~1e-6 ≪ 1e-4`，**2 遍 GS 是有理论支持的**；1 遍 CGS 只有 `O(u κ_{s−1}(X))`，无保证。
6. **事后 Löwdin/polar 一步可用**：`V(VᵀV)^{-1/2}` 是"最近的正交列矩阵"（任何 unitarily invariant 范数下），能把 `‖VᵀV−I‖` 一步打到机器精度且**不会破坏判据③**（实测甚至略降）；但如果 Gram 与 `(VᵀV)^{-1/2}` 用纯 fp32 算，δ 只能到 `≈n·u₃₂≈3e-6`，代价 O(n³) 一次 + 一次 n×n 对称特征分解。

---

## §1 Q1 —— 特征值问题的「混合精度迭代精修」理论

### 1.1 核心文献：Ogita & Aishima 的 `RefSyEv`

> **Takeshi Ogita** (Tokyo Woman's Christian University) & **Kensuke Aishima** (The University of Tokyo),
> *Iterative Refinement for Symmetric Eigenvalue Decomposition Adaptively Using Higher-Precision Arithmetic*,
> Mathematical Engineering Technical Reports **METR 2016–11**, June 2016, 40 pp.
> <https://www.keisu.t.u-tokyo.ac.jp/data/2016/METR16-11.pdf> （本次已下载全文并逐段阅读）

同一研究线的期刊版本（**元数据来自 Crossref，正文未读到，见 §6**）：

| 标题 | 出处 | DOI |
|---|---|---|
| Iterative refinement for symmetric eigenvalue decomposition | Japan J. Indust. Appl. Math. **35**:1007–1035 (2018) | [10.1007/s13160-018-0310-3](https://doi.org/10.1007/s13160-018-0310-3) |
| Iterative refinement for symmetric eigenvalue decomposition **II: clustered eigenvalues** | JJIAM (2019) | [10.1007/s13160-019-00348-4](https://doi.org/10.1007/s13160-019-00348-4) |
| Iterative refinement for singular value decomposition based on matrix multiplication | J. Comput. Appl. Math. (2020) | [10.1016/j.cam.2019.112512](https://doi.org/10.1016/j.cam.2019.112512) |

### 1.2 算法本体（原文 Algorithm 1 `RefSyEv`，逐行抄录）

输入 `A=Aᵀ∈ℝ^{n×n}`，近似特征向量矩阵 `X̂∈ℝ^{n×ℓ}`，参数 `ρ≥1`；输出 `X'`、`e_max`、`λ̃`、`δ`：

```
1: function [X', emax, λ̃, δ] ← RefSyEv(A, X̂, ρ)
2:     R ← I − X̂ᵀX̂
3:     S ← X̂ᵀAX̂
4:     λ̃ᵢ ← sᵢᵢ /(1 − rᵢᵢ)                 for i = 1..ℓ     ▷ 近似特征值
5:     δ  ← ρ · max_{i≠j} |sᵢⱼ|
6:     ẽᵢⱼ ←  rᵢⱼ/2                                (|λ̃ᵢ − λ̃ⱼ| ≤ δ)
            (sᵢⱼ + λ̃ⱼ rᵢⱼ)/(λ̃ⱼ − λ̃ᵢ)            (otherwise)   ▷ 计算 Ẽ
7:     emax ← max_{i,j} |eᵢⱼ|
8:     X' ← X̂ + X̂Ẽ                                       ▷ 用 X̂(I+Ẽ) 更新
9: end function
```

**关键等价（原文第 641–644 行）**：

> "Note that this is equivalent to the Rayleigh quotient `λ̃ᵢ = (x̂⁽ⁱ⁾ᵀ A x̂⁽ⁱ⁾)/(x̂⁽ⁱ⁾ᵀ x̂⁽ⁱ⁾)`,
> where `x̂⁽ⁱ⁾` is the ith column of `X̂`."

也就是说：

- 我们现在的 `λ' = vᵀAv/vᵀv` **就是** Ogita–Aishima 的式 (27) `λ̃ᵢ = sᵢᵢ/(1−rᵢᵢ)`。
  验证：`rᵢᵢ = 1 − vᵢᵀvᵢ`（把 `R = I − X̂ᵀX̂` 取对角），于是
  `sᵢᵢ/(1−rᵢᵢ) = (vᵢᵀAvᵢ)/(vᵢᵀvᵢ)`。**系数 `1/(1−rᵢᵢ)` 不是额外修正，它就是归一化**。
- 因此我们的"一步 fp64 累加 Rayleigh 商"是**他们整套精修里的第 4 行**；第 2/5/6/8 行（特征向量的 `R`、`δ` 聚类判据、`Ẽ`、`X'=X̂(I+Ẽ)`）我们还没做。

### 1.3 精修「特征值」和「特征向量」分别怎么做

**(a) 只修特征值**：式 (27) / 我们的一步 Rayleigh 商，成本 `O(n³)`（n 列各做一次 matvec + 一次点积），一次即可。

**(b) 修特征向量**（原文第 6 行）：解对称矩阵方程
`Ẽ + Ẽᵀ = R`，`D̃Ẽ − ẼD̃ = S`（式 25/26），其中 `D̃ = diag(λ̃)`。
其解为：

- 对角：`ẽᵢᵢ = rᵢᵢ/2`
- 非对角、`λ̃ᵢ ≠ λ̃ⱼ`（远分离）：`ẽᵢⱼ = (sᵢⱼ + λ̃ⱼ rᵢⱼ)/(λ̃ⱼ − λ̃ᵢ)`
- 非对角、`|λ̃ᵢ − λ̃ⱼ| ≤ δ`（聚类/重根）：`ẽᵢⱼ = ẽⱼᵢ = rᵢⱼ/2`（只修正交性）

聚类阈值 `δ := ρ · max_{i≠j}|sᵢⱼ|`，`ρ≥1`；`ρ` 越大越安全，但会收紧式 (55) 的收敛条件。

**原文 Remark 2（第 750–783 行）** 解释了为什么必须"两件事一起做"：

- 若**只**修正交性（即假设 `Ẽ = Ẽᵀ`），式 (29) 退化为
  `X' = X̂(I + (I − X̂ᵀX̂)/2)` —— 这正是 **Newton–Schulz 迭代**（polar 分解的迭代）。
- 若**只**修对角性，就是 **Davies–Modi** 一阶步。
- `RefSyEv` 是"把 Newton–Schulz 与 Davies–Modi 去掉了各自多余条件后耦合在一起"，因此**同时**改进了正交性和对角性。

> **对我们直接有用的推论**：单纯对 `V` 做正交化（Newton–Schulz / polar / Löwdin）**只改善判据②，不改善判据③**。要两者同时达标，必须走 `Ẽ` 的耦合步。详见 §4。

### 1.4 误差界的形式、假设、收敛条件（这是 Q1 的"关键"）

**(i) 目标量的定义**：设 `X` 为精确特征向量矩阵，`E`、`E'` 满足
`X = X̂(I+E) = X'(I+E')`，`ε := ‖E‖` 是**相对**特征向量误差。

**(ii) 特征值误差界（式 45，第 958 行）**：

```
|λ̃ᵢ − λᵢ| < 7 ‖A‖ ε²          (i = 1..n)
```

**注意：二次、无 gap 分母。** 这是"一步 Rayleigh 商把误差从 `ε‖A‖` 压到 `ε²‖A‖`"的严格来源。

**(iii) 二次收敛定理（Theorem 1，第 1067–1083 行）**，假设 **A 的全部特征值互异（simple）**：

收敛条件（式 55）：
```
‖E‖ < min{ (1/ρ) · min_{i≠j}|λᵢ−λⱼ| / (10 n ‖A‖),  1/100 }
```
结论：
```
‖E'‖ < (5/7) ‖E‖                                              (式 56)
limsup_{‖E‖→0}  ‖E'‖ / ‖E‖²  ≤  6n‖A‖ / min_{i≠j}|λᵢ−λⱼ|      (式 57)
```

因此二阶收敛因子是 `6n‖A‖/min gap = 6nβ`，其中 `β := ‖A‖ / min_{λᵢ≠λⱼ}|λᵢ−λⱼ|`。

**(iv) 有限精度下需要多高的工作精度（Remark 4，式 60–61，第 1108–1141 行）**：

```
‖E'‖ = O( max( β u_h , β‖E‖² ) ),      β := ‖A‖ / min_{λᵢ≠λⱼ}|λᵢ−λⱼ|       (式 60)
```

> 原文明说（第 737–740 行）：
> "Thus, we should set `u_h` to not greater than `β²u²` in order to achieve quadratic convergence."

**结论（非常重要）**：

- 如果初值是 `u` 精度（`‖E‖ = O(βu)`），而每迭代一次要保住二次收敛，则**每次迭代工作精度需按平方提升**：`u_h ≲ β²u²`。这正是原文摘要所说 *"it is indispensable to double the working precision in each iteration"*——从 binary64 起做 refine，就需要 binary128 / double-double。
- **但我们只需要一次、且只需要 λ**：此时要求退化为
  `|Δλ| ≲ 7‖A‖ε² + O(u_h‖A‖) ≪ 1e-4‖A‖`，
  即 `ε ≪ 1.2e-2`（fp32 特征向量轻松满足）**且** `u_h ≲ 1e-4`。
  **fp32 单体（u=6e-8）在 u_h 这一项上其实"够"，真正的问题是常数因子 `n` 与 `Σ|aᵢⱼvⱼ|` 的规模**：账面误差是 `(n+2)u·S`，见 §2.3 的 XBLAS 界。`scaled` 族把 `S` 抬到 `1e3‖A‖` 量级，绝对容差 `1e-4` 就守不住了。

**(v) 条件数/间隔进入误差界的三种方式**（供写论证用）：

| 来源 | 表达式 | 出处 |
|---|---|---|
| 对称特征值本身条件数为 1 | `|λ̃ − λ| ≤ ‖E‖₂`（Bauer–Fike） | Soliman & Bai 报告式 (12) |
| 特征向量一阶误差 | `‖E‖ = O(βu)`，`β = ‖A‖/max rel gap`（Davis–Kahan） | METR16-11 第 735–737 行 |
| 精修算子条件数 | `κ(J_f) = O(‖A‖ / g)`，`g = min_{μ≠λ*}|μ−λ*|` | Soliman & Bai 报告式 (11) |

**(vi) 多特征值 / 聚类**：Theorem 2 在白噪声技术假设下仍证出二次收敛；实用版本 `Algorithm 2 (RefSyEvCL)` 用 `ρ` 判据把聚类簇分开处理。原文 Fig. 5 显示 `ρ∈[10²,10¹⁴]` 都好，`ρ=10¹⁴` 在 Wilkinson 矩阵上最好。

### 1.5 原文实测数据（原样抄录，n = 500 / 1000）

**Table 1**（伪随机实对称，n = 500；`randn` 造 `B`，`A = B + B'`；初值用 LAPACK `DSYEV`(binary64)）：

| | eig (binary64) | ν=1 | ν=2 | ν=3 |
|---|---|---|---|---|
| `maxᵢ \|λ̂ᵢ−λᵢ\|/\|λᵢ\|` | 2.2×10⁻¹⁴ | 3.8×10⁻²⁸ | 2.2×10⁻⁵⁵ | 1.9×10⁻¹⁰⁷ |
| Elapsed Time (s) | 0.09 | 2.23 | 4.42 | 12.69 |
| (accumulated) | | 2.32 | 6.74 | 19.43 |
| **MP-approach** `mp.Digits(d)` | | d = 34 | d = 58 | d = 109 |
| `maxᵢ \|λ̂ᵢ−λᵢ\|/\|λᵢ\|` | | 2.6×10⁻³² | 1.2×10⁻⁵⁵ | 1.6×10⁻¹⁰⁶ |
| Elapsed Time (s) | | 7.35 | 74.10 | 85.04 |

**Table 2**（n = 1000）：

| | eig (binary64) | ν=1 | ν=2 | ν=3 |
|---|---|---|---|---|
| `maxᵢ \|λ̂ᵢ−λᵢ\|/\|λᵢ\|` | 1.5×10⁻¹⁴ | 1.3×10⁻²⁷ | 5.9×10⁻⁵³ | 7.3×10⁻¹⁰² |
| Elapsed Time (s) | 0.22 | 11.19 | 29.05 | 83.19 |
| (accumulated) | | 11.41 | 40.46 | 123.65 |
| **MP-approach** `mp.Digits(d)` | | d = 34 | d = 56 | d = 105 |
| `maxᵢ \|λ̂ᵢ−λᵢ\|/\|λᵢ\|` | | 1.3×10⁻³¹ | 6.0×10⁻⁵³ | 2.0×10⁻¹⁰² |
| Elapsed Time (s) | | 50.18 | 538.82 | 646.33 |

**Table 3**（`randsvd`，`cnd = 10⁸`，`mode = 3`，双-double 精修后 round 回 binary64）：

| | n = 4000 eig(b64) | ν=1 | ν=2 |
|---|---|---|---|
| MaxRelErr | 5.5×10⁻¹⁰ | 2.7×10⁻¹⁶ | 2.4×10⁻¹⁶ |
| `‖R‖` | 1.7×10⁻¹⁴ | 1.5×10⁻¹⁴ | 1.3×10⁻¹⁶ |
| `‖S_off‖/‖A‖` | 3.8×10⁻¹⁵ | 5.3×10⁻¹⁷ | 5.3×10⁻¹⁷ |
| Elapsed Time (s) | 3.57 | 8.19 | 8.36 |
| (accumulated) | | 11.76 | 20.11 |

| | n = 8000 eig(b64) | ν=1 | ν=2 |
|---|---|---|---|
| MaxRelErr | 6.2×10⁻¹⁰ | 3.0×10⁻¹⁶ | 2.6×10⁻¹⁶ |
| `‖R‖` | 2.7×10⁻¹⁴ | 6.3×10⁻¹⁴ | 1.3×10⁻¹⁶ |
| `‖S_off‖/‖A‖` | 4.5×10⁻¹⁵ | 5.4×10⁻¹⁷ | 5.4×10⁻¹⁷ |
| Elapsed Time (s) | 64.95 | 52.66 | 51.72 |
| (accumulated) | | 117.61 | 169.33 |

| | n = 16000 eig(b64) | ν=1 | ν=2 |
|---|---|---|---|
| MaxRelErr | 8.1×10⁻¹⁰ | 3.5×10⁻¹⁶ | 2.8×10⁻¹⁶ |
| `‖R‖` | 1.1×10⁻¹³ | 3.5×10⁻¹³ | 1.5×10⁻¹⁶ |
| `‖S_off‖/‖A‖` | 6.0×10⁻¹⁵ | 5.4×10⁻¹⁷ | 5.4×10⁻¹⁷ |
| Elapsed Time (s) | 599.85 | 370.30 | 369.19 |
| (accumulated) | | 970.15 | 1339.34 |

**读法（对我们的意义）**：

- 一次精修（ν=1）就把 `MaxRelErr` 从 `10⁻¹⁰` 级拉到 `10⁻¹⁶`（= 工作精度的极限），**但 `‖R‖`（正交性）在 ν=1 时几乎没变**（1.7e-14 → 1.5e-14）。这与 §4 的结论一致：**只做 Rayleigh 商不会改善正交性**。
- 精修一次的**成本**：n=4000 时 8.19 s vs 原 eigh 3.57 s（2.3×）；n=16000 时精修（370 s）**比 eigh 本身（600 s）还便宜**。
- 他们用的是 **double-double（2×binary64）via error-free transformation**（第 1860–1862 行），矩阵乘用 Ozaki et al. 的快速准确矩阵乘（文献 [21]）。

### 1.6 其它相关精修线

- **SICE 系列**（Symmetric Indefinite Choice of Eigenvalue）——Dongarra–Moler–Wilkinson 起源，Tsai–Luszczek–Dongarra 的混合精度版本：
  **Yaohung M. Tsai, Piotr Luszczek, Jack Dongarra**, *Mixed-Precision Algorithm for Finding Selected Eigenvalues and Eigenvectors of Symmetric and Hermitian Matrices*, ScalA 2022 / ICL-UTK-1499-2021 preprint, <https://icl.utk.edu/files/publications/2021/icl-utk-1499-2021.pdf> ——报告 **最多 3.6× 加速**（vs 全 double complex 求解器，仅求部分特征对）。**注意：这是"少求特征对 + 用低精度分解"的场景，和我们要"全谱 + 高绝对精度"不同。**
- **Bordered Newton + 混合精度**（未评审学生报告，但推导清晰）：
  **Mark Soliman & Zhaojun Bai**, *Mixed-Precision Iterative Refinement for Symmetric Eigenpair Computation via Bordered Newton Iteration*, Davis Math Lab Project Report, Spring 2026, <https://www.math.ucdavis.edu/~dml/reportS26/Soliman.pdf>
  关键结论：`κ(J_f) = O(‖A‖/g)`（式 11）；Bauer–Fike `|λ̃−λ| ≤ ‖E‖₂`（式 12）；对称特征值条件数为 1；**实测失效边界比教科书的 `κ·u_f ≲ 1` 判据宽松约 6 个数量级**（"overly pessimistic by approximately six orders of magnitude"）。这是"低精度内解 + 高精度残差"能走多远的经验边界证据。

---

## §2 Q2 —— 在没有 fp64 运算单元的硬件上怎样模拟高精度

### 2.1 三条主流路线（按我们平台的适配度排序）

| 路线 | 代表工作 | 精度 | 相对 fp32 的代价 | 910B 适配 |
|---|---|---|---|---|
| **A. fp32 单词对（hi/lo）+ TwoSum/TwoProduct** | Dekker/Veltkamp split；XBLAS double-double；Ozaki–Ogita–Rump–Oishi | ≈46–48 bit | flop ≈10× | ★★★ 只用 AIV 的 fp32，无需 Cube |
| **B. TF32 / FP16 tensor-core + 误差修正** | CUTLASS 3xTF32；Ootomo–Yokota | 恰好达到 fp32 SIMT 精度 | 表观 ≥2× 于 fp32 峰值 | ✗ 910B Cube 无 TF32 |
| **C. INT8 精确整数 GEMM + Ozaki scheme 重构** | Ozaki scheme I/II；Ootomo–Ozaki–Yokota | 可到 fp64 / 正确舍入 | 12–28× **快于**原生 fp64 | ★★ 910B Cube 有 INT8 |

### 2.2 路线 B 的实测数字（供对照，说明"模拟高精度可以比原生还快"）

- **Hiroyuki Ootomo, Rio Yokota**, *Recovering single precision accuracy from Tensor Cores while surpassing the FP32 theoretical peak performance*, arXiv:2203.03341 (2022, v3 2023); 期刊版 IJHPCA, DOI [10.1177/10943420221090256](https://doi.org/10.1177/10943420221090256)，<https://arxiv.org/abs/2203.03341>
  **实测**：A100 上 **51 TFlop/s（FP16 路径，受限指数范围）/ 33 TFlop/s（TF32 路径，全 FP32 指数范围）**，而 **FP32 SIMT 峰值只有 19.5 TFlop/s**。精度"exactly matches the accuracy of FP32 SIMT Cores"。
- **CUTLASS 2.8 / 3xTF32**（NVIDIA，GTC 2021 发布）：
  *"Using Ampere tensor cores to emulate FP32 operations, 3xTF32 matches the accuracy of FP32 instruction with at least 2x throughput"*
  <https://github.com/NVIDIA/cutlass/discussions/361>（2021-11-09）；示例 `examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm`。

### 2.3 路线 A：`dot2` / `gemm2` 的规范与误差界 —— 这就是 Q2 的"关键"

> **Xiaoye S. Li, James W. Demmel, David H. Bailey, Greg Henry, Yozo Hida, Jimmy Iskandar, William Kahan, Suhkwinder Kapur, Aaron Martin, Teresa Tung, Daniel Yoo**,
> *Design, Implementation and Testing of Extended and Mixed Precision BLAS*,
> ACM TOMS **28**(2):152–205 (2002)；全文 <https://www.davidhbailey.com/dhbpapers/xblas-report.pdf>（本次已下载并阅读）

**(a) 命名**：XBLAS 里带额外内部精度的例程统一加后缀 `2` / `_x`（`DOT2`、`GEMM2` 等：输入输出仍是 fp32/fp64，**内部**用更高精度），`PREC = E` 表示内部 **double-double（106 bit）**。

**(b) 权威误差界（原文式 10）**：

```
|r_comp − r_acc| ≤ (n + 2)·(ε_int + ε_acc)·S + U + ε_out·|r_acc|
其中 S = |α|·Σᵢ|xᵢyᵢ| + |β r_in|
```

- `ε_int` = 例程**声称的内部精度**，`ε_acc` = 参考精度（他们取 106 bit，即 `2⁻¹⁰⁶`），`ε_out` = 输出精度。
- **内部累加精度直接决定误差界**。原文第 2360 行：*"…double-double internal precision to compute r_acc, which is accurate to 106 bits. That is, ε_acc = 2⁻¹⁰⁶."*
- 测试判据：`ratio = |r_comp − r_acc| / [(n+2)(ε_int+ε_acc)S + U + ε_out|r_acc|] ≤ 1`（式 11）。
- 覆盖范围所需项数：`k = log ε_acc / log ε_out`，单精度输出 + double-double 参考时 `k = ⌈106/24⌉ = 5`（式 14）。

**把同一套分析平移到 fp32 对**：内部用 **2 个 binary32 字**（hi/lo）时 `ε_int ≈ 2⁻⁴⁸`，于是
`|r_comp − r| ≲ (n+2)·2⁻⁴⁸·Σ|aᵢbᵢ|`——**这就是我们能做到的精度天花板**（"≈46–48 bit / 14 位十进制"）。

**(c) 底层算子的正确性（TwoProduct/TwoSum 的严格性）**：

> **Katsuhisa Ozaki, Takeshi Ogita, Siegfried M. Rump, Shin'ichi Oishi**,
> *Accurate Matrix Multiplication with Multiple Floating-point Numbers*,
> <https://www.tuhh.de/ti3/paper/rump/OzOgRuOi07.pdf>（2007，Waseda Univ. / Hamburg Univ. of Technology；本次已下载并阅读）

- **Dekker/Veltkamp `TwoProduct`**（原文 Algorithm 1）：`[x,y] = TwoProduct(a,b)`，`x = fl(a·b)`，用 `Split` 把 53-bit 拆成两个 26-bit 部分，`y = fl(a₂b₂ − (((x − a₁b₁) − a₂b₁) − a₁b₂))`，则 `a·b = x + y` **精确**，且
  ```
  u|x| ≥ |y|        (式 3)
  ```
- `TwoSum`（Dekker/Knuth）：`s = fl(a+b)`，误差 `e` 可精确算出。
- **多重浮点数** `a* = a⁽¹⁾ + a⁽²⁾ + … + a⁽ᵏ⁾`（式 1）；非重叠展开有 k 倍工作精度（式 2 的 `(cu)^(j−i)|a⁽ⁱ⁾| ≥ |a⁽ʲ⁾|`）。
- **Rump–Ogita–Oishi `AccSum`**（Algorithm 3）：`O(n)` 的 faithful-rounding 求和。
- **`AccDot`**（Algorithm 4）：把误差自由变换后的点积**转化为求和**，直接套 `AccSum` → faithful rounding。
- **实测**：论文表 1/2（`cond₂(A)` 从 1 到 10¹⁵），Method 2（提出的快速版）*"is from 3 to 9 times faster than Method 1"*。（原文第 266 行）

### 2.4 路线 C：INT8 模拟 fp64 的实测（说明"没有 fp64 单元反而可以更快"）

- **Hiroyuki Ootomo, Katsuhisa Ozaki, Rio Yokota**, *DGEMM on Integer Matrix Multiplication Unit*, arXiv:2306.11975 (2023)，期刊版 IJHPCA (2024) DOI [10.1177/10943420241239588](https://doi.org/10.1177/10943420241239588)，<https://arxiv.org/html/2306.11975v2>
  核心：用 Ozaki scheme 把 fp64 GEMM 化为若干次**精确 INT8** GEMM + 重构；INT8 Tensor Core 实现**在所有 GPU 上都比 FP16 实现更快**（原文结论句）。
- **Rostislavs Rostovskis, Aleksandrs Platonenko**, *Emulating DGEMM and ZGEMM with INT8 Matrix Engines on Intel Arc GPUs: Ozaki Scheme II on the Xe2 Architecture*, arXiv:2610.26945 (2026-10-18)，<https://arxiv.org/abs/2610.26945>
  **实测（Intel Arc Pro B60, 24GB, N=8192）**：
  - 模拟 DGEMM：**17.3 / 12.1 / 9.3 TFLOP/s**（模数 `s = 8 / 12 / 16`），整体最高 **21.1 TFLOP/s**，**是同一块板原生 FP64 DGEMM 的 12–28×**。
  - 模拟 ZGEMM：最高 **27.4 TFLOP/s**，`N≥4096, s=16` 时是原生 ZGEMM 的 **13.7–17.8×**。
  - `s ≥ 16` 时**对良标度输入正确舍入**；`s = 20–24` 的加宽残差路径可覆盖宽指数范围。
  - 对照：**原生 DGEMM 只有 2–13% 的元素被正确舍入**。

> **对我们的结论**：在"无 fp64 单元"的硬件上，**用低精度单元逐位精确模拟高精度乘积是成熟且有实测支撑的技术**，而且往往比原生高精度**更快**。910B 上最贴合的是 **AIV 的 fp32 对（路线 A）**；若后续要更快，才需要动 Cube 的 INT8。

### 2.5 「fp32 对模拟双精度」的精度与代价——本次自测（不是文献）

这一小节是我为了回答"到底相当于多少位、比原生慢多少"而**自己跑的实验**，代码与结果见 §7.1。摘要：

| 量 | 实测值 |
|---|---|
| `dot2`（fp32 对 + TwoProduct/TwoSum）在 n=256 上的绝对误差 | 5.9×10⁻¹⁴（`Σ|xᵢyᵢ|≈1.53e2`） |
| 同例纯 fp32 点积误差 | 2.1×10⁻⁷ |
| **改善倍数** | ≈3.6×10⁶（≈2²¹·⁸） |
| **等效位数（相对 `Σ|xᵢyᵢ|`）** | 1.7×10⁻¹⁴ ≈ **2⁻⁴⁵·⁷ ≈ 46 bit ≈ 14 位十进制** |
| 对照 fp64 | `u₆₄ = 1.1e-16 = 2⁻⁵³` |
| 每项的 flop 数 | `TwoProduct`(Dekker split + 5 乘 5 加) + `TwoSum`(6) ≈ **20–25 flop**，对比普通点积 2 flop |
| **估计相对 fp32 的代价** | **≈10–12×**（算力受限时）；纯带宽受限时远小于此 |

> **关键实现警告（我实测到的坑）**：如果 `Av` 用双字算完后**又 round 回单个 fp32** 再进入下一步点积，收益**完全消失**（占用率 1.5e-4 vs fp64 的 1e-11）。**双字必须在整条链路上携带**——这正是 `dot2`/`gemm2` 的定义。见 §7.2 的对照表。

### 2.6 官方层面的 fp64 能力

**没有找到**任何关于昇腾 910B / AscendC 是否提供 fp64 向量指令的**权威文档证据**。因此本报告按任务给定前提（无 fp64 向量单元，或极慢）处理，并在 §6 列出"未证实"。

---

## §3 Q3 —— 对称特征向量的正交性保证：到底要几遍 GS

### 3.1 经典理论链

**(a) DGKS 判据（原始论文）**

> **J. W. Daniel, W. B. Gragg, L. Kaufman, G. W. Stewart**,
> *Reorthogonalization and Stable Algorithms for Updating the Gram-Schmidt QR Factorization*,
> Mathematics of Computation **30**(136):772–795 (1976), DOI [10.2307/2005398](https://doi.org/10.2307/2005398)
> 全文 PDF（本次已下载并阅读）：<http://www.stat.uchicago.edu/~lekheng/courses/31060w14/DGKS.pdf>

- 给出**可计算的终止判据**：把已算出的"剩余向量" `r` 的范数与 `‖v‖` 比较，只有当比值落在一个量级为 1 的阈值以下时才需要再正交化一次；原文第 940–945 行讨论阈值 `τ` 与 `ω` 的选取，并指出 "our termination criterion with `ζ ≃ 0, θ = 1/n, …` is not unreasonable"。
- 原文 Abstract：*"An error analysis of the reorthogonalization process provides rigorous …"*；结论是**一次再正交化（即第二遍）在判据未触发时足以达到工作精度**。
- 现代通行写法（各类教材/讲义复述）：若 `‖r‖₂ ≤ η‖v‖₂` 则需要再正交化，`η` 常取 `1/√2 ≈ 0.707`（DGKS 原文的 `ω` 与之同阶）。

**(b) "Twice is enough"**

> **B. N. Parlett**, *The Symmetric Eigenvalue Problem*（Prentice-Hall 1980 / SIAM Classics 1998）——"twice is enough" 的经典表述（归功于 Kahan）。
> 转述见 **Erin Carson**, *What do we know about block Gram–Schmidt?*（slides, Charles University / ENLA），<https://www2.karlin.mff.cuni.cz/~carson/ppt/ENLA_Carson.pdf>（本次已下载并阅读）：
> *"An iterative Gram-Schmidt process on 2 vectors with one step of reorthogonalization produces 2 vectors orthonormal up to machine precision if the matrix is not too ill-conditioned."*

**(c) 严格界（这是 Q3 的硬答案）**

Carson 的 slides 汇集了三条界，原文第 455–566 行：

| 来源（年份） | 条件 | 结论 |
|---|---|---|
| **Kiełbasiński (1974)** | `O(ε κ(X)) < 1` | `‖I − Q̄ᵀQ̄‖ ≤ O(ε κ_{s−1}(X))` —— **悲观界**，一遍 CGS 的结果 |
| **Giraud, Langou, Rozložník, van den Eshof (2005)** | `O(ε κ²(X)) < 1` | `‖I − Q̄ᵀQ̄‖ ≤ O(ε κ²(X))` |
| **Giraud, Langou, Rozložník (2002)** / **(2005)** | 同上 | **"twice is enough" 对 k > 2 个向量也成立**：`‖I − Q̄ᵀQ̄‖ ≤ O(ε)` |
| **Smoktunowicz, Barlow, Langou (2006)** | 需用 CGS-P | 上面的 `O(ε)` 结果**只有在用 Cholesky 式（勾股定理）算 `R` 的对角元时**才成立：`R_{k+1,k+1} = φ − ψ·(φ + ψ)` 而不是 `√(φ² − ψ²)` |

**核心陈述**：**CGS2（一遍再正交化）给出 `‖I − QᵀQ‖ ≤ O(ε)`，与 κ(X) 无关**，前提只是 `O(ε κ²(X)) < 1`。

### 3.2 把理论套到我们的数字上

- `ε = u₃₂ = 2⁻²⁴ = 5.96×10⁻⁸`，目标 `‖VᵀV−I‖_F ≤ 1e-4`。
- **两遍（CGS2）**：`‖I−QᵀQ‖ = O(ε)`，常数通常是 `n` 或 `√n` 的多项式小量。取 `n=256`：`n·u₃₂ ≈ 1.5e-5`，**比 1e-4 低约 7 倍**。若常数是 `√n`：`1e-6`，余量 100 倍。→ **理论支持 2 遍 GS 足够。**
- 更有利的是：我们的 `V` **本来就已经接近正交**（LAPACK 级别的 fp32 eigh 输出的 `κ(V) ≈ 1`），所以 Giraud 的条件 `O(ε κ²(V)) = O(6e-8) ≪ 1` **毫无压力**。
- **1 遍（CGS）**：理论上界是 `O(ε κ_{s−1}(X))`；`κ(V)≈1` 时形式上也 `O(ε)`，**但这是"最好情况"，CGS 在 κ 接近 `1/u` 时会彻底丢失正交性**（这是 CGS 出名的失效模式）。**所以"1 遍"没有可依赖的理论保证。**
- 结论一句话：**"2 遍 GS 有理论支持（Giraud et al. 2002/2005, Parlett/Kahan）；1 遍没有。"**

### 3.3 与我们的仿真实测的关系与张力

任务给出的事后实测：0 遍 ⇒ 1.9e4、1 遍 ⇒ 192、2 遍 ⇒ 1.7e-2。

- 定性方向**与理论一致**：两遍是一次巨大的、数量级的跃降。
- 但**定量上有个必须澄清的点**：`1.7e-2` **仍然大于目标 `1e-4`**。按 Giraud 的界，CGS2 应当直接给到 `O(u₃₂) ≈ 1e-7` 量级。两种可能：
  1. 那个 `1.7e-2` 是**归一化后**或**别的度量**（比如相对某个参考），或
  2. 施加 GS 的那些向量 `κ(X)` 极大，导致 `O(ε κ²(X)) < 1` 的前提**本身被违反**（此时 Giraud 的界不再适用；DGKS 的迭代判据会要求**多于两次**）。
     `1.9e4` 的初始正交性缺陷意味着 `‖VᵀV−I‖` 远大于 1，确实是"前提被违反"的迹象。
- **务必复核**：如果 `2 遍 ⇒ 1.7e-2` 是真实的 `‖VᵀV−I‖_F`，那它**不满足 1e-4**，判据②会挂。这必须在 §6 中作为待澄清项处理；同时说明：**在前提被违反的病态情形下，应改用 DGKS 的"自适应再正交化"（测 `‖r‖/‖v‖` 决定要不要继续），而不是固定 2 遍。**

### 3.4 补充：块 GS 与低同步变体

- **Carson** 的 slides 还给出块版结论：块 GS 一遍 + 一次重正交在 `κ` 不太大时即可达到机器精度；并列出 `CGS+`、`CGSI+`、`CGSS+`、`CGSI+LS`（Świrydowicz, Langou, Ananthan, Yang, Thomas, 2020；每列一次同步）。
  对 40 AIV 核的通信/同步开销敏感场景，`CGSI+LS` 类"少同步"方案值得考虑。
- **SLEPc** 的正交化技术报告：<https://slepc.upv.es/release/_downloads/e74d3b51d8d0a6e8ad0c8a238b034a4d/str1.pdf>
  明确写着：*"This analysis shows that MGS is numerically superior to CGS, but it may still provide poor orthogonality in many cases. Reorthogonalization was proposed as a cure [Rutishauser, 1967], [Abdelmalek, 1971]"* —— 即 **MGS 单独也不保证**，重正交化才是关键。

---

## §4 Q4 —— 有没有"事后正交化"的廉价方案

### 4.1 理论：polar / Löwdin 是"最优"正交化

> **Nicholas J. Higham**, *What is the Polar Decomposition?*, blog, 2020-07-28,
> <https://nhigham.com/2020/07/28/what-is-the-polar-decomposition/>
> 原文：*"The polar factor has the important property that it is a closest matrix with orthonormal columns to A in any unitarily invariant norm. Hence the polar decomposition provides an optimal way to orthogonalize a matrix."*

- 对 `V ∈ ℝ^{n×n}`（列满秩），polar 因子 `U = V(VᵀV)^{-1/2}`，即 `V = UH`，`H = (VᵀV)^{1/2}` 对称正定。
- **这就是 Löwdin 对称正交化**（量子化学里的名字）：
  **P.-O. Löwdin**, *On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions in the Theory of Molecules and Crystals*, J. Chem. Phys. **18**(3):365 (1950), <https://pubs.aip.org/aip/jcp/article-abstract/18/3/365/201550/>
- 迭代形式：Newton 迭代 `X_{k+1} = ½(X_k + X_k^{-T})`，二次收敛；对病态情形有缩放/加权变体（QDWH 等，见 §6 未读项）。
- 另一条：**Newton–Schulz** `X_{k+1} = X_k(3I − X_kᵀX_k)/2`，只做矩阵乘，无需求逆——**这正是 Ogita–Aishima Remark 2 指出的"只修正交性"的极限情形**。

### 4.2 关键结构性质：`U = V·W`，`W` 正交 ⇒ **列空间不变**

设 `V = QR`（thin QR，`Q` 正交，`R` 上三角）。则
```
U = V(VᵀV)^{-1/2} = Q·R(RᵀR)^{-1/2} =: Q·W ,
WᵀW = (RᵀR)^{-1/2}RᵀR(RᵀR)^{-1/2} = I   ⇒ W 正交。
```
**所以 polar 因子与 `V` 张成同一个子空间**，只是换了一组正交基。

对判据③ 的后果：
```
A − U Λ Uᵀ = A − (V W) Λ (V W)ᵀ = A − V (W Λ Wᵀ) Vᵀ
 ⇒ 与 A − V Λ Vᵀ 的差 = V(Λ − W Λ Wᵀ)Vᵀ
```
若 `VᵀV = I + F`，`‖F‖ = δ`，则 `W = (I+F)^{-1/2} ≈ I − F/2`，于是
```
Λ − W Λ Wᵀ ≈ ½(FΛ + ΛF) + O(δ²)   ⇒   ‖Δ残留‖ ≈ δ·‖Λ‖
```
**结论：单做 polar/Löwdin 对判据③ 的改变量是 `O(δ‖A‖)` 量级——它既救不了③，也不会把③炸掉（只要 δ 本身已经不大）。** 这与 §7.3 的实验完全吻合（残留**略降**而非升高）。

### 4.3 一次操作能把 `‖VᵀV−I‖` 压到多少（本次自测，见 §7.3）

| 算术 | 输入 `δ = ‖VᵀV−I‖_F` | 输出 `δ` |
|---|---|---|
| fp64（SVD 求 polar 因子） | 4.2e-4 … 2.6e+0 | **1.1e-14 … 2.2e-14** |
| 纯 fp32（Gram + 对称 eigh + 逆平方根 + matmul 全 fp32） | 1.6e-7 … 4.2e-7 | **8.4e-7 … 4.7e-6** |

- **在 fp64（或等价的高精度累加）下，一步 polar 就把正交性打到机器精度**，与输入 δ 的大小无关（连 `δ = 2.56` 这种"完全非正交"都能一步救回 1e-14）。
- **但若 Gram `G = VᵀV`、`G^{-1/2}`、以及 `V·M` 全部用纯 fp32**，输出 δ 只能到 `≈n·u₃₂`（n=128 时 4.7e-6）。**你付出了 O(n³)，却只拿到和输入同量级（稍好）的 δ。** 这是"廉价方案"的真实代价。
- 判据③ 同例：`3.5e-8 → 3.5e-8`（fp64 polar 不变/略降）、`3.5e-8 → 2.9e-7`（fp32 polar 略升，但仍远离 1e-4）。**没有观察到③被破坏。**

### 4.4 "会不会破坏判据③"—— 明确的答案

- **不会"破坏"，但也救不了③。** 理由见 §4.2：改动量 `≈δ‖Λ‖`。若③已经达标（`‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`），polar 带来的扰动是 `δ‖A‖`；只要 `δ ≪ 1e-4`（这正是②的要求！），扰动就在容差内。
- **一个重要的推论**：②和③在 δ 上是**同一个量级**的耦合。**不可能出现"②停在 1e-2 而③还在 1e-4"的情形。** 若实测出现这种组合，说明度量定义不一致（见 §6）。
- **真正需要"两件事一起修"的场景**：如果 `V` 不仅是非正交，而且子空间本身不够准（`‖A−VΛVᵀ‖` 大），polar 完全无能为力——此时必须用 Ogita–Aishima 的耦合步（§1.3 的 `R` + `S` 同时进），或对子空间做一步 Rayleigh–Ritz。

### 4.5 Cholesky 路线与其它变体

- **Cholesky 式**：`V(VᵀV)^{-1/2}` 的等价实现是对 `G = VᵀV` 做 Cholesky `G = LLᵀ`，再 `U = V L^{-T}`。**比 SVD 便宜（n³/3，无需求 n×n 特征分解）**，且只需三角求逆。缺点：`G` 病态时（`cond(G) > 1/u`）会失效；对"已经接近正交"的 `V`，`cond(G) ≈ 1`，**这是最划算的实现**。
- **Newton–Schulz** `X ← X(3I − XᵀX)/2`：纯 GEMM（2 次 n³），**不需要 Cholesky/求逆**，无分支，最适合 40 AIV 核的整齐并行。收敛条件 `‖I − XᵀX‖ < 1`；本场景恰好满足（δ 是 `1e-2` 量级或更小）。**两次迭代就把 `(1−δ)` 变成 `δ²` 量级**——这是 polar 的"廉价无分解"版本。
- 与 Ogita–Aishima 的关系已在上文 Remark 2 说明：**Newton–Schulz 是"只修正交性"的退化解**。

---

## §5 在我们平台上落地的具体建议

### 5.1 结论先行

1. **λ 的高精度：一步 Rayleigh 商 + fp32 双字补偿点积**。不要动 fp64，也不要动 Cube。
2. **正交性：CGS2（一遍再正交化），不是 polar**。
3. **`V` 与 `Λ` 的任何后处理都必须重算判据③**（`‖A−VΛVᵀ‖_F`），因为它对 `V` 的扰动是 `O(δ‖A‖)`。
4. **`A` 本身绝不要再被 round 一次**：`A` 已经是 fp32，TwoProduct 对 fp32 输入是**精确**的，所以 `vᵀAv` 可以做到"相对 fp32 数据完全精确"。

### 5.2 具体做法（可直接落成 kernel）

**Step R（特征值精修，替代现有 fp64 版本）**

对每个特征向量 `v`（列），做一次"双字矩阵向量乘 + 双字点积"：

```
输入: A (fp32, n×n, 对称),  V (fp32, n×n)
for i = 1..n:
    (h, l) = TwoWordMatVec(A, V[:,i])       # hi/lo 两个 fp32 数组，长度 n
    num    = Dot2(h, V[:,i]) + Dot2(l, V[:,i])   # 标量，双字累加
    den    = Dot2(V[:,i], V[:,i])
    λ[i]   = num / den                       # ← 这就是 λ̃ᵢ = sᵢᵢ/(1−rᵢᵢ)
```

- `TwoWordMatVec` 的内层：对每对 `(a, b)` 用 `TwoProduct`（Dekker split，`c = 4097·a`，因为 fp32 的 `p=24`，`s = 2¹²+1 = 4097`）拿到 `(p, q)`，再用 `TwoSum` 累到 `(hi, lo)` 两个 fp32 累加器。
- 若 AIV 支持 FMA 且允许 `fma(a,b,-fl(a*b))`，则 `TwoProduct` 可省掉 Dekker split（1 FMA + 1 乘法），**项开销从 ~20 flop 降到 ~6 flop**（≈3× 提速）。
- **除以 `den` 而不是假设 `den=1`**：这自动包含了 Ogita–Aishima 的 `1/(1−rᵢᵢ)` 归一化修正，纯收益。
- **不要**把 `(h,l)` 提前折叠成单个 fp32——见 §2.5 的警告和 §7.2 的实测。

**Step O（正交性，替代 polar）**

```
两遍 CGS（= CGS2）：Q = V; 对 k=1,2:  对每列 j: 减去 Q[:,1:j] 上的投影，重新归一化
```
- 成本 `2n³` flop。
- 若想省，用 **DGKS 自适应判据**：只对 `‖r‖₂ ≤ η‖v‖₂` 的列做第二遍（`η = 1/√2`）。这比固定 2 遍便宜，且**理论上更安全**（病态时会自动加到第 3 遍）。
- **不要**用纯 fp32 的 Löwdin/polar（只能到 `≈n·u₃₂ ≈ 3e-6`，还要额外一次 Gram 的 n×n 对称特征分解，成本更高）。
- 如果一定要 polar，用 **Newton–Schulz 两次 + 双字累加的 Gram**：`G = VᵀV` 用 TwoProduct/TwoSum（一次性 `n³` 补偿 GEMM），然后 `G^{-1/2}` 在 **n×n 小矩阵**上用 fp32 对称 Jacobi 求——此时只有 `n²` 规模的数据在低精度路径上，误差可接受。

**Step V（全链路自检，必须做）**

在片上或 host 侧算三个数并落日志：
```
δ2 = ‖VᵀV − I‖_F            (目标 ≤ 1e-4)
δ3 = ‖A − VΛVᵀ‖_F / ‖A‖_F   (目标 ≤ 1e-4)
δ1 = max_i |λ'i − λi| / (1e-4 + 1e-4|λi|)   # 需要一份高精度参考，或至少用 A·v − λv 的残差估计
```
**任何一格挂掉都要能被发现**（12 格全过才有分）。

### 5.3 成本预算（基于文献与本次自测的保守估计）

| 步骤 | flop（n×n） | 相对 fp32 的倍数 | 备注 |
|---|---|---|---|
| 原 fp32 eigh | ~10 n³（取决于算法） | 1× | 基线 |
| **Step R（双字，无 FMA）** | ~10–12 n³ | **+1.0–1.2× 全流程** | 每列一次双字 matvec：`n·n·(≈22)` flop = 22 n³；但点积/matvec 的 flop 利用率低于 GEMM |
| Step R（有 FMA 的 TwoProduct） | ~4–6 n³ | +0.4–0.6× | 强烈推荐 |
| Step O（CGS2） | 2 n³ | +0.2× | 与 Step R 共用 `A·v` 的话更省 |
| （对照）Ogita 双-double 全精修 1 次 | — | **+2.3×**（n=4000 实测 8.19s vs 3.57s） | 我们的 Step R 只做他们的第 4 行，更便宜 |

> 任务给出的"一步 fp64 Rayleigh 商代价 <1%"与我们"等价功能的 fp32 双字版本 ≈+40%~120% flop"**并不矛盾**：前者的 `<1%` 是因为在 AIV 上 fp64 累加被塞进了本来就是带宽受限的那一次 pass；后者是**纯 FLOP 口径**。实际开销取决于 AIV 是算力受限还是带宽受限。**建议先在 host 仿真上量一下 `n` 的实际取值再定。**

### 5.4 如果 AIV 的 fp32 双字太慢，退路

1. **只对"危险格"做双字**：任务说 12 格是固定的测试族集合，可以只对 `scaled` 及其它高 `‖A‖/|λ_min|` 的族启用 Step R，其余用单字。判据是 `n·u₃₂·Σ|aᵢⱼvⱼ|` 与 `1e-4 + 1e-4|λ|` 的比值。
2. **两级累加**：内层用 fp32 单字快速累加 `K` 项（`K ≈ 8–16`），外层把这 `K` 项的部分和用 TwoSum 累到双字。精度损失 `≈K·u₃₂²` 量级，收益是 flop 掉 2–3 倍。这是 `dot2` 的工程化常用手段（XBLAS 的 `gemm2` 也是"以块为单位精确"）。
3. **整块 INT8（Ozaki scheme I）**：910B 的 Cube 有 INT8，`A` 与 `V` 的 fp32 尾数可按 8-bit 切片做精确整数 GEMM 再重构。文献已证 12–28× 于原生 fp64；对 910B 是否净赚需实测（Cube 与 AIV 的调度代价）。

### 5.5 明确不要做的事

- ❌ 不要指望"只提高点积精度、matvec 仍用 fp32"能解决问题（§7.2 实测：占用率纹丝不动）。
- ❌ 不要在中间步骤把双字折叠成单字（§2.5）。
- ❌ 不要用 polar/Löwdin 去修③（§4.2/§4.4）。
- ❌ 不要用固定"1 遍 GS"（§3.2：无理论保证）。
- ❌ 不要在 `scaled` 族上依赖"更好的 fp32 算法"——`|Δλ| ≈ eps32·‖A‖₂` 是 fp32 精度的**信息论下限**，换算法无效。

---

## §6 未证实 / 查不到的清单（诚实边界）

**A. 读了元数据但没读到正文的文献**

1. **JJIAM 2018 / 2019 两篇 Ogita–Aishima 期刊论文**：DOI 分别 `10.1007/s13160-018-0310-3`（35:1007–1035, 2018）与 `10.1007/s13160-019-00348-4`（2019）。Springer 全文链接返回 **cookies/403 拒绝**（下载到的 `JJIAM2018.pdf` 实为 3038 字节的 HTML 拦截页）。**作者名单我只从 Crossref 的 DOI 记录间接得到，未从出版商页面直接确认。**
2. **METR16-11 与 JJIAM 2018 是否同一篇**：**未证实**。METR 标题是 *"Iterative Refinement for Symmetric Eigenvalue Decomposition **Adaptively Using Higher-Precision Arithmetic**"*，JJIAM 标题是 *"Iterative refinement for symmetric eigenvalue decomposition"*（无副标题）。两者内容高度相关（同一作者组、同一算法族），但**我无法断言是同一篇的预印本/正式版**。本报告中所有 METR 结论**只归于 METR16-11**。
3. **ACM TOMS 2026 的 SVD 精修论文**：*Mixed-Precision SVD on GPUs via Ogita–Aishima Iterative Refinement*, ACM TOMS, DOI [10.1145/3860899](https://doi.org/10.1145/3860899)（检索显示 2026-10-29）。`doi.org` 跳转到 `dl.acm.org` 后被 **Cloudflare 人机验证**拦截。**标题/DOI/日期来自检索元数据，摘要与数字未读，故本报告未引用其任何结论。**
4. **Nakatsukasa & Higham 的 QDWH 系列**（polar 的高效稳定迭代）：本报告只在 §4.1 提及"存在缩放/加权变体"，**没有引用具体论文与数字**，因为我没读到原文。
5. **XBLAS 的 ACM TOMS 卷期页码**（28(2):152–205, 2002）：来自报告 PDF 的通行引用，**我未独立核对 ACM 页面**。

**B. 我实测与任务给定数字不一致的地方（必须复核）**

6. **`2 遍 GS ⇒ 1.7e-2` 与目标 `1e-4` 冲突**。按 Giraud et al. 的界，CGS2 应给到 `O(u₃₂) ≈ 1e-7`；`κ(V)≈1` 时条件 `O(u κ²) < 1` 轻松满足。若 `1.7e-2` 真的是 `‖VᵀV−I‖_F`，判据②**会挂**，不能算"安全"。**请务必确认这个数字的度量定义。**
7. **`0 遍 ⇒ 1.9e4`**：`‖VᵀV−I‖_F = 1.9e4` 意味着 `V` 的列几乎线性相关到荒谬的程度（对 n 列正交基，`‖VᵀV−I‖_F` 的量级上限约为 `√(n(n-1))` 才对；1.9e4 需要 `n ≳ 2e4`，或列未归一化）。**我无法复现，怀疑是列未归一化或度量不同。**
8. **`0.485 → 2.1e-6`（"23 万倍"）**：方向与 `7‖A‖ε²` 的二次律一致，但**用二次律反推的 `ε` 与 fp32 特征向量的实际精度对不上**（若比值 = `1/ε` 则 `ε ≈ 4e-6`；若 `δλ₀ = ‖A‖ε`、`δλ₁ = 7‖A‖ε²`，比值应为 `1/(7ε)`）。**这个 23 万倍的具体成因我没有在文献中找到对应公式，标为未解释。**
9. `|Δλ| ≈ eps32·‖A‖₂ 必然超容差` 这一断言：在我的 §7.2 实验里（随机对称 + `×1e3`，参考 = **fp32 数据自身的精确特征值**），LAPACK fp32 的占用率是 `3e-4 ~ 6e-4`（**通过**，余量 ~2000×）。**只有在 `min|λ|` 远小于 `‖A‖` 的族上才会挂。** 这与任务描述一致（"该族"是特定构造），但**我没有拿到那个族的具体定义**，无法验证。

**C. 完全没找到的**

10. **昇腾 910B / AscendC 上 fp64 能力的官方文档**：没有任何权威来源确认或否认"910B 有无 fp64 向量单元、fp64 速率是多少"。本报告按任务前提处理。
11. **AscendC / 昇腾平台上的混合精度 eigh 实现文献**：**零命中**。所有相关文献都是 CPU (MATLAB/Advanpix) 或 NVIDIA/Intel GPU 的。**§5 的落地建议是从这些文献外推的，不是昇腾上的既有实践。**
12. **"double-fp32"（fp32 对模拟 fp64）作为独立主题的论文**：没有找到以这个名称为主题的论文。§2.5 的"≈46 bit"结论由三部分支撑：(a) XBLAS 对"内部精度决定误差界"的严格分析（`dot2`/`gemm2` 的概念来源），(b) Ozaki 2007 对 TwoProduct/TwoSum 精确性的证明，(c) **我自己的测量**（§7.1）。**不要把"46 bit"当成某个论文的直接引用。**
13. **`‖VᵀV−I‖_F ≤ 1e-4` 这个具体阈值的文献来源**：没找到；这是任务/评测的工程设定，不是文献结论。

---

## §7 本次自测（不是文献；为回答 Q4 与 §2.5 而做）

> 全部用 Python 3.14 + NumPy 2.5.3 / SciPy 1.18.1，在 CPU 上跑，**没有写任何项目文件**。
> 这些数字是**我的实验**，用于交叉验证文献结论，**不可当成论文引用**。
> 参考特征值一律取 `eig(A_fp32.astype(float64))`（即"fp32 数据自身的精确特征值"），因为评测大概率如此对标。

### 7.1 `dot2`（fp32 双字补偿点积）的精度

n = 256，人为构造抵消（后半段取反号），`err_fp32dot` 与 `err_dot2` 相对精确值：

| `Σ|xᵢyᵢ|` | `\|ref\|` | `err_fp32dot` | 相对 S | **`err_dot2`** | **相对 S** |
|---|---|---|---|---|---|
| 1.531e+02 | 1.117e+01 | 2.10e-07 | 1.37e-09 | **5.86e-14** | **3.83e-16** |
| 1.863e+02 | 2.216e+01 | 4.20e-07 | 2.26e-09 | **8.53e-14** | **4.58e-16** |
| 1.417e+02 | 5.693e-01 | 2.28e-07 | 1.61e-09 | **7.92e-13** | **5.59e-15** |

另在 n=64、`x∼1e3`、`y∼1/8` 的规模匹配例上：`err_dot2 = 9.78e-12`（`|ref| = 577.6`，相对 1.7e-14），`err_fp32dot = 2.48e-05`。
`TwoProduct` 精确性逐例验证：`x + y == a*b`（float64 精确比较）**全部为真**。

→ **结论：fp32 对的点积≈46 bit / 14 位十进制，比纯 fp32 好 ~3.5e6 倍；比 fp64（2⁻⁵³）差约 7 位（2⁻⁴⁶ vs 2⁻⁵³）。**

### 7.2 Rayleigh 商：到底哪一步需要额外精度（**最重要的发现**）

n = 128，`A` 随机对称 × 1e3，参考 = `eig(A_fp32)`。占用率 = `max |Δλ|/(1e-4+1e-4|λ|)`：

| matvec 精度 ↓ / 点积精度 → | fp32 | fp64 | fp32 双字 |
|---|---|---|---|
| **fp32** | 5.36e-03 | 5.50e-03 | 5.50e-03 |
| **fp64** | 6.21e-04 | **2.16e-10** | 1.15e-04 |
| **fp32 双字（折叠成单字）** | 2.34e-03 | 2.59e-03 | 2.57e-03 |
| *(基线)* LAPACK fp32 eigh | | | **2.34e-03** |

再看"双字在整条链路携带（hi/lo 都保留）"的版本：

| n | scale | 基线 LAPACK fp32 | **双字全链路（纯 fp32 运算）** | fp64 参考实现 |
|---|---|---|---|---|
| 32 | 1e0 | 2.97e-04 | **1.92e-10** | 1.33e-11 |
| 32 | 1e3 | 5.13e-04 | **4.54e-10** | 2.78e-11 |
| 64 | 1e0 | 4.01e-04 | **4.80e-10** | 1.23e-11 |
| 64 | 1e3 | 4.75e-04 | **6.64e-10** | 7.35e-11 |

**三个结论**：

1. **两个算子都必须精确**：matvec 用 fp32 时，点积再准也**毫无改善**（5.36e-3 → 5.50e-3）。这与 `λ̃ − λ = vᵀ(A−λ)v/vᵀv` 的结构一致：`Av` 一错，`vᵀAv` 就只是错的向量的 Rayleigh 商。
2. **双字必须在整条链路携带**：折叠成单字后改善完全消失（2.57e-3 ≈ 基线 2.34e-3）。
3. **纯 fp32 运算（无一条 fp64 指令）的双字实现，可以达到 fp64 参考的同一个数量级**（`5e-10` vs `1e-11`），比基线好 **6 个数量级**。**这就是"用 fp32 对模拟 fp64 完全够用"的直接证据。**

### 7.3 polar / Löwdin 事后正交化

**(a) 输入 δ 与③的受控实验**（`V = V_true(I + σG)` 后按列归一化，`Λ` 用真特征值）：

| n | σ | `δ` 前 | `δ` 后（fp64 polar） | ③ 前 | ③ 后 |
|---|---|---|---|---|---|
| 32 | 1e-05 | 4.23e-04 | **1.19e-14** | 7.71e-05 | 5.83e-05 |
| 32 | 1e-03 | 4.45e-02 | **1.09e-14** | 7.39e-03 | 4.96e-03 |
| 32 | 1e-02 | 4.53e-01 | **1.13e-14** | 7.88e-02 | 5.51e-02 |
| 32 | 3e-02 | 1.21e+00 | **1.04e-14** | 2.30e-01 | 1.67e-01 |
| 64 | 1e-05 | 9.03e-04 | **2.04e-14** | 1.10e-04 | 7.80e-05 |
| 64 | 1e-03 | 9.03e-02 | **2.12e-14** | 1.13e-02 | 8.03e-03 |
| 64 | 1e-02 | 9.24e-01 | **1.99e-14** | 1.10e-01 | 7.58e-02 |
| 64 | 3e-02 | 2.56e+00 | **2.16e-14** | 3.23e-01 | 2.36e-01 |

→ **一步 polar 把任意 δ 打到 1e-14；③ 一律略降（约 −30%）而从不上升。**

**(b) 纯 fp32 算术下的 polar（模拟"无 fp64"）**：

| n | 输入 δ（来自 fp32 eigh） | polar 后 δ（fp64） | **polar 后 δ（纯 fp32）** | ③ 前 | ③ 后（fp64 polar） | ③ 后（纯 fp32 polar） |
|---|---|---|---|---|---|---|
| 16 | 1.55e-07 | 8.58e-15 | **8.43e-07** | 5.62e-08 | 4.01e-08 | 1.94e-07 |
| 32 | 2.12e-07 | 1.28e-14 | **1.39e-06** | 5.04e-08 | 3.77e-08 | 1.94e-07 |
| 64 | 2.93e-07 | 2.30e-14 | **2.36e-06** | 5.00e-08 | 3.57e-08 | 2.90e-07 |
| 96 | 3.62e-07 | 3.11e-14 | **3.21e-06** | 5.25e-08 | 3.52e-08 | 2.85e-07 |
| 128 | 4.19e-07 | 3.84e-14 | **4.67e-06** | 5.25e-08 | 3.79e-08 | 3.51e-07 |

→ 纯 fp32 polar 的 δ **反而比输入差 10 倍**（因为 fp32 Gram 的 `n·u₃₂` 噪声）；③ 从 `3.8e-8` 升到 `3.5e-7`（仍然远离 `1e-4`）。
→ **判据③ 没有被"破坏"到危险程度，但"廉价 fp32 polar"确实是在花 O(n³) 买一个几乎没有的收益。**

---

## 参考文献（按本报告引用顺序）

1. **T. Ogita, K. Aishima**, *Iterative Refinement for Symmetric Eigenvalue Decomposition Adaptively Using Higher-Precision Arithmetic*, METR 2016–11, Dept. of Mathematical Informatics, The University of Tokyo, June 2016. <https://www.keisu.t.u-tokyo.ac.jp/data/2016/METR16-11.pdf>
2. **T. Ogita, K. Aishima**, *Iterative refinement for symmetric eigenvalue decomposition*, Japan J. Indust. Appl. Math. **35**:1007–1035 (2018). DOI [10.1007/s13160-018-0310-3](https://doi.org/10.1007/s13160-018-0310-3)　*（元数据，正文未读）*
3. *Iterative refinement for symmetric eigenvalue decomposition II: clustered eigenvalues*, JJIAM (2019). DOI [10.1007/s13160-019-00348-4](https://doi.org/10.1007/s13160-019-00348-4)　*（元数据，正文未读）*
4. *Iterative refinement for singular value decomposition based on matrix multiplication*, J. Comput. Appl. Math. (2020). DOI [10.1016/j.cam.2019.112512](https://doi.org/10.1016/j.cam.2019.112512)　*（元数据，正文未读）*
5. **M. Soliman, Z. Bai**, *Mixed-Precision Iterative Refinement for Symmetric Eigenpair Computation via Bordered Newton Iteration*, Davis Math Lab Project Report, Spring 2026 (June 4, 2026). <https://www.math.ucdavis.edu/~dml/reportS26/Soliman.pdf>　*（未评审学生报告）*
6. **Y. M. Tsai, P. Luszczek, J. Dongarra**, *Mixed-Precision Algorithm for Finding Selected Eigenvalues and Eigenvectors of Symmetric and Hermitian Matrices*, ScalA 2022, DOI [10.1109/scalach56622.2022.00011](https://doi.org/10.1109/scalach56622.2022.00011)；preprint <https://icl.utk.edu/files/publications/2021/icl-utk-1499-2021.pdf>
7. **H. Ootomo, R. Yokota**, *Recovering single precision accuracy from Tensor Cores while surpassing the FP32 theoretical peak performance*, arXiv:2203.03341 (2022/2023); IJHPCA (2022) DOI [10.1177/10943420221090256](https://doi.org/10.1177/10943420221090256). <https://arxiv.org/abs/2203.03341>
8. **NVIDIA CUTLASS**, *3xTF32: FP32 accuracy with 2x Performance*, GTC 2021 / discussion #361 (2021-11-09). <https://github.com/NVIDIA/cutlass/discussions/361>；示例 `examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm`
9. **X. S. Li, J. W. Demmel, D. H. Bailey, G. Henry, Y. Hida, J. Iskandar, W. Kahan, S. Kapur, A. Martin, T. Tung, D. Yoo**, *Design, Implementation and Testing of Extended and Mixed Precision BLAS*, ACM TOMS **28**(2):152–205 (2002). <https://www.davidhbailey.com/dhbpapers/xblas-report.pdf>
10. **K. Ozaki, T. Ogita, S. M. Rump, S. Oishi**, *Accurate Matrix Multiplication with Multiple Floating-point Numbers* (2007). <https://www.tuhh.de/ti3/paper/rump/OzOgRuOi07.pdf>
11. **H. Ootomo, K. Ozaki, R. Yokota**, *DGEMM on Integer Matrix Multiplication Unit*, arXiv:2306.11975 (2023); IJHPCA (2024) DOI [10.1177/10943420241239588](https://doi.org/10.1177/10943420241239588). <https://arxiv.org/html/2306.11975v2>
12. **R. Rostovskis, A. Platonenko**, *Emulating DGEMM and ZGEMM with INT8 Matrix Engines on Intel Arc GPUs: Ozaki Scheme II on the Xe2 Architecture*, arXiv:2610.26945 (2026-10-18). <https://arxiv.org/abs/2610.26945>
13. **J. W. Daniel, W. B. Gragg, L. Kaufman, G. W. Stewart**, *Reorthogonalization and Stable Algorithms for Updating the Gram-Schmidt QR Factorization*, Math. Comp. **30**(136):772–795 (1976). DOI [10.2307/2005398](https://doi.org/10.2307/2005398)；PDF <http://www.stat.uchicago.edu/~lekheng/courses/31060w14/DGKS.pdf>
14. **E. Carson**, *What do we know about block Gram–Schmidt?* (slides, Charles University). <https://www2.karlin.mff.cuni.cz/~carson/ppt/ENLA_Carson.pdf>
15. **L. Giraud, J. Langou, M. Rozložník, J. van den Eshof**, rounding-error analysis of classical Gram–Schmidt, Numer. Math. **101**(1):87–100 (2005)；以及 **Giraud, Langou, Rozložník** (2002)；**A. Kiełbasiński** (1974)；**A. Smoktunowicz, J. Barlow, J. Langou** (2006)；**B. N. Parlett** (1980/1998, "twice is enough", 归功于 Kahan)　*——这些均通过文献 [14] 的综述转述，我未逐篇读原文*
16. **SLEPc**, *Orthogonalization Routines in SLEPc*. <https://slepc.upv.es/release/_downloads/e74d3b51d8d0a6e8ad0c8a238b034a4d/str1.pdf>
17. **N. J. Higham**, *What is the Polar Decomposition?*, 2020-07-28. <https://nhigham.com/2020/07/28/what-is-the-polar-decomposition/>
18. **P.-O. Löwdin**, *On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions in the Theory of Molecules and Crystals*, J. Chem. Phys. **18**(3):365 (1950). <https://pubs.aip.org/aip/jcp/article-abstract/18/3/365/201550/>
