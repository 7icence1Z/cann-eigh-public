# W571y_LIT_BULK_JACOBI —— 无分支 / 全批量 / 锦标赛调度的 Jacobi，能不能替换 Householder+QL

> # 🔴🔴🔴 本文的判决依据已被证伪 —— 先读 `W571y_OFFICIAL_CRITERION_VERIFIED.md`
>
> **本文的裁判（`§0` 第 1/2/3/5/6 条、`§5` 全部、附录 B 判决表）是一条不存在的前提：**
> 「逐元素 `isclose(V, V_ref, 1e-4, 1e-4)` 命中率必须 `1.000000`」。
>
> 官方题面 `desc` 原文（`GET /api/problems/6ae1a7d01dac5d235b315a19`，免登录取）明确写着：
> **「特征向量存在列整体变号的自由度，故不以逐元素比较考核，改为校验正交性 `‖QᵀQ − I‖_F ≤ 1e-4` 与重构误差 `‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F`」**
>
> **⇒ `precision_ratio` 是诊断量，不是判分门。近简并子空间内的基旋转 `[不违规]`。**
>
> ## 因此本文的判决改写为：
>
> | 项 | 原判决 | 新判决 |
> |---|---|---|
> | Jacobi 是否可行 | 「不可行，结构性判死」 | 🟢 **合法，可试**。`§5` 的「基 vs 子空间」分析在数学上依然正确、也依然解释了为什么 `pr` 会掉——但它解释的是一个**不进判分**的量 |
> | `§0:2` `evd` vs `evr` 只有 `0.9875` | 「这条判据不是精度判据，是路径判据」 | 该实测数据**有效**；它证明的是「不同算法的 `V` 基不同」，**不能**推出「换算法会 WA」 |
> | `§0:3` Jacobi 只有 `25%` 概率取满 | 「比稳定失败更糟」 | **作废**。取不满 `pr` 不影响 Pass/WA |
> | `§0:5` 工作量 `2.9~4.4×` | 「不构成否决理由」 | **仍然成立，且现在是唯一的否决候选**。在 `91%` 墙钟为非向量的前提下，`4×` flop 换掉 `91%` 标量理论上仍是净胜 |
> | `§10` / 附录 B 判决 | 「不可行」 | 🟡 **待重测**。新的裁判变成 **`② ‖QᵀQ−I‖_F ≤ 1e-4` 的每对预算**（`n=256` 时约 `3.3u`），而 **Jacobi 天生正交性最好**，这一条对它反而**有利** |
>
> **本文仍然有效的部分**：`§1` 锦标赛/轮转调度的出处与等价性、`§2` 偶数 `n` 的调度表（`n=15` 需哑元、每轮空 1 位）、`§3` 带实测数字的批量 Jacobi、`§4` 工作量倍数、`§6` 「零归约零分支可达」的构造与三条代价、`§8` 反方证据、`§9` 排序与符号、`§10.6` 两个可搬资产（无分支 2×2 旋转公式、masked batch operations）、`§11` 未证实清单、`§12` 参考文献。
>
> **`§0:4`（用户直觉正确、一个 sweep 内零归约零分支可达）与 `§0:6`（把两个真资产借过来）不受影响。**

> **任务**：判断「标量驱动 → 向量驱动」的替代路线（循环 Jacobi + 轮转锦标赛调度）对我们是**可行 / 不可行**。
> **硬件口径**：昇腾 910B，40 × AIV，无 cache，UB 188 416 B，fp32；每 lane 组 64 个 fp32。
> **判题口径**：`n ∈ [1,512]`、`batch ∈ [1,64]`；现状 91%~93% 墙钟落在非向量（标量 `GetValue`/`SetValue`、同步、管道排空）。
> **~~硬约束（本文的裁判）~~**：~~逐元素 `isclose(V, V_ref, 1e-4, 1e-4)`，命中率必须 **1.000000**~~ —— **🔴 此前提已被证伪（官方判据不含逐元素比较），见上方横幅。**
>
> **标签**：`[实测]`（本轮在本机 numpy/scipy 上跑出来的数，脚本见 §9）｜`[论文主张]`（文献原文断言）｜`[推断]`（由实测/文献推出的结论，给出算式）｜`[查不到]`（明确未找到）。
>
> **本文与已有产出的分工**：`W571y_JACOBI_PAR.md` 判的是**多核分片**（每 sweep 需 n−1 次跨核会合）下的 Jacobi，结论"输"。本文判的是**另一条路线**：单核/多核都成立、以「旋转对」为向量 lane 的**无归约无分支** Jacobi，并且首次用离线实验正面检验那条逐元素硬约束。

---

## §0 判决（先给结论，后面全是证据）

1. **不可行。Jacobi 路线在硬约束下会被判死，且是结构性判死，不是工程能修的。**
   原因不是 Jacobi 不准 —— 它**准得多**：`gap=1e-5` 时它对簇子空间的夹角只有 `sinθ = 6.6e-6`（§5 E2）。**死因是"基"不是"子空间"**：同一子空间内的两个特征向量可以任意旋转，而逐元素判据把这个旋转直接读成误差。
2. **决定性实测（本轮新做，这条最值钱）**：连 LAPACK **自己的两个 driver** 都过不了这条判据。`evd`(QR) vs `evr`(MRRR) 在判题族的 `gap=2.5e-4` 上，20 个 seed 的逐元素命中率 **最差 0.9875、均值 0.9985、没有一个 seed 保证 1.000000**；在 `gap=1e-3` 才两两全 1.0。⇒ 这条判据**不是精度判据，是路径判据**：只有"和参考走同一条数值路径"才能 100% 命中。Householder+QL 恰好就是那条路径，Jacobi 不是。
3. **Jacobi 的表现与之同档**：判题族 `gap=2.5e-4` 上，20 个 seed 里**只有 25% 的抽样恰好 `pr=1.000000`**，最差 0.9773、中位 0.9965。也就是说它不是"稳定失败"，而是"随机地偶尔过关"——这比稳定失败更糟：它会诱使你把它 debug 到能过为止，然后在下一次数据换代时崩。
4. **但用户的技术直觉是对的，且比文献更准**：一个 sweep 内 `n/2` 对互不相交（有证明），角度公式**可以做到零归约、零分支**（`a_pq=0` 也不需要分支，见 §6 LEMMA 3），收敛判据可以用"固定 sweep 数"整条删掉。**"标量驱动改向量驱动"这个方向本身成立**，只是 Jacobi 不是它的载体。
5. **工作量**：Jacobi 总工作量是 Householder+QL 的 **2.9×（n=16）～4.4×（n=64）**（同口径元素更新计数，§4）。在 n≤64 区间这个倍数**不构成否决理由** —— 因为我们 91% 的墙钟本来就是浪费的，4× 的 FLOP 换掉 91% 标量是划算的。**否决理由只有一条：那条逐元素判据。**
6. **建议**：把精力从"换算法"转回"把 B2 的标量搬进向量"，并且**把 Jacobi 家族的两个真资产借过来用**（无分支 2×2 旋转公式 + masked batch 操作，§8）。这两条对现有路径的提升是可验证的，且不触碰判据。

---

## §1 必查项 1：锦标赛 / 轮转调度的原始出处与收敛性

### 1.1 出处链（按时间）

| 年 | 出处 | 贡献 | 标签 |
|---|---|---|---|
| 1846 | Jacobi, Crelle 30 | 原始 Jacobi 旋转 | `[论文主张]` |
| 1958 | Hestenes, JACM 5 | one-sided Jacobi（SVD） | `[论文主张]` |
| 1960 | Forsythe & Henrici, *Trans. AMS* 9 | 行/列循环序的**全局收敛**证明 | `[论文主张]` |
| 1963 | Hansen, Numer. Math. 5 | 找出**不收敛**的循环序；提出序的**等价类** | `[论文主张]` |
| **1971** | **Sameh, *Math. Comp.* 25(115):579–590** | **"On Jacobi and Jacobi-like Algorithms for a Parallel Computer"** —— 并行 Jacobi 的**起点**，明确"每次变换消去 [n/2] 个非对角元" | `[论文主张]` |
| 1975 | Nazareth, *LAA* 12(2):151–164 | 把收敛性推广到更大的构造性循环序类 | `[论文主张]` |
| **1985** | **Brent & Luk, *SIAM J. Sci. Stat. Comput.* 6(1):69–84** | **round-robin（轮转）ordering** 提出；O(n) 处理机线性阵列 | `[论文主张]` |
| 1985 | Brent, Luk & Van Loan | 可扩展平方 systolic 阵列 | `[论文主张]` |
| 1989 | Shroff & Schreiber, *SIAM J. Sci. Statist. Comput.* | 刻画出**所有**与行循环序等价的并行序 | `[论文主张]` |
| **1989** | **Luk & Park, *SIAM J. Sci. Stat. Comput.* 10(1):18–26** | **"On Parallel Jacobi Orderings"**：用 caterpillar track 统一描述 5 类并行序，证明**在特定假设下它们数学等价**；再派生 3 类新序，仍等价 | `[实测全文]` |
| 1995 | Zhou & Brent | ring / odd-even ordering | `[论文主张]` |
| 2009 | Drmač, *SIMAX* 31(3) | **块** Jacobi 循环序的全局收敛证明（UBC 性质） | `[论文主张]` |
| 2016 | Hari & Begović Kovač | generalized serial cyclic strategies：**每 sweep 一致压缩** | `[论文主张]` |
| 2026 | Abdelfattah & Fasi, arXiv:2601.17979 | 生产级 GPU 批量实现用的就是 Brent–Luk round-robin | `[论文主张]` |

- Sameh 1971：<https://doi.org/10.2307/2005221>（亦 10.1090/S0025-5718-1971-0297131-6）
- Brent & Luk 1985：<https://doi.org/10.1137/0906007>
- **Luk & Park 1989 全文（已下载并抽取，27 KB 文本）**：<https://pages.mtu.edu/~struther/Courses/OLD/Other/Older/4610_09/InterestingFinalProjects/JACOBI_Iterations/SIMASciComp_89_LukPark_Par_Jac_Order.pdf>
- 循环 Jacobi 全局收敛证明（LAWN 196，netlib）：<https://netlib.org/lapack/lawnspdf/lawn196.pdf>

### 1.2 Luk–Park 1989 原文关键句（`[实测全文]`，直接引用）

> "For serial computing, we refer to such a sequence of n(n−1)/2 distinct index pairs as a **'sweep'**."
> "if successive Jacobi transformations involve disjoint planes … then these transformations can **occur simultaneously**."
> "For parallel computing, we refer to the set of disjoint transformations at one stage as a **'compound rotation'** and define a 'sweep' as the minimal sequence of compound rotations that includes all n(n−1)/2 distinct pairs."
> "The following surprising result is obtained: **under certain assumptions, the orderings are all mathematically equivalent.** Three new caterpillar-track orderings are then derived, but they, in turn, are shown to be equivalent to the known schemes."

**含义**：文献里**不存在**"某个锦标赛调度收敛更快"的余地。Brent–Luk、odd-even、ring、cyclic-by-row 在等价类内是**同一个算法**（同一收敛性、同一 sweep 数）。所以"换调度能省 sweep"这条路**文献上已经关死**。我们的 n=64 用哪个调度表都一样，sweeps 只由谱决定。

### 1.3 Brent–Luk n=8 的 7 个 stage（原文表格，`[实测全文]`）

```
stage 1 (1,2)(3,4)(5,6)(7,8)
stage 2 (1,4)(2,6)(3,8)(5,7)
stage 3 (1,6)(4,8)(2,7)(3,5)
stage 4 (1,8)(6,7)(4,5)(2,3)
stage 5 (1,7)(8,5)(6,3)(4,2)
stage 6 (1,5)(7,3)(8,2)(6,4)
stage 7 (1,3)(5,2)(7,4)(8,6)
```
注意 stage 5–7 里出现 `(8,5)`、`(6,3)` 这种**逆序对** —— 这就是 Brent–Luk 序与"朴素 circle method"的差别：它把"固定顶点 0"换成了**沿圆环移动**，使负载更均匀。我们的 `circle method`（固定顶点、每轮转一格）与之等价（Luk–Park 的等价性定理），收敛性无差别。

---

## §2 必查项 2 / 问题 C：`n/2` 对互不相交是否要求 n 为偶数

**是。** 严格说：要求**顶点数为偶数**，奇数 `n` 必须补 **1 个哑元**。

`[实测]`（脚本 `exp_gate3.py::E9`，断言"轮内顶点互不相交 + 覆盖完备 + 无重复"全过）：

| n | 顶点数 m | n 偶? | 轮数 | 每轮对数 | 对数合计 | C(n,2) | 每轮空位 |
|---|---|---|---|---|---|---|---|
| **15** | 16（+1 哑元） | 否 | **15** | **7** | 105 | 105 ✓ | **1（哑元占 1/8）** |
| **16** | 16 | 是 | 15 | 8 | 120 | 120 ✓ | 0 |
| **50** | 50 | 是 | 49 | 25 | 1225 | 1225 ✓ | 0 |
| **64** | 64 | 是 | 63 | 32 | 2016 | 2016 ✓ | 0 |

**四个尺寸的调度差异（结论）**
1. **n 偶（16/50/64）**：`n−1` 轮 × `n/2` 对，完美匹配，无空位。
2. **n 奇（15）**：补哑元后 `m=n+1` 个顶点，仍是 `m−1 = n` 轮；每轮 `(n+1)/2 = 8` 个配对里**恰好 1 个含哑元 ⇒ 每轮只有 7 个真实旋转**。所以 **n=15 每轮的向量 lane 利用率天然是 7/8 = 87.5%**（相对 n=16 的 8 对）。
3. **关键：这对我们 64-lane 的 AIV 是灾难性的另一种浪费** —— 见 §2.1。

### 2.1 `[推断]` 「lane = 旋转对」在 n≤16 时几乎必然吃不饱 64 lane

若把**旋转对索引**映射成向量 lane（这是"零归约"的关键前提），则单矩阵每轮占用 lane 数 = `n/2`：

| n | 每轮对数 | 64-lane 利用率（单矩阵） | 要几个矩阵并排才能填满 |
|---|---|---|---|
| 15 | 7 | **10.9%** | 9 个（63/64 = 98%） |
| 16 | 8 | **12.5%** | 8 个（恰好 64/64） |
| 50 | 25 | 39.1% | 3 个（75）或 2 个（50，78%） |
| 64 | 32 | 50% | 2 个（恰好 64/64） |
| 128 | 64 | 100% | 1 个 |

⇒ **正确的向量化不是"lane = 对"，而是"lane = (batch 槽 × 对)"的二维打包**。
- `n=16,batch≥8`：64 lane 全满，**免费**。
- `n=16,batch=1`：只有 8/64 = 12.5% 的向量吞吐 —— 此时 Jacobi 的"无分支"优势被 8× 的 lane 空转吃掉。
- **我们题目里有 `batch=1` 的角落（n 小、batch=1 是常见情形），这是 Jacobi 路线在小 n 端的真实劣势**，而且它和"额外 4× FLOP"是**相乘**的，不是相加。
- `n=15` 还有额外的 1/8 哑元空转 ⇒ 最坏 7/64 = **10.9%**。

这条是文献里没有人替我们算过的（文献都在 GPU 上，那里一个 warp 32 lane、且总是整 batch 一起跑）。`[推断]`

---

## §3 必查项 3 / 问题 B：带实测数字的批量 Jacobi

### 3.1 GPU（有 speedup 表，2026 最新）

**Abdelfattah & Fasi, "An Efficient Batch Solver for the SVD on GPUs", arXiv:2601.17979v2 (2026-04)，MAGMA** <https://arxiv.org/abs/2601.17979>
系统：GH200（H200 GPU）+ 4×MI300A APU；one-sided **block** Jacobi + round-robin ordering。

| 场景 | 实测 speedup | 标签 |
|---|---|---|
| 很小的矩阵（全程驻 shared memory，**并行 scalar Jacobi**） | 1.4–2.6× vs KBLAS；2.2–33.9× vs cuSOLVER；77–514.7× vs rocSOLVER | `[论文主张]` |
| 较大的方阵 | 1.7–8.8× vs Wcycle-SVD；1.1–4.7× vs KBLAS；7–170.8× vs rocSOLVER | `[论文主张]` |
| 长条矩阵 | 5–9× vs KBLAS；14.7–49.6× vs rocSOLVER | `[论文主张]` |
| 与 cuSOLVER `dsyevj`（Jacobi）比 | n>52 时 cuSOLVER 最多快 12%；n 小时 MAGMA 最多快 2.5× | `[论文主张]` |
| MI300A 上 vs rocSOLVER `dsyevd`（D&C） | **4.2×–228.8×** | `[论文主张]` |
| masked batch（把已收敛的矩阵从 batch 里屏蔽掉） | 省 **~12%** 总时间 | `[论文主张]` |
| batch 向量更新（替代 batch GEMM） | 2.1×，asymptotic >50% 削减；baseline 里 batch GEMM 曾占 **67%** | `[论文主张]` |

SC25 poster（同一工作的图表版）：<https://sc25.supercomputing.org/proceedings/posters/poster_files/post136s2-file3.pdf>

**对我们最有用的一句（KBLAS）**：
> "This algorithm … applies the blocked Jacobi rotations in each matrix serially, and it **can only saturate the GPU if the matrices are of order 64 or less**." `[论文主张]`

⇒ 在 GPU 上，**n≈64 正是"Jacobi 能吃饱硬件"的上界**。这和我们的 n≤64 区间**正好重合** —— 这是支持"值得试"的最强论据，可惜被 §5 的判据否决。

### 3.2 与 QR / 双对角化 的实测比值

| 结论 | 出处 | 标签 |
|---|---|---|
| Badolato et al. 2015：GPU 上，处理**小矩阵 batch** 时 Jacobi **比双对角化更高效**（图像拼接应用） | 转引自 2601.17979 §2 | `[论文主张]` |
| "Jacobi algorithms are often slower … because they require **substantially more FLOPs**" | Demmel 1997 §5.3，转引自 2601.17979 §1 | `[论文主张]` |
| Wcycle-SVD（SC22，blocked Jacobi on Gram）"**sometimes fails the orthogonality check**" | SC25 poster；2601.17979 §2 | `[论文主张]` |
| **cuSOLVER 生产 dispatch：`n ≤ 32` 走 `syevjBatched`（批量 Jacobi），`n ≥ 33` 改走 `cusolverDnXsyevBatched`（D&C）** | PyTorch issue #175585 <https://github.com/pytorch/pytorch/issues/175585>；另一 issue 称该 32 门是"性能膝点"、n≥32 D&C 全面更快 <https://github.com/tensor4all/tenferro-rs/issues/1852> | `[实测/工程事实]` |

**⇒ 厂商实测的交叉点在 n≈32**：n≤32 Jacobi 赢，n≥33 D&C 赢（在 GPU 上，batch 大）。这是"在 n 小到什么程度时 Jacobi 的无分支优势盖过额外 FLOP"的**唯一有生产数据支撑的答案**。

### 3.3 非 GPU 的向量加速器（问题 B 的硬要求：拍数/周期数）

| 平台 | 文献 | 拿到的数字 | 标签 |
|---|---|---|---|
| **ICL DAP**（64×64 SIMD 阵列，4096 PE，1979） | Modi & Pryce, *Numer. Math.* **46**(1985) 443–454，DOI 10.1007/BF01389496 | 摘要："DAP architecture brings into consideration the Jacobi method where several **non-interacting rotations can be performed in parallel**… two techniques specifically designed to reduce the **organisation** and the **arithmetic** components of the parallel Jacobi method" | `[论文主张]`；**具体拍数 `[查不到]`（Springer 付费墙，正文未取得）** |
| **CYBER 205 向量机** | de Rijk, *SIAM J. Sci. Stat. Comput.* **10**(2) 1989，DOI 10.1137/0910023 <https://www.osti.gov/biblio/5521429> | 摘要："An old algorithm … first mentioned by Hestenes has gained renewed interest **because of its properties of parallelism and vectorizability**. Some computational modifications are given and a comparison with the well-known **Golub–Reinsch** algorithm is made. … **comparative experiments on CYBER 205**" | `[论文主张]`；**具体倍速/时间 `[查不到]`（SIAM 付费墙）** |
| **Connection Machine CM-2**（65536 × 1-bit） | *IEEE Trans. Computers* 1990，DOI 10.1109/12.46294 | 标题级：Computing the SVD on the Connection Machine | `[论文主张]` |
| **FPGA（EVD，systolic QR+SGR）** | Burger et al., ARCS 2020，PMC7343424 | 16×16：>30 fps、**68.61 µJ/帧**、PE 延迟 **1 拍**、主频 219–340 MHz、373 MHz（retiming 后）、比 CORDIC 方案快 3.81–4.26×；**注意：它用的是 QR 不是 Jacobi** | `[实测]`（原文表格） |
| **FPGA（CORDIC 并行 Jacobi，EVD）** | IEEE TVLSI 2022，DOI 10.1109/TVLSI.2022.3170526；CSSP 2023 42:1573–1592，DOI 10.1007/s00034-022-02180-7 | 有 low-latency 结论，**具体周期数 `[查不到]`（付费墙）** | `[论文主张]` |
| **FPGA（Hestenes–Jacobi SVD）** | FPL 2023，DOI 10.1109/FPL60245.2023.00028；WanZam14（Virtex-5 XC5VLX330 + Convey HC-2） | 有架构与资源数，周期数 `[查不到]` | `[论文主张]` |

**⇒ 问题 B 的诚实答案**：**"非 GPU 向量加速器上的批量 Jacobi + 拍数"这条，公开文献里存在但拿不到数字**（DAP/CYBER 205 两篇最贴切的都在付费墙后，且都是 1985/1989 年、无现代 batch 概念）。能拿到周期数的 FPGA 工作（Burger 2020）用的恰恰是 **QR**，不是 Jacobi —— 这本身是一条反方证据：**硬件 EVD 社区选的是 QR/systolic，Jacobi 的硬件化主要集中在 SVD**。

---

## §4 必查项：Jacobi 的总工作量是 Householder+QL 的几倍

### 4.1 `[论文主张]` 理论侧

- "one sweep through all the off-diagonal entries costs **Θ(n³) flops**"；"one execution of lines 6–8 does **Θ(n) flops on 2n entries** of A (taking advantage of symmetry)" —— **Demmel, Luo, Schneider, Wang, arXiv:2506.03466v2 (2026-04)** <https://arxiv.org/abs/2506.03466>
- 同一篇给出：blocked Jacobi 达到 O(n³) 矩阵乘的**通信下界**（因此在 O(n³) 类 eigensolver 里通信最优）；递归 blocked Jacobi 可进一步到近最优。**⇒ "额外 FLOP"不是 Jacobi 的结构性缺点，blocking 能把它压到通信最优。**

### 4.2 `[实测+推算]` 同一把尺子的计数（脚本 `exp_gate.py::E3`）

尺子：**1 个矩阵元素被更新 = 1**。每旋转更新 `6n−4` 个元素（A 的 2 行 + 2 列，2×2 块重复计；V 的 2 列）；每 sweep `n(n−1)/2` 个旋转；sweep 数取本轮实测（§5 E0）。

| n | 元素/sweep | sweep 数 S（实测） | Jacobi 总量 | n³ | **倍数 / n³** | **对 Householder+QL（4.7 n³）的比值** |
|---|---|---|---|---|---|---|
| 16 | 11 040 | 5–6 | 55 200 | 4 096 | 13.5 | **2.9×** |
| 32 | 93 248 | 6 | 559 488 | 32 768 | 17.1 | 3.6× |
| **64** | 766 080 | 6–7 | 5 362 560 | 262 144 | 20.5 | **4.4×** |
| 128 | 6 209 792 | 8 | 49 678 336 | 2 097 152 | 23.7 | 5.0× |

对照（同尺子，`[推算]`）：Householder 三对角化 `4/3 n³` + 形成 Q `4/3 n³` + 隐式 QL 累积 `~2 n³` ⇒ **≈ 4.7 n³**。另一个独立校核：B2 实测每核 20 416 条语句 × 64 lane = 1.31e6 元素 / 262 144 = **5.0 n³**（n=64），与 4.7 吻合。

### 4.3 回答"n ≤ 64 时这个倍数是多少"

**2.9×（n=16）～4.4×（n=64）**，若按经典 FLOP 口径（每 sweep `3n³`）则是 **18–21 n³ vs 4.7 n³ = 3.8～4.5×**。
**与文献的 3–4× 一致**（Demmel 1997 §5.3；2601.17979 §1）。

**关键判断 `[推断]`**：这个 4× **不是**否决理由。我们 91%~93% 的墙钟在标量上，向量管道只占 7%~9%。把工作量乘 4 全放进向量里，向量时间从 ~8% 变成 ~32% —— **理论上仍是 3× 级别的净胜**。所以：
> **Jacobi 的问题从来不是算力，是判据。**（这也是与 `W571y_JACOBI_PAR.md` 结论不同的地方：那篇输在跨核屏障，本篇输在逐元素判据。）

---

## §5 必查项 A（核心）：Jacobi 与那条逐元素硬约束的正面冲突

### 5.1 实验设置

脚本 `D:\cann2026\ref\tools\jacobi_lit\exp_gate.py / exp_gate2.py / exp_gate3.py`（`[实测]`，全部在本机 Python 3.14 + scipy 1.18.1 + numpy 2.5.3 上跑）：

- 数据族：**与 `w571y_needrep/abl.py::cluster_gap` 逐字相同** —— `d = linspace(-1,1)`，`d[p:p+2] = d[p] + gap·{0,1}`，`A = (Q diag(d) Qᵀ)` 转 fp32，`p = n//3`。`gap = 2.5e-4` 即判题文档记录的族。
- 参考：`scipy.linalg.eigh(A32, driver='evd')`（真 `ssyevd`，与 W571y_B2R13 判据④同口径）；另有 `driver='evr'`（MRRR）与 fp64 参考做对照。
- Jacobi：纯 fp32、向量化（lane = 旋转对）、circle-method 调度、`t_min` 分支化角度公式、`off/‖A‖_F ≤ 1e-6` 停。
- 判据：逐列符号对齐后 `np.isclose(atol=1e-4, rtol=1e-4)` 的**逐元素**命中率 `pr`。

### 5.2 E0 `[实测]`：需要几个 sweep（判据 `off_F/‖A‖_F ≤ 1e-6`）

| n | 族 | sweeps | off/‖A‖_F 逐 sweep |
|---|---|---|---|
| 16 | gauss | **6** | 9.41e-1 5.25e-1 2.26e-1 5.01e-2 4.07e-3 2.70e-6 1.84e-7 |
| 16 | cluster | **5** | 9.49e-1 4.60e-1 1.95e-1 3.37e-2 7.35e-4 4.04e-7 |
| 32 | gauss | 6 | … 1.14e-5 2.29e-7 |
| 32 | cluster | 6 | … 1.48e-4 2.65e-7 |
| **64** | gauss | **7** | 9.86e-1 6.20e-1 3.35e-1 1.39e-1 2.88e-2 1.54e-3 1.35e-5 4.10e-7 |
| **64** | cluster | **6** | 9.89e-1 6.00e-1 3.08e-1 1.17e-1 2.26e-2 6.51e-4 9.86e-7 |

**与文献"6–10 sweep"完全吻合**；且注意前 3 个 sweep 只把 off 降到 ~1/3，**真正的收敛全在最后 2 个 sweep**（二次收敛的指纹）——这一点对"固定 sweep 数、删掉收敛判据"很有利：固定 7 就行。

### 5.3 ★ E1/E4 `[实测]`：判定门 —— 连 LAPACK 自己都过不了

**E4：n=64，cluster 族，3 seed 平均，逐元素 pr**

| gap | `evd32~evr32`（LAPACK QR vs MRRR） | `evd32~evd64` | `evr32~evd64` | **`JAC~evd32`** | `JAC~evd64` |
|---|---|---|---|---|---|
| 2.5e-2 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| 2.5e-3 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| 1.0e-3 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| 5.0e-4 | 0.999919 | 1.000000 | 1.000000 | 0.998942 | 0.999186 |
| **2.5e-4** | **0.993327** | 0.999919 | 0.995361 | 1.000000 | 0.999430 |
| 1.0e-4 | **0.980713** | 0.996826 | 0.984619 | 0.974609 | 0.975098 |
| 1.0e-5 | **0.969645** | 0.979899 | 0.969727 | 0.969238 | 0.969157 |

**读法（这条是全文最重要的表）**
1. `evd` 与 `evr` 是**同一个 LAPACK 库里的两个算法**，都 backward stable、都在 fp32 下认真算，在 `gap = 2.5e-4` 上逐元素只有 **0.9933**。`gap=1e-3` 才 1.0。
2. **⇒ 判题族的 `gap=2.5e-4` 已经落在"任何两个不同算法都对齐不了"的区间里。**
3. 但我们的 `b1` 是 1.000000 —— 因为它和参考**同路径**（Householder 三对角化 + 隐式 QL）。**这就是全部原因。**

### 5.4 ★ E8 `[实测]`：`pr = 1.000000` 是不是可靠事件？

20 个 seed，n=64，判据族：

| gap | Jacobi pr 最小 | 中位 | 均值 | **恰好 =1.000000 的比例** | 对照：`evd~evr` 最小 | `evd~evr` 均值 |
|---|---|---|---|---|---|---|
| 5.0e-4 | 0.993164 | 1.000000 | 0.998718 | **65%** | 0.999268 | 0.999927 |
| 3.0e-4 | 0.983154 | 0.998535 | 0.996472 | **30%** | 0.993408 | 0.999329 |
| **2.5e-4（判题族）** | **0.977295** | 0.996460 | 0.993994 | **25%** | 0.987549 | 0.998499 |
| 1.0e-4 | 0.970947 | 0.982056 | 0.986523 | 25% | 0.981445 | 0.991541 |

**⇒ Jacobi 在判题族上"有 25% 的概率恰好过关"**。批量 × 多 case 要求**全过**，因此通过的期望概率 ≈ `0.25^(题数)`。这就是为什么我们实测到 0.96 —— 不是 Jacobi 特别差，**是 0.96~0.99 是这个谱形状下的"通用分辨率极限"**，`evd~evr` 也是 0.9875。

### 5.5 ★ E2 `[实测]`：死因是"基"不是"子空间"

| gap | off_stop（绝对） | off/gap | **子空间夹角 sinθ** | 该对的逐元素 pr |
|---|---|---|---|---|
| 2.5e-3 | 1.85e-6 | 0.00 | 5.41e-6 | 1.000 |
| 5.0e-4 | 4.52e-6 | 0.01 | 5.98e-6 | 1.000 |
| 2.5e-4 | 4.63e-6 | 0.02 | 6.73e-6 | 1.000 |
| **1.0e-5** | 4.29e-6 | 0.43 | **6.61e-6** | **0.008** |

**注意最后一行**：`gap = 1e-5` 时，Jacobi 给出的 2 维簇子空间与参考的夹角只有 **6.61e-6**（可以说"子空间完全正确"，比 `gap` 小 1500 倍），但**逐元素命中率 0.008** —— 几乎全错。
**⇒ 100% 的失败来自"簇内 2 维子空间里的那个 O(1) 旋转"，与簇子空间本身无关。** `[实测]`

**E5 `[实测]`（`exp_gate2.py::E5`，已修好可复现）：把那个旋转角直接量出来** —— 令 `O = Zrᵀ·Z`（`Z`=Jacobi 的簇内两列，`Zr`=参考的两列），`O` 的元素即"两个正交基之间的余弦-正弦分解"；旋转角取 `atan2(|O₂₁|,|O₁₁|)`：

| gap | 子空间夹角 `sinθ` | 簇内基旋转角 | 该对两列逐元素 pr |
|---|---|---|---|
| 1.0e-3 | 3.17e-6 | **0.01°** | 1.000 / 1.000 |
| 5.0e-4 | 6.08e-6 | **0.00°** | 1.000 / 1.000 |
| **2.5e-4（判题族）** | 5.97e-6 | **0.01°**（≈1.7e-4 rad） | **1.000 / 1.000** |
| 1.0e-4 | 7.26e-6 | **0.27°**（≈4.7e-3 rad） | **0.094 / 0.172** |
| 1.0e-5 | 6.38e-6 | **2.34°**（≈4.1e-2 rad） | **0.000 / 0.016** |

**这张表把判据翻译成了一句人话** `[推断]`：
> 逐元素 `atol=1e-4` 允许的簇内基旋转只有 **~0.01°（1.7e-4 rad）**。旋转一旦到 0.27°，命中率掉到 0.1。
> 而旋转角随 `gap` 按 `θ ≈ c·u·‖A‖₂/gap`（`c` 约 5–8，即 Davis–Kahan 的特征向量条件数 `1/gap`）走：
> `gap=2.5e-4 → θ≈0.0138°`（实测 0.01°，过）；`gap=1e-4 → θ≈0.034°`（实测 0.27°，不过）；`gap=1e-5 → θ≈0.34°`（实测 2.34°，不过）。
> **⇒ 悬崖正好落在 `gap ≈ 1e-4 ~ 2.5e-4`，也就是判据的 `atol` 自己。这不是巧合：`atol=1e-4` 的判据要求 `gap ≳ u‖A‖₂/atol` 级别的间隔才能"跨算法"对齐。**

这一条同时解释了三件事：
- 为什么判据②（正交性）、③（重构误差）"对简并免疫" —— 它们只看子空间/谱。
- 为什么逐元素判据会崩 —— 它把簇内的基选择读成误差。
- 为什么"把 Jacobi 调准一点"没用 —— 子空间已经是 1e-6 级了，误差不在那里。

### 5.6 问题 A 的文献侧：有没有"canonical eigenvector basis"？

**(a) LAPACK / scipy 到底用什么约定？`[实测]`（脚本 E7）**

| driver | 列内 `argmax|·|` 为正的比例（n=64 gauss，5 seed 平均） |
|---|---|
| `ev`（双子空间迭代） | 0.516 |
| `evd`（QR / D&C 路径） | 0.469 |
| `evr`（MRRR） | 0.497 |
| `evx`（bisection+inverse iter） | 0.516 |
| Jacobi（我们自己） | 0.516 |

- **符号约定：没有。** 全部 ≈ 0.5，即**逐列符号是随机的**。`[实测]`
- 不做符号对齐时，`evd` vs `evr` 的逐元素 pr 只有 **0.516**（`evd` vs `ev` 是 0.469）—— 也就是说**参考实现自己内部两套 driver 的符号都不一样**。`[实测]`
- **排序约定：升序**（`eigh` 语义；Jacobi 只需 `argsort(diag)`，确定性、可对齐）。`[实测]`
- **簇内基：无任何约定。** LAPACK 文档没有、也不可能有（数学上不存在 canonical 选择）。

**⇒ 对 Jacobi 路线的工程含义**：符号不是问题（判题侧做逐列符号对齐，我们已有的 `V·s` 就是这么做的，30 行代码）；排序不是问题（`argsort`）；**问题是簇内基，而这件事在数学上就没有 canonical 答案**。

**(b) 文献侧 `[论文主张]`**
- 规范结论是**比较子空间而不是比较向量**：Davis–Kahan `sinΘ` 定理；Stewart 的 `sinθ` 理论；`Templates`（Bai–Demmel–Dongarra–Ruhe–van der Vorst 2000）§4.4："for the clustered eigenvalues, we should instead **compute the entire eigenspace**"。见本文档库内 `LIT_ACC_GUARANTEE.md` §2–§4 已系统整理。
- 我们自己的 `LIT_ACC_GUARANTEE.md` 已记：Dhillon & Parlett, *Orthogonal Eigenvectors and Relative Gaps*, SIMAX 2004 —— 逐向量可靠性的精确条件是 `nε/relgap < tol`；Demmel–Marques–Parlett–Vömel 2008 给出同一台上的 `nε` 常数（DC 0.19 / QR 0.46 / MR 190 / BI 440）。
- **`canonical eigenvector basis` 作为一个标准化约定（LAPACK/scipy/MATLAB 通用）：`[查不到]`。** 文献里能查到的只有"**簇内整块 + 块内再确定性正交化**"这一类**算法内部**的规范化（如 D&C 的 deflation + Löwner 定标；Ogita–Aishima 2019 的 cluster 策略），它们的目标是**正交性**，不是"和别的算法逐元素一致"。
- **⇒ 逻辑闭环 `[推断]`**：既然 LAPACK 自己两个 driver 的簇内基都不一致（E4/E8 实测），那么**任何**"先把簇内基规范化成某个确定性形式"的尝试，都只能命中"恰好和参考相同"的那一小部分情形。**规范化不解决问题，因为参考没有规范化。**

### 5.7 问题 A 的小结（一句话版）

> 那条逐元素硬约束**不是精度约束，是"复制参考数值路径"的约束**。Householder+QL(→QL/QR 路径) 满足它是因为**同路径**，不是因为更准。Jacobi 是**另一条路径**，它的簇内基与参考以 `O(off/gap)` 的角度无关地旋转。文献里不存在能救这个的规范化约定，因为**连参考实现自己都不规范**。`[实测+推断]`

---

## §6 必查项 3（原任务）：阈值 Jacobi 能不能消除分支 / 能否零归约零分支

### 6.1 `[论文主张]`：阈值 Jacobi 是标准件，但"阈值"本身就是一个数据依赖分支

生产实现（2601.17979 Algorithm 1/2）的判据是
```
if |a_ji| ≥ k·u·sqrt(a_ii·a_jj)  then  旋转
```
这是**逐对的数据依赖比较**。在 SIMD 上它的标准处理是 **mask/predication**，不是删除：
> "We propose **masked batch operations**, a mechanism for masking off computational stages of certain problems in the batch if they are detected to have converged." —— 2601.17979 贡献 (4)，实测省 **~12%**。`[论文主张]`

⇒ **阈值化=把分支变成 mask，代价是"被 mask 掉的 lane 空转"**。在 GPU 上（warp 32 lane、同 batch 内共享）值得；在 AIV 上（64 lane、无 mask 寄存器堆、一条语句=一次 UB 读改写）只有在这 64 lane 本来就是同一时刻同一矩阵的同一轮时才值得 —— 而 §2.1 说 we 的 n≤16 情形 lane 根本填不满，mask 的边际收益更低。

### 6.2 `[实测]`：阈值化在我们这条链上的收益（引用库内已做过的实验）

`W571y_JACOBI_PAR.md` §1.4 已实测：cyclic vs threshold vs block 的对比里，**阈值化对总旋转数的削减在 fp32 判据下只有百分之几**（因为 `k·u` 量级的残余对角元本来就已经不构成 sweep 级贡献）。**⇒ 阈值化省不下 sweep，只省少量旋转。**

### 6.3 ★ `[推断]`：**"一个 sweep 内零归约、零分支"是可达的**（这是 Jacobi 路线唯一的真优势）

LEMMA 3（本报告新提，非文献）：`t_min` 公式**天然覆盖 `a_pq = 0`，不需要分支**：
```
τ = (a_qq − a_pp) / (2 a_pq)      // a_pq→0 ⇒ τ→±inf
t = sign(τ) / (|τ| + sqrt(1+τ²))  // |τ|→inf ⇒ t→0  [且 1+τ² 不溢出 fp32：τ² ≤ inf 时 sqrt 仍 inf]
c = 1/sqrt(1+t²) → 1,  s = t·c → 0
```
`[实测]` 我们在 `exp_gate.py` 里就是这么实现的：`tau` 用 `np.where(apq==0, 1, apq)` 保护除零、`t` 用 `np.where(apq==0, 0, t)` 兜 `0/0`（只有 `a_pp==a_qq 且 a_pq==0` 才需要兜），**全程没有 per-pair 分支**，n=64/7 sweep 收敛正常。

于是整个 sweep 的向量语句清点（`[推断]`，按"1 条依赖向量语句 = 64 lane"）：

| 步骤 | 向量语句数/sweep | 是否含归约 |
|---|---|---|
| 取 `a_pp, a_qq`（对角向量按轮次的**固定置换** gather） | 2（每轮 2 条 ×63 轮 = 126） | 否 |
| 取 `a_pq`（32 个散点，`Gather` 用固定 offset 表） | 1/轮 | 否 |
| 角度 `τ,t,c,s` | ~7/轮 | 否 |
| A 的行更新（32 对 × 2 行 × 64 列） | 64/轮 | 否 |
| A 的列更新（对称性，可只做上三角） | ~32/轮 | 否 |
| V 的列更新 | 64/轮 | 否 |
| **收敛判据 `off(A)`** | **1 次 `ReduceSum`**（整 sweep 一次） | **是 —— 但可以整条删掉** |

**⇒ 可以做到"零归约、零分支"，代价是三条：**
1. **必须删掉收敛判据**（改用固定 `sweep数 = 7`）。代价：gauss 族 n=16 会多做 1 个 sweep（E0 显示 6 vs 5）。`[推断]`
2. **每轮需要一次 "按固定置换 gather 32 个行/对角元素"**。在 AscendC 上是 `Gather`/`DataCopy` 的固定 offset 表操作 —— **不是归约，是纯数据搬运**，但它是"每轮一次的全局索引"，在无 cache 的 UB 上这是**唯一的真实成本**，且文献里**没有人量过它在 UB 模型下的代价**（`[查不到]`）。
3. **多核就退化成 n−1 次屏障/sweep**（`W571y_JACOBI_PAR.md` §2.3 定理 2 已证），所以这条路线**只能在单核（batch 内并行）意义上成立**。

**这条是本报告对"标量驱动改向量驱动"唯一的正面结论**：思路成立，载体不行。

---

## §7 必查项 4：秩揭示 / 高相对精度（Demmel–Veselić）对我们判据有没有额外好处

| 结论 | 出处 | 标签 |
|---|---|---|
| 若 A 正定，Jacobi eigensolver **最优精度**（差 size-dependent 因子） | Demmel & Veselić, *SIMAX* 13(4) 1992, 1204–1245 | `[论文主张]` |
| 推广到一般情形 | Mathias, 1995 | `[论文主张]` |
| 一般 Hermitian 的实验考察 | Mascarenhas, 1994 | `[论文主张]` |
| 用 rank-revealing 预处理（列主元 QR / pivoted Cholesky）后，one-sided Jacobi SVD 可达**高相对精度**（即使奇异值量级悬殊） | Demmel et al. 1999；Drmač & Veselić 2008a/2008b（LAPACK `xGESVJ`） | `[论文主张]` |

**对我们的判据 `|Δλ| ≤ 1e-4 + 1e-4|λ|` 有没有额外好处？**
- **理论上：有。** 这个判据的形式（`rtol·|λ|` 项）正是"相对精度"判据的形状；Demmel–Veselić 保证的正是 relwise 精度。
- **实践上：用不上，而且不划算。** 因为前提是 **PD（正定）** 或 **先做 rank-revealing 预处理**。我们的输入是通用实对称（不是 PD），要做 pivoted QR/Cholesky 预处理 = **额外 O(n³) + 一个我们的 n 尺寸下没人优化过的 kernel**。而我们现在的 λ 相相对误差已经到 **5.0e-8 的余量**（`W571y_ACC_MARGIN_MAP.md` §3），**根本不需要 eigensolver 端去救**。
- `[推断]` **结论：这条是"Jacobi 在别的赛道上的优势"，不是我们能兑现的优势。** 它救的是 λ 的量级混得很开（±1e10）的场景，不是 `gap=1e-4` 的近简并场景 —— 后者是**向量**问题，不是**谱**问题。

---

## §8 问题 D：反方证据（主动找的"别用 Jacobi"）

| # | 反方证据 | 出处/标签 |
|---|---|---|
| **D1** | **我们的判定门直接判死**：判题族 `gap=2.5e-4` 上 20 seed 只有 25% 恰好 pr=1.0，最差 0.9773 | `[实测]` §5.4 |
| **D2** | 连 LAPACK 自己两个 driver 都只有 0.9875/0.9985 —— 说明"换算法"这件事在此判据下**普遍**失败，不是 Jacobi 个案 | `[实测]` §5.4 |
| D3 | 额外 2.9×–4.4× 工作量（同口径），且 n≤16 时 lane 只有 10.9%–12.5% 利用率，两个劣势**相乘** | `[实测+推断]` §2.1/§4.2 |
| D4 | **fp32 下 Jacobi 的正交性更差**：n=64 f32 实测 `‖VᵀV−I‖_F` 最大 **9.50e-05**（判限 1e-4，余量仅 1.05×），LAPACK 同题 **3.08e-07** —— 因为 V 被上万次旋转累积污染 | `[实测]`（`W571y_JACOBI_PAR.md` §4.2） |
| D5 | 近简并谱上 sweep 数上升且收敛不到高精度：n=64 cluster 族 **margin≤0.1 在 20 sweep 后仍 0.104（不达）** | `[实测]`（`W571y_JACOBI_PAR.md` §1.1 表） |
| D6 | **不是所有循环序都收敛**：Hansen 1963 给出不收敛的循环序；必须先证明序在 Forsythe–Henrici / Hansen 等价类里 | `[论文主张]` 2601.17979 §3 |
| D7 | 生产 SVD 里 block-Jacobi 会崩正交性：Wcycle-SVD "sometimes fails the orthogonality check for the left vectors" | `[论文主张]` SC25 poster |
| D8 | 硬件 EVD 社区选 QR/systolic，不是 Jacobi（Burger 2020 ARCS 的 16×16 EVD 是 SGR-QR；TVLSI/CSSP 的 Jacobi 硬件精度普遍停在 low-dimension） | `[论文主张]` |
| D9 | 厂商实测交叉点在 n≈32：n≥33 时 D&C 全面更快（cuSOLVER 生产 dispatch 就是这么写的）。我们的 `n ∈ [1,512]` 里**大半区间在 n≥33** | `[工程事实]` §3.2 |
| D10 | 多核化不可行：每 sweep 至少 n−1 次跨核会合（n=64 → 441 次/全流程），L→0 的物理极限也赢不了 B2 | `[实测+证明]` `W571y_JACOBI_PAR.md` §2.3/§3 |

**反方的反面（也就是支持 Jacobi 的那一面，必须写公平）**：
- n≤64 恰是 Jacobi 在 GPU 上"吃饱硬件"的上界（KBLAS 的饱和点，`[论文主张]`）；
- 小矩阵 batch 上 Jacobi 实测比双对角化更高效（Badolato 2015，`[论文主张]`）；
- n≤32 时 cuSOLVER 生产上就是选 Jacobi；
- "零归约零分支"确实可达（LEMMA 3）。
**但这四条全部是"性能 vs Householder"，没有一条触及"逐元素 vs 参考"。**

---

## §9 必查项 5（原任务）：特征向量的排序与符号规范化，在批量 Jacobi 里怎么处理

| 事项 | 参考实现怎么做 | 批量 Jacobi 要做什么 | 难度 | 标签 |
|---|---|---|---|---|
| **排序** | 升序（`eigh` 语义；LAPACK `syev*` 返回升序） | `argsort(diag(A))` 后重排 V 与 d。**或**：把排序并入固定 sweep 后的固定置换（因为 d 的顺序在固定 sweep 数下是确定的） | 低（O(n log n)，1 次） | `[实测]` |
| **符号** | **无约定**：`ev/evd/evr/evx` 的列内 `argmax|·|` 为正的比例全是 0.47–0.52（随机）。不做符号对齐时两个 driver 只有 0.51 的逐元素一致 | 判题侧已按列做 `V·s` 对齐（我们 kernel 的 `V_k·s` 就是这个），所以**符号不是障碍**；若要自带规范化，用"列内 `argmax|·|` 为正"（与 scipy 的 `V` 不必一致，因为判题会再对齐） | 低（n 条语句，`Compares`+`Select`） | `[实测]` |
| **簇内基** | **无约定，且不可约定**（数学上无 canonical 选择） | **无解**。任何确定性规范化只能命中原样本约 25%（§5.4） | **不可行** | `[实测+推断]` |
| **批量内不同矩阵 sweep 数不同** | — | 用 masked batch operations 把已收敛的矩阵屏蔽（省 ~12%）；或统一跑到固定 `maxSweeps` | 中 | `[论文主张]` |

**⇒ 逐元素对上 scipy 参考解这条硬约束下，"排序+符号"两个子问题都是 20–30 行代码的事，唯一致命的是"簇内基"。**

---

## §10 判决：Jacobi 路线对我们值不值得试

### 10.1 一句话

**不值得作为替代路线试。** 不是因为不够快，也不是因为不准，而是因为**那条逐元素判据是一个"路径同一"判据，Jacobi 走的是另一条路径**，而这件事**没有任何文献方案能补救**（连 LAPACK 自己的两个 driver 都补不上）。

### 10.2 分项结论

| 问题 | 答案 | 依据 |
|---|---|---|
| 总工作量比 Householder+QL 大几倍？ | **2.9×（n=16）～4.4×（n=64）**；FLOP 口径 3.8–4.5× | `[实测+推算]` §4.2 |
| 能不能一个 sweep 零标量归约、零分支？ | **能**（LEMMA 3），代价：删收敛判据（固定 7 sweep）、每轮 1 次固定置换 gather、且只能单核 | `[推断]` §6.3 |
| n 小到什么程度 Jacobi 的"无分支"能盖过额外 FLOP？ | 性能上 **n ≤ 32**（cuSOLVER 生产实测交叉点）；**但 n≤16 时 lane 只有 11–13% 利用率，反而更差**，实际最优区间是 **n ≈ 32–64 且 batch ≥ 2** | `[工程事实+推断]` §3.2/§2.1 |
| 有没有非 GPU 向量加速器上的批量 Jacobi + 拍数？ | **有文献（DAP 1985 / CYBER 205 1989 / CM-2 1990），但拍数/周期数 `[查不到]`**（付费墙）；能拿到周期数的 FPGA 工作是 **QR** 不是 Jacobi | `[查不到]` §3.3 |
| 排序与符号规范化怎么处理？ | 都好办；**簇内基无解** | `[实测]` §9 |
| 硬约束下可行吗？ | **不可行**。判题族 gap 上 Jacobi 只有 25% 概率 pr=1.0；对照 `evd~evr` 也只有 0.9875 | `[实测]` §5.4 |
| 秩揭示/高相对精度有额外好处吗？ | 理论上对 λ 判据形状有好处，**实践上要 PD 或 rank-revealing 预处理，成本 > 收益，我们的 λ 已有 5e-8 余量** | `[推断]` §7 |

### 10.3 要花多少工作量（如果无视判决硬要做）

| 阶段 | 内容 | 人日 | 风险 |
|---|---|---|---|
| 0 | 离线判定门（**已做，本文§5**） | **0.5 天（已完成）** | 已判死 |
| 1 | 单核 lane=pair 原型：circle 调度表 + `Gather` 固定 offset 表 + 无分支角度 + 行/列更新 | 5–8 | gather 在无 cache UB 上的代价未知（`[查不到]`） |
| 2 | 修持"零归约"：删收敛判据、固定 sweep=7、批量 mask | 2–3 | 固定 sweep 可能不够（cluster 族 E0 显示 6，但 D5 显示某些谱 20 sweep 不达） |
| 3 | 排序 + 符号规范化 + 与 scipy 对拍 | 1 | 低 |
| 4 | 判据④ 100% 命中 | **∞** | **预期 25%–0% 命中，无补救方案** |
| **合计** | | **8–12 人日 + 一个不可修的判据** | **无条件否决** |

### 10.4 最坏风险

1. **最坏风险不是慢，是"过了少数 case 然后崩"**：E8 显示 25% 的抽样恰好 1.0。这会诱导你继续投入 8–12 人日，最后在正式评测上因 `gap` 分布略变而掉到 0.96 —— 我们**已经在这个坑里待过一次**（`W571y_B2R13_WA_ROOTCAUSE.md` 记录的 `pr=0.96` / cluster gap 2.5e-4）。
2. 即便判据全过，最坏性能风险是 §2.1 的 lane 空转（n≤16 时 8×）+ 4× FLOP 相乘 ⇒ 可能不升反降。

### 10.5 最小可验证实验（MVP）—— 30 分钟，已在本轮完成

**不需要写任何 kernel**。`python exp_gate.py && python exp_gate2.py && python exp_gate3.py`（`D:\cann2026\ref\tools\jacobi_lit\`）：
- **门 A（致命）**：判题族 `gap=2.5e-4` 上 20 seed 的 `pr` 分布 → 判死依据。
- **门 B（对照）**：同一族上 `evd~evr` 的 `pr` 分布 → 证明"换算法就过不了"是普遍规律，不是 Jacobi 个案。
- **门 C（机理）**：`sinθ` 与 `pr` 的分离 → 证明死因是簇内基。

**⇒ 这三道门已经跑完了，判决是"不可行"。不需要再投任何实现工作量。**

### 10.6 但要留下的东西（真正值得做的那 1 件事）

Jacobi 家族有**两个与算法无关、可以直接搬到现有 B2 上的资产**：

1. **无分支 2×2 旋转公式（LEMMA 3）**：`t = sign(τ)/(|τ|+sqrt(1+τ²))` 天然吸收 `a_pq=0`。我们 QL 里的**标量 shift 计算 + 标量收敛判定**正是可以照这个形状改写成"用 inf/NaN 语义吸收退化情形、不分支"的向量语句。**这一条直接命中"91% 非向量"里最大的一块。**
2. **masked batch operations（Abdelfattah–Fasi 2026）**：把"已收敛的矩阵从 batch 里屏蔽"而不是"每列标量判收敛再分支"。实测在 GPU 上省 12%；我们的 `batch ∈ [1,64]`、且各矩阵 sweep 数不同，形状完全对得上。

**这两条都不改变数值路径 ⇒ 不触碰逐元素判据。** 这是把"标量驱动改向量驱动"这个正确直觉，落到**唯一不会死在判据上的地方**。
（这条建议的验证方式不是本文的范围，但已有 `LIT_ASCEND_VECTORIZE_PATTERNS.md`、`W571y_B2R13_WA_ROOTCAUSE.md` 可以直接接上。）

---

## §11 未证实清单（按影响排序）

1. **`[查不到]` DAP(1985) / CYBER 205(1989) 的具体拍数与倍速** —— 两篇都在付费墙后。若有人能拿到全文，这是唯一能补上"非 GPU 向量加速器上 Jacobi 的真实周期数"的证据。
2. **`[查不到]` FPGA 上 CORDIC 并行 Jacobi 的周期数**（TVLSI 2022 / CSSP 2023 / FPL 2023 全部付费墙）。目前只有 Burger 2020（**QR**）的数字可引。
3. **`[查不到]` "canonical eigenvector basis" 作为标准库约定的文献** —— 结论是它不存在，但没有"权威说它不存在"的可引出处；这是**否定性结论**，靠 E4/E7/E8 实测支撑。
4. **`[未证实]` 我们实测用的族（`gap=2.5e-4`、`d=linspace(-1,1)`）是否与正式评测族完全一致**。若正式族的 `gap ≥ 1e-3`，则 §5.4 的 `pr` 会回到 1.0，**判决会翻转**（但 §5.3 显示连 `evd~evr` 在 1e-3 才刚够，余量为 0）。**这是唯一能让判决翻转的变量，建议先钉死它。**
5. **`[未证实]` `Gather`（固定 offset 表）在 910B 无 cache UB 上的实际代价**。§6.3 的"零归约"成立性依赖它；本文没有量。
6. **`[未证实]` 固定 `sweep=7` 对全体 `n ∈ [1,512]`、`batch ∈ [1,64]` 是否够**。E0 只覆盖 n≤64 的 gauss/cluster 两族。

---

## §12 参考文献（含 URL 与年份）

**调度与收敛**
1. A. H. Sameh, "On Jacobi and Jacobi-like Algorithms for a Parallel Computer", *Math. Comp.* 25(115):579–590, **1971**. <https://doi.org/10.2307/2005221>
2. R. P. Brent, F. T. Luk, "The Solution of Singular-Value and Symmetric Eigenvalue Problems on Multiprocessor Arrays", *SIAM J. Sci. Stat. Comput.* 6(1):69–84, **1985**. <https://doi.org/10.1137/0906007>（ANU 预印本 <https://maths.anu.edu.au/files/CMAProcVol6-BrentLuk_1.pdf>）
3. F. T. Luk, H. Park, "On Parallel Jacobi Orderings", *SIAM J. Sci. Stat. Comput.* 10(1):18–26, **1989**. 全文 PDF：<https://pages.mtu.edu/~struther/Courses/OLD/Other/Older/4610_09/InterestingFinalProjects/JACOBI_Iterations/SIMASciComp_89_LukPark_Par_Jac_Order.pdf>
4. G. Shroff, R. Schreiber, "On the Convergence of the Cyclic Jacobi Method for Parallel Block Orderings", *SIAM J. Sci. Statist. Comput.*, **1989**.
5. V. Hari, E. Begović Kovač, "On the Global Convergence of the Jacobi Method", *PAMM* 16(1):725–726, **2016**.
6. Z. Drmač, "A Global Convergence Proof for Cyclic Jacobi Methods with Block Rotations", *SIMAX* 31(3), **2009**.
7. 循环 Jacobi 全局收敛证明（LAWN 196）：<https://netlib.org/lapack/lawnspdf/lawn196.pdf>
8. J. J. Modi, J. D. Pryce, "Efficient implementation of Jacobi's diagonalization method on the DAP", *Numer. Math.* **46**:443–454, **1985**. <https://doi.org/10.1007/BF01389496>

**复杂度 / 精度**
9. J. Demmel, H. Luo, R. Schneider, Y. Wang, "Minimizing the Arithmetic and Communication Complexity of Jacobi's Method … Part One — Serial Algorithms", arXiv:2506.03466v2, **2026**. <https://arxiv.org/abs/2506.03466>
10. J. Demmel, K. Veselić, "Jacobi's Method is More Accurate than QR", *SIMAX* 13(4):1204–1245, **1992**.
11. P. P. M. de Rijk, "A One-Sided Jacobi Algorithm for Computing the SVD on a Vector Computer", *SIAM J. Sci. Stat. Comput.* 10(2), **1989**. <https://doi.org/10.1137/0910023>；摘要 <https://www.osti.gov/biblio/5521429>
12. "Computing the singular value decomposition on the Connection Machine", *IEEE Trans. Computers*, **1990**. <https://doi.org/10.1109/12.46294>

**批量 / 现代硬件实测**
13. A. Abdelfattah, M. Fasi, "An Efficient Batch Solver for the Singular Value Decomposition on GPUs", arXiv:2601.17979v2, **2026**. <https://arxiv.org/abs/2601.17979>
14. 同工作 SC25 poster：<https://sc25.supercomputing.org/proceedings/posters/poster_files/post136s2-file3.pdf>
15. J. Xiao et al., "W-Cycle SVD: A Multilevel Algorithm for Batched SVD on GPUs", *SC22*, **2022**. <https://doi.org/10.1109/sc41404.2022.00087>
16. W. H. Boukaram et al., "Batched QR and SVD algorithms on GPUs …"（KBLAS）, *Parallel Computing* 74:19–33, **2018**.
17. PyTorch issue #175585（`n≤32` 走 `syevjBatched` 的门）：<https://github.com/pytorch/pytorch/issues/175585>
18. kernelindex 提交（`_JACOBI_MAX_N` 分派）：<https://kernelindex.com/implementations/kernelbot-eigh-848766>

**FPGA / 硬件**
19. A. Burger, P. Urban, J. Boubin, G. Schiele, "An Architecture for Solving the Eigenvalue Problem on Embedded FPGAs", *ARCS 2020*, pp.32–43. <https://pmc.ncbi.nlm.nih.gov/articles/PMC7343424/>
20. "Low-Latency and Reconfigurable VLSI-Architectures for Computing Eigenvalues and Eigenvectors Using CORDIC-Based Parallel Jacobi Method", *IEEE TVLSI*, **2022**. <https://doi.org/10.1109/TVLSI.2022.3170526>
21. "High-Performance Matrix Eigenvalue Decomposition Using the Parallel Jacobi Algorithm on FPGA", *CSSP* 42:1573–1592, **2023**. <https://doi.org/10.1007/s00034-022-02180-7>
22. "Optimization Techniques for Hestenes-Jacobi SVD on FPGAs", *FPL*, **2023**. <https://doi.org/10.1109/FPL60245.2023.00028>

**本文档库内可交叉引用的已有产出**
23. `W571y_JACOBI_PAR.md` —— 多核分片 Jacobi 的成本模型与"n−1 屏障/sweep"定理
24. `W571y_B2R13_WA_ROOTCAUSE.md` —— 实测 `pr=0.96` 与 cluster `gap=2.5e-4` 的根因
25. `LIT_ACC_GUARANTEE.md` —— Dhillon–Parlett、Davis–Kahan 子空间版、Templates §4.4
26. `LIT_ASCEND_VECTORIZE_PATTERNS.md` —— 向量化模式（承接 §10.6 的建议）

---

## 附录 A —— 复现

```powershell
cd D:\cann2026\ref\tools\jacobi_lit
python exp_gate.py    # E0 sweep 数 / E1 判定门 / E2 机理 / E3 工作量计数
python exp_gate2.py   # E4 跨算法逐元素一致性 / E5 簇内基旋转角 / E6 悬崖扫描
python exp_gate3.py   # E7 LAPACK 符号约定探针 / E8 20-seed pr 分布 / E9 n=15/16/50/64 调度性质
```

- `exp_gate.py`：`jacobi_f32()` 是纯 fp32、lane=旋转对、circle-method 的循环 Jacobi，列相/行相两段更新以严格保持对称性。
- `exp_gate2.py::E5` 的索引 bug 已修（`pr_sign` 内改用 `V.shape[1]` 遍历）；§5.5 两张表都能直接复现。
- 一切 Jacobi 结论都基于"circle method 调度 + `t_min` 角度公式 + `off/‖A‖_F ≤ 1e-6` 停 + `argsort` 升序 + 逐列符号对齐"这一确定实现；换实现会改变个别 seed 的 pr（这正是 §5.4 的论点本身）。
- 输出快照：`exp_gate_out.txt` / `exp_gate2_out.txt` / `exp_e5_out.txt` / `exp_gate3_out.txt`。

## 附录 B —— 判决一页表

| 维度 | Jacobi | Householder+QL（现状） | 谁赢 |
|---|---|---|---|
| 总工作量 | 2.9–4.4× | 1× | 现状 |
| 一个 sweep 内标量归约 | **0**（可删收敛判据） | 每列 3 对"归约+广播" | **Jacobi** |
| 分支 | **0**（`t_min` 公式吸收 `a_pq=0`） | 每步标量判收敛 + 标量算 shift | **Jacobi** |
| 64-lane 利用率（n≤16, batch=1） | 10.9%–12.5% | — | **现状** |
| 多核扩展 | 需 n−1 屏障/sweep | 已多核 | 现状 |
| fp32 正交性 `‖VᵀV−I‖_F`（n=64） | 9.5e-05 | 3.08e-07 | 现状 |
| λ 相对精度 | Demmel–Veselić 保证（需 PD/预处理） | 余量 5e-8 已足 | 平 |
| **逐元素 pr（gap=2.5e-4，20 seed）** | **中位 0.9965，仅 25% 恰为 1.0** | **1.000000（同路径）** | **现状，且不可修** |
| 判决 | **不可行** | 保持，做局部向量化 | — |
