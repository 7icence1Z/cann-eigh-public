# LIT_LAPACK_DRIVER_SELECT —— LAPACK 对称特征值 driver 全谱系对比与选择依据

> 检索日期：2026-11-03　｜　检索人：文献检索型研究代理（只读检索，未改任何源码）
> 目标平台：昇腾 910B，40 AIV @1.8 GHz，UB 188416 B，fp32，**无跨核 allreduce**
> 任务：实数对称矩阵 eigh，n = 15/16/50/64/200/256，batch 1~4
> 判据：`|Δλ| ≤ 1e-4 + 1e-4|λ|`；`‖VᵀV−I‖_F ≤ 1e-4`；`‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`

**引用规则**：带 `[原文]` 的是逐字抄录（来自 netlib `.f` 源码或 LUG HTML）；带 `[推导]` 的是本文基于文献的推算，已标明推理链；带 `[未证实]` 的进 §7。**本文没有编造任何论文、DOI、迭代次数或计时数字。**

**本次实际读到的第一手权威源**（不是二手转述）：
- netlib `dstebz.f` / `dstein.f` / `dlaebz.f` / `dlagtf.f` / `dstemr.f` 五个 `.f` 原文（全文抓取成功）
- LAPACK Users' Guide 3rd ed.（1999）node30 / node48 / node90 / node71 四节原文
- EISPACK `tridib.f` 原文（= Barth–Martin–Wilkinson 1967 论文的 Fortran 转写）
- ETNA 3(1995) 116–149 摘要页原文
- netlib `lapack/double/` 全目录索引（用于证伪 `dsyevj` 的存在性）

---

## §0 七行摘要

1. **"xSTEBZ+xSTEIN 是不是我们尺寸下的最优"——文献无法证实"最优"，但能证实它是唯一"按特征值完全并行、零跨核通信"的 LAPACK 官方路线，且 LAPACK 自己把 `xSTEBZ` 定为**三对角特征值精度的基准路径**（LUG：「`The eigenvalues of T may be computed with small componentwise relative backward error (O(ε)) by using subroutine xSTEBZ`」）。在"无 allreduce"这一硬约束下，它的劣势（经典串行成本模型下最慢）被抵消，优势（零同步、可区间/索引切分）被放大。
2. **但"最优"有三个明确的证伪条件**：① 我们的 n≤64 段里 λ 相只占 29%~45%，阶段 1/3（三对角化 + 回代 `V=Q·Y`）才是主成本，driver 选型对总时间的影响上限不到一半（LUG node71 对同一现象有原文表述）；② 判据 `‖VᵀV−I‖_F ≤ 1e-4` 恰好卡在 `xSTEIN` 的已知弱点上——LUG 只说「`xSTEIN` **almost always** returns orthogonal eigenvectors, but **can occasionally fail when eigenvalues are tightly clustered**」，而 `ORTOL=1e-3·‖T‖₁` 这个硬编码阈值是为**双精度** eps 设的，fp32 下同一常数偏松（§5.6 给出量化）。
3. **`dstebz` 的二分不是"按绝对容差"也不是"按固定步数"，而是三重判据**：`|b-a| < max(ABSTOL, PIVMIN, RELTOL·max(|a|,|b|))`（`dlaebz.f` 收敛判据原文），其中 `RELFAC=2.0`、`ABSTOL≤0` 时退化为 `ULP·‖T‖`。**平均/上限步数由初始宽度决定，不是随机量**：约 `log2(W₀/ATOL)` 次；`[推导]` fp32 默认 ≈ **25 次**，按我们 1e-4 判据 ≈ **15 次**，`ITMAX` 安全帽 ≈ **128 次**（幂指数全范围，基本不咬合）。
4. **`RANGE='I'/'V'` 是真特性，而且是被实现直接支持的**：`dstebz` 支持 `'A'/'V'/'I'` 三种（`'V'` 是半开区间 `(VL,VU]`），底层 `dlaebz` 甚至直接吃一个**区间队列**（`IJOB=2` 让整队区间共享同一个二分循环，`NBMIN` 是向量化阈值）。**这是把工作量按特征值切给 40 核的正确接口**：每核持一份 T（n=256 只有 2 KB），核间零通信。
5. **`dstein` 的两个硬编码常数已被源码证实**：`MAXITS = 5`、`EXTRA = 2`（`PARAMETER` 语句，编译期常量，不可运行期调整）；`ORTOL = 1e-3·ONENRM`，`ONENRM` = `‖T‖₁` 的行和最大值。正交化策略是**只在"相邻特征值间距 ≤ ORTOL"的簇内做单趟 MGS**（`GPIND` 指针在间距 > ORTOL 时重置），不是对全部已有向量做。
6. **`dstein` 是做了主元选择的**——`dlagtf` 原文：「`The factorization is obtained by Gaussian elimination with **partial pivoting** and **implicit row scaling**`」。它之所以对近乎奇异的 `(T−λI)` 仍稳，靠的不是避免奇异，而是 Peters–Wilkinson 1979 的理论：**反迭代解的病态只污染沿主特征向量方向的巨大分量，不污染方向本身**（误差 ~ `ε‖T‖/gap`，而非 `cond(T−λI)`）。
7. **浮点"位级二分"有文献支持，而且比想象中更"老"**：EISPACK `tridib.f`（Barth–Martin–Wilkinson 1967 的转写）**就在代码里实现了"区间两端已是相邻机器数"的终止判据**（`tst1=2(|xu|+|x0|); tst2=tst1+(x0-xu); if(tst2==tst1) 收敛`）。但 `[推导]` 对我们**不划算**：24 步换来的额外精度远超 1e-4 判据所需（15 步已够），真正必须继承的是它的**"中点不再移动就必须停"的防护**，而不是它追求的极限精度。

---

## §1 Q1 — 所有 driver 的算法与适用域

### 1.1 LAPACK 官方的四分法（[原文]，LUG 3rd ed. 1999, §2.3.4.1, node30）

<https://www.netlib.org/lapack/lug/node30.html>

> "There are four types of driver routines for symmetric and Hermitian eigenproblems. Originally LAPACK had just the simple and expert drivers described below, and the other two were added after improved algorithms were discovered. **Ultimately we expect the algorithm in the most recent driver (called RRR below) to supersede all the others**, but in LAPACK 3.0 the other drivers may still be faster on some problems, so we retain them."

| 族 | 名字 | 官方定位（[原文] 摘） |
|---|---|---|
| simple | `-EV` | "computes all the eigenvalues and (optionally) eigenvectors" |
| expert | `-EVX` | "computes all or a **selected subset**… **If few enough eigenvalues or eigenvectors are desired, the expert driver is faster than the simple driver**" |
| D&C | `-EVD` | "much faster than the simple driver for **large** matrices, but **uses more workspace**" |
| RRR | `-EVR` | "**the fastest algorithm of all (except for a few cases), and uses the least workspace**" |

注意这一段的两个隐含事实：①"-EVX 更快"的**前提是"few enough eigenvalues"**；求全谱时该前提不成立。②"EVR 最快"带着"except for a few cases"的限定，且是 1999 年（LAPACK 3.0）语境。

### 1.2 各 computational routine 的算法与代价（[原文]，LUG §2.4.4, node48）

<https://www.netlib.org/lapack/lug/node48.html>

| routine | 算法（原文关键词） | 是否给向量 | 内存/工作区 | 适用域（原文） |
|---|---|---|---|---|
| `xSTEQR` | "uses the **implicitly shifted QR** algorithm. It **switches between the QR and QL variants** in order to handle **graded matrices** more effectively than the simple QL variant that is provided by the EISPACK routines IMTQL1 and IMTQL2" | 是 | `n²`（就地）+ O(n) | 全谱；LAPACK 1.0 唯一选择 |
| `xSTERF` | "**square-root free** version of the QR algorithm, also switching between QR and QL, and **can only compute all the eigenvalues**" | 否 | O(n) | 只要 λ |
| `xSTEDC` | "**Cuppen's divide and conquer**… (if only eigenvalues are desired, xSTEDC calls xSTERF). **can be many times faster than xSTEQR for large matrices but needs more work space (2n² or 3n²)**" | 是 | **2n²~3n²** | 大 n |
| `xSTEGR` | "**relatively robust representation (RRR)**… uses an LDLᵀ factorization of a number of translates T−sI of T, **for one shift s near each cluster**… **faster than all the other routines except in a few cases, and uses the least workspace**" | 是 | O(n)（`dstemr`: 18n / 12n） | 全谱/子集；含簇 |
| `xSTEBZ` | "uses **bisection**… Options provide for computing **all the eigenvalues in a real interval** or **all the eigenvalues from the i-th to the j-th** largest. **It can be highly accurate, but may be adjusted to run faster if lower accuracy is acceptable.**" | 否（只给 λ） | WORK 4n + IWORK 3n | 子集/全谱 λ；精度基准 |
| `xSTEIN` | "**Given accurate eigenvalues**, this routine uses **inverse iteration** to compute some or all of the eigenvectors" | 是（需先有 λ） | WORK 5n + IWORK n + Z(n×m) | 有 λ 之后的向量 |
| `xPTEQR` | 仅 SPD 三对角；"Cholesky factorization + bidiagonal QR… may be significantly more accurate than the other routines **except xSTEGR**" | 是 | O(n) | 正定 |

**关键的耦合关系（[原文] 两处）**：
- `xSTEBZ` / `xSTEIN` "This routine is used by drivers with names ending in **-EVX**." → 即 `xSYEVX` = `xSYTRD` → `xSTEBZ` → `xSTEIN` → `xORMTR`（回代）。
- LUG node48 明写回代接口：「`xORMTR` … this can be used to **transform eigenvectors of T computed by xSTEIN, back to eigenvectors of A**」。所以 `-EVX` 的回代是 **`xORMTR`（不显式形成 Q）**，比 `xSTEQR` 路线需要的 `xORGTR`+GEMM 更省一次 n³。

### 1.3 `xSTEBZ`+`xSTEIN` 这一对的官方定位（这是 Q1 的核心提问）

**(a) 精度定位——它是 LAPACK 的"最准"基准路径**（[原文]，LUG §4.8.2, node90）
<https://www.netlib.org/lapack/lug/node90.html>

> "**The eigenvalues of T may be computed with small componentwise relative backward error（原文此处是一个公式图片，内容为 O(ε)）by using subroutine xSTEBZ** (subsection 2.4.4) or driver xSTEVX (subsection 2.3.4). If T is also positive definite, they may **also** be computed at least as accurately by xPTEQR or xSTEGR (subsection 2.4.4)."

这是全网能找到的、对 `xSTEBZ` 最"抬"的一句话：**稠密情形下一般 driver 只能给 `|λ̂ᵢ−λᵢ| ≤ p(n)·ε·‖A‖₂`（绝对型、小特征值相对精度差）；而 `xSTEBZ` 在 T 上给的是 componentwise relative backward error**。注意附加条件：正定时 `xPTEQR`/`xSTEGR` 同样准——所以"最准"不是 `xSTEBZ` 独占，**但它是唯一"非正定也准"的那一个**。

> **⚠ 但同一页紧接着有一句极关键的限定，必须一起引用**（[原文]，LUG node90，我逐字核对过）：
> "**Reduction of a dense matrix to tridiagonal form T can introduce additional errors, so the following bounds for the tridiagonal case do not apply to the dense case.**"
>
> **这句话对我们是一记闷棍**：`xSTEBZ` 的 componentwise relative backward error 是**对 T 说的，不是对 A 说的**。而 `A` 到 `T` 的 Householder 三对角化会引入 `O(ε‖A‖)` 的绝对型误差——**小特征值在经过 phase 1 之后就已经损失了相对精度，phase 2 再准也补不回来**。所以：
> - 对我们 fp32 + `|Δλ| ≤ 1e-4 + 1e-4|λ|` 的判据，**phase 2 选谁都不会改变 phase 1 已经造成的误差底数**。判据里那个 `1e-4·|λ|` 的相对项，其可达性首先由三对角化的精度决定。
> - 3 条"选 `xSTEBZ` 的理由"里，**"最准"这条在 A 层面是打折扣的**；真正站得住的理由是 §3.3 的"零通信 + 可区间切分"（那一条不受此限定影响）。

**(b) 什么时候官方推荐用它而不是 `xSTEQR`/`xSTEDC`**
LUG 没有一句"推荐 -EVX 用于全谱"。可查到的最接近的量化指引来自 EISPACK 时代（`tridib.f` 头部注释，[原文]）：

> "note that subroutine **tql1, imtql1, or tqlrat is generally faster than tridib, if more than n/4 eigenvalues** are to be found."

（`tridib` = 二分求指定索引区间的特征值；`tql1/imtql1/tqlrat` = QL/隐式 QL/根自由 QL。）

**这条注释是本文找到的、唯一带明确阈值的"二分 vs QL"取舍判据：二分赢在"要的少于 n/4"，输在"要的多于 n/4"。** 我们必须诚实地把它摆出来：**按这个 1970s 的串行成本模型，求全谱时二分不是赢家**。它在我们场景下仍可能赢，理由完全来自平台约束而非算法本身：
- 该模型假设"一个 CPU、除法昂贵、无并行"；我们有 40 核，且 `dlaebz` 的二分循环**天然按区间并行**（§3.4）；
- 该模型只算 phase 2；n≤64 时 phase 1/3 占大头（§2.3）；
- 该模型下 QL 的 `O(n³)` 是串行深度，我们是 `O(n²·log)` 但可铺满 40 核。

**(c) 一个必须承认的官方"减分项"**（[原文]，LUG node90）
> "except for eigenvectors computed by computational routine **xSTEIN** …, the computed eigenvectors are **always** nearly orthogonal to working precision… **xSTEIN almost always returns orthogonal eigenvectors, but can occasionally fail when eigenvalues are tightly clustered.**"

就是说：**`xSTEIN` 是 LAPACK 全家族里唯一一个"正交性没有无条件保证"的向量 routine。** 我们的判据里有一条恰好是 `‖VᵀV−I‖_F ≤ 1e-4`，所以这条不是学术注脚，是直接的工程风险项（§5 展开）。

### 1.4 `xSYEVJ` 是什么？（澄清一个常见误解）

- **Reference LAPACK 没有 `xSYEVJ`。** 我抓取了 netlib `lapack/double/` 的完整目录索引（<https://www.netlib.org/lapack/double/>），driver 段只列出 `dsyev / dsyevd / dspev / dspevd / dsbev / dsbevd / dstev / dstevd`（simple+D&C）与 `dsyevx / dsyevr / dsygvx / dspevx / dsbevx / dstevx / dstevr`（expert+RRR），computational 段列出 `dstebz / dstedc / dstegr / dstein / dsteqr / dsterf / dstemr` 等，**全程没有 `dsyevj.f`**。
- Jacobi 版 driver 叫 `syevj` 的是**GPU 库**：cuSOLVER 的 `cusolverDnDsyevj` / `syevjBatched`（NVIDIA CUDALibrarySamples 有专门示例「Standard Symmetric Dense Eigenvalue solver (via **Jacobi** method) - cuSOLVER syevj」）<https://github.com/NVIDIA/CUDALibrarySamples/tree/main/cuSOLVER>；MAGMA 同名。`[未证实]` 我曾检索到一条声称 `netlib.org/misc/syevj` 存在的聚合结果，直接访问 **404**，故不采信。
- **对我们的启示**：Jacobi 在 LAPACK 谱系里是"缺席者"，但它的结构（只做正交相似的两两旋转、天然并行于 n(n−1)/2 个平面旋转、无三对角化、`‖VᵀV−I‖` 天然在 eps 级）对 n≤64 + fp32 + 40 核其实很有吸引力。GPU 生态已经用数据投了票（NVIDIA 为 Jacobi 单独实现了 driver 和 batched 版）。这条路线值得作为 A/B 对照组，**但本文不给"它更快"的结论——文献里找不到同硬件同 n 的可比数字**（§7）。

---

## §2 Q2 — 带数字的实测对比

### 2.1 LAPACK 官方基准（[原文]，LUG §3.5, node71, 1999）

<https://www.netlib.org/lapack/lug/node71.html>

**Figure 3.1（纯三对角，Compaq AlphaServer DS-20，n = 100…1000，全特征对）**：

> "DSTEQR (used in driver DSYEV) was the only algorithm available in LAPACK 1.0, DSTEDC (used in driver DSYEVD) was introduced in LAPACK 2.0, and DSTEGR (used in driver DSYEVR) was introduced in LAPACK 3.0. **As can be seen, for large matrices DSTEGR is about 14 times faster than DSTEDC and nearly 50 times faster than DSTEQR.**"

**Figure 3.2（稠密，IBM Power 3，n = 100…2000，全特征对，`DSYEV / DSYEVX / DSYEVD / DSYEVR` 四路对比）**：

> "The cost of these drivers is essentially the cost of **phases 1 and 3** (reduction to tridiagonal form and backtransformation) **plus** the cost of phase 2 … **Since the cost of phases 1 and 3 is large, performance differences in phase 2 are no longer as visible.** We note that **if we had chosen a test matrix with a large cluster of nearby eigenvalues, then the cost of DSYEVX would have been much larger**, without significantly affecting the timings of the other drivers. **DSYEVR is the driver of choice.**"

**这三句必须原样引用，因为它们同时是"答案"和"警告"**：
- 官方结论：**稠密问题下 `DSYEVR` 是首选**，`DSYEVX` 是四者中最慢的（叠加 §1.3(b) 的 n/4 判据）；
- 官方同时承认：**phase 2 的差异被 phase 1/3 稀释**——这正是我们 n≤64 的情形；
- 官方点名 `DSYEVX` 的成本**对谱簇敏感**（`xSTEIN` 的 MGS 与迭代次数都随簇走）。
- 官方基准覆盖的 n 只有 **100 和 1000**（表 3.14~3.19 的列头就是 `n=100 / n=1000`）。**n < 100 完全没有数据。**

### 2.2 后续论文：唯一系统对比四种算法的同行评议文献

**J. W. Demmel, O. A. Marques, B. N. Parlett, C. Vömel, "Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers", SIAM J. Sci. Comput. 30(3), 2008**；DOI <https://doi.org/10.1137/070688778>；预印本 = **LAWN 183** <https://netlib.org/lapack/lawnspdf/lawn183.pdf>。

摘要级结论（`[原文]`，来自 eScholarship 记录 `<https://escholarship.org/uc/item/1xb5f86q>` 的摘要片段；**全文 PDF 我抓取 4 次均 30 s 超时，见 §7**）：

> "We compare four algorithms from the latest LAPACK 3.1 release for computing eigenpairs of a symmetric tridiagonal matrix. These include **QR iteration, bisection and inverse iteration (BI), the divide-and-conquer method (DC), and the method of multiple relatively robust representations (MR)**. … summarized as follows. **(1) DC and MR are generally much faster than QR and BI on large matrices. (2) MR almost always does the fewest floating point operations. (3) The exact performance of MR and DC strongly depends on the matrix at hand.**"

**这是对我们最不利的一条证据，必须写明**：目前唯一系统性的四算法对比（QR / BI / DC / MR）给出的定性排序是 **BI（= `xSTEBZ`+`xSTEIN`）在大矩阵上属于慢的一档**。该结论的作用域是"large matrices"、共享内存多核、**有**集合通信的常规机器；它没有覆盖 n≤256，也没有覆盖"无 allreduce"的拓扑。

### 2.3 第三方实测：RRR vs D&C 在小 n（含 n=25/50/100）

**wrathematics (2016), "Comparing Symmetric Eigenvalue Performance"** <https://www.r-bloggers.com/2016/10/comparing-symmetric-eigenvalue-performance/>
硬件：Intel i5-2500K 4 核 @3.30 GHz；R 3.1.1 / gcc 6.2.0；4 套 BLAS（Reference / Atlas / OpenBLAS / MKL）；**n = 25, 50, 100, 250, 500, 1000, 2000, 4000, 8000**，5 次重复。

可引用的**定性**结论（`[原文]`）：
> "1. … **RRR has better runtime performance than D&C in serial, and worse in parallel.** 2. **D&C gobbles up RAM at an astounding rate.**"

工作区公式（`[原文]` 给出，可直接用于我们的 UB 预算）：
```
D&C (dsyevd): 1 + 6n + 2n² 个 double  +  3 + 5n 个 int
RRR (dsyevr): 26n 个 double          +  10n 个 int        ← 文章自注：这是下界，实测 ≤ 2×
```
**注意：文章的图是位图，页面上没有任何数值表**，所以"n=25 时 RRR 比 D&C 快多少"这类数字**读不到**——我没有从图上目测反推任何数字。

### 2.4 我们明确要找、但确实不存在的东西

> **「n ≤ 128 上 `xSYEV`/`xSYEVX`/`xSYEVD`/`xSYEVR` 四路同硬件实测对比表」——不存在。**
> 依据：① LAPACK 官方基准最小 n=100（§2.1）；② 上面三处能找到的实测都从 n≥25 起步但只比 2 路（RRR vs D&C），且无数值表；③ §2.2 的论文比的是 4 种**三对角算法**，不是 4 个 driver，且以 large 为主。
> 结论：**我们这个尺寸区间的 driver 选型必须靠 A/B 实测，没有文献可抄。**

---

## §3 Q3 — `xSTEBZ` / `xSTEIN` 的实现细节（最重要）

### 3.1 `dstebz` 到底做什么（[原文]，`dstebz.f` v3.3.1, 2011-04）

<https://www.netlib.org/lapack/double/dstebz.f>

> "DSTEBZ computes the eigenvalues of a symmetric tridiagonal matrix T. The user may ask for **all eigenvalues, all eigenvalues in the half-open interval (VL, VU], or the IL-th through IU-th eigenvalues**."

流程（从代码读出，非推测）：
1. **分块（splitting）**：`IF(ABS(D(J)*D(J-1))*ULP**2 + SAFEMN > E(J-1)**2)` → 认为 `E(J-1)=0`，T 分裂成 `NSPLIT` 个块。这是"相对判据式分块"，与绝对判据不同。
2. **求 Gershgorin 界**并**加宽**：`GL = GL - FUDGE*TNORM*ULP*N - FUDGE*TWO*PIVMIN`（`FUDGE = 2.1`）。注释[原文]：「A "fudge factor" to widen the Gershgorin intervals. **Ideally, a value of 1 should work, but on machines with sloppy arithmetic, this needs to be larger. … Note that this has no effect on accuracy of the solution.**」
3. **调 `dlaebz`**：`IJOB=1` 先算区间内特征值个数，`IJOB=2` 再二分细化（`RANGE='I'` 时先用 `IJOB=3` 二分反求第 IL/IU 个特征值的位置）。
4. 特征值取**区间中点**：`TMP1 = HALF*(WORK(J+N)+WORK(J+IN+N))`。
5. `ORDER='B'`（按块）或 `'E'`（全排序）；`IBLOCK(i)` 用**负块号**标记未收敛（`IB = -JB`）。

### 3.2 ① 二分准则与迭代次数（这是 Q3 的核心）

**二分准则**——`dlaebz.f` 的收敛判据（[原文]，逐字）：
```fortran
TMP1 = ABS( AB( JI, 2 )-AB( JI, 1 ) )
TMP2 = MAX( ABS( AB( JI, 2 ) ), ABS( AB( JI, 1 ) ) )
IF( TMP1.LT.MAX( ABSTOL, PIVMIN, RELTOL*TMP2 ) .OR.
    NAB( JI, 1 ).GE.NAB( JI, 2 ) ) THEN   ← 收敛
```
即三重判据：**绝对宽 `ABSTOL` / 相对宽 `RELTOL·max(|a|,|b|)` / 下溢地板 `PIVMIN`**，外加"区间内已无待定特征值"。其中 `dstebz` 传入 `RELFAC = 2.0`，`[原文]`：「An interval (a,b] lies within "relative tolerance" if `b-a < RELFAC*ulp*max(|a|,|b|)`」。
`ABSTOL` 的语义（[原文]）：「**An eigenvalue (or cluster) is considered to be located if it has been determined to lie in an interval whose width is ABSTOL or less. If ABSTOL is less than or equal to zero, then ULP*|T| will be used, where |T| means the 1-norm of T.** Eigenvalues will be computed most accurately when ABSTOL is set to twice the underflow threshold 2*DLAMCH('S'), not zero.」

**迭代次数的上界是解析给出的**（`dstebz.f` 原文代码，不是猜的）：
```fortran
ITMAX = INT( ( LOG( GU-GL+PIVMIN ) - LOG( PIVMIN ) ) / LOG( TWO ) ) + 2
```
而 `dlaebz` 的接口文档[原文]把语义说死了：「**NITMAX … The maximum number of "levels" of bisection to be performed, i.e. an interval of width W will not be made smaller than 2^(-NITMAX) * W.**」

**由此可以给出精确的"几次二分"公式**（`[推导]`，但推理链完全来自上面两段原文）：
```
#halvings ≈ log2( W₀ / max(ATOLI, RELTOL·|λ|) )     ← 每步宽度精确减半
W₀ ≈ (GU−GL) ≈ 2‖T‖₁ + 2·FUDGE·‖T‖₁·ULP·n + …      （Gershgorin 加宽后）
```
代入三组参数（`[推导]`，取 `W₀ ≈ 2‖T‖₁`、`ULP = DLAMCH('P')`）：

| 情形 | ATOLI | #halvings | 备注 |
|---|---|---|---|
| **fp32，`ABSTOL=0`（LAPACK 默认）** | `ULP·‖T‖ = 1.19e-7·‖T‖` | `log2(2/1.19e-7) = 24.0` → **25 次** | 恰好等于 fp32 尾数位数 +1，不是巧合 |
| **fp32，我们的判据 `1e-4‖A‖`** | `1e-4·‖T‖` | `log2(2e4) = 14.3` → **15 次** | 与已有实测"≈15 次二分"一致 |
| fp64，`ABSTOL=0`（对照） | `2.22e-16·‖T‖` | `log2(9.0e15) = 53.0` → **54 次** | |
| **`ITMAX` 安全帽**（fp32，‖T‖≈1） | `PIVMIN = max(1,max E²)·SAFEMN`，`SAFEMN=1.18e-38` | `log2(2/1.18e-38)+2 ≈ 129` | **约等于整个正规数指数范围 → 实际永不咬合** |

> **结论（可直接用）**：`dstebz` 的二分次数**不是随机量、也不是"平均几次"**——每步严格减半，因此**次数就是 `⌈log2(W₀/ATOL)⌉`**，同一批特征值共享同一个迭代计数（因为它在一个 `DO JIT = 1, NITMAX` 循环里处理整个区间队列）。**fp32 + 1e-4 判据下是 15 次；即便把 `ABSTOL` 设 0 求极限精度也只有 25 次。** 这意味着 **λ 相的成本是可以精确预算的**：`15 × n` 次"除法+减法"的 Sturm 递推 / 每个特征值。

**Sturm 计数本身**（`dlaebz.f` `IJOB=1` 分支原文）：
```fortran
TMP1 = D( 1 ) - AB( JI, JP )
IF( ABS( TMP1 ).LT.PIVMIN ) TMP1 = -PIVMIN
NAB( JI, JP ) = 0
IF( TMP1.LE.ZERO ) NAB( JI, JP ) = 1
DO J = 2, N
   TMP1 = D( J ) - E2( J-1 ) / TMP1 - AB( JI, JP )     ← 每步一次除法
   IF( ABS( TMP1 ).LT.PIVMIN ) TMP1 = -PIVMIN          ← PIVMIN 夹持，防溢出/防止符号翻转
   IF( TMP1.LE.ZERO ) NAB( JI, JP ) = NAB( JI, JP ) + 1
END DO
```
这是 **`T − xI = LDLᵀ` 的惯性计数（Sylvester 惯性定理）**，`PIVMIN` 夹持是 Kahan 的贡献（`dstebz.f`/`dlaebz.f` 头部都注明：「See **W. Kahan "Accurate Eigenvalues of a Symmetric Tridiagonal Matrix", Report CS41, Computer Science Dept., Stanford University, July 21, 1966**」）。`PIVMIN` 必须满足（`dlaebz.f`[原文]）：「This **must** be at least `max|e(j)|² * safe_min` and at least `safe_min`」。
**对我们的直接含义**：这条递推是**长度 n 的串行除法链**（`n=256` → 256 次 dependent division），不可向量化；但它**只依赖 T 和 x**，所以**不同特征值之间完全独立**——这正是 40 核的切分维度。

### 3.3 ② `RANGE='I'/'V'` 能不能用来按特征值切分工作量？——**能，而且是官方设计意图**

三层证据：

**(a) `dstebz` 的接口**（[原文]）：
```
RANGE = 'A': ("All") all eigenvalues will be found.
      = 'V': ("Value") all eigenvalues in the half-open interval (VL, VU] will be found.
      = 'I': ("Index") the IL-th through IU-th eigenvalues (of the entire matrix) will be found.
```
`'V'` 是**半开区间 `(VL, VU]`**（请注意半开，二分实现依赖这点）。
`RANGE='I'` 且 `IL=1, IU=N` 时代码会**自动退化为 `'A'`**（`IF( IRANGE.EQ.3 .AND. IL.EQ.1 .AND. IU.EQ.N ) IRANGE = 1`）。

**(b) `dlaebz` 的队列语义**（[原文]）：
> "**IJOB=1, followed by IJOB=2**: It takes as input **a list of intervals** and returns a list of sufficiently small intervals whose union contains the same eigenvalues… The input intervals are (AB(j,1),AB(j,2)], j=1,…,MINP."
> 以及 `Further Details`：「set `NAB(i,1)=NAB(i,2)-1` to get **the largest eigenvalue**」——官方明确把它当"只求某个特征值"的接口用。

**(c) 并行粒度是官方的**（[原文]）：
```
NB = ILAENV( 1, 'DSTEBZ', ' ', N, -1, -1, -1 )
! NB is the minimum vector length for vector bisection, or 0 if only scalar is to be done.
```
`dlaebz` 里相应的分支是 `IF (KL-KF+1 .GE. NBMIN .AND. NBMIN .GT. 0)` → **"Parallel Version of the loop"**（源码注释原话）：当**同时在细化的区间数 ≥ NBMIN** 时走向量循环，即**把多个特征值的 Sturm 计数铺进向量通道**。

> **工程结论**：
> 1. 用 `RANGE='V'`（或 `'I'`）把 `[λ_min, λ_max]` 切成 40 段，每核一段，**是完全被接口支持的**；
> 2. **切分不节省总工作量**（每核仍要对整个 T 做一次 Sturm 计数，`n` 项），**但换来零通信 + 完美负载独立**；
> 3. 每核只需持有 **`D`(n) + `E`(n−1)**，n=256 时 **≈ 1 KB（fp32）**，40 核全冗余复制也只 40 KB —— **远低于 UB 188416 B**；
> 4. Gershgorin 界 `(GU, GL)` 是 T 的确定性函数（见 3.1 步骤 2），**每核独立算一遍即可，不需要广播对齐**——注意 `FUDGE` 与 `ULP` 都是常数，所以**各核算出的界是同一位模式**，切分点是可复现的；
> 5. 半开区间 `(VL,VU]` 要求切分点**首尾相接**：核 k 求 `(t_{k-1}, t_k]`，核 k+1 求 `(t_k, t_{k+1}]`，**一个特征值不会被两核重复或漏掉**——但前提是 `t_k` 恰好不是特征值；若 `t_k` 命中特征值，它只归左核（因为左开右闭）。这个细节必须在实现里写死。

### 3.4 ③ `dstein` 的迭代上界与失败处理

`dstein.f`（v3.2, 2006-11）原文参数块——**证实是编译期硬编码**：
```fortran
PARAMETER ( MAXITS = 5, EXTRA = 2 )
```
接口文档[原文]：「**The maximum number of iterations allowed for each eigenvector is specified by an internal parameter MAXITS (currently set to 5).**」「**EXTRA INTEGER, default = 2. The number of iterations performed after norm growth criterion is satisfied, should be at least 1.**」

失败时怎么办（[原文]）：
> "**Z** … **Any vector which fails to converge is set to its current iterate after MAXITS iterations.**"
> "**IFAIL** … If one or more eigenvectors fail to converge after MAXITS iterations, then their indices are stored in array IFAIL."
> "**INFO** = i: then i eigenvectors failed to converge in MAXITS iterations. Their indices are stored in array IFAIL."

即：**不重试、不报错中止、不换算法**——把"当前迭代向量"直接当结果交出去，用 `IFAIL`/`INFO` 报告。这对我们是一个明确的接口约定：**如果 fp32 下 `INFO>0`，我们拿到的是收敛到一半的向量，且 `xSTEIN` 不会告诉我们"差了多远"**。必须在 wrapper 里自建残差检查（`‖T v − λ v‖ / ‖T‖`）。

**停止准则**（源码原文，不是文档）：
```fortran
DTPCRT = SQRT( ODM1 / BLKSIZ )        ! ODM1 = 1.0D-1, BLKSIZ = 块大小
...
JMAX = IDAMAX( BLKSIZ, WORK( INDRV1+1 ), 1 )
NRM  = ABS( WORK( INDRV1+JMAX ) )
IF( NRM.LT.DTPCRT ) GO TO 70          ! 继续迭代
NRMCHK = NRMCHK + 1
IF( NRMCHK.LT.EXTRA+1 ) GO TO 70      ! 再迭代 EXTRA=2 次
```
即**经典"范数增长"准则**：迭代向量的 ∞-范数超过 `sqrt(0.1/block_size)` 后再走 2 步就停。`[推导]` n=16 时 `DTPCRT = sqrt(0.1/16) = 0.079`；n=256 时 `sqrt(0.1/256) = 0.0198` —— **阈值随 n 变小，意味着大 n 需要更多次迭代才"增长够"**，而 `MAXITS=5` 不变，所以 **`MAXITS` 在 n 大时更紧**。

### 3.5 ④ `dstein` 的正交化策略（`ORTOL` 到底怎么用）

源码[原文]（这是全篇最关键的一段代码）：
```fortran
! 每个块的 ‖T‖₁（行绝对值和的逐行最大）
ONENRM = ABS( D( B1 ) ) + ABS( E( B1 ) )
ONENRM = MAX( ONENRM, ABS( D( BN ) )+ABS( E( BN-1 ) ) )
DO I = B1+1, BN-1
   ONENRM = MAX( ONENRM, ABS( D( I ) )+ABS( E( I-1 ) )+ABS( E( I ) ) )
END DO
ORTOL  = ODM3*ONENRM                  ! ODM3 = 1.0D-3  ← 硬编码
DTPCRT = SQRT( ODM1/BLKSIZ )

! 每个特征值 J：
IF( JBLK.EQ.1 ) GO TO 90                              ! 块内第一个：不做 MGS
IF( ABS( XJ-XJM ).GT.ORTOL ) GPIND = J                ! 间距大 → 重置组起点
IF( GPIND.NE.J ) THEN                                 ! 若 J 属于某个簇
   DO I = GPIND, J-1
      ZTR = -DDOT( BLKSIZ, WORK(INDRV1+1), 1, Z(B1,I), 1 )
      CALL DAXPY( BLKSIZ, ZTR, Z(B1,I), 1, WORK(INDRV1+1), 1 )
   END DO
END IF
```
逐条解读：

| 问题 | 答案（源码级） |
|---|---|
| 对**哪些**向量做 MGS？ | 只对**同一块内、`GPIND..J-1` 这一段**，即"从上一个间距 > `ORTOL` 的断点起到前一个特征值"的那一簇。**不是对全部 j−1 个已有向量**。 |
| `ORTOL` 怎么用？ | 作为**簇的判定阈值**：`|λ_j − λ_{j-1}| > ORTOL` ⇒ 认为不构成簇，`GPIND` 重置为 j（该向量**完全不做**再正交化）。 |
| `ORTOL` 的量级？ | `1e-3 · ‖T‖₁`（`‖T‖₁` 用行绝对值和的最大值近似）。**硬编码 `ODM3=1.0D-3`，不可调。** |
| 每轮迭代都做吗？ | 是——MGS 在 `ITS` 循环体内，**每次迭代都做一次**（单趟，非迭代式重正交）。 |
| 起始向量？ | `CALL DLARNV( 2, ISEED, BLKSIZ, WORK(INDRV1+1) )`，`ISEED(1..4)=1`，`idist=2` = **(-1,1) 均匀分布**，种子固定 ⇒ **完全确定性，可复现**。 |
| 近重特征值怎么办？ | **主动扰动**：`PERTOL = TEN*ABS(EPS*XJ)`；`IF( SEP.LT.PERTOL ) XJ = XJM + PERTOL` —— 即相邻特征值间距 < `10·eps·|λ|` 时，**把当前移位强推 10 ulp 到前一个之右**。 |
| 溢出防护？ | `SCL = BLKSIZ*ONENRM*MAX(EPS, ABS(last_pivot))/DASUM(x)`，先按"最后一个 U 对角元的绝对量"缩放右端项。这是**近乎奇异求解的必需护栏**。 |

> **为什么是 `1e-3` 而不是别的数？** 源码没有解释，但 `dstemr.f` 给了强旁证：MRRR 的簇阈值 `MINRGP = 1.0D-3`（`PARAMETER ( MINRGP = 1.0D-3 )`）**用的是同一个 1e-3**。所以 `1e-3` 是 LAPACK 在**双精度语境**下对"多大间距算簇"的一贯经验值（对应"间距小于 1e-3‖T‖ 时 `ε‖T‖/gap > 1e-3`，再正交化才有意义"）。
> **`[推导]` 这对 fp32 是偏松的**：fp32 的 `ULP = 1.19e-7`，若仍用 `ORTOL = 1e-3‖T‖`，则间距落在 `(1e-3‖T‖, …)` 的相邻向量**不会**被再正交化，而它们的夹角误差约 `ε_fp32·‖T‖/gap ≈ 1.19e-7/1e-3 = 1.2e-4` —— **已经超过我们 `‖VᵀV−I‖_F ≤ 1e-4` 的判据**。要把簇内误差压到 1e-4 以下，`ORTOL` 应放到 `≈1e-2‖T‖₁` 量级（即"只要间距 < 1e-2‖T‖ 就做 MGS"），代价是 MGS 次数上升。**这是本文对现有实现最重要的一条可执行建议。**

---

## §4 Q4 — 浮点表示上的位级二分（bit-by-bit bisection）

### 4.1 文献里确实有：EISPACK `tridib` 的终止判据就是"相邻机器数"

`tridib.f`（[原文]，文件头注明「this subroutine is a translation of the algol procedure **bisect, num. math. 9, 386-393(1967) by Barth, Martin, and Wilkinson. handbook for auto. comp., vol.ii-linear algebra, 249-256(1971)**」）<https://netlib.sandia.gov/eispack/tridib.f>：

```fortran
c  .......... next bisection step ..........
300 x1 = (xu + x0) * 0.5d0
    IF ((x0-xu) .LE. DABS(eps1)) GO TO 420        ← 判据①：绝对容差
    tst1 = 2.0d0 * (DABS(xu) + DABS(x0))
    tst2 = tst1 + (x0 - xu)
    IF (tst2 .EQ. tst1) GO TO 420                 ← 判据②："没有可表示的中间点"
```
**判据②的含义**：`2(|xu|+|x0|)` 的量级上再加 `(x0−xu)` 已经**不改变浮点值**，说明 `x0−xu` 小于该量级的一个 ulp，**区间两端已是相邻（或同一）机器数，内部没有任何可表示的浮点数**——此时任何进一步的二分都是空转。这就是"位级/表示级二分"的经典实现，它不是新技巧，**1967 年就进了算法**。

同一个文件里还有**必须继承的防护**：
```fortran
50 v  = x1
   x1 = xu + (x0 - xu) * 0.5d0
   IF (x1 .EQ. v) GO TO 980        ← 中点不再移动 → IERR = 3*ISTURM，直接报错
```
`[原文]` `ierr` 语义：「`3*n+1 if multiple eigenvalues at index m11 make unique selection impossible`」。**中点坍缩是必须显式处理的失败模式，不能靠"迭代次数用完了自然退出"。**

对照 `dlaebz`：**LAPACK 没有采用判据②**，它只有 `ABSTOL/RELTOL/PIVMIN` 三重判据 + `NITMAX` 硬帽。当区间缩到 ulp 级时，`C = HALF*(a+b)` 会舍入到 `a` 或 `b`，`N(c)` 不再变化，**循环空转到 `NITMAX`**（fp32 下 `NITMAX≈129`）。所以"LAPACK 的二分在 fp32 下会在极端情况浪费 ~100 次空转"这个风险是真实的——**但只在 `ABSTOL` 被设得比 ulp 还小时才发生**；我们按 1e-4 判据（15 步）或默认 `ULP·‖T‖`（25 步）都远不到 ulp 地板。

### 4.2 精度分析类文献：浮点二分**可能算错**（这是位级二分存在的根本理由）

**J. W. Demmel, I. Dhillon, H. Ren, "On the correctness of some bisection-like parallel eigenvalue algorithms in floating point arithmetic", ETNA 3 (1995) 116–149**
<https://etna.ricam.oeaw.ac.at/volumes/1993-2000/vol3/abstract.php?pages=116-149>（PDF: <https://etna.ricam.oeaw.ac.at/vol.3.1995/pp116-149.dir/pp116-149.pdf>）

摘要[原文]：
> "Bisection is a parallelizable method for finding the eigenvalues of real symmetric tridiagonal matrices… But this is surprisingly difficult to achieve. The reason is that bisection requires a function `Count(x)` which counts the number of eigenvalues less than `x`. **In exact arithmetic `Count(x)` is a monotonic increasing function of `x`, and the logic of the algorithm depends on this. However, monotonicity can fail, and incorrect eigenvalues may be computed, because of roundoff** or as a result of using networks of heterogeneous parallel processors. We illustrate this problem, **which even arises in some serial algorithms like the EISPACK routine bisect**, and show several ways to fix it. **One of these ways has been incorporated into the ScaLAPACK library.**"

**这篇论文直接命中我们的场景**（并行二分 + 浮点单调性），而且是**否定性的**：朴素的区间二分在浮点下**可以给出错误特征值**。LAPACK 的对策在 `dlaebz.f` 里能看到（[原文]）：
```fortran
!  Insure that N(w) is monotone
IWORK( JI ) = MIN( NAB( JI, 2 ), MAX( NAB( JI, 1 ), IWORK( JI ) ) )
```
以及 `dstebz.f` 的 `INFO=2/3` 诊断（[原文]）：「`Cause: **non-monotonic arithmetic**, causing the Sturm sequence to be non-monotonic.` `Cure: recalculate, using RANGE='A', and pick out eigenvalues IL:IU. In some cases, increasing the PARAMETER "FUDGE" may make things work.`」

`[推导]` **对我们的实现要求**：如果按 3.3 的建议做"40 核按区间切分"，每核独立跑 Sturm 计数——**这正是 ETNA95 所警告的"在异构并行机上单调性失效"的场景**。40 个 AIV 核是同构的，风险比异构网络小，但**仍必须保留单调性夹持（clamp）**，并且**切分点不要恰好落在特征值附近**（用 `[λ_min, λ_max]` 的等分点通常安全，因为特征值落在等分点上的概率为零，但**不能依赖这一点**）。

### 4.3 位级二分的步数界（`[推导]`，给出完整推理链）

设 `[a,b]` 是包含单个特征值 `λ` 的区间，且 `b < 2a`（同一 binade）。fp32 的 significand 有 **24 位**（含隐含位），故该 binade 内可表示的浮点数恰为 `2^24` 个。标准的"取中点"二分每步把可表示候选集减半，故：
```
#steps ≤ ceil(log2(2^24)) = 24        （binade 内）
#steps ≈ 24 + log2(binade 跨度) ≈ ≤ 30（从 Gershgorin 全局区间出发）
```
若改用**直接在位模式上二分**（对 `uint32` 的位串做二分，等价于在"指数+尾数"联合空间上二分），界同样是 **≤ 32 步**，且**天然可证明终止**（位模式是有限全序集），不需要 `tst1/tst2` 这类浮点判据，也不会出现"中点坍缩到端点"的空转。

### 4.4 位级二分是不是比"按绝对容差二分"更好？——**看指标**

| 指标 | 绝对容差二分（`dstebz` 风格） | 位级二分 |
|---|---|---|
| 达到我们 `|Δλ| ≤ 1e-4+1e-4|λ|` | **15 步（fp32）即可** | 25~32 步，**多余 10~17 步纯浪费** |
| 达到 fp32 极限精度 | 25 步（默认 `ULP·‖T‖`），**已与位级等价** | 25~32 步 |
| 终止性可证 | 需要 `ABSTOL>0` 且 `>ulp`，否则要靠 `NITMAX` 兜 | **天然可证**（有限集） |
| 中点坍缩风险 | 有（需 clamp/硬帽） | **无** |
| 同簇特征值可分辨性 | 依赖 `ABSTOL` | 位级二分自然给出"相邻可表示数"，簇内会坍缩成同一答案 → **仍需 `dstein` 式扰动** |
| 可预测成本 | 是（`log2(W₀/ATOL)`） | 是（常数 ≤32） |

> **结论（明确表态）**：
> 1. **对我们的判据，按容差二分（15 步）严格优于位级二分（≥25 步）**——位级二分买的精度我们用不上。
> 2. **位级二分唯一值得借鉴的是它的"终止性论证"**：即在实现里加一条"中点不再移动 ⇒ 立即停并标记"的判据（`tridib` 判据②），避免 `dlaebz` 那种空转到 `NITMAX` 的结构。
> 3. `[推导]` **一个折中方案**（推荐）：先用 `ABSTOL = 1e-4·‖T‖₁` 二分（15 步），**且**加 `tst1/tst2` 式坍缩检测；只有当 `ABSTOL` 二分在某个簇上没能分离（多个特征值落在同一区间）时，才对该簇启动位级二分。这是把两种判据的代价都花在刀刃上。
> 4. `[未证实]` 我没有找到任何**专门分析"位级二分精度"**的论文（即分析"返回的 λ 是邻居矩阵的精确特征值"这类相对精度结论）。§7 记录。

---

## §5 Q5 — 三对角 LU 分解求特征向量的稳定性

### 5.1 `dstein` 到底做不做主元选择？——**做**

`dstein.f` 调用：
```fortran
CALL DLAGTF( BLKSIZ, WORK(INDRV4+1), XJ, WORK(INDRV2+2), WORK(INDRV3+1), TOL, WORK(INDRV5+1), IWORK, IINFO )
CALL DLAGTS( -1, ... )   ! -1 = solve (T - XJ*I) x = b
```
`dlagtf.f`（v3.2, 2006-11）接口文档[原文] <https://www.netlib.org/lapack/double/dlagtf.f>：
> "DLAGTF factorizes the matrix `(T - lambda*I)` … as **`T - lambda*I = PLU`**, where **P is a permutation matrix**, L is a unit lower tridiagonal matrix with at most one non-zero sub-diagonal element per column and U is an upper triangular matrix with at most **two** non-zero super-diagonal elements per column.
> **The factorization is obtained by Gaussian elimination with partial pivoting and implicit row scaling.**"

主元比较用的是**行均衡后的相对量**（源码[原文]）：
```fortran
SCALE1 = ABS( A( 1 ) ) + ABS( B( 1 ) )        ! 第 k 行的 1-范数
PIV1 = ABS( A( K ) ) / SCALE1                 ! 均衡后主元
PIV2 = ABS( C( K ) ) / SCALE2                 ! 均衡后次对角元
IF( PIV2 .LE. PIV1 ) THEN   ! 不换行
   C( K ) = C( K ) / A( K );  A( K+1 ) = A( K+1 ) - C( K )*B( K )
ELSE                        ! 换行（IN(K)=1）
   MULT = A( K ) / C( K );  A( K ) = C( K ); ...
```
**所以"不做主元选择"这个假设是错的**——它是**行均衡 + 部分主元**，`IN(k)=1` 标记第 k 步发生过行交换。

**并且它主动报告"近乎奇异"**（[原文]）：
> "**IN(n)** … returns the smallest positive integer j such that `abs(u(j,j)) .le. norm( (T - lambda*I)(j) )*TOL` … **If IN(n) is returned as positive, then a diagonal element of U is small, indicating that (T - lambda*I) is singular or nearly singular.**"

`[原文]` 还有一句对我们很重要：「`TOL` … If TOL is supplied as less than eps … then the value eps is used in place of TOL.」——而 **`dstein` 传的是 `TOL = ZERO`**，即等价于 `TOL = eps`。
**注意一个容易被忽略的事实：`dstein` 拿到 `IINFO` 后并没有做任何事**（既不重试也不降级），也没有读 `IN(n)` 的近奇异标记。近奇异性是被"忽略"的——这不是疏忽，见 5.2 的理论原因。

### 5.2 近乎奇异的 `(T−λI)` 为什么还能稳？——Peters–Wilkinson 理论

规范引用：**G. Peters, J. H. Wilkinson, "Inverse Iteration, Ill-Conditioned Equations and Newton's Method", SIAM Review 21(3), July 1979**, DOI <https://doi.org/10.1137/1021052>。

`[推导]`（结合 5.1 与 LUG node90 的界，推理链完整）：
设 `(T−λ̂I)v = b` 用 LU 解出，扰动 `δb`。因为 `T−λ̂I` 近乎奇异，其逆的范数约 `1/|λ̂−λ_next| = 1/gap`，**所以解的绝对误差可以巨大**——但误差向量
```
x = (T−λ̂I)⁻¹ b  =  Σ_k  (u_kᵀb)/(λ_k − λ̂) · u_k
```
中，**`1/(λ_j−λ̂)` 最大那一项（即目标特征向量 `u_j`）的系数支配一切**，而所有"错误方向"的系数都被 `1/(λ_k−λ̂) (k≠j)` 压小。因此**归一化之后方向误差 ~ `ε‖T‖/gap`，与 `cond(T−λI) = ‖T‖/gap` 的平方无关**。这就是"病态方程组 + 反迭代 ≠ 病态特征向量"的本质。

**LAPACK 自己在 LUG node90 里给了同一个界（[原文]）**：
> "The angular difference … satisfies the approximate bound `θ(ẑᵢ, zᵢ) ≲ p(n)·ε·‖A‖₂ / gapᵢ` … Thus, **if λᵢ is close to other eigenvalues, its corresponding eigenvector zᵢ may be inaccurate.**"

> **一句话**：`dstein` 敢对奇异矩阵做 LU 求解，是因为**反迭代只要求"方向对"，不要求"解准"**。`(T−λI)` 的病态是"特征"而不是"缺陷"。

### 5.3 那么 fp32 下真正的风险在哪里？——`gap` 的分母

把 `ε = 1.19e-7`（fp32 `DLAMCH('P')`）代入 LUG 的界：
```
θ(ẑ, z) ≲ 1.19e-7 · ‖T‖ / gap
要 θ ≤ 1e-4  ⇒  gap ≥ 1.19e-3 · ‖T‖
```
而 `dstein` 的簇阈值恰好是 `ORTOL = 1e-3·‖T‖₁`（§3.5）。**两者几乎重合，而且是"擦边"**：
- `gap > 1e-3‖T‖` 的向量：不做 MGS，误差界 `≲ 1.19e-4` —— **刚好超过 1e-4 判据**；
- `gap ≤ 1e-3‖T‖` 的向量：做 MGS，正交性被强行拉回 `O(ε)` 级 —— 安全。

`[推导]` **结论**：`ORTOL = 1e-3‖T‖₁` 这个为 fp64（`ε=2.2e-16`，对应界 `2.2e-13`，比 1e-4 松 9 个数量级，怎么都安全）设计的常数，**在 fp32 下把"最坏情况"留在了判据边缘**。若我们的 `V` 来自"λ 相 + 反迭代"，必须：
1. 把簇阈值抬到 `1e-2‖T‖₁` 量级（多花 MGS，换安全）；
2. 或者**不依赖 `dstein` 的自适应**，改为"**全量 MGS + 一次 re-MGS（DGKS 二次正交化）**"，代价 `O(n³)` 但可与回代融合；
3. 或者**对 `‖VᵀV−I‖_F` 做后验检查**（我们本来就要算这个判据），超标则对超标列重正交。

### 5.4 三对角 LU 的额外稳定性来源（源码级细节）

| 机制 | 源码位置 | 作用 |
|---|---|---|
| **行均衡部分主元** | `dlagtf` `PIV1/PIV2` | 保证乘子 `|MULT| ≤ 1`，**增长因子有界** |
| **U 的非零结构受限**（≤2 条超对角） | `dlagtf` 文档 | 消元填充可控，`O(n)` 存储 |
| **PIVMIN 夹持**（Sturm 计数侧） | `dlaebz` `IF(TMP1.LE.PIVMIN) TMP1=-PIVMIN` | 防止除法链溢出、防止符号翻转破坏单调性 |
| **右端项按末主元缩放** | `dstein` `SCL = BLKSIZ*ONENRM*MAX(EPS,ABS(pivot))/DASUM(x)` | 近乎奇异求解的**溢出护栏**（关键！） |
| **近重特征值主动扰动 10 ulp** | `dstein` `PERTOL = TEN*ABS(EPS*XJ)` | 避免两次求解退化成同一个方程 |
| **确定性随机起点** | `dstein` `DLARNV(2, ISEED=(1,1,1,1))` | 可复现（对判分/调试很重要） |

> **对 fp32 实现最重要的一条**：`SCL` 那个缩放是**必须抄的**。fp32 的动态范围只有 `10^±38`，而 `(T−λI)⁻¹` 的范数可达 `1/gap`，`gap` 小到 `1e-6‖T‖` 时解向量会到 `1e6‖T‖` 量级，n=256 时 `DASUM` 可达 `2.5e8` —— 加上 `BLKSIZ*ONENRM` 因子后**有真实溢出风险**，不是理论担忧。

---

## §6 对照表：driver × 算法 × 同步需求 × 精度 × 适用 n

**"同步需求"列的口径**：在 40 AIV 核 + 无 allreduce 平台上，完成 **n=16 全特征对** 所需的**跨核屏障次数**（`[推导]`，基于各 routine 的算法结构；不含三对角化阶段）。
"内存"列为**额外工作区**（不含 `A`/`V` 本身的 `n²`）。

| LAPACK 入口 | 底层算法 | 给向量? | 同步需求（40 核） | 精度（官方 [原文] 依据） | 额外工作区 | 适用 n（官方/文献） | 我们的取舍 |
|---|---|---|---|---|---|---|---|
| `xSYEV` | `xSYTRD` → `xSTERF`(无向量)/`xSTEQR`(有向量) → `xORGTR`+GEMM 或 `xORMTR` | 是 | **回代需 `n³` GEMM，需 2~3 次全核屏障（按 k 分块）**；phase2 本身 1 核串行 | `|λ̂ᵢ−λᵢ| ≤ p(n)ε‖A‖₂`；`|ẑᵢᵀẑⱼ| = O(ε)` **无条件** | `3n` | 全谱；"only algorithm available in LAPACK 1.0" | 精度最稳（正交性无条件），但 phase2 串行不可并行 |
| **`xSYEVX`** | `xSYTRD` → **`xSTEBZ`** → **`xSTEIN`** → `xORMTR` | 是 | **λ 相 0 次（按特征值/区间切给 40 核，零通信）**；向量相 0 次（每核独立反迭代）；**仅回代需 2~3 次屏障** | λ：**componentwise relative backward error（仅对 T 成立；A 层面被三对角化的 `O(ε‖A‖)` 吃掉，见 §1.3）**（LUG node90 点名）；V：`θ ≲ ε‖A‖/gap`，**簇内可能不正交**（唯一例外） | `xSTEBZ` 4n + `xSTEIN` 5n(+Z n×m) | 全谱或子集；**"few enough eigenvalues 时比 simple driver 快"**（LUG node30）；EISPACK 侧判据：**要 < n/4 个才赢** | **我们选的路线**。理由：唯一零通信 + 可区间切分 + 非正定也准。**代价**：正交性需自建护栏（§5.3）、fp64 的常数搬到 fp32 要调（`ORTOL`） |
| `xSYEVD` | `xSYTRD` → `xSTEDC`（Cuppen D&C） → 回代 | 是 | D&C 的 merge 层**天然跨核**，但每层 merge 需全局同步 → **≥ log₂n 层 × 每层 1~2 次屏障 ≈ 8~12 次** | `|ẑᵢᵀẑⱼ| = O(ε)` 无条件 | **2n²~3n²**（`n=256` → **512 KB~768 KB**，**远超 UB 188416 B**） | "much faster than simple for **large** matrices" | **内存直接判死**（n=256 时 512 KB > UB 188 KB），且同步次数最多 |
| `xSYEVR`（`xSTEMR`/`xSTEGR`） | **MRRR**：dqds 求 λ + 若干"好的" `LDLᵀ` 表示求向量（每簇一个平移） | 是 | λ 相用 dqds（串行 O(n²)）；向量相**按簇独立**→可并行但**簇数未知**（负载不均）；需 IEEE-754 NaN/Inf 语义 | "**faster than all the other routines except in a few cases, and uses the least workspace**"；正定时"at least as accurate" as `xSTEBZ` | `dstemr`: **LWORK 18n / LIWORK 10n**（求向量），12n/8n（只求 λ） | 全谱/子集；官方"driver of choice"（1999） | **最强的替代方案**。内存极省、精度好、LAPACK 官方首选。**但**：`dstemr.f` 原文要求「works only on machines which follow **IEEE-754** … in their handling of infinities and NaNs」，且内部**自己也用二分**（"computed either by bisection or the dqds algorithm"），负载均衡依赖簇结构 |
| `xSTEBZ` + `xSTEIN`（直接调用） | 同上（`xSYEVX` 的 phase2/3） | 可分可合 | **0** | 见上 | 4n+3n(int) / 5n+n(int) | 同上 | 见上 |
| `xSYEVJ`（**非 LAPACK**） | **Jacobi**（两两平面旋转） | 是 | 每个 sweep 内 `n(n−1)/2` 个旋转**互相独立** → **每 sweep 1 次屏障**；`n=16` → 120 旋转 → 3 轮/核 | 正交性天然在 `O(ε)`；无三对角化阶段（少一次 n³） | O(n)（就地） | cuSOLVER / MAGMA 提供；LAPACK 谱系中**不存在** | **值得作为 A/B 对照组**，但仍需每 sweep 屏障；`n=256` → 32640 旋转 → 每核 816 个，串行深度大 |
| `xPTEQR` | Cholesky + 双对角 QR | 是 | 串行 | "may be **significantly more accurate** than the other routines **except xSTEGR**" | O(n) | **仅 SPD 三对角** | 不适用（我们不保证正定） |

**横向三条硬结论**：
1. **同步次数**：`xSTEBZ+xSTEIN` **= 0**（除回代），`xSYEVD` **≈ 8~12**，Jacobi **= sweep 数（≥6）**，`xSYEV` **phase2 不可并行**。在"无 allreduce"的平台上，这个排序就是选型的决定性理由。
2. **内存**：`xSYEVD` 的 `2n²` 在 `n=256`（512 KB fp64 / 256 KB fp32）**超过 UB 188416 B**，直接不可用；`xSTEBZ+xSTEIN` 只需 ~9n 个元素（`n=256` → 9 KB fp32）。
3. **精度**：**只有 `xSTEBZ` 给了"非正定矩阵的 componentwise relative backward error"**；而**只有 `xSTEIN` 的正交性没有无条件保证**。这两句话合起来就框定了我们的实现必须自己补的那一块：**正交性护栏**。

---

## §7 未证实 / 查不到清单（**绝不编造，逐条列明**）

| # | 想查的东西 | 状态 | 我做了什么 / 结论 |
|---|---|---|---|
| 1 | **LAWN 183 / SIAM 2008 全文的实测数字表**（4 算法 × 矩阵类 × n 的时间/flop 表） | **未取到** | `netlib.org/lapack/lawnspdf/lawn183.pdf`、`netlib.sandia.gov/...`、`r.jina.ai` 代理、eScholarship PDF（CloudFront 403）**共 5 次尝试全部失败（4 次 30 s 超时 + 1 次 403）**。只拿到摘要级 3 条定性结论（§2.2 已标注来源为摘要片段）。**表格里的任何数字我都没有引用。** |
| 2 | **n ≤ 128 上 `SYEV/SYEVX/SYEVD/SYEVR` 四路同硬件对比表** | **确认不存在** | LAPACK 官方基准最小 n=100 且只跑 n=100/1000；能找到的第三方实测只比 2 路且无数值表。**这就是 §2.4 的结论。** |
| 3 | **Kahan CS41（1966/1968）原文中关于二分精度/终止的论述** | **未取到** | `i.stanford.edu/TR/CS-TR-66-41.html` 与 PDF 在 https 下**两次 30 s 超时**（该主机很慢）。**只用到了它是 `dstebz`/`dlaebz` 头部的官方引用这一点**（这是 `.f` 源码里的原文，可靠）。 |
| 4 | **Barth–Martin–Wilkinson 1967 原文（Numer. Math. 9:386–393）的算法描述与精度分析** | **未取到 PDF** | `webhomes.maths.ed.ac.uk/~v1ranick/papers/bamawi.pdf` **30 s 超时**。**替代证据充分**：EISPACK `tridib.f` 是该论文 Algol 程序的 Fortran 转写，我读到了它**完整的终止判据代码**（§4.1），这比转述更硬。 |
| 5 | **`dstein` 迭代次数/正交性的独立理论分析**（如 Ipsen 1997 综述） | **未检索到可访问全文** | 检索被同名药企严重污染；只确认了 **Peters & Wilkinson 1979**（DOI 10.1137/1021052）这个理论源头。**`ORTOL=1e-3` 的"为什么是这个数"没有任何文献解释**——`dstemr` 用同一个 `1e-3`（`MINRGP`）是目前唯一的旁证。 |
| 6 | **Ralha, "Mixed Precision Bisection"（2018）** | **仅检索片段** | 只看到片段「Single precision will be used to produce real intervals, as narrow as possible… that will be finally refined with double precision arithmetic」（`repositorium.sdum.uminho.pt` 抓取超时）。**方向与我们的 fp32→? 分层思路一致，但内容未读，不作结论依据。** |
| 7 | **`xSYEVJ` 的归属** | **部分证实** | **已证实不存在于 Reference LAPACK**（抓取 `netlib.org/lapack/double/` 全目录，无 `dsyevj.f`）；**已证实 cuSOLVER 有 `syevj`（Jacobi）**（仅凭 CUDALibrarySamples 的 GitHub 摘要，未读 NVIDIA 官方 API 页全文）。**"netlib 是否有贡献版 syevj"——`netlib.org/misc/syevj/` 返回 404，无法确认那个聚合结果的真伪，不采信。** |
| 8 | **`dlarrv`/`dlarrb`（MRRR 内部的二分）与 `dstebz` 的迭代次数对比** | **未查** | 只从 `dstemr.f` 读到它的二分容差参数（`RTOL1 = 4ε` 或 `sqrt(ε)`，`RTOL2 = max(sqrt(ε)·5e-3, 4ε)`），**没有逐行读 `dlarrb.f`**，因此不比较。 |
| 9 | **昇腾 910B 上任何 LAPACK driver 的实测** | **不存在** | 检索零结果。本平台上"哪个 driver 更快"**只能靠自测**。 |
| 10 | **`sstebz`/`sstein`（单精度版）在 fp32 下的行为** | **未读原文** | 只读了 `d` 版。`[推导]` 假定 `SSTEBZ` 与 `DSTEBZ` 同构（LAPACK 的 `s/d` 对惯例如此，LUG Table 2.10 也把 `SSTEBZ`/`DSTEBZ` 列为同一格的单/双精度对），**但 `FUDGE`、`PIVMIN = max(1,max E²)·SAFEMN` 这些常数在 fp32 下的具体行为我没有逐行核对**。**这是本文最大的一条技术不确定性。** |
| 11 | **`xSTEIN` 在 `INFO>0` 时返回的向量质量** | **无文献** | 源码只说"set to its current iterate"，**没有任何关于此时正交性/残差的分析**。必须自建后验检查。 |

---

## 附：本次抓取到的第一手 URL 清单（供复核）

| 用途 | URL | 版本/年份 |
|---|---|---|
| `dstebz` 源码 | <https://www.netlib.org/lapack/double/dstebz.f> | LAPACK 3.3.1, 2011-04 |
| `dstein` 源码 | <https://www.netlib.org/lapack/double/dstein.f> | LAPACK 3.2, 2006-11 |
| `dlaebz` 源码（二分引擎） | <https://www.netlib.org/lapack/double/dlaebz.f> | LAPACK 3.3.1, 2011-04 |
| `dlagtf` 源码（LU/主元） | <https://www.netlib.org/lapack/double/dlagtf.f> | LAPACK 3.2, 2006-11 |
| `dstemr` 源码（MRRR） | <https://www.netlib.org/lapack/double/dstemr.f> | LAPACK 3.2.2, 2010-06 |
| LUG §2.3.4.1 driver 四分法 | <https://www.netlib.org/lapack/lug/node30.html> | LUG 3rd ed., 1999 |
| LUG §2.4.4 computational routines | <https://www.netlib.org/lapack/lug/node48.html> | LUG 3rd ed., 1999 |
| LUG §4.8.2 对称特征问题误差界 | <https://www.netlib.org/lapack/lug/node90.html> | LUG 3rd ed., 1999 |
| LUG §3.5 LAPACK Benchmark | <https://www.netlib.org/lapack/lug/node71.html> | LUG 3rd ed., 1999 |
| `lapack/double` 全目录（证伪 `dsyevj`） | <https://www.netlib.org/lapack/double/> | 当前镜像 |
| EISPACK `tridib`（Barth–Martin–Wilkinson 转写） | <https://netlib.sandia.gov/eispack/tridib.f> | 1983-08 |
| ETNA 二分正确性摘要 | <https://etna.ricam.oeaw.ac.at/volumes/1993-2000/vol3/abstract.php?pages=116-149> | 1995 |
| Demmel/Marques/Parlett/Vömel（LAWN 183） | <https://doi.org/10.1137/070688778> | 2008 |
| Peters & Wilkinson 反迭代 | <https://doi.org/10.1137/1021052> | SIAM Review 21(3), 1979 |
| Kahan CS41（仅确认存在） | <https://i.stanford.edu/TR/CS-TR-66-41.html> | 1966（rev. 1968） |
| Barth–Martin–Wilkinson 1967（仅确认存在） | <https://webhomes.maths.ed.ac.uk/~v1ranick/papers/bamawi.pdf> | Numer. Math. 9, 1967 |
| RRR vs D&C 小 n 实测 | <https://www.r-bloggers.com/2016/10/comparing-symmetric-eigenvalue-performance/> | 2016 |
