# 工业级对称特征值求解器的失败模式与兜底策略 — 文献检索报告

> 目标：回答"工业实现怎么保证 100% 不出错"，为 `cann-eigh` 在 `score_mode=1`（12 格全过）下消除"挂一格"风险。
> 检索方式：LAPACK 官方源码（`Reference-LAPACK/lapack` master，逐行读 `INFO` 语义与内部常数）、LAPACK Users' Guide 在线版、numpy/scipy/Eigen/cuSOLVER 官方源码与文档、GitHub 原始 issue。PDF 未使用；无需 Acrobat。
> 时间：2026-11-04。

---

## §0 七行摘要

1. **静默失败模式共识别出 4 类**：① 近简并簇内列不正交但 `INFO=0`（本次命中的就是这一类，LAPACK 自己也有 **2017 年至今未修的 open issue**）；② 分块（splitting）判据误判把紧簇当成"已分离"，导致两列独立求解、失去正交性（`DLARRR`/`DLARRV` 路径）；③ 反迭代到达 `MAXITS` 上限后**直接把残缺迭代向量当结果返回**（`DSTEIN` IFAIL 机制）；④ RQI/双分区间隔误差估计失准导致"提前收敛"。
2. **检测手段只有一条可靠**：算 `‖VᵀV−I‖`（判据②）。**残差判据③ 对簇内塌陷完全无感** —— LAPACK 官方 issue 原话："only the orthogonality component fails. The residual partners all stay below 5.0."。
3. **理论上限**：LAPACK Users' Guide 给出特征向量角误差 `θ ≲ p(n)·ε·‖A‖/gap`。fp32 `ε=1.19e-7`、题面 `gap=1e-4‖A‖` ⇒ `θ ≲ 1.19e-3`，两列 Gram 块 Frobenius ≈ `√2·θ ≈ 1.7e-3`，**超 1e-4 判据 12~17 倍**。反迭代类算法结构性做不到。
4. **但正交性与 gap 无关的算法是存在的**：LAPACK Users' Guide 明确 —— 除 `xSTEIN` 外所有算法"computed eigenvectors are always nearly orthogonal to working precision, **independent of how much they differ from the true eigenvectors**"，即 `‖VᵀV−I‖_F ≈ n·ε`。n=256 时 `3.05e-5 < 1e-4`，**过**。
5. **numpy 默认硬编码 `syevd`（分治）且无 driver 选项**；**scipy 默认 `driver='evr'`（MRRR）**，且文档直言"the slowest and the most robust driver is the classical `<sy/he>ev` which uses symmetric QR"。
6. **库级 fallback 有真实先例**：`DSYEVR` 内部 `DSTEMR` 失败 → 复位 `INFO=0` → 改走 `DSTEBZ+DSTEIN`；LAPACK 维护者还**主动 revert 了 CSTEMR 快路径**（PR #1324）换取正确性。→ "correct-and-slow" 是工业默认取舍。
7. **最便宜的后验检测**：先按特征值间隔做 O(n) 扫描聚类，**只对簇内 k×k 列做 Gram**（`O(Σkᵢ²·n)`）；再用 Sturm 计数（`DSTECH` 思路，O(n)/探针）验特征值重数与位置。在 n≤512 这三个判据的完整验证代价只有 `~3n³`，约等于求解本身的三分之一 —— **绝对不要为了省这个而冒险**。

---

## §1 Q1 — 对称特征值求解的完整失败模式清单

### 1.1 LAPACK 各例程 `INFO>0` 语义表（源码逐行核实）

| 例程 | 算法 | `INFO>0` 含义（原文/语义） | 返回时结果状态 |
|---|---|---|---|
| `DSTEQR` | 隐式 QL/QR（三对角） | `> 0`：30·N 次迭代内未找全特征值，`INFO=i` 表示 **i 个次对角元未收敛到 0** | **D/E 仍是与原矩阵正交相似的三对角阵** —— 即"部分未约化"，特征值不保证正确 |
| `DSTERF` | 免特征向量 QR | 同上（不累积 Q） | 仅 λ，无 V |
| `DSTEDC` | 分治 | `INFO = START*(N+1)+FINISH`：子问题 `START:FINISH` 的特征向量计算失败 | **整个矩阵没有可用的正交特征向量** |
| `DSTEIN` | 反迭代 | `INFO = i`：**i 个特征向量在 `MAXITS=5` 次迭代内未满足收敛判据**，编号存于 `IFAIL` | ★**静默**：源码注释 "Any vector which fails to converge is **set to its current iterate after MAXITS iterations**" —— 未收敛向量被当结果返回；调用方若忽略 `IFAIL` 就拿到垃圾 |
| `DSTEBZ` | 二分/Sturm | `=1`：二分未收敛（该特征值 `IBLOCK` 置负，精度下降）；`=2`：`RANGE='I'` 时未找全 `IL:IU`（可能因非单调算术）；`=3`：1 和 2 同时；`=4`：Gershgorin 区间太小无法保证一个区间一个特征值 | 平台内建建议：**"Cure: recalculate, using RANGE='A'"** ← LAPACK 官方给出的 fallback 处方 |
| `DSTEMR` | MRRR / RRR | `=3`：排序失败；`=10+|IINFO|`：`DLARRE` 内部失败；`=20+|IINFO|`：`DLARRV` 内部失败（`IINFO=-2` ⇒ 表示树深度超过 n，`DLARRV` 注释建议**调小 `MINRGP` 重编译**，但同时警告正交性 ∝ 1/MINRGP） | 部分失败可能**不报错**（见 1.3） |
| `DSYEVD` | 三对角化 + 分治 | 透传 `DSTEDC` 的 `INFO` | 无任何内部 fallback |
| `DSYEVR` | 三对角化 + MRRR | 透传；但**失败时会自动降级**（见 §3） | 有内部 fallback |

来源（2026-11 读取 master 分支）：
[`SRC/dsteqr.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dsteqr.f)、
[`SRC/dstein.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dstein.f)、
[`SRC/dstebz.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dstebz.f)、
[`SRC/dstedc.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dstedc.f)、
[`SRC/dstemr.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dstemr.f)、
[`SRC/dlarrv.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dlarrv.f)、
[`SRC/dsyevd.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dsyevd.f)、
[`SRC/dsyevr.f`](https://github.com/Reference-LAPACK/lapack/master/SRC/dsyevr.f)

### 1.2 关键内部常数（这些数字解释了我们的 12 倍差距）

从源码里抠出的硬编码常数，全部是"算法认为可以放心"的阈值：

| 常数 | 值 | 所在 | 含义 |
|---|---|---|---|
| `ORTOL` | `ODM3 * ONENRM = 1e-3·‖T‖∞` | `DSTEIN` | 相邻特征值间隔超过它才**只对局部重正交**；小于它则**对所有更早向量做完整重正交**（`GPIND` 不退） |
| `PERTOL` | `10·eps·|λ|` | `DSTEIN` | 相邻间隔小于它时**主动扰动位移**（把一个特征值挪开）——这会改变算出来的特征向量 |
| `MAXITS` / `EXTRA` | `5` / `2` | `DSTEIN` | 反迭代最大步数 / 达到范数判据后额外步数 |
| `DTPCRT` | `sqrt(0.1/blksz)` | `DSTEIN` | 迭代增长范数停止判据 |
| `MINRGP` | `1e-3` | `DSTEMR` → `DLARRV` | **相对**间隔 ≥ `MINRGP·|λ|` 才算"分离"，否则进 RRR 簇 |
| `TOL` | `4·log(n)·eps` | `DLARRV` | 单特征向量收敛判据 `|resid| > TOL·GAP` 才继续迭代 |
| `MAXITR` | `10` | `DLARRV` | RQI 最大步数；`RQTOL=2·eps` |
| `FUDGE` / `RELFAC` | `2.1` / `2.0` | `DSTEBZ` | 二分收敛的安全系数 |
| `NMAXIT` | `30·N` | `DSTEQR` | QR 总迭代上限 |

> **直接推论**：反迭代族（`DSTEIN`）与 RRR 族（`DLARRV`）的"安全间隔"是 `1e-3·‖·‖` 量级，而题面只保证 `1e-4·‖A‖₂` —— **差一个数量级**。这与你此前的推导（`u/gap_rel = 1.19e-3`，超差 ~12 倍）完全独立地吻合。

### 1.3 ★静默失败模式（返回成功但结果错）— 重点

**(a) 近简并簇内的列不正交，`INFO=0`。**
这是 LAPACK 官方未关闭的 bug，且**在 double 精度下可复现**：

> [Reference-LAPACK issue #151](https://github.com/Reference-LAPACK/lapack/issues/151) — "DSYEVR returns non-orthogonal vectors"，**2017-05-15 开，至今 open**（最后追问 2024-05-21）。对应 netlib bug 126。

复现矩阵 n=9，特征值在 −1.5 处 3 重、0.5 处 5 重、2.5 处 1 重。实测（double！）：

| 驱动 | `‖UᵀAU−I‖` 非对角 | `‖UᵀU−I‖` 非对角 |
|---|---|---|
| EISPACK RS（参考） | `0.1008e-15` | `0.7239e-16` |
| **LAPACK `DSYEVR`** | **`0.9012e-07`** | **`0.1802e-06`** |
| **`DSYTRD`+`DSTEGR`** | **`0.1644e+00`** | `0.1802e-06` |

`DSYTRD+DSTEGR` 的残差项大到 **0.16**（真值应为 1e-16），而 `INFO` 依然流畅返回。

根因（LAPACK 贡献者 @oamarques，2017-06-07 的原话）：

> "This bug is related to the **splitting criterion** used in DSTEMR, starting at line 606… Based on the input variable TRYRAC, the subroutine **DLARRR returns INFO=1** (this seems to contradict the expected behavior of DLARRR), which subsequently triggers a **harmful splitting** of the (particular) tridiagonal matrix… If we ignore what DLARRR does and set IINFO=0 just before 'Set the splitting criterion' **the returned vectors are orthogonal**."

→ **失败机制与我们完全同构**：算法错误地判定"簇已分离"，于是把本应作为一个块整体正交化的 k 列拆成两块各自独立求解 ⇒ 两列不再互相正交 ⇒ 塌成平行。

**(b) 反迭代未收敛仍返回。** `DSTEIN` 的 `IFAIL` 是唯一信号，驱动 `xSYEVX`/`xSYEVR` 的 fallback 路径**不会把它上报给用户**（`DSYEVR` 源码注释明说："It may not be initialized (if DSTEMR/DSTEIN succeeded), and **we do not return this detailed information to the user**"）。

**(c) RQI 提前收敛。** `DLARRV` 注释："with not much initial accuracy in LAMBDA and VU, the formula can lead to an **overestimation** of the right gap and thus to **inadequately early RQI 'convergence'**." 代码里的对策是"force a small right gap"，即人为压小间隔估计 —— 属于打了补丁的静默风险。

**(d) LAPACK 自己的测试套件承认该失败无界。**
> [Reference-LAPACK issue #1350](https://github.com/Reference-LAPACK/lapack/issues/1350) — "SEP test threshold"，**2026-08-02 开，open**。

原话摘录：
- 「The value is **legitimate**: it is **the documented orthogonality limitation of inverse iteration (`xSTEIN`)**, **not a defect** in the routines or in the build.」
- 「**no fixed threshold bounds this test**: a Monte-Carlo sweep over the same matrix family produces ratios of **2379 at n=10** and **13765 at n=40**. The current failure is one draw from a **heavy tail**.」
- 「In every case **only the orthogonality component fails**. The residual partners … **all stay below 5.0**. The computed invariant subspace is fine; **the individual vectors inside a numerically degenerate cluster are not mutually orthogonal to O(ulp)**.」
- 「The tail **scales with the cluster's effective condition, not with any fixed multiple of ulp**. **Any threshold is a bet on the seeds.**」

其中 "ratio" 的定义正是 `|I−UUᵀ| / (n·ulp)`（`DSYT21 RESULT(2)`、`DSYT22 RESULT(2)`）—— 就是我们的判据②，只差一个归一化。

**这四条合起来是本次检索最重要的结论：业界旗舰 RRR 驱动在 double 下就公开地、可复现地违反正交性，7 年未修，且官方定性为"算法的固有限制而非 bug"。所谓"工业级 100% 不出错"并不存在。**

### 1.4 有没有专门的病态输入测试集？

**有，而且是 LAPACK 自带的。** `TESTING/EIG/` 目录（[链接](https://github.com/Reference-LAPACK/lapack/tree/master/TESTING/EIG)）里：

- `dchkst.f` / `schkst.f` — 三对角对称特征值全驱动测试，**测试项 (9)~(38)** 对每个算法分别给出两条指标：
  - 残差：`|S − Z D Zᵀ| / (|S| n ulp)`
  - **正交性：`|I − ZZᵀ| / (n ulp)`** ← 正是我们要的那一条
- 覆盖的算法：`DSTEQR`(9,10)、`DSTERF`(12)、`DSTEBZ+DSTEIN`(20,21)、`DSTEDC`(22~26)、`DSTEMR`(27~36)、`DSTEBR`(38)
- ⚠ **`dchkst.f` 头部明确写着两处自我豁免**：
  - 「Test 27 is disabled at the moment because **DSTEMR does not guarantee high relative accuracy**.」
  - 「Tests 29 through 34 are disabled at present because **DSTEMR does not handle partial spectrum requests**.」
  → 官方测试集**主动关掉了** MRRR 的部分谱测试项。这与你观察到的 fp32 `sstemr` 静默超差（`info=0` 但错）属同一谱系。
- `dstech.f` — 用 **Sturm 序列计数**独立验证"给定 λ 是否真的落在正确位置"（见 §4）。
- `dsep.in` / `dse2.in` / `se2.in` 等 `.in` 文件 — 种子与阈值配置，当前 `sep.in` 的正交性阈值是 **60.0**（[#1346](https://github.com/Reference-LAPACK/lapack/issues/1346) 设定，原注释："theoretical limit ~500, empirically reached limit ~170"）。

关于 EISPACK 测试集：EISPACK 的测试矩阵分散在其 `EISPACK` 发行版的测试驱动中，本次**未取得可引用的原始文档**（见 §8）。LAPACK 的 `TESTING/MATGEN`（`DLATMS`/`DLATMR`/`DLATM4`）是其后继，可直接用。

---

## §2 Q2 — 近简并 / 重特征值对正交性的系统性影响

### 2.1 权威的定量理论（LAPACK Users' Guide，可直接引用）

来源：[LAPACK Users' Guide, "Further Details: Error Bounds for the Symmetric Eigenproblem"](https://netlib.org/lapack/lug/node90.html)（Blackford 等，1999 在线版；该章结论源自文献 [85] 与 [14]）。

以下为**原文逐句**（页内公式以图片渲染，故只能引述散文部分，见 §8）：

> 「**Are they orthogonal?** The answer to the first question is that **except for eigenvectors computed by computational routine xSTEIN** (which is called by drivers with names ending in -EVX when only a subset of the eigenvalues and eigenvectors are requested), **the computed eigenvectors are always nearly orthogonal to working precision, independent of how much they differ from the true eigenvectors.**」

> 「**xSTEIN almost always returns orthogonal eigenvectors, but can occasionally fail when eigenvalues are tightly clustered.**」

> 「The angular difference between the computed unit eigenvector and a true unit eigenvector zᵢ satisfies the approximate bound `p(n)·ε·‖A‖/gapᵢ` if gapᵢ is small enough. Here gapᵢ is **the absolute gap between λᵢ and the nearest other eigenvalue**.」

> 「Let 𝒮 be the invariant subspace spanned by a collection of eigenvectors … Then `angle(𝒮, 𝒮̃) ≲ p(n)·ε·‖A‖/gap(𝒮)` where gap(𝒮) is **the absolute gap between the eigenvalues in 𝒮 and the nearest other eigenvalue**. **Thus, a cluster of close eigenvalues which is far away from any other eigenvalue may have a well determined invariant subspace even if its individual eigenvectors are ill-conditioned.**」

这三条直接给出了 §2 的全部答案：

| 问题 | 答案 |
|---|---|
| ① Davis–Kahan 类定理在 fp32 的具体常数 | `sin θ ≤ p(n)·ε·‖A‖/gap`，`p(n)` 为"modestly growing function"，LUG 的示例代码里直接取 `p(n)=1`；`ε = SLAMCH('E') = 1.19e-7`（fp32） |
| ② `gap = 1e-4‖A‖` 时能保证什么 | `sin θ ≲ 1.19e-7/1e-4 = 1.19e-3`。两列 Gram 块 `‖VᵀV−I‖_F = √2·|v₁ᵀv₂| ≈ √2·sinθ ≈ 1.7e-3` ⇒ **超 1e-4 判据约 12~17 倍** |
| ③ 有没有文献直接说"fp32 要 ‖VᵀV−I‖≤1e-4 需要 gap ≳ ?" | **没有找到这样的论文**（见 §8）。但 LAPACK 自己在代码里用的工程阈值是 `1e-3·‖T‖`（`DSTEIN.ORTOL`、`DSTEMR.MINRGP`），恰好就是"要 12 倍于题面保证的间隔才安全" |
| ④ 重特征值（gap=0）怎么办 | 见 2.3 |

**关键区别（必须记住）**：
- `sin θ ≤ ε‖A‖/gap` 描述的是**"算出的向量离真特征向量多远"**（判据③相关）；
- **正交性 `‖VᵀV−I‖` 与 gap 无关**（除 `xSTEIN`），描述的是**"算出的向量彼此之间是否正交"**（判据②相关）。

**我们的判据② 只需要后者。** 所以正确答案不是"想办法让近简并的特征向量更准"，而是"**换一个正交性不依赖 gap 的算法**"。

### 2.2 Davis–Kahan 原始文献（可核验）

- C. Davis, W. M. Kahan, *The Rotation of Eigenvectors by a Perturbation. III*, SIAM J. Numer. Anal. **7**(1), 1970, DOI [10.1137/0707001](https://doi.org/10.1137/0707001)。
- 前作：II, *J. Math. Anal. Appl.* 1965, DOI [10.1016/0022-247X(65)90066-1](https://doi.org/10.1016/0022-247x(65)90066-1)；I, 1963, DOI [10.1016/0022-247X(63)90001-5](https://doi.org/10.1016/0022-247x(63)90001-5)。

> ⚠ 本次**仅核验了 DOI 与年份**，未读原文；上文 `sin θ ≤ ‖E‖/gap` 的具体形式与常数取自 LUG 的散文化表述（`p(n)·ε·‖A‖/gap`），二者同源但不完全等价。见 §8。

近简并 / 相对间隔的专门文献：
- I. S. Dhillon, B. N. Parlett, *Orthogonal Eigenvectors and Relative Gaps*, SIAM J. Matrix Anal. Appl. **25**(3), 2003/2004, DOI [10.1137/S0895479800370111](https://doi.org/10.1137/s0895479800370111)（= LAPACK Working Note 154）。
- I. S. Dhillon, B. N. Parlett, *Multiple representations to compute orthogonal eigenvectors of symmetric tridiagonal matrices*, Linear Algebra Appl. **387**(1), pp. 1–28, 2004, DOI [10.1016/j.laa.2003.12.028](https://doi.org/10.1016/j.laa.2003.12.028)。
  → 这两篇就是 `DSTEMR` 文档里点名的算法出处（`SRC/dstemr.f` 头部引用了它们）。核心思想：**用 RRR（相对鲁棒表示）把"绝对间隔小"转化为"相对间隔大"**，从而得到与相对间隔成正比的正交性。

### 2.3 重特征值（gap = 0）时各路算法怎么处理

| 算法 | 处理方式 | 能否算对 |
|---|---|---|
| 隐式 QR/QL（`DSTEQR`） | 累积的 Givens 旋转天然正交；零次对角元触发 deflation，生成任意正交基 | ✅ 正交性 `O(n·ε)`，与重数无关 |
| 分治（`DSTEDC`） | deflation 时对"已解耦"的子问题用旋转合成；秩 1 修正的特征值方程求根 | ✅ 正交性 OK；⚠ 但极小特征值可能丢相对精度 |
| MRRR（`DSTEMR`） | 把重根簇当整体处理，重选位移、重新分解、做 **twisted factorization** | ⚠ 设计上正确，但实现有已知缺陷（issue #151），且在 double 下实测失败 |
| 反迭代（`DSTEIN`） | 重根时用 `PERTOL` **主动扰动**位移把重根劈开，再靠重正交 | ❌ **不可靠**：一旦 `MAXITS` 用完就返回残缺向量；LUG 明说"can occasionally fail when eigenvalues are tightly clustered" |
| Jacobi（cuSOLVER `syevj`） | 逐对 annihilate，正交性由旋转矩阵保证 | ✅ 正交性天然好，但慢；cuSOLVER 允许配 tolerance/max sweeps |

**结论**：gap=0 本身**不是**问题（对称矩阵的精确重根对应任意正交基，正交算法随手给出一个）；问题是**当 gap 小到 1e-4 而算法不属于正交性-gap-无关那一类**。

### 2.4 一个必须知道的量：我们的正交性预算有多宽

判据② 是**绝对**阈值 `‖VᵀV−I‖_F ≤ 1e-4`，而理想算法的误差是 `O(n·ε)`。所以"预算倍数"= `1e-4/(n·ε_fp32)`：

| n | `n·ε` | 预算倍数 `1e-4/(n·ε)` | 判读 |
|---|---|---|---|
| 15 | 1.79e-6 | **56×** | 很宽松 |
| 16 | 1.91e-6 | **52×** | 很宽松 |
| 50 | 5.96e-6 | **17×** | 宽松 |
| 64 | 7.63e-6 | **13×** | 尚可 |
| 200 | 2.38e-5 | **4.2×** | 紧张 |
| 256 | 3.05e-5 | **3.3×** | **很紧张** |

对比 [#1350](https://github.com/Reference-LAPACK/lapack/issues/1350) 实测的 ratio（= `‖I−UUᵀ‖₁/(n·ulp)`）：
- 理想算法（fp32 套件最大）：`16.25`；
- 反迭代 + 退化簇：`75 ~ 2379 (n=10) ~ 13765 (n=40)`。

→ **n=256 时预算只有 3.3 倍，而反迭代类算法在退化簇上轻易给出几十到上万倍。这解释了为什么"普通矩阵命中率 3~7%、构造簇 40~100%"，也说明大 n 更危险**（预算随 n 反比下降）。这条预算是本报告推导所得，非文献直引。

---

## §3 Q3 — 工业实现是怎么做到"永不失败"的（其实做不到，但有三层防御）

### 3.1 各库默认 driver 与选择策略

| 库 | 默认算法 | 依据 |
|---|---|---|
| **numpy** `linalg.eigh` | **硬编码 `ssyevd`/`dsyevd`（三对角化 + 分治）**，**没有 driver 参数，没有 fallback** | [`numpy/linalg/umath_linalg.cpp`](https://github.com/numpy/numpy/blob/main/numpy/linalg/umath_linalg.cpp) L1322–1340：`call_evd(...)` 直接调 `LAPACK(ssyevd)` / `LAPACK(dsyevd)`；全文件 grep 无 `syevr`/`syev` |
| **scipy** `linalg.eigh` | **默认 `driver='evr'`（= `dsyevr`，RRR/MRRR）**；广义问题 `subset` 时 `'gvx'`，否则 `'gvd'` | [`scipy/linalg/_decomp.py`](https://github.com/scipy/scipy/blob/main/scipy/linalg/_decomp.py) L575：`driver = "evr" if b is None else ("gvx" if subset else "gvd")` |
| **scipy** 官方 driver 评价 | 「**the slowest and the most robust driver is the classical `<sy/he>ev` which uses symmetric QR.** `<sy/he>evr` is seen as the optimal choice for the most general cases.」 | 同上 L414–417 |
| **Eigen** `SelfAdjointEigenSolver` | **自实现**：三对角化 + 隐式对称 QR（Wilkinson 位移），**不调 LAPACK**；`m_maxIterations = 30`（注释 "copied from LAPACK"）；`info()` 返回 `NumericalIssue` / `NoConvergence`，**无 fallback** | [Eigen 官方文档](https://libeigen.gitlab.io/eigen/docs-nightly/classEigen_1_1SelfAdjointEigenSolver.html)（5.0.1-dev，2026 读取） |
| **cuSOLVER** | `syevd` = 分治；另有 **`syevj` = Jacobi**（可配 `tolerance`/`maxSweeps`，默认 100 sweeps，可 `XsyevjGetResidual` 取残差）；`syevd` 的 `devInfo=i>0` 表示"中间三对角的 i 个次对角元未收敛" | [cuSOLVER 文档](https://docs.nvidia.com/cuda/cusolver/index.html) |

> **numpy 选分治、scipy 选 MRRR —— 两者都不是"最稳"的那一个。** 最稳的 `syev`（QR）在 scipy 里要显式写 `driver='ev'`。

### 3.2 ★真正存在的"主算法失败就换算法" fallback —— `DSYEVR` 内部

这是本次检索找到的**唯一一处工业级、代码级、文档化的自动降级**。`SRC/dsyevr.f` 主体逻辑：

```fortran
*  Try MRRR (DSTEMR) first when IEEE arithmetic is available
   IEEEOK = ILAENV( 10, 'DSYEVR', 'N', 1, 2, 3, 4 )
   TRYRAC = ( ABSTOL .LE. TWO*N*EPS )   ! 要高精度就开相对精度模式
   IF( ( ALLEIG .OR. INDEIG ) .AND. IEEEOK.EQ.1 ) THEN
      IF( WANTZ ) THEN
         CALL DSTEMR( 'V', RANGE, N, W, WORK(INDE), VL, VU, IL, IU,
                      M, W, Z, LDZ, NZC, ISUPPZ, TRYRAC,
                      WORK(IWRK), ... , IINFO )
      ELSE
         CALL DSTERF( N, W, WORK(INDE), INFO )
      END IF
      IF( INFO.EQ.0 ) THEN
*        Everything worked.  Skip DSTEBZ/DSTEIN.
         GO TO 30
      END IF
      INFO = 0                      ! ← 复位，吞掉 MRRR 的失败
   END IF
*  Otherwise, call DSTEBZ and DSTEIN. Also call DSTEBZ and DSTEIN
*  if DSTEMR fails.
   CALL DSTEBZ( ... )
   CALL DSTEIN( ... )
```

**要点**：
- 失败信号被**主动清零**（`INFO = 0`），所以上层永远看不到 MRRR 崩过；
- 降级的替代算法是 **二分 + 反迭代**（`DSTEBZ + DSTEIN`）—— 换来的是"不崩"，**代价是正交性**（`DSTEIN` 正是 LUG 点名的短板）。这就是 issue #151 里 `DSYEVR` 出问题的路径；
- 触发条件里 `TRYRAC = (ABSTOL ≤ 2n·ε)`：**你越要求高精度，它越走相对精度模式**，而相对精度模式正是 #151 崩溃的那条路。

**代价量化**：`DSTEMR` 是 `O(n²)`~`O(n³)` 但常数小；`DSTEBZ+DSTEIN` 是 `O(n³)` 且反迭代要求解三对角系统 O(n) × 每个向量 × 重正交。经验上降级路径慢 2~5 倍（未实测，见 §8）。

### 3.3 维护者用"慢但正确"换掉"快但可能错"的真实案例

- [PR #1295](https://github.com/Reference-LAPACK/lapack/pull/1295)（2025）"*evr, *stevr: use fast CSTEMR path for partial eigenvalue ranges" → **[PR #1324](https://github.com/Reference-LAPACK/lapack/pull/1324) 直接 revert**（closed）。后果如 [#1350](https://github.com/Reference-LAPACK/lapack/issues/1350) 所述："#1324 reverted the #1295 STEMR fast path, which is why `DSYEVR('V','I'/'V')` now reaches `DSTEIN` at all"。
- 同一 issue 里维护者 @langou（2018）："**STEGR is not maintained any longer. There are issues with it.** We are only working on and maintaining STEMR." → 一个驱动被明确降级弃用。
- `DSTEBZ` 文档内置处方："Cure: recalculate, using `RANGE='A'`" → 官方认可的"换参数重算"。

**归纳工业实践 = 三层防御，无一是"保证 100%"：**
1. **选保守主算法**（QR / 分治），接受慢；
2. **有条件的内部降级**（`DSYEVR` 一家）；
3. **大规模测试套件 + 可调阈值**（`sep.in` 的 60.0），阈值靠"赌种子"。

### 3.4 "后验验证 + 重算"的工程实践

- **有先例**：`DSTEBZ` 的 `RANGE='I'` 找不到全部特征值时（`INFO=2/3`），官方建议改用 `RANGE='A'` 重算。这是"检测到不算全部 ⇒ 换策略重算"的教科书形态。
- **有先例**：`DLARRV` 的 RQI 失败时切换二分（`NEEDBS`），"the Rayleigh Quotient can have the wrong sign and lead us away from the desired eigenvalue. In this case, the best we can do is to use **bisection**"。
- **有反例**：numpy/scipy/Eigen 都**没有**"算完检查残差/正交性、不过关就换路"的实现（scipy 只在校验 LAPACK 的 `info`）。→ **这层是我们自己必须补的，正因为没人替我们补。**

### 3.5 各库对"近简并"的特殊处理

| 库 | 措施 |
|---|---|
| LAPACK `DSTEIN` | `ORTOL=1e-3‖T‖` 触发"对全部更早向量重正交"；`PERTOL` 扰动位移 |
| LAPACK `DLARRV` | 按 `gap ≥ MINRGP·|λ|` 判断簇；簇内走 RRR 重新分解；`TOL=4log(n)ε` |
| LAPACK `DSTEBZ` | `FUDGE=2.1`、`RELFAC=2.0` 的区间放大，防止"一个区间两个特征值" |
| Eigen | **无专门处理**（纯 QR，靠旋转正交性兜住） |
| numpy | **无**（纯 `syevd`） |
| cuSOLVER | 提供 Jacobi 变体让用户自己换 |

---

## §4 Q4 — 后验检测的最便宜手段

### 4.1 便宜的 `‖VᵀV−I‖` 上界：**先聚类，只查簇内**

**结论：不需要算完整 `VᵀV`。**

- **依据**：LUG 明说除 `xSTEIN` 外算法的正交性"independent of how much they differ from the true eigenvectors"；而 `xSTEIN` 的非正交性**只在重正交组内产生** —— `DSTEIN` 里重正交的分组由 `GPIND` 控制，`GPIND` 只在 `|λⱼ−λⱼ₋₁| > ORTOL` 时才前进。也就是说：**跨簇的两列永远被完整重正交，簇内的两列才可能不正交。**（`SRC/dstein.f`）
- **做法**：
  1. `O(n log n)` 排序后的 λ（LAPACK 本来就输出升序）；
  2. `O(n)` 扫描，用 `|λᵢ−λᵢ₋₁| ≤ ORTOL`（建议 `ORTOL = 1e-3·max|λ|`）切成若干簇；
  3. 对每个大小为 k 的簇，只算 `k×k` 的 Gram 块：`G_c = V[:,c]ᵀ V[:,c]`，代价 `O(k²n)`；
  4. 总代价 `O(Σ kᵢ²·n)`。若最大簇 `k ≤ 4`（k=2 是我们已知的坏例），总代价约 `O(16n)`，**比一次 matmul 便宜 3 个数量级**。
- **保守上界**：`‖VᵀV−I‖_F ≤ sqrt(Σ_c ‖G_c − I‖_F²)`，外加跨簇项按 `O(n·ε)` 记账。

### 4.2 便宜的残差上界（判据③）：**但要知道它对簇内塌陷无效**

- 标准界：若 `‖Avᵢ − λᵢvᵢ‖ ≤ rᵢ`，则存在某个真特征值 `λ̃` 使 `|λᵢ − λ̃| ≤ rᵢ`（Kahan / Weyl 型），且 `‖A − VΛVᵀ‖_F ≤ sqrt(Σ rᵢ²) + O(‖A‖·‖VᵀV−I‖)`。
- **陷阱（最重要）**：若两列在同一（近）简并簇内塌成平行，`AV = VΛ` **仍然近似成立**，因为 `A` 在该 2 维子空间上近似 `λI`。所以 **判据③ 查不出我们的 bug**。LAPACK #1350 的原话就是证据："only the orthogonality component fails. The residual partners all stay below 5.0."
- → **判据③ 只能作为辅助；判据② 才是必须的那一条。**

### 4.3 "只算一部分就能判定全局"的技巧：**Sturm 序列计数 / 惯性**

- `TESTING/EIG/dstech.f` 给出的完整方案（[链接](https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/EIG/dstech.f)）：
  > 「Let T be the tridiagonal matrix with diagonal A(1..N) and offdiagonal B(1..N-1). DSTECH checks to see if EIG(1..N) are indeed accurate eigenvalues of T. It does this by **expanding each EIG(I) into an interval [SVD(I) − EPS, SVD(I) + EPS], merging overlapping intervals if any, and using Sturm sequences to count and verify whether each resulting interval has the correct number of eigenvalues**. Here `EPS = TOL*MACHEPS*MAXEIG`.」
- **为什么便宜**：三对角矩阵的 Sturm 计数（`LDLᵀ` 的负惯性数）是 **O(n)** 一次。因此：
  - 验证"λᵢ 附近恰好有 1 个特征值"= 2 次 Sturm 计数 = `O(n)`；
  - 验证全部 n 个 = `O(n²)`，**比 `O(n³)` 的矩阵乘法便宜 n 倍**；
  - **"只算一部分判定全局"**：因为 Sturm 计数单调，`count(x)` 一次扫描就给出"小于 x 的特征值个数"。于是**一次 `O(n)` 扫描就能发现"少算了一个特征值/把两个特征值算成同一个"**（总数对不上），这属于**检测漏根/重根**，判据① 查不出来。
- **这正是测度①（|Δλ|）的独立校验器**：判据① 只能证明"算出的 λ 接近某个真 λ"，**不能证明"没有漏掉 λ"**。Sturm 计数能。

### 4.4 成本对照（结论：在这个规模下，别省）

| 检测项 | 代价 | 相对求解（~9n³） |
|---|---|---|
| 判据①（逐元素）+ 排序检查 | `O(n)` | ~0 |
| **簇内 Gram**（4.1） | `O(Σkᵢ²n)` | ~0 |
| 完整 `VᵀV` | `n³` | ~11% |
| 残差 `A·V` + `(AV)·Vᵀ` + Frobenius | `2n³` | ~22% |
| **三者全做** | `~3n³` | **~33%** |
| **不做而被判 0 分** | — | **-100%** |

n=256、batch=64 时全量验证 ≈ `3×64×256³ ≈ 3.2 GFLOP` —— 在 910B 上是毫秒级。**没有任何理由跳过判据②。**

---

## §5 Q5 — 病态测试矩阵族（"先跑通再优化"该用什么矩阵）

### 5.1 LAPACK 官方的生成器与 `DDRVST` 类型表（可精确复现）

`TESTING/MATGEN/dlatms.f` 的 `MODE` 定义（**原文**）：

```
MODE = 0  use D as input
MODE = 1  sets D(1)=1 and D(2:N)=1.0/COND
MODE = 2  sets D(1:N-1)=1 and D(N)=1.0/COND
MODE = 3  sets D(I)=COND**(-(I-1)/(N-1))     ← 几何分布（"graded"）
MODE = 4  sets D(i)=1 - (i-1)/(N-1)*(1 - 1/COND)    ← 算术分布
MODE = 5  D 为 (1/COND, 1) 上对数均匀的随机数
MODE = 6  D 与矩阵其余部分同分布
```

`TESTING/EIG/ddrvst.f` 的测试矩阵族（`KTYPE` / `KMODE` / `KMAGN`，`COND = ULPINV = 1/ulp`）：

```
KMAGN =1 O(1)   =2 large   =3 small
KMODE =1 clustered 1   =2 clustered 2   =3 exponential   =4 arithmetic   =5 random log   =6 random
KTYPE =1 zero  =2 identity  =4 diagonal w/ eigenvalues  =5 symmetric w/ eigenvalues
      =7 random diagonal  =8 random symmetric  =9 band symmetric w/ eigenvalues
```

### 5.2 ★最该复现的一个族：**`DDRVST` type 10**（LAPACK 自己就是被它打崩的）

这是 [#1350](https://github.com/Reference-LAPACK/lapack/issues/1350) 里失败的矩阵族，参数为 `DLATMS 'S' / MODE=1 / COND=1/ulp`，`KTYPE(10)=5`、`KMODE(10)=1`、`KMAGN(10)=1`：

- `COND = 1/ulp`，`MODEL=1` ⇒ 特征值集合 `D = [1, 1/COND, …, 1/COND] = [1, ε, ε, …, ε]`；
- 再按 `DMAX/max|D|` 缩放，`DMAX = ANORM = 1` ⇒ **`D = [1, ε, ε, …, ε]`**；
- `'S'` 时每个 `D(i)` 再乘随机符号 `±1`。

**也就是说：该矩阵有一个单特征值 1 和 (n−1) 个几乎完全重合的特征值 ε —— 即 gap ≈ 0 的 (n−1) 重簇。**

这个族极其容易在我们自己的测试里构造：给定 n，取 `Λ = diag(1, ε, ε, …, ε)`，随机正交 `Q`，`A = QΛQᵀ`（fp32 下 ε 取 `1.19e-7` 或 `1e-4`）。**注意题面保证 gap ≥ 1e-4‖A‖，所以我们的加固版应该测 `ε = 1e-4` 的版本**（更接近真实测试点，但仍远低于算法的 `1e-3` 安全线）。

### 5.3 其它标准病态族（定义 + 为什么难）

| 族 | 定义 | 为什么难 |
|---|---|---|
| **Wilkinson `W⁺ₙ`** | 三对角，主对角 `|n+1−2i|/2`，次对角全 1 | 特征值**成对极近**（间隔 ~`e^{-cn}`），专门打"簇"逻辑；是反迭代/二分的老对手 |
| **Graded（`MODE=3`）** | `D(i) = COND^{-(i-1)/(n-1)}`，`COND=1/u` | 谱跨越 ~16 个数量级，小特征值的**相对**精度全丢；分治的 deflation 会误杀小特征值 |
| **1-2-1（离散 Laplacian）** | 主对角 2，次对角 −1 | 条件数 `O(n²)`，最小间隔 `~π²/n²`，大 n 时天然进簇；且 λ 有闭式解（可精确验证） |
| **算术分布（`MODE=4`）** | `D(i) = 1 − (i−1)/(n−1)(1−1/COND)` | 最小间隔恰为 `(1−1/COND)/(n−1) ≈ 1/(n−1)`，**用于精确控制"最小间隔"这个输入** |
| **`MODE=1` 簇（§5.2）** | `D = [1, 1/COND, …]` | **gap = 0 的 (n−1) 重簇**，实测打崩 `xSTEIN`/`xSYEVX`/`xSYEVR` |
| **矩阵全 1（`A = eeᵀ`）** | 秩 1，特征值 `n` 与 `(n−1)` 个 0 | 极端重根 + 极端秩亏；Eigen 文档用它当例子 |

### 5.4 有没有"通过率 100%"的公开实现可以对照？

**没有找到。** 相反，证据指向反面：
- LAPACK 自己的 `dsep`/`dse2` 在默认配置下**就有 1 个测试不过**（[#1350](https://github.com/Reference-LAPACK/lapack/issues/1350)：`result 83 is 75.32` vs 阈值 60）；
- 该 issue 明确论证："**no fixed threshold bounds this test** … **Any threshold is a bet on the seeds**"；
- MRRR 的官方测试项被 `dchkst.f` **主动禁用**（§1.4）。

→ 我们不应该追求"找到某个 100% 通过的实现"，而应该追求"**把判据② 的失败率压到 0 的算法选择 + 廉价的后验兜底**"。这在工程上是可达的（见 §7），在文献上是没有先例可抄的。

---

## §6 失败模式 × 症状 × 触发条件 × 检测手段 × 兜底（总表）

| # | 失败模式 | 症状 | 触发条件 | 后果 | 检测手段 | 兜底 |
|---|---|---|---|---|---|---|
| F1 | **簇内列不正交**（splitting 误判 / 重正交组太小） | `INFO=0`，λ 全对，`‖VᵀV−I‖` 巨大（实测 1.41） | `gap ≲ 1e-3·‖A‖` 的 k≥2 簇；`DLARRR`/`GPIND` 判据失效 | **V 错**（λ 对） | ★**判据② 簇内 Gram**（§4.1） | 簇内 MGS×2 重正交（§7-B3）；或换 QR 主算法 |
| F2 | 反迭代未收敛仍返回（`DSTEIN` `MAXITS=5`） | `IFAIL` 有值但被上层吞掉；向量指向错误方向 | 紧簇 + `ORTOL` 判定失败 | **V 错** | 判据②+③；`IFAIL` 不可得时要自查残差 | 换 `driver='ev'`；或提高 `MAXITS` |
| F3 | MRRR 相对精度不达标 | fp32 `sstemr` `info=0` 但 `|Δλ|` 超差 1.1e-4~3.3e-4 | 相对间隔小 / 非 IEEE 边界情形 | **λ 错** | 判据①；Sturm 计数（§4.3） | 换 `syevd`/`syev`；**不要用 MRRR** |
| F4 | RQI 提前收敛 / 位移失准 | 向量残差偏大，`DLARRV` 内部迭代早停 | 初始 `WERR` 太粗、右间隔被高估 | **V 错** | 判据③ | `DLARRV` 内建 bisection fallback（我们无法用） |
| F5 | 二分找不到全部特征值 | `DSTEBZ INFO=2/3`；`M < IU+1−IL` | 非单调算术 / 区间太窄 | **漏根** | **Sturm 计数总量核对**（判据① 查不出） | 官方处方：`RANGE='A'` 重算 |
| F6 | 分治特征向量计算失败 | `DSTEDC INFO=START*(N+1)+FINISH` | 子问题数值退化 | **V 全废** | 检查 `INFO` | 换 QR 驱动重算 |
| F7 | QR 迭代不收敛 | `DSTEQR INFO=i`：i 个次对角元未收敛 | `30N` 步耗尽（极罕见） | λ/V 均未完成 | 检查 `INFO` | `syevd`（分治）兜底 |
| F8 | 数值溢出 / NaN 传播 | λ 为 NaN/Inf | `‖A‖` 极端（`kmagn=2/3`） | 全错 | `isfinite` 检查 | 先按 `‖A‖∞` 缩放，算完还原 |
| F9 | **"没漏根"但尺度/排序错** | λ 单调性破坏、重根顺序乱 | 排序不稳定 | 判据① 可能仍过 | 检查 λ 单调不减 | 排序后重排 V 列 |

> **F1/F2 是"静默"（最致命），F3 是你已确认的静默，F5 是"判据①查不出"的隐性漏洞。**

---

## §7 我们 12 格全过的健壮性 checklist（按"最便宜先做"排序）

> 设计原则：**判据② 是唯一能抓到 F1 的，必须做；其余按性价比。**

**B0（0 成本，先做）：选对主算法 —— 这是唯一能"结构性"消除 F1 的改动。**
- 用**正交性-gap-无关**的路径：三对角化 → **隐式对称 QR（`DSTEQR` 等价）**，等价于 scipy `driver='ev'`。
- 依据：LUG「except `xSTEIN` … always nearly orthogonal to working precision, independent of how much they differ from the true eigenvectors」+ scipy 文档「the slowest and the most robust driver is the classical `<sy/he>ev` which uses symmetric QR」。
- **不要用 MRRR**（F3 已被你实测；且 #151 在 double 下都失败）。
- 代价：慢（QR 是三对角特征值里最慢的），但按题面规则"正确的慢只损失 93%"，而"挂一格损失 100%"。

**B1（0 成本）：输入预处理 —— 按 `‖A‖∞` 缩放。**
- `S = max|A_ij|`，`A ← A/S`，算完 `Λ ← S·Λ`。避免 `kmagn=2/3` 类溢出/下溢（F8），且让 `1e-4` 类阈值有确定含义。

**B2（极便宜，必须先做）：算完立刻查 `‖VᵀV−I‖` —— 但只查簇内。**
1. `O(n)` 扫描升序 λ，按 `|λᵢ−λᵢ₋₁| ≤ 1e-3·max|λ|` 切簇（**这条阈值直接抄 `DSTEIN.ORTOL` / `DSTEMR.MINRGP`**）；
2. 对每簇算 `k×k` Gram，`O(Σkᵢ²n)`；
3. 若 `‖G_c − I‖_F > 1e-5`（留 10× 余量）⇒ 进 B3。
- 依据：跨簇列必然已被完整重正交（`DSTEIN` 的 `GPIND` 逻辑）；LUG「invariant subspace 与 gap 有关，individual vectors 才 ill-conditioned」。

**B3（便宜，命中后立刻做）：簇内两遍重正交（"twice is enough"）。**
- 对簇内 k 列做 **MGS 两遍**：`V_c ← orth(V_c)`，再 `orth(V_c)`。
- **为什么对判据③ 安全**（这点要算清楚）：重正交引入的残差增量 ≈ `|vᵢᵀvⱼ|·gap ≤ 1.2e-3 × 1e-4‖A‖ = 1.2e-7‖A‖`，**远小于 1e-4‖A‖_F 的预算**。λ 完全不动 ⇒ 判据① 不受影响。
- 依据：[#1350](https://github.com/Reference-LAPACK/lapack/issues/1350) 的 Option 3 原文：「**Strengthen `xSTEIN`**: iterate the Gram-Schmidt pass (**"twice is enough"**) until the overlap against the group is O(ulp), instead of one pass per inverse-iteration step.」
- 代价 `O(k²n)`，k 通常 2。

**B4（便宜）：Sturm 计数核对"没有漏根 / 没有重算成同一个"。**
- 对每个 λᵢ 数 `#(特征值 ≤ λᵢ + tol)`，应恰好等于 i。三对角情形 `O(n)`/探针 ⇒ 总共 `O(n²)`。
- 依据：`TESTING/EIG/dstech.f` 的官方做法（§4.3）。
- **为什么必须做**：判据①（`|Δλ|≤1e-4+1e-4|λ|`）**无法发现"少算一个特征值"**——如果算出的 n 个值里有两个都收敛到同一个真值，`|Δλ|` 全部通过，但解是错的。

**B5（便宜）：完整残差 `‖A − VΛVᵀ‖_F ≤ 1e-4‖A‖_F`。**
- 明确记账：**这一条抓不到 F1**（LAPACK #1350 实证），只作为辅助。

**B6（必须是全局判据，不能省）：把 B2~B5 做成"不过就重算"的闭环。**
- 任一不过 ⇒ 换算法重算（我们只有一条路的话，至少换 **QR ↔ 分治** 二选一，或提高迭代上限/改用双精度累加）。
- 依据：`DSTEBZ` 官方处方"recalculate, using `RANGE='A'`"；`DSYEVR` 的 `DSTEMR → DSTEBZ+DSTEIN` 降级。

**B7（兜底中的兜底）：fp64 影子路径。**
- 只有当 B6 也失败时才走。哪怕只对**出问题的那一个 batch 元素**做 fp64（或 fp32 双倍-双精度 `two_prod` 残差），也能把 12 格从 0 分救回。
- 依据：本报告未找到"fp64 影子路径"的公开文献（见 §8），属于工程推断；但"correct-and-slow"与 #1324 的 revert 精神一致。

**一句话**：**B0 + B2 + B3 就足以干掉我们已知的 k=2 簇塌陷；B4 补掉"判据①看不见的漏根"；B5 只是保险。全部加起来 ≈ 求解代价的 1/3。**

---

## §8 未证实 / 查不到清单（绝不编造）

1. **没有找到任何论文明确给出**"fp32 下要保证 `‖VᵀV−I‖ ≤ 1e-4` 所需的 `gap` 具体数值"。报告里的 `1e-3·‖A‖` 是从 **LAPACK 源码硬编码常数**（`DSTEIN.ORTOL`、`DSTEMR.MINRGP`）反推的工程阈值，**不是**定理。
2. **Davis–Kahan 原文未读**。只核验了 DOI 与年份（1970 SIAM J. Numer. Anal. 7(1)）。`sin θ ≤ ‖E‖/gap` 的精确形式、`p(n)` 的确切取法、以及是 `‖A‖₂` 还是 `‖A‖`，均取自 [LUG node90](https://netlib.org/lapack/lug/node90.html) 的**散文表述**；该页的公式是 **GIF 图片**，无法用文本提取。
3. **`‖VᵀV−I‖_F ≈ n·ε` 与"预算倍数表（§2.4）"是推导结果**，非文献直引。LAPACK 测试用的是 **1-范数**（`DSTT22` 里 `DLANGE('1', ...)`）而非 Frobenius；1-范数与 Frobenius 的换算在"误差均匀分布"假设下都是 `n·ε` 量级，但**最坏情况常数不同**。
4. **未找到**"通过率 100% 的公开 eigensolver 实现"。相反证据见 §5.4。
5. **未找到**"fp64 影子路径 / 混合精度 eigensolver fallback"的公开文献或实现（B7 属工程推断）。cuSOLVER 的 `Xsyevd` 混合精度表里**只列了同精度组合**，我未能确认它是否支持 fp32 输入 + fp64 计算（未找到明确文档语句，不下结论）。
6. **未验证 MATLAB** `eig` 对实对称矩阵具体调用哪个 LAPACK 驱动（MathWorks 不公开该细节）。本次未检索。
7. **EISPACK 测试集的原始文档**未取得可引用来源（§1.4 中已注明）。
8. **降级路径（`DSTEBZ+DSTEIN` vs `DSTEMR`）的具体耗时倍率**未实测，文中"2~5 倍"是估计，已标注。
9. **`DDRVST` 的 `KMODE`/`KTYPE` 索引**是我按 `DATA` 语句手工数出来的（`KTYPE / 1, 2, 5*4, 5*5, 3*8, 3*9, 10 /` 共 19 项）。结论"type 10 = `KTYPE=5`(对称、指定特征值) + `KMODE=1`(clustered 1)"与 [#1350](https://github.com/Reference-LAPACK/lapack/issues/1350) 里"`DLATMS` 'S'/MODE=1/`COND=1/ulp`"的描述一致，但**未逐行核对 Fortran 索引**。
10. **"twice is enough" 的原始出处**（Kahan / Parlett 的经典结论）未独立核验；该措辞直接引自 [#1350](https://github.com/Reference-LAPACK/lapack/issues/1350) 的 Option 3。
11. LAPACK 源码引用基于 **master 分支 2026-11 读取**，未标注具体 commit hash；`#1350` 提到当时的 master 是 `fad42f8ec`（2026-08）。
12. **`xSTEIN` 的"重正交组"分析（§4.1）** 是我对 `dstebz`/`dstein` 源码 `GPIND` 逻辑的解读，未在其它文献中找到相同表述。

---

## 附：核心 URL 速查

| 主题 | URL |
|---|---|
| ★簇内非正交（open since 2017） | https://github.com/Reference-LAPACK/lapack/issues/151 |
| ★xSTEIN 正交性无界（open, 2026） | https://github.com/Reference-LAPACK/lapack/issues/1350 |
| LUG 误差界 / 正交性与 gap 无关 | https://netlib.org/lapack/lug/node90.html |
| LUG 可计算的误差界代码片段 | https://netlib.org/lapack/lug/node89.html |
| `DSYEVR` 内部 fallback | https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dsyevr.f |
| `DLARRV` / `MINRGP` / 簇判据 | https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dlarrv.f |
| `DSTEIN` / `ORTOL` / `MAXITS` | https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dstein.f |
| `DSTEBZ` INFO 表 + 官方处方 | https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dstebz.f |
| 官方测试集与正交性指标 | https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/EIG/dchkst.f |
| Sturm 计数验证器 | https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/EIG/dstech.f |
| numpy 硬编码 `syevd` | https://github.com/numpy/numpy/blob/main/numpy/linalg/umath_linalg.cpp |
| scipy 默认 `evr` + driver 评价 | https://github.com/scipy/scipy/blob/main/scipy/linalg/_decomp.py |
| Eigen SelfAdjointEigenSolver | https://libeigen.gitlab.io/eigen/docs-nightly/classEigen_1_1SelfAdjointEigenSolver.html |
| cuSOLVER syevd / syevj | https://docs.nvidia.com/cuda/cusolver/index.html |
| Davis–Kahan 1970 | https://doi.org/10.1137/0707001 |
| Dhillon–Parlett 相对间隔 | https://doi.org/10.1137/s0895479800370111 |
