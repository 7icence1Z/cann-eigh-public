# LIT_SMALLN_OPTIMAL — n ≤ 64 稠密对称 eigh 的公认最快实现方式（文献证据）

> 目标读者：昇腾 910B 上 fp32 实对称 `eigh`（n=15/16/50/64，batch 1~4）的选型决策。
> 检索日期：2026-11-03 / 04。全部来源均给出 URL + 年份 + 来源类型。
> 每条事实性结论后标注**读法**：
> 【原文已读】= 我用 `pdftotext -layout` 或 HTML 抓取逐字读过原文并摘出数字；
> 【摘要已读】= 只读到摘要/正文片段，未见完整表；
> 【仅搜索摘要】= 只有搜索引擎摘要片段，未取到原文；
> 【我的算术】= 用原文数字做的推算，不是原文结论。
> **PDF 一律 pdftotext 或 HTML 抓取，未使用 Acrobat。**

---

## §0 七行摘要

1. **n ≤ 64 时公认最快的是「Jacobi 系（双边循环 Jacobi / one-sided Jacobi）+ 小 batch」，但没有任何一篇同行评审文献给出 n ≤ 64 的四方（QR / D&C / Jacobi / MRRR）同硬件实测对比表；公开的 µs 级实测数字全部来自 NVIDIA 官方 slide / NVIDIA 论坛 / PyTorch 的 dispatch 调优 PR 与 issue，其中最完整的一张是 PyTorch issue #175585（RTX 4080, fp64, B=128）：n=16 → 0.66 ms / 128 = 5.2 µs·matrix⁻¹，n=32 → 12 µs，n=64 → 36.5 µs，n=128 → 148 µs。**
2. Jacobi 在小 n **值**：每 sweep Θ(n³)（不是 n²），需要 **4~6 个 sweep**（block Jacobi，与 n 无关）/ **5.5~10.6 个 sweep**（n=16 双边 cyclic，随条件数变），但它**免掉三对角化 + 隐式 QR 的串行 bulge chase**，这正是小 n 的瓶颈。
3. 「n ≤ 64 的实测耗时表」**零散但存在**：NVIDIA V100 fp32 单矩阵（2019）、NVIDIA 论坛 Titan XP fp64（2021）、PyTorch RTX 4080 fp64 B=128（2026）、NeurIPS 2021 ms 级表（n≥128）。**没有一篇论文系统给出 n ≤ 64 的表。**
4. 闭式解**只到 3×3**（Eigen `computeDirect` 只支持 2×2/3×3，**没有 4×4**；Kopp 2008 的 Cardano 3×3 比 QL/Cuppen 快 2× 以上），n=4 的闭式在工业界**查不到**成功用法。
5. 串行步数/依赖链有文献：三对角 QR 总体 flops = **3b·n³**（b = 每个特征值的平均 bulge chase 数），Jacobi 一个 sweep 可拆成 **n−1 个 round、每 round n/2 个不相交 rotation**（Brent–Luk round-robin），O(n²) 处理器下 Jacobi 的时间是 **O(n·S)**（近线性时间）。
6. 最可靠 3 个来源：`https://github.com/pytorch/pytorch/issues/175585`（2026，实测 µs 表）、`https://escholarship.org/content/qt1xb5f86q/qt1xb5f86q.pdf`（2008，LAPACK 四种三对角算法实测比值 + 缓存分界）、`https://arxiv.org/abs/2506.03466`（2026，Jacobi sweep 数与 Θ(n³)/sweep 的严格表述）。
7. 最大不确定性：**NVIDIA GTC s9226 那张表的单位**（推断为 GFlop/s，但 n=32 的绝对值明显被固定开销主导），以及**所有公开数字都在 NVIDIA GPU 上，没有任何昇腾/达芬奇向量单元的对照数据**——即「Jacobi 在我们这种 64-lane 向量机上比 bulge-chase 快」这条推论**是原理性的、未被实测验证的**。

---

## §1 Q1 — 算法选择的实测证据（本任务最重要）

### 1.1 汇总判断（先给结论，再给证据）

| 结论 | 证据强度 | 主要来源 |
|---|---|---|
| GPU 上 **n < ~1024（fp32 单矩阵）Jacobi 优于 QR** | 强（官方 slide，有 n=32..8192 的完整列） | NVIDIA GTC S9226, 2019【原文已读】 |
| **Jacobi 赢的条件强烈依赖 batch**：fp64 要 batch > 15 且 n < 256 才划算；batch ≤ 15 时 PyTorch 回落到 `syevd` | 强（有 benchmark grid 的调优 PR） | PyTorch PR #162079, 2025【原文已读】 |
| 但 2026 年 cuSOLVER 换过实现后，**`XsyevBatched`（Jacobi 核）在 batch>1 时几乎全面最快** | 中（PR 描述 + 一张图，我没读到图里的数字） | PyTorch PR #175403, 2026【原文已读(文字)】 |
| CPU 上 **D&C 在所有 n 上都优于 QR/BI**，n<363（≈L3 缓存）时 DC 比 MRRR 快 2.2× | 强（8 平台 × 千级矩阵的统计表） | Demmel/Marques/Parlett/Vömel, 2008【原文已读】 |
| 存在「按缓存容量定义的 n 分界点」：n≈362 对应"双精度 n×n 特征向量矩阵装进 1MB L3" | 强（作者显式这么定义） | 同上【原文已读】 |
| **没有任何公开文献做 n≤128 上 D&C/QR/Jacobi/MRRR 四方同硬件实测对比** | —— | 见 §8 |

### 1.2 NVIDIA GTC S9226（2019）：唯一一张覆盖 n=32..8192 的官方对比表

来源：Lung-Sheng Chien, Samuel Rodriguez Bernabeu (NVIDIA), *S9226 Fast singular value decomposition on GPU*, GTC 2019, slide 5。
URL：<https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9226-fast-singular-value-decomposition-on-gpus-v2.pdf>
硬件：V100；CPU 对照 Intel i9-7900X @3.30GHz，MKL 2018.0.128 开 8 核。精度：**S = fp32**。下表**逐字抄自 slide 5**（"Review performance on square matrix"，标题句："The formula of flops is [..], same as SGEMM"）：

| n | cusolver SGESVD（QR 系） | cusolver SGESVDJ（Jacobi） | MKL SGESVD | SGEMM |
|---:|---:|---:|---:|---:|
| 32 | 0.04 | 0.12 | 0.11 | 1 |
| 64 | 0.13 | 0.45 | 0.12 | 7 |
| 128 | 0.48 | 1.63 | 1.16 | 74 |
| 256 | 1.31 | 4.84 | 2.80 | 558 |
| 512 | 5.22 | 13.56 | 10.26 | 2,828 |
| 1024 | 18.97 | 27.73 | 8.33 | 8,586 |
| 2048 | 63.15 | 40.90 | 19.80 | 12,514 |
| 4096 | 152.07 | 58.08 | 8.03 | 13,366 |
| 8192 | 264.11 | 49.19 | 5.52 | 13,956 |

slide 原文结论句（逐字）：**"Jacobi method (GESVDJ) is faster than QR iteration (GESVD) when matrix size is less than 1024"**。

> ⚠️ **单位说明（重要，别直接用绝对值）**：slide 没写单位列。由 n=8192 时 SGEMM=13956 ≈ V100 fp32 峰值 15.7 TFLOP/s 的 89%，可**推断**该列是 GFlop/s（有效算力）。若如此，n=32 时 SGESVD 的 0.04 GFlop/s 等价于约 0.8 ms —— 这在物理上明显不合理，说明 n≤64 那几行的绝对值被**固定开销**（workspace 分配 / host 同步）彻底主导。**结论：这张表只用来看"谁比谁快 + 交叉点在哪"，不要引用其 n≤64 的绝对数值。**

其他可引用事实（同一份 slide，逐字）：
- "GPU does not perform well on tall skinny QR factorization"
- "**GPU does not perform well on QR iteration for small matrix**" ← NVIDIA 自己在 2019 年就把「小矩阵上 QR 迭代在 GPU 表现差」写进 slide 的动机页。
- "The cost of DSYEVJ is independent of M"（对 tall-skinny 问题，eigensolver 的开销与行数 M 无关，随 M 增大被摊销到 3%）。

### 1.3 NVIDIA 官方论坛（2021）：n=256..4096 的 fp64 实测，且明说"Jacobi 就是给 32/64/128 用的"

来源：NVIDIA Developer Forums 帖 *Syevj performance*，发帖人 hamzafawzi，2021-05-20；跟帖人 **mnicely（NVIDIA 员工徽章）** 2021-05-20。
URL：<https://forums.developer.nvidia.com/t/syevj-performance/178522>
硬件：GeForce Titan XP，**double precision**，CUDA 11.0。发帖人表格（逐字，单位 GFlop/s = 2n³/time，syevj 只跑 **1 个 sweep**）：

| n | syevd | syevj（1 sweep） |
|---:|---:|---:|
| 256 | 1.74 | 7.13 |
| 512 | 6.06 | 17.87 |
| 1024 | 19.71 | 25.25 |
| 2048 | 49.09 | 39.11 |
| 4096 | 88.32 | 20.84 |

NVIDIA 员工（mnicely）回复**逐字**：
> "We believe this should be expected. The asymptotic complexity of Jacobi is much higher than the SYEVD. **This solver targets small matrices (orders of 32, 64, 128, etc), where it can deliver faster performance than SYEVD or QR. We used in the batched SYEVDJ for this reason.**"
> 以及："Also, in a future version of cuSOLVER, (D/Z)SYEVD performance has been improved slightly for N < 2048"

**这段是 Q1 最直接的"官方定性断言"**：NVIDIA 自己把 Jacobi 的目标区间定在 **n = 32 / 64 / 128**，且理由是"在这些尺寸上比 SYEVD 或 QR 快"。
注意其反面：**n=2048 时 syevj 掉到 syevd 的 0.8×**，与上表 1024 交叉点一致。

### 1.4 PyTorch 四年四份实测（2021 → 2026）：最接近"我们要的那张表"的东西

#### (a) PR #53040（2021-03-01，已 CLOSED）【原文已读】
URL：<https://github.com/pytorch/pytorch/pull/53040>
逐字：
> "I also compared cuSOLVER's `syevj` (Jacobi algorithm) vs `syevd` (QR based divide-and-conquer algorithm). Despite it is said that `syevj` is better than `syevd` for smaller matrices, **in my tests it is the case only for float32 dtype and matrix sizes 32x32 - 512x512**."
> "For batched inputs comparing a for loop of `syevd/syevj` calls to `syevjBatched` shows that **for batches of matrices up to 32x32 the batched routine is much better**."
> （同 PR 提到 `syevjBatched` 在 cuSOLVER 侧有 bug：偶发返回单位阵特征向量，cupy 同样复现。）

#### (b) issue #47953（2020-11 建，2021-06-29 更新）：PyTorch 的 dispatch 门限表【原文已读】
URL：<https://github.com/pytorch/pytorch/issues/47953>
逐字摘 dispatch 条件：
- `torch.svd`：**`if (m <= 32 && n <= 32 && b > 1 && ...) gesvdjBatched; else gesvdj;`**
- `torch.linalg.eigh`：`always` 走 cuSOLVER
- `torch.geqrf`：`if (n <= 256 && b >= max(2, n/16)) cublas_batched; else cusolver_looped`
> 这张表本身就是一份"**batch 大到一定程度就换批量核**"的工程共识证据：`n/16` 这个因子说明**batch 门限随 n 增长**。

#### (c) PR #162079（2025-09-03，CLOSED）：RTX 4090 上的完整 grid benchmark 推出的新门限【原文已读】
URL：<https://github.com/pytorch/pytorch/pull/162079>
逐字（新逻辑）：
> For `float32`: Use `syevj_batched` if: `batch > 15 && matrix_size < 512`, or `batch ≤ 15 && matrix_size < 100`. Otherwise fall back to `syevd` for batched, or use existing `syevj` heuristic in unbatched case.
> For `float64`: Use `syevj_batched` if `batch > 15 && matrix_size < 256`. Otherwise use syevd for batched. **Unbatched logic unchanged (default to `syevd`)**.
> "In the favorable regions, this heuristic improves performance by **more than 10×** compared to the previous default."
> "As seen in the plots, **the transition boundary is not linear and depends on batch size, matrix size, and dtype.**"

**这条直接回答了 Q1②③**：分界点不是 n 的单一阈值，而是 **(n, batch, dtype) 的三维曲面**；fp64 + 小 batch（正是我们的场景：batch 1~4）**PyTorch 连 Jacobi 都不选**，直接 default `syevd`。

#### (d) issue #175585（2026-02-23）+ PR #175403（2026-02-20）：反转【原文已读】
issue URL：<https://github.com/pytorch/pytorch/issues/175585>；PR URL：<https://github.com/pytorch/pytorch/pull/175403>
现象：`n=32 → 33` 时 batched eigh 从 **1.65 ms 跳到 137 ms（83× 悬崖）**，根因是 `n ≤ 32` 的旧门限（旧门限来自 §1.4(a) 的 2021 年结论）；2025-06 的 PR #155695 把底层调用换成了新的 `cusolverDnXsyevBatched`，但门限忘了改。
**修好之后（"fixed" 列）的完整实测表，RTX 4080 / CUDA 12.8 / WSL2 / fp64 / B=128 / 3 warmup+5 timed**【原文已读】：

| n | default (ms) | fixed (ms) | speedup | **折算 µs·matrix⁻¹（我的算术：fixed/128×1000）** |
|---:|---:|---:|---:|---:|
| 8 | 0.32 | 0.31 | 1.0× | 2.42 |
| 16 | 0.66 | 0.63 | 1.1× | **4.92** |
| 24 | 1.22 | 1.19 | 1.0× | 9.30 |
| 28 | 1.44 | 1.49 | 1.0× | 11.6 |
| 30 | 1.56 | 1.66 | 0.9× | 13.0 |
| 31 | 1.77 | 1.64 | 1.1× | 12.8 |
| 32 | 1.54 | 1.59 | 1.0× | 12.4 |
| 33 | **137.7** | 3.04 | **45×** | 23.8 |
| 34 | 145.8 | 2.63 | 55× | 20.5 |
| 40 | 160.9 | 3.19 | 50× | 24.9 |
| 48 | 180.6 | 3.47 | 52× | 27.1 |
| 56 | 204.4 | 4.12 | 50× | 32.2 |
| 64 | 241.4 | 4.67 | 52× | **36.5** |
| 80 | 387.9 | 10.5 | 37× | 82.0 |
| 96 | 458.0 | 12.9 | 36× | 100.8 |
| 128 | 605.1 | 18.9 | 32× | **147.7** |
| 256 | 714.2 | 68.3 | 10× | 533.6 |
| 400 | 1113.7 | 198.9 | 6× | 1553.9 |
| 512 | 1382.3 | 322.5 | 4× | 2519.5 |

**这是目前能找到的最好的"n ≤ 64 实测耗时表"**（虽然是消费级 GPU、fp64、batch=128）。
**对我们的直接对照（我的算术）**：n=16 时他们要 4.92 µs/矩阵，我们 **52.85 µs/矩阵** —— 差 **10.7×**；n=64 时 36.5 µs vs 我们 188 µs —— 差 **5.2×**。
其中相当一部分差距来自 **batch=128 的填充效应**（见 §5.5），不是算法本身。

PR #175403 逐字：
> "`linalg_eigh_cusolver_syevj_batched` seems to be the fastest for nearly all matrices. I took a closer look at the cases where it is outperformed by `linalg_eigh_cusolver_syevd` and it seems this is only **by 0.05 ms tops**."
> "Therefore I propose the solution of just dispatching to `linalg_eigh_cusolver_syevj_batched` unconditionally."（并顺手删掉了 `syevj` 路径）

> ⚠️ 注意这是 **batched 路径**（`batchCount > 1` 为主）。batch=1 的场景证据仍然指向 `syevd`（§1.4(c) 的 fp64 规则）。

### 1.5 CPU 侧 LAPACK 实测：QR / BI / D&C / MRRR 四种三对角求解器，8 平台 × 千级矩阵

来源：J. W. Demmel, O. A. Marques, B. N. Parlett, C. Vömel, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*, LBNL-62738 / SIAM J. Sci. Comput.（eScholarship 2008-05-29）。
URL：<https://escholarship.org/content/qt1xb5f86q/qt1xb5f86q.pdf>【原文已读】

**关键表 4.2（Opteron，按缓存划分 n；"Time Ratios" 是同一批矩阵上两算法耗时的比值）**：

| 指标 | n **< 363**（能装进 1MB L3）min / median / max | n **≥ 363** min / median / max |
|---|---|---|
| QR/MR | 0.57 / **1.3** / 4.5 | 2.6 / **38** / 190 |
| BI/MR | 0.75 / 1.3 / 4.8 | 0.74 / 5.8 / 300 |
| **DC/MR** | 0.34 / **0.46** / 1.6 | 0.18 / 2.0 / 12 |

原文逐字："in this section, we call a matrix small whenever its dimension is less than n = 362, **which marks the largest n for which an n-by-n double precision matrix (of eigenvectors) can fit in the Opteron's 1MB L3 cache**."

**这张表回答 Q1②（分界点随什么变）**：分界点 = **n 使得 n×n 双精度特征向量矩阵刚好装进最外层缓存**，即 n ≈ √(缓存字节数 / 8)。n<363 时 **DC 比 MRRR 快 2.2×（中位数）**、QR 与 MRRR 打平（1.3）——**CPU 上小 n 的最优是 D&C，不是 Jacobi、也不是 MRRR**。
（注意：这是 CPU + LAPACK 的结论，与我们 GPU/向量机的排序不可直接类比，见 §7。）

同文 Table 4.1（8 平台，n≥500 实用矩阵）的**运行时间随 n 的经验指数**（log-log 斜率）：

| 机器 | QR | BI | DC | MR |
|---|---|---|---|---|
| SP3 | 3.3 | 2.1 | 2.8 | 2.5 |
| SP5 | 3.0 | 2.6 | 2.5 | 2.3 |
| SUN | 3.8 | 2.0 | 2.6 | 2.4 |
| SGI | 3.5 | 3.2 | 2.7 | 2.3 |
| ITN2 | 3.0 | 2.4 | 2.5 | 2.3 |
| P4 | 3.0 | 2.6 | 2.5 | 2.4 |
| X1 | 2.4 | 2.0 | 1.9 | 2.2 |
| OPT | 2.9 | 2.9 | 2.5 | 2.2 |

**这张表是我们做"自检"的标尺**：任何真实实现的时间指数都应该在 **2.2~3.8** 之间。我们的实测（我的算术）：
n=16→64，时间 52.85→188 µs，4× 的 n 只带来 3.56× 的时间 ⇒ 经验指数 **log(3.56)/log(4) = 0.92**；
n=16→50（49.94→155 µs）⇒ 经验指数 **1.16**。
**远低于文献里任何算法的 2.2 下界 ⇒ 我们现在完全不在"算法复杂度"区间里，而在"固定开销 + 语句延迟"区间里。** 这条是 §5 与 §7 的出发点。

### 1.6 NeurIPS 2021：单个 Jacobi sweep vs 一次完整 syevd 的 ms 级实测（n=128..4096）

来源：Kovalev? 实际作者见原文；*Faster proximal algorithms for matrix optimization using Jacobi-based eigenvalue methods*, NeurIPS 2021。
URL：<https://proceedings.neurips.cc/paper/2021/file/5ef78f63ba22e7dfb2fa44613311b932-Paper.pdf>【原文已读 Table 1】
硬件：GPU（CuPy `linalg.eigh` / `linalg.svd` 为 default），**fp32**。

| n | default CPU (ms) | default GPU (ms) | **jacobi-1 sweep (ms)** |
|---:|---:|---:|---:|
| 128 | 2.18 | 5.91 | 0.83 |
| 256 | 6.86 | 12.72 | 1.43 |
| 512 | 26.24 | 31.78 | 3.29 |
| 1024 | 152.44 | 63.28 | 11.45 |
| 2048 | 1180.78 | 163.62 | 59.94 |
| 4096 | 8491.13 | 532.92 | 682.72 |

原文逐字："we note that for matrices of size ∼ 500, **one sweep of Jacobi is about 10x faster than the default methods**. However the default method becomes faster for matrices of size ≫ 2000."

**我的算术（把 1 sweep 折算成完整 Jacobi）**：若取 6 sweeps（§2 的证据），则 n=128 → 4.98 ms（vs default GPU 5.91）**略胜**；n=256 → 8.58（vs 12.72）**胜**；n=512 → 19.7（vs 31.78）**胜**；n=1024 → 68.7（vs 63.28）**负**。⇒ **交叉点落在 n ≈ 700~1000**，与 §1.2 的 "less than 1024" 完全一致。

另外两句直接可引的方法论（原文逐字）：
> "In practice, **the number of sweeps needed to diagonalize a matrix of size n ≲ 1000 is usually no more than 15**."
> "**Counting floating point operations only, the QR method is roughly equivalent to two sweeps of Jacobi** [GVL13, TBI97]."

> 第二句是 Q3 的核心关系式：**QR ≈ 2 个 Jacobi sweep 的 flop**。若 Jacobi 要 6 sweeps，则 Jacobi ≈ 3× QR。这解释了我们 §3 里"Jacobi flop 更多"的定量来源。

### 1.7 一个"三对角化 + Jacobi"混合路线（n=16..1024，3 块 NVIDIA GPU）

来源：<https://www.graphmath.com/la/jacobi/tridiagonal-jacobi.pdf>，无作者署名页、无期刊、无日期（推断 2025-2026）【原文已读，但**来源可信度低**，见 §8】
做法：`sytrd`（Householder 三对角化）+ "cleanup" + `syevj`，与"纯 Jacobi"比；fp64，**非 batch**，n=16..1024，3 块卡。
原文逐字结论：
> "For the 5 ordinary families the complete preprocessing pipeline, timed as tridiagonalization, cleanup, and Jacobi together, had lower mean runtime than standalone Jacobi **from n = 32 onward on both GeForce processors and from n = 128 on the A100**."
> "the runtime reduction ranged across the 3 processors from **7.5% to 10.0% at n = 128** and from **20.8% to 31.6% at n = 1024**."
> "Matrices with a clustered spectrum benefit most, with runtime reduction reaching **49%**."

**对我们的意义**：n=16 时**没有**混合收益（onset 是 n=32），所以 n=15/16 **不要**做三对角化-Jabobi 混合；n=50/64 理论上在收益区，但收益只有 ~5-10%，**性价比低于其他改动**。

---

## §2 Q2 — 小 n 的 Jacobi 到底值不值

### 2.1 典型要几个 sweep：Demmel & Veselić 1992 的原始表（含 n=16！）

来源：J. Demmel, K. Veselić, *Jacobi's Method is More Accurate than QR*, SIAM J. Matrix Anal. Appl. 13(4):1204–1245, 1992。我读的是 MTU 镜像的 PDF。
URL：<https://pages.mtu.edu/~struther/Courses/OLD/Other/Older/4610_09/ProjectPlans/Jacobi%20Stuff/JacobiAccuracyBeatsQR_Demmel_1992_SIAM_Mat_Anal_p1204_V13_N4.pdf>【原文已读 Table 2】

**TABLE 2 — Average number of sweeps for two-sided Jacobi (TsJ) and right-handed Jacobi with pivoting (RhJwP)**
（矩阵族由 `A`（条件数量级）与 `D`（对角扰动）刻画；下面摘 n=4/8/16/50 的行）

| A | D | n=4 TsJ / RhJwP | n=8 TsJ / RhJwP | **n=16 TsJ / RhJwP** | n=50 TsJ / RhJwP |
|---|---|---|---|---|---|
| 1e0 | 1e5 | 3.7 / 3.0 | 4.9 / 3.7 | **5.7 / 4.4** | 6.4 / 5.0 |
| 1e0 | 1e20 | 3.1 / 2.2 | 4.5 / 2.8 | **5.5 / 3.6** | 6.0 / 4.0 |
| 1e2 | 1e5 | 3.8 / 3.0 | 5.2 / 3.8 | **6.4 / 4.5** | 7.5 / 6.0 |
| 1e4 | 1e5 | 4.0 / 2.9 | 5.8 / 3.6 | **7.5 / 4.5** | 9.2 / 6.0 |
| 1e8 | 1e5 | 3.9 / 2.7 | 6.4 / 3.5 | **9.7 / 4.1** | 13.5 / 6.0 |
| 1e12 | 1e5 | 3.8 / 2.5 | 6.8 / 3.1 | **10.6 / 4.0** | 16.5 / 6.0 |
| 1e12 | 1e1(末行) | 2.8 / 1.6 | 5.2 / 2.0 | **8.7 / 2.7** | 15.2 / 3.0 |

原文逐字结论：
> "**RhJwP (right-handed Jacobi with pivoting) never takes more than six sweeps to converge for any matrix, whereas TsJ takes up to 16.5.**"
> "the number of sweeps increases with increasing dimension for both TsJ and RhJwP, but much more modestly for RhJwP (**from two to three up to six**) than for TsJ (from three to four up to fifteen)."

**可用的定量结论**：
- **n=16：双边 cyclic Jacobi 平均 5.5~10.6 sweeps（中位约 6）；带 pivot 的单边（RhJwP）只要 2.4~4.5 sweeps。**
- **n=50：TsJ 5.8~16.5；RhJwP 3.0~6.0。**
- sweep 数**随条件数增长**（对我们尤其重要：我们的测试矩阵条件数未知，若接近 1e4 量级则 n=16 需 7.5 sweeps）。

### 2.2 更近的、更"工程"的 sweep 数据：Demmel 2026 的 block Jacobi 表

来源：J. Demmel, H. Luo, R. Schneider, Y. Wang, *Minimizing the Arithmetic and Communication Complexity of Jacobi's Method for Eigenvalues and Singular Values: Part One — Serial Algorithms*, arXiv:2506.03466v2（v2 2026-04-18）。
URL：<https://arxiv.org/abs/2506.03466>（我读的是 HTML 版与 PDF 版）【原文已读 Table 3】

**Table 3 — block Jacobi 收敛所需 sweeps（随机对称 A=(G+Gᵀ)/2，收敛判据：max 非对角元 < 1e-7·max|A_ij|）**

| n \ (n/b) | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| 128 | 4 | 5 | 6 | 6 |
| 256 | 4 | 5 | 6 | 6 |
| 512 | 4 | 5 | 6 | 6 |
| 1024 | 4 | 5 | 6 | 6 |
| 2048 | 4 | 5 | 6 | 6 |

原文逐字："the number of sweeps required by block Jacobi **does not grow with the problem size n**. Again, this confirms empirically that our assumption of convergence in O(1) sweeps is realistic when the blocking strategy is fixed" 以及 "increasing the partition size n/b does result in an increase, albeit modest, in the number of sweeps required to reach convergence."

> ⚠️ 判据是 **1e-7 相对**，比我们的 **1e-4 相对**严格 1000 倍。我们的容差下 sweep 数只会更少。这条对我们有利，但原文没有在 1e-4 下的数字 ⇒ 不能直接引用为"我们 4 sweeps 够"。

### 2.3 每个 sweep 的运算是 n³ 还是 n²：**Θ(n³)**

来源同 §2.2【原文已读，逐字】：
> "we note that **one sweep through all the off-diagonal entries of A costs Θ(n³) flops**."
> "one execution of lines 6-8 does Θ(n) flops on 2n entries of A"
> "n(n−1)/2 rotations per sweep"

配套的 Table 2（"Approximate flop counts for the building blocks"，引自 [22, GVL]）：

| Operation | Flops | Source |
|---|---|---|
| AB, A∈R^{m×n}, B∈R^{n×p} | mp(2n−1) | [22, Ch 2.6.1] |
| **Full n×n eigendecomposition** | **(8/3)n³** | [22, Ch 5.3] |
| QRCP on A, m≥n | 2mn²−(2/3)n³ | [22, Ch 3.2.2] |
| LUPP on A, m≥n | mn²−(1/3)n³ | [22, Ch 2.3] |

**结论：Jacobi 每 sweep = Θ(n³)，与三对角 QR 的整轮迭代同阶**（因为 sweep 里有 n²/2 个 rotation，每个 Θ(n)）。所以 Jacobi 之所以在小 n 赢，**不是因为 flop 少，而是因为"n(n−1)/2 个 rotation 之间没有依赖"**。这就是 Q2③ 的答案：**免掉三对角化本身不值几个 flop，值的是免掉"n−1 个串行 Givens 的 bulge chase"**（§5.1）。

### 2.4 Jacobi 免掉三对角化，对 n=16 是不是净赚？（我的算术 + 文献常数）

**n=16 时两条路线的 total flops（我的算术）**：

| 路线 | 各项 | flops | 出处 |
|---|---|---|---|
| 三对角 QR（带向量） | 三对角化 4/3·n³ = 5,461；QR 迭代 3b·n³（b≈1.5~2 ⇒ 18,432~24,576）；回乘 4/3·n³ = 5,461 | **≈ 2.9×10⁴ ~ 3.5×10⁴** | 4/3 n³ 见 §3.1；3b n³ 见 §3.2 |
| 双边 Jacobi（带向量） | s sweep × Θ(n³)（常数未在原文给出；按"每 rotation 触及 4n 个 A 元素 + 2n 个 V 元素"自算，6n³~18n³/sweep） | **≈ 2.5×10⁵ ~ 1.1×10⁶**（s=6） | 常数是我的算术；s 见 §2.1 |

⇒ **n=16 时 Jacobi 的 flop 是 QR 的 7~30 倍。**
⇒ **若我们是 flop-bound，Jacobi 必输；只有在 latency-bound 时 Jacobi 才可能赢。**
这正是 §1.5 的经验指数 0.92 所指示的：我们现在**不是** flop-bound。
另一条独立佐证（原文逐字，§1.6）："Counting floating point operations only, the QR method is roughly equivalent to **two sweeps of Jacobi**" ⇒ Jacobi(6 sweeps) ≈ 3× QR 的 flop，与上表量级一致（我的表给 7~30×，因为我把 V 的回乘也算进 QR 了；两者的差别在于是否把"回乘 4/3n³"和"V 更新"计入 —— 这再次说明**常数引用必须写明口径**）。

### 2.5 "n ≤ 某阈值时 Jacobi 胜过 QR" 的实测断言清单（可引用）

| 断言 | 条件 | 来源 | 年份 |
|---|---|---|---|
| Jacobi 在 **n < 1024** 时比 QR 快（GPU, fp32, 单矩阵） | V100 | NVIDIA GTC S9226【原文已读】 | 2019 |
| Jacobi 的目标区间是 **n = 32 / 64 / 128** | cuSOLVER syevj | NVIDIA 论坛员工回复【原文已读】 | 2021 |
| **fp32 且 n = 32..512** 才优于 syevd；**fp64 不优** | cuSOLVER syevj vs syevd，单矩阵 | PyTorch PR #53040【原文已读】 | 2021 |
| **batch ≤ 32×32** 时 `syevjBatched` 远比 for-loop 好 | batched | PyTorch PR #53040【原文已读】 | 2021 |
| syevj_batched 选区：fp32 `batch>15 & n<512` 或 `batch≤15 & n<100`；**fp64 仅 `batch>15 & n<256`** | RTX 4090 | PyTorch PR #162079【原文已读】 | 2025 |
| `XsyevBatched` 在 batch>1 时几乎全面最快（max 落后 0.05ms） | RTX 4090? | PyTorch PR #175403【原文已读(文字)】 | 2026 |
| 一个 Jacobi sweep 在 n≈500 时比 default 快 10×；n≫2000 时 default 反超 | fp32 GPU | NeurIPS 2021【原文已读】 | 2021 |
| CPU 上小 n（n<363）最优是 **D&C**（DC/MR 中位 0.46），不是 Jacobi | Opteron + LAPACK | Demmel et al.【原文已读】 | 2008 |
| 纯 Jacobi vs sytrd+Jacobi：n=16 **无收益**，n≥32 起混合才略胜 7.5~10% | fp64 3 卡 | graphmath（**非同行评审**） | n.d. |

**共同规律**：**所有"Jacobi 胜"的实测都出现在 (a) 小 n **且** (b) 有 batch 或单矩阵在 GPU 上**。没有任何一条实测断言说 "fp64 + batch=1~4 + n≤64 时 Jacobi 胜 QR/D&C"。**

---

## §3 Q3 — 小 n 的最优操作数是多少

### 3.1 `4/3 n³`（Householder 三对角化）的准确出处

- **原始出处**：Golub & Van Loan, *Matrix Computations*, **p.459**（第 3/4 版）："This algorithm requires **4n³/3 flops** when symmetry is exploited in calculating the rank-2 update." —— 我通过二手确认（Math.StackExchange 提问逐字引用了这句）：
  <https://math.stackexchange.com/questions/4120035/why-does-householder-tridiagonalization-cost-4n3-3>【二手：引用句】
- **独立的、我已读原文的二次引用**：Demmel et al. 2008（§1.5）第 2.1 节提到三对角化是 O(n³) 但未给常数；Demmel 2026（§2.3）Table 2 给 **全 n×n 特征分解 = (8/3)n³**（引 [GVL Ch 5.3]）。【原文已读】
- 另一条常见的 LAPACK 口径（scicomp 上的问答，二手）：「所有 LAPACK 对称特征例程都基于一次三对角化，常引 `4/3 n³`」：
  <https://scicomp.stackexchange.com/questions/11827/flop-counts-for-lapack-symmetric-eigenvalue-routines-dsyev-dsyevd-dsyevx-and-d>【二手】

### 3.2 隐式 QL/QR 迭代的 `3b·n³`（这就是"~6n³"的准确形式）

**准确出处（我读到了原文）**：Demmel/Marques/Parlett/Vömel 2008，§2.1 逐字：
> "It consists of a bulge-chasing procedure that implicitly includes shifts and only uses plane rotations while preserving the tridiagonal form [28]. The plane rotations are accumulated to find the eigenvectors of T. **The overall complexity of the method is 3bn³ + O(n²), where b denotes the average number of bulge chases per eigenvalue**, see [6]."

⇒ **"~6n³" 的来源就是 `3b n³` 取 b = 2**（即"每个特征值平均 2 次 bulge chase"）。
**b 的实测/工程取值**：Van Zee et al.（Restructured QR，TOMS 2013 / LAWN 258）在建模时取 "the average number of Francis steps before deflation is taken as **f = 1.5**"（原文逐字），URL <https://www.cs.utexas.edu/~flame/pubs/RestructuredQRTOMS.pdf>【原文已读】。
⇒ **实际常数区间：b=1.5 ⇒ 4.5n³；b=2 ⇒ 6n³。**
（Dhillon 的博士论文 CSD-97-971 也被搜索摘要引为"2 QR iterations per eigenvalue"，但我**未读到原文正文**，仅列于 §8。URL <https://www2.eecs.berkeley.edu/Pubs/TechRpts/1997/Archive/CSD-97-971.pdf>【仅搜索摘要】）

### 3.3 Eigen 的官方口径：`9n³`

来源：Eigen `SelfAdjointEigenSolver` 文档（master/nightly）。URL <https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1SelfAdjointEigenSolver.html> 与源码 <https://raw.githubusercontent.com/eigenteam/eigen-git-mirror/master/Eigen/src/Eigenvalues/SelfAdjointEigenSolver.h>【原文已读】
逐字（`compute()` 文档）：
> "This function computes eigenvalues and eigenvectors of a given selfadjoint matrix using the **implicit symmetric QR algorithm with Wilkinson shift** … **The implementation is adapted to the algorithm by Golub and Van Loan** … the cost is **9n³** … **If `eigenvectors` is false, the computed eigenvalues are still stored … and the cost is `4n³/3`** …"

源码里可复核的实现细节（对 §5、§7 很有用）：
- `m_maxIterations = 30;` 且 `int maxIterations = m_maxIterations * n;`（注释逐字："limit number of iterations to 30*n, **copied from LAPACK**"）
- 迭代核心是 `tridiagonal_qr_step()`：一次 **bulge chase**，`for (k = start; k < end; ++k)`，每一步构造 `JacobiRotation rot = makeGivens(x, z)` 然后更新 `diag[k], diag[k+1], subdiag[k], subdiag[k+1]`，**`x = subdiag[k]` 把下一步绑在上一步上**（严格串行），并 `applyOnTheRight(k, k+1, rot)` 累乘到 Q。

### 3.4 各口径对照表（**引用时必须写明口径**）

| 口径 | 数值 | 含特征向量？ | 来源 |
|---|---|---|---|
| Householder 三对角化 | 4/3 n³ | —— | GVL p.459【二手引用句】 |
| 隐式三对角 QR 迭代 | **3b n³**（b≈1.5~2 ⇒ 4.5~6n³） | 是（rotations 累乘进 n×n Q） | Demmel 2008 §2.1【原文已读】 |
| 完整对称特征分解 | (8/3)n³ | 未说明 | Demmel 2026 Table 2（引 GVL Ch5.3）【原文已读】 |
| Eigen `compute()` | 9n³（不带向量 4/3 n³） | 是 / 否 | Eigen 文档【原文已读】 |
| QR ≈ 2 sweeps of Jacobi | 关系式 | —— | NeurIPS 2021（引 GVL13/TBI97）【原文已读】 |
| block/递归 Jacobi 单 sweep | Θ(n³)，常数原文未给 | —— | Demmel 2026【原文已读】 |

> 前四行彼此**不自洽**（(8/3) vs 9 vs 4/3+3b）。原因是 (8/3)n³ 大概率是"三对角化 4/3 + 三对角 QR 的 4/3"这种**不含回乘**的口径，而 9n³ 含回乘与 V 累乘。**本文档不裁决谁对，只标注口径。**

### 3.5 n=16 时总 flop ≈ 多少？（回答 Q3②）

用 §3.4 的口径（我的算术，n=16，n³=4096）：

| 阶段 | flops | 备注 |
|---|---|---|
| Householder 三对角化 | 5,461 | 4/3·4096 |
| 隐式 QL/QR（b=1.5 / 2.0） | 18,432 / 24,576 | 3b·n³ |
| 回乘（形成 V = Q·Q_Λ） | 5,461 | 4/3·n³ |
| **合计** | **≈ 2.9×10⁴（b=1.5）/ 3.5×10⁴（b=2）** | |

**与我们已知数字的对照（Q3②的答案）**：
- 我们实测 n=16 **实执行 830 条向量语句**，若每条是 64 lane ⇒ 共 **53,120 个 lane-op**。
- 而这 53,120 lane-op 需要承载 ~29k~35k 的真实 flop ⇒ **平均每条语句只有 ~35~42 flop 的有效功**。
- 反过来看：若要在 830 条语句里打满"64 lane × 每 lane 1 flop"，需要 **53,120 flop**，正好与我们估的 3.5 万 flop 同量级 —— **说明我们在"元素运算量"上并没有浪费多少，浪费的是"每条语句的 63.7 ns"**。
- **63.7 ns @ 1.75 GHz = 111.5 个时钟周期/语句**；官方模型 17.7 ns = **31 个时钟周期/语句**。
⇒ **Q3② 的结论：n=16 的总 flop 只有 ~3×10⁴ 量级，物理上 1 µs 都用不到；我们的 52.85 µs 里 98% 不是 flop。**

### 3.6 "n ≤ 64 时 flop 数与 cache 容量决定一切"——有论述，但结论相反

- **cache 决定论有明确文献**：Demmel et al. 2008 直接用"n×n 双精度特征向量矩阵能否装进 1MB L3"来定义 n=362 的"small"分界（§1.5，原文逐字）。⇒ **cache 容量确实是"小 n"的定义来源。**
- **但"flop 决定一切"在这批文献里的结论是"小 n 时 flop 不再是决定因素"**：
  - Demmel 2008 原文（逐字）："**MR always does fewer flops than QR and BI** … MR does up to 66x fewer flops than DC …" 但紧接着 "**MR does the fewest flops but at higher cost.**"（§4 讨论）⇒ 少 flop 反而是慢的，因为变成 scalar（"if there is little deflation, most of the flops are scalar and not run fast"）。
  - 同文还给出 "performing Givens rotations, with just **1.5 flops per memory reference**" —— **小 n 时是 memory-reference-bound，不是 flop-bound。**
⇒ **Q3③ 的回答：有论述，且论述正好支持我们的处境——n ≤ 64 时决定性能的是「缓存/内存引用比 + 串行步数」，flop 数只是次要量。**

---

## §4 Q4 — 专门针对小矩阵的库/内核

### 4.1 cuSOLVER：三个 batched/小矩阵 API，各自的门限

来源：NVIDIA cuSOLVER 13.4 文档，<https://docs.nvidia.com/cuda/cusolver/index.html>【原文已读（我抓 HTML 后剥标签逐段核对）】

| API | 算法 | 文档里显式写出的尺寸限制 |
|---|---|---|
| `cusolverDn<t>syevj` | Jacobi（单矩阵） | 无显式 n 上限；`cusolverDnXsyevjGetSweeps` / `GetResidual` **不支持** `syevjBatched` |
| `cusolverDn<t>syevjBatched` | Jacobi（批量） | **当前 13.4 文档未写 n 上限**（只要求"all matrices are of the same size n、连续打包"）。历史版本（CUDA 9~11）曾限定 n≤32，但**我在当前文档里找不到这条**⇒ 不引用。 |
| `cusolverDn<t>gesvdjBatched` | Jacobi SVD（批量） | **逐字："It requires that all matrices are of the same size m,n no greater than 32"** |
| `cusolverDnXsyevBatched` | Jacobi EVD（新批量 API） | 文档只出现在目录，我未取到正文；功能上 PyTorch issue #175585 称其"works efficiently for **all** matrix sizes"【第三方描述】 |

> **对我们最有用的一条**：`gesvdjBatched` 的 **≤32** 是 cuSOLVER **Jacob i 批量路径的历史设计点**；`syevjBatched`（EVD 版）当前无 n 上限，但 §1.4(a) 的 2021 年实测说它只在 **≤32×32** 的 batch 里"much better"。

### 4.2 工业界的实际选择（可复核的源码/PR）

| 项目 | 现状 | 来源 |
|---|---|---|
| PyTorch（2021） | `svd`：`m<=32 && n<=32 && b>1` → `gesvdjBatched`（Jacobi） | issue #47953【原文已读】 |
| PyTorch（2025 提议） | `eigh`：fp32 `batch>15 & n<512` / `batch≤15 & n<100`；fp64 `batch>15 & n<256` | PR #162079【原文已读】 |
| PyTorch（2026 main，当前） | `eigh` 在非 ROCm 分支**无条件**走 `linalg_eigh_cusolver_syevj_batched`（我逐行读了 `linalg_eigh_cusolver()` 的分支） | `aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp`【原文已读】 |
| ROCm | 默认 `syevd`（批量 RoCBackend），Jacobi 只在 `ROCSOLVER_SYEVD_BATCHED_ENABLED` 且有 batch 时 | 同上【原文已读】 |
| MAGMA 2.10.0（2026-02-23） | **新增 `magma_<T>gesvj_batched`（Jacobi 批量 SVD）**；**没有 batched 对称 eigh** | <https://github.com/icl-utk-edu/magma/blob/master/ReleaseNotes>【原文已读】；另 <https://icl.utk.edu/magma/downloads/> |

### 4.3 Eigen：**只有 2×2 / 3×3 闭式，没有 4×4**（用户的假设需要更正）

来源：Eigen 源码 + 文档【原文已读】
- 文档（`computeDirect`）："Computes eigendecomposition of given matrix using a **closed-form algorithm**. … **Currently only 2x2 and 3x3 matrices for which the sizes are known at compile time are supported** (e.g., Matrix3d). This method is **usually significantly faster than the QR iterative algorithm** but it might also be **less accurate**. It is also worth noting that for 3x3 matrices it involves trigonometric operations, which are not necessarily faster than a traditional QR algorithm."
  URL：<https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1SelfAdjointEigenSolver.html>
- 源码里的 `computeDirect` 模板特化只到 `Size == 3`，并对 3×3 给出最坏相对误差：**double = 1e-8，float = 1e-3**（源码注释逐字，引 "Kopp, 2008"）。
- **`compute()` 本身不会自动派发到 `computeDirect`** —— 我看到 `compute()` 无条件走 `tridiagonalize()` + `tridiagonal_qr_step()` 循环。⇒ 所谓"Eigen 对 ≤4×4 用闭式、以上用迭代"的说法**不成立**：① 上限是 3 不是 4；② 需要用户**显式**调 `computeDirect`。

### 4.4 3×3 闭式解的工业级参考实现：Kopp 2008

来源：J. Kopp, *Efficient numerical diagonalization of hermitian 3×3 matrices*, Int. J. Mod. Phys. C **19** (2008) 523–548；arXiv:physics/0610206v3。【摘要已读（逐字下引）】
URL：<https://arxiv.org/abs/physics/0610206>
逐字摘要：
> "We consider optimized implementations of the **Jacobi, QL, and Cuppen** algorithms and compare them with an **analytical method relying on Cardano's formula** for the eigenvalues and on vector cross products for the eigenvectors. **Jacobi is the most accurate, but also the slowest method**, while QL and Cuppen are good general purpose algorithms. **The analytical algorithm outperforms the others by more than a factor of 2, but becomes inaccurate or may even fail completely if the matrix entries differ greatly in magnitude.** This can mostly be circumvented by using a **hybrid method, which falls back to QL** if conditions are such that the analytical calculation might become too inaccurate."
> 代码（C/Fortran）可从 <http://www.mpi-hd.mpg.de/~globes/3x3/> 下载。

⇒ **Q4①的答案：闭式解在 n=2/3 已被工业界正式采用（且是唯一"被证明快 >2×"的），n=4 没有。** 而且 Kopp 的结论里还有一条对我们极重要（同样是**在 n=3** 的尺度上）：**Jacobi 最准但最慢，QL/Cuppen 是通用选择，Cardano 闭式快 2× 但数值脆弱。**

### 4.5 `syevjBatched` 的实测吞吐（回答 Q4②）

- **NVIDIA 官方（GTC 2019 S9226）**：对 N=32、M 从 1e3 到 1e6 的 tall-skinny 问题，"**The cost of DSYEVJ is independent of M**, so it decreases as M increases … **The cost of DSYEVJ shrinks to 3%** because of inhouse batched design"（逐字）。同一 slide 有 M=16384、batchSize=32、N=32 的一行 `DSYEVJ = 0.0562 sec`（列名 DSYEVJ，我理解为该阶段总时长；**列口径未在 slide 里完全说清，慎用**）。
- **PyTorch issue #175585** 的 fp64 / B=128 全表见 §1.4(d) —— 这是目前最干净的"每矩阵 µs"数据：**n=16 → 4.92 µs、n=32 → 12.4 µs、n=64 → 36.5 µs、n=128 → 147.7 µs**（我的算术由 fixed ms / 128 折算）。
- **NVIDIA 论坛**：fp64、单矩阵、syevj 只跑 1 sweep 时 n=256 达 **7.13 GFlop/s**（vs syevd 1.74）—— 但这是 1 sweep，不能当完整 EVD 用（§1.3）。

### 4.6 开源的"small dense symmetric eigh 专用内核"（可读源码）

我找到的**可读源码**清单（按可用性排序）：

| 名称 | 语言/目标 | 是不是"n≤64 专用" | 可读性 |
|---|---|---|---|
| **Eigen** `SelfAdjointEigenSolver.h` | C++ 模板 | 是（2×2/3×3 闭式 + 通用 QR） | ★★★★★ 单文件、注释讲清每步 |
| **Kopp 3×3**（`gsl_eigen`/`3x3` 库） | C / Fortran | 是（n=3 专用） | ★★★★ 论文 + 代码 |
| **MAGMA** `gesvj_batched` | CUDA | 只做 **SVD**，不是 eigh | ★★★ |
| **trnsolver**（2026, Apache-2.0） | AWS NKI / Trainium | 是（batch Jacobi sweep + Brent–Luk 轮转表 `trnsolver/_brent_luk.py`） | ★★★★ 代码在 <https://github.com/trnsci/trnsolver>，博客逐段给了 kernel 源码【原文已读】 |
| **cuSOLVER** `syevjBatched` / `XsyevBatched` | CUDA | 是（n≤32 的批量） | ✗ 闭源 |
| LAPACK `dsteqr` / `dstedc` | Fortran | 否（通用） | ★★★★ 但无批量/无向量化 |

> **没有**找到任何"面向达芬奇/昇腾向量单元的 small dense symmetric eigh 内核"（详见 §8）。trnsolver 是唯一一个"针对非 NVIDIA 加速器、以 dispatch/串行深度为第一性原理重新选算法"的公开实现，它的论证结构与我们的处境最像。

---

## §5 Q5 — 延迟最优而非 flop 最优（新颖角度）

### 5.1 三对角 QL/QR 每步的数据依赖链有多长？

**结构（来源：LAPACK 2008 §2.1 + Eigen 源码逐行）**【原文已读】：

1. 一次 **bulge chase**（Francis step）= 从 `k=start` 到 `k=end` 共 **end−start 步**，每步：
   - 由 `(x, z)` 算一个 Givens `rot`（`makeGivens`）；
   - 更新 `diag[k], diag[k+1], subdiag[k], subdiag[k+1]`；
   - **`x = subdiag[k]`；`z = −rot.s()·subdiag[k+1]`** ← 下一步的输入完全依赖上一步的输出；
   - 把 `rot` 累乘到 Q（`q.applyOnTheRight(k, k+1, rot)`）。
   ⇒ **一次 bulge chase 在 (n−1) 长的链上完全串行**，链上每步内部的并行度只有"更新 4 个标量 + 2 列向量（长度 n）"。
2. 每个特征值平均需要 **b 次** bulge chase（b ≈ 1.5~2，见 §3.2/3.3），共 n 个特征值。
   ⇒ **总串行步数 ≈ b·n·(n−1) ≈ 1.5n² ~ 2n²**。

**对我们数字的代入（我的算术，n=16）**：b·n² = 1.5×256 ~ 2×256 = **384~512 次串行 rotation**。
我们实测 **830 条向量语句** ⇒ **约 1.6~2.2 条语句/rotation**。这与"34% 是纯标量、标量 QL 占 15.5 µs"的观测**完全吻合**：每次 rotation 需要 1 条标量语句（算 c/s、更新 diag/subdiag）+ 1 条向量语句（更新 Q 的两列）。
⇒ **n=16 的时间下限被"384~512 次串行 rotation × 每次 ≥1 条标量语句"锁死。** 这就是为什么"补标量语句"和"减少 rotation 次数"是两个独立的杠杆。

**n=64 的对照**（同一模型）：2·64² = 8192 次 rotation ⇒ 按 n=16 的"每 rotation 2 条语句"外推应是 1.6 万条语句 × 63.7ns = **1.05 ms**，而我们实测 **188 µs**（5.6× 更少）。
⇒ **说明 n=64 时我们的实现把某些 rotation 合并/向量化进了同一条语句（64 lane 铺满），而 n=16 时没有（16 lane 只用 1/4）。** 这条推论直接指向 §7 的最优建议：**n≤16 时应把 lane 铺满（batch × 2 路 pair 打包）。**

### 5.2 "最小化串行步数"的 eigh 文献：**有，而且有一条干净的近线性时间结果**

| 结果 | 串行深度 / 时间 | 处理器数 | 来源 |
|---|---|---|---|
| Brent & Luk 1985：正方形阵列上的 Jacobi | **时间 O(n·S)**，S = sweep 数，通常 S < 10，猜想 S = O(log n) ⇒ **O(n log n)** | **O(n²)**，最近邻通信 | R. P. Brent, F. T. Luk, *The solution of singular-value and symmetric eigenvalue problems on multiprocessor arrays*, SIAM J. Sci. Stat. Comput. **6**(1985) 69–84。摘要逐字我已读：<https://maths-people.anu.edu.au/~brent/pub/pub084.html>【原文已读(摘要)】 |
| Brent & Luk 1985b：线性阵列（SVD） | O(m·n·S) | O(n) | 同上 |
| 同期 systolic "almost linear-time" 方案 | 题目即"almost linear-time" | O(n²) | Cornell eCommons, 1982, <https://hdl.handle.net/1813/6364>【仅搜索摘要】 |
| Zhou/Brent/Kahn 1995：one-sided Jacobi 的并行环序（可在每个 sweep 内排序列范数，加快收敛） | 未给深度公式 | 环 | <https://maths-people.anu.edu.au/~brent/pub/pub155.html>【原文已读(摘要)】 |
| Sobczyk 2024/2025：Hermitian 特征问题的确定性复杂度 | O(n^ω log n + n² polylog) | —— | arXiv:2410.21550 (ICALP 2025)【摘要已读】 |
| Demmel 2026：block/递归 Jacobi 的通信复杂度下界 | Ω(n⁴/M²) 段（串行）、算术 Θ(n³)/sweep | —— | arXiv:2506.03466【原文已读】 |

⇒ **Q5②的答案：有。最干净的是一条 1985 年的结论——用 O(n²) 个处理器，Jacobi 型 eigh 的时间是 O(n·S)，即在 S=O(log n) 时是近线性时间；而三对角 QR 的深度是 Ω(n²) 级的串行 rotation 链。这是"延迟最优"与"flop 最优"分家的经典依据。**

### 5.3 Jacobi 的并行深度：一个 sweep = (n−1) 个 round，每 round (n/2) 个独立 rotation

- **NeurIPS 2021 原文逐字**（§1.6 同一篇，我读到的正文）：
  > "instead of eliminating a single off-diagonal entry at each iteration, **one can eliminate in parallel ⌊n/2⌋ off-diagonal entries that correspond to distinct rows/columns** … **A single sweep can then be performed in n − 1 steps** where at each step k = 1,…,n−1 one chooses indices (i₁[k],j₁[k]),…,(i_m[k],j_m[k]) that are pairwise distinct … For more details … [GVL13, Section 8.5]."
- **trnsolver 博客（2026-04-14）**把同一件事写成工程语言（逐字）：
  > "**In a batched Jacobi sweep, n/2 rotations on disjoint pairs commute; they can apply in parallel.** A single sweep round maps to one NKI kernel call that rotates n/2 pairs at strided positions."
  > "The **Brent–Luk round-robin schedule** fixes the pairing for each of the n-1 rounds per sweep; those permutations are pure combinatorics — int64 tables computed once on the host and reused forever."
  URL：<https://trnsci.dev/blog/trnsolver-jacobi-for-trainium--when-the-hardware-inverts-the-algorithm-choice/>【博客，未同行评审】

⇒ **n=16 时一个 Jacobi sweep 的深度 = 15 个 round；每 round 8 个 rotation，每个 rotation 更新 16 个元素的两行两列 ⇒ 8×2×16 = 256 个元素 / 64 lane = 4 条向量语句 + 角度计算 1 条 ⇒ 约 5~7 条语句/round。**
⇒ **6 sweeps ⇒ 90 rounds ⇒ 450~630 条语句**（我的算术）。对比现在的 **830 条**，理论收益 **1.3~1.8×**，而且**这 90 个 round 之间是"同构的"**（同样的语句序列、只变化 index 表），意味着**可以跨 round 流水、可以在同一批 lane 里塞 4 个 batch 成员**（见 §5.5）。

### 5.4 Householder-QR 的串行性 vs Jacobi 的数据并行性：一段直接的工程论证

来源：trnsolver 博客（2026-04-14），非 NVIDIA 硬件（AWS Trainium），**无硬件性能数字，只有仿真正确性**。【博客，未同行评审】
逐字节选（这是与我们 Q5 命题完全同构的论证，值得引用但要标注来源性质）：
> "Householder-QR for a symmetric matrix is inherently **serial**: each reflector v_k is computed from A's state after v_{k−1} has been applied. The scalar quantities — the Householder norm, β = 2/(vᵀv), γ for the rank-2 update — are tiny values that feed back into big tensor operations."
> "Jacobi's sweep round, by contrast, is **data-parallel at the granularity of a single kernel call**. Compute all n/2 rotation angles from D's current state in one pass. Apply all n/2 rotations in a second kernel call."
> "The 128-partition tile doesn't care about rank-1 vs rank-2 FLOP arithmetic. It cares about **dispatch granularity**."

同博客给的量化教训（可作我们的对照）：他们最初做"一次调用一个 Givens"的 kernel，在真机上**每次调用都触发重编译**（一次测试跑出 **303 个 NEFF 编译 workdir** 后中止）；改成"一次调用处理 n/2 个 pair"才可行。他们最终 **per-sweep 的 kernel dispatch 数是 3**（D 行、D 列、V 列）。

> ⚠️ **这条对我们的直接映射**：我们从 **830 条语句**里扣掉"纯标量 34%"之后，剩下的向量语句如果都是"短向量 + 每次都要同步/取数"，那与 trnsolver 踩的坑同构。**判据应该是"每条语句吃满 64 lane"而不是"语句总数"**。

### 5.5 batch 1~4 能否填充依赖链的空隙？—— 能，而且是目前最便宜的一招

**证据 1（PyTorch issue #175585，B=128 的每矩阵时间 vs 单矩阵）**【原文已读 + 我的算术】：
- 同一张表里 n=16、B=128：4.92 µs/矩阵。
- 而 NVIDIA 论坛（§1.3）n=256、单矩阵、fp64：syevj 1 sweep 只有 7.13 GFlop/s ⇒ 折算 **2·256³/7.13e9 = 4.7 ms**（我的算术）；同尺寸 B=128 的 PyTorch 数据是 **533 µs/矩阵**（§1.4(d)）。**⇒ batch 化带来约 9× 的每矩阵收益（跨平台对比，只作量级参考）。**

**证据 2（UTK 的 tiny-matrix 批量研究，P100）**【原文已读】**：**
> "…occupancy at size 16 …" / "the register file (e.g., **64KB on the P100 GPU** vs. a …)" / "if we target nFTB = 4, the 32 TBs will be able to factorize 128 matrices per multiprocessor instead of 32"
来源：A. Abdelfattah et al., *Batched one-sided factorizations of tiny matrices using GPUs: Challenges and countermeasures*, J. Comput. Science **26**(2018) 226–236。URL <https://icl.utk.edu/files/publications/2018/icl-utk-1057-2018.pdf>
⇒ 核心论点：**tiny matrix 的批量性能由"每 SM 能同时驻留多少个 matrix"决定**，而驻留数又由寄存器/shared memory 决定 —— 这就是"用独立工作填依赖链"的硬件机制。

**证据 3（PyTorch 的 dispatch 门限本身就是"batch 要够大"的经验律）**：`geqrf` 用 `n <= 256 && b >= max(2, n/16)`（§1.4b），`eigh` 用 `batch > 15`（§1.4c）。⇒ **业界把"batch 门限"当一等公民。**

**对我们的判断（我的算术）**：
- 我们的 batch 只有 **1~4**，远低于 PyTorch 的 15。**单靠 batch 填不满依赖链。**
- 但 **Jacobi 还有第二个维度可以填：一个 round 内 n/2 个不相交 rotation。** n=16 时 n/2 = 8，**8 pairs × 4 batch = 32 个独立 rotation，每个 16 元素 ⇒ 512 个元素 = 8 条 64-lane 语句**（而不是 4 batch × 5~7 = 20~28 条）。⇒ **batch 与 pair 两个维度相乘，才能把 64 lane 铺满。**
- 这正是 Jacobi 相对 bulge chase 的**结构性优势**：bulge chase 的并行维度只有"一条 rotation 内的 n 个元素"（n=16 时只用 16/64 lane = 25%），而 Jacobi 有 **(pair × batch) 两个正交维度**。

---

## §6 总表：算法 × n 范围 × 实测耗时 × 来源

> 口径：只列**原文里真实出现过的数字**。"—"= 原文无该格数字。所有耗时单位已标注。

| # | 算法 | n 范围 | 实测耗时（原文数字） | 硬件/精度/batch | 来源 | 年份 | 读法 |
|---|---|---|---|---|---|---|---|
| 1 | cuSOLVER `SGESVDJ`（Jacobi） | 32 / 64 / 128 / 256 / 512 / 1024 / 2048 / 4096 / 8192 | 0.12 / 0.45 / 1.63 / 4.84 / 13.56 / 27.73 / 40.90 / 58.08 / 49.19（**单位疑为 GFlop/s**） | V100, fp32, 单矩阵 | NVIDIA GTC S9226 slide 5 | 2019 | 【原文已读】 |
| 2 | cuSOLVER `SGESVD`（QR） | 同上 | 0.04 / 0.13 / 0.48 / 1.31 / 5.22 / 18.97 / 63.15 / 152.07 / 264.11 | 同上 | 同上 | 2019 | 【原文已读】 |
| 3 | MKL `SGESVD`（CPU） | 同上 | 0.11 / 0.12 / 1.16 / 2.80 / 10.26 / 8.33 / 19.80 / 8.03 / 5.52 | i9-7900X 8 核 | 同上 | 2019 | 【原文已读】 |
| 4 | cuSOLVER `syevd` | 256 / 512 / 1024 / 2048 / 4096 | 1.74 / 6.06 / 19.71 / 49.09 / 88.32（GFlop/s） | Titan XP, fp64, 单矩阵 | NVIDIA 论坛 | 2021 | 【原文已读】 |
| 5 | cuSOLVER `syevj`（**1 sweep**） | 同上 | 7.13 / 17.87 / 25.25 / 39.11 / 20.84（GFlop/s） | 同上 | 同上 | 2021 | 【原文已读】 |
| 6 | CuPy `eigh`（default = syevd） | 128 / 256 / 512 / 1024 / 2048 / 4096 | 5.91 / 12.72 / 31.78 / 63.28 / 163.62 / 532.92 **ms** | GPU, fp32 | NeurIPS 2021 Table 1 | 2021 | 【原文已读】 |
| 7 | Jacobi **1 sweep** | 同上 | 0.83 / 1.43 / 3.29 / 11.45 / 59.94 / 682.72 **ms** | 同上 | 同上 | 2021 | 【原文已读】 |
| 8 | NumPy `eigh`（CPU default） | 同上 | 2.18 / 6.86 / 26.24 / 152.44 / 1180.78 / 8491.13 **ms** | CPU, fp32 | 同上 | 2021 | 【原文已读】 |
| 9 | **`cusolverDnXsyevBatched`（Jacobi 批量）** | **8 / 16 / 24 / 32 / 33 / 48 / 64 / 96 / 128 / 256 / 512** | **0.31 / 0.63 / 1.19 / 1.59 / 3.04 / 3.47 / 4.67 / 12.9 / 18.9 / 68.3 / 322.5 ms**（B=128）⇒ **2.42 / 4.92 / 9.30 / 12.4 / 23.8 / 27.1 / 36.5 / 100.8 / 147.7 / 533.6 / 2519.5 µs·matrix⁻¹**（我的折算） | RTX 4080, **fp64**, B=128 | PyTorch issue #175585 | 2026 | 【原文已读】+算术 |
| 10 | 同上（修复前 default，含 n≤32 门限） | 33 / 64 / 128 / 256 / 512 | 137.7 / 241.4 / 605.1 / 714.2 / 1382.3 ms | 同上 | 同上 | 2026 | 【原文已读】 |
| 11 | LAPACK `STEV`（QR）/ `STEVD`（D&C）/ `STEVR`（MRRR）/ `STEVX`（BI） | n<363 与 n≥363 两档 | 见 §1.5 的 **QR/MR、BI/MR、DC/MR 三组比值**（Opteron 中位 1.3 / 1.3 / **0.46** vs 38 / 5.8 / 2.0） | 8 平台 CPU, fp64 | Demmel/Marques/Parlett/Vömel | 2008 | 【原文已读】 |
| 12 | Eigen `computeDirect`（闭式） | 2, 3 | —（文档只给"significantly faster"定性） | CPU | Eigen 文档 | — | 【原文已读】 |
| 13 | Kopp 3×3：Cardano / QL / Cuppen / Jacobi | 3 | —（摘要只给"analytical 快 >2×"，"Jacobi 最慢"） | CPU | Kopp, IJMPC 19 | 2008 | 【摘要已读】 |
| 14 | 纯 Jacobi vs `sytrd`+Jacobi | 16 / 32 / 128 / 1024 | n=16 **无收益**；n≤128 收益 7.5~10%；n=1024 收益 20.8~31.6%；聚簇谱最高 49% | 2×GeForce + A100, fp64, 单矩阵 | graphmath（**非同行评审**） | n.d. | 【原文已读·来源弱】 |
| 15 | block Jacobi 的 sweep 数 | n=128..2048, n/b=4/8/16/32 | **4 / 5 / 6 / 6** sweeps（与 n 无关） | CPU | Demmel arXiv:2506.03466 Table 3 | 2026 | 【原文已读】 |
| 16 | 双边 cyclic Jacobi 的 sweep 数 | **n=16** | **5.5 ~ 10.6**（随条件数）；RhJwP **2.4~4.5** | —— | Demmel & Veselić Table 2 | 1992 | 【原文已读】 |
| 17 | Jacobi 并行时间（O(n²) 处理器） | —— | **O(n·S)**，S<10 典型，猜想 S=O(log n) | 抽象模型 | Brent & Luk, SIAM 6:69-84 | 1985 | 【原文已读(摘要)】 |
| 18 | **我们（Ascend 910B, fp32, batch 1~4）** | **15 / 16 / 50 / 64** | **49.94 / 52.85 / 155 / 188 µs**（tbest 29.86 / 30.90 / 108.88 / 143.82） | 40 AIV @1.75GHz | 项目内测量 | 2026 | 【项目数据】 |
| 19 | 发射地板（空 kernel） | —— | **5.5~6.0 µs** | 同上 | 项目内测量 | 2026 | 【项目数据】 |

---

## §7 我们对 n=15 / 16 / 50 / 64 的选型建议

> 前提重申（数据自洽性检查，我的算术）：我们的时间经验指数只有 **0.92（16→64）/ 1.16（16→50）**，远低于文献里任何算法的 **2.2~3.8**（§1.5 Table 4.1）。**所以我们处在"固定开销 + 语句延迟"区，不在"算法复杂度"区。** 这意味着：
> - **任何 O(n³) → O(n²) 的算法换血，在 n≤64 上都不会自动兑现**；
> - 能兑现的是**「串行语句数」和「每条语句的延迟/铺满率」**两个量。

### 7.1 n=15 / n=16（占 91% 分数里的绝大部分；单点提速 1.656× 即可 +9.55 分）

**建议：把主路径从「Householder 三对角化 + 标量 QL/QR bulge chase」改成「双边 cyclic Jacobi（Brent–Luk round-robin 轮转表）+ lane 打包」。优先级如下：**

| 优先级 | 动作 | 依据 | 预期 |
|---|---|---|---|
| **P0** | **把 batch（1~4）与 round 内的 8 个不相交 pair 一起铺进 64 lane**（8 pairs × 4 batch × 16 元素 = 512 元素 = 8 条满载语句/round） | §5.3 的深度结构 + §5.5；bulge chase **没有**这个第二维度（只有 n=16 元 = 25% 铺满） | 这是唯一能同时降"语句数"和"每语句延迟"的动作 |
| **P1** | 用 **Brent–Luk 轮转表**把 6 个 sweep 展开成 **90 个同构 round**，round 之间无数据依赖（只有 index 表不同）⇒ 可流水、可批量 | §5.3（n−1 round/sweep）、§5.2（Brent&Luk O(n·S)） | 语句结构同构 ⇒ 消除 now-34% 的纯标量分支 |
| **P2** | 收敛判据放宽到**我们的容差**（|Δλ|≤1e-4+1e-4|λ|，full residual ≤1e-4‖A‖_F）⇒ **4~6 sweeps 甚至更少** | §2.1 n=16 需 5.5~10.6 sweeps 是 **1e-7 级**判据下的；§2.2 的 4~6 sweeps 是 1e-7 相对判据下的 | 容差放宽 1000× 后 sweep 数只会更少（**原文无 1e-4 下的实测数字，需我们自己测**） |
| **P3** | **不要**做"三对角化 + Jacobi"混合 | §1.7：onset 是 n=32，n=16 无收益 | 省下 4/3n³ = 5,461 flop 与一整套串行 Householder |
| **P4** | 不要引入闭式解 | 闭式只到 3×3（§4.3/4.4），我们是 15/16 | —— |

**为什么"照着 NVIDIA 的结论选 Jacobi"在我们这里是**有风险**的**：
- 所有"Jacobi 胜"的实测都是 **batch ≥ 32 或 ≥ 128** 的 GPU 场景（§1.4/§1.5/§2.5）；
- **fp64 + batch ≤ 15 时 PyTorch 明确退回 `syevd`**（§1.4c）。我们是 fp32 但 batch 只有 1~4。
- 所以正确表述是：**"Jacobi 在小 n 之所以赢，靠的是「无依赖的 rotation 集合」这个并行维度和「同构 kernel、无标量分支」这个 dispatch 优势；当 batch 不足以铺满 lane、且容差很松、且 n³ 只有 3×10⁴ flop 时，它必须靠『语句数减半 + 铺满率翻倍』来兑现，而不是靠 flop。"**

**量化目标（我的算术，用你们的 63.7 ns/语句）**：
- 现状 830 语句 × 63.7 ns = 52.9 µs ✓（与 52.85 自洽）。
- tbest 30.90 µs ⇒ 需 **≤485 条语句**（同延迟）或 **≤830 条 @37 ns**。
- 地板 5.5~6.0 µs ⇒ 需 **≤90 条语句**（同延迟）。
- Jacobi 路线估算：**90 round × 5~7 语句 = 450~630 条**（不含收敛检查）⇒ **正好落在 tbest 附近**；若把 batch 与 pair 两个维度叠满、每 round 降到 3~4 条语句 ⇒ **270~360 条 ⇒ 17~23 µs**。
⇒ **n=16 上 Jacobi 的理论上限 ≈ 15~25 µs，是有希望打进 tbest 的。但要真正逼近发射地板（5.5 µs），必须让每条语句的延迟从 63.7 ns 降到 ~20 ns 量级——那是另一个战役（§7.4）。**

### 7.2 n=50 / n=64（只占 9% 分数）

**建议：维持"D&C"，但要补齐 D&C 的三段结构。与已知的"n=50/64 走 D&C"结论一致，且这次有更强证据支持：**

| 证据 | 结论 |
|---|---|
| LAPACK 2008（CPU, 8 平台）：**DC 在 n<363 时比 MRRR 快 2.2×（中位），且 n 越大优势越明显（DC/MR 中位从 0.46 涨到 2.0）** | 三对角求解器层面 **D&C 是小 n 最优** |
| PyTorch 2025：**fp64 `batch > 15 && n < 256` 才选 Jacobi，否则 default `syevd` = D&C**；我们是 batch 1~4 ⇒ 落在 `syevd` 区 | 工业界 dispatch 也选 D&C |
| §2.4：n=64 时 Jacobi 的 flop 是 QR 的 7~30 倍，而并行维度（32 pair × batch 1~4 = 32~128）虽比 n=16 好，但仍受 batch 限制 | Jacobi 不值 |
| §1.7：sytrd+Jacobi 混合在 n=64 只省 7.5~10% | 不值得为它改架构 |

**但要注意一个反例信号**：我们的 n=64 实测 188 µs ≈ n=16 的 3.56 倍，经验指数 0.92 —— **说明当前 n=64 的实现也不是 flop-bound**（若真是 4/3n³+3bn³ 主导，指数应在 3 附近）。n=64 的 188 µs 里同样塞满了固定开销。**所以 n=50/64 的收益更可能来自"减少串行段落 + 提高 64 lane 铺满率"，而不是换算法。**
（n=64 时 `A` 的 64 列正好 = 64 lane，**bulge chase 的每次 rotation 更新 Q 的两列 = 2 条满载语句**，这解释了为什么 n=64 的相对开销比 n=16 低：n=16 时两条语句只用 16/64 lane。）

**n=64 具体建议**：
1. 三对角化用 **Householder 的 block/compact WY 形式**（4/3n³ = 349k flop，全部是 GEMM 形），让 64-lane 满载；
2. 三对角求解用 **D&C**（少串行：深度 O(log n) = 6 层 merge；而 QR 是 ~2n²=8192 次串行 rotation）；
3. 回乘/形成 V 用一次 n×n 上三角乘（4/3n³），不要逐 rotation 累乘。
4. **不要**用 Jacobi（batch 太小）。

### 7.3 与"n=50/64 走 D&C"既有结论的对照

- **一致**：文献在 CPU 侧（LAPACK 2008）和 GPU 侧 dispatch（PyTorch fp64 小 batch）**都指向 D&C 而非 Jacobi**，所以既有结论有独立支持。
- **需要修正的一点**：D&C 的"省"主要在**特征值相**（O(n²) 的 secular equation + 更少的串行步），**不含三对角化与回乘**（这两段仍是 8/3 n³，占 flop 的大头）。所以如果我们的瓶颈在"三对角化 + 回乘的 lane 未铺满"，**换 D&C 换不来收益**。
- **另一处需要警惕的**：既有文档提到 "n=64 的 λ 相 = 17 趟 Sturm 占 45%"（引自 `LIT_BATCHED_SMALL_EIG.md` 的转录）。**17 趟 Sturm 就是 17 次串行扫描** —— 这与 §5.1 的"串行深度决定一切"完全一致：**D&C 的 merge 深度只有 log2(64)=6，而 17 趟 Sturm 是 17 次串行 ⇒ 只这一项就能带来 ~3× 的深度缩减。**

### 7.4 不管选哪个算法都要做的两件事（**优先级高于算法换血**）

1. **消灭 34% 的纯标量语句**（标量 QL 占 15.5 µs / n=16）。文献侧的依据：Eigen 的 `tridiagonal_qr_step` 每步只需 **1 个 Givens 的 4 个标量**（`rot.c(), rot.s()` 与 `diag/subdiag`），但**这 4 个标量必须从向量寄存器搬到标量寄存器再搬回**——这就是 111 cycles/语句的来源。Jacobi 的结构可以让**角度计算也向量化**（8 个 2×2 块的角度一次算完），这正是 §5.3 的"同构"优势。
2. **把"每语句 63.7 ns (111 cycles)"压向官方 17.7 ns (31 cycles)**。830 语句 × 17.7 ns = **14.7 µs** —— **单这一个改动就相当于 3.6× 提速，比任何算法换血都值**。这条不在文献里，是我们自己的数字给出的结论。

---

## §8 未证实 / 查不到清单（**绝不编造**）

| # | 想查但查不到的 | 我做了什么 | 状态 |
|---|---|---|---|
| A | **n ≤ 128 区间上 QR / D&C / Jacobi / MRRR 四者的「同硬件、同 batch」实测对比表** | exa/tavily/multi_search 多轮 + arXiv/领域库检索；命中：NVIDIA slide（只有 QR vs Jacobi，无 MRRR，单矩阵）、NeurIPS 2021（只有 1-sweep vs default）、LAPACK 2008（只有三对角层，无 Jacobi）、PyTorch（只有 cuSOLVER 三种实现） | **不存在**。任何"四方对比"的说法都是拼接 |
| B | **n=16 在容差 1e-4 下 Jacobi 需要几个 sweep** | 只找到 1e-7 判据下的 4~6 sweeps（Demmel 2026 Table 3）与 1992 年的 5.5~10.6（Demmel&Veselić） | **原文无数字**。必须我们自己测 |
| C | **NVIDIA GTC S9226 表格的单位** | slide 只写 "The formula of flops is [..], same as SGEMM"，无单位列 | **不确定（推断 GFlop/s）**。只用趋势，不引绝对值 |
| D | **`syevjBatched` 在 cuSOLVER 里是否仍有 n ≤ 32 限制** | 逐段读了 cuSOLVER 13.4 的 `syevj`/`syevjBatched`/`gesvdjBatched` 文档正文 | **当前文档只有 `gesvdjBatched` 写了 "no greater than 32"，`syevjBatched` 没写**。历史限制无法从当前文档证实 ⇒ 不引用 |
| E | **`cusolverDnXsyevBatched` 的行为与限制** | 只抓到目录条目，正文未取到；仅从 PyTorch issue #175585 的第三方描述得知"works efficiently for all matrix sizes" | **原文未读到** ⇒ 标为第三方描述 |
| F | **闭式解在 n=4 上的工业用法** | 检索 "closed form eigenvalue 4x4 … stability"；只命中 math.stackexchange / scicomp 上"Ferrari 解法只在部分符号组合下数值稳定"的讨论 | **查不到工业用法**。Eigen 只到 3×3（源码已读）；Kopp 只做 3×3 |
| G | **graphmath.com 那篇"tridiagonal-jacobi"的作者/出处/评审状态** | PDF 无作者页、无期刊、无 DOI、无日期 | **来源可信度低**。只当"有人这么试过并且 n=16 无收益"的弱信号 |
| H | **Brent & Luk 1985 正文（含具体常数与阵列尺寸）** | `rpb084a.pdf` 只有 35KB 且 `pdftotext` 只出 4KB（扫描/图版）；`rpb084i.pdf`（1.5MB 正文）未下载 | **只读到摘要**（已逐字引用）。正文表格未读 |
| I | **any 达芬奇 / 昇腾 向量单元上的 small-n eigh 实测或内核** | exa/tavily/domain_search + GitHub 检索（`batched small eigenvalue kernel` 等）**零命中** | **完全查不到**。我们的全部推论都是跨架构外推 |
| J | **Dhillon 博士论文里"每特征值 2 次 QR iteration"的原文** | 只从搜索摘要看到 "3n² divisions, with the assumption that 2 QR iterations are needed per eigenvalue" | **仅搜索摘要**，未读原文正文 |
| K | **NeurIPS 2021 作者名单** | 我读了 PDF 正文与 Table 1，但检索输出里没抓作者行 | **论文作者未核实**（URL 与表格数字已核实） |
| L | **"Eigen 对 4×4 以内用闭式"这一说法的出处** | 逐行读了 `SelfAdjointEigenSolver.h` | **该说法是错的**：只支持 2×2/3×3，且需显式调 `computeDirect` |
| M | **n=50 的实测表（任何硬件）** | 无。所有公开表都是 2 的幂（8/16/24/32/48/64/128…）或 32/64/128 | **原文无数字** |
| N | **n=15 的实测表** | 无（同上） | **原文无数字** |

---

## §9 我读过原文的完整来源清单（可复核）

| # | 来源 | URL | 年份 | 类型 | 我读到的部分 |
|---|---|---|---|---|---|
| 1 | Chien & Rodriguez Bernabeu (NVIDIA), *S9226 Fast SVD on GPU*, GTC | <https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9226-fast-singular-value-decomposition-on-gpus-v2.pdf> | 2019 | 官方 slide | 全文（pdftotext，slide 5 表格逐字） |
| 2 | NVIDIA Dev Forums, *Syevj performance* | <https://forums.developer.nvidia.com/t/syevj-performance/178522> | 2021 | 官方论坛 | 全帖 |
| 3 | cuSOLVER 13.4 docs | <https://docs.nvidia.com/cuda/cusolver/index.html> | 2026 | 官方文档 | `syevj`/`syevjBatched`/`gesvdjBatched` 正文逐段 |
| 4 | PyTorch PR #53040 | <https://github.com/pytorch/pytorch/pull/53040> | 2021 | PR | 全文 |
| 5 | PyTorch PR #162079 | <https://github.com/pytorch/pytorch/pull/162079> | 2025 | PR | 全文 |
| 6 | PyTorch issue #175585 | <https://github.com/pytorch/pytorch/issues/175585> | 2026 | issue | 全文（含完整 bench 表） |
| 7 | PyTorch PR #175403 | <https://github.com/pytorch/pytorch/pull/175403> | 2026 | PR | 全文（文字部分；两张图未读） |
| 8 | PyTorch issue #47953 | <https://github.com/pytorch/pytorch/issues/47953> | 2020/21 | issue | 全文（dispatch 表） |
| 9 | PyTorch `BatchLinearAlgebraLib.cpp` | <https://raw.githubusercontent.com/pytorch/pytorch/main/aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp> | 2026 | 源码 | `linalg_eigh_cusolver` 分支逐行 |
| 10 | Demmel, Marques, Parlett, Vömel, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers* | <https://escholarship.org/content/qt1xb5f86q/qt1xb5f86q.pdf> | 2008 | 期刊/报告 | Table 2.1、Table 4.1、§4.2 表、§2.1 的 3b·n³ |
| 11 | Demmel, Luo, Schneider, Wang, *Minimizing the Arithmetic and Communication Complexity of Jacobi's Method … Part One* | <https://arxiv.org/abs/2506.03466> | 2026(v2) | arXiv | Table 2、Table 3、§2 的 Θ(n³)/sweep |
| 12 | Demmel & Veselić, *Jacobi's Method is More Accurate than QR* | <https://pages.mtu.edu/~struther/Courses/OLD/Other/Older/4610_09/ProjectPlans/Jacobi%20Stuff/JacobiAccuracyBeatsQR_Demmel_1992_SIAM_Mat_Anal_p1204_V13_N4.pdf> | 1992 | 期刊 | TABLE 2 全部 n=4/8/16/50 行 |
| 13 | NeurIPS 2021, *Faster proximal algorithms … using Jacobi-based eigenvalue methods* | <https://proceedings.neurips.cc/paper/2021/file/5ef78f63ba22e7dfb2fa44613311b932-Paper.pdf> | 2021 | 会议 | Table 1、§3 的并行化段、"QR ≈ 2 sweeps" |
| 14 | Van Zee et al., *Restructuring the Tridiagonal and Bidiagonal QR Algorithms for Performance* | <https://www.cs.utexas.edu/~flame/pubs/RestructuredQRTOMS.pdf> | 2012/13 | TOMS | §9 讨论、f=1.5 的取值、1.5 flop/memop |
| 15 | Eigen `SelfAdjointEigenSolver` 源码 | <https://raw.githubusercontent.com/eigenteam/eigen-git-mirror/master/Eigen/src/Eigenvalues/SelfAdjointEigenSolver.h> | — | 源码 | `compute()`、`computeDirect` 注释、`tridiagonal_qr_step` |
| 16 | Eigen 文档 | <https://libeigen.gitlab.io/eigen/docs-master/classEigen_1_1SelfAdjointEigenSolver.html> | — | 文档 | `computeDirect` 条目 |
| 17 | Kopp, *Efficient numerical diagonalization of hermitian 3×3 matrices* | <https://arxiv.org/abs/physics/0610206> | 2008 | 期刊 | 摘要 |
| 18 | Brent & Luk 1985（含摘要） | <https://maths-people.anu.edu.au/~brent/pub/pub084.html> | 1985 | 期刊 | 摘要 + 书目 |
| 19 | Zhou, Brent, Kahn 1995 | <https://maths-people.anu.edu.au/~brent/pub/pub155.html> | 1995 | 会议 | 摘要 |
| 20 | Abdelfattah et al., *Batched one-sided factorizations of tiny matrices using GPUs* | <https://icl.utk.edu/files/publications/2018/icl-utk-1057-2018.pdf> | 2018 | 期刊 | 相关段落（register file / occupancy） |
| 21 | MAGMA ReleaseNotes 2.10.0 | <https://github.com/icl-utk-edu/magma/blob/master/ReleaseNotes> | 2026 | 开源仓库 | `gesvj_batched` 条目 |
| 22 | trnsci, *trnsolver: Jacobi for Trainium* | <https://trnsci.dev/blog/trnsolver-jacobi-for-trainium--when-the-hardware-inverts-the-algorithm-choice/> | 2026 | 博客 | 全文（**无硬件性能数字**） |
| 23 | graphmath, *tridiagonal-jacobi* | <https://www.graphmath.com/la/jacobi/tridiagonal-jacobi.pdf> | n.d. | 非同行评审 | 全文（**来源弱**） |
| 24 | Sobczyk, *Deterministic complexity analysis of Hermitian eigenproblems* | <https://arxiv.org/abs/2410.21550> | 2024/25 | arXiv/ICALP | 摘要 |
| 25 | GVL p.459 "4n³/3" 的引用句 | <https://math.stackexchange.com/questions/4120035/why-does-householder-tridiagonalization-cost-4n3-3> | — | 二手 | 引用句 |
| 26 | scicomp: LAPACK 特征例程 flop counts | <https://scicomp.stackexchange.com/questions/11827/flop-counts-for-lapack-symmetric-eigenvalue-routines-dsyev-dsyevd-dsyevx-and-d> | — | 二手 | 条目 |

---

### 一句话给决策者的映射

> **n=15/16：Jacobi（Brent–Luk 轮转 + batch×pair 双维铺 lane）是唯一有文献支撑的换算法方向，理论语句数 450~630（现 830），配合"铺满 lane + 消灭标量"有望进 20 µs 以内；n=50/64：维持 D&C，但要砍掉 17 趟 Sturm 这类串行段，而不是换算法；两者的共同第一优先级是「把 63.7 ns/语句 压回 17.7 ns/语句」，这一项单独就有 3.6×。**
