# W571y · 批量小矩阵 `eigh` 的「固定/串行开销」在公开文献里叫什么、怎么被消掉 —— 网络文献检索

> **检索性质文档**。唯一可写目录 `D:\cann2026\ref\research\`；`work\` 只读；**kernel 源未改一行、未提交**。
> 检索/访问日期：**2026-11-04**（下文每条 URL 的最后访问日期均为该日；个别转引已标明）。
> 对象：910B 上 fp32 `eigh`，`n ∈ [15,64]`、`batch ∈ {1,3,4}` 的**固定/串行项 `A`**。
> 我方拟合 `[模型]`（两点法）：`A = 111.3`、`s = 0.00264/op`；同格冠军 `A′ = 58.4`、`s′ = 0.00313/op`。
> 派生的两个无量纲量，本文全篇只用它们：**`A/A′ = 111.3/58.4 = 1.906`**、**`s/s′ = 0.00264/0.00313 = 0.843`**。

**单位纪律（本文严格执行）**
- 我方一切时间量只用「拍 / cycle」或「榜面原始时间单位」；**本文不对我方数据做任何 ms/µs/ns 表述**。
- 外部文献/仓库/工单的**绝对时间数字**一律只出现在标 `【源原始单位】` 的引块或表格里，**仅作存证与源内相对比较**，不与我方榜面单位换算。
- 需要跨源比较时只给**无量纲比值/倍数**。凡把外部数字折算成拍，一律标 `[推导]` 并只给量级。
- 证据标签：`[实测]`（本项或有原始文件）/ `[推导]`（由 `file:line`、源码原文或已实测数据代数推得）/ `[模型]`（依赖拟合或假设）/ `[查不到]`（本轮拿不到原文/无公开数据）。来源类型另标 `[官方]`/`[论文]`/`[代码]`/`[博客]`/`[论坛]`。
- **两条硬禁（任务书给的，本文全篇执行）**：① 不把「库的 dispatch 门」当「算法分界」；② 不把 GPU 数字搬到 `batch = 1` 的 Ascend 语境。

---

## §0 七行摘要

1. **`A` 的成因在文献里 = 有假设、无定论**：公开文献给了**七个机制名**（launch overhead / wave quantization & tail effect / pipeline fill-drain / block barrier / workspace init / register spilling / warp-level batched），但**没有任何一篇给出「小 `n` 批量 `eigh` 的 `t = A + s·ops` 分解」**，更没有一条实测的 `A(n, batch)` 标度 `[查不到]`。能确证的只有各机制的**方向性标度**（§2 表）。
2. **最可能消掉 `A` 的技术族 = 「每矩阵 1 个执行单元 + 不用 block barrier」**（cuSOLVER 批量 Jacobi / MAGMA 批量 / CUB warp 原语是同一族）。**但我方 `nSub = 1` 已经是这一族**（1 核 1 矩阵），所以这一族**对我们没有新杠杆**——除非我们在 `n = 50/64` 上实际用了 `3~4` 核/矩阵（`[实测]` per 任务书），那文献支持的动作就是**退回 1 核/矩阵**，这正是 `blockDim = min(batch, …)` 的方向。
3. **它减的是指令数还是 `A`：分两种**。warp shuffle / 并行 pivot / 批量 API **减的是指令条数与前扫同步对数（`D` 项）**；**唯一能减 `A` 的机制是「去掉跨核 barrier / 去掉 per-call 的 workspace & launch 串行」**。⇒ 若 `A` 随协作核数走，那它就不是「launch 常量」，而是「协作代价」。
4. **判决（`n = 32`）**：**`syevjBatched` 的 `n ≤ 32` 在现行官方手册里不存在**——手册只对 **`gesvdjBatched`（SVD）** 写 `≤ 32`，`syevjBatched` 的条目**没有上界**；A100 上 `n = 8…512` 实测 `78/78` 全部 `SUCCESS`、精度连续无 `32→33` 断点 ⇒ **`n = 32` 是 PyTorch 的一行 dispatch（已被上游删掉），不是算法分界**（`[官方]`+`[代码]`+`[实测]*`，*第三方实测）。
5. **判决（三对角 `>90%`）**：数字**逐字属实**（`[论文]` 摘要)，但它说的是 **H100 大 `n` + 2-stage 三对角化**；**小 `n`（`< 100`）上既无反例也无正例** `[查不到]`。反证方向只有一条硬的：**NVIDIA 在 `n ≤ 32` 直接改用 Jacobi 批量，根本不做三对角化** ⇒ 「小 `n` 三对角化是不是主项」在工业实践里被绕开了。而我方 `[实测]` `197` 对全在三对角化相是**自洽的**（§6）。
6. **`[查不到]`（本轮确认的三条真空）**：① 非 GPU（DSP/VLIW/NPU）**显式 `set_flag`/`wait_flag` 对的公开拍数**——一条都没有；② **block barrier 的延迟拍数**（官方只给吞吐：`16 ops/clock`）；③ **小 `n` `eigh` per-call 固定开销的同行评审级实测**——只有仓库/论坛级数据（A100 上逐矩阵 `syevd` 循环 vs 批量 API 差 **188×**，§7）。
7. **给父 agent 的一句话**：**`A` 不是 launch 常量，它有 `n` 标度**（`A(n)` 从 `n≤16` 到 `n≥50` 长 `2.36×`，指数 `0.62`，与 `c ∝ n^0.66` 同阶 ⇒ `A` 与 `c` 是同一类「每矩阵串行工作」而非两类东西）。所以「砍 `A`」在文献里对应的唯一动作是**减少每矩阵的协作核数、消掉每步的跨核 barrier**，**不是**换批量库、也不是换 Jacobi（§3、§4、§8）。

---

## §1 Q1 —— 「批量小矩阵 EVD」这一族算法的标准做法

### 1.1 `cuSOLVER`：三个入口、一条 `n` 边界、且这条边界**不是**算法边界

| 入口 | 家族 | 手册里的 `n` 上界 | 何时进 CUDA | 证据 |
|---|---|---|---|---|
| `cusolverDn<t>syevjBatched()` | 批量 **Jacobi** | **手册条目没有上界**（只有「同尺寸、连续存放」） | 早已有（CUDA 9 起） | `[官方]` 转引 12.8.1 锚点 §9-③；`[代码]` §9-⑥ 逐字比对 |
| `cusolverDn<t>gesvdjBatched()` | 批量 **Jacobi SVD** | **`m, n ≤ 32`**（逐字：「It requires that all matrices are of the same size m,n no greater than 32」） | 早已有 | `[官方]` §9-③；NVIDIA 自己的 slide 也写 `SVDJ (n<=32, m<=32)` `[官方]` §9-⑤ |
| `cusolverDnXsyevBatched()` | 批量 **分治（D&C）**，64-bit 新 API | 无 | **CUDA 12.6.2 / cuSOLVER 11.7.1 起**（slide 写「SYEV (added in CUDA Toolkit 12.6U2)」） | `[官方]` §9-⑤；`[代码]` §9-⑥ |

> ### ⚠️⚠️ **这一条必须写死：`n = 32` 是 `SVD` 批量 Jacobi 的手册边界，不是 `syev` 批量 Jacobi 的。**
> **出处（逐字）**：`syevjBatched`：「It requires that all matrices are of the same size n and are packed in contiguous way」——**没有 `no greater than 32`**；
> `gesvdjBatched`：「…of the same size **m,n no greater than 32**…」——**有**。同措辞在 CUDA 11.0 存档亦然（`[代码]` §9-⑥ 引 12.8.1 存档两处锚点）。
> **实测反证**：在 A100 上对 `n = 8, 16, 32, 33, 48, 64, 96, 128, 256, 512`、F64 与 C64、三个不同 `libcusolver.so.11` 版本，`78/78` 全部 `SUCCESS` 且 `info == 0`，`max|Δλ|/max|λ|` 从 `4e-15`（`n=8`）到 `1.4e-12`（`n=512`），**在 `32→33` 处没有断点**（`[实测]`* 第三方工单，§9-⑥）。
> ⇒ **`n = 32` 只出现在两处：`SVD` 的手册 + PyTorch 的一行 `if (n <= 32)`。后者被上游 PR #175403 删除注释、issue #175585 作者原话「probably outdated matrix size gate」，实测 `n=33` 掉 `~83×`（`[代码]` §9-⑦⑧）。**

**关于「batch 维放在哪（线程/寄存器/共享内存）」——`[查不到]` 官方任何说明。** 本轮能拿到的是**结构性证据**，全部指向「batch 维 = 最外层、完全独立、无跨矩阵同步」：

| 证据 | 原文/事实 | 推论 |
|---|---|---|
| 收敛记账**不跨矩阵** | `cusolverDnXsyevjGetSweeps()` / `…GetResidual()` 手册逐字：「This function reports … of `syevj` or `sgvj`. **It does not support `syevjBatched`**」`[官方]` §9-① | 批量调用**不暴露**每矩阵的 sweep 数/残差 ⇒ 库内部对所有矩阵施加**同一** tolerance/sweep 策略，**没有跨矩阵协调回路** |
| 排序开关**只对批量版**有效 | `cusolverDnXsyevjSetSortEig()`：「This function only works for `syevjBatched`」`[官方]` §9-① | 「排不排序」是**批量版特有**的收尾步骤（每矩阵内部排，与 batch 无关） |
| 每矩阵独立 `info` | 批量 API 的 `infoArray` 长度 `= batchSize`（`potrfBatched` 条目逐字给出该模式）`[官方]` §9-② | batch 轴 = 每元素一条独立执行路径 |
| ROCm 同族 | `rocsolver_<t>syevj_batched` 返回**每矩阵**的 `n_sweeps` / `residual` 数组 `[官方]` §9-⑫ | 同结论：每矩阵独立判定收敛，无全局 barrier |
| 逐矩阵时间随 batch 单调下降 | A100、`n=16`：批量 `2048` 个 → 每矩阵 `0.44/2048`；逐矩阵 `syevd` 循环 → 每矩阵 `343/2048`（源单位见表 §7.1）| batch 轴映射到**并列执行单元**，多一个矩阵几乎不加固定开销 |

> **一个 `[推导]`（不是结论）**：`n ≤ 32` ↔ warp 的 `32` lanes 天然对齐，「1 warp 1 矩阵、每线程持一列」是对该族的合理实现猜测；**唯一间接支持是 NVIDIA 内部路径切换点正好落在 `32`**——A100 上 `syevjBatched` 在 `32→33` **慢 `3.0×`**（源单位 §7.1 表，`15.2/1024` vs `1.72/1024` 归一后 `[推导]`），说明**内部分块是按 `32` 切的**。但这仍是「实现的 tiling」，**不是**「`n>32` 不能做 Jacobi 批量」——同一实测里 `n=64` 的批量 Jacobi 仍比逐矩阵 `syevd` 快 `24~1100×` `[实测]`*。

### 1.2 `MAGMA`：**没有批量对称 EVD**（任务书前提需更正）

| 检查 | 做法 | 结果 |
|---|---|---|
| `src/` 下 `*syev*` 文件 | GitHub API 列目录 | **只有** `dsyevd.cpp` / `dsyevd_gpu.cpp` / `dsyevd_m.cpp` / `dsyevdx.cpp` / `dsyevdx_gpu.cpp` / `dsyevdx_m.cpp`；**无 `dsyev_batched.cpp`** `[代码]` §9-⑩ |
| 批量族全表 | GitHub API 列 `src/*batch*` | `gbtrf/gbtrs/geqrf(+expert/panel)/gerbt/gesv(+nopiv/rbt)/**gesvj**/**gesvj_qr**/getf2/getrf(+nopiv/vbatched/panel)/getri_outofplace/getrs/larfb_gemm/larft/posv/potf2/potrf(+panel/vbatched)/potrs/unmqr` ⇒ **批量族 = LU / QR / Cholesky / 三角解 / SVD(J)（`gesvj`），没有 `syev`/`heev`** `[代码]` §9-⑩ |
| 头文件 | `include/magma_batched.h` 全文 | 只有 pivinfo/ipiv/指针位移等辅助函数；`[代码]` §9-⑪ |
| 佐证 | PyTorch 删除 MAGMA 路径的 commit 正文：「both cuSolver and hipSolver support syevd/syevj, so just removed MAGMA path entirely… **MAGMA just calls LAPACK on sizes up to 12**」`[代码]` §9-⑨ | MAGMA 的 `eigh` 在小 `n` 上是**回落到 LAPACK**（CPU）的 |

> ### ⇒ **结论：`magma_dsyev_batched` 在 MAGMA master（2.x）里不存在。** 因此「MAGMA 批量 EVD 的 batch 维放哪」这个问题**无对象** `[查不到]`（不是查不到，是目标不存在）。MAGMA 的批量设计经验（1 CTA/矩阵 vs 1 thread/矩阵）只在 **LU/Cholesky/QR/SVD** 上有材料（§4.2 用到）。
> 若要引 MAGMA 的批量设计原则，可用其批量 LU/求逆论文（`[论文]` ICL-UTK-1366-2017 / `magma pubs 61-main.pdf`，§9-⑭）——**本轮只取到摘要片段，未读正文**，故不进结论，只进 §8。

### 1.3 「标准做法」的一句话总结（可引用的部分）

> **NVIDIA 自己的框架（SC24 BoF slide 逐字）**：
> 「Batched APIs **throughput optimized** / Non-Batched APIs **latency optimized**」`[官方]` §9-⑤
>
> ⇒ **批量 API 的设计目的是「吞吐」，不是「降低单次调用的固定开销」。** 它把 `batch` 变成**并列维度**（一个 launch 吃掉整个 batch），从而**摊薄** per-call 开销；它**不承诺**降低**单个矩阵**内部的任何固定/串行项。
> ⇒ 对我们（`batch = 1` 时无 batch 可摊、`batch = 3/4` 时 batch 已经并列）**这条直译是：批量 API 家族给不了 `A`**。
> ⚠️ **口径警告（别被任务书那句话误导）**：任务书给的「`batch = 1` 的格（`c1/c4/c7/c10`）与 `batch = 3/4` 的格拟合出的 `A` 同量级」**不能**与本文的 `A = 111.3 vs 19.74 = 5.64×` 直接对照——`111.3` 是从**四格 `c2/c5/c8/c11`**（`n=50/64`、`B=3/4`）两点法得的，`19.74` 是**八小格**（`n=15/16`）带内拟合，**两者口径不同、`B` 与 `n` 混杂**。这个混杂是本文 §2.3 检验② 与 §8-⑦ 的核心保留。

---

## §2 Q2 —— 「固定开销」的文献名、标度预测，与我方 `A` 的三项对照检验

### 2.1 七个机制名（文献里的叫法）与它们的**方向性标度**

设 `k` = 每个矩阵的协作核数（我方 `n≤16` 时 `k=1`，`n=50` 时 `k=3`，`n=64` 时 `k=4`，`n=200` 时 `k=40`），`B` = batch，`p` = 每矩阵内的同步步数（我方 `p ∝ n`）。

| # | 机制（文献名） | 出处 | 预测 `A` 随 `B` | 预测 `A` 随 `n`（或 `k`） | 能否解释 `111.3`（`B=3/4`）vs `19.74`（`B=1, n≤16`） |
|---|---|---|---|---|---|
| ① | **kernel launch overhead** | `[官方]` NVIDIA CUDA Graphs 博客：一次 `2.9`（源单位）的 kernel，**per-launch 实付 `9.6`**（源单位）⇒ 净 launch ≈ `6.7`（源单位）§9-⑮ | **`A` 与 `B` 无关**（批量 = 1 次 launch）；**只有当「逐矩阵 launch」时 `A ∝ B`** | 常数（不含 `n`） | **部分**：`A(B=1)/launch ≈ 2.7~3.0` 个 launch 当量；`A(B=4)/launch ≈ 15~17` 个 ⇒ 纯 launch 模型是**严格线性**（`B=4` 应为 `4×` = `78.96`），实测 `5.64×` 是**超线性** ⇒ 是「多出一块」而不是「同一块乘 4」；强制线性拟合还要**负截距**，被否证（§2.3 检验②） |
| ② | **wave quantization / tail effect** | `[代码/wiki]` mit-han-lab KernelWiki `tail-effect.md`：「When a static grid contains a non-multiple of the number of simultaneously resident CTAs, its last wave cannot occupy every available slot」§9-⑯ | **`A` 与 `B` 无关**（`B ≤ 4` 远小于一次 wave 的 CTA 容量） | 与 `n` 无关（只与 grid/occupancy 有关） | **不能**。它预测 `A(B=3/4) = A(B=1)`，实测 `5.64×` |
| ③ | **pipeline fill / drain latency** | 我方已有 `[代码]`：华为 `pto-isa` 成本模型 `kVectorDrainCycles = 16`（`PIPE_V` 有在飞工作才收）——见 `W571y_FLAG_PRICE_LIT.md` §1.2(b) | 若每矩阵一次 fill/drain ⇒ **`∝ B`** | **`∝ p ∝ n`**（步数） | **能解释 `n` 方向、不能解释 `B` 方向**：预测 `n:16→64` 应为 `4×`，实测 `2.36×`（指数 `0.62`，§2.3）⇒ 衰减型，需 `p ∝ n^0.62` 而非 `∝ n` |
| ④ | **block barrier / `__syncthreads()` startup** | `[官方]` CUDA C++ Programming Guide 只给**吞吐**「`16` operations per clock cycle」（CC 7.x）/`32`（CC 6.0），**延迟未公布** ⇒ 延迟 `[查不到]`；`[论文]` IEEE 单/多设备同步研究复测其吞吐偏离 §9-⑰ | **`∝ k`**（协作核数）**×** 内部步数 | **`∝ p ∝ n`**，且 **`∝ k`** | **方向对、量级只对一半**（**唯一在两个方向上都不被否证**的机制）：`k=1`（`n≤16`）vs `k=3~4`（`n=50/64`）⇒ `A` 应显著变大，`n` 依赖由 `p(n)` 承担。它能解释 `19.74 → 46.60`（`2.36×`），但**解释不了 `46.60 → 111.3`**（§2.3 检验③）|
| ⑤ | **workspace initialization cost** | `[官方]` cuSOLVER §2.1.7 逐字：「There is **no cudaMalloc** inside cuSolver library, the user must allocate the device workspace explicitly」+ `xyz_bufferSize` 可提前一次算好 §9-② | 若**每矩阵**初始化 ⇒ `∝ B`；若每格一次 ⇒ 常数 | 若 workspace 大小 `∝ n²` ⇒ `A ∝ n²`（**会被实测否证**，见 §2.3） | **只能解释小量**：我方同族项已实测为 `0.14` 榜面单位（`2800` 元素 `Duplicate`，`§7.88.4`）⇒ `A` 的 `0.1%~0.7%` 量级 |
| ⑥ | **register spilling（小 `n`）** | 机制上：`n ≤ 32` 的 warp 实现中每线程持一整列 ⇒ 寄存器压力 `∝ n`，越界即 spill `[推导]`；**具体阈值/代价数值 `[查不到]`** | 与 `B` 无关 | **阶跃**（在某个 `n*` 处跳） | **不支持**：我方 `A` 在 `n≤16` 带内、`n≥50` 带内**都不随 `n` 增长**（任务书 `[实测]`）⇒ 没有阶跃、也没有带内斜率的证据 |
| ⑦ | **warp-level batched（`CUB`/`__shfl_sync` 一族）** | `[代码]` NVlabs `cuda-oxide` 教程：「warp shuffle … **register-to-register** transfers that cost roughly **one cycle** and require **no** [barrier]」§9-㉔ | **与 `B` 无关**（每矩阵 1 warp，warp 之间无同步） | 与 `n` 无关 | **不能解释任何一项**：它消掉的是**同一矩阵内部**的 barrier；我方是「1 核 1 矩阵」，**内部 barrier 的等价物是 `V_S`/`S_V` 对**（已计入 `D`，不是 `A`）⇒ 见 §3 |

### 2.2 换算基准（只用于量级，不用来下结论）

- 我方标定：`1` 榜面原始时间单位 ≈ **`1650~1800` 拍**（`W571y_TRIDIAG_VEC_LIT.md:78` 用 `1650`；`W571y_FLAG_PRICE_LIT.md` 用 `1800`，`[推导]`，按 `1.8 GHz`）。
- ⇒ `A(B=3/4) = 111.3` ≈ **`1.84~2.00 × 10^5` 拍**；`A(n≤16, B=1) = 19.74` ≈ **`3.26~3.55 × 10^4` 拍**；`A(n≥50 带) = 46.60` ≈ **`7.69~8.39 × 10^4` 拍**（全部 `[推导]`）。
- 机制①的当量：`6.7`（源单位，V100）按 `1.8 GHz` 折算 ≈ **`1.2 × 10^4` 拍** `[推导]` ⇒ `A(B=1)` ≈ `2.7~3.0` 个 launch 当量，`A(B=4)` ≈ `15~17` 个。

### 2.3 三项对照检验（这一节是本文件对我们最有用的部分）

**检验 ①：`A ∝ n`？—— 否证。**
`A` 从 `n≤16` 的 `19.74` 到 `n≥50` 的 `46.60`：比值 `2.361`；`n` 比值 `4`。
⇒ 指数 `γ_A = ln(2.361)/ln(4) = **0.620**` `[推导]`。
⇒ 与项目已有的 `c ∝ n^γ`、`γ = 0.660 ∈ [0.603, 0.710]`（`§7.86.3`）**同阶**。
> ### ⇒ ⇒ **这意味着：`A` 与 `c = t − tbest` 的 `n` 标度是同一个。`A` 不是「一次性的 launch/初始化常量」，它是「每矩阵的串行工作」项。** 因此所有把 `A` 当成「常数地板」的叙事（包括「换库能省 launch」）都不成立。
⇒ 机制②（与 `n` 无关）、⑥（阶跃）被否证；机制③④（`∝ p(n)`）需要 `p ∝ n^0.62` 而不是 `∝ n`，**与「同步对数」的实测形态一致**（`§7.87`：`D ≈ 0.196·同步对数 + 11`，而同步对数从 `45` 到 `197` 长 `4.38×`，即 `∝ n^1.06`——比 `A` 长得更快，说明 `A` 里的 `n` 依赖**不是**同步对数本身）。

**检验 ②：「每矩阵一次 launch ⇒ `A ∝ B`」？—— 否证（要求负截距）。**
设 `A = L₀ + B·L₁`。取 `A(B=1) = 19.74`、`A(B=4) = 111.3`：
`L₁ = (111.3 − 19.74)/3 = **30.52**`，`L₀ = 19.74 − 30.52 = **−10.8**`（负）。
取 `B = 3`：`L₁ = 45.78`，`L₀ = **−26.0**`（更负）。
> ### ⇒ **「`A` = launch 常量 + 每矩阵 launch」这个最朴素的模型在非负约束下无解 ⇒ 被否证。**
> ⚠️ **诚实标注**：这两点是**跨形状**取的（四格 `c2/c5/c8/c11` 是 `n=50/64`、`B=3/4`；`19.74` 是 `n=15/16`、`B=1` 的带），所以 `n` 与 `B` 是**混杂**的。上一条否证（检验①，`A` 有 `n` 标度）不受此影响；这一条的否证**只在「`A` 与 `B` 无关」这一半上强**（因为 `A` 确实随「`n`×`k`」长了），**在「`A` 与 `B` 是否有关」上弱**。要拆开需要一次 `B` 单变量实验（§8-⑦）。

**检验 ③：`A ∝ k`（协作核数）？—— 唯一没被否证的机制，且与文献唯一自洽。**
`n≤16`：`k=1`（`[实测]` 任务书：`n=15/16` 只用 1 个核）→ `A = 19.74`（带内平，`[实测]`）。
`n=50`：`k=3`；`n=64`：`k=4` → `A = 46.60`（带内平）。
`n=50/64 & B=3/4` 四格 → `A = 111.3`。
⇒ 若 `A ≈ a·k + b`：`k=1 → 19.74`、`k=3.5(均值) → 46.60` ⇒ `a ≈ 10.7`、`b ≈ 9.0` `[推导]`；而 `111.3` 在这个模型下需要 `k ≈ 9.6`——**超过 `n=64` 的 4 核**，**对不上**。
> ### ⇒ **检验 ③ 也不完全成立**：`k` 能解释 `19.74 → 46.60`（`2.36×`）但**解释不了 `46.60 → 111.3`（`2.39×`）**。后者只能由「`B` 进入 `A`」或「四格与八格不是同一个拟合口径」解释。
> ### ⇒⇒ **所以我的诚实结论是：`A` 的 `n` 部分有文献机制（③④，协作/步数），`A` 的 `B` 部分在文献里没有任何机制能解释（机制②⑦都预测与 `B` 无关；机制①⑤能产生 `∝B` 但量级不足）⇒ `A` 的 `B` 依赖是文献真空，必须先做 `B` 单变量实验。**

### 2.4 小结（给父 agent 的行动含义）

| 命题 | 文献支持度 | 含义 |
|---|---|---|
| `A` 是「launch/初始化常数」 | **否证**（`A` 有 `n^0.62` 标度，检验①） | 不要指望「换批量库/少几次 launch」砍 `A` |
| `A` 随协作核数 `k` 增长 | **有机制、无数值**（机制④，`[查不到]` 拍数） | `blockDim = min(batch,…)`（把 `k` 压回 1）方向正确，且**收益机制在文献里被点名为「去掉 block barrier」** |
| `A` 随 `batch` 增长 | **文献真空** | `A(B=3/4)=111.3` vs `A(B=1)=19.74` 这个 `5.64×` **不能**用任何公开机制解释 ⇒ 是**尚未系统查过的那一块**，也是 `A` 里最大的一块 |

---

## §3 Q3 —— warp-level batched 族能不能映射到 Ascend？**它减的是指令数还是 `A`？**

### 3.1 该族在 GPU 上到底靠什么活

| 组件 | 做法（逐字/机制） | 出处 |
|---|---|---|
| 矩阵内部的同步 | **把 barrier 的作用域从 block 缩到 warp**（**不是**「无 barrier」）：`__shfl_*_sync` 在**寄存器**间交换；CUB `WarpReduce` 的结果只对 `lane_0` 有效，且**复用 temp storage 时必须 `__syncwarp()`**——同步还在，只是 `warp` 级而不是 `block` 级 | `[代码]` NVlabs 教程 §9-㉔（shuffle「register-to-register、约 `1` 拍、无 block barrier」）；`[官方]` CUB `cub::WarpReduce` API 页逐字「A subsequent `__syncwarp()` warp-wide barrier should be invoked after calling this method if the collective's temporary storage is to be reused」§9-㉕ |
| 「批量」放进 warp 的做法有没有官方先例 | **有**：CUB 除了 `cub::WarpReduce` 还提供 **`cub::WarpReduceBatched`**（同一 warp 内并行做多路归约）⇒ 「batch 放进 warp/block 内部」在 NVIDIA 官方原语层是**一等公民**，不是偏门技巧 | `[官方]` CUB API 目录 §9-㉕ |
| batch 维 | 每个矩阵一个 warp，warp 之间**零交互**；整批一个 launch | `[官方]` 批量 API 语义（§1.1 结构性证据）＋ `[官方]` slide「Batched APIs throughput optimized」§9-⑤ |
| 收敛判定 | 每矩阵独立（`infoArray[i]`、ROCm 的每矩阵 `n_sweeps`），cuSOLVER 批量版**连 sweep 数都不给** | `[官方]` §9-①⑫ |
| 实测收益 | 同一 `n`，批量 vs 逐矩阵循环：`n=16` **`780×`**、`n=64` **`65×`**（源单位表见 §7.1，`343/0.44` 与 `995/15.2`，`[推导]` 比值） | `[实测]`* §9-⑥ |

### 3.2 映射到「1 个 AIV 核处理 1 个矩阵」

> **关键事实：我方 `nSub = 1`（1 核 1 矩阵）已经是这一族。** 也就是说，GPU 侧这一族**赖以省钱的第一个来源（消掉 per-matrix launch、消掉块级 barrier）在我方已经不存在了**。
> 那么这一族能提供的第二个来源——「矩阵内部的同步用寄存器交换代替 shared memory barrier」——在 Ascend 上**没有对应物**：AIV 的向量流水与标量流水之间**只能**通过 UB + `GetValue`/`SetValue` 交换，而这**恰好**被编译器插成 `V_S`/`S_V` 对（`[官方]` `__inout_pipe__(S)`，见 `W571y_FLAG_PRICE_LIT.md` §3）。我方 `[实测]` 每对 ≈ `0.196` 榜面单位 ≈ `323~353` 拍。

| GPU 上 warp 族省掉的东西 | Ascend AIV 上的对应物 | 是否可省 |
|---|---|---|
| `__syncthreads()`（block barrier） | **没有** block barrier（1 核内无跨核同步） | **已经是 0** ⇒ 无可省 |
| warp shuffle（寄存器交换，`~1` 拍、只需 warp 级 `__syncwarp()`） | **无寄存器级跨 lane 交换**；只能走 UB | **不可省** |
| per-matrix kernel launch | 一次 kernel 内 1 核 1 矩阵 | **已经是 0** ⇒ 无可省 |
| 每矩阵独立收敛判定（提前退出） | 我方是固定 `kInvitIter`/`kSturmRound`，无数据相关退出 | **可省但会动位模式**（项目红线 `§7.88.8`） |

> **⇒⇒ 判决（Q3 核心问题的正面回答）**：
> **warp-level batched 族对我们是「减指令条数 / 减同步对数」，不是「减 `A`」**。
> 理由：它减 `A` 的两个手段（per-matrix launch、块级 barrier）在我方 `nSub=1` 下**本来就等于 0**；它剩下能减的（用寄存器交换代替跨 lane 通信）**在 AIV 上没有硬件对应物**。
> **唯一能映射过来、而且确实减 `A` 的变体是「把它反向用」：减少每矩阵的协作核数 `k`**——即 GPU 的「1 核 1 矩阵」这条规则，回到我方就是「`n=50/64` 不要用 3~4 核，用 1 核 + 靠 batch 并列」。这与 §2.3 检验③、`§7.88.5` 的 `+5.12` 是同一件事。

### 3.3 一个反例（说明「Jacobi 批量」不是万能解）

我方已有 `[模型]`：Jacobi 在 `n = 64` 单核慢 `1.28×`（`W571y_JACOBI_PAR.md`）。本轮文献**没有**任何一篇给出 `n ≤ 64` 上 Jacobi vs 三对角+QL 的**同机实测**（`W571y_TRIDIAG_VEC_LIT.md` §0-3 已记，本轮复核仍 `[查不到]`）。所以「换 Jacobi 族来消 `A`」在文献上是**未证实**路线；而 §3.2 已说明它的 `A` 优势（去掉 barrier/launch）对我方不转移。

---

## §4 Q4 —— 「单核 1 矩阵」vs「多核 1 矩阵」的交叉点

### 4.1 文献里的定量交叉点：**有几条，但没有一条是 EVD 的**

| 来源 | 交叉点/规则 | 性质 |
|---|---|---|
| NVIDIA slide（SC24） | 批量 API 的**基准形状就是「`1024` 个 `512×512`」**（「H200 double precision benchmarks on **1024 square matrices of size 512**」）`[官方]` §9-⑤ | **⇒ 在 `n = 512` 这一档，厂商的标准做法仍是「1 矩阵 = 1 个执行单元（CTA）」，不是「多 CTA 拼一个矩阵」** |
| `syevjBatched` 内部路径 | `32 → 33` 慢 `3.0×`（`1.72/1024 → 5.17/1024`，源单位 §7.1）`[实测]`* §9-⑥ | **这是库内部 tiling 的切换点，不是「单核 vs 多核」的交叉点**。⚠️ 按纪律：**不得**把它当算法分界 |
| NVIDIA 论坛（2011，LU/求逆） | 「**1-thread per Matrix** … having threads each invert one matrix is a terrible, terrible idea. The CPU will dance circles around the GPU」（对 `80~100` 规模）`[论坛]` §9-⑱ | 定性：**极小的 `n` 用「1 线程 1 矩阵」不行**（但那是 1 **线程**，不是 1 **核**） |
| 同上（后续楼） | 「the 1-thread per matrix approach works well with interlaced matrix storage … calculations done in shared memory」；「We see a pattern that **one matrix per block starts to lose** in performance [对更小规模]」`[论坛]`（检索片段，本轮未取到该楼层原文，见 §8-④） | 定性：**1 CTA/矩阵 与 1 线程/矩阵 之间存在交叉**，方向随 `n` 下降而偏向「更细的并行粒度」 |
| `n ≤ 32` 的工业选择 | NVIDIA 用**批量 Jacobi**（warp 级）而不是三对角化 | **⇒ 对极小 `n`，工业界的答案是「1 warp = 1 矩阵」**（`[推导]`，由 `32` 与 warp 宽度对齐 + 内部 `32` 切换点） |

> ### ⇒ **文献里没有「`n` 到多少就该从 1 核切到多核」的公认数字** `[查不到]`（EVD 语境）。能拿到的只有一条结构性规则：
> ### **「到 `n = 512` 为止，标准做法都是 1 个执行单元 1 个矩阵；把并行度花在 batch 轴上，而不是矩阵内部。」**

### 4.2 `n = 256` 那格的诊断（`4` 核 → 慢 `184×`）

我方事实（`[实测]`，任务书）：`n=200` 用 `40` 核；`n=256` 因 `parWide` 上限 `200` 只有 `4` 核 ⇒ 慢 `184×`。

按上表的文献规则反推三层：

| 层 | 文献给出的规则 | 我方偏离 | 后果（`[推导]`） |
|---|---|---|---|
| ① 并行度该花在哪 | **花在 batch 轴**（1 CTA/矩阵，`n` 到 `512`） | `n=256` 是 `batch=1` ⇒ **batch 轴没有并行度可花** | 这是**结构性**的：`batch=1` 时文献那个「吞吐 regime」根本不存在 |
| ② 矩阵内部该切多少核 | 文献无数字；厂商在 `n=512` 仍是 1 CTA/矩阵 | 我们用 `40` 核（`n=200`）；`256` 时掉到 `4` | `40→4` 是 **`10×`** 的核数坍塌，却带来 **`184×`** 的墙钟恶化 ⇒ **`184/10 = 18.4×` 的额外损失不是核数造成的**，是「核数掉下来后每条核的串行工作量变成 `∝ n` 而不再是 `∝ n/k`」`[推导]` |
| ③ 有没有「应当多核」的公认数字 | **`[查不到]`** | —— | 只能用 §2.3 的检验③（`A` 随 `k` 增长）做内部判据 |

> ### ⇒ **给父 agent 的判据**：`n=256` 的 `184×` **不能**用「文献说该多核/该单核」来解释（文献没有这个数字）。它更可能是**「`k` 从 40 掉到 4 时，每核的同步/串行预算没有跟着变」**——与 §2.3 检验③同源。**可判定实验**：在 `n=200`（`k=40`）与 `n=256`（`k=4`）上分别读 hostsim 的 `SetFlag/WaitFlag` 计数与 `SyncAll` 计数；若 `n=256` 的**每核**同步数远高于 `n=200`，则 `184×` 落在 `A` 上，而不是 `s·ops` 上。

---

## §5 Q5 —— 非 GPU 显式同步架构的 `set/wait` 拍数

### 5.1 结论先写：**`[查不到]`**

本轮用多组检索式（VLIW/DSP 显式同步、`set flag`/`wait flag` 拍数、NPU 同步原语代价、软件流水 barrier 延迟），**没有任何一项公开材料给出「一次 `set`/`wait` 对的拍数」**。具体：

| 找什么 | 结果 |
|---|---|
| TI C6000 / Hexagon / VLIW DSP 的 `set`/`wait` 对拍数 | `[查不到]`（只有 VLIW 通用材料：delay slot 数、`NOP` 填充、多发射延迟表；**没有 flag 对**的延迟）`[论文/教程]` §9-㉖ |
| NPU（含昇腾）同步原语的公开拍数 | `[查不到]`（项目已多轮确认；官方 profiling 有**时间字段**但没有**条数**分母，见 `W571y_FLAG_PRICE_LIT.md` §0-6） |
| block barrier 延迟拍数（GPU，作类比） | `[查不到]`（官方只给**吞吐**「`16` ops/clock」CC 7.x）`[官方]` 转引 §9-⑰ |

### 5.2 能拿到的**最近替代品**（全部标清性质，不许当 `set/wait` 拍数用）

| 替代品 | 数值 | 性质 |
|---|---|---|
| 华为开源成本模型（唯一具名的同步相关拍数） | `set_flag` = `1` 拍、`wait_flag` = `1` 拍 ⇒ 一对 = `2` 拍；`PIPE_V` 排空 = `16` 拍（且**仅有在飞向量工作时才收**） | `[代码]` 官方开源（`pto-isa` `cce_costmodel_sync.hpp`），但**是「发射侧记账」不是物理延迟**（`W571y_FLAG_PRICE_LIT.md` §5） |
| 我方榜面反推 | `0.196` 单位/对 ≈ **`323~353` 拍/对** `[推导]` | 与 `2` 拍差 `160~175×`、与 `16` 拍差 `20~22×` ⇒ **「每对」里装的不是 flag 本身，而是排空深度**（与 `W571y_FLAG_PRICE_LIT` 结论一致） |
| CUDA barrier 吞吐 | `16` ops/clock（CC 7.x）、`32`（CC 6.0） | `[官方]` **吞吐**，不是延迟；`[论文]` 复测有偏离（§9-⑰） |

> ### ⇒ **对 Q5 的唯一硬结论：文献真空。** 我方那个「`0.067 ~ 0.282` 的不确定区间」**不可能**靠查文献收窄；能收窄的只有官方 profiling 的 `ai*_scalar_wait_time ÷ WaitFlag 条数`（`W571y_FLAG_PRICE_LIT.md` §0-6 已给出命令路径）。

---

## §6 Q6 —— 三对角化「`>90%`」的核实与反例

### 6.1 核实：**数字属实，且是逐字的**

`arXiv:2410.02170`（Wang, Shi, Duan, Wu, Guo, Zhang；2024-10-03；cs.DC）摘要逐字（`[论文]` §9-⑬）：

> 「Symmetric eigenvalue decomposition (EVD) … exhibits suboptimal performance due to achieving **less than 3% hardware computing utilization on the H100 GPU**.」
> 「Experimentally, our proposed method demonstrates significant speedups on **tridiagonalization, which is the main workload that takes over 90% elapsed time of EVD**, compared to the SOTA cuSOLVER tridiagonalization, achieving up to **10.1x, 7.5x, and 2.3x** improvements on H100, A100, and RTX 4090 GPUs, respectively.」

⇒ 三个断言都在摘要里：`>90%`（**时间**占比）、`<3%` util（H100）、`10.1/7.5/2.3×`（三张卡）。
⚠️ 但**这句话的主语是「EVD」的整体**，而其方法学（§2.2 的 2-stage：band reduction + bulge chasing）**只对大 `n` 成立**；摘要**没有任何小 `n` 的限定或数据**。

### 6.2 「最小 pipeline lag = 3 bulges」—— 本轮**未逐字核实**

`arxiv.org/html/2410.02170v1` 抓到全文但被截断，`bulge`/`lag` 的具体句子**未取到** ⇒ 进 §8-①，**不进结论**。

### 6.3 反例：有没有工作在 `n < 100` 上测出三对角化**不是**主项？

| 候选反例 | 结果 |
|---|---|
| 直接的小 `n` 实测 | **`[查不到]`**。本轮没找到任何一篇在 `n < 100` 上测「三对角化占 EVD 端到端」的同行评审文献。 |
| **间接但强**：工业界在 `n ≤ 32` 直接**不做三对角化** | NVIDIA 的 `n ≤ 32` 首选是**批量 Jacobi**（`syevjBatched`），**整条三对角化相被删掉** `[官方]` §9-⑤；CUDA 13.0 release note：「Performance improvements for `cusolverDnXsyevBatched()` … by introducing an **internal algorithm switch** on Blackwell GPUs for matrices of size **`n <= 32`**」`[官方]` 转引 §9-㉓ ⇒ **厂商把 `n ≤ 32` 当作独立的算法 regime**（这与「`n=32` 是 dispatch 门」不矛盾：**门是门，regime 是 regime**，两者都存在但含义不同） |
| **间接但强**：`n=32` 上 Jacobi 三对角化预处理**开始才划算** | NVIDIA 论坛实测（`n = 16, 32, 64, 128, 256, 512, 1024`，六族矩阵）：`A → sytrd → syevj` vs `A → syevj`，**「Beginning at `n = 32`, the Jacobi-time reduction recovered the cost of `sytrd`」**，五族平均整链快 `28.0%`；`n = 16` **不划算**；且有一族（不等方差协方差）**变差** `[论坛]` §9-⑲ ⇒ **在 `n = 16` 上，三对角化的成本还没被它带来的收敛加速补回来**——这是一个**直接的、可引用的「小 `n` 下三对角化不占优」的证据**（虽然是 Jacobi 语境） |
| **flop 计数的算术** | `tridiagonalization = 4/3 n³`；`DSYEVX = 三对角隐式位移 QR`、`DSYEVD = 分治`；求**全部**特征向量时，三对角化之后的相也是 `O(n³)`（LAPACK 论坛逐字：「For SYEVR, Cost is `4/3N³` due to tridiagonalization step. Then this is `O(N²)` per sought eigenvector」⇒ 全向量即 `O(N³)`）`[论坛]` §9-㉑ ⇒ **从 flop 看，三对角化的占比是「一个 `4/3 n³` 对若干 `n³`」，结构上不可能长到 `>90%`**。`>90%` 是**时间**占比，来自 H100 上三对角核的 `<3%` util（带宽受限），**不是**算法性质 `[推导]` |
| 我方自证 | `[实测]` 普查：`197` 对同步**全部**在三对角化相、QR 相 **0** 对（`§7.90`）⇒ **在我方实现里三对角化相确实是同步的全部来源**，与 `>90%` 叙事自洽 |

> ### ⇒⇒ **Q6 判决**：
> 1. `>90%` **数字属实但语境是 H100 + 大 `n` + 2-stage**，**不是**「小 `n` 的算法性质」。
> 2. **小 `n`（`<100`）下「三对角化是主项」既无反例也无正例** `[查不到]`。
> 3. **但有两条工业界的间接反证**：NVIDIA 在 `n ≤ 32` **整条删掉三对角化**（改 Jacobi）；且实测显示**到 `n = 32` 三对角化预处理才开始回本，`n = 16` 不回本**。
> 4. **⇒ 「注意力放错相」这个担心在文献上不成立**：我方 `197` 对全在三对角化相是 `[实测]`，不是从 `>90%` 推来的；文献也没有任何小 `n` 数据能把它推翻。

---

## §7 Q7 —— 小 `n` 下 `eigh` 的 per-call 固定开销，有没有公开实测

### 7.1 最硬的一份公开数据（A100，单机 cuSOLVER，逐字表格）

【源原始单位：下表每一格都是「整个 batch 的时间」，单位见源（`ms`），**仅存证，不参与我方换算**】`[实测]`* 第三方工单 §9-⑥，A100-SXM4-80GB，`jobz = VECTOR`，厂商默认 `syevjInfo`（`tol = eps`，`100` sweeps），一次 warm-up + `5` 次中位数，F64：

| `n` | batch | `syevjBatched` | `XsyevBatched`（D&C） | **逐矩阵 `syevd` 循环** | 逐矩阵 `syevj` 循环 |
|---:|---:|---:|---:|---:|---:|
| 8 | 4096 | 0.35 | 0.42 | 385 | 1717 |
| 16 | 2048 | 0.44 | 0.89 | 343 | 1407 |
| 32 | 1024 | 1.72 | 1.41 | 283 | 1024 |
| 33 | 1024 | 5.17 | 3.21 | 587 | 1846 |
| 48 | 1024 | 9.40 | 3.55 | 790 | 2417 |
| 64 | 1024 | 15.2 | 5.28 | 995 | 2698 |
| 128 | 256 | 95.4 | 5.23 | 554 | 1824 |
| 256 | 64 | 144 | 13.2 | 170 | 1359 |
| 512 | 16 | 245 | 27.8 | 95.6 | 1054 |

**换算成无量纲比值（这一步才是可用的）** `[推导]`：

| `n` | 批量 Jacobi ÷ 逐矩阵 `syevd` | 批量 D&C ÷ 逐矩阵 `syevd` | 批量 Jacobi 内部 `n` 依赖 |
|---:|---:|---:|---:|
| 16 | **`1/780`** | `1/385` | `0.44/2048` |
| 32 | `1/165` | `1/201` | `1.72/1024` |
| 64 | **`1/65`** | **`1/188`** | `15.2/1024` |
| 512 | **`2.56`（反而更慢）** | `1/3.4` | `245/16` |

> **⇒ 关于「小 `n` 的 `eigh` 有 ~10× 固定开销」这个流传的量级：实测是 `65×~780×`**（同一台 GPU、同一份矩阵族，批量 vs 逐矩阵），**远大于 `10×`**。
> **⇒ 而且它随 `n` 变小而爆炸**：`n=16` 是 `780×`，`n=64` 掉到 `65×` ⇒ **这是「per-call 常量存在」最干净的公开证据**（`n` 越小，同一个常量占比越大）。
> **⚠️ 但这一条不能搬到我们的 `batch = 1`**：这里的分母是「逐矩阵循环（每矩阵一次 launch + 一次 workspace 往返）」，我方 `batch=1` **没有**这个逐矩阵循环（我们自己就是那个 launch）。所以它证明的是「**per-call 常量确实存在且很大**」，**不是**「我方的 `A` 就是它」。

### 7.2 第二份公开数据（PyTorch，RTX 4080，`B = 128`，F64）

【源原始单位：`ms` 每整批，仅存证】`[代码]` §9-⑦，PyTorch 2.10.0+cu126：

| `n` | 1 | 2 | 4 | 8 | 16 | 32 | **33** | 34 | **64** | 96 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `eigh` | 0.12 | 0.33 | 0.20 | 0.30 | 0.62 | 1.65 | **137.13** | 139.70 | **228.77** | 457.44 | 580.13 |

- `32 → 33` 是 **`~83×`** 的悬崖（`[实测]`*）。
- 归一成「每矩阵」后 `[推导]`：`n=16` 每矩阵 `0.62/128`；`n=64` 每矩阵 `228.77/128`。
- **这个悬崖的来源已被作者钉死为 PyTorch 的一行 `if (n <= 32)`**（后续 PR #175403 删掉了那条注释，issue 关闭）。⇒ **教科书级的「dispatch 门 ≠ 算法分界」样本**。

### 7.3 第三份（小 GPU，弱证据，仅作方向一致）

【源原始单位】`[论坛]` §9-⑳（Julia Discourse，MX150，1000 个矩阵）：`10×10` → 批量侧整批 `4.1`、CPU 8 线程 `5.6`（批量**略快**）；`50×50` → 批量侧 `980`、CPU `100`（批量**慢 `9.8×`**）。⇒ **同一份代码，`n` 从 `10` 到 `50` 就翻向** ⇒ 与 §7.1 的「固定开销随 `n` 缩小而爆炸」方向一致（此条来源弱，不进结论）。

### 7.4 有没有「per-call 固定开销」这个词的**正式**计量？

`[查不到]`。**没有任何库/论文把「per-call fixed cost」作为独立量报告**（cuSOLVER 手册连 `__syncthreads` 延迟都不给）。能引的只有上面三份**由差值反推**的数据。

---

## §8 未证实清单（每条给出「怎么钉死」）

| # | 未证实项 | 现状 | 钉死方式 |
|---|---|---|---|
| ① | `arXiv:2410.02170` 的「最小 pipeline lag = `3` bulges」 | 摘要已逐字核实 `>90%`/`<3%`/`10.1-7.5-2.3×`；`bulge lag` 句**未取到**（HTML 截断） | 取 PDF 正文 §3.2.2 / §4.2；或用 `r.jina.ai` 抓 `arxiv.org/pdf/2410.02170` |
| ② | `syevjBatched` 的 `n ≤ 32` 是否在**现行 13.x** 手册里仍无上界 | 转引自第三方对 **12.8.1 存档**的两处锚点逐字比对（本**轮未能打开 13.4 的 `syevjBatched` 段**，只确认了 `XsyevjGetSweeps/GetResidual` 不支持批量版） | 打开 `docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-syevjbatched`（分段抓，勿整页抓，整页 `>200KB` 会被截断） |
| ③ | cuSOLVER 批量的**线程/寄存器/共享内存布局** | `[查不到]`；只有「`32` 处切换路径」的间接证据 | 无公开途径；只能用 ncu/nsys 反推（本机无 GPU）——**建议放弃** |
| ④ | NVIDIA 论坛 2011 帖「one matrix per block starts to lose」的**原文楼层** | 只取到检索片段，未取到该楼原文（`posts=28`，第 1 楼已取） | `https://forums.developer.nvidia.com/t/20260.json` 取 `post_number ≥ 7` |
| ⑤ | **DSP/VLIW/NPU 的 `set`/`wait` 对拍数** | `[查不到]`（4 组检索式全空） | 无。只能靠官方 profiling 的 `ai*_scalar_wait_time ÷ WaitFlag 条数`（本机可做） |
| ⑥ | **block barrier 的延迟拍数** | `[查不到]`（官方只有吞吐 `16` ops/clock） | 无公开数据；不建议再查 |
| ⑦ | **我方 `A` 的 `B` 依赖是真效应还是混杂** | 任务书给的 `A(B=3/4)=111.3` 与 `A(B=1, n≤16)=19.74` **同时变 `n` 与 `B`**（§2.3 检验②）⇒ 不可分离 | **一次 `B` 单变量实验**：固定 `n`（如 `n=16`），取 `batch = 1/3/4`，各格两点拟合 `A`。若 `A` 随 `B` 不减 ⇒ `A` 的 `B` 依赖不存在，「`A` 由 `n`/`k` 决定」成立 |
| ⑧ | MAGMA 批量 EVD 是否**曾**存在过 | master 头文件/`src` 均无（§1.2）；历史版本未查 | `git log`/旧 tag 的 `include/magma_*batched.h`；**建议放弃**（对我方无行动含义） |
| ⑨ | 我方 `A` 是否真要落在一个「协作核数 `k`」上 | §2.3 检验③**部分否证**（`k` 解释不了 `46.60→111.3`） | 在 `n=50`（`k=3`）与 `n=64`（`k=4`）上分别读 hostsim 的 `SyncAll` 与 `SetFlag/WaitFlag` **每核**计数；若与 `A` 同序 ⇒ 成立 |
| ⑩ | PyTorch 删除 MAGMA 的 commit 里「MAGMA just calls LAPACK on sizes up to 12」 | 只取到检索片段 | 打开该 commit diff 正文（`§9-⑨`） |

---

## §9 参考链接表（全部访问日期 **2026-11-04**）

| # | 标题 | URL | 类型标签 |
|---|---|---|---|
| ① | cuSOLVER 13.4 手册（`XsyevjGetSweeps`/`GetResidual`/`SetSortEig`、§2.1.7 `_bufferSize`、`potrfBatched` 的 `infoArray` 模式） | <https://docs.nvidia.com/cuda/cusolver/index.html> | `[官方]` |
| ② | cuSOLVER 13.0 存档（同上条目的 `.md` 机读版，已逐字核对 §1.5/§2.1.7/§2.4.1.21-23/§2.4.2 `potrfBatched`） | <https://docs.nvidia.com/cuda/archive/13.0.2/cusolver/index.html.md> | `[官方]` |
| ③ | cuSOLVER 12.8.1 存档的两处锚点：`#cusolverdn-t-syevjbatched`（无 `≤32`）、`#cusolverdn-t-gesvdjbatched`（有 `m,n ≤ 32`） | <https://docs.nvidia.com/cuda/archive/12.8.1/cusolver/index.html#cusolverdn-t-syevjbatched> · <https://docs.nvidia.com/cuda/archive/12.8.1/cusolver/index.html#cusolverdn-t-gesvdjbatched> | `[官方]`（**转引**，见 §8-②） |
| ④ | cuSOLVER 10.1 存档 PDF（`syevjBatched` 在 §2.4.3.16，用以定位章节号） | <https://docs.nvidia.com/cuda/archive/10.1/pdf/CUSOLVER_Library.pdf> | `[官方]`（PDF 正文本轮未开） |
| ⑤ | **NVIDIA SC24 BoF slide「Batch Linear Algebra APIs in the NVIDIA Math Libraries」**（Christoph Klein, 2024-11-19）：批量 API 清单、`SVDJ (n<=32,m<=32)`、`SYEV (added in 12.6U2)`、「Batched APIs throughput optimized / Non-Batched APIs latency optimized」、H200 `1024×512²` 基准 | <https://icl.utk.edu/bblas/sc24/files/2-sc24-batch-linear-algebra-bof-nvidia.pdf> | `[官方]`（经 `r.jina.ai` 取全文，5 页） |
| ⑥ | **tenferro-rs issue #1852**「`syevjBatched` `n<=32` guard is a performance knee, not a cuSOLVER limit」（A100 实测表、`78/78` 成功、逐字引手册两处锚点） | <https://github.com/tensor4all/tenferro-rs/issues/1852> | `[代码]`（第三方实测，标 `[实测]*`） |
| ⑦ | **PyTorch issue #175585**「`torch.linalg.eigh`: performance cliff at matrix size `n=32`」（RTX 4080 表、`~83×`、作者原话「probably outdated matrix size gate」、dispatch 代码逐字） | <https://github.com/pytorch/pytorch/issues/175585> | `[代码]` |
| ⑧ | PyTorch PR #175403 commit「Update eigh CUDA heuristics」（删除 `// Use syevjBatched … size <= 32` 注释） | <https://github.com/pytorch/pytorch/commit/916b711d81211d78e93d88e3b1773b5b19fc0373> | `[代码]` |
| ⑨ | PyTorch commit「`[MAGMA][CUDA] eigh`: deprecate MAGMA …」（正文含「MAGMA just calls LAPACK on sizes up to 12」，**片段级**，见 §8-⑩） | <https://github.com/pytorch/pytorch/commit/b34a03ee540f00c92e63f8d9a61a6a3cd2d01067> | `[代码]` |
| ⑩ | MAGMA 仓库 `src/` 目录（证明无 `dsyev_batched.cpp`）与批量族文件全表 | <https://github.com/icl-utk-edu/magma/tree/master/src> | `[代码]` |
| ⑪ | MAGMA `include/magma_batched.h` 全文（无 `syev`/`heev` 批量声明） | <https://raw.githubusercontent.com/icl-utk-edu/magma/master/include/magma_batched.h> | `[代码]` |
| ⑫ | rocSOLVER LAPACK-like 参考（`rocsolver_<t>syevj_batched` 的每矩阵 `n_sweeps`/`residual` 语义） | <https://rocm.docs.amd.com/projects/rocSOLVER/en/latest/reference/lapacklike.html> · <https://rocm.docs.amd.com/projects/hipfort/en/latest/doxygen/html/interfacehipfort__rocsolver_1_1rocsolver__ssyevj__batched.html> | `[官方]` |
| ⑬ | `arXiv:2410.02170`（`>90%`/`<3%`/`10.1-7.5-2.3×` 三处逐字） | <https://arxiv.org/abs/2410.02170> · <https://arxiv.org/html/2410.02170v1> | `[论文]` |
| ⑭ | MAGMA 批量 LU/求逆论文（ICL-UTK-1366-2017，摘要片段；**未读正文**，见 §8-⑧） | <https://icl.utk.edu/files/publications/2017/icl-utk-1366-2017.pdf> · <https://icl.utk.edu/projectsfiles/magma/pubs/61-main.pdf> | `[论文]`（仅摘要） |
| ⑮ | NVIDIA Technical Blog「Getting Started with CUDA Graphs」：`2.9`（源单位）kernel 实付 `9.6`（源单位）/launch | <https://developer.nvidia.com/blog/cuda-graphs> | `[官方]` |
| ⑯ | mit-han-lab KernelWiki `tail-effect.md`（wave quantization / 尾波定义与判据） | <https://github.com/mit-han-lab/KernelWiki/blob/master/wiki/patterns/tail-effect.md> | `[代码/wiki]` |
| ⑰ | `__syncthreads()` 吞吐：官方编程指南 §「16 operations per clock cycle」（经两处转引核对）；IEEE 单/多设备同步研究复测偏离 | <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html> · <https://ieeexplore.ieee.org/document/9139854> · <https://forums.developer.nvidia.com/t/syncthreads-throughput-too-low-on-fermi/26587> | `[官方]`（转引）· `[论文]` · `[论坛]` |
| ⑱ | NVIDIA 论坛「Lots of small matrices」（`posts=28`；第 1 楼已取：1-thread-per-matrix 对 `80~100` 是坏主意；后续楼「one matrix per block starts to lose」为**片段**，见 §8-④） | <https://forums.developer.nvidia.com/t/lots-of-small-matrices/20260> · <https://forums.developer.nvidia.com/t/20260.json> | `[论坛]` |
| ⑲ | NVIDIA 论坛「Householder preprocessing before `cusolverDnDsyevj`」（`n=16…1024` 六族实测：**`n=32` 起**三对角化预处理回本、`n=16` 不回本、五族平均整链快 `28.0%`、一族变差） | <https://forums.developer.nvidia.com/t/householder-preprocessing-before-cusolverdndsyevj/381749> | `[论坛]`（单人完整实测，方法/数据齐全） |
| ⑳ | Julia Discourse「Eigenvalues for lots of small matrices, GPU batched vs CPU eigen」（MX150：`10×10` 略快、`50×50` 慢 `9.8×`） | <https://discourse.julialang.org/t/eigenvalues-for-lots-of-small-matrices-gpu-batched-vs-cpu-eigen/50792> · <https://discourse.julialang.org/t/50792.json> | `[论坛]`（弱证据） |
| ㉑ | LAPACK 论坛：「For SYEVR, Cost is `4/3N³` due to tridiagonalization step. Then this is `O(N²)` per sought eigenvector」 | <https://icl.utk.edu/lapack-forum/viewtopic.php?f=2&t=5224> | `[论坛]` |
| ㉒ | scipy/scicomp SE「Flop counts for LAPACK symmetric eigenvalue routines」（`4/3 n³` 三对角化 + 各相分解） | <https://scicomp.stackexchange.com/questions/11827/flop-counts-for-lapack-symmetric-eigenvalue-routines-dsyev-dsyevd-dsyevx-and-d/11828> | `[论坛]`（Cloudflare 拦截，**仅取到片段**） |
| ㉓ | CUDA Toolkit 13.0 Release Notes：「Performance improvements for `cusolverDnXsyevBatched()` … internal algorithm switch on Blackwell GPUs for matrices of size `n <= 32`」 | <https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes> | `[官方]`（**片段**，整页过大未开） |
| ㉔ | NVlabs `cuda-oxide` 教程「warp-level programming」：warp shuffle 是**寄存器到寄存器**、约 `1` 拍、**不需要 barrier** | <https://raw.githubusercontent.com/NVlabs/cuda-oxide/main/cuda-oxide-book/advanced/warp-level-programming.md> | `[代码]`（NVIDIA 实验室仓库） |
| ㉕ | **CUB `cub::WarpReduce` 官方 API 页**：`Sum()`/`Reduce()` 结果只在 `lane_0` 有效；`TempStorage` 可用 `__shared__` 分配；**复用 temp storage 需 `__syncwarp()`**；同目录另有 **`cub::WarpReduceBatched`** | <https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1WarpReduce.html> · <https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1WarpReduceBatched.html> | `[官方]`（前者已逐字核对；后者仅目录可见，未开正文） |
| ㉖ | VLIW/DSP 通用材料（delay slot、`NOP` 填充、多发射延迟表；**无 `set`/`wait` 对拍数**） | <https://eetimes.com/tutorial-programming-high-performance-dsps-part-2> · <https://dl.acm.org/doi/10.1145/315253.314427> · <https://ocw.mit.edu/courses/6-823-computer-system-architecture-fall-2005/d90b42c3bf0f65f9ab8e652040cc9f0d_l21_vliw.pdf> | `[教程]/[论文]` |
| ㉗ | GPU MODE `eigh` 榜单（B200、fp32 批量 EVD 的公开竞赛；榜单指标本身是「全形状几何均值」，诚实解 ≈ `29.9~40`（源单位）；`1203` 那个成绩是复用缓存/掐计时器边界） | <https://www.gpumode.com/leaderboard/775> · <https://msuiche.com/posts/1-2ms-eigensolver-that-never-ran/> | `[榜单]/[博客]` |
| ㉘ | JAX PR #31375「`[gpu]` Use batched syev for `lax.linalg.eigh`」（2025-09-10 merged，依赖 CUDA 12.6.2 的 `XsyevBatched`） | <https://github.com/jax-ml/jax/pull/31375> | `[代码]` |
| ㉙ | 项目内参照（**不是外部文献**，仅用于对齐口径） | `W571_N256_MASTER_SYNTHESIS.md` §7.86.3 / §7.87.2 / §7.88.2 / §7.88.4 / §7.88.5 / §7.90；`W571y_TRIDIAG_VEC_LIT.md`（`1650` 拍/单位）；`W571y_FLAG_PRICE_LIT.md`（`1800` 拍/单位、`pto-isa` `set/wait = 1` 拍、`PIPE_V` 排空 `16` 拍） | `[实测]/[模型]/[推导]` |

---

## 附录 A：把七个机制的标度预测代进我方三点的「一行判据」

| 观测 | 数值 | 允许的机制（§2.1 编号） | 被否证的机制 |
|---|---|---|---|
| `A` 从 `n≤16`→`n≥50` 长 `2.361×`（`n` 长 `4×`），指数 `0.620` | `[模型]` | ③ pipeline fill/drain（若 `p ∝ n^0.62`）、④ barrier × `k` | ② wave/tail（预测与 `n` 无关）、⑥ spilling（预测阶跃）、⑤ workspace（预测 `∝ n²`） |
| `A` 在 `n≤16` 带内、`n≥50` 带内**都不随 `n` 变** | `[实测]` | ① launch 常量（带内）、④ 若 `k` 在带内不变 | ③（若 `p ∝ n` 则带内应增长）、⑤⑥ |
| `A(B=3/4) / A(B=1) = 5.639` | `[模型]` | **仅** ①（逐矩阵 launch）或 ⑤（每矩阵 workspace）能产生 `∝B`；但两者都要**负截距**才拟合得上 ⇒ 见 §2.3 检验② | ②、⑦（预测与 `B` 无关） |
| ⇒ 结论 | — | **没有单一机制能同时解释全部三点** | ⇒ `A` 的 `B` 部分是**文献真空**（§8-⑦） |

## 附录 B：本文件相对任务书的两处**前提更正**（必须回传父 agent）

1. **`MAGMA` 没有 `magma_dsyev_batched`**（`[代码]` §1.2、§9-⑩⑪）。任务书 Q1 里「`MAGMA` 的 batched `magma_dsyev_batched`」这一项**无对象**；MAGMA 的批量族只有 LU/QR/Cholesky/三角解/SVD(J)。
2. **`n ≤ 32` 不是 `syevjBatched` 的手册限制**：手册的 `≤32` 只写在 `gesvdjBatched`（SVD）上；`syevjBatched` 条目无上界，A100 上 `n=8…512` 实测 `78/78` 成功、精度连续（`[官方]`+`[实测]*` §1.1、§9-③⑥）。**⇒ 「`n=32` 分界」这个坑比任务书说的还深一层：不止 PyTorch 有一行 dispatch，连「`syev` 批量有 `32` 限制」这个印象本身就是把 `SVD` 的边界串到了 `syev` 上。**
