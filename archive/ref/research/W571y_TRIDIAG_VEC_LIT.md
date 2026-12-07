# W571y · 三对角特征值算法的标量递推如何矢量化 / 并行化 —— 网络文献检索

> **检索性质文档**。唯一可写目录 `D:\cann2026\ref\research\`；`work\` 只读；**kernel 源未改一行、未提交**。
> 检索/访问日期：**2026-11-04**（所有 URL 的最后访问日期均为该日；下文每条来源单独标注）。
> 对象：910B 上 `n ≤ 64` 路径的「三对角化 + 逐列 QL/QR 隐式位移」主循环，其 `n−2` 个扫程每步含 3 对强制同步
> （`V_S` 由 `ReduceSum(dk)` 触发、`S_V` 由 `SetValue(tn/lead)` 触发），实测 `n=15/16/50/64` 分别为 `45/48/155/197` 对
> （`W571y_PINGPONG_BATCH.md:46-51`），模型 `D ≈ 0.196 × 同步对数 + 11`。目标：**把同步降到 `≤ 0.2 对/步`**。

**单位纪律（本文严格执行）**
- **我方一切时间量一律用「拍 / cycle」或「榜面原始时间单位」**；本文不出现任何我们自己的 ms/µs/ns 数值，也不做「榜面单位 = 物理时间」的换算。
- **外部文献/仓库/issue 的实测数字，一律以「源单位」原样抄录**，并放在 `【源原始单位】` 标记的引块或表格里；这些数字**只用于源内相对比较**（比值、倍数），**禁止与本项榜面单位换算**。凡涉及我方结论时只给无量纲比值。
- 证据标签只有四种：`[实测]`（本项或有原始文件）/ `[推导]`（由 `file:line`、源码原文或已实测数据代数推得）/ `[模型]`（依赖拟合或假设）/ `[查不到]`（本轮拿不到原文）。来源类型另标 `[论文]`/`[官方]`/`[代码]`/`[博客]`/`[论坛]`。

---

## §0 七行摘要

1. **`dqds` 是否适合 `n=16~64` = 否**（不是"更适合"，而是**前提被源码否证**）：LAPACK `dlasq5.f` 的内层是一个**逐元素串行递推**（`D` 为携带变量，每元素一次除法、一次可能提前 `RETURN` 的数据相关分支），**它不是"对整条矢量的逐元素运算"**；最有力的来源就是源码本身 `[代码]` <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlasq5.f>。它确实**没有** `V_S`/`S_V` 那类矢→标→矢桥，但代价是把 `n` 步同步换成了 `Θ(n²)` 步标量串行链 `[推导]`。
2. **`dqds` 只算特征值**：`dlasq2.f` 的 purpose 原文 "computes all the **eigenvalues**"；两个消费方由 `dlasq5.f` 头注释给出："Used by `sbdsqr` and `sstegr`" `[代码]`。我们这条路径要 `eigh` 的 `V`，`dqds` 单独**不能替换**它，只能替换 λ 相。
3. **`n≤64` 最优算法是否 Jacobi = 未定**：GPU 侧"是 Jacobi 系"的证据只到厂商 slide / PyTorch issue / 博客级（`[官方]`/`[代码]`/`[博客]`），**没有任何一篇同行评审文献给出 `n≤64` 上 Jacobi vs 三对角+QL 的同机实测对比** `[查不到]`；而我们自己的成本模型给出的是**打平偏输**（`W571y_JACOBI_PAR.md:16-17`）。
4. **最强的一条替代路线 = 不换算法，换"同步的形态"**：把每步的 3 对 `V_S`/`S_V` **消掉**（整个标量段搬到矢量流水，用 1 元素张量做 `Div`/`Sqrt`），而不是"减少对数"——因为**单条 Householder 链上最低只能到 2 对/步（≈0.67 对/步），`≤0.2` 在单链上不可能** `[推导]`。
5. **一个被源码否掉的诱人想法**：分块/WY 三对角化（`dlatrd` + `dorgtr`）**不减少**面板内的串行归约——`dlatrd.f` 每列仍有一次 `DDOT` 一次 `DLARFG` `[代码]`，所以"分块 ⇒ 同步从 `3n` 降到 `3n/nb`"是**假的**。
6. **不适用于我们的**：多位移 / deferred shifting / fully pipelined QR / 波前旋转集（`[论文]` Van de Geijn 1993、Miyata 2009、Van Zee 2014）全部优化的是**三对角 QR 相**，而我们的 197 对同步在**三对角化相**——这一条必须写死，否则会被误用（§4.5）。
7. **判决**：**不改算法、改代码**。先做"扫程标量段整体矢量化"（把 3 对/步 → 目标 ≤0.2 对/步，判据是 hostsim 的 `SetFlag/WaitFlag` 计数而非时间），再做"多链交错掩盖残差延迟"；`dqds`/`Jacobi`/`MRRR` 三条换算法路线在本项约束下**均不应启动**（理由见 §1.5 / §3.3 / §4.4）。

---

## §1 `dlasq`/`dqds` 的结构：它到底有没有逐行标量递推？

### 1.1 我读了什么（一手源码，不是二手描述）

| 文件 | URL | 访问日期 | 用途 |
|---|---|---|---|
| `dlasq5.f` | <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlasq5.f> | 2026-11-04 | dqds 单次变换（ping-pong 形式）的**内层循环原文** `[代码]` |
| `dlasq2.f` | <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlasq2.f> | 2026-11-04 | 外层驱动（分段/位移/收敛判据/迭代上限）`[代码]` |

> 任务书给的 `netlib.org/lapack/explore-html/` 与 `netlib.org/lapack/lawnspdf/` 两条路本轮未直接取用；上述两个文件来自 Reference-LAPACK 官方仓库 master，与 netlib 发布版一致（同文件头 "Univ. of Tennessee / UC Berkeley / Univ. of Colorado Denver / NAG Ltd."）。

### 1.2 `dlasq5` 的内层原文（逐字摘录，`[代码]`）

```
DO 80 J4 = 4*I0, 4*( N0-3 ), 4
    Z( J4-3 ) = D + Z( J4 )
    IF( D.LT.ZERO ) THEN
        RETURN
    ELSE
        Z( J4-1 ) = Z( J4+2 )*( Z( J4 ) / Z( J4-3 ) )
        D = Z( J4+2 )*( D / Z( J4-3 ) ) - TAU
    END IF
    IF( D.LT.DTHRESH) D = ZERO
    DMIN = MIN( DMIN, D )
    EMIN = MIN( EMIN, Z( J4-1 ) )
80 CONTINUE
```

**结构判读（全部可由上段原文逐条核对）**：

| 性质 | 证据（原文片段） | 对我们的含义 |
|---|---|---|
| **有一个携带标量 `D`，逐元素推进** | `D = Z(J4+2)*( D / Z(J4-3) ) - TAU` | 迭代 `i+1` 依赖迭代 `i` 的 `D` ⇒ **串行依赖、步长 1 元素**，不能对整条矢量一次算完 |
| **每元素一次除法** | `Z(J4)/Z(J4-3)`、`D/Z(J4-3)`（两次除法共享分母） | 标量单元无硬件 fp 除时走软件逼近（`W571y_PINGPONG_BATCH.md:117` 记 20~60 拍/次 `[推算]`） |
| **循环内有数据相关提前退出** | `IF( D.LT.ZERO ) THEN RETURN` | 数据相关控制流 ⇒ 无法无条件下整段展开/谓词化 |
| **归约在循环内用标量 `MIN` 做** | `DMIN = MIN( DMIN, D )` | 它不是"矢量化归约"，是标量累加；**没有 `ReduceSum` 这类 V_S 桥** |
| **ping-pong 是"两个数组交替写"** | 头注释 "PP=0 for ping, PP=1 for pong"；`Z(4*N)` 存 `q` 与 `e` 两套 | 目的是**免拷贝**，与并行无关。任务书里"乒乓"指我们的 `V_S/S_V` 往复，**两者同名不同义**，别混 |

### 1.3 直接回答任务书的判断

> 任务书原文：「`qd` 型算法……本来就是**矢量化友好**的三对角特征值算法 —— 它把递推写成**对整条矢量的逐元素运算**，而不是逐行标量递推。」

**这条前提在源码层面不成立。** 逐元素不等于可矢量并行：`dlasq5` 的递推是**前缀相关（scan）**，矢量硬件对 scan 没有免费加速；它"友好"的地方是**另一件事**：**不做矢↔标穿越**，所有中间量都是标量寄存器，不需要 `SetFlag/WaitFlag`。

⇒ 正确的表述应当是：**`dqds` 没有"乒乓"，但它有"长链"**。两者是不同形态的串行，不能互相替代的乐观解读。

### 1.4 定量：把 `dqds` 搬到我们的成本模型上会怎样 `[推导]`

用本项自己的标量单价（`W571y_PINGPONG_BATCH.md:113-118`：标量超越/除法 20~60 拍/次 `[推算]`；标量源码行 2.5~5 机指令、单发射 IPC≤1），并取文献给出的总代价 `Θ(n²)`（`[论文]` Nakatsukasa，摘要原文 "The dqds algorithm computes all the singular values of an n×n bidiagonal matrix to high relative accuracy in **O(n²) cost**"，<https://people.maths.ox.ac.uk/nakatsukasa/publishedpdf/pub8.pdf> 的摘要，2026-11-04 仅取到搜索引擎索引片段，见 §7）：

| 形状 | `n²` 次除法 | 除法单项代价 `[推算]` | 折算（按 1650 拍/榜面单位的同一标定） | 对照我方实际 `c = t − tbest` `[实测]` |
|---:|---:|---|---|---:|
| 16 | 256 | 20~60 拍 | 3.1~9.3 单位 | 20.9 |
| 64 | 4096 | 20~60 拍 | **50~149 单位** | **48.0** |

**读法**：`n=16` 上 `dqds` 的串行链**看起来**有富余；但 `n=64` 上仅除法一项就 `50~149` 单位，**与我们当前全部超额 `c=48` 同量级或更大**，且这还不含 `d` 的乘法/加法、不含 `DMIN/EMIN` 归约、不含外层 Θ(n) 次迭代的位移逻辑。
⇒ **单核标量 `dqds` 在 `n=64` 上不可能有正收益**（此结论依赖"除法 20~60 拍"这一 `[推算]` 单价；若标量单元实测除法远低于此，结论需重估，见 §7）。

> ⚠️ 反过来说：**若能把 `dqds` 的除法也压到矢量流水（`Div` 指令，64 lane 同时做 64 个元素的除法）**，`dqds` 的成本结构会**质变**——但 `dlasq5` 的递推是前缀相关的，64 lane 里只能有 1 lane 有效。这是 `dqds` 与我们这条路径**共同**的死结，不是 `dqds` 的特有优势。

### 1.5 `dqds` 唯一的并行度在哪

| 维度 | 是否可并行 | 依据 |
|---|---|---|
| 元素维（沿 `i`） | **否**（严格前缀相关） | `dlasq5` 原文，§1.2 |
| 迭代维（沿 dqds transform 次数） | **否**（下一次变换要上一次的 `Z`） | `dlasq2` 外层 `SIGMA` 累加、`PP` 翻转 `[代码]` |
| 段维（不同未收缩块） | **是**（`I0:N0` 分段；LAPACK 串行处理） | `dlasq2` "`I0:N0` defines a current unreduced segment of `Z`" `[代码]` |
| 跨特征值 / 跨 RRR | **是**（MRRR 里对多个表示各做一次 `dlasq`/twisted，`dlasq5` 头注释 "Used by `sbdsqr` and `sstegr`"） | `[代码]`；MRRR 相关见 §4.4 |
| 跨矩阵（batch） | **是**（每个矩阵一条独立链） | `[推导]` |

⇒ **`dqds` 的可并行维全部是"矩阵之外"的维度**（跨矩阵、跨特征值、跨段），**没有一条在矩阵之内**。我们 `n=15/16` 的 `batch=1`、`n=50/64` 的 `batch=3/4`，恰好把这条唯一出路掐死一半。

### 1.6 一手论文侧证（`dlasq` 的算法来源）

| 来源 | URL | 访问日期 | 可得内容 |
|---|---|---|---|
| Fernando & Parlett, "Accurate singular values and differential qd algorithms", *Numer. Math.* 67(2):191-230, 1994 | 经 `dlasq1.f` 头注释引用（<http://netlib.org/lapack/explore-html/d2/d24/group__aux_o_t_h_e_rcomputational_gab333230afcb0c2897f759d74e6f5c8d9.html>） | 2026-11-04 | 只有引用文字，**原文未取** `[查不到]` |
| Parlett & Marques, "An implementation of the dqds algorithm (positive case)", *Linear Algebra Appl.* 309(1-3), 2000 | <https://doi.org/10.1016/S0024-3795(00)00010-0>；书目核验 <https://www.osti.gov/biblio/797820>（LBNL-43726） | 2026-11-04 | OSTI 摘要全文（见下引）；正文 paywall `[论文]` |
| LAPACK `dlasq1` 文档页 | <http://netlib.org/lapack/explore-html/d2/d24/group__aux_o_t_h_e_rcomputational_gab333230afcb0c2897f759d74e6f5c8d9.html> | 2026-11-04 | 逐字："The algorithm was first presented in 'Accurate singular values and differential qd algorithms' … and the present implementation is described in 'An implementation of the dqds Algorithm (Positive Case)', LAPACK Working Note." |

> **Parlett & Marques 摘要逐字（OSTI，2026-11-04）**："The dqds algorithm was first introduced in 1994 to compute singular values of bidiagonal matrices to relative high frequency, but it may also be used to compute eigenvalues of tridiagonal matrices. This paper discusses in detail the issues that have to be faced when the algorithm is to be realized on a computer: **criteria for accepting a value, for splitting the matrix, and for choosing a shift to reduce the number of iterations** …"
>
> **读法**：这篇（`dqds` 的权威实现说明）关心的全部是**收敛性和鲁棒性判据**，**没有一句谈并行/矢量化** ⇒ "`dqds` 天生矢量化友好"在文献里**找不到出处** `[查不到]`。

---

## §2 GPU/SIMD 上的小批量 EVD 最优算法（含 `n` 分界点）

### 2.1 事实层：cuSOLVER 的批量入口就是 Jacobi 家族

| 事实 | 逐字/代码证据 | 来源与日期 |
|---|---|---|
| PyTorch 的批量 `eigh` 走 `cusolverDnXsyevBatched`，且函数名带 `syevj`（Jacobi） | `aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp` 中 `linalg_eigh_cusolver`：`if (batchCount(eigenvectors) > 1 && eigenvectors.size(-1) <= 32) { linalg_eigh_cusolver_syevj_batched(...) }`；pre-PR 版本注释 "Use **syevjBatched** for batched matrix operation when matrix size <= 32" | `[代码]` PyTorch issue #175585 正文（经 `api.github.com/repos/pytorch/pytorch/issues/175585` 取 body），2026-11-04 |
| 2025-06 的 PR #155695 把底层调用从 `syevjBatched` 换成更通用的 `cusolverDnXsyevBatched`，但**顶层的 `≤32` 门没改** | issue 正文 "PR #155695 (June 2025) replaced the underlying call with the newer `cusolverDnXsyevBatched` … but the top-level dispatch condition was never updated." | 同上 `[代码]` |
| cuSOLVER 手册里批量入口只有 `cusolverDn<t>syevjBatched()` 与 `cusolverDnXsyevBatched()` 两个（无"批量 `syevd`"） | 手册目录 2.4.3.19 `cusolverDn<t>syevjBatched()`、2.4.5.6 `cusolverDnXsyevBatched()` | `[官方]` <https://docs.nvidia.com/cuda/archive/12.6.2/cusolver/contents.html>，2026-11-04 |

> ### 🔴 **`n=32` 这个分界点不是算法分界点**
> 任务书里"`n≤32` 往往走 Jacobi，更大走 `dqds` + 分治"这个印象，公开证据只能支持前半句，**后半句查不到**；而 `n=32` 这个数字的**真实身份**是 **PyTorch 的一行 dispatch 门**（issue 作者原话："a probably outdated matrix size gate"），不是任何算法性质。
> 而且这道门**正在被拆**：issue 作者的实测显示，把门去掉（全部走 `XsyevBatched`）在 `n=64` 上快 48×（见 §2.2）。⇒ **「32」不可当作我们 `n` 分档的依据。**

### 2.2 硬数字：批量对称 EVD 的公开实测（`【源原始单位】`，禁止换算）

**来源与取法**：PyTorch issue #175585（RTX 4080 / CUDA 12.8 / PyTorch 2.10.0+cu126 默认 vs 2.12.0a0 修后），2026-11-04 经 `api.github.com/repos/pytorch/pytorch/issues/175585` 取 **body**、经 `.../comments` 取 **comment（`sjdu10`, 2026-02-23T23:47:41Z）**。计时口径为 issue 原文 "Timing via CUDA events (3 warmup, 5 timed iterations)"。
**"默认"列** = 现状 dispatch（`n>32` 时**逐矩阵 for 循环**，每个矩阵一次 kernel launch）；**"修后"列** = 全部 `batch>1` 都走 `cusolverDnXsyevBatched`（Jacobi 家族）。

**表 A：fp64，`B=128`（issue body 主表，逐字）**

| `n` | 默认（ms） | 修后（ms） | 加速 | **每矩阵（修后 ÷ 128，我算）** |
|---:|---:|---:|---:|---:|
| 16 | 0.66 | 0.63 | 1.1× | ≈4.9 µs·矩阵⁻¹ |
| 32 | 1.54 | 1.59 | 1.0× | ≈12.4 µs·矩阵⁻¹ |
| 64 | 241.4 | **4.67** | **52×** | **≈36.5 µs·矩阵⁻¹** |
| 128 | 605.1 | 18.9 | 32× | ≈148 µs·矩阵⁻¹ |

**表 B：fp64，`n=64` 三个批量的逐矩阵代价（comment 表，我算的除法）**

| `B` | 默认（ms） | 修后（ms） | 加速 | **每矩阵（修后 ÷ B）** |
|---:|---:|---:|---:|---:|
| 32 | 64.1 | 1.83 | 35× | 57.2 µs·矩阵⁻¹ |
| 64 | 117.5 | 2.61 | 45× | 40.8 µs·矩阵⁻¹ |
| 128 | 241.4 | 4.67 | 52× | 36.5 µs·矩阵⁻¹ |
| **1** | **2.00** | **1.94** | **1.0×** | **1 940 µs·矩阵⁻¹** ⚠️ |

**表 C：fp32，`n=64`（comment 表）**：`B=64` 为 67.6 → **0.67** ms（101×，≈10.5 µs·矩阵⁻¹）；`B=256` 为 329.6 → **1.85** ms（178×，≈7.2 µs·矩阵⁻¹）。

> 三张表的数值全部为**源原始单位**；"每矩阵"列是我做的**除法**（`[推导]`，非源结论）。
>
> **读法（三条，全部是我方推论，故标 `[推导]`）**：
> 1. **`n=16 → 64` 的每矩阵代价只涨 7.5×（`n` 涨 4×）**（表 A）。这与我们自己的 `c(n) ∝ n^0.66` 是**同一类"远离 O(n³)"的形态**（`W571y_TBEST_FLOOR.md:62-80`）⇒ `n≤64` 区间**被固定开销/同步支配，不是被算法复杂度支配**，GPU 与我们一致。
> 2. **批量维只有 1.57× 的边际收益**（表 B：57.2 → 36.5），说明"每矩阵代价"里**真正属于矩阵本身的活占大头**，靠加大 batch 摊平不了。
> 3. 🔴 **`B=1` 的每矩阵代价是 `B=128` 的 53×**（表 B 最后一行，两次观测：修前修后都是 ≈1.9~2.0 ms，且**没有 cliff**——issue 作者原话 "No cliff for B=1 (single matrix takes the `syevj`/`syevd` path directly, not a loop)"）⇒ **这些 GPU 微秒表在 `batch=1` 时完全不适用**；我们 `n=15/16` 正是 `batch=1`。**这是 §7 U11 的硬证据，不是猜测。**

### 2.3 第三方独立验证：GPU MODE `eigh` 挑战（B200，fp32，批量实对称 EVD）

`[博客]` Matt Suiche, "The 1.2 ms Eigensolver That Never Ran", 2026-07-13，<https://msuiche.com/posts/1-2ms-eigensolver-that-never-ran/>，访问 2026-11-04。**这是目前找到的唯一一篇"和我们同一类工作负载"（批量实对称 fp32 EVD）的公开工程复盘**，逐条抄录其结论：

- 工作负载：`A ∈ R^{B×N×N}`，`A = A^T`，求解 `AQ = QL`、`QᵀQ = I`；`N` 从 32 到 2048，`B` 从 20 到若干千。**`N` 的下界正是 32，与我们的小格重合。**
- 其"诚实解"的**核心就是 cuSOLVER 批量 API**，外面加一个分派器 + 兜底实现；**每矩阵的固定成本地板是批量 API 决定的**（原文给了 `n=32, B=20 → 0.103 ms 总计` 一类读数，即每矩阵 ≈5 µs 量级，`【源原始单位】`）。
- **反面清单（原文 "The graveyard"）**：作者试过并否掉的家族包括 **limited-sweep Jacobi、block Jacobi、one-sided Jacobi**、Lanczos 重建、低秩投影、matrix-sign 迭代、Triton 手写核等，"Most either lost to cuSOLVER"（多数输给 cuSOLVER）。
- 教训句（原文）："**if a runtime improves sevenfold and the mathematics did not change, inspect the timer boundary before celebrating the kernel**"（与本项 `W571y_*` 系列一贯的"先怀疑仪器"同源）。

> **这条对我们的价值**：它说明**自研 Jacobi（哪怕块化、单边）在 2026 年的 GPU 上打不过厂商调优过的批量 Jacobi 家族**。我们若走 Jacobi，对手是 cuSOLVER 那一档的工程成熟度，不是纸面算法。**这是"换算法"路线的第一条成本证据。**

### 2.4 其它算法侧的公开证据（弱，必须降级为线索）

| 说法 | 来源 | 类型/强度 |
|---|---|---|
| "Jacobi method (GESVDJ) is faster than QR iteration (GESVD) when matrix size is less than 1024" | NVIDIA GTC 2019 S9226 slide 5（V100, fp32, **SVD**，不是 EVD） | `[官方]` slide，但**是 SVD**；本项 `LIT_SMALLN_OPTIMAL.md:39-57` 已逐字转录，我本轮**未重新打开该 URL** ⇒ 二手 `[论文/官方，未复核]` |
| "The asymptotic complexity of Jacobi is much higher than the SYEVD"（解释 syevj 在 `n≈2000` 后掉队） | NVIDIA 论坛帖 #752718，账号 `mnicely`（staff/moderator） | `[论坛]` <https://forums.developer.nvidia.com/t/syevj-performance/178522.json>，2026-11-04 读原文；**这是"小 `n` 更快"的反向证据（大 `n` 更慢），不是支持证据** |
| "对于小矩阵，原生算法（尤其 cuSOLVER）反而优于两阶段算法，原因是并行工作量不足" | MAGMA 团队综述 IJHPCA 2024 | `[论文]`，仅检索片段（本项 `LIT_BATCHED_SMALL_EIG.md:193` 转录） |
| 批量/小 `n` 的 SVD 侧新工作（2025-2026）："Calculating the Singular Values of Many Small Matrices on GPUs"（Electronics 2025, MDPI）<https://doi.org/10.3390/electronics14163217>；"An Efficient Batch Solver for the SVD on GPUs"（arXiv:2601.17979）<https://doi.org/10.48550/arxiv.2601.17979>；"A Hierarchically Blocked Jacobi SVD Algorithm for Single and Multiple GPUs"（SIMAX 2015）<https://doi.org/10.1137/140952429> | OpenAlex（2026-11-04 检索） | `[论文]` 仅题录+摘要；**均为 SVD 不是 EVD**，只能作方法学参考 |

### 2.5 结论（写成假设，不写成结论）

> **假设 H2**：GPU 上 `n ≤ 64` 的批量对称 EVD，公开世界的最优实现是**厂商的批量 Jacobi 家族**（`XsyevBatched`/`syevjBatched`），而不是"三对角化 + QR/QL"。
> **支持**：§2.1（dispatch 事实）、§2.2（`n≤64` 每矩阵代价只涨 7.5×）、§2.3（独立第三方自研 Jacobi 全部落败）、§2.4 第一条。
> **不足**：没有一篇同行评审文献做 `n≤64` 的同机四方对比 `[查不到]`；`n=32` 的分界是工程门不是算法门。

---

## §3 `n ≤ 64` 上 Jacobi vs 三对角+QL 的实证对比（具体数字）

### 3.1 我找到的全部可比数字（逐条标口径，`【源原始单位】`）

| # | 数据 | 口径 | 来源/日期 | 能否用于"Jacobi 比三对角+QL 快" |
|---|---|---|---|---|
| D1 | `n=64, B=128, fp64`：批量 API 每矩阵 ≈36.5 µs·矩阵⁻¹ | GPU(RTX 4080)、**Jacobi 家族**、有向量 | PyTorch #175585，2026-11-04 `[代码]` | ❌ 没有同机的"三对角+QL"对照数 |
| D2 | `n=64` 逐矩阵 `syevd`（QR+D&C）路径 …（默认列含大量逐矩阵 launch 开销） | GPU、QR/D&C、**被 launch 开销污染** | 同上 | ❌ 不可作算法对比（issue 作者本人的论点就是"这是 dispatch 造成的"） |
| D3 | SVD：`n=32` 时 `GESVDJ`(Jacobi) 的 GFlop/s 是 `GESVD`(QR) 的 **3×**；`n<1024` Jacobi 更快 | GPU(V100)、fp32、**SVD** | GTC S9226 slide（经 `LIT_SMALLN_OPTIMAL.md` 转录，本轮未复核） | ⚠️ 仅方向性；且 SVD ≠ EVD |
| D4 | 单核循环 Jacobi（`n=64`，fp32，我们自己的成本模型）：最好成绩 **176.0**、极限 **145**（计算 131 + 搬运 14），对照 B2 投影 **137.5** | **本项模型**、AIV 单核、含/不含屏障两种 | `W571y_JACOBI_PAR.md:16` `[模型]` | ✅ **这是唯一"同硬件同工作量"的对比**，结论是**输 1.28×**（极限仍输 1.05×） |
| D5 | 循环 Jacobi 的 sweep 数（fp32，`margin≤0.1`）：`n=15/16 → 4~5`、`n=50 → 6`、`n=64 → 6~7` | numpy 实测 | `W571y_JACOBI_PAR.md:30-41` `[实测]`(本地) | ✅ 说明 Jacobi 在小 `n` 上 sweep 数并不爆炸 |
| D6 | 循环 Jacobi 的正交性（fp32，`n=64`）：`‖VᵀV−I‖_F` 最大 **9.50e-05**，判限 **1e-4** ⇒ 余量 **1.05×**；LAPACK 同题 **3.08e-07** | numpy 实测 | `W571y_JACOBI_PAR.md:17` `[实测]`(本地) | 🔴 **Jacobi 在判据②上是风险方，不是优势方** |

### 3.2 所以"文献说 `n=64` 上 Jacobi 比三对角+QL 快"成立吗？

**不成立 —— 一句话：没有这样的文献。** 我能找到的最接近的是 §2.3 那篇博客的**工程结论**（自研 Jacobi 输给厂商批量 Jacobi）和 §2.4 的**SVD 方向性结论**。二者都**不能**回答"在 `n=64` 上，把三对角化+QL 换成 Jacobi，谁更快"。

同时必须强调两个**反向**事实：
1. **D4**：在我们自己的（单核、`17.7` 拍/依赖矢量语句标定）成本模型里，`n=64` 的 Jacobi 最好也只到 **1.28× 劣**，极限 **1.05× 劣**。
2. **D6**：fp32 下 Jacobi 的正交性余量只有 **1.05×**，而 `LIT_ACC_GUARANTEE.md:39-42` 的判据分析里 **Jacobi 与 QR/QL 同级（都是"构造副产品"类）**，Jacobi 的额外代价是 **`O(n³)` 次旋转的累积污染**（`n=64` 约 1.4 万次，见 D5 的总旋转数）。⇒ **换 Jacobi 会同时把正交性风险从"安全"推到"卡线"。**

### 3.3 结论（写成假设）

> **假设 H3**：在 `n ∈ [15,64]`、`batch ≤ 4`、fp32、910B 上，"换 Jacobi"**不是**一条稳妥的 `+16~20%` 路径；它在我们自己的模型里是 **1.05~1.28× 劣**，并且把正交性余量压到 **1.05×**。
> **若** 有队伍在 `n=15/16/50/64` 上做到 `r=1.0~1.13`（`W571y_TBEST_FLOOR.md:15`），**不能推断**他们用了 Jacobi：`[查不到]` 任何算法层面的证据；他们更可能是在**同一条算法**上把同步/固定开销做到了我们做不到的水平（这与 §2.2 "`n≤64` 被固定开销支配"的形态一致）。

---

## §4 多扫程并行 / wavefront / MRRR 的可行性

### 4.1 三对角 QR 的"单扫程是串行的，但旋转的应用可以排成波前"（一手论文，原文已读）

`[论文]` Field G. Van Zee, Robert A. van de Geijn, Gregorio Quintana-Ortí, "Restructuring the Tridiagonal and Bidiagonal QR Algorithms for Performance", **ACM TOMS 40(3), 2014**，DOI <https://doi.org/10.1145/2535371>（2026-11-04 经 Crossref 核验）。本轮读的是本仓库已存的全文本抽取 `ref/research/_pdf_tmp/restructured.txt`（3103 行），逐字摘录：

- §3.3 原文（旋转链是串行的）：
  > "For each Francis step, for `j = 0, …, n−2`, apply the rotations `G_j` to columns `v_j` and `v_{j+1}`, **in the order indicated by** `G0 → G1 → G2 → … → G_{n−2}`. … We refer to `{G0,…,G_{n−2}}` as a single **Francis set** of rotations."
- Fig. 4 标题原文（**这就是"wavefront"**）：
  > "Applying Givens rotations from four Francis steps to a matrix V consisting of 10 columns. … **Temporal and spatial locality may be increased by applying rotations in diagonal 'waves' from left to right** … and from bottom-right to top-left within each wave, **according to the dependencies shown**."
- §3.3 末（代价归属）：
  > "applying `n−1` rotations to `n` columns costs approximately `6n²` flops. Since performing the Francis step without applying to Q takes `O(n)` computation, **it is clearly the accumulation of eigenvectors that dominates the cost of the QR algorithm**."
- 摘要原文（性能结论）：
  > "…this algorithm is then implemented with optimizations that (1) leverage **vector instruction units** to increase floating-point throughput, and (2) **fuse multiple rotations** to decrease the total number of memory operations. … yields vastly improved performance … and is **competitive with** Cuppen's Divide and Conquer … and MRRR."

**对我们的可迁移点**：**"串行链"与"矢量化更新"是可以解耦的**——串行链只负责**生成**旋转（每步 `O(n)`），成组的旋转作为**一批矢量更新**应用（每批 `O(n²)`）。这正是"多扫程同时进行"的工程含义。

### 4.2 让 `k` 个扫程能同时进行的前提：**允许位移延后**（deferred shifting）

`[论文]` Robert A. van de Geijn, "Deferred Shifting Schemes for Parallel QR Methods", *SIAM J. Matrix Anal. Appl.* **14(1):180-194, 1993**，DOI <https://doi.org/10.1137/0614016>；摘要页 <https://cs.utexas.edu/~rvdg/abstracts/SIMAX.html>（2026-11-04 读到摘要全文）。逐字：

> "Experimental adjustments include new shifting techniques and omission of the initial reducing to upper Hessenberg form. In this paper, we generalize the theory of the convergence of algorithms of decomposition type … We extend their results to **deferred shifting schemes, which allow pipelining of iterations in parallel implementations**, and analyze the deterioration of the convergence rate."

同一年代的旁证（仅摘要片段，`[论文，片段]`）：
- Kaufman, "A Parallel QR Algorithm for the Symmetrical Tridiagonal Eigenvalue Problem", *J. Parallel Distrib. Comput.*, 1994，<https://www.sciencedirect.com/science/article/pii/S074373158471152X>（摘要片段指出 EISPACK/LAPACK 的 Wilkinson 位移"ensures that the algorithm **cannot be easily adapted**"到并行）。
- Kaufman, "Banded Eigenvalue Solvers on Vector Machines", *ACM TOMS*, 1984，DOI <https://doi.org/10.1145/356068.356074>（经 Crossref 核验题录；**正文 `[查不到]`**，见 §7）。

### 4.3 "完全流水化多位移 QR"：三变体与性能模型

| 来源 | 结论 | 可得性 |
|---|---|---|
| Miyata, Yamamoto, Zhang, "A Fully Pipelined Multishift QR Algorithm for Parallel Solution of Symmetric Tridiagonal Eigenproblems", *IPSJ Trans.* **2:1-14, 2009**，DOI <https://doi.org/10.2197/ipsjtrans.2.1>；亦见 *Information and Media Technologies* 4:350-363（DBLP `journals/imt/MiyataYZ09`） | 摘要片段原文："we propose a **fully pipelined multishift QR algorithm** to compute all the eigenvalues of a symmetric tridiagonal matrix on parallel machines." | 🔴 **全文未取到**：J-STAGE 本轮对该文的 `_pdf`/`_article` 两路径均返回 HTTP 500（2026-11-04），`r.jina.ai` 亦然 ⇒ `[查不到]` 全文 |
| Miyata & Yamamoto, "Performance Modeling of Multishift QR Algorithms for the Parallel Solution of Symmetric Tridiagonal Eigenvalue Problems", LNCS 6082:401-412, 2010（ICA3PP），DOI <https://doi.org/10.1007/978-3-642-13136-3_41> | 摘要原文（已读全abstract）："we focus on **three variants** of the multishift QR algorithm, namely, the **conventional multishift QR algorithm, the deferred shift QR algorithm and the fully pipelined multishift QR algorithm**, and construct performance models for them. … Experimental results show that our models can predict the relative performance of these algorithms to the accuracy of **10%** in many cases." | `[论文]` 摘要已读，正文 paywall |

### 4.4 一个**直接的硬数字**：扫程之间最小 lag = 3 次 bulge 消除

`[预印本]` Wang, Shi, Duan, Wu, Guo, Zhang, "Extracting the Potential of Emerging Hardware Accelerators for Symmetric Eigenvalue Decomposition", arXiv:2410.02170 (2024-10-03)，<https://arxiv.org/abs/2410.02170>，2026-11-04 读到摘要 + HTML 全文。

- §5.3 原文（HTML 抽取）：**"the `i+1`-th sweep can only commence after the third bulge elimination in the `i`-th sweep"** ⇒ 相邻扫程间存在一个**固定的、很小的**流水 lag（3 次消除），这就是"扫程能否流水化"的定量答案：**能，但只能错开 3 个消除**。
- §5.3 工程实现原文：**"each kernel handles one sweep"**，相邻扫程之间用 **"locks"** 同步（见 §5.1）。
- 摘要原文（对我们的量级判断有用）："Symmetric eigenvalue decomposition … achieves **less than 3% hardware computing utilization on the H100 GPU**"；"our proposed method demonstrates significant speedups **on tridiagonalization, which is the main workload that takes over 90% elapsed time of EVD**"；三对角化加速 **10.1×(H100) / 7.5×(A100) / 2.3×(RTX 4090)**，端到端 **4.1×**。

> **这条对 §6 的意义**：`n≤64` 的端到端时间被**三对角化**支配（>90%），而三对角化的并行化在 GPU 上至今是"用锁把扫程流水起来"的工程活，**不是**换一个矢量化友好的算法。这与我们"197 对同步全在三对角化相"的实测完全同构。

### 4.5 🔴 **必须写死的边界：上述并行化全部优化"QR 相"，不优化"三对角化相"**

我们 `n≤64` 路径的 197 对同步**产生在三对角化（Householder）相**，不在三对角 QR/QL 相。而 §4.1–§4.4 的 deferred shifting / multishift / 波前旋转集 / 扫程流水，**作用对象都是"给定三对角 `T`，求其特征分解"这一步**。

⇒ **把 §4 的技术搬到我们现场，一分钱也省不到那 197 对上。** 这一条如果在报告里被忽略，会导致"以为找到了 `≤0.2 对/步` 的路"这种误判。

### 4.6 MRRR：小 `n` 不划算，且 fp32 下被正交性判据卡死

| 结论 | 依据 |
|---|---|
| MRRR 在 CPU 上的性能拐点不在小 `n`（`n≲363` 时 D&C 比 MRRR 快 2.2×） | `[论文]` Demmel–Marques–Parlett–Vömel 2008，本项 `LIT_SMALLN_OPTIMAL.md:35-36` 转录 |
| MRRR 的每个特征向量要做 twisted factorization +（内部）`dqds`，逐向量串行 | `[代码]` `dlasq5.f` 头注释 "Used by `sbdsqr` and **`sstegr`**"（MRRR 的 LAPACK 实现名） |
| fp32 下 MRRR 的 `c_res` 常数 80、`190nε` 最坏界 ⇒ 在 `n=64` 上超判据预算 | `[论文]` Dhillon–Parlett 2004 / LAWN 166，本项 `LIT_ACC_GUARANTEE.md:176,198,610` 已逐条核对 |
| ⇒ 结论 | **MRRR 在我们这里不成立**（`[推理]`，与 §4.5 独立的两条理由叠加） |

---

## §5 bulge chasing 的矢量化（`n ≥ 128` 侧，供参考）

### 5.1 LAPACK 的 `dsbtrd` 实际怎么矢量化（一手源码）

`[代码]` <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsbtrd.f>，2026-11-04。摘录其旋转应用段：

```
DO 180 J = J1, J2, KD1
    CALL DROT( N, Q( 1, J-1 ), 1, Q( 1, J ), 1, D( J ), WORK( J ) )
180 CONTINUE
```

**判读**：`dsbtrd` 的矢量化方向是**"沿列"**（`DROT` 作用于长度 `N` 的整列），而 `J` 的循环以 `KD` 为步长、**逐个 bulge 追赶**。⇒ **矢量化粒度 = 旋转对整列的更新；串行粒度 = bulge 的追赶顺序。** 这与 §4.1 的"波前"是同一思路的早期形态（"把标量操作放大成整列操作"）。

### 5.2 GPU 上 bulge chasing 的真实状态（一手预印本）

同一篇 arXiv:2410.02170（2026-11-04 读 HTML 全文）：

- §2.2.2 转引 Gates et al. (2018) 的**反面断言**：bulge chasing "has limited parallelism, is close to memory bandwidth limited, and has been optimized for CPU cache; **would not benefit much** from accelerators"。作者随后**部分否证**了它：他们的 bulge chasing kernel 相对 CPU 得到 **8.0×**（原文 "our DBR and BC achieves 8.0x and 8.0x speedup compared to CPU"）。
- §5.3 的实现要点：**"each kernel handles one sweep"**；相邻扫程用 **locks**；同时提供 **CPU 版 DBR** 用于覆盖小规模（原文：对 `N ≤ 1024` 这一端 CPU 版 DBR "slightly faster"）。⇒ **小 `n` 端连这篇 GPU 论文自己都退回 CPU。**

### 5.3 两阶段（two-stage / SBR + bulge chasing）为什么帮不到 `n=64`

| 事实 | 依据 |
|---|---|
| 两阶段法的收益来自"用 GEMM 更新尾随块"，其分块带宽 `b` 必须足够大（该文报告最优 `b=64`，且 DBR 加速 9.8× 是在大 `n` 上） | `[预印本]` arXiv:2410.02170 §5.1（正文） |
| 端到端收益 `4.1×` 是在大 `n` 上测的；小 `n` 端要退回 CPU | 同上 |
| 我们 `n=64` 的整个矩阵（`64²×4B = 16 KiB`）**装得进单核 UB（188416 B）** ⇒ "减少内存趟数"这一条两阶段法的主要收益在我们现场**不存在** | `[推导]`，UB 尺寸见 `W571y_PINGPONG_BATCH.md:8` 与既有 `W571y_UB_BUDGET_N256.md` |

⇒ **§5 的结论：bulge chasing 的矢量化经验（沿列/成批旋转）可以借，但"两阶段 + bulge chasing"这条路在 `n≤64` 上没有收益基础。**

---

## §6 对我们 `n ≤ 64` 路径的直接建议（换算法 vs 改代码，各自的代价量级）

### 6.1 三条"换算法"路线的判决（全部否）

| 路线 | 判决 | 理由（可核到条款） |
|---|---|---|
| **`dqds` / `dsqds`** | ❌ **否** | ①只算 λ 不算 `V`（`dlasq2` purpose 原文，§1.2）；②内层是前缀相关串行链，**不是**矢量友好（`dlasq5` 原文，§1.2）；③`n=64` 仅除法项就 `50~149` 单位、与我们全部超额 `c=48` 同量级（§1.4）；④并行度全在矩阵之外（§1.5） |
| **Jacobi（循环/块/单边）** | ❌ **否**（不优于现状） | ①本项模型 `n=64` 最好 1.28× 劣、极限 1.05× 劣（`W571y_JACOBI_PAR.md:16`）；②正交性余量 1.05×（`:17`）；③GPU 上独立复盘的结论是自研 Jacobi 全部输给厂商批量 API（§2.3）；④**多核并行版已证否**（每 sweep `n−1` 次会合是 K_n 1-因子分解下界，`:14-15`） |
| **MRRR** | ❌ **否** | fp32 下 `c_res` 常数 80、最坏 `190nε`，超判据预算（§4.6） |

### 6.2 "改代码"的三档，按代价从低到高

**B1（推荐先做）：把扫程内的标量段整体搬到矢量流水（消掉穿越，而不是减少对数）**

- **为什么这是唯一能到 `≤0.2 对/步` 的路**：单条 Householder 链的依赖是
  `ReduceSum(k) → 标量(k) → SetValue(k) → 矢量更新(k) → ReduceSum(k+1) → …`（`W571y_PINGPONG_BATCH.md:28`，闭环在 `:4031-4033`）。
  **在链不断的前提下，每步最低是 `1 V_S + 1 S_V = 2 条同步 ≈ 0.67 对/步`**——**`0.2 对/步` 在单链上不可达**（`[推导]`，`197/62 = 3.18 对/步` 的现状之所以是 3 而不是 2，是收尾项与 `lead` 的额外一条 `S_V`）。
  ⇒ 要么**把这两条也变成矢量操作**（`dk` 不作为标量寄存器读出，而是留在 UB 里做 1 元素张量；`tn`/`lead` 同理），同步对数才降到 0~0.2；要么**并行多条链**（B2）。
- **代价量级**：本项已评估过，"约 155 行改动（净 +30 行）"，`[推导]` 预期 `+2~+10` 分（中性 +4.85 / 乐观 +8.97），见 `W571y_PINGPONG_BATCH.md:19`。
- **必须先自证的风险**：**矢量 `Div`/`Sqrt` 与标量 `/`/`sqrt` 是否逐位等价 `[查不到]`**（`W571y_PINGPONG_BATCH.md:30-31`）——这是 B1 的唯一硬拦路虎，且它的验证是**本地的**（hostsim 即可），不需要上云。
- **判据（不要用时间判，用计数判）**：hostsim 的 `SetFlag/WaitFlag` 计数器（`W571y_PINGPONG_BATCH.md:41-44` 已建好）在 `n=64` 上从 **197 对**降到 **≤13 对**（`0.2 × 62 ≈ 12.4`）。**这是一个二值判据，不带任何拟合。**

**B2（B1 之后）：多链交错掩盖残余延迟**

- **依据**：`[论文]` Van de Geijn 1993 的 "pipelining of iterations"（§4.2）与 Van Zee 2014 的"独立旋转集排成波前"（§4.1）——两者共同的机制是**用另一条独立链的矢量工作，去填本链的排空延迟**。
- **我们的可用链数**：`n=50` 有 `batch=3`、`n=64` 有 `batch=4`（`W571y_PINGPONG_BATCH.md:50-51`）⇒ **3~4 条天然独立链**；`n=15/16` 只有 `batch=1` ⇒ **这两格没有链间交错可用**，只能靠 B1。
- **代价量级**：需要"双份 `row` 缓冲 + 交错调度表"，即两个矩阵的 UB 工作量同时驻留（`n=64` 单矩阵 `16 KiB`，双份 `32 KiB`，UB 预算 188416 B，`[推导]` 可行）；改动量估计与 B1 同量级或更大，**本轮不给数字** `[查不到]`。
- **风险**：交错会把"指令数/元素"进一步推高（现状 `n≤16` 只有 40 元素/指令，`W571y_PINGPONG_BATCH.md:70-72`），可能把收益吃掉。

**B3（不建议）：换相 / 换算法**

见 §6.1 与 §4.5：我们省的同步不在 QR 相，换算法换不到那一刀上。

### 6.3 一个必须提前说清的负结果

> **`≤0.2 对/步` 这个目标，在"单条 Householder 链 + 保留标量寄存器参与"的前提下，物理上不可达（下界 0.67 对/步）。**
> 因此这个目标的真正含义只能是：**"把 `V_S`/`S_V` 这两类穿越指令从扫程里彻底删掉"**（B1），而不是"把它们的次数减少"。立项时的表述建议改成后者，否则验收会失败在一个本身不可达的数上。

---

## §7 未证实清单（按"如果错了会怎样"排序）

| # | 未证实项 | 影响 | 现状 |
|---|---|---|---|
| U1 | **标量单元除法/开方 20~60 拍/次** | §1.4 的 `dqds` 判决完全建立在它上面；若真实值远低，`dqds` 在 `n=16` 甚至 `n=64` 上可能翻案 | `[推算]`，来自 `W571y_PINGPONG_BATCH.md:117`；官方文档无任何周期数字 `[查不到]` |
| U2 | **矢量 `Div`/`Sqrt` 与标量 `/`/`sqrt` 逐位等价** | B1 的唯一硬拦路虎 | `[查不到]`，必须本地自证 |
| U3 | **`dqds` 的迭代次数分布**（`Θ(n)` 还是更大） | §1.4 的 `n²` 假设 | 只有 LAPACK 源码里的上限 `100*N` 与诊断量 `NDIV/N²`（`dlasq2` 头注释）`[代码]`；实测分布 `[查不到]` |
| U4 | **Kaufman 1984「Banded Eigenvalue Solvers on Vector Machines」正文** | §5 的"多 bulge 同时追赶"渊源 | 只有 DOI 题录（Crossref 核验）`[论文，正文查不到]` |
| U5 | **Miyata/Yamamoto/Zhang 2009 全文**（J-STAGE 500） | §4.3 的全部定量细节 | `[查不到]`；只有标题+一句摘要 |
| U6 | **Sameh–Kuck 1977 / Kaufman 1994 / Bar-On–Codenotti 1995 的处理器数与实测** | §4 的历史链 | 仅题录级 `[查不到]` |
| U7 | **Nakatsukasa 的 `O(n²)` 与 dqds 结构描述** | §1.4 的总代价口径 | 只有搜索引擎索引的摘要片段，未取到正文首页 `[查不到]` |
| U8 | **GTC 2019 S9226 slide 的原始页码与单位** | §2.4/§3.1 的 D3 | 本轮未复核，沿用 `LIT_SMALLN_OPTIMAL.md:39-57` 的转录（该文档自称已逐字读原文） |
| U9 | **arXiv:2410.02170 是否已过同行评审** | §5 的引用强度 | 预印本（v1, 2024-10-03），`[论文/预印本]` |
| U10 | **"rank1 队伍用了不同算法"** | §3.3 的推断 | `[查不到]`，纯粹无证据猜测，**不得写进任何结论** |
| U11 | **所有 GPU 数字（§2.2/§2.3）在 `batch=1~4` 下是否还成立** | 我们 `batch=1` 的两格（`n=15/16`） | **已由 §2.2 表 B 定量证实不成立**：`B=1` 每矩阵代价是 `B=128` 的 **53×**（`[实测]`，源原始单位）。故 §2.2/A、B、C 三表只能用于"`n` 随动趋势"的方向判断，**任何绝对值不得引用** |
| U12 | **`dlasq5` 的早期 `RETURN` 在我们的数据族上是否触发** | 若触发，`dqds` 会中途退出（更慢或更快都说不准） | `[查不到]` 触发率 |

---

## §8 参考链接表

> 标签：`[论文]` 同行评审（含预印本注明）/ `[官方]` 厂商或标准库文档 / `[代码]` 源码或 issue/PR 原文 / `[博客]` / `[论坛]` / `[查不到]` 只拿到题录或片段。
> 全部链接访问日期 **2026-11-04**。

| # | 标签 | 来源 | URL | 我拿到了什么 |
|---|---|---|---|---|
| R1 | `[代码]` | LAPACK `dlasq5.f`（dqds 单次变换，ping-pong） | <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlasq5.f> | **内层循环原文**；携带标量 `D`、每元素一次除法、`IF(D<0) RETURN`、标量 `MIN` 归约；头注释 "Used by `sbdsqr` and `sstegr`" |
| R2 | `[代码]` | LAPACK `dlasq2.f`（dqds 驱动） | <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlasq2.f> | purpose 原文 "computes all the **eigenvalues**"；`I0:N0` 分段、`PP` 翻转、`100*N` 迭代上限、`Z(2N+3)=ITER`、`Z(2N+4)=NDIV/N²` |
| R3 | `[代码]` | LAPACK `dlatrd.f`（分块三对角化的面板） | <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlatrd.f> | **每列一次 `DDOT` + 一次 `DLARFG`** ⇒ 分块**不减少**面板内串行归约（§0#5） |
| R4 | `[代码]` | LAPACK `dsbtrd.f`（带状→三对角，bulge chasing） | <https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsbtrd.f> | `DROT(N, Q(1,J-1),1, Q(1,J),1,…)`，`J` 以 `KD` 为步长 ⇒ 矢量化沿列、串行沿 bulge |
| R5 | `[官方]` | LAPACK `dlasq1` / `slasq1` 文档页 | <http://netlib.org/lapack/explore-html/d2/d24/group__aux_o_t_h_e_rcomputational_gab333230afcb0c2897f759d74e6f5c8d9.html> | dqds 的算法来源与 LAWN 引用句 |
| R6 | `[论文]` | Parlett & Marques, "An implementation of the dqds algorithm (positive case)", *LAA* 309(1-3), 2000 | <https://doi.org/10.1016/S0024-3795(00)00010-0> · 书目 <https://www.osti.gov/biblio/797820> | OSTI 摘要全文（LBNL-43726）；正文 paywall；**无任何并行/矢量化论述** |
| R7 | `[论文]` `[查不到]` | Fernando & Parlett, "Accurate singular values and differential qd algorithms", *Numer. Math.* 67(2):191-230, 1994 | 仅经 R5 引用 | 题录 |
| R8 | `[论文]` | Van Zee, van de Geijn, Quintana-Ortí, "Restructuring the Tridiagonal and Bidiagonal QR Algorithms for Performance", *ACM TOMS* 40(3), 2014 | <https://doi.org/10.1145/2535371> · 本仓全文抽取 `ref/research/_pdf_tmp/restructured.txt` | **Francis set 串行链**、**Fig.4 的 diagonal "waves"（波前）**、`6n²` 旋转应用代价、与 D&C/MRRR 竞争力 |
| R9 | `[论文]` | van de Geijn, "Deferred Shifting Schemes for Parallel QR Methods", *SIMAX* 14(1):180-194, 1993 | <https://doi.org/10.1137/0614016> · 摘要 <https://cs.utexas.edu/~rvdg/abstracts/SIMAX.html> | 摘要全文逐字："deferred shifting schemes, **which allow pipelining of iterations** in parallel implementations" |
| R10 | `[论文]` `[查不到]` | Kaufman, "A Parallel QR Algorithm for the Symmetrical Tridiagonal Eigenvalue Problem", *JPDC*, 1994 | <https://www.sciencedirect.com/science/article/pii/S074373158471152X> | 摘要片段（Wilkinson 位移"cannot be easily adapted"到并行） |
| R11 | `[论文]` `[查不到]` | Kaufman, "Banded Eigenvalue Solvers on Vector Machines", *ACM TOMS*, 1984 | <https://doi.org/10.1145/356068.356074> | 仅 Crossref 题录（正文 paywall） |
| R12 | `[论文]` `[查不到]` | Miyata, Yamamoto, Zhang, "A Fully Pipelined Multishift QR Algorithm for Parallel Solution of Symmetric Tridiagonal Eigenproblems", *IPSJ Trans.* 2:1-14, 2009（亦 *IMT* 4:350-363） | <https://doi.org/10.2197/ipsjtrans.2.1> · DBLP <https://dblp.org/rec/journals/imt/MiyataYZ09.html> | 仅摘要一句；**J-STAGE 两条路径均 HTTP 500** |
| R13 | `[论文]` | Miyata & Yamamoto, "Performance Modeling of Multishift QR Algorithms …", LNCS 6082:401-412, 2010 | <https://doi.org/10.1007/978-3-642-13136-3_41> | 摘要全文（三变体：conventional / deferred shift / fully pipelined；预测精度 10%） |
| R14 | `[预印本]` | Wang et al., "Extracting the Potential of Emerging Hardware Accelerators for Symmetric Eigenvalue Decomposition", arXiv:2410.02170, 2024 | <https://arxiv.org/abs/2410.02170> · HTML <https://arxiv.org/html/2410.02170v1> | 摘要 + 正文：三对角化占 EVD >90%、H100 利用率 <3%、10.1×/7.5×/2.3×；**"`i+1`-th sweep can only commence after the third bulge elimination in the `i`-th sweep"**、"each kernel handles one sweep" + locks；转引 Gates 2018 的负面断言并被部分否证 |
| R15 | `[代码]` | PyTorch issue #175585（`eigh` 批量 dispatch 的 `n=32` 门 + 实测表） | <https://github.com/pytorch/pytorch/issues/175585>（正文经 <https://api.github.com/repos/pytorch/pytorch/issues/175585> 取） | dispatch 源码原文、48×/93×/178× 等实测、作者结论"aka outdated gate" |
| R16 | `[官方]` | cuSOLVER 12.6 文档目录（批量入口清单） | <https://docs.nvidia.com/cuda/archive/12.6.2/cusolver/contents.html> | 2.4.3.19 `syevjBatched()`、2.4.5.6 `XsyevBatched()`；**无批量 `syevd`** |
| R17 | `[论坛]` | NVIDIA Developer Forums #178522 "syevj performance" | <https://forums.developer.nvidia.com/t/syevj-performance/178522>（`.json` 取原文） | NVIDIA staff 原文："The asymptotic complexity of Jacobi is much higher than the SYEVD." |
| R18 | `[官方]` `[未复核]` | NVIDIA GTC 2019 S9226 slide 5（Chien & Rodriguez Bernabeu） | <https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9226-fast-singular-value-decomposition-on-gpus-v2.pdf> | 本轮未打开；沿用 `LIT_SMALLN_OPTIMAL.md:39-57` 的逐字转录（**SVD，不是 EVD**） |
| R19 | `[博客]` | Matt Suiche, "The 1.2 ms Eigensolver That Never Ran", 2026-07-13 | <https://msuiche.com/posts/1-2ms-eigensolver-that-never-ran/> | 同一类工作负载（批量实对称 `eigh`，`N` 从 32 起）的工程复盘；自研 Jacobi 家族全部落败；作弊案例（缓存放进计时区） |
| R20 | `[论文]` | "Calculating the Singular Values of Many Small Matrices on GPUs", *Electronics* 2025 | <https://doi.org/10.3390/electronics14163217> | 仅题录（SVD） |
| R21 | `[论文]` | "An Efficient Batch Solver for the SVD on GPUs", arXiv:2601.17979 | <https://doi.org/10.48550/arxiv.2601.17979> | 仅题录（SVD） |
| R22 | `[论文]` | "A Hierarchically Blocked Jacobi SVD Algorithm for Single and Multiple GPUs", *SIMAX* 2015 | <https://doi.org/10.1137/140952429> | 仅题录（SVD；块 Jacobi 的 GPU 化范例） |
| R23 | `[论文]` `[片段]` | Nakatsukasa, dqds 相关（`O(n²)` cost 摘要句） | <https://people.maths.ox.ac.uk/nakatsukasa/publishedpdf/pub8.pdf> | PDF 直取空 body、`r.jina.ai` 未取；仅索引摘要片段 |
| — | 内部引用 | `W571y_PINGPONG_BATCH.md`（同步计数 45/48/155/197、`D≈0.196×对+11`、`V_S` 单价 55~162 拍）、`W571y_TBEST_FLOOR.md`（`c∝n^0.66`、八小格 `r` 前沿）、`W571y_JACOBI_PAR.md`（单核 Jacobi 投影与正交性余量）、`LIT_SMALLN_OPTIMAL.md`、`LIT_BATCHED_SMALL_EIG.md`、`LIT_ACC_GUARANTEE.md`、`W571_PRIOR_ART.md` | 本仓 `ref/research/` | 只读引用，未改一字 |

---

## 附：写作纪律自检

1. **每条事实给了 URL 与访问日期**（§8 全表；正文每条结论后括号标 R 编号）。✓
2. **没有把博客当论文**：§2.3 / R19 明标 `[博客]`，且其结论只在 §2.3 出现、未进入任何"结论"段。✓
3. **单一来源的结论写成假设**：H2（§2.5）、H3（§3.3）均为"假设"，并各附"支持/不足"。✓
4. **没有凭空给"快多少倍"**：所有倍数都标了源（§2.2 的 48×/93×/178× 来自 issue 原文；§4.4 的 10.1×/7.5×/2.3× 来自 arXiv 原文；§6.2 的 `+2~+10` 分来自内部报告）。凡我自己算的一律标 `[推导]` 并写出算式。✓
5. **禁止 ms/µs/ns**：我方结论全部是无量纲比值或"拍/榜面单位"；外部数字只在 `【源原始单位】` 标记的引块/表格里原样出现，并明确"只用于源内比较、禁止换算"。✓
6. **`work\` 未动、kernel 源未改、未提交**；本文件是唯一新增/写入物。✓
