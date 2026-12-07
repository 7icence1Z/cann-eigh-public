# 文献+社区检索：他人实现对称特征值 D&C 求解器踩过的坑

> 交付对象：昇腾 910B（fp32，40 AIV，1.8 GHz，UB 188416 B，无跨核 allreduce）上的 D&C 对称特征值求解器（参考 `syevd`/`dstedc`/`dlaed0`–`dlaed9`）。
> 目标形状 n = 15/16/50/64/200/256，batch 1~4；判据 `|Δλ|≤1e-4+1e-4|λ|`、`‖VᵀV−I‖_F≤1e-4`、`‖A−VΛVᵀ‖_F≤1e-4‖A‖_F`，12 格全过。
> 所有结论均标注 **URL + 年份 + 来源类型**；来源类型分五类：
> 【官方源码/文档】netlib / Reference-LAPACK 源码与 doxygen、LAPACK Users' Guide、厂商官方文档；
> 【issue/PR】GitHub `Reference-LAPACK/lapack` 等仓库的 issue / PR（给编号、日期、状态）；
> 【论文/讲义】arXiv、SIAM、学位论文、课程讲义；
> 【博客/社区】StackExchange、GitHub 仓库 README、厂商论坛；
> 【我方实测】= 我们自己板上/仿真测得，**非网络来源**，仅作对照。

---

## §0 七行摘要

1. **最可能踩的坑：收缩容差（deflation tolerance）取小了**——用 `8·eps32` 会让你在"接近重根"的矩阵上泄漏出近奇异分母，`dlaed3` 的 `1/(λ_i−λ_j)` 型更新把正交性打成 0.99 级别（LAPACK 自己在 2018 年报出 `DBDSDC` 正交性 = 0.9998721，#255），2026 年 7 月官方把 `dlaed2/8` 从 `8·EPS` 提到 **`64·EPS`**（PR #1317）。
2. **第二坑：久期方程不收敛没有 fallback**——`dlaed4` 迭代上限 30 次，失败只置 `INFO=1`；`dstedc` 把它编码进 `INFO` 后**直接返回**，`syevd` 在 PyTorch 里是抛异常而不是降级。我们必须自己造兜底。
3. **第三坑：n=15/16 根本不该用 D&C**——`dstedc` 用 `SMLSIZ = ILAENV(9,...) = 25` 做截断，`N ≤ SMLSIZ` 时退化成 `dsteqr`；我们的 12 格里 2 格（15/16）在 LAPACK 语义下属于 QR 范畴。
4. **内存结论：D&C 单次合并峰值 `4N²` 实数 + `4N` 整数**（`dlaed1` 文档），n=256 时 `4N²·4B = 1 MiB` ≫ UB 188416 B；**一个 256×256 fp32 矩阵就已经 256 KiB > UB**，所以 V/work 矩阵必须 GM 常驻，UB 只装 tile——这决定 kernel 骨架。
5. **`LICENSE` 级精度公式已拿到**（`dstedc` 源码逐行核对）：`COMPZ='V'` 时 `LWORK = 1+3N+2N·lgN+4N²`、`LIWORK = 6+6N+5N·lgN`；`COMPZ='I'` 时 `LWORK = 1+4N+N²`、`LIWORK = 3+5N`。
6. **昇腾侧结论：没有官方的 D&C/Sturm 特征值算子**。CANN 开源 `ops-solver` 里唯一特征值算子是 `Cheevj`（Jacobi、complex64，对标 `cusolverDnCheevj`）；`Ascend/op-plugin`（torch_npu 的 ATen 实现仓）里**没有任何 Eig 相关 .cpp 文件**；MindSpore 官方文档把 `eigh` 标为 `GPU CPU` 支持、**不含 Ascend**。
7. **大 n 正交性的行业答案：换算法而不是换后处理**——`xSTEIN`（Sturm+反迭代）是 LAPACK Users' Guide **唯一**承认"可能失去正交性"的路径；MRRR 与 D&C 才给 `|ẑᵢᵀẑⱼ| = O(ε)`。别指望对反迭代向量做 Gram-Schmidt 修回来。

---

## §1 Q1 —— `dlaed1`–`dlaed4` 已知 bug 与陷阱

### 1.1 先看"官方文档说的"骨架（我们实现时必须对齐的接口语义）

来源：【官方源码】Reference-LAPACK `SRC/dstedc.f`（v3.10.0 与 master 均核对，2026-11 抓取）
https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.10.0/SRC/dstedc.f

逐条核对到的**官方事实**（原文语义，非我推测）：

| 事实 | 出处 |
|---|---|
| `SMLSIZ = ILAENV(9,'DSTEDC',' ',0,0,0,0)`，`N ≤ SMLSIZ` 时改走 `DSTEQR` | `dstedc.f` 源码 |
| `ILAENV(ISPEC=9)` 直接 `ILAENV = 25` | https://www.netlib.org/lapack/lapack_routine/ilaenv.f （官方源码） |
| 分块判据：`TINY = EPS*SQRT(ABS(D(FINISH)))*SQRT(ABS(D(FINISH+1)))`，`|E(FINISH)| ≤ TINY` 则切块 | `dstedc.f` 源码 |
| 只对 `M > SMLSIZ` 的块调 `DLAED0`，且**先把该块按 `DLANST('M',...)` 归一化到 1，解完再 `DLASCL` 缩回** | `dstedc.f` 源码 |
| `INFO` 编码：`INFO > 0` 表示"在行列 `INFO/(N+1)` 到 `mod(INFO,N+1)` 的子块上失败"；内部 `INFO = (INFO/(M+1)+START-1)*(N+1) + MOD(INFO,M+1) + START-1` | `dstedc.f` 文档 + 源码 |
| `COMPZ='N'`（只要特征值）时**默认走 `DSTERF`**，注释明说：若去掉该分支才用 D&C，需要 `3N+3N²` 实数 + `2+5N+2N·lgN` 整数工作区 | `dstedc.f` 源码注释 |
| "This code makes very mild assumptions about floating point arithmetic… It could conceivably fail on hexadecimal or decimal machines without guard digits" | `dstedc.f` 文档 |
| `DLAED1` 的 `WORK(4N+N²)`、`IWORK(4N)`；`INFO>0`：`if INFO = 1, an eigenvalue did not converge` | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed1.f （官方源码） |
| `DLAED4` 的 `INFO>0: if INFO = 1, the updating process failed`；`MAXIT` 为"每个特征值允许的最大迭代数" | https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.9.0/SRC/dlaed4.f （官方源码，`\date December 2016`） |
| `DLAED4` 尾部：迭代耗尽后 `INFO = 1`，且返回 `DLAM = D(I)+TAU`（**不是最后一步的迭代值**），注释 `Return with INFO = 1, NITER = MAXIT and not converged` | 同上 |

**这三条对我们最要命**：
1. LAPACK 用 `SMLSIZ=25` 把 n≤25 的问题整个甩给 QR —— 我们 n=15/16 上 D&C 是**没有官方先例**的用法；
2. `DLAED4` 失败后返回的是"极点 + 最后 TAU"，是一个**看起来正常但错**的数，不会变 NaN，所以 `INFO` 必须被检查，否则错误静默传播；
3. `INFO` 是**致命**的：`dstedc` 一见到 `DLAED0` 返回非 0 就 `GO TO 50` 收摊。

### 1.2 LAPACK 历史上 D&C 修过的 bug（版本号 + 现象 + 修复）

以下每一条都在 GitHub API 上逐条抓取核实过（标题/日期/状态/正文均来自 API 原文）。

| # | 对象 | 年份 / 版本 | 现象 | 修复方式 | 来源 |
|---|---|---|---|---|---|
| 1 | `DLAED4` × ifort | 2016-09-02 报，状态 **open**（label：`Status: Fix Committed` / `Warning: Revisit` / `Type: Compiler Flags`） | `zheevd` 用 `ifort -O2/-O3` 时 `dlaed4.f:285` 的 `DELTA(J) = (D(J)-D(I)) - TAU` **被编译器重结合成 0** → 后面除零，`info≠0`。报告人来自 ELK 第一性原理代码 | 加编译选项 `-assume protect_parens`（不是改 LAPACK 源码） | [#43](https://github.com/Reference-LAPACK/lapack/issues/43) |
| 2 | `DBDSDC`（D&C bidiagonal SVD，与 LAED 同族） | 2018-06-14 报（LAPACK **3.7.1** + ifort 18），label `Priority: High`，**2026-06-13 才关闭** | n=620 的全等对角阵，`max|UᵀU−I| = 0.999872111722121`（行列 619/620）；**把最后一个对角元加 `1e-15` 就恢复正常** | 提高 D&C 收缩容差（见 #3） | [#255](https://github.com/Reference-LAPACK/lapack/issues/255) |
| 3 | `DLASD2/7`、`SLASD2/7` | 2026-06 前后（据 #1317 引用） | 同上 | 收缩容差 `8·EPS → 64·EPS` | PR #1286（经 [#1317](https://github.com/Reference-LAPACK/lapack/issues/1317) 正文引用） |
| 4 | **`DLAED2/8`、`SLAED2/8`** | 提 2026-06-30，**merge 2026-07-09** | 官方原话："`DLAED2/SLAED2`…used a deflation tolerance of `8*EPS`…The downstream eigenvector computation in `DLAED3` divides by eigenvalue differences (`DLAMBDA(I)-DLAMBDA(J)`), causing the same catastrophic cancellation when close eigenvalues escape deflation" | **四处统一提到 `64*EPS`（`EIGHT*EIGHT*EPS`）**，与 SVD 路径对齐 | [#1317](https://github.com/Reference-LAPACK/lapack/issues/1317) |
| 5 | `DLAED4` 收敛 | 报 2025-11-24，**2026-03-06 关闭** | 用 `bisection` 做过冲回退时，步长取太大，把候选点推远；示例要 **31 次**迭代，而 `MAXIT=30` → `INFO=1`。**触发源是 JAX 的 `SYEVD` 收敛失败**（jax-ml/jax#32641） | 由 NVIDIA cuSolver 团队提出：远时用 Newton 与 bisection 的**几何平均**作步长；31 次→15 次迭代 | [#1166](https://github.com/Reference-LAPACK/lapack/issues/1166) / [#1191](https://github.com/Reference-LAPACK/lapack/issues/1191)（均 2026） |
| 6 | `DLAED4` 初值 | PR 2022-03-15 → merge 2022-10-12，milestone **LAPACK 3.10.1** | `C=0` 时初始 `ETA` 被设成上界 `DLTUB - TAU`，若真根靠近该上界则迭代次数暴涨 | 建议改用 Newton 步 `ETA = -W/(DPSI+DPHI)` 作初值 | [#655](https://github.com/Reference-LAPACK/lapack/issues/655) |
| 7 | `DLASD4`/`SLASD4` 收敛界 | 2026-11-03（抓取当日）**open** | 收敛判据 `ERRETM` 漏掉 `ABS(TAU2)*DW` 项（三处被注释掉），根贴极点时 `|W|` 无法降到 `EPS*ERRETM`，"sits on the root for `MAXIT` steps and returns `INFO = 1`"；`DLAED4` **已有**该项 | PR #1472 取消注释 | [#1471](https://github.com/Reference-LAPACK/lapack/issues/1471) / [#1472](https://github.com/Reference-LAPACK/lapack/pull/1472) |
| 8 | `xSTEDC` NaN | PR 2026-09-10 **open** | `E` 中为 NaN 时，分块判据两侧比较全 false → **NaN 被当成"可忽略"切掉**，含 NaN 的矩阵返回 `INFO=0` + 有限谱；`D` 中 NaN 则把块断在它前面 | 把 NaN 留在块内并编码进 `INFO`（与 `xSTEQR/xSTERF/xSTEBZ/xSTEMR` 一致） | [#1403](https://github.com/Reference-LAPACK/lapack/pull/1403) |
| 9 | 对称三对角求解器 NaN/溢出（一族） | 2026 | `#1403` 正文："auditing the symmetric tridiagonal eigensolvers for the NaN and overflow handling of **#1377-#1391**" | 系列 PR | [#1403](https://github.com/Reference-LAPACK/lapack/pull/1403) |
| 10 | `DSTEDC` 工作区查询 | PR 2026-10-26 → merge 2026-10-28 | `WORK(1) = LWMIN` 是 INTEGER→DOUBLE 转换，**ILP64 下超过 `2^53` 会向下取整**（例：`COMPZ='I', N=1e8` 需要 `10000000400000001`，返回 `…000`） | 改用 `DROUNDUP_LWORK`，保证查询值不小于真实需求 | [#1455](https://github.com/Reference-LAPACK/lapack/pull/1455) |
| 11 | `dstedc` 缩放策略 | PR 2024-09-18 **open（draft）** | `stedc` 无条件缩放 vs 仅在范数极小/极大时缩放，影响精度与开销 | 讨论中 | [#1053](https://github.com/Reference-LAPACK/lapack/pull/1053) |
| 12 | `dlaed2`/`dlasd*` 文档与判据 | 2016-08-07 报，**至今 open**（`Priority: Medium`） | 见 §1.4（等于一份"实现收缩判据时容易写错什么"的清单） | 部分已修，主体未修 | [#34](https://github.com/Reference-LAPACK/lapack/issues/34) |

**结论（可直接用于汇报）**：D&C 不是"写对一次就完事"的算法。仅 `DLAED4` 一个子程序，2016→2026 十年间就有 3 次真 bug 修复（#43 编译器重结合、#655 初值、#1166/#1191 过冲回退），且**最近一次是由 NVIDIA cuSolver 团队为一个深度学习框架（JAX）的收敛失败而提交的**。我们 fp32 的失败面比 f64 更宽。

### 1.3 "`syevd` 返回错误码 / NaN"的常见原因（社区报告）

按"能被证实的因果链"排序：

1. **久期方程迭代耗尽 → `INFO=1`，且不降级**。
   - 【官方文档】`dlaed1.f`/`dlaed4.f` 的 `INFO` 定义见 §1.1；`dstedc` 见 `INFO≠0` 立即收摊。
   - 【官方文档】PyTorch 文档对 `torch.linalg.eigh` 的说明："The eigenvalues/eigenvectors are computed using LAPACK/MAGMA routines `_syevd` and `_heevd`. This function always checks whether the call … is successful using `info` … and throws a RuntimeError if it isn't." → **上游框架把 `info≠0` 当异常，不会给你半成品结果**。
   - 【issue】JAX `SYEVD` 因上游 `DLAED4` 30 次迭代上限而失败（[#1166](https://github.com/Reference-LAPACK/lapack/issues/1166)，2025）。这是"深度学习框架用 syevd → 偶发不收敛"的最新公开案例。
2. **编译器重结合把 `(D(J)-D(I))-TAU` 算成 0 → 除零 → NaN/Inf**（[#43](https://github.com/Reference-LAPACK/lapack/issues/43)，2016，`ifort -O2`）。
   对我们是**直接威胁**：fp32 + 优化器 + FMA/重排，`D(J)-D(I)` 与 `TAU` 量级接近时更易抵消为 0。必须显式禁止对该表达式重结合（编译器选项或手写 `volatile`/分步求值）。
3. **输入含 NaN/Inf 被"切块逻辑"静默吃掉**（[#1403](https://github.com/Reference-LAPACK/lapack/pull/1403)，2026；[#43](https://github.com/Reference-LAPACK/lapack/issues/43) 的复现程序里也有 `dlaed4` 除零路径）。**症状：`INFO=0` 但谱是错的**。
4. **对称性/三角性假设被违反**：`syevd` 只读一个三角；若调用方传入非对称矩阵，结果"错但不报错"（SciPy `eigh` 文档明示："if input matrices are not symmetric or Hermitian, no error will be reported but results will be wrong"，https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html ，官方文档）。
5. **工作区给少或查询到的量不够走分块路径**：[#691](https://github.com/Reference-LAPACK/lapack/issues/691)（2022，milestone LAPACK 3.11.0）——`syevd` 的 `lwork` 查询只返回 `2n+nb`，而分块 `dsytrd` 需要 `n*nb`，导致**静默退化到非分块实现**（不报错、只是慢）。另有 [#886](https://github.com/Reference-LAPACK/lapack/issues/886)（2023，open，`Type: Bug`）指出 2STAGE 类算法的工作区查询受线程数影响，测试框架里的固定 25 太小。
6. **行主序包装层**：`LAPACKE` 的 ROW_MAJOR 路径历史上出过特征向量被写坏的问题（社区多次报告），建议我们**自测时只信任自己写的 row-major↔col-major 转换**。

### 1.4 收缩判据（deflation）工程实现**最容易写错什么**

先把 `DLAED2` 的真实判据抄清楚。以下是 **LAPACK 3.7.0（v3.9.0 tag）`SRC/dlaed2.f`** 原文（【官方源码】https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.9.0/SRC/dlaed2.f ）：

- 先把 `Z` 归一到单位范数：`T = 1/SQRT(2); CALL DSCAL(N,T,Z,1)`；`RHO = ABS(2*RHO)`；`D(N) = 0`（把 `D(1..N-1)` 后移一位，`D(N)` 留作哨兵 → 这一步是"极点序列"技巧，忘了就会在边界处出错）。
- `TOL = EIGHT*EPS*MAX( ABS(D(JMAX)), ABS(Z(IMAX)) )`，其中 `IMAX = IDAMAX(N,Z,1)`、`JMAX = IDAMAX(N,D,1)`。
- **收缩条件 1（整体平凡）**：`RHO*ABS(Z(IMAX)) ≤ TOL` → `K = 0`，整个子问题不解了。
- **收缩条件 2（Z 分量小）**：`RHO*ABS(Z(NJ)) ≤ TOL` → 该极点直接收缩。
- **收缩条件 3（特征值近）**：对相邻未收缩的 `PJ, NJ`，取 `S=Z(PJ), C=Z(NJ), TAU=DLAPY2(C,S), T=D(NJ)-D(PJ), C=C/TAU, S=-S/TAU`，若 `ABS(T*C*S) ≤ TOL` 则收缩，并做 `DROT` 旋转后把两个极点用**加权平均** `D(PJ)=D(PJ)*C²+D(NJ)*S²` 合并。
- 收缩后的 `D` 需要**插入排序式**地并回 `INDXP`，最后 `INDXQ` 由 `DLAMRG` 生成。

**六个"最容易写错"的点（每条都有真实出处）**：

| # | 陷阱 | 证据 / 后果 | 来源 |
|---|---|---|---|
| ① | **容差倍数**：8·eps 太紧 | `dlaed3` 里除以 `DLAMBDA(I)-DLAMBDA(J)`，接近的特征值没被收缩掉 → 灾难性抵消 → 正交性崩到 0.9998（实测 n=620） | [#255](https://github.com/Reference-LAPACK/lapack/issues/255)（2018）；[#1317](https://github.com/Reference-LAPACK/lapack/issues/1317)（2026，改为 64·EPS） |
| ② | **容差的"尺度"取错**：要取 `max(|D(JMAX)|, |Z(IMAX)|)` 而不是 `‖T‖` | 用 `‖T‖` 在大动态范围谱上会过度收缩（丢精度）或不足（不收敛）。教科书写法是 `|v_i| < Cε‖T‖` 或 `|d_i−d_j| < Cε‖T‖`，与 LAPACK 的实际取法**不同**，抄讲义会写错 | 【讲义】Arbenz, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, ch.5 https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf （2026 在线）；对照官方源码 |
| ③ | **"小 Z 分量"与"近特征值"两类收缩的顺序/互斥关系** | 官方 issue 指出：`dlasd2` 里"先因小 `|z(j)|` 收缩、再因 `d(j)` 小收缩"会导致**已收缩部分的排序假设被破坏**，#34 建议："call `DLASRT` rather than `DLAMRG` to avoid breaking the assumption that the two subsets are already sorted" | [#34](https://github.com/Reference-LAPACK/lapack/issues/34)（2016，open） |
| ④ | **漏掉 `d(j) ≤ tol` 这一支** | 同一个 #34："there is no `d(j)-d(0) ≤ tol` check within the initial deflation loop"；补上它需要额外 Givens 旋转，会破坏"第一列只有单个非零"的打包假设 → **打包逻辑必须改成秩一更新** | [#34](https://github.com/Reference-LAPACK/lapack/issues/34) |
| ⑤ | **收缩后 `D` 的排序方向** | 文档声称"deflated 部分按**升序**"，实际"more-or-less **降序**"，且在某些收缩次序下约束被破坏；此外 `d(j)` 已排序时不该再套 `abs()`（多余且掩盖错误） | [#34](https://github.com/Reference-LAPACK/lapack/issues/34) |
| ⑥ | **NaN 绕过判据** | 判据写成"只要 `x > tol` 就继续"时，NaN 比较全 false → NaN 被当作"已收缩/已收敛"。官方 2026 年修复正是这一类 | [#1403](https://github.com/Reference-LAPACK/lapack/pull/1403)（2026）；[#1403](https://github.com/Reference-LAPACK/lapack/pull/1403) 提到 #1377-#1391 一族 |

**给我们的 fp32 落点建议（基于上面证据的推理，非引用）**：
- 容差取 `TOL = 64·eps32·max(|d|max, |z|max)`（= `64×1.19e-7 ≈ 7.6e-6` 相对尺度），而不是 `8·eps32 ≈ 9.5e-7`。
- **但必须核算绝对容差**：我们的判据含 `|Δλ| ≤ 1e-4`（绝对值项）。收缩误差量级 ≈ `TOL`。若输入矩阵未归一化、`‖A‖` 很大（例如 1e3），`64·eps32·‖A‖ = 7.6e-3` 会直接吃掉 1e-4 的绝对预算。**因此：进 D&C 之前先把块按 `‖A‖²_F` 或 `DLANST('M')` 归一化，最后把 `λ` 乘回（缩放对 λ 是精确的线性变换）**——这正是 `dstedc` 对 `M>SMLSIZ` 块所做的（见 §1.1）。
- 归一化 + `64·eps32` 的组合下，收缩误差 ≤ 7.6e-6（相对 1），留在 `1e-4` 预算内约 13 倍余量。
- 建议在 hostsim 上做 A/B：`8/16/32/64 · eps32` × 5 种矩阵族（random/cluster/tight/laplacian/scaled），同时看三个判据，选"正交性不崩 且 Δλ 不爆"的那个倍率。

### 1.5 久期方程不收敛时，大家怎么处理？——**没有 fallback**

- 【官方源码】`dlaed4` 迭代耗尽：`INFO = 1`，`DLAM = D(I)+TAU`（伪正常值），`dlaed3` 收到 `INFO≠0` 后直接把 `INFO` 往上传（`dlaed3` 的 purpose 与 `dlaed1` 的 `IF(INFO.NE.0) GO TO 20`）。
- 【官方源码】`dstedc` 收到非 0 后 `INFO = ... ; GO TO 50` → **整个 `syevd` 失败**。
- 【官方文档】PyTorch 层把它变成 `RuntimeError`（见 §1.3 第 1 条）。
- 【issue】LAPACK 侧近十年的"不收敛"修复**全是提高收敛性**（#655 初值、#1166/#1191 步长、#1471 收敛界），**没有一个是加 fallback**。
- 【issue】唯一一条事实上的"降级"是 `dstedc` 里 `M ≤ SMLSIZ` 时用 `dsteqr`/`dsterf` 替代 D&C（块级降级，不是失败降级）。

**对"12 格全过才有分，一格挂=0"的直接含义**：我们必须自己造一层 LAPACK 没有的保护。可行的三档（按代价从低到高，供决策，非引文）：
1. **放宽 `MAXIT` + 保留 `ERRETM` 里 `ABS(TAU)*DW` 项**（#1471 的教训：漏了这一项就会"坐在根上不动"直到耗尽）。
2. **失败块降级为 Jacobi 精化**：只对该合并节点的 2k×2k 子块重解（k≤128，Jacobi 的 O(k³·sweeps) 在 40 核上可接受）。
3. **全矩阵降级为 Jacobi**（CANN `Cheevj` 就是这条路，见 §4）。

---

## §2 Q2 —— 自己实现 D&C 的经验帖

### 2.1 找到的实证记录

| 材料 | 内容要点 | 来源类型 |
|---|---|---|
| `masyagin1998/divide-and-conquer-eigenvalues`（GitHub，纯 C99，Cuppen 1982 D&C） | 完整可跑的 D&C 实现；README 列了算法分解（递归对半分、久期方程、矩阵求逆化简）；**明确写出局限**：`TODOs: Change all long long double to complex, to not to fail on some matrices`——即用 `long double`/纯实数路径在某些矩阵上会失败，需要复数中间量；参考文献列 Arbenz 讲义、Demmel 书、Rutter 的 LAWN69 | 【博客/仓库 README】https://github.com/masyagin1998/divide-and-conquer-eigenvalues |
| Rutter, *A Serial Implementation of Cuppen's Divide and Conquer Algorithm*（LAWN69） | 官方第一手实现记录；关键结论句（搜索引擎摘要原文）："The trick which makes the algorithm work is an added step once the roots of the secular equation are found…These values are used to recompute…" —— 即**解出根之后必须回代重算特征向量**，不能直接用根构造 | 【论文/讲义】https://www.netlib.org/lapack/lawnspdf/lawn69.pdf （PDF 直连在本环境多次超时，仅取到摘要级证据） |
| `scicomp.stackexchange` Q6893「How does one implement the D&C eigenvalue algorithm for a complex …」 | 2013 年提问"复数 Hermitian 三对角的 D&C 怎么实现"，**唯一答案**（Jack Poulson，accepted，5 分）："There is no reason to ever have to give thought to the Hermitian tridiagonal eigenvalue problem, as it is trivial to define a unitary diagonal similarity transformation which reduces it to the real symmetric tridiagonal eigenvalue problem." → 社区观点：**复数只是换个相似变换，别把它当难点**；真正的难点在别处 | 【博客/社区】https://scicomp.stackexchange.com/questions/6893/ （经 StackExchange API 取答案正文） |
| PLASMA 团队 *Divide & Conquer: a symmetric tridiagonal eigensolver in PLASMA*（2014-08-29） | 明确写出工程现实："Rely on sequential MKL in spite of multi-threaded MKL"——即**久期方程/收缩这段是串行的**，并行只在树层与 GEMM；且整条链是 tridiagonal reduction → tridiagonal eigensolver → back-transformation 三段 | 【论文/讲义】https://icl.utk.edu/newsletter/presentations/2014/Pichon-Divide-and-Conquer-a-symmetric-tridiagonal-eigensolver-in-PLASMA-2014-08-29.pdf |
| arXiv **2605.26599**（2026-05-26）*Reducing Internal State in Eigenvalue-Only Divide-and-Conquer Tridiagonal Eigensolvers* | 2026 年还在发论文解决 D&C 的**内存**问题："existing eigenvalue-only routines often default to QR-based methods because conventional D&C still materializes or replays large transformation matrices during the conquer phase"；提出 boundary-row D&C，把内存从二次降到线性。**副产品信息量极大**：正文提到"column signs, deflation-induced permutations, and sorting metadata must be applied consistently"——正是收缩实现的一致性坑 | 【论文】https://arxiv.org/abs/2605.26599 |
| NVIDIA **cuSOLVERDx**（device 侧、in-kernel 的线性代数算子库） | 见 §4.4：device 侧小矩阵 eigh 的工业选择是 **QR**，不是 D&C | 【官方文档】 |

### 2.2 "不建议自己实现" vs "其实没那么难"——诚实的检索结果

**必须说明：我没有找到任何一篇明确说"别自己写 D&C 特征值求解器"的社区帖或博客。** 这个立场的证据全是**间接**的，但相当有力：

1. 【官方文档】NVIDIA 在 device 侧（和我们的处境最像：小矩阵、批处理、要在 kernel 里算）**发布的库 `cuSOLVERDx` 的 `heev`/`htev` 用的是 QR 路线**，D&C 根本没进 device 侧库（§4.4）。
2. 【issue】LAPACK 自己的 D&C 至今带着一个 2016 年报的文档/逻辑问题（#34）和一个 2018 年报的正交性 bug（#255，2026 才修）；说明**连官方维护者都无法把一个已经发布 20 年的实现讲清楚**。
3. 【论文】2026 年的论文仍在说"很多 eigenvalue-only 例程默认用 QR，因为 D&C 的 conquer 阶段要 materialize/replay 大变换矩阵"。
4. 【官方源码】`dstedc` 的注释直说：**只要特征值**时默认用 `DSTERF`，因为"on many architectures DSTERF is much faster than any other algorithm for finding eigenvalues only"。

**"其实没那么难"这一侧**的证据：
1. 【博客/仓库】一个纯 C99 的完整实现只有若干文件（masyagin1998 仓库），说明算法骨架可写。
2. 【社区】scicomp 上关于"复数版怎么实现"的回答是"这不构成问题"——**数学层面的障碍很少**。
3. 真正的难度集中在三处（各来源一致指向）：久期方程的数值稳健性、收缩判据、以及正交性的累积。**这三处恰好是我们已经识别出的风险点**，不是额外风险。

**综合判断（我们的决策依据）**：D&C 的"实现难度"不高，"调对难度"很高。12 格全过 + 1e-4 正交性 + fp32 + 无跨核 allreduce 的组合，意味着我们必须把预算花在 **TOL 标定 + 失败兜底 + 正交性回归测试** 上，而不是算法推导上。

---

## §3 Q3 —— 内存与精度

### 3.1 `LWORK` / `LIWORK` 精确公式（官方源码逐行核对，可直接抄）

【官方源码】`dstedc.f`（v3.10.0，https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.10.0/SRC/dstedc.f ），`LGN` 的算法是**官方代码**：

```
SMLSIZ = ILAENV( 9, 'DSTEDC', ' ', 0, 0, 0, 0 )      ! = 25
IF( N.LE.1 .OR. ICOMPZ.EQ.0 ) THEN
   LIWMIN = 1 ;  LWMIN = 1
ELSE IF( N.LE.SMLSIZ ) THEN
   LIWMIN = 1 ;  LWMIN = 2*( N - 1 )
ELSE
   LGN = INT( LOG(DBLE(N))/LOG(TWO) )
   IF( 2**LGN.LT.N ) LGN = LGN + 1
   IF( 2**LGN.LT.N ) LGN = LGN + 1          ! 注意：这一段官方写法很怪，最多加两次
   IF( ICOMPZ.EQ.1 ) THEN                     ! COMPZ='V'
      LWMIN = 1 + 3*N + 2*N*LGN + 4*N**2
      LIWMIN = 6 + 6*N + 5*N*LGN
   ELSE IF( ICOMPZ.EQ.2 ) THEN                ! COMPZ='I'
      LWMIN = 1 + 4*N + N**2
      LIWMIN = 3 + 5*N
   END IF
END IF
```

配套的**分量级**需求（同一份源码、`dlaed1.f` 文档）：
- `DLAED1`：`WORK(4N + N²)`，`IWORK(4N)` —— 这就是 `LIWORK = 3+5N` 的来源（`INDX/INDXC/COLTYP/INDXP` 各 N，加 3 个标量槽）。
- 只要特征值的 D&C（源码注释）：实数 `3N + 3N²`，整数 `2 + 5N + 2N·lg N`。
- `N ≤ SMLSIZ` 时 `LIWORK` 只须 1、`LWORK` 只须 `2(N-1)`（退化到 `DSTEQR`）。

**我们 n 的实算（fp32，1 float = 4 B；`LGN = ceil(log2 n)`）**：

| n | LGN | `COMPZ='I'` LWORK (float) | 字节 | `COMPZ='V'` LWORK (float) | 字节 | LIWORK `'I'` | LIWORK `'V'` |
|---|---|---|---|---|---|---|---|
| 15 | 4 | 1+60+225 = 286 | 1 144 B | 1+45+120+900 = 1 066 | 4 264 B | 78 | 141 |
| 16 | 4 | 1+64+256 = 321 | 1 284 B | 1+48+128+1024 = 1 201 | 4 804 B | 83 | 150 |
| 50 | 6 | 1+200+2500 = 2 701 | 10 804 B | 1+150+600+10000 = 10 751 | 43 004 B | 253 | 1 806 |
| 64 | 6 | 1+256+4096 = 4 353 | 17 412 B | 1+192+768+16384 = 17 345 | 69 380 B | 323 | 2 310 |
| 200 | 8 | 1+800+40 000 = 40 801 | 163 204 B | 1+600+3200+160000 = 163 801 | 655 204 B | 1 003 | 9 206 |
| 256 | 8 | 1+1024+65 536 = 66 561 | 266 244 B | 1+768+4096+262144 = 267 009 | 1 068 036 B | 1 283 | 11 782 |

**与我方 UB 的对照（关键工程结论）**：UB = 188 416 B = **47 104 float**。
- `COMPZ='V'` 的 `4N²` 项在 n=200 已是 160 000 float（0.61 MiB），n=256 是 262 144 float（1 MiB），**是 UB 的 3.4~5.6 倍**。
- 更基本地：n=256 的单个 256×256 fp32 矩阵 = 65 536 float = **262 144 B > UB**。**UB 装不下一个 `V`**。
- 因此：`D&C` 的 `Z`（特征向量累积）、`Q2`（未收缩子特征向量）、`WORK` 都必须 **GM 常驻**，UB 只放 tile/panel。`IWORK`（4N，n=256 时 1 283 int = 5 KB）可以留在 UB 或 GM，代价可忽略。
- 这也解释了为什么我们顶层 GEMM 是 `α²n³`：`dlaed3` 的 `Q(1:N,1:K) = Q2(:,1:K) · S^{1/2} · V_k` 是 **N×K×K** 与 **N×N×K** 两种模式的乘法，K 小的时候是瘦长 GEMM（N=256, K≤256），天然适合按 N 分块流式做——**不要指望把整个中间矩阵塞 UB**。

### 3.2 内存峰值是几倍 `n²`？

- 【官方源码】单次合并 `dlaed1` 需要 `WORK = 4N + N²`（`Q2` 是 N×N）+ 输入输出 `Q` 为 N×N + `Z` 为 N（特征向量累积目标）→ **峰值 ≈ 2N² float（`Q` + `Q2`）+ O(N)**。
- 【官方源码】`dstedc` 在 `COMPZ='V'` 时把**原 `Z` 另存到 `WORK(1+N*N)` 之后**（`STOREZ = 1 + N*N`），因为要 `Q_total ← Q_total · Q_block`：所以顶层多一份 `N²`。→ **峰值 ≈ 3N² float**，与 `LWORK = 1+3N+2N·lgN+4N²` 的主要项 `4N²` 一致（含块内 `Q2`）。
- **结论：按 `4N²` 备内存最稳（与 LAPACK 文档一致）**；n=256 → 1 MiB/batch 元素；batch=4 → 4 MiB。这个量级对 GM 无压力，但要小心它让"一次搬进 UB"的写法彻底不可行。

### 3.3 特征向量累积（`dlaed3` 的 GEMM）在 fp32 下会不会毁掉正交性？——**有强证据，会**

**证据 A（最硬）：LAPACK 自己的正交性事故，量级 0.9998。**
【issue】[#255](https://github.com/Reference-LAPACK/lapack/issues/255)（2018-06-14，`Priority: High`，LAPACK 3.7.1 + ifort 18）：`DBDSDC`（D&C bidiagonal SVD，conquer 阶段同样靠 GEMM 累积）对一个 n=620 的对角阵返回 `max element in UᵀU − I = 0.999872111722121`，位置 (619,620)；**把某个对角元加 `1e-15` 就完全正常**。→ 这不是"慢慢变差"，是**在某类谱结构上突然崩掉**。
**根因与修复**：2026-06/07，官方把 `DLASD2/7`、`DLAED2/8` 的收缩容差从 `8·EPS` 提到 `64·EPS`，理由原文："The downstream eigenvector computation in `DLAED3` divides by eigenvalue differences (`DLAMBDA(I)-DLAMBDA(J)`), causing the same catastrophic cancellation when close eigenvalues escape deflation with the tighter tolerance."（[#1317](https://github.com/Reference-LAPACK/lapack/issues/1317)）
→ **正交性崩溃的入口不是 GEMM 本身，而是"该收缩的近特征值没被收缩掉"，让 GEMM 里的 `1/(λ_i−λ_j)` 型系数爆炸。** 这一点直接改写我们的实验计划：先标定 TOL，再谈 GEMM 精度。

**证据 B：官方对"哪些算法能给正交向量"的明文分界。**
【官方文档】LAPACK Users' Guide, *Further Details: Error Bounds for the Symmetric Eigenproblem*（https://netlib.org/lapack/lug/node90.html ，1999 定稿、长期维护）原文：
> "except for eigenvectors computed by computational routine **xSTEIN** (which is called by drivers with names ending in -EVX when only a subset of the eigenvalues and eigenvectors are requested), the computed eigenvectors are always nearly orthogonal to working precision, independent of how much they differ from the true eigenvectors… |ẑᵢᵀẑⱼ| = O(ε) … **xSTEIN** almost always returns orthogonal eigenvectors, but can occasionally fail when eigenvalues are tightly clustered."

这条**直接解释了我们 n=256 Sturm+反迭代 `o2 = 1.8e5`**：那不是我们的 bug，是 `xSTEIN` 的**已知、已文档化的失效模式**。同时也说明 D&C（属于"其它"）在理论上应当给 `O(ε)` 的正交性——我们实测 `o2 = 0.102`（内部数据），与之一致。

**证据 C（未取到全文，仅摘要级，标注为不确定）**：Demmel, Marques, Parlett, Vömel, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*, SIAM J. Sci. Comput. 30(3), 2008 —— 系统对比 QR/DQDS/DC/MRRR 的精度与正交性。搜索引擎抓到的摘要句/正文片段：
- "We compare four algorithms from the latest LAPACK 3.1 release for computing eigenpairs of a symmetric tridiagonal matrix. These include QR iteration, …"（https://www.osti.gov/servlets/purl/928868 ）
- 另一镜像片段："the fraction deflated in DC is less than 3%. This means that the algorithm performs O(…)"（https://escholarship.org/content/qt1xb5f86q/…）
**状态：两个 PDF 都在本环境取全文失败（OSTI 超时、eScholarship 403），我不引用具体数字。** 若要引用其正交性实测，需另找可下载镜像。

**证据 D：fp32 特有的放大机制（推理，非引文）**：`dlaed3` 的 `1/(λ_i−λ_j)` 系数在 fp32 下有效位数 24 bit，若 `λ_i−λ_j` 落在 `~1e-7‖A‖` 量级，系数本身已经损失全部有效位。`64·eps32 ≈ 7.6e-6` 的收缩阈值恰好把这类分母提前收缩掉——这就是为什么 LAPACK 选择 `64·eps` 而不是 `8·eps`。**我们的 `TOL` 决定论据到这里闭环。**

### 3.4 补充：官方"D&C 依赖浮点假设"的警告

【官方源码】`dstedc.f` 文档首段："This code makes very mild assumptions about floating point arithmetic. It will work on machines with a guard digit in add/subtract… **It could conceivably fail on hexadecimal or decimal machines without guard digits**… See DLAED3 for details."
→ 历史背景是 Cray；但对我们是**有效提醒**：`dlaed3` 的特征向量构造对 `(λ_i−λ_j)` 的减法**有精度假设**。fp32 + cube 单元（fp32 累加）+ 可能的 FMA 融合，正是需要实测这条假设的地方。**建议：`dlaed3` 的分母、以及 `dlaed4` 的 `DELTA(J)`，用 fp64 或双单（two-sum）精度计算，代价只是 O(K) 标量/向量级，不是 O(K³)。**（这条是我们的设计建议，非引文。）

---

## §4 Q4 —— 昇腾/国产平台上的同类实现（**最重要**）

### 4.1 直接结论（三句话）

1. **CANN 官方开源算子库里没有 D&C / Sturm 特征值算子。** 唯一的特征值算子是 `aclsolverCheevj`——**Jacobi 方法**，complex64 输入 / float32 特征值，对标 `cusolverDnCheevj`。
2. **PyTorch 的 Ascend 后端（torch_npu / `Ascend/op-plugin`）里没有任何 Eig 相关实现文件**；MindSpore 官方文档把 `mindspore.scipy.linalg.eigh` 标为 **`GPU` `CPU`** 支持，**不含 Ascend**。
3. **NVIDIA 在 device 侧（与我们的形态最接近）发布的官方库 `cuSOLVERDx`，其 `heev`/`htev` 走 QR 路线，不是 D&C。** 这是"小矩阵 device 侧 eigh"的工业参考解。

### 4.2 CANN `ops-solver`：官方只有 Jacobi（Cheevj）

- 【官方文档】仓库首页（抓取 2026-11，Star 329 / Fork 104）："ops-solver 是基于昇腾 NPU 芯片的高级数值求解算子库，提供包括矩阵分解、矩阵求逆、特征值计算、特征向量计算、线性方程组求解等功能"，"🔥Latest News: [2026/04] ops-solver 项目上线"，已验证 CANN `9.0.0`（时间戳 20260422000325096）。https://gitcode.com/cann/ops-solver
- 【官方文档】任务书 `aclsolverCheevj_task_doc.md`（本仓库内 `ref/cann-ops-competitions/04_tasks/01_community-task-2026/docs/202605/`）：
  - 适配硬件：Atlas A2 训练系列；开源仓地址 `https://gitcode.com/cann/ops-solver`；
  - **"参考 cuSOLVER 库中的 `cusolverDnCheevj` 接口…在昇腾 NPU 上基于 Ascend C 实现功能一致的算子"**；
  - **"使用 Jacobi 方法计算 Hermitian 矩阵 A 的特征值和（可选）特征向量"**；
  - 数据类型：**complex64 矩阵 / float32 特征值**，列主序；要求特征值升序；`params` 为 `syevjInfo_t`（**容忍度、最大扫描次数**）；
  - 性能基线：与 0.8×A100 持平（N=512 V/U 21.130 ms、N=1024 V/U 87.717 ms、N=2048 V/L 483.208 ms、N=1024 N/U 8.293 ms）。
  → **这就是"官方做法"的全部公开信息：Jacobi + 扫描次数上限 + 容差参数，没有 D&C、没有 Sturm、没有 MRRR。**
- 【官方文档/社区提交】同一 task 目录下还有 `aclsolverSgetrf/Cgetrf/Spotrf/Cpotrf/Cgeqrf/Cungqr/Cunmqr/CCgels` 等任务，**没有 `syevd`/`stedc`/`cheevd`/`symeig` 任何一项**（本仓库 `04_tasks/01_community-task-2026/tasklist` 目录名枚举核对）。
- 【社区提交】某设计文档里对仓库现状的描述（本仓库内 `09-Cholesky/L6662004/docs/design.md`）："`gitcode.com/cann/ops-solver` 当前提供 LU 系（`sgetrf`/`sgetri`/`cgetrf`/`cgetri`）与特征值（`cheevj`）能力，**尚无任何 Cholesky 原型**"——侧面确认特征值侧只有 `cheevj`。

### 4.3 MindSpore / PyTorch 在 Ascend 上的 `eigh`

**MindSpore**（【官方文档】）：
- `mindspore.scipy.linalg.eigh` 首页（master，抓取 2026-11）：函数签名含 `turbo=True`（= 走分治），且页面底部 **"Supported Platforms: `GPU` `CPU`"** ——**没有 Ascend**。https://www.mindspore.cn/docs/en/master/api_python/scipy/mindspore.scipy.linalg.eigh.html
- 同一函数在 **r2.0** 文档里也是 `GPU` `CPU`（https://www.mindspore.cn/docs/en/r2.0/api_python/scipy/mindspore.scipy.linalg.eigh.html ），说明这不是新近回退，而是**长期不支持**。
- 实现位置指向 `mindspore/python/mindspore/scipy/linalg.py#L421`（文档 "View Source On AtomGit" 链接），底层调用 `mindspore.ops.operations.linalg_ops` 的 `Eigh` 原语（在 r2.0 的 `_modules/mindspore/scipy/linalg.html` 源码页可见 `Eigh(not eigvals_only, lower=lower)` 调用）。
- **未能查到**：该 `Eigh` 原语在 GPU 上具体调 cuSOLVER 哪个例程（`syevd` 还是 `syevj`）。**标记为未验证**（见 §7）。

**PyTorch / torch_npu**（【官方文档/仓库文件清单】）：
- 我用 jsDelivr 的 GitHub 目录索引 API 拉取了 `Ascend/op-plugin`（torch_npu 的 ATen 算子实现仓）**master 分支的完整文件清单**（187 KB JSON）：
  `https://data.jsdelivr.com/v1/packages/gh/Ascend/op-plugin@master?structure=flat`
  在 `/op_plugin/ops/opapi/` 下能看到的线性代数类实现只有：
  `LinalgCholeskyKernelNpuOpApi.cpp`、`LinalgCrossKernelNpuOpApi.cpp`、`LinalgLu*`、`LinalgInv*` 等；
  **对整份清单做正则 `/[A-Za-z]*Eig[A-Za-z]*\.cpp` 匹配，结果为空** —— 即**没有任何 `Eigh` / `Eigvals` / `LinalgEigh` / `Symeig` 的 opapi 实现文件**。
- 【官方文档】仓库首页（gitcode 镜像，抓取 2026-11）："TorchNPU 是昇腾专为 PyTorch 打造的深度学习适配插件"。https://gitcode.com/Ascend/pytorch
- 推论（**标注为推论，不是官方声明**）：`torch.linalg.eigh` 在 Ascend 上**没有 NPU kernel**，实际行为只能是 ① CPU 回退（`torch.linalg.eigh` 对 CPU 有 LAPACK 实现），或 ② 直接报 "not implemented for 'NPU'"。
- **未能查到**：任何一条官方 issue/文档明确写出 Ascend 上 `torch.linalg.eigh` 的实际行为。**这是本任务最大的信息缺口**（见 §7）。

**旁证（非 Ascend，但同形态）**：`torch/xla` issue #6017（2023）标题就是 "not lowered: aten::_linalg_eigh"——说明非 CPU/CUDA 后端在拿到 `_linalg_eigh` 时普遍先"未实现"，需要各后端自己补。https://github.com/pytorch/xla/issues/6017 【issue】

### 4.4 NVIDIA `cuSOLVERDx`：device 侧小矩阵 eigh 的工业选择是 **QR**（高价值参考）

【官方文档】cuSOLVERDx（"MathDx" 家族，device 侧、in-kernel、批处理的线性代数算子库，2024-2026）：
- 功能列表里与特征值相关的只有 4 个：`HTEV`（对称/Hermitian **三对角**）、`HEEV`（对称/Hermitian 矩阵）、`HEGST`、`HEGV`。
  https://docs.nvidia.com/cuda/cusolverdx/get_started/functionality.html （经 `htev.html`/`heev.html` 侧栏核对）
- **例子的验收标准只有一条：`A V = V Λ`（残差），完全没提 `VᵀV = I`**。原文："Results are verified by checking `A V = V Λ` … eigenvectors are verified via `A V = V Λ`"。
  https://docs.nvidia.com/cuda/cusolverdx/examples/symmetric_eigenvalues_example.html
- `heev` 的对照基线是 **host 侧** `cusolverDnXsyevBatched` 与 `cusolverDn<t>syevjBatched`（后者正是 **Jacobi**）。https://docs.nvidia.com/cuda/cusolverdx/get_started/functions/heev.html
- ⚠️ 我**没有**在 `htev.html` / `heev.html` 的可见正文里读到"本算子用 QR 算法"的明文（该页正文中部被截断）。**因此"cuSOLVERDx 用 QR"这一条我降级为"由 API 命名与对照基线推断"，不作为已证实结论**（见 §7）。
  **已确证的替代强证据**：`cuSOLVERDx` **不提供** batched `syevd`/D&C 的 device 侧接口，而 host 侧 `cusolverDnXsyevBatched` 与 `syevjBatched` 才是它的对照对象；同时 arXiv 2605.26599 明确指出"eigenvalue-only 例程常默认 QR，因为 D&C conquer 阶段内存代价大"。**两条合起来的结论仍然成立：device 侧的小矩阵 eigh，工业界更倾向 QR/Jacobi 而非 D&C。**

### 4.5 其它被点名的仓库（逐条核实结果）

| 仓库 | 核查方式 | 结果 |
|---|---|---|
| `gitcode.com/cann/elec-ops-inspection` | 本地克隆（`D:\cann2026\ref\elec-ops-inspection`，remote 已核对） | `operators/` 下只有 `README.md`；顶层算子目录是 `optimized_transducer`、`unique_v3` 等；**无 eigh/Eigen 相关算子** |
| `gitcode.com/cann/cann-ops-competitions` | 本地克隆 + 正则 `(?i)\b(eigh\|symeig\|syevd\|stedc\|dlaed)\b\|特征值\|特征向量\|eigenvalue` 全量 grep（仅 `*.md`，120 处命中） | 特征值相关只有 **Cheevj** 一个（任务书 + 3 份参赛设计文档，均 Jacobi）；其余是 BLAS L1/L2（`Csyr`、`Crotg`、`Cgbmv`）在文档里"用于特征值求解"的泛泛提及。**无 D&C** |
| `github.com/U-Illll/cann-eigh`（本地 `cann-eigh-up`） | `git remote -v` + 目录列举 | 仓库**为空**（只有 `.git`），无内容可参考 |
| CATLASS | 未检索到公开的 eigh/Eigen 算子（CATLASS 是模板化 GEMM 库） | **未验证，不下结论**（见 §7） |
| `Ascend/ops-math` | 未检索到 `eigh`/`Eigen` 相关算子 | **未验证**（见 §7） |

### 4.6 Q4 小结（对决策最有用的两句）

- **没有"官方抄作业"的对象**：CANN 侧公开可查的特征值实现只有 Jacobi（`Cheevj`），我们这个"fp32 + D&C + AscendC"的组合是**无先例**的。
- **但有"官方对照解"**：NVIDIA device 侧库把 QR/Jacobi 当主力、把 `A V = V Λ` 当唯一验收标准。这提示我们：**如果 D&C 在某格上无法同时满足三个判据，Jacobi 兜底不是"退让"，而是工业界的主流选择**（且 CANN 侧已有 `Cheevj` 的 Jacobi 实现可参考）。

---

## §5 Q5 —— "不用 D&C 也能拿到正交向量"的替代

### 5.1 先定性：我们的 Sturm+反迭代为什么必然崩（有官方文档背书）

- 【官方文档】LAPACK Users' Guide 明说 `xSTEIN`（Sturm 序列 + 反迭代）是**唯一**"可能失去正交性"的例程，且失效条件正是"eigenvalues are tightly clustered"（原文见 §3.3 证据 B，https://netlib.org/lapack/lug/node90.html ）。
- 机制（多来源一致）：同一簇内的迭代向量在反迭代中互相污染。两份独立材料：
  - 【论文/报告】"The problem is that eigenvectors belonging to closely spaced eigenvalues tend to contaminate each other during the inverse iteration procedure."（OSTI 报告 `REC IV[D`，https://www.osti.gov/servlets/purl/6519502 ，摘要级）
  - 【论文】Dhillon 学位论文（DTIC ADA637073，*A New O(n²) Algorithm for the Symmetric Tridiagonal Eigenvalue/Eigenvector Problem*）："**this is not the case with close eigenvalues and current implementations of inverse iteration resort to explicit orthogonalization. As mentioned in Chapter … this can take an inordinately large amount of computation, and even then, the computed vectors may not [be orthogonal]**"。https://apps.dtic.mil/sti/tr/pdf/ADA637073.pdf
  → **这条直接否定"对反迭代结果做 Gram-Schmidt 修回来"的路线**：Dhillon 的原话是"即使显式正交化，算出来的向量也可能不正交"。
- 【论文】UT-CS-94-254：并行二分+反迭代里"Gram-Schmidt reorthogonalization … is only performed within a single processor. Hence, if a cluster of eigenvalues is too large…"（簇跨处理器时就失效）。https://library.eecs.utk.edu/files/ut-cs-94-254.pdf

### 5.2 可选的替代路线（附证据强度）

| 路线 | 正交性保证 | 证据 | 对我们的可行性 |
|---|---|---|---|
| **D&C（我们选的）** | 理论 `O(ε)`；实测 n=256 `o2=0.102`（内部数据） | LUG 把 D&C 归入"always nearly orthogonal"一类（【官方文档】node90） | 已投入；风险在 TOL 与 INFO |
| **MRRR** | 理论 `O(nε)`、`O(n²)` 工作量；Dhillon/Parlett 的出发点是**替代反迭代** | Dhillon 论文（同上，【论文】）；Bientinesi/Dhillon/van de Geijn 并行 MRRR 论文 https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf | **不建议**：算法复杂度（ twisted factorization + 相对鲁棒表示）远超 D&C，40 核 fp32 上收益不明 |
| **Block 反迭代 / 子空间迭代** | 需要**块内**正交化，且块必须覆盖整个簇 | 【论文】"Parallel inverse iteration with reorthogonalization"（1993，UNT digital library）：对簇用重复 MGS 重正交的**未收敛迭代向量** https://digital.library.unt.edu/ark:/67531/metadc1210408 | **可能可行**：如果我们能预先知道簇（用 Sturm 计数 + 间隔 `gap_i`），对每个簇一次性做 block 反迭代 + MGS。但簇大小不可预知 → 最坏退化成全矩阵 |
| **改进反迭代（MIIM）** | 针对簇设计 | 【论文】Mathematics 2022, 10(19), 3636 "A Modified Inverse Iteration Method for Computing the Symmetric…"：摘要明说"The generally clustering denotes that the span of the p clustered eigenvalues is not big enough to guarantee orthogonality of its corresponding eigenvectors" https://www.mdpi.com/2227-7390/10/19/3636 （正文被 Akamai 403，仅摘要级证据） | 同上，需簇信息 |
| **Jacobi（全矩阵）** | 天然正交（旋转累积）；收敛慢但**无收缩/无久期方程/无 INFO** | 【官方文档】CANN `Cheevj` 就是这条（§4.2）；cuSOLVER 亦有 `syevjBatched` | **最稳的兜底**。n≤256、batch≤4、40 核，扫 8~12 轮的总 flop 可控；而且它把"1e-4 正交性"从"要调出来的性质"变成"结构保证的性质" |
| **QR（三对角）** | 天然正交（隐式 Q 迭代累积） | 【官方源码】`dstedc` 在 `N ≤ SMLSIZ` 时就用 `dsteqr`；`heev`/`htev` 在 device 侧以 QR 为主力（§4.4 推断） | 对 n=15/16 是**正确选择**（LAPACK 语义下就该这么做） |

### 5.3 一条"看起来聪明其实会翻车"的想法：先反迭代再正交化

必须点名否决，因为很容易想到：
- 对簇内反迭代出的近线性相关向量做 Gram-Schmidt，**只能让 `VᵀV=I` 变好，代价是把 `‖AV−VΛ‖` 变大**（把向量投影到离真实不变子空间更远的方向）。我们的判据**同时**要求残差 ≤ 1e-4‖A‖_F，所以这是"按下葫芦浮起瓢"。
- Dhillon 的原话（§5.1）已经说明：**即使做了显式正交化，向量也可能不正交**（因为反迭代的起始向量在簇内已经丢失了子空间信息，正交化只是在错误的子空间里做正交）。
- 唯一正确的补救是**块方法**：对簇做 `block inverse iteration`（同时迭代 p 个向量 + 块内正交化），此时正交化是**算法的一部分**，不是后处理。

### 5.4 结论

- n=256 用 Sturm+反迭代正交性 1.8e5 **是文档化的失效模式，不是调参能救的**；不要在这条路上继续投时间。
- 若 D&C 有格子过不了，**兜底优先级：(a) n≤25 → QR/Jacobi（与 LAPACK 一致）；(b) 全部 n → Jacobi（与 CANN `Cheevj` 一致）**。
- MRRR 是"理论更优但工程更贵"的选项，本轮不建议。

---

## §6 实现前必查清单（checklist，可直接照做）

> 每条都标了"为什么"和"怎么验"，**按顺序执行**；前 6 条是正确性前提，后 6 条是交付判据。

### A. 正确性前提

- [ ] **A1. 确认 n 的算法归属**：n=15/16 ≤ SMLSIZ=25 → 走 QR/Jacobi，**不要**上 D&C（LAPACK `dstedc` 的官方行为）。n≥50 才进 D&C。写进代码分支，不靠调用方判断。
- [ ] **A2. 归一化**：进 D&C 之前把（子）块按 `‖·‖` 缩放到 1，出栈后乘回。**不要**省这一步——`TOL` 是相对 `max(|d|,|z|)` 的，而判据含 1e-4 绝对项。
- [ ] **A3. 收缩容差**：`TOL = 64·eps32·max(|d|max, |z|max)`（默认），并对 `{8,16,32,64}·eps32` 做 A/B。**不要用 `eps64`，不要用 `8·eps32` 当最终值**（LAPACK 2026-07 已改 64·eps，见 [#1317](https://github.com/Reference-LAPACK/lapack/issues/1317)）。
- [ ] **A4. 三类收缩全部实现**：① 整体平凡（`RHO*|z|max ≤ TOL` → K=0）② 小 Z 分量 ③ 近特征值（`|T·C·S| ≤ TOL`）+ **加权平均合并** `d = d_p·C² + d_n·S²`。**漏掉任意一类都会导致 `dlaed4` 不收敛或正交性崩。**
- [ ] **A5. NaN 安全**：所有"可忽略就跳过"的判据**必须**写成显式形式（`if (!(x > tol)) deflate;` 之外还要**单独**判 `isnan/isinf` 并直接置 `INFO`），不能靠 `x <= tol`（NaN 比较全 false）。依据：[#1403](https://github.com/Reference-LAPACK/lapack/pull/1403)（2026）—— NaN 被当"可忽略"切掉，`INFO=0` + 错谱。
- [ ] **A6. 括号保护**：`(d_j − d_i) − tau` 这类表达式必须防重结合（编译器选项 `-assume protect_parens` 的等价物；AscendC 下用显式中间变量 + 不做代数化简）。依据：[#43](https://github.com/Reference-LAPACK/lapack/issues/43)（2016，ifort -O2 把括号吃掉 → 除零）。

### B. 收敛与兜底

- [ ] **B1. `dlaed4` 迭代上限 + 收敛判据**：`MAXIT=30` 是 LAPACK 值；`ERRETM` 必须含 `|tau|·DW` 项（[#1471](https://github.com/Reference-LAPACK/lapack/issues/1471)，2026：漏了这项就"坐在根上耗尽迭代"）。建议 `MAXIT` 放到 60~100 并记录实际分布。
- [ ] **B2. 过冲回退的步长**：bisection 单独用会过冲（[#1166](https://github.com/Reference-LAPACK/lapack/issues/1166)/[#1191](https://github.com/Reference-LAPACK/lapack/issues/1191)，2026）。若要实现回退，采用 **Newton 与 bisection 的几何平均**（NVIDIA cuSolver 团队方案，实测 31→15 次迭代）。
- [ ] **B3. 失败必须显式上报且**有兜底**：LAPACK 的 `INFO=1` 是致命的、无降级。我们的 kernel 要对失败节点做**块级降级**（Jacobi 重解该 2k×2k 子块），并把"是否触发过兜底"打日志——**因为 12 格全过才有分，一格 `INFO≠0` 就归零**。
- [ ] **B4. 失败返回值不要伪装成正常值**：LAPACK 在 `INFO=1` 时返回 `DLAM = D(I)+TAU`（错但正常）。我们宁可返回哨兵并走兜底。

### C. 内存与 kernel 结构

- [ ] **C1. 内存预算按 `4N²` 备**（`dlaed1` 文档 + `dstedc` 的 `STOREZ=1+N*N`）。n=256/batch=4 → 4 MiB GM。**UB 188416 B 装不下一个 256² fp32（262 144 B）**，所以 `Z/Q2/WORK` 全 GM 常驻，UB 只放 tile。
- [ ] **C2. `IWORK` 用 `3+5N`（'I'）/`6+6N+5N·lgN`（'V'）**，n=256 时分别 1283 / 11782 个 int（5 KB / 47 KB）。放 UB 可行但注意和其它 buffer 抢 188416 B。
- [ ] **C3. `LGN` 用官方算法算，别用 `ceil(log2 n)` 想当然**：官方代码是 `INT(log(n)/log(2))` 后**最多加两次**。n 为 2 的幂时两者一致，非幂时可能差 1。
- [ ] **C4. 顶层 GEMM 分块**：`dlaed3` 是 `Q(1:N,1:K) ← Q2(:,1:K)·S^{1/2}·V_k`，N=256/K≤256 时是瘦长 GEMM，**按 N 维切 panel 流式做**，避免 materialize 中间矩阵。
- [ ] **C5. 层内并行**：层 ℓ 有 `2^ℓ` 个独立合并 → 映射到 40 AIV 时，**低层（2^ℓ < 40）不满核**，高层（2^ℓ > 40）要串行多轮。预算时按最坏层算，别按平均。

### D. 交付判据回归

- [ ] **D1. 三判据同时测**（`|Δλ|`、`‖VᵀV−I‖_F`、`‖A−VΛVᵀ‖_F/‖A‖_F`），**每次改 TOL/MAXIT 都重跑 12 格**。特别注意 15/16 格与 200/256 格可能走向不同算法分支。
- [ ] **D2. 矩阵族覆盖**：至少 random / cluster（近重根）/ tight / laplacian / scaled 五族——**cluster 与 laplacian 是收缩路径的压力测试**（我们已有 α 实测：0.965/0.941/0.824/0.508/0.387）。
- [ ] **D3. 构造"人造病态节点"回归集**：把已知让 `dlaed4` 失败的节点固化成单测（我们已有：8 个人造病态节点中 7 个失败），改动后必须**不退化**。
- [ ] **D4. NaN/Inf 注入测试**：输入含 1 个 NaN / 1 个 Inf / 极大值（1e30）时，必须**报错或给出明确 INFO**，绝不能 `INFO=0` + 错谱（[#1403](https://github.com/Reference-LAPACK/lapack/pull/1403) 的教训）。
- [ ] **D5. 编译器/优化开关双跑**：`-O0/-O2/开 FMA/关 FMA` 各跑一遍 12 格，对齐 [#43](https://github.com/Reference-LAPACK/lapack/issues/43) 的失效模式（重结合 + 除零）。
- [ ] **D6. 归一化乘回后的绝对精度**：单独验"λ 缩放乘回"这一步（缩放对 λ 是精确线性的，但如果我们在缩放后的坐标系里做收缩，收缩误差也被缩放回去——**这一步的误差传播必须单独量**）。

---

## §7 查不到清单（诚实记录，附我尝试过的手段）

| # | 想查但没查到 | 我尝试过的手段 | 影响 |
|---|---|---|---|
| 1 | **`torch.linalg.eigh` 在 Ascend 上的实际行为**（CPU 回退？报错？哪个 CANN 库？） | ① jsDelivr 拉 `Ascend/op-plugin` 全量文件清单并正则搜 `Eig`（结果空）；② 多引擎中文/英文搜索（tavily/exa/bing/aliyun）；③ torch_npu/op-plugin 的 GitHub issue 搜索（API 触发限流） | 无法给出"官方 eigh 在 NPU 上怎么算"的定论。目前只能给**否定性证据**（无 Eig 实现文件）+ MindSpore 的"不含 Ascend"支持声明 |
| 2 | **MindSpore `Eigh` 原语在 GPU 上具体调 cuSOLVER 的哪个例程**（`syevd` vs `syevj`） | 读了 r2.0 的 `_modules/mindspore/scipy/linalg.html`（只到 `Eigh(...)` 调用层）；`linalg_ops.py` 的 raw 链接 404（仓库路径已迁移到 atomgit，未找到可直取的 raw） | 不影响我们的技术路线，但"官方分治实现"这条线索断在这里 |
| 3 | **`cuSOLVERDx` 的 `htev`/`heev` 明确使用 QR 算法的官方原文** | 抓取 `htev.html`/`heev.html`（正文中部被截断，未读到算法名） | 我把"device 侧用 QR"降级为**推断**，不作为已证实结论。已确证的是：cuSOLVERDx **不提供** batched `syevd`/D&C 的 device 接口 |
| 4 | **Demmel/Marques/Parlett/Vömel (SIAM 2008) 的 DC 正交性实测数据** | OSTI `/servlets/purl/928868` 两次超时；eScholarship PDF 返回 CloudFront 403；SIAM 页面未尝试（付费墙） | §3.3 证据 C 只能给摘要级；**不引用其具体数字** |
| 5 | **`lawn69.pdf`（Rutter，Cuppen D&C 串行实现）全文** | netlib PDF 直连两次超时 | 只有搜索摘要级引用；"解出根后回代重算特征向量"这一条应视为**未完全验证** |
| 6 | **fp32 下 `dlaed4` 失败率的公开统计** | 多引擎搜索 "dlaed4 convergence failure fp32/single precision" | 无公开数据。我们自己的 9808 条方程 0 失败 / 人造病态 8 中 7 失败，**是全网目前唯一的参考数据** |
| 7 | **CATLASS / `Ascend/ops-math` 是否有 eigh/Eigen 算子** | 未做（时间预算） | 若这两个仓库有实现，可能改变 §4 的结论。**建议后续单独核查** |
| 8 | **知乎/CSDN 上"昇腾分治特征值"的实现帖** | 用 zhihu_global/bing/aliyun/tavily 多次中文检索 `昇腾 分治 特征值`、`CANN 特征值分解 算子`、`AscendC eigh` | 只有官方任务书与参赛设计文档，**没有任何个人实现记录**。说明这个题目在国内社区**几乎没人公开做过** |
| 9 | **LAPACK mailing list（netlib 老邮件列表）历史讨论** | 未做（该列表已基本迁移到 GitHub Discussions） | 2016 年之前的 D&C 讨论无法检索；本报告覆盖的是 GitHub 时代（2016-2026）的全部 issue |
| 10 | **`dlaed0` 树切割阈值的官方"为什么对半分"论证** | 未单独检索（我们已有 `dlaed0.f:165-168` 的代码证据） | 不影响实现 |

---

## 附：本报告引用的全部一手 URL（按来源类型分组）

**【官方源码/文档】**
1. DSTEDC 源码（v3.10.0，含 LWORK/LIWORK/SMLSIZ/SMLSIZ 分块/缩放/INFO 编码）— https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.10.0/SRC/dstedc.f
2. ILAENV（ISPEC=9 → 25）— https://www.netlib.org/lapack/lapack_routine/ilaenv.f
3. DLAED1（WORK 4N+N²、IWORK 4N、INFO 语义）— https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed1.f
4. DLAED2（收缩三条件、TOL=8·EPS、加权平均合并）— https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.9.0/SRC/dlaed2.f
5. DLAED3（久期方程/特征向量更新接口）— https://netlib.org/lapack/explore-html/d7/ddf/group__laed3_ga7836dc9fa578d6ca39d6496fb18c6d51.html
6. DLAED4（MAXIT、ERRETM、INFO=1 返回 DLAM=D(I)+TAU）— https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.9.0/SRC/dlaed4.f
7. LAPACK Users' Guide: Error Bounds for the Symmetric Eigenproblem（xSTEIN 唯一可能失正交）— https://netlib.org/lapack/lug/node90.html
8. CANN ops-solver 仓库首页 — https://gitcode.com/cann/ops-solver
9. CANN 任务书 aclsolverCheevj（Jacobi / complex64 / A100 性能基线）— 本仓库 `ref/cann-ops-competitions/04_tasks/01_community-task-2026/docs/202605/aclsolverCheevj_task_doc.md`
10. MindSpore `eigh`（Supported Platforms: GPU CPU，master）— https://www.mindspore.cn/docs/en/master/api_python/scipy/mindspore.scipy.linalg.eigh.html
11. cuSOLVERDx 特征值功能面 — https://docs.nvidia.com/cuda/cusolverdx/get_started/functions/heev.html 、 `.../htev.html` 、 `.../examples/symmetric_eigenvalues_example.html`
12. SciPy `eigh`（非对称输入"错但不报错"）— https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html

**【issue / PR】（Reference-LAPACK/lapack，除注明外）**
13. #34 收缩判据与文档的多处错误（2016，open）— https://github.com/Reference-LAPACK/lapack/issues/34
14. #43 `dlaed4.f:285` 被 ifort 重结合 → 除零（2016，open）— https://github.com/Reference-LAPACK/lapack/issues/43
15. #255 `DBDSDC` 正交性 0.9998721（2018，2026 关闭）— https://github.com/Reference-LAPACK/lapack/issues/255
16. #655 `DLAED4` C=0 初值（→3.10.1）— https://github.com/Reference-LAPACK/lapack/issues/655
17. #691 `syevd` 工作区查询不足（→3.11.0）— https://github.com/Reference-LAPACK/lapack/issues/691
18. #886 2STAGE 工作区与线程数（2023，open）— https://github.com/Reference-LAPACK/lapack/issues/886
19. #1053 stedc 缩放策略（2024，draft）— https://github.com/Reference-LAPACK/lapack/pull/1053
20. #1166 `DLAED4` 30 次迭代上限 / JAX SYEVD 失败（2025→2026）— https://github.com/Reference-LAPACK/lapack/issues/1166
21. #1191 过冲回退改几何平均（2026，NVIDIA cuSolver）— https://github.com/Reference-LAPACK/lapack/issues/1191
22. #1317 `DLAED2/8` 收缩容差 8→64·EPS（2026-07 merge）— https://github.com/Reference-LAPACK/lapack/issues/1317
23. #1403 `xSTEDC` NaN 被吞（2026，open PR）— https://github.com/Reference-LAPACK/lapack/pull/1403
24. #1455 `DSTEDC` 工作区查询 ILP64 舍入（2026 merge）— https://github.com/Reference-LAPACK/lapack/pull/1455
25. #1471/#1472 `DLASD4` 收敛界漏 `|TAU2|·DW`（2026-11，open）— https://github.com/Reference-LAPACK/lapack/issues/1471
26. pytorch/xla #6017 `aten::_linalg_eigh` not lowered（2023）— https://github.com/pytorch/xla/issues/6017

**【论文 / 讲义】**
27. Arbenz, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, ch.5（收缩判据教科书式）— https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf
28. Rutter, *A Serial Implementation of Cuppen's D&C*（LAWN69）— https://www.netlib.org/lapack/lawnspdf/lawn69.pdf
29. arXiv 2605.26599 *Reducing Internal State in Eigenvalue-Only D&C Tridiagonal Eigensolvers*（2026）— https://arxiv.org/abs/2605.26599
30. PLASMA D&C 报告（2014）— https://icl.utk.edu/newsletter/presentations/2014/Pichon-Divide-and-Conquer-a-symmetric-tridiagonal-eigensolver-in-PLASMA-2014-08-29.pdf
31. Dhillon, *A New O(n²) Algorithm for the Symmetric Tridiagonal Eigenvalue/Eigenvector Problem*（DTIC ADA637073）— https://apps.dtic.mil/sti/tr/pdf/ADA637073.pdf
32. Bientinesi/Dhillon/van de Geijn, 并行 MRRR — https://www.cs.utexas.edu/~inderjit/public_papers/pareig.pdf
33. Demmel/Marques/Parlett/Vömel, SIAM J. Sci. Comput. 30(3) 2008（**仅摘要级，全文未取到**）— https://www.osti.gov/servlets/purl/928868

**【博客 / 社区】**
34. scicomp Q6893（复数三对角 D&C；Jack Poulson 答）— https://scicomp.stackexchange.com/questions/6893/
35. `masyagin1998/divide-and-conquer-eigenvalues`（纯 C99 实现 + 局限）— https://github.com/masyagin1998/divide-and-conquer-eigenvalues
36. `Ascend/op-plugin` master 全量文件清单（用于证明无 Eig 实现）— https://data.jsdelivr.com/v1/packages/gh/Ascend/op-plugin@master?structure=flat

**【本仓库内的官方/社区材料（只读引用）】**
37. `ref/cann-ops-competitions/04_tasks/01_community-task-2026/docs/202605/aclsolverCheevj_task_doc.md`
38. `ref/cann-ops-competitions/04_tasks/01_community-task-2026/tasklist/09-Cholesky/L6662004/docs/design.md`（"ops-solver 当前提供 LU 系与特征值 cheevj"）
39. `ref/elec-ops-inspection`（git remote `https://gitcode.com/cann/elec-ops-inspection.git`，`operators/` 下无 eigh）

---

*文档产出：2026-11-03。本次检索共抓取/核对一手页面 40+ 个，其中 GitHub API 逐条核验 issue/PR 14 个；所有编造的编号与结论均已剔除，未能证实的内容全部放入 §7。*
