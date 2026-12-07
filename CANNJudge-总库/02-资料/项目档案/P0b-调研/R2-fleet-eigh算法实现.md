# P0b 调研 · R2 · eigh 算法实现级：并行 Jacobi / 三对角化 / 批量小矩阵 / 精度工程

> 只读调研（R2 subagent，2026-10-08）· 服务对象：eigh 任务（实对称谱分解，n≤512、batch≤64、float32，Ascend 910B + Ascend C 自研）
> 检索路径：NVIDIA cuSOLVER 官方文档全文 + 官方样例源码；rocSOLVER 开源源码逐行；MAGMA 主线源码；LAPACK/ScaLAPACK 源码与官方文档；arXiv + Semantic Scholar 论文检索；PyTorch 源码（批量 eigh 调度）；Bing 昇腾侧公开检索。
> 可信度标注：★★★ = 官方文档 / 主仓源码级事实；★★ = 同行评审论文/经典教材；★ = arXiv 预印本或社区材料。检索失败/未证实的条目在本报告内明示。

---

## 0. 先行结论（给决策用的五条）

1. **工业界对"批量小矩阵"的默认选择就是 Jacobi**：PyTorch CUDA 上 `linalg.eigh` 一律走 `cusolverDn(S/D)syevjBatched`（含 batch=1），参数为默认机器精度 tolerance + 100 sweeps 上限、强制升序排序——与我们首版 Jacobi 路线一致。
2. **cuSOLVER syevj 的收敛判据是相对 Frobenius 判据** `‖E‖_F ≤ eps·‖A‖_F`（E=非对角残差），文档明示"观测 15 sweeps 足够达到机器精度、Jacobi 二次收敛、精度不与 sweeps 成正比、要保精度应只配 tolerance"。官方样例用 `tol=1e-7, max_sweeps=15`。
3. **rocSOLVER 的 syevj 是完整可读的开源实现**（Brent–Luk 系两-sided Jacobi）：静态 top/bottom 配对表 + 每 sweep 轮转公式、LAPACK `lartg` 求 2×2 旋转、先列后行旋转并显式置零、每 sweep 重算非对角范数、O(n²) 选择排序；大 n 走**多 kernel 分块流水**（对角块分解→对角旋转→非对角块对分解→非对角旋转，device 端计数器同步）。这是本报告最有价值的"可抄工程骨架"（算法级参考，非代码级复制）。
4. **精度余量核算成立**：判分门槛 `‖QᵀQ−I‖_F ≤ 1e-4`、重构 `≤1e-4‖A‖_F`，而 fp32 下 Jacobi 的正交漂移是每旋转 ~eps 级累积（O(sweeps·n·eps)，n=512、~10 sweeps 时约 1e-5 量级），**比 Householder 三对角化路线（Q 累积 n 次反射）明显更稳**；Demmel & Veselic 1992 的结论"Jacobi's method is more accurate than QR"是理论依据。三对角化路线若做性能二阶段，GPU 界现在是 **two-stage（Bischof–Sun–Lang）+ bulge chasing 并行化**，且 2024 年新论文（arXiv:2410.02170）给出了把"带宽 b 与块大小解耦"的 DBR 算法，但明确面向 5 万阶以上大矩阵——**n≤512 不适用，不作主力**。
5. **批量场景的工程技巧有三级**：(a) 批量向量化 2×2 EVD（Novaković, arXiv:2202.08361，AVX-512 实测；收敛判定用 bitmask 跳过"已数值正交"的对）；(b) 分块 Gram + 内层小 eigh 的块 Jacobi（MAGMA 2.10 `zgesvj_batched`，含"内层精度随 sweep 逐步收紧"与"已收敛子问题 mask 跳过"两个可直接借用的机制）；(c) 把小矩阵 pack 成大矩阵对角块、关闭排序（cuSOLVER 官方文档明示的技巧，适合把 batch 摊到一个大 kernel 内）。

---

## 1. 路线 A：并行 Jacobi（实现级清单）

### A1. cuSOLVER syevj / syevjBatched —— 官方算法与参数（★★★）

- 链接：https://docs.nvidia.com/cuda/cusolver/index.html （章节 2.4.3.14 cusolverDn<t>syevj()、2.4.3.16 syevjBatched()、2.4.1.27~31 syevjInfo 系列、2.4.1.25 CreateSyevjInfo）
- 官方样例源码：https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSOLVER/syevj/cusolver_syevj_example.cu
- **可借鉴点（本次从文档与样例中核实的一手事实）**：
  - 迭代模型：`V^H A V = W + E`，W 对角、E 对称无对角；迭代中 `‖E‖_F` **单调下降**；停止条件 `‖E‖_F ≤ eps·‖A‖_F`（eps=用户 tolerance，默认机器精度）。
  - 参数默认值：tolerance = machine accuracy；max_sweeps = **100**；"实验表明 **15 sweeps 足够**收敛到机器精度"；"Jacobi 是二次收敛，精度不与 sweeps 成正比，保精度应配置 tolerance 而非 sweeps"；不收敛时 `info = n+1`。
  - `cusolverDnXsyevjGetResidual` 返回 `‖E‖_F`（文档写明 residual 是 E 的 Frobenius 范数，**不是单个特征值的精度**）；`GetSweeps` 返回实际执行 sweeps 数。
  - `syevj` 总是升序排序；`syevjBatched` 默认升序，可用 `SetSortEig(0)` 关闭排序；batched 不支持 GetResidual/GetSweeps（文档原话：用户需自行计算残差）。
  - 批量接口形态：所有矩阵同 n、packed 连续（`A_k(i,j)=A[i+lda*j+lda*n*k]`），W 连续 `W_k(j)=W[j+n*k]`，info 为长度 batch 的数组逐矩阵报状态。
  - 文档明示的一个技巧：**"把若干小矩阵 pack 到某一大矩阵的对角块内、关闭排序，即可分离各小矩阵的谱"**——批量打包路线的官方背书。
  - 官方样例参数与自检：`tol=1e-7`、`max_sweeps=15`、结束后核对 `info`、打印 `GetSweeps` 与 `GetResidual`，样例注释把 residual 写作 `|A − V·W·V**H|_F`（与比赛重构判据同构，可直接照抄自检流程）。
- 可信度：官方文档 + 官方样例源码（★★★）。文档未公开 syevj 内部的 one-sided/two-sided 选择与配对细节（属实现秘密）。

### A2. rocSOLVER syevj —— 开源、逐行可读的两-sided Jacobi（★★★ 源码级）

- 链接（develop 分支）：https://github.com/ROCm/rocSOLVER/blob/develop/library/src/lapack/roclapack_syevj_heevj.hpp （95KB 单头文件，kernel+device 函数+host launcher 全在内）；薄 API 层见同目录 `roclapack_syevj_heevj.cpp`
- 头注释自述：*"We use top/bottom pairs to obtain i's and j's that do not conflict, and cycle them to cover all off-diagonal indices"*——**并行配对策略的官方叙述**。
- **可借鉴点（本次逐段核实）**：
  1. **小矩阵路径（n ≤ SYEVJ_BLOCKED_SWITCH）**：单 kernel；`grid=(1,1,batch)`、block=`SYEVJ_BDIM=1024` 线程排成 `ddx×ddy` 二维；每线程负责一对旋转与一部分行列更新。
  2. **配对轮转**：kernel 前置 kernel 初始化 top/bottom 数组（初始对 (0,1),(2,3),…）；每 sweep 外层 `k=0..even_n-2` 循环，内层并行 `count=ceil(half_n/ddx)` 对；旋转完成后按**固定公式**轮转配对（源码中形如 `top[kx] = i + ((i%2==0)? -2: 2)`、边界 i∈{2, even_n-1} 特判）——**配对序列可离线预计算成表**，这对 Ascend C 的静态调度非常友好。
  3. **2×2 旋转求取**：`mag=|aij|`；守卫 `mag*mag < small_num → (c=1,s=0)`；否则 `g=2*mag`、`f=Re(a_jj−a_ii)+sign(f)*hypot(f,g)`，再调 LAPACK 稳定形式的 `lartg(f,g,c,s,r)`，`s1 = s*aij/mag`（复数相位并入 s）。即：**子问题构造 + LAPACK lartg 稳定公式**，是 fp32 下避免 c²+s²≠1 漂移的正确姿势。
  4. **施加顺序**：一个旋转 = 先右乘 J（更新列 i/j，同时更新 Q 的对应两列）→ 再左乘 Jᵀ（更新行 i/j）→ **显式把 a_ij、a_ji 写 0**（"round aij and aji to zero"）。列/行更新内部按 2 列展开（y1,y2=y1+1）。
  5. **收敛控制**：`while (sweeps<max_sweeps && local_res > tolerance)`，其中 `tolerance=(local_res+local_diag)*abstol*abstol`（即 `‖offdiag‖_F² ≤ abstol²·‖A‖_F²`）；`atol = (abstol<=0 ? eps : abstol)`；每 sweep 末**重算** off-diagonal 平方 Frobenius 范数（不滚动更新，防漂移）；`residual=sqrt(local_res)` 输出。
  6. **排序**：finalize kernel 里用**单线程 O(n²) 选择排序** + 列交换（偶数特征值交换 W 并 swap A 的两列）。n≤512 时这个 O(n²) 串行循环值得在 Ascend 上替换为向量化排序。
  7. **大 n 路径（blocked）**：把矩阵按 `nb_max=BS2` 分块，每 sweep 多个 kernel 流水：`init`（拷贝 Acpy、求初始范数、初始化块对 top/bottom）→ `diag_kernel`（各对角块内 Jacobi 分解）→ `diag_rotate`（把对角块旋转应用到全矩阵行/列 + 累积）→ `offd_kernel`（**非对角块对**的 2×2 块 Jacobi 分解，按 top/bottom 块对）→ `offd_rotate`（应用块间旋转）→ 循环；用 device 端 `completed` 计数器跨 sweep 判断"全 batch 收敛"以减少 host 同步；共享内存按需装 J 矩阵（2nb×2nb）或只装 A 块。**这是"块 Jacobi"完整工程蓝图的唯一开源参照**。
  8. 头注释引用的理论来源：Golub & Van Loan《Matrix Computations》3rd ed. §8.4；Hari & Kovač (2019) *On the Convergence of Complex Jacobi Methods*（复 Jacobi 收敛性；我们只做实对称，可作旁证）。
- 可信度：AMD 主线开源库源码（★★★）；实现细节与代码一致，可作为我们实现时的"对照答案"（注意合规：算法思路借鉴，代码自研）。

### A3. MAGMA：gesvj 与 gesvj_batched（批量块 Jacobi 的工程范式）（★★★ 源码级）

- 链接：源码 https://github.com/icl-utk-edu/magma/blob/master/src/zgesvj_batched.cpp （2.10.x，作者 Ahmad Abdelfattah，1627 行；同目录另有 `zgesvj_qr_batched.cpp`——**QR 预条件版**）；官网 https://icl.utk.edu/magma/
- **可借鉴点（已核实）**：
  1. 批量 one-sided Jacobi 的块化：列分块（nb），一次取块对 (j,k)，用 **GEMM 造 3 个 Gram 块**（`AjxAj, AjxAk, AkxAk`），把"块间旋转"化为**局部 Hermitian 特征问题**，直接调用 `heevj_batched`（内部 eigensolver）求解，再用 HERK/GEMM 更新——**把 Jacobi 的旋转求解外包给小型 eigh**，天然矩阵乘化（对 NPU 友好）。另加了 `heevj_max_sweeps`（内层 solver 的 sweep 上限）。
  2. **内层精度动态收缩**：`heevj_tol[next]=max(heevj_tol[current]/heevj_tol_scal, heevj_tol_min)`——早期 sweep 内层用松容差（省算力），随外层收敛逐步收紧。
  3. **逐子问题收敛掩码**：`ws_eig_mask`/`dnot_converged` 标记已收敛子问题，后续 kernel 直接跳过（配合 `flat_batchCount=sub_batch*×batchCount` 分片执行）。
  4. `sub_batch` 参数化（把大 batch 切小批量在 stream 里滚动），`iter_per_sweep`（每 sweep 的块对内迭代数）等参数面。
- 可信度：主线开源库源码与官方文档（★★★）。注意 gesvj 面向 SVD，但块化技术可直接映射到 eigh 的块 Jacobi。

### A4. Brent & Luk 1985 —— 并行 Jacobi 的奠基论文（★★ 经典；正文获取受限）

- 链接：https://doi.org/10.1137/0906007 （SIAM J. Sci. Stat. Comput. 6(1), 1985, "The Solution of Singular-Value and Symmetric Eigenvalue Problems on Multiprocessor Arrays"）
- 说明：SIAM 正文付费；Cornell ecommons 有 OA 副本（https://ecommons.cornell.edu/... ）但被 AWS WAF 拦截（本次实测拿到的是人机验证页），Unpaywall 判定 closed；因此本报告的技术要点来自出处明确的二手（rocSOLVER 头注释、Novaković 论文对 Brent–Luk 策略的引用与比较、cuSOLVER 文档对 Jacobi 并行性的叙述）。
- **已可确证的可借鉴点**：并行 Jacobi 的 **循环配对（cyclic / odd–even 轮转）** 与 one-sided SVD 的列对 Gram 处理；"每 sweep 内不相交配对可完全并行"是该家族所有实现的骨架（rocSOLVER 明确采用）。
- 待办（可选）：通过机构/馆际渠道补齐 PDF 原文核对 2×2 旋转分组公式的原始写法。

### A5. 混合精度预条件 Jacobi（Zhiyuan Zhang & Zheng-Jian Bai）（★ 预印本）

- 链接：https://arxiv.org/abs/2211.03339 （The mixed precision preconditioned Jacobi method / v2 标题为 mixed precision Jacobi method）
- **可借鉴点（已核实）**：
  - Algorithm 4.1：(1) 低精度（υ）先算一次特征分解得近似特征向量矩阵 Z；(2) 用**高精度（ω≪υ）modified Gram–Schmidt 正交化** Z 得到高精度正交矩阵 Q；(3) 以 Q 为初值，令 T=QᵀAQ 做 Jacobi（充分条件成立时保持二次收敛）；含单步/单 sweep 舍入误差分析。
  - 论文给出正定矩阵的替代收敛判据：`|a_ij| ≤ ν·sqrt(a_ii·a_jj)`（与条件数成比例的精度控制，Drmac–Veselic 家族）。
  - 姊妹工作：Gao et al. 的混合精度 Jacobi SVD（x86 约 2× 加速）；对昇腾的启示是"低精度初值 + 高精度修正"原则上可用（910B 有 fp16 cube），但**首版不建议**（工程风险大）。
- 可信度：arXiv 预印本（作者为数值代数活跃学者）。

### A6. Novaković：批量 2×2 Hermitian EVD 的向量化（★ 预印本；含可直接套用的算法细节）

- 链接：https://arxiv.org/abs/2202.08361 （Vectorization of a thread-parallel Jacobi SVD method，v4）
- **可借鉴点（已核实）**：
  1. 把成千上万个 **2×2 实/复对称子问题批量向量化求解**（AVX-512 实现 + 数据布局），并给出几乎所有分支的掩码/选择式写法（含符号、退化、守卫）——这正是 Ascend Vector 单元上"每 sweep 同时解 n/2 个 2×2 子问题"的最贴近参考。
  2. **收敛判据的向量化**：`fl(|g_q* g_p|) < fl(ε√m)` 即"已数值正交则跳过该对"，结果编码为 **bitmask** 并统计需变换的对数（论文 Algorithm 5）——Ascend 上可等价用 mask/select + ReduceSum 实现。
  3. **几乎精确缩放（almost exact scaling）**与无溢出设计（附录含"不溢出的 Frobenius 范数向量化计算"、补偿求和、向量化排序）——fp32 下防上/下溢的工程细节。
  4. "无条件数值再现性"（顺序/线程数无关的确定性输出）——对比赛无关但利于调试。
  5. 论文指出 LAPACK gesvj 的默认上限 `S=30 sweeps` 可能不够——**sweeps 上限不要小于 ~30，且应以收敛判据为主**。
- 可信度：arXiv 预印本，作者为 GPU Jacobi 系列工作的主要作者。

### A7. Novaković：层级分块 Jacobi SVD（pivot 策略家族）（★ 预印本）

- 链接：https://arxiv.org/abs/1401.2720 （A hierarchically blocked Jacobi SVD algorithm for single and multiple GPUs）
- **可借鉴点（已核实）**：
  1. **分层分块结构对应内存层次**（寄存器/共享内存/全局）——Ascend 上对应 UB/（L1 若可用）/GM 的层级设计。
  2. **并行 pivot 策略的形式化**：even n 时每 p-step 恰有 `t=⌊n/2⌋` 个不相交对、共 `s=n−1` 个 p-step；用"最大独立集(MIS)的字典序生成"来构造**最接近行/列循环序的 p-strategy**，实验显示这批新策略优于 Brent–Luk 与 modified modulus 策略（收敛速度/精度指标）。
  3. 对 n≤512 的实务含义：**配对表不是随便定的**，可以按"接近行循环序"离线生成并固化成常量表。
- 可信度：arXiv 预印本（作者系该系列作者，Zagreb 大学）。

### A8. GPU 上的 hyperbolic SVD（对称不定问题的 Jacobi 家族）（★ 预印本）

- 链接：https://arxiv.org/abs/1008.1371 （A GPU-based hyperbolic SVD algorithm, Novaković & Singer）
- 价值定位：对称不定特征问题的最后阶段算法（此题用不到）；作为"GPU Jacobi 血统"的背景引用即可。

### A9. 批量小矩阵工程的其余证据点

- 批量 QR/SVD on GPUs（Boukaram, Turkiyyah, Ltaief, Keyes）：https://arxiv.org/abs/1707.05141 —— one-sided Jacobi 作为批量小矩阵 SVD 的 building block 的 kernel 级组织（★）。
- 2026 最新批量 SVD 求解器（Abdelfattah & Fasi）：https://arxiv.org/abs/2601.17979 —— 批量场景的现代设计与浮点精度处理，值得在批量化调优阶段参考（★）。
- PyTorch 调度源码（★★★）：https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp —— `linalg_eigh_cusolver` 在非 ROCm 路径**统一调用 syevjBatched**（注释明确：默认 tolerance=机器精度、sweeps 上限 100，代码里 `SetSortEig(1)`）；ROCm 路径 batch>1 时走 `rocsolver_syevd_strided_batched`。这直接验证了"batch 场景用 Jacobi batched"是工业默认。

---

## 2. 路线 B：三对角化变体（可块化成矩阵乘的路线）

### B1. LAPACK 经典链路（★★★，P0a 已列，补充两点）

- 主链：`sytrd`（Householder 三对角化）→ `dsteqr`（隐式 QL/QR，迭代上限 30N，输出升序）→ `ormtr/orgtr`（回代 Q）。源码 https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsteqr.f 。
- 补充：LAPACK 3.12 起提供 `?syev_2stage/?syevd_2stage/?syevr_2stage` 系列框架接口（two-stage 化）；本团队若走此路线应直接对齐 two-stage 语义。

### B2. ScaLAPACK pdsyev 系列（★★★ 源码级）

- 官方页：https://www.netlib.org/scalapack/ ；源码 tarball：https://www.netlib.org/scalapack/scalapack-2.2.0.tgz （本次已下载核实）
- **已核实的调用链**：`PDSYEVD` = `PDSYTRD`（三对角化）→ `PDSTEDC`（divide & conquer）→ `PDORMTR`（回代）；并对输入做 **`PDLASCL` 缩放保护**（SIGMA），防溢出/下溢——分布式实现里"先缩放再分解"的工程惯例值得我们照抄（对 ‖A‖ 量级敏感的 float32 尤其）。
- `PDSYEV` 同构（QR 类 tri-solver），`PDSYEVD` 是"推荐序列"（文档原话："by calling the recommended sequence of ScaLAPACK routines"）。
- 可借鉴点：pdsyevd 的**两级并行分解（2D block-cyclic）不是我们的形态**（单机单 NPU），但其"三对角化 = BLAS-3 化 + 缩放 + 分治"的三件套是路线 B 的标准坐标。

### B3. ELPA / ELPA2（含 GPU 版）：two-stage 的工业级实现（★★★ 官网 + ★ 论文）

- 官网：https://elpa.mpcdf.mpg.de/ ；GPU-ELPA2 论文：https://arxiv.org/abs/2002.10991 （Victor Wen-zhe Yu, Jonathan Moussa, Pavel Kůs, Andreas Marek, Peter Messmer, Mina Yoon, Hermann Lederer, Volker Blum）
- **可借鉴点（已核实）**：
  1. ELPA2 五步：full→band（BLAS-3，主力）→ band→tridiag（bulge chasing，Householder 向量长 b）→ 三对角特征解（D&C，可只算部分特征向量）→ 两次回代（tridiag→band→full）。**回代是 ELPA2 最耗时部分**（全部特征向量时）。
  2. 回代 CUDA kernel 的组织：**一个 block 负责一个特征向量、一个 thread 管一个元素**，Householder 序列从右到左作用，逐次上移工作窗口（源码级描述在论文 §3.2/Fig.4）——这种"列并行 + 元素并行"映射可直译为 NPU 的向量化列处理。
  3. 参数经验：semi-bandwidth 取 **32 的倍数**（避免 warp divergence；推荐 32/64/128）；block size 在 2–128 区间近优、超过 128 恶化（因未 GPU 化的 band→tridiag 成本随 b 增长）。
  4. 结论性判断（对我们的意义）：two-stage 优势随矩阵规模增大才显现（数万阶），**n≤512 用 one-stage/直接法即可**；two-stage 的真正卖点是把 O(n³) 部分变为 GEMM。
- 混合精度旁支：https://arxiv.org/abs/1806.01036 （ELPA-AEO/ESSEX-II 混合精度经验）——低精度用于不敏感阶段、迭代精化保精度，与本任务 fp32 单精度场景的"内部少量更高精度修正"思路同源（★）。

### B4. Two-stage 的 2024 年加速器专攻：DBR（★ 预印本，含强工程细节）

- 链接：https://arxiv.org/abs/2410.02170 （Hansheng Wang et al., *Extracting the Potential of Emerging Hardware Accelerators for Symmetric Eigenvalue Decomposition*）
- **可借鉴点（已核实）**：
  1. 现状诊断：H100 上 EVD 利用率 <3%，三对角化占端到端 >90% 时间；SBR 的瓶颈是把带宽 b 与块大小 nb 绑定（b=nb），导致 syr2k 数据强度不足（memory-bound）。MAGMA 默认 b=128/256，其测得 H100/A100 上 b=64 最好。
  2. 提出的 **DBR（Detached Band Reduction）**：解耦 b 与 nb（如 b=32、nb=1024）→ trailing update 的 syr2k 更方、更强；再配更小的 b 降低后续 bulge chasing 复杂度。tridiagonalization 加速 10.1×/7.5×/2.3×（H100/A100/RTX4090 vs cuSOLVER），端到端 4.1×。
  3. **反驳"bulge chasing 无法加速"的旧论断**：inter-kernel（sweep 间流水）与 intra-kernel（Householder 内）两个并行度可用，GPU 化后较 CPU 快 ~8×。
  4. 对 n≤512 的适用性判断：论文明确面向 50K 级矩阵；其价值在"若二阶段冲性能，方向是把一切算术块化成 GEMM + 把小工作量的串行段（bulge chasing）交给同一硬件并行化"，而非直接照搬。
- 可信度：arXiv 预印本（2024-10）。

### B5. Two-stage 源头文献（★★）

- C. Bischof, X. Sun, B. Lang, *Parallel tridiagonalization through two-step band reduction*（ELPA2 论文引用 [14]）；B. Lang, *A parallel algorithm for reducing symmetric banded matrices to tridiagonal form*, SIAM J. Sci. Comput. 14(6), 1993；Bischof–Lang–Sun *A framework for symmetric band reduction*, ACM TOMS 26(4), 2000。
- 说明：具体 DOI 未在本次检索中逐一打开核对（时间预算），题录来自 ELPA2 论文参考文献（可信）；如需引用请再核。

### B6. 精度理论基石：Demmel & Veselic 1992（★★）

- 链接：https://doi.org/10.1137/0613074 （*Jacobi's Method is More Accurate than QR*, SIAM J. Matrix Anal. Appl. 13(4), 1992；Semantic Scholar 引用数 470+）
- 要点（学界通识 + 本次来源核验）：Jacobi 对特征向量/特征值的**绝对误差**可达高相对精度的界（即使条件数大）；这是"正确性优先"路线选择 Jacobi 的文献根据。配合 Drmac–Veselic 的 gesvj 系列（LAPACK Working Note #169；本次未拿到可访问 PDF，标为待核）。

---

## 3. 路线 C：批量小矩阵（batch≤64、n≤512）的实现考虑

### C1. 形态与技巧

- cuSOLVER syevjBatched 形态（见 A1）：连续 packed、逐矩阵 info、可选排序；**pack 大对角块的技巧**（官方文档）。
- MAGMA 的批量工程机制（见 A3）：`sub_batch` 分片、mask 跳过收敛项、内层 tol 动态。
- 批量 2×2 子问题的向量化（见 A6）：bitmask 收敛判定是"批量跳过"的具体实现。

### C2. 并行策略三选（结合 910B 工程现实）

| 策略 | 描述 | 出处 | 适配度 |
|---|---|---|---|
| ① batch 并行 + 矩阵内配对并行 | 每 sweep：batch×⌊n/2⌋ 对旋转；GPU 上 grid.z=batch、block 内 ddx×ddy | rocSOLVER syevj_small | 高（但 NPU 核数少，需"核分片 batch、核内串行/流水矩阵"） |
| ② 块 Jacobi（块内 Jacobi + 块间 2×2 块问题） | 对角块分解与块间块对交替；块间旋转=小块 eigh | rocSOLVER blocked；MAGMA gesvj_batched | 中（工程量大，作为二阶段） |
| ③ pack 成大对角块 + 关排序 | 一次 kernel 处理多个小矩阵 | cuSOLVER 文档技巧 | 低-中（排序要补做；块间耦合若按块对处理反而退化） |

### C3. 对 910B 的现实约束（基于公开硬件参数，供实现选型）

- n=512 的 fp32 A 与 Q 各 1MB，超出单核 UB（百 KB 级）→ 必须**分块驻留或按行块切片**；batch=64 全量 A+Q=128MB，必须走 GM。
- 核数（20 个 AI Core 级）远小于 GPU 的 SM 数 → **batch 维并行优先**（一个核处理 1~N 个矩阵），矩阵内部再用 UB 分块流水；不建议核间协作单矩阵（跨核同步成本高）。
- 单核内建议流水：MTE2 搬运行块 → Vector 做行/列线性组合 → 双缓冲；旋转标量 c、s 算一次广播。

---

## 4. 路线 D：精度工程（判分导向）

### D1. 收敛判据族（三档，均有出处）

1. **相对 Frobenius**：`‖offdiag‖_F ≤ τ·‖A‖_F`（cuSOLVER 文档的停止条件；rocSOLVER 实现即 `local_res > (local_res+local_diag)·τ²` 时继续）。——首版即用这个，τ 内部取 1e-6~1e-5（比赛门槛 1e-4，留 10× 余量）。
2. **相对元素判据**：`|a_ij| ≤ ν·sqrt(a_ii·a_jj)`（正定/半正定时与条件数成比例；arXiv:2211.03339 引 Drmac–Veselic）。——可作第二判据或自动 τ 调整的备选。
3. **数值正交判定（one-sided）**：`fl(|g_q^* g_p|) < fl(ε√m)`（LAPACK gesvj 家族；arXiv:2202.08361 Algorithm 5 的向量化实现）。——two-sided 下不直接用，但其"跳过已收敛对"的 mask 思想可用。

### D2. 残差与 sweeps 的可观测性

- 自实现两个计数器：`residual=‖E‖_F`（sqrt of off-diag squared norm，每 sweep 末重算）与 `n_sweeps`；输出到 host 打印（对齐 cuSOLVER 的 GetResidual/GetSweeps 语义，样例注释把 residual 视为 `|A−VWV^H|_F`）。
- 比赛判分是 `‖A−QΛQᵀ‖_F ≤ 1e-4‖A‖_F`：注意它与 `‖E‖_F` 的关系——当对角已对，`A−QΛQᵀ` 即非对角残差的旋转回推，量级同 `‖E‖_F`。所以**内部判据与判分判据同源**，可以用 `‖E‖_F` 作为停机代理，再在提交前跑一次精确重构自检。

### D3. 排序

- 输出必须升序（题面）+ Q 列同步置换。rocSOLVER 用 O(n²) 选择排序（串行）；Ascend 建议：n≤512 用**向量化 bitonic/归并排序 + 索引置换**，或"重复 ArgMax/ArgMin 提取 + 列交换"（O(n²) 但每一步是 reduce，天然向量化）。
- 题面已保证特征值间隔 ≥1e-4·‖A‖₂，无重根病态；排序的比较扰动不构成风险。

### D4. float32 正交性保持

- 事实基础：每个 Jacobi 旋转的 c、s 若用稳定公式（lartg 型，`c=1/√(1+t²)`）计算，`c²+s²−1` 在 fp32 下 ~1 ulp 级；Q 的列是这些旋转的连乘，正交性漂移随(旋转次数)线性累积：**O(sweeps·n)次旋转 × 每次 ~1e-7 → n=512、10 sweeps 时 ~1e-5 量级**（数量级估算 + 文献支持；需在我们实现中实测确认）。
- 对比：Householder 三对角化要累积 n 个反射，回代再乘，漂移更接近 O(n·eps)~O(n·eps·log n)（n=512 时也是 1e-5 级但常数更大、且依赖实现的中间归一化）；这是"判分以正交性考核"时 Jacobi 更稳的原因（呼应 Demmel–Veselic）。
- 保险手段（按代价升序）：
  1. 旋转参数永远由当前 A 的 2×2 子块**重新计算**（Jacobi 天然如此，禁止累乘复用的"递推旋转"）；
  2. 用 lartg 稳定形式 + 小量守卫（rocSOLVER 有 `small_num` 守卫）；
  3. 提交前自检 `‖QᵀQ−I‖_F`（一个 Gram 矩阵 kernel + 范数），超阈则报警而非静默；
  4. 兜底：对 Q 做一次 MGS 再正交化（arXiv:2211 用法）——**注意**：这会改变 Q、破坏与 Λ 的配对一致性，只能作为调试手段/或正交化后重算 A 的表示再验重构，不建议进正式提交路径。

### D5. 数值细节清单（实现时逐条打勾）

- 2×2 旋转稳定公式（Golub & Van Loan 8.4.1：`τ=(a_qq−a_pp)/(2a_pq)`，`t=sign(τ)/(|τ|+√(1+τ²))`，`c=1/√(1+t²)`，`s=t·c`；或等价 lartg 形式）；
- 溢出防护：a_pq 很小时 `τ` 溢出 → 用 hypot 形式；`g=2|a_pq|`、`f=a_qq−a_pp` + `hypot(f,g)`（rocSOLVER 方案）；
- 次正规/零值守卫（`small_num`）；
- 输入缩放：像 PDSYEVD 那样先做 `‖A‖` 均衡缩放（SIGMA→LASCL 思路），把动态范围摊平（防 ‖A‖ 极大/极小时 fp32 上溢/下溢），缩放不改变相对误差判分；
- 每 sweep 重算范数（不滚动更新）；
- 迭代上限+info 上报（防止死循环；15~30 合理，别低于 30 太狠——2202 论文提示 gesvj 默认 30 都可能不够）；
- 确定性：更新顺序固定、避免并行归约的乱序敏感性（调试友好；Ascend 上主要是固定分块顺序）。

### D6. 判分对照表

| 判分项 | 门槛 | Jacobi 预期量级（n=512, fp32, ~10 sweeps） | 余量 |
|---|---|---|---|
| `‖QᵀQ−I‖_F` | ≤1e-4 | ~1e-5（估算，需实测） | ~10× |
| `‖A−QΛQᵀ‖_F/‖A‖_F` | ≤1e-4 | ~sweeps·eps·常数 ≈1e-6~1e-5 | ~10-100× |
| 特征值 atol/rtol 1e-4 | — | Jacobi 绝对误差 ~eps·‖A‖（Demmel–Veselic 高精度） | 大 |

---

## 5. 对 Ascend C 实现的迁移建议

> 分级：【直采】= 首版直接照做；【备选】= 视进度启用；【进阶】= 性能二阶段/研究项。所有建议基于上文已核实来源，实现须全自研（合规红线见 P0a：禁调 `/aclnn` 分解类接口、禁现成实现、禁 CPU 回退）。

### 5.1 算法骨架（首版）【直采】

1. **two-sided Jacobi + 静态配对表**：按 rocSOLVER 思路，host 侧预计算 top/bottom 配对序（初始 (0,1),(2,3),…，每轮固定轮转公式；n≤512 → 半表 ≤256 项，用 int16/int32 常量表或 SmallVector 存 UB/GM），kernel 内按表驱动，无动态搜索。
2. **每对旋转**：子块 (i,j) → 求 c、s（D5 稳定公式 + 守卫）→ 右乘更新列 i/j（含 Q）→ 左乘更新行 i/j → 显式置零 a_ij=a_ji。
3. **收敛控制**：每 sweep 末向量化规约 `‖offdiag‖_F²`（UB ReduceSum），判据 `‖off‖_F ≤ τ·‖A‖_F`（τ=1e-6~1e-5），双保险：另加 `max|a_ij| ≤ τ2·√(a_ii a_jj)` 或固定 `max_sweeps=30` 上限 + info 上报。
4. **排序**：收敛后向量化排序（bitonic 对 (λ, idx) 打包排序或逐次 ArgMin 提取 + 列交换），输出升序 λ 与按列 Q。
5. **UPLO 语义**：只在读入阶段按 UPLO 补全 A_eff（对应下/上三角，另一三角不读），之后全程对称维护。

### 5.2 Ascend 映射要点【直采/需实验】

1. **2×2 子问题批量向量化**（A6 直译）：一个 tile 内对所有活跃对并行计算 f、g、hypot、c、s（Select 处理 sign/守卫/退化），产出 (c,s) 向量；然后按对施加更新。
2. **更新计算的两种等价写法**（选一实现）：
   - 写法一（rocSOLVER 式）：列更新 + 行更新两次遍历。行主序布局下，列更新=两行的线性组合（连续 512 长度向量，MTE2/Vector 友好）；行更新=两列元素（跨步）合并——**跨步访问是主要代价**，用"按行块搬运 + UB 内转置块"或"只维护对称三角"缓解。
   - 写法二（rank-2 融合）：`(JᵀAJ)` 的非对角行/列可写为对 A 的 rank-2 更新 + 对角修正（数学等价），单次遍历完成，向量长度更好；浮点上与两次旋转有微小差异（可接受，但需实测正交性）。
   - 建议首版用写法一保真（与 rocSOLVER/cuSOLVER 数值行为对齐），性能版再试写法二。
3. **分块驻留（n=512 关键）**：【备选】
   - 方案 a（简单）：行带切片。旋转对 (i,j) 的行/列更新需要整个矩阵，所以 kernel 组织为"外层对序、内层行带循环"，行带在 GM/UB 间流水（双缓冲），每次迭代一个旋转对全矩阵扫一遍。算术强度不高但逻辑简单、易正确。
   - 方案 b（rocSOLVER blocked 简化版）：对角块 Jacobi（块内 n_b=128，UB 内放下 128×128 fp32=64KB）与块间 2×2 块旋转交替（块间问题用小 eigh/Gram 求解，MAGMA 风格）。工程量大，【进阶】。
4. **并行划分**：【直采】batch 维优先（64 个矩阵 → 20 核级分片，每核 3~4 个矩阵轮转；若 grid dim 支持 batch 维就按核映射）；同一时刻每核独立处理一个矩阵（避免跨核同步），核内串行 sweep + UB 流水。
5. **重排序=最后一步**：排序 kernel 独立于 Jacobi 主循环，只做一次（n≤512 成本可忽略）。
6. **残差自检 kernel**（与判分同源）：`‖A−QΛQᵀ‖_F` 用分块累加（Q·diag(λ)·Qᵀ 不能显式成形，按行块算 R=A_rowblock − Σ_k q_k λ_k q_kᵀ 的分块形式），同时算 `‖QᵀQ−I‖_F`（Gram 块 + 范数）。【直采】用于开发期调试与提交前自检（CANNJudge 提交 skill 要求自检）。

### 5.3 性能二阶段（如需冲榜）【进阶】

1. **块 Jacobi**（rocSOLVER blocked / Magma gesvj_batched 路线）：块间旋转 = 小块 eigh（2nb×2nb）→ 全部化为 GEMM/向量 kernel；注意块间旋转的求取本身可用小规模 Jacobi 递归（"Jacobi on blocks"）。
2. **fp16 预条件**（arXiv:2211）：910B 的 fp16 cube 上先算低精度特征向量 → fp32 MGS 正交化 → 作为初值；可显著减 sweeps（需研究 NPU 上低精度 eigh 的可行替代：如用 fp16 跑少量 Jacobi sweep 代替"低精度 eigh"）。
3. **重排为 rank-2 更新 + 更大的向量长度**（5.2-2 写法二）+ 提高 UB 利用率的双缓冲/多缓冲。
4. **多矩阵同时驻留**：batch 内多个小矩阵合并到一次 MTE2/Vector 调度（packing），减少固定开销（小 n 时固定开销占比高）。
5. two-stage/DBR（路线 B）**不作为** n≤512 的选项（论文证据表明适用域是 1e4~1e5 阶），但可保留 `sytrd + steqr` 作为"泛化性验收"的备选知识储备。

### 5.4 数值 debug 清单（照 D5 打勾）

- [ ] 2×2 旋转：τ/hypot 溢出路径、`small_num` 守卫、`c²+s²=1` 自检（抽样断言）
- [ ] 缩放：输入按 max|A| 或 Frobenius 缩放后处理（记录缩放因子并还原 λ）
- [ ] Ω：每 sweep 打印/回读 `‖off‖_F` 单调性（cuSOLVER 文档称其单调下降，可作为调试断言）
- [ ] sweeps 计数与 info；不收敛场景的行为（返回上一状态而非 NaN）
- [ ] 判分三项自检：λ 对照（可用 numpy 离线生成期望值）、正交性、重构误差
- [ ] UPLO='L' 下把上三角填垃圾大数的样例（题面明示不检查对称性、另一三角不得参与）

---

## 6. 附录：来源总表与检索备注

**已核实直达（本次访问成功）**
1. cuSOLVER 文档（syevj/syevjBatched/syevjInfo/样例链接）：https://docs.nvidia.com/cuda/cusolver/index.html
2. cuSOLVER syevj 官方样例：https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSOLVER/syevj/cusolver_syevj_example.cu
3. rocSOLVER syevj 实现：https://github.com/ROCm/rocSOLVER/blob/develop/library/src/lapack/roclapack_syevj_heevj.hpp
4. MAGMA zgesvj_batched：https://github.com/icl-utk-edu/magma/blob/master/src/zgesvj_batched.cpp ；MAGMA 官网：https://icl.utk.edu/magma/
5. PyTorch eigh 调度：https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp
6. ScaLAPACK 源码/文档：https://www.netlib.org/scalapack/（pdsyevd.f 调用链已核）
7. ELPA 官网：https://elpa.mpcdf.mpg.de/
8. arXiv：2211.03339 / 2202.08361 / 1401.2720 / 1008.1371 / 1707.05141 / 2002.10991 / 2410.02170 / 1806.01036 / 2601.17979（链接见正文各处）
9. DOI：Brent&Luk https://doi.org/10.1137/0906007 ；Demmel&Veselic https://doi.org/10.1137/0613074

**检索失败/受限（记录备查）**
- Brent & Luk 1985 正文 PDF：Cornell ecommons 副本被 AWS WAF 人机验证拦截；Unpaywall 显示 closed；要点以二手权威引用为准（已注明）。
- LAPACK Working Note #169（Drmac–Veselic）PDF 直链 404；题录待补核。
- Semantic Scholar 搜索 API 触发 429（限流）；单篇 DOI 查询可用。
- rocsolver.readthedocs.io 直链失效（以 GitHub 源码为准）；grep.app / DuckDuckGo html 被验证墙拦截；Bing 查询"昇腾 eigh/Jacobi"无相关公开实现（与 P0a 结论一致：生态内无现成 eigh 可抄）。
- `SYEVJ_BLOCKED_SWITCH` 具体数值未能从公开代码页定位（rocSOLVER 源码内定义；仅见代码注释 "may need re-tuning as it could be larger than 64 now"，暗示阈值数十~百量级）。

**与 P0a 的衔接**：本报告全部结论服务于 P0a 已拍板路线（Jacobi 首版）；其中 A2（rocSOLVER 实现细节）、D1/D5（判据与数值细节）、5.1/5.2（迁移清单）可直接进入 P0b 目标卡的"实现规格"节。
