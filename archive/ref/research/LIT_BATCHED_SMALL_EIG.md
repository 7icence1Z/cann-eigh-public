# 文献检索报告：批量小矩阵 eigh —— 「一矩阵多核」vs「一矩阵一核」

- 检索日期：2026-11-03
- 平台假设（题给，不再论证）：昇腾 910B，40 AIV，1.8 GHz，UB 188416 B，fp32，无跨核 allreduce，只有全核屏障（0.5~5 µs，工程估计）
- 目标形状：(15,1) (16,1) (50,3) (64,4) (200,3) (256,4)
- 现状基线（题给，不复核）：n=15/16 ≈ 50 µs；n=50 = 155 µs；n=64 = 188 µs（仅用 3/4 核）

**来源可信度分级**（本文每条结论都带标记，请先看这个再看结论）：

| 标记 | 含义 |
|---|---|
| 【原文已读】 | 本次 `web_fetch` 取到正文并逐字核对 |
| 【官方源码】 | 本次取到 CANN `ops-solver` 仓库 master 分支源文件原文 |
| 【检索片段】 | 只拿到搜索引擎返回的摘要/片段，**未取到原文页**，数字仅作线索 |
| 【二手转录】 | 原文是 PPT/PDF，取到的是第三方转录站，数值可能与原图不符 |
| 【本报告推算】 | 由题给硬件参数与文献公式推出，**不是文献数字** |

---

## §0 六行摘要

1. **n=64,batch=4 的答案：不是二选一 —— 三对角化阶段「一矩阵一核」（4 核，零同步），λ/Sturm 阶段「一矩阵多核」（每矩阵 10 核做区间分段，1~17 次屏障）。若工程上必须砍成一个形态，选「一矩阵一核」**，因为三对角化的屏障次数与核数收益之比在 n=64 上是负的。
2. **三对角化的强扩展上限：文献实测最好的公开数字是 24 核（PLASMA-DSYTRD，n=24000，48 核机上 24 核后开始掉）**；在 **n≈3500 的 LAPACK 级实现上，实测最优只要 4 线程，8 线程反而比 4 线程慢**（表 2-1）。
3. **零通信并行：公开文献里没有「同步次数 = 0」的对称特征值算法**。通信避免路线（CAQR / Solomonik 2016）能拿到比传统少 Θ(√c) 的通信量，但它仍然要 O(log p) 轮带状缩减、每轮都要同步。我们的「每核独立做完整三对角化」等价于「c = p 的完全冗余复制」，是文献**没有分析过**的那个角点，不是已被证否的想法。
4. **官方批量算子最有参考价值的是 `ops-solver` 的 `docs/zh/cheevj.md` + `src/cheevj/cheevj_host.cpp`**：它公开写明了 n ≤ 129 全部退回 Host CPU、只有 512/1024/2048 三个固定形状才上设备核 —— 即**官方在 n≤129 没有任何设备端 eigh 路径**，这正是我们的空档。
5. **最可靠的 3 个来源**：(a) STFC DLTR-2007-005（LAPACK 对角化器逐线程实测表，n=3537/7075）；(b) Haidar/Ltaief/Dongarra SC'11 PLASMA-DSYTRD（24 核强扩展上限 + 瓶颈归因）；(c) CANN `ops-solver` master 的 `cheevj_host.cpp`（官方分派真相）。
6. **最大不确定性：UE 那句「40 AIV 全核屏障 0.5~5 µs」没有任何公开数据支撑**，而整个 §5 的结论（Sturm 分段能不能赚）**完全由它决定**。若真实屏障 > 2 µs/次，连 Sturm 分段也不该做，六格应全部走「一矩阵一核 + 单核内部优化」。

---

## §1 Q1 —— 批量小矩阵 eigensolver 的公开实测对比（n ≤ 128）

### 1.1 结论先行

| 结论 | 依据 | 来源 | 年份 | 类型 |
|---|---|---|---|---|
| **n ≤ 128 区间，Jacobi（单边/双边）普遍快于 QR/D&C**，且这是 cuSOLVER 自己的定位（`syevj` = Jacobi，`syevd` = QR+D&C） | 见 §1.2 转录表：n=32/64/128 三档 syevj 比 syevd 快 2.6~5 倍 | NVIDIA 内部 slide（Chien） | 2019 前后 | 【二手转录】 |
| cuSOLVER 的**批量入口只有 `syevjBatched` 与 `cusolverDnXsyevBatched`**，语义是「对 batch 里每个矩阵各跑一次 syevj」，并**要求所有矩阵同尺寸、连续打包** | 原文："`syevjBatched` performs `syevj` on each matrix. It requires that all matrices are of the same size `n` and are packed in contiguous way" | [docs.nvidia.com/cuda/cusolver](https://docs.nvidia.com/cuda/cusolver/index.html) | 2026（13.4） | 【检索片段】（正文段落被截断，未取到 n≤32 那句原文） |
| **批量 eigh 的真正瓶颈在「分派/启动开销」，不在浮点**：n=2、batch=500，CPU 0.0006 s（1.2 µs/矩阵），GPU 0.9 s（1800 µs/矩阵），即 GPU 慢 1500 倍 | 原文可复现脚本与两组实测时间 | [pytorch#22573](https://github.com/pytorch/pytorch/issues/22573)（GTX TITAN X, CUDA 9.0, fp32） | 2019 | 【原文已读】（经 GitHub API 取 body） |
| **单个小矩阵 eigh 的调用延迟是「常数级地板」，与 n 几乎无关**：N=2/4/8/16/32/64 的 elapsed time 分别是 237/137/122/137/130/160 µs，N=64 时才 3.27 GFlop/s | 一张 cuSOLVER 逐 N 计时表 | Courteille, "CUDA 6 and Beyond"（mumps-solver.org 上的会议 talk PDF） | 2014 前后 | 【检索片段】 |

> 第 4 条对我们的意义：**在 n=15/16 这种尺度上，「50 µs 已经接近公开实现的地板」**——它不是「我们的实现慢」，而是「单次调用的固定成本」量级。所以 (15,1)/(16,1) 两格的提升空间在「减少 kernel 内的固定阶梯」而不是「并行」。

### 1.2 原样抄录：NVIDIA slide 上的 syevj vs syevd vs MKL syevd（双精度，单位 **GFlop/s**）

> **【二手转录】** 来源：<https://www.sambuz.com/doc/jacobi-based-eigenvalue-solver-on-gpu-ppt-presentation-469314>（第三方 PPT 转录站，原文为 Lung-Sheng Chien, NVIDIA, "Jacobi-Based Eigenvalue Solver on GPU", lchien@nvidia.com）。**我取到了该页的正文结构（slide 1~8 的逐条文字），但那张性能表所在的 slide 在抓取时被截断；下表数字来自搜索引擎对该页的摘要片段，我没有逐字核对到原图。请按「量级参考」使用，不要当精确数据引用。**
> 表头顺序按检索片段原样保留（`n | cusolver syevd | syevj | MKL syevd`），单位 GFlop/s（**越高越快**）。

```
n        cusolver syevd    syevj    MKL syevd
32            0.008        0.04       0.004
64            0.03         0.15       0.04
128           0.11         0.46       0.19
256           0.50         1.05       1.30
512           1.42         2.88       5.19
1024          3.00         4.56      15.26
2048          5.56         5.96      32.66
4096          5.93         7.35      43.66
8192          4.85         9.80      48.35
```
（原文注明 "Ngflops, Double precision"；同页结论句："Jacobi method is faster than QR algo"）

**可读出的趋势（这是本表唯一敢用的部分）**：
- **n ≤ 128：syevj（Jacobi）> MKL syevd > cusolver syevd**，且优势随 n 变小而放大（n=32 时 0.04 / 0.004 = 10×）。
- **n ≥ 256：MKL（CPU）反超**，n≥1024 时 MKL 领先 3~5 倍。
- **交叉点在 n ≈ 128~256**。这正好把我们六个格的 (200,3)(256,4) 放在交叉点附近，把 (15..64) 放在 Jacobi 绝对优势区。

### 1.3 同一份 slide 的另一个实测（这条我取到了正文）

来源同上，slide 6 "Pros and Cons"，**n = 4096, double precision**：

```
routine   time(sec)
sytrd       4.59      ← 三对角化（GPU）
stedc      14.55      ← 三对角特征值（CPU，QR）
ormtr       3.65      ← 形成特征向量（GPU）
```
slide 6 原文结论："Step 2: [CPU] stedc performs QR algorithm **sequentially**... **the runtime of stedc is about the same as sytrd**... CPU is occupied during eigenvalue solver... The performance depends on CPU as well... **Find an alternative to replace stedc**"。

> **这是 Q1 对我们最重要的一句话**：在「三对角化上 GPU、三对角特征值上 CPU」的经典架构里，**λ 相（stedc）单独就吃掉了三对角化的 3 倍时间**（14.55 vs 4.59）。我们的 n=64 λ 相占 45%（17 趟 Sturm）在结构上是同一个现象 —— λ 相不是「附属开销」，它是主战场之一。

### 1.4 批量 EVD 的学术侧：V100 上「Jacobi + kernel fusion」的公开数字

| 内容 | 数字 | 来源 | 年份 | 类型 |
|---|---|---|---|---|
| 面向 Hermitian 批量 EVD 的 Jacobi 算法（块技术 + kernel fusion，全程 GPU 不回 Host），V100 实测 | **接近 4.11 TFLOPS**，Roofline 评估显示"接近上界" | 黄荣峰/刘世芳/赵永华，《计算机科学》50(4):397-403，doi:10.11896/jsjkx.220100232，[jsjkx.com](https://www.jsjkx.com/EN/10.11896/jsjkx.220100232) | 2023 | 【原文已读·摘要】 |
| 同上，问题陈述 | "迭代次数 for different matrices can be varied. Therefore, designing eigenvalue decomposition algorithms for batched matrices on the GPU is more challenging than ... one-sided decomposition, such as LU" | 同上 | 2023 | 【原文已读·摘要】 |

> 我**只取到了摘要，没有取到该文的性能表**（PDF 下载链接两次 30 s 超时）。它明确说"实现对 V100 上已有工作更优"，但没有给出我要的「n=batch=µs」二维表。见 §6。

### 1.5 另一条被明确验证的路线：QR-based 批量 ED 是给 CV/深度学习用的，不是给我们用的

| 内容 | 来源 | 年份 | 类型 |
|---|---|---|---|
| "Batch-efficient EigenDecomposition for Small and Medium Matrices"：用 Givens + 双 Wilkinson 位移的**显式 QR 迭代**，全部用 batched matmul 表达，复杂度从 O(n⁵) 降到 O(n³)；**dim < 32 时明显快于 torch.svd** | Song/Sebe/Wang, [arXiv:2207.04228](https://ar5iv.labs.arxiv.org/html/2207.04228) | 2022 | 【原文已读·摘要+引言】 |

> 这条的价值：它证明了「**把迭代算法改写成批量 matmul**」在小 n 上是可行且有效的路线 —— 但它针对的是「batch 极大（512+）、n 极小（<32）」的 CV 场景，做法是吃满 GPU 的极大并行度。**我们的 (15,1)/(16,1) batch=1，这条路完全用不上**；对 (50,3)(64,4) batch=3/4 也用不上。它只能间接说明「n<32 时算法层还有 3~10 倍空间」。
> 注意其 Figure 1 的设定：左图是 4×4 矩阵随 batch 变化，右图是 batch=512 固定、随 dim 变化 —— 与我们的形状分布正交。

### 1.6 ★ 我们要的那张「D&C vs QR vs Jacobi vs MRRR，n ≤ 128 谁最快」的表 —— **公开文献里没有**

我必须如实报告：**我没有找到任何一篇公开文献，给出 n ≤ 128 区间上 D&C / QR / Jacobi / MRRR 四者的同一硬件、同一 batch 的实测对比表。** 找到的最接近的东西是：

1. **STFC DLTR-2007-005**（详见 §2.1）：同一硬件上 DSYEV/DSYEVD/DSYEVX/DSYEVR 四算法全对比，**但 n = 3537 / 7075，且是 CPU、batch=1** —— 形状完全不对，只有「算法排序」可迁移。
2. **NVIDIA slide**（§1.2）：只有 syevd(QR+D&C) 与 syevj(Jacobi) 两列，**没有 MRRR**，且是 batch=1。
3. **2410.02170** 明确指出 MRRR 在 GPU 上没被工程化（"MRRR ... aims to compute accurately orthogonal eigenvectors without ... reorthogonalization"，但在其 Related Work 里 GPU 实现只提到 QDWH-eig，没有 MRRR）。

**可得的最强间接结论（按可信度递减）**：
- n ≤ 128 + 单矩阵：**Jacobi 最快**（MKL 的 DSYEVR(MRRR) 在 n=3537 上与 DSYEVX 打平，见 §2.1，说明 MRRR 的优势在「只要部分特征值」而不是小 n 全谱）；
- n ≤ 128 + 大 batch：**Jacobi / 单边（one-sided）** 是唯一能无锁并行的选择（每对 (p,q) 独立、无需 pivot 全局决策）；
- D&C 的优势在 n ≥ 512 且要特征向量（其并行度来自分治树），n=64 时 D&C 的分治树只有 2~3 层，**深度不足，吃了递归开销还拿不到并行度**。

---

## §2 Q2 ——「一矩阵拆到多核」vs「多矩阵各占一核」的强扩展上限

### 2.1 ★★ 核心实测表：LAPACK 四种对角化器的逐线程实测（原样抄录）

> **【原文已读】** 来源：I. N. Kozin, M. J. Deegan, "A Study of the Performance of LAPACK Symmetric Matrix Diagonalisers on Multi-core Architectures", STFC Daresbury Laboratory, **DL-TR-2007-005**, 2007-11。PDF：<https://epubs.stfc.ac.uk/manifestation/1885/DLTR-2007-005.pdf>
> 硬件：**2× Intel Xeon X5355 "Clovertown" 2.66 GHz（8 核）**，4×1 GB 533 MHz FB-DIMM，RHEL4u4，Intel 编译器 10.0。双精度。矩阵：实对称、无重根、谱分布良好，n = **3537** 与 7075（**均不 cache-resident**）。
> 下表为 **Table 6（n = 3537）的 Clovertown + MKL 9.1.021 两列**，单位 **秒（越小越快）**，线程数 1/2/4/8。

| 例程 | 是否算特征向量 | 1 线程 | 2 线程 | 4 线程 | 8 线程 | 8/1 加速比 |
|---|---|---|---|---|---|---|
| **DSYEV** | 否（只特征值） | **11.4** | 7.2 | **6.1** | **7.1** | **1.61×（且 8 线程比 4 线程慢 16%）** |
| **DSYEVD**（D&C） | 否 | **30.0** | 16.3 | 11.2 | **10.8** | **2.78×** |
| DSYEVX（bisection+inverse iter） | 否 | 30.0 | 16.3 | 11.3 | 10.8 | 2.78× |
| DSYEVR（MRRR） | 否 | **36.3** | 19.3 | 12.5 | 11.1 | 3.27× |
| **DSYEV** | 是 | 134.7 | 69.1 | 38.3 | **25.4** | **5.30×** |
| **DSYEVD** | 是 | **51.0** | 29.0 | 20.5 | **19.0** | **2.68×** |
| DSYEVX | 是 | 30.0 | 16.3 | 11.2 | 10.8 | 2.78× |
| DSYEVR | 是 | 36.3 | 19.3 | 12.5 | 11.1 | 3.27× |

同一张表的 **n = 7075**（原文 Table 3）Clovertown + MKL 9.1.021：

| 例程 | 向量 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| DSYEV | 否 | 88.0 | 50.4 | **40.7** | **47.5** |
| DSYEVD | 否 | 214.9 | 185.2 | 176.2 | 174.6 |
| DSYEVX | 否 | 214.7 | 185.1 | 175.7 | 174.6 |
| DSYEVR | 否 | 215.9 | 185.8 | 176.6 | 175.4 |
| DSYEV | 是 | 516.1 | 349.5 | 282.3 | 270.6 |
| DSYEVD | 是 | 336.0 | 248.1 | 216.9 | 211.0 |
| DSYEVX | 是 | 214.8 | 184.8 | 175.7 | 174.7 |
| DSYEVR | 是 | 215.8 | 185.5 | 176.6 | 174.9 |

**这张表的三个致命结论**：

1. **只要不算特征向量（= 纯三对角化主导的路径），DSYEV 在 4 线程见顶，8 线程回退**（n=3537：6.1 → 7.1；n=7075：40.7 → 47.5）。这是「**超过 X 核就没收益，X = 4**」的**直接实测证据**，且两档 n 一致。
2. **D&C / MRRR / bisection 的 8 线程加速比全部只有 2.7~3.3×** —— 8 核拿不到 8 倍，**效率 33~41%**。
3. **能 scale 的只有「算特征向量」那一段**（DSYEV 带向量 5.30×），因为那是 `dlasr`/`dgemm` 的 BLAS3 部分。原文 Table 1/2 的 profile 直接给出：**串联路径 90+% 时间是 `dsymv`/`dgemv`（BLAS2）**，原文 Table 1（LAPACK 3.1.1，3575 阶，无向量）：
   ```
   dsymv 64%   dsyr2k 26%   dgemm -   dlasr -
   ```
   带特征向量时：`dsymv 10%  dsyr2k 47%  dgemm 20%  dlasr 64%```

> **原文结论句（逐字）**："all the algorithms do reduction to tri-diagonal form as a first step and **profiling shows that it takes up 90+% of the time**... the reduction ... is memory bandwidth bounded and therefore **severely limits the overall performance even if using a fully threaded LAPACK**... we have looked into the efficiency of threaded LAPACK libraries and identified the **bottleneck as typically being in the tri-diagonalisation step**."
> 以及数值上界推导："If we take 8 GB/s as a rough estimate for practically achievable memory bandwidth, the maximum performance we can get on a matrix-vector product is only 2 GFLOPS... Compared to the peak of 85 GFLOPS this is only **2% efficiency**."

### 2.2 ★★ 大矩阵上的核数上限：24 核

> **【原文已读】** 来源：A. Haidar, H. Ltaief, J. Dongarra, "Parallel Reduction to Condensed Forms for Symmetric Eigenvalue Problems using Aggregated Fine-Grained and Memory-Aware Kernels", **SC'11**。PDF：<https://icl.utk.edu/files/publications/2011/icl-utk-467-2011.pdf>
> 硬件：**8 socket × hexa-core AMD Opteron（48 核共享内存）**，n = 24000×24000。

原文逐字（§9.5 Scalability）：

> "Figure 13 shows the performance scalability of PLASMA-DSYTRD on **48 cores**. Our implementation **scales perfectly up to 24 cores and the performance then starts to deteriorate**. This is mainly due to (1) the **scalability limitations of the second stage**, as pointed out earlier in Figure 10, ..."

同页摘要里的性能声明："up to **50-fold** and **12-fold** improvement (130 Gflop/s) compared to the equivalent routines from **LAPACK V3.2 and Intel MKL V10.3**, respectively, ... with a matrix size of 24000×24000."

**这是目前公开文献里最强的一句话**：「三对角化的强扩展上限 = 24 核，瓶颈是第二阶段（bulge chasing）」。注意它是在 **n=24000** 上得到的 —— 我们的 n=64 比它小 375 倍，**上限只会更低，不会更高**。

**为什么第二阶段是瓶颈**（这是 Q2 的机理，可直接解释我们的现象）：

> **【原文已读】** [arXiv:2410.02170v1](https://arxiv.org/html/2410.02170v1)（Wang/Shi/Duan/Wu/Guo/Zhang, UESTC+Edinburgh+Houston, 2024），§2.2.2 引用 Gates/Tomov/Dongarra 2018 原文：
> "as this stage (bulge chasing) has **limited parallelism**, is **close to memory bandwidth limited**, and is already optimized for the CPU caches, it would **not benefit much, if any, from an accelerator-based implementation**"

同一篇（2024）的量化：
- cuSOLVER `cuSolverDnSytrd` 在 H100 上只有 **1.8 TFLOPs / 67 TFLOPs = 2.8%** 峰值；
- MAGMA 两阶段只有 **~4.7%**（H100）、**21.5%**（A100）；
- 该文自己的方法做到 29%（H100）/46%（A100），三对角化加速 10.1×/7.5×/2.3×（H100/A100/4090），**端到端 EVD 只加速 4.1×** —— 即三对角化加速 10 倍，端到端只拿 4 倍，因为 λ 相吃掉了剩下的部分。

**另一处对我们极重要的旁证（同一篇 2024 §5.5 逐字）**：

> "The final step of the EVD solver is computing the eigenvalues using iterative methods such as QR algorithm. As previously discussed, **the iterative method is not a bottleneck on GPUs**. For example, cuSOLVER's well-optimized divide and conquer **only takes about 3% of the time in the `Dsyevd` routine**."

> ⚠️ **这条和我们的现状（n=64 的 λ 相 = 17 趟 Sturm 占 45%）是直接冲突的。** 冲突的原因是：他们 n=65536，`O(n³)` 的三对角化把 `O(n²)` 的 λ 相彻底淹没；我们 n=64，`n³` 与 `n²` 只差 64 倍，加上我们用 Sturm 而非 D&C，λ 相自然升到 45%。**所以「λ 相不重要」这条结论在 n=64 上不成立，不可引用。** 这条我列进 §6。

### 2.3 「小矩阵时别拆」的官方/权威表述

| 结论 | 原文/出处 | 年份 | 类型 |
|---|---|---|---|
| **小矩阵时，连「两阶段 vs 原生算法」的取舍都反转：原生（cuSOLVER）比两阶段更快，原因是「并行工作负载不够」** | "For small matrix sizes, **native algorithms, especially cuSOLVER, provide a superior performance, due to the lack of enough computational workload**" — MAGMA 团队综述, *IJHPCA* 2024, [journals.sagepub.com/doi/10.1177/10943420241261960](https://journals.sagepub.com/doi/10.1177/10943420241261960) | 2024 | 【检索片段】 |
| 昇腾官方最佳实践里唯一一句「分核收益 ≈ 核数比」的定量：**"优化分核逻辑，实际收益 75 倍，约等于 (20核 / 4核) = 5 倍收益，并且考虑到核的启动开销，可以认为两者基本一致"**（即：分核收益基本就是核数比，没有超线性，也没有额外损耗在数学上） | 华为云/CSDN 转载《基于 Ascend C 的 Matmul 算子性能优化最佳实践》，[huaweicloud.csdn.net](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html) | 2024 | 【检索片段】（原文数字自相矛盾：说 75 倍又说 =5 倍，疑为转载错字，只取「收益≈核数比」这一层意思） |

### 2.4 我们的 n=64 到底能拆几个核？—— 用文献公式算，不给假数字

**【本报告推算】**（明确标注：以下不是文献数字，是用题给硬件 + 文献公式推的，供决策不要供引用）

- n=64 三对角化 flop = 4/3·n³ ≈ **3.5×10⁵ flop**。
- 910B 单 AIV @1.8 GHz：即使按「每 cycle 8 个 fp32 乘加」的乐观估计（14.4 Gflop/s/core），3.5e5 / 1.44e10 ≈ **24 µs**；若按每 cycle 1 个有效 flop（BLAS2 串联路径的典型效率，参见 §2.1 的「2% 效率」结论），≈ **194 µs**。现状 188 µs 正好落在这个区间的上端 —— 说明我们**已经在「BLAS2 效率」这一档，没有被并行度浪费**。
- Householder 三对角化的依赖链长度 = **n−2 = 62 步**（每步消一列）。若做成跨核流水，至少 **62 次全核屏障**。
- 屏障成本 0.5~5 µs × 62 = **31~310 µs**，而整块计算本身只有 **24~194 µs**。
- **结论：跨核切分三对角化，在最乐观的屏障假设（0.5 µs×62=31 µs）下也只能勉强打平，在中位数假设（2 µs）下净亏 100 µs 以上。这条路在 n=64 上数学上就不成立，不需要实测。**

> 这个推算与文献完全一致：§2.1 的实测说 n=3537 时 4 线程见顶、8 线程回退；§2.2 说 n=24000 时 24 核见顶。**把核数上限随 n 单调下降外推到 n=64，上限是 1 核。** 这就是「一矩阵一核」在 (50,3)/(64,4) 上的理论依据。

### 2.5 但 λ 相不一样 —— 这是唯一有正收益的跨核位置

**【本报告推算】** 17 趟 Sturm × 占 45% × 188 µs ≈ **85 µs** 是 λ 相预算。
- Sturm 的并行是**区间维度**的（每个特征值区间独立数负惯性），天然可切到 40 核；
- 每趟 1 次屏障 → 17 次屏障 = **8.5~85 µs**（按 0.5~5 µs）；
- 净收益 = 85·(1−1/k) − 17·τ，k=10 核时 = **76.5 − 17τ**。
- **τ ≤ 4.5 µs 时为正收益**；τ = 0.5 µs 时净赚 ~68 µs；τ = 5 µs 时净赚 −8.5 µs（亏）。

> **所以整个 Q2 的答案收敛成一个数：40 AIV 全核屏障到底几微秒。** 这个数公开文献里没有（见 §6），必须自测。

---

## §3 Q3 —— 有没有「零通信并行」的公开算法

### 3.1 结论

**没有。** 公开文献里，对称特征值问题的并行算法，**同步次数的理论下界与实测最好值都 ≥ 1**，且随 p 增长（典型 `O(√p)` 到 `O(√(cp)·polylog p)`）。**「零通信（0 次同步）」这条路在文献中不作为算法存在，只作为一种「退化配置」被顺带提到。**

### 3.2 通信避免（CA）路线的原文数字

> **【原文已读】** E. Solomonik, G. Ballard, J. Demmel, T. Hoefler, "A communication-avoiding parallel algorithm for the symmetric eigenvalue problem", [arXiv:1604.03703](https://ar5iv.labs.arxiv.org/html/1604.03703)（2016 预印本；SIAM/ACM 2017 版）。BSP 模型。

摘要逐字：

> "Given sufficient memory to store **c copies** of the symmetric matrix, our algorithm requires **Θ(√c) less interprocessor communication** than previously known algorithms, for any **c ≤ p^(1/3)** when using p processors. The algorithm **first reduces the dense symmetric matrix to a banded matrix** with the same eigenvalues. Subsequently, the algorithm employs **successive reduction to O(log p) thinner banded matrices**. We employ two new parallel algorithms that achieve lower communication costs for the full-to-band and band-to-band reductions."

对比基线（原文 §I，逐字）：

> "...known algorithms for Cholesky, LU, and QR factorization, which for n×n input matrices on a p-processor system, have horizontal communication complexity **W = O(n²/√(cp))**, require **S = O(√(cp)) synchronizations**, and use **M = O(cn²/p)** memory per processor."

**读出来的关键结构**：
- 传统 1D/2D 分块：**S = O(√(cp))** 次同步（c=1 时是 O(√p)）。p=40 → 约 6 次量级的同步，**不是 0**。
- CA 版：通信量少 Θ(√c)，但**引入了 O(log p) 轮**「带→更窄带」的逐级缩减，**每轮都要一次全局同步**。p=40 → log₂40 ≈ 5.3 轮，即 **至少 5~6 次同步**打底，再乘上每轮内部的 QR/带宽缩减同步。
- **而且 CA 的代价是内存**：`M = O(cn²/p)`，c 越大内存越爆；原文的适用域被显式限制在 **c ≤ p^(1/3)**（p=40 → c ≤ 3.4）。

### 3.3 「冗余计算 + 每核独立做完整三对角化」在文献里的位置

**我们的方案 = c = p 的完全冗余复制（每核存一整份 n×n，每核独立跑完整 7744 条语句）。** 文献状态：

| 问题 | 答案 | 依据 |
|---|---|---|
| 有没有文献专门分析 c = p 这个角点？ | **没有。** Solomonik 2016 的界显式限定 c ≤ p^(1/3)；c = p 超出适用域，论文未讨论 | 【原文已读】摘要逐字 "for any c ≤ p^(1/3)" |
| 有没有别的论文做过「每核冗余做完整三对角化」？ | **本次检索未找到。** 检索 `redundant computation parallel eigenvalue` / `communication avoiding eigensolver` / `CAQR` / `shifted block cyclic` 均未命中该形态 | 【检索结论，见 §6】 |
| 这个想法是否荒谬？ | **不荒谬，而且理论方向一致**：c 增大 ⇒ 通信减少，c = p 是通信最小化的极限端点（通信 = 0）；代价是每核 O(n²) 内存 + O(n³) 重复 flop。n=64 时 n² = 4096 元素 × 4 B = **16 KB/核**，UB 188 KB 装得下 —— **这正是「小 n 才允许冗余」的量化条件，而大 n 论文里没人做是因为 n² 会撑爆一切** | 【本报告推算】 |
| 有实测支撑的 CA 工作 | Anderson/Ballard/Demmel/Keutzer, "Communication-Avoiding QR Decomposition for GPUs", IPDPS 2011, [lawn240.pdf](https://www.netlib.org/lapack/lawnspdf/lawn240.pdf)（**我未取到该 PDF 正文，仅确认存在并被 2410.02170 引用**） | 【未读，列入 §6】 |

### 3.4 一句话给工程

**「零通信」不是文献里的算法类别，而是「c = p 的冗余配置」这一极限端点。** 文献能给我们的是：(a) 这个端点合法（通信确实降到 0）；(b) 它的代价是每核 O(n³) 重复 flop 与 O(n²) 内存；(c) **文献没有任何一篇说这个端点在小 n 上有实测优势** —— 所以这条路我们是「第一个吃」，不是「抄来的」。这也意味着 **§5 的建议不能靠引用，只能靠自测**。

---

## §4 Q4 —— 昇腾/CANN 官方批量算子怎么做分派

### 4.1 ★★★ 最重要的发现：官方 `cheevj` 在 n ≤ 129 上**根本没有设备端路径**

> **【官方源码】** `cann/ops-solver` master，`src/cheevj/cheevj_host.cpp`，<https://raw.gitcode.com/cann/ops-solver/raw/master/src/cheevj/cheevj_host.cpp>（Copyright 2026 Huawei，CANN Open Software License v2.0）

函数 `CheevjDispatch()` 的**实际分派顺序**（逐条从源码抄出，顺序即优先级）：

| # | 判据 | 去向 |
|---|---|---|
| 1 | `IsInputDiagonal` 或 `IsInputTwoByTwoBlockDiagonal` | **Host** 直接排序（`SolveInputDiagonal`） |
| 2 | `\|a\|max > 1e6`（`wideScaleThreshold`） | **Host**（Jacobi 或 Householder） |
| 3 | `n ≤ 256` 且（`wideDiagonalScale` 或 `IsInputHermitianTridiagonal`） | **Host** `SolveCompactHostJacobi`（纯 C++ 循环，max 80 sweeps，相对容差 1e-12） |
| 4 | `wideDiagonalScale && n > 256` | **Host** `SolveCompactHostHouseholder` |
| 5 | `n ≥ 130 && !IsFixedShape(n) && paddedN != 0` | **设备核**，但先把矩阵 **pad 到 512 / 1024 / 2048**（`RunPaddedFixed` → `PreparePaddedMatrix` 补哨兵对角元） |
| 6 | `n ≤ 129`（或 `n > 2048`） | **Host** `SolveCompactHostHouseholder` |
| 7 | `n ∈ {512,1024,2048}`（`CHEEVJ_FIXED_N512/1024/2048`） | **设备核** fixed-shape 路径 |

**源码里那句结论性的注释（逐字，这是官方自己写在代码里的）**：

> "注意：当前分发顺序下 `RunPackedOrGeneric` 内部的 `RunGenericDevice`（通用形状设备内核，**`cheevj_kernel.cpp` 整条链路）对任何输入均不可达** —— n<=129 或 n>2048 已被 `TryPackedSpecialCases` 以主机求解处理，512/1024/2048 被 `TryFixedShape` 处理，[130,2048] 非固定形状在上方 `RunPaddedFixed` 返回。"

**对我们的直接含义**：
- 我们的六个格 **(15,1)(16,1)(50,3)(64,4)** 全部 n ≤ 129 ⇒ **官方实现走的是第 6 条：纯 Host CPU 求解**。这就是为什么官方 cheevj 在这几个形状上不可用/无参考价值。
- (200,3)(256,4) 落在第 5 条：**pad 到 512 上设备核**，代价是 2.5~6.5 倍的无用计算量。
- **官方没有任何「batch 维」的概念** —— `cheevj` 签名里没有 `batchSize`，一次只解一个矩阵。所以「批量小矩阵 eigh」在 CANN 里是**完全空白**。

其他从该文件读到的常量（对我们写 kernel 有直接参考价值）：

```
BASE_BLOCK_ELENUM            = 16      // 基础块 16 元素
COL_ALIGNED_ELENUM           = 128     // 列对齐 128 元素
CHEEVJ_BLOCK_SIZE            = 32
CHEEVJ_TILE_M                = 512
CHEEVJ_WORKSPACE_PLANES_N    = 6       // 只要特征值：6 个 workspace plane
CHEEVJ_WORKSPACE_PLANES_V    = 10      // 要特征向量：10 个 plane
CHEEVJ_MAX_SWEEPS            = 32
HOST_OMP_PARALLEL_MIN_N      = 256     // host 回退并行阈值
HOST_OMP_THREAD_NUM          = 16      // host OpenMP 线程数
HOST_OMP_PARALLEL_MIN_ACTIVE = 128
```
分核数用的是 `GetCoreNumAic()`（**AIC 核数**，不是 AIV）—— 与我们的 40 AIV 世界不同，迁移时要换算。

### 4.2 `cmatinv_batched` / `cgetri_batched` 的分派真相

> **【官方源码】+【原文已读】**，均为 master 分支，2026。

| 算子 | n 范围 | batch 范围 | 产品支持 | 分派 |
|---|---|---|---|---|
| **`cmatinv_batched`** | **0 ≤ n ≤ 32**（`InvalidShape`: `if (n < 0 \|\| n > 32) return 1;`） | 0 ≤ batch ≤ **10 000 000** | **仅 Ascend950 系列**（950PR 已验证），其他架构返回 `ACLSOLVER_STATUS_ARCH_MISMATCH` | `ComplexSolver::Context(handle, stream, blocks, ...)` 取 `blocks` → `ComplexSolverMatinv(shape, A, C, info, blocks, stream)` |
| **`cgetri_batched`** | **0 ≤ n ≤ `ComplexSolver::MAX_ORDER`**（文档写 4096） | 0 ≤ batch ≤ **1 000 000** | 同上（仅 950） | `ComplexSolverGetri(shape, A, PivotArray, C, info, /*true*/, blocks, stream)` → 再 `CompleteGetri` |

**关键逐字差异**（这条纠正了我们镜像里的旧认知）：
- `docs/zh/cmatinv_batched.md` 原文：**"支持 `0 ≤ n ≤ 32`；`n > 32` 返回参数错误，**不转调 `CgetriBatched`**。"**
  → 即 **master 版本里 cmatinv_batched 已经不再向 cgetri_batched 转发**（早期镜像版本是 `MATRIX_SHAPE_LIMIT = 32` 时转发）。如果是想「抄分派范式」，要看的是 `ComplexSolverMatinv` 的实现，而不是 host 层。
- `cmatinv_batched` 的 `blocks` 来自 `Context()`，两个 batched 算子**共用同一套 `blocks` 语义**；`cgetri_batched` 传给 `ComplexSolverGetri` 的布尔参数是 **`true`**（区分「批量逐矩阵」与服务端 LU 模式）。

> **我们镜像里那条「`cmatinv_batched` = n<32 时 1 核/矩阵 + 商余分发 `calNum[i]=batch/40+(i<rem)`」的分析（`ref/research/W571y_SMALLN.md` §5.1）在 master 上已不能直接引用**：当前 master 的 host 层不再包含按核均分的显式代码，被收进 `ComplexSolver::*` 里了。**结论仍成立**（1 核/矩阵 + 商余分发是官方范式），但**出处要改成 kernel 侧，不能再引 host.cpp**。

### 4.3 「有没有公开的性能数据」—— 没有

我逐个查了 `ops-solver` 的 `docs/zh/*.md`：
- `cmatinv_batched.md`：**零性能数据**，只有功能/参数/调用步骤；
- `cgetri_batched.md`：**零性能数据**；
- `cheevj.md`：**零性能数据**，且明确写 "本接口包含 AI Core 内核和 Host CPU 数值计算分支，**并非所有输入都在 AI Core 完成特征分解**"。

**CANN ops-solver 仓库里没有任何一个 batched 算子公布了 µs 级性能表。** 这是 §6 的一条。

### 4.4 「batch 小于核数时怎么分」—— 没有专门文档

- `ops-solver` docs 里**没有任何一篇**讨论过 `batchSize < 核数` 的分派策略；
- 检索 `Ascend C 批量矩阵 算子 优化` / `昇腾 小矩阵 批量 算子` / `cann batched matinv` 得到的全部是 **Matmul / FlashAttention / MC² 通算融合** 这三类最佳实践，**没有一篇是「批量小矩阵分解」**；
- 唯一相关的官方文档是泛泛的「算子模板库开发」「GEMM 分块策略」（`developer.huawei.com` 论坛帖，宣传性质，无数据）。

**结论：这块是官方文档的真空区，我们必须自己定标准，同时这也意味着「我们怎么做都不会和官方范式冲突」。**

### 4.5 一份有用的官方旁证：Ascend C 的「分核收益 ≈ 核数比」

> **【检索片段】** 《基于 Ascend C 的 Matmul 算子性能优化最佳实践》（华为云开发者联盟转载）：
> "**优化分核逻辑，实际收益 75 倍，约等于 (20核 / 4核) = 5 倍收益**，并且考虑到核的启动开销，可以认为两者基本一致。优化基本块，实际收益约 3 倍..."
> 同文另一条：「使能大包搬运后，MTE2 耗时从 808 us 下降到 591 us，带宽利用率 3406 GB/s，利用率提升 36%+，Cube 利用率达 80%+」

**可取的一层意思**：在昇腾上，「把同一份工作分到 k 倍核数」的收益**基本就是 k 倍，没有超线性**，且「核的启动开销」被明确承认为可观测项。这从官方最佳实践侧支持了 §2.4 的推算逻辑：**分核的收益是线性的，但屏障的成本是每次固定 kg 级 —— 一旦屏障次数 × 成本超过线性收益，就是负的。**

---

## §5 给我们平台的排序建议（按每个形状）

### 5.1 总原则（三句话）

1. **形态不按形状选，按相位选**：三对角化相 → **一矩阵一核**；λ/Sturm 相 → **一矩阵多核**（区间维度分段，1~17 次屏障）。
2. **核数不是收益，屏障次数才是成本**：判据是 `收益 = T_phase·(1−1/k) − N_barrier·τ`，τ 未知（0.5~5 µs）。
3. **冗余（7744 条语句 × 40 核）不产生加速**，它只把「通信」换成「重复 flop」。在 n=64 上它的唯一价值是「削 MTE2/UB bank 抖动 + 参数投机」，**不能当加速手段上报**。这点必须在文档里写死，否则会误导后续优化方向。

### 5.2 逐形状推荐

| 形状 | 推荐形态 | 占核 | 屏障次数 | 依据 | 预期收益 |
|---|---|---|---|---|---|
| **(15,1)** | **1 核，纯串行**。batch=1 且 n=15 → 完全无并行维度。全部精力放单核内部（减少阶梯、减少 UB 搬运） | 1 | **0** | 文献地板：单次小 eigh 调用 122~237 µs（§1.1 第 4 条）；我们已 50 µs，说明我们的阶梯已经比通用库短 | 靠**减少固定开销**，不靠并行。目标：50 → 30 µs 级 |
| **(16,1)** | 同上，**与 (15,1) 共用同一份 kernel**，n=16 对齐到 16 的整倍数没有额外收益，别为它写专门路径 | 1 | **0** | 同上 | 同上 |
| **(50,3)** | **三对角化：3 核（一矩阵一核，零通信）**<br>**Sturm：3 矩阵 × 13 核分段（共 39 核），每趟 1 次屏障** | 3 → 39 | 0 → 17 | §2.4（n=50 的 flop ≈ 1.7e5，屏障成本 > 全部计算）、§2.5（λ 相预算） | 155 µs 里若 λ 相占 ~45%，分段可拿回 ~60 µs（τ≤2 µs 时） |
| **(64,4)** | **三对角化：4 核（一矩阵一核，零通信）**<br>**Sturm：4 矩阵 × 10 核分段（共 40 核），每趟 1 次屏障** | 4 → 40 | 0 → 17 | §2.4 推算：62 次 Householder 屏障 × τ = 31~310 µs vs 全部计算 24~194 µs ⇒ 跨核切三对角化**数学上不成立** | 188 µs → 目标 ~110~130 µs（取决于 τ） |
| **(200,3)** | **三对角化：3 核**（n=200 的 flop ≈ 1.07e7，仍不值得跨核）<br>**Sturm：3 × 13 核**，或**若 Sturm 占比 > 60% 则 3 核只做三对角化、Sturm 全 40 核** | 3 → 39 | 0 → 17 | §2.4/§2.5；n=200 时 MKL/cuSOLVER 交叉点已过（§1.2），算法上应向「少迭代 + 高精度 QR」倾斜 | 主要靠算法（Sturm 趟数）而非并行 |
| **(256,4)** | **同 (200,3)**；额外：n=256 **正好是官方 `HOST_OMP_PARALLEL_MIN_N = 256` 的阈值**，说明官方也认为 256 是「host 并行开始有意义」的界 —— 这是个巧合的交叉验证 | 4 → 40 | 0 → 17 | §4.1 常量表 | 同上 |

### 5.3 为什么「一矩阵多核做三对角化」在六格里全都不该做（一句话版）

> 文献实测的核数上限是 **n=24000 时 24 核、n=3537 时 4 线程**（§2.1/§2.2），**随 n 单调下降**；外推到 n=64，上限 = 1。我们的屏障次数（62 次）× 屏障成本（0.5~5 µs）= 31~310 µs，已经超过整块计算的 24~194 µs。**不是「收益小」，是「收益为负」。**

### 5.4 落地顺序（如果只能改一处）

1. **先测 τ**（40 AIV 全核屏障实测 µs 数）。这是唯一能决定 5.2 表右两列的数字，且它是**我们独有的、文献里查不到的**数据。
2. **τ ≤ 2 µs** ⇒ 做「Sturm 区间分段 + 每趟 1 屏障」，预期 4 个批量格各拿回 40%~50%。
3. **τ > 2 µs** ⇒ **六格全部放弃跨核**，转单核内部优化（减少 Sturm 趟数、n=64 的 17 趟降到 12 趟、WY 表示减半、UB 常驻避免重搬）。此时「一矩阵一核」就是终局形态，(200,3)(256,4) 则可以考虑「3/4 核跑、剩下 36 核做**不同参数投机**（不同 shift 数 / 不同分段数），取最快者」——这是冗余唯一合法的用法。

---

## §6 未证实 / 查不到清单（**不要引用这里的任何数字当成事实**）

### 6.1 明确查不到（本次检索确认的空白）

| # | 查不到的东西 | 我做了什么 | 影响 |
|---|---|---|---|
| **A** | **n ≤ 128 区间上 D&C vs QR vs Jacobi vs MRRR 四者的同硬件实测对比表** | exa/tavily/multi_search 多轮，命中 jsjkx 2023（只有摘要）、arXiv 2207.04228（只有 dim<32 vs torch.svd）、NVIDIA slide（无 MRRR）。**没有找到任何一张四方对比表** | §1.6 只能给「间接推断」，不能给表 |
| **B** | **`syevjBatched` 的 `n ≤ 32` 限制的官方原文段落** | 三次尝试（CUDA 13.4 主页 / CUDA 9.2 archive / tavily），`web_fetch` 每次在 2.4.1.19 处被 36 KB 截断，第 2.4.3.16 节取不到 | 该限制在社区广泛引用（含 pytorch/cuSOLVER 相关讨论），但**我没有取到 NVIDIA 原文**。若要在文档里写，必须自己去 CUDA 文档确认 |
| **C** | **`cheevj` / `cmatinv_batched` / `cgetri_batched` 的任何 µs 级性能数据** | 逐个读完 `docs/zh/{cheevj,cmatinv_batched,cgetri_batched}.md` + 两个 `*_host.cpp` | 官方**零**性能数据。我们的 155/188 µs 没有官方基线可比 |
| **D** | **「batch < 核数时怎么分」的官方文档** | 中英文各 3 组检索 + 仓库 docs 全扫 | 真空。§4.4 |
| **E** | **CAQR / 通信避免三对角化的具体同步次数（数值，不是 O 记号）** | 取到 Solomonik 2016 的摘要与 §I 的 `S = O(√(cp))`；**没有取到该文正文里「本文算法的 S 具体是几次」那一段**（ar5iv 正文被截断在 Algorithm 2 的 BSP 代价推导处） | §3.2 只能给 O 记号，**不能给「p=40 时是 6 次」这种精确值**（我文中写「约 6 次量级」是**推算**，不是原文） |
| **F** | **Anderson/Ballard/Demmel/Keutzer "CAQR for GPUs" (IPDPS 2011) 的 GPU 实测数字** | 只确认论文存在（lawn240.pdf，被 2410.02170 引用），**未取到 PDF 正文** | §3.3 最后一行只能标「未读」 |
| **G** | **「每核冗余做完整三对角化」的任何先例论文** | `redundant computation parallel eigenvalue` / `communication avoiding eigensolver` 全命中失败 | §3.3：**未找到 ≠ 不存在**。这条要写进我们的 novelty 声明时必须谨慎措辞（「在我们检索范围内未发现」） |
| **H** | **40 AIV 全核屏障（cross-core barrier）的实测代价** | 题给就是「代价未公开，工程估计 0.5~5 µs」；本次检索未找到昇腾屏障成本的任何公开测量 | **这是整份报告最大的不确定性**，§5 全部结论都挂在它上面 |

### 6.2 取到了但**不可信 / 不能直接用**的数字

| # | 数字 | 问题 | 处理建议 |
|---|---|---|---|
| **I** | Chien slide 的 syevj/syevd GFlop/s 表（§1.2） | **二手转录**（sambuz 抓的 PPT），且我**没有取到原图**，数字来自搜索摘要片段。列顺序、单位都有转录错位风险 | 只用趋势（n≤128 Jacobi 最快、n≥256 交叉），**不要引用具体 GFlop/s 数值** |
| **J** | 「MAGMA 2024：小矩阵时 cuSOLVER 更优」 | 只有 tavily **检索片段**，未取到 IJHPCA 原文 | 可作为方向性引用；精确措辞需回原文核对 |
| **K** | 「优化分核逻辑，实际收益 75 倍，约等于 (20核/4核)=5 倍」（§4.5） | 原文**自相矛盾**（75 倍 vs 5 倍），转载站错字概率高 | 只取「分核收益≈核数比、无超线性」这一层，**不引用任何倍数** |
| **L** | Courteille "CUDA 6 and Beyond" 的逐 N 计时（N=64 → 160 µs） | 只有**检索片段**，未取到 talk PDF 正文；不确定测的是 eigh 还是别的例程 | 只用来支持「小 n 单次调用是常数级地板」这一趋势 |
| **M** | jsjkx 2023 的「接近 4.11 TFLOPS on V100」 | 只有**摘要**，PDF 下载两次 30 s 超时；不知测试的 n/batch/精度（摘要说是 Hermitian，但没写单/双精度） | 引用时必须注明「摘要级，条件不明」 |
| **N** | 「iterative method 只占 Dsyevd 的 3%」（arXiv 2410.02170 §5.5） | **数字本身可信（原文已读），但不可迁移到 n=64** | **禁止引用到我们的 n=64 场景**：他们 n=65536，O(n³) 淹没 O(n²)；我们 n=64 时 λ 相实测占 45%。这条列出来是为了**防止别人拿它来否定我们优化 Sturm** |
| **O** | 「PLASMA-DSYTRD 130 Gflop/s / 50× / 12×」（§2.2） | 原文已读，**但 n=24000、48 核 AMD Opteron（2011）** | 可引用「24 核上限」这个结构性结论；**Gflop/s 绝对值与我们无关** |

### 6.3 需要我们自己补测才能闭合的三件事

1. **τ（全核屏障 µs）** —— 决定 §5 全表。
2. **n=64 的 155/188 µs 里，三对角化 : λ 相的真实切分** —— 题给「17 趟 Sturm 占 45%」，但 (50,3)(64,4) 的实际占比未给。若 λ 相其实只占 20%，§5 的 Sturm 分段收益要打对折。
3. **n=15/16 的 50 µs 里，固定开销（启动/tiling/数据搬运）占多少** —— 决定 (15,1)(16,1) 是「优化阶梯」还是「已经到地板」。

---

## 附：本次检索的完整来源清单

| # | URL | 年份 | 类型 | 读了什么 |
|---|---|---|---|---|
| 1 | <https://epubs.stfc.ac.uk/manifestation/1885/DLTR-2007-005.pdf> | 2007-11 | 技术报告（STFC DL-TR-2007-005） | **全文**（17 页），Table 1~6 |
| 2 | <https://icl.utk.edu/files/publications/2011/icl-utk-467-2011.pdf> | 2011 | 会议论文（SC'11） | 摘要 + §9.5 扩展性（经 r.jina.ai 代理取到） |
| 3 | <https://ar5iv.labs.arxiv.org/html/1604.03703> | 2016 | arXiv 预印本 | 摘要 + §I（BSP 复杂度） |
| 4 | <https://arxiv.org/html/2410.02170v1> | 2024 | arXiv 预印本 | 全文（§1/§2/§3/§5/§6/§7） |
| 5 | <https://raw.gitcode.com/cann/ops-solver/raw/master/src/cheevj/cheevj_host.cpp> | 2026 | **官方源码** | 全文（含 `CheevjDispatch` 与那段不可达注释） |
| 6 | <https://raw.gitcode.com/cann/ops-solver/raw/master/docs/zh/cheevj.md> | 2026 | 官方文档 | 全文 |
| 7 | <https://raw.gitcode.com/cann/ops-solver/raw/master/src/cmatinv_batched/cmatinv_batched_host.cpp> | 2026 | 官方源码 | 全文（`InvalidShape`: n≤32） |
| 8 | <https://raw.gitcode.com/cann/ops-solver/raw/master/docs/zh/cmatinv_batched.md> | 2026 | 官方文档 | 全文（"n>32 不转调 CgetriBatched"、仅 Ascend950） |
| 9 | <https://raw.gitcode.com/cann/ops-solver/raw/master/src/cgetri_batched/cgetri_batched_host.cpp> | 2026 | 官方源码 | 全文 |
| 10 | <https://raw.gitcode.com/cann/ops-solver/raw/master/docs/zh/cgetri_batched.md> | 2026 | 官方文档 | 全文（n≤4096, batch≤1e6） |
| 11 | <https://www.jsjkx.com/EN/10.11896/jsjkx.220100232> | 2023 | 期刊（计算机科学 50(4):397-403） | **仅摘要**（PDF 超时） |
| 12 | <https://ar5iv.labs.arxiv.org/html/2207.04228> | 2022 | arXiv 预印本 | 摘要 + §1 |
| 13 | <https://api.github.com/repos/pytorch/pytorch/issues/22573> | 2019 | Issue（含可复现脚本+实测） | **body 全文** |
| 14 | <https://www.sambuz.com/doc/jacobi-based-eigenvalue-solver-on-gpu-ppt-presentation-469314> | 2019? | **PPT 二手转录** | slide 1~8 文字（性能表被截断，数字来自检索片段） |
| 15 | <https://docs.nvidia.com/cuda/cusolver/index.html> | 2026 | 官方文档 | TOC（第 2.4.3.16 `syevjBatched` / 2.4.5.9 `XsyevBatched` 存在于目录） |
| 16 | <https://journals.sagepub.com/doi/10.1177/10943420241261960> | 2024 | 期刊（IJHPCA） | **仅检索片段** |
| 17 | <https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html> | 2024 | 官方案例转载 | **仅检索片段** |
| 18 | <https://mumps-solver.org/doc/ud_2017/Courteille_Talk.pdf> | 2014? | 会议 talk | **仅检索片段** |
| 19 | <https://www.netlib.org/lapack/lawnspdf/lawn240.pdf> | 2011 | 会议论文（IPDPS） | **未读**（仅确认存在） |
| 20 | <https://github.com/tensor4all/tenferro-rs/issues/1852> | ? | Issue | **读不到正文；标题声称「syevjBatched n≤32 是性能拐点而非 cuSOLVER 限制」，无任何数据支撑，判定不可用，已排除** |

### 附注：一份被排除的来源

检索中出现 `github.com/tensor4all/tenferro-rs/issues/1852`，标题断言「`syevjBatched` n ≤ 32 guard is a performance knee, not a cuSOLVER limit; `cusolverDnXsyevBatched` is faster at every n >= 32」。我尝试取正文，被 GitHub 页面骨架截断，**无法验证任何数字**。**该断言的措辞（「performance knee」）与常见的 AI 生成 issue 高度相似，且无基准代码/硬件/时间戳，本报告不予采信**，也不建议任何人据此改写选路逻辑。
