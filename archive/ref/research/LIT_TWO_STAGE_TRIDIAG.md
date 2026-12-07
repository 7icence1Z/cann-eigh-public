# LIT_TWO_STAGE_TRIDIAG — 两阶段三对角化 / 带状求解 / 小 n 批量 / 块 Jacobi 文献检索报告

- **检索日期**：2026-11-03
- **目标平台（固定上下文）**：昇腾 910B / Atlas A2，40 AIV 核，1.8 GHz，UB 188416 B/核，fp32 向量峰值 **9.22 TFLOPS**，**无跨核 allreduce**（只有核间同步 / 少量共享通路）
- **任务**：实数对称 `eigh`，判据 `|Δλ|≤1e-4+1e-4|λ|`、`‖VᵀV−I‖_F≤1e-4`、`‖A−VΛVᵀ‖_F≤1e-4‖A‖_F`；形状 (15,1)(16,1)(50,3)(64,4)(200,3)(256,4)，**12 格全过才有分**
- **现状**：Householder 分块 WY（B2 形态），n=64 用 4 核 188 µs；n=256 用 4 矩阵串行 193 ms
- **证据等级标注**：`[A]` = 我 `web_fetch` 读到原文正文；`[B]` = 读到摘要 / 官方文档正文；`[C]` = 仅拿到检索摘要片段（原文正文未取到）
- **铁律遵守**：本文件是本次任务唯一写出的文件。未修改任何 kernel 源码，未提交。

> **阅读提示**：本报告的一切数字都标明来源与年份。凡我没有真正取到原文的，在 §6 单列，绝不补写。

---

## §0 六行摘要

1. **两阶段在我们的机器上、在我们的尺寸上不值。** 文献里两阶段的全部收益来自"把 BLAS-2 换成 BLAS-3/GEMM"，而 GEMM 的收益正比于**机器平衡（峰值算力 ÷ 峰值带宽）**；昇腾 910B fp32 的机器平衡约 **5.8–12 FLOP/B**，比 A100 fp32（12.5）还低、远低于 SW26010-Pro（≈45）和 A100-TF32（≈100），是文献所讨论场景里**最低档**——按 ICS'25 自己的判据，这一档"已经饱和，再提高 OI 换不来时间"（FP32 下 2D Fusion 只换来 EVD 平均 1.06×）。
2. **最硬的一条规模证据**：ELPA 在 40 核 Skylake 上，n=1024 时两阶段（0.13 s）**比单阶段（0.11 s）慢 18%**；n=8192 才反超（5.57 s vs 10.7 s）。我们的 n=256 比这个"已经输的尺寸"还小 4 倍。
3. **代价结构**：阶段一只做 4/3·n³ 的 GEMM；阶段二（带→三对角，bulge chasing）约 **6·nb·n²** 次浮点运算，且是 memory-bound、逐元素、**有强串行依赖**（n−2 个 sweep）；**要特征向量时还要再加一次 st2sb 反变换**，整体复杂度从 **4n³ 变成 6n³** 甚至更高——纯亏 50%+ 的运算量，去换一个我们平台换不动的 GEMM 化。
4. **甜点带宽**：LAPACK 官方默认 `KD = 32`（单线程实对称）/ `64`（2–4 线程）/ `160`（>4 线程），`IB = 16/32/40`；实测最优在 **NB = 80**（48 核 Opteron，SC'11）、**w ≈ 256**（受 L2/LDM 容量约束，ICS'25）、经验规则 **b < 0.25·w**（ICS'25 转引 Dongarra）。带宽越大阶段二越慢，这个权衡是两阶段的**结构性成本**，不是调参问题。
5. **n=256 的文献最优选是单阶段（Householder 一类）+ 三对角 D&C/QR**，不是两阶段；且 (256,4) 这个 batch 太小，**并行度只能从"矩阵内"拿，拿不到"批间"**——这正是我们现在 4 核 193 ms 的病根所在，换算法族治不了。
6. **块 Jacobi（block Jacobi）与我们已经证伪的循环 Jacobi 是两件不同的事**：块 Jacobi 有 2014–2025 的收敛性理论（动态排序下全局收敛 + 渐近二次收敛）和 SVD 侧实测，但**对称 EVD 侧的 µs 级横向对比表我没找到**（§6 明列）。它对我们最现实的价值是"高相对精度 + 天然并行"，不是"更快"。

---

## §1 Q1 — 两阶段（two-stage）三对角化的现代做法

### 1.1 谱系：谁做了什么（时间线）

| 年份 | 工作 | 贡献 | 证据 | 来源 |
|---|---|---|---|---|
| 1994 | Bischof & Sun, *Parallel tridiagonalization through two-step band reduction* | 两阶段范式的起点：先把满矩阵降到窄带，再降到三对角 | [B] | https://ieeexplore.ieee.org/document/296622 (1994, 论文) |
| 2000 | Bischof, Lang, Sun, *A framework for symmetric band reduction*, ACM TOMS 26(4):581–601 | SBR 统一框架；**关键结论：只有在"只要特征值"时才减少浮点运算** | [B] | https://doi.org/10.1145/365723.365735 (2000, 论文) |
| 2000 | *Algorithm 807*（同组） | SBR 的参考实现（Fortran 工具箱） | [C] | https://doi.org/10.1145/365723.365736 (2000, 论文/软件) |
| 2011 | Luszczek, Ltaief, Dongarra, LAPACK Working Note 244 | tile 版两阶段 + left-looking bulge chasing；16 核 Xeon 上 10× / 2.5× | [A] | https://netlib.org/lapack/lawnspdf/lawn244.pdf (2011, 技术报告/LWN) |
| 2011 | Haidar, Ltaief, Dongarra, SC'11 | 48 核 Opteron 上 130 GFLOP/s，50× / 12× | [A] | https://icl.utk.edu/files/publications/2011/icl-utk-488-2011.pdf (2011, 会议论文) |
| 2012/2015 | *Communication avoiding successive band reduction* (PPoPP'12) / *Avoiding Communication in SBR* (TOMS 2015) | 带矩阵三对角化的通信下界与 CA 算法 | [B] | https://doi.org/10.1145/2370036.2145822 (2012)；https://doi.org/10.1145/2686877 (2015) |
| 2017 | Rodríguez-Sánchez et al., *Look-Ahead in the Two-Sided Reduction to Compact Band Forms* | 阶段一加 look-ahead；**块大小 b 可以与目标带宽 w 不同** | [A] | https://ar5iv.labs.arxiv.org/html/1709.00302v2 (2017, arXiv:1709.00302) |
| 2020–2025 | LAPACK 官方 `{he,sy}trd_2stage` / `{he,sy}evd_2stage` family | 两阶段进入参考 LAPACK | [A] | https://www.netlib.org/lapack/explore-html/d2/d6e/group__hetrd__2stage.html (LAPACK 3.12.1 文档, 2025) |
| 2025 | Zhou, Zong, Jin, Li, Xue (清华), ICS'25 *An Efficient 2D Fusion Method...* | st2sb 的 2D Fusion；**唯一在"纯向量众核"（SW26010-Pro）上的两阶段实测** | [A] | https://hpcrl.github.io/ICS2025-webpage/program/Proceedings_ICS25/ics25-51.pdf (2025, 会议论文) |
| 2024 | *Extracting the Potential of Emerging Hardware Accelerators for Symmetric EVD* | DBR（detached band reduction）+ 加速器上做 bulge chasing | [A] | https://arxiv.org/html/2410.02170v1 (2024, arXiv:2410.02170) |
| 2025 | *Pipelined Dense Symmetric EVD on Multi-GPU Architectures* | 多 GPU 流水线两阶段；**明确写出"小矩阵该用单阶段"** | [A] | https://arxiv.org/html/2511.16174 (2025, arXiv:2511.16174) |

### 1.2 SSBR（Successive Band Reduction）到宽带的经典结论

**Bischof, Lang & Sun (2000) 的摘要原文（经 Crossref API 取到）**`[B]`：

> "We develop an algorithmic framework for reducing the bandwidth of symmetric matrices via orthogonal similarity transformations. This framework includes the reduction of full matrices to banded or tridiagonal form and the reduction of banded matrices to narrower banded or tridiagonal form, possibly in multiple steps. **Our framework leads to algorithms that require fewer floating-point operations than do standard algorithms, if only the eigenvalues are required.** In addition, it allows for space-time tradeoffs and enables or increases the use of blocked transformations."

这段话是整份报告里**最值钱的一句**，因为它把两阶段的适用边界钉死在"只要特征值"上：

- **只要 λ**：SBR 可以比单阶段 Householder **更少**的浮点运算（因为带矩阵阶段可以用更便宜的变换 + 不做完整反变换）。
- **要 λ 和 V**：反变换（st2sb / SBR-Back）必须做，运算量**变多**。arXiv:2511.16174 直接给了公式级结论`[A]`：

> "two-stage EVD ... converts many BLAS2 operations in one-stage EVD, but it **increases the time complexity from O(4n³) to O(6n³)** because BC-Back contributes ..."

**我们的任务必须交特征向量 → 我们落在"变多"那一侧。** 这一条独立于硬件，先亏 50% 运算量。

### 1.3 每阶段的代价（公式）

| 阶段 | 内容 | 代价 | 来源 |
|---|---|---|---|
| 阶段一 `sy2sb` | 满矩阵 → 带宽 w 的带矩阵；面板 = n×w 高瘦矩阵的 QR（TSQR）+ 尾部 `syr2k` 更新 | **4/3·n³ FLOPs**（全 GEMM/BLAS-3） | lawn244 §"4n³/3"`[A]`；ICS'25 表 1 列 "4/3 N³"`[A]` |
| 阶段二 `sb2st` | 带 → 三对角；**逐元素 bulge chasing，n−2 个 sweep** | **≈ 6·nb·n² FLOPs**（线性于带宽，二次于 n） | SLATE SWAN#17 (2021) 原文句 "It involves 6nbn² operations"`[C]`（检索摘要命中原文）；sweep 数 n−2 见 arXiv:2410.02170`[A]` |
| 反变换 `st2sb` | 三对角特征向量 → 带矩阵特征向量（**要 V 就必须做**） | 1D Fusion 下约 **4·b·(w+b)·N³** 量级（ICS'25 推导）；直接 BLAS-2 做是 **O(N³) 次访存** | ICS'25 §2.1`[A]` |

**"需要多少次 GEMM"**：
- 阶段一：面板步数 ≈ **n/w**，每步 1 次高瘦 QR + 1 次 `syr2k` 尾部更新 → 约 **2·(n/w)** 次大 BLAS-3 调用。
- 阶段二/反变换：ICS'25 明确说现代实现用 **blocked Householder（compact WY）+ 1D Fusion** 把 st2sb 变成 GEMM，融合因子 b 受 `b < 0.25·w` 约束`[A]`。
- 更细的 GEMM 切分：DBR 的一例（b=32, nb=256）——非递归面板产生 **7 个 k=32 的 GEMM**；递归面板产生 **4 个 k=32 + 2 个 k=64 + 1 个 k=128** 的 GEMM（arXiv:2410.02170）`[A]`。**注意这些 GEMM 的 k 维很小（32–128）**，在向量单元上并不"胖"。

### 1.4 最优带宽容度（这是本题的关键参数）

| 来源 | 场景 | 推荐的带宽 / 块大小 |
|---|---|---|
| **LAPACK 官方默认**（`IPARAM2STAGE`, ISPEC=17/18）`[A]` | 单线程，实对称 | **KD = 32, IB = 16** |
| 同上 | 2–4 线程 | **KD = 64, IB = 32** |
| 同上 | >4 线程 | **KD = 160, IB = 40**（复数：128/32） |
| SC'11 实测`[A]` | 48 核 Opteron 8439SE，n=2k–24k | **NB = 80** 整体最优（NB∈{40,80,160} 里挑） |
| ICS'25`[A]` | A100 / SW26010-Pro | **w = 256**（除 SW26010-Pro 取 96，受 LDM 容量限制） |
| ICS'25 转引 Dongarra 等经验规则`[A]` | st2sb 融合因子 | **b < 0.25·w** |
| arXiv:2410.02170`[A]` | H100 | "In SBR, the typical choice is b = nb = 64" |

**给我们的直接读数**：w=32 对应 n=256 时带只占 256×33×4 B ≈ **33.8 KB**，塞进 188 KB UB 毫无问题；w=160 时是 165 KB，已经贴着 UB 上限，而且阶段二的 working set 还要更大。**如果要试两阶段，w 只能取 32 附近，绝不可能取到"甜点"的 80–256**——而区间越小，阶段一的 GEMM 越瘦（n×32 的高瘦 QR），GEMM 化收益越小。这是一个**自我否定的耦合**：我们被迫选一个文献认为不够大的 w，而小 w 恰好是两阶段收益的来源。

### 1.5 实测加速倍数（表）——必须区分"要/不要特征向量"

| 来源 | 硬件 / 核数 | n | 对比基线 | 加速 |
|---|---|---|---|---|
| lawn244 (2011)`[A]` | 16 核 Intel Xeon E7340 @2.4 GHz | n=16000 | 多线程 LAPACK + MKL BLAS | **10×** |
| 同上 | 同上 | n=16000 | Intel MKL 自家 SBR 版 TRD | **2.5×** |
| SC'11 (2011)`[A]` | 8 路 × 6 核 AMD Opteron 8439SE，48 核 @2.81 GHz，fp64 峰值 539.5 GFLOP/s | n=24000 | LAPACK v3.2 | **50×**（达 130 GFLOP/s ≈ 24% 峰值） |
| 同上 | 同上 | n=24000 | Intel MKL v10.3 | **12×** |
| arXiv:2410.02170 (2024)`[A]` | H100 | 大 n | **单阶段三对角化** | **≈ 1.6×（"the speedup is only around 1.6x"）** |
| 同上`[A]` | H100 | 大 n | cuSOLVER 三对角化 | 10.1× |
| 同上`[A]` | H100 | 大 n | MAGMA（含两阶段） | 6.0× |
| ICS'25 (2025)`[A]` | A100 | n>24k | MAGMA 两阶段 | st2sb **1.21×** → 端到端 EVD **1.06×** |
| ICS'25 (2025)`[A]` | SW26010-Pro（纯向量众核） | n=1024–10240 | 移植自 LAPACK 的两阶段 | st2sb **1.94×** → 端到端 EVD **1.19×** |
| arXiv:2511.16174 (2025)`[A]` | 8×A100 | 大 n | cuSOLVERMp / MAGMA | **5.74× / 6.59×**（但绝对值仅 2.18/2.37 TFLOPS = 1.3%/1.5% 峰值） |

**读这张表的正确方式**：
1. 2011 年那种 10×–50×，是拿**串行 LAPACK 参考实现**（1–2.5 GFLOP/s）当分母，本质是"打败了没优化的代码"。2011 之后基线涨了，倍数就塌到 **1.6×**（2024, H100，两阶段 vs 单阶段三对角化）、**1.06×**（2025, A100，端到端 EVD）。
2. 2024 年那条 `1.6×` 是最干净的"两阶段本身值多少"的度量（同作者组，同硬件，只差算法）。
3. **2025 年的 1.06× 甚至是在"已经做了 2D Fusion 优化"之后**——1D→2D Fusion 这么大幅度的重写，端到端只买 6%。

### 1.6 非 GPU / 众核 / 其他架构的实测数据（本题重点）

**找到的最贴近我们的一个平台：SW26010-Pro（神威众核）**——纯向量单元、无 tensor core、每核组 64 KB LDM、**51.2 GB/s per CG**、fp32/fp64 各 2.3 TFLOP/s per CG（ICS'25 硬件表）`[A]`。

ICS'25 在它上面的结论`[A]`：

> "On the SW26010-Pro, 2D Fusion accelerates st2sb of the two-stage eigensolver tuned on LAPACK with an average speedup of **1.94×**, leading to a **1.19×** EVD speedup in both FP32 and FP64."

即：**在这台和昇腾最像的机器上，把反变换优化了将近 2 倍，端到端也只有 1.19×。** 而且这是在 n=1024–10240 的尺度，不是 256。

**CPU 多核（非 GPU）上的两阶段规模分辨数据**（下表是整个报告里我认为第二值钱的表）：ELPA-AEO，Bungartz et al. 2020，Drezden/IOS Press，doi:10.3233/APC200095`[A]`

> **Table 1. ELPA runtimes (s) on a full Skylake node (40 cores in total) equipped with two NVIDIA Volta V100 GPUs.**（ELPA 以纯 MPI 运行，40 个 rank）

| matrix size | ELPA 1（CPU） | ELPA 2（CPU） | ELPA 1（GPU） |
|---|---|---|---|
| 1024 | **0.11** | 0.13 | 0.93 |
| 8192 | 10.7 | **5.57** | 8.45 |
| 20000 | 110 | 52.7 | 37.0 |
| 65536 | 5795 | 2551 | **733** |

> **Table 3. Computational time required for solving the KS equations in seconds for ELPA1 and ELPA2 (CPU-only and CPU+GPU calculations) as well as for the optimal settings found by ELPA's autotuning functionality.**

| Number of basis functions | ELPA1 CPU-only | ELPA1 CPU+GPU | ELPA2 CPU-only | ELPA2 CPU+GPU | Optimal |
|---|---|---|---|---|---|
| 13,392 | 16.03s | 13.29s | **10.38s** | 12.05s | 10.38s |
| 31,744 | 211.40s | 89.38s | 110.90s | 99.72s | 88.73s |

**从这两张表能读出 4 条**：
1. **n=1024 时两阶段输 18%**（0.13 vs 0.11）。这是我能找到的、**最小的"两阶段被实测打败"的官方尺寸**。我们 n=256 还小 4 倍。
2. n=8192 起两阶段在 CPU 上稳定领先约 **1.9×**。
3. **GPU 救不了两阶段**：ELPA 作者原话`[A]`——"ELPA 1-stage can run significantly faster using GPUs, **which is not the case for ELPA 2-stage, where the speed-up is moderate to none at the moment**."（2020 年，V100 时代）
4. 规模继续变大后**单阶段 + GPU 反超**：31,744 基函数时最优是 ELPA1+GPU（89.38s），比两阶段 GPU（99.72s）快。

**ARM 架构**：ARM Performance Libraries 的参考手册里**确实存在** `ssytrd_2stage` 条目（说明商业 ARM 库把它当作正式 API 提供）`[C]`：https://support.arm.com/documentation/101004/2607/LAPACK-Linear-Algebra-Package/LAPACK/ssytrd-2stage —— 但该页面对我 403，**具体在 AArch64/NEON 上的加速数字没取到**（见 §6）。这是"存在但没有数据"，不能说"ARM 上有效"。

**DSP / 无 allreduce 众核**：**没有找到任何 DSP、或无跨核归约架构上的两阶段实测。** 见 §6。

### 1.7 关键判断：为什么"无 tensor core + 无跨核 allreduce"会杀掉两阶段的收益

ICS'25 把机理讲得最清楚，可以直接拿来当判据`[A]`：

> 两阶段之所以快，是因为阶段一的 GEMM 有高 **operational intensity（OI, FLOP/Byte）**，能匹配 **machine balance（峰值算力 ÷ 峰值带宽）**；但 st2sb 的 OI 受带宽 w 与融合块 b 限制，"the best time lower bound of st2sb is achieved when its OI matches the machine balance"。

文中的 machine balance 实测口径`[A]`：

| 平台 | fp32 峰值 | 峰值带宽 | machine balance |
|---|---|---|---|
| A100（fp64 / fp32 各 19.5 TFLOP/s） | 19.5 TFLOPS | 1.56 TB/s | **12.5** |
| A100（TF32 155.9 TFLOP/s） | 155.9 TFLOPS | 1.56 TB/s | **≈100**（原文："machine balance close to 100 under TF32"） |
| SW26010-Pro（每 CG） | 2.3 TFLOPS | 51.2 GB/s | **≈45** |
| **昇腾 910B（本任务，fp32 向量）** | **9.22 TFLOPS** | **≈1.6 TB/s（假设，见 §6）** | **≈5.8** |

**三条推论**：

1. **机器平衡越低，两阶段的收益越小。** 因为两阶段是在"用更多运算量换更高 OI"；当机器平衡只有 5.8 时，一个算术强度 40 FLOP/B 的 n=256 GEMM 早就过 compute-bound 线了，**再把它"GEMM 化"不会更快**。ICS'25 在 FP32 侧观察到同样现象：低平衡下 st2sb 用 1D Fusion 已接近饱和，2D Fusion 带来的 25% 额外运算吃掉了全部收益（这也是他们 FP32 端到端只有 1.06× 的原因）。
2. **"无跨核 allreduce"进一步砍掉阶段一的收益。** 阶段一要靠大 GEMM 摊薄同步；我们没有跨核归约，只能靠核内 UB 局部完成，于是**可用的 GEMM 规模 = 单核 UB 能装下的规模**（188 KB ≈ 一个 256×256 fp32 矩阵的 0.7 个）。这恰好把 n 钉死在"不能靠分块变大"的位置。SW26010-Pro 用 LDM 做同样的事，而且它的 CG 内还有寄存器级通信；我们连这个都没有——**我们比 SW26010-Pro 更不利**。
3. **阶段二（bulge chasing）的串行性在我们这里被放大成灾难。** SC'11 原话`[A]`："the kernels of the second stage are clearly memory-bound and rely on **Level 1 BLAS** operations. Their performances will be solely guided by how much data can fit in the actual cache memory."；阶段二是 **n−2 个串行 sweep**。零通信 → 我们只能让每个核自己跑完自己的 sweep，40 个核里大部分在等。**两阶段把"串行段"从 1 段变成 2 段，且新增的这段恰恰是最难并行的。**

**结论（Q1）**：两阶段的收益在文献里是**大 n（≥4k–8k）+ 高机器平衡（≥12.5，最好 ≥45）+ 有跨核高效归约**三件事的乘积。我们三件全不满足，且尺寸差 1–2 个数量级。**不值。**

---

## §2 Q2 — 带状矩阵的特征值求解

### 2.1 "带 → 三对角"之后有哪几条路

| 路线 | 做法 | 优点 | 缺点 | 来源 |
|---|---|---|---|---|
| **sb2st + 三对角求解器**（LAPACK/PLASMA/ELPA 路线） | bulge chasing 降到三对角，再 `stevd`/`stemr`/`stev` | 直接复用成熟三对角核 | **必须做 st2sb 反变换**；bulge chasing 串行 + memory-bound | ICS'25`[A]`、SC'11`[A]` |
| **BD&C**（block divide & conquer，带矩阵直接分治） | 把带矩阵二分，用低秩修正合并，**完全不做三对角化** | **绕开三对角化 ⇒ 绕开反变换**；大 n 相对带宽时最快 | 实现复杂；合并阶段有稠密 GEMM | Moldaschl & Gansterer 2014`[B]` |
| **BTF**（band twisted factorization） | 带矩阵直接做 twisted factorization | 特征值分离时最快 | 当前版本需要三对角化，且**只出特征值** | 同上`[B]` |
| **band MRRR / band spectral D&C** | 直接在带上做相对鲁棒表示 | 相对精度 | 工程化程度低 | 见 §2.4 与 §6 |

Moldaschl & Gansterer (2014), *Comparison of eigensolvers for symmetric band matrices*, Science of Computer Programming, doi:10.1016/j.scico.2014.01.005 的摘要（经 OpenAlex 倒排索引重建，个别词序经整理）`[B]`：

> 对比了 LAPACK / PLASMA 的三对角化路线 与 **BD&C**、**BTF**。"Avoiding the tridiagonalization process sidesteps the cost of the backtransformation of eigenvectors." 并且发现三对角化路线的**另一个缺点**：在某些场景下，变换累积与反变换步骤会出现**大量 gradual underflow（次正规数）**，按 IEEE 754 处理次正规数会造成"severe slowdowns"；若禁用次正规数（即违反 IEEE 754），BD&C 能达到"competitive level"。总体：**当问题规模相对带宽足够大、且特征值成簇时，BD&C 倾向于最高性能；当特征值分离时，随规模增长 BTF 最快。**

> **对我们的直接含义（两条，都很实用）**：
> ① 若走"带"路线，**能不进三对角就别进**——这一步省掉的正是最贵的反变换。
> ② **fp32 下的次正规数陷阱**：我们的判据是 1e-4 相对量级，理论上远不到次正规（<1.2e-38），但 st2sb 里 Householder 累积会产生极小量；**Ascend 上要确认次正规数是硬件全速还是陷入慢路径**——这条文献提醒值得在我们自己的 hostsim 上验一次（成本极低）。

### 2.2 代价随带宽 b 如何增长

| 环节 | 复杂度 | 对 b 的依赖 | 来源 |
|---|---|---|---|
| `sb2st`（带→三对角） | **6·nb·n²** | **线性**（b 越大越慢） | SLATE SWAN#17`[C]` |
| `st2sb`（反变换，要 V 时） | ≈ 4·b·(w+b)·N³ 量级 / 或 O(N³) 次 BLAS-2 访存 | **超线性（含 b²）** | ICS'25 推导`[A]` |
| BD&C 合并阶段 | 稠密 GEMM 主导 | 与 b 弱相关 | Moldaschl 2014`[B]` |
| 端到端 EVD | 4n³ → **6n³**（要 V） | — | arXiv:2511.16174`[A]` |

**所以"带宽越大后续求解越慢"在文献里是被双重确认的：**
- SC'11 的权衡原话`[A]`："on the one hand, the tile size needs to be **large enough** to extract high performance from the first stage and on the other hand, it has to be **small enough** to extract high performance (thanks to the cache speed up) from the second stage."
- ICS'25 把上界量化成**缓存容量**`[A]`："The optimal w ... can be regarded as a small constant (e.g., **256**) limited by the size of the private cache, such as the L2 cache on CPUs or the LDM on SW26010-Pro." 并明确"过大的 w 会让数据在 sb2st 期间装不进 cache，显著拖垮整体 EVD 性能"。

### 2.3 甜点带宽汇总（跨 5 个来源，跨度 32–256）

| 场景 | 甜点 w | 出处 |
|---|---|---|
| 串行参考实现（实对称） | **32**（IB=16） | LAPACK `IPARAM2STAGE` 官方默认`[A]` |
| 2–4 线程 | **64** | 同上 |
| \>4 线程 | **160**（复数 128） | 同上 |
| 48 核 Opteron 实测最优 | **80** | SC'11`[A]` |
| H100 / A100 / SW26010-Pro | **256**（SW 取 96） | ICS'25`[A]` |
| H100 SBR 典型取值 | **b = nb = 64** | arXiv:2410.02170`[A]` |
| 带求解器对比实验 | **b = 16** | Moldaschl & Gansterer 2014`[B]` |

**规律**：甜点 w ≈ "私有缓存能装下的最大带" ÷ 常数，随核数/缓存增大而增大（32 → 80 → 160 → 256）。ICS'25 给的容量判据是 **b < 0.25·w**，即"融合块不得超过带宽的 1/4"。

**对我们的换算**：UB = 188416 B / 4 B = 47104 个 fp32。一个 (w+1)×n 的带（n=256）在 w=160 时是 161×256 = 41216 个元素 ≈ 165 KB，**几乎占满 UB**——而这只是"带本身"，还没算反变换需要的第二个缓冲。**我们实际能用的 w 上限 ≈ 32–64**（33–66 KB，留出双缓冲与工作区）。而这个 w 恰好落在**收益最小**的一端。

### 2.4 补充：一条容易被忽略的文献结论

SC'11 明确说了第二阶段为什么不可能靠并行救`[A]`：

> "the kernels of the second stage are clearly memory-bound and rely on **Level 1 BLAS** operations. Their performances will be solely guided by how much data can fit in the actual cache memory."

以及反变换的反向依赖（arXiv:2511.16174）`[A]`：

> "BC-Back faces **strict data dependencies** requiring updates in a specific order (u_ij after u_(i+1)(j−1) and u_(i+1)j), with a complexity of approximately **2n³ FLOPS**."

**这两条合起来说明：即使我们愿意接受 6n³，最贵的那一段（2n³ 的 BC-Back）是"顺序依赖 + L1 BLAS 访存受限"——正是零 allreduce、只靠核间同步的机器最不擅长的形态。** 这比"运算量多 50%"更致命。

---

## §3 Q3 — n=256 这个尺寸下，文献认为最优选什么

### 3.1 最直接的答案来自 ELPA 的规模分辨实验（见 §1.6 表）

- **n = 1024：单阶段赢**（0.11 vs 0.13 s，两阶段慢 18%）。
- 我们的 n=256 是它的 **1/4 边长、1/64 运算量**。
- 文献里**没有任何一篇**报告两阶段在 n ≤ 1024 上跑赢单阶段。§1.6 表 1 是"两阶段被实测打败的最小尺寸"的记录保持者。

**arXiv:2511.16174 (2025) 把这条写成通则**`[A]`：

> "one-stage EVD is **more suitable for small matrices**, because its time complexity is lower than two-stage EVD and **most of the matrix data can fit into cache** (Dongarra et al., 1989)."

**"能装进 cache"这半句，在 n=256 上是字面成立的**：256×256 fp32 = **262144 B = 256 KB**。相对于 40 核 × 188 KB UB 的总量（≈7.4 MB）来说，**一个矩阵小到可以"整块摊在核上"**，两阶段存在的唯一理由（用分块把 memory-bound 变成 compute-bound）**前提消失**。

### 3.2 反方向的证据：小尺寸的 batched / 小矩阵实测

| 来源 | 硬件 | 规模 | 结论 |
|---|---|---|---|
| PyTorch PR #53040 (2021)`[A]` | NVIDIA GPU + cuSOLVER | n=32–512 | "`syevj`（Jacobi）胜 `syevd`（QR/D&C）**仅限 float32 且 n=32–512**"；**cuSOLVER 的 syevd 在所有尺寸上都快于 MAGMA 的 syevd** |
| 同上`[A]` | 同上 | n ≤ 32 | `syevjBatched`（批处理核）比分批循环调用好得多，但当时该 routine 有正确性 bug（偶发返回单位阵 + 输入对角作为特征值） |
| PyTorch PR #162079 (2025)`[C]` | 现代 GPU（RTX 4090 类） | 小 n 批量 | 现行启发式只在 n ≤ 32 用 `syevj_batched`，"too conservative"；在有利区间可提速 **>10×** |
| Batch-efficient ED, arXiv:2207.04228 (2022)`[B]` | GPU（PyTorch） | dim < 32 的 mini-batch | 用"全 batched 矩阵乘"实现 ED，"for small and medium batched matrices (e.g., dim<32) our method can be **much faster** than the Pytorch SVD function"；但该结论**限定在 dim<32 且 batch 大** |
| ELPA-AEO 2020 Table 1`[A]` | 40 核 Skylake | n=1024 | 单阶段 0.11 s（含特征向量） |

**四条合起来的图景**：
1. **"批量加速"只在 n ≤ 32 且 batch 很大时成立**（cuSOLVER `syevjBatched` 的定位、BatchED 的定位都是这个）。我们的 n 是 50–256，**批处理核这条快路对我们已经关闭**。
2. **n=256 时，文献的实际做法是"一个调好的单矩阵 eigensolver"**，不是 batched 核。
3. **我们的 batch 只有 1–4**。这意味着**并行度拿不到"批间"**——(256,4) 最多给 4 个核，(64,4) 也是 4 个核。这**正好解释了我们"n=64 用 4 核、n=256 用 4 矩阵串行"的现状**：不是选错了算法族，是并行维度选在了 batch 上。
4. 因此 n=256 的真正问题不是"D&C vs QR vs 两阶段"，而是**"矩阵内怎么并行到 40 核"**。文献对这件事的答案是：三对角化之后的那一段（三对角求解）有充分的并行度（D&C 的 merge 是大 GEMM / MRRR 的 twisted factorization 可并行），**而三对角化本身才是串行瓶颈**——这与 parent 已知的"Householder 结构上不可切分"是一致的，且**两阶段并不能解除它**（§2.4 已证：bulge chasing 更串行）。

### 3.3 一个数量级 sanity check（非 apples-to-apples，但很有信息量）

ELPA 在 40 核 Skylake 上 n=1024 的完整 EVD（含特征向量）是 **0.11 s**。按 n³ 折算到 n=256：110 ms / 64 ≈ **1.7 ms/矩阵**。我们现在 n=256 是 **48 ms/矩阵**（193 ms ÷ 4）。

**差约 28×。** 这个差距不可能靠"换成两阶段"补回来（文献里两阶段在最好情况下也就 1.6–1.9×），它指向的是**单矩阵在 40 核上的并行度与数据搬运效率**。这是本报告对 parent 最重要的一个判断。

> 注意：ELPA 用的是 40 核 Skylake + AVX-512 + MKL，与 910B 不可直接比。此处的用途只是**量级定位**，不是性能承诺。

### 3.4 n=256 的综合建议（文献立场）

1. **算法族**：单阶段 Householder（当前 B2 形态是对的），**不要**引入两阶段。
2. **三对角之后的求解器**：文献在"要全部特征对、n 几百"这个格子里的主流是 **D&C**（`stevd` 类）。MRRR 在 flops 上更少但 flop-rate 更低、且对重特征值要 deflation（见 §6 的 EleMRRR 条目，我未读全文）。QR 迭代（`steqr`）在小 n 上不差且常数最小、无额外内存——**如果我们受限于 UB 而不是 flops，QR 迭代值得当作候选**（这条是我的推论，非文献直述，已标出）。
3. **并行维度**：**从 batch 转向矩阵内**。4 个矩阵 × 每矩阵只用 4 核 = 16 核，仍有余量；文献的路线是三对角化用"分块 WY + 面板内并行"，三对角求解用 D&C 的 merge 阶段吃满核。
4. **fp32 精度**：判据 1e-4 相对量级，fp32 机器精度 ~1.2e-7，有约 3 个数量级余量；文献的 mixed-precision 经验（ELPA 的 SP/DP 分步、Jacobi 的 mixed precision）都支持"内层 fp32、外层/收敛判据 fp64"。但**我们的判据是 ‖VᵀV−I‖_F ≤ 1e-4，正交性误差随 n 增长**（约 √n·ε·κ），n=256 时 fp32 的正交性余量需要实测确认——这条列在 §6。

---

## §4 Q4 — 块 Jacobi / 单边 Jacobi 在 fp32 大批量下的实测数据

### 4.1 先分清三件不同的事

| 名称 | 是什么 | 与"循环 Jacobi"的关系 |
|---|---|---|
| **循环（cyclic）Jacobi** | 按固定顺序逐对 (p,q) 消去 | 我们已证伪并行调度的那个 |
| **块 Jacobi（block Jacobi / two-sided block Jacobi）** | 把矩阵切成 ℓ×ℓ 块，一次消去**整块**非对角块（解一个 2×2 块子问题） | **不同**：块内是稠密小 EVD，天然 BLAS-3 |
| **单边块 Jacobi（one-sided block Jacobi）** | 只对列做正交化（用于 SVD） | 与 EVD 无关，但工程实现最成熟 |

### 4.2 理论进展（这块文献很扎实）

Okša & Bečka (2025), *Block-Jacobi SVD Algorithms: A Review*, Computing and Informatics 44:1254–1272, doi:10.31577/cai_2025_5_1254 `[A]`（摘要原文）：

> "We discuss some progress in the design and implementation of block-Jacobi SVD algorithms in the scope of the last 25 years. **Two ideas were crucial** for enhancing the efficiency of two-sided and one-sided serial or parallel block-Jacobi methods: the so-called **dynamic ordering** of subproblems solved in each iteration step, and a suitable **preconditioning** of an original matrix. These two ideas led to a substantial decrease of (serial or parallel) iteration steps needed for the convergence. Consequently, **especially the one-sided block-Jacobi SVD algorithm became competitive in speed with some SVD algorithms based on the matrix bi-diagonalization.** We also discuss new theoretical results w.r.t. the **asymptotic quadratic convergence** of block-Jacobi SVD algorithms regardless of the distribution of singular values of the original matrix."

配套的收敛性系列工作（均 [C]，我只拿到题录/摘要，未读全文）：
- *Convergence analysis of the parallel classical block Jacobi method for the symmetric eigenvalue problem*, JSIAM Letters 6:57 (2014) — 动态排序下**全局收敛**，且"order of convergence is ultimately quadratic"。
- *Performance of the parallel block Jacobi method with dynamic ordering for the symmetric eigenvalue problem*, JSIAM Letters 10:41 (2018) — 理论 + 实验。
- *Performance of the block Jacobi method for the symmetric eigenvalue problem on a modern massively parallel computer*, Acta Univ. M. Belii (2015) — 比较 1-D 与 2-D 数据分布，"后者有优势"。
- *Combinatorial preconditioning for accelerating the convergence of the parallel block Jacobi method*, JSIAM Letters 13:56 (2021) — 用置换把大模元素聚到对角附近再消。
- *Convergence of the cyclic and quasi-cyclic Block Jacobi methods*, ETNA 46:107–147 (2017)。

### 4.3 实测数据：有多少、可信度如何

| 来源 | 类型 | 实测内容 | 我能给的数字 |
|---|---|---|---|
| ICS'25 §RelWork`[A]` | 2025 会议论文 | "Jacobi methods are simple, accurate, and highly parallelizable... **To improve OI, the Block Jacobi method can be used.** And preconditioning and parallel orderings are employed" | 只有定性；它自己没用块 Jacobi（用的是两阶段） |
| Okša & Bečka 2025`[A]` | 2025 综述 | 单边块 Jacobi SVD 与双对角化路线"competitive in speed" | **无具体倍数**（摘要级） |
| Mixed precision preconditioned Jacobi, arXiv:2211.03339 (2022/2023)`[B]` | 论文 | 提出**混合精度 + 预条件** Jacobi：先用低精度（fp32）算近似特征向量，MGS 正交化后作为 Jacobi 的初值；含逐步 fp 误差分析；CPU 与 GPU 数值实验；声称优于原始 Jacobi | 摘要级："Numerical experiments on CPUs and GPUs are reported to illustrate the efficiency ..."; **具体加速表我没取到**（§6） |
| Hierarchically blocked Jacobi SVD, arXiv:1401.2720 (2014)`[A]` | 论文 | 单/多 GPU 的分层块 Jacobi SVD | 摘要级："scalability is demonstrated by more than twofold speedup for sufficiently large matrices"（SVD，非 EVD） |
| 大众/工程侧（Julia Discourse、NVIDIA 论坛 `syevj` 帖、NVIDIA Chien 技术 PPT）`[C]` | 博客/论坛/厂商 | 见下 | 见下，**单位与口径均有瑕疵** |

**厂商侧那张表（原样抄录，附出处与警告）**`[C]`：来源 Lung-Sheng Chien (NVIDIA), *Jacobi-Based Eigenvalue Solver on GPU*，技术分享 PPT，检索摘要命中；单位标注为 "**Nflops, Double precision**"（吞吐代理量，**不是耗时**，不能直接换算 µs）：

| n | cuSOLVER syevd | syevj | MKL syevd |
|---|---|---|---|
| 32 | 0.008 | 0.04 | 0.004 |
| 64 | 0.03 | 0.15 | 0.04 |
| 128 | 0.11 | 0.46 | 0.19 |
| **256** | **0.50** | **1.05** | **1.30** |
| 512 | 1.42 | 2.88 | 5.19 |
| 1024 | 3.00 | 4.56 | 15.26 |
| 2048 | 5.56 | 5.96 | 32.66 |
| 4096 | 5.93 | 7.35 | 43.66 |
| 8192 | 4.85 | 9.80 | 48.35 |

> 同页的结论句是 "Jacobi method is faster than QR algorithm for small matrix"。**我保留此表只作"n=256 附近 Jacobi 与 D&C 同量级"的定性佐证**；单位口径与同批量级不自洽（按 Nflops 反推 MKL 在 n=256 会是 ~51 ms，明显偏慢），**不建议引用其绝对数值**。

**工程侧最可信的一条（有官方 body 原文）**`[A]`：PyTorch PR #53040 正文（2021）：
> "I also compared cuSOLVER's `syevj` (Jacobi algorithm) vs `syevd` (QR based divide-and-conquer algorithm). Despite it is said that `syevj` is better than `syevd` for smaller matrices, **in my tests it is the case only for float32 dtype and matrix sizes 32x32 - 512x512**."

→ **在 fp32 且 n=256 这个格子里，Jacobi 系（含 cuSOLVER 的块化实现）确实能和 D&C 打平甚至略胜。** 这是我们唯一拿到的、恰好命中 "fp32 + n=256" 的实测断言。

### 4.4 对我们的判断（Q4）

1. **块 Jacobi 不是我们已经证伪的那个东西**，它的并行粒度是"整块"，天然 BLAS-3，理论上适合"少核 + 大 UB"的形态。
2. **但没有可搬运的 µs 级 EVD 实测表。** 能拿到的都是：(a) 收敛性理论（动态排序 + 预条件 → 渐近二次收敛）；(b) **SVD** 侧的实测（单边块 Jacobi 与双对角化竞争）；(c) fp32/n=256 下"Jacobi ≈ D&C"的定性断言。
3. **它对我们最有价值的不是速度，是精度与确定性**：Jacobi 系在高相对精度、重特征值上比三对角化路线更稳，而且**不需要反变换**（V 直接累积），这正好绕开 §2.4 里最贵的那 2n³。对一个"12 格全过"的判据型任务，**这是一个被低估的优点**。
4. **风险**：块 Jacobi 的迭代次数依赖谱分布与排序策略；动态排序本身有开销（每次要选最大模非对角块 → 需要全局归约 —— **这正是我们没有跨核 allreduce 的痛点**）。若要做，应当用**固定循环序 + 预条件（置换）**，而不是动态排序。
5. **不推荐把块 Jacobi 当作 n=256 的首选**（没有实测支撑），但**建议作为 §5.4 里"如果 timebox 允许"的第二方案**，因为它的形态（块 GEMM + 无需反变换）和我们的硬件匹配度其实不差。

---

## §5 对昇腾 910B 的适用性判断

### 5.1 哪些结论来自 GPU / 大机器，不能直接搬

| 结论 | 出处平台 | 能否搬到 910B | 为什么 |
|---|---|---|---|
| "两阶段 10×–50× 加速" | 2011 CPU，基线是串行 LAPACK`[A]` | ❌ **不能** | 分母是 1–2.5 GFLOP/s 的参考实现，不是现代基线；2011 的倍数在今天已塌到 1.6× |
| "两阶段端到端 1.06×" | A100 + MAGMA + 2D Fusion`[A]` | ⚠️ **只能当上界** | A100 的 TF32 平衡 ≈100，我们 ≈5.8；平衡越低收益越小 |
| "st2sb 是瓶颈，占 40%+" | K computer, n=130,000`[A]` | ❌ 不能 | 我们是 n≤256，反变换的绝对量极小 |
| "w=256 是最优带宽" | A100/H100，L2 40–50 MB`[A]` | ❌ **不能** | 我们私有存储是 188 KB/核，w 上限只有 32–64 |
| "b < 0.25·w" | 同上`[A]` | ✅ **可以，且是硬约束** | 纯代数/容量约束，与硬件无关 |
| "4n³ → 6n³（要 V）" | 与硬件无关`[A]` | ✅ **可直接用** | 纯运算量计数 |
| "sb2st ≈ 6·nb·n²" | 与硬件无关`[C]` | ✅ 可用 | 复杂度计数 |
| "n=1024 两阶段输 18%" | 40 核 Skylake`[A]` | ✅ **强相关** | 我们的 n 更小、机器平衡更低，只会更差 |
| "SW26010-Pro 上 2D Fusion 只买 1.19×" | 纯向量众核，无 tensor core`[A]` | ✅ **最贴近我们的实测** | 同为无 TC 众核；且它的 CG 内通信比我们好 |
| "单边块 Jacobi 与双对角化竞争" | 分布式集群，SVD`[A]` | ⚠️ 间接 | 是 SVD 不是 EVD；是**单边**不是双边 |
| "syevj 在 fp32、n=32–512 胜 syevd" | NVIDIA GPU + cuSOLVER`[A]` | ⚠️ 参考 | 块大小/实现完全不同，但"Jacobi 在 n≈256 有竞争力"这条可作旁证 |

### 5.2 我们的机器在"机器平衡"坐标系里的位置（这张表是 §1.7 的量化）

| 平台 | fp32 峰值 | 峰值带宽 | 平衡 (FLOP/B) | 两阶段在文献里的表现 |
|---|---|---|---|---|
| A100 (TF32) | 155.9 TFLOPS | 1.56 TB/s | ≈100 | 有收益（大 n） |
| SW26010-Pro / CG | 2.3 TFLOPS | 51.2 GB/s | ≈45 | **1.19×**（且需重写 st2sb） |
| A100 (fp32/fp64) | 19.5 TFLOPS | 1.56 TB/s | 12.5 | 1.06×（2D Fusion 后） |
| **昇腾 910B（本任务）** | **9.22 TFLOPS** | **≈1.6 TB/s（假设）** | **≈5.8** | **文献无此档数据；按趋势应 ≤1.0×** |

> 带宽 1.6 TB/s 是我基于 910B 常见 HBM 规格的**假设**，未在本轮检索中取得昇腾官方规格页佐证 → 列入 §6。若真实带宽是 0.8 TB/s，平衡 ≈11.5，结论不变（仍低于 SW26010-Pro 与 A100-TF32，且 n=256 的尺寸判据独立成立）。

### 5.3 12 格通关视角下的优先级（我的建议，非文献直述）

判据是"12 格全过"，**小 n 格（15/16/50）的风险是精度与 kernel 启动开销，不是算法族；大 n 格（200/256）的风险是并行度**。文献给出的排序：

1. **先把单矩阵的并行度做上去**（矩阵内并行），这是 28× 差距所在（§3.3）。
2. **三对角之后的求解器选型**：D&C（merge 阶段可吃满核）或在小 n 上用 QR 迭代（常数小）。
3. **精度路线**：混合精度（内 fp32 / 判据 fp64）+ 一次 residual 校正（可把 ‖A−VΛVᵀ‖ 压到判据内）。
4. **不要**在两阶段上花时间（理由见 §1.7）。
5. **如果还有 timebox**：块 Jacobi（固定循环序 + 预条件，不要动态排序）作为"无需求逆、无需反变换、精度好"的第二方案。

### 5.4 如果 nonetheless 想试两阶段，最小可行实验（把文献参数映射到我们的约束）

只有在这三个数**同时**成立时才值得写代码：

1. **w = 32**（不是 80/160/256）。依据：UB 188 KB，带 (w+1)×256 fp32 在 w=32 时 = 33.8 KB，留出双缓冲 + WY 的 T 矩阵（IB=16 时 16×16×4=1 KB）+ 工作区后仍有余量。LAPACK 官方单线程默认正是 KD=32/IB=16`[A]`。
2. **先只做 `sy2sb`（阶段一），量它单独的时间**。若阶段一单独就已经 ≥ 现在整条 193 ms 的一半，直接否决——因为阶段二和 st2sb 只会再加（文献：阶段二 ≈ 6·nb·n²，n=256、nb=32 时 ≈ 1.26e7 FLOP，理论上很小，但**串行**）。
3. **测一次"带 → 三对角"的串行 sweep 时间**。若 n−2 = 254 个 sweep 在 40 核上跑不出并行加速（几乎必然），则两阶段在我们的机器上直接出局，无需继续。

> 换句话说：**两阶段在我们这里的可行性，可以在写完整实现之前用一个 20 行的 microbenchmark 判死。** 建议先做这个判定，而不是先写 WY。

---

## §6 未证实 / 查不到清单

**必须诚实列出。以下内容我**没有**拿到可信原文或数字，本报告中未使用（或已明确标为 [C] 片段）：**

1. **昇腾 910B 的 HBM 带宽官方数值** —— 未检索到华为官方规格页。§1.7/§5.2 中的 1.6 TB/s 是**假设**，machine balance ≈5.8 由此推出。若真实值不同，平衡值需重算（结论方向不变）。
2. **`x2syevd` 这个例程名** —— **全库未找到**。LAPACK 的实际命名是 `?sytrd_2stage` / `?syevd_2stage` / `?syevr_2stage` / `?syevx_2stage`（已在 netlib 3.12.1 文档确认存在）`[A]`。任务描述里的 `x2syevd` 疑为记忆偏差，**建议不要按此名检索或调用**。
3. **LAPACK 具体从哪个版本引入 `*_2stage`** —— 我只确认了 **3.12.1（2025-01-08）** 中已存在`[A]`，以及 ICS'25 使用 LAPACK 3.12.0 的 `dsyevd_2stage`。3.9/3.10/3.11 的引入版本**未核实**（发布说明页我读到了版本列表但没逐版读 diff）。
4. **ARM（AArch64/NEON）上 `ssytrd_2stage` 的实测加速** —— ARM Performance Libraries 文档页 403，**只有"该 API 存在"这一条 [C] 证据**，无任何数字。
5. **DSP 上的两阶段实测** —— **完全没找到**。任何"两阶段在 DSP 上有 X 倍加速"的说法都不应被引用。
6. **无跨核 allreduce / 无全局归约架构上的两阶段实测** —— **没找到直接的**。SW26010-Pro（ICS'25）最接近，但它的 CG 内有寄存器级通信，比我们强。**这是本报告最大的证据缺口。**
7. **Moldaschl & Gansterer 2014 的完整正文与全部实验表** —— 只拿到 OpenAlex 倒排索引重建的摘要（ScienceDirect/PMC 均被反爬拦截）。文中 "b=16 时 BD&C/BTF 优于 LAPACK/PLASMA" 的具体数字**未取到**。
8. **arXiv:2211.03339（mixed precision preconditioned Jacobi）的加速比表** —— 只拿到摘要与章节标题，§6 的实测数值未提取。
9. **Okša & Bečka 2025 综述中的具体性能倍数** —— 拿到摘要，正文中"POSBJA 快于 ScaLAPACK PDGESVD"之类结论我**未逐字确认**，故未引用。
10. **SC'11 的 Table 1 / Table 2 逐格秒数** —— 表格在 PDF 里是图片/被截断，我**只**确认了"NB=80 整体最优"与硬件参数、以及 50×/12×/130 GFLOP/s。**没有**逐格数字，故未抄录（避免编造）。
11. **lawn244 中"两阶段不适用于小矩阵"的原句** —— 我读到的正文里**没有**这句，故未引用。§3.1 的"小矩阵用单阶段"结论出自 arXiv:2511.16174`[A]` 与 ELPA 实测`[A]`。
12. **块 Jacobi 在对称 EVD 上的 µs 级横向对比表** —— **没找到**。能找到的只有收敛性理论、SVD 侧实测、以及"fp32 且 n=32–512 时 Jacobi ≈ D&C"的定性断言。
13. **fp32 下 n=256 时 ‖VᵀV−I‖_F 的实测值** —— 无文献数据；需我们自己在 hostsim 上量（判据 1e-4 是否留有余量，取决于所用算法与正交化策略）。
14. **中文文献的正文** —— 我找到并确认存在的中文来源有：专利申请 CN113704691A《一种申威众核处理器的小规模对称矩阵并行三对角化方法》(2021)`[C]`、《并行对称矩阵三对角化算法在GPU集群上的有效实现》(计算机研究与发展, 2020)`[C]`、《基于分治法求解对称三对角矩阵特征问题的MPI/Cilk混合并行算法》(2020)`[C]`、《申威众核处理器上的三对角并行求解器》(2019)`[C]`、SPIE 2026《Two-stage tridiagonalization algorithm based on domestic heterogeneous platforms》`[C]`。**但正文全部取不到**（Google Patents / crad.ict.ac.cn 均超时或被拦），**故只用了它们的题录信息，未引用其中任何数字或结论**。

---

## 附录 A — 源清单（URL · 年份 · 类型 · 我在本报告中用到的内容）

| # | URL | 年份 | 类型 | 用途 | 等级 |
|---|---|---|---|---|---|
| A1 | https://netlib.org/lapack/lawnspdf/lawn244.pdf | 2011 | LAPACK Working Note（技术报告） | 两阶段 tile 实现；10×/2.5×；阶段一 4/3 n³；16 核 Xeon | [A] |
| A2 | https://icl.utk.edu/files/publications/2011/icl-utk-488-2011.pdf | 2011 | SC'11 会议论文 | 48 核 Opteron、539.5 GFLOP/s 峰值、130 GFLOP/s、50×/12×、NB=80 最优、两阶段权衡原句 | [A] |
| A3 | https://www.netlib.org/lapack/explore-html/d2/d6e/group__hetrd__2stage.html | 2025 | 官方文档（LAPACK 3.12.1） | `?sytrd_2stage` 存在；Q1ᵀQ2ᵀAQ2Q1=T | [A] |
| A4 | https://www.netlib.org/lapack/explore-html/d2/d6e/group__hetrd__2stage_ga958ffe1e32d222382896feaef4b39419.html | 2025 | 官方文档 | **`VECT='V'` NOT AVAILABLE IN THIS RELEASE**（参考实现出不了 Q） | [A] |
| A5 | https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/iparam2stage.F | 2025 | 官方源码 | 默认 KD/IB = 32/16（串行）、64/32（2–4 线程）、160/40（>4 线程）；"Implemented by Azzam Haidar ... SC11, SC13 papers" | [A] |
| A6 | https://www.netlib.org/lapack/explore-html/db/d88/group__heev__driver__grp.html | 2025 | 官方文档 | `?ev_2stage` / `?evd_2stage` / `?evr_2stage` / `?evx_2stage` 驱动族存在 | [A] |
| A7 | https://netlib.sandia.gov/lapack/release_notes.html | 2025 | 官方文档 | LAPACK 版本时间线（3.12.1 = 2025-01-08） | [A] |
| A8 | https://doi.org/10.1145/365723.365735 （摘要经 Crossref API） | 2000 | ACM TOMS 论文 | **"fewer floating-point operations ... if only the eigenvalues are required"** | [B] |
| A9 | https://arxiv.org/html/2511.16174 | 2025 | arXiv 论文 | 4n³→6n³；"one-stage 更适合小矩阵"；BC-Back 2n³ + 严格依赖；10× 是上限；8×A100 上 2.18/2.37 TFLOPS | [A] |
| A10 | https://hpcrl.github.io/ICS2025-webpage/program/Proceedings_ICS25/ics25-51.pdf | 2025 | ICS'25 论文（清华） | machine balance 判据；A100/ SW26010-Pro 硬件表（19.5/155.9 TFLOPS、1.56 TB/s、51.2 GB/s per CG）；w=256（SW 取 96）；b<0.25w；st2sb 1.94×→EVD 1.19×（SW）、1.21×→1.06×（A100）；Table 2（LAPACK 只有 λ 没有 V） | [A] |
| A11 | https://arxiv.org/html/2410.02170v1 | 2024 | arXiv 论文 | **两阶段 vs 单阶段三对角化仅 ≈1.6×**；10.1×/6.0× vs cuSOLVER/MAGMA；SBR 典型 b=nb=64；n−2 sweeps；DBR 的 GEMM 切分 | [A] |
| A12 | https://ar5iv.labs.arxiv.org/html/1709.00302v2 | 2017 | arXiv 论文（TSR） | "两阶段 = 先到紧凑带形再降"；**块大小 b 可与带宽 w 不同**；w 与 b 的联合调参实验（w∈{32..256}） | [A] |
| A13 | https://pure.mpg.de/rest/items/item_3221243/component/file_3221686/content | 2020 | 会议论文（IOS Press, ELPA-AEO） | **Table 1**（n=1024: 0.11 vs 0.13；n=8192: 10.7 vs 5.57；…）；**Table 3**（13,392 / 31,744 b.f.）；"ELPA 2-stage 用 GPU 收益 moderate to none" | [A] |
| A14 | https://arxiv.org/abs/2002.10991 | 2020/2021 | CPC 期刊论文（ELPA2 GPU） | GPU 上两阶段**优于**单阶段（与 A13 的"GPU 对 2-stage 帮助小"并不矛盾：一个是"改进了仍领先"，一个是"改进步幅小"） | [B] |
| A15 | https://arxiv.org/html/2502.02460v1 | 2025 | arXiv 综述 | 指出 CPU 上 ELPA2 更优、GPU 上 ELPA1 收益更大的现状 | [A] |
| A16 | https://api.openalex.org/works/doi:10.1016/j.scico.2014.01.005 | 2014 | 期刊论文（Sci. Comput. Program.）摘要 | 带矩阵求解器对比：BD&C 绕开反变换；**次正规数导致 severe slowdowns**；成簇谱 BD&C 最优、分离谱 BTF 最优 | [B] |
| A17 | https://cai.type.sk/content/2025/5/block-jacobi-svd-algorithms-a-review/8403.pdf | 2025 | 期刊综述（Computing and Informatics 44） | 块 Jacobi 的两大关键：动态排序 + 预条件；单边块 Jacobi 已可与双对角化路线竞争；渐近二次收敛 | [A] |
| A18 | https://github.com/pytorch/pytorch/pull/53040 （body 经 api.github.com） | 2021 | 开源工程记录 | **syevj 胜 syevd 仅限 fp32 且 n=32–512**；cuSOLVER syevd 全面快于 MAGMA；`syevjBatched` 在 ≤32 更好但有 bug | [A] |
| A19 | https://ar5iv.labs.arxiv.org/html/2207.04228 | 2022 | arXiv 论文（BatchED） | batched ED 只在 dim<32 且批大时"much faster"；全 batched 矩阵乘实现 | [B] |
| A20 | https://arxiv.org/html/2211.03339v2 | 2022/2023 | arXiv 论文 | 混合精度 + 预条件 Jacobi（fp32 内层）；含逐 sweep 误差分析；CPU/GPU 实验 | [B] |
| A21 | https://github.com/pytorch/pytorch/pull/162079 | 2025 | 开源工程记录 | 现行 cuSOLVER 启发式把 `syevj_batched` 限在 n≤32，"too conservative"，有利区间可 >10× | [C] |
| A22 | https://forums.developer.nvidia.com/t/syevj-performance/178522 | 2021 | 厂商论坛帖 | syevj 在 n>~2000 之后明显劣于 syevd；含 GFLOPS 表 | [C] |
| A23 | https://www.sambuz.com/doc/jacobi-based-eigenvalue-solver-on-gpu-ppt-presentation-469314 | 2022（转载） | 厂商技术 PPT | n=32…8192 的 syevd/syevj/MKL 对照表（单位 Nflops，口径可疑，仅定性） | [C] |
| A24 | https://support.arm.com/documentation/101004/2607/LAPACK-Linear-Algebra-Package/LAPACK/ssytrd-2stage | 2024–2026 | 厂商官方文档（403） | **仅确认 ARM 库提供 `ssytrd_2stage` API**，无任何性能数字 | [C] |
| A25 | https://patents.google.com/patent/CN113704691A/zh | 2021 | 中国专利（申威众核，小规模） | 题录级：2-D 划分 + 从核 LDM 存列 + householder + rank-2 更新 + swblas 列规约；**正文未取到** | [C] |
| A26 | https://crad.ict.ac.cn/fileJSJYJYFZ/journal/article/jsjyjyfz/HTML/2020-12-2635.shtml | 2020 | 中文期刊（计算机研究与发展） | 题录级：GPU 集群上的并行对称三对角化；**正文未取到** | [C] |
| A27 | https://html.rhhz.net/ZZDXXBLXB/html/bc6576ca-68ac-4df3-9055-0619f99c3ded.htm | 2020 | 中文期刊 | 题录级：三对角特征问题 D&C 的 MPI/Cilk 混合并行；**正文未取到** | [C] |
| A28 | http://fcst.ceaj.org/CN/Y2019/V13/I10/1654 | 2019 | 中文期刊 | 题录级：申威 26010 上三对角方程求解器 swDCR；**正文未取到** | [C] |
| A29 | https://doi.org/10.1117/12.3107333 | 2026 | SPIE 论文 | 题录级：《Two-stage tridiagonalization algorithm based on domestic heterogeneous platforms》；**正文未取到** | [C] |
| A30 | https://icl.utk.edu/files/publications/2021/icl-utk-1480-2021.pdf | 2021 | 技术报告（SLATE SWAN#17） | 第二阶段 "involves 6nbn² operations"（该句经检索摘要命中原文） | [C] |
| A31 | https://doi.org/10.1145/2370036.2145822 / https://doi.org/10.1145/2686877 | 2012 / 2015 | PPoPP / TOMS 论文 | 带矩阵三对角化的通信下界与 communication-avoiding 算法（题录级） | [B] |
| A32 | https://ieeexplore.ieee.org/document/296622 | 1994 | 会议论文 | 两阶段范式起点（题录/摘要级） | [B] |
| A33 | https://doi.org/10.1145/365723.365736 | 2000 | ACM TOMS（Algorithm 807） | SBR 参考实现（题录级） | [C] |
| A34 | https://doi.org/10.14495/jsiaml.10.41 · https://doi.org/10.14495/jsiaml.6.57 · https://doi.org/10.14495/jsiaml.13.56 | 2014/2018/2021 | JSIAM Letters | 块 Jacobi 的收敛性 / 动态排序 / 组合预条件（题录级） | [C] |
| A35 | http://www.iam.fmph.uniba.sk/amuc/ojs/index.php/algoritmy/article/view/325 | 2015 | 期刊（Acta Univ. M. Belii） | 块 Jacobi EVD 在巨型并行机上的 1-D vs 2-D 分布（题录级） | [C] |
| A36 | https://ar5iv.labs.arxiv.org/html/1401.2720 | 2014 | arXiv 论文 | 分层块 Jacobi SVD 单/多 GPU，"more than twofold speedup for sufficiently large matrices" | [A] |

---

## 附录 B — 复现检索式（本轮实际使用的）

英文（在 exa / tavily 上）：
```
two-stage tridiagonalization symmetric eigenvalue problem successive band reduction performance
"successive band reduction" tridiagonalization Bischof Sun block
ELPA two-stage tridiagonalization GPU band reduction eigenvectors back-transformation performance
comparison of eigensolvers for symmetric band matrices divide and conquer MRRR performance
batched symmetric eigenvalue solver small matrices GPU comparison Jacobi divide and conquer performance microseconds
block Jacobi eigenvalue algorithm parallel convergence block size performance
LAPACK sytrd_2stage hetrd_2stage two-stage tridiagonal reduction routine release notes
"two-stage" tridiagonalization OR "band reduction" eigenvalue solver ARM AArch64 NEON performance speedup
batched eigensolver benchmark table syevd syevj magma timing batch size 64 128 256 GPU milliseconds
block Jacobi symmetric eigenvalue GPU implementation speedup measured sweeps compared to tridiagonalization
```

中文（baidu 引擎不可用，回落到 exa）：
```
两阶段 三对角化 对称特征值 带状约化 分块 加速
神威 两阶段 三对角化 对称特征值 众核 加速
```

论文元数据 API：`api.openalex.org/works/doi:<DOI>`、`api.crossref.org/works/<DOI>`。
PDF 正文用 `https://r.jina.ai/<原始PDF URL>` 取纯文本（`web_fetch` 直取 PDF 会返回空 body）。

---

*报告结束。本文件为本次任务唯一产出物。*
