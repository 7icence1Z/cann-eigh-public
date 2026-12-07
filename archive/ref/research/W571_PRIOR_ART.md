# W571 他山之石：大矩阵对称特征分解（eigh）在昇腾 / GPU / 其他加速器上的既有实现

> 检索性质文档。**只读源码/文档，未编译、未上机、未修改任何 kernel 源码**。所有结论均附来源 URL（仓库路径 / 论文 / issue）；凡属我自己的推理一律标【推断】，凡属未能拿到一手数字的一律标【未证实】。
> 检索时间：2026-11（CANN 9.0.0 口径）。本地另有一份只读镜像 `D:\cann2026\CANNJudge-总库\01-核心资产\官方参考-cheevj\`（ops-solver 完整克隆），本文中标注"本地镜像核对"的常量均在该镜像里 grep 过。

---

## 0. 结论摘要

1. **274 µs/矩阵 不是神迹，是"正常好实现"的量级**：RTX 4090 上 torch+cuSOLVER 的最优批量路径在 n≈256 处约 **350~400 µs/矩阵**（n=264 实测 396 µs、n=212 实测 214 µs），我们参考的 1096 µs/4 矩阵（≈274 µs/矩阵）落在同一档甚至更好，因此**不必假设对手用了什么黑科技**。
2. **这个量级里 99% 以上是开销不是算力**：n=256 全程约 5.6×10⁷ FLOP，910B 实测 FP32 Cube 峰值 73.7 TFLOPS、实测 fp32 GEMM 87 TFLOPS，纯计算只需 ~0.6~0.8 µs。**274 µs ⇒ 有效利用率 0.3%**，赢点在"launch 次数 / 栅栏次数 / DMA 往返"，不在算法选型或 GEMM 效率。
3. **官方在 A2 上唯一能跑的设备端特征分解只有 `cheevj`**（复数 Hermitian；A2=√、950=×），算法是 Householder 分块三对角 → Sturm 二分 → 移位逆迭代 → 反变换，且 **n=256 会被 padding 到 512** 走固定形状管线。
4. **官方真正的"分块 + cube"范本（sgeqrf / cholesky / sorgqr / sormqr / xlarft）全部只在 Ascend 950（arch35）编译**，A2 上一个都编不了；**结构可抄、代码不可抄**，这是本文最重要的一条资源判断。
5. 官方自己量过的三个数字直接否掉"堆核 + 全栅栏"路线：**小形状启动地板 ≈25 µs、一次 `aclrtMemsetAsync` 实测 8.9 µs（占其中 36%）、40 核里只用 32 核做面板（多给核只增加会合次数）**。
6. **公开证据链是空的**：GitHub 上没有任何"实数对称 eigh 的昇腾实测实现或性能报告"（`aclnnEigh`/`linalg_eigh`/`sytrd ascend`/`cheev ascend` 均无有效命中，唯一命中的公开仓是骨架工程）。**"274 µs 有没有人做到过"这个问题在公开世界无解**，只能靠 GPU 对照 + 启动地板估算来判定合理性——本文用两条独立证据都指向"合理"。

---

## 1. CANN 官方数值库 `ops-solver`：cheev / cheevd / cheevj 到底有什么

仓库：<https://gitcode.com/cann/ops-solver>（CANN 9.0.0 起转入"开源共建"，见 <https://raw.gitcode.com/cann/ops-solver/raw/master/README.md>）

### 1.1 算子清单里"没有实数对称 eigh"是硬结论

`docs/api_list.md`（<https://raw.gitcode.com/cann/ops-solver/raw/master/docs/api_list.md>）列出的全部算子目录为：`ccgels, cgeqrf, cgetrf, cgetri, cgetri_batched, cheevj, cholesky, cmatinv_batched, cpotrf, cpotrf_batched, cpotri, cpotrs, cpotrs_batched, cungqr, cunmqr, sgels, sgeqrf, sgetrf, sgetri`（与 `src/` 目录树一致，见 <https://gitcode.com/api/v5/repos/cann/ops-solver/git/trees/master?recursive=1>）。

由此可得三条事实：

| 事实 | 依据 |
|---|---|
| **没有 `syev / ssyev / ssyevd / syevd` 任何实数对称特征分解算子** | 上述目录树中不存在；`docs/api_list.md` 全表检索无 `syev` |
| **`cheev` / `cheevd` 也不存在**，只有 `cheevj` | 同上；仓库里唯一 eigensolver 目录是 `src/cheevj/` |
| 分块 QR / Cholesky 系列（`sgeqrf, sgels, sorgqr, sormqr, xlarft, spotrf, cpotrf`）**均为 Ascend 950（arch35）专属** | `docs/zh/sgeqrf.md`、`docs/zh/cholesky.md`、`docs/zh/spotrf.md` 的产品支持表 |

**结论（对我们的直接意义）**：想在 A2/910B 上做实数对称 eigh，**官方没有可直接调用的设备端算子，也没有可直接编译的分块分解 kernel**。要么自己从 AIV/AIC 原语搭，要么照抄 950 的结构在 A2 上重写。

### 1.2 `cheevj`：A2 上唯一的设备端特征分解

- 产品支持表（<https://raw.gitcode.com/cann/ops-solver/raw/master/docs/zh/cheevj.md>）：**Atlas A2 = √**，Atlas A3 = 开发中，**Ascend 950PR/950DT = ×**，Atlas 200I/500 A2 推理产品 = ×，Atlas 推理系列 = ×。输入 COMPLEX64、输出 FLOAT32 特征值，列主序。
- 算法链路（`src/cheevj/`，本地镜像核对）：Householder **分块**三对角化 → **Sturm 二分**求特征值 → **带位移的逆迭代**求特征向量 → 反变换。
- 关键常量（本地镜像 grep 逐条核对）：
  - `cheevj_host.cpp:65` `CHEEVJ_MAX_SWEEPS = 32`
  - `cheevj_host.cpp:69` `CHEEVJ_FIXED_PANEL_WIDTH = 32`
  - `cheevj_host.cpp:71` `CHEEVJ_FIXED_PANEL_PARTICIPANTS = 33`（32 干活的 + 1 个协调）
  - `kernel/cheevj_tridiag_sturm.hpp:32` `CHEEVJ_STURM_LANES = 64`
  - `kernel/cheevj_tridiag_inverse.hpp:32` `CHEEVJ_TRIAG_INVERSE_COLUMNS = 8`、`:36` `..._SHIFT_SCALE = 1.0e-5f`
  - `kernel/cheevj_jobzv_assembly.hpp:39` `CHEEVJ_E2E_N512_JOBZV_WORKERS = 32`
- **固定形状管线（关键）**：`cheevj_host.cpp:162` `IsFixedShape(n)` 只认 `{512, 1024, 2048}`；`:1840-1843`
  ```cpp
  const int64_t paddedN = NextFixedShape(n);
  if (n >= 130 && !IsFixedShape(n) && paddedN != 0) {
      return RunPaddedFixed(a, lda, n, paddedN, uploValue, computeVectors, w, info, stream);
  }
  ```
  ⇒ **n=200 和 n=256 都会被 padding 到 512，然后按 512 的固定形状跑完整条流水线**。这意味着官方自己的性能数据是按 n=512 报的，而不是按真实 n 报的——**n=256 用 512 的管线，等于白算 4 倍的工作量**。这本身就是"官方在 A2 上没做过真正的形状自适应 eigh"的证据。

### 1.3 `cheevj` 反变换的代价（反面对照，务必引以为戒）

反变换在 cheevj 里是**纯向量 BLAS-2**：32 个 AIV × 每次 16 列，按列做 rank-2 更新。n=512 时这一步要反复读写 GM，**累计 GM 流量约 64 MB**【推断：由 512²×4B×8 次量级的往返估算，具体数字见本地既有分析 `D:\cann2026\ref\research\cheevj_analysis.md`，该文件只读引用】。在 910B 实测 HBM 带宽约 642 GB/s（`torch.exp` 实测，见 <https://raw.githubusercontent.com/gameofdimension/limulidae/master/README.md>）下，**64 MB ≈ 100 µs 量级，仅反变换一步就能吃掉我们 274 µs 预算的 1/3 以上**。

⇒ **反变换必须做成 GEMM（WY 表示 + LARFB），不能按列做 BLAS-2。** 这是本文最可操作的一条结论。

---

## 2. 官方 MIX 分块分解范本：sgeqrf / cholesky（Ascend 950 only）

这一节是"如果要在 A2 上自己搭分块 eigh，该照谁抄"的答案。**注意全部是 950-only**（`docs/zh/sgeqrf.md` 产品表：Ascend 950PR √ / 950DT √ / **Atlas A2 ×**）。

### 2.1 融合的单个 MIX kernel（AIV 面板 + AIC 尾随）

`docs/zh/sgeqrf.md` 原文：「**本实现为融合的单个 MIX kernel（AIV 做面板分解与 T 递推、AIC 做尾随更新）**」。源码 `src/sgeqrf/kernel/geqrf_mix.hpp`（<https://raw.gitcode.com/cann/ops-solver/raw/master/src/sgeqrf/kernel/geqrf_mix.hpp>）的结构：

- 面板循环：`for (j = 0; j < kmax; j += panelWidth)`，其中 `panelWidth = alignBD * columns`。
- **AIV 侧**：每个核认领 `columns`（=2）条**相邻**列，整个面板期间常驻 UB；T 在"服务后继核"那一步里就地算出；未归一化的 v 写入 Y。
- **AIC 侧**：LARFB 实现为 **3 个 GEMM**，更新尾随块 `A[j:m, j+jb:n]`。
- 关键设计注释（原文）：「只用 alignBD=32 个 AIV 核做面板，其余核跑 syn_all 把 set/wait 配对数补齐：**最忙核的工作量 ∝ 面板宽度、与怎么切核无关，多给核只会增加会合次数**」。

⇒ **面板阶段的并行度由"面板宽度"封顶，不是由核数封顶。** 40 个 AIV 里 8 个纯属陪跑（只为把同步配对数补齐）。这一条直接否掉"40 核全上做面板"的想法。

### 2.2 T 递推：按行分核，核间零通信

`src/sgeqrf/kernel/t_rowparallel.hpp`（<https://raw.gitcode.com/cann/ops-solver/raw/master/src/sgeqrf/kernel/t_rowparallel.hpp>）：

- 递推式 `T(r,i) = Σ_{c=r..i-1} T(r,c)·w(c)`，`w(c) = -tau_i·G(c,i)`。
- **只用到"第 r 行自己的历史值" + 全核共享的只读 G/tau ⇒ 行与行之间无依赖 ⇒ 按行分核后核间零通信、零屏障。**
- 行用**轮转分配**（`r = coreId; r += coreNum`），因为第 r 行的工作量 = `(jb-r)(jb-r-1)/2`，**首末行差 jb 倍**，不轮转就严重不均。
- 关键路径 = 第 0 行的 `jb²/2` 次 FMA（jb=64 时 2016 次）。
- 反面教训（原文）：「**绝不要退回"单核 O(k³) 标量三重循环"：实测那样在 ormqr 2048³ 上占 81%（nb=128 时 91%）**」。
- 规模约束：k=256 时整块 G 要 256 KB，**塞不进单核 UB**，必须流式按行 i 处理，且要用对称性 `G(c,i)=G(i,c)`（否则跨步列读会退化成逐元素拷贝）。

⇒ **"把串行递推按行/按列拆成互不依赖的独立链"是这套代码里最值钱的手法**，任何"前代依赖后代"的小三角递推都该这么写。

### 2.3 LARFB 的工程细节与实测数字

`src/sgeqrf/kernel/mix_common.hpp`（<https://raw.gitcode.com/cann/ops-solver/raw/master/src/sgeqrf/kernel/mix_common.hpp>，**以下数字均为文件内注释的官方实测值，已逐条 grep 核对原文**）：

| 项 | 值 / 原文 | 行号 |
|---|---|---|
| 950 上 GEMM 的 L1/L0 形状 | `L1TileShape = Shape<Int<256>, Int<256>, Int<128>>`，`L0TileShape = Shape<Int<256>, Int<256>, Int<32>>` | 61–62 |
| 分 K 上限 | `KSPLIT_MAX = 32` | 79 |
| 分 K 份数的正确算法 | 「不能用 `S = ceil(AIC/tiles)`：tiles=16、AIC=28 时它给 S=2 ⇒ 32 份要跑 2 轮，makespan 和 S=1 的 1 轮**完全一样**，白付一次归约（**实测 4096³ ormqr 只快 4%**）。最优是 **S=7（112 = 4×28 正好铺满）⇒ 1.75×**」 | 148–150 |
| 单核串行读 G 的代价 | 「只有 1 个核在串着读 2·jb·rows 个元素，**rows=4096 时实测约 20 µs/块**」 | 278 |
| 一次 memset 的地板 | 「`aclrtMemsetAsync` 作为一个独立任务，**实测 min 8.9 µs —— 小形状 25 µs 的启动地板里 36% 是它**」 | 300 |
| 单核标量 T 递推的代价 | 「实测在 2048³ 上占 81%（nb=128 时 91%）」 | 358 |
| 跨核同步语义 | `0x0` = 同类会合（AIV↔AIV 或 AIC↔AIC），`0x1` = AIV→AIC，`0x2` = AIC→AIV；配对数两侧必须对称 | 头部注释 |

**这两条"实测"是本文对"该不该堆核/堆屏障"最硬的证据**：小形状下启动地板 25 µs，其中光一次 memset 就 8.9 µs ⇒ **在 274 µs 的预算里，能省掉一次 launch 就是省 25 µs（9%），能省掉一次 memset 就是 8.9 µs（3%）**。反过来说，**任何"每列一次 launch"的实现都不可能进 274 µs**。

### 2.4 Cholesky：官方给出的分块参数（可直接照搬的尺寸表）

`docs/zh/cholesky.md` + `src/cholesky/arch35/`（`cholesky_cube.cpp`, `cholesky_vector.cpp`, `cholesky_simt.cpp`, `cholesky_host.cpp`）：

| n 范围 | 路径 | 要点 |
|---|---|---|
| n ≤ 8 | SIMT | 每核 1 矩阵 |
| 9–32 | SIMD 向量 | 4 矩阵/组 |
| 33–64 | UB 常驻紧凑面板 | 不需要 workspace |
| 65–128 | 前 64 列面板 + cube 算 Gram + UB 更新 | |
| > 128 | **分块，面板宽固定 64 列** | 矩阵乘用 **FP32 Cube 并关闭 HF32**；left-looking（只用已完成的因子做更新）；workspace = `pitch×64` floats/矩阵；UB 面板 stride **72** floats（64+8，8 是防 bank 冲突的 padding）；宽拷贝 buffer stride 136；GM pitch 对齐到 16 floats；**rank-4 累加后再更新**；batch 用 persistent grid |

⇒ **n=256 的 eigh 应该直接套用这一行的参数**：64 列面板、FP32 Cube 关 HF32、UB stride = 64+8、GM pitch 16 对齐、left-looking。这套尺寸在 950 上被调过，虽然 cube 微架构不同，但"64 列面板 + 8 的 padding + 16 对齐"这三条在 A2 上同样成立（A2 的 UB 47104 float、GM 标量读 11.8 ns 是我们的已知平台事实）。

### 2.5 `spotrf` 的 A2 接口存在，但 kernel 位置【未证实】

`docs/zh/spotrf.md`（<https://raw.gitcode.com/cann/ops-solver/raw/master/docs/zh/spotrf.md>）明确列了两套原型：

- **Ascend 950 接口**：`aclsolverFillMode_t`、32 位维数、8 参数、含 Device workspace，实现在 `src/cholesky/arch35/`。
- **A2/A3 接口**：`char uplo`、64 位 `m,n`、7 参数、**不含 workspace**、沿用 Host 矩阵输入，产品表里 **Atlas A2 √ / Atlas A3 √**，`n ∈ [1, 8192]`，且「调用实现使用内核调用符 `<<<>>>` 调用核函数」。

**但是**：`src/` 下**没有 `spotrf` 目录**（目录树只有 `cholesky`），而 `cholesky` 目录只有 `arch35/`。所以 **A2 版 spotrf 的 kernel 源码到底在哪个文件里，我没找到【未证实】**。这是一个值得花 10 分钟确认的线索：**如果 A2 上真的有一个能跑的分块 Cholesky，它就是 A2 上唯一现成的"分块 + cube"模板，比 950 的代码价值高得多。**

---

## 3. 昇腾 dense 线性代数实测性能数字

### 3.1 910B / 910C 的官方级峰值表（最权威的一张）

arXiv 2607.20120 *Ascend to Science*（<https://arxiv.org/abs/2607.20120>，2026-07-22，已用 `pdftotext` 提取原文），Table 1「Comparison of Ascend 910 Generations」：

| 指标 | 910A | **910B** | 910C（每 die） |
|---|---|---|---|
| Cube FP16 (TFLOPS) | 256 | **294.9** | 378.9 |
| Cube HF32 (TFLOPS) | – | **147.5** | 189.4 |
| Cube FP32 (TFLOPS) | – | **73.7** | 94.7 |
| **Vector FP32 (TFLOPS)** | 2 | **9.2** | 11.8 |

同文实测（device-level）：

- 910C：`hgemm` ≈ **324 TFLOPS**，`sgemm-hf32` ≈ **132 TFLOPS**；910B：`hgemm` ≈ **259 TFLOPS**。
- `cgemm`（复数）≈ **65 TFLOPS**（910B）/ 81 TFLOPS（910C）——复数 GEMM 只有实数的一半多点。
- **向量核实测只有 0.7~1.5 TFLOPS**（原文：「Their performance remains in the range of 0.7∼1.5 TFLOPS」）。

⇒ **这是"纯向量路线天花板"的直接证据**：910B 向量核 FP32 峰值 9.2 TFLOPS、实测常用值 0.7~1.5 TFLOPS。n=256 eigh 全程 5.6×10⁷ FLOP，**即使按向量核实测上限 1.5 TFLOPS 算，纯计算也只要 37 µs**；我们现在的 189 ms/4 矩阵（47 ms/矩阵）离向量天花板还差 1000 倍以上。**问题不在算力，在结构。**

### 3.2 A2（910B1）上 GEMM 的官方 9 个 case 实测

`cann/asc-devkit` 最佳实践样例（<https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_high_performance/README.md>），**A2 = Ascend 910B1 实测**，形状 **8192×8192 fp16**，24 核：

| Case | 优化手段 | Task Duration (µs) |
|---|---|---|
| 0 | 单核基础（base 64³） | 759 363.98 |
| 1 | 单核 Tiling 优化（base **[128,256,64]**） | 249 467.08 |
| 2 | 多核切分 2×12 | 12 541.22 |
| 3 | 多核切分 4×6 | 12 283.84 |
| 4 | MDL（L1 大包搬运 + 双缓冲） | 5 039.86 |
| 5 | MDL + L1Cache（depthA1=16） | 4 156.76 |
| 6 | + L2Cache（A 沿 M 轴切分） | **4 088.36** |
| 7 | + 常量 Tiling（编译期算好） | 4 053.44 |

Case 6 的分项（原文表格）：`aic_mac_time = 3254.31 (ratio 0.86)`、`aic_scalar_time = 1753.463 (0.463)`、`aic_mte2_time = 3625.42 (0.958)`、`aic_fixpipe_time = 47.398 (0.013)`、`Block Num = 24`。

**从这张表能直接读出的三条 A2 事实**：

1. **Cube 能跑到 86% 利用率**（mac_ratio 0.86），所以 GEMM 不是瓶颈；**mte2 占 95.8%（搬入 L1 的时间比算的时间还长）**，说明 A2 上 GEMM 是**带宽/搬运受限**，不是算力受限。
2. **scalar 占 46.3%** —— 标量指令（含 tiling 计算、地址计算）能吃掉近一半时间。Case 6→7 就是把 tiling 常量化到编译期，把 scalar 压下去。
3. 官方给出的 base 块推荐：**b16 → `[baseM, baseN, baseK] = [128, 256, 64]`**，理由是"访存计算比"从 256 byte/cycle 降到 96 byte/cycle；依据是 **A2/A3 的 L0A = L0B = 64 KB、L0C = 128 KB**。

⇒ 对 n=256：**一个 256×256 fp32 tile = 256 KB，塞不进 L1 的 base 块配置**（`[128,256,64]` 的 b16 占用已经算到 256 KB），必须切块。但更重要的是上面第 1、2 条：**在 A2 上做小矩阵，首先要砍的是 scalar 和 mte2，不是 cube 效率。**

### 3.3 SGEMM-cube：用 FP16 Cube 模拟 FP32 精度

arXiv 2507.23387（<https://arxiv.org/abs/2507.23387>，v5 2026-08-15）：用 Ootomo–Yokota 拆分把一个 FP32 GEMM 变成 **3 个 FP16 GEMM**，在 **Ascend 910A** 上达到 **65.3 TFLOP/s = 3-GEMM FP32 等效峰值的 77%**，配套手段是 **L1-aware 分块 + 双缓冲**。

⇒ 如果 eigh 里某一步（如反变换 `V·Q`）必须保 FP32 精度又想吃满 cube，这是现成方案。但结合 §0.2 的结论：**在 n=256、274 µs 的预算下，GEMM 效率提升带来的收益远小于减少一次 launch**，这条只作为"以后做大 n 的储备"。

### 3.4 其他可迁移的应用级经验（同篇 Ascend to Science）

- **HPL-MxP**：把占主导的 LU 分解放在低精度、再用迭代精化恢复 FP64 精度，靠 **CPU–NPU–通信重叠**。
- **LRSVD**：低秩 SVD 用 **"异构阶段放置"（heterogeneous stage placement）**——把精度敏感的阶段放到 CPU/向量核，把稠密阶段放到 Cube；数据并行 QB 分解 + Lanczos。
- 原文总纲：这些负载「**不是被浮点吞吐限制，而是被内存流量、数据局部性和通信开销限制**」——与我们 §0.2 的判断完全一致。

⇒ **"把精度敏感的小步骤放向量核、把稠密大步骤放 Cube、两者靠一个 kernel 里的依赖链咬合"是昇腾上做 dense LA 的官方级范式**，正是 eigh 该有的形状。

### 3.5 910B 实测算力/带宽（第三方，可交叉验证）

`gameofdimension/limulidae` README（<https://raw.githubusercontent.com/gameofdimension/limulidae/master/README.md>）：

- **FP32 910B = 87 TFLOP/s**（A800 对照 19）；**BF16 910B = 328 TFLOP/s**（A800 286）。
- 带宽（`torch.exp`）：910B **642 GB/s**，A800 884 GB/s。
- 8 卡 all_gather：910B 149 GB/s。

注意 87 TFLOPS 是 **torch matmul 实测**，高于 §3.1 表里的 Cube FP32 峰值 73.7 —— 说明实测口径可能用到了 HF32 或 tf32 等价路径【推断】。无论如何，**量级在 73~87 TFLOPS**。

---

## 4. GPU 上的对照：n=256 的 syevd 到底多快

### 4.1 一手实测（RTX 4090 + torch + cuSOLVER，已提交的 benchmark JSON）

来源：PyTorch PR #162079 *"Tune linalg_eigh_cusolver: better heuristic for syevj_batched selection on cuda"*（<https://github.com/pytorch/pytorch/pull/162079>），作者 MauriceDHanisch，跑在 **RTX 4090 / CUDA 12.2**，benchmark 脚本与**结果 JSON 都已提交**：
`https://github.com/MauriceDHanisch/pytorch/blob/benchmark-cusolver-eigh-methods-c/benchmarks/batched_eigh/results/eigh_benchmark_results.json`

JSON 里是 (batch × n) 网格的**总耗时（秒）**，我按 `总时间/batch` 折成**每矩阵微秒**（fp32）：

| n | batch | syevd | syevj（非批量） | **syevj_batched** |
|---|---|---|---|---|
| 264 | 256 | 1762 µs | 4345 µs | **477 µs** |
| 264 | 135 | 1755 µs | 4346 µs | **441 µs** |
| 264 | 68 | 1758 µs | 4361 µs | **396 µs** |
| 264 | 15 | 1757 µs | 4367 µs | 777 µs |
| **264** | **2** | **1790 µs** | 4372 µs | 3729 µs |
| 212 | 256 | 1289 µs | 2931 µs | **259 µs** |
| 212 | 135 | 1287 µs | 2938 µs | **214 µs** |
| 212 | 68 | 1289 µs | 2942 µs | 254 µs |
| 212 | 2 | 1300 µs | 2857 µs | 2514 µs |
| 159 | 256 | 939 µs | 1888 µs | **112 µs** |
| 159 | 68 | 938 µs | 1899 µs | 137 µs |

（fp64 同样存在，量级约为 fp32 的 3~4 倍：n=264 syevd 5922 µs、syevj 50 072 µs —— 消费级 4090 的 fp64 被阉割，不用参考。）

**读这张表的四个结论**：

1. **插值到 n=256：GPU 上最优路径约 350~400 µs/矩阵**（n=212 → 214 µs，n=264 → 396 µs）。**我们的参考值 274 µs/矩阵落在同一档，甚至更好。** ⇒ **274 µs 完全合理，不需要假设对手有秘密武器。**
2. **批量（batching）是唯一的大杠杆，算法不是**：同一 n=264 下，`syevj`（一次一矩阵）4372 µs vs `syevj_batched` 396 µs —— **11 倍差距来自"批量/常驻执行"，不是 Jacobi 比 QR 好**。反过来 `syevd` 恒定 1757~1790 µs，几乎不随 batch 变（因为 torch 对 syevd 是逐矩阵循环调用）。
3. **批量有门槛**：batch=2 时 `syevj_batched` 反而比 `syevd` 慢一倍（3729 vs 1790 µs），batch=15 时才反超（777 vs 1757）。**我们只有 4 个矩阵 ⇒ 处在"批量红利拿不到"的区间。** ⇒ 我们的对手如果做到 274 µs，**必然是把 4 个矩阵塞进一次 kernel launch 里并行处理**（而不是调 4 次库函数）。
4. 该 PR 因此把 PyTorch 的启发式从"仅 n≤32 用 syevj_batched"放宽到（fp32）`batch>15 && n<512` 或 `batch≤15 && n<某阈值` 等条件，作者称"favorable regions 提升 10 倍以上"。

> **口径警告**：这是 **torch 层端到端**耗时，含每次调用的 host 开销与多次 kernel launch，**不代表纯 kernel 时间**。所以绝对值偏高（n=264 syevd 1.76 ms 对 4090 而言明显偏慢），但**相对结构和批量门槛是可信的**，也正是我们要的信息。

### 4.2 MI300X 上"只做三对角化"的实测

`kaiyang-1/syevd-hip`（<https://github.com/kaiyang-1/syevd-hip>，AMD Instinct **MI300X / ROCm 6.4.3**），其 `sytrd/README.md`（<https://github.com/kaiyang-1/syevd-hip/blob/main/sytrd/README.md>）给了 hip 自研 sytrd 与 rocSOLVER sytrd 的对比：

| n | hip_ssytrd (ms) | rocSOLVER (ms) |
|---|---|---|
| 4 | 0.070 | 0.090 |
| 64 | 0.610 | 1.526 |
| 128 | 2.200 | 3.000 |
| **256** | **4.524** | **6.772** |
| 1024 | 18.797 | 21.844 |
| 8192 | 356.602 | 397.679 |

> **口径警告（重要）**：n=4 也要 0.070 ms（70 µs），说明**这组数被启动/同步开销主导**，不能当纯计算时间读【推断】。若按纯计算估，n=256 的 sytrd 只需 `(4/3)·256³ = 2.24×10⁷` FLOP，在 MI300X 上应 <10 µs。**它真正告诉我们的是：连"只做三对角化"这一步，在真实 benchmark 口径下都可能是毫秒级——与我们"274 µs 里绝大部分是开销"的判断同向。**

同一 README 还给了可直接抄的分块结构描述（LAPACK 标准三段）：

- `larfg` → 形成 Householder 向量 v 与 tau，beta 存 E、tau 存 TAU；
- `sytd2` → 非分块版，逐列 `A22 ← A22 - v wᵀ - w vᵀ`；
- **`latrd` → 分块版，一次处理 nb 列面板**：逐列累积与前序列的耦合、形成 w（含与前序 V/W 的交叉项）存入 W；**面板结束后用一次对称 rank-2k 更新 `A ← A - V Wᵀ - W Vᵀ`，通过 GEMM 完成**；
- `sytrd` → 分块驱动：`latrd` 面板 + 尾随 GEMM 更新，余量回落到 `sytd2`，最后抽 D/E。

其 commit 历史本身就是一份"优化优先级清单"（从下往上看）：`shared memory and cooperative group for kernel fusion` → `fused dot-scale-axpy and warp-level reduce` → `unblocked trailing update and remove redundant device sync` → `fused gemv and custom small symv kernels` → `fuse three gemv and replace sym with gem` → `vectorized load/store and single-block reduce only` → `single fused kernel for sytd2`。

⇒ **"融合成一个 kernel"和"去掉多余的 device sync"是这批 commit 里反复出现的主题**，与我们的结论一致。

### 4.3 cuSOLVER 文档口径

<https://docs.nvidia.com/cuda/cusolver/index.html> 提供 `syevd`（QR 类，分块）与 `syevj`（Jacobi，一次一矩阵或批量）两条路。**具体到 n=256 的绝对 µs 数，官方文档没有给**【未证实】——本文的 GPU 绝对数只能靠 §4.1 的第三方实测。

---

## 5. 往届 CANN 算子竞赛的公开解题报告

### 5.1 检索结果（结论：本赛题没有公开解法）

| 检索 | 结果 |
|---|---|
| `cann-competition/2026CANNOperatorChallenge`（gitcode） | **只有 README，无任何解题代码**（既有检索笔记 `W570_SEARCH_NOTES.md` 已记录，本次复核未变） |
| `gh search repos "2026CANNOperatorChallenge"` | **0 结果** |
| `gh search repos "cann-competition"` | 命中 `lin-z-h/cann-competition`、`Atlas-Ascend-Fork/cann-ops-competitions`、`Pais1ey/cann-ops-competitions`、`hicann/cann-ops-competitions`、`yufanlu221/hccl-communication-competition-2026`、`Yunle-Lee/CANN-Operator-test-competition-personal-solution` |
| 逐个看内容 | `Yunle-Lee/...` 只有 `Add / Mul / Pow / Cumsum / Add` 等**逐元素算子**，无 eigh；其余为 HCCL 通信赛或空壳 |
| `gh search code "aclnnEigh"` | **只命中我们自己的私有仓 `U-Illll/cann-eigh`**（注意：该仓是**我们自己**的，不是对手的；描述里的 "Private team repo" 指我们） |
| `gh search code "sytrd ascend"` / `"cheev ascend"` | **0 结果** |

### 5.2 唯一命中的公开仓：`3099404236/ascend-symmetric-eigen`（骨架工程，不是解法）

<https://github.com/3099404236/ascend-symmetric-eigen>，创建 2026-10-11、最后 push 2026-10-17、size 256 KB。

- **性质**：本赛题的**公开骨架工程**——文件树与本赛题上传结构一致（`op_host/linalg_eigh.cpp`、`op_kernel/linalg_eigh.cpp`、`op_kernel/linalg_eigh_tiling.h`、`op_kernel/tiling_key_linalg_eigh.h`），README 明说「`op_kernel/linalg_eigh.cpp` 提供最基础的单核/多核极简骨架，`Process()` 方法留空，供开发者/AI 从头设计」。**没有任何实现，更没有性能数字。**
- **有价值的副产品**：它的 README 独立复述了官方精度口径（可作为"赛题精度标准"的第三方佐证）：
  - `max_i |λ̂_i − λ_i| / max(1.0, |λ_i|) ≤ 1e-4`
  - `‖Q̂ᵀQ̂ − I‖_F ≤ 1e-4`
  - `‖A − Q̂Λ̂Q̂ᵀ‖_F / ‖A‖_F ≤ 1e-4`
  - 输入 `A: float32 ND [..., n, n]`，`UPLO = "L"/"U"`；输出特征值 `[..., n]` 升序、特征向量 `[..., n, n]`。
- 它给的解法建议（**是建议，非实测**）：`n ≤ 64` 用经典/双侧 Jacobi；`64 < n ≤ 512` 用 Householder 三对角化 + 隐式位移 QR 或分治。
- 另有 `docs/ASCEND_C_API.md`（Ascend C 底层 API 速查）与 `test/verify_local.py`（本地数值对拍脚本）两个文件，**是否比我们自建的工具更全/更严，值得花 5 分钟 diff 一下**。

### 5.3 这一节的结论（要明确写进结论）

> **"别人做到多快"在公开世界里没有证据。** 没有任何公开的昇腾实数对称 eigh 实测实现、性能报告、竞赛解题代码。因此 **274 µs/矩阵 既不能被公开数据证实，也不能被证伪**；判定其合理性只能靠 §3（算力/地板）+ §4（GPU 对照）两条间接证据。本文这两条都指向"**合理**"。

---

## 6. 中文社区（CSDN / 知乎 / 昇腾社区 / B站）

- 多轮检索（`bing`、`exa`、`tavily`、`so360`、`sogou`、`zhihu_global`）覆盖"昇腾 特征分解 性能"、"Ascend C 矩阵 特征值"、"910B 线性代数 实测"、"CANN eigh"等组合，**没有找到任何带硬数字的 eigh/syevd 实现文章**。
- 命中的中文内容全是：cuSOLVER 库介绍/API 用法（如 <https://zhuanlan.zhihu.com/p/43417574>、<https://blog.csdn.net/Ti492XbSr/article/details/159509915>）、昇腾算子开发入门、msOpProf 工具介绍，**均无 n=256 eigh 的耗时数据**。
- 唯一有参考价值的中文一手材料，是 ops-solver 自己源码注释里的实测值（已在 §2.3 逐条列出）——**这比任何社区文章都可信**。

⇒ **社区这条线可以判定为"无产出"**，后续不必再花时间。

---

## 7. 开源 eigh 高性能实现的结构（MAGMA / cuSOLVER / LAPACK / rocSOLVER）

### 7.1 LAPACK `dsyevd`：标准三段式（最权威的骨架）

原文：<https://www.netlib.org/lapack/double/dsyevd.f>（已提取全文）。核心调用序列：

```
DSYTRD  →  DSTEDC  →  DORMTR  →  DLACPY
(三对角化)  (分治求特征向量)  (反变换)     (拷回 A)
```

- 文件头注释原文：「**Because of large use of BLAS of level 3, DSYEVD needs N**2 more workspace than DSYEVX.**」——即 **`dsyevd` 的全部价值就在于"把工作换成 BLAS-3（GEMM）"**，代价是 O(n²) 额外 workspace。
- 特征值只要不要求向量时走 `DSTERF`（纯 QR 迭代，无 GEMM）；要求向量时走 `DSTEDC`（分治，内部是 GEMM 密集的 merge）+ `DORMTR`（反变换，内部 `DLARFB` → 也是 GEMM）。
- workspace 下界：`JOBZ='V'` 时 `LWORK ≥ 1 + 6N + 2N²`、`LIWORK ≥ 3 + 5N`。

⇒ **我们该照搬的是这个三段式，而不是 cheevj 的 Sturm+逆迭代**：Sturm 二分 + 逆迭代是 BLAS-2 的，反变换也是 BLAS-2 的，**正好是 LAPACK 在 1990 年代就为了性能而放弃的路线**（只在小 n 或只要特征值时才用）。

### 7.2 各步"怎么变成 GEMM"的清单

| 步骤 | LAPACK 例程 | 变成 GEMM 的方式 | 能否在 A2 上做 |
|---|---|---|---|
| 三对角化（分块） | `DSYTRD` → `DLATRD` | 面板内逐列 larfg/larf，面板外 `A ← A − V Wᵀ − W Vᵀ`（**syr2k，2 个 GEMM**） | ✅ 可以，纯 cube |
| 三对角特征分解（分治） | `DSTEDC` | 递归到小 n 后 secular equation；merge 阶段 `Q ← Q·[Q₁ 0; 0 Q₂]` 与 rank-1 更新都是 **GEMM** | ⚠️ 递推 + 求解器混合，A2 上难但可行 |
| 反变换 | `DORMTR` → `DLARFB` | **`C ← C − V·(Tᵀ·(Vᵀ·C))`，3 个 GEMM**（WY 表示） | ✅ 可以，纯 cube，**必须做** |
| 特征值排序 | `DSTEQR`/`DSTEBZ` | 纯标量，O(n²) | ✅ 小，可忽略 |

**注意 `cheevj` 的反变换恰恰是"按列的 rank-2 向量更新"（§1.3），等于把 `DORMTR` 退化成了 BLAS-2**——这是它在 n=512 上 GM 流量 64 MB 的根因，也是我们**绝不能重复的坑**。

### 7.3 块大小怎么选（三个来源给了一致的答案）

- **LAPACK**：`ILAENV` 决定 nb，典型值 **32~64**（依机器而定）。
- **官方 cholesky（950）**：面板宽 **64 列**，UB stride **64+8**，GM pitch 对齐 16 floats（§2.4）。
- **官方 sgeqrf（950）**：面板宽 = `alignBD × columns` = **32 × 2 = 64**（§2.1）。
- **cheevj（A2）**：`CHEEVJ_FIXED_PANEL_WIDTH = 32`（§1.2）。

⇒ **在 n=256 这个尺度上，面板宽 32 或 64 是共识区间**；考虑 A2 的 UB 47104 float，**64 列面板 × 256 行 = 16384 float（64 KB）常驻 UB 是可行的**，再大就挤掉别的 buffer。

### 7.4 MAGMA / rocSOLVER 的额外一层：two-stage

MAGMA 的 `magma_dsyevd` 走 **two-stage**：先 `dsytrd` 到带状（stage 1，GEMM 密集），再带状→三对角（stage 2，BLAS-2 但只在带内，数据量小）。rocSOLVER 同源。

> 我在本轮**没有拿到 MAGMA doxygen 的可引用页面**（`https://icl.utk.edu/projectsfiles/magma/doxygen/group__magma__syevd.html` 返回 404）【未证实：two-stage 的具体 nb 参数】。但 **two-stage 的思路对 n=256 没有价值**——two-stage 的收益要到 n ≥ 2000 才显现，n=256 直接一步到三对角更省。**这一条我建议直接排除，别再花时间。**

---

## 表 A：现成实现对照

| # | 实现 | 算法 | 用 cube？ | 块大小 | 实测耗时 | 可迁移度 |
|---|---|---|---|---|---|---|
| A1 | **ops-solver `cheevj`**（A2 √ / 950 ×）<br>`src/cheevj/` | Householder 分块三对角 → Sturm 二分 → 移位逆迭代 → 反变换（**全 BLAS-2**） | 部分（复数 GEMM） | 面板宽 **32**；Sturm **64 lanes**；逆迭代 **8 列** | **无公开绝对数**；n=256 被 padding 到 **512** 跑 | ★★★☆ **A2 上唯一能跑的官方实现**；算法路线**不要抄**，精度技巧（预平方 eᵢ、bit31 数符号、1e-20 枢轴偏置、相对位移 (1+\|λ\|)·1e-5、Gershgorin 余量）**可以抄** |
| A2 | **ops-solver `sgeqrf`**（**950 only**）<br>`src/sgeqrf/` | 分块 Householder + WY + LARFB 三 GEMM，**融合单 MIX kernel** | ✅ AIC cube | 面板宽 **32×2=64**；L1 tile `256×256×128`，L0 `256×256×32` | 启动地板 **25 µs**；`aclrtMemsetAsync` **8.9 µs** | ★★★★ **结构最该抄**（代码不可抄，950 专属）。MIX 分工、面板常驻 UB、按行分核零通信、分 K 归约 |
| A3 | **ops-solver `cholesky`**（**950 only**）<br>`src/cholesky/arch35/` | 分块 left-looking Cholesky | ✅ **FP32 Cube，关 HF32** | **面板 64 列**；UB stride **72**；GM pitch 16 对齐；rank-4 累加 | 无绝对数 | ★★★★ **尺寸参数可直接照搬**（64/72/16/rank-4/persistent grid） |
| A4 | **LAPACK `dsyevd`**（CPU）<br>netlib | `DSYTRD` + `DSTEDC`(分治) + `DORMTR`(LARFB) | 间接（BLAS-3） | `ILAENV` 决定，典型 32~64 | n/a | ★★★★★ **算法骨架标准答案**；「用 O(n²) workspace 换 BLAS-3」这个交易正是我们要做的 |
| A5 | **`kaiyang-1/syevd-hip`**（MI300X/ROCm） | `latrd` 分块 + **rank-2k GEMM** 尾随更新 + `sytd2` 余量 | ✅ rocBLAS | nb 面板（README 未给具体值）【未证实】 | n=256：hip **4.524 ms** / rocSOLVER **6.772 ms**（**含大量启动开销，非纯计算**） | ★★★ **分块结构描述清晰**；commit 历史是现成的"优化优先级清单" |
| A6 | **cuSOLVER `syevd`/`syevj`/`syevj_batched`**（RTX 4090，torch） | syevd=QR 类；syevj=Jacobi | ✅ | n/a | n=264：syevd **1762 µs**、syevj **4345 µs**、syevj_batched **396 µs**（batch=68）<br>n=212：syevj_batched **214 µs**（batch=135）<br>n=159：**112 µs**（batch=256） | ★★★ **校准基准**：证明 274 µs/矩阵合理；证明**批量是唯一大杠杆**、batch=2 时批量反而不如单矩阵 |
| A7 | **asc-devkit `matmul_high_performance`**（A2 = 910B1） | GEMM 9 个渐进优化 case | ✅ | 推荐 base **[128,256,64]**（b16）；L0A=L0B=64 KB、L0C=128 KB | 8192³ fp16、24 核：**4088 µs**（Case 6），cube 利用率 **0.86**、mte2 **0.958**、scalar **0.463** | ★★★ **A2 上的 GEMM 调优唯一权威样例**；结论：A2 GEMM 是 mte2+scalar 受限，不是 cube 受限 |
| A8 | **SGEMM-cube**（910A，arXiv 2507.23387） | 3×FP16 GEMM 模拟 FP32（Ootomo–Yokota） | ✅ | L1-aware 分块 + 双缓冲 | **65.3 TFLOP/s = 77%** of 3-GEMM FP32 等效峰值 | ★★ 大 n 时的储备方案；n=256 用不上 |
| A9 | **`3099404236/ascend-symmetric-eigen`**（本赛题公开骨架） | 无实现（`Process()` 留空）；README 建议 n≤64 Jacobi、64<n≤512 Householder+QR/D&C | – | – | **无任何性能数据** | ★ **不是解法**；仅作精度口径第三方佐证 + `docs/ASCEND_C_API.md`、`test/verify_local.py` 可参考 |

---

## 表 B：可直接抄的范式清单

| # | 范式（一句话） | 出处 |
|---|---|---|
| B1 | **把整条流水线做成"每个面板一次 launch"的融合 MIX kernel**：AIV 做面板分解 + T 递推，AIC 做尾随 GEMM 更新，靠 kernel 内的 flag 咬合，而不是靠 host 反复下发 | `src/sgeqrf/kernel/geqrf_mix.hpp`；`docs/zh/sgeqrf.md`「本实现为融合的单个 MIX kernel（AIV 做面板分解与 T 递推、AIC 做尾随更新）」 |
| B2 | **面板阶段的并行度按"面板宽度"配，不要按核数配**：40 核里只用 32 核做面板，其余核只负责把 set/wait 配对数补齐——"多给核只会增加会合次数" | `src/sgeqrf/kernel/geqrf_mix.hpp` 注释（原文见 §2.1） |
| B3 | **把"前代依赖后代"的小三角递推按行分核**：`T(r,i)` 只需第 r 行自己的历史 + 全核共享的只读 G/tau ⇒ 行间无依赖 ⇒ 零通信零屏障；行按轮转分配以均衡 `(jb−r)(jb−r−1)/2` 的极端不均 | `src/sgeqrf/kernel/t_rowparallel.hpp` |
| B4 | **绝不退回"单核 O(k³) 标量三重循环"做 T 递推**：实测在 ormqr 2048³ 上占 **81%**（nb=128 时 **91%**） | `src/sgeqrf/kernel/mix_common.hpp:358`（官方实测注释） |
| B5 | **反变换必须做成 GEMM（WY + LARFB 三 GEMM），不能按列做 BLAS-2**：cheevj 按列做的后果是 n=512 时约 64 MB GM 流量 | 正例 `docs/zh/sgeqrf.md` LARFB；反例 `src/cheevj/` 反变换（§1.3） |
| B6 | **面板宽取 64 列，UB stride 取 64+8（8 是防 bank 冲突 padding），GM pitch 对齐 16 floats，rank-4 累加后再更新，batch 用 persistent grid** | `docs/zh/cholesky.md` + `src/cholesky/arch35/` |
| B7 | **矩阵乘用 FP32 Cube 并显式关闭 HF32**（要 1e-4 精度时 HF32 的 10 bit 尾数不够） | `docs/zh/cholesky.md` |
| B8 | **分 K 的份数必须两侧共用同一个函数算，且不能取 `ceil(AIC/tiles)`**：要让 `tiles×S` 正好铺满 AIC 的整数轮（例：tiles=16、AIC=28 时 S=7 最优，1.75×；S=2 白付一次归约，只快 4%） | `src/sgeqrf/kernel/mix_common.hpp:130-150` |
| B9 | **小形状下按"启动地板"做预算**：地板 ≈25 µs，其中一次 `aclrtMemsetAsync` 实测 **8.9 µs（36%）** ⇒ 能省一次 launch 就是省 9%，能省一次 memset 就是省 3% | `src/sgeqrf/kernel/mix_common.hpp:300`（官方实测注释） |
| B10 | **用 sentinel 对角 padding + cluster 检测 + 便宜的"16 对正交性探针"**：固定形状管线里用哨兵值把 n 补到形状边界，跑完再用探针验一次正交性，避免为每种 n 写一套 tiling | `src/cheevj/cheevj_host.cpp`（`RunPaddedFixed` / `IsFixedShape` / `NextFixedShape`，§1.2）；另见既有检索笔记 `W570_SEARCH_NOTES.md` |
| B11 | **精度技巧（可直接移植到实数对称场景）**：预算平方的 eᵢ、用 bit31 数符号代替比较、枢轴加 1e-20 偏置、位移取相对量 `(1+\|λ\|)·1e-5`、用 Gershgorin 圆盘给二分区间留余量 | `src/cheevj/cheevj_host.cpp:74`、`kernel/cheevj_tridiag_inverse.hpp:36` 等（详见 `cheevj_analysis.md`，只读引用） |
| B12 | **"异构阶段放置"：精度敏感的小步骤放向量核/CPU，稠密大步骤放 Cube，两者在一个 kernel 的依赖链里咬合** | arXiv 2607.20120 §6.1.2（LRSVD 的 heterogeneous stage placement）+ §6.1.1（HPL-MxP） |
| B13 | **A2 上 GEMM 是 mte2 + scalar 受限，不是 cube 受限**（cube 利用率能到 0.86，但 mte2 占 0.958、scalar 占 0.463）⇒ 优化先砍标量指令和 L1 搬运次数（大包搬运、tiling 常量化到编译期、UnitFlag） | asc-devkit `matmul_high_performance` Case 0→7（§3.2） |
| B14 | **批量是唯一的大杠杆，但要够批量**：同一 n 下批量路径可比逐矩阵快 11 倍，但 batch=2 时反而慢一倍 ⇒ 4 个矩阵必须**塞进一次 launch**，而不是调 4 次 | PyTorch PR #162079 的 committed benchmark（§4.1） |
| B15 | **别用 two-stage 三对角化**：收益要到 n ≥ 2000 才显现，n=256 直接一步到三对角 | 【推断】基于 MAGMA two-stage 的设计前提；MAGMA 文档本轮 404 未取到【未证实】 |

---

## 附：本轮未解决 / 未证实的点（交接用）

| # | 未解决项 | 影响 | 建议 |
|---|---|---|---|
| 1 | **没有任何公开的昇腾实数对称 eigh 实测实现或性能报告**（GitHub/gitcode/社区全空） | "274 µs 有没有人做到"无法直接证实 | 已用 GPU 对照（§4.1）+ 启动地板（§2.3）两条间接证据判定为"合理"；后续不必再搜 |
| 2 | **A2 版 `spotrf` 的 kernel 源码位置没找到**（docs 说 A2 √ 且用 `<<<>>>` 调核，但 `src/` 下无 `spotrf` 目录） | 若存在，它就是 A2 上**唯一现成的分块+cube 模板**，价值高于 950 代码 | **最高优先级确认**：在本地镜像里 grep `aclsolverSpotrf` 的 kernel 实现，或查 `test/spotrf/` 的构建脚本 |
| 3 | cuSOLVER / MAGMA / rocSOLVER 在 **n=256 的权威绝对耗时**没拿到（官方文档不给、MAGMA doxygen 404） | GPU 对照只能用第三方 torch 层数据（口径偏高） | 已有 §4.1 足够；若要更准，可自己跑 `torch.linalg.eigh`（但本次任务禁止跑测试） |
| 4 | MAGMA two-stage 的具体 nb 参数 | 不影响 n=256 决策 | 可放弃 |
| 5 | `3099404236/ascend-symmetric-eigen` 的 `docs/ASCEND_C_API.md` 与 `test/verify_local.py` 未读 | 可能比我们自建的工具更全/更严 | 低优先级，5 分钟可看 |
| 6 | `cheevj` 在 A2 上的**绝对耗时**官方从未公布（`test/cheevj/README.md` 只给了测量方法：同进程公开 API、2 次 warmup、7 次取中位数、`--soc=ascend910b`） | 无法用官方数据反推 274 µs 的可达性 | 需要上机实测，超出本次检索任务范围 |
