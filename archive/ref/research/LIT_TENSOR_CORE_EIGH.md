# 文献检索报告：用矩阵引擎（Cube / Tensor Core）加速对称特征值分解

> 目标场景：昇腾 910B / Atlas A2，AscendC，40 AIV + 独立 AI Cube（20 AIC），fp32 对称 `eigh`，n = 15/16/50/64/200/256，batch 1~4。
> 已知算力：Vector fp32 **9.22 TFLOPS**；Cube fp32 **73.7** / HF32 **147.5** / fp16 **294.9 TFLOPS**。
> 判据：`|Δλ| ≤ 1e-4 + 1e-4|λ|`；`‖VᵀV−I‖_F ≤ 1e-4`；`‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`。
> 本文所有结论均标注 **URL + 年份 + 来源类型**；凡我推算而非文献直述者，一律标 `【估算】`。

---

## §0 七行摘要

1. **把 D&C 的 GEMM 下沉到 Cube，拿不到"真 8×"。** 8.0×（73.7/9.22）是**硬件峰值比**，只有在 128×256×256 量级的大块 GEMM 上才可能接近；文献里同类小 k / 小块场景（k=16 的 rank-2k 更新）实测只剩大 k 时吞吐的 **0.7%~7.9%**（H100，SYR2K 表，[2410.02170, 2024](https://arxiv.org/html/2410.02170v1)）。
2. **对 n=256、α=0.965 的 D&C，顶层合并 GEMM 只有 α²n³ ≈ 15.6 MFLOP；以现在 48 ms/矩阵 计，等效吞吐 ≈ 0.3~0.5 TFLOPS = Vector 峰值的 3%~5%。** 【估算】说明我们的瓶颈**不是乘加吞吐**，而是小 GEMM 的搬运/同步开销——Cube 的 8× 在这种吞吐水平上不是主要杠杆。
3. **Amdahl 上限**：若 GEMM 占 86% 时间且 GEMM 提速 s 倍，总提速 = 1/(0.14+0.86/s)。s=8 → **4.05×**；s=4 → 2.83×；s=2.5 → 2.32×；s=2 → 1.94×。【估算】现实取 s≈2.5~4，即**总收益 2.3~2.8×**，不是 8×。
4. **精度上，910B 上正确的答案是"用原生 fp32 Cube"，不是任何模拟方案。** 910B3 有**原生 FP32 GEMM，理论峰值 73.73 TFLOPS**（[2507.23387, 2025](https://arxiv.org/html/2507.23387v3)）。而 3×FP16 模拟的理论 FP32 等效峰 = 294.9/3 = 98.3 TFLOPS、按文献 77% 效率只落 **≈75.7 TFLOPS**——**和原生 fp32 打平**，白付精度代价。
5. **HF32 是"昇腾版 TF32"**：把 fp32 转 hf32 做矩阵乘，提速但**必然损精度**，且只能用于纯 Cube 模式（[Ascend C `SetHF32` 文档, 2026](https://asc.gitcode.com/api/SIMD-API/adv_api/cube_compute/Matmul_Kernel/SetHF32.html)）。按 11 bit 尾数估，单次 GEMM 误差 ~n·2⁻¹¹ ≈ **0.12**，比 `‖VᵀV−I‖≤1e-4` 松 1000 倍，**直接判死**。【估算】
6. **AIC = 20，AIV = 40**（每 AI Core = 1 AIC + 2 AIV，[华为云 Matmul 最佳实践, 2024](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html)；[2505.15112, 2025](https://arxiv.org/html/2505.15112v1)）。但两者**物理分离、只能经 GM/L2 交换数据**，MIX 模式下 Matmul 由 AIV 发消息驱动 AIC。
7. **最大不确定性**：没有任何一篇文献报告"在昇腾上把 eigh 的 GEMM 下沉 Cube 并实测端到端收益"。§1 的三篇 GPU 论文（PPoPP'23 / 2410.02170 / Ootomo）都是 **NVIDIA + 三对角化主导的大 n 场景**，其加速比**不能直接外推到 n≤256 的 D&C 合并**。

---

## §1 Q1：Tensor Core / 矩阵引擎上做特征值分解的公开工作

### 1.1 有，而且不止一篇；但都集中在"两阶段三对角化"而非"D&C 合并"

**(a) Zhang, Shah, Ootomo, Yokota, Wu —— "Fast Symmetric Eigenvalue Decomposition via WY Representation on Tensor Core"，PPoPP 2023**
- 摘要原文：*"the proposed method can bring up to **3.7x speedup in SBR** and **2.3x in the entire EVD** compared to state-of-the-art implementations."*
- 机制：两阶段三对角化第一阶段 SBR（successive band reduction）**用 WY 表示替代 ZY 表示**，因为 ZY 的矩阵形状对 Tensor Core 不友好，WY 能给出更好的 locality + parallelism。
- 来源：[PPoPP 2023 官方摘要页, 2023](https://ppopp23.sigplan.org/details/PPoPP-2023-papers/23/Fast-Eigenvalue-Decomposition-via-WY-Representation-on-Tensor-Core)；DOI [10.1145/3572848.3577516](https://dl.acm.org/doi/10.1145/3572848.3577516)（PDF 被 Cloudflare 拦截，我未能读到正文）。
- **对我们的意义**：这是唯一一篇把"特征值分解的核心计算搬到 Tensor Core"并给出**端到端 EVD 倍数**的论文，数字是 **2.3×**，不是 8×。而且收益来源是**改算法形状（ZY→WY）去迎合 Tensor Core**，不是"把现成 GEMM 直接下沉"。

**(b) "Extracting the Potential of Emerging Hardware Accelerators for Symmetric Eigenvalue Decomposition"，arXiv 2410.02170, 2024**
- 关键事实（正文原文）：
  - cuSOLVER 的 `cuSolverDnSytrd` 在 H100 上**只跑到峰值的 <3%**（1.8 TFLOPS / 67 TFLOPS）；MAGMA 两阶段也只用到 <7%。
  - 大 n 时**三对角化占总时间 >90%**（n=50K 时 cuSOLVER 78.5 s / 80.4 s），而 *"cuSOLVER's well-optimized divide and conquer only takes about **3%** of the time in the `Dsyevd` routine"*。
  - 他们的三对角化：H100 **10.1×**、A100 7.5×、RTX 4090 2.3×；端到端 EVD **4.1×**（且只算特征值）。
  - 在 RTX 4090 上**用 INT8 Tensor Core（Ozaki 方案）做 FP64 GEMM**，突破硬件 FP64 峰值（1.25 TFLOPS）。
- 来源：[arXiv 2410.02170, 2024](https://arxiv.org/html/2410.02170v1)
- **对我们的意义（重要反向证据）**：这些工作的 10×/4× 全部来自**三对角化**，而三对角化在他们的 n 里占 90%+。**我们的 n=256 里三对角化占比远低于 90%，D&C 合并才是主体** —— 把这套结论搬到 n=256 是**类别错误**。

**(c) 用 Ozaki 方案在 Tensor Core 上模拟高精度（可迁移到"GEMM 精度不够"的问题）**
- Mukunoki, Ozaki, Ogita, Imamura, "DGEMM Using Tensor Cores, and Its Accurate and Reproducible Versions", HPC Asia / Springer LNCS 12151, 2020。
- 实测：Titan RTX 上 DGEMM-TC（FP64 等效精度）达 **972.4 GFlop/s**，而 `cublasDgemm` 只有 534.1；代价是**66 次 GEMM 调用**才换来 1 次 DGEMM 的精度（Tensor Core 自身吞吐 ~92 TFLOPS，占总时间 ~70%）。CR（正确舍入）模式掉到 220 GFlop/s。
- 来源：[PMC7295351, 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7295351/)

### 1.2 拿到多少倍加速？—— 汇总

| 工作 | 硬件 | 加速的部分 | 实测倍数 |
|---|---|---|---|
| PPoPP'23 WY-on-TC | NVIDIA（A100 级） | SBR（三对角化第一阶段） | **3.7×**（SBR）/ **2.3×**（整个 EVD） |
| arXiv 2410.02170 | H100 / A100 / 4090 | 三对角化（DBR+bulge chasing） | **10.1×**（三对角化）/ **4.1×**（端到端，仅特征值） |
| Ootomo & Yokota 2203.03341 | A100 | 用 TC 模拟 fp32 GEMM | **33 TFLOPS**（TF32 全指数域）vs FP32 SIMT 峰 19.5 → **1.7×** |
| SGEMM-cube 2507.23387 | Ascend 910A | 用 FP16 Cube 模拟 fp32 GEMM | 65.3 TFLOPS = **77% 的 fp32 等效峰** |

> **没有任何一篇**给出"eigh 端到端 8×"。文献中的上限是 **2.3×（整个 EVD）**。

### 1.3 哪些部分**不能**上 Tensor Core

1. **串行依赖的迭代核心**：三对角 QR 迭代、MRRR 的 twisted factorization、D&C 的 secular equation 求根 —— 都是 O(n²) 级、标量/向量为主，Tensor Core 无法参与（2410.02170 明确指出迭代法不是瓶颈也不必优化）。
2. **bulge chasing**：由大量 BLAS1/BLAS2 组成，天然 memory-bound，"难以被硬件加速器加速"这一共识被 2410.02170 部分推翻（他们做到 8.0× vs CPU），但**仍不是 Tensor Core 的活**。
3. **小尺寸 / 瘦长形状**：2410.02170 的核心论点就是"传统分块算法在 H100 上 data intensity 不够 → 从 compute-bound 变 memory-bound"。其 Table 1 直接量化：`syr2k` 在 H100 上 k=16 时只有 **0.09 TFLOPS**（n=4096），k=4096 时才有 13.72。
4. **需要正交性保证的累乘**：见 §2/§7。

---

## §2 Q2：单精度在 Tensor Core 上的精度问题（最关键）

### 2.1 3×TF32：精度到 ~22 bit，代价是 3 次（不是 4 次）矩阵乘

- **CUTLASS 2.8 / Ampere**：*"Using Ampere tensor cores to emulate FP32 operations, 3xTF32 matches the accuracy of FP32 instruction with **at least 2x throughput**."* —— [NVIDIA/cutlass Discussion #361, 2021-11-09](https://github.com/NVIDIA/cutlass/discussions/361)。
- **Ootomo & Yokota（最权威的一手误差分析）**，arXiv:2203.03341（v1 2022-03，v3 2023-10，期刊版 IJHPCA 2022）：
  - 拆成 hi/lo 两个半精度分量，做 3 项乘（hi·hi、hi·lo、lo·hi），**丢掉 lo·lo**（量级 ~2⁻²²，可忽略）→ 总成本 **3 次 TC 矩阵乘**（原始"3xTF32"含 lo·lo 是 4 次，他们把第 4 项证掉，落到 3 次）。
  - **关键误差源不是拆分，而是 Tensor Core 内部的累加舍入（RZ）**：TC 内部用 FP32 寄存器但按 RZ（向零）累加，会产生**系统性偏置，任何前置修正都救不回来**；必须在 TC 外用 RN 的 FP32 单元重做残差累加。
  - 还有个隐蔽坑：残差项 `Δv_F16` 的**下溢 / 渐进下溢**概率很高，必须做 scaling。
  - 实测（A100，FP32 SIMT 峰 19.5 TFLOPS）：
    - **FP16 TC（有限指数域）51 TFLOPS**（2.6× FP32 峰）
    - **TF32 TC（全 FP32 指数域）≈33 TFLOPS**（1.7×），**精度损失 ~1 bit**
  - 来源：[arXiv:2203.03341, 2022/2023](https://arxiv.org/abs/2203.03341)、[HTML 全文](https://arxiv.org/html/2203.03341v3)
- **结论**：3×TF32 ≈ **22 bit 尾数**，比 fp32（24 bit）**差约 2 bit / 4 ULP**。它"matches FP32"是指 **GEMM 层面**，且必须配合"TC 外 RN 残差累加 + scaling"这些工程细节才成立。

### 2.2 2×BF16 / 3×BF16：有，但都是"乘法次数换精度"，且 BF16 更吃亏

- BF16 = 8 bit 指数 + **7 bit 尾数**（含隐式位 8 bit）。三个 BF16 拼起来正好 **8×3 = 24 bit**，覆盖 FP32 的 23 bit 尾数 → 这就是 **BF16x9**（3 个分片、9 个乘积项）的理论基础，来源：[Exceeding the Numerical and Performance Characteristics of IEEE-754 SGEMM with BFloat16 Tensor Cores, arXiv 2605.16617, 2026](https://arxiv.org/html/2605.16617) 原文：*"Since FP32 has twenty-four mantissa bits (including the implicit bit) and a triplet of BF16s has 8·3 = 24 mantissa bits as well..."*
- **NVIDIA 官方（cuBLAS，CUDA 13.0 Update 2，2025-10-24）**：FP32 的 Tensor Core 模拟用的是 **BF16x9**，不是 3xTF32；*"BF16x9 FP32 emulation delivers a **2.4× speedup** for matrix products while maintaining accuracy equivalent to or better than native FP32"*（ecTrans 天气预报）。同一篇还明确写出 **TF32 路线误差过大**：*"The results for TF32 are not present on the velocity plots due to the large error terms... which demonstrates the sensitivity of weather modeling to precision."*
  - 另有 FP64 用 INT8 TC（Ozaki）的路线，靠 "39 mantissa bits"、"55 mantissa bits" 档位调精度。
  - 来源：[NVIDIA Technical Blog, 2025](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas)
- **2×BF16** 只有 ~16 bit 有效尾数，**达不到 fp32**；文献里出现的是 "6×BF16"（APE 方案）这类变体。【注：MixPert LCTES'24 的比较表列出 `CUTLASS 3×TF32 32.0 TFLOPS / APE 6×BF16 35.6 TFLOPS / cuBLAS FP32 17.7 TFLOPS`，但我只拿到搜索摘要、PDF 正文抓取失败，详见 §8】
- **Henry, Tang, Heinecke, ARITH-26 2019**（BF16 做高精度计算的原始文献，被上述多篇引用为 bf16x9 出处）；我**未直接读到原文**，仅经由 [PMC7295351](https://pmc.ncbi.nlm.nih.gov/articles/PMC7295351/) 与 [arXiv 2605.16617](https://arxiv.org/html/2605.16617) 的引用链确认其存在。

### 2.3 对"特征值分解 / 正交性敏感"场景够不够？—— 这是本文最关键的一节

**先算判据的硬预算。** 要 `‖VᵀV−I‖_F ≤ 1e-4`，n=256 时 Frobenius 范数与最大元素满足 `‖E‖_F ≤ n·max|E_ij|`，故**单元素预算 ≈ 1e-4/256 ≈ 3.9e-7 ≈ 3.3 ULP(fp32, u=1.19e-7)**。

**再算各方案的误差量级**（经典 GEMM 后向误差 `‖ΔC‖ ≲ γ_k‖A‖‖B‖`，γ_k ≈ k·u）：

| 方案 | 有效尾数 | u_eff | n=256 累加误差 ~n·u_eff | 对 `‖VᵀV−I‖≤1e-4` |
|---|---|---|---|
| fp32 原生 | 24 bit | 1.19e-7 | **3.0e-5** | ✅ 余量 ~3× |
| 3×TF32 | ~22 bit | ~4.8e-7 | ~1.2e-4 | ⚠️ **贴线/超线** |
| 3×FP16（SGEMM-cube，22 bit） | ~22 bit | ~4.8e-7 | ~1.2e-4 | ⚠️ 同上 |
| BF16x9（24 bit） | ~24 bit | ~1.2e-7 | ~3.0e-5 | ✅ 但见 §3 成本 |
| 2×BF16 | ~16 bit | ~1.5e-5 | ~3.8e-3 | ❌ 差 38× |
| HF32 / 1×TF32 | 11 bit | 4.9e-4 | **~0.12** | ❌ 差 1200× |
| FP16 直算 | 11 bit | 4.9e-4 | ~0.12 | ❌ 差 1200× |

**【估算，基于上表 u_eff 与标准 γ_k 界】** 结论：**只有"原生 fp32"和"BF16x9"有安全余量；3×TF32 / 3×FP16 贴线；HF32/FP16 直算直接判死。**

**还要叠加两层放大（文献支持，非我编造）：**
1. **D&C 是嵌套的**：合并树的 log n ≈ 8 层，V 是逐层左乘出来的；GEMM 误差不是单次，而是逐层累积并被后续正交变换搬运。对 3×TF32 而言，单层 ~1.2e-4 的误差在 8 层后会显著吃掉判据余量。【估算】
2. **3xTF32 有系统偏置**（Ootomo 的核心发现：TC 内部 RZ 累加），偏置型误差在累乘里**不会像随机误差那样 √k 抵消**，只会线性叠加。这是 3xTF32 在正交性场景下比"误差条"更危险的地方。

**旁证：** NVIDIA 自己在天气模式（同样是"长链条迭代 + 敏感放大"的场景）里**直接放弃了 TF32 路线**，只保留 BF16x9 —— [NVIDIA Blog, 2025](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas)。

---

## §3 Q3：昇腾 Cube 单元的特殊约束

### 3.1 Cube 跑 fp32：**910B 是原生支持**（这点很关键，直接决定策略）

- **一手证据**：*"Ascend 910B3: **20 AI cores at 1.8 GHz**, half the L1 capacity per core relative to 910A, doubled main memory, and 1.6 TB/s bandwidth. **Supports native FP32 GEMM with a theoretical peak of 73.73 TFLOPs.** We use CANN SGEMM as an FP32 reference."* —— [SGEMM-cube, arXiv 2507.23387v3, 2025](https://arxiv.org/html/2507.23387v3)
- 同一篇对比：*"Ascend 910A ... 32 AI cores at 1 GHz ... and **no native FP32 matrix units**"*。
- **所以：910B 的 73.7 TFLOPS fp32 是原生 GEMM 峰值，不是模拟出来的。** 这与已知算力表自洽（73.7/9.22 = 8.0×）。
- **HF32（147.5 TFLOPS）= 恰好 2.0× 原生 fp32**，实际语义是"把 fp32 降成 hf32（≈ TF32 类，11 bit 尾数）做矩阵乘"的加速档位，见 3.2。
- 唯一没查实的是：**原生 fp32 Cube 内部是否本身就是"2 次 hf32 累加"实现的**（147.5/73.7 正好 2.00 很可疑）→ 列入 §8。

### 3.2 HF32 是什么、精度如何

- **官方 API 文档原文**（Ascend C `SetHF32`）：*"在纯 Cube 模式（只有矩阵计算）下，设置是否开启 HF32（矩阵乘计算时可采用的数据类型）模式。开启后，在矩阵乘计算时，**float32 数据类型会转换为 hf32 数据类型，可提升计算性能，但同时也会带来精度损失**。"* 参数含 `transMode`（0：就近舍入偶数进位；1：就近舍入远离 0）。**"本接口仅支持在纯 Cube 模式下调用。"**
  - 产品支持：Ascend 950 / **Atlas A3 ✅ / Atlas A2 ✅** / 200I·500 A2 ❌ / 训练系列 ❌。
  - 来源：[Ascend C API · SetHF32, 2026](https://asc.gitcode.com/api/SIMD-API/adv_api/cube_compute/Matmul_Kernel/SetHF32.html)
- **另一官方入口**：ATC 编译选项 `--allow_hf32` —— *"Enables the function of automatically replacing the float32 data type with the HF32 data type. In the current version, this option takes effect **only for Conv and Matmul** operators."*
  - 来源：[hiascend CANN 文档 · --allow_hf32](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/atctool/atlasatcparam_16_0077.html)
- **判定**：HF32 **没有公开的位域定义**（我在 hiascend / asc-devkit / CANN 文档里没找到 1+8+? 的明确说明）→ §8。但从"147.5 = 2× fp32"与"转 hf32 有精度损失"两点可确定：**它是精度换吞吐的档位，不是无损加速**。若按 TF32 同构（1+8+10）理解，误差量级见 §2.3 → 对我们判据直接判死。

### 3.3 MIX 模式：AIC 与 AIV 怎么协同、数据怎么传

- **物理结构**：*"在 Ascend 910B 系列，一个 AI Core 由 1 个 AI Cube (AIC) 核和多个（通常 2 个）AI Vector (AIV) 核组成"* —— [Parallel Scan on Ascend AI Accelerators, arXiv 2505.15112, 2025](https://arxiv.org/html/2505.15112v1)。
- **数据通路**：*"AIC 与 AIV 在物理上分离，通过片内总线通信；它们之间以及 AI Core 之间通过全局显存（Global Memory, GM / HBM）协作。"* —— [HPC101 昇腾算子开发 Lab, 浙大](https://hpc101.zjusct.io/lab/Lab3.5-AscendC-Op)
  → **实操含义：AIC↔AIV 传数据要过 GM（或 L2），不是直接共享 L1/UB。这是 MIX 模式的主要额外开销来源。**
- **谁驱动谁**：*"对于包含矩阵计算和矢量计算的 MIX 编程模式，调用 `Matmul Iterate` 或 `IterateAll` 时，**AIV 发送消息到 AIC 启动 Matmul 计算**。`Iterate` 提供同步/异步两种模式... 同步方式每次调用都会触发一次消息发送"* —— [Ascend C 算子性能优化实用技巧·流水优化, 知乎](https://zhuanlan.zhihu.com/p/715250579)
  → **实操含义：MIX 下 Cube 的每次 Iterate 都是一次 AIV→AIC 消息 + 同步；我们 D&C 合并层有 2^ℓ 个小 GEMM，若每个都走一次同步消息，开销会吃掉 Cube 的收益。**
- **block/subblock 关系**：*"Mix 算子通过函数执行空间限定符指定 AIC 与 AIV 的 block/subblock 关系 ... **AIV 为 block 且 AIC 为 subblock 的配置（即 Vector 核为主、Cube 核为辅的模式）当前不支持**。"* —— [Ascend C 核间同步 overview, 2026](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/inter_core_sync_overview.html)
  → **实操含义：只能"Cube 为主(block) + Vector 为辅(subblock)"，不能反过来。**

### 3.4 AIC 数量：**20**（AIV 40）

- *"在当前案例使用的 AI 处理器上共 **20 个核，每个核中包含 1 个 Cube Core 和 2 个 Vector Core**"*；并明确 *"由于 Matmul API 都是从 Vector 侧发起的，按照 Cube Core 和 Vector Core 的配比 1:2，在 Matmul tiling 计算中需要按照 2 倍的 blockDim 数切分，因此 Tiling 代码中，设置 Tiling API 按照 **40 个核**进行数据切分"*（代码里 `blockDim = 20`）—— [华为云 · 基于Ascend C的Matmul算子性能优化最佳实践, 2024](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html)
- 与 3.3 的两处独立来源一致。**结论：AIC=20，AIV=40，确认你的猜测。**
- **对并行策略的直接含义**：走 Cube 时矩阵内并行最多铺 **20 个 AIC**；走 Vector 时铺 **40 个 AIV**。所以"batch 并行 → 矩阵内并行"改造后，Vector 路线拿 40 核、Cube 路线拿 20 核，**Cube 单核快 8× 但核数只有一半 → 净增益上界 4×**（若非 MIX 混用）。【估算】

### 3.5 Cube 的最小高效矩阵尺寸 / 分块门槛（含对我们 64×64×256 的判断）

**硬约束（Ascend 910A，来自 SGEMM-cube 公式 (10)）：**
```
bm, bk, bn ≡ 0 (mod 16)                 // cube alignment
bm × bk ≤ 64 × 256                      // L0A capacity
bk × bn ≤ 64 × 256                      // L0B capacity
bm × bn × 6 ≤ 248 × 1024                // L0C 与 UB capacity
```
→ [SGEMM-cube, 2025](https://arxiv.org/html/2507.23387v3)

**效率门槛（同一篇）：** 最优 `bm,opt ≈ sqrt(f·L1/(2·N_core))`，910A（32 核）算出 **86 < bm,opt < 90**，取 **bm = 96**；L1 融合效率 f ∈ [0.92, 1.0]，且 `bn/bm` 越大 f 越低。

**每周期算力（官方博客）：** *"在输入为 fp16 类型的情况下，**Cube 执行单元 1 cycle 能算 16×16×16 个数**"*；最优基本块 `[baseM, baseN, baseK] = [128, 256, 64]`，Cube 计算 cycle 数 = (128·64·256)/(16·16·16) = **512 cycles**；而 `[64, 64, 256]` 这种块 *"Cube 计算 cycle 少，计算访存比（即计算量与需要数据量的比值）低"*，是**反面教材**。实测：把基本块从 `[64,64,256]` 换成 `[128,256,64]`，**约 3× 收益**（同一次优化里换分核逻辑 4→20 核拿 ~5×）—— [华为云, 2024](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html)

**判断我们的 64×64×256：**
- 形状**合法**（64、256 都是 16 的倍数；64×256 = L0A/L0B 上限，正好顶格）。✅
- 但**效率位置很差**：官方文档点名的 `[64,64,256]` 正是我们现在的形状，被列为"计算访存比低"的反例。64×64 的输出块只有 4 个 Cube 指令的宽度（16×16 → 64×64 是 4×4 阵列），**一个 64×64×256 的 GEMM = 256 cycles 的 math**，却要先把 A(64×256) + B(64×256) = 128 KB 搬进 L1/L0。以 910B3 的 1.6 TB/s 与 20 核计，单核带宽约 80 GB/s → 128 KB ≈ **1.6 µs 搬运** vs 256 cycles @1.8 GHz = **0.14 µs 计算**。**MTE2 是计算的 ~11 倍。【估算，用 910B3 公开频率/带宽 + 文档给出的 cycle 模型】** ⇒ **64×64×256 的块在 Cube 上是"搬运受限"，拿不到 8×。**

---

## §4 Q4：小尺寸 GEMM 上 Cube 值不值？

### 4.1 最硬的一组实测数字：rank-k 更新随 k 崩塌

cuBLAS `Dsyr2k` 在 **H100** 上的实测 TFLOPS（[2410.02170 Table 1, 2024](https://arxiv.org/html/2410.02170v1)）：

| k | n=4096 | n=8192 | n=16384 | n=32768 |
|---|---|---|---|---|
| **16** | **0.09** | **0.43** | **1.60** | **3.58** |
| 32 | 0.18 | 0.86 | 3.20 | 7.02 |
| 64 | 0.38 | 1.71 | 6.19 | 12.78 |
| 128 | 0.76 | 3.39 | 11.47 | 21.05 |
| 256 | 1.42 | 6.41 | 18.83 | 30.13 |
| 512 | 2.29 | 11.57 | 27.58 | 38.31 |
| 1024 | 5.77 | 18.91 | 35.23 | 42.86 |
| 2048 | 8.54 | 27.21 | 40.82 | 45.36 |
| 4096 | 13.72 | 34.59 | 43.65 | **45.54** |

**读法（这是本文最该记住的一张表）：**
- 即便 n=32768（巨大），**k=16 的更新只有 3.58 TFLOPS，是大 k 时 45.54 的 7.9%**。
- n=4096 + k=16 只有 **0.09 / 13.72 = 0.66%**。
- **D&C 合并层底部的块正是 k=16 量级**（2^ℓ 个 16×16 的秩-16 更新）→ 落在这张表最惨的左下角。**"16×16 的 GEMM 在 tensor core 上没有优势"不是猜测，是被硬数据支持的结论。**

### 4.2 为什么：门槛在哪里

1. **对齐悬崖**：Cube/Tensor Core 的 MMA 原语是 16×16×16（昇腾）/ 16×8×16（NVIDIA）。M、N、K 非 16 倍数就浪费；`bm,bk,bn ≡ 0 (mod 16)` 是硬约束（§3.5）。
2. **固定开销 ≫ 计算**：一个 16×16×16 GEMM = **1 个 cube cycle**；但要走 GM→L1（MTE2）→L0A/L0B（MTE1）→ L0C→UB→GM（fixpipe）整条链，量级是**数百 cycle**。**算/搬比 ≈ 1/100 以上。【估算】**
3. **cuBLAS 自己承认**：FP32 模拟的热力图显示收益只在 moderate/large shape 上，*"cuBLAS heuristics **avoiding penalties on small problems by selecting native algorithms**"* —— [NVIDIA Blog, 2025](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas)。**连 NVIDIA 都在小问题上主动退回原生路径。**
4. **batched GEMM 的既有结论**：把许多小 GEMM 合成 strided-batched 能摊薄 launch/搬运开销（[NVIDIA Blog · cuBLAS Strided Batched, 2015](https://developer.nvidia.com/blog/cublas-strided-batched-matrix-multiply)），但**摊薄的是 launch，不是搬运**；小矩阵本身 arithmetic intensity 低，仍 memory-bound。

### 4.3 对我们的具体含义

- **16×16 / 32×32 的 GEMM 单独扔给 Cube：不值。** 应把它们**聚成一个大块对角乘法**（一次 `Iterate`，M/N 至少 128/256，K 至少 64），否则每块的固定开销就能吃掉全部收益。
- D&C 合并层天然支持这种聚合：第 ℓ 层是 `2^ℓ` 个同形块。**ℓ 小（顶层）时块大，直接上 Cube 合适；ℓ 大（底层）时必须把 2^ℓ 个小块打包成一批。** 这是能否拿到收益的**唯一技术路径**。
- 另一个硬约束：**MIX 下每次 `Iterate` 都是一次 AIV→AIC 消息 + 同步**（§3.3）。若按"每层一次聚合 GEMM"设计，消息数 = log n ≈ 8 次，可接受；若按"每个块一次"，消息数 = 2^ℓ 累计 ~2n 次，**必然被打爆**。【估算】

---

## §5 Q5：若不换 Cube，向量单元上还有什么办法

### 5.1 文献结论：没有 tensor core 的向量机上，GEMM 可以跑到峰值的 ~90%

- **ulmBLAS 的实测基准**：*"Large matrices (n ≥ 1000, 61 sizes): ulmBLAS with OpenBLAS's kernel reaches 92.0 to 96.7 GFLOP/s (**up to 92% of the FMA peak**) ... 0.971 of OpenBLAS, 0.989 of oneMKL, 0.995 of Eigen, 1.17 times BLIS."* —— [ulmBLAS PERFORMANCE.md, GitHub](https://github.com/michael-lehn/ulmBLAS/blob/master/PERFORMANCE.md)
- **教科书级结论**：*"the Level 2 BLAS routines such as gemv are memory bound and very low compared to the Level 3 BLAS routines which **can achieve close to the machine's peak performance**"* —— [Ignorance is BLISs](https://sevag.xyz/blog/bliss)
- **结论：在纯 SIMD/向量机器上，只要分块（Goto/BLIS 式 packing + microkernel）做对，大块 GEMM 达到 85~92% FMA 峰值是被反复验证的。** 也就是说，**9.22 TFLOPS 的 Vector 上限并不是"只能到 30%"，而是"取决于分块和搬运重叠"。**

### 5.2 但"92% 峰值"的前提在我们这里不成立

- 92% 的前提是 **n ≥ 1000、各行/列连续、无双缓冲冲突**。我们 n=256、`2^ℓ` 个小块、每块还要 GM 往返 → 落在 §4.1 表格的左下角，**用 Vector 也躲不开"小块 + 搬运"这一关**。
- 所以 **Q5 的真正价值不是"不换 Cube"，而是："在换 Cube 之前，先把 GEMM 的搬运/分块问题解决——因为搬运是 Cube 和 Vector 共同的瓶颈。"**
- 昇腾侧的对应手段（官方最佳实践，[华为云, 2024](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html)）：
  - **分核逻辑**：`blockDim` 从 4 提到 20 → 实测 **12045 µs → 2532 µs，约 5×**（正好是 20/4，说明当时是**纯核数不足**）。
  - **基本块**：`[64,64,256]` → `[128,256,64]` → **约 3×**。
  - **大包搬运（depthA1/depthB1）**：MTE2 从 808 µs → 591 µs，带宽 3406 GB/s，MTE2 利用率 +36%，`aic_mac_ratio` 达 **80%+**。
  - **这三条对我们的价值远超 Cube**：我们现在的病根正是"只用 4 核"（对应第 1 条 5×）和"64×64×256 小块"（对应第 2 条 3×）。**两项相乘 ~15×，远大于 Cube 的 8× 且与 Cube 可叠加。**

---

## §6 对照表：哪些计算能上 Cube / 不能上 / 精度风险

| D&C 计算阶段 | 形状量级 | 能否上 Cube | 预期效率 | 精度风险 | 依据 |
|---|---|---|---|---|---|
| **顶层合并 GEMM**（ℓ=0，2 个 n/2 块） | 256×256×256 级 | ✅ **最该上的** | 高（唯一接近大块形状的） | 低（若用原生 fp32） | §1.1(a) WY 思路即此类优化 |
| **中层合并 GEMM**（ℓ=1..3，4~8 块 64~128） | 128/64 方阵 | ✅ 可用，需按层聚合 | 中 | 低 | §4.1 k=128/256 → 21/30 TFLOPS |
| **底层合并 GEMM**（ℓ≥4，2^ℓ 个 16×16） | 16×16~32×32 | ⚠️ **单独上=灾难**，必须打包成大块对角 | 极低（0.7%~8%） | 低 | §4.1 表格左下角 |
| **V 的累乘 / Q 的正交化** | n×n×n | ✅（但精度敏感） | 高 | **🔴 高**：直接决定 `‖VᵀV−I‖` | §2.3 |
| **三对角化（Householder/WY 块更新）** | n×n×b | ✅ | 中（b 大才好） | 中 | §1.1(a)(b) |
| **secular equation 求根** | O(n²) 标量 | ❌ | — | — | §1.3 |
| **deflation / 分治递归控制流** | 标量 | ❌ | — | — | §1.3 |
| **三对角 QR / MRRR 迭代** | O(n²) 向量 | ❌（Cube） | — | — | §1.3 |
| **小规模 Givens 旋转 / 排序** | O(n²) | ❌ | — | — | — |
| **最终残差修正 `A−VΛVᵀ`** | n×n×n | ✅（可 HF32） | 高 | 无（只做校验） | — |

**精度风险分级：**

| 方案 | 有效尾数 | 相对 fp32 的误差倍数 | 能否满足 `‖VᵀV−I‖≤1e-4`（n=256） | 昇腾上是否划算 |
|---|---|---|---|---|
| 原生 fp32 Cube | 24 bit | 1× | ✅ 余量 ~3× | ✅ **首选**（73.7 TFLOPS） |
| BF16x9 | 24 bit | ~1× | ✅ | ❌ 9 项 → 294.9/9 = 32.8，**比原生 fp32 慢 2.2×** |
| 3×FP16（SGEMM-cube） | 22 bit | ~4× | ⚠️ 贴线 | ❌ 98.3 理论 / ~75.7 实测 ≈ 原生 fp32，无收益 |
| 3×HF32 | ~22 bit | ~4× | ⚠️ 贴线 | ❌ 147.5/3 = 49.2，**比原生 fp32 慢** |
| 3×TF32 | 22 bit | ~4× | ⚠️ 贴线 | N/A（910B 无 TF32 档） |
| 2×BF16 | ~16 bit | ~125× | ❌ | ❌ |
| HF32（1×） | ~11 bit | ~4000× | ❌ 差 1200× | ⚠️ 只能用在不影响正交性的地方 |
| FP16 直算 | 11 bit | ~4000× | ❌ | ❌ |

> 表中"误差倍数"= u_eff/u_fp32 = 2^(24−有效尾数)。**核心洞察：910B 有原生 fp32 Cube，所有"低精度模拟 fp32"的方案在 910B 上要么打平、要么更慢**——因为 910B 的 fp16/fp32 比是 294.9/73.7 = 4.0，而 3 项模拟至少要 3 倍，`4/3 = 1.33×` 的理论上限，再乘 77% 的实际效率 = **1.03×**，即 **打平**。【估算，基于 §3.1 + SGEMM-cube 的 77%】

---

## §7 精度与加速的取舍建议

### 7.1 结论先行

1. **GEMM 精度：在 910B 上用原生 fp32 Cube，不要用 3xTF32 / HF32 / FP16 模拟。**
   理由不是"精度不够就不能用"，而是**在 910B 上这些方案根本不快**：294.9/3 = 98.3 理论、×0.77 = 75.7 ≈ 原生 73.7；HF32 只能 1 次，误差 0.12 直接判死。**收益为 0，风险为正 → 不选。**

2. **3xTF32 撑不撑得住 `‖VᵀV−I‖≤1e-4`？—— 单次 GEMM 勉强，D&C 嵌套下不敢赌。**
   - 预算：单元素 3.9e-7（= 3.3 ULP）。
   - 3xTF32 的 u_eff ≈ 4.8e-7，n=256 累加界 n·u_eff ≈ **1.2e-4 > 1e-4**。
   - 再加 Ootomo 指出的 **TC 内部 RZ 累加的系统偏置**（不会随层数 √ 抵消，只线性叠加），以及 D&C 的 log n ≈ 8 层嵌套左乘。
   - **判定：不是"够不够"的问题，是"贴线 + 无余量 + 有偏置"，工程上不可接受。**

3. **正确的省钱姿势：把精度省在"不影响正交性"的地方，把正交性交给最后一步修正。**
   - **只在 `A−VΛVᵀ` 残差评估、收敛判据、排序、打印这些地方用低精度**；这些地方错了不影响判据达成。
   - **V 的每一次累乘都用原生 fp32 Cube。**
   - **兜底：末尾加 1 步 Newton–Schulz 迭代 `V ← V(3I − VᵀV)/2` 或 Cholesky-QR 重正交化。** 成本 = 2~3 个 n×n×n GEMM = 2×16.8 MFLOP ≈ 34 MFLOP；在 73.7 TFLOPS 的原生 fp32 Cube 上理论 **< 1 µs**（n=256）。**这是极便宜的保险，比为了 22bit→24bit 去砍 Cube 吞吐划算得多。**【估算】
   - 同理 `‖A−VΛVᵀ‖` 也可用一次残差修正（Rayleigh quotient 一步）拉回。

4. **【关键提醒】Cube 不是 183× 差距的主因。**
   - 现状 193 ms / batch=4 = **48 ms/矩阵**；tbest 1047 µs / batch=4 = **262 µs/矩阵** → 差 **183×**。
   - 若 D&C GEMM 总量按"顶层 α²n³ = 15.6 MFLOP、总量数倍于此"估，262 µs 对应 **≤0.5 TFLOPS = Vector 峰值 9.22 的 5%**。【估算】**连 tbest 都只在 1~5% 峰值上跑** —— 说明赛场上的胜负手是**小 GEMM 的开销与串行度**，不是乘加吞吐。
   - Amdahl：GEMM 占 86% 时间时，GEMM 提速 8× → 总 **4.05×**；提速 2.5× → 总 **2.32×**。**单靠 Cube 无法把 48 ms 拉到 262 µs（还差 40× 以上）。**
   - **优先级建议：① 并行维度从 batch 改成矩阵内（4 核 → 20 AIC / 40 AIV）；② 基本块 `[64,64,256]` → `[128,256,64]` + 大包搬运；③ 底层 2^ℓ 个小 GEMM 聚合成一次大块对角 GEMM；④ 最后才考虑 Cube。**

### 7.2 若一定要在 Cube 上做，落地顺序（按性价比排序）

| 序 | 动作 | 预期收益 | 证据 |
|---|---|---|---|
| 1 | 分核从 batch 并行改矩阵内并行（4→20 AIC） | **~5×**（核数线性） | [华为云 2024](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html) 实测 12045→2532 µs |
| 2 | 基本块 `[64,64,256]`→`[128,256,64]` | **~3×** | 同上 |
| 3 | 底层小 GEMM 聚合成大块对角，一次 `Iterate` | 从 0.7%~8% 提到可用区间 | [2410.02170 Table 1](https://arxiv.org/html/2410.02170v1) |
| 4 | 双缓冲/大包搬运算子重叠（MTE2 vs Cube） | MTE2 +36%，`aic_mac_ratio` 80%+ | [华为云 2024](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html)、[2507.23387](https://arxiv.org/html/2507.23387v3) |
| 5 | 精度：保持原生 fp32（**不启用 HF32**） | 0 风险 | §3.1、§6 |
| 6 | 末尾加 1 步 Newton–Schulz 重正交化兜底 | 把 `‖VᵀV−I‖` 拉回安全区 | 【估算】 |

**绝对不要做的：**
- ❌ 打开 `SetHF32(true)` 跑 V 的累乘（误差 0.12 vs 判据 1e-4）。
- ❌ 在底层 16×16 上逐块调用 Matmul（每块一次 AIV→AIC 消息 + 同步）。
- ❌ 指望"3xTF32 在 910B 上能比原生 fp32 快"（理论 1.03×，工程上必然更慢）。

---

## §8 未证实 / 查不到清单

1. **"TCF"（Tensor Core Factorization）作为专有名词的具体论文——未找到。** 我按 `TCF tensor core factorization eigenvalue`、`"TCF" tensor core factorization` 多次检索，返回的都是无关结果（LAPACK 教程、QR 教材、TCF 法语考试）。**我不编造这篇论文。** 结论：这个缩写可能来自某篇论文的内部命名（最接近的是 PPoPP'23 的 WY-on-Tensor-Core），但不能作为引用依据。
2. **PPoPP'23 那篇的正文没读到。** `dl.acm.org` 的摘要页与 PDF 都被 Cloudflare 挑战页拦截；我只能引用官方 conference 摘要页上的数字（3.7× SBR / 2.3× EVD）。**其"用了几项模拟、精度多少、在什么 GPU 上"均未证实。**
3. **HF32 的位域定义查不到。** 华为官方文档只说"float32 转换为 hf32、提升性能但损失精度"，没有给出 1+E+M 的确切位宽。147.5 = 2× 73.7 暗示它是与 TF32 同构（1+8+10）的 2× 档位，但这是我的**推断**。
4. **Atlas A2 的 Cube 原生 fp32 是否是"内部 2× hf32 拼出来的"——未证实。** 数值巧合（147.5/73.7 = 2.00）很可疑，但没有文档支持，也不敢断言。
5. **MixPert (LCTES'24) 的正文没读到。** PDF 抓取两次（一次返回空、一次超时）。其比较表 `CUTLASS 3×TF32 32.0 / APE 6×BF16 35.6 / cuBLAS FP32 17.7 TFLOPS` 只来自搜索摘要，**单位和硬件未核实**，故只在正文里以"另有此表"提了一句，未用于任何结论。
6. **Henry et al., ARITH-26 2019（bf16x9 原始文献）未直接阅读**，仅通过 PMC7295351 与 arXiv 2605.16617 的引用链确认存在。
7. **没有找到任何"昇腾上 eigh 的 GEMM 下沉 Cube 并端到端实测"的论文或技术报告。** 这是本报告最大的空白：§1 的所有加速比都来自 NVIDIA，§3 的所有 Cube 特性都来自 GEMM/Attention 类算子，**两者之间没有任何一篇把它们接起来**。
8. **没有找到"n ≤ 256 的对称 eigh 在 Cube 上实测"的数据。** §4.1 的表格是 H100 的 `Dsyr2k`，n 从 4096 起；我们 n=256 属于外推区。
9. **"我们 48 ms/矩阵 对应 0.3~0.5 TFLOPS" 是我用已知 flop 公式做的估算**，前提是 D&C GEMM 总量为顶层 α²n³ 的 2~4 倍。若实际 GEMM 总量更大（如含 V 累乘的全量 n³/矩阵），这个数字会翻几倍，但**不会改变"远低于峰值"的结论**。
10. **910B3 单核 MTE2 带宽（我按 1.6 TB/s ÷ 20 核 ≈ 80 GB/s 推算）是估算**，实际单核可用带宽受 L2/总线竞争影响，可能更低 → §3.5 的"搬运是计算的 11 倍"可能还是偏乐观。

---

## 附：本报告引用的全部一手来源

| # | 来源 | 年份 | URL |
|---|---|---|---|
| 1 | Ootomo & Yokota, *Recovering single precision accuracy from Tensor Cores...* (IJHPCA) | 2022 / v3 2023 | https://arxiv.org/abs/2203.03341 · https://arxiv.org/html/2203.03341v3 |
| 2 | NVIDIA/cutlass Discussion #361, "3xTF32: FP32 accuracy with 2x Performance" | 2021 | https://github.com/NVIDIA/cutlass/discussions/361 |
| 3 | NVIDIA Technical Blog, *Unlocking Tensor Core Performance with Floating Point Emulation in cuBLAS* | 2025 | https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas |
| 4 | Xue et al., *SGEMM-cube: Emulating FP32 GEMM on Ascend NPUs using FP16 Cube Units* (arXiv 2507.23387) | 2025 | https://arxiv.org/html/2507.23387v3 |
| 5 | Zhang, Shah, Ootomo, Yokota, Wu, *Fast Symmetric EVD via WY Representation on Tensor Core* (PPoPP'23) | 2023 | https://ppopp23.sigplan.org/details/PPoPP-2023-papers/23/ · DOI [10.1145/3572848.3577516](https://dl.acm.org/doi/10.1145/3572848.3577516) |
| 6 | *Extracting the Potential of Emerging Hardware Accelerators for Symmetric EVD* (arXiv 2410.02170) | 2024 | https://arxiv.org/html/2410.02170v1 |
| 7 | Mukunoki, Ozaki, Ogita, Imamura, *DGEMM Using Tensor Cores, and Its Accurate and Reproducible Versions* (Springer LNCS 12151) | 2020 | https://pmc.ncbi.nlm.nih.gov/articles/PMC7295351/ |
| 8 | *Exceeding the Numerical and Performance Characteristics of IEEE-754 SGEMM with BFloat16 Tensor Cores* (arXiv 2605.16617) | 2026 | https://arxiv.org/html/2605.16617 |
| 9 | 华为云开发者联盟, *基于 Ascend C 的 Matmul 算子性能优化最佳实践* | 2024 | https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html · [博客园镜像](https://www.cnblogs.com/huaweiyun/p/18469484.html) |
| 10 | Ascend C API 文档 · `SetHF32`（asc-devkit master 自动生成） | 2026 | https://asc.gitcode.com/api/SIMD-API/adv_api/cube_compute/Matmul_Kernel/SetHF32.html |
| 11 | Ascend C API 文档 · 核间同步 overview（Mix 算子 block/subblock） | 2026 | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/inter_core_sync_overview.html |
| 12 | hiascend CANN 文档 · ATC `--allow_hf32` | — | https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/atctool/atlasatcparam_16_0077.html |
| 13 | *Parallel Scan on Ascend AI Accelerators* (arXiv 2505.15112) | 2025 | https://arxiv.org/html/2505.15112v1 |
| 14 | 浙江大学 HPC101, *Lab 3.5：昇腾算子开发与优化* | — | https://hpc101.zjusct.io/lab/Lab3.5-AscendC-Op |
| 15 | 知乎, *Ascend C 算子性能优化实用技巧 01 —— 流水优化*（AIV→AIC 消息机制） | — | https://zhuanlan.zhihu.com/p/715250579 |
| 16 | ulmBLAS, `PERFORMANCE.md`（SIMD GEMM 达 FMA 峰值 92%） | — | https://github.com/michael-lehn/ulmBLAS/blob/master/PERFORMANCE.md |
| 17 | NVIDIA Blog, *cuBLAS Strided Batched Matrix Multiply* | 2015 | https://developer.nvidia.com/blog/cublas-strided-batched-matrix-multiply |
| 18 | *Adaptive Matrix Multiplication for Dynamic Shapes on Ascend NPUs* (arXiv 2608.10803) | 2026 | https://arxiv.org/html/2608.10803v1 |
