# W571 低精度（bf16/fp16/HF32）能否为 256 阶对称特征分解换来速度？——1e-4 判据下的可行性结论

> **结论（5 行内）**
> 1. **不能靠降精度买到有意义的加速。** 910B 官方算力 fp16:fp32 = 3.8:1（313/82 TFLOPS），HF32 只有 2:1；而单通 fp16/bf16/HF32 做 rank-2k 尾部更新会带来 1.4e-3 ~ 2.2e-2 的后向误差，**超 1e-4 判据 14~220 倍**，不可用。
> 2. **能把精度补回来的手段（fp16 三通 / HF32 双通 / fp32 精化）都会把加速比吃掉**：三通 fp16 在 A2 上的理论上限只有 1.27×，实测（910A，77% 效率）≈ 1.0×，等于白做；HF32 三通比原生 fp32 还慢 1.5×。
> 3. **真正的大头不在精度上，在"把 GEMM 从 AIV 搬到 cube"**：AIV 向量峰值约 9.2 TFLOP/s（40 AIV × 64 lane × 1.8 GHz，FMA 记 2 flops），cube fp32 峰值 82 TFLOP/s，**相差约 9×**，且**零精度风险**。当前 4×256 阶 189 ms、参考最好 1096 µs 分别只跑到 fp32 cube 峰值的 0.0015% 和 0.25%——离峰值差 2~4 个数量级时，3.8× 的精度折扣毫无意义。
> 4. **唯一值得保留的低精度用法**：数据搬运/存储用 fp16 减半带宽（配 fp32 残差），以及"低精度主路径 + 1~2 步 fp32 精化"（Ogita–Aishima，二次收敛，精化开销在 n=256 时 <1% 运行时间）——但精化从 1e-3 级起点能否收敛**尚无论文实测**，属【未证实】，必须先测。
> 5. **优先级：算法重构（WY/两阶段/避免 tall-skinny，文献 2.3~4.1×，全 fp32）≫ GEMM 上 cube（~9×，零风险）≫ fp32 精化兜底 ≫ 低精度（净收益 0~1.3×，且破坏判据）**。

---

## 0. 判据、单位舍入与本文档的标注约定

三个验收判据（本题给定）：

- `|Δλ| ≤ 1e-4 + 1e-4·|λ|`
- `‖VᵀV − I‖_F ≤ 1e-4`
- `‖A − VΛVᵀ‖_F ≤ 1e-4·‖A‖_F`

后两条是**后向误差 / 正交性**判据，第一条是**前向误差**判据。它们决定了本文档最核心的一条硬约束：

> **判据 ε_tol = 1e-4，工作精度的单位舍入 u 必须 ≤ ε_tol / 10 = 1e-5，才能留出 10× 安全余量。**

| 精度 | 位宽（1+exp+mantissa） | u = 2^-p | 是否满足 u ≤ 1e-5 |
|---|---|---|---|
| fp32 | 1+8+23（含隐含位 24） | 5.96e-8 | ✅ 余量 168× |
| **HF32（A2）** | 1+8+11（官方图示） | 2.44e-4 ~ 4.88e-4【推断】 | ❌ 差 24~49× |
| fp16 | 1+5+10（含隐含位 11） | 4.883e-4 | ❌ 差 49× |
| bf16 | 1+8+7（含隐含位 8） | 3.906e-3 | ❌ 差 390× |
| fp16 三通（EC） | 有效尾数 22.75 bit | ≈1.4e-7 | ✅（见 §3） |

- fp16/fp32 的 u 值有论文明确给出：Yang–Fox–Sanders, *Rounding Error Analysis of Mixed Precision Block Householder QR Algorithms*, arXiv:1912.06217（"fp16 u = 4.883e-04, fp32 u = 5.960e-08"）。
- HF32 的 11 bit 尾数来自 CANN 官方图（见 §2）；"11 位是存储位还是含隐含位"官方未明写，故 u 给出区间并标【推断】。
- 标注约定：**事实**必须带 URL 或文献；**「【推断】」**= 由事实推算、无直接来源；**「【未证实】」**= 找不到可靠来源，不能当结论用。

---

## 1. 910B 的算力底牌：fp32 / fp16 / bf16 / HF32 各有多少

### 1.1 事实（带来源）

**（a）官方单卡算力（关键数据，此前一直缺的官方源已找到）**

华为《Atlas 800T A2 训练服务器 用户指南》**文档版本 20（2025-11-17）表 3-1「AI 处理器技术规格」**原文：

> AI 算力a — 单个 AI 处理器支持如下规格：
> ● **313TFLOPS@FP16 / 376TFLOPS@FP16**
> ● **82TFLOPS@FP32 / 99TFLOPS@FP32**
> ● **626TOPS@INT8 / 752TOPS@INT8**
> 说明：硬件设备配置的 AI 处理器支持选配以上规格中的一种…
> a：**稳定提供的峰值稠密算力。支持 INT8、FP16、FP32 精度。**
>
> 片上内存：容量为 64GB；带宽为 1600GBps。最大功耗 400W。

- 官方文档号 EDOC1100317202：<https://support.huawei.com/enterprise/zh/doc/EDOC1100317202>
- 本次提取所用 PDF 副本（同版本文档，公开镜像）：<https://serverflow.ru/upload/iblock/3bf/q2u89s80gevj3m17qvilz9qxunjf4x9e/%D0%A0%D1%83%D0%BA%D0%BE%D0%B2%D0%BE%D0%B4%D1%81%D1%82%D0%B2%D0%BE%20%D0%BF%D0%BE%D0%BB%D1%8C%D0%B7%D0%BE%D0%B2%D0%B0%D1%82%D0%B5%D0%BB%D1%8F%20Huawei%20Atlas%20800T%20A2.pdf>
- 整机（8 卡）同样给出：2.504PFLOPS@FP16 / 3.008PFLOPS@FP16；0.656PFLOPS@FP32 / 0.792PFLOPS@FP32（表 3-2）。

由此得到本题最关键的一组比值（**官方数字直接相除，非推断**）：

| 比值 | 值 | 含义 |
|---|---|---|
| fp16 / fp32 | 313/82 = **3.82×**（376/99 = 3.80×） | fp16 只比 fp32 快 3.8 倍，不是"数量级" |
| int8 / fp32 | 626/82 = **7.6×** | |
| HF32 / fp32 | **2×**（见 §2） | |
| **fp16 / HF32** | 313/164 = **1.9×** | 即 HF32 只有 fp16 的一半速度 |

> 注：官方表**只列 INT8/FP16/FP32，未列 BF16**。而 Ascend C `Mmad` 官方数据类型表明确列出 `bfloat16×bfloat16→float` 在 **Atlas A2 系列产品**上"支持"。故 bf16 在 A2 cube 上可用，但其峰值算力官方未单列，本文按"与 fp16 同速率"处理并标【推断】。

**（b）架构规格（A2 = NPU 架构版本 2201）**

CANN Ascend C 官方文档「架构规格 / NPU架构版本2201」：

- AI Core 分为 AIC（矩阵）与 AIV（向量）两个独立核，**AIC:AIV 配比 = 1:2**；每个核有独立 Scalar 单元。
- 存储：UB 192KB、L1 512KB、L0A 64KB、L0B 64KB、L0C 128KB、BiasTable 1KB、Fixpipe 2KB。
- 搬运带宽：L1→L0A 走 PIPE_MTE1 **256 Bytes/cycle**，L1→L0B **128 Bytes/cycle**。
- 来源：<https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>

**（c）向量指令的数据宽度（回答"AIV 到底多少 lane"）**

CANN Ascend C 官方文档「SIMD 计算说明 / 高维切分」原文：

> Vector 计算单元**每个迭代会从 UB 中取出 8 个 DataBlock（每个 DataBlock 32Byte）**进行计算…
> 假设 repeatTime 设置为 2，矢量计算单元会进行 2 个迭代的计算，可计算出 2\*8\*32Byte = 512Byte 的结果。**如果数据类型为 half，则计算了 256 个元素。** 由于硬件限制，repeatTime 不能超过 255。

- 来源：<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/high_dim_split.html>

⇒ **一条向量指令的一个迭代 = 256 Byte**，等价于 64 个 fp32 / **128 个 fp16** / 256 个 int8 元素。

**（d）我方实测（本项目既有数据）**

AIV 实测 **17.7 ns/指令、64 fp32 lane/cycle**。这与官方"每迭代 256 B = 64 个 fp32"完全吻合，说明 A2 的向量单元**每周期发射 1 个 256B 迭代**。

**（e）cube 侧 fp32 的另一条独立佐证**

SGEMM-on-cube 论文（arXiv:2507.23387v3）给出 910B3 硬件参数：20 个 AI core @1.8 GHz，**原生 FP32 GEMM 理论峰值 73.73 TFLOPs**；910A fp16 峰值 256 TFLOPS；其 3-pass fp16 仿真在 910A 上实测 **65.3 TFLOPS（= FP32 等效峰值的 77%）**，分块 `b_m=96`。
（73.73 与官方 82 的差异来自频率/口径，量级一致，两者互为佐证。）

### 1.2 对 1e-4 容差的含义

1. **加速比的"天花板"只有 3.8×。** 无论怎么写，把 fp32 换成 fp16 最多拿 3.82×；换成 HF32 只有 2×；bf16 不会比 fp16 更快（同速率【推断】）。这意味着：**任何"降精度"方案的天花板是 3.8×，而任何"补精度"手段（三通 = ÷3、双通 = ÷2）会把天花板打回 1.0~1.9×。**
2. **AIV 与 cube 之间有约 9× 的鸿沟，而且不花精度代价。** 按 20 AIC / 40 AIV（官方 1:2 配比）、每 AIV 64 fp32 lane @1.8 GHz 估算：若按 FMA 记 2 flops，AIV 向量峰值 ≈ 40×64×2×1.8e9 = **9.2 TFLOP/s**（若该 64 lane/cycle 只是 vadd/vmul 的 1 flop/lane 速率，则为 4.6 TFLOP/s）；cube fp32 官方 **82 TFLOP/s** ⇒ 比值 **8.9×（保守下限 4.5×）**【推断，口径依赖"flops 计数约定"，已在此显式说明】。
3. **当前实现离峰值有多远**：4 个 256 阶矩阵的完整特征分解（三对角化 4/3·n³ + 反变换 2n³ ≈ 56 MFLOP/矩阵，合计 ≈224 MFLOP）
   - 现状 189 ms ⇒ 1.2 GFLOP/s ⇒ **fp32 cube 峰值的 0.0015%**，AIV 峰值（9.2 TFLOPS）的 0.013%
   - 参考最好 1096 µs ⇒ 204 GFLOP/s ⇒ **fp32 cube 峰值的 0.25%**，AIV 峰值的 2.2%
   - 理论下限（全 fp32 cube）：224 MFLOP / 82 TFLOPS = **2.7 µs**
   ⇒ 我们和峰值差 **400 倍**。在这个前提下讨论 3.8× 的精度折扣，是在优化一个比主要矛盾小两个数量级的项。

### 1.3 动作项

- **A1（最高优先级，零精度风险）**：统计当前实现里有多少 FLOP 跑在 AIV、多少跑在 cube。若 GEMM 类（三对角化尾块更新、反变换 Q·Z）仍在 AIV 上，先把它们搬到 cube fp32——这是唯一能拿到 ~9× 且**完全不动精度**的动作。
- **A2**：把 §1.1(a) 的官方算力表写入性能模型（82/313/626 TFLOPS、1600 GB/s、400W），作为所有加速比估算的分母，禁止再用博客/聚合站的数字。
- **A3**：确认 A2 上 bf16 的实际 Mmad 吞吐（官方算力表未列 BF16，只有"数据类型支持"）。若 bf16 与 fp16 同速率，则 bf16 相对 fp16 **永远只有劣势**（同样速度、精度差 8 倍），可直接从候选方案中删除。
- **A4**：实测"单条向量指令 = 256B"是否对 fp16 也成立（即 fp16 是否真能到 128 lane/cycle）。若成立，fp16 向量化在**非 GEMM 部分**（标量化的 Givens、Householder 向量运算）有 2× 空间，且这部分与 §3 的精度结论无关（可配合精化）。

---

## 2. HF32：CANN 里的"半个 fp16 速度、fp16 精度"

### 2.1 事实（带来源）

**（a）官方规格**——CANN Ascend C 文档「Mmad 计算关键特性 / HF32」：

- 支持范围：**Atlas A2 系列产品、Atlas A3 系列产品**（Atlas 训练系列产品**不支持**）。
- 作用：对 `Mmad` 的 `f32f32`（fp32 输入）通路，**开启 HF32 后吞吐翻倍**（Ascend 950PR/DT 上为 8 倍）。
- 输出仍为 fp32；输入按 **1 符号 + 8 指数 + 11 尾数**（A2/A3）截断参与乘加（950 为 10 位尾数）。
- 舍入可配：`SetHF32Mode`（`NEAREST_AWAY` / `NEAREST_EVEN`）、`SetHF32TransMode`；A2 在 `SetHF32TransMode` 支持表中为"支持"。
- 来源：<https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_key_features/HF32.html>

**（b）HF32 在生产代码里真的在用**——CANN `ops-nn` 仓库 `matmul/common/cmct/utils/common_utils.h` 中的 `SetHf32Mode(bool, int32_t)`，内部调用 `AscendC::SetHF32Mode` / `AscendC::SetHF32TransMode`。说明这不是纸面特性，而是 matmul 算子的量产开关。

**（c）精度含义（推算）**

- 11 位尾数 ⇒ 若为存储位（含隐含位 12 位），u ≈ 2^-12 = **2.44e-4**；若 11 位已含隐含位，u ≈ 2^-11 = **4.88e-4**。【推断】
- 无论取哪个，HF32 的精度等级 **与 fp16（4.88e-4）同级**，只比 fp16 略好、比 bf16 好 8~16 倍，**远不到 fp32（5.96e-8）**。
- 单通 GEMM 相对误差（k 为内维）：最坏 `γ_k ≈ k·u`，统计 `≈ √k·u`。以尾块更新 k=2b=32 为例：`32×2.44e-4 = 7.8e-3`（最坏）、`√32×2.44e-4 = 1.4e-3`（统计）。

**（d）与 fp16 的三通方案对比（同一个"补精度"思路）**

Ootomo & Yokota（arXiv:2203.03341v3）给出把 fp32 输入拆成 `v_F16 + Δv_F16` 两片、用 **3 次 fp16 GEMM + fp32 累加**恢复单精度的完整分析：

- 拆分后**有效尾数期望 22.75 bit**（fp32 为 23 bit 尾数）⇒ 精度可"与 FP32 SIMT 完全一致"。
- **关键坑**：精度损失的主因不是尾数丢失，而是 **Tensor Core 累加器内部用 RZ（向零舍入）**。把对 C 的累加搬到 TC 之外用 fp32（RN）做，精度立刻恢复到 fp32 水平。
- 性能：A100 上 fp16 三通 **51 TFLOP/s**（受限指数范围）、TF32 **33 TFLOP/s**，均超过 fp32 SIMT 峰值 19.5 TFLOP/s（>2×）。
- 同一结论被 Leng 等（IEEE TPDS 36(3), 2025, "High Performance Householder QR Factorization on Emerging GPU Architectures Using Tensor Cores"）复述并用于 QR：**"Tensor Core 内部累加是向零舍入而非就近舍入，k 大时误差累积完全无法恢复"**，必须改舍入行为才能恢复精度。

### 2.2 对 1e-4 容差的含义

1. **HF32 单通不可能满足 1e-4**：1.4e-3（统计）~ 7.8e-3（最坏）的后向误差，比判据大 14~78 倍。后向误差直接就是 `‖A−VΛVᵀ‖_F/‖A‖_F`，也直接界住 `|Δλ|`。
2. **HF32 是最不划算的一档**：它只有 2× 速度（vs fp16 的 3.82×），精度却只有 fp16 级别。**要速度该用 fp16，要精度该用 fp32，HF32 两头不占。** 它唯一的正当用途是：**输入本来就是 fp32、不想付转换开销、且能容忍 1e-3 级误差**的场景（典型是神经网络推理的 matmul）。
3. **想用 HF32 补回精度需要 3 通**（hi/lo 拆分，11+11=22 位尾数）：代价 = 3 次 HF32 GEMM = `3/164` 等效，而原生 fp32 单通 = `1/82`。**HF32 三通比原生 fp32 慢 1.5×**（`3/164 = 0.0183` vs `1/82 = 0.0122`，单位：每 GFLOP 的相对时间）。**这条路是负收益，直接否掉。**
4. **"累加器舍入模式"是必须验证的隐藏变量**：GPU 上 TC 累加器是 RZ，是精度崩溃的元凶。**A2 的 cube 累加器是 RZ 还是 RN，CANN 文档没有公开**【未证实】。如果是 RZ，则**任何**三通/双通方案在 A2 上都会退化，必须像 Ootomo 那样把 C 的累加搬到 AIV 用 fp32 做（代价是额外的 AIV 带宽与指令）。

### 2.3 动作项

- **B1**：把 HF32 从"提速候选"降级为"**不推荐**"，理由写成一句话：*HF32 = fp16 精度 + 一半于 fp16 的速度，在本判据下无正收益*。
- **B2（若仍要试）**：先做一个 5 分钟的微基准——同一 `Mmad`，分别用 `fp32 / HF32 单通 / fp16 三通` 算 256×256×32 的 GEMM，对比 `‖C−C_ref‖_F/‖C_ref‖_F`。这一步能同时回答三件事：(i) HF32 的实际 u；(ii) A2 cube 累加器是否 RZ；(iii) 三通是否真能到 1e-7 级。**这是整个低精度路线里唯一必须做、且成本最低的实验。**
- **B3**：无论用不用 HF32，都应在 matmul 算子层保留 `SetHF32Mode` 开关（生产代码已有先例），以便在不满足判据时一键回退。

---

## 3. 混合精度 rank-2k 尾部更新的误差账：能不能靠"补几步"回到 1e-4

### 3.1 事实（带来源）

**（a）误差分析框架**——Yang, Fox, Sanders, arXiv:1912.06217（混合精度块 Householder QR 的舍入误差分析）：

- 混合精度内积的误差界为 `(1+u^(l))(1+γ_{m-1}^(h)) − 1 ≤ γ_{M+m-1}^(h) = γ_{1+(m-1)/M}^(l)`，其中 `M = u_l/u_h`（fp16/fp32 时 M ≈ 8192）。
- **结论的关键**：只有当 `m ≪ M`（内维远小于 8192）时误差才退化到高精度阶；而**低精度侧的存储/转换项 `u_l = 4.883e-4` 始终存在**，它比 1e-4 还大 5 倍。⇒ **"把 fp32 数据存成 fp16 再做精确累加"这条看似聪明的路，单通就被 4.9e-4 卡死。**
- 同组工作还有：*Probabilistic Rounding Error Analysis of Householder QR*（SIMAX 2023, doi:10.1137/22m1514817）、Blanchard/Higham/Lopez/Mary/Pranesh 的混合精度 block FMA 分析（<https://eprints.maths.manchester.ac.uk/2749/1/paper.pdf>）。

**（b）尾部更新的数学形式**——两阶段三对角化的尾块更新是 `A ← A − V T Vᵀ`，其中 `V` 为 n×2k、`T` 为 2k×2k，实现上分两步 GEMM：`W = V·T`（内维 2k）、`A −= W·Vᵀ`（内维 2k）。**内维只有 2k（典型 32），这对精度是好事**（误差 ∝ √k·u，不是 ∝ √n·u）。

**（c）单通低精度的误差量级（推算，n=256、k=16 ⇒ 2k=32）**

| 精度 | u | 后向误差（最坏 `2k·u`） | 后向误差（统计 `√(2k)·u`） | 超 1e-4 判据 |
|---|---|---|---|---|
| bf16 | 3.906e-3 | 1.25e-1 | **2.2e-2** | 220× |
| fp16 | 4.883e-4 | 1.56e-2 | **2.8e-3** | 28× |
| HF32 | 2.44e-4 | 7.8e-3 | **1.4e-3** | 14× |
| fp32 | 5.96e-8 | 1.9e-6 | 3.4e-7 | ✅ |
| fp16 三通（22.75 bit） | ≈1.4e-7 | 4.5e-6 | 8.0e-7 | ✅ |

进一步：一次完整分解要做 `n/b ≈ 16` 次这样的更新，误差按 √16 = 4 倍累积 ⇒ 单通 fp16 的**最终**后向误差/正交性误差 ≈ **1.1e-2**，超判据 110 倍。**这就是"低精度尾块更新 + 什么都不做"必然失败的定量原因。**

**（d）"补几步 fp32 精化"的可行性**——Ogita & Aishima, *Iterative refinement for symmetric eigenvalue decomposition*, Japan J. Indust. Appl. Math. (2018) 35:1007–1035, doi:10.1007/s13160-018-0310-3：

- 设 `X = X̃(I+E)`，用两个关系式（正交性 `XᵀX = I`、对角性 `XᵀAX = D`）线性化出修正方程：
  `Ẽ + Ẽᵀ = I − X̃ᵀX̃`（式 9）与 `D − DE − EᵀD = X̃ᵀAX̃ + Δ₂`（式 11），解出 E 后 `X ← X̃(I+Ẽ)`，可迭代。
- **Theorem 1**（简单特征值）：`‖E'‖ < (5/7)‖E‖`，且
  `limsup ‖E'‖/‖E‖² ≤ 6n‖A‖ / min_{i≠j}|λᵢ−λⱼ|` ⇒ **二次收敛**。
- **充分条件**（Remark 3，式 51）：`‖E‖ < (1/ρ)·min{ (1/(10n))·min_{i≠j}|λᵢ−λⱼ|/‖A‖ , 1/100 }`。
- **Theorem 2** 覆盖重特征值；数值实验用 **n = 256、10 重特征值** 的 Hadamard 构造矩阵验证了二次收敛（Fig. 2）——**正是我们的规模**。
- **反例同样明确**：mode ∈ {1,2}（近重根/簇）时算法**不收敛**（Fig. 1），因为充分条件被违反。
- 论文强调：精化的主要开销是**矩阵乘**（`XᵀAX` 等），可用高精度算术或 error-free transformation 承担；他们与"全多倍精度"方案对比，速度优势显著。
- 后续：Ogita–Aishima II（簇特征值，doi:10.1007/s13160-019-00348-4）；Terao & Ozaki, *Forward Error-Oriented Iterative Refinement for Eigenvectors of a Real Symmetric Matrix*, arXiv:2602.19090（2026-02）——**明确提出"只需达到指定前向误差，不必过度压低后向误差"，并用 Ozaki scheme（低精度仿真矩阵乘）实现**，这是与我们诉求最贴合的最新工作。

**（e）精化在 n=256 的开销**：`XᵀAX` + `AX` 约 2n³ = 33.5 MFLOP ⇒ 在 cube fp32 上 **0.4 µs**、在 AIV 上 **7 µs**。相对 1096 µs 的参考实现是 **0.04%~0.6%**。**在 256 阶这个尺度上，一步精化几乎免费。**

### 3.2 对 1e-4 容差的含义

1. **"低精度尾块更新 + 1~2 步 fp32 精化"在算术上是通的，但有前提**：精化把误差从 2.8e-3 压到 ~u_fp32·κ 级（≈1e-7），代价 <1%。**这是唯一能让低精度"真正可用"的机制。**
2. **但收敛性没有保证，而且是"起点越好越收敛"**：充分条件要求 `‖E‖ < min{ gap/(10n‖A‖), 1/100 }`。以 n=256、相对特征值间隔 `gap/‖A‖ ≈ 1e-5`（随机对称矩阵最小间隔的典型量级）计，要求 `‖E‖ < 4e-9`——**单通 fp16 的 1e-3 级起点在理论上不满足**。论文的实测起点是 DSYEV（u=1e-16），**"从 1e-3 级起点能否收敛"没有任何文献实测** ⇒【未证实】。
3. **簇/近重根是硬边界**：mode{1,2} 的实验直接失败。我们的判据包含簇场景（既有实现有簇检测与显式重正交化），所以**精化不能作为唯一安全网**。
4. **"1~2 步够不够"取决于平方收敛的启动**：若第一步把误差从 1e-3 降到 1e-6，第二步降到 1e-12 —— 两步足够；但若第一步只降一个量级（线性阶段），就需要更多步，成本从 <1% 涨到几个百分点。

### 3.3 动作项

- **C1（必做，成本极低）**：在**现有的 fp32 结果**上先验证 Ogita–Aishima 精化本身能不能跑通、二次收敛是否成立（用 256 阶、含 10 重特征值的构造矩阵 + 随机矩阵 + 簇矩阵各一组）。这一步**不需要低精度**，就能确定"精化"这个安全网是否可靠。
- **C2**：在 C1 基础上，人为把初始 `X̃` 的精度**劣化**到 1e-3 / 1e-4 级（例如把 X̃ 截断到 fp16 再转回 fp32），测"从低精度起点出发需要几步回到 1e-7"。**这是决定低精度路线生死的关键实验**，目前文献空白。
- **C3**：精化的残差 `XᵀAX` 必须用 **fp32 原生（cube fp32 或 AIV fp32）**计算，绝不能用 HF32/fp16 三通替代——残差精度就是精化的收敛极限。
- **C4**：为簇场景准备兜底：簇内子空间用 fp32 做一次正交化（甚至 double-double 局部修正），簇间用精化。文献支撑：Ogita–Aishima II（簇）、Shiroma–Yamamoto arXiv:1909.13709（多重特征值下不动点迭代的不稳定性）。
- **C5**：若 C2 失败（低精度起点不收敛），则**彻底放弃低精度主路径**，转向 §1.3-A1 与 §6-H（算法重构）。

---

## 4. 哪些环节绝对不能降精度：分阶段精度策略

### 4.1 事实（带来源与判据推导）

低精度的"能不能用"不是整体判断，而是**逐阶段**判断。判据只有一条（§0）：**该阶段误差若直接进入验收量，则其工作精度必须满足 u ≤ 1e-5。**

| 阶段 | 数学形式 | 误差进入哪个判据 | 若用 u=4.9e-4 会怎样 | 结论 |
|---|---|---|---|---|
| ① 一级 Householder 化到带宽 b | `A ← A − VTVᵀ`，rank-2b，O(n³) | 后向误差、`|Δλ|` | 1e-3~1e-2，超 10~100× | 单通**不可**；三通**可以** |
| ② 带宽 b 的 bulge chasing | 局部 rank-2 更新，内维小 | 后向误差 | 误差 ∝ √2·u ≈ 7e-4 | 单通**不可**（k 小但仍 >1e-4） |
| ③ 三对角 QR / 求特征值 | 位移选取、收敛判据、Givens 旋转 | `|Δλ|` 前向误差 ∝ `u‖A‖/gap` | 4.9e-4 × κ_gap，**爆炸** | **绝对不可**（必须 fp32；簇建议 double-double） |
| ④ 重正交化 / 簇内正交化 | Gram 矩阵、投影、DGKS 判据 | `‖VᵀV−I‖_F` | 正交性误差下限就是 u 本身 = 4.9e-4，**数学上不可能 <1e-4** | **绝对不可** |
| ⑤ 反变换 `V ← Q·Z` | n³ GEMM | 正交性 + 特征向量前向误差 | 同上 | 单通**不可**；三通**可以** |
| ⑥ 特征值/特征向量精化 | `XᵀAX`、解修正方程 | 直接决定最终精度 | 精化的收敛极限 = 残差精度 | **绝对不可**（这是安全网本身） |
| ⑦ 数据存储 / UB↔L1↔HBM 搬运 | 纯拷贝 | 若配 fp32 残差修正则无害 | — | **可以**（省一半带宽） |
| ⑧ 预筛 / 收敛检测 / 簇粗判 | 阈值比较、范数估计 | 只影响分支，可容错 | — | **可以** |

**推导依据（③④ 为什么"绝对不可"）**：

- ④ 的论证是纯代数的：若工作精度为 u，则任何正交化过程能达到的 `‖VᵀV−I‖` 下限就是 O(u)。u_fp16 = 4.883e-4 **本身就大于判据 1e-4**。所以"用 fp16 做重正交化再回到 1e-4"是**不可能**的，不需要实验就能否掉。同理 fp16 三通的 u_eff ≈1.4e-7 是可行的（Ootomo 的 22.75 bit）。
- ③ 的论证是扰动论的：对称特征值的前向误差 `|Δλ| ≲ ‖ΔA‖₂`，而三对角 QR 的位移与收敛判据对舍入极其敏感，误差会经 `1/gap` 放大。**直接的实证**：PyTorch issue #201757（2026-10-22 提交，仍 open）——506×506、cond=7.148 的良态 fp32 对称矩阵：
  - CPU LAPACK `max|Δλ| = 1.400e-06`
  - CUDA cuSOLVER **1.469e-04**（已超 1e-4 判据！）
  - CUDA MAGMA `1.546e-06`
  - fp64 CUDA `4e-15`
  - `allow_tf32=False` 与 `NVIDIA_TF32_OVERRIDE=0` **均无效**，cuSOLVER 结果确定性
  - 该矩阵最小相邻特征值间隔 `1.487e-06`
  ⇒ **连原生 fp32 的 GPU 求解器都可能因为 gap 太小而破 1e-4**。这说明 1e-4 判据的敌人主要是**gap/条件数**，不是精度位宽。降低位宽只会让这个风险从"偶尔"变成"必然"。

### 4.2 对 1e-4 容差的含义

1. **可以降精度的阶段（⑦⑧）只占运行时间的很小一部分**，它们的收益是**带宽**而非算力，在 n=256（矩阵 256KB，全放进 L1 都够）时收益接近于零。
2. **真正耗时的大头（①⑤，两次 O(n³) GEMM）恰恰是最不能降精度的**——但它们是**最容易被三通救回来的**（内维 2k 或 n，误差 ∝ √k·u_eff，u_eff≈1.4e-7 时 8e-7，余量 100×）。**所以①⑤是唯一"值得考虑低精度"的阶段，且必须三通。**
3. **③④⑥ 是不可谈判的**：它们是"精度守恒律"的所在。任何方案若在这三处降精度，判据必然破，且没有任何后处理能救（因为误差已经进入正交性/特征值本身）。

### 4.3 动作项

- **D1**：把上表作为**代码级红线**写进设计约束：③④⑥ 三处禁止出现任何非 fp32 的算术（包括 HF32 开关）。建议在 kernel 侧加编译期/运行期断言。
- **D2**：①⑤ 若要走低精度，只允许"三通（hi/lo 拆分 + fp32 累加）"，且**累加必须在 cube 之外用 fp32 做**（防 RZ，见 §2.1(d)）。单通 fp16/HF32 一律禁止。
- **D3**：正交性判据（④）用 **fp32 显式重正交化**保底，并在测试里直接打印 `‖VᵀV−I‖_F`；因为该量的下限就是 u，一旦打印出 ~5e-4 就能立刻定位"某处偷用了低精度"。
- **D4**：把 PyTorch #201757 的案例（cond=7.1、gap=1.5e-6、cuSOLVER 破 1e-4）加入回归测试集——**先证明 fp32 路径在病态/簇矩阵上能过 1e-4，再谈降精度**。

---

## 5. GPU 侧实证：别人降到什么程度、拿到多少

### 5.1 事实（带来源）

**（a）Tensor Core 做对称特征分解的标杆工作**——Zhang, Shah, Ootomo, Yokota, Wu, *Fast Symmetric Eigenvalue Decomposition via WY Representation on Tensor Core*, **PPoPP'23**：

- 加速比：**带宽缩减（SBR）最多 3.7×，整体 EVD 最多 2.3×**（对比 SOTA）。
- **关键的"精度税"**：即使换用 EC-TCGEMM（fp16 三通恢复 fp32 精度），**带宽缩减相对 MAGMA 基线也只有约 1.3×**（vs 纯 fp16 的 3.7×）。**这就是"补精度吃掉加速比"的直接实测证据。**
- 他们**放弃 ZY 表示改用 WY 表示**，原因是 tensor core 不擅长 tall-skinny GEMM。
- 精度数据（Table 3/4，其定义 `E_s = ‖Λ_s−Λ̃_s‖₂/(n‖Λ_s‖₂)`，**与我们的 `|Δλ|` 不可直接比较**，仅作量级参考）：
  - TC 路径的后向误差 ≈ **9.45e-4**，正交性 ≈ **3.7e-4 ~ 7.4e-4**；论文自述"Tensor Core machine ε = 1e-4"
  - 特征值误差（TC vs MAGMA ssyevdx）：Normal 7.21e-05 vs 4.59e-06；Uniform 1.38e-04 vs 5.19e-07；Cluster0(1e5) 3.59e-05 vs 1.64e-07；Cluster1(1e5) 8.80e-05 vs 1.37e-06
  ⇒ **Tensor Core 路线的精度比 MAGMA 差 1~2 个数量级**，量级落在 1e-4~1e-3，**正好卡在我们的判据线上**。
- 该工作**只算特征值、不算特征向量**。

**（b）不降精度的算法重构能拿多少**——arXiv:2410.02170, *Extracting the Potential of Emerging Hardware Accelerators for Symmetric Eigenvalue Decomposition*：

- cuSOLVER `Dsyevd` 只跑到峰值的 **2.8% / 6.2%**。
- 提出**分离式（detached）带宽缩减 + 递归 `syr2k`**，三对角化加速 **8.0× / 10.1×**，**端到端 EVD 比 cuSOLVER 快 4.1×、比 MAGMA 快 3.7×**。
- **全部在 FP64 下完成**——即"最先进的结果没有在任何地方降低精度"。

**（c）三对角化是 EVD 的绝对瓶颈**——Wang 等, *Improving Tridiagonalization Performance on GPU Architectures*（PPoPP'25 系）：

- H100 上 cuSOLVER 的 **FP64 三对角化只跑到 2.1 TFLOPs / 67 TFLOPs 峰值**；三对角化占整个 EVD 运行时间的 **97% 以上**。
- 其"双分块带宽缩减 + bulge chasing"做到 **19.6 TFLOPs，比 cuSOLVER 快 9.3×、比 MAGMA 快 5.2×**（仍全 FP64）。

**（d）Householder QR on Tensor Core（同构问题，可直接类比）**——Leng 等, IEEE TPDS 36(3):422-, 2025：

- FP64/FP32/FP16 分别比 SOTA 快 **6.22× / 8.67× / 4.03×**（A100/3090）。
- 但前提是：**用递归 QR 把 tall-skinny GEMM 变成相对方、较大的 GEMM**，否则 tensor core 上 tall-skinny 是 memory-bound，加速有限。
- FP32 通路靠 **TC-SGEMM（fp16 三通）**支撑，且明确指出 **TC 累加器 RZ 是精度杀手**。
- 相关工作：HPDC'20 *High Accuracy Matrix Computations on Neural Engines: QR*（3.0×、最高 14.6×，需递归 Gram-Schmidt）；`github.com/enp1s0/tsqr-tc`；`github.com/jaidonlybbert/MixedPrecisionBlockQR`。

**（e）关于 "TcHouseholder"**：以 `gh search code/repos` 与多引擎检索均**未找到**以此命名的论文或开源实现 ⇒【未证实】，不引用。

### 5.2 对 1e-4 容差的含义

1. **GPU 上的实证结论高度一致：降精度能拿到 3~4×，但补回精度后只剩 ~1.3×。** PPoPP'23 的 3.7× → 1.3× 是最直接的量化证据；Leng 的 4.03×（纯 fp16 QR）与"FP32 通路靠三通"也印证同一点。
2. **而"不降精度的算法重构"能拿到 2.3×~4.1×（PPoPP'23、2410.02170）和 9.3×（PPoPP'25 三对角化单项）**——**比补精度后的低精度方案还快**，且精度完全不变。
3. **Tensor Core EVD 的精度天花板落在 1e-4 附近（后向 9.45e-4、正交性 3.7e-4~7.4e-4）**，即使论文用了三通。对我们的 1e-4 判据而言，**这是"刚好不及格"的位置**——说明这条路需要额外一层精化才能过线，而那层精化的开销在 GPU 上（n 大）不像我们 n=256 那么便宜。
4. **一个反直觉但重要的事实**：这些工作都强调"tensor core 讨厌 tall-skinny GEMM"。而我们的**尾块更新内维只有 2k=32**，正是最不友好的形状；反变换 `Q·Z` 是 256×256×256 的方阵 GEMM，才是 tensor core 的舒适区。**这提示：低精度只该用在反变换，不该用在尾块更新。**

### 5.3 动作项

- **E1**：把"PPoPP'23 的 3.7× → 1.3×（补精度后）"作为本项目低精度收益的**基准预期**，任何声称超过 2× 的低精度方案都必须先解释这个差异。
- **E2**：低精度**只考虑反变换 `Q·Z`**（方阵 GEMM、tensor core 友好、误差 ∝ √n·u_eff），**放弃尾块更新**（tall-skinny、内维 32、tensor core 效率低、误差还 ∝ √k·u）。
- **E3**：把 arXiv:2410.02170 的"分离式带宽缩减 + 递归 syr2k"和 PPoPP'23 的"WY 表示"作为**主攻方向**（全 fp32，2.3~4.1×），低精度只作为其上的可选微调。
- **E4**：不要引入 `TcHouseholder` 等无法溯源的术语到设计文档中（已确认查无此物）。

---

## 6. 结论：精度策略 × 预估加速比 × 是否满足 1e-4 × 风险

### 6.1 事实汇总（把前面的定量结论摆在一起）

- 官方算力：fp16 313 TFLOPS / fp32 82 TFLOPS / int8 626 TOPS（910B3 口径）；HF32 = 2× fp32 = 164 TFLOPS。
- 判据硬约束：u ≤ 1e-5（§0）。fp16/HF32/bf16 单通全部违反，且违反幅度 24~390 倍。
- 补精度代价：三通 ÷3、双通 ÷2 ⇒ fp16 三通理论上限 `3.82/3 = 1.27×`；HF32 三通 `2/3 = 0.67×`（**负收益**）。
- 实测效率：3-pass fp16 在 910A 上达 77% 效率（65.3/84.7 等效），推算 910B3 上 ≈80 TFLOPS ≈ **与原生 fp32 的 82 TFLOPS 持平**。
- 文献实测：Tensor Core EVD 3.7× → 补精度后 1.3×（PPoPP'23）。
- 不降精度的重构：2.3×（PPoPP'23 WY）、4.1×（2410.02170 分离式带宽缩减）、9.3×（PPoPP'25 三对角化单项）。
- 我方现状：189 ms / 4 矩阵 = 峰值的 0.0015%；参考最好 1096 µs = 峰值的 0.25%；理论下限 2.7 µs。
- AIV vs cube：9.2 vs 82 TFLOPS = **8.9×**（保守下限 4.5×），零精度风险。

### 6.2 对 1e-4 容差的含义（值不值得做）

**不值得——但有一个例外和一个前提。**

- **不值得**：把工作精度从 fp32 降到 fp16/bf16/HF32，最好情况净收益 0~1.3×，最坏情况（HF32 三通）是负收益，且**每一档都需要额外的工程复杂度去"补精度"**。与此同时，**同样的工程量投在"GEMM 上 cube"（~9×）或"算法重构"（2.3~4.1×）上，收益高一个数量级且零精度风险**。
- **例外**：`Q·Z` 反变换用 fp16 三通（方阵 GEMM、tensor core 舒适区、误差 8e-7），可能拿到接近 1.27× 上限的收益；但**它只占 EVD 总时间的一部分**（三对角化占 97%，反变换占比小），所以端到端收益会远小于 1.27×。
- **前提**：只有在"低精度主路径 + fp32 精化"这条路上（策略 G），低精度才可能产生真正的净收益（主路径 2~3.8×，精化 <1%）。**但它的收敛性从 1e-3 级起点出发是文献空白**【未证实】，必须先做 §3.3-C2 实验才能谈。

**一句话**：在 910B 上，"低精度"不是一个能单独成立的性能策略；它只能作为"算法重构 + cube 化"之上的**末位微调**，而且必须配 fp32 精化兜底。

### 6.3 动作项（按性价比排序）

| # | 动作 | 预期收益 | 成本 | 风险 |
|---|---|---|---|---|
| 1 | 把尾块更新与反变换的 GEMM 从 AIV 迁到 cube fp32 | ~9×（相对 AIV） | 中 | 无（精度不变） |
| 2 | 两阶段 + WY/分离式带宽缩减 + 递归 syr2k（避免 tall-skinny） | 2.3~4.1× | 高 | 无（全 fp32） |
| 3 | 加一步 Ogita–Aishima fp32 精化（无论用不用低精度） | 精度保险 + 解放上游精度要求 | 低（<1% 时间） | 簇场景不收敛 |
| 4 | 微基准：`fp32 / HF32 单通 / fp16 三通` 三路 GEMM 精度+速度对比 | 决策依据 | 极低 | 无 |
| 5 | 反变换 `Q·Z` 改 fp16 三通（累加在 cube 外用 fp32） | 端到端 <1.27× | 中 | 累加器 RZ 未证实 |
| 6 | 数据搬运/存储 fp16 化（配 fp32 残差） | 带宽减半 | 低 | 无（n=256 时收益≈0） |
| 7 | 尾块更新单通 fp16/HF32 | **负**（破判据） | — | 致命，**不做** |

---

## 附录 A 分阶段精度策略表

| 阶段 | 计算量（n=256） | 误差敏感性 | 建议工作精度 | 可降精度的形式 | 依据 |
|---|---|---|---|---|---|
| ① 一级 Householder 化到带宽 b | O(n³)=22 MFLOP | 高（直进后向误差） | fp32 | 仅 fp16 三通（u_eff 1.4e-7） | §3.1(c)、§4.1 |
| ② bulge chasing | O(n²b) | 高 | fp32 | 不建议（内维太小，tensor core 不友好） | §5.1(a) |
| ③ 三对角 QR / 特征值 | O(n²)·迭代 | **极高**（∝ 1/gap） | fp32（簇用 double-double） | **禁止** | §4.1③、PyTorch #201757 |
| ④ 重正交化 / 簇内正交化 | O(n³) 局部 | **极高**（下限 = u） | fp32 | **禁止**（数学上不可能） | §4.1④ |
| ⑤ 反变换 `V ← Q·Z` | 2n³ = 33 MFLOP | 中（∝ √n·u） | fp32 | fp16 三通**可考虑**（唯一推荐点） | §5.3-E2 |
| ⑥ 特征值/向量精化 | 2n³ = 33 MFLOP | **极高**（决定最终精度） | **必须 fp32 原生** | **禁止** | §3.1(d) |
| ⑦ 数据搬运/存储 | 带宽 | 无（配残差修正） | fp16/bf16 | **可以** | §4.1⑦ |
| ⑧ 预筛/收敛检测/簇粗判 | O(n²) | 低 | fp16 | **可以** | §4.1⑧ |

## 附录 B 精度策略对照表

| 策略 | 有效 u | 相对原生 fp32 的理论加速 | 实测/文献佐证 | 满足 1e-4？ | 风险 |
|---|---|---|---|---|---|
| **A. 全 fp32（现状基线）** | 5.96e-8 | 1.0× | — | ✅ | 无 |
| **B. 尾块更新单通 fp16** | 4.883e-4 | 3.82× | 无（PPoPP'23 纯 fp16 后向误差 9.45e-4） | ❌ 2.8e-3，超 28× | **致命** |
| **C. 尾块更新单通 bf16** | 3.906e-3 | 3.82×【推断】 | 无 | ❌ 2.2e-2，超 220× | **致命** |
| **D. 尾块更新单通 HF32** | 2.44e-4【推断】 | 2.0× | 无 | ❌ 1.4e-3，超 14× | 高 |
| **E. fp16 三通（EC）** | ≈1.4e-7 | 上限 1.27×，实测 ≈1.0× | SGEMM-cube 910A 65.3 TFLOPS（77%）；PPoPP'23 补精度后 1.3× | ✅ 8e-7 | 中（A2 累加器舍入模式【未证实】） |
| **F. HF32 双通/三通** | ≈2e-7 | 0.67×~1.0× | 无 | ✅ | **负收益，否掉** |
| **G. 低精度主路径 + fp32 精化** | 收敛到 5.96e-8 | 2~3.8× ×（1−ε），净 1.8~3.4× | Ogita–Aishima 二次收敛（n=256 已验证）；但起点精度未验证 | ❓【未证实】 | 高（收敛条件、簇不收敛） |
| **H. 算法重构（WY/两阶段/分离式带宽缩减），全 fp32** | 5.96e-8 | 2.3~4.1× | PPoPP'23 2.3×；2410.02170 4.1×；PPoPP'25 单项 9.3× | ✅ | 低（实现复杂度） |
| **I. GEMM 从 AIV 迁到 cube fp32** | 5.96e-8 | ~8.9×（9.2→82 TFLOPS）【推断】 | 官方规格推算 | ✅ | 无 |
| **J. 仅反变换用 fp16 三通** | ≈1.4e-7 | 端到端 <1.27×（反变换占比小） | 无 | ✅ | 低-中 |

## 附录 C 待实测清单

| # | 实验 | 目的 | 判定标准 | 成本 |
|---|---|---|---|---|
| 1 | 256×256×32 的 `Mmad` 三路对比：`fp32 / HF32 单通 / fp16 三通`，测 `‖ΔC‖_F/‖C‖_F` 与耗时 | 一次拿到 HF32 实际 u、A2 cube 累加器是否 RZ、三通能否到 1e-7 | 三通相对误差 <1e-6 且耗时 <fp32 | 低 |
| 2 | Ogita–Aishima 精化在 256 阶上的收敛性（fp32 起点、10 重特征值、随机、簇三组） | 确认安全网是否可靠 | 3 步内 `‖VᵀV−I‖_F<1e-7` | 低 |
| 3 | **同上但把起点精度劣化到 1e-3 / 1e-4 级** | 决定低精度主路径生死（文献空白） | 3 步内回到 1e-6 | 中 |
| 4 | fp16 向量指令是否真达 128 lane/cycle（对比 fp32 的 64 lane/cycle） | 非 GEMM 部分能否 2× | 实测 ≥110 lane/cycle | 低 |
| 5 | A2 cube 累加器舍入模式（构造 RZ/RN 可区分的病态用例） | 决定三通是否需要"cube 外累加" | 与 Ootomo 的 RZ 特征一致/不一致 | 中 |
| 6 | fp32 路径在 PyTorch #201757 类矩阵（cond=7.1, gap=1.5e-6）上能否过 1e-4 | 先证明基线合规，再谈降精度 | `max|Δλ| ≤ 1e-4` | 低 |
| 7 | 现有实现的 FLOP 分布（AIV vs cube） | 决定 A1 动作的收益上限 | cube 占比 <50% 则 A1 收益大 | 低 |
| 8 | bf16 `Mmad` 的实际吞吐（官方算力表未列） | 决定 bf16 是否可直接排除 | 若 = fp16 则排除 | 低 |

## 附录 D 来源清单

**官方规格 / 官方文档**

1. 华为《Atlas 800T A2 训练服务器 用户指南》文档版本 20（2025-11-17），表 3-1、表 3-2 —— <https://support.huawei.com/enterprise/zh/doc/EDOC1100317202>（提取用公开镜像 PDF：<https://serverflow.ru/upload/iblock/3bf/q2u89s80gevj3m17qvilz9qxunjf4x9e/%D0%A0%D1%83%D0%BA%D0%BE%D0%B2%D0%BE%D0%B4%D1%81%D1%82%D0%B2%D0%BE%20%D0%BF%D0%BE%D0%BB%D1%8C%D0%B7%D0%BE%D0%B2%D0%B0%D1%82%D0%B5%D0%BB%D1%8F%20Huawei%20Atlas%20800T%20A2.pdf>）
2. CANN Ascend C「Mmad 计算关键特性 / HF32」—— <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_key_features/HF32.html>
3. CANN Ascend C「架构规格 / NPU 架构版本 2201（Atlas A2/A3）」—— <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>
4. CANN Ascend C「SIMD 计算说明 / 高维切分」（每迭代 8×32B = 256B）—— <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/high_dim_split.html>
5. CANN Ascend C「Vector 逻辑架构」（UB 192KB / 16 bank group）—— <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/Vector_logical_arch/Vector_logical_arch.html>
6. CANN Ascend C「Mmad」（A2 支持 bf16/half/float/int8 数据类型）—— <https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html>
7. CANN `ops-nn` 生产代码 `matmul/common/cmct/utils/common_utils.h`（`SetHf32Mode`）

**误差分析 / 精化算法**

8. T. Ogita, K. Aishima, *Iterative refinement for symmetric eigenvalue decomposition*, Japan J. Indust. Appl. Math. 35:1007–1035 (2018), doi:10.1007/s13160-018-0310-3
9. T. Ogita, K. Aishima, 同上 II（簇特征值），doi:10.1007/s13160-019-00348-4
10. T. Terao, K. Ozaki, *Forward Error-Oriented Iterative Refinement for Eigenvectors of a Real Symmetric Matrix*, arXiv:2602.19090
11. X. Yang, A. Fox, G. Sanders, *Rounding Error Analysis of Mixed Precision Block Householder QR Algorithms*, arXiv:1912.06217
12. *Probabilistic Rounding Error Analysis of Householder QR*, SIMAX 2023, doi:10.1137/22m1514817
13. Blanchard/Higham/Lopez/Mary/Pranesh, 混合精度 block FMA 误差分析 —— <https://eprints.maths.manchester.ac.uk/2749/1/paper.pdf>
14. Shiroma, Yamamoto, arXiv:1909.13709（多重特征值下的不动点迭代不稳定性）

**低精度仿真 / Tensor Core 数值线性代数**

15. H. Ootomo, R. Yokota, *Recovering single precision accuracy from Tensor Cores while surpassing the FP32 theoretical peak performance*, arXiv:2203.03341v3（22.75 bit、RZ 累加器、51 TFLOPS）
16. Zhang, Shah, Ootomo, Yokota, Wu, *Fast Symmetric Eigenvalue Decomposition via WY Representation on Tensor Core*, **PPoPP'23**（3.7×→1.3×、后向 9.45e-4）
17. *Extracting the Potential of Emerging Hardware Accelerators for Symmetric EVD*, arXiv:2410.02170（4.1×/3.7×，全 FP64）
18. Wang 等, *Improving Tridiagonalization Performance on GPU Architectures*, PPoPP'25 系（三对角化占 97%，2.1/67 TFLOPS，9.3×）
19. Leng, Zou, Wang, Wu, Zhang, *High Performance Householder QR Factorization on Emerging GPU Architectures Using Tensor Cores*, IEEE TPDS 36(3):422- (2025)（6.22×/8.67×/4.03×，RZ 警告）
20. Zhang, Baharlouei, Wu, *High Accuracy Matrix Computations on Neural Engines: QR*, HPDC'20（3.0×，最高 14.6×）
21. SGEMM-on-cube 论文 arXiv:2507.23387v3（910B3 20 core @1.8GHz、FP32 峰值 73.73 TFLOPS、3-pass 65.3 TFLOPS @77%、`b_m=96`）
22. PyTorch issue #201757（cuSOLVER fp32 syevd 在 cond=7.148 上 `max|Δλ|=1.469e-04`，CPU LAPACK 1.4e-6，MAGMA 1.55e-6）—— <https://github.com/pytorch/pytorch/issues/201757>
23. Haidar, Tomov, Dongarra, Higham, *Mixed-precision iterative refinement with tensor cores*, RSPA 2020

**开源实现参考**

24. <https://github.com/enp1s0/tsqr-tc>（TSQR on Tensor Cores）
25. <https://github.com/jaidonlybbert/MixedPrecisionBlockQR>
26. <https://github.com/enp1s0/cutlass>（Ootomo 的 3-pass SGEMM 实现）

> **未能证实的点**（不得当结论使用）：
> 1. A2 cube 累加器是 RZ 还是 RN（CANN 文档未公开）——影响所有三通方案的可行性。
> 2. HF32 的 11 位尾数是存储位还是含隐含位（u 取 2.44e-4 还是 4.88e-4）。
> 3. bf16 在 A2 上的实际峰值算力（官方算力表未列 BF16）。
> 4. "从 1e-3 级低精度起点出发，Ogita–Aishima 精化能否二次收敛"——文献无实测。
> 5. AIV 是否真能对 fp16 达到 128 lane/cycle（官方只给 256B/迭代，实测只有 fp32 的 64 lane/cycle）。
> 6. "TcHouseholder" 这一术语——多引擎 + GitHub 检索均查无此物。
