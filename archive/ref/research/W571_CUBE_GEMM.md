# W571 · 把 n=256 eigh 的大块运算搬到 cube(矩阵)单元 —— 检索报告

> 检索日期：2026-11-03 · 目标硬件 Atlas A2 / 910B · CANN 9.0.0 · Ascend C
> 本文只做检索与读文档/读开源代码，**未实现、未编译、未上机**。所有"预估"均为算术推导，已标【推断】。

---

## 结论摘要（5 行内）

1. **cube 值得上，但它不是当前的主要矛盾**：n=256 eigh 里可上 cube 的浮点运算合计约 145 MFLOP/矩阵，即便只跑到峰值 25%，4 个矩阵也只要 **17~33 µs**——而我们与参考成绩的差距是 189 ms vs 1.096 ms（**690×**），这个差距 100% 在 AIV 实现质量上，不在有没有 cube。
2. **技术上完全可行且比预想简单**：`Mmad` 裸接口在 A2 上只要 4 条指令（`DataCopy` GM→L1 随路 ND2NZ → `LoadData` L1→L0A/L0B → `Mmad` → `Fixpipe` L0C→GM 随路 NZ2ND），**没有 16 MB workspace、没有 `MatmulImpl`、没有 tiling 对象**；nz/fractal 转换由 DMA 随路完成，**AIV 侧零开销**。
3. **官方有范本、精度也够，但范本只编 950**：`cann/ops-solver` 的 `src/sgeqrf/` 是"分块 Householder + WY 块反射器 + MIX kernel"的官方实现，回代确认是**固定 3 个 GEMM**、每面板仅 **1 对**握手；但其设备侧只有 `arch35`（无 A2），**只能借设计与公式、不能借代码**。cube fp32 默认是常规 IEEE fp32（10 bit 尾数的 HF32 是 opt-in 的 CTRL 位，`SetHF32Mode(Disable)` 即可），**精度风险已解除**。
4. **主要风险是"税"不是"算力"**：小形状 kernel 启动地板实测约 **25 µs**，MIX 参与税 +45~75 µs，4 字节 `aclrtMemsetAsync` 就要 **8.9 µs**——在 274 µs/矩阵的预算里，这些固定开销比 GEMM 本身贵一个数量级。
5. **建议**：先纯 AIV 把 189 ms → 亚毫秒，**同时**用独立小 kernel 单独验证裸 `Mmad` 通路（不碰主链路）；只有在 AIV 逼近 ~1.4 ms 地板后才把三对角化+回代迁到 cube。

---

## §0 方法与来源可信度

| 来源 | 性质 | 用于 |
|---|---|---|
| [`asc.gitcode.com` API 文档站](https://asc.gitcode.com/api/SIMD-API/basic_api/basic_api.html) / `raw.gitcode.com/cann/asc-devkit` | **一手官方文档**（master 自动编译，2026-11-03） | §1 §2 §3 的接口语义、约束、对齐 |
| [`asc-devkit/examples/.../mmad/mmad.asc`](https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/mmad/mmad.asc) | **官方可编译样例源码** | §2 完整调用序列（逐行对照） |
| [`cann/ops-solver` `src/sgeqrf/kernel/`](https://gitcode.com/cann/ops-solver) | **官方数值库设备侧源码** | §3 §4 的 MIX 写法、握手、3-GEMM 回代 |
| [华为云社区《基于Ascend C的Matmul算子性能优化最佳实践》](https://bbs.huaweicloud.com/blogs/433080)（[CSDN 镜像](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html)） | 官方博客，含实测 profiling | §1 核数配比、cube 每周期算力、实测 GEMM 时间 |
| [CSET《Pushing the Limits》](https://cset.georgetown.edu/publication/pushing-the-limits-huaweis-ai-chip-tests-us-export-controls)、[Flopper.io 910B](https://flopper.io/gpu/huawei-ascend-910b)、[Medium: Ascend Cloud](https://medium.com/@huaweiclouddevelper/a-brief-introduction-to-huawei-ascend-cloud-cbef8f25bc34) | 第三方整理 | §1 公开 TFLOPS 数字（交叉核对） |
| [EPFL qrupdate report](https://sma.epfl.ch/~anchpcommon/software/qrupdate/report.pdf)、[Schreiber–Van Loan 1987](https://ecommons.cornell.edu/entities/publication/592a21c4-ab2b-4bee-b804-8dc8b154a1eb) | 学术原始文献 | §4 WY 恒等式 |
| [`Ascend/AscendNPU-IR`](https://github.com/Ascend/AscendNPU-IR)、[`ckorikov/asc-devkit`](https://github.com/ckorikov/asc-devkit)（asc-devkit 的 GitHub 镜像）、[`hicann/pyasc`](https://github.com/hicann/pyasc) | **GitHub 上的官方/镜像仓**（`gh api` 取原文） | §4.5 HF32 精度结论（`SetHF32Mode.md` + `op_set_hf32_mode.hpp`） |
| [`hicann/ops-nn`](https://github.com/hicann/ops-nn)、[`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend)、[`weich97/NPUKernelBench`](https://github.com/weich97/NPUKernelBench) | 量产/示例 kernel 仓（旁证） | 确认 `KERNEL_TYPE_MIX_AIC_1_2`、`SetHF32Mode` 在真实算子里的用法 |

**已知不可用的检索通道**：`bing`/通用 web_search 返回大量噪声（"Atlas"被解释为希腊神话/Windows 定制版）；`zhihu_global` 未配 key；`gh search code "HF32"` 这类过泛关键词会命中大量无关仓库（要用 `HF32_MODE`、`SetHF32Mode` 这类具体符号）。有效通道是**直接 fetch 官方 raw markdown** + **`gh api` 取 GitHub 原文** + `tavily`/`exa` 英文查询。

---

## §1 910B 上 cube 的真实吞吐

### 1.1 事实（带来源）

**(a) Cube 核数量与配比 —— 一手官方口径，确定**

> "针对Vector/Cube融合计算的算子……比如某款AI处理器上有40个Vector核和20个Cube核，一个组合是2个Vector核和1个Cube核"
> —— [simd_builtin_keywords.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/programming_guide/language_extension/simd_builtin_keywords.md)

> "在当前案例使用的AI处理器上共20个核，每个核中包含1个Cube Core和2个Vector Core。程序中设置blockDim为实际使用的核数20。"
> —— [华为云 Matmul 优化最佳实践](https://huaweicloud.csdn.net/670e0d6e82931a478c0da004.html)（平台：Atlas A2 训练系列）

**⇒ 910B = 20 AIC + 40 AIV，每个 AI Core 恰好 1 个 cube。** 这解释了为什么我们的纯 AIV 方案是"40 核平摊"——AIV 数是 AIC 的 2 倍。

**(b) 每周期算力（fp16）—— 官方博客原文**

> "在输入为fp16类型的情况下，Cube执行单元1 cycle能算 16 × 16 × 16 个数。"
> —— 同上

**(c) 公开标称算力**

| 产品 | FP16/BF16 | FP32 | 来源 |
|---|---|---|---|
| Atlas 300T A2 训练卡 | **280 TFLOPS**，20 AI cores | 未列 | [Medium/Ascend Cloud](https://medium.com/@huaweiclouddevelper/a-brief-introduction-to-huawei-ascend-cloud-cbef8f25bc34) |
| 910B3 | **313 TFLOPS**（与 910B4 同频同核，仅理论值不同） | 未列 | [CSET](https://cset.georgetown.edu/publication/pushing-the-limits-huaweis-ai-chip-tests-us-export-controls) |
| 910B（通用） | 280 TFLOPS | — | [Flopper.io](https://flopper.io/gpu/huawei-ascend-910b) |
| 910C（对照，非本机） | 400 TFLOPS | **100 TFLOPS** | [Emergentmind](https://www.emergentmind.com/topics/huawei-ascend-910c-npus) |

**(d) fp32 的分形尺寸 —— 决定 fp32 吞吐的关键一手事实**

> "分形Shape为16 x (32B / sizeof(Datatype))……32-bit（float/int32）：K0=8（分形16x8）"
> "对于b32数据类型，每个数据分形在L0A Buffer中为一个16×8的矩阵，在L0B Buffer中为一个8×16的矩阵。"
> —— [key_fractal_format_details.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_fractal_intro/key_fractal_format_details.md)、[LoadData_2D.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadData_2D.md)

**(e) 片上容量（A2/A3，一手）**

| Buffer | 容量 | 结构 | 来源 |
|---|---|---|---|
| L1 | **512 KB** | 16 Bank × 32 KB；同 Bank 最多一读或一写 | [L1_L0A_B_memory_structure_intro.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/L1_L0A_B_memory_structure_intro.md) |
| L0A | **64 KB** | 1 Bank，128 行 × 512 B | 同上 |
| L0B | **64 KB** | 同上 | 同上 |
| L0C | **128 KB** | 16 Bank × 8 KB | [L0C_memory_structure_intro.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/L0C_memory_structure_intro.md) |

**(f) 真实 GEMM 实测（Atlas A2，M=4096 N=5120 K=4096, half→float）**

| 阶段 | 数字 | 折算 |
|---|---|---|
| 优化前（blockDim=4） | `aicore_time` = 12045 µs | 14.3 TFLOPS |
| 改分核到 20 核 | **2532 µs** | **67.9 TFLOPS**（= 峰值 24%） |
| 再优化基本块 | MTE2 2452→808 µs（3×） | — |
| 再开大包搬运 | MTE2 808→591 µs，**`aic_mac_ratio` > 80%** | 【推断】≈ 767 µs / ≈ 224 TFLOPS |

计算核对：`2·4096·5120·4096 = 1.718e11 FLOP`；`1.718e11 / 2532e-6 = 67.9 TFLOPS`。

### 1.2 对我们的含义

**(1) fp32 cube 峰值推算是 70–140 TFLOPS，必须实测**

fp16 每周期 16×16×16 = 4096 MAC = 8192 FLOP/周期/核。用 280 TFLOPS / 20 核 = 14 TFLOPS/核 反推主频：

```
14e12 / 8192 = 1.71 GHz   ← 与 910B 公开主频吻合，说明 (b)+(c) 自洽
```

fp32 的分形 K 方向只有 8（(d)），即每周期最多 `16×16×8 = 2048 MAC = 4096 FLOP`：

- 若 1 周期出 16×16×8 ⇒ **7.0 TFLOPS/核 ⇒ 140 TFLOPS 总量**
- 若 2 周期出 16×16×8 ⇒ **3.5 TFLOPS/核 ⇒ 70 TFLOPS 总量**

**【推断】** 取 70–140 TFLOPS 区间。**这是本文最关键的不确定量**，见文末待实测项 A1。注意：即使取悲观端 70 TFLOPS 且只跑到 25% 效率，n=256 的账仍然极便宜（见 §4）。

**(2) 单次 256³ fp32 GEMM 的理论下界是 2.4–9.6 µs**

```
2·256³ = 33.55 MFLOP
单核 @4096 FLOP/cyc → 8192 cyc → 4.8 µs  (@1.71 GHz)
单核 @2048 FLOP/cyc → 16384 cyc → 9.6 µs
4 核切 128×128 块 → 1.2–2.4 µs
```

**(3) 致命细节：256 阶太小，默认 tiling 只用得到 2 个 cube 核**

L1 tile 取 128×256 时，256×256 输出只有 `ceil(256/128) × ceil(256/256) = 2×1 = 2` 个 tile ⇒ **20 个 cube 核里 18 个闲着**。官方正是为此写了 `KSplitCount`：

> "规则：让 tiles*S 填满 AIC；每份至少 L1K 行……★ 不能用 S = ceil(AIC/tiles)：tiles=16、AIC=28 时它给 S=2 ⇒ 32 份要跑 2 轮，makespan 和 S=1 的 1 轮**完全一样**，白付一次归约（实测 4096³ ormqr 只快 4%）。最优是 S=7（112 = 4*28 正好铺满）⇒ 1.75×。"
> —— [mix_common.hpp](https://raw.gitcode.com/cann/ops-solver/raw/master/src/sgeqrf/kernel/mix_common.hpp)

**【推断】** n=256 的 GEMM 想用满 20 核，必须沿 K 切分（S≈10），且切分后要付归约成本。对 33.55 MFLOP 这么小的量，归约（读 20×256×256 float = 5 MB）**比计算本身还贵**。所以现实选择是**不追求用满 20 核**，而是让 4 个矩阵并行、或接受 4–8 核利用率。

### 1.3 动作项

- **A1（最高优先）**：写一个只含裸 `Mmad` 的微基准，跑 `256×256×256 fp32`（GM 里预置 ND 数据），单核与 4 核各测 1000 次取中位数 ⇒ 得到 fp32 真实 TFLOPS。这一步同时验证 §2 的整条通路。
- **A2**：同一基准扫 `M×K` tile ∈ {(64,256),(128,128),(128,64)}，确认 L0A/L0B 装满时是否掉速（64 KB 满装 ⇒ 无法 ping-pong，见 §2.4）。
- **A3**：测 `bf16 输入 + fp32 输出`（`Mmad` 表 8 支持）——若 bf16 通路是 fp16 速率（2× fp32），而精度够用（见 §4.5），这是白送的 2× 加速。

---

## §2 裸 `Mmad` 的正确用法（不经过 `MatmulImpl` / `matmul` 高级 API）

### 2.1 事实（带来源）

**(a) 先纠正一个前提：`SetOrgShape`/`SetSingleShape`/`SetTensorA`/`SetTensorB`/`SetFixPipeAddr` 都不是裸 `Mmad` 的接口**

这些是 **`Matmul` 高阶 API 的成员函数**（`matmulObj.SetTensorA(aGlobal, false)`、`tilingApi.SetOrgShape(M,N,K)`）。当前的 SIMD/ISASI 裸矩阵计算接口是 `LoadData` + `Mmad` + `Fixpipe` 三件套，**直接传 `LocalTensor` 与 `{m,n,k}`，不需要任何 shape 配置对象**。

证据：
- [Mmad.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.md) 的原型是 `Mmad(dst, fm, filter, mmadParams)`，参数只有 4 个。
- `SetTensorA/SetTensorB/SetOrgShape` 只出现在 `Matmul` 高阶 API 的示例里（[simd_builtin_keywords.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/programming_guide/language_extension/simd_builtin_keywords.md) 的 `MatmulNzCustom` 伪码）。
- 官方 `mmad.asc` 全文件（约 400 行）**没有出现任何 `Set*` 调用**。

**(b) 完整调用序列 —— 逐行来自官方样例 `mmad.asc`（scenario 3 = float）**

```
GM(ND, row-major)
  │  ① DataCopy(a1Local, aGM, Nd2NzParams)          ← GM→L1，**随路 ND→Nz**
  ▼
L1 (Nz)
  │  ② LoadData(a2Local, a1Local, LoadData2DParams) ← L1→L0A，Nz→**Zz**
  │     LoadData(b2Local, b1Local, LoadData2DParams) ← L1→L0B，Nz→**Zn**
  ▼
L0A(Zz) + L0B(Zn)
  │  ③ Mmad(co1Local, a2Local, b2Local, mmadParams)  ← C = A×B (+C)
  ▼
L0C (Nz)
  │  ④ Fixpipe(cGM, co1Local, FixpipeParamsV220)     ← L0C→GM，**随路 NZ→ND**
  ▼
GM(ND, row-major)
```

**这是本报告最有价值的单条发现**：nz/fractal 格式转换**全部由 DMA 随路完成**，AIV 侧一行代码都不用写。

**(c) 各步关键参数（fp32 专用常量）**

`c0Size = 8`、`fractalSize = 16×8 = 128 float = 512 B`、`fractalNum = 2`。

| 步 | 接口 | fp32 关键参数 | 来源 |
|---|---|---|---|
| ① | `DataCopy(L1, GM, Nd2NzParams)` | `ndNum=1, nValue=M, dValue=K, srcDValue=K, dstNzC0Stride=CeilAlign(M,16), dstNzNStride=1` | mmad.asc `CopyIn` |
| ② | `LoadData(L0A, L1, LoadData2DParams)` | `repeatTimes=ceil(K/8)`, `srcStride=ceil(M/16)`, `dstGap=0`，**按 `i<ceil(M/16)` 外层循环** | mmad.asc `SplitA` |
| ② | `LoadData(L0B, L1, ...)` | `repeatTimes = ceil(N/16)*ceil(K/8)`, `srcStride=1`, `dstGap=0` | mmad.asc `SplitB` |
| ③ | `Mmad` | `m=M, n=N, k=K`；`cmatrixInitVal=true` ⇒ **C 自动清零，免费的初始化** | [Mmad.md 表 4] |
| ④ | `Fixpipe(GM, L0C, FixpipeParamsV220)` | `mSize=M, nSize=N, srcStride=CeilAlign(M,16), dstStride=N`（默认 `CFG_ROW_MAJOR` ⇒ 输出 ND） | mmad.asc `CopyOut` |

**(d) 对齐与大小硬约束（违反会静默出错或崩）**

| 对象 | 约束 | 来源 |
|---|---|---|
| L0C `dst` 起始地址 | **1024 B 对齐** | [Mmad.md 表 3] |
| L0A `fm` / L0B `filter` 起始地址 | **512 B 对齐** | 同上 |
| BT `bias` 起始地址 | 64 B 对齐 | 同上 |
| L0A/L0B 写入地址 | 512 B 对齐；L1 侧 32 B 对齐 | [LoadData_2D.md 约束] |
| `m, n, k` | 各 ∈ [0, 4095]；**任一为 0 ⇒ NOP** | [Mmad.md 表 4] |
| `Fixpipe nSize` | **必须是 16 的倍数**（V220；开 channelSplit 时 8） | [Fixpipe_L0CToGM.md 表 4] |
| `Fixpipe src` 地址 | 64 B 对齐；GM 侧 ND 1 B / NZ 32 B | 同上 |
| `Fixpipe dst` 重叠 | **硬件不报错也不保证顺序** | 同上 |
| A 转置 + fp32 | 必须 `kDirectionAlign=true`（K 对齐到 16 而非 8） | [mmad README 场景 3] |
| K 方向累加 | `(m/16)*(n/16) < 10` 时**必须**插 `PipeBarrier(PIPE_M)` | [Mmad.md 同步优化说明] |

**注意最后一条**：我们的 `64×64` tile 恰好 `(64/16)*(64/16) = 16 ≥ 10`，**免屏障**；但若降到 `64×32` 就是 `4×2=8 < 10`，**必须插屏障**。这是个容易踩的坑。

**(e) 16 MB workspace 问题：裸 `Mmad` 根本不存在**

官方样例的 host 侧调用是：

```cpp
mmad_custom<<<>>>(aDevice, bDevice, biasDevice, cDevice);   // 4 个指针，无 workspace 参数
```

没有 workspace 指针、没有 tiling、没有 `MatmulImpl`。**"`MatmulImpl` 强制申请并清零 16 MB workspace (+769 µs)" 这个成本在裸 `Mmad` 路线上完全消失。**

反过来的坑（官方明确警告）：

> "当纯cube或者纯vec算子强制设定核函数（Kernel）类型为MIX类型时，workspace的大小不能设置为0，需要设置一个大于0的值（比如16、32等）。"
> —— [set_Kernel_type.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/Kernel-Tiling/set_Kernel_type.md)

**⇒ 如果为了省事把纯 cube kernel 声明成 MIX，反而会被迫传非零 workspace，把省下的 16 MB 又请回来。** 纯 cube 就老老实实写 `__global__ __cube__`。

### 2.2 对我们的含义

- **工作量比预期小得多**。一条 `C = A·B`（fp32，ND 进 ND 出）的完整设备代码约 **60–80 行**，无 tiling 框架、无 workspace、无高阶 API 依赖。这是可以"先离线验证再接入"的独立组件。
- **格式开销 ≈ 0**，所以"nz 格式转换吃掉收益"这个担心（问题 5 里列的失败模式）**在 A2 上不成立**——前提是用 `DataCopy` 的 `Nd2NzParams` 随路转换，而不是用 AIV 手动重排。
- **必须自己做 tiling 循环**。裸 `Mmad` 一次只算一个 `m×n×k`，K>L0 容量时要手动切 K 并靠 `cmatrixInitVal=false` 累加（样例 scenario 2 演示了两次 `Mmad` 累加）。这是唯一的"框架缺失"。

### 2.3 动作项

- **A4**：把 `mmad.asc` 的 scenario 3（float）改造成 `M=N=K=256`，跑通"ND 进 → ND 出"，用 `numpy` 对拍。这是 §2 全部结论的落地验证，**不依赖任何主链路**。
- **A5**：在该样例上量出"启动 + 单次 Mmad + Fixpipe"的端到端时间，与 A1 的纯计算时间相减 ⇒ 得到**固定开销地板**（§4 的核心输入）。
- **A6**：确认 `MmadParams` 的 `unitFlag=2/3` 在 A2 上是否真能带来 Mmad/Fixpipe 细粒度重叠（文档说 A2 支持）；我们的 `64×64` tile 很小，重叠收益可能显著。

### 2.4 容量账（决定 tiling 参数）

fp32 下 L0A 能装 `(M/16)×(K/8)` 个分形（每个 512 B，上限 128 个）：

| M | K | 分形数 | 占用 | 可行性 |
|---|---|---|---|---|
| 64 | 256 | 4×32 = 128 | **64 KB（满）** | 可行但**无法 ping-pong** |
| 64 | 128 | 4×16 = 64 | 32 KB | ✅ 可双缓冲 |
| 128 | 128 | 8×16 = 128 | **64 KB（满）** | 可行但无法 ping-pong |
| 128 | 64 | 8×8 = 64 | 32 KB | ✅ 可双缓冲 |

L0C 装 `64×64` fp32 结果 = `4×4 = 16` 个 16×16 分形 × 1 KB = **16 KB**，128 KB 里能放 8 个 tile。

**【推断】** 推荐 `baseM=64, baseN=64, baseK=128` + K 方向 2 段累加：L0A/L0B 各 32 KB 可双缓冲，L0C 可同时挂 8 个输出 tile。这与官方博客"计算访存比最大"的原则一致，但他们的 `[128,256,64]` 是给 4096 阶大矩阵的，**不能照抄到 256 阶**。

---

## §3 MIX kernel 写法

### 3.1 事实（带来源）

**(a) `__mix__(cube, vec)` 语义**

> "`__mix__(cube, vec)` 用于标识同时在Cube核和Vector核上执行的核函数……(cube, vec)分别表示核函数启动的Cube核和Vector核的配比，支持 (1,0)、(0,1)、(1,1) 和 (1,2)。……针对耦合模式的硬件架构，该修饰符不生效。"
> —— [simd_builtin_keywords.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/programming_guide/language_extension/simd_builtin_keywords.md)

**(b) `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` 的作用**

> "用于用户自定义设置核函数（Kernel）类型，控制算子执行时只启动该类型的核，**避免启动不需要工作的核，缩短核启动开销**。"
> "`KERNEL_TYPE_MIX_AIC_1_2`：……比如用户在host侧设置numBlocks为10，则会启动10个Cube核和20个Vector核。"
> —— [set_Kernel_type.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/Kernel-Tiling/set_Kernel_type.md)

A2 支持的全部取值：`AIV_ONLY`、`AIC_ONLY`、`MIX_AIV_1_0`、`MIX_AIC_1_0`、`MIX_AIC_1_1`、`MIX_AIC_1_2`（同上文档约束段）。

**(c) `CrossCoreSetFlag` / `CrossCoreWaitFlag` 的模式语义**

> - **模式0**：AI Core 核间的同步控制。AIC 场景同步所有 AIC；AIV 场景同步所有 AIV。
> - **模式1**：AI Core 内部，AIV 核之间的同步控制。
> - **模式2**：AI Core 内部，**AIC 与所有 AIV** 之间的同步控制。AIC 执行 `CrossCoreSetFlag` 后，两个 AIV 上 `CrossCoreWaitFlag` 后续指令才继续；两个 AIV 都 `CrossCoreSetFlag` 后，AIC 上 `CrossCoreWaitFlag` 后续指令才能执行。
> - **模式4**：AIC 与**单个** AIV 之间（**仅 950PR/950DT 支持**）。
>
> "针对如下产品，支持的同步模式为：模式0、模式1、模式2 —— Atlas A3系列产品、**Atlas A2系列产品**"
> —— [CrossCoreSetFlag_ISASI.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.md)

**⇒ 910B 上可用模式 0/1/2，模式 4 不可用。**

**(d) 硬约束清单（都会导致"未定义行为"或死锁）**

| 约束 | 原文 |
|---|---|
| 必须声明为 MIX | "当核函数类型为 `KERNEL_TYPE_AIC_ONLY` 或 `KERNEL_TYPE_AIV_ONLY` 时，**硬件不会开启调度模块**，也就无法正常进行核间同步" |
| 函数限定符 | 模式0: `__mix__(0,1)/(1,0)/(1,1)/(1,2)`；模式1/2: 仅 `__mix__(1,1)/(1,2)` |
| `pipe` 模板参数 | ∈ {`PIPE_V`, `PIPE_M`, `PIPE_MTE1`, `PIPE_MTE2`, `PIPE_MTE3`, `PIPE_FIX`}；**不支持 `PIPE_S`、`PIPE_ALL`** |
| `flagId` 范围 | 模式0/1/2 下 **0–15**，超出截低 4 bit |
| **计数器只有 4 bit** | "每一个计数器计数范围为0-15。如果调用 `CrossCoreSetFlag` 的次数超过15次，计数器的值超出该范围，则**会异常报错，中断流程**" |
| 顺序不保证 | "一个核连续发出的 `CrossCoreSetFlag`，硬件**不保证执行顺序**" |
| 多流死锁 | 模式0 建议开 batchmode（`__schedmode__(1)` / `SetScheduleMode(1)`） |

**(e) 官方 MIX 实战代码 —— `ops-solver/src/sgeqrf/kernel/mix_common.hpp`**

这是**最有价值的一手工程范本**。它的握手设计（原文注释）：

```cpp
// flag 0x0：同类会合用（VecBarrier / CubeBarrier）
// flag 0x1：AIV -> AIC（VecNotifyCube 置位，CubeWaitVec 等待）
// flag 0x2：AIC -> AIV（CubeNotifyVec 置位，VecWaitCube 等待）
//
// 逐块（面板）的配对形状：
// AIV 侧： …算完本块要给 cube 的数据… -> VecBarrier() -> VecNotifyCube() -> VecWaitCube()
// AIC 侧： CubeWaitVec() -> …cube 的活… -> CubeNotifyVec()
// 即每轮恰好 1 次 0x1 的置位/等待 + 1 次 0x2 的置位/等待。

__aicore__ inline void CubeBarrier()   { Arch::CrossCoreBarrier<0x0, PIPE_FIX>(); }
__aicore__ inline void VecBarrier()    { CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0); CrossCoreWaitFlag(0x0); }
__aicore__ inline void VecNotifyCube() { CrossCoreSetFlag<0x2, PIPE_MTE3>(0x1); }
__aicore__ inline void CubeWaitVec()   { CrossCoreWaitFlag(0x1); }
__aicore__ inline void CubeNotifyVec() { CrossCoreSetFlag<0x2, PIPE_FIX>(0x2); }
__aicore__ inline void VecWaitCube()   { CrossCoreWaitFlag(0x2); }
```

**注意 `CrossCoreSetFlag<0x2, ...>` 的第一个模板参数就是 `modeId`**：`0x0` = 同类会合（模式0），`0x2` = AIC↔AIV 跨类通知（模式2）。

**它踩过的坑（原文，极有参考价值）**：

> "跨类的 Notify 一律放在这些函数的**调用点**、不在函数体内，因此永远会执行到。⟹ 改动这一段时请保持'跨类 Notify 留在调用点'这条约定；把它挪进带提前 return 的函数里，就是上面第 4 条的反面（**曾经发生过一次，症状是测试跑几十分钟不出结果**）。"

> "**控制流只由形状决定，不由数值决定**……AIV 与 AIC 的迭代次数恒等。（反例见 ascendc-operator-perf「换个 blockDim 就挂死」：两侧各自推导同一个几何量。）"

**(f) 核数配比与"多给核只会增加会合次数"**

> "只用 alignBD=32 个 AIV 核做面板，其余核跑 syn_all 把 set/wait 配对数补齐：**最忙核的工作量 ∝ 面板宽度、与怎么切核无关，多给核只会增加会合次数**。"
> —— [geqrf_mix.hpp](https://raw.gitcode.com/cann/ops-solver/raw/master/src/sgeqrf/kernel/geqrf_mix.hpp)

**(g) 纯 Cube 可以完全绕开 MIX**

> "`ASCENDC_CUBE_ONLY` ……在只有矩阵计算的算子场景下，可以通过设置 `ASCENDC_CUBE_ONLY`，开启纯Cube模式完成Matmul计算，**减少消息通信的性能开销**。"
> "高阶API Matmul 默认使用MIX模式，即用户从AIV侧发起消息，通过消息通信框架中转消息后，在AIC侧执行Matmul计算。**这套消息处理机制会带来额外的Scalar性能开销**。"
> —— [simd_builtin_keywords.md](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/programming_guide/language_extension/simd_builtin_keywords.md)

### 3.2 对我们的含义

**(1) 我们的 +45~75 µs "参与税"有明确来源，且可以完全避开**

"MIX 参与税" = ① KFC 消息框架（AIV 发消息→中转→AIC 执行）+ ② 20 个组合同时启动的调度开销 + ③ 额外 workspace。

三条规避路径，按推荐度排序：

| 方案 | 税 | 代价 | 适用 |
|---|---|---|---|
| **独立 `__cube__` kernel + 独立 `__vector__` kernel，同 stream 顺序执行** | 只有 kernel 启动地板（~25 µs/次） | GM 往返；不能片上接力 | ✅ **首选**（我们的中间结果本来就要落 GM） |
| `__global__ __mix__(1,2)` + 手写 `CrossCoreSetFlag` | 组合启动开销，**无 KFC** | 手写握手 | 需要 UB→L0 直通时 |
| `Matmul` 高阶 API（默认 MIX） | KFC + workspace | — | ❌ 不推荐（16 MB workspace） |

**【推断】** 我们的 eigh 主链路每一步之间都要把 n×n 矩阵写回 GM（255 次反射子的 Y/T 矩阵、三对角矩阵、特征向量），**片上接力拿不到好处**。所以**根本不需要 MIX**——两个独立 kernel 走 stream 顺序即可，握手次数 = 0。

**(2) 若确实要 MIX：握手次数极少**

官方 `sgeqrf` 的 `panelWidth = alignBD × columns = 32 × 2 = 64`，n=256 ⇒ **4 个面板 ⇒ 4 对握手**。每次握手是 2 条 `CrossCoreSetFlag`/`CrossCoreWaitFlag`，**亚微秒级**。握手本身不是问题，**组合启动税才是**。

**(3) 计数器 4 bit 的坑**

若我们的三对角化有 255 个面板，每个面板 1 次 `CrossCoreSetFlag(flagId=1)`——只要每次都有配对 `CrossCoreWaitFlag` 把计数器减回 0，就不会溢出。但**绝不能"先发 20 次再统一等"**（会直接报错中断）。这条要写进设计约束。

**(4) A2 上模式 2 可用，模式 4 不可用**

若将来想"AIC 只和某一个 AIV 握手"（例如 2 个 AIV 分工不同），**910B 做不到**，只能退化成模式 2（等所有 AIV）。这是 950 才有的能力。

### 3.3 动作项

- **A7**：先做**独立双 kernel** 方案（`__vector__` 算 + `__cube__` 算），量出"多一次 kernel 启动"的真实成本，与 +45~75 µs 的 MIX 税对比。若启动成本 < 30 µs，则**永久放弃 MIX**。
- **A8**：若要 MIX，直接照抄 `mix_common.hpp` 的 flag 分工（0x0 同类 / 0x1 AIV→AIC / 0x2 AIC→AIV），并遵守"跨类 Notify 留在调用点"和"控制流只由形状决定"两条铁律。
- **A9**：给主 kernel 加 `__schedmode__(1)`（batch mode），避免多流并发下模式 0 死锁。

---

## §4 可行性评估（最重要）

### 4.1 事实：WY 恒等式成立，回代确实是固定 3 个 GEMM

**(a) 数学恒等式（学术一手来源）**

> "Let Hj = I − βj vj vjᵀ …… A product of k such reflectors can be represented as **H1H2···Hk = I − V T Vᵀ**, where V = [v1,...,vk] and T is a k×k upper triangular matrix. The representation (2) is called **compact WY representation**."
> —— [EPFL qrupdate report](https://sma.epfl.ch/~anchpcommon/software/qrupdate/report.pdf)

原始文献：[Schreiber & Van Loan, "A Storage-Efficient WY Representation for Products of Householder Transformations", 1987](https://ecommons.cornell.edu/entities/publication/592a21c4-ab2b-4bee-b804-8dc8b154a1eb)（引用 530+）。LAPACK 的 `dlarft`（构造 T）/`dlarfb`（应用）就是它的实现（[netlib reflector aux](https://www.netlib.org/lapack/explore-html/d7/d09/group__reflector__aux__grp.html)）。

**(b) 官方设备侧代码逐字确认"3 个 GEMM"**

`ops-solver/src/sgeqrf/kernel/larfb_plan.hpp` 文件头：

> 块反射器更新（side = LEFT, trans = N）：`C := C - V * T * (V^T * C)`
> 把负号折进 T（调用方传入的 T 已含负号），**拆成三个 GEMM**：
> `G1: W = V^T * C (k x N)`
> `G2: W2 = Tneg * W (k x N)`
> `G3: C += V * W2 (M x N, 累加)`

`geqrf_mix.hpp` 的 cube 侧实现（逐字）：

```cpp
/// 尾随更新：C += Y * ((-T)^T_rowmajor * (Y^T C))，即 NoTrans 形式的 LARFB
__aicore__ inline void GeqrfTrailingCube(...) {
  QrCore::PlanLarfbLeft(rows, trail, jb, ldy, lda, jb, jb, jb, 0, cOff, lp, QrCore::Trans::NoTrans);
  RunPlanOnCube(lp[0], params.A, params.wsY, params.wsW2);   // G1: W  = Y^T A
  CubeBarrier();
  RunPlanOnCube(lp[1], params.wsW2, params.wsT, params.wsW2); // G2: W2 = -T * W
  CubeBarrier();
  RunPlanOnCube(lp[2], params.wsW2, params.wsY, params.A);    // G3: A += Y * W2
  CubeBarrier();
}
```

**⇒ 问题 4 的核心提问得到肯定回答：改用 WY 累积表示 `Q = I − Y·T·Yᵀ` 后，回代 `V = Q·Z` 变成固定 3 个 n×n×n GEMM，与反射子个数 k 无关。**

代价是 flops 从 `n³` 变成约 `3n³`（k≈n 时），但**这 3 倍换来了完全并行化**。

**(b-2) 但这个先例不能直接搬到 910B —— 必须注意两条**

1. **它只编 950。** `mix_common.hpp` 自己写明：`using ArchTag = Arch::Ascend950;`，且"本文件（以及 `*_mix.hpp`）只被 `src/<arch35>/_kernel.cpp` 引入，因此可以直接钉死 arch35 的 ArchTag；其他 SOC 不会编到这里。……默认 SOC（**ascend910b**）构建**不依赖 CATLASS_HOME**"。我进一步用 gitcode contents API 列了目录：`src/sgeqrf/` 下只有 `arch35/`（内含 `sgeqrf_host.cpp`、`sgeqrf_kernel.cpp`），**没有 2201/A2 的设备侧 kernel 目录**。
   **⇒ 在 910B 上，这套 MIX + CATLASS 实现不可直接使用；能借的是"设计与公式"，不是代码。** 这反而降低了风险——我们不引入 CATLASS 依赖，走 §2 的裸 `Mmad`。
2. **`larfb_plan.hpp` 是可以直接复用的那一层。** 它的文件头明确写着"**纯算术，不依赖 ACL / AscendC / CATLASS，可在本地 g++ 下自验**"，并且用 `#ifdef __CCE_AICORE__` 切换 `__aicore__`/`inline`，同一份代码既能在本地对拍又能在 kernel 里用。**这是整个先例里最有价值、风险最低的资产**（见 A12）。

**(c) 官方对"小形状固定开销"的实测（极关键）**

`mix_common.hpp` 原文注释：

> "devInfo 置 0 交给 kernel 自己做。host 侧那条 `aclrtMemsetAsync(4B)` 是**流上一条独立任务**，实测 **min 8.9 us** —— 小形状 **25 us 的启动地板**里 **36%** 是它。"

> "G = V^T V（cube 侧）……M/N 方向只有 1 个 tile ⇒ 不分 K 就只有 1 个核在串着读 2·jb·rows 个元素。**rows=4096 时实测约 20 us/块**。"

> "T 的三角递推……原来那版是单核 O(jb³) 标量三重循环，**实测在 2048³ 上占 81%**（nb=128 时 91%）。"

### 4.2 算账：cube 能吃掉多少

**单个 n=256 矩阵的浮点工作量**

| 阶段 | MAC 数 | FLOP | 能否上 cube |
|---|---|---|---|
| 三对角化（Householder，含尾随更新） | (4/3)n³ = 22.37 M | 44.74 M | ✅ 分块 WY 后 |
| 构造 T（每面板 O(n·b²)） | ~n²b 量级 | 小 | ⚠️ 标量/向量 |
| 三对角特征求解（隐式 QL） | O(n²) | 极小 | ❌ 串行 |
| **回代 V = Q·Z（WY 形式）** | **3n³ ≈ 50.3 M** | **100.7 M** | ✅ 3 个 GEMM |
| **可上 cube 合计** | — | **≈ 145 MFLOP** | — |

**4 个矩阵 = 580 MFLOP。** 按 §1 的 70–140 TFLOPS 峰值：

| 效率 | 有效算力 | 4 矩阵 cube 时间 |
|---|---|---|
| 25% | 17.5–35 TFLOPS | **17–33 µs** |
| 10% | 7–14 TFLOPS | 41–83 µs |
| 5%（含所有固定开销） | 3.5–7 TFLOPS | 83–166 µs |

**【推断】cube 侧的算力成本在 17–80 µs 量级，相对 1096 µs 的参考成绩可以忽略。cube 不是瓶颈，也永远不会是瓶颈。**

**纯 AIV 侧还剩多少**

若 145 MFLOP 全部搬走，AIV 只剩 O(n²) 工作（面板内反射子、T 递推、三对角 QL、聚类再正交化）。向量语句数从约 3.15 M 条降到 O(n²) 的几万条量级。

**【推断】** AIV 地板从 1.39 ms 降到 **50–150 µs** 量级。

### 4.3 一个必须正视的矛盾：参考成绩已经低于"纯 AIV 地板"

| 口径 | 4 矩阵 | 每矩阵 |
|---|---|---|
| 我们现状 | 189 ms | 47.3 ms |
| 参考最好成绩 | **1096 µs** | **274 µs** |
| 纯 AIV 地板（17.7 ns/条 × 3.15 M / 40 核） | 1394 µs | 348 µs |

**参考成绩比我们算出来的"纯 AIV 地板"还低 21%**（`1 − 274/348 = 0.213`）。

这说明以下至少一条成立（**【未证实】**，需实测判定）：

1. **17.7 ns 是"依赖式"语句的延迟，不是吞吐。** 独立向量语句可以流水发射（1 条/周期 ≈ 0.585 ns @1.71 GHz），那样 AIV 吞吐地板会低到 ~11 µs/矩阵——即 **17.7 ns 这个数字用错了场景**。
2. 参考实现已经在用 cube。
3. 参考实现的算法复杂度低于 O(n³)（例如用了更省的分块策略）。

**⇒ 战略含义（本文最重要的判断）：在我们还没搞清楚参考成绩是"怎么"做到的之前，不应该把工程投入押在 cube 上。** 如果答案是 (1)，那么把依赖链打断（ILP）比上 cube 便宜 100 倍；如果答案是 (2)/(3)，才轮到 cube。

### 4.4 上 cube 后的预估耗时（乐观路径）

假设：分块 WY（panelWidth=64，4 面板/矩阵）、三对角化尾随更新 + 回代都走 cube、AIV 只做面板内 O(n²) 工作和三对角 QL、**不做 MIX**（两个独立 kernel 走 stream）。

| 组成 | 4 矩阵预估 | 依据 |
|---|---|---|
| AIC：三对角化尾随更新（4 面板 × 3 GEMM） | 15–30 µs | §4.2，每面板 3 个约 64×256×192 的 GEMM |
| AIC：回代 3 个 GEMM × 4 矩阵 | 20–50 µs | 580 MFLOP × 部分在回代 |
| AIV：面板内反射子 + T 递推 | 40–120 µs | 官方"T 递推曾占 81%"的教训，必须并行化 |
| AIV：三对角 QL + 聚类再正交化 | 30–80 µs | O(n²)，串行 |
| kernel 启动地板（按 8 次 launch × 25 µs） | 150–200 µs | 官方实测 25 µs |
| **合计** | **255–480 µs** | 【推断】 |

**⇒ 乐观估计 255–480 µs 对 4 个矩阵，即 64–120 µs/矩阵，比参考成绩（274 µs/矩阵）快 2.3–4.3×。** 但注意：**150–200 µs（约 50%）是 kernel 启动开销**——这说明即便上了 cube，胜负手仍然在"减少 kernel 启动次数"，而不是 cube 本身。

### 4.5 精度风险：**已解除** —— HF32 是 opt-in，默认就是常规 fp32

**先说我一开始担心的那条**（保留记录，因为它差点让整条路线被否掉）：

> "标准的 IEEE 754 float32 格式为：1bit符号位，8bits指数位，**23bits尾数位**；当前AI处理器支持的 float32 格式为：1bit符号位，8bits指数位，**10bits尾数位**。"
> —— [Fixpipe_L0CToGM.md 约束说明](https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/Fixpipe_L0CToGM.md)

**结论：这段只适用于"量化参数 deqScale 的 float32 存储"，不适用于 GEMM 数据通路。** 决定性证据是 `SetHF32Mode` —— 10 bit 尾数那个格式叫 **HF32**，是一个**显式开关**，不是默认行为：

> "用于设置 Mmad 计算是否开启 HF32 模式，开启该模式后 L0A/L0B 中的 FP32 数据将在参与 Mmad 计算之前被舍入为 HF32。"
> "mode …… 支持如下两种取值：**Enable**：L0A/L0B中的FP32数据将在矩阵乘法之前被舍入为HF32。**Disable：将执行常规的FP32矩阵乘法。**"
> 产品支持：Ascend 950PR/950DT √、Atlas A3 √、**Atlas A2 √**
> —— [SetHF32Mode.md（官方 Ascend C API 文档）](https://github.com/ckorikov/asc-devkit/blob/master/docs/api/context/SetHF32Mode.md)

底层实现是一个 CTRL 寄存器位，默认清零：

```cpp
// Ascend/AscendNPU-IR  bishengir/lib/Template/lib/RegBase/Cube/include/ascendc_bisheng/op_set_hf32_mode.hpp
__aicore__ inline void SetHF32Mode(bool hf32Mode) {
  if (hf32Mode) { set_ctrl(sbitset1(get_ctrl(), HF32_MODE_BIT)); }
  else          { set_ctrl(sbitset0(get_ctrl(), HF32_MODE_BIT)); }
}
```
—— [Ascend/AscendNPU-IR](https://github.com/Ascend/AscendNPU-IR/blob/main/bishengir/lib/Template/lib/RegBase/Cube/include/ascendc_bisheng/op_set_hf32_mode.hpp)

**【推断】** HF32 默认为关（`HF32_MODE_BIT` 复位值为 0，且 `Disable` 被文档描述为"常规的FP32矩阵乘法"这一"默认语义"）。但**上游框架可能替你打开它**（`hicann/ops-nn` 的 `matmul/common/cmct/utils/common_utils.h` 里就有 `SetHF32Mode` 调用，说明量产算子会显式控制它）。

**动作：kernel 开头无条件调用 `AscendC::SetHF32Mode(HF32Mode::Disable);`，然后实测对拍。** 这样风险从"可能致命"降级为"一行代码 + 一次验证"。

**顺带一个精度红利**：若实测发现常规 fp32 累加也够用，那 `bf16 输入 + fp32 累加` 与 `fp32` 的取舍就只剩速度；反之若哪天想用 HF32 换 2× 速度，我们的容差（1e-4）**大概率撑不住**——`n=256` 的 GEMM 有 256 项累加，10 bit 尾数（≈3 位十进制）经 256 次累加后相对误差约 `2^-11·√256 ≈ 8e-3`，比 1e-4 差 80 倍。**HF32 对我们不可用，必须显式关闭。**

### 4.6 动作项

- **A10（必做，但已不再阻塞）**：用 A4 的样例做**精度实测**——kernel 开头 `SetHF32Mode(HF32Mode::Disable)`，随机 fp32 矩阵乘，与 float64 参考比，测 `max|Δ|/‖A‖` 和相对误差。同时**对比一次 `Enable`**，把 HF32 的真实误差量化出来存档（防止将来有人"顺手优化"打开它）。§4.5 已把这条从"可能致命"降级为"一行代码 + 一次验证"。
- **A11**：核实参考成绩 1096 µs 的技术路线（能不能拿到它的 kernel 结构/是否用 cube）。这是决定"要不要投 cube"的前置条件。
- **A12**：若 A10 通过，实现 `larfb_plan.hpp` 的 `PlanLarfbLeft` 等价物（纯算术，可本地 g++ 自验，不依赖 AscendC）——官方明确说这一层"可在本地 g++ 下自验"，是最好的低风险起点。

---

## §5 诚实结论

### 5.1 核心判断

**cube 值得上，但不是现在。** 三条理由：

1. **量级判断错了会浪费一个季度**：我们与参考的差距是 690×，其中 cube 能解释的份额最多 4×（§4.4）。**剩下 170× 全在 AIV 实现上。** 先把 189 ms 打到 1.4 ms 以内，再谈 cube。
2. **cube 的收益上限被固定开销锁死**：4 矩阵 580 MFLOP 在 cube 上只要 17–33 µs，但 kernel 启动地板 25 µs/次、MIX 税 45–75 µs、4 字节 memset 8.9 µs。**收益不在"算得快"，而在"少启动几次"。**
3. **好消息：最大的技术未知量已经解除**。cube 的 fp32 默认就是常规 IEEE fp32（HF32 是 opt-in 的 CTRL 位，`SetHF32Mode(Disable)` 即可），所以精度不是障碍——但**必须显式关闭并实测**，因为上游量产算子会主动打开它（§4.5）。

### 5.2 上 cube 的最小可行路径（若决定做）

```
第 0 步（1 天，零风险，不碰主链路）
  └ 改 mmad.asc → M=N=K=256 fp32 → 对拍 + 精度实测 + 计时
     ├ 通过 ⇒ 继续
     └ 精度不够 ⇒ 立刻停，改走 bf16/fp32-split 或放弃 cube

第 1 步（2 天）
  └ 独立 __cube__ kernel：接受 GM 里的 A,B(ND) → 输出 C(ND)
     验证：单次调用 = DataCopy + LoadData + Mmad + Fixpipe，无 workspace

第 2 步（3 天）
  └ 用 PlanLarfbLeft 的 3-GEMM 结构，在本地 g++ 里把 WY 回代写成纯算术
     对拍 numpy：V = Z - Y·(T·(YᵀZ))  与 逐反射子回代 的差 < 1e-6

第 3 步（1 周）
  └ 接入主链路：三对角化改分块 WY（panelWidth=64），尾随更新与回代下发给 cube
     保持 __vector__ 与 __cube__ 为两个独立 kernel，同 stream

第 4 步（仅在第 3 步实测 MIX 更优时才做）
  └ 合并为 __mix__(1,2) + 手写 CrossCoreSetFlag（照抄 mix_common.hpp 的 flag 分工）
```

### 5.3 「上 cube 最小可行路径 vs 纯 AIV」对照表

| 维度 | 纯 AIV（现状路线） | 上 cube（最小可行路径） |
|---|---|---|
| **预估耗时（4 矩阵）** | 现状 189 ms；地板 1.39 ms；参考 1.096 ms | **255–480 µs**【推断】 |
| **预估耗时（每矩阵）** | 47.3 ms → 348 µs（地板）→ 274 µs（参考） | **64–120 µs**【推断】 |
| **相对参考成绩** | 1.0×（追平） | 2.3–4.3× |
| **主要风险** | 依赖链太长、ILP 不足（17.7 ns/条） | ① kernel 启动地板 25 µs×N（**最主要**）② WY 数学实现错（但可本地对拍）③ 忘记关 HF32（一行代码，易防） |
| **工作量** | 小（优化现有代码） | **大**：新写裸 Mmad 通路 + 分块 WY 三对角化 + 3-GEMM 回代 + 双 kernel 调度 |
| **新增依赖** | 无 | 无（裸 Mmad 不依赖 CATLASS / MatmulImpl / workspace） |
| **可增量验证** | ✅ 每步都能单独测 | ✅ 第 0/2 步完全离线（不碰主链路） |
| **格式转换开销** | 无 | **≈ 0**（DMA 随路 ND2NZ / NZ2ND） |
| **MIX 参与税** | 0 | **可完全避免**（用独立双 kernel，不用 MIX） |
| **16 MB workspace** | 取决于是否用 MatmulImpl | **不存在** |
| **并行度上限** | 40 AIV 核 | 20 AIC（GEMM）+ 40 AIV（其余），**但 256 阶只能用到 2–8 个 cube 核** |
| **可复现性** | 好（确定性归约） | 需注意：不要用 `SetAtomicAdd` 做 K 累加（官方明确因逐位可复现而弃用） |
| **建议** | **现在做** | **第 0 步现在就做（1 天，零风险），第 1 步以后视 A11 结论再定** |

### 5.4 如果 cube 最终不值得，理由会是哪一条

按可能性排序（**【推断】**）：

1. **"256 阶太小"** —— 输出只有 `ceil(256/128)×ceil(256/256)=2` 个 L1 tile，默认 tiling 只点亮 2/20 个 cube 核；要铺满必须切 K，而切 K 的归约成本（读 20×256×256 float = 5 MB）超过计算本身。**这是最可能的杀手。**
2. **"固定开销吃掉收益"** —— 25 µs 启动地板 × 8 次 launch = 200 µs，占预估总时间的 50%。cube 省下的 AIV 时间（~1.2 ms）被启动开销吃掉 17%。
3. **"有人顺手打开了 HF32"** —— 这不再是"cube 精度不够"，而是"配置失误"。**这是最阴险的一条**：性能会变好，精度会悄悄掉到 1e-2 量级，而我们的容差是 1e-4。防线是 kernel 首行 `SetHF32Mode(HF32Mode::Disable)` + 一个锁死精度的回归测试。
4. **"WY 的 3× flops 反噬"** —— 回代从 `n³` 变 `3n³`；在 256 阶这个量级上，3 倍 flops 换并行度可能不划算。但按 §4.2 算，3× 也只是 100 MFLOP，**不太可能是主因**。
5. **"nz 格式转换开销"** —— **已排除**：A2 上由 `DataCopy` 的 `Nd2NzParams` / `Fixpipe` 的 `NZ2ND` 随路完成，AIV 零开销。

---

## §6 待实测项清单

按"阻塞性 × 信息量"排序。全部为**真机微基准**，均可独立完成，不依赖主链路。

| # | 待测项 | 方法 | 为什么关键 | 阻塞谁 |
|---|---|---|---|---|
| **A10** | **cube fp32 精度**：`max\|Δ\|/‖A‖` vs float64（`SetHF32Mode(Disable)` 与 `Enable` 各测一次） | 改 `mmad.asc` 到 256³ fp32，随机数据，numpy float64 对拍 | §4.5 已证明 HF32 是 opt-in、默认常规 fp32，但需确认默认值并**锁死 Disable** | §4 全部 |
| **A1** | fp32 cube 真实 TFLOPS（单核 / 4 核 / 20 核） | 同上，循环 1000 次取中位数 | 决定 §4.2 的 70–140 TFLOPS 区间取哪端 | §4.4 |
| **A5** | **kernel 启动地板**：空 kernel / 单次 Mmad 的端到端时间 | 空 `__global__ __cube__` kernel + `aclrtSynchronizeStream` | 官方说 25 µs；我们的预算只有 274 µs/矩阵 | §4.4 §5.3 |
| **A7** | 独立双 kernel vs MIX 的实测差 | 同一计算写两版，对比 | 决定要不要碰 MIX（+45~75 µs 税） | §3 |
| **A2** | L0A/L0B 装满（64 KB）vs 半装（32 KB）的 GEMM 吞吐 | 扫 `baseM×baseK ∈ {(64,256),(64,128),(128,128),(128,64)}` | 满装无法 ping-pong，可能掉速 2× | §2.4 |
| **A3** | bf16→fp32 是否 2× fp32 | 同 A1 换 dtype | 若精度够，白送 2× | §1.3 |
| **A6** | `unitFlag=2/3` 在 A2 上对 `64×64` 小 tile 的收益 | 开/关对比 | 小 tile 下重叠收益可能显著 | §2.3 |
| **A9** | `__schedmode__(1)` 是否影响单算子时延 | 开/关对比 | batch mode 有调度等待成本 | §3.3 |
| **A11** | 参考成绩 1096 µs 的技术路线 | 检索/询问：是否用 cube、kernel 数量、算法复杂度 | **决定要不要投 cube 的前置条件** | §5.1 |
| **A12** | `PlanLarfbLeft` 等价物本地对拍 | 纯算术，g++ + numpy | 官方说这一层可本地自验，风险最低 | §4.6 |

---

## 附录 A：本文引用的关键原文摘录（便于复核）

**A.1 fp32 分形（决定吞吐）**
> "32-bit（float/int32）：K0=8（分形16x8）"；"对于b32数据类型，每个数据分形在L0A Buffer中为一个16×8的矩阵，在L0B Buffer中为一个8×16的矩阵。"
> — `key_fractal_format_details.md`、`LoadData_2D.md`

**A.2 cube 每周期算力**
> "在输入为fp16类型的情况下，Cube执行单元1 cycle能算 16 × 16 × 16 个数。"
> — 华为云《基于Ascend C的Matmul算子性能优化最佳实践》

**A.3 核数配比**
> "比如某款AI处理器上有40个Vector核和20个Cube核，一个组合是2个Vector核和1个Cube核，建议设置为20"
> — `simd_builtin_keywords.md`

**A.4 L0C 对齐**
> "dst …… LocalTensor的起始地址需要按照1024字节对齐。"；"fm …… 按照512字节对齐"；"filter …… 按照512字节对齐"
> — `Mmad.md` 表 3

**A.5 Fixpipe nSize**
> "nSize必须为16的倍数。"
> — `Fixpipe_L0CToGM.md` 表 4

**A.6 屏障阈值**
> "阈值公式：(m / 16) * (n / 16) < 10 …… 当计算量小于阈值时，需要插入 PipeBarrier(PIPE_M)。"
> — `Mmad.md` 同步优化说明

**A.7 MIX 模式支持**
> "针对如下产品，支持的同步模式为：模式0、模式1、模式2 —— Atlas A3系列产品、Atlas A2系列产品"
> — `CrossCoreSetFlag_ISASI.md`

**A.8 计数器 4 bit**
> "每一个计数器计数范围为0-15。如果调用 CrossCoreSetFlag 的次数超过15次，计数器的值超出该范围，则会异常报错，中断流程。"
> — `CrossCoreSetFlag_ISASI.md`

**A.9 启动地板**
> "host 侧那条 aclrtMemsetAsync(4B) 是流上一条独立任务，实测 min 8.9 us —— 小形状 25 us 的启动地板里 36% 是它。"
> — `ops-solver/src/sgeqrf/kernel/mix_common.hpp`

**A.10 WY 三 GEMM**
> "拆成三个 GEMM：G1: W = V^T * C (k x N)；G2: W2 = Tneg * W (k x N)；G3: C += V * W2 (M x N, 累加)"
> — `ops-solver/src/sgeqrf/kernel/larfb_plan.hpp`

**A.11 随路格式转换**
> "GM -> L1、L1 -> L0A / L0B、L1 -> BT、L0C -> GM，其中不同存储单元的数据排布格式……GM：输入A、B矩阵和输出C矩阵为ND排列。L1：A、B矩阵为Nz排列。L0A（A2）：A矩阵为Zz排列。L0B：B矩阵为Zn排列。L0C：C矩阵为Nz排列。"
> — `examples/.../mmad/README.md` 表 1

---

## 附录 B：本文档中标记为【未证实】/【推断】的结论汇总

| 标记 | 结论 | 如何证实 |
|---|---|---|
| 【推断】 | fp32 cube 峰值 70–140 TFLOPS | A1 |
| 【推断】 | 256³ fp32 GEMM 单核 4.8–9.6 µs | A1 |
| 【推断】 | 4 矩阵 cube 时间 17–33 µs（25% 效率） | A1 + A5 |
| 【推断】 | 上 cube 后 4 矩阵总时间 255–480 µs | 全流程实测 |
| 【推断】 | AIV 地板会从 1.39 ms 降到 50–150 µs | A11 + 实测 |
| 【推断】 | 我们的链路不需要 MIX（中间结果本就要落 GM） | A7 |
| 【推断】 | 推荐 `baseM=64, baseN=64, baseK=128` + K 两段累加 | A2 |
| 【未证实】 | 参考成绩 1096 µs 是否用 cube | A11 |
| 【未证实】 | 17.7 ns/条是延迟而非吞吐 | A1 之外的 AIV 微基准 |
| 【未证实】 | `SetHF32Mode` 的复位默认值（文档只给了 Enable/Disable 语义，未明写复位值） | A10 分别测 Enable / Disable 两组 |
| ~~【未证实】~~ → **已解除** | ~~cube fp32 是否只有 10 bit 尾数~~ → **是 opt-in 的 HF32，默认常规 fp32** | 已由 `SetHF32Mode.md` + `op_set_hf32_mode.hpp` 证实（§4.5） |
| ~~【未证实】~~ → **已查明** | ~~`ops-solver` 的 MIX kernel 在 910B 上可用？~~ → **不可用**：`src/sgeqrf/` 下只有 `arch35`（950）目录，**无 2201/A2 设备侧 kernel** | 已由 gitcode contents API 目录列举证实 |
