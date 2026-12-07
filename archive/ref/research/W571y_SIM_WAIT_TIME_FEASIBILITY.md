# W571y：无硬件条件下能否量出 `V_S` 单价——可行性判定

- 撰写日期：2026-05-13（本文所有 URL 访问日期均为 2026-05-13）
- 工作区事实：本机 **无 NPU**（`npu-smi` / `msprof` / `msopprof` / `ccec` / `ascendc` 均不在 PATH；CANN 安装目录 `C:\Program Files\Ascend`、`C:\Ascend`、`/usr/local/Ascend`、`D:\Ascend` 全部不存在；`ASCEND_HOME_PATH` / `ASCEND_HOME` 为空）；**无 WSL**（`wsl --status` 返回"未安装"）；**无 Docker**；D: 剩余 14.2 GB
- 本机可用工具链：`g++ (MinGW-W64) 15.2.0`、`py -3` = Python 3.14.5、`git 2.55.0`、`gh 2.102.0`
- 计时单位纪律：**全文只用「拍 / cycle」**。凡引用公开 CSV，同时给出原列值（该列名自带其原始单位）与 `×1800` 折算后的拍数，便于复核
- 唯一可写目录：`D:\cann2026\ref\research\`。本文未修改任何内核源码，未提交任何 commit

---

## §0 七行摘要

1. PC 上能否产出 `ai*_scalar_wait_time` = **`不能`（原字段）/ `部分`（等价量可从仿真 trace 重算）**
2. `hw-native-sys/pto-isa` 成本模型能否在本机跑 = **`能`**（已跑通并贴出全部输出，见 §2）
3. 最强替代路径 = **`Linux + CANN toolkit + camodel 仿真器 → trace.json 重算「scalar 卡在 WAIT_FLAG 的拍数」`**；本机不可行（无 WSL / 无 Docker / 盘余 14.2 GB），换一台 Linux 机则可行
4. 判决：**`V_S` 单价无法在本机量出**；但「单价 × 在飞深度」的**函数形状**已被官方模型给出，且其量级与 `+4.85` 假设所需的 1015 拍**相差 64 倍**（§5）
5. 唯一能直接判 P1 / P2 的动作仍然是上板 `msprof op --aic-metrics=PipeUtilization`，PC 侧不存在替代品
6. 本机已检索到 **2 份公开 910B `PipeUtilization.csv` 实测锚点**：`aiv_scalar_wait_time / aiv_time` = **10.13%** 与 **9.34%**，`aiv_scalar_vector_stall_time` = **0**（§4）
7. 未验证项集中在 §7；参考链接见 §8

---

## §1 `msopprof simulator` 的硬件依赖与字段覆盖

### 1.1 硬件依赖：**不需要 NPU，但需要 CANN 工具链** —— 这是两个不同的门槛

`[官方]` 《msOpProf 用户指南》开篇明确区分两种模式：

> - 上板模式：在真实 Ascend 硬件设备上运行，采集精准的性能数据，适用于生产环境调优与问题定位。
> - 仿真模式：**基于 CPU 模拟 NPU 行为，无需硬件即可完成初步验证**，适合开发调试与流程测试。

来源：<https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_simulator_user_guide.md>（第 9–10 行），访问日期 2026-05-13。

**所以「无 NPU」本身不构成障碍。** 但同一份文档给出三条硬依赖，全部是 CANN 包内的 Linux 组件：

| 依赖 | 原文依据 | 本机状态 |
|---|---|---|
| `msopprof` 可执行文件 | 第 58 行："msOpProf 工具的使用依赖 CANN 包中的 msopprof 可执行文件…该文件为 CANN 包自带" | 不存在 |
| 编译器产物 `*.o` | 第 105 行："获取 NPU 侧可执行文件，并**需要用户自行从可执行文件中提取 `*.o` 文件**" | 无 `ccec`，无法产出 |
| 仿真器库目录 | 第 43 行："Atlas A2 系列产品和 Atlas A3 系列产品默认加载 `${INSTALL_DIR}/tools/simulator/<soc-version>/lib` 目录下的仿真器库" | 不存在 |

`[代码]` 仿真器库的具体文件名可由 CMake 链接语句确认：`target_link_libraries(add_sim PRIVATE runtime_camodel npu_drv)`
来源：<https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_usage.md>，访问日期 2026-05-13。
⇒ A2/A3 的"仿真器"就是 **`libruntime_camodel.so`**，即社区所称的 **camodel**。它是 **Linux 共享库**，Windows 侧无对应物。

**本机实测结论**（本节全部为本机实跑，非推断）：

```
=== CANN installed? ===
absent: C:\Program Files\Ascend
absent: C:\Ascend
absent: C:\usr\local\Ascend
absent: /usr/local/Ascend
absent: D:\Ascend
env ASCEND_HOME_PATH=
env ASCEND_HOME=
=== any msopprof/camodel on disk (D: depth3) ===
(done)
```

⇒ **`msopprof simulator` 在本机完全跑不起来**，原因是缺 CANN 工具链，而不是缺 NPU。

### 1.2 字段覆盖：仿真模式**结构性地拿不到** `ai*_scalar_wait_time`

`[官方]` 仿真模式性能数据文档给出了完整的输出目录树：

```text
OPPROF_{timestamp}_XXX
├── dump
└── simulator
    ├── core0.veccore0
    │   ├── core0.veccore0_code_exe.csv
    │   ├── core0.veccore0_instr_exe.csv
    │   └── trace.json
    ├── ...
    ├── visualize_data.bin
    └── trace.json
```

来源：<https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_simulator_performance_data.md>（第 7–24 行），访问日期 2026-05-13。

**输出里没有 `PipeUtilization.csv`。** 这是关键：

- `[官方]` `ai*_scalar_wait_time(us)` 的定义出现在 **上板** 性能数据文档的 `PipeUtilization.csv` 字段表里："代表 scalar 类型指令（标量类运算指令）的核内 wait 指令阻塞的时间"——来源 <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_performance_data.md>（第 506 行），访问日期 2026-05-13。
- 同一份上板文档的字段表被 `<!-- npu="A3,910b" -->` 包裹，即该表专属于 **Atlas A2/A3 上板**采集。
- 仿真模式里 `PipeUtilization` 这个词的含义完全不同：它只是 `--aic-metrics` 的一个**开关**，控制**流水图的可视化内容**——"PipeUtilization（默认采集）：计算和搬运指令流水。当配置 `--aic-metrics=PipeUtilization` 时会关闭 `ResourceConflictRatio`，即只显示指令流水，不包括同步事件指令细节"（simulator 用户指南第 136 行）。它**不产出 CSV**。

**结论（这是本次调查最重要的否定结论）**：`ai*_scalar_wait_time` 是**上板独占字段**。仿真模式不产出它，也无法通过任何参数打开。想在 PC 上得到这个字段，只能：

1. 自己从仿真模式的 `trace.json`（逐指令时间线，含 pipe 归属）**重算**「scalar 流水卡在 `WAIT_FLAG` 上的拍数」——这正是本文 §2 在 pto-isa 上做的事；
2. 或从 `core*_instr_exe.csv` 里取 `WAIT_FLAG` 行的 `cycles` 列（若该工具确实把等待记在 `WAIT_FLAG` 这一行上——**这一点未能证实，见 §7**）。

### 1.3 但仿真模式确实能看见同步事件

`[课程]` 浙江大学 HPC101 实验 Lab3.5（AscendC 算子实验，910B4 平台）对 `msprof op simulator` 的描述与本文目标高度一致：

> Simulator 在 CPU 上模拟指定 SoC 的指令执行，适合检查指令发射顺序、流水线空泡、`SetFlag/WaitFlag` 等同步事件和资源冲突。主要生成的结果是一个流水图（也叫 Timeline）。

并附有一条重要工程警告：

> 由于是 CPU 模拟，实际上 `msprof op simulator` 的性能非常糟糕…模拟时请**设置较小的数据规模**，以便在合适的时间和资源使用下完成模拟。

来源：<https://raw.githubusercontent.com/ZJUSCT/HPC101/main/docs/lab/Lab3.5-AscendC-Op/index.md>（第 193–216 行），访问日期 2026-05-13。

同一文档的"流水诊断表"把"各流水线都存在大段空泡"的病因列为"过宽的屏障、**Scalar 依赖**、tile 太少"，处方是"用 simulator 对齐空泡与同步事件，再收窄同步范围"（第 243 行）——即**官方教学材料明确把 simulator 定位为定位 scalar 依赖/同步空泡的工具**。

### 1.4 第三条独立佐证：仿真器的逐指令拍数是"静态查表"

`[博客]` Glerium's Blog《Ascend C Printf 上板时延测量工作流》（2026-07-16）明确指出：

> 在 Ascend 950 (A5) 芯片上，部分 profiling 工具展示的指令级 cycle 数据可能来自**静态查表**，适合观察指令组成，但**无法完整反映实际运行时的 pipeline stall、同步等待、访存延迟以及跨核通信开销**。

来源：<https://glerium.github.io/2026/07/16/ascendc/debug-printf-timing/>，访问日期 2026-05-13。

这与 §2 在 pto-isa 上实测到的结构完全一致（模型对每条指令套一条 `head + slope×repeat` 直线，对同步原语套常数）。**若逐指令拍数是查表得来的，那么"scalar 等 vector 排空"这类由排队产生的等待，在原理上就不在表内。**

### 1.5 §1 小结

| 问题 | 答案 |
|---|---|
| `msopprof simulator` 需要 NPU 硬件吗 | **不需要**（`[官方]` 明文"无需硬件"） |
| 本机跑得起来吗 | **不能**：无 CANN 工具链 / 无 camodel 库 / 无 `ccec` |
| 它产出 `ai*_scalar_wait_time` 吗 | **不产出**，且没有任何参数能打开 |
| 它产出等价原料吗 | **产出**：`trace.json` 逐指令时间线 + `core*_instr_exe.csv` 逐指令拍数 |
| 它的拍数可信到能定单价吗 | **不能**（`[博客]` 指其来自静态查表，不含 stall/同步等待） |

---

## §2 `pto-isa` 成本模型可用性实验（**已在本机实跑**）

### 2.1 结论先行

| 问题 | 实测答案 |
|---|---|
| 能否在本机编译并运行 | **能**（需 4 行 shim，见 2.3） |
| 能否算出我们内核的 `V_S` 等待 | **能算出，但算出的值与在飞深度无关**：每对 `set_flag`+`wait_flag` 恒为 **2 拍**，`N = 0…128` 全不变 |
| 唯一与深度有关的常数 | `kVectorDrainCycles = 16`，且只被 `PipeBarrier<PIPE_V>` 使用，且是**二值开关**（队列非空 ⇒ 16，空 ⇒ 0） |
| 是否建模 `GetValue` / `SetValue` | **完全没有**（全仓 `grep` 零命中） |
| 能否替代实测 | **不能**：它把「单价」当输入，不当输出 |

### 2.2 源码依据（仓库 `https://github.com/hw-native-sys/pto-isa`，浅克隆于 `_ptoisatmpx/`）

- `include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp`：
  - `set_flag` = `SyncRecorder::Signal(...)` + `EstimateConstCycles()`
  - `wait_flag` = `SyncRecorder::Wait(...)` + `FlushTailsForPipe(srcPipe)` + `EstimateConstCycles()`
  - `pto_costmodel_pipe_barrier`：`constexpr uint64_t kVectorDrainCycles = 16;` → `drainsVector ? kVectorDrainCycles : 0`
- `include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp:162`：`EstimateConstCycles(uint64_t cycles = 1) { return cycles; }` ⇒ **同步原语每发一条记 1 拍**
- `include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp`：`kDefaultVectorTailCycles = 0` ⇒ 向量指令**没有延迟尾**，发出去就算完成，模型里不存在"在飞"概念
- `include/pto/costmodel/trace.hpp`：`CcePipeTraceState{ std::vector<std::size_t> queue; uint64_t last_cce_tail; bool has_pending_tail; }`，`queue` 只被 `IsPipeQueueEmpty()` 用来取一个**空/非空布尔位**
- `include/pto/costmodel/perf_sim/pipe_model.hpp`：`PipeQueue::CanAccept() const { return current == nullptr; }` ⇒ 时间线层每个 pipe **只有 1 深**
- `include/pto/costmodel/perf_sim/pipe_model_queue_impl.inl`：`InlineSyncIntoMerged()` 把 SIGNAL 折进前一条指令的 `extra_sync_signals`，**WAIT 保持为独立条目**（这使 WAIT 可被单独归因）

### 2.3 本机编译：上游头文件本身编不过，需 4 行 shim（上游缺陷，非本工作区问题）

`arch_config.hpp` 是一个有状态的运行期头（`thread_local gPredictFrequencyMHz`、`thread_local gPredictBandwidthBytesPerUs`），不是纯 `constexpr` 计算器，且缺少必要的标准头。实测报错与修法：

| 报错 | 修法 |
|---|---|
| `arch_config.hpp:124/126/144`：`return type 'struct std::array<bool, 14>' is incomplete` | 前置 `#include <array>` |
| `arch_config.hpp:327/335`：`incomplete type 'std::numeric_limits<long double>'` | 前置 `#include <limits>` |
| `arch_config.hpp:142/156`：`'kMicrosPerSecond' was not declared` | 本地 `constexpr long double kMicrosPerSecond = 1.0e6L;`（全仓无定义） |
| `cce_costmodel_core.hpp:77`：`'ev' has not been declared` | 前置 `namespace ev = ::pto::mocker::evaluator;` |

编译命令（实际执行，exit 0）：

```powershell
g++ -std=c++20 -O0 -I"D:\cann2026\ref\research\_ptoisatmpx\include" probe_a.cpp -o probe_a.exe
g++ -std=c++20 -O0 -I"D:\cann2026\ref\research\_ptoisatmpx\include" probe_b.cpp -o probe_b.exe
```

（另：模型里的 `cce_cycle_profiles_generated.hpp` 需由仓库自带脚本 `gen_cce_cycle_profiles_header.py` 从 `cce_cycle_profiles.csv` 生成，已用 `py -3` 生成成功，10938 字节。）

### 2.4 探针 A：记账层（`pto::mocker` 累加模型）——**同步代价与深度完全无关**

`probe_a.exe` 实跑输出（`kDefaultVectorHeadCycles=6, kDefaultVectorSlopeCycles=2, kDefaultVectorTailCycles=0`）：

```
[1] 空 cell + 1 对 set_flag/wait_flag(V_S)          ⇒ total_cycles = 2
[2] N 条 vadd(fp32, repeat=1) 后接 1 对 V_S：
      N        = 0   1   2   4   8   16   32   48   63   64   128
      vecCycles= 0   8  10  14  22   38   70  102  132  134   262
      pairDelta= 2   2   2   2   2    2    2    2    2    2     2
      queueNonEmptyBeforeWait = 1（所有 N ≥ 1）
[3] pipe_barrier(PIPE_V)：
      N=0 ⇒ 0 拍;  N=1 / 8 / 64 ⇒ 16 拍
[4] 14 步 × (16 条向量指令 + 3 对同步) = 616 拍；其中同步 84 拍 = 13.6%
```

读法：

- **第 [2] 行是决定性的**：无论前面堆了 1 条还是 128 条向量指令，`set_flag`+`wait_flag` 这一对永远只加 **2 拍**。模型里根本不存在"排空"这件事——因为 `kDefaultVectorTailCycles = 0`，向量指令发出即完成，队列里没有任何东西可排。
- 第 [3] 行说明 `kVectorDrainCycles = 16` 的语义是**排空整个 pipe 的一次性开销**，二值触发，不随队列长度线性增长。**把它当成"每条向量指令 16 拍"是量纲错误**（详见 §5）。
- 模型自身的向量吞吐是 **约 2 拍/条**（64 条连续 vadd = 134 拍，首条 8 拍）。
- 第 [4] 行的 13.6% 与 P1 的 15.5% 数值接近，但**这是巧合**：它来自模型 2 拍/条的吞吐假设，与真实 V_S 排空毫无关系，**不可作为 P1 的旁证**。

> 修正说明：上一轮该探针第 [4] 项曾打印过一个无符号下溢的垃圾值（`18446744073709550440`），原因是减法假设了不同的每步代价。正确算术为每步 `8 + 15×2 = 38` 拍向量 + `3 对 × 2 = 6` 拍同步 = 44 拍；`44 × 14 = 616` 拍，同步占 `84/616 = 13.6%`。

### 2.5 探针 B：时间线层（`pto::perf_sim::RunPipeline`）——**能表达"scalar 卡在 WAIT_FLAG"，但代价是外部注入的**

`probe_b.cpp` 用 `PtoRecorder::Record(InstrRecord)` 录入指令、`SyncRecorder::Signal/Wait` 录入同步，再调 `RunPipeline()`，然后统计 scalar pipe 上每个 `WAIT(` 条目**之前**的空档 `e.start_cycle - prevEnd`。

**B-1：向量指令记 2 拍时**（模型自身的吞吐）

```
N          = 0   1   2   4   8   16   32   63   64   128
scalarWait = 0   0   2   6  14   30   62  124  126   254   （拍）
total      = 4   4   6  10  18   34   66  128  130   258
scalarBusy = 4（恒定）
```

**B-2：向量指令记 16 拍时**（人为把"单指令 16 拍"喂进去）

```
N          = 0    1    2    4    8    16    32    63     64
scalarWait = 0   14   30   62  126   254   510  1006   1022   （拍）
total      = 4   18   34   66  130   258   514  1010   1026
```

**B-3：N=4（16 拍/条）的完整事件时间线**

```
Scalar  s_op:627  start=0  end=1
Scalar  s_op:628  start=1  end=2
VEC     vadd:622  start=0  end=16   dur=16
VEC     vadd:623  start=16 end=32   dur=16
VEC     vadd:624  start=32 end=48   dur=16
VEC     vadd:625  start=48 end=64   dur=16
Scalar  WAIT(0):629  start=64 end=64 dur=0  [sync]
Scalar  s_op2:630 start=64 end=65
Scalar  s_op2:631 start=65 end=66
```

⇒ scalar 从第 2 拍起被卡到第 64 拍，共 **62 拍**，卡点就是 `WAIT(V_S)`。

**B-4：三段串联（N=16，16 拍/条）**：`total = 772` 拍，scalar 忙 **24 拍**，卡在 `WAIT(V_S)` 合计 **748 拍**。

### 2.6 由实验得到的三条硬结论

1. **记账层无法产出 `ai*_scalar_wait_time`。** `V_S` 恒 2 拍、与深度无关；`kVectorDrainCycles=16` 是二值排空常数；模型里没有 `GetValue`/`SetValue`（我们的 scalar 读 UB 路径**完全未建模**）。
2. **时间线层能产出等价量，且它是深度的线性函数**：`scalarWait ≈ perOp × (N−1) + perOp`，即 `≈ N × perOp`。这给出了 `V_S` 等待的**函数形状**：`wait ∝ 在飞指令数 × 单指令代价`。
3. **但时间线层不含 64 深队列。** `PipeQueue::CanAccept() { return current == nullptr; }` ⇒ 每 pipe 只有 1 深，`N = 128` 仍严格线性、**不饱和**。因此它**无法检验"深度 64 处饱和"这一预测**（P3 的判据），也无法证明队列容量就是 64。

### 2.7 同一官方仓库内部的两层互相矛盾（值得记录）

| | 记账层 `pto::mocker` | 时间线层 `perf_sim` |
|---|---|---|
| 队列语义 | 一个 `std::vector` 只当空/非空布尔位用 | 每 pipe 1 深，串行推进 |
| 向量在飞 | 不存在（`kDefaultVectorTailCycles = 0`） | 存在，`duration` 由外部给定 |
| 64 条在飞时 V_S 的代价 | **2 拍** | **64 × perOp − 2** 拍（perOp=16 时 1006 拍） |
| 量级差 | — | **约 500 倍** |

⇒ "官方模型认为 V_S 该多少拍"这个问题**没有唯一答案**，取决于问哪一层。这本身就是一条重要事实：`pto-isa` 不是一把可用来定单价的尺子，而是两把互相打架的尺子。

---

## §3 其他 PC 可跑周期级仿真器清单

| # | 名称 | 是什么 | 需要 NPU 吗 | 给出「拍」吗 | 本机可行 |
|---|---|---|---|---|---|
| 1 | **camodel**（`libruntime_camodel.so`） | CANN 自带的 A2/A3 指令级仿真器，装在 `${INSTALL_DIR}/tools/simulator/<soc-version>/lib` | **否** | **是**（逐指令拍数 + 时间线） | **否**（Linux 共享库；本机无 WSL/Docker，盘余 14.2 GB） |
| 2 | **`msopprof simulator` / `msprof op simulator`** | camodel 的 CLI 前端，产出 `trace.json` + `instr_exe.csv` + `code_exe.csv` | **否** | **是** | **否**（无 CANN） |
| 3 | **`cannsim`**（社区封装） | 把「CANN toolkit + cannsim CLI + CAModel」装进 conda 环境的开箱方案，**明确"toolkit only, no NPU driver — pure card-free simulation"** | **否** | **是**（"deterministic CAModel metrics: instruction count, execution-time"，官方称两项指标确定性可复现） | **否**（要求 Linux aarch64/x86_64 + CANN 9.1.0-beta.1） |
| 4 | **`ASCENDC_CPU_DEBUG`（孪生调试）** | CPU 域跑同一份 kernel 源码验证**精度** | 否 | **否** | 部分（本工作区 `tools\hostsim` 即是此类，但只有指令计数，无绝对时间） |
| 5 | **`ccec --simulator` / sim 模式编译** | 不是独立仿真器，只是"编译时链接 camodel 库"的开关 | 否 | 取决于运行时用的 camodel | 否（无 `ccec`） |
| 6 | **`pto-isa` `perf_sim`** | 官方开源的时间线仿真器，PC 可编译 | 否 | **是，但代价由你注入**（见 §2.5） | **是（已验证跑通）** |
| 7 | **`pto-isa` `cce_costmodel` 记账层** | 逐指令直线代价累加 | 否 | **是，但同步恒 2 拍**（见 §2.4） | **是（已验证跑通）** |

关键引用：

- `[代码]` `cannsim` 的定位原文：**"installs the CANN Toolkit + the cannsim CLI into an isolated conda env `cannsim` (toolkit only, **no NPU driver** — pure card-free simulation)"**；并要求 **Linux aarch64/x86_64**、CANN 9.1.0-beta.1；报告里的两项指标是"**deterministic**"的（同 kernel + 同输入，结果与宿主机负载无关，换机重跑误差约 1 条指令）。
  来源：<https://raw.githubusercontent.com/Cryspia/cann-api-explorer/main/README.md>，访问日期 2026-05-13。
- `[代码]` 同一仓库给出 **172 个 AscendC 算子**在 CAModel 下的（指令数, 时间）总表，可直接当"PC 侧标定数据集"用。例如：`ArithProgression` 223 条指令 / 1993.94、`Matmul` 5245 条 / 9539.39、`IBSetWait`（多核同步忙等）7780 条 / 9129。
  来源：<https://raw.githubusercontent.com/Cryspia/cann-api-explorer/main/reports/INDEX.md>、<https://raw.githubusercontent.com/Cryspia/cann-api-explorer/main/reports/PERF.md>，访问日期 2026-05-13。
  ⚠️ 注意：该数据集对应 **Ascend950**，且只给**聚合**（总指令数 + 总时间），**不给逐指令分解**，因此不能直接反解 `WAIT_FLAG` 单价。
- `[官方]` 孪生调试的定位：**"CPU 域调试精度，NPU 域调试性能"** ⇒ CPU 侧明确不承担性能职责。
  来源：<https://hiascend.com/developer/techArticles/20231215-2>，访问日期 2026-05-13。

**§3 判决**：PC 可跑的周期级仿真器**确实存在且不止一个**（camodel / cannsim / pto-isa perf_sim），但它们分成两类——
(a) **官方 camodel 系**：能给出带同步事件的逐指令时间线，但**本机装不了**（Linux + 数 GB CANN + 无 WSL）；
(b) **pto-isa perf_sim**：本机能跑，但**单价是输入**，不能反解单价。

---

## §4 公开 910B 周期级 trace 数据集检索结果

### 4.1 找到了：公开的 910B `PipeUtilization.csv` 原始文件（含目标字段）

`[代码]` 仓库 `chiro2001/deepseek-v4.1-flash-ascend910B`（910B/A2 上的 DeepSeek-V4.1-Flash W4A8 vLLM 部署工程）**把 profiling 原始 CSV 直接入库**。两份可直接取：

- `experiments/operator_stack/evidence/formal_a322_profile/raw/Default/PipeUtilization.csv`
- `experiments/operator_stack/evidence/formal_a322_profile/raw/MemoryDetail/PipeUtilization.csv`

来源：<https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/main/experiments/operator_stack/evidence/formal_a322_profile/raw/Default/PipeUtilization.csv>（及同目录 `MemoryDetail/`），访问日期 2026-05-13。仓库默认分支 `main`，`pushed_at = 2026-10-23`。

**实测取值（本机解析所得，原列自带其原始单位，右列为 ×1800 折算）**：

| 字段 | Default 采集 | 折算拍 | MemoryDetail 采集 | 折算拍 |
|---|---:|---:|---:|---:|
| `aiv_time` | 6.436666 | **11586** | 6.322778 | **11381** |
| `aiv_total_cycles` | 11586 | 11586 ✓ | 11381 | 11381 ✓ |
| `aiv_vec_time` | 1.16 | 2088 | 1.149444 | 2069 |
| `aiv_scalar_time` | 3.272222 | 5890 | 3.22 | 5796 |
| **`aiv_scalar_wait_time`** | **0.652222** | **1174** | **0.590556** | **1063** |
| **`aiv_scalar_vector_stall_time`** | **0.000000** | **0** | **0.000000** | **0** |
| `aiv_scalar_wait_ib_time` | 2.491111 | 4484 | 2.55 | 4590 |
| `aiv_icache_miss_rate` | 0.092771 | — | 0.092570 | — |

**这组数字有三个直接用处**：

1. **`aiv_total_cycles / aiv_time` = 11586 / 6.436666 = 1800.0** ⇒ **主频 1.8 GHz 被公开实测数据证实**，即"1 个原始时间单位 = 1800 拍"这一折算系数不是假设。这正是本报告全部折算的依据。
2. **`aiv_scalar_wait_time / aiv_time` = 1174/11586 = 10.13%（另一次 1063/11381 = 9.34%）** ⇒ **P1 预测的 15.5% 与真实 910B 数据的同一量级**（10% 量级），P1 的数值量级**不是荒谬的**。⚠️ 但这是**另一个 kernel**，只提供量级锚点，不能当作 P1 的验证。
3. **`aiv_scalar_vector_stall_time` 精确为 0，而同一次采集的 `aiv_scalar_wait_time` 非 0** ⇒ 两个字段确实独立，且**在"scalar 主要靠显式同步等 vector"的 kernel 上，`vector_stall` 可以是 0**。这为 P2 的"`vector_stall ≈ 0`"提供了**同向的旁证**（同样只是旁证）。

### 4.2 也找到了：`aiv_scalar_vector_stall_time` 可以非常大（反向锚点，必须记住）

`[代码]` 仓库 `UsernameFull/kda-ascendc` 的工程日志（`docs/ASCENDC_V1_REFACTOR_PLAN_20260913.md`）记录了两组 910B 上板账：

| 场景 | `aiv_time`（拍） | `aiv_vec_time`（拍） | `aiv_scalar_vector_stall_time`（拍） | stall / 墙 |
|---|---:|---:|---:|---:|
| `kda_msprof_20261008_wide` | 34682 | 24401 | **22178** | **63.9%** |
| `kda_msprof_20260930_pregram` | 1477620 | 1164960 | **1102140** | **74.6%** |

原文（第 4119 行）："vec 的 min/max 只有 13.548/13.571（块间零抖动，确定性指令流），**vec 是硬地板**；`scalar_vector_stall` 12.321（**scalar 64% 时间在等 vector 排空**）——发射与排空基本串行。icache miss 0。"
原文（第 3599、3809 行）："`scalar_vector_stall` 612.3 而 `scalar_mte2/mte3_stall` 全为 0"；"是本核标量等自己的向量队列，不是等 Cube"。

来源：<https://raw.githubusercontent.com/UsernameFull/kda-ascendc/main/docs/ASCENDC_V1_REFACTOR_PLAN_20260913.md>，访问日期 2026-05-13。

**这条数据对本文的判决很关键，且方向与 §4.1 相反**：

- 在这两个 kernel 上，`stall / vec` = **90.9%** 和 **94.6%**——**`scalar_vector_stall_time` 几乎等于 `aiv_vec_time`**。
- 也就是说，该字段在"vector 密集"的 kernel 上表现为**"scalar 被 vector 顶住"的时长**，而不是"队列偶尔满了"的零星时间。
- 官方定义是"因 VECTOR IQ 队列已满所造成的阻塞"，与"scalar 等 vector 排空"在物理上是同一件事的两面（IQ 满正是因为 vector 退不掉）。**两种读法给出的行为一致：vector 忙多久，scalar 就被顶多久。**
- ⇒ **P2 的判据（"`vector_stall` 应 ≈ 0，否则机制是队列满背压"）存在被反向解释的风险**：如果我们的内核里 scalar 确实在 vector 忙的时候发不出指令，`vector_stall` 会**大**，而这恰恰**支持**"scalar 在等 vector"——不能直接当成"ping-pong 假设死掉"。§6 会给出更稳的判据。

### 4.3 没找到的

| 想找的东西 | 结论 |
|---|---|
| 任何公开的 `core*_instr_exe.csv` **原始样本**（含 `SET_FLAG`/`WAIT_FLAG` 行的 `cycles` 列） | `[查不到]`。检索到 10+ 个**解析脚本**（`Littlebanbrick/hpc101:Lab3.5/lab3p5/sim86.py`、`sim89.py`、`sim_map.py`、`prologue_analyze.py` 等都在解析 `core10.veccore0_instr_exe.csv`），但**数据文件本身未入库** |
| 任何公开数据给出「一次 `V_S` 排空 = 多少拍」 | `[查不到]` |
| 任何公开数据给出「AIV 单条向量指令 = 多少拍」 | `[查不到]`（见 §5） |
| 公开的 `trace.json` 样本 | `[查不到]` |

唯一相关的旁证：`[代码]` `Ascend/msopprof` 的单元测试里出现了同步指令作为**指令行**的字面串——
`"SET_FLAG PIPE:MTE3,TRIGGERPIPE:VEC,FLAGID:0,"`
来源：`Ascend/msopprof/test/ut/op_profiling/parse/data_visualizer/hotspotmap_visualizer/test_hotspotmap.cpp`（经 GitHub 代码检索命中，2026-05-13）。
⇒ 说明**同步指令确实会作为独立行出现在指令表里**（因此"从 `instr_exe.csv` 取 `WAIT_FLAG` 行 `cycles`"这条路在形式上成立），但**该行的 `cycles` 是否包含等待，仍未证实**（§7 第 3 条）。

---

## §5 「AIV 单条向量指令 = 16 拍」的官方依据

### 5.1 检索结论：**`[查不到]`**

检索了官方 API 文档（`asc.gitcode.com`）、Ascend C 最佳实践、SIMD 算子性能优化系列、msOpProf 全量文档、`pto-isa` 全仓，**没有任何一处给出"单条 AIV 向量指令 = 16 拍"**。

`[官方]` 官方对 `SetFlag`/`WaitFlag` 的文档**只给语义、不给拍数**：

> SetFlag：当前序指令的所有读写操作都完成之后，当前指令开始执行，并将硬件中的对应标志位设置为 1。
> WaitFlag：当执行到该指令时，如果发现对应标志位为 0，**该队列的后续指令将一直被阻塞**；如果发现对应标志位为 1，则将对应标志位设置为 0，同时后续指令开始执行。

来源：<https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag-WaitFlag.html>，访问日期 2026-05-13。

⚠️ **这条官方语义值得单独指出**：`SetFlag` 的定义是"**前序指令的所有读写操作都完成之后**…设置标志位"。也就是说，**"排空"在语义上挂在 `SetFlag` 侧**，`WaitFlag` 只是"标志位没到就一直阻塞"。这与 P1 的机制描述一致，但也意味着**单看 `WaitFlag` 的代价无法分离出排空代价**——排空发生在 `SetFlag` 等待源流水的那段时间里。这对 §6 的判据设计有影响。

### 5.2 官方唯一给出的"逐指令代价表"是 `pto-isa` 的 cycle profile CSV

`[官方]`（华为 `hw-native-sys` 组织下的开源仓库，仓库名 `pto-isa`）的 `include/pto/costmodel/a2a3/cce_costmodel/cce_cycle_profiles.csv` 实测内容（本机读取）：

```
kVaddProfile,integer_linear,5.934212,2.065788,5.933726,2.066274,4.985765,2.000853,...
kVmulProfile,integer_linear,6.865515,2.134485,6.868098,2.131902,6.106646,1.999717,...
kVmaxProfile,integer_linear,4.0,2.0,4.0,2.0,4.985765,2.000853,...
kVcopyProfile,linear,13.0,1.0,0.936906,1.063094,...
```

取 fp32 列（第三组）：**`vadd` = 5.933726（启动）+ 2.066274 × repeat**。`repeat` 的单位是一次 256 B（fp32 即 64 个元素）。

⇒ **官方给出的向量指令代价是"约 2 拍/条（稳态）+ 约 6 拍启动"，不是 16 拍/条。** 本机探针 A 的实测（64 条连续 `vadd` = 134 拍 = 8 + 63×2）与此完全吻合。

### 5.3 `kVectorDrainCycles = 16` 的正确读法，以及 `1015 ≈ 64 × 16` 的量纲错误

`[代码]` `cce_costmodel_sync.hpp` 中 `kVectorDrainCycles = 16` 的**唯一**使用点是 `pto_costmodel_pipe_barrier(PIPE_V)`：

```cpp
constexpr uint64_t kVectorDrainCycles = 16;
... drainsVector ? kVectorDrainCycles : 0 ...
```

它回答的问题是：**"把整个向量 pipe 排空一次，要多少拍？"** 答案是 **16 拍，与队列里有多少条指令无关**（本机探针 A 第 [3] 项实测：N = 1 / 8 / 64 全部恰为 16）。

因此：

| 算式 | 读法 | 是否成立 |
|---|---|---|
| `64 × 16 = 1024 ≈ 1015` | 把 16 当成**单指令延迟**，乘以在飞指令数 64 | **不成立（量纲错误）**。16 是"排空整个 pipe"的**一次性常数**，乘以条数没有物理含义 |
| `排空 64 条在飞向量指令 = 16 拍` | 按官方模型直读 | **成立**（在该模型的自洽范围内） |
| `排空 64 条 = 1015 拍` | 项目假设（读法 B） | 与官方模型**相差 64 倍** |

⇒ **`1015 ≈ 64 × 16` 从"推导"降级为"巧合"**，且是一个用错了常数的巧合。项目库里"读法 B：只有 `V_S` 排空、`S_V` 不排空 ⇒ 14 对 ⇒ 1015 拍"这条链，其 1015 这个数**没有得到任何官方依据**。

⚠️ **必须同时说明这条否定结论的边界**（避免又一次"判真后被打假"）：上述 64 倍差距来自 `pto-isa` **记账层**，而记账层已被证明**没有在飞状态**（§2.6 第 1 条），所以它给出的 16 拍**本身也不可信**。正确的表述是：

> **官方模型的两层分别给出 16 拍（记账层）与 1006 拍（时间线层，perOp=16 时），二者相差约 500 倍，且两层都不能作为测量。因此"排空 64 条在飞向量指令要多少拍"在本机**无法判定**——只能说项目假设的 1015 拍既未被证实、也未被官方模型支持。**

### 5.4 一个被公开数据确认的常数（可直接用）

`aiv_total_cycles / aiv_time = 1800.0`（§4.1）⇒ **1 个原始时间单位 = 1800 拍**，主频 1.8 GHz。这与项目附录 A 的 `1 榜面原始时间单位 = 1800 拍` 一致，**从"推导"升级为"实测锚定"**。这是本轮唯一被实测确证的一条。

---

## §6 三条退路的成本/收益排序

### 6.1 候选路径与能力矩阵

| 路径 | 能答 P1（`wait_time` ≈ 15.5% of `aiv_time`） | 能答 P2（`vector_stall` ≈ 0） | 能答"深度 64 饱和"（P3） | 成本 | 本机可行性 |
|---|---|---|---|---|---|
| **A. 上板 `msprof op --aic-metrics=PipeUtilization`** | **能，直接读字段** | **能，直接读字段** | **能**（改 `n` 扫深度） | 需要 910B 设备（云上租）+ 重编内核；每改一个 `n` 跑一次 | **否** |
| **B. Linux + CANN + camodel → `trace.json` 重算** | **部分**：能算出"scalar 卡在 `WAIT_FLAG` 的拍数"（形状同 P1），但数值来自静态查表（§1.4），**不能当实测** | **部分**：能看出 scalar 是否真的在等 vector | **不能**：仿真器无 64 深队列模型（§2.6 第 3 条） | 装 CANN（数 GB）+ 编译 `*.o`；一次仿真很慢（`[课程]`："性能非常糟糕，请设置较小的数据规模"） | **否**（无 WSL/Docker，D: 余 14.2 GB） |
| **C. 本机 `pto-isa` `perf_sim`（已跑通）** | **不能**（单价是输入） | **不能** | **不能** | **0（已完成）** | **是** |

### 6.2 排序与推荐

**第 1 位：路径 A（上板）——唯一能给出判决的路径。**
理由：`ai*_scalar_wait_time` 是上板独占字段（§1.2），P1/P2/P3 三条判据全部是对该 CSV 的直接读数。任何 PC 替代方案都只能给"形状"，给不了"数值"。若项目里已有 910B 使用权，这一步的实际成本只是一次重编 + 一次采集。

**第 2 位：路径 B（camodel）——换一台 Linux 机即可，收益是"看见同步事件"。**
理由：它是**唯一在无 NPU 条件下能看到 `SetFlag/WaitFlag` 事件的官方手段**（`[课程]` 明文）。但它有三个结构性缺陷，必须在报告里写清：(i) 拍数来自静态查表，不含 stall；(ii) 无 64 深队列，检验不了饱和；(iii) 慢。**它能回答的是"scalar 到底有没有在 `V_S` 上卡住"这个定性问题，而不是"卡多少拍"。**

**第 3 位：路径 C（pto-isa）——已经做完，价值是给出函数形状，不是数值。**
本机实测已把它能榨的都榨完了：
- 形状：`scalarWait ≈ N × perOp`（线性，无饱和）；
- 记账层：同步恒 2 拍、`PIPE_V` 排空恒 16 拍（二值）；
- 缺件：无 `GetValue`/`SetValue`、无 64 深队列。

### 6.3 如果一定要在 PC 上推进，最值得做的下一步（非实测，是"约束求解"）

把 P1 改写成**可被公开数据约束的不等式**，而不是等一个测不出来的数：

1. 用 §4.1 的实测锚点定标：真实 910B 内核的 `aiv_scalar_wait_time / aiv_time` ≈ **9.3% ~ 10.1%**（另一 kernel）。
2. P1 预测 15.5%，与 10% 同量级 ⇒ **P1 在量级上站得住**，可作为"未被证伪"处理，但**不能宣称"被支持"**。
3. 反过来看 §4.2：`vector_stall / vec` ≈ **91% ~ 95%**（vector 密集 kernel）⇒ 若我们的内核也是 vector 密集，**`vector_stall` 大是预期行为**，P2 不能拿"`vector_stall ≈ 0`"当判死条件。
4. ⇒ **建议把 P2 的判据换成**：`aiv_scalar_wait_time` 与 `aiv_scalar_vector_stall_time` **是否同时非 0**。
   - 若 **`wait_time` 大而 `vector_stall` ≈ 0** ⇒ scalar 的阻塞全部记在显式 `wait_flag` 上 ⇒ 支持"显式 `V_S` 同步是主要等待源"（即 ping-pong 排水假设）；
   - 若 **`vector_stall` 大** ⇒ scalar 在 vector 忙时**发不出指令**（IQ 满）⇒ 机制是**队列背压**，切换假设。
   - 这个判据不依赖任何"应为 0"的先验，比原 P2 稳健。

---

## §7 未验证清单

1. **仿真模式 `instr_exe.csv` 里 `WAIT_FLAG` 行的 `cycles` 是否包含等待拍数** —— 未证实。若能证实，则路径 B 可直接给出 `V_S` 单价的**仿真值**（仍非实测）。需一次真实 `msprof op simulator` 运行（本机无 CANN）。
2. **AIV 向量 IQ 队列深度是否确为 64** —— 本文沿用了项目既有记录（2201 规格 `[官方]`），本轮**未独立复核**原始页面。
3. **`pto-isa` 记账层为何没有在飞状态** —— 是刻意简化还是遗漏，未见仓库文档说明。这影响"官方模型 16 拍"这条结论的可信度（§5.3 已按"不可信"处理）。
4. **`cannsim` 在本机是否真能装** —— 只做了可行性判定（无 WSL / 无 Docker / 盘余 14.2 GB / 要求 Linux），**未实际尝试**。若允许装 WSL2（需管理员 + 重启 + 数 GB 下载），路径 B 可能在本机打通。
5. **`cannsim` 的 172 算子数据集能否反解单指令代价** —— 只给聚合值，未尝试拟合；且那是 Ascend950 而非 910B，外推风险高。
6. **§4.2 的 kda 数据与 §4.1 的 chiro 数据为何 `vector_stall` 一个 0 一个大** —— 归因为"kernel 类型不同（vector 密集 vs 搬运密集）"是**假设**，未验证。
7. **`SetFlag` 侧承担排空**这一官方语义，是否意味着 `wait_time` 系统性地**低估**了 `V_S` 的真实代价 —— 未验证，但这是 P1 判据的一个潜在偏差来源。
8. **本文所有 `×1800` 折算** —— 系数由 §4.1 的 11586/6.436666 = 1800.0 锚定；但若目标 kernel 跑在不同频点（如 950 系列），折算需换系数。

---

## §8 参考链接表

| # | 类型 | 内容 | URL | 访问日期 |
|---|---|---|---|---|
| 1 | `[官方]` | msOpProf simulator 用户指南（"仿真模式…无需硬件"；`*.o` 提取要求；`tools/simulator/<soc>/lib`） | <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_simulator_user_guide.md> | 2026-05-13 |
| 2 | `[官方]` | 仿真模式性能数据（**输出只有 `code_exe.csv` / `instr_exe.csv` / `trace.json` / `visualize_data.bin`，无 `PipeUtilization.csv`**） | <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_simulator_performance_data.md> | 2026-05-13 |
| 3 | `[官方]` | 上板性能数据（`ai*_scalar_wait_time(us)`、`aiv_scalar_vector_stall_time(us)` 定义，A2/A3 专属表） | <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_performance_data.md> | 2026-05-13 |
| 4 | `[官方]` | msOpProf 使用指南（`target_link_libraries(add_sim PRIVATE runtime_camodel npu_drv)`） | <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_usage.md> | 2026-05-13 |
| 5 | `[官方]` | msOpProf 架构说明（算子仿真 vs 算子上板） | <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/development_guide/architecture.md> | 2026-05-13 |
| 6 | `[官方]` | `SetFlag`/`WaitFlag` API 文档（只给语义、**不给拍数**；"前序指令的所有读写操作都完成之后"） | <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag-WaitFlag.html> | 2026-05-13 |
| 7 | `[官方]` | 孪生调试（"CPU 域调试精度，NPU 域调试性能"） | <https://hiascend.com/developer/techArticles/20231215-2> | 2026-05-13 |
| 8 | `[官方]` | `pto-isa` 仓库（成本模型 / `perf_sim`） | <https://github.com/hw-native-sys/pto-isa> | 2026-05-13 |
| 9 | `[代码]` | `pto-isa` 记账层同步代价（`kVectorDrainCycles = 16`） | `include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp`（本地 `_ptoisatmpx/`） | 2026-05-13 |
| 10 | `[代码]` | `pto-isa` 逐指令代价表（`vadd` fp32 = 5.933726 + 2.066274×repeat） | `include/pto/costmodel/a2a3/cce_costmodel/cce_cycle_profiles.csv`（本地 `_ptoisatmpx/`） | 2026-05-13 |
| 11 | `[代码]` | `pto-isa` 时间线层（`CanAccept() { return current == nullptr; }` ⇒ 1 深） | `include/pto/costmodel/perf_sim/pipe_model.hpp`（本地 `_ptoisatmpx/`） | 2026-05-13 |
| 12 | `[课程]` | 浙大 HPC101 Lab3.5（simulator "适合检查…`SetFlag/WaitFlag` 等同步事件"；"性能非常糟糕，请设置较小的数据规模"） | <https://raw.githubusercontent.com/ZJUSCT/HPC101/main/docs/lab/Lab3.5-AscendC-Op/index.md> | 2026-05-13 |
| 13 | `[博客]` | Glerium's Blog（"部分 profiling 工具展示的指令级 cycle 数据可能来自**静态查表**…无法完整反映 pipeline stall、同步等待"） | <https://glerium.github.io/2026/07/16/ascendc/debug-printf-timing/> | 2026-05-13 |
| 14 | `[代码]` | `cannsim` 免卡方案（"toolkit only, no NPU driver — pure card-free simulation"，要求 Linux + CANN 9.1.0-beta.1） | <https://raw.githubusercontent.com/Cryspia/cann-api-explorer/main/README.md> | 2026-05-13 |
| 15 | `[代码]` | `cannsim` 172 算子（指令数, 时间）聚合表 | <https://raw.githubusercontent.com/Cryspia/cann-api-explorer/main/reports/INDEX.md> · <https://raw.githubusercontent.com/Cryspia/cann-api-explorer/main/reports/PERF.md> | 2026-05-13 |
| 16 | `[代码]` | **公开 910B `PipeUtilization.csv` 原始文件**（`wait_time` 1174 拍 / `vector_stall` 0） | <https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/main/experiments/operator_stack/evidence/formal_a322_profile/raw/Default/PipeUtilization.csv> | 2026-05-13 |
| 17 | `[代码]` | 同上，`MemoryDetail` 采集（`wait_time` 1063 拍 / `vector_stall` 0） | <https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/main/experiments/operator_stack/evidence/formal_a322_profile/raw/MemoryDetail/PipeUtilization.csv> | 2026-05-13 |
| 18 | `[代码]` | kda-ascendc 工程日志（`scalar_vector_stall` 22178 拍 / 1102140 拍，stall/vec ≈ 91%~95%） | <https://raw.githubusercontent.com/UsernameFull/kda-ascendc/main/docs/ASCENDC_V1_REFACTOR_PLAN_20260913.md> | 2026-05-13 |
| 19 | `[代码]` | 同步指令作为指令行出现的字面证据 `"SET_FLAG PIPE:MTE3,TRIGGERPIPE:VEC,FLAGID:0,"` | `Ascend/msopprof/test/ut/op_profiling/parse/data_visualizer/hotspotmap_visualizer/test_hotspotmap.cpp`（GitHub 代码检索） | 2026-05-13 |
| 20 | `[代码]` | 公开的 `instr_exe.csv` **解析脚本**（数据本身未入库） | <https://raw.githubusercontent.com/Littlebanbrick/hpc101/main/Lab3.5/lab3p5/sim86.py> | 2026-05-13 |
| 21 | `[代码]` | `tilelang-ascend` 的 camodel 库路径解析（`libruntime_camodel.so`） | <https://github.com/tile-ai/tilelang-ascend/blob/fe651760/tilelang/jit/adapter/libgen.py> | 2026-05-13 |
| 22 | `[查不到]` | 「AIV 单条向量指令 = 16 拍」的官方依据 | — | 2026-05-13 |
| 23 | `[查不到]` | 公开的 `core*_instr_exe.csv` 原始样本（含 `WAIT_FLAG` 行 `cycles`） | — | 2026-05-13 |
| 24 | `[查不到]` | 公开的「一次 `V_S` 排空 = N 拍」实测数据 | — | 2026-05-13 |

---

## 附录 A：本机可复现清单（证据留存）

| 路径 | 内容 |
|---|---|
| `_ptoisatmpx/` | `hw-native-sys/pto-isa` 浅克隆（sparse：`include/pto/costmodel` + `docs/costmodel`） |
| `_ptoisaprobe/probe_a.cpp` | 记账层探针（§2.4 全部输出） |
| `_ptoisaprobe/probe_b.cpp` | 时间线层探针（§2.5 全部输出） |
| `_ptoisaprobe/_msopprof_sim.md` | simulator 用户指南本地快照 |
| `_ptoisaprobe/_msopprof_sim_perfdata.md` | 仿真模式字段文档本地快照 |
| `_ptoisaprobe/_msopprof_perfdata.md` | 上板字段文档本地快照 |
| `_ptoisaprobe/_pub_pipeutil_910B.csv` | 公开 910B `PipeUtilization.csv`（Default） |
| `_ptoisaprobe/_pub_pipeutil_910B_mem.csv` | 公开 910B `PipeUtilization.csv`（MemoryDetail） |
| `_ptoisaprobe/_kda_plan.md` | kda-ascendc 工程日志本地快照 |
| `_ptoisaprobe/_hpc101_lab35.md` | HPC101 Lab3.5 本地快照 |
| `_ptoisaprobe/_glerium_printf.md` | Glerium 博客本地快照 |
| `_ptoisaprobe/_cannsim_readme.md` | cann-api-explorer README 本地快照 |

## 附录 B：本机实跑的命令与结果（可复核）

```powershell
# 1) CANN / 仿真器存在性
foreach($p in 'C:\Program Files\Ascend','C:\Ascend','C:\usr\local\Ascend','/usr/local/Ascend','D:\Ascend'){ ... }
#   ⇒ 全部 absent；$env:ASCEND_HOME_PATH / $env:ASCEND_HOME 为空
Get-ChildItem D:\ -Recurse -Depth 3 -Filter 'msopprof*'   # ⇒ 空
Get-ChildItem D:\ -Recurse -Depth 3 -Filter 'camodel'     # ⇒ 空

# 2) 容器/子系统
wsl --status      # ⇒ "未安装用于 Linux 的 Windows 子系统"
Get-Command docker  # ⇒ NOT FOUND
(Get-PSDrive D).Free/1GB  # ⇒ 14.2

# 3) pto-isa 探针
g++ -std=c++20 -O0 -I"...\_ptoisatmpx\include" probe_a.cpp -o probe_a.exe   # exit 0
g++ -std=c++20 -O0 -I"...\_ptoisatmpx\include" probe_b.cpp -o probe_b.exe   # exit 0
.\probe_a.exe   # ⇒ §2.4 输出
.\probe_b.exe   # ⇒ §2.5 输出

# 4) 公开 CSV 解析
py -3 -c "import csv,io; ..."   # ⇒ §4.1 表格
```
