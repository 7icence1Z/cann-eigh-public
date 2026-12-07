# msopprof 操作手册（Ascend 910B / Atlas A2，架构版本 2201）

> 适用对象：本项目 fp32 实数对称 `eigh` 内核（40 AIV / 20 AIC，UB 188416 B，n=16 实执行 830 条向量语句、52.85 µs、≈111 cycles/语句）。
> 本文件是**操作手册**：命令可直接复制粘贴；每条结论都标 URL + 年份 + 出处类型。
> 全部源码级结论取自 `Ascend/msopprof@master`（同源镜像 `gitcode.com/Ascend/msopprof`，2026-11 拉取）。
> 凡"官方文档没写、由我据官方示例或源码推导"的，一律标注 **【推导】**；凡本轮没取到原文的，进 §9 未证实清单。

---

## §0 七行摘要

1. `msopprof` 的可用 flag 是**源码可枚举的确定集合**：上板 19 个、仿真 16 个（`ms_op_prof.cpp`）。`--ascendcl` / `--sys-hardware-mem` **不属于 msopprof**，它们属于整网级 `msprof`（且现版本 msprof 文档里也已无这两个 flag）——写进 msopprof 命令行会**硬报错**，写在 `./app` 之后则被**原样喂给 app**（静默失效）。
2. A2 上 `PipeTimeline` / `InstrTimeline` / `PcSampling` 是**硬报错**（`Unexpected argument in --aic-metrics, maybe in wrong soc platform`），**不是静默忽略** —— 这点比预期好，不会白等一轮采集。
3. `PipeUtilization.csv` 在 A2 上是真实硬件计数器聚合：`aiv_scalar_vector_stall_time`＝标量因 **VECTOR IQ 满**被阻塞；`aiv_scalar_stall_by_ub_time`＝标量**被 UB 阻塞**；`ai*_scalar_wait_ib_time`＝标量**等 IB 取指**。三者是"标量为何慢"的三个正交证据。
4. UB 的 8× 是**精确可预测事件**：2201 是 48 bank / 16 bank group（3 bank/组），Vector 每拍从**每个 bank group 只取一行**；一次 Repeat 的 8 个 DataBlock 若落同一 group ⇒ **8 拍**。官方两组对照：`blk_stride=16` ⇒ 8 拍，`blk_stride=8` ⇒ 4 拍；修法是步长 144→145 并多申请 256 B。
5. `ResourceConflictRatio.csv` 只给**cycle 占比**，给不出"这次 Repeat 到底几拍"。要看 8× 是否真的发生：用 `blkStride` 解析判据（`拍数 = max(1, gcd(blkStride,16)/2)` **【推导】**），或 simulator 逐指令 UB 冲突列，或只改 stride 的 A/B 重跑。
6. ⚠️ **能力边界（最重要）**：上板 `Source` 热点图在 A2 上**没有逐行耗时/cycle 列**（只有执行次数、L2 命中率、Process Bytes）。"282 条标量语句吃掉 82% 时间"**必须**靠 simulator 的 `core*_code_exe.csv`（有 `cycles` 列），板端只能给聚合值 + 静态指令占比拆分。
7. simulator 能给出"1 条 AscendC 语句 = 几条 ISA"的硬数字（`code_exe.csv` 的 `call_count` + `instr_exe.csv` 按 `addr` 去重计数，行号靠 `llvm-symbolizer` 反查）；但官方明示仿真**对访存延迟与带宽不保真**，cycle 数只能当**比例**参考，不能当绝对时间。

---

## §1 完整命令行

### 1.1 第 0 步：确认工具存在与版本

```bash
which msopprof && msopprof -V
echo $ASCEND_HOME_PATH
ls $ASCEND_HOME_PATH/tools/simulator/     # 仿真器目录名，simulator 的 --soc-version 要与之匹配
```

`msopprof` 是 CANN 包自带可执行文件，无需单独安装
（出处：`docs/zh/user_guide/msopprof_user_guide.md` §注意事项，2026，官方仓库文档）。

### 1.2 上板（device）模式：**19 个 flag 的完整清单**

> 出处：`csrc/op_profiling/interface/ms_op_prof.cpp` → `BuildDeviceArgParser()`，
> <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/interface/ms_op_prof.cpp>（2026，源码，逐字）。

```text
-h  --help
-V  --version
-v              (deprecated，无长名)
    --config <path.o>
    --application <CMD>
    --output <dir>
    --aic-metrics <MetricsLists>
    --kernel-name <str>
    --launch-count <str>                   默认 "1"
    --launch-skip-before-match <str>       默认 "0"
    --replay-mode <kernel|application|range>  默认 kernel
    --kill <on|off>                        默认 off
    --mstx <on|off>                        默认 off
    --mstx-include <a|b>
    --warm-up <0..500>                     默认 "5"
    --dump <on|off>                        默认 off（仅 TimelineDetail 下有效）
    --core-id <0|31>                       （仅 TimelineDetail 下有效）
    --custom-input <json>
    --instr-timeline-pipe <"mte1|vector">  （需 InstrTimeline，A2 不可用）
```

**只有这 19 个。** 文档《表 2 msOpProf可选参数表》与源码一致
（出处：`docs/zh/user_guide/msopprof_user_guide.md` 表 2，2026，官方仓库文档）。

**`--aic-metrics` 的合法取值**（A2 上板，来自 `DEVICE_AIC_METRICS_SUPPORT_MAP` 源码）：

| 取值 | A2(910B) | 说明 / 产物 |
|---|---|---|
| `Default` | ✅ 全产品 | 等价于 7 个 CSV 全开 |
| `PipeUtilization` | ✅ 全产品 | `PipeUtilization.csv` |
| `ArithmeticUtilization` | ✅ 全产品 | `ArithmeticUtilization.csv` |
| `L2Cache` | ✅ 全产品 | `L2Cache.csv` |
| `Memory` | ✅ 全产品 | `Memory.csv` |
| `MemoryL0` | ✅ 全产品 | `MemoryL0.csv` |
| `MemoryUB` | ✅ 全产品 | `MemoryUB.csv` |
| `ResourceConflictRatio` | ✅ 全产品 | `ResourceConflictRatio.csv` |
| `KernelScale` | ✅ 910B | 代码段归因（需 kernel 内打点） |
| `Occupancy` | ✅ 910B | 核间负载分析图 |
| `TimelineDetail` | ✅ 910B | 板端采 + 仿真流水/热点图（场景受限，见 §9） |
| `Roofline` | ✅ 910B | 与 Default 绑定 |
| `BasicInfo` | ✅ 910B | `OpBasicInfo.csv` |
| `Source` | ✅ 910B | 算子代码热点图（**需 `-g`**） |
| `MemoryDetail` | ✅ 910B | 动态插桩 → 才会出现 `aic_mte1/mte2_active_bw` |
| `PipeTimeline` | ❌ **950 专属** | 硬报错 |
| `InstrTimeline` | ❌ **950 专属** | 硬报错 |
| `PcSampling` | ❌ **950 专属** | 硬报错 |

> 出处：`csrc/op_profiling/argparser/arg_checker.cpp` 的 `DEVICE_AIC_METRICS_SUPPORT_MAP`（2026，源码，逐行）。
> 取值**大小写不敏感**：`ParseValue()` 对每个逗号分段做了 `tolower()`，所以 `PipeUtilization` 与 `pipeutilization` 等价（出处：`csrc/op_profiling/common/prof_args.cpp` `ParseValue`，2026，源码）。

### 1.3 上板：四条可直接抄的命令

**(A) 基线：一次拿全 7 个 CSV**

```bash
msopprof --output=$HOME/prof/eigh_base --aic-metrics=Default ./eigh_main
```

**(B) 本次归因主用：CSV + 逐行热点**

```bash
msopprof --output=$HOME/prof/eigh_src \
  --aic-metrics=PipeUtilization,ResourceConflictRatio,ArithmeticUtilization,MemoryUB,Source \
  ./eigh_main
```

> ⚠️ 只写 `--aic-metrics=Source` 时**不会生成任何 CSV**（`Source` 不在 `METRICS_CSV_MAP` 里）。要 CSV 必须显式把 CSV 类指标列进来。出处：`common/defs.h` 的 `METRICS_CSV_MAP`（只有 7 项），2026，源码。

**(C) 代码段归因（KernelScale）**

```bash
msopprof --output=$HOME/prof/eigh_ks \
  --aic-metrics=KernelScale,PipeUtilization,ResourceConflictRatio,MemoryUB \
  ./eigh_main
```

**(D) 多次 launch / 稳态**

```bash
msopprof --output=$HOME/prof/eigh_multi \
  --aic-metrics=PipeUtilization,ResourceConflictRatio \
  --launch-count=3 --launch-skip-before-match=1 --warm-up=20 --kill=on \
  ./eigh_main
```

> `--launch-count` **默认是 1**（只采第一个 launch）；`--warm-up` 默认 5，目的是先把芯片频率拉满，避免短 kernel 降频导致数字偏低（官方原文：`--warm-up` "会达不到芯片提频的最小任务耗时产生降频"）。
> 出处：`docs/zh/user_guide/msopprof_user_guide.md` 表 2 的 `--launch-count` / `--warm-up` 行，2026，官方仓库文档。

### 1.4 仿真（simulator）模式：**16 个 flag**

> 出处：`ms_op_prof.cpp` → `BuildSimulatorArgParser()`（2026，源码，逐字）。

```text
-h  --help
-V  --version
-v
    --config <path.o>
    --application <CMD>
    --export <str>                          ← 仅 simulator
    --output <dir>
    --kernel-name <str>
    --launch-count <str>
    --aic-metrics <MetricsLists>
    --mstx <on|off>
    --mstx-include <a|b>
    --soc-version <Ascendxxxx>              ← 仅 simulator
    --core-id <0|31>
    --timeout <1..2880>                     ← 仅 simulator，单位分钟
    --dump <on|off>
```

**simulator 的 `--aic-metrics` 只有 4 个合法值**（`SIMULATOR_AIC_METRICS_SUPPORT_MAP`，2026，源码）：

| 取值 | 平台 | 作用 |
|---|---|---|
| `PipeUtilization` | 全产品 | 指令流水（**默认采集**） |
| `ResourceConflictRatio` | A2/A3/310P/950 | **默认也采集**；开它才看得到同步事件细节（A2/A3 展示为 `SET_FLAG`/`WAIT_FLAG`） |
| `PMSampling` | **仅 A2/A3** | 内存通路吞吐率波形图（默认不开；`--core-id` 对它无效） |
| `Overhead` | **仅 A2/A3** | scalar 头开销：`cache_time`（ICache 发出→进 IQ）+ `ccu_time`（进 IQ→pop 出） |

> 在 simulator 里写 `Source` / `KernelScale` / `Default` **会硬报错**（"maybe in wrong run mode"）。
> 仿真模式的代码热点图是**默认产物**（只要有 `-g`），不需要 Source 指标。
> 出处：`docs/zh/user_guide/msopprof_simulator_user_guide.md` 表 1 + `arg_checker.cpp`，2026，官方文档 + 源码。

**仿真命令：**

```bash
# 1) 选对仿真器库目录（A2 = dav_2201；务必先 ls 确认实际目录名，见 §9-6）
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/tools/simulator/dav_2201/lib:$LD_LIBRARY_PATH

# 2) 跑（--application/可执行 模式用 --soc-version）
msopprof simulator --soc-version=Ascend910B1 \
  --output=$HOME/prof/eigh_sim --timeout=10 ./eigh_sim

# 3) 或者不指定 --soc-version，纯靠 LD_LIBRARY_PATH 选仿真器
msopprof simulator --output=$HOME/prof/eigh_sim ./eigh_sim
```

> ⚠️ **`--config`（.o 文件）模式下，A2/A3 不允许同时给 `--soc-version`**，会硬报错
> `--soc-version is not effective in A2/A3 config mode`（出处：`arg_checker.cpp` `CheckSimSocVersion`，2026，源码逐字）。

### 1.5 ⚠️ 在 A2 上会被**静默忽略**的 flag（这个坑必须记住）

源码里 `ArgParser::Parse()` 的语义是关键：

```cpp
while (!s.Eos()) {
    std::string args = s.Get();
    if (args[0] != '-') {   // 第一个非 '-' 开头的 token
        ParseNoneOption(s, config);   // 剩下所有 token 原样收进 argApps
        return Either::Right(s);
    }
    ...
}
```
（出处：`csrc/op_profiling/argparser/parser.h` 第 216–229 行，2026，源码逐字）

⇒ **参数解析在遇到第一个非 `-` 开头的 token 时就停止**，其后所有内容（包括 `--xxx`）都被拼进 `argApplication`，最终变成 app 的 argv。

| # | 写法 | 后果 | 静默？ |
|---|---|---|---|
| 1 | `msopprof ./eigh_main --aic-metrics=Source` | `--aic-metrics=Source` 被当成 app 的参数收走，**指标没开、不报错、无热点图** | ✅ **静默** |
| 2 | `msopprof --application=./eigh_main arg1 arg2` | `arg1 arg2` **被丢弃**（`NormalizeApp` 只在 `argApplication` 为空时才用 `argApps`），且 `--application` 本身会打一条 deprecation warn | ✅ **静默**（只丢参数） |
| 3 | `--aic-metrics=Source` 但编译没加 `-g` | 采集成功，但**不展示热点图**（官方原文："否则 msOpProf 不会展示热点图"） | ✅ **静默** |
| 4 | `--aic-metrics=KernelScale` 但 kernel 内没调 `MetricsProfStart/Stop` | 采集成功，**没有代码段数据** | ✅ **静默**（机制性） |
| 5 | `--aic-metrics=Source`（单独） | **一个 CSV 都不生成** | ✅ **静默** |
| 6 | `--aic-metrics=MemoryDetail` 失败时 | 对应栏位显示 `NA`，`PipeUtilization.csv` 里**不出现** `aic_mte1/mte2_active_bw` 列 | ✅ **静默**（官方明示） |

> 正确的写法永远是：**所有 msopprof 参数放在 `./app` 之前**。
> 官方原文："使用 ./app 时，需将 msOpProf 的相关参数添加到 ./app 前，以确保相关功能生效。"
> 出处：`msopprof_user_guide.md` 表 2 `--application` 行（2026，官方文档）+ `parser.h`/`arg_normalize.cpp`（2026，源码）。

### 1.6 A2 上会**硬报错**的 flag（好消息：不会白等）

| 写法 | 报错原文 | 出处 |
|---|---|---|
| `--aic-metrics=InstrTimeline` | `Unexpected argument in --aic-metrics, maybe in wrong soc platform` | `arg_checker.cpp` `CheckMetrics` |
| `--aic-metrics=PipeTimeline` | 同上 | 同上 |
| `--aic-metrics=PcSampling` | 同上 | 同上 |
| `--aic-metrics=Source` **在 simulator 模式** | `maybe in wrong run mode` | 同上 |
| `--ascendcl=on` / `--sys-hardware-mem=on`（写在 app 前） | `unexpected argument --ascendcl` （`ParseMissMatch` → 解析失败，退出） | `parser.h` `Switch/Option::ParseLongName` |
| `--timeout=10`（在**上板**模式） | `unexpected argument --timeout`（device 解析器未注册该 flag） | `ms_op_prof.cpp` |
| `--soc-version=...`（在**上板**模式） | `unexpected argument --soc-version` | 同上 |
| `--dump=on` 但没给 `--aic-metrics=TimelineDetail` | `--dump requires --aic-metrics=TimelineDetail.` | `arg_checker.cpp` `CheckDump` |
| `--core-id=0` 但没给 `TimelineDetail` | `--core-id requires --aic-metrics=TimelineDetail.` | `arg_checker.cpp` `CheckCoreId` |
| `--instr-timeline-pipe` 但没给 `InstrTimeline` | `--instr-timeline-pipe only support when --aic-metrics include InstrTimeline.` | `arg_checker.cpp` |

### 1.7 关于你点名的 `--ascendcl` / `--sys-hardware-mem`

**结论：这两个不是 msopprof 的 flag，是整网级 `msprof` 的（而且是旧版本口径）。**

- msopprof 上板 19 个 / 仿真 16 个 flag 全部逐字列在上面（源码枚举），**没有** `--ascendcl`、`--sys-hardware-mem`、`--aicpu`、`--sys-cpu-profiling` 等。
- 现版本 `msprof`（整网/模型级）文档里的参数是：`--application --output --reports --parse --analyze --export --query --collection-dir --iteration-id --model-id --task-time --type --rule --summary-format --clear --python-path`，**同样没有** `--ascendcl` / `--sys-hardware-mem`
  （出处：<https://gitcode.com/Ascend/msprof/blob/master/docs/zh/user_guide/msprof_parsing_instruct.md> 与 `docs/zh/quick_start/msprof_quick_start.md`，2026，官方文档）。
- 所以 `--ascendcl` / `--sys-hardware-mem` 属**更早 CANN 版本的 msprof profiling CLI**；在本轮工具链上按旧教程敲会直接失败。**不要把它们写进 msopprof 命令。**
- 整网级的正确写法（会采 host 侧 + ACL 层，能看到 tiling/launch 时间）：
  ```bash
  msprof --application="./eigh_main" --output=$HOME/prof/net
  ```
  （出处：`msprof_quick_start.md` §2.2.2，2026，官方文档逐字示例 `msprof --application="python3 ${HOME}/train.py" --output=${HOME}/prof_output`）

### 1.8 顺手做的一次免费标定：反算真实主频

`PipeUtilization.csv` / `MemoryUB.csv` 里同一 block 的 `aiv_total_cycles / aiv_time(us)` 就是实测主频。
官方 quick_start 给出的示例数据（8 block）反算结果：

| block | aiv_time(us) | aiv_total_cycles | 比值 |
|---|---|---|---|
| 0 | 7.456666 | 13422 | 1800.0 MHz |
| 1 | 9.914444 | 17846 | 1800.0 MHz |
| … | … | … | 8/8 行均 1800.0 MHz |

> 出处：`docs/zh/quick_start/msopprof_quick_start.md` §2.3.3 表格，2026，官方文档（表格数据本身），比值计算为本次 **【推导】**。
> 用途：拿我们自己 CSV 的一行除一下，确认采集没被降频污染（若明显 <1800，先加大 `--warm-up`）。

---

## §2 `PipeUtilization.csv` 逐列解释

> 出处：`docs/zh/user_guide/msopprof_performance_data.md` §PipeUtilization，`<!-- npu="A3,910b" id15 -->` 段落的表 1，2026，官方文档逐列逐字。
> 列名里的 `ai*` 是占位符：上板 Cube 侧写成 `aic_`，Vector 侧写成 `aiv_`。例如 `ai*_scalar_time(us)` 实际会出现 `aic_scalar_time(us)` 与 `aiv_scalar_time(us)` 两列。
> 文档明确的计量口径原文："表中的字段说明里每一个 ratio 的 total cycle 表示的是 cube 核或者 vector 核上的 cycle 数"。

### 2.1 基础标识与总量

| 列 | 单位 | 含义 |
|---|---|---|
| `block_id` | — | Task 运行切分数量，对应 Task 配置的核数 |
| `sub_block_id` | — | 每个 block 的名称与序号（如 `vector0`） |
| `aic_time(us)` | µs | 该 block 在**每个 AI Cube Core** 上的执行时间 |
| `aic_total_cycles` | cycle | 该 block 在 Cube Core 上的 cycle 总数 |
| `aiv_time(us)` | µs | 该 block 在**每个 AI Vector Core** 上的执行时间 |
| `aiv_total_cycles` | cycle | 该 block 在 Vector Core 上的 cycle 总数 |

**用法**：`aiv_total_cycles` 是本手册所有"每条语句几拍"计算的分母/分子来源。40 个 AIV 核里真正在跑的核，看有几行非空。

### 2.2 各 pipe 的耗时与占比

| 列 | 单位 | 含义 |
|---|---|---|
| `aiv_vec_time(us)` | µs | **vec 类型指令**（向量类运算）耗时 |
| `aiv_vec_ratio` | 0~1 | vec 指令 cycle 在 total cycle 中的占比 |
| `aic_cube_time(us)` | µs | Cube 指令（fp16/s16 矩阵类）耗时 |
| `aic_cube_ratio` | 0~1 | Cube 指令 cycle 占比 |
| `ai*_scalar_time(us)` | µs | **scalar 类型指令**（标量类运算）耗时 |
| `ai*_scalar_ratio` | 0~1 | scalar 指令 cycle 占比 |
| `aic_fixpipe_time(us)` / `aic_fixpipe_ratio` | µs / 0~1 | fixpipe（L0C→GM/L1）耗时 / 占比 |
| `aic_mte1_time(us)` / `aic_mte1_ratio` | µs / 0~1 | MTE1（L1→L0A/L0B）耗时，**不含搬运等待** / 占比 |
| `ai*_mte2_time(us)` / `ai*_mte2_ratio` | µs / 0~1 | MTE2（GM→AICORE）耗时 / 占比 |
| `ai*_mte3_time(us)` / `ai*_mte3_ratio` | µs / 0~1 | MTE3（AICORE→GM）耗时 / 占比 |

### 2.3 标量发射：单发 vs 双发

| 列 | 单位 | 含义 |
|---|---|---|
| `ai*_scalar_single_time(us)` | µs | scalar 指令的**单发**（一拍发射一条指令）指令时间 |
| `ai*_scalar_dual_time(us)` | µs | scalar 指令的**双发**（一拍发射两条指令）指令时间 |

**判读**：令
```
single_frac = aiv_scalar_single_time / (aiv_scalar_single_time + aiv_scalar_dual_time)
```
- `single_frac ≈ 0.5` ⇒ 双发基本生效（一半的拍发了两条）；
- `single_frac > 0.7` ⇒ 标量几乎全在单发 ⇒ **依赖链太长 / 指令间无法配对**。这是"标量语句贵"最常见的真因，且它**与语句条数无关**——删语句没用，要打断依赖（预计算、拆循环、减少 `if` 之间的数据耦合）。
- 注意：`single_time + dual_time` 不一定等于 `scalar_time`，差额来自 `wait` / `stall` 类列。

### 2.4 标量的四类等待（本手册的核心）

| 列 | 单位 | 含义（官方原文） |
|---|---|---|
| `ai*_scalar_wait_time(us)` | µs | scalar 指令的**核内 wait 指令**阻塞时间 |
| `ai*_scalar_wait_id*_time(us)` | µs | scalar 指令的**核间 wait 指令（ID0~ID15）**阻塞时间（有数据才展示） |
| `aic_scalar_mte1_stall_time(us)` | µs | scalar 因 **MTE1 IQ 队列已满**造成的阻塞 |
| `ai*_scalar_mte2_stall_time(us)` | µs | scalar 因 **MTE2 IQ 队列已满**造成的阻塞 |
| `ai*_scalar_mte3_stall_time(us)` | µs | scalar 因 **MTE3 IQ 队列已满**造成的阻塞 |
| `aic_scalar_cube_stall_time(us)` | µs | scalar 因 **CUBE IQ 队列已满**造成的阻塞 |
| **`aiv_scalar_vector_stall_time(us)`** | µs | scalar 因 **VECTOR IQ 队列已满**造成的阻塞 |
| **`ai*_scalar_wait_ib_time(us)`** | µs | scalar 的 **IB 等待 Icache** 时间 |
| **`aiv_scalar_stall_by_ub_time(us)`** | µs | scalar **被 UB 阻塞**的时间 |

### 2.5 ICache

| 列 | 单位 | 含义 |
|---|---|---|
| `ai*_icache_miss_rate` | 0~1 | **ICache 缺失率**，即未命中 instruction 的 L1 cache，"数值越小越好" |

### 2.6 带宽列（活active cycle 口径）

| 列 | 单位 | 含义 |
|---|---|---|
| `aic_mte3_active_bw(GB/s)` / `aiv_mte3_active_bw(GB/s)` | GB/s | MTE3 数据量 / active cycle |
| `aiv_mte2_active_bw(GB/s)` | GB/s | MTE2（DDR→AICORE AIV）数据量 / active cycle |
| `aic_fixpipe_active_bw(GB/s)` | GB/s | fixpipe（L0C→OUT/L1）数据量 / active cycle |
| `aic_mte1_active_bw(GB/s)` | GB/s | Cube MTE1（L1→L0A/L0B）带宽。**A2/A3 只有开 `--aic-metrics=MemoryDetail` 才出现** |
| `aic_mte2_active_bw(GB/s)` | GB/s | Cube MTE2（GM→L1、GM→L0A/L0B）带宽。**同上，需 MemoryDetail** |

---

### 2.7 三个重点问题的直接回答

#### Q1：`aiv_scalar_vector_stall_time` 高 ⇒ 说明什么？怎么降？

**官方定义**：scalar 指令因 **VECTOR IQ 队列已满** 造成的阻塞时间。

**物理含义**：VECTOR 指令队列深度在 2201 上是 **64**（出处：`npu_arch_2201.html` §5 指令队列深度，2026，官方文档表格）。队列满 ⇒ 说明**向量单元排满了活，标量单元还想再塞一条向量指令但塞不进去**。也就是说：**不是向量太慢，而是标量发得太猛 + 每条向量指令"太小"**，导致 64 深队列被大量"微型向量指令"占据后反压标量。

**典型成因**（按可能性排序）：
1. **Repeat 太短**：每条 AscendC 向量语句只处理很少元素（如 64 个 fp32 = 1 个 repeat 的一部分），准备开销（mask/stride/地址）远大于计算量。830 条语句处理 n=16 的矩阵，正是这个形态。
2. **标量预计算与向量发射交错**：标量算完一个地址就立刻发一条向量指令，形成"1 标量 : 1 向量"的紧耦合节奏。
3. **同一个 UnaryRepeatParams/BinaryRepeatParams 被反复重构**，每轮重新算 stride 的标量开销把队列喂满。

**怎么降**（按性价比排序）：
1. **合并语句、加大 Repeat**：把多个小语句合成一条带 `RepeatTimes>1` 的大语句。这是对 830 条语句最直接的杠杆——目标是把"语句数"降到几百条以下，而不是让每条更快。
2. **把标量预计算提到循环外**：地址/stride/mask 在循环外一次算好，循环体内只用增量。
3. **用 `SetMaskCount`/`SetMaskNorm` 之外的重复次数方式**，减少每轮 mask 重设（每次重设 mask 都要写向量寄存器 + 可能引入 `SET_FLAG`）。
4. 若 `aiv_scalar_vector_stall_time` 高的同时 `aiv_vec_ratio` 也很高（比如 >0.7），说明是**好事**（流水吃满了）；只有当 `aiv_vec_ratio` 低而 stall 高时，才是真正的"队列被垃圾指令塞满"。

#### Q2：`aiv_scalar_stall_by_ub_time` 高 ⇒ 说明什么？

**官方定义**：scalar 指令**被 UB 阻塞**的时间。

**物理含义**：标量单元在**等 UB 的访问**——要么等自己在读写 UB（标量访存路径比向量窄且延迟高），要么等前一条向量指令把结果写回 UB（标量想读它，但还没有 `WAIT_FLAG` 完成）。在 A2 的 membase 架构下，**标量读 UB 是个慢操作**，而 8× bank 冲突会把这个等待直接放大（见 §3）。

**典型成因**：
1. 标量循环里出现 `localTensor.GetValue(i)` 之类的**标量读 UB**——每读一个元素就是一次 UB 访问。
2. 归约/累加写成标量循环（`for (i..) sum += x[i]`），而不是向量 `ReduceSum`。
3. 标量在等上一条向量指令的结果（隐藏的 RAW 依赖），但因为没有显式 `SetFlag/WaitFlag`，编译器用 UB 写回点当作同步。

**怎么降**：
1. **消灭标量读 UB**：把标量中间量留在通用寄存器里；需要"缩成标量"的地方改用 `WholeReduceSum`/`ReduceSum`/`GetReduceMaxMinCount` 之类的向量归约 API。
2. 若必须读少量元素，用**一次 DataCopy 搬到寄存器友好的位置**或改为向量 `Gather`（A2 支持 `VGATHER`/`VGATHERB`）。
3. 检查是否**缺 `SetFlag/WaitFlag`** 导致隐式长等待；显式同步往往比让硬件瞎等更便宜。

#### Q3：`icache_miss_rate` 高 ⇒ 说明什么？

**官方定义**：ICache 缺失率 = 未命中 instruction 的 L1 cache，**数值越小越好**。

**物理含义**：取指被打断。L1 ICache 容量有限（量级 16~32 KB，**具体值官方未给，见 §9**）。830 条向量语句 + 标量 QL 循环，若被 `-O2` 大量 unroll，代码段很容易超出 ICache ⇒ 循环体反复取指缺失 ⇒ 每拍都在等指令。

**协同证据**：`ai*_scalar_wait_ib_time`（IB 等 Icache）应与 `icache_miss_rate` **同向变化**。两者同时高 ⇒ 结论非常硬：**代码体积问题，不是算法问题**。

**怎么降**：
1. **减少 unroll**：`#pragma unroll 1` 或降低编译器 unroll 因子；
2. **缩小热循环体**：把冷路径（边界处理、错误分支）移出内层循环；
3. **拆分 kernel**：把不同阶段拆成独立 kernel（代价是多次启动税，需权衡）；
4. 用 §5 的 `KernelScale` 定位**到底是哪一段代码把 ICache 挤爆**（看该段的 `wait_ib` 是否独占）。

> **【推导】** A2 的 ICache 容量官方没有公开数字。若 `icache_miss_rate` 高，先做 A/B：把一段代码注释掉重测，看 miss rate 是否随代码体积单调变化——这比猜容量可靠。

---

### 2.8 「什么样的组合 ⇒ 什么样的病因」查表

> 阈值说明：官方**没有给任何健康值**。下表"警戒/病态"是我按"占 `aiv_time` 的比例"给的**工程经验阈值**，请用你们已知好/坏的两个版本各跑一次来校准（校准方法：同一列在好版本 vs 坏版本的差值，就是你的真实分辨率）。

| # | 观测组合（同一 block 行） | 病因判定 | 先动哪个杠杆 |
|---|---|---|---|
| 1 | `aiv_vec_ratio` 低(<0.3) + `ai*_scalar_ratio` 高(>0.25) + `aiv_scalar_vector_stall_time`/`aiv_time` >0.15 | **标量反压向量**：向量队列被微型指令塞满，标量在排队 | 合并语句 / 加大 Repeat（**优先**）→ 再谈单条优化 |
| 2 | `ai*_scalar_ratio` 高 + `aiv_scalar_stall_by_ub_time`/`aiv_time` >0.10 | **标量读 UB**：标量访存路径窄 | 消灭标量读 UB，改向量归约 API |
| 3 | `ai*_scalar_wait_ib_time`/`aiv_time` >0.05 **且** `icache_miss_rate` >0.05 | **代码体积超 ICache** | 降 unroll / 拆 kernel / 缩热路径 |
| 4 | `single_frac` >0.7 且 `ai*_scalar_ratio` 高 | **标量无法双发**：依赖链太长 | 打断依赖、预计算、减少分支耦合 |
| 5 | `aiv_vec_ratio` 高(>0.7) 且 总 cycle 仍大 | **算力真饱和** | 只能去算法层（减工作量 / 换算法），工具帮不上 |
| 6 | `ai*_mte2_ratio` 高 + `aiv_vec_ratio` 低 | **搬运瓶颈** | 大块 `DataCopyPad`、双缓冲、提高 GM 连续性 |
| 7 | `ai*_mte3_ratio` 高 | **回写瓶颈** | 合并写出、减少中间结果回 GM |
| 8 | 所有 ratio 都低 + `aiv_time` 仍远小于墙钟时间 | **头开销 / 启动税为主** | 不是 kernel 内问题 → 去 host 侧（`msprof` 整网） |
| 9 | `ResourceConflictRatio.csv` 的 `aiv_vec_bankgroup_cflt_ratio` 高 而 scalar 低 | **纯 stride 冲突**（见 §3） | 改 `blkStride` |
| 10 | `aiv_scalar_mte2_stall_time` 高 | MTE2 队列满（AIV 侧 MTE2 深度仅 **16**） | 减少并发搬运条数、合并搬运 |
| 11 | `ai*_scalar_wait_id*_time` 出现（多个 ID） | **跨核同步在等** | 减少同步点 / 改同步原语 |

> 队列深度依据：2201 的 AIV 侧 MTE2=16、MTE3=16、Vector=64；AIC 侧 Cube=16、MTE1/2/3=32、FixPipe=32
> （出处：`npu_arch_2201.html` §5，2026，官方文档表格，逐字）。

---

## §3 `ResourceConflictRatio.csv` —— 四类冲突与 8× 判据

> 出处：`msopprof_performance_data.md` §ResourceConflictRatio（A2/A3 段），2026，官方文档逐列。
> 文件定位（官方原文）："UB 上的 bank group、bank conflict 和资源冲突率在所有指令中的占比，建议减少/避免对于同一个 bank 读写冲突或 bank group 的读读冲突"
> （出处：`perf_tuning.html`，<https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html>，2026，官方文档）。

### 3.1 四类冲突各自是什么

| 类别 | 列名（A2） | 含义 | 触发条件 |
|---|---|---|---|
| **bank group 冲突** | `aiv_vec_bankgroup_cflt_ratio` | **读读冲突 / 写写冲突**：一次 Repeat 的 8 个 DataBlock（或多个 src）落进同一个 bank group | 组号相同 |
| **bank 冲突** | `aiv_vec_bank_cflt_ratio` | **读写冲突**：src 与 dst **落在同一个 bank**（同组但不同 bank 也算不同） | bank 号相同 |
| **资源冲突** | `aiv_vec_resc_cflt_ratio` | 多个 pipe/多条指令抢同一硬件资源 | 调度层面 |
| **MTE 冲突** | `aiv_vec_mte_cflt_ratio` | MTE 搬运与向量计算抢 UB 端口 | 搬运与算并发 |
| （参照）总冲突 | `aiv_vec_total_cflt_ratio` | 以上合计 | — |
| （参照）向量等待 | `aiv_vec_wait_ratio` | Vector 单元被阻塞的 cycle 占比 | — |
| （参照）Cube 侧 | `aic_cube_wait_ratio` / `aic_mte1_wait_ratio` / `ai*_mte2_wait_ratio` / `ai*_mte3_wait_ratio` | 各 pipe 被阻塞的 cycle 占比 | — |

**判读优先级**：`bankgroup` > `bank` > `resc` > `mte`。
- `bankgroup_cflt_ratio` 高 ⇒ **地址/步长问题**，改 `blkStride` 或补 256 B padding 就能消掉，是**最便宜的高收益项**；
- `bank_cflt_ratio` 高 ⇒ src/dst 撞同一 bank ⇒ 调整 tensor 基址（错开 4 KB 的整数倍）；
- `resc_cflt_ratio` / `mte_cflt_ratio` 高 ⇒ 调度/同步问题，改指令顺序或双缓冲，收益通常不如前两者确定。

### 3.2 A2 的 UB bank 结构（8× 的来源）

> 出处：`avoid_bank_conflict_npu_arch_2201.html`，<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>（2026，官方文档，逐字）。

官方原文要点：
- UB 总大小 **192K**，划分为 **48 个 bank**，每 bank 由 **128 行**组成，**每行 32 B**；
- 48 bank 进一步组织为 **16 个 bank group，每组 3 个 bank**，例："bank15、bank31 和 bank47 组成一个 bank group"；
- "Vector 计算单元每拍（一个指令周期）能够从**每个 bank group** 中读取或写入**一行**数据"；
- **写写冲突表 2**：`dst地址=0x1FE00, blk_stride=16` ⇒ "8个DataBlock均在一个bank group下，故全部冲突，**8拍**完成一个Repeat的写入"；`blk_stride=8` ⇒ "**4拍**完成一个Repeat的写入"；
- **读读冲突表 4**：同地址、同 stride，结论相同（8 拍 / 4 拍）。

**地址 → bank group 的精确映射【推导】**：由 `bank15/31/47 同组` 可推出 group = bank mod 16；bank 跨度 = 128×32 B = 4096 B ⇒ bank = addr >> 12。于是
```
bank_group(addr) = ((addr >> 12) mod 48) mod 16 = (addr >> 12) mod 16
```
即 **bank group 的周期 = 16 × 4096 B = 64 KB**？不——**注意**：这里 `bank = addr>>12` 是"哪个 bank"，而**同一拍能并行的是"每个 group 一行"**，所以真正决定 8 个 DataBlock 是否撞车的是**组号序列**。

msopprof 源码给出的是更直接的**按 DataBlock 计**的口径：

> `ub_conflict_calculator.cpp`：`bankGroupStartBit = 5; bankGroupBitLen = 4;`
> ⇒ `bankGroup = (byteAddr >> 5) & 0xF`，即 **每 16 个 DataBlock（16×32 B = 512 B）组号循环一次**
> 出处：`csrc/op_profiling/parse/data_calculator/instr_detail_calculator/ub_conflict_calculator.cpp`，2026，源码逐字。

这与官方表格**完全自洽**：`blk_stride` 以 DataBlock(32 B) 为单位，第 i 个 DataBlock 地址 = base + i·stride·32 ⇒ 组号 = (g0 + i·stride) mod 16。于是：

```
若 stride ≡ 0 (mod 16)  ⇒ 8 个 DataBlock 全同组 ⇒ conflict=7 ⇒ 8 拍
若 stride = 8           ⇒ 只有 2 个组交替  ⇒ 每拍 4 个 ⇒ 4 拍
若 stride 为奇数         ⇒ 8 个组各不相同  ⇒ 1 拍
```

### 3.3 从 CSV 判断"8× 是否真的发生" —— 三种办法

**办法 A（解析判据，最省事，先做这个）【推导】**

对你 kernel 里每条向量语句，取它的 `blkStride`（`UnaryRepeatParams/BinaryRepeatParams.srcBlkStride`、`dstBlkStride`，或 `DataCopy` 的 `blockLen/blockCount` 推出的步长，单位 DataBlock），套公式：

```
拍数 = max(1, gcd(blkStride, 16) / 2)
```

验算（与官方两例对齐）：

| blkStride | gcd(stride,16) | 拍数 | 官方 |
|---|---|---|---|
| 1 | 1 | 1 | ✅ 连续读/写不冲突 |
| 2 | 2 | 1 | — |
| 4 | 4 | 2 | — |
| 8 | 8 | 4 | ✅ 官方"4 拍" |
| 16 | 16 | **8** | ✅ 官方"8 拍" |

⇒ **如果你的 stride 是 16（或 16 的倍数），8× 必然发生；如果是 8，就是 4×。** 这一步不需要跑任何工具就能排除掉大部分可能。

**办法 B（CSV 量级法）**：看 `aiv_vec_bankgroup_cflt_ratio`。
- 若该值落在 **0.3~0.75** 区间且 `aiv_vec_total_cflt_ratio` 与之接近 ⇒ 高度疑似满 8×（理论上限：冲突回退 7/8 = 0.875，扣掉其他 pipe 叠加实际落在 0.3~0.7）；
- 若 <0.05 ⇒ 基本没有 bank group 冲突，别再往这个方向花时间。
- ⚠️ **这份 CSV 给不出"7"这个数**。它只有占比。

**办法 C（要看到确切的 7，只能上 simulator）**：
`core*_instr_exe.csv` 的逐指令冲突列。源码内部列定义：
```
UB_READ_CONFLICT = 8 ;  UB_WRITE_CONFLICT = 9 ;  VEC_UTILIZATION = 11 ;  GPR_COUNT = 6 ;  PROCESS_BYTES = 7
```
且计算函数返回 `FindSameTimesMax(...)` = 同组最大重复数 − 1，**上限 7**
（出处：`instr_detail_table.h` 列索引 + `ub_conflict_calculator.cpp` `FindSameTimesMax`，2026，源码逐字）。
⇒ **在 instr_exe.csv / MindStudio Insight 热点图里看到 `UB Bank冲突 = 7`，就是 8× 的铁证。**
（这两个列名在 CSV 表头里的实际拼写尚未实跑确认，见 §9-2/§9-3。）

**办法 D（A/B 对照法，最稳，无争议）**：只改 stride，其余全不动，重跑两次：

```bash
# 版本 1：现状
msopprof --output=$HOME/prof/ab_v1 --aic-metrics=PipeUtilization,ResourceConflictRatio ./eigh_main
# 版本 2：把 dstBlkStride/srcBlkStride 从 16 改成奇数（如 17/9/3），或按官方做法 +1 步长并多申请 256 B
msopprof --output=$HOME/prof/ab_v2 --aic-metrics=PipeUtilization,ResourceConflictRatio ./eigh_main
# 只比两列
#   aiv_vec_bankgroup_cflt_ratio  ↓ 多少
#   aiv_vec_time(us)              ↓ 多少
```
若 `bankgroup_cflt_ratio` 大幅下降而 `aiv_vec_time` 也明显下降 ⇒ 8× 真实存在且已被消掉。**这是唯一不会被仿真误差干扰的判据。**

### 3.4 官方给的两条消冲突手法（可直接照抄）

> 出处：`avoid_bank_conflict_npu_arch_2201.html` §如何避免bank冲突，2026，官方文档逐字。

**手法 1：把"跳读连续写"改成"连续读跳写"**
```cpp
// 原始（读读冲突：同 Repeat 内 8 个 DataBlock 落同一 bank group）
uint64_t mask = 128; UnaryRepeatParams params;
params.dstBlkStride = 1;  params.srcBlkStride = 16;
for (uint32_t i = 0; i < 16; i++)
    AscendC::Adds(dstLocal[i*128], srcLocal[i*16], 0, mask, 1, params);

// 优化（连续读、跳写，8 个 DataBlock 不再同组）
params.dstBlkStride = 8;  params.srcBlkStride = 1;
for (uint32_t i = 0; i < 8; i++)
    AscendC::Adds(dstLocal[i*16], srcLocal[i*256], 0, mask, 2, params);
```

**手法 2：多申请 256 B，把步长 +1**
```cpp
// dstStride: 144 → 145，且 NZ 矩阵容量从 144*128 扩到 145*128
AscendC::LocalTensor<half> nz(TPosition::VECOUT, 2*144*128*sizeof(half), 145*128); // 多申请256字节
CopyRepeatParams copyParams;
copyParams.dstStride = 145;   // 原来 144 ⇒ 8 Datablock 同时写一个 bank group，单条 Copy 8 拍
copyParams.srcStride = 1;     // 现在 1 拍完成
```
> 官方原话："单条 Copy 从一拍拉长为 8 拍" → "单条 Copy 在一拍内完成"。

---

## §4 `Source` 逐行热点：怎么开、怎么看、以及它的硬边界

### 4.1 ⚠️ 先说边界（这决定了你该不该用它回答"82%"）

**A2 上板模式的 `Source` 热点图没有"逐行耗时/cycle"列。** 官方特性支持表（`msopprof_user_guide.md` 表 10，2026）里，A2 列为"支持"的只有：

| 列名 | Atlas A2 | 备注 |
|---|---|---|
| 源码 | ✅ 支持 | 行号↔指令映射 |
| 指令PC地址 | ✅ 支持 | |
| PIPE | ✅ 支持 | |
| **执行次数** | ✅ 支持 | 该行被执行多少次 |
| GPR Count | ❌ 不支持 | 950 专属 |
| GPR Status | ❌ 不支持 | 950 专属 |
| **L2Cache命中率** | ✅ 支持 | A2 上是 **"模拟"**（官方："模拟代码行和指令维度"），不是实测 |
| Process Bytes | ✅ 支持 | 与 GM 有关的数据搬运量 |
| **Stall Sampling (All/Not Issue)** | ❌ **不支持** | 950 专属 |
| **耗时 cycle** | ❌ **表里没有这一行** | 对比：simulator 表 1 **明确有"耗时cycle：支持"** |

> 出处：`docs/zh/user_guide/msopprof_user_guide.md` 表 10/表 11（2026，官方文档）+ `docs/zh/user_guide/msopprof_simulator_user_guide.md` 表 1（2026，官方文档）。

⇒ **结论：想用"上板 Source 热点图"直接读出"282 条标量语句占 82% 时间"，做不到。**
板端能拿到的是：每行**执行次数** + **指令数** + L2（模拟）+ Process Bytes。
逐行 **cycles** 只能在 **simulator** 的 `core*_code_exe.csv` 里拿（见 §4.5 / §6）。

### 4.2 怎么开（上板）

**① 必须加 `-g` 编译**（否则静默不出热点图）。四种工程形态的写法（出处：`msopprof_simulator_user_guide.md` §msopprof simulator配置 + `msopprof_usage.md` §操作步骤，2026，官方文档）：

```cmake
# (a) msOpGen 创建的算子工程：编辑 op_kernel/CMakeLists.txt
add_ops_compile_options(ALL OPTIONS -g)

# (b) 官方样例工程（cmake/npu_lib.cmake）
ascendc_compile_options(ascendc_kernels_${RUN_MODE} PRIVATE -g -O2)

# (c) 直接用 bisheng 编译单文件（kernel 直调）
bisheng eigh_kernel.asc -o eigh_main --npu-arch=dav-2201 -g -O2

# (d) Triton 算子
export TRITON_DISABLE_LINE_INFO=0
```
> `--npu-arch=dav-2201` 是 A2 的架构版本号（出处：`perf_tuning.html`，2026，官方文档逐字示例 `bisheng add_custom.asc -o add_custom --npu-arch=dav-2201`）。

**② 开采集**

```bash
msopprof --output=$HOME/prof/eigh_src \
  --aic-metrics=PipeUtilization,ResourceConflictRatio,Source \
  ./eigh_main
```

**③ 看**：`visualize_data.bin` 导入 MindStudio Insight → Details / Source 页（`--core-id` 可只解析部分核）。

### 4.3 行号怎么映射回 AscendC 语句

链路是：**PC（`addr`）→ `llvm-symbolizer` → `文件:行号`**。官方原文：
"若不使用 llvm-symbolizer 组件提供的相关功能，输入 msOpProf 的程序编译时不包含 -g 即可，msOpProf 工具则不会调用 llvm-symbolizer 组件的相关功能"，
以及"算子程序编译时需要包含 -g，否则 msOpProf 不会展示热点图，也不调用 llvm-symbolizer 组件实现代码与 PC 映射"
（出处：`msopprof_user_guide.md` §算子代码热点图 注意事项 + `msopprof_simulator_user_guide.md`，2026，官方文档逐字）。

**离线自查（不依赖 Insight 也能做）**：

```bash
# 拿 instr_exe.csv 里的 addr 反查行号
llvm-symbolizer --obj=./eigh_kernel.o --functions=short 0x104a0 0x104a8 0x104b0
# 或
llvm-addr2line -e ./eigh_kernel.o -f -C 0x104a0
```

### 4.4 「82%」到底该怎么定义 —— 三种口径，别混

这是本次调研最需要澄清的一点。同一个问题有三种截然不同的口径：

| 口径 | 定义 | 数据来源 | 数值会偏 |
|---|---|---|---|
| **D1 纯标量发射占比** | `ai*_scalar_ratio`（只算 scalar 指令自己的 cycle） | `PipeUtilization.csv` | **偏小**：不算跟随标量而来的 wait/stall/同步 |
| **D2 标量总代价** | `(ai*_scalar_time + ai*_scalar_wait_time + ai*_scalar_wait_ib_time + aiv_scalar_vector_stall_time + aiv_scalar_stall_by_ub_time + ai*_scalar_mte*_stall_time) / ai*_time` | `PipeUtilization.csv` | 更接近实际，但仍是"按指令类别"而不是"按源码语句" |
| **D3 按源码行归因** | 某源码行（语句）所在行聚合的全部 cycle，**含**该行触发的 `SET_FLAG`/`WAIT_FLAG`/地址计算 | **只能来自 simulator 的 `core*_code_exe.csv`** | 最贴近"这条语句吃掉多少时间"，但受仿真误差影响 |

⇒ 说"282 条标量语句吃掉 82% 时间"时，必须声明用哪个口径。
**推荐用 D3 作为最终结论、D2 作为上板交叉验证**：
- 上板跑 D2，得到"标量相关代价占总 cycle 的比例"（有硬件保证，但不分语句）；
- 仿真跑 D3，得到"标量行 vs 向量行"的 cycle 分布（分语句，但是仿真）。

两者同向 ⇒ 结论稳；两者矛盾 ⇒ 以 D2 的**总量**为准、D3 的**比例**为准（不要用仿真的绝对 cycle 数）。

### 4.5 用 simulator 做逐行归因（真正能回答"82%"的做法）

simulator 输出的 `core*_code_exe.csv` 有 4 列（出处：`msopprof_simulator_performance_data.md` 表 1，2026，官方文档逐字）：

| 列 | 含义 |
|---|---|
| `code` | 代码行，格式 `代码文件路径:行号` |
| `call_count` | 对应代码行所涉及指令的**调用次数** |
| **`cycles`** | 该代码行所涉及的指令在 Vector/Cube Core 上执行的 **cycle 总数** |
| `running_time(us)` | 代码行的有效执行时间，µs |

**聚合脚本（把逐行 → 标量/向量两组）**：

```python
# 用法: python3 agg_code_exe.py <core0.veccore0_code_exe.csv>
import csv, sys, collections
path = sys.argv[1]
rows = list(csv.DictReader(open(path, newline='')))
tot_cyc = sum(int(r['cycles']) for r in rows)
per_file = collections.Counter()
for r in rows:
    f, _, ln = r['code'].rpartition(':')
    per_file[f] += int(r['cycles'])
print(f"TOTAL cycles = {tot_cyc}")
for f, c in per_file.most_common():
    print(f"{c:12d}  {100.0*c/tot_cyc:6.2f}%  {f}")

# 若把"标量行"的行号列在 scal_lines.txt（一行一个行号），可精确切分：
try:
    scal = {l.strip() for l in open('scal_lines.txt') if l.strip()}
except FileNotFoundError:
    sys.exit(0)
s = sum(int(r['cycles']) for r in rows
        if r['code'].rpartition(':')[2] in scal)
print(f"scalar-line cycles = {s} ({100.0*s/tot_cyc:.2f}%)  -> 这就是 D3 口径的『标量占比』")
```

> `code` 列可能含逗号（Windows 路径/长路径），所以**必须用 csv 模块**，不要用 `awk -F,` 或 `cut`。

---

## §5 `KernelScale` 代码段归因

### 5.1 它给的是什么粒度的数字

**粒度 = 你自己在 kernel 里划的"代码段"**，不是行、也不是整体。
每个代码段出一组指标（就是你选的那些 metrics 的作用域被缩到该段内）。

> 官方原文："KernelScale 可对算子 Kernel 侧指定代码段范围进行调优。需先配置 `--aic-metrics=KernelScale`，然后选其中的一项或多项算子性能指标…… 指定代码段范围时，需要在算子 Kernel 侧对应的代码段前后进行设置，具体设置请参见《Ascend C 算子开发接口》调试接口章节的 **MetricsProfStart** 和 **MetricsProfStop** 接口。"
> 仅 Atlas A3 / **Atlas A2** / Ascend 950PR&950DT 支持。
> 出处：`msopprof_user_guide.md` 表 2 `--aic-metrics` 行（2026，官方文档逐字）。

配合方式（官方逐字）：
```
--aic-metrics=KernelScale,Memory,MemoryL0      # 段内采 Memory + MemoryL0
--aic-metrics=KernelScale                     # 段内采「全部」性能指标
```

### 5.2 怎么把算子拆成若干代码段并分别计时

思路：在 kernel 里用 `MetricsProfStart(id)` / `MetricsProfStop(id)` 把业务阶段包起来，`id` 区分不同段。

```cpp
// 伪代码骨架（API 的精确签名见 §9-1）
MetricsProfStart(0);          // 段 0 开始
Tridiagonalize(...);          // 阶段 A
MetricsProfStop(0);

MetricsProfStart(1);          // 段 1
ScalarQL(...);                // 阶段 B：标量 QL 迭代
MetricsProfStop(1);

MetricsProfStart(2);          // 段 2
BackTransform(...);           // 阶段 C
MetricsProfStop(2);
```

**建议的分段（针对我们的 eigh，n=16）**：

| 段 id | 内容 | 为什么单独切 |
|---|---|---|
| 0 | Householder / tridiagonalization | 主要是向量 + 反射子构造 |
| 1 | **标量 QL 迭代（占 n=16 的 29%）** | **本段是"标量是否吃掉 82%"的直接被告** |
| 2 | 回代 / 特征向量变换（n=16 约 7.7 µs，15%） | 独立可优化 |
| 3 | 正交性修复 / Rayleigh 精修 | 判据①相关的额外开销 |

采集：
```bash
msopprof --output=$HOME/prof/eigh_ks \
  --aic-metrics=KernelScale,PipeUtilization,ResourceConflictRatio,MemoryUB \
  ./eigh_main
```

### 5.3 判读

- 每个段给出独立的 `aiv_time` / `aiv_total_cycles` / 各 pipe 占比 ⇒ **可以直接得到"段 1 占总 cycle 的百分比"**，这是**板端**唯一能回答"哪一阶段贵"的手段（比 Source 强，因为它有时间）。
- 段 1 的 `ai*_scalar_ratio` 若显著高于其他段 ⇒ 标量瓶颈集中在 QL 迭代，优化目标锁定。
- 段 1 的 `icache_miss_rate` 若显著高 ⇒ QL 循环的 unroll 把 ICache 挤爆。

### 5.4 三个坑

1. **不打点 = 静默无输出**：只给 `--aic-metrics=KernelScale` 但 kernel 里没有 `MetricsProfStart/Stop`，采集成功但**没有任何段数据**（见 §1.5 第 4 条）。
2. **不打点时的默认行为**：官方说 `--aic-metrics=KernelScale` 单独用时"默认选择全部算子性能指标进行采集"，但**段的范围仍需打点**。
3. **段数上限与嵌套是否支持**：官方文档未写，**见 §9-1**。保守做法：扁平、不嵌套、段数控制在个位数。

---

## §6 simulator 模式

### 6.1 怎么跑（A2 全流程）

**① 编译成仿真版可执行文件**（出处：`perf_tuning.html` §NPU域仿真性能分析，2026，官方文档逐字）：

```cmake
target_link_libraries(demo PRIVATE runtime_camodel npu_drv_camodel m)
target_link_directories(demo PRIVATE ${INSTALL_DIR}/tools/simulator/dav_2201/lib)
target_compile_options(demo PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>: --npu-arch=dav-2201>
    -g -O2)
set_target_properties(demo PROPERTIES LINK_FLAGS "-Wl,--disable-new-dtags")
```
或一行式：
```bash
cmake -B build -DCMAKE_ASC_RUN_MODE=sim -DCMAKE_ASC_ARCHITECTURES=dav-2201
```
> 官方明确两个仿真库的作用：`libruntime_camodel.so`（仿真运行时）、`libnpu_drv_camodel.so`（驱动打桩），**必须优先链接**，否则可能 coredump。

**② 设仿真器库路径 + 跑**

```bash
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/tools/simulator/dav_2201/lib:$LD_LIBRARY_PATH
msopprof simulator --soc-version=Ascend910B1 --output=$HOME/prof/eigh_sim --timeout=10 ./eigh_sim
```

**③ 输出目录**（出处：`msopprof_simulator_performance_data.md`，2026，官方文档逐字）

```text
OPPROF_{timestamp}_XXX
├── dump                                     # 原始仿真 dump
└── simulator
    ├── core0.veccore0/
    │   ├── core0.veccore0_code_exe.csv      # 逐行耗时
    │   ├── core0.veccore0_instr_exe.csv     # 逐指令
    │   └── trace.json                       # 该核指令流水
    ├── ...
    ├── visualize_data.bin                   # Insight 用（热点图/流水图）
    └── trace.json                           # 全核汇总
```
> 目录前缀是 `core*.veccore*`（Vector）或 `core*.cubecore*`（Cube）；多算子场景 csv 会带时间戳后缀。

### 6.2 `core*_instr_exe.csv` 每列含义

> 出处：`msopprof_simulator_performance_data.md` 表 2，2026，官方文档逐字（**文档只列了这 7 列**）。

| 列 | 含义 |
|---|---|
| `instr` | 代码指令名称（A2 上是真实 ISA 助记符，如 `VADD`/`VMADD`/`VABS`/`MADD.s64`/`CMP.LT.s64`） |
| `addr` | 指令对应的 **PC 地址** |
| `pipe` | PIPE 类型：指令队列（MTE1/MTE2/MTE3）与计算单元（VEC/CUBE） |
| `call_count` | 该指令的调用次数 |
| `cycles` | 该指令在 Vector/Cube Core 上执行的 cycle 总数 |
| `running_time(us)` | 指令的有效执行时间 |
| `detail` | 指令执行详细参数（搬运的源/目的地址、长度、步幅等）——**UB 冲突分析就靠它** |

**A2 的 ISA 助记符可以从源码直接查**（写脚本按名字归类时很有用）：
- 标量：`ADD/SUB/MUL/MADD/DIV/MAX/MIN.s64|u64|f32`、`CMP.EQ/NE/LT/GT/GE.`、`SEL.b64`、`AND/OR/XOR.b64`
- 向量：`VABS/VADD/VADDS/VMUL/VMADD/VMAX/VMIN/VCMP/VCMPV/VCOPY/VBRCB/VCONV/VREDUCE*`、`VGATHER/VGATHERB`、`MOVEV/MOVEVA/MOVEMASK`
- 出处：`csrc/op_profiling/instr_encoding/encodingA2/ScalarInstrTableA2.h`、`SIMDInstrTableA2.h`（2026，源码）。

> ⚠️ 源码内部还有 `UB_READ_CONFLICT(8)`、`UB_WRITE_CONFLICT(9)`、`VEC_UTILIZATION(11)`、`GPR_COUNT(6)`、`PROCESS_BYTES(7)`、`ICACHE_CYC(3)`、`CCU_CYC(4)`、`REAL_STALL_CYC(2)` 等列（出处：`instr_detail_table.h`，2026，源码），它们**一定会用于 Insight 热点图**，但是否落盘成 CSV 列，文档没写 ⇒ **见 §9-2**。

### 6.3 验证「1 条 AscendC 语句 = 几条 ISA」的判定流程

**目标**：给出 830 条语句 → 实际 ISA 条数的**放大倍数**，并据此判断 111 cycles/语句里有多少是"语句太多"、多少是"每条太贵"。

**Step 0 前提**：编译必须 `-g -O2`（`-O0` **不被支持**，见 §6.5）。`-O2` 会重排/合并行，所以放大倍数是"**归因到该行的 ISA 条数**"，不是严格精确的源码语义。

**Step 1 跑仿真**，拿到 `core0.veccore0_instr_exe.csv` 与 `core0.veccore0_code_exe.csv`。

**Step 2 建立 PC→行号 的映射**（离线，最可控）：
```bash
# 把所有 addr 批量反查成 文件:行,函数
python3 - <<'EOF'
import csv, subprocess, collections, sys
rows = list(csv.DictReader(open('core0.veccore0_instr_exe.csv', newline='')))
addrs = sorted({r['addr'] for r in rows})
out = subprocess.run(['llvm-symbolizer','--obj=./eigh_kernel.o','--functions=short','--inlines=false']+addrs,
                     capture_output=True, text=True).stdout.splitlines()
# llvm-symbolizer 每个地址输出两行：函数名 / 文件:行
m = {}
for i, a in enumerate(addrs):
    fn = out[2*i] if 2*i   < len(out) else ''
    loc = out[2*i+1] if 2*i+1 < len(out) else ''
    m[a] = (fn, loc)
cnt = collections.Counter(addr for addr in (r['addr'] for r in rows))
for a, n in cnt.most_common(60):
    print(n, a, m.get(a))
EOF
```

**Step 3 算"静态 ISA / 语句"**：
- 对某个源码行 `L`，`instr_exe.csv` 中映射到 `L` 的**不同 `addr` 个数** = 该语句编译出的**静态 ISA 条数 N**；
- 该行在 `code_exe.csv` 里的 `call_count` = Σ(每条指令调用次数) = N × (该语句被执行次数 k)；
- **执行次数 k** 可由 `code_exe.csv` 的 `call_count / N` 反推，或直接从你的循环结构读出。

**Step 4 交叉验证（强烈建议）**：用反汇编独立数一遍，避免仿真/符号化误差：
```bash
llvm-objdump -d -g --no-show-raw-insn ./eigh_kernel.o \
  | awk '/eigh_kernel.cpp:123:/{f=1;next} /eigh_kernel.cpp:[0-9]+:/{if(f)exit} f&&/^[[:space:]]*[0-9a-f]+:/{n++} END{print "ISA count for line 123 =", n}'
```

**Step 5 判定**：
```
放大倍数 A = N（每条语句的静态 ISA 条数）
```
- `A ≈ 1~2` ⇒ 语句≈指令，111 cycles/语句说明**单条指令本身就要 ~100 拍**（几乎不可能）⇒ 说明时间根本不在指令发射上，而在**等待**（看 §2.4 的 wait/stall 列）。
- **`A ≈ 4~8` ⇒ 最可能的情形**：一条向量语句 = 若干标量（地址/stride/mask/循环）+ 1 条 `VADD` 类指令 + 1 对 `SET_FLAG/WAIT_FLAG`。此时 830 语句 ≈ 3000~6600 条 ISA，111 cycles/语句 ⇒ 每条约 14~37 拍，**完全解释得通**。
- `A > 10` ⇒ 编译器把语句展开过度（unroll），同步去 §2.7 Q3 查 ICache。

> 这也解释了为什么**"减语句数"往往比"优化单条语句"更有效**：若 A≈6，删掉一条语句等于删掉 6 条 ISA 及其同步。

### 6.4 速度与精度限制（官方原话 + 实测约束）

**精度边界（官方最直白的一句，务必背下来）**：
> "上板：可精确捕获算子运行耗时、各 Pipe 使用情况、内存带宽、Cache 行为等真实硬件特性，而这些往往是**仿真器难以高保真复现**的关键指标。
> 仿真：在**指令流追踪、代码热点定位**等方面提供更完整、稳定的分析能力，但**对内存访问延迟、带宽瓶颈等硬件相关行为的模拟精度有限**。"
> 出处：`docs/zh/quick_start/msopprof_quick_start.md` §2.3.2，2026，官方文档逐字。

⇒ **仿真 cycle 数当"比例"用，不当"绝对时间"用。** 尤其 UB/HBM 延迟、bank 冲突的真实代价、跨核同步代价，仿真都不可信。

**速度边界**：

| 限制 | 官方原文/依据 |
|---|---|
| 仿真一次可能要很久（指令级逐条模拟） | 官方专门提供 `--timeout`（1~2880 **分钟**）："当仿真运行时间达到 --timeout 值时，msOpProf 工具将会终止仿真进程并进入解析过程，**只对已仿真的部分数据进行分析**"，并打印 `The timeout has reached and the application will be forcibly killed.` |
| 不支持 `-O0` | "当前 msOpProf 不支持 -O0 编译选项" |
| 仅单卡 | "msOpProf 工具的仿真功能仅支持单卡场景，无法仿真多卡环境" |
| 仿真核数 ≤ 物理核数 | "用户设置的仿真核数不能超过物理核数" |
| blockdim > 物理核数会报错 | A2/A3 需改 `pem_config_cloud.toml` 的 `core_ostd_num`（`2` = early end，`1` = normal） |
| 不支持 MC2 / HCCL 算子 | "仿真环境不支持采集 MC2 和 HCCL 类型的算子" |

> 出处：`msopprof_simulator_user_guide.md` 表 1（`--timeout`）、§启动工具 注意事项、§msopprof simulator配置，2026，官方文档逐字。

**省时间的实用做法**：
1. **先上板定方向，再仿真定细节**。上板一次几秒；仿真是分钟级。
2. 用 `--timeout=2`（2 分钟）先跑个粗的，看流程通不通、热点在哪，再放大 timeout 精修。
3. 段内只跑关心的部分：用 `TRACE_START/TRACE_STOP` + 编译加 `-DASCENDC_TRACE_ON` 把流水图限制在目标范围
   （出处：`msopprof_simulator_performance_data.md` 说明段，2026，官方文档）。
4. `--core-id="0"` 只解析一个核，别解析 40 个。

### 6.5 trace.json 的 PIPE 通道名（看流水图时对照）

`VECTOR` / `SCALAR` / `Cube` / `MTE1` / `MTE2` / `MTE3` / `FIXP`（**仅 A2 支持展示**）/ `FLOWCTRL`（控制流）/ `CACHEMISS`（未命中 ICache）/ `USEMASK`（自定义打点范围，即 `TRACE_START/STOP`）
（出处：`msopprof_simulator_user_guide.md` §指令流水图 表 1，2026，官方文档逐字）。

> 表中另有 `PUSHQ`/`RVECLP`/`RVECSU`/`RVECLD`/`RVECEX`/`RVECST` 等通道名，描述的是**向量寄存器/SIMT 风格**的指令（"vector寄存器 LOOP/ASU/LOAD/EXECUTE/SET 指令"）。A2 是 membase 架构、没有这套 SIMT 向量寄存器模型，这些通道**很可能只在 950 系列出现** —— 本轮未能证实，见 §9-7。**不要拿它去解释 A2 的指令分解。**

---

## §7 ⚠️ 用 `msopprof` 在 A2 上**根本回答不了**的问题（明确边界，别承诺）

这一节是为了防止我们对内/对外承诺做不到的事。以下每一条都有明确的**能力缺口原因**。

| # | 问题 | 为什么回答不了 | 替代方案 / 只能做到什么 |
|---|---|---|---|
| 1 | **某一条具体的标量语句在板端花了多少 ns** | A2 无 `PcSampling`（950 专属），板端 Source 热点图**没有逐行耗时列** | 只能：① 板端给"标量类指令总代价"聚合；② 仿真的 `code_exe.csv` 给逐行 cycle（仿真值）；③ `KernelScale` 给"代码段"时间 |
| 2 | **硬件 stall 的细分原因**（Nop / Scoreboard_Not_Ready / Register_bank_conflict / IBuf_Empty / Divergence_Stack_Spill / Warp_Level_Sync） | 这些是 `Stall Sampling`，官方支持表里 A2 **全部不支持**，仅 950 支持；且需 `--aic-metrics=PcSampling`（950 专属） | 只能区分到 `PipeUtilization.csv` 的 4 类等待（wait / wait_ib / vector_stall / stall_by_ub） |
| 3 | **板端逐指令时间线**（哪条指令在第几拍、和谁重叠） | `InstrTimeline` 仅 950 支持（A2 硬报错） | 仿真的 `trace.json` 可以看，但**是仿真不是硬件** |
| 4 | **真实的访存延迟 / 真实带宽瓶颈归因** | 官方原话：仿真"对内存访问延迟、带宽瓶颈等硬件相关行为的模拟精度有限" | 板端 `Memory*.csv` 的 `*_active_bw` 是"active cycle 口径"的平均带宽，不是延迟；延迟问题只能间接推 |
| 5 | **跨核同步（SyncAll / CrossCoreSetFlag）到底等了多久、在等谁** | 仿真里 `SYNCALL` 不可靠（仿真 no-op 行为，上一轮已记）；板端只能看到 `ai*_scalar_wait_id*_time` 的**聚合**，不知道对面是谁 | 只能测"有/无同步"的 A/B 差值来反推总代价，无法归因到具体某个核 |
| 6 | **host 侧 tiling / launch / ACL 调用开销** | `msopprof` 采的是 **device 侧单算子 task 时间**；host 侧属整网 `msprof` | 用 `msprof --application=... --output=...`（整网级）看 host-device 时间线 |
| 7 | **UB bank 冲突"这一次 Repeat 到底几拍"** | `ResourceConflictRatio.csv` **只有占比**，没有每 Repeat 的拍数 | §3.3：解析判据 / simulator 逐指令冲突列 / A-B 对照 |
| 8 | **ICache 里具体哪段代码被换出** | 只有 `icache_miss_rate` 聚合率 + `wait_ib` 聚合时间 | 用 §5 `KernelScale` 分段 + 逐段 miss_rate，粗粒度定位到"段" |
| 9 | **标量分支预测失败 / 分支发散代价** | 无 `Divergence_Stack_Spill`、无 `Warp_Level_Sync`（950 专属） | 只能通过"把分支改成无分支（select/mask）"的 A/B 试验间接验证 |
| 10 | **代码行 ↔ ISA 的严格一一对应** | `-O2` 会重排、合并、展开；`-O0` 不被支持 | 只能给"归因到该行的 ISA 条数"，且要知道这是编译器视角而非语义视角 |
| 11 | **多算子/多 stream 的相互干扰、算子间并发** | 单算子采集工具；且"不支持在同一个 Device 侧同时拉起多个性能采集任务" | 需要整网 `msprof` |
| 12 | **区分"语句数多"与"每条语句慢"** | 单靠板端聚合无法区分 | 这正是 §6.3 放大倍数的用途：**必须先算 A（ISA/语句）才能分开这两个因素** |

**一句话总结边界**：
> 板端 `msopprof` 能回答「**哪一类 pipe 吃了多少时间**、**哪一代码段吃了多少时间**」；
> 仿真 `msopprof simulator` 能回答「**哪一行代码、哪条指令吃了多少 cycle**（仿真值）、**一条语句编译成几条 ISA**」；
> 两者都**不能**回答「**这条语句在真实硬件上具体的阻塞原因与拍数分解**」——那是 950 的 `PcSampling`/`InstrTimeline` 才有的能力。

---

## §8 针对「830 条语句 / 52.85 µs / 111 cycles/语句」的 5 步执行清单

> 前提：`n=16, batch=1`，单核运行（blockdim=1），fp32，主频按 1.8 GHz 计。
> 52.85 µs × 1.8 GHz = **95 130 cycles**；÷830 语句 = **114.6 cycles/语句**（与 111 一致）。
> 下面的 5 步按"先便宜后昂贵、先定方向后定细节"排序。**每步都有明确的止损条件**——某一步结论已足够就可跳过后面的。

---

### Step 1｜上板基线：先确认 111 cycles/语句这个数**算得对不对**

**命令**
```bash
msopprof --output=$HOME/prof/s1_base --aic-metrics=PipeUtilization,BasicInfo,MemoryUB ./eigh_main
```

**看哪个文件哪一列**
- `PipeUtilization.csv`：`aiv_time(us)`、`aiv_total_cycles`、`aiv_vec_ratio`、`ai*_scalar_ratio`
- `OpBasicInfo.csv`：算子名 / block dim / 总耗时（与墙钟对账）
- `MemoryUB.csv`：`aiv_total_cycles / aiv_time` 反算主频

**判定**
1. 反算主频：若不是 **≈1800 MHz**（明显偏低）⇒ 采集被降频污染 ⇒ 加 `--warm-up=50` 重跑，**这步不做完后面全是错的**。
2. `aiv_total_cycles` ÷ 830 = **实际 cycles/语句**。
   - 若 ≈111 ⇒ 与我们的账一致，进 Step 2；
   - 若显著小于 111（比如 60）⇒ 说明**墙钟 52.85 µs 里有 ~20 µs 不是 kernel 内时间**（head 开销/启动税）。此时把"kernel 内 cycles/语句"作为优化基线，**不要**再去优化host侧。用 `aiv_time` 与墙钟的差值把这个头开销**实测标定出来**，不要引用文献数字。
3. `aiv_vec_ratio` + `ai*_scalar_ratio` + `ai*_mte2_ratio` 三个数加起来，看**时间花在哪一类**。若 `aiv_vec_ratio` 已 >0.7 ⇒ **算力饱和**，直接跳 Step 5（去算法层），不必做 2~4 步。

**产出**：确定后续 4 步里的分母到底是 95k cycles 还是 60k cycles。

---

### Step 2｜定位"标量还是向量"：三个 stall 列定性病因

**命令**（复用 Step 1 的 CSV，无需重跑）
```bash
# 若 Step1 没采 ArithmeticUtilization，可加跑一次（可选）
msopprof --output=$HOME/prof/s2 --aic-metrics=PipeUtilization,ArithmeticUtilization ./eigh_main
```

**看哪个列**（全部除以 `aiv_time(us)` 归一化）
```
r_vec_stall = aiv_scalar_vector_stall_time / aiv_time      # 标量被 Vector IQ 满阻塞
r_ub_stall  = aiv_scalar_stall_by_ub_time     / aiv_time   # 标量被 UB 阻塞
r_ib_wait   = aiv_scalar_wait_ib_time         / aiv_time   # 标量等 ICache
r_scalar    = aiv_scalar_ratio                             # 标量自己的 cycle 占比
single_frac = aiv_scalar_single_time / (aiv_scalar_single_time + aiv_scalar_dual_time)
```

**判定（查 §2.8 表）**

| 观测 | 结论 | 下一步 |
|---|---|---|
| `r_vec_stall > 0.15` 且 `aiv_vec_ratio < 0.3` | **标量反压向量**：830 条语句里大量是"微型向量指令" | 直接进 Step 4，量"语句→ISA"放大倍数；优化方向＝**合并语句、加大 Repeat** |
| `r_ub_stall > 0.10` | **标量读 UB** 是主因 | 优化方向＝**消灭标量读 UB**（改向量归约 API）；Step 4 用来确认标量行占比 |
| `r_ib_wait > 0.05` **且** `icache_miss_rate > 0.05` | **ICache 挤爆** | 优化方向＝**降 unroll / 拆 kernel**；Step 3 的 KernelScale 用来定位是哪个段 |
| `single_frac > 0.7` | **标量不能双发**（依赖链） | 优化方向＝**打断依赖**；与语句数无关，别白删语句 |
| 以上都不显著，且 `aiv_vec_ratio > 0.7` | **算力饱和** | 跳 Step 5 |

**产出**：一句明确的病因判定 + 一个优化方向（四选一）。**这是整份手册性价比最高的一步。**

---

### Step 3｜`ResourceConflictRatio.csv`：8× 到底有没有发生

**命令**（若 Step 1 已含该指标可复用）
```bash
msopprof --output=$HOME/prof/s3 --aic-metrics=PipeUtilization,ResourceConflictRatio ./eigh_main
```

**看哪个文件哪一列**
- `ResourceConflictRatio.csv`：`aiv_vec_bankgroup_cflt_ratio`、`aiv_vec_bank_cflt_ratio`、`aiv_vec_resc_cflt_ratio`、`aiv_vec_mte_cflt_ratio`、`aiv_vec_total_cflt_ratio`

**判定（三级）**

1. **先做免费解析判据（§3.3 办法 A）**：把你 kernel 里向量语句的 `blkStride` 列出来，算 `gcd(blkStride,16)`。
   - 出现 **16 的倍数** ⇒ **8× 必然发生**，不用看 CSV；
   - 出现 **8** ⇒ 4×；
   - 全为奇数 ⇒ 理论无冲突，可跳过本步。
2. **再用 CSV 定量**：
   - `aiv_vec_bankgroup_cflt_ratio > 0.30` ⇒ 冲突严重，收益最大；
   - `< 0.05` ⇒ 不是瓶颈，**立即止损**，别再花时间调 stride。
3. **冲突类别的交叉判断**：
   - `bankgroup` 高而 `mte` 低 ⇒ **纯 stride 问题**（最便宜，改 stride/padding）；
   - `mte` 高 ⇒ 搬运与计算抢 UB，改双缓冲/同步粒度；
   - `bank` 高（而 bankgroup 低）⇒ src/dst 撞同一 bank，调 tensor 基址错开 4 KB 整数倍。

**动手修（照抄 §3.4 官方两种手法）**，然后**只改 stride 重跑 A/B**，比 `aiv_vec_time(us)`：
```bash
msopprof --output=$HOME/prof/s3_ab2 --aic-metrics=PipeUtilization,ResourceConflictRatio ./eigh_main
```
> 若改 stride 后 `bankgroup_cflt_ratio` 下降但 **`aiv_vec_time` 没降** ⇒ 冲突不是关键路径，**回滚**，别为了好看的数字增加 padding 复杂度。

**产出**：8× 是否存在的结论 + 一个可量化的修复（或明确"不是瓶颈"的止损）。

---

### Step 4｜simulator 逐行：**唯一**能回答"282 条标量语句是否吃掉 82%"的手段

**命令**
```bash
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/tools/simulator/dav_2201/lib:$LD_LIBRARY_PATH
msopprof simulator --soc-version=Ascend910B1 \
  --output=$HOME/prof/s4_sim --timeout=10 ./eigh_sim
```

**看哪个文件哪一列**
- `simulator/core0.veccore0/core0.veccore0_code_exe.csv`：`code` / `call_count` / **`cycles`** / `running_time(us)`
- `simulator/core0.veccore0/core0.veccore0_instr_exe.csv`：`instr` / `addr` / `pipe` / `call_count` / `cycles`

**怎么做**
1. 跑 §4.5 的 `agg_code_exe.py`，得到：**总 cycles**、**按源文件的 cycles 分布**。
2. 把你 kernel 里**282 条标量语句的行号**写进 `scal_lines.txt`（一行一个），再跑一次 ⇒ 得到 **D3 口径的标量占比**。
3. 与 Step 2 的 **D2 口径**（板端标量总代价占比）对照：
   - 两者都 ≈0.8 ⇒ **结论坐实**：标量语句真的吃掉 82%，优化=减语句/向量化；
   - 仿真显著高于板端 ⇒ 仿真放大了标量的代价（常见，因为仿真对延迟建模粗糙），**以板端 D2 为准**；
   - 仿真显著低于板端 ⇒ 说明板端标量的代价主要在 `wait/stall`（Step 2 那几列），而不是标量指令本身 ⇒ 优化方向要从"减语句"改成"**去同步/去依赖**"。

**同时得到"1 语句 = 几条 ISA"**（§6.3 全流程）
```bash
python3 §6.3 的映射脚本     # addr → llvm-symbolizer → 文件:行
# 对某条语句：该行对应不同 addr 的个数 = 静态 ISA 条数 A
```
- `A ≈ 1~2` ⇒ 时间不在发射，在**等待**（回去看 Step 2）；
- `A ≈ 4~8` ⇒ 830 语句≈3000~6600 条 ISA，111 cycles/语句完全解释得通 ⇒ **"减语句"是第一杠杆**；
- `A > 10` ⇒ unroll 过度，先降 unroll 再说。

**产出**：①标量占比（D3）；②ISA/语句 放大倍数 A；③据此决定"删语句"还是"减每条成本"。

---

### Step 5｜决策：把结论收敛到一个动作

**不需要新命令**，读 Step 1~4 的结论做判定：

| Step 2 病因 | Step 3 冲突 | Step 4 标量占比 D3 / 放大倍数 A | 结论动作 |
|---|---|---|---|
| 标量反压向量 | 有 8× | 0.8 / A≈6 | **两件一起做**：改 stride（便宜且确定）+ 合并语句（大收益）。按"便宜且确定优先"顺序：先 stride，再合并 |
| 标量反压向量 | 无 | 0.8 / A≈6 | **只做合并语句 / 加大 Repeat**。这是主战场 |
| 标量读 UB | 无 | 0.8 / A≈4 | **消灭标量读 UB**：标量归约改 `ReduceSum`/`WholeReduceSum`；`GetValue` 改批量 |
| ICache 挤爆 | 任意 | 任意 / A>10 | **降 unroll + 拆 kernel**；用 §5 KernelScale 分段确认是哪段 |
| 不能双发 | 任意 | 任意 | **打断依赖链**：预计算、循环外提、减少 `if` 耦合；**不要删语句** |
| 算力饱和 | 无 | 任意 | **去算法层**（减工作量/换算法/降精度），工具已到极限 |
| 都不显著 + `aiv_time` ≪ 墙钟 | — | — | **不是 kernel 内问题**：转 host 侧（`msprof` 整网），查 tiling/launch |

**收尾建议**：任何一项改动后，**只重跑 Step 1 + Step 2 的两条命令**（各几秒），用同一组列做前后对比。不要每次改完都跑仿真（太慢）。

---

## §9 未证实清单（本轮没查到 / 只查到一半 / 存疑）

| # | 事项 | 现状 | 影响 | 建议怎么补 |
|---|---|---|---|---|
| 1 | `MetricsProfStart` / `MetricsProfStop` 的**精确函数签名**（参数类型、id 取值范围、能否嵌套、段数上限） | **未取到正文**。hiascend 的 API 页是 JS 渲染；asc.gitcode.com 上按 6 种路径探测均 404 | §5 的分段代码骨架是**伪代码**，不能直接编译 | 在装好 CANN 的机器上 `grep -r MetricsProfStart $ASCEND_HOME_PATH/include` 得到真实头文件签名；或直接读官方链接页 |
| 2 | `core*_instr_exe.csv` 是否**真的落盘** `UB_READ_CONFLICT` / `UB_WRITE_CONFLICT` / `VEC_UTILIZATION` / `GPR_COUNT` / `PROCESS_BYTES` 等列 | 文档表 2 **只列 7 列**；源码内部有 13 列（`instr_detail_table.h`）。二者是否一致**未实跑确认** | §3.3 办法 C（"看到 7 就是 8×"）的**落地形式**不确定（是 CSV 列还是只在 Insight 里） | 跑一次 simulator，`head -1 core0.veccore0_instr_exe.csv` 看真实表头 |
| 3 | `ResourceConflictRatio.csv` 的**实际 CSV 表头拼写** | 官方文档给了列名（`aiv_vec_bankgroup_cflt_ratio` 等），但 A2 实跑表头可能有差异（如 `aic_` 前缀、`(us)` 后缀） | 脚本按列名取数可能 KeyError | 同上，`head -1 ResourceConflictRatio.csv` |
| 4 | **头开销 / 启动税 ≈20~21 µs** | 本轮**未重新取到官方原文**；此数来自上一轮报告（`LIT_ASCEND_PERF.md`） | §8 Step 1 若直接引用会引入误差 | 按 §8 Step 1 的做法**自行实测标定**（`aiv_time` vs 墙钟），不要引用文献值 |
| 5 | `--aic-metrics=TimelineDetail` 在 **Kernel 直调**场景下是"静默无输出"还是"报错" | 源码 `CheckAicMetrics` **只做芯片校验**（A2 通过）；但文档说该功能"仅支持第三方框架算子调用：PyTorch 的场景且内部使用单算子 API 方式调起" | 可能白跑一次并拿到空数据 | 实跑一次看是否有产物；无产物则按"静默无效"处理 |
| 6 | A2 仿真的 `--soc-version` 该填 `dav_2201` 还是 `Ascend910Bx` | **两处官方文档口径不一**：`perf_tuning.html` 的库目录写 `tools/simulator/dav_2201/lib`；`msopprof_simulator_user_guide.md` 写 `tools/simulator/<soc-version>/lib` 且示例用 `Ascendxxxyy`。源码校验逻辑要求 `--soc-version` 必须等于 `$ASCEND_HOME_PATH/tools/simulator/` 下的某个目录名 | 填错会报 `--soc-version is invalid` | `ls $ASCEND_HOME_PATH/tools/simulator/` 直接看目录名，用它 |
| 7 | trace.json 的 `PUSHQ` / `RVEC*` 通道在 A2 上是否出现 | 文档表 1 未按芯片切分，但这些是 SIMT/向量寄存器模型的概念，A2 无此架构 | §6.5 若误用会得出错误结论 | 跑一次 simulator 看 trace.json 实际 channel 名 |
| 8 | 拍数公式 `max(1, gcd(blkStride,16)/2)` | **【推导】** 我按官方两组示例 + 源码位域 `(addr>>5)&0xF` 推出，**官方无公式化表述** | 若官方语义有细节差异（如 repeat 内 block 偏移规则），8 拍/4 拍之外的档位可能不准 | 用 3~4 个不同 stride 的 A/B 实测反验：`blkStride ∈ {1,4,8,16}` 各跑一次看 `aiv_vec_time` 比值是否 1:2:4:8 |
| 9 | A2 标量单元的**真实发射宽度**（每拍 1 条还是 2 条） | `single_time`/`dual_time` 两列的存在**证明了**双发是可能的；但"每拍最多几条"官方未在 2201 页明示 | 影响 `single_frac` 阈值的解释强度 | 用纯标量微内核（无向量、无访存）测 `dual/single` 比值的上限 |
| 10 | `--launch-count` 默认 1 对**多 launch** 场景的影响 | 源码默认值 `"1"` 已确认；但"多次 launch 时是采第 1 次还是采最后一次"文档措辞不明确 | 可能采到的不是稳态 | 用 `--launch-count=5 --launch-skip-before-match=1` 与默认各跑一次对比 |
| 11 | A2 的 **ICache 容量**具体值 | 官方只给"miss rate"，未给容量 | §2.7 Q3 无法给出"多少 KB 会溢出"的硬阈值 | 用"注释掉一段代码看 miss rate 变化"的 A/B 反推 |
| 12 | `msprof` 上 `--ascendcl` / `--sys-hardware-mem` 到底属于哪个版本 | 本轮确认**现版本 msopprof 与 msprof 都没有**这两个 flag；但它们是**哪一版** msprof 的、现在等价物是什么，**未查到** | §1.7 只能给"别用"，给不出"该改成什么" | 查 CANN 6.x/7.x 的 msprof 文档；或直接用 `msprof --help` 在本机列实际 flag |

---

## §10 来源表

### A. 源码（`Ascend/msopprof@master`，GitHub 与 gitcode 镜像内容一致，2026 拉取）

| 编号 | 文件 | 用于 | URL | 年份 | 类型 |
|---|---|---|---|---|---|
| S1 | `csrc/op_profiling/interface/ms_op_prof.cpp` | §1.2/§1.4 全部 flag 清单（`BuildDeviceArgParser` / `BuildSimulatorArgParser`） | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/interface/ms_op_prof.cpp> | 2026 | 源码 |
| S2 | `csrc/op_profiling/argparser/arg_checker.cpp` | §1.2 指标支持矩阵、§1.6 全部报错原文、`CheckSimSocVersion`/`CheckDump`/`CheckCoreId` | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/argparser/arg_checker.cpp> | 2026 | 源码 |
| S3 | `csrc/op_profiling/argparser/parser.h` | §1.5 位置参数吞并语义（第 216–229 行） | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/argparser/parser.h> | 2026 | 源码 |
| S4 | `csrc/op_profiling/argparser/arg_normalize.cpp` | §1.5 第 2 条（`--application` 丢弃尾随参数、deprecation warn） | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/argparser/arg_normalize.cpp> | 2026 | 源码 |
| S5 | `csrc/op_profiling/common/prof_args.cpp` | §1.2 指标名大小写不敏感（`tolower`）、`KernelScale` 单用=全部指标 | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/common/prof_args.cpp> | 2026 | 源码 |
| S6 | `csrc/op_profiling/common/prof_args.h` | §1 flag 对应的字段、`ReplayModeMap` | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/common/prof_args.h> | 2026 | 源码 |
| S7 | `csrc/op_profiling/common/defs.h` | §1 指标 token 字符串（全小写）、`METRICS_CSV_MAP`（只有 7 项 CSV） | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/common/defs.h> | 2026 | 源码 |
| S8 | `csrc/op_profiling/parse/data_calculator/instr_detail_calculator/ub_conflict_calculator.cpp` | §3.2/§3.3 地址→bank group 位域 `(addr>>5)&0xF`、`FindSameTimesMax`（冲突=同组数−1，上限 7）、`VEC_BLOCK_SIZE=32`/`VEC_BLOCK_NUM=8` | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/parse/data_calculator/instr_detail_calculator/ub_conflict_calculator.cpp> | 2026 | 源码 |
| S9 | `csrc/op_profiling/parse/data_table/instr_detail_table.h` | §3.3/§6.2 内部列索引（`UB_READ_CONFLICT=8` 等） | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/parse/data_table/instr_detail_table.h> | 2026 | 源码 |
| S10 | `csrc/op_profiling/instr_encoding/encodingA2/ScalarInstrTableA2.h` | §6.2 A2 标量 ISA 助记符 | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/instr_encoding/encodingA2/ScalarInstrTableA2.h> | 2026 | 源码 |
| S11 | `csrc/op_profiling/instr_encoding/encodingA2/SIMDInstrTableA2.h` | §6.2 A2 向量 ISA 助记符 | <https://gitcode.com/Ascend/msopprof/blob/master/csrc/op_profiling/instr_encoding/encodingA2/SIMDInstrTableA2.h> | 2026 | 源码 |

### B. 官方用户文档（`Ascend/msopprof@master` docs）

| 编号 | 文件 | 用于 | URL | 年份 | 类型 |
|---|---|---|---|---|---|
| D1 | `docs/zh/user_guide/msopprof_user_guide.md` | §1.2 flag 表、§1.5 参数必须前置、§4.1 热点图支持表（表 10/11）、§5 KernelScale、§1.6 `--dump/--core-id` 约束 | <https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md> | 2026 | 官方文档 |
| D2 | `docs/zh/user_guide/msopprof_performance_data.md` | §2 全部列定义、§3.1 冲突四类、§2.6 带宽列 | <https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md> | 2026 | 官方文档 |
| D3 | `docs/zh/user_guide/msopprof_simulator_user_guide.md` | §1.4 仿真 flag 与 4 个指标、§6.1/§6.4 仿真配置与限制、§6.5 trace.json 通道名、§6.2 热点图列支持表 | <https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md> | 2026 | 官方文档 |
| D4 | `docs/zh/user_guide/msopprof_simulator_performance_data.md` | §6.1 输出目录、§6.2 `instr_exe.csv` 7 列、§4.5 `code_exe.csv` 4 列 | <https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_performance_data.md> | 2026 | 官方文档 |
| D5 | `docs/zh/quick_start/msopprof_quick_start.md` | §1.8 `aiv_total_cycles/aiv_time=1800 MHz` 示例数据、§6.4 "上板 vs 仿真"官方对比原文、§1.3 `-g` 编译写法 | <https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/quick_start/msopprof_quick_start.md> | 2026 | 官方文档 |
| D6 | `docs/zh/user_guide/msopprof_usage.md` | §4.2 `-g` 各工程形态、`--ascendc_time_stamp_on` 打点、`--output` 用法 | <https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_usage.md> | 2026 | 官方文档 |

### C. Ascend C 官方文档（同源自动构建镜像 `asc.gitcode.com`，市区镜像避 JS 渲染）

| 编号 | 页面 | 用于 | URL | 年份 | 类型 |
|---|---|---|---|---|---|
| A1 | `NPU架构版本2201` | §2.7/§2.8 **指令队列深度**（AIV Vector=64、MTE2/3=16；AIC Cube=16、MTE1/2/3=32、FixPipe=32）、UB/L1 规格 | <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html> | 2026（构建于 2026-11-03，commit d231812b） | 官方文档（镜像） |
| A2 | `避免bank冲突（NPU架构版本2201）` | §3.2 **48 bank / 16 bank group / 每组 3 bank / 每拍每 group 一行**、8 拍与 4 拍的官方示例表、§3.4 两种修复代码 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html> | 2026（同上） | 官方文档（镜像） |
| A3 | `性能采集与分析工具`（性能调优） | §6.1 A2 仿真编译 CMake 与 `dav-2201`/`dav_2201`、`bisheng --npu-arch=dav-2201`、§3.1 各 CSV 一句话定位、msopprof vs simulator 分工 | <https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html> | 2026（同上） | 官方文档（镜像） |
| A4 | `NPU架构版本3510` | 对照用（确认 3510 是 Ascend 950 系列，其 SIMT/向量寄存器特性在 A2 上不存在），本轮仅取到页面未逐字引用 | <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html> | 2026 | 官方文档（镜像） |

### D. msprof（整网级，用于 §1.7 划清边界）

| 编号 | 来源 | 用于 | URL | 年份 | 类型 |
|---|---|---|---|---|---|
| M1 | `docs/zh/user_guide/msprof_parsing_instruct.md` | §1.7 现版本 msprof 的参数全集（**无** `--ascendcl`/`--sys-hardware-mem`） | <https://gitcode.com/Ascend/msprof/blob/master/docs/zh/user_guide/msprof_parsing_instruct.md> | 2026 | 官方文档 |
| M2 | `docs/zh/quick_start/msprof_quick_start.md` | §1.7 整网采集正确写法 `msprof --application=... --output=...` | <https://gitcode.com/Ascend/msprof/blob/master/docs/zh/quick_start/msprof_quick_start.md> | 2026 | 官方文档 |

### E. 上一轮本仓结论（仅作交叉参照，未在本轮重新取证）

| 编号 | 文档 | 引用点 |
|---|---|---|
| P1 | `ref/research/LIT_ASCEND_PERF.md` | 头开销 20~21 µs、`msopprof simulator` 只能出 trace.json、主频 1.8 GHz 反推 |
| P2 | `ref/research/LIT_ASCEND_STMT_COST.md` | 111 cycles/语句的五条候选原因、"语句≠指令"假设 |
| P3 | `ref/research/W571_N256_MASTER_SYNTHESIS.md` §7.36.7 | A2 可用/不可用能力清单（本轮已逐条用源码与官方文档复核，结论一致，唯 §4.1 的"逐行耗时"一条**需修正为不可用**） |

---

### 最后一条：本手册推翻/修正了什么

1. **修正**：`Source` 热点图在 A2 上**没有逐行耗时**（上一轮把它当成"逐行热点可回答 82%"的工具）。逐行 cycle 只能来自 simulator 的 `core*_code_exe.csv`。见 §4.1 / §7-1。
2. **确认**：`PipeTimeline` / `InstrTimeline` / `PcSampling` 在 A2 上是**硬报错**而非静默忽略（源码 `CheckMetrics` 逐字），比上一轮"没有"的描述更精确。
3. **新增**：flag 必须放在 `./app` **之前**这条硬语义（`parser.h` 位置参数吞并），以及 `--application` 会**丢弃尾随参数**这个静默坑。
4. **新增**：`--ascendcl` / `--sys-hardware-mem` **既不是 msopprof 的、也不是现版本 msprof 的** flag；按旧教程敲必然失败。
5. **新增**：8× 的**解析判据** `拍数 = max(1, gcd(blkStride,16)/2)`，可在不跑任何工具的情况下先排除/确认 8×（**【推导】**，已用官方两组示例验算）。
