# W571y · 两张官方成本表的口径裁决（`cce_cycle_profiles.csv` vs `formula_params.csv`）

> **文档性质**：取证 / 复算。只用本地文件，只读；本文件是 `ref/research/` 下的新文档，未改动 `work/`，无提交。
> **复算脚本**：`_two_tables.py`（同目录，只读上述两份 CSV 与本目录既有实测直方图）。
> **生效范围**：`pto-isa` 稀疏检出 `_ptoisatmpx/`，commit `5487a6b`（2026-11-02，shallow，单提交）。
> **运行时**：`py -3 _two_tables.py`，输出与本文每个数字一一对应。
> 标签约定：`[官方]` = 仓库文件原文/代码；`[实测]` = 本目录探针或直方图；`[推算]` = 对上述二者做算术；`[模型]` = 引入了本文明确写出的假设；`[查不到]` = 本地不可判。
> **表格里的单个数字若未单独加标签，则继承该表所在行的标签**（行首/表前一行已写明来源）。全部数字都可用 `_two_tables.py` 复算。

---

## §0 判决（一句话）

**这两张表不是"同一件事的两次测量"，而是两个不同层的价目：各自按官方口径读，二者只差 1.16×（`1 697 051` 拍 vs `1 972 692` 拍，即 6.84 拍/条 vs 7.95 拍/条）；W571y 报的 3.61× 分歧，完全来自两次误用 —— 表 A 把 `streamStart` 门控的 startup 按条收（→ `5 309 925`），表 B 把 per-PTO-call 的 bias 按 CCE 条摊（→ `19 154 738`）。**

由此，"信 A ⇒ 天花板 `4.24×`、零容差；信 B ⇒ 残差只有 `1.17×`、78 拍/条是官方价"这个二选一是**伪问题**。按官方口径，这条序列的向量发射价是 **6.84 ~ 7.95 拍/条、覆盖实测的 7.5% ~ 8.8%**；实测 `90.70` 拍/条 `[实测+推算]`，剩下约 **82 ~ 84 拍/条（91%~92%）两张表都不报价**，且这个量级既不是"startup 收几次"能解释的，也不是"cols 插值不准"能解释的。

**可执行判据（唯一一条）**：说"官方单条向量指令价"时，只引 `cce_cycle_profiles.csv` 的 **slope**（本序列 = 6.84 拍/条；fp32 逐 op：`vaxpy 2.00`、`vmuls 1.00`、`vadds 1.00`、`vmul 2.13`、`vdup 1.00`、`vreducev2 14.00`）+ **每段一次** startup（`vaxpy 18`、`vmuls 7`、`vadds 6`、`vdup 1`、`vmul 6.87`、`vreducev2 −2`，注意 `vtransto5hd` 走 `9.03 + 24.00×repeat`）的 gated 口径，并附免责句"**这是向量管道占用，不是墙钟；不含标量 QL 循环、搬运、依赖等待**"。**绝不引 26 拍/条，绝不引 43，绝不引 `19 154 738`** —— 后者是 PTO tile 调用的价，而我们的内核里一次 PTO tile 调用都没有。

---

## §1 出处、层级、SoC

### 1.1 表 A = 910B1 上**逐条 CCE 内建指令**的「单发完成时刻」标定

| 证据 | 位置 | 原文/内容 |
|---|---|---|
| 单位 | `cce_costmodel_core.hpp:184` | `inline constexpr uint64_t kVectorRepeatBytes = 256;` |
| 计费式 | `cce_costmodel_core.hpp:256-269` | `cycles = slope(effectiveRepeat) × effectiveRepeat + (streamStart ? startup : 0.0)`，经 `RoundPositiveCycles` 取整 |
| **门控** | `cce_costmodel_core.hpp:141-143` + 注释 `:131-140` | *"lat (= head+tail): the instruction's startup latency. **Paid at stream start (pipe queue empty == first vec op since the last sync/core boundary); back-to-back vec ops in the same stream overlap their lat away and pay only thru.** (head/tail split is unmeasured: single-op data fixes only head+tail+slope*repeat ...)"* |
| 拆分不可辨识 | 同上 `:137-138` | **`startup` 与 `slope` 的拆分不由数据决定**（"single-op data fixes only head+tail+slope*repeat"）。这条对 §5 是决定性的。 |
| 是实测标定 | `cce_costmodel_core.hpp:170-171` | *"per-op **measured** `floor_needed` medians 12-18 cyc (std < 3) across the binary ALU set"* |
| 是实测标定 | `cce_costmodel_core.hpp:271-272` | *"Native **910B1** integer profiles ... The **calibrated hardware sweep** reports a shared INT16/INT32 completion curve"* |
| 是实测标定 | `cce_costmodel_vector_compute.hpp:371-373` | *"Native **910B1** VRSQRT **completion fit from dedicated hardware calibration**"* |
| 是实测标定 | `cce_costmodel_vector_compute.hpp:273` | *"VMS4V2 **faults the 910B1 vector core during remeasurement**"* |
| **"单发完成"是定义** | `cce_costmodel_vector_compute.hpp:382-383` | *"The **910B1** configuration gives **repeat-1 completion cycles** of 12 for GE (**startup 10 + slope 2**)"* |
| 是实测行为 | `cce_costmodel_sync.hpp:40-42` | *"The **910B1 CCE profile** charges the 16-cycle drain only when PIPE_V has outstanding vector work"* |
| 生成方式 | `gen_cce_cycle_profiles_header.py`（205 行） | 纯 **transpiler**：CSV → `cce_cycle_profiles_generated.hpp`；`EXPECTED_HEADER` 白名单校验；`PROFILE_TYPES = {linear, integer_linear, exp_fill}`；无拟合、无测量代码 |
| 头文件不提交 | `docs/costmodel-backends.md:63-64` | *"The generated header is a build artifact and is not committed. `tests/run_costmodel.py` runs the generator before configuring the build."* |

`[官方]` 结论：**表 A 的层是 CCE 内建指令层（`vaxpy`/`vmuls`/`vadd`/…），索引是 `repeat`（1 repeat = 256 B），SoC 是 910B1（A2 = 910B、A3 = 910C 共用 `include/pto/npu/a2a3/`，见 `README.md:141,170`），数值来源是硬件扫频的单发完成时刻，消费方是 stub 后端（`tests/costmodel/st`）。**
`[查不到]` 具体由谁、什么时候、用什么脚本扫的：本地是 shallow 单提交克隆（只有 `5487a6b`），git 历史不可用，仓库里也没有扫频脚本；只能从代码注释确认"measured / calibrated / dedicated hardware calibration"。

### 1.2 表 B = **PTO tile 指令**级的拟合公式，索引 `(rows, cols)`，`cols` 必须精确命中

| 证据 | 位置 | 内容 |
|---|---|---|
| 生成方式 | `gen_formula_params_header.py`（140 行） | 纯 transpiler → `formula_params_generated.hpp`，**输出到 `namespace pto::mocker::fit`**；`struct FormulaParamEntry{op, dtype, uint16_t cols, slope, bias}` |
| 计费式 | `formula_backend_compute.hpp:121` | `cycles = RoundToCycles(slope × rows × cols + bias)` |
| **查表语义** | `formula_backend_compute.hpp:92-107` | **精确三键匹配** `(op, dtype, cols)`；无插值、无分桶、无最近邻；不命中即 `return false` |
| 唯一消费者 | `lightweight_costmodel.hpp:400-433` | 只认 **PTO opcode**（`TSUB/TMUL/TADDS/TDIVS/TMULS/TMINS/TROWSUM/...`）；**没有 `TAXPY` 分支** |
| 调用时机 | `pto_instr.hpp:219-247` | 在 **PTO tile 记录的边界**上调用，并**用它替换**已累加的 CCE 花费 |
| 官方定性 | `docs/costmodel-backends.md:7-16,38-44` | 两条后端路径：`stub` = "baseline CostModel instruction behavior"；`fit` = "**formula-based latency prediction path**"（`st_fit`、testcase `time_predict`） |
| 家族形态 | `a5/formula_costmodel/formula_params.csv` | A5 版 schema 富得多：`op,src_dtype,dst_dtype,**shape_path**,**vf_impl_kind**,**tail_kind**,op_params,**formula_kind**,param0..3`，`formula_kind ∈ {linear, linear_rows, linear_tail, nested_loop, nested_loop_inner_bias, dual_loop_max, dual_loop_max_scaled, linear_floor, affine_grid}`。示例 `TADD,fp16,none,1D,NO_POST_UPDATE,full,,linear,1.2469671,55.073657,0,0` |

`[官方]` 结论：**表 B 的层是 PTO 公共 tile 指令层，索引是 `(rows, cols)`（`cols` 在元素），`bias` 是每次公共调用的固定开销，消费方是 fit 后端（`tests/costmodel/st_fit`）。A5 版把"实现种类 + 尾块状态 + 形状路径"都作为分类键，说明这一族拟合的是"整条 PTO 指令实现"的时间，不是单条 CCE 指令。**
`[查不到]`：`cols` 的官方单位**没有一句注释明写**（"元素"是 `[推算]`，见 §2.2）；拟合用的原始测量数据、拟合脚本、作者都不在仓库里。

### 1.3 三层结构 —— 这才是"3.5× 分歧"的真正来源

| # | 层 | 索引 | 常数项是谁 | 计费时机 | 我们的内核在哪一层 |
|---|---|---|---|---|---|
| L1 | **CCE 内建指令** | `repeat`（256 B 块） | `startup` = **单发完成时刻** | **仅流首**（`IsPipeQueueEmpty(PIPE_V)`） | **是**（`AscendC::Axpy` 一次调用 = 一条 `vaxpy`） |
| L2 | **PTO tile 指令** | `(rows, cols)`，`cols` 精确命中 | `bias` = **每次公共调用**（典型 42~43；`cols ≤ 64` 时仅 25/26，见 §3.3） | **每次调用** | **否**（我们没有 `TAXPY`，也没有 tile 记录） |
| L3 | **内核时间线** | — | 全部 | `perf_sim::RunPipeline` | 是（`22 498 488`） |

官方自己就是这么分的：`hybrid_costmodel.hpp:19-26` 的 `ModelKind{ NONE, CCE_TARGET_PIPE_PROJECTION, PTO_COMPOSITE_ANALYTIC, PTO_FORMULA }` 把三类数**当成不同品种**，在 `:1478-1595` 按 opcode **二选一**（约 40 个裁决器），再在 `pto_instr.hpp:238-247` 让公式值**覆盖** CCE 累加值。**仓库从未把两张表当同一量的两个估计去对拍。**

---

## §2 单位与换算

### 2.1 表 A 的 `repeat` = 256 B 块 `[官方]`

- `kVectorRepeatBytes = 256`（`cce_costmodel_core.hpp:184`）。
- `EffectiveVectorRepeat()`（`:221-249`）：`repeat != 0` 时直接用字面值；`repeat == 0 && IsVectorCountMode()` 时从最近一条 `set_vector_mask(0, count)` 反算为 `CeilDiv(count × sizeof(T), 256)`。
- ⇒ **fp32：`repeat = ceil(count/64)`；fp16：`ceil(count/128)`。**
- ⇒ **`count = 200` fp32 = 800 B ⇒ `repeat = 4`** `[官方]`，与 W571y 一致。全序列 repeat 加权和 = `985 905`，均值 3.9744 —— 即"98.97% 在 repeat=4"这个结构事实成立 `[实测+推算]`。

### 2.2 表 B 的 `cols` = 元素数 `[推算，但有数值铁证]`

官方没有一句注释写单位，但斜率本身泄露了：

| op | dtype | `slope` | 若 `cols` 是元素数，则 `slope × cols` = | 解释 |
|---|---|---|---|---|
| `TADDS`/`TMULS` | fp32 | `0.0156` ≈ **1/64** | `cols/64` = **256 B 块数** | 每块 1 拍 |
| `TADDS`/`TMULS` | fp16 | `0.0078` ≈ **1/128** | `cols/128` = **256 B 块数** | 每块 1 拍 |
| `TSUB`/`TMUL` | fp32 | `0.0312` ≈ **2/64** | `2 × 块数` | 每块 2 拍 |
| `TROWSUM` | fp32 | `0.0535` | ≈ `3.4/64` | 归约，每块更贵 |

`[推算]` **`cols` 是元素数**，因为只有这样 `slope × cols` 才是"256 B 块数 × 每块拍数"这个有物理含义的量；若 `cols` 是字节，fp32 与 fp16 的 slope 不该差整 2 倍。

> **顺带一个强证据**：表 B 的 fp32 斜率上限是"每 256 B 块 1~2 拍"，而表 A 给 `vaxpy` 的斜率是 **2 拍/repeat**、`vmul` 是 **2.13**、`vadds/vmuls` 是 **1**。两表在"每块几拍"上是一致的 —— **它们真正不一致的只有常数项**（startup 收 1 次/段 vs bias 收 1 次/调用）。这已经预告了 §0 的结论。

### 2.3 能不能直接换算？

- **`repeat → cols`（正向）**：只能换"宽度"，会丢 `rows`、丢"这是哪条 PTO 指令"、丢调用边界 ⇒ **不可用**。
- **`cols → repeat`（反向）**：`repeat = ceil(cols/64)` 是**合法的宽度复述**，但**换算单位 ≠ 换算价格**：L2 的 `bias` 无处安放。
- **唯一合法的等价点**：`rows = 1` 且把表 B 读成"每 256 B 块 `slope×64` 拍 + 每次调用 `bias`"。此时两表的斜率项可对齐（`1~2 拍/块`），常数项仍不可对齐（L1 收 1 次/段，L2 收 1 次/调用）。
- `[官方]` 铁证：`formula_backend_compute.hpp` 只认 PTO opcode，任何 CCE 内建名（`vaxpy`/`vmuls`）都**从未**进入表 B 的键空间；`lightweight_costmodel.hpp:405-429` 里**没有 `TAXPY`**，而 `TAXPY` 在本序列里占 **65.8%** 的指令（171 073 / 248 062 `[实测]`）。**表 B 连我们最贵的那条指令的键都没有。**

---

## §3 `cols = 200` 该怎么办（以及"插值误差"到底多大）

### 3.1 事实：官方根本不做插值，200 也永远不是 key

- `[官方]` 表 B 的 `cols` 键集合（32 个）：`8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 240, 272, 304, 336, 368, 400, 432, 464, 496, 528, 560, 592, 624, 656, 688, 784, 816, 1008`（除 8 外全为 16 的倍数）。
- `[推算]` **`200` 不在其中，且 `200 % 16 ≠ 0` ⇒ 在任何 16 对齐的 tile 上 `200` 都不可能是 key。**
- `[官方]` miss 的官方行为链：`formula_backend_compute.hpp:92-107` 返回 false → `lightweight_costmodel.hpp:379-388 WarnAndFallbackToZero`（同时往 `stderr` 打 `[WARN]`）→ `perf_sim/costmodel_provider.hpp:183-190` 落到 `FallbackCycles()` = `2 + rows·cols/32`（常数见 `:39-40`）⇒ **一条 200 宽的加法 = 8 拍。**
- `[查不到]` W571y 用的"喂 208"这件事：**208 对 `TSUB/TMUL/TROWSUM` 是 key，对 `TMULS` 根本不是**（`TMULS fp32` 的键是 `32/48/64/80/96/112/128/304/400/432/464`，`formula_params.csv:143-153`，跳过 208）。所以"把 200 抬到 208"这个动作本身在 `TMULS` 上是无对象可指。

### 3.2 三种读法，三个总价 —— 这才是必须声明的误差带

同一份实测直方图、同一公式 `bias + slope×rows×cols`（`rows=1`、每次 AscendC 调用算一次公式调用）：

| 读法 | `(slope, bias)` 取自 | 总拍数 | 覆盖率 | 残差 |
|---|---|---|---|---|
| **HIGH**（W571y 用的） | `cols ≥ 80` 那一族：`TMULS/TADDS` `43/42 + 0.0156c`，`TMUL 0.0312/43` | **`19 154 738`** | 85.1% | **1.17×** |
| **LOW**（同样"官方"） | `cols = 128` 那一行外延到 200：`TMULS 17.5+0.0169c`、`TADDS 16.5+0.0169c` | **`8 591 785`** | 38.2% | **2.62×** |
| **OFF**（官方代码真会走的路） | 精确查表必 miss ⇒ `2 + cols/32` | **`1 972 692`** | 8.8% | **11.4×** |

`[推算]` **同一张表、同一份直方图，只因为"在 200 这个非 key 上挑哪一族外延"，总价摆动 `19 154 738 / 8 591 785 = 2.23×`，残差从 `1.17×` 摆到 `2.62×`。**

> 所以 W571y 的"表 B 说覆盖率 85.1%、残差只有 1.17×、78 拍/条是官方价"**不是表 B 的结论**，是"把 `cols≥80` 那族常数按条摊"这个自选动作的结论。换成同一张表里同样官方、同样合理的另一行，覆盖率立刻掉到 38.2%。

### 3.3 表 B 自己在 `cols` 方向不是单调的（摆动 2.29×）

| op (fp32) | 官方在 200 附近的两个 key | 两 key 处 `rows=1` 的价 | 摆动 |
|---|---|---|---|
| `TMULS` | `128: 17.5+0.0169c` / `304: 43+0.0156c` | **19.66** / **47.74** | **2.29×** |
| `TADDS` | `176: 42+0.0156c` / `336: 42+0.0156c` | 44.75 / 47.24 | 1.06× |
| `TSUB` | `176` / `208` | 47.49 / 48.49 | 1.02× |
| `TMUL` | `176: 43+0.0312c` / `208: 43+0.0312c` | 48.49 / 49.49 | 1.02× |

（复算：`TMUL` `43+0.0312×176 = 48.49`、`43+0.0312×208 = 49.49`，见 `formula_params.csv:113-114`；`TSUB` 同为 `42+0.0312c`，见 `:249-250`。）

`[官方]` 偏置随 `cols` 的两段结构：`cols ≤ 64` 时 `25~26`（`formula_params.csv:2-4,143-145`），`cols ≥ 80` 时 `42~43`（`:5-7,146-153`），**但在 `cols = 128` 处单独塌回 `16.5/17.5`**（`:8,149`）。
`[推算]` 步进 `42 − 25 = 17 = kVectorDrainCycles(16) + 1`。**任务前提里"表 B 的 bias 恒为 42~43 且与 cols 无关"这句不成立** —— 它在 `cols ≤ 64` 是 25/26、在 `128` 是 16.5/17.5。这既削弱了"bias 是常数"的用法，也是 §5.3 那条"每多一块边界再收一次排空"的证据。

### 3.4 如果非要用表 B，必须写进引用的免责声明

> **"`cols = 200` 不是本表的 key（表内 keys 为 16 对齐，`TMULS` 在 200 附近根本没有 `208`）。本文的价是把 `cols ≥ 80`（或 `cols = 128`）那一行外延/内插到 200 得到的，非官方输出。同表在相邻 key 上摆动 2.29×，总价摆动 2.23×（`8.59M` ~ `19.15M`），因此本数只能作为量级参考。"**

---

## §4 同题自测 / 回归：**`[查不到]`**

- `[查不到]` **没有找到任何一处用两张表对同一对象做 assert / 期望值的测试或回归。** 本地稀疏检出只含 `docs/costmodel` + `include/pto/costmodel`（103 文件），`tests/` 整体缺失；`docs/costmodel-backends.md:38-64` 说明 `st` 与 `st_fit` 是**两套独立 suite**（`--suite st --testcase tadd` / `--suite st_fit --testcase time_predict`），各自生成各自的头文件，**没有共享断言**。
- `[官方]` 两者唯一"并存"的地方是 `hybrid_costmodel.hpp:61-91 EstimateColumnReduce()`，但它是**按 opcode 二选一**，不是对拍：
  - `:69-73`：若 `TCOLSUM` 且 `pipe_barrier` 数 < `rows-1`，**放弃公式值、保留 stub 值**，注释 *"The lightweight formula describes the sequential overload, not the binary-tree overload."*
  - `:82-89`：**唯一一处两表数值被直接放在一起比对的地方** —— *"The calibrated 910B1 PIPE_V profile describes a 16-cycle serialized completion boundary. The PTO accuracy benchmark compares target-pipe active time, where the matching A3 increment is 12 cycles."* ⇒ 差额被打成一个手写的 `kNonTargetPipeBoundaryCycles = 4` 折扣。
  - `[推算]` 即：**仓库承认两表对同一个"边界"分别说 16 和 12，并用一个常数 4 硬抹平。** 这是全仓库最接近"两表对拍"的东西，而它是一处**人工调平**，不是一个可复现的测量。
- `[查不到]` 两表都**没有自校验**：它们都是**手工维护的输入 CSV**，由 transpiler 生成头文件（`gen_*.py` 只做 `EXPECTED_HEADER` 白名单与 `_check_output` 新鲜度检查），仓库里**没有 fitter、没有扫频脚本、没有原始测量数据**。
- `[官方]` 上游确实有测试目录（`AGENTS.md` 列出 `tests/cpu/st/testcase/`、`tests/npu/`、`tests/script/`；`docs/costmodel-backends.md` 提到 `tests/costmodel/st`、`st_fit`）⇒ 本结论只能到"**本地查不到**"，**不能**断言"上游没有"。

---

## §5 `2.07` / `20.00` / `42~43` 三者关系：**不是同一个量，谈不上"算两次"**

### 5.1 三个数的真实身份

| 数 | 真实身份 | 位置 | 计费时机 |
|---|---|---|---|
| **`2.07`** = `2.066274` | `kVaddProfile` 的 **fp32 slope**（每 repeat 的**边际吞吐**） | `cce_cycle_profiles.csv:19` | 每条都收（按 repeat 数） |
| **`8.00`** = `5.933726 + 2.066274` | `kVaddProfile` 的 **r=1 全价**（= 单发完成时刻）。**恰好整数 8.00** | 同上 | **仅流首** |
| **`20.00`** = `18 + 2` | `kVaxpyProfile` 的 **r=1 全价**（另一个符号！） | `cce_cycle_profiles.csv:22` | **仅流首** |
| **`26.00`** = `18 + 2×4` | `kVaxpyProfile` 的 r=4 全价 —— W571y 按条收的就是这个 | 同上 | W571y 按**每条**收 |
| **`42/43`** | 表 B 的 **per-PTO-call bias**（`cols ≥ 80` 族） | `formula_params.csv:5-7,146-153` | **每次公共调用** |

`[推算]` `2.07` 不是"去掉启动的斜率"，而是"**一个 8.00 的完成时刻被拆成 5.93 + 2.07 的任意一刀**"——`cce_costmodel_core.hpp:137-138` 原文承认 *"head/tail split is unmeasured: single-op data fixes only head+tail+slope\*repeat"*。**所以"startup 该收几次"这件事，数值上不可反推，只能由代码分支（`IsPipeQueueEmpty`）决定。**

### 5.2 "2.07 与 20.00 差 2×，是不是 startup 被算两次？" —— **不是，是跨表错配**

`2.07` 属于 `vadd`，`20.00` 属于 `vaxpy`，`42/43` 属于另一个后端。**三者从来没有给同一个对象报过价，因此不存在"同一笔 startup 在两处各收一次"。** 那条"`20.00` vs `43` 差 2.15×、说明 startup 被算两次"的推理，是把 L1 的完成时刻和 L2 的 per-call 常数当成了同一物的两个估计。

### 5.3 真正"重复收费"的两处，都在**单张表内部**

1. **表 A 侧（我们犯的）**：把 `streamStart` 门控的 startup **按条收**。代价：`3 612 873` 拍（占 naive 总价的 **68.0%**）`[推算]`。**这一条被 `probe_a` 的 11 个点直接否证**（§5.4）。
2. **表 B 侧（表自己的结构）**：`bias` 从 `25` 跳到 `42` 的 **`+17` 步进**，跨的是 `cols = 64 → 80` 那条"多一块 256 B 边界"的线。`[推算]` **`17 = kVectorDrainCycles(16) + 1`**：表 B 在**每个 256 B 块边界**再收一次排空，而表 A 把同一笔排空**折进了 streamStart 门**（`core.hpp:139-140` 原文："No deferred tail for vec (**folded into the stream-start charge**)"）。⇒ **同一笔物理钱，表 A 收 1 次/段，表 B 收 1 次/块+1 次/调用。这才是两表常数项对不上的机制。**

### 5.4 表 A 的语义被独立探针钉死：11/11 点全中

`[实测]` `probe_a.cpp`（`repeat=1` 的 `vadd`，N = 0/1/2/4/8/16/32/48/63/64/128）：`vecCycles = 0/8/10/14/22/38/70/102/132/134/262`。

| N | 实测 | **规则 G**（startup 仅流首 + slope/repeat + 逐调用取整） | 规则 N（startup 每条） |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 8 | **8** | 8 |
| 2 | 10 | **10** | 16 ✗ |
| 4 | 14 | **14** | 32 ✗ |
| 16 | 38 | **38** | 128 ✗ |
| 64 | 134 | **134** | 512 ✗ |
| 128 | 262 | **262** | 1024 ✗ |

`[推算]` **规则 G = 11/11 精确；规则 N = 2/11（只有 N=0、1 对上），从 N=2 起就发散。**
（算法：首次 `round(5.933726 + 2.066274) = 8`，其后每次 `round(2.066274) = 2`。）
`[推算]` 附带钉死一件事：**取整必须逐条做，不能对总和做** —— N=32 处"逐条取整"给 `70`（= 实测），"不取整"给 `72.05`，N=128 处 `262` vs `270.42`。这与 `core.hpp:251-254 RoundPositiveCycles` 在每条指令上调用的写法一致，也是第三条独立的语义验证。
`[实测+官方]` `pipe_barrier(PIPE_V)` 的 16 拍也是二值的：N=0 → `0`，N=1/8/64 → `16`，与 `cce_costmodel_sync.hpp:27-45` 的门控 3/3 吻合。
⇒ **"startup 每条都收"不是"另一种合理口径"，是被本机实测否证的口径。** 这也是为什么 `5 309 925` 不能当作"表 A 的报价"。

---

## §6 引用判据（可执行）与重算总表

### 6.1 三个总数，谁都不能直接引用 —— 但有一条能引用

| 读法 | 总拍数 | 覆盖率 | 残差 | 状态 |
|---|---|---|---|---|
| 表 A × **逐条 startup**（W571y `REPEAT_DISTRIBUTION`） | `5 309 925` | 23.6% | 4.24× | **否证**（§5.4 probe 11 点） |
| 表 A × **gated**（官方实现）+ 实测条数 | `1 697 051` | 7.5% | 13.26× | **可引用**（需附"仅向量管道占用"） |
| 表 A × **gated**（官方实现）+ 源码推条数（前作 `OFFICIAL_COSTMODEL_RECALC`，含 sync 2 拍/对、barrier 16） | `2 346 123` | 10.43% | 9.61× | **可引用**（口径含 sync） |
| 表 A × gated + **假想 count-mode floor 16/条** | `5 666 043` | 25.2% | 3.97× | **不可引用**：`EstimateCountModeFloor()` **零调用点**（死代码，`core.hpp:172-173`） |
| 表 B × **按 CCE 条摊 bias**（`W571y_REPEAT_DISTRIBUTION` 的 `formula_cycles()`，`_repeat_dist.py:190-213`；`Axpy` 用 `TMULS+TADDS` 合成） | `19 154 738` | 85.1% | 1.17× | **层级错误**（§1.3 L2≠L1） |
| 表 B × 同一算法但取 `cols=128` 族 | `8 591 785` | 38.2% | 2.62× | 同表内部的另一读法，**摆动 2.23×** |
| 表 B × **官方漏表行为**（`cols=200` → miss → fallback） | `1 972 692` | 8.8% | 11.4× | **可引用**（官方代码真会这么算） |

`[推算]` **两个"按官方口径读"的读数（`1 697 051` / `1 972 692`）只差 `1.16×`；而两个误用之间的差是 `19 154 738 / 5 309 925 = 3.61×`。** 换句话说：**分歧不在表里，在用法里。**

`[推算]` 三条独立的"正确层级"读数（`1.70M` / `1.97M` / `2.35M`）全部落在 **7~10.5% 覆盖率、6.8~9.5 拍/条**。这就是官方模型对这条序列的**真实报价区间**：约 **7~10 拍/条**，而不是 26、不是 43、更不是 78。

### 6.2 一句话判据（可直接贴进任何文档）

> **要报"官方单条向量指令价"，引 `cce_cycle_profiles.csv` 的 `slope × repeat`，本序列 = `6.84` 拍/条（含 sync 则 `8.13` 拍/条），并注明"向量管道占用拍数，非墙钟；不含标量、搬运、依赖等待"。**
> **要报"官方整条 tile 指令价"，只能说"`cols` 必须是表内 key，`200` 不在表内，官方行为是 miss 后按 `2 + cols/32` 兜底"，并给出 `2.23×` 的族内摆动。**
> **`26` 拍/条、`43`、`5 309 925`、`19 154 738` 四个数一律不得作为"官方报价"引用。**

### 6.3 由 §0 直接推倒的两个下游结论

1. **"完美实现的天花板 = `5 309 925` = `4.24×`"** `[模型]` —— 不成立。按官方 gated 口径天花板是 `1 697 051`（13.3×）到 `5 666 043`（3.97×）之间的某个值，取值取决于"每条向量指令在真实上下文里到底付不付那 16 拍排空"，而**这恰好是 `kCountModeFloorCycles` 想表达、但实现里从没收过的那笔钱**（`core.hpp:164-173` 有完整注释、有常量、有函数，**零调用点**）。所以"零容差"这个结论**既没被证明，也没被否证**。
2. **"信 B 则残差只剩 1.17×、78 拍/条就是官方价"** `[模型]` —— 不成立。`1.17×` 是 §3.2 三读法里最乐观的一个；官方代码路径给 `11.4×`。且 `78` 拍/条与任何一族公式常数（`42~43`）都对不上量级，**没有任何一张表支持"78 是正常值"**。

---

## §7 还值不值得投 `n = 200`？——**结论不变，但理由要换**

原判据是"天花板 `4.24×` = 需求 `4.15×` ⇒ 零容差 ⇒ 不值得"。**这个推理的算式被 §6.3 推倒了**（天花板不是 `4.24×`）。但结论仍然不变，理由换成下面两条更硬的东西：

1. **`22 498 488` 是墙钟，两张表都只报向量管道占用（`1.70M`~`2.35M`）。** 把向量段压到理论极限后剩下的**地板**是 `1.70M`（乐观）~`2.35M`（含 sync），即**非向量部分约 `20.1M~20.8M`（89%~93%）**。要降到 `22 498 488 / 4.15 = 5.42M`，向量地板已经吃掉 `1.70M`，留给非向量的只剩 `3.72M` ⇒ **必须砍掉非向量部分的 82%（`20.8M → 3.72M`）**。两张表对那 `20.8M` **一个字都没说**，因为它们不建模依赖。这才是"零容差"这个直觉的正确表述。
2. **投入产出比：同样预算下，八个格子的回报是 `n=200` 的 `4.19×`。**
   `[推算]` 八个小格 = `+7.005`（纯 host、可位精确证明）；`n=200` 四格 = `+1.67`，且要求 `4.15×`。`7.005 / 1.67 = 4.19×`。这个比较**不依赖任何成本表**，所以它比被推倒的"零容差"论证更强。

`[推算]` 唯一会翻盘的观测：若实测证明"每条向量指令在真实上下文里确实付 16 拍排空"（即 `kCountModeFloorCycles` 那笔钱真实存在），天花板回到 `3.97×` < 需求 `4.15×`，"零容差"恢复成立。**这条可以在不花上云预算的情况下判出来**：在 `n=200` 的内层循环里插 `pipe_barrier(PIPE_V)` 与不插各测一遍，看差值是否 ≈ `16 × 指令数`（即 ≈ `3.97M` 拍 ≈ 总时间的 17.6%）。这是本文建议的**唯一一个免费决定性实验**。

---

## §8 未证实项 / 判不出的话还缺什么观测

**`[查不到]` 清单（本地不可判，不要当结论用）**

1. **两张表各自的 git 作者、日期、生成脚本** —— shallow 单提交克隆（`5487a6b`），历史不可用；仓库里没有 fitter、没有扫频脚本、没有原始数据。
2. **表 B 的 `cols` 单位没有官方注释** —— §2.2 是数值证据推的（斜率 ≡ `1/64` / `1/128`），不是原文。
3. **`cols=200` 时官方期望的口径** —— 官方只有"miss → 兜底"，没有任何"该插值到哪"的指引。
4. **同题对拍的自测/回归** —— 本地 `tests/` 缺失（见 §4）。
5. **`EstimateCountModeFloor()` 为什么零调用点** —— 是"未接上"还是"试过发现错了已删"？无历史，判不出。这条直接决定 §7 那个 `3.97×` vs `13.3×` 的岔口。

**本轮新发现、必须上报的口径不一致（不影响 §0 结论，但影响任何引用）**

6. **两份前作用了相反的 gating 规则，没人发现。** `W571y_REPEAT_DISTRIBUTION.md` §6.3 用的是 `startup + slope×repeat`（逐条付 startup）⇒ `5 309 925`；`W571y_OFFICIAL_COSTMODEL_RECALC.md` §3.1 用的正是官方门控 `slope×repeat + (streamStart ? startup : 0)` ⇒ `2 346 123`。本任务前提里那个"`4.24×` 天花板"继承的是**前一份**。
7. **指令条数两套数：`248 062`（实测直方图）vs `287 900`（前作锚点）。** 差 16%。实测侧已被独立交叉验证：`instrument.py` 的直方图总数与 hostsim 自己的 `vecOps` 计数器在 n = 100/160/192 上**逐点相等**（`37 233` / `162 444` / `229 623`，见 `_repeat_probe/dist/runs.json`）⇒ 实测侧可信。前作的 `288 636` 是把 `R = 45 272` 反解到命中 `287 900` 得到的**源码推演值**，属 `[推算]`。**两者不可混用**（`8.13` 拍/条是 `2 346 123 / 288 636`，`6.84` 拍/条是 `1 697 051 / 248 062`）。
8. **频率口径 1.85 GHz vs 1800 cyc/unit。** `arch_config.hpp:21`：`kMainFrequencyHz = 1.85e9L`；项目一直用 `1800.0` 换算（`_repeat_dist.py:41`）。差 2.8%，**不影响任何比值**，但任何绝对拍数与 µs 的互转都带这个 2.8% 的模型差。
9. **直方图本身可交叉验证（正面结论）。** `repdist_200.json` 逐项相加 = `Adds 1 840 + Axpy 171 073 + Duplicate 397 + Mul 200 + Muls 74 014 + ReduceSum 200 + TransDataTo5HD 338 = 248 062`，与本报告 §5.4 的 probe 系列同源；且用它按"逐条 startup"累加能**精确复现** W571y 的 `5 309 925`（差 0 拍）⇒ **两份工作用的是同一份直方图，条数之争不在这里，而在 `287 900` 那个锚点**（见第 7 条）。
10. **那个"约 500×"的第三处分歧** —— 出处已定位：`W571y_SIM_WAIT_TIME_FEASIBILITY.md:404`，比较的是**单条 2 拍 vs 整段排空 1006 拍**（`1006 / 2 = 503`）。**这是"单条 vs 整批"的错配，不是两表之争。** 两层探针之间可直接复现的比值只有 `16/2 = 8×`（每拍边际）与 `16/8 = 2×`（单发）；`probe_b` 里的 `16 拍/条` 是 `RunCell(n, 16, …)` **手喂的输入假设，不是模型输出，也不是测量**。

**要判出"哪张表对"以外的那个真问题（`22.5M` 的时间去哪了），还缺这些观测**

- **per-pipe 占用直方图**：把 `22 498 488` 按 pipe（VEC / SCALAR / MTE2 / MTE3 / 等待）拆开。缺这一个，`1.70M` 的覆盖率就无法解释成"向量不忙"还是"被卡住"。
- **真实内层循环的单条完成时刻**（不是单发）：在 `n=200` 的 QL 内层循环里跑一个 4 种 repeat 的微基准，对比 `slope-only`（2 拍）与 `slope+16/instr`（18 拍）。这一个数决定 §7 的岔口。
- **`set_vector_mask` / `pipe_barrier` 的真实插入位置**：`EffectiveVectorRepeat()` 依赖 `set_vector_mask(0,count)` 的 trace；这些插入在 `include/pto/npu/a2a3/`（本地缺失），无从确认 count-mode 是否真的被启用过。
- **表 B 拟合的原始数据**：`bias 42~43` 若真含"每调用一次标量前导 + 一次同步"，那么它和"我们内核里每 4 条向量指令一次循环开销"是可比的 —— 但这需要那批原始数据才能确认，本地没有。

---

## §9 引用文件索引（path + 行号 + md5）

**基础路径**：`D:\cann2026\ref\research\`（下表相对此路径；`_ptoisatmpx/` 为稀疏检出根）。

| 文件 | 关键行 | md5 | 本文章节 |
|---|---|---|---|
| `_ptoisatmpx/include/pto/costmodel/a2a3/cce_costmodel/cce_cycle_profiles.csv` | `:1` 表头（13 列）；`:19` `kVaddProfile,integer_linear,5.934212,2.065788,5.933726,2.066274,...`；`:20` `kVaddsProfile,6.0,1.0`；`:22` **`kVaxpyProfile,linear,18.0,2.0,18.0,2.0`**；`:33` `kVectorDupProfile,1.0,1.0`；`:43` `kVmulProfile,…,6.868098,2.131902`；`:47` `kVmulsProfile,…,7.0,1.0`；`:50` `kVreducev2Profile,-2.0,14.0`；`:69-81` 唯一填 `valid_repeat_max`/`serialize_every_call` 的 `exp_fill` 行 | `1f5b593c403ddab8b760cab78f9b4df0` | §1.1 §2.1 §5.1 |
| `_ptoisatmpx/include/pto/costmodel/a2a3/formula_costmodel/formula_params.csv` | `:1` 表头 `op,dtype,cols,slope,bias`；`:2-10` `TADDS fp32`（`:5-7` bias 42，`:8` `128,0.0169,16.5`）；`:143-153` `TMULS fp32`（`:146-148` bias 43，`:149` `128,0.0169,17.5`，跳过 208） | `263c7e27fae4b7448daa104b22e7e9d1` | §1.2 §3.1 §3.3 |
| `…/a2a3/cce_costmodel/cce_costmodel_core.hpp` | `:120-123` 默认 head/slope/tail；`:125-153` `EstimateLinearCycles(pipe,…)` + **`:131-140` streamStart 原注释**；`:155-160`；`:164-173` **`kCountModeFloorCycles=16` + `EstimateCountModeFloor()`（零调用点）**；`:184` **`kVectorRepeatBytes=256`**；`:221-249` `EffectiveVectorRepeat`；`:251-254` `RoundPositiveCycles`；`:256-269` **profile 版计费式 + `IsPipeQueueEmpty` 门控**；`:271-272` 910B1 整数标定注释；`:339-345` `EstimateVconvCycles` | `f38e75a9867f2ca80bb729f665faab66` | §1.1 §2.1 §5.1 §6.3 |
| `…/a2a3/cce_costmodel/cce_costmodel_sync.hpp` | `:27-45` `pto_costmodel_pipe_barrier`：`constexpr uint64_t kVectorDrainCycles = 16;` + `drainsVector` 条件 + `:40-42` 910B1 注释；`:106-111` `set_flag`；`:170-176` `wait_flag`（均 `EstimateConstCycles()`） | `89be8143c4eaf51eae5db99152418931` | §1.1 §5.3 §5.4 |
| `…/a2a3/cce_costmodel/cce_costmodel_vector_compute.hpp` | `:158` "coarse uncalibrated estimate"；`:273` VMS4V2 faults 910B1；`:305` VMLA 注释；`:365-378` `vrsqrt` + **`:371-373` "completion fit from dedicated hardware calibration"**；`:382-383` **"repeat-1 completion cycles of 12 for GE (startup 10 + slope 2)"** | `75368bf7d3c268b4d123755fe3c81045` | §1.1 §5.1 |
| `…/a2a3/cce_costmodel/gen_cce_cycle_profiles_header.py` | 全文 205 行；`EXPECTED_HEADER`；`PROFILE_TYPES`；`_check_output` 新鲜度检查 | `71553e6a3992635f7da10600b6ab4325` | §1.1 |
| `…/a2a3/formula_costmodel/formula_backend_compute.hpp` | `:37-43` `RoundToCycles`；**`:92-107` 精确三键匹配（无插值）**；`:121` `slope*rows*cols + bias` | `c5179076058bb31a4d5719e84c6aa3d7` | §1.2 §2.3 §3.1 |
| `…/a2a3/formula_costmodel/gen_formula_params_header.py` | 全文 140 行；输出 `namespace pto::mocker::fit`；`struct FormulaParamEntry`；`kFormulaAnyCols = 0` | `0daf81c62d8145704b7531c287c658a7` | §1.2 |
| `include/pto/costmodel/lightweight_costmodel.hpp` | `:155-160` `(rows, cols)` 来源；`:379-388` **`WarnAndFallbackToZero`**；`:400-433` opcode 分派（**无 `TAXPY`**）；`:446-448` `TryEstimateMadCycles`；`:597-608` 入口 | `8dcca36592823fc5375f6f9ff06e99d0` | §1.2 §2.3 §3.1 |
| `include/pto/costmodel/hybrid_costmodel.hpp` | `:19-26` `ModelKind`；`:53-59` `CountCceCalls`；**`:61-91 EstimateColumnReduce`（`:67` `kCompletionBoundaryCycles=16`；`:69-73` "sequential overload, not the binary-tree overload"；`:82-89` **"16 vs A3 12，折 4 拍"**）**；`:113-124` `EstimateFmod` 常数；`:753-776` `EstimateTinyFp16UnaryFloor`；`:779-796` `EstimateAxpyTargetPipe`；`:1478-1595` 分派级联 | `ecc7b05ce30b29545d75775a4148a5d7` | §1.3 §4 |
| `include/pto/costmodel/pto_instr.hpp` | **`:219-247` 仲裁：`measured_cycles = GetLastPtoInstrCycles()`；`hybridEstimate` 非空时 `estimated_cycles = 0`；`useEstimatedCycles = hybridEstimate \|\| cycles==0 \|\| …`** | `a46dd05536a98f3680bab20529459110` | §1.2 §1.3 |
| `include/pto/costmodel/perf_sim/costmodel_provider.hpp` | `:32-40` 兜底常数（`kDefaultLatencyBase=2`、`kDefaultElemsPerUnit=32`）；`:117-151` `EstimateLightweightCycles`；`:155-179` `FallbackCycles`；`:183-190` `EstimateInstrCycles` | `382a4c2667fe879fa0e67c24d232eca3` | §1.2 §3.1 §6.1 |
| `include/pto/costmodel/trace.hpp` | `:57-65` `TraceState`（`:63` "Vector ALU ops pay a one-time dispatch floor while this is active"、`:64` `vector_count_mode`）；`:142/:144` `IsVectorCountMode/SetVectorCountMode` | `135c1d64fc456ddd3003085e5adfd574` | §2.1 §6.3 |
| `include/pto/costmodel/arch_config.hpp` | **`:21` `kMainFrequencyHz = 1.85e9L`**；`:91-114` `kA2A3ArchConfig` | `84888ae9929e5bd32402fb2331a8f57d` | §8.8 |
| `_ptoisatmpx/docs/costmodel-backends.md` | `:7-16` 两后端（`stub` / `fit` "formula-based latency prediction"）；`:38-44` `st_fit`/`time_predict`；`:55-64` `st`/`tadd` + "generated header is a build artifact and is not committed" | `3ca6ea1034858fd1ae74616a565e9489` | §1.1 §1.2 §4 |
| `_ptoisatmpx/AGENTS.md` | 上游有 `tests/cpu/st/testcase/`、`tests/npu/`、`tests/script/`；`pto_costmodel_sim_st(tadd)` CMake 宏 | `fda073e291b8a2ae47fbad1817400770` | §4 |
| `_ptoisaprobe/probe_a.cpp` | 全文 137 行；`repeat=1` 的 `vadd`；N=0…128 → `0/8/10/14/22/38/70/102/132/134/262`；`[3]` `pipe_barrier` 二值 0/16 | `045b05ec4cfcf50bd25c4dffe71459a0` | §5.4 |
| `_ptoisaprobe/probe_b.cpp` | 全文 143 行；**`RunCell(n, 16, 2, 2, …)` / `r.estimated_cycles = cycles`** ⇒ 16 拍/条是手喂假设 | `42aa327ee3fcbdc2536c3b745724095d` | §8.10 |
| `_repeat_probe/dist/repdist_200.json` | `{op:{count:calls}}`：`Axpy{200:171073}`、`Muls{200:74014}`、`Adds{8:400,16:1440}`、`Mul{200:200}`、`ReduceSum{200:200}`、`Duplicate{…,40000:1}`、`TransDataTo5HD{128:338}`；合计 **248 062** | `3477c165139b35b40ef660817c4b01dc` | §2.1 §6 §8.7 |
| `_repeat_probe/dist/runs.json` | 3 次运行（n = 100/160/192）的 `est.vecOps` = **37 233 / 162 444 / 229 623** | `90cb1ccb7b684328622b35c81c02cae7` | §8.7 |
| `_repeat_probe/instrument.py`、`drive_rep.py` | `HsVec(count)` → `HsVecOp(op,count)` 改写（33 个调用点）；编译 `var_base` | 见文件自身（本轮未改） | §8.7 |
| `_repeat_dist.py` | `:41` `CYCLES_PER_UNIT = 1800.0`；`:45-71` op→profile 映射；`:79-88` `FORMULA` 常数；`:105-107` `repeats_of`；`:190-213` **`formula_cycles`（按条摊 bias，cols = 原始 count）**；`:247` 注释 "fp32: startup + slope x repeat" | `8dbf13594f16c5282bad6f1c2c2e3de3` | §8.6 §8.8 |
| `W571y_REPEAT_DISTRIBUTION.md` | 上游报告；§0 判决；§6.3 item 4 "repeat=1 全价 20.00 拍"；§9 两表摘要 | `fc09b962d4e35115f1997d26fbdea53b` | §0 §8.6 |
| `W571y_OFFICIAL_COSTMODEL_RECALC.md` | `:18-31` §0 判决（`2 346 123`、10.43%、9.61×）；`:51-56` streamStart 原文引用；`:238-250` §3.1 **正确 gating 口径**；`:252-280` §3.2 累加表；`:282-292` §3.3 `R = 45 272` 反解；`:395-430` §6 `cols=200` 插值敏感性 | `601a5ca05378a765210008334f2da15d` | §6.1 §8.6 §8.7 |
| `W571y_SIM_WAIT_TIME_FEASIBILITY.md` | `:404` 那个"约 500×"的原句（16 拍记账层 vs 1006 拍时间线层） | `a700aec49941326c7e24f32c635f0854` | §8.10 |
| `_ptoisatmpx/include/pto/costmodel/a5/formula_costmodel/formula_params.csv` | 818 行；schema 含 `shape_path,vf_impl_kind,tail_kind,formula_kind,param0..3`；`TADD,fp16,none,1D,NO_POST_UPDATE,full,,linear,1.2469671,55.073657,0,0`（斜率 ~1.25/块、偏置 ~55，与 A2A3 fit 表同族） | `965c7e591e0db9f79a25a1a56eb715e2` | §1.2 |

> 上表所有 md5 均为**完整 32 位**值，由 `py -3 _two_tables.py --md5` 现场计算；用它可以把本节每个数字锚定到具体文件版本。`_repeat_probe/instrument.py`、`drive_rep.py` 本轮未改动、未参与复算，故不给 md5。

---

## 附：复算方式

```powershell
cd D:\cann2026\ref\research
py -3 _two_tables.py            # 全部 9 节
py -3 _two_tables.py --md5      # 只打印文件指纹（25 个输入文件的完整 md5 + 行数 + 字节数）
```

脚本对全部输入**只读**；所有输出都带 `[official]/[measured]/[derived]/[model]` 标签。核心复算点：

- `S1` 表 A 三种 gating 规则（N / G / GF）→ 复现 `5 309 925`，给出 `1 697 051`、`5 666 043`；
- `S2/S3` 表 B 官方查表语义 + `cols=200` 的三读法；`S3b` 三个总价（`19.15M` / `8.59M` / `1.97M`）；
- `S5` `probe_a` 11 点对两种规则的命中率（11/11 vs 3/11）；
- `S6` `2.07 / 20.00 / 42~43` 的出处算术；
- `S8` 每条读法隐含的天花板与 `4.15×` 需求的比较。
