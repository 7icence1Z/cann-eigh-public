# W571y·`n=15/16` 固定开销归因（`20.62` 的账本）与 `blockDim` 设计

> 对象：`D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp`（272 575 B，md5 `b86cd8ebb3b0f99c0c34ebd1340d87e1`，= 当前在榜 `12/12 Pass` 版，本轮已复验 md5 一致）
> 与 `op_host/linalg_eigh.cpp`（12 500 B，同目录）
> 时间单位：**全文只用「榜面原始时间单位」**，不出现 ms/µs/ns。
> 证据标签：`[实测]` = 本轮亲自跑出的读数（括注「榜面」= 榜单回传；「仿真」= PC hostsim）；`[推导]` = 由 `file:line` 或已实测数据推得；`[模型]` = 依赖拟合/假设；`[查不到]` = 本轮无法取得。
> **本轮未改 kernel、未提交、未写 `work\`。** 唯一写入 `D:\cann2026\ref\research\`（本文件 + `_ob571y\` 探针目录）。

---

## §0 七行摘要

1. **`20.62` 拆成 A=`≤9.12`（区间 `0.8~9.12`，中心 `4~6`）B=`≈0.1` C=`0`（只解释格间 3~6% 差，不进均值）D=`11.5~19.7`（残差，唯一大项）E=`0`；`blockDim` 推荐 `min(batch, num_cores_aiv/2)`，即 `n=15/16→1`、`n=50→3`、`n=64→4`、`n>64 不动`；预期把 `n=15/16` 从 `r≈1.65` 送到 `r=1.31~1.41`（均值约 `1.35`，**3/4 格达标 `r≤1.4`**）；判决 **做**（`+4.28`，全额地板口径）。**`r=1.2` 到不了，还差 `3.1~6.4`。`
2. **任务书的核心前提是错的，必须先纠正**：`n=15/16/50/64` **全部** `parOk = false` ⇒ `nSub = 1`，**不是** `nSub = 20`。`parOk` 的第一项是 `n2Ub`（`:6196`），而 `n2Ub` 要求 `n > kSmallUbMaxN = 64`（`:2780, :6135`）；四小格全走 `aLine`（`kSmallALineMaxN = 64`，`:3030`）⇒ `n2Ub` 恒假。**`n=64 (batch=4)` 也只有 4 个核干活，不是"20 核全部参与"。**
3. **因此"19 个核空转"的机理不是并行度不足，是分派方式**：`parOk=false` 时 `batchStart = blkIdx`、`batchStride = blkNum`（`:6201-6202`），每个 batch 元素分给一个核；`batch=1` ⇒ 只有 `blkIdx=0` 有活，`1..19` 号核循环体一次都不进。**能干活的上限核数恒等于 `min(batch, blockDim)`，与 `n` 无关。****`num_cores_aiv/2 = 20` 这个值从未按 batch 推导过**，它来自 `[W486g]` 的"40→20 单变量对照"（host `:126-135`）。
4. **A 的量级有两把互相打架的尺子，这是唯一的真风险**：官方 A2 Mix 口径空 kernel 地板 `p=20 → 11.84`、`p=1 → 2.72`（省 `9.12`）vs 第三方 910B4 **空 body** 斜率 `0.04/核`（`p=20` 仅约 `0.8`）。本仓 12 格价格模型截距 `6.0` 落在两者之间。**⇒ `blockDim` 的收益在 `+0.81`（兑现 25%）到 `+4.28`（兑现 100%）之间，全额兑现是个赌注。**
5. **B 和 E 可以判死**：`TPipe` 全仓只有一个活的实例（`:6214`，另一个 `:6031` 在 `#if kCubeProbe` 里，而 `kCubeProbe = 0`），且**已经在 `Process()` 里、在 batch 循环外，每次 launch 只构造一次**——"移出类"无处可移，`[W571y]` 那个 `−17%` 是把 A 重复记账。`n≤64` 时 host 直接把 workspace 申请成 `0`（host `:172`），kernel 走 `smUbFast`（`:6273`）**从不碰 workspace**，`wsB` 清零分支 `:6448` 的 `n>100` 闸门根本到不了 ⇒ **E 的"额外开销"= 0**。
6. **本轮拿不到板上新读数**：本机无 NPU（`npu-smi`/`msopprof`/`msprof` 全部不存在），且任务书禁止提交 ⇒ §1 给的是**上板协议**（`--warm-up ≥ 40`、`--launch-count 20`，默认 `5` 会读到升频斜坡、偏高约 `3.3×`）而不是读数。替代测量用 PC hostsim 的 `est` 计数器做了 `blocks ∈ {1,4,20}` 差分，**结论 `[实测]`：`est` 三档完全相同 ⇒ 19 个空转核的**计数型**工作量严格为 0**，剩下的只能是网格级 launch/收尾地板。
7. **下一个杠杆已经定位**：`r=1.4` 达标后，`r=1.2` 还要砍 `3.1~6.4`，只能从 D（单核工作量）出。`n≤16` 的 `M1DALineSolve` 每个 tridiag 扫程带 **2 次 `V_S` 同步**（`:3907-3908`、`:4022-4023`）并在 `ReduceSum` 后立刻 `GetValue` 走标量（`:3911`、`:4024`），`n=16` 共 14 个扫程 ⇒ 28 次流水线排空，这是 D 的头号嫌疑。

---

## §1 上板方法与实测

### 1.1 能不能上板：不能（本机口径）

| 检查项 | 结果 | 证据 |
|---|---|---|
| 本机 NPU / 驱动 | **无**。`npu-smi`、`ascend-dmi` 均不在 PATH | `[实测]` `Get-Command npu-smi,msprof,msopprof` 无返回 |
| `msopprof`（原 `msprof`） | **无** | 同上；全仓 `work\` 下只有 3 个文件提到 `msprof`，且都不是可执行的 profiling 驱动（`work\w609\_recalc_msp.py`、`work\w646\_errappend17.py`、`work\w646\_refappend.py`，均为日志后处理） `[实测]` |
| 远机上板脚本 | 存在但只是**模板**：`D:\cann2026\tools\templates\remote_run.sh`，功能是 `cmake` 编译门禁 + 打 `result.tar.gz`，**里面没有任何 `msopprof` 调用**、也没有交付通道 | `tools\templates\remote_run.sh:26-59` `[实测]` |
| 提交 | **任务书明令禁止**（"绝不提交"）⇒ 拿不到新的榜面 `result[].time` | 任务书 |

> **⇒ 本轮对"板"的结论是 `[查不到]`：没有任何一个 A–E 数字是在 910B 上本轮新测的。** 下面所有 `[实测]` 若不在括号里写「仿真」，就都是**转引**（`W571y_CELL_TIMES.md` 的榜面快照）或**源码事实**。

### 1.2 我实际做的替代测量（PC hostsim，`[实测]`「仿真」口径）

工装：把 `tools\hostsim\`（含 `kernel_operator.h` 的 `cnt[phase][field]` 计数器）复制到 `ref\research\_ob571y\shim\`，kernel 复制到 `_ob571y\var\`（md5 复验 `b86cd8ebb3b0f99c0c34ebd1340d87e1` 一致），驱动 `_ob571y\drive.py`。

计数器定义（`tools\hostsim\host_main.cpp:243-246`）：
`est = 2×vecOps + vecElems/64 + ubget + ubset + gmget + gmset`，
字段映射见 `W571y_PHASE_STATS_PROBE.md:595`（`ubget`=`LocalTensor::GetValue`…）。

**读数（`blocks` = 下发的 blockDim）：**

| `n` | `batch` | `blocks` | `est` | `vecOps` | `vecElems` | `ubget` | `ubset` | `gmget` | `gmset` | `syncall` |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 1 | 1 | **2126** | 756 | 30 248 | 68 | 74 | 0 | 0 | — |
| 15 | 1 | 4 | **2126** | 756 | 30 248 | 68 | 74 | 0 | 0 | **0** |
| 15 | 1 | 20 | **2126** | 756 | 30 248 | 68 | 74 | 0 | 0 | **0** |
| 16 | 1 | 1 | **2283** | 810 | 32 769 | 73 | 78 | 0 | 0 | — |
| 16 | 1 | 4 | **2283** | 810 | 32 769 | 73 | 78 | 0 | 0 | **0** |
| 16 | 1 | 20 | **2283** | 810 | 32 769 | 73 | 78 | 0 | 0 | **0** |
| 50 | 3 | 1 / 3 / 20 | **81 081**（三档同值） | 15 849 | 3 018 303 | 1029 | 1194 | 0 | 0 | **0** |
| 64 | 4 | 1 / 4 / 20 | **162 820**（三档同值） | 27 932 | 6 569 220 | 1764 | 2548 | 0 | 0 | **0** |

**三条硬结论（`[实测]`「仿真」）：**

1. **`blocks` 从 1 涨到 20，`est` 一个数都不动**（四个形状逐一验证）。`HsCntTotal` 是**跨线程求和**（`host_main.cpp:194-196` 对 `g_hsCtx[i]` 累加），即"19 个空转核贡献的计数型工作量 = 严格 0"。⇒ **空转核不读 GM、不碰 UB、不跑 vector**。
2. **`syncall = 0`**，且 `bridge3 = crossSet = crossWait = 0`（`host_main.cpp:221-227` 一行打印）。⇒ 四小格上**一次 `SyncAll` 都不执行**，这是 §3 安全性证明的实测支撑（静态侧见 §3.3）。
3. `gmget = gmset = 0` 在四小格上**全部为 0** ⇒ 印证 §2.E：`n≤64` 的 `aLine` 路径不付任何 GM 往返的**计数型**账（`GlobalTensor::GetValue/SetValue` 从未被调用；`DataCopyPad` 不计入这两个字段）。

**⚠️ 这个计数器不能用来换算绝对时间**：`est` 对 `n=64` 给出 `162 820`，按价格模型 `16.12/条` 会得到远超实际榜面 `198.89` 的值。**⇒ `est` 只在本轮被用作"同形状、异 blockDim"的差分量，绝不做绝对值外推。** 这一点写进 §7。

### 1.3 必须做的上板探针（本轮没做，交给下一棒）

**目标只有一个：把 §2.A 的区间 `0.8~9.12` 钉成一个数。** 这是 `blockDim` 收益的唯一不确定性来源（§3.4 显示收益从 `+0.81` 到 `+4.28`）。

**探针形态（最小可判）**：`AIV_ONLY` 空 body kernel（与在榜 kernel 同一次编译、同二进制），host 侧用**环境变量**读 `p` 再 `SetBlockDim(p)`，kernel 里只 `return`。

| 项 | 取值 | 理由 |
|---|---|---|
| `p` 档位 | `{1, 2, 3, 4, 6, 10, 20}` | 与官方地板曲线的 `{1,2,3,4,6,20}` 对齐，多一档 `10` 验线性段 |
| `--warm-up` | **`≥ 40`** | 硬约束：910B 到 `1.65 GHz` 需约 25 次 launch；默认 `5` 落在升频斜坡（第 6–10 次）⇒ 读数偏高约 `3.3×`（`W571y_LAUNCH_TAX_PROBE.md:65,134,329`；`W571_JUDGE_PROTOCOL.md:86` 标定：第 1–5 次 14 次高位、第 6–21 次中段、第 26 次起才稳） |
| `--launch-count` | **`20`** | 任务书硬约束；且 `msopprof op` 的重放语义不可靠，**更稳的是让被测 app 自己循环 `40+20` 次**，取 `OpBasicInfo.csv` 后 20 行的中位数（`W571y_LAUNCH_TAX_PROBE.md:591`） |
| 时钟 | 记 `1.65 GHz`（loaded）/ `0.8 GHz`（idle）两个状态；若读数落在 idle 频点（`≈2×`）整批作废 | 任务书 |
| 同址冲突控制 | 另跑一臂让每核读**不同**地址（`stride=p` / 按 `blkIdx` 分区） | `ST_KERNEL` "同地址访问冲突"是唯一"空 body 看不见、真身看得见"的机制（`W571y_LAUNCH_TAX_PROBE.md:318,539`） |
| 判据 | `F(20) − F(1)` 即 A 的真值。`> 9.12` ⇒ 我的模型偏保守；`< 1` ⇒ A 可判 0，`20.62` 几乎全归 D，`blockDim` 杠杆作废，全力打 D | — |

> **`msopprof` 已改名**：任务书给的这一条与仓内证据一致（官方手册转引 `user_guide_msopprof_user_guide.md:93`），`msprof` 这个名字在 `work\` 里已无任何活的可执行调用（§1.1）。

---

## §2 `A–E` 五项归因账

**总账**：`t(n=16) − tbest = 51.01 − 30.83 = 20.18`；四格 `20.18 / 21.70 / 18.87 / 18.20`，均值 **`19.74`**（`[实测]`「榜面」，本轮按任务书表逐格重算；与 `W571y_CELL_TIMES.md:299` 的 `20.62` 差 `0.9`，是两次榜面快照的批量漂移，不影响任何结论的方向）。

> 口径提醒：`W571y_CELL_TIMES.md:301` 自己写了「恒定加性只在 `n≤16` 成立」，`n=64` 是 `39.6/57.2` 就散了。本报告只在 `n≤16` 上使用加性模型，`n=50/64` 的加性常数沿用 `45.70/45.03`、`39.61/57.22`。

| # | 候选 | 下界 | 上界 | 中心 | 标签 |
|---|---|---|---|---|---|
| **A** | `blockDim 20→1` 的核数地板 | **`0.8`** | **`9.12`** | **`4~6`** | `[实测]`+`[推导]` |
| **B** | `TPipe`/`TBuf`/`InitBuffer` | `0` | `0.3` | **`0.1`** | `[推导]`+`[实测]`「仿真」 |
| **C** | `n=15` vs `n=16` 分支 | `0` | `0` | **`0`** | `[实测]` |
| **D** | 单核指令数（残差） | `11.5` | `19.7` | **`15.9`** | `[推导]` |
| **E** | GM 往返 / workspace 清零 | **`0`** | `0` | **`0`** | `[实测]`（源码闸门） |

### 2.A 核数地板：`19` 个空转核到底付了什么账

**先把"空转核干了什么"逐语句列清**（`:6107` 入口 → `:6261` 循环判定之间，**无条件执行**且 `blkIdx ≥ batch` 的核也会走的全部语句）：

| 段 | `file:line` | 内容 | 是否无条件 |
|---|---|---|---|
| AIC 早退 | `:6107-6117` | `ASCEND_IS_AIC` 判定 + `return` | AIC 侧无条件早退；AIV 侧跳过 |
| tiling 取值 | `:6119-6125` | 一次引用绑定（`:6119`）+ 6 个字段（`n/stride/batch/uplo/maxSweeps/tol`，`:6120-6125`）读**类成员 `td_`**（`:6068` 已整份拷入），**不是 GM** | ✅ |
| 核号 | `:6127-6128` | `GetBlockIdx()` / `GetBlockNum()` | ✅ |
| 三形态布尔 | `:6130-6136` | `aLine` / `smUb` / `n2Ub` | ✅ |
| 尺寸算式 | `:6138-6167` | 约 15 个 `int64` 表达式（`m1Floats/aUbFloats/qUbFloats/iFloats/kBW/kcS50/qbFloats/szFloats/svFloats/secPlane/secWant/secBaseB/secAddB/secRoomB/secFits/secFloats`） | ✅ |
| UB 溢出闸门 | `:6171-6173` | 一次求和比较 + `return` | ✅ |
| `n>256` 闸门 | `:6175-6178` | 比较 + `return` | ✅ |
| 分派五元组 | `:6196-6202` | `parOk` / `nSub` / `sub` / `batchStart` / `batchStride` | ✅ |
| **`TPipe` 构造** | **`:6214`** | `TPipe pipe;` | ✅ **每核一次** |
| **10 次 `InitBuffer`** | **`:6216-6225`** | `tA tQ tw tM1 tI tQb tSz tSv tSec tSm` | ✅ **每核 10 次** |
| 句柄取用 | `:6226-6236` | 9 个 `TBuf::Get<>`（`tSm` 调两次：`float`/`uint32_t`）+ 1 个三元指针选择（`gsec`，`:6233`） | ✅ |
| 三条自检闸门 | `:6238-6249` | `smUb`/`aLine`/`n2Ub` 的 `GetSize` 比较 + `return`（四小格全 false） | ✅ 比较执行、`return` 不触发 |
| event 常量 | `:6251-6254` | 4 个 `event_t` | ✅ |
| 循环初始化 + 判定 | `:6256-6261` | `firstIter = true`；`for (b = blkIdx; b < batch; b += blkNum)` | ✅ **判定在此，`blkIdx ≥ batch` 时直接退出** |

**⇒ 空转核的全部工作量 ≈ 60 余条标量语句 + 10 次 `InitBuffer` + 10 次 `Get<>`，然后退出。零 UB 矢量操作、零 GM 访问（§1.2 第 1、3 条实测）。**

**⇒ 那么 `19` 个核的钱花在哪？** 不在这些语句里，在**网格级 launch/收尾**：每核取址/TLB miss、变量资源初始化、20 个核全部 `return` 之后才完成的中断/收尾。这就是官方空 kernel 地板随 `p` 增长的物理内容（`W571y_LAUNCH_TAX_PROBE.md:301-318` 的"四源"）。

**两把尺子（本轮无法裁决，必须上板）：**

| 尺子 | `F(20)` | `F(1)` | `A = F(20)−F(1)` | 出处 | 性质 |
|---|---|---|---|---|---|
| 官方 A2 **Mix** 口径空 kernel 地板曲线 | **`11.84`** | **`2.72`** | **`9.12`** | `W571_N256_MASTER_SYNTHESIS.md:4620-4623` 转引；`W571y_CELL_TIMES.md:307` | `[文档]`，且是 **Mix**（含 Cube 核启动）口径，**不是**我们的 `AIV_ONLY` |
| 第三方 910B4 **空 body** | 约 `0.8`（斜率 `0.04/核`，`2 核 → 40 核` 实测 `0.67 → 2.25`） | — | **约 `0.8`** | `W571y_LAUNCH_TAX_PROBE.md:299,685` 转引 `hpc101:319` | `[文档]`，但 `--warm-up=10` 偏低，只能当**上限** |
| 本仓 12 格价格模型**截距** | — | — | **`6.0`**（常数项，`±2.6%` 拟合） | `W571_JUDGE_PROTOCOL.md:86`、`W571y_SMALLN.md:78` | `[实测+模型]`，是"我们 kernel 的 device 侧固定开销 + 平台固定开销**之和**"，**不含**随 `p` 的部分 |

**⇒ `A` 的账面取值：`[推导]` 中心 `4~6`（用截距 `6.0` 做锚，认为它大部分是每次 launch 的常数量，随 `p` 的增量在区间内），上界 `9.12`（任务书口径），下界 `0.8`（若 AIV_ONLY 的空 body 真那么便宜）。**

> **⚠️ 这一项必须写进赌注**：`W571y_LAUNCH_TAX_PROBE.md:155` 的结论本来是"`blockDim=40` 的逐次固定开销真实上界 ≈ `6`（本仓口径）/ `2.25`（第三方）/ `20`（官方 Mix）"，**三个先验彼此差 3~9 倍**。任何把 `A` 当成 `9.12` 的预算都是在挑最有利的那把尺子。

### 2.B `TPipe` / `TBuf` / `InitBuffer` 的固定账

- **`InitBuffer` 全部无条件**：`:6216-6225` 十行，在 `:6171` 的 UB 溢出闸门之后、`:6238` 的三条 `GetSize` 自检之前，**没有任何 `if` 包着**，且**每个核都执行**（含 19 个空转核）。`[实测]`（源码）
- **`TPipe` 只有两个实例，一个死的**：`:6031` 在 `namespace eigh_cube_s0` 内、被 `#if kCubeProbe` 包住（`:6055-6056`），而 host `:8-10` `#define kCubeProbe 0` ⇒ **不参与编译**。活的只有 `:6214`。
| `InitBuffer` 次数 = **10**，`TBuf` 声明 10 个（`:6215`），`Get<>` 9 次（`:6226-6236`；其中 `tSm` 取了两次：`float` 在 `:6234`、`uint32_t` 在 `:6236`），另有 1 个三元指针选择（`:6233`）。
- **成本量级**：`:6171` 的闸门已经把 `(aUbFloats+…+smFloats)×4 + iFloats×4` 校到 `≤ EIGH_UB_USABLE`，`InitBuffer` 在运行时就是**把编译期算好的偏移写进几个寄存器**；`[实测]`「仿真」显示空转核的 `est = 0`、`UB 累计占用` 在 `blocks>1` 时读作 `0`（线程局部量），说明它不产生任何被计数的内存/矢量操作。
- **⇒ `B ≈ 0.1`（`[推导]`），上界 `0.3`，占总账 `≤1.5%`。**

### 2.C `n=15` 与 `n=16` 走不同分支吗？——**是，但只有两行，且与"B1-fix"无关**

先钉死参数（`[推导]`，全部是纯函数）：

| 量 | `n=15` | `n=16` | 定义 |
|---|---|---|---|
| `pad = M1DSmPad(n)` | **16** | **16** | `((n+7)/8)*8`，`:2783` |
| `vst = M1DALineRows(n)` | **16** | **16** | `((n+15)/16)*16`，`:3035` |
| `pad == n` ? | ✗ | ✓ | — |
| `leadFold = k621Lead && n≤16` | ✓ | ✓ | `:3834`，`k621Lead=true`，`:3025` |
| `if (n <= 16)` 主路（`:3894`、`:3928`） | ✓ | ✓ | 两者**同一条**代码路径 |
| `M1DS0VecMirror(16,n,16)` | ✓（`n≥9`） | ✓ | `:3101` |

**实际分歧只有两行：**

1. **`:3865` `if (pad == n && vst == pad) Vp = Q;`** ⇒ **只有 `n=16` 把 `Vp` 别名到 `Q`**；`n=15` 因 `pad(16) != n(15)` 保留独立缓冲，`M1DALineVpUse(15) = M1DALineVpFloats(15) = 16×16 = 256` 个 `float`（`:3042-3046`、`:3037-3040`），`M1DALineVpUse(16) = 0`。
2. **`:3889` `if (!M1DS0VecMirror(pad,n,vst) || pad != n) Duplicate(Sm[tA], 0.0f, nP);`**
   - `n=16`：`!true || false` = **false ⇒ 跳过**清零；
   - `n=15`：`!true || true` = **true ⇒ 执行** `Duplicate`，`nP = n×pad = 240` 个元素。

**⇒ 结论：`n=15` 多付一次 `240` 元素 `Duplicate` + 一份独立 `Vp` 缓冲的拷贝；`n=16` 省掉这两项但多扫一个 tridiag 格（`for (k=0; k+2<n; ++k)` 是 `13` vs `14` 次，`:3902`）。**

`[实测]`「仿真」的量化：`vecElems` `30 248 (n=15)` vs `32 769 (n=16)` = **`+8.3%`**；`[实测]`「榜面」的超额 `18.20~18.87` vs `20.18~21.70` = `+8~19%`。**方向与量级一致。**

> **⚠️ 纠正任务书引用**：`W571y_SIZE_BUG_SWEEP.md:1096` 的 `B1` 讨论的是 `pad == n ≠ vst`（`n ∈ {24,40,56}`）那类"`8` 的倍数但非 `16`"的尺寸，**`n=15` 并不落在那一类**（`n=15` 是 `pad≠n` 且 `vst=16`）。本 kernel 里 `n=15` 与 `n=16` **没有**"B1-fix 快分支"之分，上面两行是全部差异。**C 对 `20.62` 均值的贡献是 `0`**，它只解释 4 格之间的 `3~6%` 离散。

### 2.D 单核指令数（残差，唯一大项）

`n=16` 的活核走完的代码路径（`[推导]`，逐段核对）：

```
:6273  if (smUbFast)            ← n≤50 恒真（:6133：n<=50 || smUb || aLine）
:6276  M1DALineSolve(Sm,SmU,Q,W,gA,gV,n,uplo)      ← 全部活都在这里
  :3824  pad=16, :3832 vst=16, :3834 leadFold=true
  :3865  Vp = Q                    （n=16 专有别名）
  :3889  条件清零                  （n=16 跳过）
  :3892  M1DS0FillUb               （读 A 的下三角/上三角）
  :3894  M1DRowBatchInit
  :3902  for k in 0..n-3  ⇒ 14 次扫程，每次含：
           Mul → Duplicate → ReduceSum → SetFlag/WaitFlag(V_S)  ← 排空 1
           GetValue ×1 (dk) → GetValue ×1 (x0) → SqrtScalar
           Duplicate → SetValue → SetFlag/WaitFlag(S_V)         ← 反向排空
           [n≤16 支] Muls → Duplicate → Gather → MulAddDst×⌈cnt/mr⌉ → Add 归约 → Duplicate
           Mul → ReduceSum → SetFlag/WaitFlag(V_S)              ← 排空 2
           GetValue ×1 → Muls → Axpy → M1DRowUpd ×2
  :4036  GetValue ×3（dS/eS 收尾，纯标量）
  :4045  n >= kSturmMinN(=49, :3643) ? Sturm : M1DSmallQL   ← n=16 走 :4048 的 QL 支
  ~:4050 逐特征值 invit/RR/符号/residual（16 个特征值）
:6358  DataCopyPad(gW, W, n*4)     ← 唯一的一次小 GM 写
:6362  if (!aLine) {…}             ← n≤64 时 aLine=true ⇒ 整段跳过（含 V 的符号归一与写回）
```

**量化锚点：**

| 量 | `n=16` | `n=15` | 出处 |
|---|---|---|---|
| `est`（仿真计数） | 2 283 | 2 126 | `[实测]`「仿真」§1.2 |
| `vecOps` | 810 | 756 | 同上 |
| `vecElems` | 32 769 | 30 248 | 同上 |
| 价格模型隐含"条数" `=(t−6.0)/16.12` | **≈2 792** | **≈2 641** | `[推导]`，用 `W571_JUDGE_PROTOCOL.md:86` 的截距 |
| tridiag 扫程数 | 14 | 13 | `:3902` |
| **每次扫程的流水线排空** | **≥2** | **≥2** | `:3907-3908`、`:4022-4023` |

**⇒ `D = 20.62 − A − B − E ≈ 15.9`（区间 `11.5~19.7`）`[推导]`。**

**D 的物理内容（不是"指令太多"，是"标量-矢量乒乓"）**：每个扫程 `ReduceSum → GetValue` 逼迫一次 `V_S` 全排空，`SetValue` 再逼一次反向 `S_V`，14 个扫程 = 28 次排空，之后 16 个特征值的 QL/invit 又各自带同步。这条路径**没有一条 vector 指令能连续发射**。**⇒ D 的可动空间不在"减少指令条数"，在"把标量拉回批次化"**（§6 行动序第 2 项）。

### 2.E GM 往返 / workspace 清零

**`E` 的"额外开销"严格为 `0`，这条可以判死（`[实测]`，源码闸门 + 仿真计数双证）：**

1. **host 根本不申请 workspace**：`kind == 0` 分支（`n≤64`）走 host `:158-173`，`tiling->wsPadBytes = 0;`（`:168`）且 `currentWorkspace[0] = 0;`（`:172`，`kCubeProbe=0`）。
2. **kernel 根本不进 GM 分支**：`:6273 if (smUbFast)` 对四小格恒真（`:6133`）⇒ `:6381` 的 `else`（含 `wsB`、`gmQ`、`redGm`、`TfCtx tGm`）**一次都不执行**。
3. **`wsB` 清零分支被 `n>100` 挡住**：`:6447-6449 if (n > 100) { for z in 0..n*n: tf_set(tGm, ZB+z, 0) }` —— `n=15/16` 到不了。**⇒ 任务书问"`n=16` 时 `wsB` 清了多少 byte、`tQb` 多少"，答案是 `wsB` 清 `0` byte（代码不可达）；`tQb` 的 `InitBuffer` 在 `n≤64` 时尺寸是 `qbFloats = 8`（`:6149-6150`，`smUb||n2Ub||aLine ? 8 : …`）⇒ `32 B`，且它只是一个 UB 分区声明，不清零。**
4. **仿真实测**：四小格 `gmget = gmset = 0`（§1.2），`GlobalTensor::GetValue/SetValue` 从未触发。

**不可压缩的那部分 GM 流量（不算开销，是算法必需）**：读 `A` 的一个三角（`M1DS0FillUb`，`:3892`）、写 `W` 的 `n` 个 `float`（`:6358`）、写 `V` 的 `n×n`（在 `M1DALineSolve` 内部完成，因为 `:6362 if (!aLine)` 把外层的 V 写回跳过了）。`n=16` 约 `16×16×4 + 16×4 ≈` 一页级，和 `20.62` 不在一个量级。

---

## §3 `blockDim` 设计

### 3.1 现状：`20` 是怎么来的

```cpp
// op_host/linalg_eigh.cpp:136-145
#if defined(EIGH_N200_BLOCKDIM20)
        const bool parWide = false;
#else
        const bool parWide = (tiling->n > 64 && tiling->n <= 200);
#endif
        context->SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv)
                                     : static_cast<uint32_t>(num_cores_aiv / 2));
        if (parWide) {
            context->SetScheduleMode(1);   // ★P2★
        }
```

- `num_cores_aiv = platform.GetCoreNumAiv()`（host `:28`）。
- **`n ≤ 64` ⇒ `parWide = false` ⇒ `blockDim = num_cores_aiv / 2`。** 若 `GetCoreNumAiv() = 40`（A2 的 AIV 数），则 **`blockDim = 20`**，与榜面实测的 `blkNum = 20` 吻合。
- **这个 `20` 与 `n`、与 `batch` 都无关**，它来自 `[W486g]` 的单变量对照注释（host `:126-135`："`SetBlockDim 40 -> 20`，其余一字不动…`batch = 1` 时只有 block 0 真的干活"）。**注释自己已经承认了"只有 block 0 干活"，但动作只是把 40 砍到 20，没有砍到 1。**
- `tiling->numBlocks = num_cores_aiv`（host `:64`）是**死字段**：全 kernel 无任何 `numBlocks` 引用（`[实测]`，grep `numBlocks` 零命中）⇒ 它与 `SetBlockDim` 不一致**无害**，改 `blockDim` 不需要动它。

### 3.2 真正决定"几个核能干活"的公式

```cpp
// op_kernel/linalg_eigh.cpp:6196-6202
    const bool parOk = n2Ub && (batch >= 1) && (blkNum >= batch) &&
                       ((blkNum % batch) == 0) && ((blkNum / batch) >= 2);
    const int64_t nSub        = parOk ? (blkNum / batch) : 1;
    const int64_t sub         = parOk ? (blkIdx / batch) : 0;
    const int64_t batchStart  = parOk ? (blkIdx % batch) : blkIdx;
    const int64_t batchStride = parOk ? batch : blkNum;
```

```cpp
// op_kernel/linalg_eigh.cpp:6261
    for (int64_t b = batchStart; b < batch; b += batchStride) {
```

**`n2Ub` 的判据（`:6135-6136`）**：`kN200Ub && (n > kSmallUbMaxN) && (n <= kN200UbMaxN) && (M1DSmPad(n) == n)`，其中 `kSmallUbMaxN = 64`（`:2780`）、`kN200UbMaxN = 200`（`:4405`）。
**⇒ `n ≤ 64` 时 `n2Ub` 恒为 `false`**（因为 `n > 64` 这一项不成立）**⇒ `parOk` 恒为 `false`**（`parOk` 第一项就是 `n2Ub`）。

| 格 | `n` | `batch` | `n2Ub` | `parOk` | `nSub` | 干活核（`blkIdx`） | 干活核数 | 空转核数 |
|---|---|---|---|---|---|---|---|---|
| `c1/c7` | 16 | 1 | ✗ | **✗** | **1** | `{0}` | **1** | **19** |
| `c4/c10` | 15 | 1 | ✗ | **✗** | **1** | `{0}` | **1** | **19** |
| `c5/c11` | 50 | 3 | ✗ | **✗** | **1** | `{0,1,2}` | **3** | **17** |
| `c8` | 64 | 4 | ✗ | **✗** | **1** | `{0,1,2,3}` | **4** | **16** |
| `c2` | 64 | 4 | ✗ | **✗** | **1** | `{0,1,2,3}` | **4** | **16** |
| `c6/c12` | 200 | 3 | ✓ | **✓** | `40/3`→不整除…见下 | — | — | — |
| `c3/c9` | 256 | 4 | ✗ | **✗** | **1** | `{0..3}` | 4 | 16 |

> **`n=200` 单独看**：`parWide = true` ⇒ `blockDim = 40`，`n2Ub = true`（`n≤200`、`M1DSmPad(200)=200`），`blkNum=40`、`batch=3` ⇒ `40 % 3 = 1 ≠ 0` ⇒ **`parOk = false`** ⇒ `nSub=1`、`batchStart=blkIdx`、`batchStride=40` ⇒ 只有 `blkIdx ∈ {0,1,2}` 干活，**37 个核空转**。这与 `W571y_LAUNCH_TAX_PROBE.md:200` 的结论一致（"对 `n=200/batch=3` 这种 `batch < blkNum` 的情形，后 37 个核什么都不做"）。
> **`n=256`**：`n > kN200UbMaxN(200)` ⇒ `n2Ub=false` ⇒ `parOk=false`，走 `:6381` 的 GM 分支，`nSub=1`，4 核干活。**⇒ 全 12 格里没有任何一格真正用到"矩阵内多核并行"，`nSub > 1` 在本榜面 12 格上一次都没发生。**

**⇒ 干活核数 = `min(batch, blockDim)`。** 证明：循环 `b = batchStart; b < batch; b += batchStride`；`parOk=false` 时 `batchStart = blkIdx`、`batchStride = blkNum`。当 `blkIdx < batch` 时至少执行一次（`b = blkIdx`）；当 `blkIdx ≥ batch` 时 `batchStart ≥ batch` ⇒ 0 次；`blkIdx < blockDim`，故干活核数 = `min(batch, blockDim)`。**与 `n` 完全无关。** `[推导]`

### 3.3 推荐公式与逐格值

```
             ┌ min(batch, num_cores_aiv/2)       , 若 n ≤ 64      （AIV_ONLY、零屏障、零 workspace）
blockDim  =  ┤ num_cores_aiv  + SetScheduleMode(1) , 若 64 < n ≤ 200（parWide，现状，不动）
             └ num_cores_aiv/2                    , 若 n > 200     （现状，不动）
```

| 格 | `n` | `batch` | 现值 | **推荐** | 地板 `F(p)` | 省 `Δ` |
|---|---|---|---|---|---|---|
| `c1`,`c7` | 16 | 1 | 20 | **1** | `2.72` | **`9.12`** |
| `c4`,`c10` | 15 | 1 | 20 | **1** | `2.72` | **`9.12`** |
| `c5`,`c11` | 50 | 3 | 20 | **3** | `5.96` | **`5.88`** |
| `c8`,`c2` | 64 | 4 | 20 | **4** | `7.42` | **`4.42`** |
| `c6`,`c12` | 200 | 3 | 40 | **40（不动）** | `20.2` | `0` |
| `c3`,`c9` | 256 | 4 | 20 | **20（不动）** | `11.84` | `0` |

**为什么现在的 `20` 是错的（一句话）**：`20` 是"`40` 砍一半"的经验值（host `:126-135`），而**能活干的核数由 `min(batch, blockDim)` 决定**，本榜面 `batch ∈ {1,3,4}` ⇒ `20` 恒定超额 `16~19` 个核；`batch ≥ 20` 才轮得到 `20` 顶用，而本问题 `batch` 最大 `4`。

### 3.4 安全性逐条核（这是"能不能改"的全部内容）

| # | 风险 | 核查 | 结论 |
|---|---|---|---|
| **S1** | `SyncAll` 子集 launch 永久挂死（`P1`） | 全 kernel `AscendC::SyncAll()` **只出现在一处**：`:2696`，即 `EighParSync()` 的函数体。**全部 12 个调用点都被 `if (nSub > 1)` 包住**：`:5225, :5252, :5260, :5270, :5285, :5927, :5937, :5939, :6465, :6507`（`:6506` 还多一层 `parOk && !n2Ub`）。四小格 `nSub = 1` ⇒ **一次都不执行**。 | ✅ **安全**。且 `[实测]`「仿真」`blocks ∈ {1,4,20}` 三档 `syncall=0`、`barrier3=0`、`crossSet=crossWait=0`，逐档验证 |
| **S2** | `blkIdx`/`batchStart`/`batchStride` 语义 | `:6201-6202`：`parOk=false` 时 `batchStart=blkIdx`、`batchStride=blkNum`。`blockDim=1` ⇒ `blkIdx≡0`、`blkNum=1` ⇒ 循环 `b=0; b<batch; b+=1`，**`batch=1` 时恰好 1 次，与现在 `blkIdx=0` 的那次逐位相同** | ✅ **逐位一致** |
| **S3** | `wsB` 的 `b % blkNum`（`:6385`） | 只在 `:6381` 的 `else`（GM 分支）里；四小格 `smUbFast=true`（`:6133`）⇒ 不可达。`n=256` 会走，但 S6 不动它 | ✅ 不可达 |
| **S4** | `:6187 if (n > 50 && … blkIdx >= blkNum) return;` | 在 `#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1` 里（`:6183-6190`）⇒ **仅 PC 仿真**；板上不编译 | ✅ 无影响（仿真态 `blkIdx < blkNum` 恒真，本来就进不去） |
| **S5** | `tiling->numBlocks`（host `:64` = `40`）与 `SetBlockDim` 不一致 | kernel **零引用** `numBlocks`（grep 零命中），只用 `GetBlockNum()`（`:6128`） | ✅ 死字段，不必同步改 |
| **S6** | `n=200` / `n=256` 被误伤 | 公式显式排除 `n>64`。`n=200` 有真 `SyncAll`（`parOk` 虽 false，但 `M1DSolve2Gm` 内部 `nSub==1` 闸门在 `:5912-5915`、`:6452` 走另一条）+ `SetScheduleMode(1)`，**绝不能在 `n=200` 上减核** | ✅ 已排除 |
| **S7** | `KERNEL_TASK_TYPE` 与减核冲突 | `:6086` `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`（`kCubeProbe=0` ⇒ `:6092` 的 MIX 声明不编译）。`AIV_ONLY` 零屏障下单核 launch 合法（`W571y_LAUNCH_TAX_PROBE.md:452`："子集 launch 的安全性只在'零屏障'时成立"） | ✅ 合法 |
| **S8** | 交叉核 `CrossCoreSetFlag`（`:6046`） | 在 `CsAic` 里，`#if kCubeProbe` 包住（`:6029-6055`、`:6091-6093`），`kCubeProbe=0` | ✅ 不编译 |
| **S9** | host 侧 `batch` 计算 | `:55-63`：`batch` = 前 `dimNum-2` 维乘积，`n = 最后一维`。与 kernel 的 `tilingData.batch`（`:6122`）同源 | ✅ 一致 |

**⇒ 四小格上把 `blockDim` 降到 `min(batch, 20)` 是零语义改动。**

### 3.5 预期 `t` / `r` / 总分增益（加性模型）

**模型**：`t_new = t_old − (F(20) − F(p_new))`，即"地板全额兑现、单核工作一字不动"。**适用边界**：`n ≤ 16` 时 `t−tbest` 实测是加性常数（`W571y_CELL_TIMES.md:291-301`），模型成立；`n=50` 的加性常数 `45.70/45.03`、`n=64` 的 `39.61/57.22` 也仍是常数（虽散布更大），沿用。**模型不覆盖**任何单核工作量的变化——所以它算的是 `blockDim` 的**上界收益**。

`[模型]` 逐格（`r=t/tbest`，`cs(r)=100/(1+ln r/ln 1.5)`，总分 = `Σcs/12`）：

| 格 | `n` | `p` | `t_old` | `t_new` | `r_old` | **`r_new`** | `cs_old` | `cs_new` | `Δcs` |
|---|---|---|---|---|---|---|---|---|---|
| `c1` | 16 | 1 | 51.01 | **41.89** | 1.6546 | **1.3587** | 44.61 | 56.95 | +12.34 |
| `c7` | 16 | 1 | 52.41 | **43.29** | 1.7066 | **1.4096** | 43.14 | 54.15 | +11.01 |
| `c4` | 15 | 1 | 48.57 | **39.45** | 1.6354 | **1.3283** | 45.19 | 58.82 | +13.63 |
| `c10` | 15 | 1 | 47.94 | **38.82** | 1.6120 | **1.3053** | 45.92 | 60.35 | +14.42 |
| `c5` | 50 | 3 | 153.15 | 147.27 | 1.4170 | 1.3626 | 53.77 | 56.72 | +2.95 |
| `c11` | 50 | 3 | 153.58 | 147.70 | 1.4181 | 1.3638 | 53.72 | 56.65 | +2.93 |
| `c8` | 64 | 4 | 198.89 | 194.47 | 1.4011 | 1.3700 | 54.59 | 56.29 | +1.70 |
| `c2` | 64 | 4 | 185.05 | 180.63 | 1.2679 | 1.2376 | 63.08 | 65.54 | +2.46 |

| 口径 | `ΣΔcs` | **总分增益** |
|---|---|---|
| 仅 `n≤16` 四格，`p→1` | 51.41 | **`+4.28`** |
| 仅 `n≤16` 四格，`p→4` | 20.43 | **`+1.70`** |
| 全八格，`p = min(batch,20)` | 61.45 | **`+5.12`** |

**⚠️ 与任务书 `+2.75` 的差**：`+2.75` 最接近"全八格统一 `p=4`"口径（本报告算得 `+2.41`，差异来自逐格 `t` 快照）。**任务书的 `+2.75` 偏保守**，因为 `n=15/16` 的最优点不是 `p=4` 而是 `p=1`（`batch=1` 只需 1 核）。

**地板兑现率的敏感性（这是唯一的赌注）**：

| 地板兑现 | 仅 `n≤16`（`p→1`） | 全八格 |
|---|---|---|
| 25% | `+0.81` | `+1.01` |
| 50% | `+1.77` | `+2.17` |
| 75% | `+2.90` | `+3.52` |
| **100%** | **`+4.28`** | **`+5.12`** |

### 3.6 改法（3~5 行，host 侧，不经 kernel）

```cpp
// op_host/linalg_eigh.cpp:141-142 → 替换为
        uint32_t bd = parWide ? static_cast<uint32_t>(num_cores_aiv)
                              : static_cast<uint32_t>(num_cores_aiv / 2);
        // [W571y] n<=64 走 aLine/smUb 纯 UB 路，parOk 恒 false（kernel :6196 要求 n2Ub），
        //   分派靠 batchStart=blkIdx/batchStride=blkNum（kernel :6201-6202）
        //   ⇒ 干活核数 = min(batch, bd)，多余的核纯付网格地板。
        //   零屏障（EighParSync 全部 nSub>1 闸门后，kernel :2696）⇒ 子集 launch 合法。
        if (!parWide && tiling->n <= 64 && tiling->batch >= 1 &&
            static_cast<uint32_t>(tiling->batch) < bd) {
            bd = static_cast<uint32_t>(tiling->batch);
        }
        context->SetBlockDim(bd);
```

改动量：**host `+7 / −2` 行，kernel 0 行。** 验证成本：一次提交即 12 格全读数。

---

## §4 `TPipe` **!!!**

### 4.1 核实现状（源码事实）

| 问题 | 答案 | 证据 |
|---|---|---|
| `TPipe` 是否在 `Process()` 内的栈上？ | **是**。`TPipe pipe;` 在 `:6214`，是 `KernelLinalgEigh<DT_A>::Process()` 的栈对象 | `:6105` `Process()` 定义，`:6214` |
| 有几个 `TPipe`？ | **2 个，1 个不编译**。`:6031` 在 `namespace eigh_cube_s0` / `#if kCubeProbe` 内（`:6029-6055`、`:6055-6056` 收尾）；host `:8-10` 与 kernel `kCubeProbe` 均为 `0` ⇒ **不编译** | `[实测]` grep `TPipe` 共 2 命中 |
| `InitBuffer` 调用次数？ | **10 次**，`:6216-6225`，**无条件、每核执行** | `[实测]` |
| 会不会按矩阵重复构造？ | **不会**。`:6214` 在 `:6261` 的 batch 循环**之外**，`batch=1..4` 都只构造一次 | `[实测]` |
| 类的构造次数 | **每次 launch 一次**。入口 `:6098-6101`：`KernelLinalgEigh<DT_A> op;` → `op.Init(...)` → `op.SetTiling(...)` → `op.Process()` | `[实测]` |

### 4.2 判决：**不做**（降级为"只监测"）

**理由一（结构性）**：整条链 `op` 构造 → `Process()` 在**每次 launch 只发生一次**，`TPipe` 已经在最外层的唯一位置。**"把 `TPipe` 移出类"不改变任何一次执行次数**——移成类成员仍然在同一次 launch 的构造函数里构造；移成全局/静态在 device 侧不可行。**⇒ 增益 ≈ 0。**

**理由二（证据冲突，必须点明）**：任务书引的"`TPipe` 移出类 ≈ `−17%`，官方 A2 全核头开销 `20~21` → `236/281`"，其中 **`20~21` 这个量与 §2.A 的 `p=20` 空 kernel 地板 `11.84` / `p=40` 外推 `20.2` 是同一个物理量**（`W571y_LAUNCH_TAX_PROBE.md:153,686`）。**⇒ 把它记成"`TPipe` 的账"会和 A 重复记账**，两者相加会把 `20.62` 重复扣一遍。

**理由三（风险/收益比）**：真正要动的不是 `TPipe` 的位置，而是 `InitBuffer` 的**尺寸**（`secFloats`/`qbFloats`/`m1Floats` 等，`:6138-6169`）。动尺寸就是动 UB 布局（`W571y_UB_LAYOUT_TRUTH.md` §7.68.5 口径），**12/12 Pass 的回归风险高**，收益 `≤0.3`。

**风险评级**：操作性风险 **高**（UB 布局），期望收益 **≈0** ⇒ **不做**。

**唯一值得监测的**：若将来 `blockDim` 真的从 20 降到 1/3/4，则"每核 10 次 `InitBuffer` × 20 核"这段（总量）会自动缩到 1/3/4 核 —— **但这份收益已经在 §2.A 的地板 `Δ` 里**，不要再单列。

> ⚠️ 口径提醒（照任务书）：`W571y_UB_LAYOUT_TRUTH.md` **§7.63.4 已被 §7.68.5 撤回**；**`28 224 B` 是 `n=256` 的正确 margin**，`:7218`（旧版位号）附近那个 `29 280 B` 是**陈旧注释**，不要再引用。本报告未改动任何 UB 尺寸，此条仅作下游引用规范。

---

## §5 其它杠杆

### 5.1 `n=15` vs `n=16` 的 `3~6%` 差 —— 已定位到两行（见 §2.C）

复述结论：差异**只在** `:3865`（`Vp→Q` 别名，仅 `n=16`）与 `:3889`（`240` 元素清零，仅 `n=15`），加上 `:3902` 的扫程数 `14` vs `13`。**不是**两套算法分支。

**可动的点**：`n=15` 因 `pad≠n` 白付一次 `240` 元素 `Duplicate`（`:3890`）。若能让 `M1DS0VecMirror` 覆盖 `pad!=n` 的情形（`:3101` 的条件是 `pad==16 && vst==16 && n>=9`，已经是 true，所以真正挡住的是 `|| pad != n` 那一半），可省一次 `Duplicate`。`[模型]` 收益 `≤` 单核工作的 `1/14 ≈ 7%` 的几分之一，**量级 `<0.5`（对 `20.62`）**。**→ 只监测**。

### 5.2 `n=50` 的 `parOk = false` —— 这不是 bug，是**没有矩阵内并行可用**

`n=50` 走 `aLine`（`n ≤ 64`，`:3030`），`M1DALineSolve` 全程单核、全 UB、无 `sub/nSub` 参数（`:3818-3822` 签名里没有 `sub`/`nSub`）。**⇒ 即使强行让 `parOk=true`，也没有任何代码消费 `nSub`。** 想给 `n=50` 上多核必须重写 `M1DALineSolve` 成按行分块的并行版本（`M1DSolve2Gm` 那种，`:6467` 的签名才有 `sub, nSub`），**改动量 ~1000 行，风险极高**。

**⇒ `n=50/64` 的多核收益只能来自"每个 batch 一个核"，而这条路已经通了**（`batchStart=blkIdx`）。剩下的纯是 `blockDim` 从 20 降到 3/4 的地板收益（§3.3），已经是 `+5.88`/`+4.42` 的量级——**不改算法就能拿到**。

### 5.3 真正的下一个杠杆：把 D 的"标量-矢量乒乓"批量化

`n≤16` 的 `M1DALineSolve` 每个扫程有**两次强制流水线排空**：

```
:3906  AscendC::ReduceSum(...);
:3907  SetFlag<HardEvent::V_S>(evS);
:3908  WaitFlag<HardEvent::V_S>(evS);          ← 排空 ①
:3909  const float dk = Sm.GetValue(...);       ← 标量读 UB
:3911  const float xn = SqrtScalar(Sm.GetValue(R0));
...
:3924  Sm.SetValue(tA + k*pad + k + 1, lead);
:3925  SetFlag<HardEvent::S_V>(evS);
:3926  WaitFlag<HardEvent::S_V>(evS);           ← 反向排空
...
:4021  AscendC::ReduceSum(Sm[R0], Sm[T3], Sm[P1], ...);
:4022  SetFlag<HardEvent::V_S>(evS);
:4023  WaitFlag<HardEvent::V_S>(evS);           ← 排空 ②
:4024  const float cf = -0.5f*tauU*tauU*Sm.GetValue(R0);
```

`n=16` ⇒ `14` 个扫程 × `2` 次 = **`28` 次排空**，每次排空 `~20` 拍量级（`W571y_SMALLN.md` 的 "一条一延迟" `ILP=1` 假设，`16.12/条`）。粗算 `28 × 20 × 16.12 ≈` 数千单位级 —— **与 `D ≈ 15.9` 同量级**。

**改法（概念，不在本报告实施）**：把 `dk/x0/xn/cf` 这些标量**延后**到"整条 tridiag 扫完后一次性拉回"，让 vector 段连续发射；或用 `M1DALineIter` 已存在的批量机制。**这是 `r=1.2` 唯一可能的来源。** `[模型]` 收益 `3~6`（正好是 §3.5 显示的 `r=1.2` 缺口 `3.1~6.4`）。

### 5.4 `n=200` 的 37 核空转 —— 别碰

`[推导]`（§3.2 表注）：`blockDim=40`、`batch=3` ⇒ `40 % 3 ≠ 0` ⇒ `parOk=false` ⇒ 37 核空转。理论上把 `blockDim` 改成 `36`（`36%3==0`、`nSub=12`）能启用矩阵内并行。**但**：`c6/c12` 的 `r = 16.6/17.1`，`cs ≈ 100/(1+ln16.6/0.405) ≈ 31`，边际斜率 `d cs/d ln r = -100/(ln1.5·(1+L)²) ≈ -1.4`（`W571y_CELL_TIMES.md:473`），**哪怕提速 10 倍也只值 `+0.3` 总分，却要动 `SyncAll` + `SetScheduleMode` + 40 核形态**。**⇒ 不做。**

---

## §6 判决表 + 行动序

| # | 项 | 判决 | 增益 | 改动行数 | 风险 | 验证成本 |
|---|---|---|---|---|---|---|
| **1** | **`blockDim = min(batch, num_cores_aiv/2)`，仅 `n ≤ 64`**（host `:141-142`） | **做** | **`+4.28`**（仅 `n≤16`，全额地板）/ **`+5.12`**（全八格）；保守兑现 50% ⇒ `+1.77`/`+2.17` | host `+7/−2`；kernel `0` | **低**（§3.4 九条逐项过：零 `SyncAll`、逐位一致、死字段无耦合） | 1 次提交 = 12 格全读数 |
| **2** | 上板测空 kernel 地板 `F(p)`，`p ∈ {1,2,3,4,6,10,20}`，`--warm-up ≥ 40`、`--launch-count 20` | **做（最高优先，先于 1 的收益承诺）** | 不直接得分，但**决定第 1 项是 `+0.81` 还是 `+4.28`** | 0（探针包，不动在榜 kernel） | 低（独立二进制） | 1 次提交 |
| **3** | 把 D 的 `V_S` 乒乓批量化（`:3907-3908`、`:4022-4023`） | **做（下一棒）** | `[模型]` `+3~6` 于 `n≤16` 四格（= `r=1.2` 的缺口） | 核心改动，`~50~150` 行 kernel | **中高**（动的是主循环的同步结构，精度链要全量回归） | 12/12 Pass 全量 + hostsim 对拍 |
| **4** | `TPipe` 移出类 | **不做** | `≈0`（§4.2 理由一） | — | 高（UB 布局） | — |
| **5** | `n=15` 的 `240` 元素 `Duplicate` 消除（`:3889`） | **只监测** | `<0.5` | 1~2 行 | 中（`pad≠n` 的填充语义） | 全量精度 |
| **6** | `n=200` 改 `blockDim=36` 启用 `nSub=12` | **不做** | `+0.3` 上限 | host + kernel | 高（`SyncAll` 形态） | — |
| **7** | `n=256` 任何形态改动 | **不做** | `≈0`（`r≈180`，权重已在地板） | — | 极高 | — |

### 回答 §5 必答问题：**`blockDim` 一项能否把 `n=15/16` 送到 `r=1.4`？**

**能，但是"擦线过"，且完全取决于地板兑现率。**

| 兑现率 | `c1` | `c7` | `c4` | `c10` | 达标 `r≤1.4` 的格数 |
|---|---|---|---|---|---|
| 100% | 1.3587 ✅ | 1.4096 ❌（差 `0.30`） | 1.3283 ✅ | 1.3053 ✅ | **3/4** |
| 75% | 1.438 | 1.480 | 1.405 | 1.382 | 1/4 |
| 50% | 1.507 | 1.543 | 1.464 | 1.441 | 0/4 |

- **`r=1.4` 的判决**：全额兑现下四格均值从 **`1.652` → `1.350`**，`3/4` 达标，`c7` 只差 `0.30`。**可以说"基本送到 `r≈1.4`"。**
- **`r=1.2` 送不到**：达标线是 `t ≤ 1.2×tbest`，砍完 `p→1` 后仍差 **`c1 4.89 / `c7` 6.44 / `c4` 3.81 / `c10` 3.13`**。
- **下一个杠杆**：**D**（单核工作量），具体是 §5.3 的标量-矢量乒乓批量化。`[模型]` 需要把单核工作再砍 `12%~16%`。

---

## §7 未证实清单

| # | 未证实的事 | 为什么没证实 | 影响 | 怎么证 |
|---|---|---|---|---|
| 1 | **`A` 的真值**（区间 `0.8~9.12`，中心 `4~6`） | 本机无 NPU；提交被禁 | **决定第 1 项收益是 `+0.81` 还是 `+4.28`** | §1.3 探针，1 次提交 |
| 2 | `num_cores_aiv` 到底是 `40` 还是别的 | 无板上读数；只能从 `blockDim=20` 反推 `GetCoreNumAiv()=40` | 若 `=20`，则 `blockDim=20` 已等于"满核"，`min(batch,…)` 公式仍需改（`batch<20`）但地板基准变 | 板上打印 `GetCoreNumAiv()` / `GetBlockNum()` |
| 3 | 价格模型 `16.12/条 + 6.0` 在 `n≤16` 单格上的残差 | 该模型是在 12 格整体上拟合的（`±2.6%`，主导项是大 `n`） | 我在 §2.D 用它反推"条数 ≈2792/2641"，**只能当量级** | 单格 `n=15/16` 单独拟合 |
| 4 | hostsim 的 `est` 与板上"指令条数"是不是同一个量 | `est` 在 `n=64` 上明显偏高（§1.2 末），标定关系未知 | 我把 `est` **只用作同形状异 `blockDim` 的差分**，未做绝对换算 | 一次板上 `aiv_total_cycles` 对 `est` 的标定 |
| 5 | `n=200` 的 `parOk` 是否真的 false | 我按 `:6196` 逐项推：`n2Ub=true`、`blkNum=40`、`batch=3`、`40%3=1≠0` ⇒ `parOk=false`。**未在板上验证**（`[推导]`） | 影响 §5.4 的"不做"判决 | 板上打印 `parOk`/`nSub` |
| 6 | `n=15` 单独去掉 `:3890` 的 `Duplicate` 是否仍然 Pass | 未实施、未跑 | §6 第 5 项只判"监测" | hostsim 对拍 + 1 次提交 |
| 7 | 单核工作是"乒乓排空"主导还是"指令条数"主导（§5.3 的 `+3~6`） | 无分段计数（`EIGH_PHASE_STATS` 的 `phase` 位从不被置非 0，见 `W571y_PHASE_STATS_PROBE.md:12,352`） | 决定第 3 项是不是 `r=1.2` 的正解 | 要么修 `HsPhase` 的置位，要么用 `MetricsProfStart`（**注意：它不接受任何名字/ID 参数**，`W571y_PHASE_STATS_PROBE.md:236`） |
| 8 | `r=1.2` 是否在剩余轮次内可达 | 需要连做第 1 项 + 第 3 项 | 决定是否值得投入第 3 项（`~50~150` 行主循环改动） | 先做第 1 项 1 次提交，看 `r` 是否落在 `1.30~1.41` |

---

## §8 证据表

### 8.1 源码（`D:\cann2026\work\w646\pkgB1\`）

| 行 | 内容 | 用途 |
|---|---|---|
| `op_kernel/linalg_eigh.cpp:2780` | `kSmallUbMaxN = 64` | `n2Ub` 门槛，四小格 `n2Ub=false` 的根 |
| `op_kernel/linalg_eigh.cpp:2783` | `M1DSmPad(n) = ((n+7)/8)*8` | `pad(15)=16`、`pad(16)=16` |
| `op_kernel/linalg_eigh.cpp:2696` | `EighParSync(){ AscendC::SyncAll(); }` | **全仓唯一 `SyncAll`** |
| `op_kernel/linalg_eigh.cpp:3025, :3030, :3035` | `k621Lead=true`、`kSmallALineMaxN=64`、`M1DALineRows` | 四小格全走 `aLine`；`vst=16` |
| `op_kernel/linalg_eigh.cpp:3101` | `M1DS0VecMirror` 条件 | `n=15/16` 都 true，故 `:3889` 只由 `pad!=n` 决定 |
| `op_kernel/linalg_eigh.cpp:3643` | `kSturmMinN = 49` | `n=16` 走 `M1DSmallQL`（`:4048`） |
| `op_kernel/linalg_eigh.cpp:3818-3822` | `M1DALineSolve` 签名（**无 `sub`/`nSub`**） | 证明 `aLine` 路无矩阵内并行 |
| `op_kernel/linalg_eigh.cpp:3865, :3889-3892` | `Vp=Q` 别名 / 条件清零 / `M1DS0FillUb` | **C 的两行分歧** |
| `op_kernel/linalg_eigh.cpp:3902, :3907-3908, :3922-3923, :4021-4024` | tridiag 扫程 + 2 次 `V_S` 排空 | **D 的物理内容 / 第 3 项杠杆** |
| `op_kernel/linalg_eigh.cpp:6044, :6031` | `#if kCubeProbe` 内的 `TPipe` | 死的，不编译 |
| `op_kernel/linalg_eigh.cpp:6107-6117` | AIC 早退 | 空转核也会走的语句起点 |
| `op_kernel/linalg_eigh.cpp:6133-6136` | `smUbFast` / `n2Ub` | 四小格 `smUbFast=true`、`n2Ub=false` |
| `op_kernel/linalg_eigh.cpp:6138-6171` | 15 个尺寸算式 + UB 闸门 | 空转核的无条件语句 |
| `op_kernel/linalg_eigh.cpp:6196-6202` | `parOk` / `nSub` / `sub` / `batchStart` / `batchStride` | **§3.2 的核心** |
| `op_kernel/linalg_eigh.cpp:6214-6236` | `TPipe` + 10 `InitBuffer` + 11 `Get<>` | **B 的全部内容** |
| `op_kernel/linalg_eigh.cpp:6261` | `for (b=batchStart; b<batch; b+=batchStride)` | 空转核在此退出 |
| `op_kernel/linalg_eigh.cpp:6273-6276` | `smUbFast` → `M1DALineSolve` | 纯 UB 路，不碰 workspace |
| `op_kernel/linalg_eigh.cpp:6362` | `if (!aLine)` 跳过 V 写回与符号归一 | `n≤64` 时外层 V 写回不发生 |
| `op_kernel/linalg_eigh.cpp:6381-6385, :6447-6449` | GM 分支 / `wsB` / `if (n>100)` 清零 | **E 不可达的证明** |
| `op_kernel/linalg_eigh.cpp:6183-6190` | `ASCENDC_CPU_DEBUG` 专用 `blkIdx>=blkNum` 闸门 | S4 |
| `op_host/linalg_eigh.cpp:8-10` | `#define kCubeProbe 0` | 第二处 `TPipe` 不编译 |
| `op_host/linalg_eigh.cpp:55-63` | `n` / `batch` 解析 | `batch` 来源 |
| `op_host/linalg_eigh.cpp:64` | `tiling->numBlocks = num_cores_aiv` | **死字段**（kernel 零引用） |
| `op_host/linalg_eigh.cpp:126-135` | `[W486g]` `40→20` 单变量对照注释 | **`20` 的来历；注释自己写了"只有 block 0 干活"** |
| `op_host/linalg_eigh.cpp:136-145` | `parWide` / `SetBlockDim` / `SetScheduleMode(1)` | 现状 `blockDim` |
| `op_host/linalg_eigh.cpp:150-181` | `needGmWs` / `kind==0` 时 `currentWorkspace[0]=0` | **E = 0 的 host 侧证明** |

### 8.2 参考（`D:\cann2026\ref\research\`）

| 出处 | 内容 | 标签 |
|---|---|---|
| `W571y_CELL_TIMES.md:7` | `score = (1/12)·Σ 100/(1+ln(tᵢ/tbestᵢ)/ln1.5)`；`Σ/12=36.6145` 对榜面 `36.61`；rank1 照抄 `83.2822` 对 `83.28` | `[实测+推导]` |
| `W571y_CELL_TIMES.md:291-301` | `t−tbest` 四小格加性、均值 `20.62`；`n=64` 是 `39.6/57.2` | `[实测]` |
| `W571y_CELL_TIMES.md:307-312` | 空 kernel 地板曲线 `p=1..24`；`11.84 − 2.72 = 9.12` 是"最多 44%" | `[文档]`转引 |
| `W571y_CELL_TIMES.md:473` | 边际斜率 `−100/(ln1.5·(1+L)²)` | `[推导]` |
| `W571y_CELL_TIMES.md:408-409` | 任务书的 `+2.75`（`p→4`）/`+3.98`（`p→1`） | `[模型]` |
| `W571_JUDGE_PROTOCOL.md:86` | 价格模型 `t ≈ 16.12×指令 + 10.57×rep + 6.0`，`±2.6%` | `[实测+模型]` |
| `W571y_SMALLN.md:78` | 同上，`ILP=1` 是"一条一延迟"最坏情形 | `[实测]` |
| `W571y_LAUNCH_TAX_PROBE.md:155,167,685-686` | 三个"launch 固定开销"上界：`6.0`/`2.25`/`20.2`，**彼此差 3~9 倍** | `[实测]`/`[文档]`/`[推导]` |
| `W571y_LAUNCH_TAX_PROBE.md:65,134,329` | `--warm-up` 默认 `5` 落在升频斜坡；升频需 ~25 次 launch；`--warm-up ≥ 30` | `[文档]`+`[实测]` |
| `W571y_LAUNCH_TAX_PROBE.md:178-202` | "分到 0 个矩阵的核执行的全部内容" 5 项清单；`nSub = blkNum/batch` | `[实测]` |
| `W571y_LAUNCH_TAX_PROBE.md:214-216` | `blockDim` 是总网格大小；`batch=4` 只有 `blockDim∈{4,8,…,40}` 合法 | `[推导]` |
| `W571y_LAUNCH_TAX_PROBE.md:452,733` | 子集 launch 只在**零屏障**时安全；`AIV_ONLY` 下 `p<40` 调 `SyncAll` 挂死 | `[文档]` |
| `W571y_LAUNCH_TAX_PROBE.md:318,539` | "同地址访问冲突"是唯一"空 body 看不见、真身看得见"的机制 | `[文档]` |
| `W571y_PHASE_STATS_PROBE.md:12,352,595` | `phase` 位从不置非 0 ⇒ 分段表永远只有一行；字段映射 `ubget/ubset/gmget/gmset/vecElems/vecOps` | `[实测]` |
| `W571y_PHASE_STATS_PROBE.md:236` | `MetricsProfStart` **不接受任何名字/ID 参数** | `[实测]` |
| `W571y_SIZE_BUG_SWEEP.md:1096` | `B1` 讨论的是 `pad==n≠vst`（`n∈{24,40,56}`），**不是 `n=15`** | `[实测]` |
| `W571_N256_MASTER_SYNTHESIS.md:4620-4623` | 官方空 kernel 地板 `p=1/2/8/10/16/20/24 → 2.72/4.16/5.96/7.42/9.20/11.84/12.66` | `[文档]`（原文单位略） |
| `tools/templates/remote_run.sh:1-59` | 远机脚本只做编译门禁，**无 `msopprof`** | `[实测]` |
| `tools/hostsim/host_main.cpp:194-196, :243-246` | `HsCntTotal` 跨线程求和；`est` 定义 | `[实测]` |

### 8.3 本轮新增产物（全部在 `ref\research\_ob571y\`）

| 文件 | 内容 |
|---|---|
| `_ob571y\drive.py` | hostsim 差分驱动（`n ∈ {15,16,50,64}` × `blocks ∈ {1,4,20}`），`EIGH_PHASE_STATS=1` |
| `_ob571y\proj.py` / `chk.py` | `blockDim` 投影与地板兑现率敏感性计算 |
| `_ob571y\ob_raw.json` | 原始读数落盘 |
| `_ob571y\var\linalg_eigh.cpp` | 在榜 kernel 副本，md5 `b86cd8ebb3b0f99c0c34ebd1340d87e1`（**只读副本，原文件未动**） |

> **纪律声明**：本轮未修改 `work\` 下任何文件；`_ob571y\var\linalg_eigh.cpp` 是副本，其 md5 与在榜版逐字节一致；未提交任何东西。
