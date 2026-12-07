# W571y · n=256 五段真实分账：探针设计与审计

> 对象：`D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp`（7655 行，367 396 B，md5 `58DCFC508C1DEF90DC5311B3D8998AEF`，本次复核一致，**未改动一字**）
> 性质：**只读审计 + 探针设计**。本文不含任何 kernel 实现改动；所有代码片段是给实现者复制的。
> 纪律：签名与列名凡有官方出处者标注 `[官方]`；凡我推导者标 `[推导]`；凡查不到的进 §8，明说"查不到，上机 10 分钟可钉死"。

---

## §0 七行摘要

1. **n=256 五段分账最省事的做法是「`PrintTimeStamp` 打 7 个 descId + 单二进制 + 用已废弃的 `tilingData.maxSweeps` 当运行期开关」，大约需要「1 次编译 + 1 次上板采集（`--warm-up=40 --launch-count=20`）」，一个 `[上机]` 上午能出全部五个数（含每层 merge）。** 若上板通道本轮不可及，退路是 hostsim 的逐函数**语句数**（5 分钟出结果，但**不是 µs**，见 §5）。
2. **`EIGH_PHASE_STATS` 不在 kernel 里，也不在 `pkg_vT` 里任何一行**；它是 PC 侧 shim（`tools/hostsim/`）的**环境变量**，且它的 16 相位表 `HsPhase(k)` 的 phase 位**从来没有任何代码置过**（`c->phase` 只被 `=0` 初始化）⇒ **它在任何 n 上都不输出分段，n=256 不是特例。**
3. **n=200 那份"有账"是 `work\w525\_fnprof.py` 的逐函数语句数 × 常数单价 24.6 ns**，单价注释明写"n≤64 且 lanes≤64 时满价"⇒ **对 n=256 无效**；所以「n=200 有账」不是"时间实测"，是"计数模型"。
4. **"n=256 有 82% 在单核 D&C"在仓库里没有任何实测支撑**（§6-Q1 逐条列了三处 82% 的真实归属）；仓里**最接近**的 n=256 数字是 kernel 注释 `:7275` 的 **59%**（且它是注释、不是实测）。
5. **`S2` 不是递归**——`M1DDlaed0` 是 LAPACK `dlaed0` 的**展平**结构：`16 叶（M1DDsteqr）+ 4 层合并（M1DDlaed1）`两个顺序循环（:3058 / :3131）。⇒ "叶子 vs 合并"**免费**可分，且分层只需循环里**一行** `PrintTimeStamp(0x101+curlvl)`。
6. **`MetricsProfStart/Stop` 无参数、无返回值、区间无 ID**（`__aicore__ inline void MetricsProfStart()`）⇒ **一次只能一个窗口**，"5 段一次测出来"在这套 API 上做不到；且它**不返回时间**、输出落点官方未写 ⇒ **不能当主时间源**。主时间源只能是 `GetSystemCycle`/`PrintTimeStamp`。
7. **三个必踩的坑**：msopprof 的 flag 必须放在 `./app` **之前**（否则静默不采集）、`--warm-up` 默认 **5** 必须 ≥30（升频要 ~25 次 launch）、采完**先反算主频**（`aiv_total_cycles / aiv_time` ≈ 1800 MHz）再信任何 CSV。

---

## §1 五段精确边界

### 1.1 先纠三处输入骨架里的错（都会影响打点位置）

| # | 骨架里的说法 | 实测（本文件） | 影响 |
|---|---|---|---|
| A | S3 = `M1DBacktransformGm`（`:6915/:6917`） | **n=256 走的是 `M1DBacktransformGmVec`（调用点 :6915，定义 :6326）**；`M1DBacktransformGm`（:6266）只在 `else` 分支（:6917）即 `n<=50` 或 `nSub>1` 时走 | 若把标记打在 `:6917`，**n=256 上与没有标记等价**（死分支）；空一次采集 |
| B | "S2 是 4 层 merge 递归" | `M1DDlaed0` **不是递归**：先一个**叶循环**（:3058–3127）跑 16 个 `M1DDsteqr`，再一个**逐层合并循环**（:3131–3165，`curlvl` 1→4） | 打点方式完全不同（见 1.3）；**不需要递归累加** |
| C | "叶 = `M1DDsteqr` (:3086)" | 对，但 :3086 那句**只是叶循环体里的一行**，叶循环还含 :3088–3126 的 gather/scatter 与 :3078–3099 的 UB 重排 | 只包 `M1DDsteqr` 会**低估叶段** |

另外两条与"n=256 走哪条路"直接相关、打点前必须知道：

- **`:7582–7591` 的 GM 对称化在 n=256 上是死代码**：`if (!(n >= 128 && nSub == 1))`，n=256 时 `nSub==1` ⇒ **不执行**。不要把它算进 S5。
- **n=256 恒 `nSub == 1`、`parOk == false`**（`:7286` 的 `parOk` 要求 `n2Ub`，而 `n2Ub` 要求 `n ≤ 200`，`:7177`）。⇒ 全仓 n=256 **没有 40 核路径**，`batchStride = blkNum`，**batch=4 / 40 AIV 时只有 4 个核有活**（§6-Q3）。

### 1.2 五段边界表（n=256, batch=4, uplo=0/1, `nSub==1`）

| 段 | 边界（起始 `file:line`） | 边界（结束 `file:line`） | 覆盖什么 | 顶层调用点 |
|---|---|---|---|---|
| **S5a** 前杂项 | `:7543`（`redGm` 声明，`!n2Ub` 分支进入） | `:7596`（`if (nSub>1)` 之后、`M1DSolve2Gm` 之前） | 20 个 GM 工作区偏移计算（`:7547–7563`）＋ **`n>100` 时 `ZB` 的 `n²=65 536` 次 `tf_set` 清零（`:7574–7576`）**＋ 6 个 iwork 清零（`:7594`）＋ 死代码对称化（`:7582–7591`，不执行） | `linalg_eigh::Process` 内 |
| **S1** 三对角化 | `:6889`（`else if (n>=128 && nSub==1)` 分支） | `:6890` 返回 | `M1DTridiagBulkF32` **函数体 `:6670–6860`**（单核向量化 Householder，含 UB 分块 PC→UB 的 `DataCopyPad` 与 accNext 缓列） | `:6890` |
| **S2** D&C 全部 | `:6894`（`if (sub == 0)`） | `:6903`（`Wout` 提取完） | 见 1.3 细分 | `:6895` → `M1DScaleAndDlaed0 :6548–6574` |
| **S3** 回变换 | `:6912`（`if (n > 50 && nSub == 1)`） | `:6918`（分支结束） | `M1DBacktransformGmVec` **函数体 `:6326–6412`**（`kBW = min(n,128) = 128` 列一块，`:6914`） | `:6915` |
| **S4** 后 MGS+归一 | `:6920` | `:6920` 返回 | `PostMGSAndNormalizeColsGm` **函数体 `:6490–6526`**，其调用的 `EighKahanNormSqGm :6435–6447`、`EighAbsF :6414` 也计入 | `:6920`（`if (sub==0)`） |
| **S5b** 后杂项 | `:7601`（`M1DSolve2Gm` 返回后） | `:7645`（批循环尾） | **列符号规范化（`:7603–7612`，`n²` 次 GM 标量读 + 条件翻列）**＋ **输出写出（`:7613–7633`：`n²` 次 `Q.SetValue` + `n=256` 次 `DataCopyPad` + 512 次 `SetFlag/WaitFlag`）**＋ `M1DExactSmallRowMode`（`:7614`，n=256 会进但大多数族早退） | `linalg_eigh::Process` 内 |

> 边界口径：S1–S4 在 `M1DSolve2Gm`（:6862–6924）内部，S5a/S5b 在 `linalg_eigh::Process` 的 `!n2Ub` 分支内部。因此**标记必须落在两个不同函数体里**，不能只在 `M1DSolve2Gm` 一处打（那样 S5a 测不到）。

**为什么坚持这五段、而不是按函数切**：S5a 的 `n²` 清零与 S5b 的输出写出都是 **65 536 量级的标量 GM 访问**，在 n=200 的单价口径下（24.6 ns/语句）单项就有 **1.6 ms** 量级；把它们并进"S5 前杂项"或干脆漏掉，会让其余四段的百分比被系统性抬高——这正是当前"82% 在 D&C"这种结论的典型成因。**但请注意**：上面这句"1.6 ms 量级"是**按 n=200 单价外推的 `[推导]`，不是实测**，§7 的第一步就是要把它换成实测。

### 1.3 S2 怎么细分：不要递归打点

`M1DScaleAndDlaed0`（:6548）本身只含两件事：**Löwner 定标**（`:6556–6568` 求 `org = max|d|,|e|` 并把 `d,e` 除以它）与 **反定标**（`:6571–6573`），中间 `:6569` 调 `M1DDlaed0`。

`M1DDlaed0`（:3017–3188）的真实结构（**读代码确认，不是 LAPACK 记忆**）：

| 子段 | 行号 | 内容 | 规模（n=256, `kSmlsiz=25`） |
|---|---|---|---|
| **S2a** 定标 | `:6556–6568` + `:6571–6573` | 找 `org`、`d/e` 各除一次、再乘回 | `2n` 次标量 `tf_get/tf_set` ×2 |
| **S2b** 分块与收缩 | `:3035–3055` | `while (size > kSmlsiz)` 逐级折半填 `iwork`；再对 `subpbs-1` 个分裂点做收缩修正 `d -= |e|` | `subpbs = 16`（4 次折半），15 个分裂点 |
| **S2c** 叶求解 | `:3058–3127` | **16 个叶**，每叶含 UB 重排（`:3078–3099`）→ `M1DDsteqr`（`:3086`）→ 逆置换写回 `Z`（`:3088–3126`） | **16 ×（16×16 的 steqr）**；`kSteqrVec=true` 且 `ldZ=16 ≤ kSteqrVecMaxN=32` ⇒ 走 `:789` 的向量化叶 |
| **S2d** 逐层合并 | `:3130–3165` | `curlvl=1..4`，每层把相邻两块 `M1DDlaed1`（`:3150`）；块先 gather 进 `QL`（`:3146–3149`）、合并后 scatter 回 `Z`（`:3155–3159`） | **L1: 8 次(32) / L2: 4 次(64) / L3: 2 次(128) / L4: 1 次(256)** |
| **S2e** 最终置换 | `:3169–3187` | 按 `indxq` 重排 `D` 与 `Z`（`Z` 转置后再转置回来） | `2n² = 131 072` 次标量 `tf_get/tf_set` |

**⇒ 对"递归里怎么打点"的正面回答：不需要递归，也不需要累加。** 两个理由：

1. **结构上**：`dlaed0` 是展平的（叶一个循环、合并一个循环），不存在"每层递归进入/退出"这回事。所谓"4 层"就是 `curlvl` 从 1 走到 4。
2. **机制上**：`PrintTimeStamp(descId)` 的 `descId` 是**运行期 `uint32_t`**（签名见 §2/§3，官方 `__aicore__ inline void PrintTimeStamp(uint32_t descId)`），所以**在合并循环里写一行**：
   ```cpp
   PROF_MARK(0x110u + (uint32_t)curlvl);   // 每次合并层级结束各打一枪，id 自带层级
   ```
   就一次拿到全部 4 层，且**源码只有一行**、无需 `if` 链、无需 `switch`。

**要不要把 S2a..S2e 全拆？** 分层建议：

- **必须拆的只有两层：叶（S2c）vs 合并（S2d）**。因为这两者的性质完全不同：叶是 16 个 `16×16` 的 steqr（小矩阵、串行迭代、可能是标量密集），合并是 15 次 `M1DDlaed1` = `dlaed2`（收缩解 → 走 secular equation，`:962/:1684`）＋ `dlaed3`（GEMM1/GEMM2 + `Q2` 旋转，`:2540–2655`）。**若只报"S2 一个数"，`82% 在 D&C` 依然无法落地成优化动作**。
- **S2d 必须按 `curlvl` 拆（S2d1..S2d4）**：4 层的规模是 `8×(32) / 4×(64) / 2×(128) / 1×(256)`，工作量按层**非线性**增长（`dlaed3` 的 GEMM 是 `n³` 量级，最后一层独占 `n=256` 的整块），所以"4 层各占多少"绝不能按"层数均分"猜。
- **S2a/S2b/S2e 建议打包成"其它"**：S2a+反定标只有 `4n` 次标量，S2b 只有 15 次标量，量级可忽略；但 **S2e 的 `2n²` 必须单列**（它是 `dlaed0` 内部的置换，容易被误算进叶或合并）。

⇒ **推荐 S2 = {S2-scale, S2-leaf, S2-merge/L1, S2-merge/L2, S2-merge/L3, S2-merge/L4, S2-perm}**，共 7 个子桶、**8 个边界标记**（含 S2 起止）。

### 1.4 全部标记的插入点（自底向上插，行号不漂）

> 实用纪律：**按行号从大到小插入**。这样每插一行，还没插的（更小的）行号保持有效。下表已按此排序。

| 顺序 | 插在 `:行号` **之前** | descId | 含义 |
|---|---|---|---|
| 1 | `:7646` | `0x107` | 收尾（S5b 结束） |
| 2 | `:7601` | `0x106` | S5b 起（S4 结束） |
| 3 | `:6921`（`if (sub==0) PostMGS...` 之后一行） | `0x105` | S4 结束（可选，见 §1.2 注） |
| 4 | `:6920` | `0x105` | S4 起（S3 结束） |
| 5 | `:6912` | `0x104` | S3 起（S2 结束，含 `Wout` 提取） |
| 6 | `:3187`（`{}` 块内、置换之后） | `0x123` | S2-perm 结束（= S2 结束） |
| 7 | `:3169` | `0x122` | S2-perm 起 |
| 8 | `:3163`（`subpbs /= 2;` **之前**） | `0x110+curlvl` | 该层合并结束（4 层共用一行） |
| 9 | `:3130` | `0x121` | 合并层起（= 叶结束） |
| 10 | `:3058` | `0x120` | 叶循环起（= 收缩结束） |
| 11 | `:6894` | `0x103` | S2 起（定标之后即可，或按需再细拆 S2a） |
| 12 | `:6889` | `0x102` | S1 起（S5a 结束） |
| 13 | `:7546` | `0x101` | S5a 起 |

层级一致性：S5a = `0x102−0x101`；S1 = `0x103−0x102`；S2 = `0x104−0x103`；S3 = `0x105−0x104`；S4 = `0x106−0x105`；S5b = `0x107−0x106`。
S2 内部：`S2-leaf = 0x121−0x120`；`S2-merge/Lk = (0x110+k) − (0x110+k−1)`（`k=1` 时下界是 `0x121`）；`S2-perm = 0x123−0x122`；`S2-scale 与 S2c 之前的收缩 = 0x120−0x103`。

⚠️ **descId 必须 > `0xffff`**（`[官方]`：`[0, 0xffff]` 是 Ascend C 内部模块保留段）。上表全部落在 `0x1xx`，**不合法**，是我为了可读性写的占位。**实际请用 `0x10001 + k`**，即 `0x10001, 0x10002, …, 0x10023`。

---

## §2 三份可复制探针代码 + 对比 + 推荐

> 三份都**不需要改 host**、**不需要改 tiling 结构**、**不改算法**。共同前提：一个覆盖宏，先让探针在未开开关时**编译成空**（消掉 DCE 与"忘了开开关"两个坑）。

```cpp
// ===== [PROBE-COMMON] 放在 include 之后、M1D* 定义之前，约 8 行 =====
#if defined(ASCENDC_TIME_STAMP_ON) && !defined(ASCENDC_CPU_DEBUG)
  #define PROF_MARK(id) AscendC::PrintTimeStamp(static_cast<uint32_t>(id))
#else
  #define PROF_MARK(id) ((void)0)
#endif
// 运行期总开关：n=200/256 路上 tilingData.maxSweeps 在 :7249 被 (void) 掉、全程未用
// ⇒ 用它当 stage，0=不打点，1..13=打到第几枪。改 host 的 tiling 值即可，不必重编。
```

### 2.1 工具 A：`PrintTimeStamp`（**推荐第 1**）

```cpp
// [PROBE-A] 段界打点。官方：__aicore__ inline void PrintTimeStamp(uint32_t descId)
//   需要编译开关 -DASCENDC_TIME_STAMP_ON；不加则整句消失。
//   打印 current system cycle ⇒ 与 GetSystemCycle 同一时钟，us = Δcycle / 50。
const int64_t stage = tilingData.maxSweeps;        // 运行期开关（0 = 全关）
if (stage >= 1) PROF_MARK(0x10001);                // S5a 起
if (stage >= 2) PROF_MARK(0x10002);                // S1  起
if (stage >= 3) PROF_MARK(0x10003);                // S2  起
// —— 以下在 M1DDlaed0 的 while (subpbs > 1) 循环体末尾（:3163 之前），只要一行 ——
if (stage >= 8) PROF_MARK(0x10100 + static_cast<uint32_t>(curlvl));   // 每层合并收口
if (stage >= 9) PROF_MARK(0x10021);                // 叶→合并 分界
// 其余同构……
```

- **签名**：`__aicore__ inline void PrintTimeStamp(uint32_t descId)`，返回 `void`。`[官方]`
- **include**：`#include "kernel_operator.h"`，调用写 `AscendC::PrintTimeStamp(...)`（官方示例即此写法）。
- **编译开关**：`-DASCENDC_TIME_STAMP_ON`。默认关闭，**不加开关则打点不生效**。`[官方]`
- **PIPE_S 约束**：官方文档在 `PrintTimeStamp` 的"约束说明"里**没有**写 PIPE_S 要求（只写了"仅上板""不入图""1 MB"）。但它读的是同一个 system cycle 寄存器，**工程上按 PIPE_S 对待**：第一次打点前可加 `PipeBarrier<PIPE_ALL>();` 作为统一零点，**中间各枪之间不要加**（加了就人为放大扰动，见 §4）。→ 这是 `[推导]`，不是官方明文。
- **每核 1 MB 够不够**：**绰绰有余**。13 枪 × 每行约 60 B ≈ **780 B**，占 `block_initial_space = 1048576`（官方示例里可见该字段）的 **0.07%**。即使框架给每枪都补一份 ~400 B 的 Dump 头，也只有 ~5 KB。**唯一要注意的是别把打点放进循环体内层**（例如放进 16 个叶、或放进 `k=1..256` 的循环），那会瞬间打爆并**静默丢失全部输出**（官方："如果超出这个限制，则数据不会被打印"）。
- **官方对扰动的原话**：**"该功能主要用于调试和性能分析，开启后会对算子性能产生一定影响，生产环境建议关闭。"** —— **给了定性、没给定量**，所以必须自测（§4）。

### 2.2 工具 B：`GetSystemCycle`（**推荐第 2**）

```cpp
// [PROBE-B] 返回 int64_t cycle，20 ns 分辨率。官方约束：属 PIPE_S，
//   要测别的流水必须先在前面插对应流水的同步 ⇒ 这里用 PIPE_ALL 最保守。
__aicore__ inline int64_t ProfCycle(void) {
    PipeBarrier<PIPE_ALL>();
    return AscendC::GetSystemCycle();
}
__aicore__ inline void ProfOut(__gm__ int64_t* out, int idx, int64_t c0, int64_t c1) {
    // 只让 block 0 写，避免 40 核抢同一格；us 用整数除 50
    out[idx * 2 + 0] = c1 - c0;
    out[idx * 2 + 1] = (c1 - c0) / 50;      // µs（整数截断，0.02 µs 粒度保留在 cycle 列）
}
// 用法：
const int64_t c0 = ProfCycle();
M1DTridiagBulkF32(t, AB, DB, EB, TB2, VB, n, original, uplo, Qub, uSz, vectorAcc);
const int64_t c1 = ProfCycle();
if (GetBlockIdx() == 0) ProfOut(profGm, 1, c0, c1);
```

- **签名**：`__aicore__ inline int64_t GetSystemCycle()`，无参，返回 `int64_t` cycle。`[官方]`
- **换算**：`time(us) = cycle / 50`（官方原文："若换算成时间需要按照 50 MHz 的频率，时间单位为 us，换算公式为：time = cycle数/50 us"）。⇒ 1 tick = **20 ns**。
- **include**：`#include "kernel_operator.h"`，`AscendC::GetSystemCycle()`。
- **编译开关**：官方示例**未要求**任何宏（不是 `ASCENDC_TIME_STAMP_ON` 那个体系）。→ `[官方]` 未写需开关。
- **PIPE_S 怎么处理**：官方明文——"该接口是 PIPE_S 流水，若需要测试其他流水的指令时间，需要在调用该接口前通过 `PipeBarrier` 插入对应流水的同步"，官方示例用的是 **`PipeBarrier<PIPE_ALL>()`**，且**前后各插一次**（`PipeBarrier<PIPE_ALL>(); GetSystemCycle(); Add(...); PipeBarrier<PIPE_ALL>(); GetSystemCycle();`）。**这不是可选项**：不插就会读到"指令已发射但未完成"的 cycle，测出来的是发射时间不是执行时间。`[官方]`
- **代价（这是它的硬伤）**：每次 `PipeBarrier<PIPE_ALL>` 会把 V/M/MTE1/MTE2/MTE3 **全部排空**。13 个边界 ⇒ 13 次全排空。**测出来的分段已经不是你线上那版 kernel 的分段**（流水被反复打断、跨段的软件流水被切断）。这正是 §4 要用差分法标定的东西。
- **每核 1 MB**：与本工具无关（它不打印，靠你自己写 GM）。
- **额外要求**：必须**自己解决输出通道**（GM 指针 + 容量）。这是它比 A 麻烦的唯一原因。

### 2.3 工具 C：`MetricsProfStart/Stop`（**推荐第 3，只做 PMU 归因，不做时间源**）

```cpp
// [PROBE-C] 官方：__aicore__ inline void MetricsProfStart() / MetricsProfStop()
//   无参、无返回、无区间 id。需 -DASCENDC_TRACE_ON 才会插 NOP_BAR（见 §3.3）。
#ifdef ASCENDC_TRACE_ON
  #define PROF_BEGIN() AscendC::MetricsProfStart()
  #define PROF_END()   AscendC::MetricsProfStop()
#else
  #define PROF_BEGIN() ((void)0)
  #define PROF_END()   ((void)0)
#endif
// 一次运行只能框一段：用运行期 stage 选"这次框哪一段"
const int64_t stage = tilingData.maxSweeps;        // 0=不框，1=S1，2=S2，3=S3，4=S4，5=S5b
if (stage == 2) PROF_BEGIN();
      M1DScaleAndDlaed0(t, &Qub, &uSv, n, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,
                        IW, IQ, IX, IC, IP, CT, CB, SBt, gsec);
if (stage == 2) PROF_END();
```

- **签名**：`__aicore__ inline void MetricsProfStart()` / `MetricsProfStop()`，**均无参数、无返回值**；官方"参数说明：无 / 返回值说明：无 / 约束说明：无"。`[官方]`
- **底层**：`ProfStartImpl()` → `bisheng::cce::metrics_prof_start()`，**只在 `__NPU_ARCH__ == 2201 || == 3101` 下编译进去**（2201 = Atlas A2 / 910B，3101 = 950 系）。⇒ **A2 在架构层面确实支持**，这是"A2 上能用"最硬的证据。`[官方源码]`
- **一次能开几个区间**：**API 层面没有区间 id，也没有嵌套语义** ⇒ `[推导]` **同一时刻只能有一个窗口**，`Start();Start();…Stop()` 这种嵌套没有定义。⇒ **"5 段一次测出来"用这个工具做不到**，必须**每段一次 launch**（这正是 §4 推荐"单二进制 + 运行期 stage"的原因：5 段 = 5 次运行，不是 5 个二进制）。
- **上板采集命令**：必须 `--aic-metrics=KernelScale[,其他指标]`（详见 §7）。

### 2.4 三个工具的对比与排序

| 维度 | A `PrintTimeStamp` | B `GetSystemCycle` | C `MetricsProfStart/Stop` |
|---|---|---|---|
| 给出**时间（µs）** | ✅ 打印 system cycle，自己除 50 | ✅ 直接返回 cycle | ❌ **不返回值**，时间只在 profiler 侧 |
| 需要自己解决输出通道 | ❌ 不用（框架替你打） | ✅ 要（GM 指针+容量+只让 block0 写） | ❌ 不用 |
| 一次性拿多段 | ✅ **13 枪一次运行全出** | ✅ 一次运行全出 | ❌ **无区间 id ⇒ 一段一次运行** |
| 自动带多核（straggler） | ✅ **每核各打一份**，天然逐核 | ❌ 要自己按核写不同 GM 槽 | ⚠️ 逐核 PMU 在 `L2Cache.csv` 里，但是**跨整个 kernel** 而不是段内 |
| 编译开关 | 需 `-DASCENDC_TIME_STAMP_ON` | 不需要 | 需 `--aic-metrics=KernelScale`；`ASCENDC_TRACE_ON` 只为插 NOP_BAR |
| 输出落点是否已知 | ✅ stdout/dump 文本，字段逐个有官方说明 | ✅ 你自己定 | ❌ **官方未写落哪个 CSV/列**（§3.5） |
| 每核 1 MB 风险 | 低（≈780 B） | 无 | 无 |
| 对流水扰动 | 小（一条 PIPE_S 读 + 打印） | **大（每次 `PIPE_BAR_ALL` 全排空）** | 中（`ASCENDC_TRACE_ON` 会插 5~6 条 `NOP_BAR`） |
| 能否同时给"段内 pipe 占比" | ❌ | ❌ | ✅ **这是它唯一不可替代的能力** |

**排序（针对"n=256 五段真实分账"这个目标）**：

1. **A `PrintTimeStamp`** —— 唯一同时满足"给出 µs""一次运行拿全部段""不用自己搬数""天然逐核"的工具。**这就是"最省事"的路。**
2. **B `GetSystemCycle`** —— 当 A 不可用（例如 dump 通道被占、或需要把 cycle 值喂进 kernel 内做运行期判断）时的等价替代；**但它引入 13 次全流水排空，测出来的分段和 A 的分段不是同一个东西**，两者必须交叉验证（§4）。
3. **C `MetricsProfStart/Stop`** —— **不要拿它当时间源**（无返回值、无区间 id、落点未知、官方连"约束说明"都写"无"）。它的正当用途只有一个：拿到某一段**内部的 pipe 占比与 stall 归因**，用来解释 A 测出来的那个 µs 到底花在哪种指令上。

---

## §3 `MetricsProfStart/Stop` 的准确签名（重点）

### 3.1 签名（已钉死，有官方出处）

```cpp
__aicore__ inline void MetricsProfStart()   // 无参、返回 void
__aicore__ inline void MetricsProfStop()    // 无参、返回 void
```

官方"参数说明 / 返回值说明 / 约束说明"三节**全部写"无"**，调用示例仅一行 `MetricsProfStart();`。
出处：`asc-devkit/docs/api/context/MetricsProfStart.md`（≈ 官方《Ascend C 算子开发接口》"调试接口-性能统计"章）。

> ⚠️ **这是本轮最重要的纠正**：`MetricsProfStart` **不接受任何名字/ID 参数**。任何"`MetricsProfStart(0)` / `MetricsProfStart("phase1")`"的写法都是**错的**（本仓 `LIT_MSOPPROF_MANUAL.md:696–711` 的伪代码里就有 `MetricsProfStart(0)`，该处必须改成无参）。

### 3.2 `KernelScale` 与它的关系

`KernelScale` **不是 API，是 msopprof 的一个 `--aic-metrics` 取值**（`prof_args.cpp` 里置 `metrics.isKernelScale = true`）。

官方原文（`msopprof_user_guide.md` 表 2）："使能算子 Kernel 侧指定代码段范围内的性能指标采集（KernelScale）。……需先配置 `--aic-metrics=KernelScale`，然后选其中的一项或多项算子性能指标……**指定代码段范围时，需要在算子 Kernel 侧对应的代码段前后进行设置**，具体设置请参见…… `MetricsProfStart` 和 `MetricsProfStop` 接口。"并明确"**仅 Atlas A3 / Atlas A2 / Ascend 950PR&950DT 支持**"。

⇒ 关系是**一对**：

| | 谁 | 干什么 |
|---|---|---|
| 采集开关 | `--aic-metrics=KernelScale[,...]` | 告诉 msopprof"按 kernel 内的窗口采"，并顺带选定窗口内要哪些指标 |
| 窗口边界 | `MetricsProfStart()` / `MetricsProfStop()` | 在 kernel 里画窗口 |

源码印证（`device_task.cpp::PreProcess`）：`if (metrics_.isKernelScale) { profMessage_.useProfileMode = true; }` —— KernelScale 打开的是**注入侧的 profile 模式**，随后 `ProfStub::InjectionEvent` 把带 `useProfileMode` 的消息下发给 kernel 侧的桩。

### 3.3 `ASCENDC_TRACE_ON` 是另一回事（别混）

`kernel_prof_trace.h` 里另有一个 `#ifdef ASCENDC_TRACE_ON` 块，定义
`ProfMarkEvent()`：按核型插 `NOP_BAR.V` / `NOP_BAR.M` / `NOP_BAR.MTE1` / `NOP_BAR.MTE2` / `NOP_BAR.MTE3`，以及 `PROF_START_EVENT = 0x80000000` / `PROF_STOP_EVENT = 0xc0000000`。
⇒ **这才是"让硬件真的把流水栅栏住再打标"的那一层**。若发现段边界明显错位（例如 S1 吃掉了 S2 的前半），先怀疑这里：**只定义 `--aic-metrics=KernelScale` 而不开 `ASCENDC_TRACE_ON`，窗口是"软"的**。→ `[推导]`，官方文档未把两者关系写明。
⇒ 同时这也是 §4 的第二个扰动源：`ASCENDC_TRACE_ON` 会**主动插 5~6 条 `NOP_BAR`**，必然改变被测代码的流水。

### 3.4 一次能开几个区间 / 有无上限

**API 层面查得到的事实**：没有 id 参数、没有"区间数"参数、没有嵌套语义、官方约束写"无"。
**⇒ `[推导]` 同一时刻只能有一个有效窗口；"每段一个窗口"要靠"每次运行只开一段"。**
**官方是否给了段数上限：查不到。** 上机 10 分钟可钉死（§8-V1）。

### 3.5 它输出在哪 / 有没有"耗时(us)"字段 —— **查不到，上机 10 分钟可钉死**

我这轮做了以下检索，**均未找到**"KernelScale 段落耗时(us)"的落盘定义：

| 已查 | 结果 |
|---|---|
| `msopprof_user_guide.md` 的 `--aic-metrics` 全表 | 只说明"采代码段范围内的指标"，**不列任何输出文件名/列名** |
| 全仓 `gh search code "KernelScale.csv"` / `"scale.csv"` | **0 命中** ⇒ 不存在以 KernelScale 命名的 CSV |
| `defs.h` | 只有 `KERNEL_SCALE = "kernelscale"`（是 metrics 键名，不是文件名） |
| `architecture.md` 指标表 | 只写"指定采集范围 / 上板" |
| `metric_data_handler.cpp` | 只在 `if (opType_ == OpType::MIX && !config.kernelScale)` 处影响 MIX 的解析分支；**没有新增"段耗时"列** |
| `storage_access.cpp` | `StorageAccessToJson(isKernelScale, isMemoryDetail)` ⇒ KernelScale 的数据流向 **JSON / MindStudio Insight 可视化**，不是 CSV |

**我的判断（`[推导]`，请上机验证）**：KernelScale 的输出很可能**不是**一个带 `(us)` 列的 CSV，而是
(a) 在**已有 CSV**（`PipeUtilization.csv` 等）里给每段一组行，或
(b) 只在 `--output` 目录的 JSON / Insight 视图里出现。
若是 (a)，段标识大概率与 `block_id` 同级（新增一列）；若是 (b)，**就没有任何 CSV 列名可引用**。

**⇒ 结论：不要把"数值化分段耗时"押在 KernelScale 上。** 时间用 A/B 测，KernelScale 只负责"段内 pipe 占比"。
**10 分钟钉死法**见 §8-V1。

---

## §4 探针会不会扰动测量

### 4.1 三个扰动源，量级与性质

| 扰动源 | 机制 | 量级 | 能否消除 |
|---|---|---|---|
| `PrintTimeStamp` 本身 | 一条 PIPE_S 取 cycle + 写 dump 缓冲（可能触发 `dcci`/cache 维护） | **未定量**；官方只说"会产生一定影响" | 只能**标定后扣掉**，不能消除 |
| `PipeBarrier<PIPE_ALL>`（B 工具） | 排空 V/M/MTE1/MTE2/MTE3 五条流水 | **最大**；每个边界一次 | 不能消除；只能用 A 做交叉验证 |
| `ASCENDC_TRACE_ON` 的 `NOP_BAR` | 5~6 条显式栅栏 | 中；只在 C 工具 | 不开就不存在 |
| 46 次额外 `descId` 常量 | 常量立即数，无运行时开销 | ≈0 | — |
| 打点导致寄存器压力上升 / unroll 变化 | 编译器调度变化 | **不确定，可能是最阴的** | 只能靠"同一二进制 + 运行期开关"消掉 |

### 4.2 硬结论：**绝不能编 K 个变体，必须单二进制 + 运行期标量开关**

理由（两条都是真实的坑）：

1. **DCE 坑**：若用编译期宏包段，`PROF_MARK` 展开成 `((void)0)` 后，编译器可能把被测代码段整段删掉/重排，**你测的已经不是被测对象**。
2. **扰动坑**：编 K 个变体 ⇒ K 次不同的寄存器分配与指令调度 ⇒ 段与段之间的差异里混入了"编译差异"，**无法用差分法扣掉**。

**可用的运行期开关（已核实为零改动 host）**：`tilingData.maxSweeps` 与 `tilingData.tol` 在本 kernel 里**被读进来后立刻 `(void)` 掉、全程未使用**（`:7160/:7161` 读，`:7249/:7250` `(void)maxSweeps; (void)tol;`）。
⇒ 直接把 `maxSweeps` 当 `stage`（0..13）用：**改 host 下发的 tiling 值即可切换打点档位，kernel 侧不重编、缓存全复用。**
⚠️ 交付前必须把这一处恢复（探针件不进包），且**若将来 host 真用上了 `maxSweeps`**，此路失效——所以要留注释。

配套写法（**关键**：`if` 必须能被编译器看到"不知道 stage 的值"，才能保证代码段两侧都在）：

```cpp
const int64_t stage = tilingData.maxSweeps;   // 运行期，不透明
if (stage >= 1) PROF_MARK(0x10001);
```

### 4.3 差分法：怎么证明"打点没改变结论"

**线性性检验**。设 `nT` = 打点枪数，`T(nT)` = 整 kernel 的实测耗时（取 `PipeUtilization.csv` 的 `aiv_time(us)`，或墙钟）。做四档：

| 档 | 枪数 `nT` | 内容 |
|---|---|---|
| T0 | 0 | 基线（`stage=0`，一条打点都不执行） |
| T1 | 6 | 5 段（S5 不拆） |
| T2 | 7 | 6 段（S5 拆 a/b） |
| T3 | 13 | 13 边界（含 4 层 merge 与 S2 置换） |

拟合 `T(nT) = T₀ + nT·δ`：

- **`R² > 0.99` 且 `δ/T₀ < 3%`** ⇒ 打点是**加性、可扣除**的。每段修正值 `Sᵢ_corrected = Sᵢ − δ`，并给出误差带 `±δ`。**这是"五段 vs 四段结果一致"的定量判据。**
- **`R²` 差 / `δ` 逐枪递增** ⇒ 打点之间**互相干扰**（例如缓存、ICache、dump 缓冲竞争）。此时**只能信 T0 的总数**和**最粗的那一档（T1）**；细分的 4 层 merge 数字**不可用**。
- **`T3` 比 `T0` 慢 >30%** ⇒ 探针件与线上件已不是同一程序，**所有百分比结论必须显式声明"探针口径"**，并同时报 T0 总数。

另外两个必做对照（不用改 kernel）：

1. **A 与 B 交叉验证**：同一档（如 T2）分别用 `PrintTimeStamp` 与 `GetSystemCycle+PipeBarrier<PIPE_ALL>` 各跑一次。**若 B 的 S1..S5 与 A 的差异 >15%**，那就是 `PIPE_ALL` 排空的代价，**以 A 为准**（A 的栅栏更轻）。
2. **主频反算**：任何一次采集后，立即算 `aiv_total_cycles / aiv_time(us)`，应在 **1800 MHz ± 5%**。若显著低于 1800 ⇒ 采集时没升频（`--warm-up` 不够），**这一轮的 µs 全部作废**，不要进文档。

---

## §5 与 `EIGH_PHASE_STATS` 的关系（最省事的路优先）

### 5.1 仓库里已经有 `EIGH_PHASE_STATS` —— 但它**不是 kernel 的东西**

| 事实 | 证据 |
|---|---|
| 它是 **PC 侧 shim 的环境变量** | `tools/hostsim/kernel_operator.h:172–175`：`inline bool HsStatsOn() { static const bool on = (std::getenv("EIGH_PHASE_STATS") != nullptr); return on; }` |
| 它由 **host_main 的报表**消费 | `tools/hostsim/host_main.cpp:235`：`if (std::getenv("EIGH_PHASE_STATS") != nullptr) { ... [PHASE] 表 ... }` |
| **审计的 kernel 里一个字节都没有** | `grep -E 'M1DAL_PROF\|HsPhase\|PHASE_STATS' work\w607\pkg_vT\op_kernel\linalg_eigh.cpp` ⇒ **0 命中** |
| 它的 16 相位表**从未被填充** | `HsThreadCtx::phase` 只在 `HsSlot()` 里 `c->phase = 0;`（`:144`），**全仓没有任何代码给它赋过非 0** ⇒ 所有计数永远落在 `phase 0` ⇒ 表里只有一行 `0 copy+triangle`，其余 15 行 `continue` 掉 |
| 它输出的是**指令计数**，不是时间 | `est = 2·vecOps + vecElems/64 + ubget + ubset + gmget + gmset`（`host_main.cpp:243–245`） |

**⇒ 对"n=256 上为什么不输出"的回答**：**它在 n=200 上也没输出分段。** n=256 不是特例。现在打开它，得到的是**整个 kernel 一行的总计**，5 段全是 0。

### 5.2 `n=200` 那份"有账"是怎么来的

**不是** `EIGH_PHASE_STATS`，是 **`work\w525\_fnprof.py`**：

1. 用**逐调用点插桩**的模板 `work\w524\core\prof2.tmpl.cpp` 重编 kernel：每个 AscendC 原语都被换成 `Hp<N>(__builtin_LINE(), ...)`，调 `HsSiteAdd(opId, line, count)`，计数器按**源码行号**建桶（`work\w520\hs\kernel_operator.h:182–189`，`HS_NSITE 9000`）。
2. 运行后按 `site → 所属函数名`（正则 `segmap()`，`_fnprof.py:62–69`）聚合，得到**每个 `M1D*` 函数的语句数**。
3. 乘**一个常数**：`NL = 0.0246` µs/语句（`_fnprof.py:22`），注释原文：**"n≤64 且 lanes≤64 时满价"**。
4. 输出一张按函数排序的表（函数 / 语句数 / 占比 / 微秒）。

**⇒ 所以 n=200 的"账"= 语句数 × 常数，是模型不是实测**，而且那个常数**被作者自己标了适用域 `n ≤ 64`**。在 n=256 上直接沿用 24.6 ns 是**外推**，且方向未知（n=256 的向量语句 lanes 更长、标量语句没变，两类语句的单价必然不同）。**这正是"所有结论建立在模型上"的准确出处。**

### 5.3 能不能把 n=200 的机制接到 n=256 上？

分两个层面回答：

**(a) 语句数层面——能，而且今天就能跑，5 分钟。**
`_fnprof.py` 对 n 没有门槛，理论上 `py -3 work\w525\_fnprof.py <pkg> 256` 就出表。但有两个前提必须先验证，否则结果无意义：
- `work\w520\hs` 是 w520 时代的 shim，**与本 w607 kernel 的 API 可能已经漂移**（该 kernel 用了 `Kf_TC`/`Wout`/`gsec`/`kBackW` 等较新形态）；编不过就需要先在 `ref\research\` 下做一份本地 shim 适配。**本 agent 未执行（只读范围 + 不提交），这一步留给实现者。**
- `segmap()` 只认 `M1D\w+` 的函数名，且**按"行号落在哪个函数定义之后"归属**——它**无法**把 `M1DDlaed3` 内部的语句归到"第 3 层合并"，因为 4 层共用同一批源码行。⇒ **语句数口径天然拿不到"4 层各占多少"**。

**(b) 时间层面——不能。** 语句数永远不是 µs。要 µs 必须上 A2。

### 5.4 最省事的路（按"省事程度"排序）

| 排名 | 做法 | 成本 | 拿到什么 | 代价/限制 |
|---|---|---|---|---|
| **1** | **`PrintTimeStamp` + 13 个 descId + `maxSweeps` 运行期开关**（§2.1 / §4.2） | **1 次编译 + 1 次上板采集** | **n=256 真实 µs × 6 段 × 4 层 merge × 每核** | 需 `-DASCENDC_TIME_STAMP_ON`；需上板；需标定 δ |
| 2 | `GetSystemCycle` + `PIPE_ALL`（§2.2） | 同上 + 自己搬 GM | 同上，但被 13 次全排空污染 | 需改 tiling 加 GM 输出区（或复用 `redGm`） |
| 3 | `--aic-metrics=KernelScale` + `MetricsProfStart/Stop`（§2.3/§3） | **5 段 = 5 次采集** | 段内 pipe 占比与 stall 归因 | 无时间字段、落点未知、段无 id |
| 4 | hostsim 逐函数**语句数**（`_fnprof.py` 口径） | **约 5 分钟，零上板** | 五段的**相对占比**（不是 µs） | 单价常数对 n=256 无效；拿不到 4 层分裂；需先修 shim 兼容 |
| 5 | `EIGH_PHASE_STATS=1` | 0 | **只有一行总计** | 相位位全是 0 ⇒ **拿不到分段，别浪费时间** |

> **推荐组合**：先做 4（5 分钟，拿到"哪段大"的粗排序，且能立刻发现 S5 被低估这类结构问题），再做 1（一次上板把 µs 钉死）。**不要**先做 3，也不要做 5。

---

## §6 六问

### Q1：n=256 上真的 82% 在 D&C 吗？仓库里有任何**已有的**数字支持这个 82% 吗？

**答：没有任何实测支撑。** 我把仓里所有 `82%` 的出处逐条查了，三处都不是这个意思：

| 出处 | 那个 82% 到底是什么 |
|---|---|
| `LIT_ASCEND_PERF.md:330` | 一行 PipeUtilization 样例数据：`vector0 \| 9.293889 \| 16729 \| 0.820904 \| 0.410452` —— 这是某个 `vec_ratio` 类比值 **0.82**，与 D&C 无关 |
| `LIT_MSOPPROF_MANUAL.md:17 / :551 / :619 / :1017 / :1034` | 全部以**待验证假设**的口吻出现（"标量语句是否吃掉 82%"），并**明确写"上板 Source 热点图做不到"**，必须靠 simulator 的 `core*_code_exe.csv` |
| `LIT_PAR_TRIDIAG.md:584` | "**254 次屏障**仍然吃掉 82% 的时间" —— 讲的是**屏障成本模型**，不是 D&C 占比 |

**仓里唯一与 n=256 有关、且带具体百分比的数字是 59%，在 kernel 注释里**：

> `:7275`（原注释）："……而且 **59% 的 D&C 段（`M1DScaleAndDlaed0`）** 在 `if (sub == 0)` 之下根本没并行。"

它是**代码注释**（作者写它时大概用的是 §5.2 的语句数口径），**不是实测**，且说的是"D&C 占 59%"而不是 82%。
⇒ **探针一跑就能定案；在此之前，请把 82% 全部降级为"待测假设"，59% 也只能当"注释级线索"。**

### Q2：`aiv_time(us)` 逐核 + `L2Cache.csv` 的 `block_id` 能不能直接量 straggler？给具体列名。

**能，今天就能量，不需要任何 kernel 改动。** 具体列名（`[官方]`，`msopprof_performance_data.md` 表 §L2Cache / PipeUtilization）：

| 列名 | 含义 |
|---|---|
| `block_id` | Task 运行切分数量，对应 Task 配置的核数 |
| `sub_block_id` | 每个 block 的名称与序号（如 `vector0`） |
| `aiv_time(us)` | **该 block 在每一个 AI Vector Core 上的执行时间** |
| `aiv_total_cycles` | 同一核的 cycle 数（用它与 `aiv_time` 反算主频） |

判据（`[推导]`，官方未给健康阈值）：

```python
# 逐核：同一 sub_block_id 下按 block_id 分组
t = df["aiv_time(us)"]                       # 每核一行
straggler_ratio = t.max() / t.median()       # >1.10 就有真 straggler
imbalance       = (t.max() - t.min()) / t.max()
```
- **n=256 的预期**：`batch=4`、`blkNum=40`、`batchStride=40` ⇒ **只有 `block_id 0..3` 有活**，`4..39` 的 `aiv_time` 应≈0。这时 `straggler_ratio` 会**爆表但不是坏事**（是"4 核干活 36 核围观"的实相）。⇒ **必须先按"是否有活"分组再比**，否则这个指标在 n=256 上没有意义。
- 真正该看的是 **"有活的 4 个核之间"** 的离散度，以及 `aiv_time` 与墙钟的差（后者=启动税）。

### Q3：`Occupancy` 的 `0.6` 阈值对我们意味着什么？

**官方定义（逐字）**：`--aic-metrics=Occupancy` 会对"各物理核之间……耗时、数据吞吐量及 Cache 命中率"分别对比，"采用 **z-score + sigmoid** 对负载数据进行归一化处理，并以 **0.6 作为阈值判断核心负载是否处于均衡状态**，命令行界面会给出相应的调优建议"。

⇒ 三条具体含义：

1. **`0.6` 不是"性能 60%"，是"归一化后负载分数的分界"**。它是**核间均衡性**判据，不是绝对性能判据。**不要**把它读成"我们只用到 60% 算力"。
2. **对我们的现状，n=256 必然判"不均衡"，而且原因是结构性的、不是调优能修的**：§6-Q2 已算清，40 个 AIV 里只有 4 个有活（`batch=4`）。z-score 会把那 4 个核打成强正偏、36 个核打成负值，sigmoid 后绝大多数落在 0.6 以下 ⇒ **工具会建议你"均衡负载"，而唯一能均衡的办法是打开并行——但 `parOk` 在 n=256 上恒 `false`**（`:7286`，要求 `n2Ub` 即 `n ≤ 200`）。
3. **⇒ 正确用法**：不要拿 n=256 的 Occupancy 结论去调 kernel，拿它去**量化"打开 40 核并行能拿回多少"**——即 `1 / (有活核数/总有活核数)`。当前 n=256 的理论上限就是 **批内 4 路（batch=4）**，跨批没有并行（`batchStride=blkNum`）。这也解释了为什么"并行上限 1.19×"这类结论**只能是模型**：分母（真实单核耗时）从来没测过。

### Q4：S1 到底有多大？（谁最容易吃掉被误算成 "D&C" 的时间）

`M1DTridiagBulkF32`（:6670–6860）在 n=256 上跑的是**带 accNext 缓列的 UB 分块**（`:6846–6859` 那段两层循环：外按 `rowsPerTile`、内逐行 `tf_get`），每行要 `2n` 次标量读 + `n` 次 `tf_set`。⇒ **S1 内部就有 `O(n²)` 级标量访问**，且 `:6887` 的注释明说它只在 `n==64` 时被 `M1DTridiagQ` 替代。**这类"向量化函数里混着大段标量收尾"的段落，正是"标量吃掉 82%"这类说法的现实来源**——但它属于 S1，不属于 S2。⇒ 打点必须把 S1 与 S2 分开，否则两者会被合并成一个假的"D&C 大头"。

### Q5：为什么 `n²` 清零与输出写出必须单列成 S5a / S5b？

- `:7575` `if (n > 100) for (z=0; z<n*n; ++z) tf_set(tGm, ZB+z, tf_mk(0))` —— n=256 时 **65 536 次 GM 标量写**。
- `:7603–7612` 符号规范化 —— **65 536 次 GM 标量读** + 条件翻列（最多再 65 536 次写）。
- `:7623–7632` 输出写出 —— **65 536 次 `Q.SetValue`** + **256 次 `DataCopyPad`** + **512 次 `SetFlag/WaitFlag`**。

三段合计 ≈ **20 万次标量 GM 操作**。按 §5.2 那个 24.6 ns 的常数，量级 ≈ **4.9 ms**——**而 n=256 的真实总耗时量级是几毫秒**（`W571y_LAUNCH_TAX_PROBE.md` 引用的 `+4 034 µs @n=256` 是单一项税款）。⇒ **S5 极可能是最大的一段，且完全不在"D&C"里。** 若把它漏掉，D&C 的占比会被严重高估。**这不是理论担忧，这是"82%"最可能的成因。**
（上面 4.9 ms 是 `[推导]`+外推常数，**必须实测替换**——但这恰好说明 S5 必须先单列出来。）

### Q6：`FetchTimeStamp`/`PrintTimeStamp` 的"每核 1 MB"会不会成为限制？

不会（§2.1 已算：13 枪 ≈ 780 B）。**真正的限制是另一个**：官方同时写了"使用自定义算子工程进行工程化算子开发时，**一个算子所有使用 Dump 功能的接口在每个核上 Dump 的数据总量不可超过 1 MB**"——即 1 MB 是**整个算子所有 dump 接口共享**的额度，不是 PrintTimeStamp 独占。本 kernel 若已有别的 `printf`/`DumpTensor`，要先把它们的额度算进去。超了的行为是**静默丢弃**，不报错。

---

## §7 一份可直接照做的执行清单

> 全程**只读 kernel**；探针件放在**新目录**（如 `ref\research\w571y_phprobe\pkg\`），**不进交付包、不提交**。

### Step 0：准备工作区（不动原包）
```powershell
Copy-Item -Recurse D:\cann2026\work\w607\pkg_vT D:\cann2026\ref\research\w571y_phprobe\pkg_base
```
记下基线 md5，交付前用它验证"原包未被动过"：
```powershell
(Get-FileHash D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp -Algorithm MD5).Hash
# 期望 58DCFC508C1DEF90DC5311B3D8998AEF
```

### Step 1：插 13 枪（按 §1.4 的**行号从大到小**顺序插）
只插标记、不动逻辑。插完自检三件事：

1. `grep -c "PROF_MARK" ` 应为 **13 处源码位置**（其中 `0x110+curlvl` 那处一行管 4 层）。
2. **没有一处标记落在内层循环体里**（尤其别落进 16 个叶、别落进 `for k2 = 1..n`）。这是 1 MB 静默丢包的唯一诱因。
3. `PrintTimeStamp` 的每个 id **都 > `0xffff`**（用 `0x10001..0x10023`）。

### Step 2：编译（两个开关都要）
```bash
# 关键：-DASCENDC_TIME_STAMP_ON 才有打点；-g 供 Source 热点图用（可选）
ccec ... -DASCENDC_TIME_STAMP_ON -O2 -g ...
```
> n≤64 的格若也要测，另编一份（那是 AIV_ONLY，与 n>64 的 MIX 形态不同任务类型）。

### Step 3：一次采集跑完 4 档（T0/T1/T2/T3）
**每个 stage 用同一二进制、只改 host 下发的 `maxSweeps`**（§4.2）。命令模板（**所有 flag 都在 `./app` 之前**）：

```bash
APP=./eigh_main
ARGS="256 4 0"                     # n batch uplo —— 换成你们 main 的真实参数序
OUT=$HOME/prof/eigh_n256

for STAGE in 0 6 7 13; do
  # stage 通过 tiling 传进去：改 host 侧 LinalgEighTilingData.maxSweeps = $STAGE
  msopprof \
    --output=${OUT}_s${STAGE} \
    --aic-metrics=KernelScale,PipeUtilization,L2Cache,MemoryUB,ResourceConflictRatio \
    --kernel-name=linalg_eigh \
    --warm-up=40 \
    --launch-count=20 \
    --launch-skip-before-match=0 \
    --replay-mode=kernel \
    --mstx=off \
    --dump=off \
    --kill=off \
    ${APP} ${ARGS}
done
```

**硬纪律（每一条都有出处，违反即静默失败）**：

| 纪律 | 理由 |
|---|---|
| **所有 flag 放在 `${APP}` 之前** | `parser.h` 遇到第一个非 `-` token 就停止解析，**后面的全喂给 app ⇒ 静默不采集** |
| **不要用 `--application=`** | 它会**静默丢掉尾部参数** |
| `--warm-up=40`（≥30） | 默认只有 **5**；910B 升频要 **~25 次 launch**（本仓标定：第 1–5 次 14.0–14.9 µs，第 6–21 次 7.2–7.5 µs，第 26 次起 4.3–4.5 µs） |
| `--launch-count=20` | 默认只有 **1**，不改等于没测 |
| **不写 `--ascendcl` / `--sys-hardware-mem`** | 这两个在 msopprof 与当前 msprof 里**都不存在**，写了**硬报错** |
| **不写 `PipeTimeline` / `InstrTimeline` / `PcSampling`** | A2 上**硬报错**（`Unexpected argument in --aic-metrics, maybe in wrong soc platform`），不是静默忽略 |

### Step 4：采完**先反算主频**，再信任何 CSV
```python
import pandas as pd
pu = pd.read_csv(".../PipeUtilization.csv")
f  = pu["aiv_total_cycles"] / pu["aiv_time(us)"]       # 应 ≈ 1800 (MHz)
print(f.describe())
assert 1700 < f.median() < 1900, "没升频 ⇒ 本轮 µs 全部作废"
```

### Step 5：出五段账
```python
# 1) 从 dump 文本抽每核每个 descId 的 timeStamp
#    descId is 0x10001, rsv is 0, timeStamp is 13806084506158, pcPtr is ..., entry is 0.
import re, numpy as np
pat = re.compile(r"descId is (\d+),.*?timeStamp is (\d+)")
rows = [ (int(a), int(b)) for a, b in pat.findall(open("dump_0x10001.txt").read()) ]
# 2) 同核内做差 → Δcycle → /50 得 µs
SEG = { "S5a": (0x10002,0x10001), "S1": (0x10003,0x10002),
        "S2":  (0x10004,0x10003), "S3": (0x10005,0x10004),
        "S4":  (0x10006,0x10005), "S5b":(0x10007,0x10006) }
# 3) 4 层 merge：id = 0x10100 + curlvl，两两做差
# 4) 修正：Sᵢ -= δ（δ 来自 Step 3 的 T0..T3 线性拟合，§4.3）
```

### Step 6：三个必须一起报的数字
1. **T0 的总 aiv_time(us)**（基线，未插探针口径）。
2. **五段及其百分比（含修正与误差带 ±δ）**。
3. **`max(aiv_time)/median(aiv_time)` 分组后的 straggler 比**（§6-Q2，必须先按"是否有活"分组）。

### Step 7：回滚与交付
- 探针目录整体留在 `ref\research\` 下，**不进包、不提交**。
- 复核原包 md5 仍为 `58DCFC508C1DEF90DC5311B3D8998AEF`。

---

## §8 未证实清单

| # | 未证实项 | 为什么没钉死 | **上机 10 分钟怎么钉死** |
|---|---|---|---|
| V1 | **KernelScale 的段数据落哪个 CSV/哪一列？有没有"耗时(us)"字段？** | 官方文档、`msopprof_user_guide.md`、`architecture.md` 均未列；全仓无 `KernelScale.csv`；数据流向 JSON/Insight（`StorageAccessToJson`） | 跑一次 `--aic-metrics=KernelScale,PipeUtilization`，kernel 里只框**一段**（如 S2），然后 `ls -R $OUT`：**先看有没有新文件**；再对 `PipeUtilization.csv` 做 `head -1` 看列名，与**不框**的那次逐列 diff。有新列/新行即答案 |
| V2 | **一次能开几个区间？有无上限？** | API 无 id、无计数参数，官方"约束说明：无" | 在同一 kernel 里连开 2 段（`Start();A;Stop();Start();B;Stop();`），看是否报错 + 输出里有几组段数据 |
| V3 | **`PrintTimeStamp` 是否受 PIPE_S 约束 / 需要前置换栅栏** | 官方"约束说明"只写"仅上板/不入图/1 MB"，**未提 PIPE_S** | 同一段分别用"前加 `PipeBarrier<PIPE_ALL>`"与"不加"各跑一次，看 Δcycle 差是否 >2 个 tick（20 ns×2） |
| V4 | **`PrintTimeStamp` 让 kernel 慢多少（定量）** | 官方只有定性："会产生一定影响，生产环境建议关闭" | §4.3 的 T0/T1/T2/T3 线性拟合，δ 即单项代价 |
| V5 | **`ASCENDC_TRACE_ON` 与 `--aic-metrics=KernelScale` 是否必须同时开** | 源码里是两套机制（`NOP_BAR` vs `useProfileMode`），官方未写关系 | 开/不开 `ASCENDC_TRACE_ON` 各跑一次，比段边界是否对齐（例如 S1 的 µs 是否跨进 S2） |
| V6 | **n=256 的真实五段 µs** | 本文的职责是设计探针，不是替代上机 | 按 §7 全流程 |
| V7 | **`redGm`（=`gmQ + n*n`）在 n=256 上是否真可安全复用为探针输出区** | 静态分析支持：n=256 恒 `nSub==1` ⇒ `M1DTridiagPar`（唯一 `redGm` 使用方）不被调用；但 **host 侧 Q 缓冲是否按 ≥2n² 分配，本 agent 未验证**（只读范围） | host 侧一行 `printf` 打出 `currentWorkspace` 各段大小，或干脆改用 `GetUserWorkspace` 的尾区 |
| V8 | **`_fnprof.py` 的 w520-shim 能否直接编过 w607-kernel** | 未执行（需在 `ref\research\` 建 shim 适配目录，且本 agent 不写实现） | 在副本目录里跑一次，看编译错误行号；大概率需补几个 shim 符号 |
| V9 | **kSmlsiz=25 ⇒ subpbs=16 / 4 层** | 这是我从 `:3014`（`kSmlsiz = 25`）与 `:3037–3043` 的折半循环**手算**的，未上机 | 在 `:3046` 后 `printf` 一下 `subpbs`（或打点一枪带 `subpbs`），n=256 应为 **16** |

---

## §9 来源表

| # | URL | 类型 | 它坐实了什么 |
|---|---|---|---|
| S1 | <https://github.com/ckorikov/asc-devkit/blob/master/docs/api/context/MetricsProfStart.md> （同源镜像 `gitcode.com/Ascend`） | **官方**（asc-devkit 文档） | `MetricsProfStart` 签名 `__aicore__ inline void MetricsProfStart()`；**参数/返回值/约束均"无"**；产品表 A2/A3/950 全 √；功能描述"在 kernel 侧代码段前后设置来指定调优范围" |
| S2 | <https://github.com/ckorikov/asc-devkit/blob/master/docs/api/context/MetricsProfStop.md> | 官方 | `MetricsProfStop()` 无参无返回（配对使用） |
| S3 | <https://github.com/ckorikov/asc-devkit/blob/master/impl/basic_api/kernel_prof_trace.h> | **官方源码** | `ProfStartImpl()` → `bisheng::cce::metrics_prof_start()`，**仅 `__NPU_ARCH__ == 2201 \|\| 3101`**（2201=A2）⇒ A2 架构级支持的最硬证据；`ASCENDC_TRACE_ON` 才有 `NOP_BAR.V/.M/.MTE1/.MTE2/.MTE3` 与 `PROF_START_EVENT=0x80000000` / `PROF_STOP_EVENT=0xc0000000` |
| S4 | <https://github.com/ckorikov/asc-devkit/blob/master/impl/basic_api/kernel_prof_trace_intf_impl.h> | 官方源码 | `MetricsProfStart() { ProfStartImpl(); }`（无参转发，二次确认签名） |
| S5 | <https://github.com/ckorikov/asc-devkit/blob/master/docs/api/context/PrintTimeStamp.md> | **官方** | 签名 `__aicore__ inline void PrintTimeStamp(uint32_t descId)`；**需 `-DASCENDC_TIME_STAMP_ON`**；打印 `descId/rsv/timeStamp(当前系统 cycle)/pcPtr/entry`；**每核 1 MB 上限，超了"数据不会被打印"**；`[0,0xffff]` 为内部保留 id；"开启后会对算子性能产生一定影响，生产环境建议关闭" |
| S6 | <https://github.com/ckorikov/asc-devkit/blob/master/docs/api/context/GetSystemCycle%28ISASI%29.md> | **官方** | 签名 `__aicore__ inline int64_t GetSystemCycle()`；"**time = cycle数/50 us**"（⇒20 ns）；**"该接口是 PIPE_S 流水，若需要测试其他流水的指令时间，需要在调用该接口前通过 PipeBarrier 插入对应流水的同步"**，官方示例用 `PipeBarrier<PIPE_ALL>()` 前后各一次；A2 √ |
| S7 | <https://github.com/ckorikov/asc-devkit/blob/master/impl/basic_api/kernel_operator_sys_var_intf_impl.h> | 官方源码 | `GetSystemCycle() { return GetSystemCycleImpl(); }`（返回值类型二次确认 `int64_t`） |
| S8 | <https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md> （表 2 `--aic-metrics`） | **官方文档** | `KernelScale`="对 kernel 侧指定代码段范围进行调优，需先配置 `--aic-metrics=KernelScale`，再在 kernel 侧代码段前后用 `MetricsProfStart/Stop`"；仅 A2/A3/950 支持；`Occupancy`="z-score+sigmoid 归一化，**以 0.6 作为阈值判断核心负载是否均衡**"；`PipeTimeline/InstrTimeline` 仅 950 |
| S9 | <https://github.com/Ascend/msopprof/blob/master/csrc/op_profiling/profiling/device/run/device_task.cpp> | **官方源码** | `if (metrics_.isKernelScale) { profMessage_.useProfileMode = true; }` ⇒ KernelScale 打开的是一套"profile 模式"注入，而非普通指标采集；`ascendcl`/`sys-hardware-mem` 不在解析器内 |
| S10 | <https://github.com/Ascend/msopprof/blob/master/csrc/op_profiling/profiling/device/data_parse/metric_data_handler.cpp> | 官方源码 | `if (opType_ == OpType::MIX && !config.kernelScale)` ⇒ kernelScale 只改变 MIX 的解析分支，**未新增"段耗时"列**（V1 的负面证据） |
| S11 | <https://github.com/Ascend/msopprof/blob/master/csrc/op_profiling/common/defs.h> | 官方源码 | `KERNEL_SCALE = "kernelscale"`（是 metrics 键名，**不是输出文件名**） |
| S12 | <https://github.com/Ascend/msopprof/blob/master/docs/zh/development_guide/architecture.md> | 官方文档 | 指标表：`KernelScale`＝"指定采集范围"，落点"上板" |
| S13 | `D:\cann2026\tools\hostsim\host_main.cpp:235–260`、`:243–245` | **本仓源码（一手）** | `EIGH_PHASE_STATS` 是 hostsim 环境变量；16 相位表；`est` 复合指标公式 |
| S14 | `D:\cann2026\tools\hostsim\kernel_operator.h:172–198`、`:309–310`、`:336–347` | 本仓源码 | `HsStatsOn()` 读 `EIGH_PHASE_STATS`；`c->phase` 只在 `:144` 被 `=0` ⇒ **相位位永远 0**；字段映射：`HsAdd(0)=ubget`(LocalTensor::GetValue)、`(1)=ubset`、`(2)=gmget`(GlobalTensor::GetValue)、`(3)=gmset`、`(4)=vecElems`、`(5)=vecOps` |
| S15 | `D:\cann2026\work\w525\_fnprof.py:22,62–69,103–110` | 本仓源码（项目文件） | n=200 的"账"＝逐函数语句数 × `NL=0.0246` µs/语句；注释"n≤64 且 lanes≤64 时满价"；`segmap()` 按函数名归属 ⇒ 拿不到分层 |
| S16 | `D:\cann2026\work\w524\core\prof2.tmpl.cpp:23–43,45–` | 本仓源码 | 逐调用点插桩：`Hp<N>(__builtin_LINE(), ...)` → `HsSiteAdd(opId, site, count)`，按**源码行号**建桶 |
| S17 | `D:\cann2026\work\w520\hs\kernel_operator.h:182–207` | 本仓源码 | `HS_NSITE 9000`；`HsSiteOps/HsSiteRep/HsSiteEle/HsSiteGet/HsSiteSet/HsCopyIn/HsCopyOut` |
| S18 | `D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp`（行号见正文） | **审计对象** | S1–S5 边界；`kSmlsiz=25`(:3014)；`dlaed0` 展平结构(:3035–3187)；`n2Ub`(:7177)/`parOk`(:7286) 闸门；`:7582` 死对称化；`:7575`/`:7603`/`:7623` 的 `n²` 操作；`:7275` 的 **59%** |
| S19 | `D:\cann2026\ref\research\LIT_MSOPPROF_MANUAL.md`（§1.2 表、§1.5、§4.1、§5、§8 表 2） | 本项目前序文献轮（含官方 URL） | msopprof 19 个 flag 白名单；`--warm-up` 默认 5；`L2Cache.csv` 的 `block_id`/`sub_block_id`/`aiv_time(us)`；`PipeUtilization.csv` 的 `aiv_scalar_vector_stall_time`/`aiv_scalar_stall_by_ub_time`/`aiv_scalar_wait_ib_time`；主频反算 1800 MHz |
| S20 | `D:\cann2026\ref\research\W571y_LAUNCH_TAX_PROBE.md:23,134,166` | 本项目前序轮 | n=256 无 40 核路径（`parOk` 要求 `n≤200`）；`--warm-up` 需 ~25 次 launch 才升频；`+4 034 µs @ n=256` 是单一项税款 |

> **镜像与抓取说明**（供复核）：`hiascend.com` 是 JS 空壳，本轮的官方文档一律走 `raw.githubusercontent.com/ckorikov/asc-devkit/master/...`（`gitcode.com/Ascend` 的同源镜像）与 `raw.githubusercontent.com/Ascend/msopprof/master/...`。所有 `.pdf` 的 `web_fetch` 返回空 body，因此未引用任何 PDF。`gh` 用法示例：`gh search code "MetricsProfStart" --limit 15`、`gh search code "PrintTimeStamp" --repo ckorikov/asc-devkit --limit 10`、`gh search code "KernelScale" --repo Ascend/msopprof --limit 20`。

---

### 一句话交代给实现者
**先把 S5a/S5b 单列**（它极可能最大，且最容易被误算进 D&C），**再把 S2 拆成「叶 vs 4 层合并 vs 置换」**（因为 `dlaed0` 是展平的，一行 `PROF_MARK(0x10100+curlvl)` 就够），**用 `PrintTimeStamp` 而不是 `MetricsProfStart/Stop` 当时间源**，**单二进制 + `maxSweeps` 当运行期开关**，最后用 **T0/T1/T2/T3 的线性拟合**证明探针没改变结论。**82% 在这之前只是假设；仓里唯一带数字的 n=256 线索是注释里的 59%。**
