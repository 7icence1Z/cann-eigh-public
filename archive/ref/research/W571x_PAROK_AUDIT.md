# W571x · `parOk` 只读审计：`blkNum % batch == 0` 到底卡住了什么

> 审计对象：`D:\cann2026\ref\big2`（交付包，只读，**未修改一个字节**）
> 方式：只读 + 只 grep，全部结论带 `文件:行号`；**本文档是本次唯一的产出文件**。
> 时间：2026-11-03。真实判题形状取已反推确认的 `(16,1) (64,4) (256,4) (15,1) (50,3) (200,3)`。

---

## §0 六行摘要（每行一个可直接行动的结论）

1. **`parOk` 原文确含整除要求**：`blkNum % batch == 0 && blkNum / batch >= 2`（`op_kernel/linalg_eigh.cpp:6939-6940`），且第一项是 `n2Ub`（只有 `64 < n <= 200 且 n % 8 == 0` 才真，`:6830-6831`）。
2. **n=200 那两格确实被 `40 % 3 = 1` 卡住**：`blockDim = 40`（`op_host/linalg_eigh.cpp:139,141`）、`parOk = false` → 每矩阵只分到 **1 个核**，`sub = 0`、`nSub = 1`（`:6942-6944`），37 个核整轮空转。
3. **但 n=50 那两格不是被整除卡住的**：n=50 走 `aLine` 快路、`n2Ub == false`（`:6821,6830`），**即使 40 % 3 == 0 也永远进不了并行分支**——它根本没有"矩阵内多核"的实现。
4. **"退回串行"的真实含义是"矩阵内串行、矩阵间仍并行"**：`batchStart = blkIdx, batchStride = blkNum`（`:6944-6945`）使 batch=3 时核 0/1/2 各扛一个矩阵同时跑，所以损失只是 **每矩阵 ~1.6~1.9× 的核内加速**，不是"整格白丢 1/3 分"（量化见 §3.1：约 +1~+1.8 分，不是 +9.6 分）。
5. **最小安全修法 = 把整除放宽成上取整**（只改 `:6939-6942` 三行，`blockDim` 保持 40）；**改 `blkNum` 到 39/42 是硬红线**（`SetBlockDim == GetCoreNumAiv() == 40` 是 `SyncAll` 的 P1 前置，违反=永久挂死，`:3206`）。
6. **两处已知错误全部确认**：`tools\hostsim\judge.py:126-127` 写成 `(64,1)…(200,2)`（应为 `(64,4)…(200,3)`，`run.py:56-58` 同错）；"n=200/batch=2" 的注释在交付包里是 **`op_kernel/linalg_eigh.cpp:6923`**（不是 7270；本文件共 7308 行，7270 是一行 `WaitFlag`）。

---

## §1 Q1：`parOk` 到底怎么判（逐条判据 + 原文摘录）

### 1.1 判据清单（host 3 条 + kernel 6 条）

| # | 位置 | 变量 | 作用 | 是否与"批量并行/派发"有关 |
|---|---|---|---|---|
| H1 | `op_host/linalg_eigh.cpp:139` | `parWide = (n > 64 && n <= 200)` | 决定核数与调度模式 | **是**（唯一决定 blockDim 的地方） |
| H2 | `op_host/linalg_eigh.cpp:141-145` | `SetBlockDim` / `SetScheduleMode(1)` | 满核 launch + batch 调度（P1/P2） | **是**（`SyncAll` 的硬前置） |
| H3 | `op_host/linalg_eigh.cpp:150-157` | `needGmWs`、`numSlices` | **只用来算 workspace 申请量**，与派发无关 | 否（易被误读成派发量） |
| H4 | `op_host/linalg_eigh.cpp:64` | `tiling->numBlocks` | 写进 tiling，但 **kernel 从头到尾没读过它**（`grep numBlocks` 在 kernel 里 0 命中） | 否 |
| K1 | `op_kernel/linalg_eigh.cpp:6821-6822` | `aLine` / `smUb` | n ≤ 64 的两条全 UB 快路 | **是**（决定"能不能"进并行） |
| K2 | `op_kernel/linalg_eigh.cpp:6830-6831` | `n2Ub` | `64 < n <= 200 && M1DSmPad(n) == n` | **是**（`parOk` 的第一项） |
| K3 | `op_kernel/linalg_eigh.cpp:6932-6937` | `EIGH_N200_BLOCKDIM20` | 编译期强制 `parOk = false` | **是** |
| K4 | `op_kernel/linalg_eigh.cpp:6939-6940` | **`parOk`** | 唯一的总闸门，**含整除要求** | **是（就是它）** |
| K5 | `op_kernel/linalg_eigh.cpp:6942-6945` | `nSub/sub/batchStart/batchStride` | 由 `parOk` 派生派发几何 | **是** |
| K6 | `op_kernel/linalg_eigh.cpp:7008` | `for (b = batchStart; b < batch; b += batchStride)` | 每个核跑哪些 b（矩阵下标） | **是（batch 派发在这里，无条件生效）** |
| K7 | `op_kernel/linalg_eigh.cpp:5001,5013` | `parQ` / `parNb` | 核内列切的运行期再校验 | 是（次级闸门） |
| K8 | `op_kernel/linalg_eigh.cpp:5203`（及 `:7248,7295-7297`） | `EighParSync()` | 唯一的跨核屏障调用点 | 是 |

### 1.2 kernel 原文（`op_kernel/linalg_eigh.cpp:6916-6956`，逐行摘录）

```cpp
6916:
6917:
6918:
6919:
6920:
6921:    // ===================== [W525] 多核并行开关 ==============================
6922:    // 只在 n2Ub 这一条"全 UB 单 tile"路径上开（n = 72..200 且 n % 8 == 0；本题就是
6923:    //   n = 200 / batch = 2 那两格）。理由（逐段账见 NOTE.md §6）：
6924:    //   * n <= 64 走 aLine/smUb 快路，本来就 54..695 µs，且 key 0 是 AIV_ONLY ——
6925:    //   屏障在那儿不合法，也不值得；
6926:    //   * n = 256 走 GM 路，它现成的并行脚手架（M1DTridiagPar）是"5 屏障 / 每个 k"
6927:    //   的形式，254 个 k ⇒ 1270 次屏障（23..92 µs/次）⇒ 净亏 30..117 ms；而且
6928:    //   59% 的 D&C 段（M1DScaleAndDlaed0）在 `if (sub == 0)` 之下根本没并行。
6929:    //   ⇒ 对 n = 256 一律 nSub = 1（与底座逐位一致、不调任何屏障）。
6930:    // 谓词还要求 blkNum 能被 batch 整除且 nSub >= 2：否则 sub 会越过自己列区间的
6931:    //   上界（例如 blkNum=20 / batch=3 时 sub 能到 6），或者干脆除零（batch > blkNum）。
6932: #if defined(EIGH_N200_BLOCKDIM20)
6933:    // [W525] "20 块替代形态"：核数 != GetCoreNumAiv() ⇒ 违反 P1 ⇒ **不许开屏障**，
6934:    //   整条路径退回与底座逐位相同的串行实现（host 侧同宏把 blockDim 设成 20）。
6935:    //   本地 hostsim 已验证：blocks=20 + 并行路径本身也逐位正确（NOTE.md §7 表），
6936:    //   只是真机上 20 块 launch 里的 SyncAll() 会永久挂死，所以出货形态必须关掉。
6937:    const bool parOk = false;
6938: #else
6939:    const bool parOk = n2Ub && (batch >= 1) && (blkNum >= batch) &&
6940:                       ((blkNum % batch) == 0) && ((blkNum / batch) >= 2);
6941: #endif
6942:    const int64_t nSub        = parOk ? (blkNum / batch) : 1;
6943:    const int64_t sub         = parOk ? (blkIdx / batch) : 0;
6944:    const int64_t batchStart  = parOk ? (blkIdx % batch) : blkIdx;
6945:    const int64_t batchStride = parOk ? batch : blkNum;
6946:    // [W525] 段 6 / 符号规范 / V 写出的列段：每段 <= 64 列（段 6 的向量长度一次 rep
6947:    //   就够），段宽 8 对齐。p0 >= n 的核 pwe = 0 —— 它不进任何屏障、也不写任何东西。
6948:    int64_t parPost0 = 0;
6949:    int64_t parPostW = n;
6950:    if (parOk) {
6951:        const int64_t wantPs = (n + 63) / 64;
6952:        const int64_t ps     = (nSub < wantPs) ? nSub : wantPs;
6953:        const int64_t pw2    = ((n + ps - 1) / ps + 7) / 8 * 8;
6954:        parPost0 = sub * pw2;
6955:        parPostW = (parPost0 < n) ? (((n - parPost0) < pw2) ? (n - parPost0) : pw2) : 0;
6956:    }
```

**结论（Q1 第 1、2 小问）**：有，`blkNum % batch == 0` 是显式条件，并且与等价量 `blkNum / batch >= 2`（即 `nSub >= 2`）捆绑。`nSlice/numSlices` 这种名字只出现在 **host 的 workspace 计算**（`op_host:152`），不参与派发。

### 1.3 host 原文（`op_host/linalg_eigh.cpp:126-157`，逐行摘录）

```cpp
126:        // [W486g] 单变量对照：SetBlockDim 40 -> 20，其余一字不动。
127:        //   `numSlices == 1`（batch = 1）时只有 block 0 真的干活，多开的核纯粹在
128:        //   唤醒/收尾上白花时间；kernel 侧 parOk == false，不做矩阵内并行，所以砍核
129:        //   不影响任何一个数字（见 NOTE.md 的风险分析）。
130:        // [W525] ★改★ 只有"要在核间同步"的形状（n = 65..200 的全 UB 路径）才回到
131:        //   满核 launch —— 这是 SyncAll() 的硬前置 P1（子集 launch 会**永久挂死**，
132:        //   不是变慢）。P2 同理：SetScheduleMode(1) 让这些核以 batch 模式同时在位。
133:        //   其余形状保持 20 块（与底座逐位一致；n=256 的 GM 路不开并行）。
134:        //   EIGH_N200_BLOCKDIM20 = "20 块替代形态"：只改核数、不开屏障
135:        //   （20 != GetCoreNumAiv()，开了就是 P1 违规）。
136: #if defined(EIGH_N200_BLOCKDIM20)
137:        const bool parWide = false;
138: #else
139:        const bool parWide = (tiling->n > 64 && tiling->n <= 200);
140: #endif
141:        context->SetBlockDim(parWide ? static_cast<uint32_t>(num_cores_aiv)
142:                                     : static_cast<uint32_t>(num_cores_aiv / 2));
143:        if (parWide) {
144:            context->SetScheduleMode(1);   // ★P2★ 见 kernel EighParSync() 注释
145:        }
...
150:            const bool needGmWs = (tiling->n > 64 && tiling->n <= 256);
151:            const size_t batchSize = (tiling->batch > 0) ? static_cast<size_t>(tiling->batch) : 1u;
152:            const size_t numSlices = batchSize < static_cast<size_t>(num_cores_aiv) ? batchSize : static_cast<size_t>(num_cores_aiv);
153:            const size_t perSlice = static_cast<size_t>(EighGmSliceFloats(static_cast<int64_t>(tiling->n))) * sizeof(float);
```

`num_cores_aiv = platform.GetCoreNumAiv()`（`op_host:28`）。**910B 上 = 40**：`op_kernel/linalg_eigh.cpp:3206` 直接把"= 40"写进 P1 的定义，`op_kernel/linalg_eigh.cpp:6792` 也写"20-vs-40 核映射"。

### 1.4 `blkNum` 在 n=50 / n=200 的实际取值

`const int64_t blkNum = GetBlockNum();`（`op_kernel/linalg_eigh.cpp:6817`）—— 硬件侧读 launch 形状，不读 tiling。

| n | `parWide`（host:139） | `SetBlockDim`（host:141-142） | **`blkNum`** | 依据 |
|---|---|---|---|---|
| 15 / 16 / 50 / 64 | false（`n <= 64`） | `num_cores_aiv / 2` = **20** | **20** | `op_host:139,141-142` + `op_kernel:6817` |
| **200** | **true**（`64 < 200 <= 200`） | `num_cores_aiv` = **40** | **40** | `op_host:139,141` |
| 256 | false（`n > 200`） | 20 | 20 | 同上 |

若用 `-DEIGH_N200_BLOCKDIM20=ON`（`CMakeLists.txt:18-22`）→ n=200 变 20 块，且 `parOk` 编译期恒 false（`op_kernel:6932-6937`）。

### 1.5 整除不成立时走哪个分支（Q1 最后一问）

**不是"退化成每矩阵 1 核的串行整体"，而是"矩阵内串行、矩阵间仍然并行"**：

* `parOk == false` ⇒ `nSub = 1`、`sub = 0`（`:6942-6943`）→ `M1DN2Solve` 里 `parNb = parQ && ...` 为 false（`:5001,5013`）→ 走 W474 原始整幅实现，**一条屏障都不调**（`:5203` 前的 `if (parNb)` 直接不成立）。
* `parOk == false` ⇒ `batchStart = blkIdx`、`batchStride = blkNum`（`:6944-6945`）→ 循环 `for (b = batchStart; b < batch; b += batchStride)`（`:7008`）让 **核 `blkIdx` 扛第 `blkIdx` 个矩阵**；`blkIdx >= batch` 的核一次循环体都不进（**完全空转，且不进任何屏障，因此不会挂死**）。

即：batch 派发是无条件的、始终生效的；`blkNum % batch == 0` 只 gate **"一个矩阵要不要拆到多个核"**。这一点是本次审计对原假设最重要的修正。

---

## §2 Q2：12 格逐格推演（当前实现用几个核、批并行开没开）

| # | (n,batch) | `blkNum` | `nSub`（每矩阵核数） | `sub` | `batchStart/batchStride` | 真正干活的核 | **矩阵内并行** | **矩阵间并行** | 依据 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | (16,1) | 20 | 1 | 0 | `0 / 20` | 核 0（1/20） | 关（`aLine`，`n2Ub` 假） | 无（batch=1） | `op_kernel:6821,6830,6939,6942-6945` |
| 2 | (64,4) | 20 | 1 | 0 | `blkIdx / 20` | 核 0..3（4/20） | 关（`aLine`） | **开**（4 矩阵并行） | 同上 |
| 3 | (256,4) | 20 | 1 | 0 | `blkIdx / 20` | 核 0..3（4/20） | 关（`n2Ub` 假：`n > 200`） | **开** | `op_kernel:6830,6939` |
| 4 | (15,1) | 20 | 1 | 0 | `0 / 20` | 核 0 | 关（`aLine`） | 无 | 同上 |
| 5 | (50,3) | 20 | 1 | 0 | `blkIdx / 20` | 核 0..2（3/20） | **关（结构性：`aLine` ⇒ `n2Ub` 恒假，与整除无关）** | **开**（3 矩阵并行） | `op_kernel:6821,6830,6939-6940` |
| 6 | (200,3) | **40** | **1** | 0 | `blkIdx / 40` | 核 0..2（3/40，**37 核空转**） | **关（被 `40 % 3 = 1` 卡住）** | **开**（3 矩阵并行） | `op_kernel:6939-6940` |
| 7..12 | 同 1..6，uplo=1 | 同上 | 同上 | — | — | 同上 | 同上 | 同上 | 同上 |

**结论（Q2 最后一问）**：

* **n=200（tc06/tc12 两格）：是，白丢了矩阵内的并行度。** 病根确实是 `40 % 3 = 1`；若 batch 是 2 或 4，`parOk` 就会成立（`40 % 2 == 0`、`40 / 2 = 20 ≥ 2`），内核实测 **1.87×**（`NOTE_n200mc.md:296`，blocks=40/batch=2 的 `est` 口径）。
* **n=50（tc05/tc11 两格）：不是。** 它连 `n2Ub` 都不成立（`n = 50 <= 64` → 走 `aLine`，`op_kernel:6821`），**把 40 换成 39/42 或放宽判据都不会让它开并行**。原假设"4 格 = 1/3 分因为除不尽而白丢"不成立：只有 2 格与除不尽有关，另 2 格需要另一条实现路线（见 §3 的 Fix E）。
* 顺带更正一处会误导决策的说法：`op_kernel:6923` 说受影响的是"n = 200 / batch = 2 那两格"——那是按 `judge.py` 的错表写的，真值是 batch=3，而 batch=2 恰好是**唯一能让 `parOk` 成立**的 batch（见 §4）。

---

## §3 Q3：最小安全修法（3 个候选 + 红线评估）

### 3.0 先钉死红线（任何改动都不能碰）

```cpp
// op_kernel/linalg_eigh.cpp:3203-3213
3203: // 这是「多核并行」唯一需要的原语。零参 `SyncAll()` 是真机上唯一验证过的配方：
3204: //   w503-canary4-syncall（提交 6ae48bdc）用裸 AscendC::SyncAll() 在 12/12 格全 PASS。
3205: // 它成立依赖四条前置，缺一即挂死（不是变慢，是 forever hang）：
3206: //   P1 满核 launch      : op_host SetBlockDim == GetCoreNumAiv()（= 40）★子集 launch 必挂
3207: //   P2 调度模式          : op_host context->SetScheduleMode(1)（batch 模式，保证同时在位）
3208: //   P3 系统 workspace    : op_host currentWorkspace[0] >= 16 MB（本 kernel n>64 本来 32 MB）
3209: //   P4 混合任务元数据    : 本文件 key 1/2 上 KERNEL_TASK_TYPE(_, KERNEL_TYPE_MIX_AIV_1_0)
```

```cpp
// op_kernel/linalg_eigh.cpp:5116 / 5121 / 5201-5203（屏障在核间的唯一调用点结构）
5116:    if (parNb) {
5121:        if (we > 0) {
...
5201:        }
5202:        // ★ 全 kernel 唯一的跨核屏障（每个 b 一次，全核次数相同）★
5203:        EighParSync();
```

⇒ 红线一：**`blkNum` 必须恒等于 40（`EIGH_N200_BLOCKDIM20` 之外）**。
⇒ 红线二：**进入 `parNb` 的核数必须 = 40**。注意 `parQ` 里含 `sub < nSub`（`:5001`）—— 若某核 `sub >= nSub` 会**跳过屏障**，其余 39 核就会永久等待。

### Fix A（推荐）：把整除放宽成上取整，`nSub = ceil(blkNum / batch)`

改法（只动 3 行，全部在 kernel）：

```cpp
// 现在（:6939-6942）
const bool parOk = n2Ub && (batch >= 1) && (blkNum >= batch) &&
                   ((blkNum % batch) == 0) && ((blkNum / batch) >= 2);
const int64_t nSub = parOk ? (blkNum / batch) : 1;

// 改成
const int64_t nSubW = (batch > 0) ? ((blkNum + batch - 1) / batch) : 1;   // ceil
const bool parOk = n2Ub && (batch >= 1) && (blkNum >= batch) && (nSubW >= 2);
const int64_t nSub = parOk ? nSubW : 1;
```

* **改哪一行**：`op_kernel/linalg_eigh.cpp:6939-6942`（`parOk` 定义 + `nSub` 派生）。`sub`（`:6943`，`blkIdx / batch`）**不用改**。
* **影响哪些格**：只有 `n2Ub && blkNum % batch != 0` 的格。在 12 格里就是 **(200,3) 两格**（batch ∈ {1,2,4,5,8,10,20,40} 时 `40 % batch == 0`，行为逐字节不变；n ≤ 64 与 n=256 因 `n2Ub` 假而完全无关）。
* **安全性论证（为什么不会破坏 12/12）**：
  1. `sub_max = floor((blkNum-1)/batch) = floor(39/3) = 13`，而 `nSub-1 = ceil(40/3)-1 = 13` ⇒ **每个核都满足 `sub < nSub`**（`:5001` 的 `parQ` 恒真）→ 40 个核全部进屏障，**参与者数仍 = 40**，P1/P2 未变。
  2. 每个核的 b 迭代次数仍**恒等于 1**（`blkIdx % 3 ∈ {0,1,2}`，再 `+3` 就 ≥ batch）⇒ 每核恰好 1 次 `SyncAll`，与 `:3211` 的"每核调用次数必须完全一致"一致。
  3. 列几何**与已验证的 batch=2 完全同一张网格**：`cw = round8(ceil(n/nSub))`（`:5008`），n=200 时 `ceil(200/20) = 10 → cw = 16`；`ceil(200/14) = 15 → cw = 16` —— **都是 16/8**，`c0 = sub*16` 覆盖 `[0,200)` 且 `sub = 13` 时 `c0 = 208 > n ⇒ we = 0`（`:5010`，这种核照样进屏障，`:5121` 的 `if (we > 0)` 之外就是 `:5203`）。`parPost` 的 `ps = min(nSub, ceil(n/64)) = min(14,4) = 4`、`pw2 = 56`（`:6951-6955`）也与 batch=2 时**逐个相同**。
  4. UB/GM 全不新增：列切寄生在既有 `Q` tile 里（`(n+2)*we = 202*16 = 3 232 <= n*pad = 40 000`，`:5013`）；`gmZs = wsB + n*n` 仍在同一片（`EighGmSliceFloats(200)` 有 1.7 MB 富余，`NOTE_n200mc.md:175-187`）。
* **是否碰历史雷区**：**不碰**。blockDim 仍 40（P1 ✓）；n=256 不动（`n2Ub` 假）；n ≤ 64 不动；屏障次数仍 1；20 块形态那条挂死路径（`:6932-6937` + `NOTE_n200mc.md:272`）完全没被触发。
* **风险等级**：**低**（结构上）。但"低"的前提是**必须跑一次 blocks=40、batch=3、uplo 0/1 的本地回归 + 与 blocks=1 逐位对拍**（命令见 §8）——这正是 `judge.py:102` 的 `blocks=min(batch,40)` 现在**结构上测不到**的组合。
* **量产收益（估算，见 §3.1）**：该格 `est` 口径 1.87×（20 核/矩阵）→ 13~14 核/矩阵约 1.5~1.7×，两格合计约 **+1.0 ~ +1.8 分**。

### Fix B（否决）：改 `blkNum`（batch=3 时用 39 或 42 核）

* 42 > 40：`SetBlockDim` 超过 `GetCoreNumAiv()`，直接非法。
* 39 ≠ 40：**违反 P1 ⇒ `SyncAll()` 永久挂死**（`:3206`、`NOTE_n200mc.md:272`、`EIGH_N256_DESIGN.md:710` 都写明"20 块配 40 核屏障 ⇒ 永久挂死"是踩过的坑）。
* 结论：**红线，禁止**；而且 host 侧 `num_cores_aiv` 是常量，还得分 n 分 batch 特判，工程量比 Fix A 大得多。

### Fix C（否决：净亏）：矩阵串行 + 每矩阵用满 40 核（`nSub = blkNum`，b 逐个跑）

* 现在：3 个矩阵 3 核并行，墙钟 = **1 × 单矩阵串行时间 T**。
* Fix C：3 个矩阵逐个用 40 核，墙钟 = `3 × T / 1.87 ≈ 1.6 T` ——**比现状慢 60%**。
* 只有核内加速比 > 3 才可能划算，而这条路线的 Amdahl 上限是 **2.3×**（`NOTE_n200mc.md:371` 实测+推算），永远到不了。**否决。**

### Fix D（不推荐但可作为零风险对照）：只把 `EIGH_N200_BLOCKDIM20` 用来做 A/B

* 该宏（`CMakeLists.txt:18-22`）能给出"20 块 + 无屏障"的逐位基准，可用来验 Fix A 的逐位性，但**不能出货**（P1）。

### Fix E（真正的大头，超出本次范围）：B2 路线

* `EIGH_B2_DESIGN.md:388,790` 的方案是"每 block 独占若干列、零屏障、blockDim 40"，n=200 的目标是 **+0.87 Σ**（`W571_TBEST_FORENSICS.md:136`）——那才是把 n=200 从 `r = 0.064` 拉到 `r ≈ 0.9` 的路径。Fix A 只是"顺手白捡"，不能替代 B2。

### 3.1 收益量化（诚实版：为什么不是"1/3 分"）

计分 `Σ = 2·Σ_6 min(1, tbest_i / time_i)`，`score ≈ 6.96·Σ`。n=200 的榜面 `tbest = 788.67 µs`（整格 batch=3；`W571_TBEST_FORENSICS.md:36`）。

| 口径 | 现状 time | r | Fix A 后 time（估 1.6×） | r | 两格 ΔΣ | Δscore |
|---|---|---|---|---|---|---|
| 串行-per-matrix 实测（14 922/2 ≈ 7 461 µs） | 7 461 µs | 0.106 | ≈ 4 660 µs | 0.169 | 0.25 | **+1.7** |
| 榜面回显（`W571_TBEST_FORENSICS.md:36` 的 12 276 µs） | 12 276 µs | 0.064 | ≈ 7 670 µs | 0.103 | 0.16 | **+1.1** |

⇒ 真实量级是 **+1 ~ +1.8 分**（Σ +0.16~0.25），不是"占分 1/3 的 9.6 分"。**别按"白捡 1/3"排期**；n=50 那两格 `r = 0.378`（time 288.5 µs vs tbest 108.99 µs）也只能靠 Fix E 那类重写。

---

## §4 Q4：两处已知错误的确认（只报告，不修改）

### 4.1 `tools\hostsim\judge.py` 形状表

**确认位置与内容（第 126-127 行，不是 126 一行）**：

```python
126:        shapes = [(16, 1), (64, 1), (256, 4), (15, 1), (50, 3),
127:                  (200, 2), (16, 1), (64, 1), (256, 4), (15, 1), (50, 3), (200, 2)]
```

正确值：`(16,1) (64,4) (256,4) (15,1) (50,3) (200,3)` ⇒ 第 126 行 `(64, 1)` → `(64, 4)`、第 127 行 `(200, 2)` → `(200, 3)`（两处形状各出现两次）。

**同一张错表还有第二处**：`tools\hostsim\run.py:55-58` 的 `CASES`（`--suite` 用的就是它）：

```python
55: CASES = [
56:     (1, 16, 1, 0), (2, 64, 1, 1), (3, 256, 4, 0), (4, 15, 1, 0),
57:     (5, 50, 3, 0), (6, 200, 2, 1), (7, 16, 1, 1), (8, 64, 1, 0),
58:     (9, 256, 4, 1), (10, 15, 1, 1), (11, 50, 3, 1), (12, 200, 2, 0),
59: ]
```

**对本地测试结论的影响（逐条）**：

1. **传递性错误：batch 直接决定本地 launch 的核数** —— `judge.py:102` 是
   `ok, msg = R.build_and_run(variant, n, batch, uplo, 9, 0, out, blocks=min(batch, 40))`。
   于是 batch=3 的格在本地**只开 3 个核**（而真机 n=200 开 40 个）。**结论：本地判题从结构上就不可能观察到 `40 % 3` 这个病**——真机 `parOk` 是 false（`40%3≠0`），本地 `blkNum=3` 时 `parOk` 也是 false（`3/3 = 1 < 2`），两条不同原因给出同一个 false ⇒ **测出来的 PASS 与真机行为"看起来一致"，其实掩盖了差异**。Fix A 上线后，本地若不改成 `blocks=40`，`parOk` 在本地仍为 false，回归会**假绿**。
2. **D = batch·n² 的规模错误**：n=64 记成 batch=1 → 本地只搬 `n²` 而不是 `4n²`（**4 倍**）；n=200 记成 batch=2 → `80 000` 而不是 `120 000` 个 float（**1.5 倍**）。任何用本地 `est`/指令数/耗时模型外推到榜面的结论都会按这两个因子偏。
3. **不会造成"假的 12/12"**：batch 只影响"几个独立矩阵 + 开几个核"，不影响每格的数值路径（`parOk` 两种情况都 false ⇒ 逐位同一份代码）。⇒ 本地 **PASS/FAIL 判定**是可信的，本地 **性能/预测** 不可信。
4. 单点模式（`judge.py:123-124`，`--n/--b`）不受形状表影响，是绕开这张错表的正确用法。

### 4.2 "n=200/batch=2" 的注释

* **交付包里的真实位置是 `op_kernel/linalg_eigh.cpp:6923`**（原文：`//   n = 200 / batch = 2 那两格）。理由（逐段账见 NOTE.md §6）：`）。
* **不是 7270**：本文件共 **7308 行**，第 7270 行是 `WaitFlag<HardEvent::S_MTE3>(evt1);`（GM 路的 V 写出）。"7270" 那个行号来自**另一份副本** `best-submit-34.34\op_kernel\linalg_eigh.cpp:7270`（见 `W571_JUDGE_PROTOCOL.md:216`），该目录本地不存在，本次**无法核对**其行号，只确认文字内容一致。
* **正确值 = batch 3**（本审计 §1 反推 + `W571_JUDGE_PROTOCOL.md:214`：`D = 120 000 = 3·200²`）。
* **同一文件内自相矛盾**：`:6931` 写的是 `blkNum=20 / batch=3 时 sub 能到 6` —— 这一行用的是**正确**的 batch=3。⇒ 只要看到这两行并存，就说明注释没有随形状表一起更新。

---

## §5 Q5：UB 预算与 `batch` 的耦合（结论：**完全解耦**）

### 5.1 代码证据：UB 申请在 b 循环之外，只有一份

```cpp
6958:    TPipe pipe;
6959:    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tQb, tSz, tSv, tSec, tSm;
6960:    pipe.InitBuffer(tA, aUbFloats * sizeof(float));
6961:    pipe.InitBuffer(tQ, qUbFloats * sizeof(float));
6962:    pipe.InitBuffer(tw, n * sizeof(float));
6963:    pipe.InitBuffer(tM1, m1Floats * sizeof(float));
6964:    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));
6965:    pipe.InitBuffer(tQb, qbFloats * sizeof(float));
6966:    pipe.InitBuffer(tSz, szFloats * sizeof(float));
6967:    pipe.InitBuffer(tSv, svFloats * sizeof(float));
6968:    pipe.InitBuffer(tSec, secFloats * sizeof(float));
6969:    pipe.InitBuffer(tSm, smFloats * sizeof(float));
...
7008:    for (int64_t b = batchStart; b < batch; b += batchStride) {
```

十个 tile **只申请一次**，`b` 循环（`:7008`）里重复使用同一份 ⇒ **每核 UB 占用与 batch 无关**，只与 `n` 和走哪条路（`aLine`/`smUb`/`n2Ub`/GM）有关。`EIGH_UB_USABLE = 188 416 B`（`op_kernel/linalg_eigh_tiling.h:25`），守卫在 `:6888`。

### 5.2 逐项算账（按 `:6840-6888` 的公式实际代入）

| 项（`:6840-6887`） | n=200（`n2Ub`） | n=50（`aLine`） | n=256（GM 路） |
|---|---|---|---|
| `aUbFloats` | 8 | 8 | 256 |
| `qUbFloats` | 40 000 | 2 500 | 256 |
| `n` | 200 | 50 | 256 |
| `m1Floats` | 8 | 8 | 8 |
| `qbFloats` | 8 | 8 | 32 768 |
| `szFloats` | 2 400（`12n`） | 150（`3n`） | 768 |
| `svFloats` | 128 | 8 | 128 |
| `secFloats` | 8 | 8 | 4 016 |
| `smFloats` | 1 400（`7·pad`） | 33 032（`M1DALineFloats(50)`） | 8 |
| `iFloats` | 1 248 | 348 | 1 584 |
| **合计** | **181 632 B** | **144 480 B** | **160 192 B** |
| 余量（vs 188 416） | **6 784 B** | 43 936 B | 28 224 B |

> 自校验：n=200 的 6 784 B 余量与该包自己的文档 `NOTE_n200mc.md:120`（"n=200 只剩 6 784 B / 188 416 B"）**逐字节相符** ⇒ 上面的公式代入没有算错。
> 另注（`M1DALineFloats(50)` 的内部量，`op_kernel:3647-3730`）：`pad = 56`、`vst = 64`、`VpUse = 64² = 4 096`、`S6 = 0`（`vst != pad` ⇒ `m = 1`）、`Invit = 3·50·64 + 8·56 = 10 048`、`RbM = 48 ⇒ RbFloats = 193·64 = 12 352`。

### 5.3 结论

* **batch 从 1/2 变成 3/4，每核 UB 需求增加 0 B**，因为每核任一时刻只驻留 **一个** 矩阵的 slab（`Q` tile 与 `b` 无关）。**不会越过 188 416 B。**
* 唯一与 batch 有关的 UB 项是**列切后的 `Qt`**：`(n+2)·we <= n·pad`（`op_kernel:5013`，`we` 由 `nSub` 决定，`nSub` 由 `blkNum/batch` 决定）。n=200 时 `we = 16`（`nSub = 14` 或 `20` 都是 16）⇒ `202·16 = 3 232 <= 40 000`，**寄生在既有 `Q` 里，0 新增**（`NOTE_n200mc.md:119-120`）。
* 反过来：**想"每核同时驻留 batch 个矩阵"在 UB 上根本不可能**（2×181 632 = 363 KB > 188 KB），所以这个 kernel 的并行几何必然是"一核一矩阵（时间复用）+ 核内按列段共享"。UB 从来不是 batch 的约束项。
* 附带一项不涨 UB 但涨 GM 的东西：workspace = `2×16 MB + min(batch,40)×perSlice`（`op_host:157`），n=200 时 perSlice = `EighGmSliceFloats(200)·4 ≈ 2.004 MB`，batch=2 → 36.01 MB，batch=3 → **38.01 MB**（`=2×16 + 3×2.004`），仍然远低于限制。

---

## §6 我不确定的（"读码确认" vs "推断"分开列）

**读码确认（可逐行复核）**

1. `parOk` 全文与四项条件；`nSub/sub/batchStart/batchStride` 派生；`b` 循环与 `batchStart=blkIdx` 的语义。
2. `parWide` 只看 `n`（`op_host:139`），**与 batch 无关** ⇒ n=200 恒 40 块、其余恒 20 块。
3. `n2Ub` 的必要条件 `64 < n <= 200 && M1DSmPad(n) == n` ⇒ **n=50 永远进不了 `parOk`**；n=256 也进不了。
4. 每核在 n2Ub 路上只有 **1** 次 `EighParSync()`（`:5203`，在 `if (parNb)` 内、`if (we>0)` 外）；`nSub==1` 时全函数 0 次。
5. 屏障的硬前置 P1-P4 与"每核次数必须相等"（`:3203-3213`）。
6. UB 三项合计（§5.2），且与包内文档的 6 784 B 吻合。
7. `judge.py:126-127` / `run.py:56-58` 的错表；`judge.py:102` 的 `blocks=min(batch,40)`。
8. `op_kernel:6923` 的 "batch = 2" 是本包内**唯一**一处 "n=200/batch=2" 字样（`grep` 佐证），`:6931` 用的是 batch=3。
9. `tiling->numBlocks` 在 kernel 侧 **0 引用**（`grep numBlocks` 空）。

**推断（有证据但非逐行可证）**

1. **`GetCoreNumAiv() == 40`**：来自 `op_kernel:3206` 的注释、`NOTE_n200mc.md` 的全套实测（blocks=40 才有 1.87×）、`EIGH_N256_DESIGN.md` 的 40 核假设。真机平台文件未直接读。
2. **Fix A 后 1.5~1.7×（13~14 核/矩阵）**：由 20 核/矩阵的 1.87×（`NOTE_n200mc.md:296`）外推，属估算；没有新的实测量。
3. **现状 n=200 的墙钟**：包内有两种口径（串行 7 461 µs/矩阵 vs 榜面回显 12 276 µs），互相矛盾，我**没有**在本地重跑（本次是只读审计，未执行 hostsim）。
4. **`best-submit-34.34:7270` 的行号**：该目录本地不存在，只核对了文字一致（`W571_JUDGE_PROTOCOL.md:216`）。
5. **"n=200 每核 batch=1 时崩过"**：在 `ref\big2` 里**找不到任何证据**（`grep 崩/挂死/fail` 只命中 20 块 SyncAll 挂死与 507035 旧崩溃，均非此事）。可能来自 `work\*` 的某次会话，我未在别人的工作目录里翻（避免踩到并发写）。⇒ 这条**未能核实**，请勿据它否定 Fix A；真正有据可查的雷只有两条：**20 块 + 屏障必挂（P1）**、**n=256 的 5 屏障/k 形式净亏 30~117 ms**。
6. 榜面 `tbest` 数值（788.67 / 108.99 µs）取自 `W571_TBEST_FORENSICS.md` 的快照，会双向波动。

---

## §7 一句话结论（给队伍决策）

**`parOk` 的 `40 % 3 ≠ 0` 是真的、也只真的伤到 n=200 两格（最多 +1~+1.8 分，不是 1/3 的分）；最小修法是把 `op_kernel/linalg_eigh.cpp:6939-6942` 的整除判据改成 `nSub = ceil(blkNum/batch)`、`blockDim` 保持 40，风险低但必须在 `blocks=40, batch=3` 下补一次本地回归——而想真赚 n=200/n=50，得走 B2 那条零屏障路线。**

---

## §8 复现命令（不改仓库内容；只写 `%TEMP%` 与 `tools\hostsim\.cache|.build`）

```powershell
# 现状：真机形态的核数 + 真 batch（本地 3 核 vs 40 核的差别就是本次审计的核心）
py -3 tools\hostsim\run.py --variant D:/cann2026/ref/big2 --n 200 --batch 3 --uplo 0 --blocks 40
py -3 tools\hostsim\run.py --variant D:/cann2026/ref/big2 --n 200 --batch 3 --uplo 1 --blocks 40
py -3 tools\hostsim\run.py --variant D:/cann2026/ref/big2 --n 200 --batch 3 --uplo 0 --blocks 1   # 逐位基准
py -3 tools\hostsim\run.py --variant D:/cann2026/ref/big2 --n 50  --batch 3 --uplo 0 --blocks 20

# 注意：--suite / judge.py 走的是错表（64,1）(200,2)，且 blocks=min(batch,40)，
#       所以"12/12 --suite"无法覆盖本次要验的组合；必须用上面的单点模式。
# 期望（现状）：--blocks 40 与 --blocks 1 输出应逐位相同（parOk 都是 false ⇒ 同一条代码路径），
#               耗时应接近"单矩阵串行时间"，即 3 个核各算一整个矩阵。
```

**Fix A 之后的验收清单（3 条，缺一不可）**

1. `--n 200 --batch 3 --blocks 40`：`[HOSTSIM] mc sync: blocks=40 syncall=1`（每核 1 次，不能是 0，也不能 >1）。
2. 与 `--blocks 1` 的输出 **逐位相同**（W 与 V 各 0 个 float 不同）。
3. 全 12 格 `--blocks 40`（对 n=200 用 batch=3）仍全 PASS，且 n=64/n=256/n=15/n=16/n=50 的耗时与输出一字不变。

---

*W571x · `parOk` 只读审计 r1。除本文件外未修改任何文件；未读取/未触碰 `ref\big2`、`work\w549\qls1c\pkg`、`work\w563..w569` 的写路径。*
