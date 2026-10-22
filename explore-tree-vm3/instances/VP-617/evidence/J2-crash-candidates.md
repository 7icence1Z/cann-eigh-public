# J2 — safe200 / N200OPT 大 n 路径静态审计：崩溃候选点表

审计对象（md5 已核对，与真机提交一致）：

| 变体 | 文件 | md5 | 与真机提交对应 |
|---|---|---|---|
| N200OPT（sid `6ad6c739…`） | `~/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp`（3208 行） | `936c99bc07bfcf0d9e929e7e260d529c` | CHANGELOG 记 kernel md5 `936c99bc` ✓ |
| N200OPT host | `work/W24-V608-nlargen/op_host/linalg_eigh.cpp` | `3ff5efbe…` | CHANGELOG 记 host md5 `3ff5efbe` ✓ |
| safe200（sid `6ad30a35…`） | `work/m4-compute-apply-20261016/cannlab-kit/variants/safe200/op_kernel/linalg_eigh.cpp`（2911 行） | `965a3abe…` | 平台提交源目录即 `variants/safe200`（`.cannjudge/probes/_probe_6ad30a35….json` 的 `source` 字段） |

复算脚本：`evidence/layout_audit.py`（纯算术，常量逐条对源码行号）；输出 `evidence/layout-audit.json` / `layout-audit.log`。

## 崩溃候选点表

| # | 位置（文件:行） | 类别 | 触发条件 | 复算结果 / 判定 |
|---|---|---|---|---|
| **C1** | N200OPT `submit/code/op_kernel/linalg_eigh.cpp:3085`（`ZBT = QB + n*n`）配合 `:2524-2525`（`TransposeGm`: `gm[2*(ZBT + j*n + i)]`）与 `:2540`（`gZB.SetGlobalBuffer(t.gm + 2*ZB, …)`，ZB 实参 = ZBT） | **GM 越界（写 + 读）** | `n > 128`（即 `ZBT >= 0`），第一次转置即触发 | **确证**。`QB = P*2` 是 float 单位，`ZBT` 因此也是 float 单位；但两处消费者都按「槽单位」再 ×2 ⇒ 实际 float 偏移 = `2*(ZBT + n²)`。n=200：`ZBT=525,008` → 实访到 `1,130,016` floats，而每核切片只有 `646,912` floats（`wsSlots*2`）⇒ **越界 483,104 floats = 1,932,416 B ≈ 1.84 MB/核**；48 核合计 ≈ 88.5 MB。n=160 越界 1.24 MB/核；n=129 越界 0.81 MB/核。 |
| C1' | 同上 | 单位自洽性反查 | — | 若把 `ZBT` 改为**槽单位** `P + n*n = 282,504`，则 `2*(ZBT+n²)=645,008 floats ≤ 646,912`（余 **1,904 floats**）—— 与 `wsSlots = 8n²+16n+256`（= 6n² 六段 + 2n²「Q+ZBT」）的设计完全吻合 ⇒ **L3085 是单位写错**（应为 `P + n*n`），不是容器不够。 |
| C2 | N200OPT `:2883-2885`（`wsSlots = 8n²+16n+256`，`ws + blkIdx*wsSlots*2`）vs host `perCore = 2*(8n²+16n+256)*4` | GM 切片一致性 | 所有 `50 < n ≤ 200` | **一致 ✓**（两边同一公式、同一核数 `num_cores_aiv=48`）。C1 不是切片公式的问题。 |
| C3 | N200OPT `:2892-2903`（tBkt = `16n*2+n*2`=6,800；tSmall = `2*(12n+80)`=4,960） | UB 分配余量 | `n > 128` | **零余量但未越界**：回溯分块 `outBase=0`、`vRowBase=16n` ⇒ 用到 float 索引 6,799（= 6,800 的最后一格）；小段镜像 `sEnd-sBase = 12n+80 = 2,480` 槽 = 4,960 floats = tSmall 容量。任何「列块 17」或「小段 +1」改动立即越界。 |
| C4 | N200OPT `:2863` 守护公式（`ubFloats = n² + aRows*n + n + m1Floats`，仍按 Q 驻 UB 计）vs `:2895`（n>128 时 tQ 仅 16 floats） | UB 守护与实际分配不一致 | `n ≤ 200` | **偏保守、不越界**：n=200 守护值 172,224 B，实际 InitBuffer 总量 59,328 B（Q 已移 GM）；UB 上限 188,416 B。副作用：`n∈(200,256]` 守护不会拦，靠 `:2868 if (n>200) return;` 兜住。 |
| C5 | safe200 `:2707`（`aUbFloats = qUbFloats = (n<=50)? n² : n`）+ `:2727-2731` | UB 分配 | `n > 50` | **无越界**：n=200 时 tA/tQ 各 800 B（仅行缓冲），Q 走 GM `gmQ`；UB 实际 **7,424 B**（守护公式 7,424 B，一致）。n≤128 的 6/12 Pass 说明这条路径真机可用。 |
| C6 | safe200 `op_kernel/linalg_eigh_tiling.h:10-12`（`EighGmTfSlots=6n²+12n+128`、`EighGmSliceFloats`) vs kernel `:2846-2867` 的 `P` 累计 | GM 切片余量 | `n > 50` | **零余量（紧贴）**：n=200 时 `P = 242,504` 槽 vs `TfSlots = 242,528`（余 **24 槽**）；`gmQ = 2*TfSlots`，`gmQ_end = 525,056` floats = `SliceFloats = 525,056` ⇒ **余 0 floats**。任何段尺寸 +1 即越界。 |
| C7 | safe200 `:2843`（`wsB = workspace + b*EighGmSliceFloats(n)`）vs host `numSlices = batch` | GM 切片一致性 | `n > 50` | **一致 ✓**（按 batch 切片，非按核；核只用自己 b 的切片）。 |
| C8 | N200OPT `:2400`（tridiag `raw[0..2*act)`，act ≤ n−1）与 `:2537-2558`（bkt 复用同一 `raw`） | UB 缓冲复用 | `n > 128` | **安全**：tridiag 用 2(n−1)=398 floats、bkt 用 6,800 floats，二者生命周期不重叠（顺序调用）。 |

## C1 的真机后果（必须与「12/12 Fail」区分开，不臆断）

- 该越界是**确定的静态缺陷**（单位换算错），但真机上是「崩溃 / 数值错 / 静默」三种之一，本地无法判定：
  - blkNum=48 但只有 `blkIdx < batch(=2)` 的核进 `for` 循环 ⇒ 只有核 0/1 执行 C1；
  - 核 0 的越界区间 `[1,050,016, 1,130,016)` floats 相对核 1 的切片 = `[403,104, 483,104)` floats = 槽 `[201,552, 241,552)`，**正好覆盖核 1 的 `S` 段（槽 200,016–240,024）尾部** ⇒ 预期把 batch 1 的 dlaed3 结果写坏（数值错），而不是必然 abort；
  - 核 1 自己的越界写落在核 2 的切片（核 2 不干活）⇒ 无二次影响。
- CPU 仿真下该越界同样发生，但仿真 workspace 是 host 堆上 `malloc`（每核一片），越界 1.84 MB 落在堆的未用区 ⇒ **不崩、数值也可能仍对**（见 J3）。这也解释了「本地 sim PASS 但真机 Fail」不必是矛盾。
- **反证**：N200GM / N200GM2 没有 ZBT（`n>128` 时 `qGm=nullptr`、`ZBT=-1`），不存在 C1，却同样 12/12 Fail（412 s）⇒ **C1 不能解释 N200GM 的 Fail；时间墙仍是对 N200GM 的必要解释**。

## 结论（J2）

- UB 侧：两变体**均无越界**（N200OPT 59,328 B / safe200 7,424 B ≪ 188,416 B），任务书假设里的「UB 越界」**不成立**。
- GM 侧：**N200OPT 存在一处确证的越界（C1，n>128 触发，1.84 MB/核）**，根因是 `ZBT` 单位（槽 vs float）不一致；safe200 无越界但余量为 0（C6）。
- 因此「大 n 路径崩溃（非法访问）」在 N200OPT 上有**代码级实证候选**，但「整批 12/12 Fail 均由崩溃触发」**未被证明**（N200GM 反例 + 缺 per-case 时间）。
