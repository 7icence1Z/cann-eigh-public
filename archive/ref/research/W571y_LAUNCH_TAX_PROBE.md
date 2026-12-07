# W571y+ `+1 142 µs`「宽 launch 税」——原始条件还原、代码审计、单变量探针

> **边界声明**：本文只读。唯一被修改的路径是 `D:\cann2026\ref\research\`（本文件）。
> **未修改任何 kernel**，**未提交任何 SID**，**未启动任何 NPU 作业**。
>
> **标签约定**（全文只用这四类，没有第五类）：
> - `[实测]` = 榜面/工具输出的原始数字，附文件行号或 SID，可被第三方复核。
> - `[文档]` = 官方/第三方文档原文，附 URL 或本地转储行号。
> - `[注释]` = 仓内代码注释或笔记的判断，**不是**测量值，引用时必须带标签。
> - `[推导]` = 本文自己的算术/拟合/外推，算式写在旁边。
>
> 判据要求：每个结论后面必须跟 `file:line` 或 URL。凡本文新增的推断，一律标 `[推导]`。

---

## §0 七行摘要

1. **lift 税是真是假**：**几乎肯定为假**（`+1 142 µs` 不是任何可测的"宽 launch 税"）；**要钉死只需一套数据**：同 kernel、空 body、`blockDim ∈ {1,2,4,8,10,16,20,40}`、`--warm-up ≥ 30`、每档 R ≥ 50、同时记 `Task Duration(us)` 与 `aiv_total_cycles`（§3）。
2. **它假在哪（最强一条）**：本仓自己的 12 格价格模型把 `blockDim = 40` 的**逐次固定开销拟合到 `6.0 µs`，样本外误差 ≤ 2.6%**；若存在 1 142 µs 的逐次固定税，这个截距必须是 1 148 µs，模型在 n=15/16（56–66 µs）上会崩掉 20 倍（`D:\cann2026\当前状态与待办.md:78`、`ref\research\W571_JUDGE_PROTOCOL.md:86`）。
3. **它假在哪（第二条）**：`1 142.10 = 15 324.49 − 14 182.39` 的减数是 SID `6ae5e1a0`，其 ObjectId 时间戳（`0x6ae5e1a0 = 1 794 696 096`）**比被减数 canary-4（`0x6ae48bdc = 1 794 512 508`）晚 25.3 小时**；跨天两个构建做减法，不是单变量差分（`work\w480\SUBMISSIONS.md:62,75`）。
4. **它假在哪（第三条）**：canary-4 与 canary-1 之间有 **5 个变量同时变**（blockDim 40/20、`MIX_AIV_1_0`/`AIV_ONLY`、`SetScheduleMode(1)`/无、真 `SyncAll()`/死分支、n≤64 workspace 32 MB/0），其中 `MIX_AIV_1_0` **单独一次真机单变量实测就值 `+818 µs @ n=200`、`+4 034 µs @ n=256`**（`work\w517\MIXSKEL_NOTE.md:60-67`，SID `6ae56e81`，12/12 Pass）——`+972 µs` 的 84% 可以由此解释，与 blockDim 无关。
5. **它假在哪（第四条）**：canary-5 与 canary-4 **host 逐字节相同**（同 SHA256 `A2CF9D9C…2F6`），kernel 只差一行 `syncIters = (uplo==0)?1:8`（`w503\proto\sync\op_kernel\linalg_eigh.cpp` vs `w505\canary5\op_kernel\linalg_eigh.cpp`）；**多打了 7 次全核屏障的 canary-5 在全部 6 个 uplo=1 格上反而更快 668–2 799 µs** ⇒ 同一构建族内的漂移 ≥ 1.1 ms，`+972 µs` 落在漂移里。
6. **真正该当单点风险的不是它**，而是两件已证实的结构问题：**(i)** n=256 在现仓**根本没有 40 核路径**（`parOk` 要求 `n ≤ 200` 的 `n2Ub`，n=256 恒 `nSub=1`，`work\w525\n200mc\op_kernel\linalg_eigh.cpp:8272,8289`），**且**并行宽度被 `wantPs = (n+63)/64 = 4` 封顶（`:8301-8302`）；**(ii)** `SyncAll` 的 4 条前置（P1–P4）强制要求 `MIX` 形态，而 MIX 声明本身要交税（§6）。
7. **对下游的动作**：`LIT_ROOFLINE_N256.md:445` 的 `U4` 可以从"争议"降级为**"≤ 8 µs，置信度高"**；`79 µs / 105 µs / 43 µs` 这些 40 核结论**不必等这个探针**就能继续用；但 §4 的 (b)(c) 两税和 §5 的 `wantPs=4` 封顶**必须**进预算，它们比 launch 税大 1–3 个数量级。

---

## §1 `+1 142 µs` 原始条件的完整还原

### 1.1 它到底是谁减谁（算术复原，`[实测]`）

原文件 `D:\cann2026\ref\research\W571y_LAUNCH_TAX.md:11-16` 自己给出了这个数**唯一能复现的那一次减法**：

```
15 324.49 − 14 182.39 = 1 142.10
```

两个数都能在账本里找到，且都是 12 格里的第 6 格（`n=200, batch=3, uplo=0`，`ref\research\W571_JUDGE_PROTOCOL.md:41`）：

| 数 | 值 | 出处 | SID | ObjectId 解码（`[推导]`：前 8 hex = Unix 秒） |
|---|---|---|---|---|
| 被减数 | `15 324.49 µs` | `work\w480\SUBMISSIONS.md:62`（canary-4） | `6ae48bdc` | `0x6ae48bdc` = `1 794 512 508` → **2026-10-30 20:21:48 +08** |
| 减数 | `14 182.39 µs` | `work\w480\SUBMISSIONS.md:75` | `6ae5e1a0` | `0x6ae5e1a0` = `1 794 696 096` → **2026-10-31 20:40:00 +08** |

> **减数不是 canary-4 的基线，而是一个晚 25.3 小时的构建。** 这一步就是全部问题的起源。
> 真正的对照是 canary-1（`6ae480cb` = **2026-10-30 19:34:35 +08**），与 canary-4 相隔 47 分钟：
> `15 324.49 − 14 352.55 = +971.94 µs`（`work\w505\cany\c1.txt` 第 6 格 + `c4.txt` 第 6 格，两个文件已逐字核对）。

### 1.2 原始测量条件（重建表）

| 项 | canary-1（基） | canary-4（"税"侧） | 出处 |
|---|---|---|---|
| 提交 SID | `6ae480cb` | `6ae48bdc` | `work\w480\SUBMISSIONS.md:61,62` |
| 榜面 ID | `1020301` | `1020968` | `work\w505\cany\c1.txt` / `c4.txt` 首行 |
| 被测 kernel | `w505\canary\op_kernel\linalg_eigh.cpp` | `w503\proto\sync\op_kernel\linalg_eigh.cpp` | 源码 |
| `blockDim`（下发） | **20**（`SetBlockDim(num_cores_aiv / 2)`） | **40**（`SetBlockDim(num_cores_aiv)`） | c1 host `:52`；c4 host `:57` |
| kernel type | `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` | `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)` | c1 kernel `:7907`；c4 kernel `:7883` |
| 调度模式 | **未设**（无 `SetScheduleMode`） | `context->SetScheduleMode(1)` | c4 host `:61`；c1 host 全文无此调用 |
| 全核屏障 | **实际 0 次**（`SyncAll()` 在 `if (n == 4242)` 死分支里） | **每核恰好 1 次**（`if (GetBlockNum() > 1) SyncAll();` 在所有 return 之前） | c1 kernel `:7921-7925`；c4 kernel `:7893-7895` |
| 系统 workspace | n ≤ 64 → `currentWorkspace[0] = 0` | n ≤ 64 → `EIGH_WS_PAD_BYTES` 体系 **32 MB** | c1 host `:62-68`；c4 host `:66-85` |
| n > 64 workspace | `EIGH_WS_PAD_BYTES`（16 MB）主体 | 同左（per-slice 字节数未变） | c4 host `:66-85` |
| `maxSweeps` / `tol` | `400` / `1e-7f` | `400` / `1e-7f` | **相同**，不是混淆项 |
| 判题形状 | `(ni, batch)` = `(16,1)(64,4)(256,4)(15,1)(50,3)(200,3)`，12 格 = 6 形状 × uplo | 同左 | `W571_JUDGE_PROTOCOL.md:41` |
| 计时口径 | `Task Duration(us)`，`iterations: 5` **取平均**，只算设备侧 | 同左 | `W571_JUDGE_PROTOCOL.md:25-31,59-72` |
| 预热 | `msopprof --warm-up` **默认 5**（`ref\research\_pdf_tmp\msop\user_guide_msopprof_user_guide.md:93`，范围 `[0,500]`）⇒ 量到的是第 6–10 次 launch，**升频斜坡中段** | 同左 | 同上 |
| 壁钟/温度控制 | 无记录 | 无记录 | — |
| 重复次数 | **1**（榜面每次提交只有一读数） | **1** | — |

### 1.3 逐条：为什么这个数可疑

**(S1) 五个变量同时变，一个"税"字把五个都算进一个数。**
canary-1 → canary-4 同时改了：`blockDim 20→40`、`AIV_ONLY→MIX_AIV_1_0`、加 `SetScheduleMode(1)`、`0→1 次 SyncAll`、n≤64 的 `workspace 0→32 MB`（见 1.2 表）。任何一项都足以单独造成 ms 级差异。**"宽 launch 税"这个名字本身就是在给五项混合效应起名。**

**(S2) 减数是跨天的另一个构建（1.1 节）。** 这是最硬的一条：`1 142.10` 是一个**跨 25.3 小时、跨构建**的差分，任何单变量结论都不可能从它推出来。

**(S3) `14 922 + 1 142 = 16 064` 这个数在账本里从没出现过。**
`work\w525\n200mc\NOTE.md:18` 写「`14 922 µs → ≈ 8.0 ms（est 口径）/ ≈ 9.1 ms（含 +1 142 µs launch 税）`」，`:307-317` 的算式是 `工作量的墙钟差 = 14 922 / 1.87 = 7 979; 候选总耗时 = 7 979 + 1 142 ≈ 9 121`。**`14 922` 是指令计数口径的 est 值，`1 142` 是另一口径的差分；两者相加减没有物理意义**（`me`：`W571_JUDGE_PROTOCOL.md:25-31` 已确认判题只算设备侧，而 `14 922` 是 hostsim 的复合 est 指标）。

**(S4) n ≤ 64 的 4 格是"统一 +1.4…+2.5 ms 的平移"，这是 32 MB workspace 的形状，不是 launch 的形状。**
`[实测]` 逐格差分（`c4.txt` − `c1.txt`）：

| 格 | 形状 (n,batch) | canary-1 | canary-4 | Δ | c5（同 host、多 7 屏障） |
|---|---|---|---|---|---|
| tc01 | (15,1) | 66.07 | 1 502.95 | **+1 436.88** | 1 556.79 |
| tc04 | (16,1) | 58.20 | 2 528.35 | **+2 470.15** | 3 095.32 |
| tc05 | (50,3) | 481.74 | 2 910.04 | **+2 428.30** | 1 810.98 |
| tc02 | (64,4) | 761.98 | 2 549.29 | **+1 787.31** | 3 095.32 |
| tc03 | (256,4) | 190 403.23 | 192 352.84 | +1 949.61 | 189 495.20 |
| tc06 | (200,3) | 14 352.55 | 15 324.49 | **+971.94** | 14 031.32 |

> n=15 的真实计算量按本仓价格模型是 `16.12 ns × 指令数`，量级 50 µs；**一个 n=15 的 launch 凭空贵 1 437 µs，等于贵了 29 倍**。
> 而 launch 侧唯一真的随 blockDim 变的东西是 workspace 声明/清零 —— 而这段代码里 n≤64 的 workspace 正好从 `0` 变成 `32 MB`（c1 host `:62-68` vs c4 host `:66-85`）。
> `[推导]` 32 MB 在 1 650 MHz 下按 128 B/cycle（=211 GB/s，A2 UB↔GM 官方值）写一遍 ≈ 152 µs；读+写+两次 DCCI ≈ 300–600 µs；再叠加 "MIX 形态每核多付一次 workspace 声明/清零"（`work\w517\MIXSKEL_NOTE.md:73`）⇒ 1.4–2.5 ms 完全在合理区间。**这是 workspace 签名，不是 launch 签名。**

**(S5) 同一形状的两个 uplo 孪生格给出的 Δ 差 954 µs。**
tc01 与 tc07 **都是 `(15,1)`**（只差 uplo），Δ 分别是 `+1 436.88` 和 `2 460.55 − 69.19 = +2 391.36`，**相差 954.48 µs**。同理 `(64,4)` 两格差 `597.10 µs`，`(256,4)` 两格差 `606.70 µs`。**⇒ 这个差分口径本身的重复性误差约 ±0.6…±1.0 ms**，比要测的 972 µs 还大。

**(S6) canary-5 是一条免费的"漂移尺"，它把尺子量穿了。**
`[实测]` canary-4 与 canary-5 的 **host 文件哈希完全相同**（`A2CF9D9CBF18D9F6D18E4BC3C1F363A8BEA52C13FD699F0F784ECB367A13B2F6`，6 571 B），kernel 只差一行：

```
canary-4: AscendC::SyncAll();                        // 每核 1 次
canary-5: const int64_t syncIters = (uplo == 0) ? 1 : 8; for (...) AscendC::SyncAll();   // uplo=1 时每核 8 次
```

于是 6 个 uplo=1 格构成一次**只加工作量**的对照（`c4.txt` → `c5.txt`）：

| 格 | 形状 | canary-4 | canary-5（+7 次全核屏障） | Δ |
|---|---|---|---|---|
| tc07 | (15,1) | 2 460.55 | 1 719.80 | **−740.75** |
| tc10 | (16,1) | 2 193.15 | 1 525.25 | **−667.90** |
| tc11 | (50,3) | 2 883.35 | 2 042.89 | **−840.46** |
| tc08 | (64,4) | 3 144.01 | 2 452.45 | **−691.56** |
| tc09 | (256,4) | 187 981.28 | 185 182.38 | **−2 798.90** |
| tc12 | (200,3) | 15 362.49 | 14 303.14 | **−1 059.35** |

> **6/6 全为负，且幅度 0.67–2.80 ms。** 多干了 7 次全核屏障却一致更快 ⇒ 唯一解释是**提交批次之间的漂移 ≥ 1.1 ms**（同 host、同 kernel、5 分钟内）。
> 这条同时给出一个上界：`7 × τ(40) ≤ 漂移量级`，即 **τ(40) 不可能达到 `23–92 µs/次`**（那 7 次就是 161–644 µs，虽然仍可能被 1.1 ms 漂移盖住，但 §4 会用更严格的法子单独测）。

**把 n=200 那一格的三次提交 × 两个孪生格共六次观测摆出来看，`+972 µs` 连统计显著都做不到**（`[实测]`+`[推导]`）：

```
n=200（tc06 + tc12）六次观测：14 031.32  14 303.14  14 352.55  14 536.89  15 324.49  15 362.49
                               mean = 14 651.81   σ(样本) = 559.80
两两之差的 σ = σ√2 = 791.61
+971.94 µs           = 1.23 σ      双侧 p ≈ 0.22     ← 不显著
+1 142.10 µs（伪）    = 1.44 σ      双侧 p ≈ 0.15     ← 不显著
```

> **⇒ 不是"效应小"，是"效应不存在于这个信噪比之下"。** 判题每次提交只给 1 个读数、`iterations: 5` 取平均、预热 5 次（§1.3 S7），
> 在这套协议下**任何 < 2 ms 的差都不可判**。这就是为什么必须换到 `msopprof op + --warm-up ≥ 30 + R ≥ 50` 的工装上（§3）。

**(S7) 判题协议本身把 12 个数锁在"平均 5 次、无预热"的斜坡上。**
`msopprof --warm-up` 默认 5（`[文档]` `user_guide_msopprof_user_guide.md:93`），而 910B 升到 1.65 GHz 需要 ~25 次 launch（本仓标定：第 1–5 次 14.0–14.9 µs、第 6–21 次 7.2–7.5 µs、第 26 次起 4.3–4.5 µs，`[实测]` `W571_JUDGE_PROTOCOL.md` 频点节）。**⇒ 每个榜面数字都带着一段未收敛的时钟状态；而"要启动多少个核"本身会影响升频/驻留，这会把 launch 相关的差异系统性放大成毫秒级假象。**

**(S8) 这个数在全仓没有第二个独立来源。**
`W571y_LAUNCH_TAX.md` 自己做过溯源：`1 142` 最早出现在 `work\w525\n200mc\NOTE.md:18,307-317,376`（2026-11-01 00:42），且在 `w503 / w505 / w517 / w522 / w523 / w524` 六个工作目录里**一次也没出现过**。它的全部"权威性"来自 `W571_SYNC_COST.md:146,363-369` 把 `[本项目实测]`、`置信度 中高` 两个标签贴上去的那一下（`[注释]`，非测量）。

### 1.4 它假在哪儿：本仓自己的账本已经把上界钉在 6 µs

这一条不需要任何新实验，只用已有的 12 格数据。

`[实测]`+`[推导]` 本仓价格模型（`D:\cann2026\当前状态与待办.md:75-82`）：

```
t ≈ 16.12 ns × 指令条数 + 10.57 ns × rep 数 + 6.0 µs     样本外误差 ≤ 2.6%，n=16/50/64/200 四档验证
```

- 这 4 档**全部** `blockDim = 40`（`cann-eigh\op_host\linalg_eigh.cpp:12,46,48`：`SetBlockDim(platform.GetCoreNumAiv())`，无分支、无按 n 调整）。
- 截距 `6.0 µs` 就是"`p = 40` 时每次调用的固定开销"。它同时能拟合 `n=16`（≈ 58 µs）和 `n=200`（≈ 14 900 µs）—— **相差 250 倍的两个尺度共用同一个 6.0 µs 截距**。
- 若真有 `+1 142 µs` 的逐次固定税，截距必须 ≥ 1 148 µs ⇒ `n=16` 的预测值会从 58 µs 变成 1 200 µs，**误差 20 倍，模型不可能拟合到 2.6%**。
- 交叉验证（`[文档]`，第三方、同代硅、同口径）：`https://hpc101.zjusct.io/lab/Lab3.5-AscendC-Op/` 第 317–319 行 —— 用 **body 几乎为空的算子**、只改 `<<<blocks>>>`、用 `msprof op` 测 `Task Duration`：**"约 2 核 0.67 µs → 40 核 2.25 µs"**，并明说"随启动核数近似线性增长……本身处在微秒量级"。
- 再交叉（`[推导]`，官方地板曲线外推）：A2 空 kernel Mix 口径 `p=1/2/8/10/16/20/24 → 2.72/4.16/5.96/7.42/9.20/11.84/12.66 µs`（转引 `ref\research\MEAS_TAU_PLAN.md:368`），"满核头开销约 20~21 µs"（转引 `MEAS_TAU_PLAN.md:371`）⇒ 外推到 `p=40` ≈ 20.2 µs。**这是三个独立先验里最高的一个，也只有 20 µs。**

> **⇒ `blockDim = 40` 的逐次固定开销的真实上界 ≈ 6 µs（本仓口径）/ 2.25 µs（第三方 AIV 口径）/ 20 µs（官方 Mix 口径）。**
> **`1 142 µs` 比最大的那个上界还大 57 倍。它不是"税"，它是"未控制的差分 + 批次漂移 + 跨天基线"。**

### 1.5 还原后的正确表述（建议全仓替换）

> **旧**（`W571_SYNC_COST.md:146,150`、`LIT_ROOFLINE_N256.md:288,445`）：
> `宽 launch（40 块 + batchmode）税 = +1 142 µs（本项目实测）`
>
> **新**：
> `canary-1 → canary-4 的差分在 n=200 格是 +972 µs（单次读数，重复性误差 ±0.6…±1.0 ms，落在批次漂移内）；
> 该差分同时混入了 blockDim 20→40、AIV_ONLY→MIX_AIV_1_0、SetScheduleMode(1)、0→1 次 SyncAll、n≤64 workspace 0→32 MB 五个变量。
> 其中 MIX_AIV_1_0 单独测过：+818 µs @n=200、+4 034 µs @n=256（SID 6ae56e81，12/12 Pass）。
> blockDim 40 vs 20 的单独成本上界 ≈ 6 µs（本仓 12 格模型截距）/ 2.25 µs（第三方 910B4 空 body 实测）。
> **⇒ 不存在 1 142 µs 的宽 launch 税；该数不应再进入任何预算表。**`

---

## §2 代码证据：「宽 launch」在哪里可能真的变贵

只看**能付钱的地方**。审计对象：底座 `D:\cann2026\cann-eigh\`（干净、无并行）、以及唯一真实实现多核并行的 `D:\cann2026\work\w525\n200mc\`（n=200 满核形态）。

### 2.1 底座 kernel：`blockIdx ≥ batch` 的核到底付了什么

`[实测]` 逐行核过 `cann-eigh\op_kernel\linalg_eigh.cpp`（232 行）。一个"分到 0 个矩阵"的核（`blkIdx ≥ batch`）在 `blockDim = 40`、`batch = 3` 时（37 个核）执行的全部内容是：

| # | 成本项 | `file:line` | 量级 |
|---|---|---|---|
| 1 | 40 B `TilingData` 整体拷贝 `td_ = *__tp`（GM→stack） | `:157` `op.SetTiling(tiling_data)` → `:143`；本地宏 `:12-20` | `[文档]` "拷贝耗时为 us 级别"（`limit_tiling_data_size`） |
| 2 | `TPipe pipe;` 构造 | `:177` | **官方反模式**，见 2.6 |
| 3 | 3 次 `pipe.InitBuffer` | `:179-181` | UB 分配记录，非实测成本 |
| 4 | `GetBlockIdx()/GetBlockNum()` 两次读 | `:174-175` | 单周期级 |
| 5 | `for (b = blkIdx; b < batch; b += blkNum)` 判断失败即退出 | `:186` | 0 |

**关键事实（支撑"底座是最干净的探针载体"）**：
- `[实测]` 全文**没有** `SyncAll`、**没有** `GetBlockNum()` 分支、**没有** workspace 使用（host `:50` `currentWorkspace[0] = 0`）。
- `[实测]` `TilingData` 只有 **10 个字段 = 40 B**（`op_kernel\linalg_eigh_tiling.h:10-21`），且其中的 `numBlocks` 字段**在 kernel 里从未被读**（kernel 用 `GetBlockNum()`）⇒ 这正是官方文档点名的反模式（`limit_tiling_data_size.html`：`numBlocks` 不必进 TilingData）。
- ⚠️ **但底座的 UB 申请在 n=256 上会溢出**：`:179-180` 两个 `n*n*4` = 2 × 256 KB = 512 KB ≫ 192 KB/AIV ⇒ 底座是骨架，n=256 的实跑走 D&C 路。**探针里必须用探针自己的常量控制 UB，不能照抄这两行**（§3.2 已处理）。

### 2.2 `blockDim` 真正进入 kernel 逻辑的地方：只有 3 处

**(a) `GetBlockNum()` 读一次。**
`cann-eigh\op_kernel\linalg_eigh.cpp:175`；`w525\n200mc\op_kernel\linalg_eigh.cpp:8167`。
成本：1 条标量指令。**不随 blockDim 增长。**

**(b) 任务映射：`b = blkIdx; b += blkNum`。**
`cann-eigh:186`。这是 `[实测]` 唯一一处 blockDim 影响语义的地方：多一个核 = 多一个模 `blkNum` 的余数类。**对 n=200/batch=3 这种 `batch < blkNum` 的情形，后 37 个核什么都不做** —— 这是"宽 launch 白造核"的真实形态，而它付的钱就是 2.1 表里那 5 项。

**(c) 并行宽度：`nSub = blkNum / batch`。** ← **这是唯一一处 blockDim 会放大"每核工作量"的地方**
`work\w525\n200mc\op_kernel\linalg_eigh.cpp:8289-8295`：

```cpp
const bool parOk = n2Ub && (batch >= 1) && (blkNum >= batch) &&
                   ((blkNum % batch) == 0) && ((blkNum / batch) >= 2);
const int64_t nSub        = parOk ? (blkNum / batch) : 1;
const int64_t sub         = parOk ? (blkIdx / batch) : 0;      // 核心→子组（跨步！）
const int64_t batchStart  = parOk ? (blkIdx % batch) : blkIdx; // 核心→矩阵
const int64_t batchStride = parOk ? batch : blkNum;
```

> **结论 A（给 §5 用）**：`blockDim` 不是"每矩阵核数"，是**总网格大小**；每矩阵核数 = `blockDim / batch`。
> 所以「`blockDim = 10`、每矩阵 10 核」在 `batch = 4` 时数学上不成立（10/4 = 2.5）。见 §5.1。
> **结论 B**：`parOk` 里的 `blkNum % batch == 0` 是硬门 —— `batch = 4` 时 **只有 `blockDim ∈ {4,8,12,…,40}` 合法**，`10/20/40` 里 `10` 直接掉回串行（`nSub = 1`）。

### 2.3 `wantPs` 把并行宽度封在 4 —— n=256 的 40 核路线在这里被掐死

`work\w525\n200mc\op_kernel\linalg_eigh.cpp:8300-8305`：

```cpp
if (parOk) {
    const int64_t wantPs = (n + 63) / 64;               // n=256 ⇒ (256+63)/64 = 4
    const int64_t ps     = (nSub < wantPs) ? nSub : wantPs;   // ps = min(nSub, 4)
    const int64_t pw2    = ((n + ps - 1) / ps + 7) / 8 * 8;
    parPost0 = sub * pw2;
    parPostW = (parPost0 < n) ? ... : 0;                // sub >= 4 的核：pw = 0
}
```

`[推导]` n=256 时 `wantPs = 319/64 = 4`（整数除法），故 `ps = min(nSub, 4) = 4`，每段 64 列。
**`sub ≥ 4` 的子组 `parPostW = 0`**，`:3297` 的注释自己写着「`p0 ≥ n` 的核 `pwe = 0` —— 它不进任何屏障、也不写任何东西」。
但这些核**仍然要重放整条 `(s,c,p,g)` 标量递推、仍然要参加每一次 `EighParSync()`**（所有调用点都在 `if (nSub > 1)` 之下，不是 `if (parPostW > 0)` 之下，`:4849, :7064-7124`）。

> **⇒ `batch = 4` 时，`blockDim = 40`（`nSub = 10`）里有 6/10 个子组在给自己所在矩阵白干；`
> `16 < blockDim ≤ 40` 这段区间买不到任何新的输出分工，只买到重复劳动。**
> 这是比"launch 税"大 2 个数量级的真问题（§5.3）。

### 2.4 税 (b)：per-core 白付工作 —— 已量化，且随 n 增长

`[实测指令计数]` `work\w525\n200mc\NOTE.md:292-303`（hostsim est 表）：

| blocks | 每核 est | 相对 1 块 | 总 `vecElems` | 相对 1 块 |
|---|---|---|---|---|
| 1 | 1 937 242 | 1.000 | 99 M | 1.00× |
| 20 | 1 221 019 | 0.630 | 324 M | **3.27×** |
| 40 | 1 035 491 | 0.534 | 573 M | **5.79×** |

- 端到端加速比只有 **1.87×**（`NOTE.md:17`），而 20→40 只值 **1.18×**（`1 221 019 / 1 035 491`）。
- 原因（`[注释]` `NOTE.md:359-369`）：QL 旋转的 `(s,c,p,g)` 标量递推**每核都得重放**；段 3b/4/5 为保逐位相同**每核都做整幅**。
- 这三条把"40 核"的收益上限锁在 ~1.9×，**与 launch 毫无关系**。

> **⇒ 对 n=256 的 40 核方案的真正威胁是 (b)：40 核下的"总工作量"是 1 核的 5.8 倍。**
> 若 n=256 沿用同一形态，则 `79 µs` 目标要先付 5.8× 的重复工作量 —— 这一项必须先算进 §5 的模型。

### 2.5 TilingData 拷贝随 blockDim 增长吗？—— 不增长，但**每核一份**

`[文档]` `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/limit_tiling_data_size.html`：
> `GET_TILING_DATA` 把 TilingData 从 GM 拷到 AI 处理器栈上；"由于 GM 访问效率较低……**拷贝耗时为 us 级别**"；并点名"`numBlocks` 这类可由 `GetBlockNum()` 得到的量不必放进 TilingData"。

- 结构体大小**与 blockDim 无关**（40 B，`linalg_eigh_tiling.h:10-21`）。
- 但**每核都要拷一次** ⇒ 总 GM 读 = `blockDim × 40 B`；更贵的是**同地址并发**（见 2.7）。
- `[注释]` 本仓 `work\w525\n200mc` 的 TilingData 远大于 40 B（含 `maxSweeps/tol/reserve` 等），拷贝量级按 us 计 ⇒ 在 40 核上是 `40 × us` 的**聚合**，但**关键路径**仍是单核的那一份。**它不会表现为"blockDim 越大越慢"，只会表现为"地板抬高"。**

### 2.6 `workspace` 随 blockDim 增长吗？—— 不增长；随 batch/切片增长

`[实测]` canary-4 host `:66-85`：`needGmWs = (n > 64 && n <= 256)`；
- n ≤ 64：`sysWs + PAD` = **32 MB**（常数，与 blockDim 无关）
- n > 64：`sysWs + PAD + numSlices × perSlice`（**per-slice 字节数不含 blockDim**）

`[文档]` `remove_workspace_redundancy.html`：kernel 的 `workspace` 入参本身就是用户 workspace，`SetSysWorkspace/GetUserWorkspace` 与判空都是冗余。
⇒ **workspace 的量级完全由 n 和切片数决定，`blockDim` 不进这个公式。** §1.3(S4) 的 32 MB 平移与 blockDim 无关，**只与 canary-4 那次 ws 策略改动有关**。

### 2.7 `SyncAll` 的资源要求**确实线性依赖核数**（唯一一处真·线性）

`[文档]` `https://github.com/Ascend/agent-skills/blob/HEAD/skills/ascendc-operator-code-gen/references/sync-control-api.md`（本地转储 `work\w503\pages\0f2b84d7bb3ecb23.txt:119-137`）：

```
软同步: SyncAll(gmWorkspace, ubWorkspace, usedCores = 0)   // 3 参
硬同步: SyncAll()                                          // 0 参
空间要求: gmWorkspace ≥ 核数×32 Bytes, ubWorkspace ≥ 核数×32 Bytes
产品支持: Atlas A3 √ | Atlas A2 √ | Atlas 200I/500 A2 × | Atlas 推理 AI Core √ | Atlas 训练 √
```

- 40 核 ⇒ GM 1280 B + UB 1280 B。**这就是全栈里 `blockDim` 唯一直接进资源公式的地方，量级 1 KB。**
- ⇒ `P3`（"系统 workspace ≥ 16 MB"）**不是 SyncAll 的空间要求**，是别的机制（`work\w525\n200mc\op_kernel\linalg_eigh.cpp:3295` 的 P3 陈述与官方空间要求差 4 个数量级）。**这条要单独立项查**（§7）。
- 另有一条硬约束（`[文档]` `https://github.com/Ascend/torchair/blob/HEAD/docs/zh/ascend_ir/features/advanced/super_kernel_scope.md`，转储 `work\w503\pages\98fda2136621de82.txt:48`）："若子算子启动核数小于 SuperKernel 启动核数且使用了 SyncAll……会出现算子执行卡住或超时" ⇒ **"启动核数必须等于参与核数"是平台级约束**，与仓内 `P1`（子集 launch 必挂）互相印证。

### 2.8 哪些"证据"其实不存在（否定清单）

| 曾被怀疑的机制 | 审计结论 | 依据 |
|---|---|---|
| kernel 内有 `blockIdx` 相关的串行化（某一核等其它核） | **不存在**。底座零屏障；`w525` 的屏障数固定 1，与 blockDim 无关 | `cann-eigh` 全文无 `SyncAll`；`w525:4849` |
| `GetBlockNum()` 分支导致不同核走不同路径 | **不存在**于底座；`w525` 只有 `parOk` 一条（与 n 有关，与 blockDim 通过整除门有关） | `cann-eigh:175`；`w525:8289` |
| TilingData 拷贝随 blockDim 变大 | **不成立**（大小恒定），只有"每核一份" | `linalg_eigh_tiling.h:10-21` |
| workspace 随 blockDim 变大 | **不成立** | canary-4 host `:66-85` |
| 常量表**随 blockDim 变大** | **不成立**；但有"**同地址并发读**"的固定罚 | 官方四源之一，见 2.9 |
| launch 固定开销随 blockDim 线性增长 | **成立，但斜率 ≈ 0.04 µs/核**（第三方 910B4 空 body：2 核 0.67 → 40 核 2.25 µs）；官方 Mix 地板斜率 0.43 µs/核 | hpc101:319；`MEAS_TAU_PLAN.md:368` |

### 2.9 官方给出的四个"头开销"来源（这是"宽 launch"现象的唯一权威描述）

`[文档]` `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html`：

| # | 来源 | 是否随核数增长 | 能不能用空 body 看见 |
|---|---|---|---|
| 1 | 核启动 | **线性** | ✅ 看得见（这就是空 body 探针测的东西） |
| 2 | 核取址 TLB MISS | 随核数增长（每个新核首次取址都要 miss） | 部分（第一次 launch 有，稳态后缓存热） |
| 3 | **同地址访问冲突**（多核同时读同一 GM 地址） | **随核数增长** | ❌ 空 body 看不见（空 body 不读） |
| 4 | 变量资源初始化 | 每核一次 | ✅ 部分看得见 |

原文结论（同一页）：
- "**头开销会随着使用的核数增加而增加**"；
- "整体耗时在**微秒级别**……可以通过**减少启动核数并增加单核计算量**的方式来获得性能提升"；
- **kernel type 陷阱**：框架自动识别默认 `AIC:AIV = 1:2`，一个纯 Vector 算子若被声明成 Mix，会额外拉起 Cube 核并付它们的启动开销 ⇒ **必须手动设 kernel type**。

> **⇒ 官方文档给这个现象封了顶：几十微秒。`+1 142 µs` 不在这个现象的射程内。**
> **⇒ 同时它给出了 (b) 的机制名："同地址访问冲突"（源 3）—— 40 个核同时读同一张常量表/同一份 TilingData。这是唯一一个"blockDim 变大、空 body 看不见、而真身看得见"的机制，也正是 §4 要单独隔离的那一项。**

---

## §3 单变量探针（可直接照抄）

### 3.1 设计要满足的 9 条（逐条对应已知陷阱）

| # | 要求 | 为什么 |
|---|---|---|
| D1 | **同一份二进制**覆盖所有档位 | 避免"两次编译 → 寄存器分配/指令调度不同"污染差分（`MEAS_TAU_PLAN.md:377` 同一顾虑）⇒ 用 **环境变量在 TilingFunc 里取值 + `GetBlockNum()` 在 kernel 里读**，`blockDim` 只由 host 数字变 |
| D2 | `--warm-up ≥ 30` | 升频需 ≥ 25 次 launch（§1.3 S7）；判题默认 5 恰好落在斜坡里 |
| D3 | 每档 **R ≥ 50**，报 **median + P10/P90** | 实测批间漂移 ±0.6–2.8 ms（§1.3 S5/S6）⇒ 单次读数无意义 |
| D4 | 同时输出 `Task Duration(us)` 与 `aiv_total_cycles` | `Task Duration` 含"派发到处理器 + 结束响应"（`[文档]` `user_guide_msopprof_performance_data.md:463`）；`aiv_total_cycles` 是纯核内周期（`quick_start_msopprof_quick_start.md:105`）。两者一分，就能把 **dispatch 税** 和 **核内税** 拆开 |
| D5 | 每档都跑**同一次会话**，且**交错顺序**（p 序列正跑一遍反跑一遍） | 把"漂移"变成可观测（正反差异 = 漂移） |
| D6 | `p ∈ {1,2,4,8,10,16,20,40}` | 1/4/40 给判据；中间档区分"截距型税"与"斜率型税"（§3.6） |
| D7 | 空 body 与真身**同一二进制**、同一个 `if` 切换 | 保证"空 body 里省掉的东西"就是真身里付的东西 |
| D8 | `b` 只出 `f`/`d` 标签，不出结论 | 探针只产数据；结论在 §3.6 的树里 |
| D9 | **`blockDim = 40` 的屏障臂必须另起一个 MIX 构建** | `KERNEL_TASK_TYPE*` 是编译期单一声明（`MIXSKEL_NOTE.md:51`），无法运行时切 |

### 3.2 kernel（照抄，唯一改动是 `#include` 路径）

```cpp
// ============================================================================
//  eigh_launch_probe.cpp  —— 宽 launch 单变量探针 kernel
//  纪律：本文件不属于任何出货形态，只用于测量。
//  p 只从 GetBlockNum() 读；所有档位共用同一份二进制（D1）。
//  probeMode 从 TilingData 首字段读（4 B 标量 GM 读，全档位共同成本，差分时抵消）。
// ============================================================================
#include "kernel_operator.h"
#include "eigh_launch_probe_tiling.h"

using namespace AscendC;

// ---- [A] 空 body：只付 核启动 + 调度（+ 4 B TilingData 标量读）
// ---- [B] + TilingData 整结构拷贝（手写 GET_TILING_DATA，等价于官方宏）
// ---- [C] + UB 申请（模拟真身的 InitBuffer 数量，大小由 kUbFloats 控）
// ---- [D] + 每核读一遍常量表（同地址并发读 = 官方头开销源 3）
// ---- [E] + K 次全核屏障（仅 MIX 构建、仅 p=40）
// ---- [F] 真身（由 EIGH_PROBE_REAL_INCLUDE 指定要包的 kernel 头）

class KernelEighLaunchProbe {
public:
    __aicore__ inline void Process()
    {
        // ---- 4 B 标量读：所有档位都付，差分时抵消 ----
        __gm__ EighProbeTiling* tp = (__gm__ EighProbeTiling*)tilingGm_;
        const int32_t mode = tp->probeMode;
        const int32_t kK   = tp->syncIters;

        const int32_t p = (int32_t)GetBlockNum();
        (void)p;

        if (mode == 0) { return; }                       // [A]

        // ---- [B] 整结构拷贝（与 cann-eigh/op_kernel/linalg_eigh.cpp:12-20 同构）----
        EighProbeTiling td = *tp;
        if (mode == 1) { return; }

        // ---- [C] UB 申请 ----
        TPipe pipe;
        TBuf<TPosition::VECCALC> tA, tQb, tSz;
        pipe.InitBuffer(tA,  (int32_t)(td.ubFloatsA  * sizeof(float)));
        pipe.InitBuffer(tQb, (int32_t)(td.ubFloatsB  * sizeof(float)));
        pipe.InitBuffer(tSz, (int32_t)(td.ubFloatsC  * sizeof(int32_t)));
        LocalTensor<float> A  = tA.Get<float>();
        LocalTensor<float> Qb = tQb.Get<float>();
        LocalTensor<int32_t> Sz = tSz.Get<int32_t>();

        if (mode == 2) {
            // 摸一下首尾，避免编译器把 InitBuffer 优化掉（不要 Duplicate，避免引入 repo 检查）
            float v = A.GetValue(0) + Qb.GetValue(0) + (float)Sz.GetValue(0);
            if (v == 12345.678f) { A.SetValue(0, v); }
            return;
        }

        // ---- [D] 每核读一遍常量表：所有核读【同一段】GM ⇒ 同地址并发读 ----
        //      （D2 变体：把 stride 改成按 p 分散，用于分离"同地址冲突"与"读量"）
        if (mode == 3) {
            GlobalTensor<float> tab;
            tab.SetGlobalBuffer((__gm__ float*)td.tblGm, td.tblFloats);
            float acc = 0.0f;
            int64_t step = (td.tblStride == 0) ? 1 : td.tblStride;   // 1 = 同址；8 = 分散
            for (int64_t i = 0; i < td.tblFloats; i += step) { acc += tab.GetValue(i); }
            if (acc == 12345.678f) { A.SetValue(0, acc); }
            return;
        }

        // ---- [E] K 次全核屏障（只在 MIX 构建 + p == 40 时合法，见 P1）----
        if (mode == 4) {
            for (int32_t i = 0; i < kK; ++i) { AscendC::SyncAll(); }
            return;
        }

        // ---- [F] 真身（可选；不定义 EIGH_PROBE_REAL_INCLUDE 时 mode>=5 退化成 [A]）----
#ifdef EIGH_PROBE_REAL_INCLUDE
        EighProbeReal(tilingGm_, gmWs_, in_, out_);
#else
        return;
#endif
    }

    __aicore__ inline void Init(GM_ADDR tiling, GM_ADDR workspace,
                                GM_ADDR in, GM_ADDR out)
    {
        tilingGm_ = tiling;
        gmWs_     = workspace;
        in_       = in;
        out_      = out;
    }

private:
    GM_ADDR tilingGm_{nullptr};
    GM_ADDR gmWs_{nullptr};
    GM_ADDR in_{nullptr};
    GM_ADDR out_{nullptr};
};

extern "C" __global__ __aicore__ void eigh_launch_probe(
    GM_ADDR tiling, GM_ADDR workspace, GM_ADDR in, GM_ADDR out)
{
#if defined(EIGH_PROBE_MIX)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);   // 屏障臂必须 MIX（P4）
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);      // 扫描臂必须 AIV_ONLY，否则 p<40 的 SyncAll 非法
#endif
    KernelEighLaunchProbe op;
    op.Init(tiling, workspace, in, out);
    op.Process();
}
```

> ⚠️ **注意两件本文刻意没做的事**：
> 1. `mode == 4` 的屏障**没有**按 `uplo` 改次数 —— 每核 K 次，全档位同值（`P1` 纪律 a）。
> 2. **`mode == 4` 只允许 `p == 40`**。宿主要在 `mode == 4` 时强制 `SetBlockDim(40)`，否则按 `P1` 会**永久挂死**（不是变慢，是 forever hang，`work\w525\n200mc\op_kernel\linalg_eigh.cpp:3292-3293`）。子集 launch 的安全性只在"零屏障"时成立。

### 3.3 tiling 头 + host（照抄）

```cpp
// --------------------------- eigh_launch_probe_tiling.h ---------------------------
#pragma once
#include <cstdint>

// 40 B 的 4 倍以内：只放探针需要的量。注意官方反模式：不要放 can be derived 的量。
struct EighProbeTiling {
    int32_t  probeMode;    // 0..5 见 kernel
    int32_t  syncIters;    // mode==4 时的 K
    uint32_t ubFloatsA;    // UB 申请量（float 计）
    uint32_t ubFloatsB;
    uint32_t ubFloatsC;
    uint32_t tblFloats;    // mode==3 的常量表长度（float 计）
    int64_t  tblGm;        // 常量表 GM 地址（host 侧填入 in 的偏移）
    int64_t  tblStride;    // 1 = 同址（默认）；>1 = 按步长分散
};
```

```cpp
// --------------------------- op_host/eigh_launch_probe.cpp ---------------------------
//  关键：p / mode / K / 表长 全部从环境变量取 ⇒ 一份 .so 覆盖全部档位（D1）
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "eigh_launch_probe_tiling.h"

static int32_t envInt(const char* name, int32_t dflt)
{
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') { return dflt; }
    return (int32_t)std::strtol(s, nullptr, 10);
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int32_t coreAiv = (int32_t)plat.GetCoreNumAiv();          // 910B = 40

    // ---- p：默认 40；只允许是 (0, coreAiv] 内的整数 ----
    int32_t p = envInt("EIGH_PROBE_P", coreAiv);
    if (p < 1)      { p = 1; }
    if (p > coreAiv) { p = coreAiv; }

    const int32_t mode = envInt("EIGH_PROBE_MODE", 0);
    int32_t       K    = envInt("EIGH_PROBE_K", 1);

    // ---- P1 守卫：mode==4 必须满核，否则必然挂死 ----
    if (mode == 4 && p != coreAiv) {
        printf("[PROBE][FATAL] mode=4 requires p==%d (got %d); refusing to launch.\n", coreAiv, p);
        return ge::GRAPH_FAILED;
    }
    if (mode != 4) { K = 0; }

    EighProbeTiling* td = context->GetTilingData<EighProbeTiling>();
    if (td == nullptr) { return ge::GRAPH_FAILED; }
    td->probeMode  = mode;
    td->syncIters  = K;
    td->ubFloatsA  = (uint32_t)envInt("EIGH_PROBE_UBA", 256);
    td->ubFloatsB  = (uint32_t)envInt("EIGH_PROBE_UBB", 256);
    td->ubFloatsC  = (uint32_t)envInt("EIGH_PROBE_UBC", 256);
    td->tblFloats  = (uint32_t)envInt("EIGH_PROBE_TBL", 8192);   // 8192 float = 32 KB
    td->tblGm      = 0;                                          // 运行期由 kernel 按 in 基址偏移
    td->tblStride  = envInt("EIGH_PROBE_STRIDE", 1);

    context->SetBlockDim((uint32_t)p);

    // ---- mode==4 的三条前置（P2/P3/P4）----
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) { return ge::GRAPH_FAILED; }
    if (mode == 4) {
        ws[0] = (size_t)32 * 1024 * 1024;        // P3：canary-4 用的量级
        context->SetScheduleMode(1);             // P2：batch 模式
    } else {
        ws[0] = (size_t)0;                       // 干净臂：零 workspace，排除 ws 干扰
    }
    return ge::GRAPH_SUCCESS;
}

// 注册（略：与 cann-eigh/op_host/linalg_eigh.cpp:83-85 同构，只把 OpType 换成 EighLaunchProbe）
```

> **`EIGH_PROBE_STRIDE` 就是 2.9 的源 3 开关**：`stride=1` ⇒ 40 核读**同一段**地址（同地址冲突最大）；`stride=p` 或按 `blkIdx` 分区 ⇒ 无冲突。两次之差 = **"同地址访问冲突"的纯价格**。这是官方四源里唯一一个"空 body 看不见"的机制，也是唯一一个真正随 blockDim 增长、且能解释"宽 launch"故事的物质基础。

### 3.4 构建 + 采集（两条构建；一条驱动）

```bash
# ---------- 构建 A：AIV_ONLY（用于 p 扫描：mode 0/1/2/3）----------
bash build.sh --soc=ascend910b --pkg                       # 标准 op 包构建
# 产物：build_out/eigh_launch_probe_<hash>.run

# ---------- 构建 B：MIX_AIV_1_0（用于 mode 4 屏障臂）----------
# 只加一个宏，其余完全不变：
CXXFLAGS="-DEIGH_PROBE_MIX=1" bash build.sh --soc=ascend910b --pkg
```

```bash
#!/bin/bash
# ---------- run_probe.sh ----------
# 用法：EIGH_PROBE_RUN=/path/to/app ./run_probe.sh <buildA|buildB> <outdir>
set -u
RUN="${EIGH_PROBE_RUN:?set EIGH_PROBE_RUN to the built aclnn app}"
OUT="${2:-./prof_out}"
mkdir -p "$OUT"

WARMUP=40      # D2：≥30（升频需 ~25 次）
REPS=50        # D3：R ≥ 50

# 交错顺序（D5）：正跑一遍、反跑一遍，两遍的差即漂移
PS_FWD="1 2 4 8 10 16 20 40"
PS_REV="40 20 16 10 8 4 2 1"

run_cell() {   # $1=p  $2=mode  $3=K  $4=tag
  local p=$1 mode=$2 k=$3 tag=$4
  local d="$OUT/${tag}_p${p}_m${mode}_k${k}"
  mkdir -p "$d"
  EIGH_PROBE_P="$p" EIGH_PROBE_MODE="$mode" EIGH_PROBE_K="$k" \
  msopprof op \
      --warm-up="$WARMUP" \
      --output="$d" \
      --aic-metrics=PipeUtilization \
      "$RUN" > "$d/stdout.log" 2>&1
  echo "[done] $d  (launches = $WARMUP warmup + $REPS measured; set REPS in the app)"
}

for p in $PS_FWD; do run_cell "$p" 0 0 fwd; done   # [A] 纯 launch
for p in $PS_REV; do run_cell "$p" 0 0 rev; done   # [A] 反序
for p in 4 40;    do run_cell "$p" 1 0 fwd; done   # [B] + TilingData 拷贝
for p in 4 40;    do run_cell "$p" 2 0 fwd; done   # [C] + UB 申请
for p in 4 40;    do run_cell "$p" 3 0 same; done  # [D] 同址读
for p in 4 40;    do EIGH_PROBE_STRIDE=8 run_cell "$p" 3 0 disp; done  # [D2] 分散读
for k in 1 2 4 8 16; do run_cell 40 4 "$k" mix; done                    # [E] 屏障，必须 p=40
```

> **`REPS` 的位置**：`msopprof op` 的 `--warm-up` 管的是**它自己**的重放次数；要让同一个 app 进程里跑满 50 次，最稳的做法是**让被测 app 自己循环 40 + 50 次**（app 侧 `for r in 0..89: aclnnXxx(...)`），`OpBasicInfo.csv` 会一行一次调用，后 50 行就是测量样本。这比依赖工具的重放语义更可移植。

### 3.5 数据解析（读两张表，报五个数）

```python
# ---------- parse_probe.py ----------
# OpBasicInfo.csv 列（msopprof 官方）：Op Name, Op Type, Core Type, Task Duration(us),
#   Task Start Time(us), Task Stop Time(us), Block Dim, Mix Block Dim
#   （ref\research\_pdf_tmp\msop\user_guide_msopprof_performance_data.md:449-463）
# 逐核表列（msopprof 官方）：block_id, sub_block_id, aiv_time(us), aiv_total_cycles, ...
#   （ref\research\_pdf_tmp\msop\quick_start_msopprof_quick_start.md:105）
import csv, glob, os, statistics as st

def pct(xs, q):
    xs = sorted(xs)
    if not xs: return float("nan")
    i = (len(xs) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)

def one_cell(d, keep_last=50):
    f = os.path.join(d, "OpBasicInfo.csv")
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    td = [float(r["Task Duration(us)"]) for r in rows][-keep_last:]
    blk = [int(float(r["Block Dim"])) for r in rows][-keep_last:]
    # 逐核表：取每个 block_id 的 aiv_total_cycles，跨核取 max（关键路径）与 mean
    cyc_max, cyc_mean = [], []
    for g in glob.glob(os.path.join(d, "**", "*aiv*cycles*.csv"), recursive=True) + \
             glob.glob(os.path.join(d, "**", "core*_instr_exe.csv"), recursive=True):
        per = {}
        for r in csv.DictReader(open(g, encoding="utf-8-sig")):
            k = r.get("block_id") or r.get("core")
            v = r.get("aiv_total_cycles") or r.get("instr_exe")
            if k is None or v is None: continue
            per[k] = per.get(k, 0) + float(v)
        if per:
            cyc_max.append(max(per.values())); cyc_mean.append(sum(per.values())/len(per))
            break
    return dict(n=len(td), p=blk[-1] if blk else None,
                td_med=st.median(td), td_p10=pct(td, .10), td_p90=pct(td, .90),
                td_iqr=(pct(td,.75) - pct(td,.25)),
                cyc_max=cyc_max[0] if cyc_max else float("nan"),
                cyc_mean=cyc_mean[0] if cyc_mean else float("nan"))

def report(root):
    cells = {}
    for d in sorted(glob.glob(os.path.join(root, "*_p*_m*_k*"))):
        tag = os.path.basename(d)
        key = (tag.rsplit("_p", 1)[1].split("_")[0], tag.rsplit("_m", 1)[1].split("_")[0],
               tag.rsplit("_k", 1)[1], tag.split("_")[0])
        try:
            cells[key] = one_cell(d)
        except Exception as e:            # noqa: BLE001
            print(f"[skip] {tag}: {e}")
    # ---- 输出 1：p 曲线（核心表）
    print(f"{'p':>3} {'TD_med':>9} {'P10':>9} {'P90':>9} {'IQR':>8} {'IQR/med':>8} {'cyc_max':>12}")
    for p in ["1","2","4","8","10","16","20","40"]:
        c = cells.get((p, "0", "0", "fwd"))
        if not c: continue
        print(f"{p:>3} {c['td_med']:9.3f} {c['td_p10']:9.3f} {c['td_p90']:9.3f} "
              f"{c['td_iqr']:8.3f} {c['td_iqr']/c['td_med']*100:7.1f}% {c['cyc_max']:12.0f}")
    # ---- 输出 2：漂移尺（正跑 vs 反跑）
    print("\n[drift] p, fwd_med, rev_med, rev-fwd")
    for p in ["4","20","40"]:
        a, b = cells.get((p,"0","0","fwd")), cells.get((p,"0","0","rev"))
        if a and b: print(f"  p={p:>2}  {a['td_med']:9.3f} {b['td_med']:9.3f} {b['td_med']-a['td_med']:+9.3f}")
    return cells

if __name__ == "__main__":
    import sys
    report(sys.argv[1] if len(sys.argv) > 1 else "./prof_out")
```

### 3.6 判据树（**只看两个数**：`ΔT = TD(40) − TD(4)`，`ΔC = cyc_max(40) − cyc_max(4)`）

```
输入：TD(p) = 最后 50 次 Task Duration 的中位数；CYC(p) = 最后 50 次 max-over-blocks aiv_total_cycles 的中位数
前置：CV = IQR/median。若 TD(4) 的 CV > 10% ⇒ 【抖动未控】先 R→200 或换独占机，本树不判。
```

| 支 | 条件 | 判定 | 对 40 核路线的后果 |
|---|---|---|---|
| **B1** | `ΔT ≤ 5 µs` **且** `|ΔC| ≤ 2×10⁴` cycles | **无税**。与官方 Mix 地板 `12.66 − 4.9 ≈ 7.8 µs` 同量级或更小，且被本仓 6.0 µs 截距覆盖 | ✅ **40 核路线成立**；`1 142 µs` 判定为伪。`79 µs / 105 µs` 直接可用 |
| **B2** | `5 < ΔT ≤ 25 µs`，**且** `TD(p)` 对 `p` 线性 `R² > 0.95` | **斜率型头开销**（官方现象，0.15–0.6 µs/核），`ΔC ≈ 0` ⇒ 全部在 dispatch 侧 | ✅ **仍成立**，但预算里必须显式扣 `floor(p)`；`79 µs` 要改成 `79 + floor(40) − floor(4)` |
| **B3** | `ΔT > 25 µs` **但** `|ΔC| ≤ 2×10⁴` | **dispatch 侧税**：核内什么都没多干，`Task Duration` 却涨了（"派发到处理器 + 结束响应"随核数变贵） | ⚠️ **有条件成立**：税是常数项，只要 `目标 > 税 + floor` 就能扛；把 `TD(40)` 当常数入预算。同时**这是唯一一种能大到 ms 级、又不进 `aiv_total_cycles` 的机制** ⇒ 必须复查 §1 的榜面差分是不是它 |
| **B4** | `ΔT > 25 µs` **且** `ΔC` 同比涨（`ΔC/CYC(4) > 10%`） | **核内税**：真在核内多干活了 ⇒ 进 §4 拆 (b)/(c) | ⚠️ 按 §4.5 的三税判据定位；blockDim 本身无辜，是"每核复制的工作"或"屏障" |
| **B5** | `ΔT ≥ 200 µs` | **"宽 launch 税"成立** | ❌ **40 核方案作废**，走 §5 退路；且 `LIT_ROOFLINE` 的 `43/79/105 µs` 三档全部要重算 |
| **B6** | `25 < ΔT < 200 µs` | 介于 B2 与 B5 之间 ⇒ **必须是斜率型还是截距型**：看 `TD(1),TD(2),TD(4),TD(8)` 四点拟合的截距 | 截距 `a₀ ≤ 25 µs` ⇒ 按 B2 处理（减核就能救）；截距 `a₀ > 25 µs` ⇒ 按 B5 处理（减核救不了） |

**三个独立先验（§3.7），用来检验探针本身是否可信：**

| 先验 | `TD(40)` 预期 | 来源 | 若探针读数偏离 > 5×，说明… |
|---|---|---|---|
| 本仓 12 格模型截距 | **≈ 6.0 µs** | `当前状态与待办.md:78`，误差 ≤ 2.6% `[实测+推导]` | 探针的 workspace/tiling 配置与出货形态不同 ⇒ 先对齐再判 |
| 第三方 910B4 空 body | **≈ 2.25 µs**（`--warm-up=10`，故为上限） | `https://hpc101.zjusct.io/lab/Lab3.5-AscendC-Op/` `:319` `[文档]` | 说明本机的 body 并不空，或 ws 非零 |
| 官方 A2 Mix 地板外推 | **≈ 20.2 µs** | `MEAS_TAU_PLAN.md:368,371` 转引 `[推导]` | 说明 kernel type 落到了 `AIV_ONLY`（不含 Cube 核启动）——这本身就值得单独记一列 |

### 3.7 `mode == 4` 的附加判据（屏障税，独立成表）

| K | `TD(40)` | `TD` 增量 | 推出的 `τ(40)` |
|---|---|---|---|
| 1 / 2 / 4 / 8 / 16 | 测 | `TD(k) − TD(1)` | `(TD(k) − TD(1)) / (k − 1)` |

- 若 `τ(40)` **线性**且 `≈ 0` ⇒ 仓内 `23–92 µs/次`（`work\w550\b2wy\BLOCKS.md:103-110`，**出处是代码注释不是实测**，同文件 `:177` 自认）**是错的**，n=256 的 D&C 屏障预算可以按 `LIT_ROOFLINE_N256.md:299` 的 `τ=0.5 µs × 26 = 13 µs` 走。
- 若 `τ(40)` **线性且 ≈ 23–92 µs** ⇒ **这才是真正会杀死 n=256 40 核方案的那笔钱**：26 次屏障 = 0.6–2.4 ms ≫ 79 µs 目标 ⇒ 必须改算法把屏障数压到 `≤ 2`，或改用软同步/`IBSet/IBWait` 做点对点。
- 若 `τ` 随 `K` **亚线性**（首几次贵、之后便宜）⇒ 说明贵的是"第一次全核会合"（驻留/唤醒），不是每次屏障；此时把屏障**集中在一次**上比分散便宜。

---

## §4 三种税的隔离

### 4.1 定义与"能不能用空 body 看见"

| 型 | 名字 | 机制 | 空 body 看得见？ | `aiv_total_cycles` 看得见？ | 上限（现有证据） |
|---|---|---|---|---|---|
| **(a)** | 纯 launch/调度税 | 每核启动、取址 TLB miss、变量资源初始化 | ✅ 是 | ❌ 不在核内 | ≤ 6 µs `[实测+推导]` / 2.25 µs `[文档]` / 20.2 µs `[推导]` |
| **(b)** | 每核白付工作 | 每个核独立重读 TilingData / 常量表 / workspace 头；**同地址并发读**；算法段被复制到每核 | ❌ 否（空 body 不读不做） | ✅ 是（`cyc` 随 p 涨） | 5.8× 总工作量 `[实测指令计数]`（§2.4）——**ms 级** |
| **(c)** | 同步税 | `SyncAll` 的会合本身；且"启动核数 ≠ 参与核数"会挂死 | ❌ 否（K=0 时不存在） | ⚠️ 部分（会合等待算在核内 stall，但 `aiv_total_cycles` 口径需确认是否含 stall） | 未测（`23–92 µs/次` 是注释，§7） |

### 4.2 (a) 的隔离：就是 §3 的 `mode == 0`

- 单变量：`p`。其余全不变（同一二进制、同一 `mode`、零 workspace、零屏障）。
- 判据：`ΔT = TD(40) − TD(4)`（§3.6 B1）。
- 附加读数：`TD(p)` 对 `p` 的**截距 `a₀`** 与**斜率 `a₁`**。这两个数直接决定 §5 的最优核数，所以务必四点以上拟合（`p = 1,2,4,8` 给截距，`p = 8,16,20,40` 给斜率）。

### 4.3 (b) 的隔离：三级阶梯，每级只加一件事

| 级 | 加什么 | 与上一步之差 = 什么的价格 | 注意 |
|---|---|---|---|
| `mode 1 − mode 0` | `TilingData` 整结构拷贝（GM→stack） | **每核 TilingData 拷贝税**；`[文档]` 说 us 级 | 用**真身同尺寸**的结构体（n=256 形态的 td 比 40 B 大得多），否则低估 |
| `mode 2 − mode 1` | `InitBuffer`（数量和大小按真身） | **UB 申请/初始化税** | 大小由环境变量控，别抄底座的 `n*n*4`（n=256 会溢出 UB） |
| `mode 3 − mode 1`（`stride=1`） | 每核读一遍常量表，**所有核读同一段** | **同地址并发读税**（官方头开销源 3） | 表长 8–32 KB 即可；`stride=1` 是"最坏情况" |
| `mode 3 − mode 1`（`stride=8`） | 同上但地址分散 | **纯读量税**（无冲突） | 两次之差 = **冲突的纯价格**；若 `stride=8` 的 `ΔT ≈ 0` 而 `stride=1` 的 `ΔT > 0` ⇒ 确认是冲突 |
| **真身 `p=4` vs `p=40`** | 全部 | **(b) 的总价** | 这一步才是业务问题；前三步是给总价做归因 |

> **本仓已有的、不用新测的 (b) 证据**：`work\w525\n200mc\NOTE.md:292-303` 的指令计数表 —— 40 块的总 `vecElems` = 573 M vs 1 块 = 99 M（**5.79×**），而端到端只快 1.87×（`:17`）。
> `[推导]` 这意味着 **(b) 已经把 40 核的收益从 40× 砍到 1.87×**，其量级（数 ms）比 (a)（数 µs）大 **1000 倍**。**这是全篇最重要的量级对比。**

### 4.4 (c) 的隔离：`K` 扫描（`mode == 4`，仅 `p = 40`，仅 MIX 构建）

- 做法：`K ∈ {1,2,4,8,16}`，每档 R ≥ 50，取中位数，线性拟合 `TD(K) = TD(0) + τ·K`。
- 必须遵守 `P1–P4`（满核 + `SetScheduleMode(1)` + 32 MB ws + `MIX_AIV_1_0`），否则**挂死**。
- **`AIV_ONLY` 构建下 `p < 40` 调 `SyncAll` 会挂死**（`work\w525\n200mc\op_kernel\linalg_eigh.cpp:3293` "子集 launch 必挂"）⇒ 不要试图用 `mode 4` 扫 `p`。要扫 `τ(p)` 只能用**软同步** `SyncAll(gmWs, ubWs, usedCores)`（`[文档]` 三参原型，`work\w503\pages\0f2b84d7bb3ecb23.txt:126-137`），且 `gmWs ≥ 核数×32 B`、`ubWs ≥ 核数×32 B`。
- 交叉检验：canary-4 vs canary-5 的 `+7 次屏障` 对照（§1.3 S6）给出一个**方向性**上界：`τ(40)` 小到被 1.1 ms 漂移完全盖住 ⇒ 大概率 `τ(40) < 100 µs`，但**不能更细**。这正是必须做 `mode 4` 的原因。

### 4.5 三税的一页纸判据（把 §3.6 的 B4 支展开）

```
若 ΔT 落在 B4（ΔC 也涨）：
  1. 跑 mode1/mode2/mode3(stride=1)/mode3(stride=8)，取 ΔT1..ΔT4
  2. 若 ΔT3(stride=1) ≫ ΔT3(stride=8)      ⇒ (b) 的机制 = 同地址并发读
       对策：把 TilingData 换成"每核一份"的形态（按 blkIdx 分区放常量表），
             或把常量表搬进 UB 只读一次（一次性成本 /p 摊薄）
  3. 若 ΔT1 显著（> 5 µs × p/4）            ⇒ (b) 的机制 = TilingData 每核拷贝
       对策：官方反模式清单 —— 砍 TilingData 字段（numBlocks 这类可推导量全部删，
             `op_host/linalg_eigh.cpp:46` 的 `tiling->numBlocks` 就是这一条）
  4. 若 ΔT2 显著                            ⇒ UB 申请数量太多
       对策：合并 TBuf、复用一块 UB（真身 w525 用了 10 个 TBuf，`:8309-8319`）
  5. 若以上四项都 ≈ 0，但真身 p=40 仍然慢   ⇒ (b) 的机制 = 算法段被复制到每核（§2.4）
       对策：这是算法问题，不是 launch 问题；按 NOTE.md:359-369 的三条（QL 标量递推串行 /
             三对角化 24.3% 串行 / 后处理逐位复制）逐条拆
```

---

## §5 如果税是真的：退路与收益拐点

### 5.1 先纠一个口径错误：「`blockDim = 10`（每矩阵 10 核）」不是一个存在的配置

`blockDim` 是**总网格大小**；每矩阵核数 = `blockDim / batch`（`work\w525\n200mc\op_kernel\linalg_eigh.cpp:8292`：`nSub = blkNum / batch`）。

- 判题形状 `(256, 4)` 的 `batch = 4` ⇒ **每矩阵 10 核 ⇔ `blockDim = 40`**。
- 所以任务书里那句"`blockDim = 10`（每矩阵 10 核）"把两个量混成一个；**真实的退路阶梯见 5.2/5.5**。

### 5.2 合法 `blockDim` 集合（代码硬约束，`[实测]`）

`parOk = ... && ((blkNum % batch) == 0) && ((blkNum / batch) >= 2)`（`:8290`）：

| `batch` | 判题格 | 合法 `blockDim` | 对应每矩阵核数 `nSub` |
|---|---|---|---|
| 1 | (15,1) (16,1) | 1…40 任意 | 1…40 |
| 3 | (50,3) (200,3) | **3 的倍数**：3,6,…,39 | 1…13 |
| 4 | (64,4) (256,4) | **4 的倍数**：4,8,12,…,40 | 1…10 |

> **⇒ `blockDim = 10` 在 `batch = 4` 上直接不合法**：`10 % 4 = 2 ≠ 0` ⇒ `parOk = false` ⇒ **退回串行**（等价于 `blockDim = 4` 但白造 6 个核）。
> **⇒ 任何"降核"方案必须落在上表的格点上。** 这一条在现有所有规划文件里都没有出现过。

### 5.3 有用宽度上限：`wantPs = 4`（n=256 专属，`[实测]`+`[推导]`）

`:8301-8305`：`wantPs = (n + 63) / 64 = (256+63)/64 = 4`，`ps = min(nSub, wantPs) = 4`，每段 64 列。
`sub ≥ 4` 的子组 `parPostW = 0`（`:3306`）⇒ **不写任何输出，但仍重放标量递推、仍参加每一次屏障**。

| `blockDim` | `nSub` | 有输出的子组 | 白干的子组 | 白干核数 |
|---|---|---|---|---|
| 4 | 1 | 1 | 0 | 0（串行基线） |
| 8 | 2 | 2 | 0 | 0 |
| 12 | 3 | 3 | 0 | 0 |
| **16** | **4** | **4** | **0** | **0 ← 饱和点** |
| 20 | 5 | 4 | 1 | 4 |
| 28 | 7 | 4 | 3 | 12 |
| 40 | 10 | 4 | 6 | **24 / 40** |

> **⇒ 在 `(256,4)` 上，`blockDim > 16` 买不到任何新的输出分工，只买到重复劳动和更高的地板。**
> **`blockDim = 16` 是这个几何下的饱和点，而不是 40。** 这与 `§5.6` 的"作废条件"完全独立 —— **即使 launch 税是 0，40 核在这套代码里也不该是最优点。**

### 5.4 `T(p)` 模型与拐点公式

`[推导]` 模型（三项相加，模型来源标在旁边）：

```
T(p) = a₀ + a₁·p            + W₁ · p^(−α)
       └──── floor(p) ────┘   └── 工作量项 ──┘

a₁   = 每核地板斜率（§3.2 探针 output 1 的拟合斜率）
a₀   = 地板截距
W₁·p^(−α) = 每核工作量 × p，α 由"真身 p 扫描"实测；本仓 hostsim 给：
           1 块 1 937 242 / 20 块 1 221 019 / 40 块 1 035 491
           ⇒ (20→40)：α = ln(1 221 019 / 1 035 491) / ln 2 = 0.2378
           ⇒ (1→20) ：α = ln(1 937 242 / 1 221 019) / ln 20 = 0.1541   ⇒ 取 α ≈ 0.19（两者均值 0.196）
           ⚠️ α 是**真身专属**参数，必须由 §3.2 的"真身 p 扫描"重测；上面只是先验。
```

极值条件 `dT/dp = a₁ − α·W₁·p^(−α−1) = 0`：

```
        p* = ( α·W₁ / a₁ ) ^ ( 1 / (1+α) )
```

**`p*` 对 `a₁` 的敏感性（本题常数：`α = 0.19`，`W₁` 由 `T(40) = 79 µs` 反解）**：

`[推导]` 取 `T(40) = 79 µs`、官方外推 `floor(40) = 20.2 µs` ⇒ `W₁·40^(−0.19) = 58.8` ⇒ `W₁ = 58.8 × 40^0.19 = 58.8 × 2.016 = 118.5`

| `a₁`（µs/核） | 出处 | `p*`（复算见附录 A-4） | 含义 |
|---|---|---|---|
| 0.042 | 第三方 910B4 空 body（`0.67@2 → 2.25@40`）`[文档]` | **196.6（饱和在 40）** | 地板便宜到可以忽略 ⇒ **写满 40 核最优** |
| 0.43 | 官方 A2 Mix 地板曲线（`2.72@1 → 12.66@24`）`[推导]` | **27.8**（7 核/矩阵） | 拐点在 28，40 核只比 28 核差 2.5 µs（§5.5） |
| 1.0 | 官方曲线的 2.3 倍 | **13.7** | 拐点正落在 `wantPs` 饱和点（`blockDim = 16`）附近 |
| 2.0 | 官方曲线的 4.7 倍 | **7.6** | 该降到 8 核 |
| 3.0 | 官方曲线的 7.0 倍 | **5.4** | 该降到 4–8 核 |
| **28.6** | = `1 142 µs / 40` 若把它误当**斜率** | **0.8 (< 1)** | **数学上的"全盘作废"：单核最优** |

> **⇒ 这就是"宽 launch 税"这句话的精确含义**：只有当它的**斜率**达到 `≈28.6 µs/核`（即官方曲线的 **67 倍**）时，40 核才会输给单核。而实测上界是 `0.04–0.43 µs/核`，**差 1–2 个数量级**。

### 5.5 退路阶梯（`(256,4)`，`[推导]`，公式与常数见 5.4）

以 `T(40) = 79 µs` 为锚，`α = 0.19`，`W₁ = 118.51`，`floor(p)` 取官方外推曲线（逐行由附录 A-4 复算）：

| 每矩阵核数 | `blockDim` | `floor(p)` µs | 工作量项 `W₁·p^-α` | `T(p)` µs | 相对 40 核 | 备注 |
|---|---|---|---|---|---|---|
| 10 | 40 | 20.20 | 58.80 | **79.00** | 1.000× | 24/40 核白干（§5.3） |
| **7** | **28** | 13.60 | 62.92 | **76.52** | **0.969×** | **理论最优；40 核不是最优点** |
| 5 | 20 | 11.84 | 67.08 | **78.92** | 0.999× | |
| 4 | 16 | 9.20 | 69.98 | **79.18** | **1.002×** | 饱和点，零白干；**与 40 核打平** |
| 3 | 12 | 6.70 | 73.91 | **80.61** | 1.020× | |
| 2 | 8 | 5.96 | 79.83 | **85.79** | 1.086× | |
| 1 | 4 | 4.55 | 91.07 | **95.62** | 1.210× | 现 tbest 形态（1047 µs，差的 10× 在算法不在核数） |

> **⇒ 两个都比原计划更有用的结论**：
> **(i) 退路几乎不花钱**：`blockDim` 从 40 砍到 16 只掉 **0.2%**（地板省的 11 µs 刚好抵掉重复工作的 11 µs）；砍到 8 只掉 8.6%；砍到 4 才掉 21%。**所以"税逼降核"这个场景根本不痛。**
> **(ii) 反过来，40 核相对 16 核也不赚**：在 `α = 0.19` 这个实测的严重次线性下，`p* ≈ 28`，`p = 16…40` 整段是平的（±2%）。**"宽 launch"在这个 kernel 族里从来不是收益的来源，重复工作的比例才是。** 这与 §2.4 的 5.79× 是同一件事的两个侧面。
> **⇒ 真正会让 40 核作废的不是"税"，是 `T(p)` 里的 `W₁` 项**：若 n=256 沿用 n=200 的形态（总工作量 5.8×），`W₁` 会同步放大 5.8 倍，79 µs 直接变 460 µs —— **那才是这一格的真天花板。**

### 5.6 什么情况下 40 核路线**真的**作废（四条，判据化）

| # | 条件 | 当前证据 | 结论 |
|---|---|---|---|
| K1 | `mode 0` 的**截距** `a₀ > 200 µs` | 三个先验都 ≤ 20.2 µs | **不成立**（§1.4） |
| K2 | `mode 0` 的**斜率** `a₁ > 3 µs/核` | 先验 0.04–0.43 | **不成立** |
| K3 | `mode 0` 的斜率 `a₁` 与 `p` 非线性（凸：低 p 便宜、高 p 暴涨） | 无任何证据 | **待测**（§3.6 B6 支）——这是唯一还没被排除的形状 |
| K4 | 每核白付工作 `r(p) = W(p)/W(1)` **随 p 不减反增** | n=200 实测 `r(40)/r(1) = 0.534`（递减，好） | **不成立**，但要防 `nSub > wantPs` 时 `r(p)` 变平的段（§5.3） |

---

## §6 单一风险评级（重排后的风险表）

> 原表把 `U4 = +1 142 µs 宽 launch 税` 定为 `🔴🔴 单点风险`（`LIT_ROOFLINE_N256.md:445`、`W571_N256_MASTER_SYNTHESIS.md:4761`）。
> 审计后**降级**，并把单点风险改判给下面两项。

| 新 ID | 风险 | 概率 | 若成立的影响 | 判据 / 现状 | 等级 |
|---|---|---|---|---|---|
| **U4'**（原 U4） | 「宽 launch 税」≥ 200 µs | **< 5%** | `43/79/105 µs` 全部作废 | 三个独立上界：6.0 µs（本仓 12 格截距 `[实测]`）、2.25 µs（第三方 910B4 `[文档]`）、20.2 µs（官方 Mix 外推 `[推导]`）。`1 142 µs` 是最小上界的 **190×** | 🟢 **低** |
| **R1**（新） | **n=256 根本没有 40 核路径**：`parOk` 依赖 `n2Ub`，而 `n2Ub` 要求 `n ≤ 200`；n=256 恒 `nSub = 1` | **100%（已成立）** | `79 µs` 目标在**当前代码上不可达**，与任何 tax 无关 | `work\w525\n200mc\op_kernel\linalg_eigh.cpp:8272` "对 n = 256 一律 nSub = 1"；`:8289-8292`；`:8276-8278` 记 GM 路的 `M1DTridiagPar` 是"5 屏障/每个 k" ⇒ 254×5 = 1270 次屏障。"现成的并行脚手架"没被用 | 🔴🔴 **单点风险（新）** |
| **R2**（新） | **`wantPs = 4` 把有用并行宽度封在 `blockDim = 16`** | **100%（已成立）** | `blockDim = 40` 白造 24 个核；40 核方案的收益上限比预期低，且 (b) 税被放大 | `:8301-8305` + `:3306`（§5.3 表） | 🔴 **高** |
| **R3**（由 U4 派生） | **MIX 声明税**：`P4` 强制 `MIX_AIV_1_0`，而 MIX 单独实测 `+818 µs @n=200`、`+4 034 µs @n=256` | **中**（只测过一次，且形态是 `MIX_AIC_1_2`） | 若可复现，`79 µs` 目标直接作废（税比目标大 50 倍） | `work\w517\MIXSKEL_NOTE.md:60-67`（SID `6ae56e81`，12/12 Pass，`blockDim` 保持 20）；**反证**：`6ae9416d` 用 `MIX_AIV_1_0 + blockDim 40 + 真 SyncAll` 在 n=200 拿到 12 258/13 154 µs，比 AIV_ONLY 基线 14 353 µs **更快** ⇒ MIX 不是稳定常数 | 🟠 **中高（必须重测）** |
| **R4** | `τ(40)` 屏障单价（仓内 `23–92 µs/次` 的注释） | **中** | 若真，n=256 的 D&C 需 ≤ 2 次屏障，否则被吃掉 | `work\w550\b2wy\BLOCKS.md:103-110,177` 自认"是代码注释，不是实测"；`W571_N256_MASTER_SYNTHESIS.md:4780` 判"旧读数 `23~33 µs` 已混入 `45~75 µs` 起手税"。canary-4 vs canary-5 的 `+7 屏障全为负` 给出方向性上界 | 🟠 **中** |

**评级说明**：`U4'` 从 🔴🔴 降到 🟢 的依据是 §1.4 的三重上界 —— 这三条互不依赖（本仓数据 / 第三方实测 / 官方文档），三条一致指向 `≤ 20 µs`。
**R1/R2 是审计新发现的、比 U4 严重得多的**：#R1 让 `79 µs` 在**当前代码**上根本没有载体，#R2 让 40 核的**收益**比预期低 —— 这两条不需要任何新实验就已成立。

---

## §7 未证实清单（必须写的"不知道"）

| # | 未证实项 | 为什么没证实 | 缺什么 |
|---|---|---|---|
| **N1** | **本文的探针没有跑过** | 本机无 NPU（`Get-Command msopprof/msprof/npu-smi` 全空），且任务边界禁止提交 SID。**本仓历史上从未产出过任何 `msopprof` 上板 CSV**（`W571_N256_MASTER_SYNTHESIS.md:4789-4797`："全仓可能没有任何 msopprof 上板原始数据"）⇒ §3 是**可直接执行但尚未执行**的方案 | 一台 910B/A2 的 DevPod（`arm64-910b` 预设），跑 §3.4 的两条构建 + 一个 `bash run_probe.sh` |
| **N2** | `Task Duration(us)` 到底含不含 dispatch | 官方定义（`performance_data.md:463`）说"派发到处理器 + 执行 + 结束响应"，但没说各占多少 | 探针 `mode 0` 的 `TD(p)` 曲线 vs `aiv_total_cycles`：若 `TD` 涨而 `cyc` 平，则 dispatch 部分可量化 |
| **N3** | `τ(40)` 屏障单价 | 仓内 `23–92 µs` 出自代码注释；`W571_N256_MASTER_SYNTHESIS.md:4780` 判其混入起手税；本地 1254 页文档语料里**没有任何一处给出 SyncAll 的 µs 级价格** | 探针 `mode 4` 的 `K` 扫描 |
| **N4** | 官方"**满核头开销约 20~21 µs**"的原文页 | 本地语料 `D:\cann2026\work\w503\pages\*.txt`（1254 页）里搜不到 `20~21` 字样；该句经 `MEAS_TAU_PLAN.md:371` **转引** | 定位到 `hiascend.com` 上《分析性能数据》"方法四：查看头开销"原页（`asc.gitcode.com` 镜像需按目录爬） |
| **N5** | 第三方 `2.25 µs @40` 的测量条件 | 原文用 `--warm-up=10`（`hpc101:478,533`），**低于本仓标定的 25 次升频门限** ⇒ 是冷态读数，只能当**上限** | 无需补；探针的 `--warm-up=40` 已经把这一项修正 |
| **N6** | MIX 声明税的普适性 | `w517` 那次是 `MIX_AIC_1_2` 形态 + host 同时改了 ws；`6ae9416d` 的 `MIX_AIV_1_0` 反而是净收益 ⇒ 不可直接搬 | 同一 kernel 上做 `AIV_ONLY` vs `MIX_AIV_1_0` 两构建的单变量差分（探针的 `mode 0` 正好支持：构建 A 与构建 B 的 `mode 0` 同 p 相减） |
| **N7** | `6.0 µs` 截距模型不覆盖 n=256 | 模型拟合样本是 n=16/50/64/200，作者自己写"n=256 不适用：走 O(n³) GM 重读，缺一个约 117 ms 的 DMA 项"（`当前状态与待办.md:82`） | n=256 单独标定；但这不影响本文对"逐次固定开销 = 6 µs"的引用（用的是**截距**，与 O(n³) 项无关） |
| **N8** | `TD` 的样本内 CV | 榜面只给一个读数，从未测过重复性 | 探针的 R ≥ 50 + IQR/median；若 CV > 10%，§3.6 全树不判 |
| **N9** | `P3`（"系统 workspace ≥ 16 MB"）的来源 | 官方 `SyncAll` 的空间要求只有 `核数×32 B`（= 1.25 KB @40），与 16 MB 差 4 个数量级 ⇒ 16 MB 是**另一个机制**的需求，仓内注释没说清是哪个 | 定位 16 MB 的真实用途（可能是 DCCI 范围或 `InitDetermineComputeWorkspace` 的确定性计算缓冲） |

---

## §8 来源表

| # | 来源 | 类型 | 用途 |
|---|---|---|---|
| S01 | `D:\cann2026\ref\research\W571y_LAUNCH_TAX.md:11-16, 92-120` | 本项目记录 | `+1 142 µs` 的原始陈述与其自身溯源 |
| S02 | `D:\cann2026\work\w525\n200mc\NOTE.md:5,17,18,292-303,307-317,353-379` | 本项目实测/推算 | 1.87×、est 表、`(s,c,p,g)` 每核重放、"含 +1 142 µs" 的算式 |
| S03 | `D:\cann2026\work\w480\SUBMISSIONS.md:9,60,61,62,63,68,75,102` | 榜面账本 | canary-1/4/5、v2 基线、MIX 骨架、`6ae5e1a0` 的行号 |
| S04 | `D:\cann2026\work\w505\cany\c1.txt|c4.txt|c5.txt` | 原始 12 格 dump | 本文全部 Δ 的逐格数字（已逐字核对） |
| S05 | `D:\cann2026\work\w503\proto\sync\op_host\linalg_eigh.cpp:30-32,46,57,61,66-85` | kernel host 源码 | canary-4 的 5 个变量 |
| S06 | `D:\cann2026\work\w503\proto\sync\op_kernel\linalg_eigh.cpp:7877-7883,7885-7895,7905-7906` | kernel 源码 | `MIX_AIV_1_0`、无条件 `SyncAll` |
| S07 | `D:\cann2026\work\w505\canary\op_host\linalg_eigh.cpp:52,54-68` | kernel host 源码 | canary-1 的 `blockDim = 20`、ws=0 |
| S08 | `D:\cann2026\work\w505\canary\op_kernel\linalg_eigh.cpp:7863-7891,7907,7921-7925` | kernel 源码 | 死分支探针、`AIV_ONLY` |
| S09 | `D:\cann2026\work\w505\canary5\op_kernel\linalg_eigh.cpp:7897-7898` | kernel 源码 | `syncIters = 1 or 8`（与 S06 的 host SHA256 相同） |
| S10 | `D:\cann2026\cann-eigh\op_host\linalg_eigh.cpp:12,46,48,50,83-85` | 底座源码 | `GetCoreNumAiv()`→`SetBlockDim(40)`、`numBlocks` 死字段、`workspace=0` |
| S11 | `D:\cann2026\cann-eigh\op_kernel\linalg_eigh.cpp:12-20,143,157,164,174-175,177,179-181,186` | 底座源码 | §2.1 的 5 项逐核成本、`AIV_ONLY`、`TPipe` 反模式 |
| S12 | `D:\cann2026\cann-eigh\op_kernel\linalg_eigh_tiling.h:10-21` | 底座源码 | TilingData = 40 B，`numBlocks` 字段 |
| S13 | `D:\cann2026\work\w525\n200mc\op_kernel\linalg_eigh.cpp:3289-3303,3306,4600-4661,7064-7124,8167,8271-8305,8308-3319` | kernel 源码 | `EighParSync`、P1–P4、`parOk/nSub/sub`、`wantPs` 封顶、10 个 TBuf |
| S14 | `D:\cann2026\work\w517\MIXSKEL_NOTE.md:45-52,56-78` | 本项目真题实测（SID `6ae56e81`） | **MIX 单变量税 +19…+25 µs（小 n）/ +818 µs（n=200）/ +4 034 µs（n=256）** |
| S15 | `D:\cann2026\work\w550\b2wy\BLOCKS.md:103-124,177,193` | 本项目推算（注明出处为注释） | `23–92 µs/屏障`，并自认"未独立复核" |
| S16 | `D:\cann2026\work\w574\BATCHPAR.md:79-87,128-175,210-211` | 本项目实测+源码 | 五档 blocks 输出 md5 相同（块↔矩阵映射无损）、`parOk` 真值表 |
| S17 | `D:\cann2026\当前状态与待办.md:75-82` | 本项目实测+拟合 | **`t ≈ 16.12 ns×指令 + 10.57 ns×rep + 6.0 µs`，样本外 ≤ 2.6%** ← §1.4 的核心 |
| S18 | `D:\cann2026\ref\research\W571_JUDGE_PROTOCOL.md:25-31,38-47,59-72,83,86,506` | 本项目记录 | 计时口径、`iterations: 5`、形状表、`n=15 = 5.53 µs` 反证、截距 6.0 µs |
| S19 | `D:\cann2026\ref\research\LIT_ROOFLINE_N256.md:16,21,22,246,255-256,288,296-299,383,395-399,445` | 本项目文献+测算 | `79/105 µs` 目标带、`U4` 单点风险、`τ=0.5 µs × 26` 预算 |
| S20 | `D:\cann2026\ref\research\MEAS_TAU_PLAN.md:16,364-400,557,603,704` | 本项目测量方案 | 官方地板表（转引）、三条测量纪律、`header_cost` 图 |
| S21 | `D:\cann2026\ref\research\W571_N256_MASTER_SYNTHESIS.md:4761-4768,4772-4783,4787-4797` | 本项目汇总 | `U4` 原文、910B 核数核实、"全仓无 msopprof CSV" |
| S22 | `D:\cann2026\ref\research\W571_SYNC_COST.md:27-28,146,150,363-369,424,483,492,542` | 本项目汇总 | `+1 142 µs` 被贴上"本项目实测/置信度 中高"的那一下 |
| S23 | `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/core_count_kernel_type.html` | **官方文档** | 头开销四源（核启动 / TLB / **同地址冲突** / 变量资源）、"随核数增加"、kernel-type 陷阱、A2 满核 20~21 µs |
| S24 | `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/limit_tiling_data_size.html` | **官方文档** | `GET_TILING_DATA` GM→stack "us 级别"；`numBlocks` 反模式 |
| S25 | `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/avoid_tpipe_init_in_object.html` | **官方文档** | `TPipe` 建在 kernel 对象里 ⇒ 281→236 µs（−17%） |
| S26 | `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/remove_workspace_redundancy.html` | **官方文档** | workspace 冗余 API 与判空 |
| S27 | `https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/dci_compile_option.html` | **官方文档** | `--cce-no-dcache-flush`，**仅 950PR/950DT**，A2 不适用 |
| S28 | `https://github.com/Ascend/agent-skills/blob/HEAD/skills/ascendc-operator-code-gen/references/sync-control-api.md`（转储 `work\w503\pages\0f2b84d7bb3ecb23.txt:119-137,224-231`） | **官方/第三方文档** | **`SyncAll` 空间要求 = 核数×32 B（GM/UB 各一份）**；A2 支持 √；软/硬同步原型 |
| S29 | `https://github.com/Ascend/torchair/blob/HEAD/docs/zh/ascend_ir/features/advanced/super_kernel_scope.md`（转储 `work\w503\pages\98fda2136621de82.txt:48`） | 官方文档 | "启动核数 ≠ SyncAll 参与核数 ⇒ 卡住/超时"；`Block Dim` = 启动核数 |
| S30 | `https://github.com/hicann/catlass/blob/HEAD/docs/zh/1_Practice/others/matmul_kernels_optimization.md`（转储 `work\w503\pages\693eb24ddcdea591.txt:136`） | 第三方文档 | "对小 shape，瓶颈经常不是 Cube/MTE2，而是 **Scalar 头开销、调度开销**" |
| S31 | `https://hpc101.zjusct.io/lab/Lab3.5-AscendC-Op/`（转储 `work\w503\pages\2a2a6fcdef82650f.txt:316-319,478,533`） | **第三方实测（910B4）** | **空 body + `msprof op` 的 `Task Duration`：2 核 0.67 µs → 40 核 2.25 µs，"随启动核数近似线性增长"，"微秒量级"** ← §1.4 / §3.6 / §5.4 的核心外部锚点 |
| S32 | `D:\cann2026\ref\research\_pdf_tmp\msop\user_guide_msopprof_user_guide.md:93` | 官方手册 | `--warm-up` 默认 **5**、范围 `[0,500]`、目的是抬高 AI 处理器频率 |
| S33 | `D:\cann2026\ref\research\_pdf_tmp\msop\user_guide_msopprof_performance_data.md:449-463` | 官方手册 | `OpBasicInfo.csv` 的 `Task Duration(us)` / `Block Dim` 列定义 |
| S34 | `D:\cann2026\ref\research\_pdf_tmp\msop\quick_start_msopprof_quick_start.md:105` | 官方手册 | 逐核列 `block_id, sub_block_id, aiv_time(us), aiv_total_cycles` |

---

## 附录 A：本文所有算术的复算命令

```powershell
# 1) 复算 1 142.10 的减法与两个 SID 的时间差
py -3 -c "print(15324.49-14182.39); import datetime as d; \
  print(d.datetime.utcfromtimestamp(int('6ae5e1a0',16))-d.datetime.utcfromtimestamp(int('6ae48bdc',16)))"

# 2) 复算 §1.3 S5 的孪生格差（c1/c4/c5 已在本机）
$c1 = @(66.07,761.98,190403.23,58.20,481.74,14352.55,69.19,759.60,186638.37,59.99,485.12,14536.89)
$c4 = @(1502.95,2549.29,192352.84,2528.35,2910.04,15324.49,2460.55,3144.01,187981.28,2193.15,2883.35,15362.49)
$c5 = @(1556.79,3095.32,189495.20,1528.13,1810.98,14031.32,1719.80,2452.45,185182.38,1525.25,2042.89,14303.14)
0..11 | % { "{0,2}  c4-c1={1,9:N2}  c5-c4={2,9:N2}" -f ($_+1), ($c4[$_]-$c1[$_]), ($c5[$_]-$c4[$_]) }

# 2b) 复算 n=200 的六次观测统计（§1.3 S6）
py -3 -c "import statistics as st; x=[14031.32,14303.14,14352.55,14536.89,15324.49,15362.49]; \
  s=st.stdev(x); print('mean=%.2f sd=%.2f sd_diff=%.2f  971.94=%.2fsd  1142.10=%.2fsd'%(st.mean(x),s,s*2**.5,971.94/(s*2**.5),1142.10/(s*2**.5)))"

# 3) 复算 canary-4 与 canary-5 的 host 逐字节相同
Get-FileHash D:\cann2026\work\w503\proto\sync\op_host\linalg_eigh.cpp
Get-FileHash D:\cann2026\work\w505\canary5\op_host\linalg_eigh.cpp     # 应同为 A2CF9D9C…2F6

# 4) 复算 §5.4 的拐点 p* 与 §5.5 的阶梯
py -3 -c "
a=0.19; W1=58.8*40**a
for a1 in (0.042,0.43,1.0,2.0,3.0,28.6):
    p=(a*W1/a1)**(1/(1+a)); print(f'a1={a1:6.3f}  p*={p:6.1f}')
print('--- ladder ---')
for nsub,p in ((10,40),(7,28),(5,20),(4,16),(3,12),(2,8),(1,4)):
    floor={40:20.2,28:13.6,20:11.84,16:9.20,12:6.70,8:5.96,4:4.55}[p]
    print(f'nsub={nsub:2d} p={p:2d} floor={floor:6.2f} T={floor+W1*p**-a:7.2f}')
"
```

---

## 附录 B：一句话交付物

> **`+1 142 µs` 不是"宽 launch 税"，是"跨天基线 + 五个变量 + 批次漂移"三件事叠出来的一个数；它的真实上界是 6 µs（本仓 12 格截距）/ 2.25 µs（第三方 910B4 空 body）。**
> **40 核路线不因它而作废；真正卡住 n=256 的是 `parOk` 不通（R1）与 `wantPs = 4` 的宽度封顶（R2），这两条都已成立、不需要新实验。**
> **要做且只需做的，是 §3 那一套空 body `p` 扫描 —— 不是为了救 40 核，而是为了拿到 `a₀` 和 `a₁` 两个数，因为 §5.4 的拐点公式 `p* = (α·W₁/a₁)^{1/(1+α)}` 直接用它们算。**
