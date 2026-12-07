# W571y — `w607:7602-7633` 的 B2+B3 标量 GM 向量化：只读审计 + 改造设计

> **本文档只做审计与设计，不含实现。** 审计对象一个字节都没动；所有实验都在
> `D:\cann2026\ref\research\w571y_b2b3\` 下的**副本**里做。
>
> | 项 | 值 | 标记 |
> |---|---|---|
> | 审计对象 | `D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp` | — |
> | 大小 / 行数 / md5 | **367 396 B / 7655 行 / `58DCFC508C1DEF90DC5311B3D8998AEF`** | `[实测]` |
> | 行数交叉验证 | `[System.IO.File]::ReadAllBytes` 的 `0x0A` 计数 = **7655**；`ReadAllLines().Length` = 7655；与任务书一致 | `[实测]` |
> | ⚠️ 不要用 `Get-Content` / `Measure-Object -Line` | 前者在无 BOM 的 UTF-8 上按 GBK 解码会吞 `0x0A`；后者口径不同，会给 6766 | `[实测]` |
> | 探针副本 A（计数） | `ref\research\w571y_b2b3\probe\` — md5 **`29047926f010fb71a2a50afd0dc98d79`** | `[实测]` |
> | 变体 B（方案 0 对拍） | `ref\research\w571y_b2b3\v0\` — md5 **`304ab71f831fc0894df893494777d14f`** | `[实测]` |
> | 基线副本（对照） | `ref\research\w571y_b2b3\base\` — md5 与底座**逐字节相同** `58dcfc50…` | `[实测]` |
> | hostsim | `D:\cann2026\ref\tools\hostsim_kmax2\run.py`，mingw g++ `-O2`，`blocks=1`（除注明外）| `[实测]` |

**每一处 hostsim 数字旁边都印了当次实际编译的 kernel md5。** 三锁已落地：
① 副本 md5 与底座对照断言（`mk_probe.py` 里 `assert`）；② 变体目录一律走**绝对路径**
（相对路径会让 hostsim 的 `#include "<path>"` 按 wrapper 所在目录解析 —— 本次就撞到一次
`fatal error: base/linalg_eigh.cpp: No such file`，见 §7-1）；③ 每次运行打印 md5。

---

## §0 七行摘要

1. **B2+B3 完整规模 = `496 384` 次 float 级 GM 标量访问 = `[模型]` `5.86 ms`（@11.8 ns）**，
   占全程 193 ms 的 **3.03 %**；若单价是 2 ns 则 **0.99 ms / 0.51 %**；若"模型 A"成立则 **0.41 ms / 0.21 %**。
   **是否值得做：判决完全卡在 `11.8 ns` 这个未验证单价上，本文给不出无条件结论 —— 详见 §6.4。** `[模型]`
2. **任务书给的 `65 536` 只是 B2 一段里的 `:7625` 那一行；整片区域的真实规模是它的 7.6 倍** `496 384/65 536`。`[实测]`
3. **`7602-7633` 同时装着 B2 和 B3，而且它们不是同一件事**：B3 = `:7603-7612`（列符号规范化），
   B2 = `:7621-7633`（V 逐行写出）。中间 `:7613-7620` 是第三件（W 写出 + `M1DExactSmallRowMode`）。`[推导]`
4. **范本 `7513-7539` 能被照抄，但只能照抄到 B3 头上；B2 根本不需要 2D 拷贝** —— B2 是
   **一整片连续 `n×n`（1 048 576 B 的数据流里连续的 `n*n*4 = 262 144 B`）**，一条 1-D `DataCopyPad`
   就够，`srcStride = dstStride = 0`；范本是**列段**（GM 行跨距 ≠ UB 行跨距），所以它必须两侧都给跨距。`[推导]`
5. **本族最省的一刀不是"向量化"，是"别搬"**：把回溯阶段的输出目标从 workspace 的 `gmQ`
   直接改成 `gV`（`V + b*n*n`），`:7621-7633` 整段就成了恒等拷贝、**可以直接删掉**。
   **已用 hostsim 在 20/20 格上证明 `W.md5`、`V.md5` 逐位相同**（md5 `304ab71f…` vs `58dcfc50…`）。`[实测]`
6. **精度风险 = 零**：`gmQ` 是 `__gm__ float*`（`:7492`），**不是 `TwoFloat`**，
   本片区域一次 `tf_get`/`tf_set` 都没调；`TwoFloat` 的 `.lo` 丢不丢这个问题在 `7602-7633` 上**不存在**。
   唯一的"顺序敏感"风险是 `:7611` 的符号翻转 —— 它是**逐元素取负、无归约**，向量化后仍逐位相同。`[实测]+[推导]`
7. **一个必须纠正的事实**：`PostMGSAndNormalizeColsGm`（`:6490`）的 **MGS 分支在 n=256 上触发 0 次**
   （我实测 `mgs = 0`，4 个矩阵 / 1 024 次列判定），**但归一化分支触发 201/256 列**（实测），
   所以"`677 888` 全是 Kahan"这个说法要修正成"≈ 65 536 Kahan + 102 912 归一化"。`[实测]`

---

## §1 范本 `7513-7539` 逐行拆解

### 1.1 完整抄出（27 行，含注释，逐字）

```cpp
7513:                 // [W525] 只处理本核的列段 [parPost0, parPost0+parPostW)：规则逐列独立，
7514:                 //   所以与「整幅做一遍」逐位相同（parOk == false 时就是原来的整幅）。
7515:                 for (int64_t c = parPost0; c < parPost0 + parPostW; ++c) {
7516:                     int64_t pick = 0; float best = -1.0f;
7517:                     for (int64_t i = 0; i < n; ++i) {
7518:                         float x = Q.GetValue(i * n + c);
7519:                         float av = (x < 0.0f ? -x : x);
7520:                         if (av > best) { best = av; pick = i; }
7521:                     }
7522:                     if (Q.GetValue(pick * n + c) < 0.0f)
7523:                         for (int64_t i = 0; i < n; ++i) Q.SetValue(i * n + c, -Q.GetValue(i * n + c));
7524:                 }
7525:                 {
7526:                     SetFlag<HardEvent::S_MTE3>(evt1);
7527:                     WaitFlag<HardEvent::S_MTE3>(evt1);
7528:                     // [W525] 只写本核列段：**行跨距两侧都要给，列偏移两侧都要给** ——
7529:                     //   GM 侧行跨距 (n - parPostW)*4 字节（GM 侧步长按字节），
7530:                     //   UB 侧行跨距仍是 n ⇒ srcStride 以 32B(=8 float) 为单位给
7531:                     //   (n - parPostW)/8；源张量起点右移 parPost0（列偏移）。
7532:                     //   恒为整数：本路径 n % 8 == 0（n2Ub 的前置 M1DSmPad(n) == n），
7533:                     //   parPostW 与 parPost0 也都 8 对齐。
7534:                     DataCopyExtParams cpV(static_cast<uint16_t>(n),
7535:                                           (uint32_t)(parPostW * 4),
7536:                                           (uint32_t)((n - parPostW) / 8),
7537:                                           (uint32_t)((n - parPostW) * 4), 0);
7538:                     DataCopyPad(gV[parPost0], Q[parPost0], cpV);
7539:                 }
```

### 1.2 它到底在干什么

`Q` 是 UB 里的整幅特征向量矩阵（`n×n`，行主序，行距 `n`）。`gV` 是用户输出 V 的
**本 batch 切片**（`:7365` `gV.SetGlobalBuffer((__gm__ float*)V + b*n*n, n*n)`）。
这一段要做的事只有一件：**把 `Q` 的「本核负责的那一段列」写进 `gV` 的同一个列段。**

`parOk` 在 `n2Ub` 路径上为真（`:7286-7287`），于是 `nSub = blkNum/batch`，跨核按**列**切分：

```text
n=200, batch=2, blkNum=40  ⇒  nSub=20, wantPs=ceil(200/64)=4, ps=min(20,4)=4
                              pw2   = ceil(200/4)=50 → 8 取整 = 56
   sub=0 → parPost0=0,   parPostW=56  → 列段 [0,56)
   sub=1 → parPost0=56,  parPostW=56  → 列段 [56,112)
   sub=2 → parPost0=112, parPostW=56  → 列段 [112,168)
   sub=3 → parPost0=168, parPostW=32  → 列段 [168,200)
   sub≥4 → parPost0≥200, parPostW=0   → 该核什么都不写（:7502 的闸门）
```

`parOk == false` 时 `parPost0 = 0, parPostW = n`（`:7295-7296`）⇒ **退化成整幅一遍**，
这正是 `n=256` 上的形态（`n2Ub` 为 false，所以 `n=256` 永远走不到这 27 行）。

### 1.3 `DataCopyExtParams` 的六个参数（5 个实参 + 隐式）逐个说

`DataCopyExtParams(blockCount, blockLen, srcStride, dstStride, rsv)`：

| # | 形参 | 本处取值 | 单位 | 含义 |
|---|---|---|---|---|
| 1 | `blockCount` | `n` = 200 / 256 | 个 | **搬几块** = 搬几行 |
| 2 | `blockLen` | `parPostW * 4` ∈ {224 B, 128 B} | **字节** | 每块搬多少 = 每行搬 `parPostW` 个 float |
| 3 | `srcStride` | `(n - parPostW) / 8` ∈ {18, 21} | **32 B DataBlock 个数** | 源（UB）侧块间**空隙** |
| 4 | `dstStride` | `(n - parPostW) * 4` ∈ {576 B, 672 B} | **字节** | 目的（GM）侧块间**空隙** |
| 5 | `rsv` | `0` | — | 保留 |

**为什么两侧单位不一样（这就是最容易踩的坑）**：AscendC 规定 `DataCopyPad` 的
**UB 侧跨距按 32 B DataBlock 计，GM 侧跨距按字节计**。
GM 侧一行是 `n*4` 字节、只取其中 `parPostW*4` 字节 ⇒ 空隙 `(n−parPostW)*4` 字节；
UB 侧一行同样是 `n*4` 字节、只取 `parPostW*4` 字节 ⇒ 空隙 `(n−parPostW)*4` 字节
= `(n−parPostW)/8` 个 32 B 块。**同一个物理量，两套单位。**

**两个列偏移都要给**（这是 W525 加列并行的关键）：
`DataCopyPad(gV[parPost0], Q[parPost0], cpV)` —— 目的 `gV[parPost0]`（GM 上第 `parPost0` 列）
配源 `Q[parPost0]`（UB 里第 `parPost0` 列）。两侧同时右移，所以块的**首地址 32 B 对齐**
性质对两侧都保持（`parPost0 ∈ {0,56,112,168}`，`×4 B` = `{0,224,448,672}`，全是 32 B 的整数倍）。

### 1.4 为什么这些值都是 32 B 整数倍（这是正确性的**必要条件**，不是美学）

`DataCopyPad` 的 `Normal` 模式下，**每一块会被单独补齐到 32 B**，于是
「目的间距」实际是 `ceil32(blockLen)` 而不是 `blockLen` —— 这就是"`dstStride` 像被忽略"
的真因。**规避办法只有一条：让 `blockLen` 一律取 32 B 的整数倍**，此时
`ceil32(blockLen) == blockLen`，`dstStride` 才按字面生效。

本处的取值逐条验：

| 量 | 值 | 32 B 整除 | 依据 |
|---|---|---|---|
| `blockLen` | `parPostW*4` | ✔ | `parPostW` 是 `pw2` 的倍数，`pw2 = ceil8(...)` ⇒ `parPostW % 8 == 0` ⇒ `×4` 是 32 的倍数 |
| `srcStride` | `(n−parPostW)/8` | ✔（整数） | `n % 8 == 0`（`n2Ub` 前置 `M1DSmPad(n)==n`，`:7178`）且 `parPostW % 8 == 0` |
| `dstStride` | `(n−parPostW)*4` | ✔ | `(n−parPostW) % 8 == 0` ⇒ `×4` 是 32 的倍数 |
| 源起点 `Q[parPost0]` | `parPost0*4` B | ✔ | `parPost0 % 8 == 0` |
| 目的起点 `gV[parPost0]` | `parPost0*4` B | ✔ | 同上 |
| **`blockLen` + `srcStride*32`** | `n*4` B | ✔ | 恰好等于整行 = 800 B / 1024 B |

`parPostW = 32`（最后一个 sub）也满足：`32 % 8 == 0`，`blockLen = 128 B` = 4×32 ✔。

### 1.5 它的 `blkStride` 是多少？拍数是多少？

**先纠一个措辞**：`DataCopyPad` **没有 `blkStride` 这个字段**。`blkStride` 是
`UnaryRepeatParams` / `BinaryRepeatParams` 里"一条向量指令的 repeat 内，block 之间的元素步长"。
`DataCopyPad` 是 **DMA 指令**，它的第 3 参是 `srcStride`（32 B 块数），语义不同、仲裁路径不同。
所以"拍数"这个量在 DMA 上**没有定义**（同结论见 `W571y_SCALAR_GM_AUDIT.md` §7.3）。

但既然要求"每条都得显式算一遍并标注不确定性"，我把**三种读法**都算出来：

| 读法 | 步长取值 | 判据 P1：`max(1, gcd(blkStride,16)/2)` | 判据 P2：`addr/4096`（bank16 说） |
|---|---|---|---|
| **① 按参数字面值**（`srcStride` = 32 B 块数） | 18（n=200）/ 21（末段） | `gcd(18,16)=2 → 1 拍`；`gcd(21,16)=1 → 1 拍` | 块间跳 `18*32=576 B`，4096/576 非整数 ⇒ 0 冲突 |
| **② 按元素步长**（相邻块首地址差 / 4 B） | `n*4/4 = n` = 200 | `gcd(200,16)=8 → 8/2 = 4 拍` | 跳 800 B，4096/800 非整数 ⇒ 0 冲突 |
| **③ 若 n=256 走同一形态** | 256 | `gcd(256,16)=16 → 8 拍` | 跳 1024 B，4096/1024 = 4 ⇒ 4 行一轮回到同 bank ⇒ 名义 4 路 |
| **④ 真相** | — | **DMA 无 repeat/lane 仲裁 ⇒ 本条判据是空集代入** | 同左 |

**⚠️ 不确定性（必须随每个数一起引用）**：判据 P1 的物理基础是 `(addr>>5)&0xF`（32 B 粒度的 16 个 bank），
而另一路读到的官方说法是"`0x10000` = bank16"（即 `addr/4096`）—— **两者差 8 倍**
（`4096/32 = 128`，不是 16）。这两个判据**不可能同时成立**。我的处理是：

- 凡 `blkStride ≥ 8`（元素），**P1 一律给 4~8 拍，P2 一律给 0~4 路**，两个都列，不下单一结论；
- 设计的**硬约束**是"**所有 DMA 的 `blockLen` 取 32 B 整数倍、`blkStride` 取 1**"（见 §3.4），
  这样在**两种判据下都不产生冲突**，把不确定性挡在门外；
- 真正需要 P1 判据的只有§3.2 里的向量指令链，那里 `blkStride` 恒为 1。

### 1.6 为什么它能用向量化，而 `7602-7633` 不能（或能）？—— 数据结构差别

**能，两者都能。差别只在"形状"，而形状决定要不要 2D。**

| | 范本 `7513-7539` | B2 `:7621-7633` | B3 `:7603-7612` |
|---|---|---|---|
| UB 侧数据 | 整幅 `Q`（`n×n`，行距 `n`）| 一行 `Q[0..n)`（`:7625` 每次只装 1 行）| 需要"跨全部 n 行的一列" |
| GM 侧数据 | `gV` 列段（行距 `n`，取 `parPostW`）| `gmQ` 整片 `n×n` + `gV` 整片 `n×n` | `gmQ` 整片 `n×n` |
| 搬的形状 | **列段**：两侧都有洞 ⇒ 必须 2D + 双侧跨距 | **整片连续**：两侧都无洞 ⇒ **1D 就够，`srcStride=dstStride=0`** | 归约方向**沿行** ⇒ 必须"列条"进 UB（GM 有洞、UB 紧凑）⇒ 2D |
| 现状实现 | 已向量化（1 条 `DataCopyPad`）| **未**：`n` 行 × (`n` 次标量读 + 1 条 1 行 DMA + 2 对 flag) | **未**：`n²` 次标量读 + 条件 `n²` 次读+写 |
| 该照抄谁 | — | **一条 1-D `DataCopyPad`**（比范本更简单）| **照抄范本的形态**（列段 + 双侧跨距）|

一句话：**范本是"列段拷贝"，B3 也是"列段拷贝"⇒ 可直接照抄；B2 是"整片拷贝"⇒ 比范本还简单，
根本不需要 2D，也不需要列偏移。** 任务书"`7602-7633` 能不能照抄 `7513-7539`"的答案是：
**B3 能，B2 不需要**（"照抄"反而会把简单问题复杂化）。

---

## §2 `7602-7633` 精确审计

### 2.1 完整抄出（32 行，含注释，逐字）

```cpp
7602:             // [W424] GM-path column sign canonicalisation: argmax
7603:             for (int64_t c = 0; c < n; ++c) {
7604:                 int64_t pick = 0; float best = -1.0f;
7605:                 for (int64_t i = 0; i < n; ++i) {
7606:                     float x = gmQ[i * n + c];
7607:                     float av = (x < 0.0f ? -x : x);
7608:                     if (av > best) { best = av; pick = i; }
7609:                 }
7610:                 if (gmQ[pick * n + c] < 0.0f)
7611:                     for (int64_t i = 0; i < n; ++i) gmQ[i * n + c] = -gmQ[i * n + c];
7612:             }
7613:             if (sub == 0) {
7614:                 M1DExactSmallRowMode(srcA, gmQ, W, n, uplo);
7615:             {
7616:                 SetFlag<HardEvent::S_MTE3>(evt1);
7617:                 WaitFlag<HardEvent::S_MTE3>(evt1);
7618:                 DataCopyExtParams cpW(1, (uint32_t)(n * 4), 0, 0, 0);
7619:                 DataCopyPad(gW, W, cpW);
7620:             }
7621:             {
7622:                 DataCopyExtParams cpRow(1, (uint32_t)(n * 4), 0, 0, 0);
7623:                 for (int64_t r = 0; r < n; ++r) {
7624:                     for (int64_t c = 0; c < n; ++c) {
7625:                         Q.SetValue(c, gmQ[r * n + c]);
7626:                     }
7627:                     SetFlag<HardEvent::S_MTE3>(evt1);
7628:                     WaitFlag<HardEvent::S_MTE3>(evt1);
7629:                     DataCopyPad(gV[r * n], Q, cpRow);
7630:                     SetFlag<HardEvent::MTE3_S>(evt1);
7631:                     WaitFlag<HardEvent::MTE3_S>(evt1);
7632:                 }
7633:             }
```

### 2.2 ⚠️ 关键：这 32 行是 B2 还是 B3？—— **两者都在，而且不相邻**

| 段 | 行 | 名字 | 干什么 | 与另一段的关系 |
|---|---|---|---|---|
| **B3** | `7603-7612` | 列符号规范化 | 对每一列求 `argmax|x|`，若该元素为负则整列取负 | 就地改写 `gmQ` |
| 第三件 | `7613-7620` | W 写出 + 精确小 n 修 | `M1DExactSmallRowMode`（条件早退）+ 1 条 DMA 写 W | 不属 B2/B3 |
| **B2** | `7621-7633` | V 逐行写出 | 逐元素把 `gmQ` 读进 UB 的 `Q`，再一条 DMA 写 `gV` 的一行 | 读的是 **B3 改完之后**的 `gmQ` |

**任务书里 "`65 536` 次标量 GM + `512` 次 flag 操作" 精确对应的是 B2 一段**
（`:7625` 的 `n² = 65 536` 次读 + `:7627-7631` 的 `4×n = 1 024` 次 flag 调用 = **512 对**）。
**B3 自己另有一份 `65 536 + 256 + (32 768 读 + 32 768 写)`，任务书没算进去。** 这是本文最重要的口径修正。

### 2.3 逐行计数表（`n = 256`，`batch = 4`，`blkNum = 40`，**每核每矩阵**）

`[实测]`：`probe` 副本 md5 `29047926f010fb71a2a50afd0dc98d79`，
`n=256 batch=4 uplo=0|1 blocks=1`，`uplo=0` 与 `uplo=1` 的计数**逐项相同**。

| 行 | 代码 | GM 标量读 | GM 标量写 | UB 标量读 | UB 标量写 | flag 调用 | DMA | 每矩阵次数 |
|---|---|---|---|---|---|---|---|---|
| 7602 | 注释 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7603 | `for c` | 0 | 0 | 0 | 0 | 0 | 0 | `n` = 256 次迭代 |
| 7604 | 初始化 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7605 | `for i` | 0 | 0 | 0 | 0 | 0 | 0 | — |
| **7606** | `float x = gmQ[i*n+c];` | **1** | 0 | 0 | 0 | 0 | 0 | **`n²` = 65 536** |
| 7607 | 取绝对值 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7608 | `if (av > best)` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7609 | `}` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **7610** | `if (gmQ[pick*n+c] < 0)` | **1** | 0 | 0 | 0 | 0 | 0 | **`n` = 256** |
| **7611** | 整列取负 | **1** | **1** | 0 | 0 | 0 | 0 | **`n × 命中列数` = 128×256 = 32 768 + 32 768** |
| 7612 | `}` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7613 | `if (sub == 0)` | 0 | 0 | 0 | 0 | 0 | 0 | `sub==0` 恒真 |
| 7614 | `M1DExactSmallRowMode` | (见注) | 0 | 0 | 0 | 0 | 0 | **良态输入 0**（§2.5） |
| 7616 | `SetFlag S_MTE3` | 0 | 0 | 0 | 0 | **1** | 0 | 1 |
| 7617 | `WaitFlag S_MTE3` | 0 | 0 | 0 | 0 | **1** | 0 | 1 |
| 7618 | `cpW` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7619 | `DataCopyPad(gW,W,cpW)` | 0 | 0 | 0 | 0 | 0 | **1** | 1 条（1 024 B）|
| **7625** | `Q.SetValue(c, gmQ[r*n+c]);` | **1** | 0 | 0 | **1** | 0 | 0 | **`n²` = 65 536 读 + 65 536 UB 写** |
| 7627 | `SetFlag S_MTE3` | 0 | 0 | 0 | 0 | **1** | 0 | **`n` = 256** |
| 7628 | `WaitFlag S_MTE3` | 0 | 0 | 0 | 0 | **1** | 0 | 256 |
| 7629 | `DataCopyPad(gV[r*n],Q,cpRow)` | 0 | 0 | 0 | 0 | 0 | **1** | **256 条（每行 1 024 B）** |
| 7630 | `SetFlag MTE3_S` | 0 | 0 | 0 | 0 | **1** | 0 | 256 |
| 7631 | `WaitFlag MTE3_S` | 0 | 0 | 0 | 0 | **1** | 0 | 256 |
| **小计（本 32 行）** | | **131 328** | **32 768** | 0 | **65 536** | **1 026 次调用 = 513 对** | 257 条 | — |

> 注：`7614` 的 `M1DExactSmallRowMode`（`:6927-…`）有三个早退闸门，良态谱全部早退
> （本文 20 格对拍里计数值恒为 0）。若真触发，它会再加 `n² = 65 536` 次 GM 读（`:6952` 的双重循环）。
> `[实测]`：本网格上 `:7610` 后的分支只影响 `:7611`，`7614` 未触发。

### 2.4 `65 536` 与 `512` 分别由哪几行贡献

| 数字 | 来源行 | 计算 | `[实测]` |
|---|---|---|---|
| **65 536** | **`:7625`** | `n × n = 256 × 256`，每行一次标量读 | 探针 `vread = 65 536` ✔ |
| （另一个 65 536） | `:7606` | `n × n`，argmax 扫描 | 探针 `scan = 65 536` ✔ |
| （第三个 65 536） | `:7575` | `n²` 次 `tf_set` ⇒ **131 072 次** 4 B 写（`TwoFloat` 两路）| 探针 `zero = 65 536`（**次 `tf_set` 调用**）✔ |
| （第四个 65 536） | `:6439` | `EighKahanNormSqGm`，`n²` 次读 | 探针 `kahan = 65 536` ✔ |
| **512 对 flag** | **`:7627/:7628` + `:7630/:7631`** | `4 × n = 1 024` 次调用 = **512 对**；再加 `:7616/:7617` 的 1 对 ⇒ **513 对** | 探针 `flag = 1 024`（只数内层）✔ |

### 2.5 整体语义：**纯搬移 + 一次符号规范化，没有任何算术归约**

- **B3（7603-7612）**：`argmax|x|` + 整列乘 `−1`。**没有浮点累加**，比较是严格的 `av > best`
  （首个最大值取胜）。它改的是**符号约定**，不是数值。
- **B2（7621-7633）**：`gmQ` → UB → `gV` 的**逐元素恒等拷贝**，一个算术操作都没有。
- **`7614`**：一个防御性的"精确小 n 修"，只读不算。

⇒ **整体是"纯搬移 + 无归约的符号翻转"，这一点决定了 §4 的零风险结论。**

### 2.6 ⚠️ 一个必须纠正的实测：`:7611` **确实触发**

上一路审计有两处互相矛盾的说法（`W571y_SCALAR_GM_AUDIT.md` §1.3 说"实测未触发"，
§8-5 又说"我按最坏算了…实际可能 0…本次审计是只读，没加计数器"）。**我加了计数器，实测：**

```text
n=256 batch=4 uplo=0|1 blocks=1   probe md5=29047926f010fb71a2a50afd0dc98d79
矩阵0: negCol=128 → flipR=flipW=32 768
矩阵1: negCol=145 → flipR=flipW=37 120
矩阵2: negCol=145 → flipR=flipW=37 120
矩阵3: negCol=120 → flipR=flipW=30 720
合计 : negCol=538/1024 列 = 52.5 % 的列触发；flipR=flipW=137 728
```

⇒ **`:7611` 不是零，是约 `n²/2`。** 按最坏 `n²` 估是 2 倍高估，按 0 估是全部漏掉；
真实值 ≈ `n²/2`。**同一批探针还顺带给出 `mgs = 0`（MGS 分支 0 次）、
`norm = 201/256 列`（归一化分支 78.5 %）。**

**路径归属也是实测的**：`n = 64`（`smUb`）与 `n = 200`（`n2Ub`）上**全部计数器为 0** ——
本片区域**只在 GM 标量路（`n > 200`）上执行**，实际就是 `n = 256`。

---

## §3 向量化方案

### 3.0 先给结论：优先级排序

| 方案 | 对象 | 做法 | 收益 `[模型]` @11.8 ns | 风险 | 工程量 |
|---|---|---|---|---|---|
| **0** ⭐ | **B2 整段 `7621-7633`** | **别搬**：回溯直写 `gV`，整段删除 | **0.773 ms** | **零**（已 `[实测]` 逐位证明）| **6 处编辑** |
| 1 | B3 `7603-7612` | 64 列块 2D DMA + `Compare/Select` 链 + 逐行 `Mul` | 1.589 ms | 低（无归约 ⇒ 逐位可证）| 中 |
| 2 | `:7575` `n²` 清零 | `Duplicate` + 1-D `DataCopyPad` 分块；或先杀尸 | 1.547 ms | 零 / 需杀尸实验 | 小 |
| 3 | `PostMGS` 归一化 `6517-6522` | 按 64 列块 `Mul`（需把 `inv[]` 提到列循环外）| 1.214 ms | 低，但**依赖 `mgs==0`** | 中 |
| ✗ | `PostMGS` 的 Kahan `6439` | **不做** | 0.773 ms | **高**（补偿求和顺序）| — |

**方案 0 是本族唯一"零风险 + 当天能做完 + 已被实测证明逐位不变"的一件**，其余三件各有前置条件。

### 3.1 方案 0（⭐ 主推）：让 B2 整段消失

**这不是向量化，是"删掉一整片搬运"。** 理由：`gmQ` 是 workspace 里的一块中转缓冲
（`:7492` `gmQ = wsB + 2*EighGmTfSlots(n)`；n=256 时 = `wsB + 792 832` 个 float），
**它存在的唯一理由是承接 `M1DBacktransformGmVec` 的输出**；紧接着 `PostMGSAndNormalizeColsGm`
（`:6920`）、符号规范化（`:7603-7612`）就地改它，最后 `:7621-7633` 再原样搬到 `gV`。

**既然终点就是 `gV`，让回溯直接写 `gV` 即可 —— B2 那 32 行变成恒等拷贝。**

要改的只有 6 处（`[实测]` 已验证，md5 `304ab71f831fc0894df893494777d14f`）：

```cpp
// ── 编辑 1/6：:7543 之后，紧接 redGm 定义处新增 ─────────────────────────────
            __gm__ float* const redGm = gmQ + n * n;
            // [方案0] 回溯/Sign/Normalize 的输出目标直接是用户 V 的本 batch 切片。
            //   与 gV（:7365 gV.SetGlobalBuffer((__gm__ float*)V + b*n*n, n*n)）
            //   同一块地址、同一行主序 n*n 布局 ⇒ 布局与行距完全一致。
            __gm__ float* const gmOut = reinterpret_cast<__gm__ float*>(V) + b * n * n;

// ── 编辑 2/6：:7598 把 QoutGm 实参从 gmQ 换成 gmOut ──────────────────────────
            (void)M1DSolve2Gm(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmOut,      // ← 原 gmQ
                            tQbV, tSzV, Q, tSvV, RBv, redGm, srcA, uplo, gsec, sub, nSub);

// ── 编辑 3/6：:7606 ──────────────────────────────────────────────────────
                    float x = gmOut[i * n + c];                                    // ← 原 gmQ

// ── 编辑 4/6：:7610-7611 ──────────────────────────────────────────────────
                if (gmOut[pick * n + c] < 0.0f)                                    // ← 原 gmQ
                    for (int64_t i = 0; i < n; ++i) gmOut[i * n + c] = -gmOut[i * n + c];

// ── 编辑 5/6：:7614 ───────────────────────────────────────────────────────
                M1DExactSmallRowMode(srcA, gmOut, W, n, uplo);                     // ← 原 gmQ

// ── 编辑 6/6：:7621-7633 整段替换 ─────────────────────────────────────────
            {
                // [方案0] 原来这里是 n 行 × (n 次 GM 标量读 + 1 条 DataCopyPad + 2 对 flag)。
                //   回溯已经把同一批逐位相同的值写进 gV，所以这一段是恒等拷贝，整段删除：
                //   省 n^2 = 65 536 次 GM 标量读、n^2 次 UB 标量写、n = 256 条 DataCopyPad、
                //   512 对 flag。同步尾部保留（下一次 batch 迭代要等 MTE3 落地）。
                SetFlag<HardEvent::MTE3_S>(evt1);
                WaitFlag<HardEvent::MTE3_S>(evt1);
            }
```

**为什么它是零风险（三条独立理由）**

1. **值不变**：`M1DBacktransformGmVec` 把整幅 `n×n` 写满（`j0` 从 `sub=0` 走到 `n`，`W=128` ⇒
   `j0 ∈ {0,128}`，覆盖全部 256 列），写的**每一列、每一行、每一个 float** 与原来写 `gmQ` 完全相同；
   之后 `PostMGS`（`:6920`）与符号规范化（`:7603-7612`）都是**就地读改写**，与目标缓冲是
   `gmQ` 还是 `gV` 无关。
2. **布局不变**：`gV` 的行距是 `n`（`:7365` `SetGlobalBuffer(..., n*n)`，行主序），
   `gmQ` 的也是 `n`（`gmQ[i*n+c]`）—— **完全同构**，所以 2D DMA 形态、行跨距、对齐结论一字不改。
3. **没有其他读者**：`gmQ` 在本 batch 迭代内此后不再被读（`redGm = gmQ + n*n` 是 workspace
   偏移算术，不受影响；`gmQ` 的 `n*n` 区间在 `EighGmSliceFloats` 里是独立的 `[2*TfSlots, 2*TfSlots+n²)` 段）。
   **`[实测]`：20/20 格 `W.md5`、`V.md5` 逐位相同，见 §5.2。**

### 3.2 方案 1：B3（`7603-7612`）真向量化 —— **这一段照抄范本的形态**

**为什么它必须 2D**：`argmax` 的归约方向是**沿行**（跨 `n` 行），而 GM 里相邻行相隔 `n` 个 float。
所以必须像范本那样"取一个列条"进 UB：**GM 有洞（`(n−CB)*4` B），UB 紧凑（`CB` 列）**。

**分块参数**（`n = 256`）：

| 量 | 取值 | 说明 |
|---|---|---|
| `CB`（列块宽）| **64** | = 一条向量指令的 lane 数（256 B / 4 B）|
| `RB`（行块高）| **64** | 64×64 float = **16 384 B** |
| 列块数 | `n/CB = 4` | `c0 ∈ {0,64,128,192}` |
| 行块数 | `n/RB = 4` | `r0 ∈ {0,64,128,192}` |
| UB 需求 | tile 16 384 + `best`/`pick`/`sgn`/`rowAbs`/`mask` 各 ≤ 64 lane（≈ 1.3 KB）| **≈ 17.7 KB** |

**UB 够不够？** 剩余 **28 224 B**，需要 **≈ 17.7 KB** ⇒ **够，余 10.5 KB**。
而且**根本不用新开 `TBuf`**：`tQb`（`qbFloats = n*((kBW+7)/8)*8 = 256*128 = 32 768` 个 float
= 131 072 B）在 `:7599` 之后已完全死亡（它的使用者是 `M1DSolve2Gm` 内部的
`M1DDlaed3` GEMM tile / `M1DTridiagBulkF32` tile / `M1DBacktransformGmVec` 的 tile）
⇒ 直接切 `tQbV[0..4096)` 当 tile、`tQbV[4096..4320)` 当 lane 向量。
**UB 预算表（`:7235` 的公式，n=256）一个字都不用改。**

> 顺带澄清任务书里的两条"已知 UB 越界"：**它们都是误判**。
> ① `M1DBacktransformGmVec` 的 `tile` 形参来自 `Qub`（`:6868`/`:6915`），实参是 `tQbV`（`:7599`），
> `qbFloats = 32 768` **正好等于** `rowPitch(=128) × n(=256) = 32 768`（`:6331`/`:6340`）—— 严丝合缝，不越界；
> ② `M1DDlaed3` 的 `bt = *gtile`（`:2527`）在根节点要 `n23*kcS = 128*128 = 16 384` float，
> `gtile = tQbV` 有 32 768 —— 也够。
> 真正的 `qUbFloats = 256` 那个 `tQ` 是 `vectorAcc` 实参（`:7599` 的 `Q`），
> 在 `M1DTridiagBulkF32` 里只当 `n` 长的 `acc` 用（`:6769`/`:6789`/`:6824-6830`，全是 `n` 次）—— 也不越界。
> **结论：改 `tQb`/`tQ` 的布局前不必先修越界；但这是 `[推导]`，上板前建议用 `EIGH_NO_UB_CHECK` 关/开各跑一遍对照。**

**可复制代码（B3 的替换体，`[设计稿]` 未编译）**

```cpp
// ── 替换 :7603-7612。语义与标量版**逐位等价**：见 §4.2 的等价性证明。
//    前置：n > 200（本路口径），n % 8 == 0；不做任何归约加法的重排。
constexpr int64_t CB = 64;                 // 列块宽 = 向量 lane 数
constexpr int64_t RB = 64;                 // 行块高
LocalTensor<float> tile    = tQbV;          // [0,   4096) 64x64
LocalTensor<float> vBest   = tQbV[4096];    // [4096,4160)   64 lane
LocalTensor<float> vPick   = tQbV[4160];    // [4160,4224)   64 lane（整数语义）
LocalTensor<float> vSgn    = tQbV[4224];    // [4224,4288)   64 lane
LocalTensor<float> vAbs    = tQbV[4288];    // [4288,4352)   64 lane 逐行工作区
LocalTensor<float> vIdx    = tQbV[4352];    // [4352,4416)   64 lane 行号广播
LocalTensor<float> vScale  = tQbV[4416];    // [4416,4480)   64 lane ±1
LocalTensor<uint8_t> vMask = tQbV.ReinterpretCast<uint8_t>()[4 * 4480];  // 8*64 = 512 B
const event_t evSV = EVENT_ID7;

const uint32_t cbw = CB * 4;                     // 256 B = 8 个 32 B 块 ✔
// 进（GM→UB）：源在 GM ⇒ srcStride 按【字节】；UB 紧凑 ⇒ dstStride 按【32 B 块数】= 0
DataCopyExtParams cpIn ((uint16_t)n, cbw, (uint32_t)((n - CB) * 4), 0, 0);
// 出（UB→GM）：源在 UB 紧凑 ⇒ srcStride 按【32 B 块数】= 0；GM 有洞 ⇒ dstStride 按【字节】
DataCopyExtParams cpOut((uint16_t)n, cbw, 0, (uint32_t)((n - CB) * 4), 0);

for (int64_t c0 = 0; c0 < n; c0 += CB) {
    // ---- pass 1：单遍带索引的 argmax（严格大于 ⇒ 首个最大值取胜）----
    AscendC::Duplicate(vBest, -1.0f, (uint32_t)CB);   // 与 :7604 的 best = -1.0f 同初值
    AscendC::Duplicate(vPick,  0.0f, (uint32_t)CB);
    AscendC::Duplicate(vSgn,   0.0f, (uint32_t)CB);
    for (int64_t r0 = 0; r0 < n; r0 += RB) {
        SetFlag<HardEvent::S_MTE2>(evSV); WaitFlag<HardEvent::S_MTE2>(evSV);
        DataCopyPad(tile, gmQ[r0 * n + c0], cpIn, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_S>(evSV); WaitFlag<HardEvent::MTE2_S>(evSV);
        for (int64_t r = 0; r < RB; ++r) {
            AscendC::Abs(vAbs, tile[r * CB], (int32_t)CB);
            AscendC::Duplicate(vIdx, (float)(r0 + r), (uint32_t)CB);
            // m = vAbs > vBest（严格大于，与 :7608 的 `av > best` 同语义）
            AscendC::Compare(vMask, vAbs, vBest, CMPMODE::GT, (uint32_t)CB);
            AscendC::Select(vBest, vMask, vAbs,         vBest, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)CB);
            AscendC::Select(vPick, vMask, vIdx,         vPick, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)CB);
            AscendC::Select(vSgn,  vMask, tile[r * CB], vSgn,  SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)CB);
        }
    }
    // ---- 符号向量 s = (vSgn < 0) ? -1.0f : +1.0f ----
    AscendC::Duplicate(vIdx,    0.0f, (uint32_t)CB);
    AscendC::Compare  (vMask, vSgn, vIdx, CMPMODE::LT, (uint32_t)CB);
    AscendC::Duplicate(vScale,  1.0f, (uint32_t)CB);              // 默认 +1
    AscendC::Duplicate(vIdx,   -1.0f, (uint32_t)CB);              // 命中时取 -1
    AscendC::Select(vScale, vMask, vIdx, vScale, SELMODE::VSEL_TENSOR_TENSOR_MODE, (uint32_t)CB);
    // ---- pass 2：整列按 s 缩放，就地写回 gmQ ----
    //   ★ 可选优化：若本列块的 64 列**全部**是 +1（即 vSgn 全 ≥ 0），整块 pass-2 可跳过。
    //     这个判定必须放在进入 r0 循环【之前】（一做 64 元 UB 标量扫描，代价 64 × 11.8 ns），
    //     不能在 r0 循环里 continue。实测有 52.5 % 的列会翻转，所以块级跳过几乎不会命中
    //     （52.5 % 是列级比例；64 列全不翻的概率约 0.475^64 ≈ 0）⇒ **建议不做这个优化，保持简单**。
    for (int64_t r0 = 0; r0 < n; r0 += RB) {
        SetFlag<HardEvent::S_MTE2>(evSV); WaitFlag<HardEvent::S_MTE2>(evSV);
        DataCopyPad(tile, gmQ[r0 * n + c0], cpIn, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_S>(evSV); WaitFlag<HardEvent::MTE2_S>(evSV);
        for (int64_t r = 0; r < RB; ++r)
            AscendC::Mul(tile[r * CB], tile[r * CB], vScale, (uint32_t)CB);
        SetFlag<HardEvent::V_MTE3>(evSV); WaitFlag<HardEvent::V_MTE3>(evSV);
        DataCopyPad(gmQ[r0 * n + c0], tile, cpOut);
    }
}
```

**照抄范本时**必须**改的四处**（照抄错就错在这里）：

| # | 范本 `7534-7538` | 本处（B3） | 为什么 |
|---|---|---|---|
| 1 | 方向 **UB→GM**，`srcStride` 落 UB、`dstStride` 落 GM | pass-2 同向（UB→GM）⇒ `cpOut(n, cbw, 0, (n−CB)*4, 0)`，与范本**同构** | 洞在**目的 GM** 上 |
| 2 | 洞里是"列剩余" `n−parPostW` | pass-1 是**反向**（GM→UB），洞在**源 GM** ⇒ `cpIn(n, cbw, (n−CB)*4, 0, 0)`：**跨距塞进第 3 参，且按字节** | **最容易抄错的一格**：同一个第 3 参，**源是 UB 时按 32 B 块数，源是 GM 时按字节** |
| 3 | 搬 32 B 块用 `blockCount = n` | 同 `n`，但 `blockLen` 从 `parPostW*4` 换成 `CB*4 = 256` | `CB = 64`，`256 = 8×32` ✔ |
| 4 | 列偏移 `gV[parPost0]` / `Q[parPost0]` 两侧同给 | 只需 `gmQ[r0*n + c0]`（**同一侧**，因为一进一出都在 `gmQ` 上） | 没有第二块张量 |

> 换句话说：**范本给的是"UB 源有洞 + GM 目的有洞"的一侧一致形态；B3 的 pass-1 是它的镜像
> （GM 源有洞 + UB 目的紧凑），所以第 3/4 参要互换，而且单位从"32 B 块数"换成"字节"。**


**操作数核算**（`[模型]`）：每列块 `4×(1+64×5) = 1 284` 条向量语句（pass-1）+ `2 + 4×(1+64) = 262` 条（pass-2）
⇒ 4 个列块 ≈ **6 200 条向量语句**。按 `ATTRIB.md:112` 的 17.7 ns/条 ⇒ **≈ 110 µs**，
对比现状 `131 328 × 11.8 ns = 1.55 ms` ⇒ **净省 ≈ 1.44 ms**。

### 3.3 方案 2：`:7575` 的 `n²` 清零

```cpp
// 现状（:7574-7576）：if (n > 100) for (z<n*n) tf_set(tGm, ZB+z, tf_mk(0.0f));
//   ⇒ n² = 65 536 次 tf_set，每次写 TwoFloat 两路 ⇒ 131 072 次 4 B GM 写
// 改法：一片连续 2*n² float（= 512 KB）的 1-D 填充
GlobalTensor<float> gZ;
gZ.SetGlobalBuffer(const_cast<__gm__ float*>(tGm.gm) + 2 * ZB, 2 * n * n);
LocalTensor<float> zero = tQbV;                     // 复用已死的 tQb
Duplicate(zero, 0.0f, (uint32_t)TILE);              // TILE = 6 912 float (27 648 B)
SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
for (int64_t z = 0; z < 2 * n * n; z += TILE) {
    const int64_t rem = 2 * n * n - z;
    const uint32_t nb = (uint32_t)(((rem < TILE) ? rem : TILE) * 4);   // 32 B 整数倍 ✔
    DataCopyExtParams cp(1, nb, 0, 0, 0);
    DataCopyPad(gZ[z], zero, cp);
}
```

`131 072` 次标量写 ⇒ **16 条 `DataCopyPad`**（`2*256*256/6912 = 18.96`，向上 19 条）。
`[模型]` 省 **1.547 ms**。
**但先做杀尸实验**（`W571y_SCALAR_GM_AUDIT.md` §8-4）：若 `ZB` 随后被完全覆盖，
这 65 536 次写**可以直接删**，那比向量化更干净。

### 3.4 每条新 DMA 的 `blkStride` / 拍数（**含不确定性标注**）

设计硬约束放在前面：**所有新 DMA 的 `blockLen` 取 32 B 整数倍、块间步长取"恰好一整行"
（`n*4` B，`n=256` ⇒ 1 024 B）或 1-D 连续**。这样在 §1.5 的两个矛盾判据下都安全。

| 新站点 | `blockCount` | `blockLen` | `srcStride` | `dstStride` | `blockLen % 32` | 元素步长 | P1 拍数 | P2（`addr/4096`）|
|---|---|---|---|---|---|---|---|---|
| 方案 1 pass-1（GM→UB）| 256 | 256 B | 768 B（GM，字节）| 0（UB 块数）| **0 ✔** | UB 侧 64 | `gcd(64,16)=16 → 8` | 256 B 行距 ⇒ 16 行/4 KB ⇒ **0 冲突** |
| 方案 1 pass-2（UB→GM）| 256 | 256 B | 0（UB 块数）| 768 B（GM，字节）| **0 ✔** | GM 侧 256 | `gcd(256,16)=16 → 8` | 1024 B 行距 ⇒ 4096/1024 = 4 ⇒ **名义 4 路** |
| 方案 2 清零 | 1 | 27 648 B | 0 | 0 | **0 ✔** | **1（连续）** | `gcd(1,16)=1 → 1` | **0 冲突** |
| 方案 3 归一化 | 256 | 256 B | 768 B | 0 | **0 ✔** | 64 | 8 | 0 冲突 |
| 方案 0（删 B2）| — | — | — | — | — | — | **无 DMA 新增** | — |
| （范本 `7538`，对照）| 200 | 224/128 B | 18/21（UB，32 B 块）| 576/672 B（GM，字节）| **0 ✔** | UB 侧 200 | 见 §1.5 三种读法 | 800 B 行距 ⇒ 0 冲突 |

**⚠️ 不确定性必须随表引用**：**P1 与 P2 差 8 倍**（`(addr>>5)&0xF` 的 16 个 32 B bank vs `addr/4096`），
两者不可能同时为真；上表里凡是"按元素步长"一行给 8 拍的格，按 P2 都是 0 冲突。
**我的处理**：把"能同时满足两者"的设计（`blkStride = 1`、`blockLen` 32 B 整数倍、
块间步长 = 整行）作为**唯一允许的形态**，从而不必先定死判据；并用
③ **`blockLen` 必须 32 B 整数倍**这一条（它是 `Normal` 模式补padding 的硬要求，与 bank 无关）
先钉死正确性。

### 3.5 UB 预算汇总（`n = 256`，`EIGH_UB_USABLE = 188 416 B`，`linalg_eigh_tiling.h:25`）

`:7235` 的公式逐步代入：

| 项 | 表达式 | floats |
|---|---|---|
| `aUbFloats` | `n`（n>50 且非 smUb/n2Ub/aLine，`:7190`）| 256 |
| `qUbFloats` | `n`（`:7191`）| 256 |
| `n` | 行向量 | 256 |
| `m1Floats` | 8 | 8 |
| `qbFloats` | `n*((kBW+7)/8)*8 = 256*128`（`:7207`）| 32 768 |
| `szFloats` | `3n`（`:7211`）| 768 |
| `svFloats` | `((128+7)/8)*8`（`:7212`）| 128 |
| `secFloats` | `6*264 + 38*64`（`:7219-7221`，`secPlane=((256+9)/8)*8=264`）| 4 016 |
| `smFloats` | 8 | 8 |
| `iFloats` | `6*(n+8)`（`:7192`）| 1 584 |
| **合计** | `38 464*4 + 1 584*4` | **160 192 B** |
| **剩余** | `188 416 − 160 192` | **28 224 B = 7 056 floats** |

- **方案 0**：**0 B**（不新增任何缓冲）。
- **方案 1**：**≈ 17.7 KB**（tile 16 384 B + 6 个 64-lane 向量 1 536 B），**够，余 10.5 KB**；
  且**切的是已死的 `tQb`**，所以 `:7235` 的预算表**不用改**。
- **方案 2**：复用 `tQb` 的 27 648 B —— **`tQb` 有 131 072 B，够**；`0 B` 新增。
- **方案 3**：同方案 1 形态，`≈ 17.7 KB`，够。

> ⚠️ **一个必须遵守的次序**：`tQb` 在 `:7599` 之前是活的（`:7446-7447` 还拿它当 `gTile`/`gAcc`）。
> 三个方案都只在 `:7599` 之后使用它 ⇒ 安全；但**任何把 `tQb` 挪去更早使用的改动都会破坏 `M1DDlaed3`**。

---

## §4 精度不变证明（本改造的核心卖点）

### 4.1 `TwoFloat` 的 `.lo` 会不会丢？—— **本片区域根本没碰 `TwoFloat`**

```cpp
7492:             __gm__ float* const gmQ = wsB + 2 * EighGmTfSlots(n);   // ← 普通 float 指针
7606:                     float x = gmQ[i * n + c];                        // ← 裸 1 个 float
7611:                     for (...) gmQ[i * n + c] = -gmQ[i * n + c];       // ← 裸 1 个 float
7625:                         Q.SetValue(c, gmQ[r * n + c]);               // ← 裸 1 个 float
```

`gmQ` 的声明是 `__gm__ float*`（**不是 `TfCtx`，也不是 `TwoFloat` 数组**），
`7602-7633` 里**一次 `tf_get`/`tf_set` 都没有**（这是它与 `:7575` / `:6695` 那类站点的根本区别 ——
那两个走 `tf_get`/`tf_set`，一次访问动 `.hi` 和 `.lo` 两个 float）。
`TwoFloat` 的定义在 `:81`（`struct TwoFloat { float hi, lo; };`），
`tf_get`/`tf_set` 在 `:455-474`，**其 hi/lo 交错布局只影响 `TfCtx` 路径，与 `gmQ` 无关。**

⇒ **答案：不会丢 `.lo`，因为 `gmQ` 里没有 `.lo`。** `gV` 也是 `float*`（`:7365`），同理。
这是"零数值风险"最硬的一条根据。

### 4.2 B3 的符号翻转：向量化后**逐位相同**

标量语义（`:7604-7611`）：

```text
best = -1.0f; pick = 0
for i in 0..n-1:  if |Q[i][c]| > best:  best = |Q[i][c]|;  pick = i
if Q[pick][c] < 0:  Q[:,c] = -Q[:,c]
```

向量版（§3.2 的 `Compare(GT)` + 三次 `Select`）与之等价的**三条理由**：

1. **没有算术，只有比较和选择**。`|x|`（`Abs`）与取负（`Mul` by −1 / `Select` 取 −x）都是
   **精确的位操作**（IEEE754 只翻符号位，无舍入），所以"顺序"不影响任何一个元素的**位模式**。
2. **比较的严格性一模一样**。标量是 `av > best`（**严格大于**），向量是 `CMPMODE::GT`（同样严格）。
   平局时两者都**不更新** ⇒ "首个最大值取胜"这条规则逐位保持。**这是唯一的语义陷阱，已在设计里钉死。**
3. **`best` 的初值一致**：`-1.0f`（`:7604`）对 `Abs` 的**非负**值域是安全的哨兵，向量版同样用 `-1.0f`。
   ⚠️ 注意：若某列全为 `0`，标量版得到 `best = 0, pick = 0`（因为 `0 > -1` 为真）；
   向量版 `Duplicate(vBest, -1.0f)` + `GT` 也得到 `pick = 0` —— **一致**。

**结论：B3 向量化后，`gmQ` 的每一个 float 都与原来逐位相同** ⇒ `W`、`V` 逐位相同。

### 4.3 有没有依赖累加顺序的归约？—— 本片区域**没有**

- `7602-7633` 里唯一的"归约"是 `argmax`，它是 **max**（`Select`/比较），
  **不是加法**，因此不存在"加法顺序改变 ⇒ 舍入不同"的问题。
- 本族里**唯一**顺序敏感的归约是 `PostMGSAndNormalizeColsGm` 的 **Kahan 补偿求和**
  （`:6435-6447` `EighKahanNormSqGm` 的 `s/c` 递推）。**它不在 `7602-7633` 里**，
  而且我在 §3.0 的判决里把它列为 **✗ 不做**。

### 4.4 判决

| 子项 | 判决 | 依据 |
|---|---|---|
| **方案 0**（删 B2 整段）| **`[零风险]`** | 纯搬移；`[实测]` 20/20 格 `W.md5`+`V.md5` 逐位相同 |
| **方案 2**（`:7575` 清零）| **`[零风险]`** | 只写常量 0.0f，不读不累加；等价于原来的 `tf_mk(0.0f)` 两路 0 |
| **方案 1**（B3 向量化）| **`[零风险]`**（理论上）；**`[低风险，需对拍]`**（实践上）| §4.2 的等价性证明成立；但 `Compare`→掩码的位/字节约定、`Select` 的 `SELMODE` 语义**必须先用 `test_prims.py` 自检**（`[未验证]`）|
| **方案 3**（归一化）| **`[低风险，需对拍]`** | 逐列乘一个正标量，无跨列依赖**当且仅当** `mgs == 0`（`[实测]` n=256 为 0，但要加闸门/断言保住）|
| **Kahan 向量化** | **`[有风险，不可做]`** | 补偿求和顺序敏感；且 UB 标量单价与 GM 同档（11.8 ns）⇒ 没有收益 |

---

## §5 用 hostsim 验证

### 5.1 工具与三锁

```powershell
# 1) 造副本 + 插探针（只写 ref\research\，work\w607 一个字节不动）
cd D:\cann2026\ref\research\w571y_b2b3
py -3 mk_probe.py          # base/ 与 probe/，并断言 base 的 md5 == 58dcfc50…
py -3 mk_v0.py             # v0/（方案 0 的 6 处编辑）

# 2) 基线网格（每行都打印 kernel md5 + W/V 位指纹）
py -3 grid.py --variant D:\cann2026\ref\research\w571y_b2b3\base --out .\grid_base.txt

# 3) 改后网格（同一脚本、同一 seed）
py -3 grid.py --variant D:\cann2026\ref\research\w571y_b2b3\v0   --out .\grid_v0.txt

# 4) 探针计数（n=256 才非零）
py -3 probe_run.py --variant .\probe --n 256 --batch 4 --uplo 0
```

**三锁落地情况**：① `mk_probe.py` 里 `assert md5 == 58dcfc50…`（同名写入 + 断言）；
② 变体路径一律 **`Path(variant).resolve()`**，否则 hostsim 的 `#include "<path>"` 会按
wrapper 所在目录（`.build/<sig>/`）解析 —— **本次就撞到了 `fatal error: base/linalg_eigh.cpp:
No such file or directory`**，说明这个坑在 hostsim 上是**报错**而不是**静默命中第三方**（好情况），
但 `v0`/`probe` 目录里仍然各自带完整的三件套，不依赖 `base` 的同名文件；
③ 每次运行**打印当次 md5**（`grid.py` 每行都带 `md5=`，`probe_run.py` 打印
`kernel md5=` 与 `W.md5`/`V.md5` 位指纹）。

### 5.2 基线 vs 方案 0：**20/20 格逐位相同**（`[实测]`）

工况：`n ∈ {16,50,64,200,256}` × `uplo ∈ {0,1}` × `family ∈ {random(mode 0), cluster(mode 1)}`，
`batch` 按平台形状 `{16:1, 50:3, 64:1, 200:2, 256:4}`，`seed = 12345`，`blocks = 1`。

| family | n | uplo | lam_err | orth（‖VᵀV−I‖_F）| recon | W.md5(16) | V.md5(16) | base vs v0 |
|---|---|---|---|---|---|---|---|---|
| random | 256 | 0/1 | 2.800e-06 | **2.252e-05** | 1.601e-06 | `b986ea2586a26400` | `0748342c1484dda8` | **逐位相同** |
| random | 200 | 0/1 | 1.000e-06 | 2.882e-05 | 2.696e-06 | `7360dcfdf94862f0` | `fceacf426064673e` | **逐位相同** |
| random | 64 | 0/1 | 1.868e-06 | 4.714e-06 | 7.324e-07 | `f524c330877c21d5` | `0f89dd83164dc6cb` | **逐位相同** |
| random | 50 | 0/1 | 2.159e-06 | 3.630e-06 | 6.920e-07 | `ceaee32990aac520` | `18e23cfac6da294e` | **逐位相同** |
| random | 16 | 0/1 | 4.839e-07 | 1.434e-06 | 5.187e-07 | `062495e1a3217f69` | `2357cb3c810c0f29` | **逐位相同** |
| cluster | 256 | 0/1 | 7.669e-06 | 2.270e-05 | 1.481e-06 | `2c1f22adea98464d` | `20f1ba9d20d228cd` | **逐位相同** |
| cluster | 200 | 0/1 | 1.043e-05 | 2.399e-05 | 2.237e-06 | `9862ae93ed2323f5` | `948a3149a32abfbf` | **逐位相同** |
| cluster | 64 | 0/1 | 2.758e-06 | 8.580e-06 | 7.776e-06 | `cccbc9a1cbd92ee9` | `57dbb56f11c9da1e` | **逐位相同** |
| cluster | 50 | 0/1 | 1.644e-05 | 7.009e-06 | 9.683e-06 | `396d9c7c4bb4d4ed` | `87b0da277724e73e` | **逐位相同** |
| cluster | 16 | 0/1 | 2.798e-07 | 1.512e-06 | 2.132e-06 | `f598a6d2df6f705c` | `6933f11f795830d3` | **逐位相同** |

- **`max|Δλ| = 0`**：`lam_err` 全程一字不差（不是"很小"，是同一个打印值）。
- **`‖VᵀV−I‖_F` 逐位不变**：`n=256 random` = `2.252e-05`，与任务书给的本地基线 `2.25e-5` 一致。
- **`blocks=40` 也验过**：`n=256 batch=4 uplo=0 blocks=40` 的 `W.md5`/`V.md5`
  与 `blocks=1` **完全相同**，且 base/v0 之间也相同。
- **`uplo=0` 与 `uplo=1` 在整个网格上逐位相同**（同一 md5），说明计数与结论与三角方向无关。
- 20/20 格机器比对（去 md5 字段后逐 token 比较）：**`cells=20 identical=20 diff=0`**。

> **`family` 的第三条 `laplacian` 没跑**：hostsim 的 `run.py` 只内建 `mode ∈ {0 random, 1 cluster, 2 病态}`
> 三个家族，`laplacian` 要走 `mode 9` + `EIGH_MATRIX_FILE`（skill `eigh-hostsim` 的做法），
> 本次时间窗内没做。**这是本文的缺口，见 §7-6。**

### 5.3 判分口径提醒

`random` 家族 `pr_sign = 1.000000`（PASS），但 `cluster` 家族 `pr_sign` 只有 `0.033 ~ 0.178` ——
**这不是缺陷**：`cluster` 是重根谱，任何张成同一个特征子空间的正交基都是正确解，
逐元素比对必然不中（`orth` 与 `recon` 都在 `1e-5` 量级，说明值是好的）。
**所以本改造的对拍闸门必须是"`W.md5`/`V.md5` 逐位相同"，不能只看 `pr_sign`。**
切簇问题在基线里本来就存在，与本次改造无关。

### 5.4 ⚠️ hostsim 通过 ≠ 上板通过：只有上板才能发现的坑

1. **`DataCopyPad` 的 `dstStride`/`srcStride` 在 shim 里是"字面量 memcpy 步长"**
   （`kernel_operator.h:1280-1296`：GM→UB 用 `i*(blockLen + dstStride*32)`，UB→GM 用
   `i*(blockLen + srcStride*32)`），**它完全不模拟 `Normal` 模式把每块补齐到 `32 B` 的行为**。
   ⇒ 若 `blockLen % 32 != 0`，shim **会绿**、**真机会静默错位**（"`dstStride` 像被忽略"的真因）。
   **本设计的硬约束就是为这一条设的：`blockLen` 一律 32 B 整数倍。**
   **只有上板能发现这一类。**
2. **GM→UB 方向的 `dstStride` 是否真的生效，是已知风险**（`W571y_SCALAR_GM_AUDIT.md` §4 的 P3）。
   官方 A2 **支持** GM→UB 的 `dstStride`（单位 32 B DataBlock，范围 `[0,+∞)`），
   **不支持的是 `PaddingMode::Compact`**。⇒ 必须在板上做一次**哨兵自检**：
   往 UB 预填 `0xDEADBEEF`，跑一遍 2D GM→UB，回读空洞位，确认仍是哨兵。
3. **`ErrCode = 507035 [vector core exception]`**：workspace 的**申请量**决定它能不能被 AIV
   标量访问（本仓硬规则；skill 里记的案例：只按用户大小申请 ⇒ 一写就 507035；把申请量放大到
   `16MB + 用户区` ⇒ 全部正常，**kernel 起步地址不变**）。本改造**新增了对 `V` 的写**
   （方案 0 把输出目标改到 `gV`，`:7365` 指向用户输出张量 V，不是 workspace）——
   **V 是用户申请的输出张量，不受 workspace 申请量问题影响**；但**方案 0 让 `gmQ` 少了一次
   写 + 一次读**，对 workspace 的访问**减少**，方向上更安全。
4. **UB 越界**：shim 的 `HsCheckUbWrite/HsCheckUbRead`（`:1242-1270`）能查出"越过 `LocalTensor`
   声明的 size"，但**查不出"切了别人的缓冲"**（方案 1/2/3 都在切 `tQb`）。
   真机上这类错误表现为**静默数值错**而不是报错 ⇒ 上板后必须重跑 §5.2 的全网格。
   **只有上板能发现。**
5. **`Compare` 的掩码布局**（按位 vs 按字节）在 shim 与真机可能不同
   ⇒ 方案 1 的 `vMask` 大小（8 B / 64 B）必须先用 `test_prims.py` 在**两边**对齐。
6. **屏障/流水**：shim 的 `SetFlag/WaitFlag` 是空转，`SyncAll` 是 PC 线程屏障
   ⇒ 真机的 `S_MTE3`/`MTE3_S` 时序代价与 bank 竞争**本地完全测不到**。
   方案 0 减少了 **1 024 + 2 次 flag 调用**，方向上只赚不亏，但"赚多少"必须上板量。

---

## §6 收益核算（全部 `[模型]`）

### 6.1 单价：必须先说清楚它是估计值

| 来源 | 值 | 性质 |
|---|---|---|
| `work\w550\b3tiny\ATTRIB.md:115` | **11.8 ns** = 21 cycles @ 1.78 GHz | **唯一原始出处**；测的是 **UB** 的 `GetValue/SetValue`，自注"**单人站，未交叉验证**" |
| `README.md:367`（经 `work\w549\N256_SCALAR_AUDIT.md` §2.2 转引）| **12.2 ns** | n=256 GM 标量 |
| `work\w549\bign` 反解 | **11.5 ns** | 把 189 ms 的残差摊到 GM 上 |
| **模型 A**（`work\w549\N256_SCALAR_AUDIT.md` §2.2）| GM 标量整体 **≤ 4.5 ms**（5.45 M 次）| 等效 **≤ 0.826 ns/次** |

**11.8 / 12.2 / 11.5 彼此差 ≤ 6 %，但"模型 A"与它们差 14 倍。这一次改造的收益判决完全取决于
落在这两组里的哪一组。** 本文所有 ms 都按 11.8 ns 给主值，并逐条给 2 ns / 模型 A 的值。

### 6.2 完整 B2+B3 族的规模（`n = 256`，每核每矩阵，`[实测]` 计数 × `[模型]` 单价）

| # | file:line | 干什么 | GM 读 | GM 写 | 小计 | `[模型]`@11.8 ns | 性质 |
|---|---|---|---|---|---|---|---|
| 1 | **`:7575`** | ZB 清零 `n²` | 0 | **131 072** | **131 072** | **1.547 ms** | 纯写常量 |
| 2 | **`:6439`** | `EighKahanNormSqGm` | **65 536** | 0 | **65 536** | 0.773 ms | **Kahan，顺序敏感** |
| 3 | **`:6517-6522`** | 归一化（201/256 列）| 51 456 | 51 456 | **102 912** | 1.214 ms | 逐列正标量缩放 |
| 4 | **`:7606`** | B3 argmax 扫描 | **65 536** | 0 | **65 536** | 0.773 ms | 纯比较 |
| 5 | **`:7610`** | B3 复读 | 256 | 0 | **256** | 0.003 ms | 纯读 |
| 6 | **`:7611`** | B3 整列取负（134.5/256 列）| 34 432 | 34 432 | **68 864** | 0.813 ms | **纯取负** |
| 7 | **`:7625`** | B2 V 逐元素写出 | **65 536** | 0 | **65 536** | 0.773 ms | **纯搬移** |
| — | `:7625` UB 侧 | `Q.SetValue` | — | — | 65 536（UB 写）| — | 计入 UB 价 |
| — | `:7627-7631` | flag | — | — | 1 024 次调用 = 512 对 | 512×22 ns = **0.011 ms** | 纯同步 |
| — | **合计 GM** | | **282 752** | **216 960** | **496 384** | **5.86 ms** | |

> 第 6 行用 4 个矩阵的平均命中列数 134.5（矩阵 0 是 128）；第 3 行用平均 200.25（矩阵 0 是 201）。
> 若按矩阵 0 的精确值：`496 384 − (6×256×2 − 256×2×0) ≈ 493 824`，差 < 0.6 %，不影响结论。
>
> **校验**：`496 384 / 5 447 388`（任务书 5.6 M 总量）= **9.11 %** —— 也就是说
> **这"最值得做的一件事"只占全部 GM 标量访问的 9 %**，不是一半，也不是"一整片"。

### 6.3 三档单价下的收益

| 项 | 现状 | 改后 | 省 | @11.8 ns | @2 ns | @模型A(0.826 ns) |
|---|---|---|---|---|---|---|
| GM 标量访问次数 | **496 384** | **62 208**（只剩 Kahan）| **434 176**（**87.5 %**）| — | — | — |
| 方案 0 单独（B2）| 65 536 | 0 | 65 536 | **0.773 ms** | 0.131 ms | 0.054 ms |
| 方案 1 单独（B3）| 134 656 | ~0 | 134 656 | **1.589 ms** | 0.269 ms | 0.111 ms |
| 方案 2 单独（清零）| 131 072 | 0 | 131 072 | **1.547 ms** | 0.262 ms | 0.108 ms |
| 方案 3 单独（归一化）| 102 912 | ~0 | 102 912 | **1.214 ms** | 0.206 ms | 0.085 ms |
| **全族（0+1+2+3）** | 496 384 | 62 208 | **434 176** | **5.12 ms** | **0.868 ms** | **0.359 ms** |
| **占 193 ms** | | | | **2.65 %** | **0.45 %** | **0.19 %** |

### 6.4 ⭐ 是否值得做：真话

**任务书设的门槛：收益 < 2 ms（全程 1 %）就判"不值得做"。代入：**

| 单价假设 | 全族收益 | 占 193 ms | 过 2 ms 门槛？| 判决 |
|---|---|---|---|---|
| **11.8 ns**（项目记录价）| **5.12 ms** | 2.65 % | **过（2.6 倍）** | **值得**，但只值 2.6 %，不是"大改" |
| **2 ns**（任务书让核的保守价）| 0.868 ms | 0.45 % | **不过** | **不值得** |
| **模型 A（≤4.5 ms / 5.45 M）** | 0.359 ms | 0.19 % | **不过** | **不值得** |

**⇒ 我的判决（三句话）：**

1. **不能无条件说"值得做"。** 上一路 agent 说"时间窗内最值得做的一件事、同一天可完成、
   精度零风险" —— 其中**"精度零风险"成立（我 `[实测]` 证明了），但"最值得"不成立**：
   按同一张单价表，类 A（`:3148`+`:3157`，**11.60 ms**）、类 C（`:2476-2483`，**11.29 ms**）、
   类 E（GEMM 13 行，**10.58 ms**）、类 D（**8.56 ms**）**每一件都比 B2+B3 全族（5.12 ms）大**，
   而类 A/C/D 的风险评级同样是"零/低"（见 `W571y_SCALAR_GM_AUDIT.md` §4.1、§5）。
   **所谓"最值得"是建立在"这片区域只有 65 536 次访问 = 0.77 ms"这个 7.6 倍低估之上的。**
2. **正确的做法是"先花半天量一次单价"，而不是先改码。** 5.12 ms 与 0.36 ms 差 14 倍，
   这两个结论**指向相反的行动**（改 vs 不改），而判据只需要一次 §6.2 的斜率微基准
   （`W571y_SCALAR_GM_AUDIT.md` §6.2 已给出完整设计，包括"数组不要开成 32 MB 以上"这条关键提醒）。
3. **如果一定要在"不先验单价"的前提下拿一件走**：**只做方案 0**。
   它是本族唯一 **零 UB 新增、零 DMA 新增、零数值风险、`[实测]` 逐位不变、6 处编辑、
   当天可完成**的一件，收益 `0.773 ms`（@11.8 ns）= 全程 **0.40 %**。
   **按任务书门槛它单项"不值得"，但它可以当"顺手做"塞进任何一次别的改动里 —— 成本几乎为零。**
   **反过来，方案 1/2/3 都需要额外验证（掩码布局、杀尸实验、`mgs==0` 闸门），
   在 2 ns / 模型 A 的价位上不值得为它们承担工程与上板风险。**

**更值得做的替代项（按同一单价表排序，均来自 `W571y_SCALAR_GM_AUDIT.md` §4.2/§5）：**

| 替代项 | 站点 | `[模型]`@11.8 ns | 数值风险 | 为什么比我这项好 |
|---|---|---|---|---|
| **A** | `:3148`+`:3157`（D&C 节点 gather/scatter）| **11.60 ms** | **零**（纯搬移）| 收益 2.3 倍；解析重数与实测**误差为 0**；形态同构 2D `DataCopyPad` |
| **C** | `:2476-2483`（dlaed3 权重修）| **11.29 ms** | 低 | 收益 2.2 倍；保持 `j` 序即 bit-exact |
| **E** | GEMM1/GEMM2（13 行）| **10.58 ms** | 中低 | 收益 2.1 倍；按"`cc` 安全轴"可 bit-exact |
| **D** | `:2448`+`:2335`+`:2357`+`:2332` | **8.56 ms** | **零** | 收益 1.7 倍；**改动面最小**（只换"抓一列/写一列"） |
| **B** | `:3180`+`:3184`（末尾转置）| 6.19 ms | 零 | 收益 1.2 倍 |
| **N**（待验）| `tf_get`/`tf_set` 成对 8 B 读 | **潜在 18.70 ms** | 零（值不变）| **最大单项**，但**必须先跑微基准**（AIV 是否真发 `LDG.64`）|

---

## §7 未证实清单（按"会不会推翻结论"排序）

| # | 未证实项 | 为什么不确认就危险 | 怎么判 | 影响本文哪条结论 |
|---|---|---|---|---|
| **1** | **`DataCopyPad` 的 `blockLen % 32 != 0` 时，真机把目的间距变成 `ceil32(blockLen)`,而 hostsim 不模拟** | 本设计的 `blockLen` 全取 32 B 整数倍就是为了它；但"是否真的如此"只有上板能验 | 上板跑一次 `blockLen = 24 B` 的 2D 拷贝，回读目的空洞 | §3.4、§5.4-1 |
| **2** | **`11.8 ns` 这个单价本身** | 5.12 ms vs 0.36 ms 的 14 倍差决定"改 vs 不改" | 斜率微基准（`W571y_SCALAR_GM_AUDIT.md` §6.2）| **§6.4 判决本身** |
| **3** | **GM→UB 方向的 `dstStride` 是否真的生效**（ABI 说支持，但 `W571y_SCALAR_GM_AUDIT.md` P3 列为已知风险）| 方案 1/3 全靠它 | 哨兵自检（UB 预填 `0xDEADBEEF`，2D 拷后回读空洞）| §3.2、§3.4 |
| 4 | **`Compare` 的掩码布局（按位 / 按字节）** | 方案 1 的 `vMask` 大小（8 B vs 64 B）算错 ⇒ UB 越界或错读 | `ref\tools\hostsim_kmax2\test_prims.py` + 真机对照 | §3.2、§5.4-5 |
| 5 | **`:7575` 的 `n²` 清零是否死代码** | 若死，删掉比向量化更干净（省掉方案 2 的全部工程）| 杀尸实验（注释掉后看 n=256 两格是否逐位不变）| §3.3 |
| 6 | **`laplacian` 家族没跑** | 本文对拍只覆盖 `random` + `cluster`（`mode 0/1`）；`mode 9` + `EIGH_MATRIX_FILE` 的路径构造本次没做 | 按 skill `eigh-hostsim` 的 `mode 9` 段构造 `L = D − W` 的 `n*batch*n` float32 文件 | §5.2 的覆盖度 |
| 7 | **两条"已知 UB 越界"我判定是误判（§3.2 末）** | 若我判错，方案 1/2/3 切 `tQb` 会踩坏 `M1DDlaed3` / `M1DBacktransformGmVec` | 上板 `EIGH_NO_UB_CHECK` 开/关各跑一遍全网格对照 | §3.5 |
| 8 | **`mgs == 0` 只在 n=256 的 4 个矩阵上实测** | 方案 3 的正确性依赖"列间无依赖" | 扩到 12 格 × 多 seed；或直接在方案 3 里加 `if (mgs 分支进过) 走原标量` 的闸门 | §3.0、§4.4 |
| 9 | **`:7614` `M1DExactSmallRowMode` 在病态输入上的代价** | 若触发会再加 `n²` 读，可能让方案 0 的"省"打折 | 病态家族（`mode 2`）+ 计数器 | §2.3 注 |
| 10 | **本文所有 ms 都是"单价折算"** | 本机无 NPU，一个都没上过板 | — | 全文 `[模型]` 标记 |

---

## §8 来源 / 证据表

| 结论 | 证据 | 性质 |
|---|---|---|
| 7655 行 / 367 396 B / md5 `58DCFC50…` | `[System.IO.File]::ReadAllBytes` 实测 | `[实测]` |
| 本族每矩阵 `496 384` 次 GM float 访问 | `probe` 副本（md5 `29047926…`）在 hostsim 上的计数器输出 | `[实测]` |
| `:7611` 触发 128/256 列（4 矩阵共 538 列）| 同上，`negCol` 计数 | `[实测]` |
| `mgs = 0`（MGS 分支 0 次）| 同上；与 `W571y_POSTMGS_TRIGGER_PROBE.md` §0-1「0/544」独立一致 | `[实测]`×2 |
| 归一化分支 201/256 列 | 同上，`norm` 计数 | `[实测]` |
| `n=64`（smUb）/ `n=200`（n2Ub）上本族**完全不执行** | 同上，全部计数为 0 | `[实测]` |
| 方案 0 逐位不变 | `v0`（md5 `304ab71f…`）vs `base`（`58dcfc50…`），20/20 格 `W.md5`+`V.md5` 相同 | `[实测]` |
| `n=256` `‖VᵀV−I‖_F = 2.252e-05` | `grid_base.txt`，与任务书给的 `2.25e-5` 一致 | `[实测]` |
| 范本 `7513-7539` 的 6 参数与 32 B 对齐 | 源码 + `:7293-7303` 的 `parPost0/parPostW` 推导 | `[推导]` |
| UB 占用 160 192 B / 剩 28 224 B | `linalg_eigh_tiling.h:24-25` + `:7187-7235` 逐项代入（§3.5 有算术）| `[推导]` |
| `blkStride` 在 DMA 上无定义 | `kernel_operator.h:1280-1296` 的 shim 实现 + `W571y_SCALAR_GM_AUDIT.md` §7.3 | `[推导]` |
| bank 判据 `gcd(blkStride,16)/2` vs `addr/4096` 差 8 倍 | 两个来源互相矛盾，本文不取单一答案，改用"`blkStride=1` + 32 B 整数倍"规避 | `[推导]`（**未证实**）|
| 两条"UB 越界"是误判 | `:6868`/`:6915`/`:7599` 的形参-实参对应 + `qbFloats = 256*128` 正好等于 `rowPitch*n` | `[推导]`（**未上机**）|
| `11.8 / 12.2 / 11.5 ns` 与"模型 A ≤4.5 ms" | `work\w550\b3tiny\ATTRIB.md:115`、`README.md:367`、`work\w549\N256_SCALAR_AUDIT.md` §2.2，经 `W571y_SCALAR_GM_AUDIT.md` §6.1 汇总 | `[模型]`（**14 倍不确定**）|
| flag 对 22 ns | `work\w550\b3tiny\ATTRIB.md:116`（实测 A-arm）| `[模型]` |
| 向量语句 17.7 ns | `work\w550\b3tiny\ATTRIB.md:112`（实测 A-arm，依赖语句 32 cycles）| `[模型]` |
| 替代项 A/C/D/E/B/N 的收益 | `W571y_SCALAR_GM_AUDIT.md` §4.1/§4.2/§5 | `[模型]` |

### 附录 A — 本次产生的文件（全部在 `D:\cann2026\ref\research\`，未提交）

| 文件 | 内容 |
|---|---|
| `W571y_B2B3_VEC_DESIGN.md` | 本文 |
| `w571y_b2b3\mk_probe.py` | 造 `base/` + `probe/` 副本并插计数器（带 md5 断言）|
| `w571y_b2b3\mk_v0.py` | 造 `v0/`（方案 0 的 6 处编辑）|
| `w571y_b2b3\probe_run.py` | 单点运行 + 打印探针 stderr + `W.md5`/`V.md5` 位指纹 |
| `w571y_b2b3\grid.py` | `n × uplo × family` 网格，每行带 kernel md5 与位指纹 |
| `w571y_b2b3\grid_base.txt` | 基线 20 格（md5 `58dcfc50…`）|
| `w571y_b2b3\grid_v0.txt` | 方案 0 的 20 格（md5 `304ab71f…`），**与基线逐位相同** |
| `w571y_b2b3\base\` `probe\` `v0\` | 三份副本（各含 `linalg_eigh.cpp` + 两个 tiling 头）|

### 附录 B — 边界声明

1. **没有修改 `work\w607\pkg_vT\op_kernel\linalg_eigh.cpp` 的任何字节**（md5 全文一致）。
2. **没有提交任何东西**，所有写入都在 `ref\research\` 下。
3. **没有上机**（本机无 NPU）⇒ 所有 ms/µs 都是单价折算，逐条标了 `[模型]`。
4. **`laplacian` 家族没跑**（§7-6）。
5. 本文只覆盖 **`n > 200` 的 GM 标量路**（实际即 `n = 256`）；`n ≤ 64` 与 `n ∈ (64,200] 且 n%8==0`
   走 UB 快路径，本族在那两条路上**实测一次都不执行**（§2.6）。
