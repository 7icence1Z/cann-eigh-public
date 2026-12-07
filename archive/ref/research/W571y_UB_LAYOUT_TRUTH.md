# W571y UB 布局真相（n=256）：10 块缓冲的真实占用、两处"越界"的判决、以及 WY 还剩多少

- **审计对象**：`D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp`
  —— 367 396 B，7655 行，md5 `58dcfc508c1def90dc5311b3d8998aef`（本次每一步实测前都重新打印核验）。
- **只读声明**：内核源码、`pkg_vT`、`hostsim_kmax2` 一行未改。所有探针都是**副本**，写在
  `D:\cann2026\ref\research\w571y_ublayout\`，md5 与差异见 §3.2。
- **本报告要回答的问题**：上家审计（`W571y_SCALAR_GM_AUDIT.md` §8.1）声称 n=256 有**两处 UB 越界**，
  并给出解释"真实占用仍 < 184 KB 所以不报错"；同一个上游综合文档（`W571_N256_MASTER_SYNTHESIS.md:5206`）
  又按 "85 KB / 184 KB（46%）" 给分块 Householder WY 排了 UB 预算。**这两句话互不相容**，
  而且如果第一句成立（真的越界了），第二句的 85 KB 预算就是建在流沙上。本报告用 hostsim 把它查清。
- 标记约定：`[实测]` = 本次 hostsim 跑出来的数；`[推导]` = 只从源码/算术得到、未上机；
  `[读码]` = 直接读源码得到的事实。找不到的东西会明写"找不到"。

---

## §0 七行摘要

1. **`[实测]` n=256 的真实 UB 占用 = 160 192 B / 188 416 B（85.0%），剩 28 224 B**；对 196 608 B 的硬上限剩 36 416 B。**不是 85 KB**，差 3 倍。
2. **`[实测][读码]` 两处"越界"都不存在。** 被判越界的那个 32 768-float 张量是 **`tQb`（声明 32 768 float = 131 072 B）**，不是 `tQ`（声明 **256** float）；上家把 `Qub` 这个形参对到了 `tQ`，实际对到的是 `tQbV`（`:7599` vs `:6868`）。
3. **`[实测]` `tQb` 写满 131 072 B——恰好等于声明值，一个字节都没越界**（第 32 767 个 float = −0.00136818，其后的金丝雀 `2e5b1a3f` 完好）；`tQ` 写满 1 024 B＝256 float，同样不越界。全流程 2 247 763 次向量算子、157 131 040 个元素写入，**没有一次** `[UB-OOB]/[UB-CROSS]/[UB-OVEREND]`。
4. **`[推导]` 所以 §6 的判决是：前提错、结论对。** "总占用 < 184 KB 所以不报错"之所以成立，不是"越界了但没砸到人"，而是**根本没有越界**。因此它不能用来给"再加 85 KB"背书——真实余量只有 28 224 B。
5. **`[实测]` 真正紧的 n 不是 256，而是 200 和 64**：n=200 只剩 **6 784 B（3.6%）**、n=64 只剩 **5 792 B（3.1%）**。任何加 UB 的改动先撞这两格，不是 n=256。
6. **`[实测]` `:7575` 的 n² 清零在 n=256 上是死代码**：删掉后输出**逐位不变**（同一 md5）。但它"看不见"与 `gmbuild.py` 的 `HS_NL=7400` **无关**——那 7400 只是 profiler 的**逐行直方图数组长度**（`gmbuild.py:59-63,67`），超界行静默不计，**代码照样编译执行**（实测发出 65 536 次标量 GM 写）。
7. **`[实测]` `:7611` 的符号翻转在 n=256 触发 128 次**（n=256 列里一半），代价约 128×256×2 = 65 536 次标量 GM 读写/矩阵。

---

## §1 UB 缓冲完整清单（n=256）

### 1.1 声明与实测对照

分配点：`TPipe pipe; TBuf tA,tQ,tw,tM1,tI,tQb,tSz,tSv,tSec,tSm;`（`:7305-7306`），
大小全部由 `:7187-7234` 的一段预算块算出，`InitBuffer` 在 `:7307-7316`，`Get<>` 在 `:7317-7327`。

下表 `declared`/`written` 都是**字节**，`written` 是在 kernel **返回前**用金丝雀（`0x2E5B1A3F`）逐 float 比对得出的最高脏位（方法学见 §3.5）。

| ord | TBuf | 声明表达式 | InitBuffer | Get | floats | declared B | written B | 占比 | n=256 角色 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `tA` | `:7190` `aUbFloats` = n | `:7307` | `:7317` | 256 | 1 024 | **0** | 0% | **全程未触碰**（Alef/gm 化之后只剩 dead） |
| 1 | `tQ` | `:7191` `qUbFloats` = n | `:7308` | `:7318` | 256 | 1 024 | 1 024 | 100% | `vectorAcc`→`M1DTridiagBulkF32` 的 `acc`（`:6673,:6789`）；尾部 `Q.SetValue`+`DataCopyPad` 回写 V（`:7625,:7629`） |
| 2 | `tw` | `:7309` = n | `:7309` | `:7319` | 256 | 1 024 | 1 024 | 100% | `Wout`→`M1DExactSmallRowMode`/`gW`（`:7614,:7619`） |
| 3 | `tM1` | `:7187-7189` `m1Floats` = 8 | `:7310` | **无 `Get`** | 8 | 32 | **0** | 0% | **全程未触碰**（只有 `n<=50` 的 UB-ctx 路才 `Get`，`:7401/:7416`） |
| 4 | `tI` | `:7192` `iFloats` = 6(n+8) | `:7311` | `:7545` | 1 584 int32 | 6 336 | 6 336 | 100% | `it` 下标表（`:7594` 清零 6(n+8) 项，`IW/IQ/IX/IC/IP/CT`） |
| 5 | `tQb` | `:7204-7207` `qbFloats` = n·⌈kBW/8⌉·8 = 256·128 | `:7312` | `:7320` | **32 768** | **131 072** | **131 072** | 100% | ①`M1DTridiagBulkF32` 的 `tile`（2 平面 64×n，`:6688,:6697,:6705`）②`M1DDlaed3` 的 `bt`（`:2527`）③`M1DBacktransformGmVec` 的 `tile`（`:6915`） |
| 6 | `tSz` | `:7211` `szFloats` = 3n | `:7313` | `:7321` | 768 | 3 072 | 3 072 | 100% | `vectors`：v/u/accNext 三平面（`:6679-6682`） |
| 7 | `tSv` | `:7212` `svFloats` = ⌈kBW/8⌉·8 = 128 | `:7314` | `:7322` | 128 | 512 | 512 | 100% | `uSv`：`M1DDlaed3` 的 `ac`（`:2528,:2553`）+ `M1DBacktransformGmVec` 的 `wbuf`（`:6354`） |
| 8 | `tSec` | `:7219-7231` `secFloats` = 6·264+38·64 | `:7315` | `:7323` | 4 016 | 16 064 | 15 868 | 98.8% | `gsec`：和式 secular 瓦片（末尾 49 float = 196 B 未用） |
| 9 | `tSm` | `:7233-7234` `smFloats` = 8 | `:7316` | `:7325`,`:7327` | 8 | 32 | **0** | 0% | **全程未触碰**（`Sm`/`SmU` 只有 aLine/n2Ub 路用） |

**合计**：`declared` = **160 192 B**，`sum(roundup32)` = 160 192 B，`maxVirtEnd` = 160 192 B
（32 B 对齐后没有额外膨胀，因为每一项都天然是 32 B 的倍数）。

### 1.2 总账：三种口径必须分开说

| 口径 | 数值 | 说明 |
|---|---|---|
| 内核自己的闸门 `EIGH_UB_USABLE` | **188 416 B** | `:7235` 的 `(sum)*4 + iFloats*4 > EIGH_UB_USABLE` 就 `return` |
| shim / 硬件 `UbLimitBytes()` | 196 608 B | `InitBuffer` 硬上限；与上面差 **8 192 B**（预留区）。**两个数都不能混用** |
| 声明总占用 | 160 192 B | 实测 |
| **余量（对 188 416）** | **28 224 B** | `[实测]` ← 本报告的主数 |
| 余量（对 196 608） | 36 416 B | 仅当内核把预留区也算进来才成立 |
| 最高**实际写到**的字节 | 159 964 B | = `tSec.virt32 144 096 + written 15 868`；比声明末尾还低 228 B |
| 余量（对实际写到，188 416） | 28 452 B | |
| **n=256 上完全没用的声明** | **1 088 B** | `tA` 1 024 + `tM1` 32 + `tSm` 32（§1.1 里 written=0 的三行） |

> ⚠ 源码注释里的数：`:7209` 写"n=256 costs +1 024 B out of the **29 280 B** of remaining UB"，
> `:7218` 写"…**29 280 B** (15.5%) of UB left"。我的实测声明和是 160 192，`188 416−160 192 = 28 224`，
> 与注释差 **1 056 B** = `tA`(1 024)+`tM1`(32)——注释是把这两块按"死块"剔掉后算的。
> 即：**28 224 是账面，29 280 是"把 tA/tM1 当可回收"后的乐观数**。两个都不等于 85 KB。

### 1.3 阶段时间线（实测 mask，静态布局里没有的东西）

在 `M1DSolve2Gm` 里、**三对角化刚结束、`M1DScaleAndDlaed0` 之前**插一次"哪些缓冲已被写过"的快照
（var_probe，`HsUbTouchedMask()`，见 §3.2），得到：

```
[实测] 三对角化结束时的 touched mask = 114 = bits{1,4,5,6} = tQ, tI, tQb, tSz
         ⇒ 阶段 1 的声明活跃量 = 1 024 + 6 336 + 131 072 + 3 072 = 141 504 B
[实测] 全流程结束后的 touched = bits{1,2,4,5,6,7,8} ⇒ 阶段 2 又加上 tw, tSv, tSec
         ⇒ 阶段 2 的声明活跃量 = 160 192 − (tA 1 024 + tM1 32 + tSm 32) = 159 104 B
```

**结论（对 §4 至关重要）**：`tQb` 的 128 KiB **两个阶段都在用**（阶段 1 当 2 平面 64×n 的 A 暂存瓦片，
阶段 2 当 dlaed3 的 `bt` 与反变换瓦片），所以它**不是"某个阶段空闲的大块"**；
但阶段 1 对它的用法（32 768 float 的 A 暂存）正是 WY 要替换掉的那一段。

### 1.4 每个缓冲的消费者（file:line）

- `tQ`(`Q`)：`:7599` 第 31 实参 → `:6868` `vectorAcc` → `M1DTridiagBulkF32` 的 `acc`（`:6673`），
  `Axpy(acc, tile[r*n], v..., n)`（`:6789`, `:6795`）；尾部 `Q.SetValue(c, gmQ[r*n+c])`（`:7625`）+ `DataCopyPad(gV[r*n], Q, cpRow)`（`:7629`）。**全矩阵绝不经过 `tQ`。**
- `tQb`(`tQbV`)：`:7599` 第 29 实参 → `Qub`（`:6868`）→ ①`:6890` `M1DTridiagBulkF32(..., tile=Qub, vectors=uSz, acc=Q)`；②`:6895` `M1DScaleAndDlaed0(t,&Qub,&uSv,...)`；③`:6915` `M1DBacktransformGmVec(..., tile=Qub, wbuf=uSv, W=kBW=128, sub)`。
- `tSz`(`tSzV`)：`uSz` → `vectors`：`v = vectors`（`:6679`）, `u = vectors[n]`（`:6680`）, `accNext = vectors[2n]`（`:6682`）⇒ 3n float（`:7211`）。
- `tSv`(`tSvV`)：`uSv` → `ac`（`:2528`）/`wbuf`（`:6354`），两者都只需要 ⌈kBW/8⌉·8 = **128** float。
- `tSec`(`tSecV`)：`gsec`（`:7324`，`secFits` 为真时非空）→ 6 平面 secular 瓦片。
- `tI`(`it`)：`:7545` `Get<int32_t>()`；`:7594` 清零；`:7597` 传给 `M1DSolve2Gm`。
- `tA`/`tM1`/`tSm`：n=256 上一个消费者都没有（`:7371` `M1DALineSolve`、`:7373` `M1DSmSolve`、`:7500` `M1DN2Solve` 三条路都要 n≤200/64）。

---

## §2 两处"越界"的地址分析

### 2.1 上家的原文（`W571y_SCALAR_GM_AUDIT.md` §8.1，标注为"【推导，未上机验证】"）

> 1. `M1DBacktransformGmVec` 把 `tQ` 当 32 768-float scratch 用（下标到 32767），而 n=256 的 `qUbFloats` 是 `n`=256 ⇒ 实际越界到 UB 里相邻的 TBuf（总占用仍 < 184 KB，所以不报错）。
> 2. `M1DDlaed3` 的 GEMM `bt = *gtile` 需要 128×128 = 16 384 float，而 `gtile` 只有 256 float ⇒ 同上。

### 2.2 第一处：那个 32 768-float 张量是 `tQb`，不是 `tQ`

**实参对齐**（`[读码]`，39 个形参 vs 39 个实参，逐个数过两遍）：

```
形参 :6862-6870  … int64_t CT, LocalTensor<float>& Wout, __gm__ float* QoutGm,
                     LocalTensor<float>& Qub, LocalTensor<float>& uSz,
                     LocalTensor<float>& vectorAcc, LocalTensor<float>& uSv, int64_t RB, …
实参 :7597-7599  … CT,                   W,                    gmQ,
                     tQbV,                     tSzV,
                     Q,                        tSvV,           RBv, …
```

⇒ **`Qub ← tQbV`，`vectorAcc ← Q(=tQ)`，`uSv ← tSvV`，`uSz ← tSzV`。**
`tQbV` 来自 `:7320` `tQb.Get<float>()`，`tQb` 的声明大小是 `:7207` `qbFloats = n*((kBW+7)/8)*8`，
n=256、`kBW = min(n,kBackW=128) = 128` ⇒ `256*128 = 32 768` float = **131 072 B**。

`M1DBacktransformGmVec`（`:6326`）内部地址算术：

| 位置 | 表达式 | n=256 的最大下标 | 需要 |
|---|---|---|---|
| `:6331` | `rowPitch = ((W+7)/8)*8`，`W = kBW = 128`（`:6914`） | 128 | — |
| `:6337-6340` | `tile.SetValue(r*rowPitch + c, …)`，`r<n`、`c<w<=W` | `255*128+127 = 32 767` | 32 768 float |
| `:6354` | `wbuf.SetValue(c, …)`，`c<w<=128` | 127 | 128 float |
| `:6360,:6362,:6366` | `Axpy(tile[r*rowPitch], …, w)` | `255*128+127` | 32 768 float |
| `:6374` | `DataCopyPad(gQ[r*n+j0], tile[r*rowPitch], cp)`，`cp.blockLen = w*4 <= 512 B` | 同上 | 32 768 float |

**⇒ 需求 32 768 float = 声明 32 768 float：精确相等，余量 0，但没有越界。**
`wbuf` 需要 128 float，`tSv` 声明 128 float（`:7212`）：也是精确相等。

### 2.3 第二处：`M1DDlaed3` 的 `bt`/`ac`

调用链：`:6895` `M1DScaleAndDlaed0(t, &Qub, &uSv, …)` → `:2975` `M1DDlaed3(k, n, cutpnt, t, gtile, gacc, rootN, …)`。

```
:2527  LocalTensor<float>& bt = *gtile;      // = tQb  (32 768 float)
:2528  LocalTensor<float>& ac = *gacc;       // = tSv  (128 float)
:2530  const int64_t kcS = ((k < 128) ? ((k+7)/8)*8 : 128);     // k = 256 ⇒ 128
:2535  bt.SetValue(tt*kcS + cc, …)   tt < n23, cc < kk <= kcS
:2553  ac.SetValue(cc, …)            cc < kk <= kcS
:2558  Axpy(ac, bt[(tt-1)*kcS], av, kk)
```

n=256 在 D&C 根上 `n23 <= n2 <= 256`，`kcS = 128` ⇒ `bt` 最大下标 `(n23-1)*128 + 127 <= 255*128+127 = 32 767`。

**⇒ 上家说"需要 128×128 = 16 384 float"是两处都错**：`kcS = 128` 且 `n23` 可以到 256，
真正的需求是 **32 768**（比它估的多一倍），而张量也不是 256 float 而是 32 768 float。
**需求 = 声明 = 32 768，正好卡死。**

`ac` 需要 `kcS = 128` float，`tSv` 声明 128：同样精确相等。

### 2.4 为什么会上家会看错（值得写进教训的那一段）

1. **`:6911` 有一行 `(void)Qub; (void)SC3; (void)uSv; (void)RB;`**，正好在两个真正用 `Qub` 的调用点
   （`:6915`, `:6895`）**上面一行**。任何人用"谁用了 Qub"去 grep，第一眼就看到 `(void)Qub;`，
   很容易得出"Qub 在 GM 路里是死参数"的结论。
2. **形参名字有误导性**：`Qub`（Q-in-UB）与 `tQ`（tensor Q）字面相近，而 `vectorAcc` 才对应 `tQ`。
   39 个位置实参里，`Qub` 是**第 28 个**、`vectorAcc` 是**第 30 个**。
3. **上家没上机**（它自己标注了"未上机验证"），而这类错误正是只有上机才能一眼否掉的。

### 2.5 实测反证（全部 `[实测]`）

| 反证项 | 结果 |
|---|---|
| 全流程越界告警 | `[UB-OOB]` / `[UB-CROSS]` / `[UB-OVEREND]` **0 次**（2 247 763 次向量算子、2 515 449 次标量 `GetValue`、1 402 770 次标量 `SetValue` 之后） |
| `tQb` 声明 vs 写入 | 131 072 B vs **131 072 B**（100%），末 float `tQb[32767] = −0.00136818`（真反射子值），其后 slack 全是金丝雀 `2e5b1a3f` — **没写过界** |
| `tQ` 声明 vs 写入 | 1 024 B vs **1 024 B**，`tQ[255] = 0.00136818`，slack 金丝雀完好 |
| `tSv` / `tSz` / `tI` / `tw` | 全部 100% 写满、不越界 |
| 数值 | `|λ−λ_scipy|/|λ| = 3.69e-07`，特征向量正交归一 pr = 1.0（判定阈 1e-4） |
| 输出字节 | md5 `8c31b30802161c3ac4cd2cbc84953697`，三个变体（orig/probe/fns）**完全一致** |

### 2.6 但"精确装下"本身是一条真风险

n=256 上 **7 块缓冲里 5 块是 100% 写满**（`tQ`,`tw`,`tI`,`tQb`,`tSz`,`tSv`）：
`tQb` 0 字节余量、`tQ` 0 字节余量。也就是说：

- 任何"再多一个元素"的改动（`kBackW` 从 128 提到 192、`kcS` 上限从 128 提到 256、
  `rowPitch` 从 ⌈8⌉ 改成 n、给 `tQb` 加一个新消费者）**立刻就是真越界**，而且因为
  `qbFloats` 已经是 UB 里最大的块（占声明总量 81.8%），它一越界就砸在 `tSz` 上。
- 这不是假想的：`:7200-7202` 的注释就在为 n=50 手工算 `2*n*kcS50 + kcS50` 这种"刚好够"的账。

---

## §3 hostsim 实测与 md5 证明

### 3.1 四把锁（防"编错文件"的假阴性）

`hostprobe.cpp` 用**引号 include** 被测内核，所以只要包装文件名对不上，编译器会**静默**落到另一份
wrapper 上，跑出来的数是别人的。四把锁全开：

| 锁 | 内容 | 本次结果 |
|---|---|---|
| L1 | 包装文件必须叫 `_kernel_under_test.cpp` 且 `#include "<abs>/linalg_eigh.cpp"` | ✅ 打印 `L2 kernel=D:/…/var_orig/linalg_eigh.cpp` |
| L2 | `HS_EXPECT_MD5` == 实测 md5 == argv 声明 | ✅ `md5=58dcfc508c1def90dc5311b3d8998aef expect=58dcfc508c1def90dc5311b3d8998aef` |
| L3 | `poison/_kernel_under_test.cpp` 里 `#error "POISON-UBSIM: …"`，删掉 wrapper 时必须编译失败 | ✅ 负向对照 `ok=True`，报 `#error "POISON-UBSIM: quoted include fell through to poison dir -- wrapper missing or renamed (hard rule: three locks)"` |
| L4 | `static_assert(kSmallUb==true, kInvitMaxClus==3)` + 运行时 `M1DSmPad(15)==16` | ✅ `L4 kSmallUb=1 kInvitMaxClus=3` |

L4 在故意改开关做对照实验时用 `-DHS_CFG_SWITCH_TEST=<期望值>` 放松成"断言期望值"（§3.6），
仍然能拦住编错文件，因为期望值是本次实验显式写的。

### 3.2 md5 三连（内核 + shim + 产物）

| 文件 | md5 | 大小 | 说明 |
|---|---|---|---|
| `var_orig/linalg_eigh.cpp` | `58dcfc508c1def90dc5311b3d8998aef` | 367 396 B | **与审计对象逐字节相同** |
| `var_probe/linalg_eigh.cpp` | `94babafe25e1707395712df5e16571de` | 367 700 B | +3 处**只加计数**的插桩（`:6894` mask、`:7574` 清零探针、`:7610` 翻转计数） |
| `var_fns/linalg_eigh.cpp` | `138e5255b3758c59001c044ba582b49f` | 370 621 B | 135 个 `__aicore__` 函数各插一行 `AscendC::HsFnHit("name")` |
| `var_cfg/linalg_eigh.cpp` | `00d027d067332f352bae5f7f71147734` | 367 396 B | 仅 `kSmallUb`/`kSmallALine` 各 1 个 `true→false`（§3.6） |
| 本地 shim `kernel_operator.h` | `d2f85d2d94e51b591e953c28aa6f00cf` | 114 983 B / 2130 行 | 附加了金丝雀、`HsSizeChk`、`HsUbTouchedMask`、`HsFnHit`、`HsProbeAdd`（纯宿主侧） |
| 产物 `o1/p1/p2/f1/o256d.bin`（n=256） | **`8c31b30802161c3ac4cd2cbc84953697`** ×5 | — | **三个变体输出逐位相同** ⇒ 插桩不扰动数值 |

编译：`g++ 15.2.0`，`-O2 -std=c++17 -w -pthread -static`；对拍 `scipy.linalg.eigh`。

### 3.3 n=256 主测（batch=1，uplo=0，mode=0，seed=12345，blocks=1，`HS_UB_CANARY=1`）

```
[实测] buffers=10  declared=160192 B  sum_roundup32=160192 B  maxVirtEnd=160192 B
[实测] ub_size=196608  ub_usable=188416  left_declared=36416(对196608)
[实测] 逐块 written 见 §1.1；最高实际写到 = 159964 B
[实测] 计数 vops=2247763  velems=157131040  ubGet=2515449  ubSet=1402770
       （ubGet/ubSet = 标量 Get/Set 次数；GM 标量走 tf_*，不进这几个计数器）
[实测] λ 相对误差 3.69e-07，pr=1.0
```

### 3.4 n 扫描（`[实测]`，全部 blocks=1、seed=12345，误差均远低于 1e-4）

| n | declared B | 余量(对 188 416) | 余量(对 196 608) | 走的路径（按实际被调用函数判定） | λerr |
|---|---|---|---|---|---|
| 256 | 160 192 | **28 224** | 36 416 | `M1DTridiagBulkF32` → `M1DScaleAndDlaed0`/`M1DDlaed3` → `M1DBacktransformGmVec`（GM 路） | 3.69e-07 |
| 200 | 181 632 | **6 784** | 14 976 | `M1DN2Solve`（全 UB 单 tile） | 4.62e-07 |
| 64 | 182 624 | **5 792** | 13 984 | `M1DSturmScan` + `M1DSturmMultiSec` + `M1DALineSolve` | 2.56e-07 |
| 50 | 146 016 | 42 400 | 50 528 | `M1DALineSolve` | 4.19e-07 |
| 16 | 16 960 | 171 456 | 179 648 | `M1DSmallQL` + `M1DALineSolve` | 4.94e-07 |
| 15 | 17 500 | 170 916 | 179 040 | 同上 | 1.75e-07 |

> n=200 的 6 784 B 与 `W571_N256_MASTER_SYNTHESIS.md:879` 独立给出的"6 784 B（3.6%）"**逐字吻合**，
> 算是对本套 hostsim 口径的一次外部交叉验证。

### 3.5 一个必须记录的方法学坑：读已释放内存会造出**假越界**

第一版探针在 `main()` 里、kernel 返回之后才扫金丝雀，得出
"`tQb` written = 131 120 B（越过声明 48 B）"，我一度以为是 `M1DSeg5Blk16` 的裸 `GetPhyAddr()` +
`TransDataTo5HD`（`:5128-5144`）在越界写。

**真相**：shim 的 `TBuf` 原本是值语义 `std::vector<float> store_`，kernel 一返回就随栈帧析构；
`main` 里再扫就是读**已释放堆**（那块被复用/清零，于是"整块都被写过"）。
修复（仅宿主侧）：把承载 UB 数据的 vector 改成 `new` 出来、**故意泄漏**的裸指针
（`storeP_`，shim 内注释写明原因），内容与数值行为不变。修复后同一输入重新测：

```
[实测] tQb written = 131 072 B（= 声明，一字节不越界），slack 全是金丝雀 2e5b1a3f
```

⇒ **教训**：hostsim 里任何"UB 用后即焚"的观测都必须在 kernel 内部（或让缓冲泄漏）才能测，
否则会得到**假的越界/假的占满**。这条正好也是上家"未上机验证"结论最可能的翻车点。

### 3.6 顺手否掉的另一个"必炸分支"

`W571_N256_MASTER_SYNTHESIS.md:5004` 断言 `:7436 TfCtx{&tM,nullptr}` 配 `tM` 只有 8 float
⇒"一旦被走到就是越界写"。`[读码]` 那条分支的进入条件是
`smUbFast && !aLine && !smUb`（`:7367/:7368/:7372/:7374`），而 `smUbFast=(n<=50||smUb||aLine)`（`:7172`）、
`smUb=kSmallUb&&n<=64&&!aLine`（`:7169`）⇒ 只有 **`kSmallUb` 与 `kSmallALine` 同时关掉**才可达；
而在那个配置下 `aUbFloats` 退化成 `n*n`（`:7190`）、`m1Floats` 退化成 `12n²+24n+208` 或 `6n²+10n+16`（`:7187-7189`），
**尺寸是跟着开关走的**。`[实测]` 实测这个配置：

| n | declared B | 越界告警 | λerr |
|---|---|---|---|
| 50 | 170 544 | **0** | 3.38e-07 |
| 25 | 28 880 | **0** | 5.13e-07 |
| 16 | 11 936 | **0** | 3.90e-07 |

⇒ 该分支**不是"死代码且越界"，而是"开关一致"**。上家这条也需要撤回。

---

## §4 WY 到底还剩多少

### 4.1 账（`[实测]`）

```
可用（内核自己的闸门）      188 416 B
已声明                     160 192 B  (85.0%)
自由                       28 224 B   ← 唯一能直接用的数
可回收（n=256 全程没用）      1 088 B  = tA 1024 + tM1 32 + tSm 32
可回收（tSec 尾巴）            196 B
最乐观"省出来"合计           1 284 B
```

### 4.2 85 KiB 装不下，差 58 816 B

WY 的预算来自 `LIT_TRIDIAG_BLOCKED_GEMM.md:349-353`（`b=32`）：`V 32K + W 32K + T 4K + p/w 1K + A tile 16K`，
按 KiB 算是 85 KiB = **87 040 B**。

| 方案 | 需求 B | 对 28 224 B 自由空间 | 结论 |
|---|---|---|---|
| `b=32`（文档推荐的定时形态） | 87 040 | **−58 816** | 装不下 |
| `b=16` | 51 200 | −22 976 | 装不下 |
| `b=8` + A tile 缩到 8 行 | 25 856 | **+2 368** | **能装，但 b 太小**（32 个分块，overhead 大） |
| `b=8` + 保留 16 行 A tile | 34 048 | −5 824 | 装不下 |
| `b<=5` + 16 行 A tile | 2 048b+4b²+17 408 | ≤0 ⇔ b≤5 | 装得下但没意义 |

（公式：`2*256*b*4 + b*b*4 + 1024 + A_tile`；A_tile = 行数×256×4。）

### 4.3 唯一能救 `b=32` 的路：**别名到 `tQb` 上**（不是"省出来"，是"抢时间"）

`[实测]` 阶段时间线（§1.3）说清了两件事：

1. `tQb` = **131 072 B**，占声明总量 **81.8%**，是 UB 里唯一"够大"的块；
2. 它在阶段 1（三对角化）里被 `M1DTridiagBulkF32` 当作 **2 平面 64×n 的 A 暂存瓦片**用满
   （`tile` + `tileLo = tile[64*n]`，`:6688`；`SetValue(r*n+j)` 到 `63*256+255=16 383`，两块合计 32 768）,
   在阶段 2 里被 `bt`/反变换瓦片用满。

而 **WY 要干的事恰恰就是替换掉阶段 1 的那一段**。所以：

- **WY 替换 `M1DTridiagBulkF32`（不是并存）⇒ 阶段 1 的 128 KiB 全部归 WY 支配**，
  `b=32` 的 87 040 B 放得下（余 44 032 B，还够给尾块 A tile 做双缓冲，再要 16 384 B）；
- **WY 与现路径并存 ⇒ 绝对不可能**：差 58 816 B，而且 `tQb`/`tQ`/`tSz`/`tSv`/`tI`/`tw` 全部 100% 用满，
  没有第二块可抢（第二大的 `tSec` 只有 16 064 B，且被和式世俗解占着）。
- 现成的实现范式就在源码里：`:7446-7447` 已经这么干了 —
  `LocalTensor<float> gTile = tQbV; LocalTensor<float> gAcc = tQbV[n*kcS50];`，
  即**同一块 `tQb` 手工切成多个子视图**。WY 的 `V/W/T` 照抄这个写法即可，零新增 UB 声明。

### 4.4 如果一定要"再加"：按字节排序的可回收清单（全部 < 1.3 KB，解不了问题）

| 动作 | 省下 B | 风险 |
|---|---|---|
| n=256 上把 `tA` 声明改成 8（只在 n≤50 的 UB-ctx 路才需要 n²） | 1 024 | 低（但要同时改 `:7333` 的运行时断言口径） |
| `tM1`、`tSm` 在 GM 路声明成 8 → 已是 8，实际是把 32+32 拿掉 | 64 | 低 |
| `tSec` 的 `secFloats` 精确到实测 3 967 float | 196 | 中（`secWant` 是公式，改小会破坏 `secFits` 的平衡） |
| **合计** | **1 284** | 对 58 816 的缺口是 2.2% |

### 4.5 别忘了：真正紧的是 n=200 / n=64

`[实测]` n=200 只剩 6 784 B（`qUbFloats = n² = 160 000 B` 把整个矩阵塞进 UB）、n=64 只剩 5 792 B。
任何"给 n=256 加 X KB"的方案，都必须回答同一套代码在 n=200/64 上怎么办：

- n=200：`n2Ub` 路径本来就把 160 KB 用在矩阵上 ⇒ WY 在那里**必须**走 GM 常驻 + 分块（现在已经是这样）；
- n=64：只差 5 792 B ⇒ 任何新增声明都会立刻击穿 `:7235` 的闸门（它会 `return`，即**静默不做**，
  不是报错），这是比越界更隐蔽的失败模式。

---

## §5 三个问题

### 5.1 (a) `:7575` 的 n² 清零是不是死代码？——**是，但和 `HS_NL=7400` 无关**

**是不是死代码：`[实测]` 是。**
在 var_probe 上跑 A/B（同一二进制，`HS_NO_ZERO_LOOP=1` 走 `!HsNoZeroLoop()` 跳过该循环）：

```
[实测] 清零循环 ON  ：发标量 GM 写 65 536 次（p2=65 536 = n²），输出 md5 8c31b30802161c3ac4cd2cbc84953697
[实测] 清零循环 OFF ：不写，                        输出 md5 8c31b30802161c3ac4cd2cbc84953697
       ⇒ 逐位相同（连 λ、V 的每个 float 都一样）
```

原因（`[读码]`）：`:7582` 的对称化循环在 `n>=128 && nSub==1` 时本来就被跳过，而
`M1DTridiagBulkF32` 会**用 `original` 把 A 的 hi/lo 两个平面整片重写**
（`:6677-6678` 设 GM 基址、`:6697` `tile.SetValue`、`:6701/:6707` `DataCopyPad(gm…)`，
按 `rowsPerTile=64` 覆盖全部 n 行），因此 `ZB` 的清零在 n=256 上没有任何读者。

**"落进 `gmbuild.py` 的 HS_NL=7400 静默丢弃窗口"这个说法是分类错误。**
`gmbuild.py:59-63` 里 `HS_NL` 是**逐行直方图数组的长度**：

```c
59: static const int HS_NL = 7400;
60: long long HsLineGmR[HS_NL];   // 61-63: GmW/UbR/UbW 同理
66: extern "C" long long HsTfCall(int line, int isGm, int isSet) {
67:     if (line < 0 || line >= HS_NL) return 0;      // ← 只是这一行的计数被丢掉
73: #include "__KERNEL__"                            // ← 整个内核照编
```

⇒ 行号 ≥ 7400 的**计数**不记，**代码**照编照跑。实测也确实跑了（65 536 次写）。
真实影响只有：那个 profiler 的按行报表里看不到文件尾 255 行的 GM/UB 流量
——这正好解释了为什么这三处（`:7575`、`:7603-7612`、`:7614`）一直没人量化。

**代价（`[推导]`）**：`65 536` 次标量 GM 写/矩阵。`parOk=false` ⇒ `nSub=1`（`:7286-7290`），
所以是每矩阵一次、不是每核一次。按 `W571_N256_MASTER_SYNTHESIS` 的 14.9 ms/矩阵量级，
0.065 M 次标量 GM ≈ 数十 µs，占比 <1%；但与 `:7582` 的对称化一样是**零风险可删**的死活。

### 5.2 (b) `:7611` 的符号翻转实际触发几次？——**128 次（n=256 里正好一半）**

```
[实测] p0 = 128   （n=256，batch=1，uplo=0，seed=12345，blocks=1）
```

即 256 列里有 128 列的"最大模元"是负的，需要整列取反。代价（`[推导]`）：
每次 = 读 n 个 + 写 n 个标量 GM ⇒ `128 × 256 = 32 768` 次读 + 32 768 次写 ≈ 0.26 MB GM 流量/矩阵。
它在 `M1DSolve2Gm` 返回之后、`if (sub==0)` 之前（`:7603-7612`），而 GM 路恒 `nSub=1`（`:7289`），
所以**不存在多核重复做**的问题；它和 `Q.SetValue`+`DataCopyPad` 的回写（`:7621-7632`）是两趟
独立的 n² 级 GM 遍历，可以合并成一趟（`[推导]`，未实测）。

### 5.3 (c) n=256 上 UB 活跃函数的完整名单——**15 个（+ `Process`），上家列的那 7 个一个都不在里面**

方法：给 135 个 `__aicore__` 定义各插一行入口计数（var_fns，md5 `138e5255…`，输出与原始**逐位相同**），
再把"签名里带 `LocalTensor` 的 38 个"取交集。`[实测]` 135 个里 **67 个真的被执行**，
其中**带 `LocalTensor`（真 UB 消费者）的 15 个**：

| 函数 | 定义行 | n=256 调用次数 | 摸哪块 UB |
|---|---|---|---|
| `Process`（`KernelLinalgEigh::Process`） | `:7135` | 1 | 全部（分配者） |
| `M1DSolve2Gm` | `:6862` | 1 | 分发（把 `tQbV/tSzV/tSvV/Q` 传下去） |
| `M1DTridiagBulkF32` | `:6670` | 1 | `tQb`(tile/tileLo)、`tSz`(v/u/accNext)、`tQ`(acc) |
| `M1DScaleAndDlaed0` | `:6548` | 1 | 转发 `gtile=tQb`、`gacc=tSv` |
| `M1DDlaed3` | `:2362` | 15 | `bt→tQb`（`:2535`）、`ac→tSv`（`:2553`）、`Axpy(ac, bt…)`（`:2558`） |
| `M1DWnormVecFits` | `:2318` | 15 | 判 `tQb` 够不够（`:2319-2321`） |
| `M1DWnormVec` | `:2323` | 15 | `tQb` 上切出的 wnorm 子瓦片 |
| `M1DBacktransformGmVec` | `:6326` | 1 | `tQb`(tile)、`tSv`(wbuf) |
| `PostMGSAndNormalizeColsGm` | `:6449` | 1 | （签名带 `LocalTensor&`，n=256 走 GM 形参） |
| `M1DExactSmallRowMode` | `:6927` | 1 | `tW`(`tw`) |
| `M1DDsecReduce` / `M1DDsecChunk1` / `M1DDsecChunk3` / `M1DDvSubConst` | `:1442/:1399/:1362/:1263` | 26 086 / 2 493 / 11 748 / 7 843 | `tSec`（`gsec` 六平面瓦片） |
| `M1DDlaed1` / `M1DDlaed2` | `:2948/:2705` | 15 / 15 | 递归（把 `gtile/gacc` 往下传） |

**上家那 7 个的真实情况**（`[实测]` 执行次数 + `[读码]` 签名）：

| 上家列的"UB 活跃函数" | n=256 执行次数 | 签名里有 `LocalTensor`？ | n=256 实际的 UB 流量 |
|---|---|---|---|
| `M1DDsteqr` | 16 | **否**（`:789`，只有 `TfCtx`+偏移） | **0**（走 `TfCtx.gm`，`:461-463`） |
| `M1DDlasrZv` | 718 | 否 | 0 |
| `M1DDsecZMirror` | 1 022 | 否 | 0 |
| `dvInit` | 2 044 | 否 | 0 |
| `M1DDlaed4` / `M1DDlaed4Call6` / `M1DDlaed4EvalILess` | 1 022 / 325 / 3 729 | 否 | 0 |
| `M1DDlaed6` | 325 | 否 | 0 |
| `M1DSteqrVecExit`（含 `Pad/Tail/Scratch/On/Init`） | 16 | 否 | 0 |

关键机制（`[读码]`）：`tf_get/tf_set`（`:455-474`）按 `c.ub != nullptr` 二选一访问 UB 或 GM；
n=256 的 GM 路建的是 `TfCtx tGm{nullptr, wsB}`（`:7544`），所以**上面这 8 个函数一个字节 UB 都不碰**，
它们干活的对象是 `wsB` 那片 GM 工作区。上家的名单是"代码可达性"名单，不是"UB 活跃"名单
——这个区分正是它后面所有越界推断跑偏的起点。

---

## §6 判决：'总占用 < 184 KB 所以不报错' 成立吗？

**不成立——但不是因为"越界了没砸到人"，而是因为前提就是错的：这两处根本没有越界。**

| 上家的论点 | 本次判决 | 证据 |
|---|---|---|
| `M1DBacktransformGmVec` 把 `tQ`(256 float) 当 32 768-float scratch | **错**。张量是 `tQb`(32 768 float)，`tQ` 只当 `vectorAcc` | `:7599`↔`:6868` 实参对齐；`tQ` 实测写 1 024 B、`tQb` 实测 131 072 B（=声明） |
| `M1DDlaed3` 的 `bt` 需要 16 384 float 而 `gtile` 只有 256 | **错两处**：需要 32 768（`kcS=128`、`n23≤256`），张量也是 32 768 | `:2530`、`:2535`、`:7207` |
| "总占用仍 < 184 KB 所以不报错" | **结论对，理由错**：真实占用 160 192 B，两处都是精确装下 | `[实测]` 160 192 / 188 416，0 次越界告警 |
| "85 KB / 184 KB 够 WY" | **错**：自由 28 224 B，`b=32` 差 58 816 B | §4.2 |

**"如果这条不成立，具体哪个输入会破坏内存？"——答案是：没有任何输入会破坏，因为不存在越界。**
这是必须如实说的那句"找不到"：我把两处的下标上界、声明大小、实测脏末字节三者对齐到字节，
三者一致；金丝雀在声明末尾之后全部完好；2.25 M 次向量算子没有一次越界告警。
所以**没有可复现的坏输入**，任何"某个输入会崩"的说法都需要先找到第三处越界——我没找到。

**真正该改口的风险（不是输入，是"加东西"）**：

1. `tQb`(131 072 B)/`tQ`(1 024 B)/`tSz`/`tSv`/`tI`/`tw` 在 n=256 上**100% 用满、余量 0 字节**。
   任何 +1 元素的改动立刻越界，且 `tQb` 一越界就砸在 `tSz` 上（相邻）。
2. **§4 的方案只要"并存"就立刻爆**：WY 与现路径并存需要 87 040 B，实有 28 224 B。
3. 上家未覆盖的紧格：**n=200 只剩 6 784 B、n=64 只剩 5 792 B**，而且撞闸门时是
   `:7235` 静默 `return`（不报错、不出结果），比越界更难查。
4. 已实测撤回的两条"必炸"：`:7436` 的 `TfCtx{&tM}`（§3.6，开关一致，实测 0 告警）。

---

## §7 未证明清单（明确没做到的）

1. **多 block 的实测没跑完**：`n=256/200` 的 `blocks=4` 在本地 hostsim 里挂住（shim 的
   `SyncAll` 跨线程不自洽），我 `job_kill` 了。影响可控：`[读码]` `:7286-7290` 保证
   n=256 恒 `nSub=1`（`parOk = n2Ub && …`，而 n=256 的 `n2Ub=false`），所以**单核测量就是 n=256 的真值**；
   n=200 的 4 核并行路径（`M1DN2Solve` 的 `sub/nSub`）**没有实测**，只读了代码。
2. **真机（910B）一支没上**。所有 `[实测]` 都是 PC hostsim + g++。真机的 32 B bank 冲突、
   `TransDataTo5HD` 的裸地址行为、`DataCopyPad` 的非对齐边界，**都没有验证**。
   我能确认的是"在 shim 的语义（`InitBuffer` 字节级、`GetValue/SetValue` 有界、`HsUbRange` 有界）下无越界"。
3. **shim 的 `TransDataTo5HD` 依旧不做边界检查**（`:5128-5144` 的 `GetPhyAddr()` 裸地址列表）。
   n=256 上它不可达（n2Ub 路径专用），但若将来在 n=256 上用，这条会在 shim 里**静默不报**。
4. **`tSec` 的 196 B 尾巴**我只测了"没写到"，没证明"永远写不到"（`secChunk` 的分块序可能依赖输入分布）。
5. **WY 的 UB 记账只是重算**（`2·n·b·4 + b²·4 + 1 024 + A_tile`），没有实现、没有实测；
   `b=8 装得下 25 856 B`、`b=32 需 87 040 B` 都是 `[推导]`。
   我也没有验证 WY 在阶段 1 用 `tQb` 别名时，阶段 2（`bt`/反变换瓦片）是否真的能在 WY 结束后安全回收——
   这取决于 WY 实现里有没有跨阶段残留，只有实现后才知道。
6. **我没有逐条复核上家审计的其余结论**（`W571y_SCALAR_GM_AUDIT.md` 的 GM 标量流量部分与本文无关）。
7. **`:7575` 在真机上的时间代价**没有实测（只有"65 536 次标量 GM 写/矩阵"这个可数事实）。

---

## 附录 A：复现步骤（全部只读 + 本目录可写）

```powershell
cd D:\cann2026\ref\research\w571y_ublayout
# 0) 内核 md5 必须先是 58dcfc508c1def90dc5311b3d8998aef
python -c "import hashlib;print(hashlib.md5(open('var_orig/linalg_eigh.cpp','rb').read()).hexdigest())"
# 1) 锁 3 负向对照
python -c "import ubprobe as U;print(U.selftest_poison())"
# 2) n=256 主测（金丝雀 + 逐块 verbose）
python -c "import ubprobe as U;e,k=U.build('var_orig');A,W,V,err=U.run(e,256,1,0,0,12345,blocks=1,out='.cache/x.bin',env={'HS_UB_CANARY':'1'});print(k);print('\n'.join(l for l in err.splitlines() if 'UBPROBE' in l));print(U.score(A,W,V))"
# 3) :7575 死代码 A/B（var_probe）
python _runprobe2.py
# 4) 函数级活跃表（var_fns）
python _runfns.py
# 5) 开关一致性（var_cfg）
python _runcfg2.py
```

`w571y_ublayout\` 下的探针文件：
`var_orig/`（原样）、`var_probe/`、`var_fns/`、`var_cfg/`、`poison/`、`hostprobe.cpp`、
`kernel_operator.h`（打过宿主侧补丁的 shim 副本）、`ubprobe.py`、以及生成它们的 `_*.py` 脚本。
