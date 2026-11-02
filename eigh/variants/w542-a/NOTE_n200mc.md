# NOTE — n=200 多核并行（W525 / 变体 `w525\n200mc`）

> 全部结论分两类标注：**实测** = 本次在本机跑出来的数（命令见 §8）；**推算** = 由实测数按
> 已标定的成本模型算出来的数（模型来源写在算式旁）。没有第三类。
> 出货形态 = 默认配置（`n = 65..200` 满核 40 + 1 次屏障）；20 块替代形态见 §6.3。

---

## 0. 结论摘要（先说结果，再说过程）

| 项 | 结果 | 性质 |
|---|---|---|
| 编译形态 | 提交包四件套 + 3 个 `CMakeLists.txt` + `README.md`（与 `w517\pkg-small` 同构） | — |
| 本地 12/12 | **12/12 PASS**（n=15/16/50/64/200/256 × uplo 成对，blocks=40 与 blocks=1 各跑一遍都是 12/12） | 实测 |
| 与底座逐位对拍 | n=200/batch=2，blocks=1（串行）vs blocks=20 vs blocks=40：**W/V 各 0/80000 个 float 不同**（uplo=0、uplo=1 都测） | 实测 |
| 核间屏障 | 全 kernel 每个核**恰好 1 次** `SyncAll`；n=256 / n=50 等其它形状 **0 次**（`[HOSTSIM] mc sync: blocks=40 syncall=1` / `syncall=0`） | 实测 |
| n=200 加速比 | **1.87×**（工具内 est 复合指标，按每个核一份算：串行 1 937 242 → 多核 1 035 491） | 实测指令计数 |
| n=200 耗时 | 14 922 µs → **≈ 8.0 ms（est 口径）/ ≈ 9.1 ms（含 +1 142 µs launch 税）** | 推算 |
| 是否达到 2.8–5.0 ms 目标 | **没有达到**，原因见 §9（这条必须让下游知道，别按 2.8 ms 排期） | 实测+推算 |

**一句话**：多核通路本身已经打通并且**逐位无损**，但 n=200 的耗时天花板不在"并行度"上，
而在"QL 旋转序列是串行的 + 三对角化 24.3% 串行 + 后处理为了逐位相同被复制到每个核"，
这三条把加速比锁在 ~1.9×（详见 §9）。

---

## 1. 改了哪些地方（file:line 逐个）

### 1.1 `op_kernel/linalg_eigh.cpp`

| # | 位置 | 改动 |
|---|---|---|
| K1 | `op_kernel/linalg_eigh.cpp:3289-3303` | `EighParSync()` 从空函数体改成 `AscendC::SyncAll()`，并写清 P1–P4 与两条使用纪律（§2） |
| K2 | `:8127-8136` | `KERNEL_TASK_TYPE(1/2, …)` 由 `KERNEL_TYPE_MIX_AIC_1_2` → **`KERNEL_TYPE_MIX_AIV_1_0`**（★P4★） |
| K3 | `:8282-8290` | `parOk`：`#if defined(EIGH_N200_BLOCKDIM20)` ⇒ 恒 false；否则 = **只对 n2Ub 路径开放**的安全谓词（§5.1） |
| K4 | `:8291-8310` | 由 `parOk` 派生 `nSub/sub/batchStart/batchStride`，并算出段 6 的列段 `parPost0/parPostW`（§5.3） |
| K5 | `:4603-4612` | `M1DN2Solve()` 形参追加 `__gm__ float* gmZs`、`sub`、`nSub`、`p0in`、`pwein`（后四个有默认值，老调用点不动） |
| K6 | `:4637-4661` | 列切几何 `cw/c0/we` + 闸门 `parQ/parNb`（§3.1） |
| K7 | `:4756-4858` | **QL 按分量段并行**：本核只建 `(n × we)` 零阵+单位阵、用同一 `(s,c)` 序列重放、publish 到 `gmZs`、`EighParSync()`、整块读回（§3.2） |
| K8 | `:4984` | 串行段 3 的 `else` 收尾（`}   // [W525] end of serial phase 3`） |
| K9 | `:5040-5086` | **段 6 回代按列段并行**（`pwe` 列，`Sm[T1]` 作暂存），串行版落进 `else` |
| K10 | `:8493-8536` | n2Ub 调用点：`gmZs = wsB + n*n`、传 `sub/nSub/parPost0/parPostW`、符号规范与 V 写出改成“只做本核列段”（`Q[parPost0]` + 双向跨距） |
| K11 | `:8636-8641` | 尾部屏障改成 `if (parOk && !n2Ub)`（n2Ub 的屏障已在 `M1DN2Solve` 内，这里只留 GM 路的未来挂点） |

### 1.2 `op_host/linalg_eigh.cpp`

| # | 位置 | 改动 |
|---|---|---|
| H1 | `op_host/linalg_eigh.cpp:62-68` | `kind = (n > 200) ? 1 : 0` → **`kind = (n > 64) ? 1 : 0`**（n=200 与 n=256 同组；n ≤ 64 仍 key 0 / AIV_ONLY） |
| H2 | `op_host/linalg_eigh.cpp:71-90` | `SetBlockDim(num_cores_aiv/2)` → `parWide ? num_cores_aiv : num_cores_aiv/2`，且 `parWide` 时 `context->SetScheduleMode(1)`（★P1/P2★） |
| H3 | `CMakeLists.txt:12-22` | 新增 `option(EIGH_N200_BLOCKDIM20 …)`（默认 OFF）+ `add_compile_definitions` |
| H4 | `README.md` | 补默认形态/替代形态两条构建命令 |

**没有动的东西（重要）**：`op_kernel/linalg_eigh_tiling.h`（一个字节都没改，§4 说明为什么不需要改）、
`op_kernel/tiling_key_linalg_eigh.h`（`ASCENDC_TPL_*` 声明原样保留）、以及所有小 n（15/16/50/64）路径、
`M1DExactSmallRowMode`、`w496b` 的 Rayleigh/`vty` 归约顺序、GM 路（n=256）的全部代码。

包里另有一个 `op_host/linalg_eigh.cpp.orig`（底座原始 host 文件，从 `w517\impl_kind2` 拷贝时带过来的），
只作对照用：`op_host/CMakeLists.txt:1` 是 `file(GLOB host_src ./*.cpp)`，`.orig` **不会**进编译。

---

## 2. `EighParSync()` 的实现与理由

```cpp
__aicore__ inline void EighParSync() {
    AscendC::SyncAll();
}                                     // op_kernel/linalg_eigh.cpp:3301
```

**为什么是零参 `SyncAll()`**：这是真机上唯一有 PASS 证据的配方 ——
提交 `6ae48bdc`（变体 `w503-canary4-syncall`）在同一套 12 格上用裸 `AscendC::SyncAll()`
拿到 12/12。三参形式 `SyncAll<true>(gm, ub, 40)` 是备用方案（要在 `workspace_+16MB` 手工圈 2 KB），
本地没有它需要的证据，所以不用。

**四条硬前置与本文档的落点（哪一行满足哪一条）**：

| 前置 | 含义 | 由哪一行满足 |
|---|---|---|
| **P1** | `SetBlockDim == GetCoreNumAiv()`（满核 launch；子集 launch 会**永久挂死**） | `op_host/linalg_eigh.cpp:86-87`（`parWide ? num_cores_aiv : num_cores_aiv/2`） |
| **P2** | `context->SetScheduleMode(1)`（batch 调度，核同时在位） | `op_host/linalg_eigh.cpp:88-90` |
| **P3** | 系统 workspace ≥ 16 MB | `op_host/linalg_eigh.cpp:95-98`：`needGmWs = (n > 64 && n <= 256)` ⇒ n=200 拿 `2×16 MB + 2×2.004 MB = 36.01 MB`（本来就有，本次未动） |
| **P4** | `KERNEL_TASK_TYPE(<key>, KERNEL_TYPE_MIX_AIV_1_0)` | `op_kernel/linalg_eigh.cpp:8134-8135`（key 1 和 key 2 两条都声明，见下） |

**为什么 key 1 和 key 2 两条都要写**：`tiling_key_linalg_eigh.h` 里 `EIGH_KIND` 只声明了域
`{0,1}`，但整数打包顺序在框架侧未定 —— `DT_A + 2*KIND` 与 `KIND + 2*DT_A` 在
`f32 + KIND=1` 上分别落到 **2** 和 **1**。两种顺序都覆盖，且 `KIND` 在 kernel 里不参与任何计算
（`:8137` `(void)EIGH_KIND;`），所以多声明一条只是语法冗余，不改语义。

**两条使用纪律（本文档逐条遵守）**：
1. **每核调用次数必须完全一致**。所有调用点都在 `nSub > 1` 之下，而 `nSub` 由 launch 形状决定、
   全核同值；`M1DN2Solve` 里每个 b 只有 1 次 ⇒ **每核恰好 1 次**。实测自检：
   `[HOSTSIM] mc sync: blocks=40 syncall=1`（shim 会在“各核屏障次数不等”时报死锁前提自检，
   未触发）；n=256 / n=50 = `syncall=0`。
2. **只能放在 MIX 任务形态上**。key 0（n ≤ 64）是 `KERNEL_TYPE_AIV_ONLY`，永远不调；
   `parOk` 里 `n2Ub` 是必要条件，而 `n2Ub` 只在 n = 72..200 成立，天然排除小 n。

---

## 3. 算法：只切“尾随宽度”，行是时间轴

### 3.1 为什么只能按列（分量）切

QL 带位移的追赶对特征向量矩阵 `A`（行 = 特征向量、列 = 分量，长度 `np`）做
`row_i ← c·row_i − s·row_{i−1}`、`row_{i−1} ← c·row_{i−1} + s·row_i`，其中 `(s,c,p,g)`
逐拍递推。所以：

* **列（分量）下标 c 之间零耦合** ⇒ 可以按 c 切；每核拿 `we` 列，长度 `n → we`；
* **行下标 i 是串行时间轴**（`(s,c)` 由上一拍决定）⇒ 切不了。

几何（`op_kernel/linalg_eigh.cpp:4637-4661`）：

```
cw = round8(ceil(n / nSub))        c0 = sub · cw        we = min(cw, n − c0)（c0 ≥ n 时 0）
parQ  = nSub > 1 && 0 ≤ sub < nSub && pad == n
parNb = parQ && (n+2)·we ≤ n·pad && qlVecRot && qlVecL      ← 真正决定走并行分支的闸门
```

`(n+2)·we` 是 `Qt` 的占用：矩阵 `n·we` + 两行轮换暂存 `2·we`，全部寄生在 `Q` 这块 tile 里
（UB 已经没有余量：n=200 只剩 6 784 B/188 416 B）。

n=200、blocks=40、batch=2 ⇒ `nSub = 20`、`cw = 16`、核 `sub = 0..12` 有活（`we = 16`），
`sub = 13..19` 的 `we = 0`（它们照样进屏障，因为屏障是无条件的）。

### 3.2 交接：一次 publish + 一次屏障 + 一次整块读回

1. 每核 flush 自己的 `(n × we)` 段，**按列**写进共享 GM 区
   `gmZs = wsB + n*n`（`:4845`）：`DataCopyExtParams cpZ(n, we*4, 0, (n−we)*4, 0)` ——
   GM 侧行跨距 `(n−we)*4` 字节、UB 侧行跨距恰好 `we` ⇒ `srcStride = 0`（一条多块搬运，`n` 块）。
2. `EighParSync();`（`:4849`，全 kernel 唯一一次）。
3. 每核把整块 `n × n` 读回自己的 `A`（`:4855`，一条连续 160 KB，40 核共 ≈ 27 MB）。

### 3.3 为什么**逐位相同**（不是“数值等价”）

| 阶段 | 做法 | 逐位性论证 |
|---|---|---|
| 段 3 QL | 每核用**同一份**(`DO`,`EO`) 重放**同一串** `(s,c,p,g)`，只是向量长度 `np → we` | 每个元素的算式与操作数顺序完全一致（`Muls(·,c)` 然后 `Axpy(·,±s)`，**顺序不可交换** —— w496b 就是换序后真机 tc12 掉到 0.999825）。QPU 是逐元素运算，长度不改变每个元素的结果 |
| 段 3b/4/5 | **完全冗余**（每核都做整幅） | 输入（读回的 `Z`）逐位相同、代码相同 ⇒ 输出逐位相同；冗余只花时间不花精度 |
| 段 6 回代 | 按列段 `[p0, p0+pwe)` 切（`:5040-5086`） | 回代 `V = H_0…H_{n−3} Z` **对每列独立**，`k/rr` 遍历顺序与串行版逐个一致 |
| 符号规范 | 只做本核列段（`:8508`） | 规则逐列独立（找 |x| 最大的行、负则整列取反） |
| V 写出 | 只写本核列段（`:8531`） | 逐列覆盖、互不相交 |
| W 写出 | 只有 `sub == 0` 写（`:8499`） | 每 b 只有一个 core 是 `sub == 0` |

`parOk == false`（n ≤ 64、n=256、或 20 块形态）时 `nSub = 1`、`parPost0 = 0`、`parPostW = n`，
所有新代码退化成原来的整幅写法（`cpV` 的跨距都是 0），**一个字节都不变**。

### 3.4 踩过的坑（留档，别再踩）

* **UB 侧跨距单位是 32 B，GM 侧才是字节**。`DataPatchPad` 在 shim 里算的是
  `dst + i*(blockLen + dstStride)`（GM，字节）与 `src + i*(blockLen + srcStride*32)`（UB，32 B 单位，
  `tools/hostsim/kernel_operator.h:1064-1066`）。第一版把 UB 侧也按字节给，症状是
  “λ 全对、V 列范数全是 1、但 96 列错位” —— λ 对是因为 W 由 `sub == 0` 写、而错的正好是别的核的列段。
* **列偏移要两侧都给**：`DataCopyPad(gV[parPost0], Q[parPost0], cpV)` —— 只给目标侧会把
  第 0 列搬到第 `parPost0` 列（症状：坏列恰好是本核列段、列范数仍为 1）。
* 本路径 `n % 8 == 0` 是免费的（`n2Ub` 的前置就是 `M1DSmPad(n) == n`），所以
  `(n − pwe)/8` 恒为整数、所有列段/行跨距都 8 对齐 —— 不需要额外 pad。

---

## 4. `redGm` 容量逐字节账（结论：**不用改 tiling 头**）

本次真正的 GM 需求只有两段，都在 `wsB` 这一片里：

```
wsB[0 … n·n)           反光镜 spill（段 2b 写入、段 6 读回，w474 就有）
wsB[n·n … 2·n·n)       列交换区 gmZs（本次新增，:8495）
```

一片的容量（`op_kernel/linalg_eigh_tiling.h:26-28`，n=200）：

```
EighGmTfSlots(n)  = 6n² + 12n + 128 + ((50 < n ≤ 128) ? n²+2(n+2) : 0)
                  = 6·40000 + 2400 + 128 + 0 = 242 528 float
EighGmSliceFloats = ((2·TfSlots(n) + n² + 127 + 256) / 128) · 128
                  = ((485 056 + 40 000 + 383)/128)·128 = 4104·128 = 525 312 float = 2 101 248 B ≈ 2.004 MB
```

逐段核对（单位 float）：

```
反光镜 spill  需要 [0, 40 000)
gmZs          需要 [40 000, 80 000)
片内实有            525 312            ⇒ 富余 445 312 float（≈ 1.70 MB）
```

更一般地，把 `X = 2·TfSlots(n) + n²` 后片容量是 `((X+383)/128)·128 ≥ X + 256`，而本次只用到
`2n² ≤ X`（因为 `TfSlots ≥ n²`），所以**对任何满足 `n2Ub`（n ≤ 200、n % 8 == 0）的 n 都够**，
`EIGH_GM_RED_FLOATS = 256` 那套冗余区一动没动。⇒ `op_kernel/linalg_eigh_tiling.h` 零改动。

另外 host 侧 workspace 申请量（`op_host/linalg_eigh.cpp:95-98`）照旧是
`2×16 MB + min(batch, 40)×2.004 MB`，n=200/batch=2 ⇒ **36.01 MB**，同时满足 P3（≥16 MB）与两片切片不重叠
（`b % blkNum` 选片、b ∈ {0,1} ⇒ 片 0/1，互不覆盖；同一片内的 20 个核只写**互不相交的列段**）。

---

## 5. `nSub` 的论证

### 5.1 `nSub` 只对 `n2Ub` 路径开放，谓词是安全的

```cpp
const bool parOk = n2Ub && (batch >= 1) && (blkNum >= batch) &&
                   ((blkNum % batch) == 0) && ((blkNum / batch) >= 2);   // :8287-8288
```

* `n2Ub`（n = 72..200 且 n % 8 == 0）—— 见 §5.2 为什么必须排除 n=256；
* `blkNum >= batch` 与 `blkNum % batch == 0`：否则 `sub = blkIdx/batch` 会越过自己列区间上界
  （反例：blkNum=20 / batch=3 ⇒ `nSub=6` 但 `sub` 能到 6），或 `batch > blkNum` 时除零；
* `nSub >= 2`：`nSub == 1` 开并行纯亏（多付屏障）。

### 5.2 为什么 n=256（GM 路）**必须**留串行

1. GM 路自带的并行脚手架 `M1DTridiagPar`（`:7064/7091/7099/7109/7124`）是 **5 屏障/每个 k** 的形式，
   n=256 ⇒ 254 个 k ⇒ **1270 次屏障**，按真机 23–92 µs/次 ⇒ **29–117 ms** 净亏；
2. 59% 的 D&C 段 `M1DScaleAndDlaed0` 在 `if (sub == 0)` 之下**根本没并行**（`:7799`），
   并行化只剩 41% 的部分，Amdahl 上限 < 1.6×，抵不过上面的屏障税；
3. n=256 的 kind 从 `MIX_AIC_1_2` 变 `MIX_AIV_1_0` 只影响任务元数据（它在 AIC 上第一句就 `return`），
   实测 12 格里 tc3/tc9 仍 PASS ⇒ 这条切换本身无副作用（真正让 n=256 受益要等路线 C 的 cube）。

### 5.3 两个宽度参数分开算

* **QL 分量段** `cw = round8(ceil(n/nSub))` ⇒ blocks=40/batch=2 时 `cw = 16`（13 核有活）。
  取 `nSub = blkNum/batch` 而不是别的，是因为只有这样才能让"核数 ≥ 段数"、每核只追一遍，
  且 `we ≤ 64` 让向量一次 rep 就够（QL 的 `Muls/Axpy` 长度从 200 → 16 ⇒ 4 rep 变 1 rep）。
* **段 6 列段** `ps = min(nSub, ceil(n/64))`、`pw = round8(ceil(n/ps))`（`:8299-8305`）。
  为什么与 QL 不同宽：段 6 每条 `Axpy` 的长度就是段宽，`ceil(n/64) = 4` 段（`pwe = 56,56,56,32`）
  已经够让长度 ≤ 64（1 rep）；再细分只会增加"每核仍要重复读 12 行反光镜"的空转，
  而且本来就只有 `ps` 个核真写 V。
* blocks=20（20 块形态）⇒ `nSub = 10`、`cw = 24`（9 核有活）、`ps = 4`、`pw = 56`；
  est 口径 1.59× —— **比 40 块差**，所以 40 块是默认。

---

## 6. 验证（全部实测）

### 6.1 12/12（blocks=40，即出货形态的 launch 形状）

```
 tc    n  bt uplo |  pr_raw  pr_sign    lam_err      orth     recon fin | 判定
  1   16   1    0 |  0.1914  1.00000   5.37e-07  2.68e-06  8.46e-07 yes | PASS
  2   64   1    1 |  0.4905  1.00000   9.16e-07  1.00e-05  1.76e-06 yes | PASS
  3  256   4    0 |  0.4982  1.00000   2.80e-06  2.25e-05  1.60e-06 yes | PASS
  4   15   1    0 |  0.5333  1.00000   3.38e-07  2.12e-06  7.09e-07 yes | PASS
  5   50   3    0 |  0.4872  1.00000   1.17e-06  7.50e-06  1.49e-06 yes | PASS
  6  200   2    1 |  0.5703  1.00000   1.00e-06  2.88e-05  2.70e-06 yes | PASS
  7   16   1    1 |  0.1914  1.00000   5.37e-07  2.68e-06  8.46e-07 yes | PASS
  8   64   1    0 |  0.4905  1.00000   9.16e-07  1.00e-05  1.76e-06 yes | PASS
  9  256   4    1 |  0.4982  1.00000   2.80e-06  2.25e-05  1.60e-06 yes | PASS
 10   15   1    1 |  0.5333  1.00000   3.38e-07  2.12e-06  7.09e-07 yes | PASS
 11   50   3    1 |  0.4872  1.00000   1.17e-06  7.50e-06  1.49e-06 yes | PASS
 12  200   2    0 |  0.5703  1.00000   1.00e-06  2.88e-05  2.70e-06 yes | PASS
合计: 题面判据 12/12 PASS ；平台代理(逐元素带符号) 0/12 PASS
```

逐格 λ 相对误差 / `‖ΔP‖_F`：见上表 `lam_err` 与 `orth` 两列（`orth = ‖QᵀQ−I‖_F`）。
**这 12 行与底座 `work\w517\impl_kind2` 的 12 行逐位相同**（`work\w525\base_suite.txt` 是底座那份
的成绩单，两表每一个数字都一致）—— 也就是说 n=200 换了并行实现，其它 10 格连末位都没动。

### 6.2 逐位对拍（比 12/12 更硬的证据）

```
n=200 batch=2 uplo=1 blocks=1   参考（串行）
n=200 batch=2 uplo=1 blocks=20  W 逐位相同=True  V 逐位相同=True  不同元素=0/80000
n=200 batch=2 uplo=1 blocks=40  W 逐位相同=True  V 逐位相同=True  不同元素=0/80000
n=200 batch=2 uplo=0 blocks=20  W 逐位相同=True  V 逐位相同=True  不同元素=0/80000
n=200 batch=2 uplo=0 blocks=40  W 逐位相同=True  V 逐位相同=True  不同元素=0/80000
```

### 6.3 20 块替代形态（`-DEIGH_N200_BLOCKDIM20=ON`）

* 编译 + 运行通过：`syncall=0`（该宏强制 `parOk=false`），W/V 与串行**逐位相同**（实测）；
* 直接让它"20 块 + 开屏障"在 hostsim 里也是逐位正确的（§6.2 的 blocks=20 行），
  但**真机上 20 ≠ `GetCoreNumAiv()` 违反 P1 ⇒ `SyncAll()` 永久挂死**，
  所以出货形态里这个宏必须连带关掉屏障。20 块的 est 口径只有 1.59×（还不如 40 块的 1.87×），
  它的价值只是"对照测量"，不是候选配置。

### 6.4 `SyncAll` 在本地 shim 里是**真实实现**

不需要替代验证：`tools/hostsim/kernel_operator.h` 的 `SyncAll()` 是 sense-reversing `McBarrier`
（真 pthread 屏障 + mutex/cv），`blocks > 1` 时每个模拟核一个 `std::thread`。
`EIGH_MC_VERBOSE=1` 会打每核的 `syncs=`/`ub=`，host_main 结尾还会做
“所有核屏障次数必须相同”的死锁前提自检 —— 本次三种 blocks 全部通过自检。

---

## 7. 耗时与得分量化

### 7.1 直接实测：工具内指令计数（`EIGH_PHASE_STATS=1`）

口径：`est = 2·vecOps + vecElems/64 + ubget + ubset + gmget + gmset`（shim 自带的复合指标，
`tools/hostsim/host_main.cpp:243-245`）。n=200/batch=2/uplo=1，矩阵同 seed：

| blocks | vecOps | vecElems | ubget | ubset | est 合计 | 每核 est | 相对串行 |
|---|---|---|---|---|---|---|---|
| 1（串行） | 499 833 | 99 234 412 | 1 055 580 | 268 701 | 3 874 484（2 个 b） | 1 937 242 / b | 1.00× |
| 20 | 4 228 603 | 324 191 120 | 8 709 018 | 2 188 669 | 24 420 379 | **1 221 019** | **1.59×** |
| 40 | 6 678 067 | 573 098 840 | 15 498 422 | 3 610 433 | 41 419 658 | **1 035 491** | **1.87×** |

读法：合计是**所有核相加**（所以看着变大 —— 冗余部分是故意的），真正决定墙钟的是"每核一份"。
每个核的四个分量（40 块）：vecOps 166 952、vecElems 14 327 471、ubget 387 461、ubset 90 261；
串行每 b：249 917 / 49 617 206 / 527 790 / 134 351。可以看出：
* **向量元素量降到 1/3.5**（宽度 200 → 16，rep 4 → 1，这部分赚到了）；
* **向量指令条数几乎没降**（0.67×，因为旋转拍数不变，只是每条变短）；
* **标量 UB 访问只降到 1/1.36**（`(s,c,p,g)` 递推是串行的，每个核都得自己算一遍）。

### 7.2 由 7.1 推算的耗时

串行实测 14 922 µs（底座 n=200/batch=2，`w517` 报告）本身已含 launch 开销，而多核形态要额外付
`+1 142 µs`（`w503-canary4` 实测：blockDim 40 + `MIX_AIV_1_0` 的任务税，n=200 那一格）：

```
工作量的墙钟差 = 14 922 µs / 1.87 = 7 979 µs
候选总耗时     = 7 979 + 1 142 ≈ 9 121 µs ≈ 9.1 ms   （保守：税照原样加）
乐观上界       = 14 922 µs / 2.32 = 6 432 µs ≈ 6.4 ms
                 （Amdahl：三对角化 24.3% 完全串行，其余 75.7% 按“段宽 ≤ 64 ⇒ 1 rep”4× 拆分）
```

⇒ **n=200 落在 6.4–9.1 ms（推算，中心值 ≈ 8.0 ms），加速 1.6–2.3×，不是 2.8–5.0 ms。**

### 7.3 得分量化（推算）

沿用 `w503` 报告标定的映射（n=200 网格分 0.440 @ 14 922 µs，0.86 折叠；4× ⇒ 网格 1.759 ⇒ 榜面 +2.27）：

```
网格分 ∝ 加速比（该映射下恰好线性）：
  1.87× ⇒ 网格 0.440 × 1.87 = 0.82   ⇒ 榜面 +0.65 ⇒ 25.79 → ≈ 26.4
  1.64×（含税）⇒ 网格 0.72           ⇒ 榜面 +0.48 ⇒ 25.79 → ≈ 26.3
  4.00×（原目标）⇒ 网格 1.76         ⇒ 榜面 +2.27 ⇒ 25.79 → 28.06
```

即：**本次并行把 n=200 从 0.440 抬到 ≈ 0.72–0.82 网格分（+0.5~0.7 榜面），离 #3（`awaw_a` 28.94）还很远**。

---

## 8. 怎么复现（本机命令，全部实测过）

```powershell
# 12/12（出货形态的核数）
py -3 tools\hostsim\run.py --variant D:/cann2026/work/w525/n200mc --blocks 40 --suite
# 12/12（串行，与底座对照）
py -3 tools\hostsim\run.py --variant D:/cann2026/work/w525/n200mc --suite
# 逐位对拍（串行 vs 20 块 vs 40 块，uplo 0/1 各一遍）
py -3 work\w525\cmp_bits.py
# 指令计数 / 每核 est
$env:EIGH_PHASE_STATS="1"; py -3 work\w525\ph_stats.py 200 2 1
# 坏列定位（多核调试用，坏列下标逐个打出来）
py -3 work\w525\dbg_cols.py 200 2 40 1
```

`--variant` 必须给绝对路径或正斜杠相对路径（`run.py` 会把路径原样写进 `#include`）。

---

## 9. 为什么没达到 2.8–5.0 ms（诚实结论 + 后续路线）

底座 n=200/batch=2 的 14 922 µs 里，**结构性的串行部分**是：

| 段 | 占比 | 能不能按宽度切 | 本次处理 |
|---|---|---|---|
| QL 迭代 8 593.9 µs | 59.0% | **一半能**：向量部分能切（宽度），但 `(s,c,p,g)` 标量递推**每核都得重放** | 切了宽度（200→16），标量部分原样 |
| 三对角化 3 536.1 µs | 24.3% | **不能**：Householder 逐 k 串行（切它要每 k 一次屏障，254 次 ⇒ +10~23 ms） | 未动 |
| V=Q·Z 回代 2 324.2 µs | 16.0% | 能（列之间独立） | 切了（4 段） |
| sort 33.6 + helpers 84.1 | 0.9% | sort 本身 33.6 µs，可忽略 | 冗余复制 |

三条锁死加速比的原因：
1. **QL 的标量递推是复制品**：est 里 `ubget+ubset`（标量 UB 访问）占串行 34.2%，多核后只降到 1/1.36
   —— 因为每核必须自己把同一串 `(s,c,p,g)` 走一遍（想广播就得每拍一次屏障）。
2. **三对角化 24.3% 完全串行**，且并行化它的代价（254 次屏障）比收益还大；
3. **为保逐位相同，段 3b/4/5 每核都做整幅**（时间 ×核数，但不影响墙钟的只是理论上的；实际上
   这一段已经进了每核的 est）。

⇒ 沿这条路线（按列切 QL + 列切回代）的**硬天花板 ≈ 2.3×**（Amdahl，三对角化串行 + QL 标量复制）。
**要到 2.8 ms（≈5.3×）必须换算法层面**，本轮的证据指向三条：
* 把 QL 换成 **divide & conquer / 分块 QR**，让旋转序列本身可并行（这才动得了那 34% 的标量）；
* 三对角化改成 **核间按列切 Householder + 累积反射镜**（每 k 一次屏障不可接受 ⇒ 要 block 化，
  例如一次处理 8 个 k、用 panel 化把屏障摊薄到 1/8）；
* 把 `+1 142 µs` 的宽 launch 税摊薄 —— 或者接受它，因为它已经只占目标耗时的 1/3。

这三条都不是"再调一个参数"能到的量级，**所以请不要按 2.8–5.0 ms 给下游排期**；
按本次实现，n=200 的现实区间是 6.4–9.1 ms（推算中心 8.0 ms，1.6–2.3×）。
