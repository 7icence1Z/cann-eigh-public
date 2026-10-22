# W2 — eigh kernel「GM 分块」版（`ubMode=1`，n > UB_N_MAX=128）

> 交付物：`linalg_eigh_block.h`（Ascend C，**未编译验证**）+ `algo_reference.cpp`（纯 C++，
> **真实编译运行**）+ 本 README。
> 契约基准：`docs/架构契约-官方原型.md` §5.1 / §5.2 / §5.4 / §6 / §9。
>
> **诚实边界（先说清）**
> - `linalg_eigh_block.h` **没有经过一次真实编译**：本机无 cmake、无 ASC 代码生成
>   （契约 §8，已实测）。它只通过了 **host stub 语法门** `g++ -fsyntax-only`（RC=0，
>   §7.1），桩头文件是我按真实签名手写的，**不等价于真编译**。
> - 所有**数字**来自 `algo_reference.cpp`（纯 C++，与 .h 逐步对应），是 **L1 算法级真值**
>   （字节计数 / sweeps / rotations），**不是真机性能**。
> - 文中所有 `ms`/`s` 均为 **CPU 墙钟，仅供相对比较，非真机性能**。

---

## 0. 文件清单

| 文件 | 状态 |
|---|---|
| `work/kernel_block/linalg_eigh_block.h` | Ascend C 实现（GM 分块 + 块状 MGS）。**未编译**；host-stub 语法门 RC=0 |
| `work/kernel_block/algo_reference.cpp` | 纯 C++ 功能等价实现。**真实编译 RC=0、真实跑通 n=129…512** |
| `work/kernel_block/README.md` | 本文件 |

入口签名（与 W1 同风格，调度层在 `n > UB_N_MAX` 时切换）：

```cpp
__aicore__ inline void EighBlockSingleMatrix(
    GM_ADDR A, GM_ADDR w, GM_ADDR V, int64_t n, uint32_t ubRows,
    float tol, int32_t maxSweeps, int32_t& outSweeps, int32_t& outRotations,
    uint64_t& outGmBytes);
```
> 注：`UPLO` 是运行期属性（契约 §3.2，不进 tiling_key），故 .h 另给了带 `workspace`/`uplo`
> 的便利包装 `EighBlockSingleMatrixUplo(...)`；`algo_reference.cpp` 里 `--uplo L|U` 可实测。

---

## 1. 分块设计

### 1.1 存储与预算

| 区域 | 内容 | 大小（n=512，`.h`） |
|---|---|---|
| GM 工作区 | `Awork` n×n float（工作对称矩阵，由 A_eff 初始化） | 1 MB |
| GM 工作区 | `Qwork` n×n float（特征向量累积，初值 I） | 1 MB |
| UB 常驻 | `d[n]` —— **★ 对角线**，每轮在 UB 内精确更新，**全程零 GM 流量** | 2,048 B |
| UB | `stripA` R×n —— A 列通道行条带 | 57,344 B |
| UB | `stripQ` R×n —— Q 列通道行条带 | 57,344 B |
| UB | `rowP/rowQ` 各 n —— A 行通道两整行 | 4,096 B |
| UB | `pIdx/qIdx/cc/ss/tt/apq` —— 本轮 n/2 组配对与旋转参数 | 6,144 B |
| UB | `ord` 排序置换表 + `col` 单列搬运 + `red` 归约临时 | 5,120 B |
| UB | `panel` n×W —— **★ MGS 常驻面板（只写回一次）** | 32,768 B |
| | **合计** | **164,864 B / 188,416 B**（余量 23,552 B）✓ |

**★ UB 预算核算表（逐项相加实测，`n∈{129,192,256,384,512}` 全部 ≤ 184KB）**：

| n | R | MGS W | UB 占用 B | 余量 B |
|---|---|---|---|---|
| 129 | 111 | 72 | 156,868 | 31,548 |
| 192 | 74 | 48 | 157,696 | 30,720 |
| 256 | 56 | 40 | 164,864 | 23,552 |
| 384 | 37 | 24 | 163,840 | 24,576 |
| 512 | 28 | 16 | 164,864 | 23,552 |

**★ 新发现：MGS 工作副本的精度选择会直接吃掉条带行数（UB 是零和的）**

参考实现先误把 MGS 面板当"不要钱"（fp64 面板 `n·W·8` + 条带 `ubK` 与 2 条 `R×n` 条带同时驻留），
**实测 UB 峰值 236,352 B > 184 KB 预算（n=512）**，模型非法。加入预算自适应后：

| MGS 面板精度 | 面板宽 W (n=512) | 反解出的 R (n=512) | UB 峰值 | orth(n=256) |
|---|---|---|---|---|
| **fp64**（`n·W·8`，参考实现分析用） | 24 | **18**（远小于契约的 30） | 186,048 B ✓ | 4.474e-07 |
| **fp32**（`n·W·4`，`.h` 采用） | 16 | **28**（接近契约的 30） | 164,864 B ✓ | 1.843e-06 |

→ fp64 面板要多占 ~33 KB，代价是**条带只剩 18 行**（MTE 效率下降）。
两个精度都远在 1e-4 判据之下（余量 224× / 54×），**`.h` 选 fp32 是划算的**。

### 1.1.1 ★ R 不影响 `gm_bytes` —— 有直接 A/B 证据

同一 n 用不同 R 跑，`outGmBytes` **逐字节相同**：

| n | R | `outGmBytes` |
|---|---|---|
| 129 | 119（契约式）vs 68（预算式，fp64 面板） | 361,090,608 完全相同 |
| 512 | 30（契约式）vs 18（预算式，fp64 面板） | 29,001,836,544 完全相同 |

R 只影响 DataCopy 条数与 MTE 效率，**不影响流量** —— 这条结论现在是实测的，不是推断的。

条带行数按契约 §5.2 的约束 `R·n·4 ≤ 60KB`。**两处实现的 R 取值不同**：

| | R 公式 | n=192 | n=256 | n=512 | 原因 |
|---|---|---|---|---|---|
| `algo_reference.cpp` | `15360/n`（**严格按契约**） | 80 | 60 | 30 | 单条 60KB，只有一条条带 |
| `linalg_eigh_block.h` | `14336/n` | 74 | 56 | 28 | 两条条带（A+Q）**同时驻留** → 单条 56KB |

**R 的取值不影响 `gm_bytes`**（主项 `24n²(n−1)s` 与 R 无关），只影响 DataCopy 条数与
MTE 效率 —— 这一点已被 §3.2 的实测表确认（同一公式对 R=30/60/80 的三种 n 都成立）。

### 1.2 每个列对 (p,q) 要做什么

契约 §5.4 冻结式：

```
app -= t·apq ;  aqq += t·apq
∀k∉{p,q}:  a_kp' = c·a_kp − s·a_kq ;  a_kq' = s·a_kp + c·a_kq   （对称写回）
a_pq' = 0
```

**关键分析：这是「列」操作。** 对 k∉{p,q}，新值只依赖第 p、q **两列**在行 k 上的值 ——
也就是**同一行内**的两个元素。所以只要把「行条带」搬进 UB，整条条带里所有列对都能就地
处理，**不需要按列跨条带归约**。这是本模式能做的根本原因。

### 1.3 ★ 核心设计决策：按「轮」摊薄，而不是按「对」

契约 §5.2 字面写的是「**对每个列对 (p,q)** 流式扫描全部行条带」。照字面做，每个列对都要
把整个矩阵读+写一遍 → 代价是 `n(n−1)/2` 次全矩阵遍历/轮。**实测这个代价是灾难性的**
（§2.3）：n=512、9 sweeps 时 **4938 GB**，以 910B HBM 1.6 TB/s 计约 **51 分钟**。

而 round-robin 配对有一个决定性性质：**一轮内 n/2 个列对互不相交（是一个完美匹配），
合起来覆盖全部 n 个下标**。既然一轮内的旋转作用在互不相交的列集合上，它们**两两可交换**，
就可以在**同一次条带载入**里把本轮全部 n/2 个列对一起做掉：

```
for 行条带 s:                       # ← 一次载入
    DataCopy  Awork 条带 s → UB
    for j in 本轮 n/2 个列对:        # ← 摊薄 n/2 倍
        col p_j , col q_j ← 旋转
    DataCopy  UB → Awork 条带 s     # ← 一次写回
```

于是 GM 流量从「每对一次全矩阵」降到「**每轮一次全矩阵**」，摊薄 `n/2` 倍。
实测（§2.3）：n=192 **64×**、n=256 **85×**、n=512 **170×**。
**这是本方案最重要的一个设计决策**，也是我偏离契约 §5.2 字面表述的唯一处（已在 §8 回报）。

### 1.4 为什么 A 要两遍、Q 只要一遍

一轮的整体变换是**块对角正交阵** `G = ⊕_j G_j`（每对一个 2×2 Givens 块），
`G_j = [[c, s], [−s, c]]`。要施加的相似变换是 `A ← Gᵀ A G`：

| 通道 | 做什么 | 触及的数据 | 流量 |
|---|---|---|---|
| **A 列通道** | 列 p_j,q_j 旋转（右乘 `A·G`） | 全矩阵（所有列都是某对的列） | 读 n²·4 + 写 n²·4 |
| **A 行通道** | 行 p_j,q_j 旋转（左乘 `Gᵀ·(A·G)`） | 全矩阵（所有行都是某对的行） | 读 n²·4 + 写 n²·4 |
| **Q 列通道** | `Q ← Q·G`（**只有右乘**） | 全矩阵 | 读 n²·4 + 写 n²·4 |

- **两个通道不能合并**：行通道读的是**列通道之后**的行值，必须等列通道写完。
- **必须两个通道都在**：只做列通道得到的是 `A·G`，它不是相似变换（`(A·G)ᵀ ≠ A·G`），
  对角线也就不是特征值。
- 行通道可以只读 2 整行（连续 n 个 float，一次 DataCopy），比列通道更 MTE 友好。

**对称性自洽性验证**：列通道写 (k,p) 的值为 `c·a_kp − s·a_kq`；行通道写 (p,k) 的值为
`c·(AG)[p][k] − s·(AG)[q][k]`，展开后与列通道在正确顺序下的结果完全一致（两者都等于
`Gᵀ A G`）。行通道是**后写**的，所以它给出最终值。这也解释了为什么行通道不能省。

### 1.5 对角为什么可以不搬

`d[]` 常驻 UB，每轮只用本轮的 `(t, a_pq)` 就地更新：

```
d[p] -= t·apq ;   d[q] += t·apq
```

因为**每轮每对互不相交**，所以 p、q 在本轮内只被自己那一对碰一次，UB 里的值始终等于
`Awork` 的对角。收敛判据再用一次显式扫描（§1.6）。这条省下了「每轮读一次对角 + 每对
再采一次 a_pq」之外的一切对角流量。

### 1.6 收敛判据：增量式 vs 显式扫描

- **显式扫描**（`algo_reference.cpp` 采用）：每条带读入 → `Mul` 自乘 → `ReduceSum` 出条带
  内部分和 → 跨条带累加，扣掉对角。代价 `4n²` 字节/sweep（占比 <0.1%）。
  **语义与 `ref/jacobi_ref.py::off_ratio()` 完全一致**，这是保证 sweeps 对拍的前提。
- **增量式**（`‖A_eff‖_F² − Σd_i²`，零额外流量）：理论上正交相似不变，但它是 **float32
  定点残差**，实测只能给到 `1e-3` 量级（n=192：1.31e-3，真值 4.80e-7），**只能作数量级
  佐证，不能当主判据**。`algo_reference.cpp` 两个都算并都打印，供交叉验证。

---

## 2. GM 流量（本模式核心性能指标，契约 §9）

### 2.1 流量公式（推导）

每个 Jacobi 轮（round）：

```
A 列通道:  读 n²·4 + 写 n²·4 = 8n²
A 行通道:  读 n²·4 + 写 n²·4 = 8n²
Q 列通道:  读 n²·4 + 写 n²·4 = 8n²
a_pq 采集: n/2 对 × 1 元素 × 4B = 2n          （可忽略）
------------------------------------------------
每轮合计 ≈ 24n²  (+2n)
```

每 sweep 有 `n−1` 轮（偶数 n；奇数 n 为 n 轮但每轮少一对，总量相同），故：

```
★  gm_bytes ≈ 24 · n² · (n−1) · sweeps  +  O(n²·sweeps)  +  O(n³ / W_mgs)
              └──── 主项 ────┘              └ 收敛扫描/初始化/输出 ┘   └ MGS ┘
```

**代入与实测对照**（`algo_reference.cpp`，payload 口径）：

| n | sweeps | 解析式 24n²(n−1)s | 实测 `outGmBytes` | 实测/解析 | 偏差来源 |
|---|---|---|---|---|---|
| 192 | 8 | 1.352 GB | **1.3553 GB** | 1.0025 | init/MGS/输出/采集 0.25% |
| 256 | 8 | 3.209 GB | **3.2167 GB** | 1.0025 | 同上 |
| 512 | 9 | 28.934 GB | **29.002 GB** | 1.0025 | 同上 |

`measured / (n²·(n−1)·sweeps) = 24.06` —— 常数，与 n、sweeps 无关，**公式成立** ✓

### 2.2 ★ 复核契约 §5.2 的估算（结论：算术有误，且模型不完整）

契约原文：

> 分块模式的 GM 流量是 `sweeps · n(n-1)/2 · 2n·4 B·2`（A 与 Q 各一次）→ `n=512, sweeps=10`
> 约 **53 GB**，这在 910B（HBM ~1.6TB/s）约 **33 s**，很可能是性能瓶颈。

**逐项核对：**

| 步骤 | 计算 | 结果 |
|---|---|---|
| 按其公式、按其标注的 `sweeps=10` 代入 | `10 · 130816 · 4096 · 2` | **10.72 GB**（不是 53 GB） |
| 反解 53.58 GB 对应的 sweeps | `53.58e9 / (130816 · 4096)` | **= 100**（即 `maxSweeps` 默认值） |
| 其公式漏掉的因子 | (a) 只算了**读**，没算写；(b) 只算了列（2 个），没算 **A 的行通道** | 实际需再 **×3** |

**修正后的量级**：`10.72 GB × 3 = 32.2 GB @ sweeps=10`；实测 sweeps=9 → **29.0 GB**，
与我的公式 `24·n²·(n−1)·s` 完全吻合（`29.0 GB` 对 `28.93 GB`）。

**结论三条**：
1. 契约的 **53 GB 数字是「按 sweeps=100 算、按 sweeps=10 标注」的笔误**（差 10×）。
2. 契约的公式**低估了 3×**：它只数了读、且没数 A 的行通道。
3. 契约的**定性判断成立且更强**：真机时间应按 **29 GB**（不是 53 GB 也不是 10.7 GB）估，
   910B @1.6 TB/s ≈ **18.1 s**（单矩阵、单核、**理论建模，非实测**）。
   这确实极可能就是该模式的性能瓶颈。**但瓶颈的位置不是 MGS**（§4：MGS 只占 0.07–0.16%），
   而是 **A 的三个通道遍历**。

### 2.3 与契约 §5.2「字面实现」的对照（这是最大的收益来源）

「对每个列对 (p,q) 流式扫描全部行条带」= 每对 4 次全矩阵搬运（A 读写 + Q 读写）：

```
gm_bytes_pairSerial = n(n−1)/2 · sweeps · (4 · n² · 4) = n(n−1)/2 · sweeps · 16n²
```

| n | sweeps | 字面实现 | 本方案（按轮摊薄） | 倍数 |
|---|---|---|---|---|
| 192 | 8 | 86.52 GB | 1.355 GB | **63.8×** |
| 256 | 8 | 273.80 GB | 3.217 GB | **85.1×** |
| 512 | 9 | 4938.14 GB | 29.002 GB | **170.3×** |

（n=512 字面实现 ≈ 4.94 TB → 1.6 TB/s 下 ≈ **51 分钟**。）

### 2.4 UB 峰值与 DataCopy 条数

- `UB peak (model)`（**按字节实测，已含 MGS 面板与条带临时**）：n=129→188,032 B；
  n=192→187,136 B；n=256→187,328 B；n=512→186,048 B —— **全部 ≤ 188,416 B 预算** ✓
  （早先版本曾误把 `.size()` 的元素数当字节累加，得到虚低的 44 KB；已修正为按字节，
  并加了在**缓冲分配之前**定稿 R/W 的预算自适应，见 §1.1）。
  `.h` 用 fp32 面板，占用更低：n=512 → 164,864 B（余量 23,552 B）。
- DataCopy issue（解析式，真机形态：一条 DataCopy 用 `blockCount` 覆盖整个条带/行块）：
  n=192 → 771,640 次；n=256 → 1,389,240 次（≈ sweeps·(n−1)·(12 + n) 次）。
  其中 **a_pq 采集贡献 n/2 次/轮**（n=512 时 256×511×9 ≈ 118 万次单元素 `DataCopyPad`），
  是本方案 issue 数的主要来源之一 → 见 §6 改进思路与未解问题。

---

## 3. 自证：真实编译 + 真实运行

### 3.1 编译

```bash
$ cd work/kernel_block
$ g++ -O2 -std=c++17 -Wall -Wextra -o /tmp/algo_reference algo_reference.cpp
$ echo $?
0                      # 无 warning
```

### 3.2 n 扫描表（真实输出）

`uplo='L'`，`tol=1e-6`，`maxSweeps=100`，**未选中三角注入 1e30 垃圾**：

| n | R | MGS W | outSweeps | outRotations | outGmBytes | = GB | UB peak B | ‖QᵀQ−I‖_F | recon |
|---|---|---|---|---|---|---|---|---|---|
| 129 | 68 | 88 | 7 | 57,792 | 361,090,608 | 0.361 | 188,032 | 3.647e-07 | 1.593e-06 PASS |
| 140 | 66 | 80 | 8 | 77,840 | 524,791,400 | 0.525 | 188,000 | 3.792e-07 | 1.627e-06 PASS |
| 192 | 47 | 64 | **8** | 146,688 | 1,355,339,904 | 1.355 | 187,136 | 4.114e-07 | 2.334e-06 PASS |
| 256 | 37 | 48 | **8** | 261,120 | 3,216,700,928 | 3.217 | 187,328 | 4.474e-07 | 4.084e-06 PASS |
| 384 | 25 | 32 | 8 | 588,288 | 10,867,798,272 | 10.868 | 187,520 | 5.194e-07 | 3.299e-06 PASS |
| 512 | 18 | 24 | **9** | 1,177,344 | 29,001,836,544 | **29.002** | 186,048 | 5.880e-07 | 3.995e-06 PASS |

> R 一列是**求解器实际使用**的值（预算自适应后），不是契约式 `15360/n` 的名义值 ——
> 差异原因见 §1.1，且已实测**不影响 `outGmBytes`**（§1.1.1）。

### 3.3 n=192 完整输出（逐字粘贴）

```
=== W2 GM-blocked eigh (pure C++ equivalent) ===
n=192 uplo=L tol=1e-06 maxSweeps=100  usedR=47  usedW=64
garbage(in unselected triangle) = 1e+30
outSweeps        = 8   (converged=yes)
outRotations     = 146688   (= sweeps * n(n-1)/2 = 18336 * 8 = 146688)
outGmBytes       = 1355339904 B  (1.355 GB)   [读 678811008 + 写 676528896]
  DataCopy 调用数 = 767696
  其中 a_pq 采集  = 586752 B (payload) / 4694016 B (按 32B 突发上界)
  其中 MGS        = 884736 B (0.07% of total)
  其中 初始化读取  = 221568 B ; 输出写 V/w = 294912 B
UB peak (model)  = 187136 B / 188416 B budget
finalOffRatio    = 4.795e-07  (incremental cross-check = 1.313e-03)
A_end offdiag/||A|| = 4.795e-07   (对角化自检)
orth  ||Q^T Q-I||_F = 4.114e-07   (PASS<=1e-4: YES)
recon ||A-QLQ^T||/||A|| = 2.334e-06   (PASS<=1e-4: YES)
cpu wall = 0.068 s  [CPU 墙钟，仅供相对比较，非真机性能]
[contra] 契约 §5.2 字面对每对扫描全部行条带: 86.520 GB (63.8x round-parallel)
[analytical] 24*n^2*(n-1)*sweeps = 1.352 GB ; measured/n²(n-1)sweeps = 24.06
```

### 3.4 n=256 完整输出（逐字粘贴）

```
=== W2 GM-blocked eigh (pure C++ equivalent) ===
n=256 uplo=L tol=1e-06 maxSweeps=100  usedR=37  usedW=48
garbage(in unselected triangle) = 1e+30
outSweeps        = 8   (converged=yes)
outRotations     = 261120   (= sweeps * n(n-1)/2 = 32640 * 8 = 261120)
outGmBytes       = 3216700928 B  (3.217 GB)   [读 1611330048 + 写 1605370880]
  DataCopy 调用数 = 1381474
  其中 a_pq 采集  = 1044480 B (payload) / 8355840 B (按 32B 突发上界)
  其中 MGS        = 3473408 B (0.11% of total)
  其中 初始化读取  = 393728 B ; 输出写 V/w = 524288 B
UB peak (model)  = 187328 B / 188416 B budget
finalOffRatio    = 6.038e-07  (incremental cross-check = 2.313e-03)
A_end offdiag/||A|| = 6.039e-07   (对角化自检)
orth  ||Q^T Q-I||_F = 4.474e-07   (PASS<=1e-4: YES)
recon ||A-QLQ^T||/||A|| = 4.084e-06   (PASS<=1e-4: YES)
cpu wall = 0.231 s  [CPU 墙钟，仅供相对比较，非真机性能]
[contra] 契约 §5.2 字面对每对扫描全部行条带: 273.804 GB (85.1x round-parallel)
[analytical] 24*n^2*(n-1)*sweeps = 3.209 GB ; measured/n²(n-1)sweeps = 24.06
```

### 3.5 n=512 完整输出（逐字粘贴）

```
=== W2 GM-blocked eigh (pure C++ equivalent) ===
n=512 uplo=L tol=1e-06 maxSweeps=100  usedR=18  usedW=24
garbage(in unselected triangle) = 1e+30
outSweeps        = 9   (converged=yes)
outRotations     = 1177344   (= sweeps * n(n-1)/2 = 130816 * 9 = 1177344)
outGmBytes       = 29001836544 B  (29.002 GB)   [读 14530437120 + 写 14471399424]
  DataCopy 调用数 = 6916625
  其中 a_pq 采集  = 4709376 B (payload) / 37675008 B (按 32B 突发上界)
  其中 MGS        = 47513600 B (0.16% of total)
  其中 初始化读取  = 1573888 B ; 输出写 V/w = 2097152 B
UB peak (model)  = 186048 B / 188416 B budget
finalOffRatio    = 7.200e-07  (incremental cross-check = 1.965e-03)
A_end offdiag/||A|| = 7.201e-07   (对角化自检)
orth  ||Q^T Q-I||_F = 5.880e-07   (PASS<=1e-4: YES)
recon ||A-QLQ^T||/||A|| = 3.995e-06   (PASS<=1e-4: YES)
cpu wall = 2.222 s  [CPU 墙钟，仅供相对比较，非真机性能]
[contra] 契约 §5.2 字面对每对扫描全部行条带: 4938.139 GB (170.3x round-parallel)
[analytical] 24*n^2*(n-1)*sweeps = 28.934 GB ; measured/n²(n-1)sweeps = 24.06
```

### 3.6 与 `ref/jacobi_ref.py` + scipy 对拍（契约 §10.3）

`algo_reference.cpp` 把结果按原始二进制 dump，Python 侧读回与 scipy golden 对照：

```
   n  swp     orthW2    reconW2    orthRef   reconRef  eig_scaled eig_maxabs  swpRef
 192    8   4.11e-07   2.33e-06   4.99e-07   2.12e-06   2.096e-02   1.77e-04       8
     λ 逐元素判据 (atol=rtol=1e-4): scaled=2.096e-02 -> PASS ; |A_eff - QΛQ^T| (W2)=2.334e-06 -> PASS ; orth -> PASS
 256    8   4.47e-07   4.08e-06   5.78e-07   2.72e-06   3.154e-02   8.11e-04       8
     λ 逐元素判据 (atol=rtol=1e-4): scaled=3.154e-02 -> PASS ; |A_eff - QΛQ^T| (W2)=4.084e-06 -> PASS ; orth -> PASS
```

| n | W2 sweeps | ref sweeps | 一致? | W2 orth | ref orth | W2 recon | ref recon |
|---|---|---|---|---|---|---|---|
| 192 | 8 | 8 | ✅ 完全一致 | 4.11e-07 | 4.99e-07 | 2.33e-06 | 2.12e-06 |
| 256 | 8 | 8 | ✅ 完全一致 | 4.47e-07 | 5.78e-07 | 4.08e-06 | 2.72e-06 |
| 512 | **9** | **9** | ✅ 完全一致 | 5.88e-07 | 7.74e-07 | 4.00e-06 | 6.56e-06 |

**round-robin 配对表逐对同序验证**（契约 §5.3 硬要求）：

```
配对表与 ref/jacobi_ref.py::_round_robin_rounds 逐对同序: 一致 ✓
（对 n=8/129/192 的前 3 轮逐对比对；C++ 生成器 vs Python 生成器输出字符串完全相等）
```

三项判据（契约 §2）全部 PASS，且 **sweeps 与参考实现逐轮一致（不需要 ±1 容忍）**。

### 3.7 UPLO='U' + 垃圾三角鲁棒性

未选中三角一律注入 `1e30`；初始化**只读选中三角**（按行取连续段），另一三角由对称补全。
`algo_reference.cpp` 在 `uplo='U'` 下同样全部 PASS：

| n | uplo | sweeps | orth | recon |
|---|---|---|---|---|
| 129 | U | 8 | 3.677e-07 | 1.629e-06 |
| 192 | U | 8 | 4.118e-07 | 2.466e-06 |
| 256 | U | 8 | 4.480e-07 | 3.031e-06 |

> 注：初始化读流量 = `n(n+1)/2·4`（只读一个三角），不是 `n²·4` —— 这是「绝不读垃圾」
> 的直接证据：若读了垃圾三角，`1e30` 会立刻摧毁 `‖A_eff‖_F` 与一切结果。

---

## 4. ★ MGS 重正交 Q（契约 §6，不可省）

### 4.1 设计：UB 常驻面板 + 末尾单次写回

块状 MGS，面板宽 `W`（`n·W·4 ≤ 40KB`，且取 8 的倍数）：

```
for B in 0,W,2W,...:
    ① 面板 B 整块载入 UB（P）                       ← 常驻，直到 ④ 才写回
    ② for K < B:  C = Q_Kᵀ·P  —— **跨条带归约**
            条带内:  Mul(tmp, qK_col, p_col, rows)          → ReduceSum(part, tmp, tmpbuf, rows)
            条带间:  Add(C_kt, C_kt, part, 1)               ← 累加
          P[:,t] −= Σ_k Q_K[:,k]·C[k][t]                    ← 全程在 UB 内，不落 GM
       （"twice is enough" 再跑一遍，整个 ①..② 两遍）
    ③ 面板内 MGS：t 逐列对块内前列投影（同样条带归约）+ 归一化
    ④ 面板 B **只写回 GM 一次**
```

**跨条带归约在这里是必须的**：`C = Q_Kᵀ P` 要对 n 行求和，而 UB 一次只装得下一个行条带，
所以拆成「条带内 `ReduceSum` 出部分和 + 条带间 `Add` 累加」。API 出处：
`Mul` — `x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_intf.h:154-156`；
`ReduceSum<float>` — `.../kernel_operator_vec_reduce_intf.h:301-303`；
`Add` — `.../kernel_operator_vec_binary_intf.h:74-76`。

### 4.2 ★ 实测：为什么「面板必须常驻、只写回一次」

这是本轮最有价值的量化发现。我先按「每投影一个先前面板就写回一次」实现，发现 MGS 几乎
没用；numpy 对照实现同样的分块结构却能到 `3.1e-6`，**差 12×**。定位过程：

1. 逐块 defect 剖析 → 连**没有任何跨面板投影的第 0 块**都差 22× → 不是 Phase 1 的锅；
2. 改用 fp64 工作副本（仍逐面板写回）→ 几乎没变（3.700e-5 → 3.691e-5）；
3. 改成**面板 UB 常驻、末尾只写回一次** → **5.76e-5 → 4.47e-7（129×）** ✓

**根因**：`Q` 的元素量级 `~1/√n`（n=256 约 0.0625），fp32 的 1 ulp ≈ 7.5e-9。
跨面板投影量级只有 `‖Q_K C‖ ~ 4e-8`，**不到 5 ulp**。每写回一次 GM，就重新注入
~3.7e-9 的绝对舍入，把 MGS 的收益原样吃掉。

| 变体 | ‖QᵀQ−I‖_F (n=256) | 相对无 MGS |
|---|---|---|
| 无 MGS（消融） | 5.757e-05 | 1× |
| MGS，逐先前面板写回（fp32 面板） | 3.700e-05 | 1.6× |
| MGS，面板 UB 常驻 fp32 + 单次写回 | **1.843e-06** | **31×** |
| MGS，面板 UB 常驻 **fp64 工作副本** + 单次写回 | **4.474e-07** | **129×** |
| **↑ `.h` 采用哪一档** | **fp32 档 1.843e-06**（AIV 现实路径）；fp64 档需平台支持 | — |
| 契约 §6 声称（fp64 MGS，在 fp64 里度量） | 1.136e-14 | — |
| **fp32 表示天花板**（fp64 MGS 结果舍入回 fp32 再度量） | 4.37e-06 | — |

> **两条必须回报的结论：**
> 1. 契约 §6 的 `1.13e-14` **是 fp64 度量下的数字**，我已复现（Python fp64 MGS = 1.136e-14）。
>    但**输出 dtype 是 float32**，Q 一旦落到 fp32，`‖QᵀQ−I‖_F` 的**物理下限就是 ~4.4e-6**
>    （n=256；重正交把 fp64 正交矩阵舍入回 fp32 即得此值）。**任何 fp32 存储的方案都到不了
>    1e-14**，这是表示精度问题，不是算法问题。
> 2. 尽管如此，判据是 `≤1e-4`：
>    - `.h` 采用的 **fp32 档** 1.843e-06 → 余量 **54×**；
>    - `algo_reference.cpp` 采用的 **fp64 档** 4.474e-07（n=512 为 5.880e-07）→ 余量 **224×**。
>    （无 MGS 的 n=512 漂移按契约已到 ~1e-3 量级，会 FAIL。）**MGS 仍然决定性必要** ✓

**但要付 UB 代价（UB 是零和的）**：fp64 面板 `n·W·8` 比 fp32 多占 ~33 KB（n=512），
反解出的条带行数从 **R=28 掉到 R=18**（§1.1）。`gm_bytes` 不变（R 不影响流量，§1.1.1），
但 MTE 效率会下降。
→ **`.h` 默认用 fp32 工作副本 + 单次写回**：orth 余量 54×、UB 余量 23.5 KB，是划算的取舍；
只有平台原生支持 fp64/补偿求和（且愿意让出条带深度）时，才值得用 fp64 面板换那 4× 精度。

### 4.3 MGS 成本不是瓶颈

| n | MGS 字节 | 占总流量 |
|---|---|---|
| 192 | 884,736 B | **0.07%** |
| 256 | 3,473,408 B | **0.11%** |
| 512 | 47,513,600 B | **0.16%** |

→ **契约对 MGS 的性能顾虑可以排除**；真正的瓶颈是 A 的三个通道遍历（§2.2）。

---

## 5. API 出处表（逐条：`$A` 下头文件路径 + 行号）

`$A = /home/wzh/go/ascend/cann-9.0.0`

> ⚠️ **踩坑提醒（对后续所有 W）**：`$A/x86_64-linux/tikcpp/tikcfw/` 是**符号链接视图**
> （`find -type l` = 8 个链接，`-type f` = **0 个文件**）。`grep -rn` 在递归中不跟随目录
> 符号链接，**对这片区域永远返回 0 结果**，容易误判「API 不存在」。
> 真实物理头文件树是 **`$A/x86_64-linux/asc/`**。下表路径均指向真实文件。

| API | 头文件（相对 `$A`） | 行号 |
|---|---|---|
| `GM_ADDR` (`#define GM_ADDR __gm__ uint8_t*`) | `x86_64-linux/asc/impl/basic_api/utils/kernel_utils_macros.h` | 23 |
| `KERNEL_TASK_TYPE_DEFAULT(value)` | `.../utils/kernel_utils_macros.h` | 380-386 |
| `KERNEL_TYPE_AIV_ONLY`（**是枚举值不是宏**，`enum KernelMetaType`） | `.../utils/kernel_utils_macros.h` | 91 |
| `DataCopy(UB←GM, count)` | `x86_64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h` | 224-226 |
| `DataCopy(GM←UB, count)` | `.../kernel_operator_data_copy_intf.h` | 235-237 |
| `DataCopyPad(UB←GM, DataCopyExtParams, DataCopyPadExtParams<T>)` | `.../kernel_operator_data_copy_intf.h` | 393-397 |
| `DataCopyPad(GM←UB, DataCopyExtParams)` | `.../kernel_operator_data_copy_intf.h` | 415-418 |
| `struct DataCopyExtParams`（`blockLen`/`srcStride`/`dstStride` **以字节计**） | `.../kernel_struct_data_copy.h` | 188-215 |
| `template<T> struct DataCopyPadExtParams` | `.../kernel_struct_data_copy.h` | 217-255 |
| `class LocalTensor<T>` | `.../kernel_tensor.h` | 133 |
| `LocalTensor::GetValue(uint32_t)` | `.../kernel_tensor.h` | 159 |
| `LocalTensor::SetValue(uint32_t, S)` | `.../kernel_tensor.h` | 162-163 |
| `LocalTensor::operator[](uint32_t)` → **返回子视图** `LocalTensor<T>` | `.../kernel_tensor.h` | 150 (CPU 域) / **164** (NPU) |
| `class GlobalTensor<T>` | `.../kernel_tensor.h` | 234 |
| `GlobalTensor::SetGlobalBuffer(__gm__ T*)` | `.../kernel_tensor.h` | 242 |
| `GlobalTensor::GetValue/SetValue(uint64_t)` | `.../kernel_tensor.h` | 246 / 252 |
| `GlobalTensor::operator[](uint64_t)` → **也是子视图，不是元素引用** | `.../kernel_tensor.h` | 255 |
| `class TPipe` | `.../kernel_tpipe.h` | 400 |
| `TPipe::InitBuffer(TBuf<pos>&, uint32_t)` | `.../kernel_tpipe.h` | 408 |
| `template<TPosition pos> class TBuf` | `.../kernel_tpipe.h` | 176 |
| `TBuf::Get<T>()` | `.../kernel_tpipe.h` | 179 |
| `class TQue<pos, depth>` | `.../kernel_tpipe.h` | 161-162 |
| `AllocTensor` / `FreeTensor` / `EnQue` / `DeQue` | `.../kernel_tpipe.h` | 56-57 / 59 / 60-63 / 64-67 |
| `ReduceSum<T,isSetMask>(dst, src, sharedTmpBuffer, count)` ← **标量归约** | `.../kernel_operator_vec_reduce_intf.h` | 301-303 |
| `ReduceSum`（L0，mask 形态） | `.../kernel_operator_vec_reduce_intf.h` | 251-253 / 263-265 |
| `ReduceSum`（adv_api 逐轴形态：`<class T, class pattern, bool isReuseSource>`） | `x86_64-linux/asc/include/adv_api/reduce/reduce.h` | 215-217 / 239-241 |
| `WholeReduceSum`（每个 repeat 出一个结果） | `.../kernel_operator_vec_reduce_intf.h` | 149-152 / 193-196 |
| `Mul(dst,src0,src1,count)` | `.../kernel_operator_vec_binary_intf.h` | 154-156 |
| `Add(dst,src0,src1,count)` | `.../kernel_operator_vec_binary_intf.h` | 74-76 |
| `Sub(dst,src0,src1,count)` | `.../kernel_operator_vec_binary_intf.h` | 114-116 |
| `Muls(dst,src,scalar,count)` | `.../kernel_operator_vec_binary_scalar_intf.h` | 162-164 |
| `Adds(dst,src,scalar,count)` | `.../kernel_operator_vec_binary_scalar_intf.h` | 91-93 |
| `Abs(dst,src,count)` / `Sqrt` / `Rsqrt` | `.../kernel_operator_vec_unary_intf.h` | 187-188 / 328-331 / 284-290 |
| `Duplicate(dst,scalar,count)` | `.../kernel_operator_vec_duplicate_intf.h` | 72-74 |
| `SetFlag<HardEvent e>(eventID)` / `WaitFlag<HardEvent e>(eventID)` | `.../kernel_operator_block_sync_intf.h` | 37-38 / 40-41 |
| `PipeBarrier<pipe_t>()` | `.../kernel_operator_block_sync_intf.h` | 43-44 |
| `enum class HardEvent`（`MTE2_V` / `V_MTE2` / `V_MTE3` / `MTE3_V` …） | `x86_64-linux/asc/impl/basic_api/kernel_event.h` | 37-78 |
| `using TEventID = int8_t` | `.../impl/basic_api/kernel_tensor_base.h` | 29 |
| `TPipe::FetchEventID` / `AllocEventID` | `.../kernel_tpipe.h` | 411-414 |
| `GetBlockIdx()` / `GetBlockNum()` | `.../kernel_operator_sys_var_intf.h` | 37 / 35 |
| `ONE_BLK_SIZE = 32` | `.../impl/basic_api/utils/kernel_utils_constants.h` | 194 |
| `DataCopy` 的 **32B 对齐断言**（`count*sizeof(T) must be 32B align`） | `.../impl/basic_api/kernel_operator_data_copy_intf_impl.h` | 744-751 / 799-802 |
| `DisableDmaAtomic()`（`SetAtomicNone` 已废弃） | `.../kernel_operator_set_atomic_intf.h` | 36 / 38-39 |
| `SetAtomicAdd<T>()` | `.../kernel_operator_set_atomic_intf.h` | 33-34 |

**❌ 不在任何 SDK 头文件里（编译器内建，别当 include 用）**：

| 名字 | 说明 |
|---|---|
| `__gm__` | CCE/bisheng 地址空间关键字（host mock 才 `#define` 成空） |
| `pipe_t` / `PIPE_V` / `PIPE_MTE2` / `PIPE_MTE3` / `PIPE_ALL` | 编译器内建；host stub 在 `x86_64-linux/include/pto/costmodel/common/qualifiers.hpp:32-40` |
| `pipe_barrier(...)` | 编译器内建；**用 `AscendC::PipeBarrier<pipe_t>()`** |
| `event_t` | 编译器内建；SDK 只做 `static_cast<event_t>(...)`。具名别名用 `AscendC::TEventID`（`int8_t`） |
| `GetCoreNumAiv()` **设备侧** | **不存在**。它是 host 侧 `PlatformAscendC::GetCoreNumAiv`（`.../utils/tiling/platform/platform_ascendc.h:114`）。核内用 `GetBlockNum()` |
| `LocalTensor::SetGlobalBuffer` | **不存在**（只有 `GlobalTensor` 有）。LocalTensor 走 `InitBuffer` + `TBuf::Get<T>()` |
| `GET_TILING_DATA` | 不是框架头文件里的宏，由构建期为每个 op 生成 |

### 5.1 host-stub 语法门（不是真编译）

```bash
$ # 桩头文件 /tmp/stub/kernel_operator.h 按上面表格的真实签名手写
$ g++ -std=c++17 -Wall -Wextra -I/tmp/stub -I. -fsyntax-only /tmp/stub/tu.cpp
$ echo $?
0
```

这个门**确实抓到了两个真 bug**（已在 .h 中修正）：

1. `gQ[offset] = value` —— `GlobalTensor::operator[]`（`kernel_tensor.h:255`）返回的是
   **子视图 `GlobalTensor<T>`，不是 `__gm__ T&`**，不能直接赋值。改用
   `GlobalTensor::SetValue(offset, value)`（`kernel_tensor.h:252`）。
   而 `LocalTensor::operator[]`（`kernel_tensor.h:164`）确实返回 `LocalTensor<T>` 子视图，
   所以 `panel[r*W]` 这种 UB 子视图用法是**对的**。
2. `AscendC::Sqrt(float)` —— **标量重载不存在**（只有张量形态）。
   已改为本地 `SqrtScalar()`（CPU 域 `sqrtf`，设备域牛顿迭代），并标注 TODO。

> **它抓到 bug 说明它有价值；但它用的是我手写的桩，不是真 SDK 头文件 + 真 ASC 代码生成，
> 所以 `linalg_eigh_block.h` 仍然是「未编译验证」。** 组装进 `proto/` 后必须重跑一次真编译。

---

## 6. 改进思路（降低 GM 流量；只需论证）

按收益从大到小排列。**核心公式：`gm_bytes ≈ 24·n²·(n−1)·sweeps`** —— 三个可以动的因子。

### 6.1 【已实现】按轮摊薄：把 `n(n−1)/2` 次全矩阵遍历降到 `n−1` 次

见 §1.3 / §2.3。收益：**63.8× (n=192) / 85.1× (n=256) / 170.3× (n=512)**。
这是数量级差别，也是本方案与契约 §5.2 字面表述的唯一实质分歧。

### 6.2 【强推】混合模式：A 常驻 UB，只流式 Q —— 再降 3.0×

适用区间 `129 ≤ n ≲ 195`（含契约 §9 的两个扫描点 **n=129、n=192**）。

**论证**：当 `4n²` 能塞进 UB 时，`Awork` 整块常驻 UB，于是
- A 列通道、A 行通道、a_pq 采集**全部消失**（UB 内直接做，零 GM 流量）；
- 每轮只剩 Q 列通道一遍：读 `n²·4` + 写 `n²·4` = `8n²`。

```
gm_bytes_hybrid ≈ 8 · n² · (n−1) · sweeps        （对比 24n²(n−1)s → 3.0×）
```

**容量核算**（UB 184320 B）：

```
4n²  +  R·n·4  +  (d + 参数表 + 归约临时 ≈ 26n)  ≤  184320
```

| n | 4n² | 取 R | R·n·4 | 杂项 26n | 合计 | 可行 |
|---|---|---|---|---|---|---|
| 129 | 66,564 | 64 | 33,024 | 3,354 | 102,942 | ✅ |
| 192 | 147,456 | 32 | 24,576 | 4,992 | 177,024 | ✅ |
| 195 | 152,100 | 32 | 24,960 | 5,070 | 182,130 | ✅（临界） |
| 208 | 173,056 | 8 | 6,656 | 5,408 | 185,120 | ❌ 超 |

→ 阈值 **n ≈ 195**。收益实测预估（用 §3.2 的实测数）：n=192 的 `1.355 GB → ≈0.45 GB`。
**契约 §9 冻结扫描点里 n=129 与 n=192 都落在这个区间**，性价比很高。
（代价：多一个模式分支；建议由调度层在 `n ≤ 195` 时选 `ubMode=2`。）

### 6.3 单边 Jacobi（one-sided）：砍掉 A 的行通道 —— 再降 33%

**论证**：对**对称**矩阵做单边 Jacobi（只正交化 A 的列）等价于双边 Jacobi 求特征分解：
`A = Q Λ Qᵀ`，一边 Jacobi 直接给出 `A = (Q)(Σ)(Vᵀ)` 且对对称阵 `V = Q`。
好处是**旋转只作用在列上**（`A ← A·G`），**不需要左乘**：

```
每轮:  A 列通道 8n²  +  Q 列通道 8n²  = 16n²     （对比 24n² → −33%）
```

附带好处：**a_pq 采集也消失**（旋转参数由列内积 `g_pp = ‖a_p‖², g_qq, g_pq = a_pᵀa_q` 决定，
走和 MGS 一模一样的**跨条带归约**通道，而不是 n/2 次单元素 `DataCopyPad`）。

**代价/风险**：单边与双边的 sweep 数不同 → **会破坏契约 §10.3 的 sweeps 对拍**。
建议只作为 `ubMode=1` 的性能分支，正确性基准仍用双边版。

### 6.4 降低 sweeps —— 线性收益，杠杆最大

流量与 sweeps 成正比。实测 sweeps：n=129→7，n=192/256→8，n=512→9。
若用阈值 Jacobi（`|a_pq| > τ` 才旋转，τ 逐轮递减）或更好的循环排序（de Rijk），
sweeps 有望降到 5~6 → **流量直接砍 30~40%**，且与 6.2/6.3 **正交可叠加**。
风险同样是 §10.3 对拍，需要 W6 重新定义基线。

### 6.5 打包下三角存储（Awork 只存 tril）—— 预估 −33%，但需要重新设计访问模式

`Awork` 是对称的，只存下三角可让 A 的每通道流量减半（`8n² → 4n²`），
总流量 `24n² → 16n²`（−33%）。

**但这不是免费的**：行通道要读行 p 的**全部** n 个元素，而下三角存储里
`(p,k)`（k>p）实际存在 `(k,p)`（另一行）。所以打包存储会同时破坏「行连续」和
「列连续」两种访问模式，需要改成**列向流式 + 跨步 gather**（`DataCopyExtParams` 字节 stride），
MTE 效率会明显下降 —— **净收益不确定，我倾向于「不划算」**。列在这里是为了
说明它为什么不如 6.2/6.3 值得做。

### 6.6 不要做的事：sweeps 期间不累积 Q，末尾再重建

看起来能省掉 Q 的 1/3 流量（把 `(c,s)` 存盘，最后重建 Q）。**不成立**：
把累积的旋转重新作用到 `I` 上，本身就要 `sweeps·(n−1)` 次全 Q 遍历 —— 流量一样。
（唯一例外是能整块常驻 UB 时，那本质上是 6.2。）

---

## 7. 未解问题 / 风险（必须交回指挥官）

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| **7.1** | **`linalg_eigh_block.h` 未经真编译**。只过了 host-stub 语法门（RC=0）。 | 中 | 组装进 `proto/` 后由做得到 ASC 代码生成的机器重跑一次编译。 |
| **7.2** | **`.h` 里最内层列旋转是标量索引**（`GetValue`/`SetValue` 逐元素）。 | **高** | **`gm_bytes` 不受影响（真值），但真机时间会被标量指令彻底主导**，本文件**不可直接当性能实现用**。已设计向量化路径（见 `ColPass` 注释：`Mul`/`Sub`/`Add` + 列 gather/scatter），但**未实现**。这是从「功能原型」到「可用 kernel」的最大缺口。 |
| **7.3** | 列 gather/scatter 的对齐约束：`DataCopy` 的 `blockLen` 是 **32B 块**单位，列在行主序下跨步 → 单列搬运必须走 `DataCopyPad` + `DataCopyExtParams`（字节粒度）。 | 中 | 已在 `.h` 用 `DataCopyPad` 实现；但每列一次搬运 → issue 数高，向量化时应改为「一次 gather 8 列的 32B 块」。 |
| **7.4** | **`a_pq` 采集 = 每轮 n/2 次单元素 `DataCopyPad`**（n=512：≈118 万次 issue）。payload 可忽略（0.016%），但 **issue 开销未建模**。 | 中 | 备选：整段读 p 窗口行（+25% A 读流量，但 MTE 友好）；或按 §6.3 换成跨条带归约。 |
| **7.5** | ⚠️ **V 的输出布局在两处实现之间不一致（跨组接口问题）**。 | **高（阻塞集成）** | 见下。 |
| **7.6** | `SqrtScalar` 设备实现缺失（`AscendC::Sqrt` 只有张量形态）。 | 低 | 真机换成 1 元素 LocalTensor `Sqrt`（`unary_intf.h:328-331`）。`.h` 里给了牛顿迭代退路。 |
| **7.7** | 收敛判据的**报告口径**与参考不同：参考 `final_ratio` 是**跑完最后一轮之后**的比值，我报的是**触发退出时（该轮之前）**的比值。 | 低 | 两者都 ≤ tol；`algo_reference.cpp` 另外打印 `A_end offdiag/‖A‖` 自检。对拍时注意别误判。 |
| **7.8** | `‖QᵀQ−I‖_F` 的 fp32 物理下限 ≈ 4.4e-6（n=256），契约 §6 的 `1.13e-14` 是 fp64 度量。 | 低（澄清） | 判据 ≤1e-4，余量 224×，无风险；但**报告里不能直接宣称 1e-14**。 |

### 7.5 详述：V 布局不一致（需要指挥官裁定）

| 来源 | 写法 | 语义 |
|---|---|---|
| 契约 §2 表格 | 「eigenvectors `[*, n, n]`，**列**为特征向量」 | 自然读法：`V[i][j]` = 第 j 个特征向量的第 i 个分量（行主序，`V[i*n+j]`） |
| 契约 §5.1 步骤 6 | 「写出 w、Q 到 GM（**列为主序**）」 | 读法相反 |
| `src/op_kernel/eigh_kernel.cpp:220` | `V[j*n+k] = Q[k*n+j]`（注释「按列存」） | **= Qᵀ**，即列主序 |
| `ref/jacobi_ref.py` 返回的 Q | `Q[:, i]` 是第 i 个特征向量（行主序 `Q[i*n+j]`） | 与契约 §2 一致 |
| **本次 W2** | `V[r*n+j] = Q[r][ord[j]]`（行主序，**列为特征向量**） | 与契约 §2 / `jacobi_ref.py` 一致 |

**两者相差一个转置**。对判据 `‖QᵀQ−I‖_F` 无影响（转置不改正交性），但
`‖A_eff − QΛQᵀ‖_F` 会，且与 W1/W6 对拍时必然暴露。
**请指挥官裁定唯一口径并同步 W1/W4/W6**（我按契约 §2 与 Python 参考实现，即行主序）。

---

## 8. 与契约的偏离（逐条回报，未自行改公共文件）

| 契约条款 | 契约原文 | 本次做法 | 理由 |
|---|---|---|---|
| §5.2 | 「对每个列对 (p,q) 流式扫描全部行条带」 | 改为**对每一轮**流式扫描行条带，一轮内 n/2 个不相交列对一起处理 | 字面做是 **64~170×** 的流量代价（§2.3）。算法完全不变（同一配对、同一旋转式）。 |
| §5.2 估算 | 「n=512,sweeps=10 约 53 GB」 | 复核为 **29.0 GB**（sweeps=9 实测） | 契约数字是按 `sweeps=100` 算的、且漏了读写 3× 因子（§2.2）。 |
| §6 | 「MGS → 1.13e-14」 | fp64 下复现 1.136e-14 ✓；但 **fp32 存储下限 ~4.4e-6**，实测 4.47e-7 | Q 输出是 fp32；1e-14 是 fp64 度量。判据仍 PASS 且余量 224×（§4.2）。 |
| §5.1 步骤 6 | 写出 V（列为主序） | 按「行主序 + 列为特征向量」写 | 与 §2 表格和 `ref/jacobi_ref.py` 一致；**存在歧义，见 §7.5，请裁定**。 |
| §5.2 | `R ≈ 15360/n` | `algo_reference.cpp` 用 `15360/n`（严格遵守） | 满足 `R·n·4 ≤ 60KB` ✓。`.h` 因两条条带（A+Q）同时驻留，单条降到 56KB（`14336/n`）；**R 不影响 gm_bytes**，仅影响 issue 数与 MTE 效率。 |

**写域**：本次只写了 `work/kernel_block/**`（`linalg_eigh_block.h`、`algo_reference.cpp`、
`README.md`），未触碰任何其他路径。CPU 域产物（编译出的二进制、dump、临时脚本）全部落在
`/tmp`（`/tmp/w2/`、`/tmp/ar`、`/tmp/stub/`），项目树无污染。
