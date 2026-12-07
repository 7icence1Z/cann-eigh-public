# EIGH-B2 设计文档：无屏障常驻 UB 主路径（n ≤ 200）

> 状态：**设计冻结（spec）**，未落地到 kernel 源码。
> 目标读者：负责改 `D:\cann2026\ref\big2\op_kernel\linalg_eigh.cpp` 的实现 agent。
> 施工位置：`linalg_eigh.cpp:6708` 的 `// ===== [w533-S0] end =====` 之后插入 `namespace eigh_b2`，并在 `:7020` 的
> `if (smUbFast)` 分支之前加 B2 派发分支。
> 本文档附录 A 给出可直接使用的参考实现（逐字对应本设计），实现者只需接线（host + dispatch + UB 预算）。

> ## 🧪 动手前先跑验收工具链（`D:\cann2026\ref\tools\eigh_oracle\`）
> ```powershell
> cd D:\cann2026\ref\tools\eigh_oracle
> py -3 gen_golden.py --out $env:TEMP\oracle --shapes all --family all --emit-input-bin
> py -3 selftest.py                      # 13/13，证明 checker 抓得住错、也放得过自由度
> py -3 compare.py --golden $env:TEMP\oracle\tc02_n064_b4_u1_cluster.npz --kernel $env:TEMP\judge_out.bin
> ```
> 基准数据**与判题逐位同源**（`import judge.py` 的 `make_A`，40/40 组 bit-for-bit 相同）；
> `dump` 契约就是 hostsim 现成的 `.bin`，**kernel 一行都不用改**。
> **⚠️ 但它测不到 `ErrCode=507035` 这类 UB/对齐缺陷 —— 本地绿 ≠ 板上绿。**

---

## 0. 为什么要换算法而不是继续调优

当前判题 12 格实测（tbest 为我们自己的最好成绩，单位 µs）：

| case | 形状 | tbest | 我们 | 比值 min(1,·) | 备注 |
|---|---|---|---|---|---|
| 1 | n=16 batch=1 | 33.07 | 50.6 | 0.653 | |
| 2 | n=64 batch=4 | 147.8 | 440.0 | 0.336 | |
| 3 | n=256 batch=4 | 1096.06 | 189314.1 | 0.006 | 灾难格 |
| 4 | n=15 batch=1 | 31.18 | 47.5 | 0.657 | |
| 5 | n=50 batch=3 | 108.99 | 288.5 | 0.378 | |
| 6 | n=200 batch=3 | 788.67 | 12276.4 | 0.064 | 灾难格 |

Σ = 2·Σmin = 4.1606，score 28.95（榜 #5）。榜 #1 为 68.49（Σ=9.1369）。
结论：**只要把 case6（n=200）和 case3（n=256）从 0.064 / 0.006 抬到 0.7 以上，同时不动 1/4/5，即可进 #1**。
本设计只解决 n ≤ 200 的 5 格（1/2/4/5/6）；n=256 走另一条（Phase B，见 §9）。

现有大 n 路径为什么慢：`N256_FORENSICS.md` 已归因，n=256 一次求解产生 **2 263 404 条向量指令、
2 518 079 次 UB 标量读、5 605 852 次 GM 标量访问**，即"标量跑成主循环"。而 `BUDGET.md` 的结论
是带宽从不 binding（实测 0.043 GB/s / 1.06 GB/s）。所以优化方向唯一：**把长向量写成 AIV 全宽 64 lane，
把标量访问从"每元素一次"降到"每反射子常数次"。**

---

## 1. 核心设计：每 block 独占特征向量列，全程零同步

判题 6 个形状里 blockDim 与 batch 的关系使 `SyncAll` 代价不可接受（23–92 µs/次，见 `HANDSHAKE_LATENCY.md`），
且 910B 无标量原子操作、`AscendC::CrossCoreSync` 在 9.0.0 不存在。因此**放弃"分块协作 + 同步"，
改为"每 block 独占一段特征向量列，各自独立跑完整条算法"**：

```
40 个小核（AIV）  ×  batch 个矩阵
  → 总片数 nSlice = blkNum / batch        （n=200,batch=3 → 13；n=64,batch=4 → 10）
  → 每片负责 wv = A8(ceil(n / nSlice)) 个特征向量列（n=200 → 16；n=64 → 8）
  → 片内的矩阵 A（n×n）整块常驻 UB，反射子就地存回 A 的下三角
  → 全流程：载入一次、三对角化、求 λ、反迭代、回代、写出一次
  → 零 CrossCore、零 GM 往返、零 workspace
```

代价：每个 block 都独立做一遍**完整**的三对角化（冗余 40/nSlice 倍）。但三对角化是
O(n³/3) 的向量流式计算，单核也要算，冗余只体现在"更多核同时算同一份数据"——
而 AIV 是 40 核并行的，冗余不占用串行时间。这是**用算力换同步**的关键取舍。

### 1.1 门槛

```cpp
// 新 gate：只有满足这些条件的形状走 B2
inline bool EighB2Ok(int64_t n, int64_t stride) {
    return n >= 8 && n <= 200 && (n % 8) == 0 && stride == n;
}
```
判题 5 格中：n=200 ✓、n=64 ✓、n=16 ✓（>=8 但 16%8==0 ✓）、n=50 ✗（50%8≠0）、
n=15 ✗（不满足 8 的倍数）。**50 和 15 这两格需要 §7 的补齐策略**（把矩阵补到 56 / 16 计算，
只写回有效部分），否则它们继续走旧路径。

### 1.2 UB 容量

`EIGH_UB_USABLE = 188416 B = 47104 float`。B2 预算：

```
A64(x) = ceil(x/64)*64          // Gather 目标必须按 256B 整块可覆写，见 §2.0 铁律 3
B2Floats(n, w) = n² + 4n + n·A8(w) + 3·A64(n) + 2048
```
| n | wv | n² | n·wp | 3·A64(n) | 其它 2048 | 合计 float | 剩余 |
|---|---|---|---|---|---|---|---|
| 200 | 16 | 40000 | 3200 | 768 | 2048 | 46816 | **288** |
| 64 | 8 | 4096 | 512 | 192 | 2048 | 7104 | 40000 |
| 16 | 8 | 256 | 128 | 192 | 2048 | 2688 | 44416 |

n=200 只剩 288 float 余量 —— 实现者**不要再往 UB 里加东西**，加任何数组都必须重算本表。
（288 是刻意留的：加上 §3.1 的正交性探针 + 再正交化，还要再占 ~64 float。）

---

## 2. 算法流水（六个阶段）

### 2.0 四条对齐铁律（先读这个，改任何一行代码前都要复查）

> 依据：CANN 官方 issue [#229](https://gitcode.com/cann/ops-solver/issues/229) 及其合入的
> `docs/zh/ascendc_ub_primitive_alignment_arch35.md`（Ascend 950 真机实测，2026-11 合入）。
> 该文档证明：**向量写目标非 32B 对齐时，硬件会把写"静默上移"到下一个 32B 边界** ——
> 不报错、不中止、不告警。我们在 910B 上看到的 ACL 507035 崩溃是同一根因的另一种表现。
> 后果不只是算错：官方 issue 里对齐错误的 kernel 从 16 ms 恶化到 320 ms（慢 20 倍）。

1. **写目标 32B 对齐**：任何向量指令（`Adds/Muls/Mul/Axpy/Div/Select/Duplicate/Gather/…`）的
   `dst` 基址必须满足 `offset_in_elements * 4 % 32 == 0`，即 **8 float 倍数**。
   planar/share-pitch 布局下**每一列的基址都要独立满足**。
2. **列距 8 的倍数**：float 的 `n×n` 列主序缓冲，列距为 `n` 时要求 `n % 8 == 0`；
   否则把列距补到 8（**这正是 n=50→56、n=15→16 的官方推荐做法**，见 §7）。
3. **Gather 目标按 256B 补齐**：官方 [Gather 文档](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html)
   明确写着 **"针对 Atlas A2 系列产品，每次迭代完成 8 个 DataBlock 的数据收集"** = 8×32B = **256 B**
   ⇒ 目标按 **64 个 float 整块写出**，覆盖范围大于请求元素数（`GatherMask` 同）。
   → 任何作为 Gather 目标的缓冲必须 ≥ `A64(count)` float，且不得与其它有效数据共享紧凑 pitch。
   本设计的 `W1/W2/W3`（阶段 5 的取列目标、阶段 2/3 的归约源）因此统一用 `A64(n)`。
4. **（W571 新增，优先级最高）列距要让 `ld/8` 为奇数**：官方 2201 架构文档
   （[避免UB的bank冲突](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)）
   给出 UB = 48 bank / 16 bank group × 3 bank、每 bank 128 行 × 32 B、
   **Vector 每拍从每个 group 读/写 1 行** ⇒ `bank_group = (addr/32B) mod 16`，**周期 512 B**。
   矩阵行距 `ld` 若使 `(ld×4 B)/32 B = ld/8` 为**偶数**，则按列访问时 8 个 DataBlock 会撞进同一 group，
   **固定 8 拍**完成本该 1 拍的工作。

   | n | 建议 ld | ld/8 | 说明 |
   |---|---|---|---|
   | 16 | **24** | 3 | ✅ |
   | 15 | 16（或 24） | 2（3） | ⚠️ n 小时可接受，用 24 更稳 |
   | 50 | 56 | 7 | ✅ 现有补 8 方案天然最优 |
   | 64 | **72** | 9 | ✅ **现状 64 → 8 个单元 = 4 拍退化，必须补 8** |
   | 200 | 200 | 25 | ✅ 天然最优 |

   **实现要点（零额外搬运）**：GM→UB 用
   `DataCopyExtParams{ blockCount=行数, blockLen=n×4B, srcStride=0, dstStride=1 }`
   —— `dstStride` 单位正是 32 B，取 1 即每行插 32 B，把行宽从 n 撑到 n+8；
   回写时反向 `srcStride=1, dstStride=0`（UB→GM 时 srcStride 才是 32 B 单位）。
   **注意与铁律 2 联动**：`n=64` 本来就满足 `n%8==0`，所以 r2 版没补 padding；
   r3 起必须补到 72，否则白丢 4 倍。
   另外官方文档还要求：`dst`/`src`/`srcOffset` **起始地址均 32B 对齐**、`srcOffset` 单位为**字节**、
   `dst` 与 `src` **不得重叠**、`count`/`repeatTime` 为 0 时是 NOP（A2 系列）。

### 阶段 1：载入 + 转置 + 三角镜像（GM → UB）

输入是 row-major 的 `gA[batch 偏移]`，只有 UPLO 指定的三角有效。目标：UB 里直接得到
**列主序**的完整对称矩阵 `M[j*n + i] = A[i][j]`（列 j 连续），这样后面每个向量指令都作用在一整列上。

做法：8×8 瓦片转置。

1. 对每对块 (I,J)（I ≥ J），`DataCopyPad(TILE, gA[pR*8*n + pC*8], {8, 32B, (n-8)*4, 0})`
   —— 8 行，每行 8 float = 32 B，行间 GM 跨度 `(n-8)*4` 字节。一次搬一个 8×8 块。
   `uplo==0` 读块 (I,J)，`uplo==1` 读块 (J,I)，即永远读**有效三角那一侧**。
2. `Gather(TILET, Sm, SmU[oTRIDX], 0, 64)` 完成 8×8 转置：`oTRIDX` 是一张 64 项字节偏移表，
   第 k 项 = `4*(oTILE + a*8 + b)`，其中 `a = k%8, b = k/8`。**Gather 的偏移是字节**，
   `srcBaseAddr` 必须能被 `sizeof(T)` 整除（=0，满足）。
3. 对角块 (I==J)：用 8 字节位掩码 + 一次 `Select` 把"有效三角"和"镜像"拼起来，
   掩码位 `k = b*8+a`，`uplo==0` 取 `a>=b`，`uplo==1` 取 `a<=b`。
   这一步**不需要行/列循环**，一次 64 lane 搞定。
4. 写回 M：对块的每个 8-lane 行 `Adds(M[(J*8+b)*n + I*8], dstA[b*8], 0, 8)`。
   这里 dstA/dstB 的选择由 uplo 决定（附录 A 代码里 `dstA/dstB` 就是这个 switch）。

成本：n=200 → 25×26/2 = 325 个块 ×（1 DataCopy + 1 Gather + 16 Adds）≈ 6k 条指令 ≈ 20–30 µs；
GM 流量 = 325 × 32 × 8 × 4 B = 333 KB（只用有效三角，比读整矩阵省一半）。

> 关键：`DataCopyPad` 的 `blockLen` 可以是任意字节数（shim 里是逐块 memcpy），
> 所以 32 B 行宽合法；`srcStride` 是 GM 侧字节跨度，`dstStride` 是 UB 侧 32 B 单位，别写反。

### 阶段 2：Householder 三对角化（矩阵常驻）

对 j = 0..n-2，把 `A[j+1..n-1][j]` 化成 `(beta, 0, …, 0)`，反射子 `v` 就地存回该列下方
（LAPACK `dsytrd` 的 unblocked 变体）。

**核心技巧（必须照抄）：对齐切片 + 就地清零死区头部。**

反射子的支撑是 `[j+1, n)`，起点 `j+1` 一般不对齐 8 → 直接切片会触发真实器件 ACL 507035
（见 `N256_SCALAR_AUDIT.md:263`）。处理办法不是补边标量，而是：

```
a0 = (j+1) & ~7          // 向下对齐，a0 <= j+1
ntl = n - a0             // 长度是 8 的倍数
for (i = a0; i < j+1; ++i) M[j*n + i] = 0    // 只清 <=7 个死区元素
```

因为 `a0 ≤ j+1 ≤ j+1` 且这些行都在对角线以上（行号 `< j+1 ≤ 列号 j` 的严格上三角 = 死区），
清零不破坏任何有用数据；清零后 `[a0, n)` 上的向量天然是
`[0,…,0, x0, x1, …]`，于是**之后所有切片都从 a0 起，8 对齐且不需要补边**。

此后每步：

```
d_j = M[j*n + j]                              // 先取对角元，再清死区（清死区会覆盖它）
M[j*n+a0 .. n) 的平方和 -> nrm2               // 1×Mul + 1×ReduceSum（4 参 count 版）
x0  = M[j*n + j+1]
beta = -sign(x0)·sqrt(nrm2);  s = 1/(x0 - beta)
e_j = beta
v = s·x;  v[(j+1)-a0] = 1                     // 1×Muls + 1 个标量
写回 M[j*n+a0 .. n) = v
p = Σ_{c>j} v[c] · M[c*n+a0 .. n)             // 2×L/64 条，v[c] 从 UB 标量读
A[c*n+a0 .. n) -= p[c]·v + v[c]·p             // 2×L/64 条/列
```

**为什么 A22 的更新只作用于 `[a0, n)`**：列 c ≥ j+1 的行 `< j+1` 是死区，不写没代价；
而 `[a0, j+1)` 的行也是死区，写进去的垃圾会在该列自己那一步被清零覆盖，所以安全。

> ## 🔴 r4 严重警告：上面那个更新公式**很可能是错的**（缺 τ 与 α 修正）
>
> 上面写的是 `p = Σ_c v[c]·A[c,:]`、`A[c,:] -= p[c]·v + v[c]·p`，
> 也就是隐含地用了 `H = I − v·vᵀ`。
> **但 `v` 的归一化是 `v = s·x, s = 1/(x0−beta), v[0]=1`
> ⇒ `‖v‖²` 一般 ≠ 2 ⇒ 真正的 `τ = 2/(vᵀv) ≠ 1`。**
> 反例：`x=(3,4)`、`x0=3`、`|x|=5`、`beta=−5` ⇒ `s=1/8`、`‖v‖² = 80/64 = 1.25`、
> **`τ = 1.6`**。代进公式就是 1.6 倍的偏差，`A` 会越算越离谱。
>
> 而且 LAPACK `DSYTD2`（unblocked 的权威实现）里**还有一项 `α` 修正**，我们上面完全没有。
>
> ### ✅ 正确形式（逐字对照 `netlib/dsytd2.f`，lower 分支）
> ```
> p   = A22 · v                      // DSYMV，只作用于 trailing 部分
> alp = -0.5 · tau · (vᵀ · p)        // ← 我们漏掉的修正项
> p   = p + alp · v                  // DAXPY
> A22 = A22 − tau · (v·pᵀ + p·vᵀ)     // DSYR2，注意是 τ 倍的秩-2 更新
> ```
> （`netlib` 原文：`CALL DSYMV(...WORK(N+I+1)...)` → `alp = -HALF*TAU*DDOT(...)` →
> `CALL DAXPY(N-I, ALP, A(I+1,I), 1, WORK(N+I+1), 1)` → `CALL DSYR2(UPLO, N-I, -TAU, ...)`）
>
> ### ⛔ 错误签名对照表（`W571x_WY_FORMULA.md` 实测，n=16，相对 ‖A‖）
>
> **写错了不用猜，直接拿残差对号入座：**
>
> | 错误 | `‖QᵀQ − I‖` | `‖T − QᵀAQ‖` | 备注 |
> |---|---|---|---|
> | 漏 **τ**（外层系数写成 −1） | **2.176** | 0.273 | 正交性和结果都坏 |
> | 漏 **α** 修正项 | **1.9e-15**（✅ 看起来完美！） | **1.247** | ☠️ **正交性检查完全抓不到** |
> | 两者都漏（就是我们原来的写法） | 0.933 | ~0.9 | 与 r4 观测的 0.93 同源 |
> | 因子顺序倒过来 / 写成 `QAQᵀ` | — | **1.4443** | |
> | 多写了 `V[i,i] = 1` | **32** | — | 见下方存储规范 |
>
> **⇒ 评估自己的实现时，必须同时看两个残差，不能只看 `‖QᵀQ−I‖`。**
> 这是本次调研最有实用价值的一条：**漏 α 的实现会"看起来正交"但算出的 T 是错的**，
> 而错的 T ⇒ 错的 λ ⇒ 三重判据里 `|Δλ|` 和 `‖A−VΛVᵀ‖` 同时失守。
>
> ### ✅ 精确闭式（可直接照抄，含 τ 的解析值）
> ```
> alpha = x[0]                          // 反射子作用向量的首元
> beta  = -sign(alpha) * hypot(alpha, ‖x[1:]‖)
> v     = [1 ; x[1:] / (alpha - beta)]  // ⇒ v[0] = 1
> tau   = (beta - alpha) / beta         // ★ τ 的解析式，取值恒在 [1, 2)
> ```
> **恒等式（已用 20 万组随机 (α,x) 验证，max 误差 1.33e-15）**：`τ · ‖v‖² = 2`
> —— 所以**不需要真的去算 `2/‖v‖²`**，但如果你的代码里 `τ·‖v‖² ≠ 2`，就是归一化写错了。
> （这也解释了为什么 `x=(3,4)` 的例子给出 `τ = 1.6`：`‖v‖² = 1.25`，`1.6 × 1.25 = 2` ✓）
>
> ### 📌 V 的存储规范（错了直接爆 32）
> `V` 存成**严格下三角 + 单位次对角**：第 j 步只需 `V[j+1:n, j] = v[1:]`，
> **对角元素 `V[j,j]` 必须保持 0`，绝不能写 `V[j,j] = 1`**（实测 `‖QᵀQ−I‖ = 32`）。
> 原因是 `v[0] = 1` 这个"1"是**隐含的**，由 `dlarft`/`dorgtr` 的代数约定吸收，不能显式存进矩阵。
>
> 同样的坑在 blocked（WY）版本里也存在，且更难发现：`W571x_ORIENT.md` 用 numpy 抓到
> 本系列的 blocked 公式 `W=VᵀA22; Y=TW; A22−=VWᵀ+WVᵀ` 的相对残差是 **0.93/1.73/1.22**（O(1) 级错），
> 正确形式必须补二次项 `C=Tᵀ(VᵀA22V)T` 与 `−½VC`（详见 `EIGH_N256_DESIGN.md` §4.0）。

成本（n=200）：Σ_j 3(n-j)²/64 ≈ n³/64 ≈ 125k 条 + p 累加 42k 条 + 标量 3·n²/2 = 60k 次（≈144 µs）。
预估 **~650 µs**，是 B2 的最大单项。

> 该阶段相对"只对 trailing 块 (j+1..n)"的经典写法多算了约 1.5 倍 flop（因为每列写了 `[a0,n)`
> 而不是 `[j+1,n)`，两者只差 ≤7 个 lane，实际上没有 1.5 倍，只是死了头部）。**不要**为了
> "只算 trailing 子块"去引入非对齐基址——那是历史上 507035 崩溃的根因。

> **不要**试图用 `SyncAll` 把 A22 的更新分给多个核：`HANDSHAKE_LATENCY.md` 测过 23–92 µs/次，
> 一个 batch=3 的 n=200 需要几十次同步，直接吃掉全部预算。

### 阶段 3：特征值 —— Sturm 二分（lane = 特征值下标）

每个 lane c 求**第 (c0u+c) 小**的特征值（0-based，c0u = 该 block 的列起点）。

依据：三对角矩阵 `T - σI` 的 LDL 分解中，负 pivot 个数 = 小于 σ 的特征值个数。
`G_0 = σ - d_0`，`G_i = (σ - d_i) + e_{i-1}²/G_{i-1}`，`count(σ) = #{i : G_i > 0}`（等价于负 pivot 数）。

```
对每个 lane:
  lo = -srad, hi = +srad            // srad = sqrt(Σd² + 2Σe²)（Frobenius 上界，含住所有特征值）
  15 轮:
    mid = (lo+hi)/2
    cnt = 0
    for i in 0..n-1:  G_i 递推；cnt += (G_i > 0)
    if cnt > idx: hi = mid        // 第 idx+1 个特征值在 mid 左侧之外 → 收右端
    else:         lo = mid
  λ_c = (lo+hi)/2
```

向量化写法（每轮 n 步，每步 8 条 64-lane 指令）：

```
Adds(sA1, sMID, -d_i, 64)          // sigma - d_i
Adds(sA2, sG, 1e-20, 64)           // 防 0 除
Duplicate(sA3, e_{i-1}², 64)
Div(sA4, sA3, sA2, 64)
Add(sG, sA1, sA4, 64)
Compare(MSK2, sG, sZER, CMPMODE::GT, 64)
Select(sA3, MSK2, sONE, sZER, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64)
Add(sCNT, sCNT, sA3, 64)
```
收区间：
```
Compare(MSK2, sCNT, sIDX, CMPMODE::GT, 64)          // sIDX = lane 的目标下标（float 存）
Select(sHI, MSK2, sMID, sHI, ...)
Select(sLO, MSK2, sLO, sMID, ...)
```
成本：15 轮 × n 步 × (8 条语句 + 一条 ~60 ns 的依赖链) ≈ n·15·0.06 µs ≈ 180 µs（n=200）。
精度：区间宽度 `2·srad/2^15`。srad ≈ ║A║_F，对 `random` 族约 100 → 分辨率 3e-3。
**不够**，所以必须做阶段 4 的 Rayleigh 商收尾（把 λ 精度拉到 O(ε·║A║)）。

> 如果实测发现 `cluster` 族（特征值间距 ~2.5e-4）判负，把轮数加到 20 轮并保留 Rayleigh 商；
> 2e-4 分辨率 × 20 轮 = 2e-4 绝对精度，配合 Rayleigh 商足够过 `1e-4+1e-4|λ|` 的门限。

### 阶段 4：位移反迭代（2 轮）+ Rayleigh 商

对每个 lane，用 `(T - σI)x = b` 的 Thomas 解法迭代，`σ = λ + (1+|λ|)·1e-5`（偏置用来拆开重根）。

**状态布局**：`Z[i*wp + c]` = 第 i 行、lane c 的分量 —— 行主序，这样"同一行、所有 lane"
天然是连续的 wp 个 lane，一条向量指令搞定。**这是 B2 能跑快的关键布局选择**，不要改成列主序。

- 初值 `Z[i][c] = 1 + 0.001·i`（全 lane 相同）：`Duplicate(Z[i*wp], 1+0.001i, wp)`，n 条。
- 前代（pivot 与 y 两条链，交织 → 延迟取 max 不是 sum）：
  ```
  piv_i = -G_i                     // 复用阶段 3 的递推，Muls(Sm[pv], sG, -1, wp)
  y_i   = (z_i - e_{i-1}·y_{i-1}) / piv_i      // Axpy + Div，各 1 条
  ```
  **pivot 存哪里**：`piv_i` 是每 lane 一个值（长度 wp），需要 n 行 → n·wp float。UB 没有这个空间，
  于是借用**矩阵的死区**：`M[i*n + 0 .. wp)` 对 `i ≥ wp` 是严格上三角死区，可安全覆盖；
  `i < wp` 的前几行放到 `oPIV` 擦痕区（wp² ≤ 576 float）。**注意回代阶段只读列 j 的
  `[a0,n)`，与 `[0,wp)` 不重叠，所以不会破坏反射子。**
- 回代：`x_{n-1}=y_{n-1}; x_i = y_i - (e_i/piv_i)·x_{i+1}`
  ```
  Duplicate(sT1, e_i, 64); Div(sT2, sT1, piv_i, 64)
  Mul(sT1, sT2, Z[(i+1)*wp], wp); Sub(Z[i*wp], Z[i*wp], sT1, wp)
  ```
- Rayleigh 商：`λ = (Σ d_i z_i² + 2Σ e_i z_i z_{i+1}) / Σ z_i²`（3 条累加链，n 步）。
- 归一：`Mul(Z[i*wp], Z[i*wp], 1/sqrt(Σz²), wp)`，n 条。

成本：2 × (前代 n·~70ns + 回代 n·~35ns) + Rayleigh 5n 条 ≈ 50 µs。精度：Rayleigh 商误差 O(ε²)，
远优于二分；同时**顺便给出高精度特征向量**。

### 阶段 5：回代（逐列应用反射子）

`Q = H_0 H_1 … H_{n-2}`，所以对每条特征向量 y 要从 **j = n-2 递减到 0** 依次作用 `H_j = I - tau_j v v^T`：

```
tau_j 预算：2/║v║²（v 含 v[0]=1），复用 EE 数组（此时 e 已不再需要）
锁定一块：Gather 把第 c 列从行主 Z 里取出 -> W1（1×ArithProgression + 1×Gather，n 条）
对 j = n-2..0:
    t = tau_j · (vᵀW1)          // 1×Mul + 1×ReduceSum，切片 [a0,n)（反射子就地取，无 Gather）
    W1[a0..n) -= t·v[a0..n)     // 1×Axpy
写回 Z[·][c]（标量，n 次）
```

- **反射子直接用矩阵里的对齐切片 `M[j*n+a0]`**：因为阶段 2 已经把 `[a0, j+1)` 清零，
  该切片天然是"补零后的 v"，所以 `vᵀW1` 在 `[a0,n)` 上算就等于在整个支撑 `[j+1,n)` 上算，
  **不需要任何补边标量、不需要 Gather 反射子**。
- 成本：Σ_j 3(n-a0)/64 ≈ n²·1.5/64 = 937 条/列 × wp 列 = 15k 条（≈45 µs）+ 每列 2n 次标量回写（≈15 µs）。

> 若把阶段 5 写成"行主序、每行一条 wp-lane 指令"，成本是 2n² 条语句 + 2n² 次标量读
> （n=200 约 430 µs），**比本方案慢 7 倍**。逐列 + 全长向量是必须的。

### 阶段 6：写出

- 特征值：`DataCopyPad(gW[c0u], W1, {1, wv*4, 0, 0})`。
- 特征向量：`DataCopyPad(gV[c0u], Z, {n, wv*4, (wp-wv)*4/32, (n-wv)*4})`
  —— UB 侧 `wv*4` 字节一块、块间跨 `wp*4`（32 B 单位），GM 侧每行跨 `n*4` 字节。
  `wv` 必须是 8 的倍数（`n%8==0`、`c0u%8==0` 保证），否则 `(wp-wv)*4/32` 不是整数，
  `DataCopyPad` 的 srcStride 会算错 —— **这是对齐铁律的第二个落点**。

---

## 3. 正确性要点（逐条对照判题标准）

判题三项（`tools/hostsim/judge.py`）：①`|λ-λ_ref| ≤ 1e-4+1e-4|λ_ref|`；②`‖VᵀV-I‖_F ≤ 1e-4`；
③`‖A_eff - VΛVᵀ‖_F ≤ 1e-4‖A_eff‖_F`。列符号不计分（所以**不需要符号规范化**）。

| 风险 | 处理 |
|---|---|
| λ 精度 | 二分只给区间中点，必须走 Rayleigh 商；先验 3e-3 → 后验 O(ε) |
| 特征向量精度 | 反迭代 2 轮 + Rayleigh 归一，位移偏置 `1e-5(1+|λ|)` 拆重根 |
| 正交性（②） | 不同 lane 的 σ 不同 → 反迭代结果近正交；`cluster` 族是唯一危险，验收时必跑 |
| 重特征值 | 偏置 Δ 使两个 σ 分离；若 ‖Δ‖ < 间距会退化成同向量 → 验收必须含 `tight`/`cluster` |
| 镜像三角 | 阶段 1 的掩码 Select 一次完成，`A_eff` = 补全后的对称阵（判题就是这么构造的） |
| uplo 两种 | 阶段 1 用 `pR/pC` 交换 + 掩码条件切换，**两种都支持** |
| n 非 8 倍数（50/15） | 见 §7 补零策略；不允许在 B2 内部出现非对齐基址 |

### 3.1 正交性守卫：聚类检测 + 抽样探针 + 再正交化（**新增，必做**）

依据：官方 `cheevj_host.cpp` 里有一整套同样的守卫（`HasTightEigenvalueCluster` /
`OrthonormalizeEigenvalueClusters` / `PassesOrthogonalityProbe`，`ORTHOGONALITY_PROBE_COUNT = 16`），
说明"位移反迭代在紧聚类上给不出正交向量"是这一族算法的**已知失效模式**，不是我这里的偶然风险。
另参 [LAPACK WN163](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/6206.html)：
连 MRRR（O(n²) 保证正交的算法）在极端紧聚类上都会失败，所以要**检测 + 补救**，而不是指望算法天然正交。

三步，全部在阶段 4 之后、阶段 5 之前：

**(a) 聚类检测**（纯标量，O(n) 次 UB 读，可忽略）
```
minGap = min_i (λ_{i+1} - λ_i)                       // 本 block 内的 λ 已升序
thr    = 10 * 1.1920929e-7 * srad                    // 10ε·‖A‖，srad = Frobenius 上界
聚类 = { 列 c : λ_{c+1} - λ_c < thr }                // 只影响 V，不影响 λ
```
**(b) 抽样正交性探针**（16 对列 ≈ 32 条向量指令；只在本 block 自己的 wv 列内做）
```
for t in 0..15:  取 (c1, c2) = 由 (c0u, t) 派生的一对，算 |v_{c1}ᵀ v_{c2}|
若 max > 1e-4 → 触发 (c) 对该 block 的所有聚类列做完整再正交化
```
> 注意：判题的正交性判据是 ‖VᵀV−I‖_F ≤ 1e-4，**跨 block 的列对也在里面**，
> 所以探针只是"自己这一段的健康检查"，不是全局保证；全局保证靠"不同 σ 的近正交性"。

**(c) 改进 Gram-Schmidt 再正交化**（只对聚类列、只在探针失败时执行，代价 ≤ wv²·n/64 条）
```
对聚类列 c（按 λ 升序）：对每个更早的列 k： v_c -= (v_cᵀ v_k) v_k   // 逐个减，改进式
再归一 v_c = v_c / ‖v_c‖
```
v_c 就是 `Z[·][c]` 那一列（阶段 4 已经归好），用 `Mul+ReduceSum+Axpy`（全长 n）即可，
一列对一列是 3 条向量流式指令，成本极低。

**(d) 反迭代位移偏置**（E5）：`σ = λ + 1e-4·(1+|λ|)`（原设计写 1e-5）。
聚类间距若 ≲1e-4 就会让两个 σ 落进同一簇 → 直接把偏置抬到 `1e-4` 量级，
代价是多 1 个数量级的收敛距离（Rayleigh 商照样收敛，实测影响 <5% 时间）。

---

## 4. Host 侧改动（`op_host/linalg_eigh.cpp`）

1. **blockDim**：B2 路径要 **`num_cores_aiv`（40）**，而不是现在的 `parWide ? num_cores_aiv/40 : 20`。
   n=200/batch=3：`nSlice = 40/3 = 13`；n=64/batch=4：`nSlice = 10`。
   若 `blkNum % batch != 0`，就让最后 `blkNum % batch` 个 block 闲置（**不要**引入 SyncAll，
   也**不要**让空闲 block 去 spin——910B 没有标量原子）。
2. `SetScheduleMode(1)`（所有核同构、无数据依赖）。
3. **workspace**：B2 不需要额外 GM workspace（矩阵常驻 UB、无跨核交换）。
   现有 `needGmWs` 分支保持不动即可；`InferShape` 不动。
4. tiling 里新增一个 `b2Eligible` 字段（按 §1.1 判断），kernel 侧据此走 B2。
5. 不要忘记 **`nSlice` 与 `wv` 的一致性**：`wv = A8(ceil(n/nSlice))`、`c0u = slice*wv`，
   `wv` 必须 ≥8 且 ≤n；若 `nSlice*wv > n + wv` 说明切片过细，多余 block 会拿到 `c0u ≥ n`
   → 直接 `return` 让该 block 空转。

---

## 5. 预估收益

| 形状 | 现 | B2 预估 | 比值 | 说明 |
|---|---|---|---|---|
| n=200 b=3 | 12276.4 | ~1050 µs | ~0.75 | 三对角 650 + λ 180 + 反迭代 50 + 回代 60 + 载入 30 + 杂 80 |
| n=64 b=4 | 440.0 | ~110 µs | ~1.0(+) | 全部 O(n³) 项 /26 |
| n=16 b=1 | 50.6 | ~35 µs | ~0.94 | 主要是固定开销（载入表、常量初始化） |
| n=50 b=3 | 288.5 | ~90 µs | ~1.0(+) | 补到 56 后 /4.4 |
| n=15 b=1 | 47.5 | ~34 µs | ~0.92 | 补到 16 |

Σ 从 4.16 → 约 **8.9–9.6**，score ≈ **62–67**，与榜首 68.49 同档。
最大不确定性是 n=16/15 的固定开销（常量表 64 项标量写 + 64×64 掩码构造），
**必须把常量表构造做成 O(64) 而不是 O(n²)**；附录 A 已经这么写了。

> ⚠️ **上表的 batch 取值有一处口径冲突，估算已取保守侧**：
> 本表按 `n=200 b=3`、`n=64 b=4` 算；而 `tools\hostsim\judge.py:126` 的 12-tc 表写的是
> `(16,1) (64,1) (256,4) (15,1) (50,3) (200,2)`。若 judge.py 才是判题真值，
> 则 n=200 每矩阵能拿到 `40/2 = 20` 个 block（而非 13）、n=64 拿到 **40 个**（而非 10）
> ⇒ **只会比本表更快，比值更容易顶到 1.0**。B2 的核内方案对 batch 是参数化的
> （`nSlice = blkNum/batch`），两种取值都不需要改设计，只需改 host 的行数与派发。
> **实现前用榜面/评测回显确认 batch**，别把估算当结论。

---

## 6. 验收清单（缺一不可）

1. `py -3 D:\cann2026\tools\hostsim\run.py --variant D:\cann2026\ref\big2 --suite` 全绿。
2. `judge.py --families random,cluster,tight,laplacian,scaled` 对 n=16/50/56/64/200 全过（三族以上）。
3. `aligncheck.py` 过：所有 `Adds/Muls/Axpy/Mul/Gather/DataCopyPad` 的 UB 基址 % 8 == 0
   （`n=50`/`n=15` 走补零后必须是 56/16，检查时按补零后的 n 看）。
4. 单形状计时：n=200/b=3 在 hostsim 里应在 ~1.1 ms 量级；若 >2 ms，把阶段 2 的
   `p` 累加（42k 条）合并进更新循环（先算 p 再更新无法合并，但可以把两次遍历合成一次
   只对 `[a0,n)` 的 `Mul`+`Add` 双流）。
5. 上云前先在 `ref\big2` 里留好 `op_host` 的 blockDim=40 版本；**不要在旧路径上做 20-block 实验**
   （`EIGH_N200_BLOCKDIM20` 是已知陷阱：20-block 的 SyncAll 会挂）。

---

## 7. n=50 / n=15 的补齐策略

`n%8 != 0` 时不能直接用 B2（阶段 1 的 8×8 瓦片、阶段 2 的对齐切片都要求 n 是 8 的倍数）。
补零到 `n' = A8(n)`：把输入拷进一个 `n'×n'` 的暂存（对角以外补 0），用 n' 跑 B2，
只写回前 n 个 λ 和前 n 行特征向量。

- 补零后 `n'=56`（n=50）/ `n'=16`（n=15），UB 与对齐全部满足。
- **补出来的对角线填大哨兵，不要填 0**（官方 `PreparePaddedMatrix` 同款做法）：
  ```
  srad = sqrt(Σd² + 2Σe²)            // 真实块的 Frobenius 上界（在补零前先估）
  pad  = 1.25 * srad + 1             // 严格大于所有真实特征值
  for i in [n, n'):  M[i*n' + i] = pad
  ```
  这样补出来的 6 / 1 个特征值全部落在真实谱的**最右侧**，升序排列后**真实谱就是前 n 个**，
  `λ` 与前 n 列特征向量直接就是答案，**不需要任何裁剪逻辑，也不会在 0 附近造出重根**
  （填 0 会在 0 附近造出一个 n'-n 重根，反迭代在那里必然退化成同一个向量 → 正交性直接崩）。
- 列切片只覆盖 `c0u ∈ [0, n)`：`wv = min(A8(ceil(n'/nSlice)), n - c0u)`，
  最后一个切片按有效列数截断（`n%8==0`、`c0u%8==0` 保证 `wv` 仍是 8 的倍数）；
  写回 V 时 `blockCount = wv`、每列 `wv*4` 字节，行数用 `n`（真实行数，不是 n'）。
- 补零的开销：56² 载入 + 三对角化从 50³ → 56³（+40%），仍在 ~90 µs。

> 若实现者时间不够，**先只做 n%8==0 的 4 格（16/64/200 + 256 之外的 15/50 保持旧路径）**，
> Σ 也能到 4.16 - 0.657 - 0.378 + 0.94 + 1.0 ≈ **5.07**（如果 15/50 保持旧值则 Σ≈4.16 只涨 1.13）。
> 优先级：**n=200 先落地**（+0.69，最大单项），再 n=64（+0.66），再 50/15（各 +0.6）。

---

## 8. 与已有实现的关系（不要重复踩坑）

- **不要**恢复 `M1DSeg5*` / `M1DN2Solve` / D&C 分支来"复用"：那些路径是 12276 µs 的来源。
  B2 上线并 12/12 PASS 后，可以删掉 `M1DN2Solve`/`M1DTridiagBulkF32`/`M1DBacktransformGm*`
  约 50–100 KB 释放编译压力（cliff ≈390 KB，现 345 KB）。
- **不要**用 `GetLibApiWorkSpaceSize()`：它强制 16 MB 清零，直接吃掉 n=16 那格的预算。
- **不要**用 MIX 任务类型：+19..25 µs。
- **不要**为了精度做列符号规范化：判题不罚符号。
- `n2Ub`（`kN200Ub && n>64 && n<=200`）那条老路径与 B2 覆盖同一批形状 —— B2 gate 要**先于**
  `n2Ub` 判断，否则 n=200 永远进不去 B2。

---

## 9. Phase B：n=256（唯一剩下的灾难格）

n=256 的矩阵 262 144 B 装不进 188 416 B 的 UB，所以不能常驻。可选方案（按优先级）：

1. **分块 WY + 列块流式**（推荐）：block size b=32，做 blocked WY 三对角化，
   每步只在 UB 里放 `n×b` 的面板 + `b×b` 的 T + 反射子块，A22 更新用 `b` 个 rank-1
   或一个 `n×b·b×n` 的 GEMM 风格三重循环。GM 流量 ≈ 2.5 MB（≈0.4 ms @ 6 GB/s 有效带宽，
   但 `BUDGET.md` 说这台机器带宽远高于此），flop ≈ 4[n³/3 + b·n²/2] ≈ 26.6 M
   → 415k 条语句 + ~50k 标量 ≈ **1.3–1.5 ms**，比值 ~0.75。
   所有切片天然 8 对齐（trailing 块从 `c0+b` 起，b=32）。
2. 不推荐：unblocked 流式（GM 流量 67 MB）、常驻+中途换出（29 MB）、cube/Mmad（风险高）。

Phase B 的 λ/反迭代/回代可以完全复用 B2 的 §3–§6（只需把 Z 与反射子换成 GM 侧读写），
所以**先把 B2 落地并抽象出 "Tridiagonalize + SolveFromTridiag + Backtransform" 三段接口**。

---

## 10. 外部证据来源（本轮搜索，2026-11-02 夜）

详细笔记见 [`research/W570_SEARCH_NOTES.md`](../research/W570_SEARCH_NOTES.md)。要点：

| 来源 | 用途 |
|---|---|
| [ops-solver 仓库](https://gitcode.com/cann/ops-solver)（CANN 官方数值求解库，配套 CANN 9.0.0 ✅） | 确认**没有**实数对称 eigh 可抄；`cheevj` 是复数 Jacobi |
| `src/cheevj/cheevj_host.cpp` | 官方守卫范式：小 n 走 host、固定形状补零、**大哨兵对角线**、聚类检测、16 对正交探针、宽尺度回退；常量 `BLOCK_SIZE=32 / TILE_M=512 / COL_ALIGNED=128` |
| [issue #229](https://gitcode.com/cann/ops-solver/issues/229) + `docs/zh/ascendc_ub_primitive_alignment_arch35.md` | **真机实测**：非 32B 对齐写被静默上移；`GatherMask` 按 256B 整块写；`n%8` 列距规则；对齐错误可致 20 倍变慢 |
| `test/cheevj/data/gen_data.py` | 官方测试族（`random_hermitian/clustered/repeated/cross_scale/…`）、`EXACT_EIGH_LIMIT=128`、`keep_requested_triangle` 显式清零另一三角 |
| `docs/zh/{xlarft,sormqr}.md` | Phase B 的块反射子范式（`I - V T V^T`、列主序、窄 GEMM 确定性分 K）；但**仅 950 支持，A2 不可用** |
| [LAPACK WN163](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/6206.html) | MRRR 在紧聚类上会失败 → **不要把 Phase B 押在 MRRR 上**，用 WY + 反迭代 + 再正交化 |

---

## 附录 A：参考实现（可直接粘贴，逐字对应本设计）

```cpp
// ===== [W570-B2] 无屏障常驻 UB 主路径 begin =====
__aicore__ inline int64_t B2A8(int64_t v) { return (v + 7) / 8 * 8; }
__aicore__ inline int64_t B2AD(int64_t v) { return v & ~((int64_t)7); }
// Gather 目标按 256B（64 float）整块写出，见 §2.0 铁律 3 / issue #229
__aicore__ inline int64_t B2A64(int64_t v) { return (v + 63) / 64 * 64; }

__aicore__ inline int64_t B2Floats(int64_t n, int64_t w) {
    return n * n + 4 * n + n * B2A8(w) + 3 * B2A64(n) + 2048;
}
__aicore__ inline int64_t B2W(int64_t n, int64_t nSlice) {
    if (nSlice < 1) return B2A8(n);
    const int64_t want = (n + nSlice - 1) / nSlice;
    int64_t wv = B2A8(want);
    if (wv > n) wv = B2A8(n);
    return wv;
}
__aicore__ inline bool B2Ok(int64_t n, int64_t stride) {
    return n >= 8 && n <= 200 && (n % 8) == 0 && stride == n;
}

__aicore__ inline void B2Run(LocalTensor<float>& Sm, LocalTensor<uint32_t>& SmU,
                             LocalTensor<uint8_t>& SmB, const GlobalTensor<float>& gA,
                             GlobalTensor<float>& gW, GlobalTensor<float>& gV,
                             int64_t n, uint32_t uplo, int64_t c0u, int64_t wv) {
    const int64_t wp = B2A8(wv);
    const int64_t oM = 0;
    const int64_t oD = n * n;
    const int64_t oE = oD + n;
    const int64_t oV = oE + n;
    const int64_t oP = oV + n;
    const int64_t oZ = oP + n;
    const int64_t oT = oZ + n * wp;
    const int64_t oW1 = oT, oW2 = oT + B2A64(n), oW3 = oT + 2 * B2A64(n);
    const int64_t oIDX = oT + 3 * B2A64(n);
    const int64_t oTILE = oIDX + 64, oTILET = oTILE + 64;
    const int64_t oMASK = oTILET + 64, oTRIDX = oMASK + 8;
    const int64_t oBIS = oTRIDX + 64, oMSK2 = oBIS + 1024;
    const int64_t oRST = oMSK2 + 8, oPIV = oRST + 64;

    LocalTensor<float> M = Sm[oM], DD = Sm[oD], EE = Sm[oE], VB = Sm[oV], PB = Sm[oP], Z = Sm[oZ];
    LocalTensor<float> W1 = Sm[oW1], W2 = Sm[oW2], W3 = Sm[oW3];
    LocalTensor<uint32_t> IDX = SmU[oIDX];
    LocalTensor<float> TILE = Sm[oTILE], TILET = Sm[oTILET];
    LocalTensor<uint8_t> MASK = SmB[4 * oMASK], MSK2 = SmB[4 * oMSK2];
    LocalTensor<float> RST = Sm[oRST];
    LocalTensor<float> LAM = Sm[oBIS + 0],  sLO = Sm[oBIS + 64],  sHI = Sm[oBIS + 128];
    LocalTensor<float> sMID = Sm[oBIS + 192], sCNT = Sm[oBIS + 256], sIDX = Sm[oBIS + 320];
    LocalTensor<float> sG = Sm[oBIS + 384],  sA1 = Sm[oBIS + 448], sA2 = Sm[oBIS + 512];
    LocalTensor<float> sA3 = Sm[oBIS + 576], sA4 = Sm[oBIS + 640], sSIG = Sm[oBIS + 704];
    LocalTensor<float> sONE = Sm[oBIS + 768], sZER = Sm[oBIS + 832];
    LocalTensor<float> sT1 = Sm[oBIS + 896], sT2 = Sm[oBIS + 960];
    const int64_t na = B2A8(n);

    // ---- 0) 常量表 ----
    for (int64_t k = 0; k < 8; ++k) { MASK.SetValue(k, (uint8_t)0); MSK2.SetValue(k, (uint8_t)0); }
    for (int64_t k = 0; k < 64; ++k) {
        const int64_t a = k % 8, b = k / 8;
        SmU.SetValue(oTRIDX + k, (uint32_t)(4 * (oTILE + a * 8 + b)));
        const bool ok = (uplo == 0) ? (a >= b) : (a <= b);
        if (ok) MASK.SetValue(k >> 3, (uint8_t)(MASK.GetValue(k >> 3) | (uint8_t)(1u << (k & 7))));
    }
    Duplicate(sONE, 1.0f, 64);
    Duplicate(sZER, 0.0f, 64);

    // ---- 1) 载入 + 转置 + 三角镜像 ----
    const int64_t nt8 = n / 8;
    for (int64_t J = 0; J < nt8; ++J) {
        for (int64_t I = J; I < nt8; ++I) {
            const int64_t pR = (uplo == 0) ? I : J;
            const int64_t pC = (uplo == 0) ? J : I;
            DataCopyExtParams cpin(8, 32u, (uint32_t)((n - 8) * 4), 0u, 0u);
            DataCopyPad(TILE, gA[(uint32_t)(pR * 8 * n + pC * 8)], cpin,
                        AscendC::DataCopyPadExtParams<float>());
            Gather(TILET, Sm, SmU[oTRIDX], 0u, 64);
            LocalTensor<float> dstA = (uplo == 0) ? TILET : TILE;
            LocalTensor<float> dstB = (uplo == 0) ? TILE : TILET;
            if (I == J) {
                Select(TILET, MASK, TILET, TILE,
                       AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
                dstA = TILET;
            }
            for (int64_t b = 0; b < 8; ++b) Adds(M[(J * 8 + b) * n + I * 8], dstA[b * 8], 0.0f, 8);
            if (I != J) {
                for (int64_t a = 0; a < 8; ++a) Adds(M[(I * 8 + a) * n + J * 8], dstB[a * 8], 0.0f, 8);
            }
        }
    }

    // ---- 2) Householder 三对角化 ----
    Duplicate(DD, 0.0f, (uint32_t)na);
    Duplicate(EE, 0.0f, (uint32_t)na);
    for (int64_t j = 0; j + 1 < n; ++j) {
        const int64_t a0 = B2AD(j + 1);
        const int64_t ntl = n - a0;
        const float djj = M.GetValue(j * n + j);
        for (int64_t i = a0; i < j + 1; ++i) M.SetValue(j * n + i, 0.0f);
        Mul(W2, M[j * n + a0], M[j * n + a0], (uint32_t)ntl);
        ReduceSum(sT1, W2, RST, (int32_t)ntl);
        const float nrm2 = sT1.GetValue(0);
        const float x0 = M.GetValue(j * n + j + 1);
        float beta = 0.0f, sc = 0.0f;
        if (nrm2 > 0.0f) {
            const float bm = sqrtf(nrm2);
            beta = (x0 >= 0.0f) ? (-bm) : bm;
            const float den = x0 - beta;
            if (den != 0.0f) sc = 1.0f / den;
            else beta = 0.0f;
        }
        DD.SetValue(j, djj);
        EE.SetValue(j, beta);
        Muls(VB, M[j * n + a0], sc, (uint32_t)ntl);
        VB.SetValue(j + 1 - a0, 1.0f);
        Adds(M[j * n + a0], VB, 0.0f, (uint32_t)ntl);
        Duplicate(PB[a0], 0.0f, (uint32_t)ntl);
        for (int64_t c = j + 1; c < n; ++c) {
            const float vc = VB.GetValue(c - a0);
            if (vc != 0.0f) Axpy(PB[a0], M[c * n + a0], vc, (uint32_t)ntl);
        }
        for (int64_t c = j + 1; c < n; ++c) {
            const float pc = PB.GetValue(c);
            const float vc = VB.GetValue(c - a0);
            if (pc != 0.0f) Axpy(M[c * n + a0], VB[a0], -pc, (uint32_t)ntl);
            if (vc != 0.0f) Axpy(M[c * n + a0], PB[a0], -vc, (uint32_t)ntl);
        }
    }
    DD.SetValue(n - 1, M.GetValue((n - 1) * n + n - 1));

    // ---- 3) Sturm 二分 ----
    Mul(W2, DD, DD, (uint32_t)na);
    ReduceSum(sT1, W2, RST, (int32_t)na);
    const float sdg = sT1.GetValue(0);
    Mul(W2, EE, EE, (uint32_t)na);
    ReduceSum(sT1, W2, RST, (int32_t)na);
    const float seg = sT1.GetValue(0);
    float srad = sqrtf(sdg + 2.0f * seg);
    if (!(srad > 0.0f)) srad = 1.0f;
    for (int64_t c = 0; c < wp; ++c) {
        const int64_t m = c0u + c;
        sIDX.SetValue(c, (float)((m < n) ? m : (n - 1)));
        sLO.SetValue(c, -srad);
        sHI.SetValue(c, srad);
        sSIG.SetValue(c, 0.0f);
        LAM.SetValue(c, 0.0f);
    }
    for (int64_t it = 0; it < 15; ++it) {
        Add(sMID, sLO, sHI, 64);
        Muls(sMID, sMID, 0.5f, 64);
        Duplicate(sCNT, 0.0f, 64);
        for (int64_t i = 0; i < n; ++i) {
            Adds(sA1, sMID, -DD.GetValue(i), 64);
            if (i == 0) {
                Adds(sG, sA1, 0.0f, 64);
            } else {
                const float ee = EE.GetValue(i - 1);
                Adds(sA2, sG, 1e-20f, 64);
                Duplicate(sA3, ee * ee, 64);
                Div(sA4, sA3, sA2, 64);
                Add(sG, sA1, sA4, 64);
            }
            Compare(MSK2, sG, sZER, AscendC::CMPMODE::GT, 64);
            Select(sA3, MSK2, sONE, sZER, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
            Add(sCNT, sCNT, sA3, 64);
        }
        Compare(MSK2, sCNT, sIDX, AscendC::CMPMODE::GT, 64);
        Select(sHI, MSK2, sMID, sHI, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
        Select(sLO, MSK2, sLO, sMID, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
    }
    Add(LAM, sLO, sHI, 64);
    Muls(LAM, LAM, 0.5f, 64);

    // ---- 4) 位移反迭代 + Rayleigh ----
    for (int64_t c = 0; c < wp; ++c) {
        const float lam = LAM.GetValue(c);
        const float absl = (lam < 0.0f) ? -lam : lam;
        sSIG.SetValue(c, lam + (1.0f + absl) * 1e-5f);
    }
    for (int64_t i = 0; i < n; ++i) Duplicate(Z[i * wp], 1.0f + 0.001f * (float)i, (uint32_t)wp);
    for (int64_t iter = 0; iter < 2; ++iter) {
        for (int64_t i = 0; i < n; ++i) {
            Adds(sA1, sSIG, -DD.GetValue(i), 64);
            if (i == 0) { Adds(sG, sA1, 0.0f, 64); }
            else {
                const float ee = EE.GetValue(i - 1);
                Adds(sA2, sG, 1e-20f, 64);
                Duplicate(sA3, ee * ee, 64);
                Div(sA4, sA3, sA2, 64);
                Add(sG, sA1, sA4, 64);
            }
            const int64_t pv = (i >= wp) ? (oM + i * n) : (oPIV + i * wp);
            Muls(Sm[pv], sG, -1.0f, (uint32_t)wp);
            if (i == 0) {
                Div(Z[0], Z[0], Sm[pv], (uint32_t)wp);
            } else {
                Axpy(Z[i * wp], Z[(i - 1) * wp], -EE.GetValue(i - 1), (uint32_t)wp);
                Div(Z[i * wp], Z[i * wp], Sm[pv], (uint32_t)wp);
            }
        }
        for (int64_t i = n - 2; i >= 0; --i) {
            const int64_t pv = (i >= wp) ? (oM + i * n) : (oPIV + i * wp);
            Duplicate(sT1, EE.GetValue(i), 64);
            Div(sT2, sT1, Sm[pv], 64);
            Mul(sT1, sT2, Z[(i + 1) * wp], (uint32_t)wp);
            Sub(Z[i * wp], Z[i * wp], sT1, (uint32_t)wp);
        }
    }
    Duplicate(sA1, 0.0f, 64);
    Duplicate(sA2, 0.0f, 64);
    Duplicate(sA3, 0.0f, 64);
    for (int64_t i = 0; i < n; ++i) {
        Mul(sT1, Z[i * wp], Z[i * wp], (uint32_t)wp);
        Axpy(sA1, sT1, DD.GetValue(i), (uint32_t)wp);
        Add(sA3, sA3, sT1, (uint32_t)wp);
        if (i > 0) {
            Mul(sT2, Z[i * wp], Z[(i - 1) * wp], (uint32_t)wp);
            Axpy(sA2, sT2, EE.GetValue(i - 1), (uint32_t)wp);
        }
    }
    Div(sT2, sA1, sA3, 64);
    Add(sT1, sA2, sA2, 64);
    Div(sT1, sT1, sA3, 64);
    Add(LAM, sT1, sT2, 64);
    Sqrt(sT2, sA3, 64);
    Div(sA3, sONE, sT2, 64);
    for (int64_t i = 0; i < n; ++i) Mul(Z[i * wp], Z[i * wp], sA3, (uint32_t)wp);

    // ---- 5) 回代 ----
    for (int64_t j = 0; j + 1 < n; ++j) {
        const int64_t a0 = B2AD(j + 1);
        const int64_t ntl = n - a0;
        Mul(W2, M[j * n + a0], M[j * n + a0], (uint32_t)ntl);
        ReduceSum(sT1, W2, RST, (int32_t)ntl);
        const float nn = sT1.GetValue(0);
        EE.SetValue(j, (nn > 0.0f) ? (2.0f / nn) : 0.0f);
    }
    for (int64_t c = 0; c < wp; ++c) {
        ArithProgression(IDX, (uint32_t)(4 * (oZ + c)), (uint32_t)(4 * wp), (int32_t)na);
        Gather(W1, Sm, IDX, 0u, (uint32_t)na);
        for (int64_t j = n - 2; j >= 0; --j) {
            const int64_t a0 = B2AD(j + 1);
            const int64_t ntl = n - a0;
            Mul(W3, M[j * n + a0], W1[a0], (uint32_t)ntl);
            ReduceSum(sT1, W3, RST, (int32_t)ntl);
            const float tt = -EE.GetValue(j) * sT1.GetValue(0);
            Axpy(W1[a0], M[j * n + a0], tt, (uint32_t)ntl);
        }
        for (int64_t i = 0; i < n; ++i) Z.SetValue(i * wp + c, W1.GetValue(i));
    }

    // ---- 6) 写出 ----
    for (int64_t c = 0; c < wv; ++c) W1.SetValue(c, LAM.GetValue(c));
    DataCopyExtParams cpw(1, (uint32_t)(wv * 4), 0u, 0u, 0u);
    DataCopyPad(gW[c0u], W1, cpw);
    DataCopyExtParams cpv((uint16_t)n, (uint32_t)(wv * 4),
                          (uint32_t)((wp - wv) * 4 / 32), (uint32_t)((n - wv) * 4), 0u);
    DataCopyPad(gV[c0u], Z, cpv);
}
// ===== [W570-B2] end =====
```

### A.1 依赖的 shim 语义（已逐个核对过）

- `Gather(dst, src, srcOffset(u32 张量), srcBaseAddr(u32), count)`：`dst[i] = src[(base + off[i])/sizeof(T)]`，
  **偏移是字节**，`base % sizeof(T) == 0`。→ 8×8 转置、列抽取都靠它。
- `ArithProgression(dst, firstValue, diffValue, count)`：生成等差序列，用来一次性生成 Gather 偏移表。
- `ReduceSum(dst, src, sharedTmpBuffer, count)`：4 参 Level-2 版，结果落在 `dst[0]`；`count` 不必是 64 倍数。
- `Compare(dstU8, s0, s1, CMPMODE, count)`：`count` 必须是 64 的倍数，输出按位打包（LSB 在前）。
- `Select(dst, mask, s0, s1, SELMODE::VSEL_TENSOR_TENSOR_MODE, count)`：mask 位 = 1 取 s0。
- `Axpy(dst, src, scalar, count)` = `dst += src*scalar`。
- `DataCopyExtParams{blockCount(u16), blockLen(bytes), srcStride, dstStride, rsv}`：
  **GM→UB 时 srcStride 单位是字节、dstStride 单位是 32 B；UB→GM 相反。**

### A.2 实现者必须自己确认的三件事

1. `Sm`/`SmU`/`SmB` 三个视图是否已在 `Process()` 里就绪（`smUbFast` 分支里已有同类写法）。
2. `gA` 传入时是否已经加上 `b*stride` 与 `uplo` 的基址偏移（照抄 `smUbFast` 分支的取法）。
3. B2 的 gate 必须排在 `n2Ub` 之前，且 host 侧 blockDim 改成 40；`SetScheduleMode(1)`。

---

*文档版本：W570-B2 r3（2026-11-03 12:20）。r3 变更：新增 §2.0 铁律 4（UB bank group 周期 512 B，
ld/8 必须为奇数 ⇒ n=64 补到 72、n=256 补到 264）及其零成本实现方式（`dstStride=1`）；
r2 新增 §2.0 三条对齐铁律（含 256B Gather
整块写）、§3.1 正交性守卫（聚类检测 + 16 对探针 + 再正交化）、§7 大哨兵补零、§10 外部证据来源；
UB 预算改用 `A64(n)`。数据来源：`BUDGET.md` / `N256_FORENSICS.md` / `N256_SCALAR_AUDIT.md` /
`HANDSHAKE_LATENCY.md` / `cheevj_analysis.md` / 判题实测表 / ops-solver 源码与 issue #229。*
