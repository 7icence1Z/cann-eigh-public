# LIT_STURM_FAST — 最快的 Sturm 计数怎么做？能不能既快又不塌？

> 检索日期：2026-11-04　｜　检索人：文献检索型研究代理
> 目标平台：Ascend 910B（fp32 实数对称 `eigh`，三对角阶段 n ≤ 256）
> 现状（用户已实测，本文直接采信）：每行 3 条向量语句（含 1 个 `Div`），15 轮二分；n=50 λ 相 23.79 µs、n=64 34.73 µs；加地板 `PM[i] += 1e-30f` 修好 ±10 计数偏差但涨 40~50%。
> 判据：`|Δλ| ≤ 1e-4 + 1e-4|λ|`。

**引用规则**：每条结论带 `URL + 年份 + 来源`。带 `[原文]` 的是逐字抄录，带 `[推导]` 的是本文基于已引文献的推演（**已标明，非文献原话**），带 `[未证实]` 的进 §8。**没有编造任何论文、作者、DOI 或数字。**

**本轮实际读过的原文**（全部经 `pdftotext -layout -enc UTF-8` 或源码直读，未使用 Acrobat）：
DDR ETNA 1995 全文 34 页｜LAWN 172 全文｜LAWN 163（MRRR）｜Volkov–Demmel UCB/EECS-2007-179 全文｜Huang 1974 CAC-109 全文｜IJHPCA 2024 全文｜Lessig GPU 讲义｜LAPACK `dlaebz.f`/`dlarrb.f`/`dlaneg.f`/`dsteqr.f`/`dsterf.f`/`dstebz.f` 源码｜LAPACK Users' Guide node70。

---

## §0 七行摘要

1. **最快的 Sturm 计数每行几条指令**：**5 个 ALU 操作 = 2 个减 + 1 个除 + 1 个符号判定 + 1 个累加**（LAPACK `DLANEG` 是 4 个：加/除/FMA/比较累加）。我们现在这 3 条向量语句（含 1 个 `Div`）**已经踩在这个地板上**——`Div` 一条就吃掉其余全部预算，再压指令数收益极低。
2. **能不能向量化到 40 路**：**能，而且 2007 年就在 CPU 上做过**——Volkov & Demmel 把循环换序成「外层行 j、内层 40 个位移」，实测 Count 吞吐从 CLAPACK 的 76–82 Mflop/s 提到 **270–400 Mflop/s（3.5–5×）**。**但对我们没用**：40 lane 已经装满 40/64 个特征值，没有空 lane 可填，路数不是我们的瓶颈。
3. **我们的瓶颈是 `Div` 的延迟，不是吞吐**：`PM[i]` 沿 i 是**串行依赖**，每行必须等上一行除法出结果；按实测 34.73 µs / (15×64 行) ≈ 36 ns/行反推 ≈ 65 cycle/行，**与「一条 fp32 除法主导」完全吻合** `[推导]`。
4. **比「加地板」更便宜的健壮性防护**：**有**。①把地板**折进对角向量**（`d'[j] = d[j] + pivmin` 在 15 轮循环外只算一次），内层回到原来的 3 条语句 ⇒ **那 40~50% 全部退回**；②LAPACK 现行做法（`DLANEG`）**根本不用地板**，靠 IEEE 的 `±∞` 自修复，坏样本才走慢路径 ⇒ 干净数据上代价 ≈ 0。
5. **±10 有没有理论解释**：**有，但它是「实现坏了」的指纹，不是正常误差**。Kahan/DDR 证明：合法的浮点计数**只会错 ±1**，且只在某特征值 `O(n·u·‖A‖)` 邻域内；要错到 ±10，必须让「零点后两步自修复」失效，此时误差上界是**剩余行数 O(n)** 而不是 1 `[推导，依据 DDR+LAWN172]`。
6. **小 n 有没有比二分更快**：**没有可靠公开证据说 n≤64 有更快的三对角全谱算法**；LAPACK 自己的分工是「要全谱用 QR/DC/MRRR，只要一小段用二分」，而 `DLARRB`/`xSTEBZ` 的注释里**我查不到**"超过 n/4 个特征值二分更慢"这句话（见 §8）。
7. **最可靠的三个来源**：DDR ETNA 1995（计数正确性理论）、LAWN 172（快/慢计数实测 + 分块重试）、`SRC/dlaneg.f`（现行最快计数源码）。

---

## §1 Q1 — Sturm 序列计数的快速/并行实现

### 1.1 ①「(a,b] 内有多少特征值」的最快实现：数负主元，不做区间检测

Sturm 计数的**规范定义**是「小于 x 的特征值个数」，区间计数靠两次调用相减。DDR 1995 给的规范算法（可视为全部后续实现的祖先）：

> **Algorithm 1: Count(x)**　`Count = 0; d = 1;`　`for i = 1 to n`　`d = a_i − x − b_{i−1}²/d`；`if d < 0 then Count = Count + 1`
> —— Demmel, Dhillon, Ren, *On the correctness of some bisection-like parallel eigenvalue algorithms in floating point arithmetic*, **ETNA 3:116–149, 1995**, p.116
> <https://www.cs.utexas.edu/~inderjit/public_papers/etna95_bisection.pdf>

**最快的现行实现是 LAPACK 的 `DLANEG`**（`DLARRB` 的唯一计数内核），它的三个工程决定就是「最快」的全部内容：

```fortran
*     I) upper part: L D L^T - SIGMA I = L+ D+ L+^T
      T = -SIGMA
      DO 210 BJ = 1, R-1, BLKLEN
         NEG1 = 0
         BSAV = T
         DO 21 J = BJ, MIN(BJ+BLKLEN-1, R-1)
            DPLUS = D( J ) + T
            IF( DPLUS.LT.ZERO ) NEG1 = NEG1 + 1
            TMP = T / DPLUS
            T = TMP * LLD( J ) - SIGMA
  21     CONTINUE
         SAWNAN = DISNAN( T )
         IF( SAWNAN ) ... 慢版本，IF (DISNAN(TMP)) TMP = ONE
```

—— LAPACK `SRC/dlaneg.f`（Reference-LAPACK master），<https://netlib.org/lapack/explore-html/dd/df8/dlaneg_8f_source.html>

**逐条对照「每行几条指令」**：

| 实现 | 每行操作 | 语句数（向量视角） | 出处 |
|---|---|---|---|
| DDR Algorithm 1 / 4（原始三对角） | 减、减、除、`SignBit`、加 = **5** | 3 | ETNA 1995 |
| **`DLANEG`（LDLᵀ 因子形式）** | 加、除、FMA、比较+加 = **4** | ~3 | `dlaneg.f` |
| **Volkov IEEE0（GPU/CPU 实用版）** | 减、减、除、比较、加、**`d = d + 0`** = **6** | 3~4 | UCB/EECS-2007-179 |
| `dlaebz`（带 PIVMIN 夹紧） | 上述 + `abs` + 比较 + `select` = **8** | 4~5 | `dlaebz.f` |

**关键原文（`DLANEG` 的三个设计点，全部可直接抄）**：

> `*> DLANEG computes the Sturm count, the number of negative pivots encountered while factoring tridiagonal T - sigma I = L D L^T.`
> `*> This implementation works directly on the factors without forming the tridiagonal matrix T.`
> `*> The current routine does not use the PIVMIN parameter but rather requires IEEE-754 propagation of Infinities and NaNs.`
> `*     Some architectures propagate Infinities and NaNs very slowly, so the code`
> `*     computes counts in BLKLEN chunks.  Then a NaN can propagate at most BLKLEN`
> `*     columns before being detected.`
> `*     Run a slower version of the above loop if a NaN is detected.`
> `*     A NaN should occur only with a zero pivot after an infinite pivot.  In`
> `*     that case, substituting 1 for T/DPLUS is the correct limit.`
> —— `SRC/dlaneg.f`，`BLKLEN = 128`，`PARAMETER ( BLKLEN = 128 )`

**这三点恰好是我们的三个可抄点**：
- **(A) 在因子形式（LDLᵀ）上计数**，不要每次从 `(d,e)` 重造三对角：`lld(i) ≡ l(i)²·d(i)` 只算一次。
  > "Both algorithms use the quantities d(i) and l(i)²d(i). If the Sturm count is repeated several times as in bisection, **precomputing lld(i) ≡ l(i)²d(i) is more efficient than repeatedly computing l(i)²d(i)**."
  > —— LAWN 172, Marques/Riedy/Vömel, §2.2, **UCB//CSD-05-1414, Sept 2005**（SIAM J. Sci. Comput. 28(5), 2006），<https://www.netlib.org/lapack/lawnspdf/lawn172.pdf>
- **(B) 不要每行做健壮性测试**，坏样本事后补（见 §2）。
- **(C) 分块（BLKLEN）**让「检测」的开销摊销到 1/128。

### 1.2 ② 能否「对 40 个不同区间同时计数」向量化一次扫描 —— **能，而且有人做过，但对我们无效**

**这是文献里最直接的答案**。Volkov & Demmel 2007 的 Figure 5 就是「一次扫描、40 个位移、零通信」的 CPU 版本：

```c
for( i = 0; i < size; i++ ) { d[i] = 1.0; Count[i] = 0.0; }
for( j = 0; j < n; j++)
   for( i = 0; i < size; i++ )          /* 内层 = 不同位移 x[i]，被编译器向量化 */
   {
      d[i] = a[j] - x[i] - bb[j] / d[i];
      Count[i] += d[i] < 0.0 ? 1.0 : 0.0;
   }
```
> "Figure 5: The vectorized CPU version of the Count(x) routine that executes `size` instances of Count(x)."
> "According to the compiler messages, **every line in the loop body is compiled into SIMD instructions**. The non-vectorized version has [inverse loop order, and the compiler does not vectorize it]."
> "CLAPACK performs at **76–82 Mflop/s** and our CPU-alone version is at **270–400 Mflop/s**."
> —— Volkov & Demmel, **UCB/EECS-2007-179, Dec 2007**, §4.4 + Fig. 8，<https://www2.eecs.berkeley.edu/Pubs/TechRpts/2007/EECS-2007-179.pdf>

**同源更好的一条**：Volkov 明确说 Count 的算力按 **`opCount = 3` 计**（"we assume opCount is 3 in each of the versions of Count(x)"），与我们「每行 3 条」完全一致 `[原文]`。

**为什么对我们无效**（`[推导]`，理由完全基于上面的成本模型）：
- 40 路向量化的收益来自「提高 lane 利用率」。我们 n=50/64 时有 50/64 个特征值要同时推进，**lane 本来就接近满**。
- 二分阶段的 pass 数下界就是 `⌈log₂(W₀/ATOL)⌉ = 15`（我们正取 15）。每个 pass 必须是一个完整的 n 行串行扫描，**没有任何 lane 空闲可填**。
- 因此「一次 40 路」在我们这里**不是加速点**，它只是把我们已经在做的事说明白了。真正的加速点见 §1.5。
- 唯一残留的 lane 浪费：如果向量宽度是 64 而我们只装了 40/50 个位移，那么 pad 到 64 才能拿满。Volkov 同款建议：
  > "if the size is less than 8 or **if it is not a multiple of 8, we add dummy points**"（因为宽度非 8 的倍数时运行时间出现「楼梯」，pad 后 "up to 3.2× faster"）

### 1.3 ③ 区间队列（每特征值私有 `[lo,hi]`）vs 全局共享循环

**文献里的标准做法就是「区间队列 + 紧凑化（compaction）」**，即每个 lane 私有 `[lo,hi]`，收敛的区间被踢出，剩下的压紧：

> "The reader is responsible for keeping track of the interval itself … `float left[MAX_THREADS_BLOCK]; float right[...]; short left_count[...]; short right_count[...]; short compact[...]`"
> "**Strategy: one thread per tree node (or interval).**"
> "2. Until all intervals are converged: Read interval into registers → Bisect and compute Sturm count → Compact intervals."
> —— Lessig, *GPU 讲义*（HPMC 课程，RWTH Aachen / Umeå），<https://hpac.cs.umu.se/~pauldj/courses/hpmc-11/Lessig-GPU-2.pdf>

**性能差别的文献结论**：
- **固定轮数（我们现在的方案）在宽向量机上反而更优**：所有 lane 同步走同样多的轮数，不需要 compaction、不需要动态调度、没有 divergence。上面那套 compaction 是为「每特征值收敛速度差异大」的 GPU 场景设计的。
- **间隙按需二分才有队列收益**：`DLARRB` 只对 `IFIRST..ILAST` 的**一段**用「limited bisection」，并且用**间隙 `WGAP` 与误差 `WERR` 定收敛判据**，而不是绝对宽度：
  > "An interval [LEFT,RIGHT] has converged if `RIGHT-LEFT < MAX( RTOL1*GAP, RTOL2*MAX(|LEFT|,|RIGHT|) )` where GAP is the (estimated) distance to the nearest eigenvalue."
  > —— LAPACK `SRC/dlarrb.f` RTOL2 参数说明
  → 新判据：**只给真正间距小的特征值多花轮数**。我们的 `ATOL` 固定是绝对宽度，对 cluster 是浪费、对 `scaled` 家族又不够（这点与 `W571y_STURM_ACCURACY.md` §0.1/§0.3 的结论一致）。
- **multisection（一次分 ML 段）只在 lane 有余量时赚**：见 §1.4。

### 1.4 ④ 有没有「一次分 40 段、每段一次扫描、零通信」的文献实现？—— **有，三代**

| 年份 | 工作 | 机器 | 做法 | 实测 |
|---|---|---|---|---|
| **1974** | **Hui-Ming Huang**, *A Parallel Algorithm for Symmetric Tridiagonal Eigenvalue Problems*, **CAC Document No. 109, Univ. of Illinois, Feb 1974**（导师 A. H. Sameh）| **ILLIAC IV（64 PE SIMD）** | multisection：一次把区间分 N 份，**每个 PE 算一个点的 Sturm 序列** | "It takes **7** executions of the Sturm sequence process (i.e., p = 7) to separate the eigenvalues of the matrix with n = 36"；n=36 全分离 |
| **1987** | Lo, Philippe, Sameh, *A multiprocessor algorithm for the symmetric tridiagonal eigenvalue problem*（IPSA 1987）| 多处理器/向量机 | **vectorizable Count(x)**：多位移同扫 | 被 Volkov 引为"a vectorizable alternative to Count(x) … may allow achieving high utilization with lower arithmetic redundancy" |
| **2007** | Volkov & Demmel | ATI Radeon X1900 + CPU | multisection × 多特征值（ML）＋向量化 Count | **"GPU-alone version is sped up by the factors of 5 to 6.6 for n < 100 by using multisection [vs forcing ML=1]"**；ML 最优到 1024；整体 **比 MKL `sstebz` 快 156×**，比纯 CPU 快 45× |
| **2024** | Luszczek, Castaldo, Tsai, Mishler, Dongarra | 72 线程 + 加速器 offload | 递归任务切分 eigen-spectrum slicing + `DSTEIN` | 复杂度 `O(k·n·log(range))`；并行加速 2.3×–44×；n=64000 时对 `DSTEVX` **156×** |

来源：Huang 1974 全文 <https://www.ideals.illinois.edu/items/32637/bitstreams/106591/data.pdf>（逐字："A PARALLEL ALGORITHM FOR SYMMETRIC TRIDIAGONAL EIGENVALUE PROBLEMS, by Hui-Ming Huang, February 1974, CAC Document No. 109"）｜Volkov–Demmel 2007 同 §1.2｜Luszczek et al., **IJHPCA 38(6):671–691, 2024**, DOI 10.1177/10943420241281050, <https://netlib.org/utk/people/JackDongarra/PAPERS/eigen-improve-ijhpca-2024.pdf>

**关键判断（`[推导]`）**：Volkov 那 5–6.6× 的 multisection 收益来自「n<100 时 GPU 有上千线程却只有 ~100 个任务，机器空着」。**我们 40 lane / 50~64 特征值，机器不空**，所以照搬 multisection 不会得到 5×。multisection 只在 `lane 数 ≫ 特征值数` 时赚钱。若我们把 lane 提到 64（一个 fp32 向量指令装 64 个位移），那么 n≤64 的全部特征值**一个 pass 全在飞**——此时 **15 个 pass 就是硬下界**，multisection 反而会因为「ML 个点 × 64 个特征值 > 64 lane」而要串行化内部，**更慢**。

### 1.5 「并行前缀（parallel prefix）」——唯一真正减少串行深度的方案，但**数值上不可用**

> "Versions of Count(x) using 'parallel-prefix' to parallelize evaluations for a single x were analyzed by Ren [1996] and Mathias [1995] and **found to be numerically unstable, and will not be further considered here**."
> —— Volkov & Demmel 2007, §2.1

> "**the fastest known parallel implementation of Count(x) is nonmonotonic even if the floating point is not**."
> —— Demmel, Dhillon, Ren, **TR UCB/CSD-94-805, Mar 1994**（摘要），<https://www2.eecs.berkeley.edu/Pubs/TechRpts/1994/5599.html>
> 该文 Fig. 4.1 给出 64×64、32 个特征值聚在 `5×10⁻⁷` 附近时的实测：**Parallel Prefix（虚线）vs Conventional Bisect（实线）**，横轴含 `-3` 和 `5` 两处虚线明显**回退（非单调）**。

→ **结论：不要试图用 parallel prefix 打断沿 i 的串行依赖。** 文献明确判定其数值不稳定。这直接封死了一条「看起来能降 n 倍深度」的路，替我们省了时间。

---

## §2 Q2 — Sturm 计数的数值健壮性

### 2.1 ① fp32 下计数非单调的已知原因，与「零点到底怎么处理」

**这是本任务最重要的一节。** 先给**定理级结论**：

> "We prove that Count(x) computed in floating-point arithmetic is the exact count of eigenvalues of a matrix within a small multiple of ‖A‖u of A, so **the computed Count(x) can only differ from the truth when x is within that distance of an eigenvalue**."
> "Our first result is to show that as long as the floating point arithmetic is monotonic, **the computed function Count(x) implemented appropriately will also be monotonic**; this extends an unpublished 1966 result of Kahan."
> —— DDR, ETNA 3:116–149, **1995**（摘要 + 引言）

**Kahan 定理在 fp32 下依然成立**，所以「fp32 计数非单调」不可能是正常实现的正常行为。DDR 列出**四类**真正的原因（`§1`）：
1. 算术本身非单调（IEEE 是单调的；**fast-math / FMA 重排 / 非规范舍入会破坏它**）；
2. **溢出 / 下溢 / 除零处理不当**；
3. 不同处理器用不同精度（异构机群）；
4. 并行前缀算法固有的非单调。

**除零的正确处理：靠 `±∞` 自修复，两步之后计数自动纠正。** DDR 给出**免测试**的版本，并且**证明它是正确的**：

> **Algorithm 4: FlCnt IEEE**
> `/* note that there is no provision against overflow and division by zero */`
> `d_i = (a_i − x) − b²_{i−1}/d_{i−1}`
> `FloatingCount = FloatingCount + SignBit(d_i)`
> "if `d_i = +0`, `d_{i+1}` would be `−∞`, so **after two steps, Count will increase by 1**. On the other hand, if `d_i = −0`, `d_{i+1}` would be `+∞`, hence Count also increases by 1 after two steps. Therefore, we can simply change any `d_i = −0` to `d_i = +0`, and `d_{i+1} = +∞` to `d_{i+1} = −∞`."
> —— DDR, ETNA 1995, §5.3，p.134

并给出**反向误差界**（Model 2 渐进下溢 / Model 3 flush-to-zero 都覆盖）：

> Model 2：`|T_ii − T'_ii| ≤ M̄²/Ω + εω`；Model 3（FTZ）：`|T_ii − T'_ii| ≤ M̄²/Ω + 3ω`
> "Since `M̄ ≤ √Ω` … **which tells us that `M̄ ≈ √Ω` is a good scaling choice**."

→ **`M̄ ≈ √Ω` 就是「scale-by-norm」的出处**，也解释了 `dlaebz` 头部那句同义的话（见 2.3）。

### 2.2 ② 有比「加地板」更便宜的防护 —— **有，而且不用加任何东西**

**LAPACK 自己已经放弃地板了。** `DLANEG` 的注释写得明明白白：

> `*> The current routine does not use the PIVMIN parameter but rather requires IEEE-754 propagation of Infinities and NaNs.`
> `*> This routine also has no input range restrictions but does require default exception handling such that x/0 produces Inf when x is non-zero, and Inf/Inf produces NaN.`
> `*> PIVMIN … May be used when zero pivots are encountered on **non-IEEE-754 architectures**.`
> —— `SRC/dlaneg.f`

**LAWN 172 实测了三档代价**（这是唯一有数字的地方，直接引用）：

> | 变体 | 代价 |
> |---|---|
> | **basic（无测试，靠 ∞）** | 基准 |
> | **careful（`\|d\|<pivmin → −pivmin`）** | **"The careful variants' times are around 1.12× the time of the basic version"**；Table 3.2 逐平台：**0.775 / 1.039 / 1.078 / 1.166 / 1.355 / 1.565** |
> | **basic-then-verify（先快后验）** | "**typically yields benchmark speed-ups over careful factorizations of around 1.12 across many platforms**"；但在 x87 上有 66× 的病态回退；Toeplitz 上每块都要重做 ⇒ **2×** |

> 更早的一手数据（经 LAWN 172 转述）：**Demmel & Li** 报告 "a speed-up of **1.2 to 1.3** of Sturm counts using the IEEE-754 version over the version based on the pivmin threshold. The impact on bisection is reported to be a speed-up of **1.14 to 1.24**."
> —— LAWN 172, §2.1

→ **这就是对我们「+40~50%」的判决**：文献里正规的 `pivmin` 夹紧代价是 **1.04~1.17×（现代平台）/ 1.35~1.57×（向量平台）**。我们量到 +40~50%，落在**向量机那一档的上沿**——说明我们的实现方式（`PM[i] += 1e-30f`，一条额外的 Add 语句）在「3 条语句/行」的基线上本来就贵，而且**地板位置选错了**（见 2.3）。

**「先快后验」在我们这里怎么落地（`[推导]`）**：
- 快路径 = 我们现在的裸 3 条语句（`−`、`/`、`−`）；
- 验证 = **每 8~16 行做一次 `min|PM|` 向量归约**（1 条向量指令摊到 8~16 行 ⇒ **+6%~12%**，不是 +40%）；
- 若发现 `min|PM| < pivmin`，**只重扫该块**（块长 8~16），用 `dlaebz` 的夹紧式。
- 稳态代价 ≈ 0（用户实测：generic 数据 4001 点 × 6 族 × 2n **零触发**）。
- 最坏代价 = 2×（Toeplitz 型；LAWN 172 已明确这是该方案唯一的病态族）。

### 2.3 ③ 「缓慢溢出/缓慢下溢」的标准做法 —— 源码级细节（**这一条直接解释了我们 1e-38 为什么无效**）

**(a) `dlaebz` 的夹紧式，逐字抄录**（注意：**不是** `max`，是**强制改成负的 `pivmin`**，且**在除法之前**）：

```fortran
               TMP1 = D( 1 ) - AB( JI, JP )
               IF( ABS( TMP1 ).LT.PIVMIN )
     $            TMP1 = -PIVMIN
               NAB( JI, JP ) = 0
               IF( TMP1.LE.ZERO )
     $            NAB( JI, JP ) = 1
               DO 10 J = 2, N
                  TMP1 = D( J ) - E2( J-1 ) / TMP1 - AB( JI, JP )
                  IF( ABS( TMP1 ).LT.PIVMIN )
     $               TMP1 = -PIVMIN
                  IF( TMP1.LE.ZERO )
     $               NAB( JI, JP ) = NAB( JI, JP ) + 1
   10          CONTINUE
```
—— LAPACK `SRC/dlaebz.f`, lines 362–381, <https://netlib.org/lapack/double/dlaebz.f>

**两处必须注意的细节**：
1. **强制 `−PIVMIN`（负号）**，不是 `+PIVMIN`。理由：`|d| < PIVMIN` 意味着 x 落在前导块某特征值的 `PIVMIN` 邻域内，是**奇异点**；左连续约定要求「算作在 x 左边 ⇒ 计为负」。这也解释了它用 `IF (TMP1.LE.ZERO)`（**≤ 0**）而不是 `< 0`。
2. **夹的是「即将做除数的主元」**，作用在 `TMP1` 上，**在下一次除法之前**。

**(b) `PIVMIN` 到底该取多大 —— 我们 1e-38 失败的机制就在这里**：

> `*> PIVMIN is DOUBLE PRECISION`
> `*> The minimum absolute value of a "pivot" in the Sturm sequence loop.`
> `*> **This must be at least  max |e(j)**2|*safe_min  and at least safe_min**, where safe_min is at least the smallest number that can divide one without overflow.`
> —— `SRC/dlaebz.f`, PIVMIN 参数文档（原文 `max |e(j)**2|*safe_min`）

> "In our tests, we use **`pivmin = η · max_{i=1..n−1} T_{i,i+1}`**."
> —— LAWN 172, §2.2（`η` = 机器 epsilon）

→ **`[推导]` 我们两次失败的准确机制**：
- `1e-38`：fp32 的 `FLT_MIN = 1.175e-38`，所以 `1e-38` 是**次正规数**。加到一个主元上（主元 ~1）是 **no-op**；且它的倒数项 `e²/1e-38 ≈ 1e38`，当 `|e| > 1.84` 时**商本身就溢出成 `inf`** ⇒ 违反 `PIVMIN ≥ max|e²|·safmin` ⇒ 地板自我摧毁。
- `1e-30`：是正规数，加在**精确为 0** 的主元上有效（`0 + 1e-30 = 1e-30`），所以「坏点清零」；但对 `|PM| = 1e-12` 这种小主元**完全无效**（`1e-12 + 1e-30` 舍入回 `1e-12`）⇒ **只修了精确零这一种，不是一般解**。
- **正确取值**：`pivmin = ε₃₂ · max|e| ≈ 1.19e-7 · ‖e‖∞`。乘到主元上是**真实扰动**（1 ulp 量级），永远不落到精确零；同时 `e²/pivmin ≈ ‖e‖/ε ≈ 8.4e6`，**离溢出还有 32 个数量级**。这是唯一同时满足「有效」和「不溢出」两个条件的取值。
- 代价：对矩阵的扰动是 `~ε‖T‖ = 1.19e-7`，比判据①的 `1e-4` 小 **3 个数量级** ⇒ 安全。

**(c) scale-by-norm 的出处（`dlaebz` 头部 + DDR 定理）**：

> `*> To avoid overflow, the matrix should be scaled so that its largest element is no greater than`
> `*> overflow**(1/2) * underflow**(1/4) in absolute value.  To assure the most accurate computation`
> `*> of small eigenvalues, the matrix should be scaled to be not much smaller than that, either.`
> `*> See W. Kahan "Accurate Eigenvalues of a Symmetric Tridiagonal Matrix", Report CS41, Stanford, July 21, 1966`
> —— `SRC/dlaebz.f`, 文档头

`overflow^{1/2}·underflow^{1/4}` for fp32 = `(3.4e38)^{0.5}·(1.18e-38)^{0.25} ≈ 1.84e19·3.3e-10 ≈ 6.1e9`。也就是说 fp32 的 Sturm 扫描**允许很大的动态范围**，只要不像我们这样把 `e²/pivmin` 推到溢出边缘。DDR §5.3 的 `M̄ ≈ √Ω` 是同一件事的理论版。

### 2.4 ④ 计数误差是 ±1 还是可以更大？—— **±1 是定律，±10 是「实现坏了」的指纹**

**文献给出的强命题**（`[原文]`，且与我们的实测直接冲突）：

> "a floating-point count is the **exact** count of some matrix within a small multiple of `n‖A‖u` of A. So **ν(σ) can only differ from the truth when σ is within that distance of an eigenvalue: a band**."
> "an integer cannot be 6.9999999997 — so **the answer is exactly right, or wrong by a whole eigenvalue**, and where the second happens is **a band of measurable width**."
> "the routine handles [zero pivot] by replacing it with an infinitesimal of the right sign. That is the standard device and it is **a genuine perturbation of the matrix**, so it is **one more contribution to the band** … rather than a free repair."
> —— *An eigenvalue count that cannot be slightly wrong*, numerical-linear-algebra.com（**非同行评议的网络长文，2026 检索**），<https://www.numerical-linear-algebra.com/essays/an-eigenvalue-count-that-cannot-be-slightly-wrong/>

→ **「错一个特征值」就是 ±1。这是整数性 + 反向误差界共同强制的结果。**

**那么我们怎么错到 ±10 的？** 文献里有一条**明确的「为什么会错很多」的机制**，就在 LAWN 172 里，而且点名的病态族**正是我们这种结构**：

> "**Blocking has no benefits in those very rare cases in which the computation has to be redone for every block. One such example is an LDLᵀ factorization of a symmetric diagonally dominant tridiagonal Toeplitz matrix (e.g. the 1-2-1 matrix).** We leave it to the reader to verify that **for any shift in the stationary dqds algorithm for each block size greater than two, the first pivot `d+` in each block is zero. Thus a NaN occurs in every block.**"
> —— LAWN 172, §5

`[推导]` — **±10 的机制（三条已证事实的合成，非文献原话）**：
1. DDR §5.3 证明：一次精确零主元之后，**两步内计数自动纠正**（`+0 → −∞` 或 `−0 → +∞`，两种都恰好 +1）。
2. **这个「自修复」是计数误差被限制在 ±1 的唯一原因**。一旦自修复失效（不产生 `±∞`、丢失 `±0` 的符号、或 `e²/d` 溢出的同时 z 又落回有限值），**序列从该下标起就不再携带矩阵信息**，后面的符号序列由硬件语义而非谱决定。
3. 此时误差上界是**剩余行数**，即 `O(n)`，而不是 1。Toeplitz/`1-2-1` 型「所有 `d` 相等、所有 `e` 相等」的数据会把「精确零」变成**系统性复发**（LAWN 172 原话：每个块都出现），而不是一次性事件 ⇒ 误差按块累加 ⇒ **±10 / n=64 完全在这个量级**。
4. 用户观测到的 `[−1, 0, −inf]` **三点循环**正是自修复失效的形态：正常情况应是 `0 → ∓∞ → 有限值` 的**两点过渡**，能形成**三点周期**说明 `d−x` 与 `e²` 在该段恰好取到使映射闭合的值（Toeplitz 型），周期本身就在传递「错误的但自洽」的信息。

→ **可检验的推论**（§8 里列为待验证）：把同一段数据上用 `SignBit`（`−0` 算 1）而不是 `< 0` 判负、并确认硬件 `Div(±x, ±0)` 返回 `±inf` 且保留 `−0`，如果计数恢复正确，则证明失效点是「`±0` 符号/`±∞` 传播」而非别处。

---

## §3 Q3 — 替代「逐点二分」的快速谱算法

### 3.1 ① 有没有比 Sturm 二分更快的小 n 三对角全谱算法？—— 主流答案是 DC / MRRR，但都不适合我们的约束

**LAPACK Users' Guide 的官方定位**（逐字）：

> "Computing the eigenvalues of T alone (using LAPACK routine `xSTERF`) requires `O(n²)` flops … **xSTERF does only scalar floating point operations, without scope for the BLAS**, so n may have to be large before xSYTRD is slower than xSTERF."
> "Version 2.0 … introduced xSTEDC … **can exploit Level 2 and 3 BLAS**, whereas the previous algorithm, xSTEQR, could not. Furthermore, xSTEDC usually does many fewer flops."
> "Version 3.0 … introduced xSTEGR … **It is usually even faster than xSTEDC** … and we expect it to ultimately replace all other LAPACK algorithm for the symmetric eigenvalue problem."
> —— LAPACK Users' Guide §3.5, node70, Susan Blackford, **1999-10-01**（含后续版本注记），<https://netlib.org/lapack/lug/node70.html>

**但对我们（fp32、n≤64、单核向量单元、无跨核通信）三条路都堵**：
- **xSTEDC（分治）**：需要 `O(n²)` 的 `Q1·Q̂` GEMM 与矩阵乘；n=64 时 `n³=2.6e5`，在 Cube 单元上可能吃掉启动开销，且 fp32 分治的精度坑见 `LIT_DC_PITFALLS.md`。
- **xSTEGR（MRRR）**：**是最强的**，但每个特征向量要做 twisted factorization + `dqds`，而且 `[推导]` 它对 fp32 的 `O(ε|λ̂|)` 相对精度要求很高。文献里 MRRR 的 bisection 只是**「限定的」**：
  > "This can be done by bisection for a single eigenvalue λ with **O(n) work**, yielding λ̂ satisfying `|λ − λ̂| ≤ K n ε|λ̂|`"
  > —— Parlett & Vömel, *The Design and Implementation of the MRRR Algorithm*, **LAWN 163**（ACM TOMS 32(4), 2006）, §2.1, <https://www.netlib.org/lapack/lawnspdf/lawn163.pdf>
- **xSTERF / QR 迭代**：不向量化，且**绝对精度明显差**（见下）。

**精度对比有实测**（Volkov 2007 Table 4，最坏绝对误差相对 CPU-GPU 二分版的倍数）：

| 矩阵 | CPU-only | CPU-GPU | MKL BZ (二分) | **MKL RF（`ssterf`, QR）** | **MKL GR（`sstegr`, MRRR）** |
|---|---|---|---|---|---|
| practical | 1.31 | 1.28 | 1.31 | **38×** | **148×** |
| (¬,2,¬) | 1.01 | 1.01 | 1.00 | **24×** | **28×** |
| uniform | 1.00 | 1.00 | 1.00 | **630×** | **260×** |
| geometric | 1.23 | 1.25 | 1.24 | **112×** | **79×** |
| glued | 1.00 | 1.00 | 1.00 | **57×** | **109×** |

> "**The MKL RF and MKL GR solvers showed substantially lower accuracy than the implementations of the bisection algorithm.** All implementations of the bisection algorithms have shown similar absolute accuracy."
> —— Volkov & Demmel 2007, §4.7 / Table 4

→ **这是对「换算法」最有力的反对票**：在 fp32 下，QR（`ssterf`）与 MRRR（`sstegr`）的**绝对误差比二分差 24–630 倍**。我们判据①是 `1e-4 + 1e-4|λ|` 的**相对+绝对混合**判据，`glued`/`uniform` 这类大特征值族上 QR/MRRR 会直接踩线。**二分是我们精度优势的来源，不是包袱。**

### 3.2 ② `LDLᵀ` 惯性计数与 Sturm 递推是不是同一个东西？—— **是同一个东西，但因子形式有实质优势**

**同一个**：`d[i] = d[i] − e[i−1]²/d[i−1]` 就是三对角 `T − xI = LDLᵀ` 无主元分解的 `D`，Sylvester 惯性律给出「负主元个数 = 小于 x 的特征值个数」。DDR Algorithm 1 与 Volkov Fig.1 都直接这么写：

> "The algorithm `Count(x)` in Fig. 1 implements LDLᵀ decomposition of `T − xI` without pivoting and counts the number of negative entries in the diagonal matrix D. According to **Sylvester's inertia theorem** it gives the number of eigenvalues of T that are less than x."
> —— Volkov & Demmel 2007, §2

**因子形式的三个实质优势**（全部来自 `dlaneg.f` + LAWN 172 §2.2 `[原文]`）：
1. `lld(i) = l(i)²·d(i)` **预计算一次**，二分 15 轮复用 ⇒ 每行省掉「重算 `e²`」。
2. `d_i` 与 `λ̂` 的**相对**关系被保住 ⇒ MRRR 要的高相对精度可以拿到（原始三对角没有这个性质）。
3. 可以**双向（twisted）**做：见 3.3。

**更省的变体：`dlaebz` 的分子预存** `E2(J-1)`（`e²` 预先平方存好）—— `dstebz` 已经这么干了。我们如果每轮都算 `e[i]*e[i]`，那是纯粹浪费。

### 3.3 ③ twisted factorization 真的把计数成本减半吗？—— **「成本减半」我查不到出处；但「深度减半」是真的，而且对我们的延迟瓶颈正好对症**

**先说不成立的版本**：`DLANEG` 的 twist 版**并没有减少行数**。它的两段分别是 `J = 1..R−1`（上）和 `J = N−1..R`（下），加起来还是 `n` 行，外加 twist 点一个 `GAMMA`。**我读遍 `dlaneg.f`、`dlarrb.f`、LAWN 163、LAPACK Users' Guide，没有任何一句话说 twisted factorization 把计数的工作量减半**（进 §8）。

**文献实际声称的作用（三处，全部原文）**：
> ① `*> TWIST is INTEGER / The twist index for the twisted factorization that is used for the negcount.`
> 　`*> TWIST = N: Compute negcount from L D L^T - LAMBDA I = L+ D+ L+^T`
> 　`*> TWIST = 1: Compute negcount from L D L^T - LAMBDA I = U- D- U-^T`
> 　`*> TWIST = R: Compute negcount from L D L^T - N(r) D(r) N(r)`
> —— `SRC/dlarrb.f`
> ② "the algorithm computes, with care, an optimal **twisted factorization** … obtained by implementing triangular factorization **both from top down and bottom up and joining them at a well chosen index r**. … An approximate eigenvector z is obtained by solving `N_rᵀ z = e_r`."
> —— LAPACK Users' Guide §3.5（1999）
> ③ "**The great attraction of using this equation is that z can be computed solely with multiplications, no additions or subtractions are necessary.**"
> —— Parlett & Vömel, LAWN 163 §2.4

→ 作用分别是：**(i) 计数时绕开 r 处的近奇异主元**（数值稳定）；**(ii) 求特征向量时只用乘法**（`z(i) = −L(i)z(i+1)`）。

**但是（`[推导]`，这条对我们价值最大）**：`DLANEG` 的**上下两段是完全独立的**（loop I 从 `1` 往上、loop II 从 `N−1` 往下，只在最后 `GAMMA = (T+SIGMA) + P` 处合并）。我们的瓶颈是**沿 i 的串行 `Div` 依赖链**（§1.5 / §0.3）。那么：
- 单链：深度 = `n × DivLat × 15 轮`
- 双向（twist 在 `r ≈ n/2`）：**两条各长 `n/2` 的独立链** ⇒ 深度 **减半**
- 且两条链可以**交错放进同一组 lane**来掩盖 `Div` 延迟，**不需要额外 lane**，也不需要额外指令（每行仍然是 `add / div / fma / cmp`）。

**这就是「twisted factorization 便宜一半」这句话真正的物理含义：省的是关键路径，不是操作数。** 对我们这种延迟受限的核，**这等价于 2× 加速**，而且完全不改计数结果（DDR/LAWN 172 的正确性证明对任意 twist 位置都成立，因为 `LDLᵀ` 恒等式不变）。

### 3.4 ④ 小 n（≤64）时 QR/QL 与二分+反迭代哪个更快？—— **速度上 QR 赢，精度上二分赢；「n/4」那句我查不到**

**(a) 那本经典的「n/4」说法**：用户记的是「LAPACK 的 `tql1/imtql1/tqlrat` 头注释说『若要求超过 n/4 个特征值，二分更慢』」。**我逐个查了 Reference-LAPACK 的 `SRC/dsteqr.f`、`SRC/dsterf.f`、`SRC/dstebz.f` 头注释，以及 LAPACK Users' Guide 的三对角章节，都没有这句话**（`tql1.f` 在当前 Reference-LAPACK 的 `SRC/` 下取不到，属 `INSTALL/` 遗留）。→ 进 §8，**不当作已证事实引用**。

**(b) 有据可查的部分**：
- `DSTEQR` 头注释只说 "computes all eigenvalues and, optionally, eigenvectors … using the implicit QL or QR method"，**没有任何与二分的成本对比**（`SRC/dsteqr.f`）。
- `DSTEBZ` 头注释只描述 `(a,b]` 半开区间与 `IJOB=1/2/3` 三种工作模式，**也没有成本对比**（`SRC/dstebz.f`）。
- 因此「哪个更快」的**权威对照只能来自实测文献**，而这正是 Volkov Table 3（相对 CPU-GPU 二分版的最坏减速倍数）：
  - `practical`: MKL BZ 1.31，**MKL RF（QR）38，MKL GR（MRRR）148** → QR/MRRR 在 n 大时快，是因为它们 `O(n²)` 而二分是 `O(n²·R)`
  - `glued`: **MRRR 670–780**（慢 700 倍！因为 cluster 让 MRRR 退化）
  - 但这些都是 **n 从数百到数万**的区间，**n≤64 没有数据点**。

**(c) 结论（`[推导]`，明确标注为推断）**：n≤64 时二分是 `n·R = 64×15 = 960` 次 `Div`；QR 迭代是 `~O(n²)=4096` 次旋转、无除法但串行、且**绝对精度差 24–630 倍**。在**单条向量流水线、无跨核通信、判据是相对+绝对混合**的约束下，**没有理由换**。真正该换的是「二分之后用 MRRR 式 twisted factorization 直接出特征向量」，而不是「换掉二分求特征值」。

---

## §4 Q4 — 免除法 / 符号统计技巧

### 4.1 ① 有没有免除了除法的 Sturm/LDL 计数形式？—— **有（det 递推），但被普遍判定不可用**

**免除法形式是存在的**：tridiagonal 的前导主子式满足
`p_k = (d_k − x)·p_{k−1} − e_{k−1}²·p_{k−2}`, `p_0 = 1, p_{−1} = 0`
负主元个数 = `{p_1..p_n}` 相对 `p_0 = 1` 的**符号变化次数**。

**但它在浮点上立刻爆**：`p_k` 的增长是 `‖T−xI‖^k` 量级，fp32 下 `p_k` 在 `k ≈ log(3.4e38)/log(‖T‖) ≈ 12` 行内就溢出（‖T‖~1）。所有实用实现都改写成**比值形式** `d_k = p_k/p_{k−1}`，即 **LDLᵀ 递推**——**除法是「把 O(k) 次幂增长压回 O(1)」的唯一手段**，不是可选项。

文献里的直接证据：DDR 花了整篇 §5 处理 `d_i = (a_i − x) − b²_{i−1}/d_{i−1}` 的 **`b²/d` 这一项**的溢出/下溢/除零，结论是「允许它溢出成 `±∞` 反而最省」；`dlaebz` 的 `PIVMIN ≥ max|e²|·safmin` 也是在保这一项不溢出。**没有任何一处提出过免除法形式。**

**唯一真正「省掉除法」的合法操作是 `x/y → x·(1/y)`**，而且文献**明确证明它安全**：

> "We note that **the proof extends to the case where `x/y` is implemented by `x*(1/y)`**, and multiplication and reciprocation are both monotonic. IEEE floating point semantics would guarantee monotonicity."
> —— Volkov & Demmel 2007, §3.2（讲 Kahan 单调性定理的适用面）

> "**The division in both algorithms is probably the most costly operation.** We place the sign tests **after** the division to encourage optimizations that overlap the two operations."
> —— LAWN 172, §2.2 算法说明

→ **两条可以直接落地**：**(i)** 如果 910B 的 `Div` 是「倒数近似 + Newton」，那就用 `Rcp` + `Mul`（CANN 有 `Reciprocal` 单目指令，见 <https://developer.huawei.com/consumer/en/doc/doccenter-capabilities/cannkit-reciprocal>），**单调性证明覆盖这种实现**；**(ii)** 把符号判定**排在除法之后**（现在的顺序如果反了，改一下是免费的）。

### 4.2 ② 若必须用除法，fp32 除法的吞吐是多少 / `Div` 是不是瓶颈？

**910B 的 `Div` 吞吐与延迟：[未证实]**，公开文档查不到（`free_search` 在英文/中文均无权威数据，进 §8）。

**但可以从我们自己的实测反推**（`[推导]`，这是本文最有把握的定量推断）：
- n=64：34.73 µs，行步数 `15 轮 × 64 行 = 960` ⇒ **36.2 ns/行步**
- n=50：23.79 µs，行步数 `15 × 50 = 750` ⇒ **31.7 ns/行步**
- 两者比值 `36.2/31.7 = 1.14`，而 `960/750 = 1.28`——**不完全成正比**，说明有固定开销，但**主要项确实随行步数线性增长**。
- 若时钟 1.8 GHz：**36.2 ns = 65 cycle/行步**。
- 一行只有 3 条向量语句 + 1 个 `Div`。如果 `Div` 是「`Rcp`(≈8 cycle) + 2 次 Newton(≈2×6) + 舍入修正(≈10)」≈ **30~40 cycle**，加上串行依赖无法流水，**65 cycle/行步是自洽的**。
- **结论：`Div` 极可能吃掉 60%~85% 的周期，且是延迟而非吞吐限制。**

**「乘倒数」是不是更快？** 理论上：`Rcp` 一条（低精度，~8 cycle）比完整 IEEE `Div`（~30-40 cycle）快 3-4 倍。**风险**：`Rcp` 不是正确舍入，会让计数在某些 x 上翻边。但 Volkov 的原文说单调性证明覆盖 `x·(1/y)`——那说的是**正确舍入**的倒数。**非正确舍入的 `Rcp` 会破坏单调性**，这是必须实测的红线（进 §8）。

### 4.3 ③ `signbit` + `popcount` 统计负数，有没有更快的形式？

**没有比「比较+累加」更省的形式，但有一个等价且更短的写法**：

- **正解（DDR 的 `SignBit` 累加）**：`Count += SignBit(d_i)`。注意 `SignBit(−0) = 1`、`SignBit(−∞) = 1`。
  > "The function SignBit is defined as in IEEE floating point arithmetic, i.e., **SignBit(x) is 0 if x > 0 or x = +0, and 1 if x < 0 or x = −∞**."
  > —— DDR, ETNA 1995, §5.3
  这是一条「取符号位（free modifier）→ 加」= **2 个操作**，和「比较 → 条件加」等价，但**没有分支、没有 mask**。
- **`popcount` 反而更贵**：`popcount` 需要先把符号位挤进整数域（`cast` + `shift` + `and`），再整数 `popcount`，跨了 float/int 域，在向量单元上至少 3 条指令。**不推荐**。
- **唯一真正省掉「每行一次累加」的办法：把 `PM` 存下来，在一轮末尾做一次归约。** 我们有 `n ≤ 256`，`PM` 全存在 UB 里，所以可以：
  `neg_count = reduce_sum(PM < 0)` 一次性完成 —— 但这只是把 `n` 条累加换成 `n/vlen` 条归约 + 一次 `n/vlen` 的 `vlt`，**净省约一半的符号开销**（`[推导]`）。**前提**是 `Div` 的串行链允许 `PM` 全部物化（必须，因为下一行要读）。
- **Volkov 的一个坑要注意**：他用**浮点数**当计数器 ⇒ "the count is done in floating point numbers, **limiting the counter digit range**"。`n ≤ 256` 没问题，但别把这习惯带到 n 大的地方。

---

## §5 Q5 — 小 n 三对角特征值的实测耗时基准

### 5.1 ① n=64 三对角求全部特征值的最快记录是多少 µs？—— **查不到**

我做了这些检索与全文核对，**没有任何一篇给出 n≤64 级别的 µs 级三对角全谱耗时**：
- Volkov & Demmel 2007：全部图表从 n≈100 起（Fig. 10 的 CPU/GPU 交叉点在 `n ≈ 130`）。
- IJHPCA 2024：最快数据点是 n=64000（156×）；小端明确说 "the runtime on the small end … declines to less than 10% around k = 2500"，**没有 n=64**。
- Luszczek 等人的 `O(k·n·log(range))` 复杂度给出了**成本模型**，但没有 n=64 的实测。
- Huang 1974：ILLIAC IV 模拟器上的毫秒级数字（见 5.2），机器已不存在，不可比。

→ **进 §8。这是本任务唯一彻底查不到的核心数据点。**

**能给的替代品（可复算的量级估计）** `[推导]`：
- 下界：`n·R = 64×15 = 960` 次**串行** `Div`。即使 `Div` 只用 20 cycle，也是 `19200 cycle ≈ 10.7 µs @1.8GHz`。
- 我们的 34.73 µs 对应 65 cycle/行步，**离「Div=20cycle」的理论下界还有 3.2× 空间**。
- **所以「n=64 的 λ 相能不能做到 10~12 µs」是一个有意义的、可证伪的目标**，主要靠 §3.3 的「深度减半」+ §4.2 的倒数。

### 5.2 ② 有没有「n ≤ 64 用 QQ 方法/闭式」的实践？—— **没有找到任何文献支持**

- 「闭式」只对极特殊结构成立（Toeplitz `d≡const, e≡const` 有 `λ_k = d + 2e·cos(kπ/(n+1))`；`1-2-1` 是其特例）。文献里这些结构**只作为病态测试用例**出现：
  > "One such example is an LDLᵀ factorization of a symmetric diagonally dominant tridiagonal Toeplitz matrix (**e.g. the 1-2-1 matrix**)."
  > —— LAWN 172, §5
  **没有任何一篇建议「n≤64 就用闭式」。**
- 「QQ 方法」我按 `QQ method eigenvalue` / `qq algorithm tridiagonal` 检索**没有命中任何相关文献**（命中的是 QR/QL、qd/qds）。→ 进 §8，**不臆造**。

### 5.3 ③ LAPACK `TESTING` 目录里有没有 `dste*` 的耗时表？—— **有计时驱动，没有发布过的耗时表**

- `TESTING/EIG/` 里**确实有** `dstect.f`（对称三对角计时驱动）、`ddrvst.f`/`ddrvst2stg.f`（驱动）、`dstt21.f`/`dstt22.f`（残差检验）。这一族是 `xchkee` 统一调度的。
- 但**耗时是运行时打印的，不是发布的数据**：
  > `9993 FORMAT( ' Total time used = ', F12.2, ' seconds', / )`　—— `TESTING/EIG/dchkee.F`
- 因此「LAPACK 官方的 `dste*` 耗时表」**不存在**；要拿到必须在本机跑 `TESTING`，且数字与机器强绑定。

**唯一发表的系统性对照**是：
> Demmel, Marques, Parlett, Vömel, *Performance and Accuracy of LAPACK's Symmetric Tridiagonal Eigensolvers*, **SIAM J. Sci. Comput. 30(4), 2008**, DOI 10.1137/070688778
> 摘要（经 OSTI 记录）："We compare **four algorithms from the latest LAPACK 3.1 release** … These include **QR iteration, bisection and inverse iteration (BI), the Divide-and-Conquer method (DC), and the method of Multiple Relatively Robust Representations (MR)**."
> <https://epubs.siam.org/doi/10.1137/070688778> ｜ <https://www.osti.gov/biblio/928868>
> **[未证实]**：**该文的正文/图表我没有拿到全文**（SIAM 付费墙），所以我**不能引用它的任何数字**。只引用其「比较了四个算法」这一事实。

配套的测试基础设施论文（矩阵集合，非耗时）：
> Marques, Demmel, Vömel, Parlett, *Algorithm 880: A testing infrastructure for symmetric tridiagonal eigensolvers*, **ACM TOMS 35(1), 2008**, DOI 10.1145/1377603.1377611 ｜ 代码 <https://github.com/oamarques/STCollection>

---

## §6 总表：Sturm 变体 × 每行指令数 × 健壮性 × 并行度 × 来源

**指令计数口径**：按「每行**标量 ALU 操作**数」计（`sub/add/mul/fma/div/cmp/select/abs` 各算 1，`Div` 算 1 个操作但**延迟 ≈ 5~10 个操作**）。「语句数」按向量视角（一条向量指令处理整排 lane）。

| # | 变体 | 每行 ALU 操作 | 语句数 | `Div` | 健壮性 | 并行度 | 出处 |
|---|---|---|---|---|---|---|---|
| **A** | **我们的现状**：裸递推 + 循环内 `<0` 累加 | **5**（−,−,÷,cmp,add） | **3** | 1 | **✗ 精确零 ⇒ 三点循环 ⇒ ±10（静默）** | 40 路（跨位移）＋ 沿 i 串行 | 用户实测 |
| **B** | **A + `PM[i] += 1e-30f`** | **6** | 4 | 1 | **✓ 精确零**；✗ 小主元（`1e-12+1e-30` 无效） | 同 A | 用户实测（+40~50%） |
| **B'** | A + `PM[i] += 1e-38f` | 6 | 4 | 1 | **✗ 无效**（次正规 ⇒ FTZ no-op；`e²/1e-38` 溢出） | 同 A | 用户实测 |
| **C** | **DDR Algorithm 4**：裸递推 + **`SignBit`** 累加，无任何测试 | **5** | **3** | 1 | **✓ 已证明**（Kahan 单调 + 两步自修复 + 反向误差界 `M̄²/Ω`） | 同 A | ETNA 1995 §5.3 |
| **D** | **Volkov IEEE0**：C + `d = d + 0` | **6** | 3~4 | 1 | **✓ 已证明**（针对「丢 `−0` 符号」的硬件，即部分 IEEE 语义的 GPU/NPU） | 同 A | UCB/EECS-2007-179 |
| **E** | **`dlaebz` PIVMIN 夹紧**：`\|d\|<pivmin ⇒ −pivmin` | **8**（abs,cmp,sel） | 4~5 | 1 | **✓ 无范围限制**（`pivmin ≥ max\|e²\|·safmin`） | 同 A | `SRC/dlaebz.f` L362-381 |
| **F** | **`DLANEG`**：因子形式 + twist + **每 BLKLEN 测一次 NaN** | **4**（+,÷,fma,cmp+add） | **3** | 1 | **✓ 需 IEEE `±∞`/NaN**；容忍任意 χ | **两半独立 ⇒ 深度 ≈ n/2** | `SRC/dlaneg.f` |
| **G** | **LAWN 172「先快后验」**：A/C 跑完 + 每块查异常 + 只重算该块 | **5 + 1/BLKLEN** | 3 | 1 | **✓ 正确性 ≡ slow path** | 同 A | LAWN 172 §5 |
| **H** | **twisted / 双向计数**（任意 twist `r`） | = 单链（**不减操作数**） | 同 | 1 | ✓（绕开 r 处近奇异主元） | **深度 ÷2，2 条独立链** | `dlaneg.f` / LAWN 163 §2.4 / LUG node70 |
| **I** | **multisection（ML 段/轮）** | 每行不变 | 每行不变 | 1 | ✓ | pass 数 `15 → ⌈15/log₂(ML+1)⌉`，**但需 `ML·k ≤ lane`** | Huang 1974 / Volkov 2007 Fig.9 |
| **J** | **parallel prefix（沿 i）** | —— | —— | —— | **✗ 数值不稳定，文献明确排除** | 深度 `O(log n)` | Volkov 2007 §2.1；DDR Fig.4.1 |
| **K** | 免除法（det 递推 `p_k`，数符号变化） | 2（fma,fma） | 2 | **0** | **✗ `p_k` 12 行内 fp32 溢出**，无实用实现 | —— | 见 §4.1（无文献支持） |

**这张表的读法**：**A→C 是免费的**（把 `<0` 换成 `SignBit`，一条都不多）；**C→D 是 +1 条但换来硬件无关的正确性**；**F/H 是唯一能砍关键路径的**；**E 是最健壮但最贵**；**G 是最优工程折中**。

---

## §7 我们还有多少优化空间 / 有没有更便宜的防护

### 7.1 ① 「15 轮二分 + 每行 3 语句」还剩多少空间？

**先定位瓶颈（`[推导]`，依据 §4.2 的实测反推）**：
- 65 cycle/行步，一行只有 3 条向量语句 ⇒ **`Div` 的延迟就是这 65 cycle 的主体**。
- 沿 `i` 的依赖是**纯串行**的（`PM[i]` 需要 `PM[i−1]`），**无法用 ILP 掩盖**。
- 40 路向量化只把「不同位移」并起来，**没有缩短任何一条位移的关键路径**。

**所以优化空间必须从「缩短关键路径」而不是「减少指令数」去找。按性价比排序**：

| 优化 | 预期收益 | 风险 | 依据 |
|---|---|---|---|
| **① 把 15 轮循环外的一次性 `d[j] += pivmin` 折进对角**，内层回退到 3 语句 | **拿回 40~50%**（`[推导]`：这是「把地板挪出内层」的等价改写） | **⚠ 不能直接折**——见下方【关键陷阱】 | §2.3(b) |
| **② 双向（twist `r≈n/2`）计数，两条独立链交错** | **深度 ÷2 ⇒ 最多 2×** | 低（`LDLᵀ` 恒等式不变，计数结果完全一样） | §3.3 / `dlaneg.f` |
| **③ 符号测试排到 `Div` 之后** | 0~15%（让 cmp 与 div 重叠） | **零** | LAWN 172 §2.2 原文 |
| **④ `Div` → `Rcp` + `Mul`**（若 `Rcp` 是正确舍入） | **可能 2~3×** | **高**：非正确舍入的 `Rcp` 破坏单调性 ⇒ 计数翻边 | §4.1 原文（单调性证明只覆盖正确舍入） |
| **⑤ lane 从 40 提到 64（pad/对齐向量宽度）** | n=50/64 从 2 个 chunk 变 1 个 ⇒ **接近 2×** | 低 | Volkov 的 "pad to multiple of width" |
| **⑥ 15 轮 → 自适应轮数**（cluster 少打几轮，`scaled` 多打几轮） | 视数据 10~30% | 中（判据是固定 ATOL，改成 `max(ATOL, gap·RTOL)` 要重验） | `dlarrb.f` RTOL1/RTOL2 |
| **⑦ multisection** | **对我们 ≈ 0 甚至负**（lane 已满，见 §1.4） | —— | §1.4 `[推导]` |

**【关键陷阱 — 必须写清楚】**：①②里「把 `pivmin` 折进对角」**不能照字面做**：
- 若 `pivmin = 1e-30`，则 `d[j] + 1e-30 == d[j]` 在 fp32 下**恒为真**（`1e-30 ≪ eps·|d| ≈ 1.19e-7`）⇒ **地板完全消失，回到塌陷状态**。
- 要折进对角，`pivmin` 必须取 **`ε₃₂·max|d| ≈ 1.19e-7·‖d‖∞`**（LAWN 172 的 `η·max|T_{i,i+1}|` 同款）。此时：
  - ✓ 主元**永不为精确零**（扰动是 1 ulp 量级，真实有效）；
  - ✓ `e²/pivmin ≈ 8.4e6`，离 `3.4e38` 有 32 个数量级的余量（满足 `dlaebz` 的 `PIVMIN ≥ max|e²|·safmin`）；
  - ✓ 谱扰动 `~1.19e-7`，比判据①的 `1e-4` 小 **3 个数量级**；
  - ✓ 对 Toeplitz 型（`d≡const`）也有效：`d−x = −1` 被扰成 `−1+pivmin`，三点循环的闭合条件被打破。
- **代价：内层仍是 3 条语句，40~50% 全部退回。**

**净结论**：**15 轮 × 3 语句的 Sturm 本身没有多少「指令级」空间了（这个形态已经是文献里的地板）。空间全在关键路径上：双向（2×）+ lane 对齐（~2× n=50/64）+ 地板外移（拿回 40~50%），三者叠加乐观情形可把 n=50 从 23.79 µs 压到 6~10 µs 量级。** 这是**估算，不是实测**，必须上机验证。

### 7.2 ② 有没有比「加地板 +40~50%」更便宜且同样健壮的防护？

**有三条，按推荐度排序**：

**(1) 首选：`SignBit` 替换 `<0`，且什么都不加（代价 0）**
- 把累加从 `count += (PM < 0)` 改成 `count += SignBit(PM)`。
- 依据：DDR §5.3 证明「`±0 → ∓∞` 两步后计数自动 +1，两种符号都对」，且**在 Model 3（flush-to-zero）下界仍成立**（`|ΔT| ≤ M̄²/Ω + 3ω`）。
- **代价：0 条语句**。**前提**：硬件的 `Div` 在除零时给出 `±∞`（用户观测到 `−inf`，说明**成立**）。
- **但**：用户实测裸版会塌 ⇒ 说明失效点不在「判负方式」，而在**别处**（`±0` 符号丢失 / 商溢出 / fast-math 重排）。所以 (1) 单独上**可能无效**，需要先做诊断实验（见下）。

**(2) 次选：LAWN 172 / `DLANEG` 的「先快后验」（稳态代价 ≈ 0，最坏 2×）**
- 快路径 = 现在的裸 3 语句；每 8~16 行做**一次** `min|PM|` 归约（1 条指令摊到 8~16 行 ⇒ **+6%~12%**）；命中则**只重扫该块**（用 `dlaebz` 的 `|d|<pivmin ⇒ −pivmin`）。
- 依据：`DLANEG` 的 `BLKLEN=128` 就是这个结构；LAWN 172 实测该策略 "speed-ups over careful factorizations of **around 1.12**"（≈ 比 careful 快 12%），而 careful 本身是 basic 的 1.04~1.17×。
- **稳态比「加地板」便宜 30%+，且正确性 ≡ slow path 逐位相同。**

**(3) 备选：`dlaebz` 式夹紧做成 branchless 单条指令（代价 +1~2 条，但比 `+= 1e-30` 更健壮）**
- `pm = |pm| < pivmin ? -pivmin : pm`，`pivmin = ε₃₂·max|e|`。
- 比 `+= 1e-30` **多花 0~1 条**，但：**同时修「精确零」和「小主元溢出」两类**（`1e-30` 只修前者）；且 `−pivmin` 的负号给出 `dlaebz` 的左连续语义，比 `+1e-30` 更接近 LAPACK 的约定。
- 若硬件有 `abs` 输入修饰符（Volkov 描述的 GPU 有 "`|x|` and `−|x|`" free modifiers），则实际可能仍是 3 条语句。

**必须先做的诊断实验（否则上面全是猜测）**（`[推导]`，成本极低）：
在 host 上用同一段触发数据，分别测：
1. `Div(1.0f, +0.0f)` 与 `Div(1.0f, −0.0f)` 的返回值 —— 是否 `+inf`/`−inf`，还是都 `+inf`/都饱和到 `FLT_MAX`；
2. `SignBit(−0.0f)` 是否为 1（即 `−0` 符号是否被保留）；
3. `1.0f + 1e-38f` 是否等于 `1.0f`（建立次正规是否 FTZ）；
4. 裸递推在触发数据上的 `PM` 序列是否真的出现 `[−1, 0, −inf]` 三点周期 —— 若是，说明 `Div(x, −0)` 返回了 `−inf` 而 `d−x` 恰好 `= −1`、`e² = 1`（Toeplitz 型），**此时 `SignBit` 版本应当给出正确计数**；若 `SignBit` 版仍错，则失效在「商溢出」而不是「零主元」。

---

## §8 未证实 / 查不到清单（**不臆造**）

| # | 项目 | 状态 | 说明 |
|---|---|---|---|
| 1 | **n=64 三对角全谱的 µs 级最快记录** | **查不到** | Volkov 2007 图表从 n≈100 起；IJHPCA 2024 最小 2500；Huang 1974 是 ILLIAC IV 毫秒级。**没有任何 n≤64 的公开 µs 数据。** |
| 2 | **910B 上 fp32 `Div` 的吞吐/延迟** | **查不到** | CANN 公开文档只有 `Reciprocal` 指令存在性（<https://developer.huawei.com/consumer/en/doc/doccenter-capabilities/cannkit-reciprocal>），无 cycle 数。本文 §4.2 的 65 cycle/行步是**从用户实测反推的估计**。 |
| 3 | **910B 是否保留 `−0` 符号 / 是否 FTZ / 除零给 `±inf` 还是饱和** | **未知，必须实测** | 这是判定 §7.2(1) 能否单独生效的唯一关键。用户观测到 `−inf` 说明至少 `Div` 给 inf；`−0` 与 FTZ 未测。 |
| 4 | **「超过 n/4 个特征值二分更慢」的出处** | **未能证实** | 我查了 Reference-LAPACK `SRC/dsteqr.f`、`SRC/dsterf.f`、`SRC/dstebz.f` 头注释 + LAPACK Users' Guide §3.5，**均无此句**；`tql1.f` 不在当前 `SRC/` 下。**不当作已证事实。** |
| 5 | **twisted factorization「把计数成本减半」** | **未能证实（且与源码不符）** | `DLANEG` 上下两段合计仍是 `n` 行。文献只说它 (i) 绕开 r 处近奇异主元、(ii) 求 FP 向量时只用乘法。本文 §3.3 的「深度减半」是**我的推导**，不是文献原话。 |
| 6 | **Demmel/Marques/Parlett/Vömel 2008 (SIAM) 的任何数字** | **未取到全文** | 付费墙。只引用了「比较了 QR / BI / DC / MR 四个算法」这一事实（经 OSTI 摘要）。**未引任何数字。** |
| 7 | **Lo, Philippe, Sameh 1987 (IPSA) 原文** | **未取到全文** | `irisa.fr` 返回 403。本文对其内容的所有描述均**转引自 Volkov 2007 与 DDR 1995 的引用**，已标明。 |
| 8 | **「QQ 方法」** | **检索无命中** | `QQ method eigenvalue` / `qq algorithm tridiagonal` 无相关文献。不臆造。 |
| 9 | **计数误差 ±10 的严格理论证明** | **无直接文献** | DDR/LAWN 172 证明「合法实现只错 ±1」；「自修复失效 ⇒ 误差 O(n)」是**我基于 DDR §5.3 的推导**，标 `[推导]`。用户观测的 `[−1,0,−inf]` 三点周期与该推导自洽，但**未经独立文献确认**。 |
| 10 | **`numerical-linear-algebra.com` 那篇 essay 的可信度** | **非同行评议** | 是一篇带 SVG 图的网络长文（2026 检索），非期刊。其「±1 + 宽度带 `~3.5·n·u`」的结论**与 DDR/LAWN 172 一致**，故可作旁证，**不作为唯一依据**。 |
| 11 | **`1e-30` 地板在我们的失败数据上「清零坏点」的机理** | **部分推断** | 用户实测有效；我给出的机理（只在精确零处生效）是推导，需用 §7.2 的诊断实验确认。 |
| 12 | **multisection 对我们是否真的无收益** | **纯推导** | 依据「40 lane / 50~64 特征值 ⇒ lane 已满」，未经实测。若实际 lane 宽 64 且 n=256，结论可能反转。 |

---

## 附：本文引用的全部 URL

1. Demmel, Dhillon, Ren, *On the correctness of some bisection-like parallel eigenvalue algorithms in floating point arithmetic*, ETNA 3:116–149, 1995 — <https://www.cs.utexas.edu/~inderjit/public_papers/etna95_bisection.pdf>
2. 同上，TR UCB/CSD-94-805, 1994（摘要 + Fig.4.1 说明）— <https://www2.eecs.berkeley.edu/Pubs/TechRpts/1994/5599.html>
3. Marques, Riedy, Vömel, *Benefits of IEEE-754 Features in Modern Symmetric Tridiagonal Eigensolvers*, LAWN 172 / UCB//CSD-05-1414, 2005（SIAM J. Sci. Comput. 28(5), 2006）— <https://www.netlib.org/lapack/lawnspdf/lawn172.pdf>
4. Volkov & Demmel, *Using GPUs to Accelerate the Bisection Algorithm …*, UCB/EECS-2007-179, 2007 — <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2007/EECS-2007-179.pdf>
5. LAPACK `SRC/dlaneg.f` — <https://netlib.org/lapack/explore-html/dd/df8/dlaneg_8f_source.html>
6. LAPACK `SRC/dlaebz.f` — <https://netlib.org/lapack/double/dlaebz.f>
7. LAPACK `SRC/dlarrb.f` / `dsteqr.f` / `dsterf.f` / `dstebz.f` — Reference-LAPACK master（经 `gh api` 取原文）
8. Parlett & Vömel, *The Design and Implementation of the MRRR Algorithm*, LAWN 163（ACM TOMS 32(4), 2006）— <https://www.netlib.org/lapack/lawnspdf/lawn163.pdf>
9. Huang, Hui-Ming, *A Parallel Algorithm for Symmetric Tridiagonal Eigenvalue Problems*, CAC Doc. 109, Univ. of Illinois, 1974 — <https://www.ideals.illinois.edu/items/32637/bitstreams/106591/data.pdf>
10. Luszczek, Castaldo, Tsai, Mishler, Dongarra, IJHPCA 38(6):671–691, 2024 — <https://netlib.org/utk/people/JackDongarra/PAPERS/eigen-improve-ijhpca-2024.pdf>
11. Lessig, *GPU 讲义*（HPMC）— <https://hpac.cs.umu.se/~pauldj/courses/hpmc-11/Lessig-GPU-2.pdf>
12. LAPACK Users' Guide §3.5（node70），1999 — <https://netlib.org/lapack/lug/node70.html>
13. Demmel, Marques, Parlett, Vömel, SIAM J. Sci. Comput. 30(4), 2008（仅摘要）— <https://epubs.siam.org/doi/10.1137/070688778> ｜ <https://www.osti.gov/biblio/928868>
14. Marques, Demmel, Vömel, Parlett, ACM TOMS 35(1), 2008（Algorithm 880，仅摘要）— <https://dl.acm.org/doi/10.1145/1377603.1377611>
15. CANN AscendC `Reciprocal` 指令文档 — <https://developer.huawei.com/consumer/en/doc/doccenter-capabilities/cannkit-reciprocal>
16. *An eigenvalue count that cannot be slightly wrong*（网络长文，非同行评议）— <https://www.numerical-linear-algebra.com/essays/an-eigenvalue-count-that-cannot-be-slightly-wrong/>
