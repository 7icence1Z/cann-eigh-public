# LIT_TRIDIAG_BLOCKED_GEMM — 分块 Householder（WY）三对角化：公式、`b`、flop/同步/精度账、昇腾可行性

- **检索/写作日期**：2026-11-04
- **平台（固定上下文）**：昇腾 910B / Atlas A2（架构 2201），AscendC，40 AIV + 20 AIC，fp32；UB 188416 B/核；AIV 指令队列 Vector=64 / MTE2=16 / MTE3=16，AIC：Cube=16 / MTE1,2,3=32 / FixPipe=32；Cube fp32 86 TFLOPS（见 §8 待核对项），AIV fp32 ≈ 9.2 TFLOPS
- **任务**：fp32 实对称 `eigh`，要全部特征值 + 全部特征向量；形状 (15,1)(16,1)(50,3)(64,4)(200,3)(256,4)
- **已有实测（本文当作已知常数引用，不再复核）**：n=256 单步总 193 ms；三对角化 35 µs/矩阵；D&C 合并 19.5 ms/层；回变换 10.8 µs；回变换 flop 是三对角化 2× 而耗时只有 1/3.2 ⇒ 三对角化单位 flop 效率低 6.4×；逐列 Householder 需 254 次同步
- **证据标记**：`【源码】`= LAPACK/CANN 官方源码正文（可复核）｜`【实测】`= 本仓 `ref/research` 内实验输出或板上实测｜`【推导】`= 本文代数推导（附可验算式）｜`【未证实】`= 见 §8
- **铁律遵守**：本文件是本次任务唯一写出的内容；未修改任何 kernel 源码，未提交。

> 阅读提示：每个数字都带来源与年份；凡推断一律标 `[推导]`。凡查不到的，§8 单列，绝不补写。

---

## §0 七行摘要（每行一条可直接决策的结论）

1. **落地方案选「SY2SB 形态」而不是「DLATRD 形态」**：`DLATRD` 把 `W` 逐列用 `DSYMV`+4×`DGEMV` 建起来（level-2，`n³/6` 的 `SYMV` 永远留在 AIV）；`DSYTRD_SY2SB` 用面板 `DGEQRF` → `DLARFT` 得 `T` → `W = A₂₂(V·T)`（`DSYMM`+2×`DGEMM`，含 `−½V·(VᵀW)` 修正）→ `DSYR2K`，**全 BLAS-3，能整段搬上 AIC**。【源码 dsytrd_sy2sb.f:459-497】【推导】
2. **`b` 在 LAPACK 里是常数 32，不是 `√n`**：`ILAENV(1,'DSYTRD')=NB=32`、`ILAENV(2)=NBMIN=2`、`ILAENV(3)=NX=32`，3.9.0 与 master 同值，且**与 n 无关**；两阶段默认带宽 `KD=32`（单线程实数据）。文献里的 `b ≤ √(M/3)` 是**缓存上界**，不是最优值。【源码 ilaenv.f / iparam2stage.F】【源码 BDK2013】
3. **n=256 建议 `b=32`；n=200 → 32；n=64 → 16 或 32；n=50 → 16；n≤32 不分块。** 依据（`[推导]`，式见 §2.3）：面板冗余开销 `≈3b/n`（b=32,n=256 ⇒ +37.5%）、GM 搬运 `4n³/(3b)` B（b=32 ⇒ 0.82 MB ≈ 0.51 µs @1.6 TB/s）、屏障 `⌈(n−NX)/b⌉`（b=32,n=256 ⇒ **7 次**，对比 254 次）。
4. **分块不减少 flops，只换层次**：一阶段不分块 `n³/2` 乘加；DLATRD 形态 `n³/2+1.5n²b`（n=256,b=32 ⇒ 9.96 M，×1.19）；SY2SB 形态 `2n³/3+n²b`（⇒ 13.3 M，×1.59）——**多付 33% 买"100% 进 Cube"**，在 9.3× 的算力差面前是稳赚的。【推导 + 源码】
5. **只靠分块救不了 35 µs**：SYR2K 只占 2/3 flop（n=256 ⇒ 5.6 M 乘加），把它挪到 Cube 后剩下的 `SYMV` 面板（2.8 M 乘加，level-2）就成了新瓶颈。**必须同时把 `A·V` 也做成 Cube 的 `SYMM/GEMM`（即 SY2SB 形态）**。但即便如此，n=256 的算力本身只要 0.4 µs，**真正的地板是喂 20 个 AIC 的搬数**：`V/W` 若每块广播，总量 `8n²·核数 = 10.5 MB`（**与 `b` 无关**）= 6.6 µs @1.6 TB/s。⇒ 必须走"面板全核冗余计算、`V/W` 不出核"的拓扑，估计可到 **4–5 µs**（35 µs 的 7–9×）；次优拓扑（单核全 UB）7.8 µs；朴素 SUMMA 广播 8.5 µs。见 §4.4 三张拓扑对比表。【推导】
6. **精度上没有"分块破坏正交性"的文献结论**：`H = I − V T Vᵀ` 在精确算术下严格正交（条件 `T + Tᵀ = T(VᵀV)T`，`[推导]`）；fp32 下实测 `SSYEVD`（LAPACK 分块 WY + D&C）在 n=256 得 `‖VᵀV−I‖_F = 1.64e-5 ≈ 138·u = 1.08·n·u`，正好落在 `n·u` 标度上，没有额外恶化。【实测 exp_fp32_ortho_out.txt】【文献 Joffrain 2006】
7. **两阶段（带状 + bulge chasing）在 n≈256 不值得**：阶段二 `4n²b` 乘加（n=256,b=32 ⇒ 8.4 M）+ `n−2` 次串行依赖，总账 ≥ 一阶段分块 1.5×；ELPA 官方实测 **n=1024 时两阶段还输 18%**（0.13 s vs 0.11 s），n=8192 才反超 1.9×。n=256 的文献最优是"一阶段分块 + D&C"。【文献 BDK2013 / Bungartz 2020】

---

## §1 分块 Householder 的权威公式（WY 表示 `H = I − V·T·Vᵀ`）

### 1.1 单反射子与块反射子的定义

【源码】`netlib/lapack/double/dlarfg.f`（v3.3.1）与 `dsytrd.f` 头注释给出的形式：

```
单反射子：  H(i) = I − τ · v vᵀ ，  v(i) = 1（不显式存储），v 的支撑集在 i 之后
块反射子：  H = H(1)·H(2)···H(k)  （或其转置顺序）  =  I − V T Vᵀ
```

【源码】`dlarft.f` 头注释逐字：`H = I - V * T * V**T`（`STOREV='C'`，按列存 `V`）。`DIRECT='F'` ⇒ `H=H(1)…H(k)`、`T` 上三角；`DIRECT='B'` ⇒ `H=H(k)…H(1)`、`T` 下三角。
`DIRECT` 的选择是**硬约束**，不是风格：三对角化（下三角存储）必须 `Q = H(1)H(2)…H(n−1)`，因此 `DIRECT='F'`、`T` 上三角。

### 1.2 `T` 的递推（逐字公式）

【源码】`dlarft.f`（v3.3.1）`DIRECT='F'` 分支的循环体，数学化后是：

```
for i = 1 : k
    s_i      = V(1:n, 1:i−1)ᵀ · V(1:n, i)          ! 只需非零行段
    t(1:i−1,i) = − τ_i · s_i
    t(1:i−1,i) = T(1:i−1, 1:i−1) · t(1:i−1,i)      ! DTRMV('Upper','No-trans','Non-unit')
    t(i,i)     = τ_i
end
```

即增量形式（`[推导]`，与源码等价）：

```
T_{i} = [ T_{i−1}   −τ_i·T_{i−1}·(V_{i−1}ᵀ v_i) ]
        [    0                τ_i               ]      ← (i×i) 上三角
```

- `T` 的对角元就是 `τ_i`；`T` 由 `(V, τ)` 唯一确定（**给定 `V` 的顺序与 `DIRECT`**）。
- 计算量 `[推导]`：`Σ_i [ (n−i+1)(i−1) + (i−1)²/2 ] = O(k n²)` 主导项 `k²n`；`k=b` 时每块 `O(b²n)`，整体 `O(n²b)`，与 §2 的 `n²b` 项同阶，n≤256 时占比 <2%。
- **`T` 不是正交矩阵**，`S = T⁻¹` 也不是；正交的是 `I − V T Vᵀ`。`[推导]`：`(I−VTVᵀ)ᵀ(I−VTVᵀ) = I − V(Tᵀ+T)Vᵀ + V Tᵀ(VᵀV)T Vᵀ`，故

```
正交 ⇔  T + Tᵀ = T (VᵀV) T          (compact-WY 条件)
```

这正是 Schreiber & Van Loan 1989 定义 `T` 的方式（`T` 取 `(VᵀV)⁻¹` 的上三角部分），Joffrain et al. 2006 给的是同一对象的**定理化刻画 + 更省算的 UT 变体**。

### 1.3 `V` 的更新（面板内）

【源码】`dlatrd.f` 与 `dsytrd.f` 头注释（n=5,nb=2 的示意）：

```
UPLO='L': Q = H(1)H(2)…H(nb)，H(i)=I−τ v vᵀ，v(1:i)=0，v(i+1)=1，v(i+2:n) 存入 A(i+2:n,i)
UPLO='U': Q = H(n)…H(n−nb+1)，v(i:n)=0，v(i−1)=1，v(1:i−1) 存入 A(1:i−1,i)
```

即：**`V` 是被"就地覆盖"在 `A` 的严格三角部分里的**——面板里每算出一个反射子就把 `v` 写进 `A` 的下（上）三角，`1` 写在次对角位置的显式元素上。因此 `V` 不需要额外存储，但**需要一次显式物化（把 `1` 补上、把面板以上清零）才能给 Cube 当输入**，这一步在 Ascend 上意味着额外的 GM↔UB 搬运（§4.3）。

### 1.4 `A ← A − V Wᵀ` 的精确形式：两条权威路线

#### 路线 A：`DLATRD` 形态（一阶段分块；LAPACK `DSYTRD` 用的就是它）

【源码】`dsytrd.f`（v3.3.1）循环体逐字：

```fortran
CALL DLATRD( UPLO, I+NB-1, NB, A, LDA, E, TAU, WORK, LDWORK )
*        Update the unreduced submatrix A(1:i-1,1:i-1), using an
*        update of the form: A := A - V*W**T - W*V**T
CALL DSYR2K( UPLO, 'No transpose', I-1, NB, -ONE, A( 1, I ),
$            LDA, WORK, LDWORK, ONE, A, LDA )
```

`DLATRD` 内部对每一列（`UPLO='L'` 分支，逐字）：

```fortran
CALL DGEMV('N', N-I+1, I-1, -ONE, A(I,1), LDA, W(I,1), LDW, ONE, A(I,I), 1)  ! 尾块列更新
CALL DGEMV('N', N-I+1, I-1, -ONE, W(I,1), LDW, A(I,1), LDA, ONE, A(I,I), 1)
CALL DLARFG( N-I, A(I+1,I), A(MIN(I+2,N),I), 1, TAU(I) )                    ! 生成反射子
CALL DSYMV('Lower', N-I, ONE, A(I+1,I+1), LDA, A(I+1,I), 1, ZERO, W(I+1,I),1) ! w = A·v  ← level-2 主项
CALL DGEMV('T', N-I, I-1,  ONE, W(I+1,1), LDW, A(I+1,I), 1, ZERO, W(1,I), 1)  ! 4 个 nb 宽修正
CALL DGEMV('N', N-I, I-1, -ONE, A(I+1,1), LDA, W(1,I),  1, ONE,  W(I+1,I),1)
CALL DGEMV('T', N-I, I-1,  ONE, A(I+1,1), LDA, A(I+1,I),1, ZERO, W(1,I),  1)
CALL DGEMV('N', N-I, I-1, -ONE, W(I+1,1), LDW, W(1,I),  1, ONE,  W(I+1,I),1)
CALL DSCAL( N-I, TAU(I), W(I+1,I), 1 )
ALPHA = -HALF*TAU(I)*DDOT( N-I, W(I+1,I), 1, A(I+1,I), 1 )                   ! ← ½ 修正
CALL DAXPY( N-I, ALPHA, A(I+1,I), 1, W(I+1,I), 1 )
```

`[推导]` 数学形式（第 `i` 列，尾块 `m=n−i`）：

```
w = τ_i·( A_tail·v − V_prev·(W_prevᵀ v) − W_prev·(V_prevᵀ v) )
w ← w + α·v ,  α = −½·τ_i·(wᵀ v)                  ← 对称化修正（必须，见 §6.3）
```

**注意 `−½` 那一行不是可选优化**：它让 `wᵀv` 与 `v` 的尺度一致，使 `H = I − v wᵀ − w vᵀ` 是**精确的**对称、对合的 rank-2 反射（否则只剩"近似反射"，误差 O(1)，本仓 `W571x_WY_FORMULA.md` §4 实测残差 1.247）。

#### 路线 B：`DSYTRD_SY2SB` 形态（两阶段的第一阶段；**推荐落到沿昇腾的写法**）

【源码】`SRC/dsytrd_sy2sb.f:455-497`（master，下三角分支）逐字：

```fortran
CALL DGEQRF( PN, KD, A(I+KD,I), LDA, TAU(I), WORK(S2POS), LS2, IINFO )   ! 1) 面板 QR → V
CALL DLASET( 'Upper', PK, PK, ZERO, ONE, A(I+KD,I), LDA )                ! 2) 补 v 的首位 1
CALL DLARFT( 'Forward', 'Columnwise', PN, PK, A(I+KD,I), LDA, TAU(I), WORK(TPOS), LDT )  ! 3) T
CALL DGEMM( 'N','N', PN, PK, PK, ONE, A(I+KD,I), LDA, WORK(TPOS), LDT, ZERO, WORK(S2POS), LDS2 )  ! 4) S2 = V·T
CALL DSYMM( 'Left', UPLO, PN, PK, ONE, A(I+KD,I+KD), LDA, WORK(S2POS), LDS2, ZERO, WORK(WPOS), LDW ) ! 5) W = A22·(V·T)
CALL DGEMM( 'C','N', PK, PK, PN, ONE, WORK(S2POS), LDS2, WORK(WPOS), LDW, ZERO, WORK(S1POS), LDS1 ) ! 6) S1 = (VT)ᵀW
CALL DGEMM( 'N','N', PN, PK, PK, -HALF, A(I+KD,I), LDA, WORK(S1POS), LDS1, ONE, WORK(WPOS), LDW )   ! 7) W ← W − ½V·S1
CALL DSYR2K( UPLO, 'N', PN, PK, -ONE, A(I+KD,I), LDA, WORK(WPOS), LDW, ONE, A(I+KD,I+KD), LDA )     ! 8) A22 ← A22 − V Wᵀ − W Vᵀ
```

`[推导]` 八步的数学：

```
V   = 面板反射子矩阵（PN×b，单位下梯形）
T   = compact WY 因子（b×b 上三角，§1.2）
S2  = V·T                         （PN×b）
W   = A₂₂·(V·T)                   （PN×b）      ← 这就是"显式形成 A·V"的那一手
S1  = (V·T)ᵀ·W = Tᵀ(Vᵀ A₂₂ V)T    （b×b）
W  ← W − ½·V·S1                                  ← 保证 VᵀW 对称
A₂₂ ← A₂₂ − V·Wᵀ − W·Vᵀ                          ← rank-2b 更新（只碰尾块）
```

第 7 步的 `−½V·S1` 与路线 A 的 `ALPHA = −½τᵢ(wᵀv)` 是**同一个修正**的块版本（本仓 `W571x_WY_FORMULA.md` §5 记作 `W = A V T − ½ V C`，`C = Tᵀ(VᵀAV)T`，经与源码逐字比对一致）。

### 1.5 「只更新未三对角化的尾块」vs「利用对称只算三角半」——三个不同的 flop 账

设第 `k` 个面板之后尾块阶数 `m = n − kb`，面板宽 `b`（= `k` 列 / `PK`）。`[推导]`，按**乘加次数（FMA）**计：

| 写法 | 尾块更新代价 | 说明 |
|---|---|---|
| 只算一个三角（`DSYR2K` 带 `UPLO`，**LAPACK 的做法**） | `b·m²` FMA | 三角元素 `m²/2` 个 × `2b` 次乘加 |
| 两个独立 `DGEMM`（`A − V Wᵀ − W Vᵀ` 全矩阵） | `2b·m²` FMA | 翻倍；除非你只想更新"还没算过的那半行块" |
| 双三角都存都更新（不分块教材计数） | `4b·m²` | 这就是 GVL 那套 `4/3n³` 的来由 |
| **合计（尾块，`Σ_{m=n,n−b,…}`）** | `Σ_k b·m² ≈ n³/3` FMA | 恒等于不分块的 rank-2 部分 |

**结论（可直接写进设计文档）**：
- "只更新尾块"省下的是**已经三对角化部分**的全部工作（`n³/3 → 0`），这是分块最本质的收益；
- "只算三角半"再省 2×（`2b m² → b m²`），是 `DSYR2K` 相对两个 `DGEMM` 的全部价值；
- 两者叠加后，尾块更新恰好等于不分块的 `n³/3`——**分块从不"减少"这部分 flop，只把 `m` 次 rank-2 换成 1 次 rank-2b**（屏障 `m → 1`）。

### 1.6 两条路线的总 flop（n=256、b=32 代入）

`[推导]`（FMA = 乘加；换算成硬件口径的 TFLOPS 要 ×2）：

| 形态 | 主项 | n=256,b=32 | 相对不分块 | level-3 占比 |
|---|---|---|---|---|
| 不分块 `DSYTD2` | `SYMV n³/6` + `SYR2 n³/3` = `n³/2` | 8.39 M | 1.00× | 2/3 |
| `DLATRD`（一阶段分块） | `n³/2 + 1.5n²b` | 9.96 M | **1.19×** | 2/3（`SYMV` 仍在 AIV） |
| `SY2SB`（显式 `A·V`） | `2n³/3 + n²b` | 13.28 M | **1.59×** | **≈1（全 GEMM/SYR2K）** |

`[推导]` SY2SB 何时反而更省：两者之差 `2n³/3+n²b − (n³/2+1.5n²b) = n³/6 − 0.5n²b < 0 ⇔ b > n/3`。n=256 ⇒ `b>85` 时 SY2SB 连 flop 都更省；`b≤32` 时它多付 ≤33% 的 flop，但换来整段可上 Cube（9.3× 算力差），净赚。

---

## §2 `b` 的最优值：文献怎么说，我们该取多少

### 2.1 LAPACK 的实际值（源码事实，不是传说）

【源码】`SRC/ilaenv.f`（master，LAPACK 3.12.x）：

```fortran
ELSE IF( SNAME .AND. C3.EQ.'TRD' ) THEN
   NB = 32                          ! ISPEC = 1: DSYTRD 的 optimal blocksize
...
NBMIN = 2                           ! ISPEC = 2: 最小分块门槛
...
ELSE IF( SNAME .AND. C3.EQ.'TRD' ) THEN
   NX = 32                          ! ISPEC = 3: 交叉点（N<NX 走不分块）
```

【源码】`v3.9.0/SRC/ilaenv.f:385-386` 同值：`ELSE IF( SNAME .AND. C3.EQ.'TRD' ) THEN / NB = 32`。**跨版本一致，且公式里不出现 `N1`**。

`[推导]` 由 `dsytrd.f` 的循环可得 `b` 的三个直接后果（n=256）：

```
面板数（=全核屏障数）  P    = ⌈(n − NX)/b⌉ = ⌈224/32⌉ = 7      （对比逐列 254 次）
面板冗余 flop          R    = 1.5·n²·b     = 3.15 M FMA（base 的 37.5%）
GM 三角读写量          Q    ≈ 4n³/(3b) B   = 0.82 MB
其中  R/base ≈ 3b/n  ， Q ∝ 1/b     ← 一个升一个降，才有"最优点"
```

### 2.2 「`b ≈ √n`」这个说法：**在文献里找不到依据**

- LAPACK 参考实现的 `NB` 是**常数 32**，与 `n` 无关（§2.1 源码）。
- 两阶段的带宽 `KD` 也**基本与 n 无关**，只随线程数变（【源码】`SRC/iparam2stage.F:272-300`，`ISPEC=17/18`）：

  | 线程数 | 实数据 `KD / IB` | 复数据 `KD / IB` |
  |---|---|---|
  | 1 | **32 / 16** | 16 / 16 |
  | 2–4 | 64 / 32 | 64 / 32 |
  | >4 | 160 / 40 | 128 / 32 |

  源码注释逐字：`Could be also dependent from N but for now it depend only on sequential or parallel`——**LAPACK 作者自己承认 N 依赖还没做**。
- 文献里唯一形如"平方根"的规则是**缓存上界**：【文献】Ballard/Demmel/Knight 2013 对 SBR 的假设 `2 ≤ b ≤ √(M/3)`（`M` = 快存容量），这是"带子放得下"的约束，不是最优性结论。
- 因此：**`√n` 对本问题没有权威出处**，`√256 = 16` 恰好也在候选区，但不能当"文献结论"用（§8 记录）。

### 2.3 我们的 `b`：用"屏障 × 冗余 flop × 搬运"三本账定

`[推导]` 取平台常数：Cube fp32 实测可达 ≈ 65 TFLOPS（=32.5 T-FMA/s，见 §4.1）、HBM 1.6 TB/s、单次全核屏障代价记为 `τ_s`。n=256 时把三条曲线列出：

| `b` | 屏障 `⌈224/b⌉` | 冗余 flop（占 base） | GM 三角读写 | Cube 时间\* | 搬运时间\* |
|---|---|---|---|---|---|
| 8 | 28 | 0.79 M（9%） | 2.81 MB | 0.28 µs | 1.76 µs |
| 16 | 14 | 1.57 M（19%） | 1.47 MB | 0.31 µs | 0.92 µs |
| **32** | **7** | **3.15 M（38%）** | **0.80 MB** | **0.36 µs** | **0.50 µs** |
| 64 | 4 | 6.29 M（75%） | 0.47 MB | 0.46 µs | 0.30 µs |

\* Cube 时间按 SY2SB 形态 `2n³/3+n²b` 计；搬运按"每块把尾三角读一次写一次"（乐观下界，未含 `V` 广播与格式转换）。

`[推导]` 完整成本模型（每矩阵，单位 µs；`τ_s` = 单次全核屏障）：

```
T(b) = (2n³/3 + n²b)/f₃ + (4n³/(3b))/BW + τ_s·⌈(n−32)/b⌉ + 广播项
广播项 = 8n²·N_core/BW   ← 与 b 完全无关（每块广播 2nb·4 B × N_core，共 n/b 块）
```

n=256、`f₃=32.5 T-FMA/s`、`BW=1.6 TB/s`、`N_core=20`、`τ_s=0.14 µs`（由"35 µs / 254 次同步"反解的上界）代入：

| `b` | FMA | Cube µs | A 三角搬运 µs | 屏障 | 屏障 µs | `V/W` 广播 µs | **合计** |
|---|---|---|---|---|---|---|---|
| 16 | 12.2 M | 0.38 | 0.92 | 14 | 1.96 | 6.55 | 9.8 |
| **32** | 13.3 M | 0.41 | 0.53 | 7 | 0.98 | 6.55 | **8.5** |
| 64 | 15.4 M | 0.47 | 0.31 | 4 | 0.56 | 6.55 | 7.9 |

**读法（也是本文档最重要的一条工程结论）**：
- `b` 从 16 加到 64，合计只从 9.8 µs 降到 7.9 µs——**因为广播项 6.55 µs 与 `b` 无关，`b` 已经不是主导变量**。分块 `b` 的调参收益上限 ~20%，远小于"要不要广播 `V/W`"这一决策（见 §4.4：改成面板冗余后 8.5 → 4.5 µs）。
- 因此在 `b` 上**不必冒险**：取 **32**（与 LAPACK 常数一致、UB 只用 46%、面板数 7 能压进"≤8 次屏障"预算、冗余 flop 38%），把 `b=64`（UB 88%、冗余 75%、`T` 条件数更差，见 §6.3）留给"实测 `τ_s ≳ 2 µs` 且 UB 双缓冲测试通过"之后再试。

### 2.4 逐形状建议

| n | 建议 `b` | 理由 |
|---|---|---|
| 15 / 16 | 不分块（`NX=32` 规则自动走不分块） | 单面板一次就完，分块只剩开销 |
| 50 | **16** | `b=32` 时冗余占比 `3b/n=1.9`（190%！）不可接受；16 → 96% |
| 64 | **16**（或 32 试跑） | 16 ⇒ 冗余 75%、屏障 4；32 ⇒ 冗余 150%、屏障 2；若 `τ_s>2 µs` 选 32 |
| 200 | **32** | 冗余 48%、屏障 7、尾巴 8 列（`KK=192`，见 §7） |
| 256 | **32** | 见 §2.3；`b=32` 恰好整除，尾巴 = 0 |

> **工程口径**：两条约束要分开看——
> ① **n ≥ 128 时 `3b/n ≤ 0.5` 是硬上限**（它是 Cube 预算里的冗余占比：n=256 ⇒ `b≤42`，与 `b=32` 一致）。
> ② **n ≤ 64 时这条上限失效**：此时 Cube 根本喂不满（`m ≤ 64` 只剩 4 个 16 宽的 tile），冗余 flop 的绝对值也小到无所谓（n=50,b=16 ⇒ 0.12 M FMA = **0.03 µs**），真正该省的是**屏障次数**，所以反而倾向 `b` 大一点。n≤64 建议先按不分块 + AIV 把正确性打稳，再单独评估分块值不值。

---

## §3 flop 与同步的精确账（含精度）

### 3.1 同步数

`[推导]`（由 `dsytrd.f` 循环结构）：

```
分块后同步数 = ⌈(n − NX)/b⌉   （NX = 32，最后一屏交给不分块 DSYTD2）
n=256: b=32 → 7    b=16 → 14    b=8 → 28      不分块: n−2 = 254
```

**注意**：这 7 次是"面板 → 尾块更新"的**全核屏障**；面板内部仍有 `b−1` 次细粒度依赖（每列一个反射子），但在 Ascend 上它发生在**单核内**（面板可在一核上串行完成，或按 `W571x_A2_BLOCKED_TEMPLATE.md` 的"全核重复计算"方案），没有核间屏障。**这是"分块把 254 次同步降到 7 次"的真正机制**——不是让算法并行，而是把同步从"每列一次"改成"每块一次"。

### 3.2 flop：`4/3n³` 还是别的？

口径必须一次说清（否则所有数字都会差 2×）：

```
FMA（乘加次数）  ← 本文一律用这个
flops（硬件口径）= 2 × FMA
```

`[推导]` 各形态的 FMA 总量（`Σ_{m}` 从 `n` 递减到 1）：

```
不分块：  SYMV: Σ m²/2 = n³/6  ；SYR2: Σ m² = n³/3  ⇒ 总 = n³/2 FMA（= n³ flops）
分块 A（DLATRD）：尾块 SYR2K = n³/3 ；面板 SYMV = n³/6 ；面板 6×GEMV = 1.5n²b  ⇒ n³/2 + 1.5n²b
分块 B（SY2SB）：尾块 SYR2K = n³/3 ；显式 A·V = n³/3 ；小项 2b²·m = n²b      ⇒ 2n³/3 + n²b
```

- 教材常引的 **`4/3n³` flops**（GVL §8.3.1）= `2/3n³` FMA，是**双三角都更新**的计数；我们只存一个三角并用 `DSYR2K`，等价于把 `4/3n³` 砍成 `n³` flops（`n³/2` FMA）。**两者不矛盾，是存储约定不同**（§1.5 第三行）。
- 因此对"分块后 flop 是 `4/3n³` 还是别的"的回答是：**分块本身不改变主项**（还是 `Σ b m² = n³/3` 的尾块更新 + `n³/6` 的 `A·v`），只在 SY2SB 形态下**主动多付 `n³/6`** 换全 GEMM，外加两种形态都有的 `O(n²b)` 面板项。

### 3.3 精度：分块会不会坏正交性？

**(a) 精确算术下，WY 表示严格正交。** `[推导]` 见 §1.2 的条件式 `T + Tᵀ = T(VᵀV)T`；`[文献]` Schreiber & Van Loan 1989（SIAM J. Sci. Stat. Comput. 10(1)，doi:10.1137/0910005）定义 compact WY 即以此为准；Joffrain et al. 2006（ACM TOMS，doi:10.1145/1141885.1141886）把它升成定理并给出更省的 UT 变体。

**(b) fp32 下的正交性保持：实测落在 `n·u` 标度，无额外恶化。**
【实测】`ref/research/exp_fp32_ortho_out.txt`（本项目脚本，scipy `ssyevd` = LAPACK 分块 WY + D&C + SORMTR，真 fp32）：

```
 n    family    ‖VᵀV−I‖_F    FRO/u0    FRO/(n·u0)
 64  random      5.43e-06      45.5        1.42
128  random      1.03e-05      86.3        1.35
256  random      1.64e-05     137.9        1.08
```

`[推导]` 解读：`‖VᵀV−I‖_F ≈ 1.0–1.4 × n·u`，即**误差随 `n` 线性、常数 ~1**，与不分块算法的经典界同阶。**没有"分块把 `n·u` 抬成 `n²u` 或 `b·κ·u`"的现象**。这条恰好是"分块不会毁掉后续 D&C"的最直接证据（同一批实验里 `res/u = 0.0`）。

**(c) 文献里"分块损失正交性"的结论只存在于低精度 QR 语境。**
【文献】Benner/Köhler/Liu/Oktay 2026（arXiv:2610.38537）对**块 Householder QR + WY** 在 fp16 下的正交性损失（LOO）给出界：`≈ 单位舍入 4.8e-4`；并强调"即使达到这个水平也需要在关键部位用高精度"。这说明：**WY 本身不放大误差，放大误差的是精度**；在 fp32（`u=6e-8`）下对应界 ~`n·u`，与 (b) 实测吻合。**针对"三对角化"的专门精度结论，我没找到**（§8）。

---

## §4 在 AscendC（910B / A2）上的可行性

### 4.1 先用 Cube 还是 AIV？——**都用：Cube 拿 `SYR2K` + `A·V`，AIV 拿 `O(n²)` 的小活**

前提事实（关键，决定整份预算）：**910B 有原生 fp32 Cube**。【文献】arXiv:2507.23387（SGEMM-cube，2026）§6.1 平台表逐字：`FP32 NPU reference: Ascend 910B3. 20 AI cores at 1.8 GHz ... Unlike the 910A it supports native FP32 GEMM, with a theoretical peak of 73.73 TFLOP/s`。这段把两件事钉死了：(i) A2/910B **不需要**"3×fp16 模拟 fp32"（那是 910A 的路子，该文实测 65.3 TFLOP/s = 3-GEMM 等效峰值的 77%）；(ii) 20 核 × 1.8 GHz 的 fp32 理论峰 ≈ **73.73 TFLOPS**。

`[推导]` 与我们手上"86 TFLOPS"的差：73.73（20 核 1.8 GHz，文献实测平台）vs 86（本仓设定）——差 17%，可能是 SKU/频率/双发射口径差异，**按 73.73 做保守预算、按 65 TFLOPS 做工程可达值**（§8 记为待核对项）。

`[推导]` 分工判据（n=256, b=32 那一块）：

```
SYR2K 形状 = A₂₂(m×m) ← V(m×b) Wᵀ(b×m)：本质是 k=b 的 GEMM
  AIC 侧：m=256, k=32(=2 个 16 深), 输出 256×256 → 20 核按 16 列切片，恰好 16 核吃满
          每核 256×16 输出、k=32 ⇒ 16 个 16×16 MAC tile × 2 = 32 条 Cube 指令/核
  AIV 侧：m² 个元素逐点 2b 次乘加，无复用、level-2，40 核也追不上
⇒ 判据：m ≥ 64 且 b ≥ 16 的尾块更新 / A·V / Q 累积，一律 AIC
```

**唯一必须留在 AIV 的**：`DLARFG`（列范数 + 缩放，`O(n)`，含除法和开方）、`T` 的递推（`b×b` 三角，`O(b²n)`）、对角/次对角回填。这些是 `O(n²)` 量级，n=256 时 <2% flop。

**⚠️ 最重要的负面结论**：只把 `SYR2K` 搬到 Cube **不够**。`[推导]` 按现有实测倒推：三对角化 35 µs、base `n³/2 = 8.39 M` FMA ⇒ 有效算力 `0.24 T-FMA/s`（≈ AIV 峰值的 5%），典型的 level-2 打满。若只把 2/3（5.6 M FMA）挪到 Cube（0.17 µs）而面板 `SYMV`（2.8 M FMA）仍留在 AIV，则新下限仍由 AIV 的 level-2 决定 —— **必须同时把 `A·V` 也做成 `DSYMM/GEMM`（即 §1.4 路线 B）**。但算力只是一半故事：**n=256 的全部 flop 在 Cube 上只要 0.41 µs，地板是搬数**，见 §4.4 的拓扑表。

### 4.2 UB 预算：够，而且有余量（n=256）

`[推导]`（全部 fp32 = 4 B/元素；UB = 188416 B ≈ 184 KB）：

| `b` | `V`(n×b) | `W`(n×b) | `T`(b×b) | 面板 `p/w` 向量 | `A` 的 16 行 tile | 合计 | 占 UB |
|---|---|---|---|---|---|---|---|
| 16 | 16 KB | 16 KB | 1 KB | 1 KB | 16 KB | **50 KB** | 27% |
| 32 | 32 KB | 32 KB | 4 KB | 1 KB | 16 KB | **85 KB** | 46% |
| 64 | 64 KB | 64 KB | 16 KB | 1 KB | 16 KB | **161 KB** | 88%（紧，无余量做双缓冲） |

- `b=32` 时还剩 ~100 KB，够给尾块的**双缓冲**（MTE2/MTE3 与 Cube 重叠）——这是必须的，否则搬运时间不能与计算重叠。
- `b=64` 时 UB 只剩 23 KB，双缓冲做不开；且冗余 flop +75%、`T` 的条件数更差（§6.3）。**先不用。**
- 另一条极端方案 `[推导]`：n=256 的**整个下三角** 128 KB 能塞进 184 KB 的 UB ⇒ "A 只从 GM 读一次、零回写"。代价是只剩 56 KB 放 `V/W/T/双缓冲`（`b≤16`），**且必须让 1 个核算完**（其余核空转）——见 §4.4 拓扑 A，实测预估 7.8 µs，比多核拓扑差。

### 4.3 GM↔UB 搬运量（新瓶颈，必须提前算）

`[推导]`：每块把尾三角读一次、写一次（`4·m(m+1)/2` B），`b=32, n=256`：

```
每块搬运：读 128 KB + 写 128 KB（m=256 那块）
全流程：  Σ_k 4·m_k²/2·2 ≈ 4n³/(3b) = 0.80 MB   @1.6 TB/s ⇒ 0.50 µs
b=16 ⇒ 1.47 MB (0.92 µs)； b=64 ⇒ 0.47 MB (0.30 µs)
```

再加两项**量级更大**的搬运（`[推导]`，都在 §2.3 的表里）：

1. **`V`/`W` 的广播（这项决定成败）**：每块要把 `V`(n×b) + `W`(n×b) 发到每个参与核。总量

   ```
   Σ_块 2·n·b·4 B · N_core = 8·n²·N_core B        ← 与 b 无关！
   n=256, N_core=20 ⇒ 10.5 MB ⇒ 6.55 µs @1.6 TB/s（是尾三角搬运的 8 倍）
   ```

   **这是 n=256 分块三对角化的真实地板**，也解释了为什么"把 flop 挪进 Cube"只换来 4–9× 而不是 60×。详见 §4.4 的三条拓扑。
2. **nd2nz / 分形格式转换**：Cube 的 fp32 输入通常要求 NZ（分形）排布，`ND → NZ` 需要额外搬运/重排。**具体是否强制、开销多少，我没有拿到 CANN 文档级证据**（§8 U3），必须先在板上量一次 `AIV 写 UB → Cube 读` 的格式开销。

### 4.4 三条部署拓扑（这比调 `b` 重要 5 倍）

`[推导]` 以 n=256、`b=32`、SY2SB 形态、Cube 32.5 T-FMA/s（20 核合计）、BW 1.6 TB/s、`τ_s=0.14 µs` 估算：

| 拓扑 | 做法 | 计算 µs | 搬运 µs | 屏障 µs | **合计** | 相对 35 µs |
|---|---|---|---|---|---|---|
| **B（推荐）** | 20 核，**面板全核冗余计算**（`V/T` 生成不出核），`A` 尾三角按列切片分布 | 2.6（面板，每核重复）+ 0.4（`SYR2K`） | 0.5（A 三角） | 0.98 | **≈ 4.5** | **7.8×** |
| A | 单核，整个下三角驻 UB，零广播零回写 | 7.8（1 核 4.3 TFLOPS） | ≈0 | 0（单核无核间屏障） | **7.8** | 4.5× |
| C | 20 核 SUMMA 式：`V/W` 每块广播 | 0.4 | 0.53 + **6.55（广播）** | 0.98 | **≈ 8.5** | 4.1× |
| — | 现状（全 AIV、逐列 level-2） | — | — | 254 次 | **35** | 1× |

**结论**：
- **必须做 B**：把面板（`DLARFG` + `T` 递推 + `V·T`）在每个 AIC 上重复算一遍，用 ~20× 的冗余面板 flop（2.6 µs）换掉 6.55 µs 的 `V/W` 广播。**冗余算面板比广播它便宜 2.5 倍**——这是昇腾"无跨核共享 UB"架构下的特殊结论，和 CPU/GPU 上的最优策略相反（那里广播走共享缓存/`__shfl`/L2，几乎免费）。
- 拓扑 A 是**保底方案**：实现最简单（一个核、无同步、无广播），7.8 µs 已经是 4.5× 收益；先把 A 跑通拿到正确性，再上 B。
- 拓扑 C 是**要避开的陷阱**：它看起来"最标准"（SUMMA/2D 分块），但在 `V/W` 广播上全部亏光。

### 4.5 有没有人在昇腾上做过分块 Householder？

**没找到。** 已做检索：`gh search repos/code`（`AscendC` + `householder`，0 命中；`eigh` 在 `CANN` org 下 0 命中）、`gh api search/repositories q=org:CANN`（空结果，org 名可能不对）、CSDN/CANN 社区中文检索（只命中 `slogdet` / 矩阵乘优化类算子，无三对角化 / Householder）。**结论：本方案没有可参考的昇腾先例，属于自研**（§8 记录检索范围）。

---

## §5 替代方案对比：两阶段在 n=256 上是否更优？

### 5.1 两阶段的账（用文献的 flop 模型）

【文献】Ballard/Demmel/Knight 2013（UCB EECS-2013-131，Table I）：**带矩阵三对角化 4n²b 乘加**（LAPACK [Kaufman 2000]），SBR 5n²b，改进 Murata-Horikoshi 6n²b。阶段一（稠密→带）等价于 §1.4 路线 B，`2n³/3` FMA 级。

`[推导]` n=256、`KD=32`（LAPACK 单线程默认）：

```
阶段一（稠密→带宽 32）：  2n³/3 + n²·KD = 11.18 M + 2.10 M = 13.3 M FMA
阶段二（带→三对角）：      4n²·KD       = 8.39 M FMA，且含 n−2 次串行 sweep
要特征向量还要 st2sb 反变换：再加 O(n²·KD) 且带串行
合计 ≥ 21.7 M FMA ≈ 一阶段分块（13.3 M）的 1.6×
```

### 5.2 实测数据：n≤1024 两阶段是输的

【文献】Bungartz et al. 2020（ELPA-AEO，doi:10.3233/APC200095）Table 1，40 核 Skylake 节点、纯 MPI、40 rank：

| n | ELPA1（一阶段） | ELPA2（两阶段） |
|---|---|---|
| **1024** | **0.11 s** | 0.13 s（**慢 18%**） |
| 8192 | 10.7 s | **5.57 s**（快 1.9×） |

`[推导]` 交叉点落在 `n ∈ (1024, 8192)`，比我们的 256 大 4–32 倍。加上我们平台"无跨核 allreduce、矩阵内并行度只有 40/20 核"的约束，**n=256 上两阶段没有任何翻盘路径**。

### 5.3 n≈256 有没有实测对比表？

**没有。** 我未找到任何在 `n ∈ [200,500]` 区间做"一阶段分块 vs 两阶段"横向实测（含 µs 级）的公开数据；ELPA 那篇的表格下界就是 1024（§8 记录）。**这正是本文档最需要用板上实测补上的空白**——但它不影响结论方向：两阶段的两条成本项（阶段二的 `4n²b` 与串行 sweep）在我们的尺寸上都不占优。

### 5.4 一句话结论

**n=256 应走"一阶段分块 WY + D&C"，而不是两阶段。** 两阶段的唯一优势是把 BLAS-2 换成 BLAS-3，而我们做一阶段分块（§1.4 路线 B）已经拿到同样的 BLAS-3 化，却不用付阶段二的钱。

---

## §6 精度风险与"规范自由度"

### 6.1 分块会不会破坏后续 D&C 的正交性？

- **文献层面**：没有找到针对"分块三对角化 + D&C 组合"在 fp32 下破坏正交性的结论（§8）。
- **实测层面**：【实测】`exp_lapack_drivers_out.txt`（scipy fp32 驱动全家桶，n=256）：

```
 n  family  driver   ‖E‖_F      FRO/u0   FRO/(√n·u0)
256 random   evd    1.71e-05     286.4       17.9
256 random   ev     3.13e-05     525.8       32.9
```

  `evd`（分块 WY + D&C）的 `‖VᵀV−I‖_F` 与 `ev`（不分块 QR 迭代）**同一量级**，`evd` 还略小。**没有"分块额外扣正交性"的可测迹象。**
- **风险真正在哪**：不在 WY，而在 (i) `V` 的**存储/广播是否与 `W` 严格配对**（一旦错位，误差 O(1)）；(ii) §1.4 的 `−½V·S1` 修正是否漏做（漏做 ⇒ 更新不再对称，本仓实测残差 1.272，`W571x_WY_FORMULA.md` §5）；(iii) fp32 里 `A₂₂` 的量级与 `V` 的量级不匹配时，`DSYR2K` 的累加顺序（Cube 的 16 深分块累加）会引入比向量实现更大的舍入——**这一条必须在板上量，不能靠文献**。

### 6.2 规范自由度 `W → W + V·S`（对拍时必须处理）

`[推导]` 设 `S` 为任意 `b×b` **反对称**矩阵，则

```
V(W + V S)ᵀ + (W + V S)Vᵀ = V Wᵀ + W Vᵀ + V SᵀVᵀ + V S Vᵀ
                          = V Wᵀ + W Vᵀ + V(Sᵀ + S)Vᵀ = V Wᵀ + W Vᵀ    （∵ Sᵀ = −S）
```

即 **`W` 有 `b(b−1)/2` 维的规范自由度**，而可观测量 `V Wᵀ + W Vᵀ`、`A₂₂`、`d`、`e` 唯一。
更强的一条 `[推导]`：单反射子层面 `H = I − v wᵀ − w vᵀ` 对 `w → w + s`（`s ⊥ v`）也完全不变——这正是"为什么 `DLATRD` 的 `ALPHA = −½τ(wᵀv)` 与 `SY2SB` 的 `−½V·S1` 看起来毫不相干，却给出同一个 `H`"。

**对拍协议（可直接照做）**：
1. **绝不对拍 `W` 本身**。本仓实测两个合法实现的 `W` 相对范数差 **100%（1.000 / 1.070）**，而 `V₂W₂ᵀ+W₂V₂ᵀ` 之差 **2.3e-16**（`W571x_WY_FORMULA.md` §0 第 6 条 PART 2）。
2. 只对拍：`d`、`e`（三对角）、`V` 本身（逐列到符号/尺度，见下）、`‖A − Q T Qᵀ‖_F`、`‖QᵀQ − I‖_F`。
3. `V` 也有自由度：单个反射子 `(v, τ)` 与 `(−v, τ)` 等价（`[推导]`：`τ v vᵀ` 不变），`DLARFG` 用 `β = −sign(α)r` 固定了这一支；只要两边都用 LAPACK 约定即可逐元素对拍。
4. 端到端判据用 `‖VᵀV − I‖_F` 与 `‖A − VΛVᵀ‖_F`，不用中间量。

### 6.3 `b` 与精度的耦合

`[推导]`：WY 条件的残差 `r_T = ‖T + Tᵀ − T(VᵀV)T‖` 每块 `O(b·u)`，`n/b` 块累加 ⇒ 总 `O(n·u)`，**与 `b` 一阶无关**。但 `[推导]` 若 `V` 的列接近线性相关（`A` 极端病态、面板内出现小范数列），`T = (VᵀV)⁻¹` 的上三角部分条件数会爆炸 ⇒ `b` 越大越脆。**n≤256 的对称问题里 `VᵀV` 条件数良好（列是单位向量的反射子），实测未见问题**；但这也是"不要把 `b` 取到 64 以上"的第二个理由。

---

## §7 最坏情况：尾巴（`n mod b`）怎么处理

### 7.1 LAPACK 的做法（源码逐字）

【源码】`dsytrd.f`（v3.3.1）：

```fortran
NX = MAX( NB, ILAENV( 3, 'DSYTRD', UPLO, N, -1, -1, -1 ) )      ! NX = 32
KK = N - ( ( N-NX+NB-1 ) / NB )*NB                              ! 上三角分支
DO 20 I = N - NB + 1, KK + 1, -NB
   CALL DLATRD( UPLO, I+NB-1, NB, ... )                          ! 分块面板
   CALL DSYR2K( UPLO, 'No transpose', I-1, NB, -ONE, ... )        ! 尾块 rank-2k
20 CONTINUE
CALL DSYTD2( UPLO, KK, A, LDA, D, E, TAU, IINFO )                 ! 最后一屏：不分块
```

**机制**：分块只跑到 `KK`，剩下的 `KK` 列（≤ 一个面板宽，且至少 `NX=32`）**整段交给不分块 `DSYTD2`**。这不是正确性要求，而是**性能启发式**：尾块阶数太小时，`DSYR2K` 的调用/搬运开销盖过收益。

### 7.2 我们的形状：尾巴尺寸表（`NX=32` 规则）

`[推导]` `KK = n − ⌈(n−32)/b⌉·b`：

| n | `b` | 分块列数 | 尾巴 `KK` | 尾巴占比 | 备注 |
|---|---|---|---|---|---|
| 50 | 16 | 32 | **18** | 36% | 尾巴大半，几乎等于不分块 |
| 64 | 16 | 48 | **16** | 25% | 可接受 |
| 64 | 32 | 32 | **32** | 50% | 一半不分块 ⇒ 建议 `b=16` |
| 200 | 32 | 192 | **8** | 4% | 最优 |
| 256 | 32 | 224 | **32** | 12.5% | 见下 |

### 7.3 尾巴的代价与三种处理

`[推导]` 尾巴 `KK` 列走不分块，代价 = `Σ_{m=KK..1} 1.5m² ≈ KK³/2` FMA，占 base `n³/2` 的比例 = `(KK/n)³`：

```
n=256,b=32: KK=32 ⇒ (32/256)³ = 0.2%     ← 可以忽略
n=200,b=32: KK=8  ⇒ 0.06%
n=64 ,b=16: KK=16 ⇒ (16/64)³ = 1.6%
n=50 ,b=16: KK=18 ⇒ (18/50)³ = 4.7%
```

**结论：按"flop"算尾巴几乎不要钱（≤5%），真正的代价是"额外一次全核屏障 + 尾块回到 254 次/KK 次细粒度依赖"**——即尾巴把你从"7 次屏障"拉回"7 + KK 次"。这才是必须重视的量。

**三种处理（推荐第 2 种）**：
1. **照抄 LAPACK**：尾块 `KK` 列不分块。实现最简单，代价 = `KK` 次细粒度依赖（n=256 ⇒ 32 次，仍在 254 的 1/8）。
2. **让尾巴消失（推荐）**：显式把 `b` 选成 `b | (n − 32)` 或干脆 `b | n`。n=256 ⇒ `b=32`（整除，`KK=0` 的变体：允许最后一块也走分块，只是它的尾块 `m=32` 极小）；n=200 ⇒ `b=32` 得 `KK=8`，或 `b=24` 得 `b|192`+`KK=8`；n=64 ⇒ `b=16`（`KK=0`，4 块整齐）；n=50 ⇒ `b=16` 后 `KK=2`（若改用 `b=18`，`⌈18/18⌉=2` 块，`KK=14`）。
   **实现要点**：把小尾巴**并入第一块**（left-looking 顺序）或**并入最后一块**（让最后一块的 `m` 变小但仍是分块调用），把"细粒度"和"不分块"两件事都消掉。
3. **全不分块兜底**：`n ≤ NX=32` 直接走 `DSYTD2` 等价路径（(15,1)(16,1) 两格就是这样），省掉所有分块代码路径——**这两格必须单独测，别被大 n 的优化带坏**。

---

## §8 未证实 / 查不到清单（绝不补写）

| # | 未证实项 | 我做到哪一步 | 影响 |
|---|---|---|---|
| U1 | **昇腾上有人做过（分块）Householder 三对角化 / eigh 的公开实现** | `gh search repos "AscendC"`（20 条，无相关）；`gh search code "householder AscendC"`（0 命中）；`gh api search/code q=eigh org:CANN`（0 命中）；中文检索（CSDN/CANN 社区）只命中 `slogdet`、矩阵乘优化 | 无先例可抄，§4 的全部结论都是 `[推导]`，必须板上验证 |
| U2 | **Cube fp32 的 `86 TFLOPS` 出处** | 找到的公开值是 **910B3：20 核 1.8 GHz、原生 fp32、理论峰 73.73 TFLOP/s**（arXiv:2507.23387，2026）；`86` 与之差 17%，未找到 86 的官方出处（可能不同 SKU/频率，或含 2× 口径） | 保守按 73.73 理论 / 65 实测预算；若 86 成立则 Cube 时间再降 15% |
| U3 | **CANN/Cube 是否强制 NZ（分形）布局、`ND→NZ` 的开销** | 只确认了 A2 原生 fp32 Cube 存在；未取到 CANN 文档关于 fp32 NZ 排布与转换指令的正文 | 若强制转换，§4.3 的搬运账要加一项（可能翻倍） |
| U4 | **"分块三对角化在 fp32 下破坏 D&C 正交性"的文献结论** | 未找到任何针对性论文；只找到 (i) 通用 compact-WY 稳定性（Joffrain 2006）、(ii) 低精度块 QR 的 LOO 界（arXiv:2610.38537，2026）、(iii) 本仓 fp32 实测（`n·u` 标度，无恶化） | §6.1 的结论是"文献不支持该担忧 + 实测不支持"，**不是**"文献证明没有" |
| U5 | **`b ≈ √n` 的文献出处** | LAPACK 常数 32（源码）；两阶段 `KD` 与 n 无关（源码）；唯一的平方根是缓存上界 `b ≤ √(M/3)`（BDK2013） | §2.2 结论：`√n` 无权威出处，不能引用 |
| U6 | **n≈256 量级的"一阶段 vs 两阶段"实测对比表** | 找到的最小官方对比是 ELPA 的 n=1024（两阶段输 18%）；n<1024 无公开数据 | §5.3 明列空白；需自己测 |
| U7 | **`ILAENV` 在 FM/OpenBLAS/MKL 里对 DSYTRD 的实际调参值** | 只核了 Reference LAPACK（master 与 v3.9.0 都是 32）；厂商 BLAS 的调参值不公开 | 若厂商实现用 64，说明"32"不是普适最优 |
| U8 | **GVL《Matrix Computations》`4/3n³` 的可核验 URL** | crossref 只返回书评 DOI（10.1137/1032141 等），未取到 SIAM 图书本体 DOI | §3.2 的 `4/3n³` 标为"教材常引值（图书，未核 URL）"，主项仍以 `[推导]` 为准 |
| U9 | **单次全核屏障代价 `τ_s` 的板上实测值** | 本仓 `W571_SYNC_ORCH.md` §1.4 只有 MIX 三段式的 23–33 µs 上界参考；本文用的 0.14 µs 是"35 µs ÷ 254 次同步"的反解上界 | §2.3 的 `b` 选择与 §4.4 的拓扑排序都依赖它；若 `τ_s` 实测 ≥ 2 µs，结论向"更大 `b` + 少屏障"倾斜 |
| U10 | **§4.4 三条拓扑的 µs 估值是 `[推导]` 模型值，非实测** | 模型假设：Cube 可达 32.5 T-FMA/s（20 核）、BW 1.6 TB/s 无冲突、`V/W` 不出核时面板冗余计算可完全并行、屏障与搬运/计算可部分重叠 | 4.5 / 7.8 / 8.5 µs 三选**必须先板上量一次**再定方案；至少量拓扑 A（最简单）作为标定 |

---

## §9 来源表

### 9.1 源码（LAPACK / 参考实现）

| # | 来源 | 年份 | 类型 | 用在哪 |
|---|---|---|---|---|
| S1 | `dlatrd.f`：<https://netlib.org/lapack/double/dlatrd.f> | v3.3.1 / 2011 | 官方源码 | §1.4 路线 A（`DSYMV`+4×`DGEMV`、`ALPHA=−½τ(wᵀv)`）、§3.2 |
| S2 | `dlarft.f`：<https://netlib.org/lapack/double/dlarft.f> | v3.3.1 / 2011 | 官方源码 | §1.2 `T` 的递推、§1.1 `H = I − V T Vᵀ` |
| S3 | `dlarfb.f`：<https://netlib.org/lapack/double/dlarfb.f> | v3.3.1 / 2011 | 官方源码 | §1.4 例程级 `H`/`Hᵀ` 施加（`DGEMM`+`DTRMM`） |
| S4 | `dsytrd.f`：<https://netlib.org/lapack/double/dsytrd.f> | v3.3.1 / 2011 | 官方源码 | §1.4 路线 A 的 `DSYR2K`、§7.1 `NX/KK` 尾巴规则 |
| S5 | `SRC/ilaenv.f`（master）：<https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ilaenv.f> | 3.12.x / 2025 | 官方源码 | §2.1 `NB=32 / NBMIN=2 / NX=32` |
| S6 | `v3.9.0/SRC/ilaenv.f`（第 385–386 行）：<https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.9.0/SRC/ilaenv.f> | 3.9.0 / 2021 | 官方源码 | §2.1 跨版本一致性 |
| S7 | `SRC/dsytrd_sy2sb.f`（第 455–497 行）：<https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsytrd_sy2sb.f> | 3.12.x / 2025 | 官方源码 | §1.4 **路线 B 八步**（`DGEQRF`→`DLARFT`→`DGEMM`→`DSYMM`→`−½`→`DSYR2K`）、§5.1 |
| S8 | `SRC/dsytrd_2stage.f`：<https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsytrd_2stage.f> | 3.12.x / 2025 | 官方源码 | §5 两阶段的 `KD/IB` 取值入口 |
| S9 | `SRC/iparam2stage.F`（第 272–300 行）：<https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/iparam2stage.F> | 3.12.x / 2025 | 官方源码 | §2.2 `KD=32 / IB=16`（单线程实数据）与"与 n 无关"的自述 |

### 9.2 论文 / 报告

| # | 来源 | 年份 | 类型 | 用在哪 |
|---|---|---|---|---|
| P1 | Schreiber & Van Loan, *A Storage-Efficient WY Representation for Products of Householder Transformations*, SIAM J. Sci. Stat. Comput. 10(1)：<https://doi.org/10.1137/0910005> | 1989 | 期刊论文 | §1.2 / §3.3 compact WY 的定义与正交条件 |
| P2 | Puglisi, *Modification of the Householder Method Based on the Compact WY Representation*：<https://doi.org/10.1137/0913042> | 1992 | 期刊论文 | §3.3 WY 家族的另一支（稳定性差别） |
| P3 | Joffrain, Low, Quintana-Ortí, van de Geijn, Van Zee, *Accumulating Householder Transformations, Revisited*, ACM TOMS：<https://doi.org/10.1145/1141885.1141886>；PDF：<https://www.cs.utexas.edu/~flame/pubs/p169-joffrain.pdf> | 2006 | 期刊论文（已读正文） | §1.2 定理化 + §3.3 "CWY 继承稳定性、UT 至少一样稳"（正文 §4.3） |
| P4 | Ballard, Demmel, Knight, *Avoiding Communication in Successive Band Reduction*, UCB EECS-2013-131：<http://eecs.berkeley.edu/Pubs/TechRpts/2013/EECS-2013-131.pdf>；期刊版：<https://doi.org/10.1145/2686877> | 2013 / 2015 | 技术报告 + 期刊（已读正文） | §2.2 缓存上界 `b ≤ √(M/3)`；§5.1 带三对角化 `4n²b`、SBR `5n²b`、MH `6n²b`（Table I） |
| P5 | *SGEMM-cube: Precision-Recovery FP32 GEMM Approximation on Ascend NPUs with FP16 Matrix Engines*：<https://arxiv.org/html/2507.23387v5> | 2026 | arXiv（已读正文） | §4.1 **910B3 原生 fp32 Cube、20 核 1.8 GHz、理论峰 73.73 TFLOP/s**；910A 需 3×fp16、实测 65.3 TFLOP/s |
| P6 | *Deriving Algorithms for Triangular Tridiagonalization of a Skew-Symmetric Matrix*：<https://arxiv.org/pdf/2311.10700> | 2023 | arXiv（已读正文） | §3.2 分块右看（right-looking）算法的"夹心 rank-k"成本分析（反对称版，可类推） |
| P7 | Benner, Köhler, Liu, Oktay, *Reduced and Mixed-Precision Block Householder QR Factorization*：<https://arxiv.org/pdf/2610.38537v1> | 2026 | arXiv 预印本（已读正文） | §3.3 块 WY 在低精度下的正交性损失界（`≈ 单位舍入`）、§6.1 |
| P8 | Bungartz et al., *ELPA-AEO*, IOS Press：<https://doi.org/10.3233/APC200095> | 2020 | 会议论文集（Table 1/3） | §5.2 ELPA1 vs ELPA2：n=1024 输 18%，n=8192 赢 1.9× |
| P9 | Luszczek, Ltaief, Dongarra, LWN 244（tile 两阶段 + look-ahead bulge chasing）：<https://netlib.org/lapack/lawnspdf/lawn244.pdf> | 2011 | LAPACK Working Note | §5 两阶段工程实现参考（阶段二串行性） |
| P10 | Golub & Van Loan, *Matrix Computations*（4th ed., SIAM）§8.3.1 的 `4/3n³` | 2013 | 图书 | §3.2 仅作"教材常引值"，URL 未核实（U8） |

### 9.3 本仓内证据（非文献，供交叉引用）

| # | 文件 | 用在哪 |
|---|---|---|
| L1 | `ref/research/exp_fp32_ortho_out.txt`（scipy `ssyevd` 真 fp32 扫形） | §0-6、§3.3(b)、§6.1：`‖VᵀV−I‖_F ≈ 1.08·n·u` @n=256 |
| L2 | `ref/research/exp_lapack_drivers_out.txt`（ev/evd/evr/evx × 4 族 × 4 个 n） | §6.1：`evd` 与 `ev` 正交性同量级 |
| L3 | `ref/research/W571x_WY_FORMULA.md` §4/§5/§0-6 | §1.4 `−½` 修正（漏做残差 1.247/1.272）、§6.2 `W` 自由度实测（100% vs 2.3e-16） |
| L4 | `ref/research/LIT_TWO_STAGE_TRIDIAG.md` §0/§1.1/§5 | §5 两阶段谱系（Bischof-Sun 1994 → ICS'25）与 ELPA 尺寸表 |
| L5 | `ref/research/W571_SYNC_ORCH.md` §1.4 | §2.3 "b=32 ⇒ 8 次屏障"的既有预算口径 |
