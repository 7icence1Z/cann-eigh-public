# W571x — 对称三对角化（Householder / WY / DLATRD）公式级权威参考

**适用对象**：`A = VΛVᵀ`（A 为 n×n 实对称，fp32 输入，n ∈ {15,16,50,64,200,256}），Ascend 910B / Atlas A2。
**本文范围**：只覆盖 eigh 的**前段**——对称三对角化 `A = Q T Qᵀ`（T 对称三对角，QᵀQ=I）。不涉及 T 的特征分解（D&C/Sturm）与 kernel 代码。
**验收判据**（后端到端）：`|Δλ| ≤ 1e-4 + 1e-4|λ|`、`‖VᵀV−I‖_F ≤ 1e-4`、`‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`。

**证据标记**：
- 【源码】= LAPACK 官方源码原文（文件 + 行号，可复核）
- 【实测】= 本文配套 numpy 脚本的真实输出（脚本全文见 §3，输出原文照贴）
- 【推导】= 笔者的代数推导，附可验证的等价变换
- 【未证实】= 需要在板/在 numpy 上另行确认，见 §6

**交叉验证环境**：Python 3.14.5 / numpy 2.5.3 / scipy 1.18.1（scipy 仅做谱对拍）。
LAPACK 源码取自 `https://www.netlib.org/lapack/double/<name>.f`（v3.3.1）与
`https://cdn.jsdelivr.net/gh/Reference-LAPACK/lapack@master/SRC/<name>.f`（master，两者在上述公式处**逐字相同**）。

---

## §0 六行结论（每行一个结论，后面的章节给出出处与数值证据）

1. **τ 不是 1**：对 LAPACK 的随机反射子，恒有 `τ · ‖v‖² = 2`（v 含其首位 1），且 `τ ∈ [1, 2)`；`x=(3,4)` 时 `‖v‖² = 1.25`、`τ = 1.6`。【源码 dsytd2.f:212-227 + 推导 + 实测 PART 0】
2. **单步更新缺少 α 项就是 O(1) 错**：正确形式是 `p := A v`、`α := −½τ(vᵀp)`、`p := p + α v`，再 `A ← A − τ(v pᵀ + p vᵀ)`；把 α 丢掉实测残差 **1.247**（相对 ‖A‖）。【源码同 + 实测 PART 4】
3. **用户公式 2（`p=Av; A -= p[c]·v + v[c]·p`）同时错三处**：少了每个标量的 τ、少了 α 修正、用 `p[c]`（行切片）代替整列 `p`；它的 Q 仍然是正交的，所以**只有 ‖T−QᵀAQ‖ 会炸而 ‖QᵀQ−I‖ 看不出来**，这正是它"看起来能跑"的原因。【实测 PART 4】
4. **分块更新必须带第四阶项**：`W = A V T − ½ V C`，`C = Tᵀ(Vᵀ A V)T`，`A₂₂ ← A₂₂ − V₂W₂ᵀ − W₂V₂ᵀ`；把 C 项去掉实测残差 **1.272**，把 T 也去掉实测 **1.664**。`W = VᵀA₂₂` 连量纲都不对（得 b×m，无法与 m×m 相加）。【源码 dlatrd.f/sytrd.f + 推导 + 实测 PART 5】
5. **因子顺序只能是 `Q = H₀H₁…H_{b−1}`**（下三角存储，DORGTR 用 **ORGQL** 生成）；写成 `H_{b−1}…H₀` 或 `Q A Qᵀ` 实测残差都是 **1.444**，且这两个写法恒等（倒序 = 转置），互相救不了。【源码 dorgtr.f 头注释 + 实测 PART 6】
6. **W 不唯一，别对拍 W**：`W → W + V·S`（S 反对称）时 `V Wᵀ + W Vᵀ` 完全不变；实测两个合法实现的 W 相差 100%（相对范数 1.000/1.070），但 rank-2k 项相差 **2.3e-16**。只有 `V₂W₂ᵀ+W₂V₂ᵀ` 和 `d, e` 是可比对的量。【实测 PART 2】

---

## §1 未分块：单步对称 rank-2 更新（DSYTD2）

### 1.1 反射子的定义（DLARFG）——逐字摘录

【源码】`netlib/lapack/double/dlarfg.f`（v3.3.1）与 master `SRC/dlarfg.f` 相同：

```fortran
      XNORM = DNRM2( N-1, X, INCX )
*
      IF( XNORM.EQ.ZERO ) THEN
*        H  =  I
         TAU = ZERO
      ELSE
*        general case
         BETA = -SIGN( DLAPY2( ALPHA, XNORM ), ALPHA )
         SAFMIN = DLAMCH( 'S' ) / DLAMCH( 'E' )
         KNT = 0
         IF( ABS( BETA ).LT.SAFMIN ) THEN
            RSAFMN = ONE / SAFMIN
   10       CONTINUE
            KNT = KNT + 1
            CALL DSCAL( N-1, RSAFMN, X, INCX )
            ...
         END IF
         TAU = ( BETA-ALPHA ) / BETA
         CALL DSCAL( N-1, ONE / ( ALPHA-BETA ), X, INCX )
         ...
```

数学形式（**这是本文后续所有公式的唯一约定**）：

```
输入 alpha ∈ R, x ∈ R^{k}（k ≥ 1）
r     = hypot(alpha, ‖x‖₂)                    # r = ‖[alpha; x]‖₂
beta  = −sign(alpha) · r                      # alpha = 0 时取 beta = −r
v     = [ 1 ; x / (alpha − beta) ] ∈ R^{k+1}  # v[0] ≡ 1，永不显式存储
tau   = (beta − alpha) / beta
H     = I − tau · v vᵀ      ⇒      H [alpha; x] = [beta; 0]
```

**注意**：`v` 的长度是 k+1，其第 0 个分量是 1；LAPACK 把 `v[0]=1` **存进矩阵**（`A(I+1,I) = ONE`），把 `v[1:]` 写回 `x` 的位置。等价地：反射子的支撑集是 `rows i+1 … n−1`（0-based），单位元落在**第 i+1 行**（次对角位置），这正是 §2 中 `V` 的存储结构。

### 1.2 恒等式 `τ·‖v‖² = 2` 与 `τ ∈ [1,2)`

【推导】记 `β² = α² + ‖x‖²`（任何符号取法都成立）。则

```
‖v‖² = 1 + ‖x‖²/(α−β)²
(α−β)² + ‖x‖² = α² − 2αβ + β² + (β² − α²) = 2β(β − α)

⇒ 2‖v‖² = 2·[(α−β)² + ‖x‖²]/(α−β)² = 4β(β−α)/(α−β)² = −4β/(α−β)
⇒ 2/‖v‖² = (β−α)/(2β) ... 整理得  τ·‖v‖² = [(β−α)/β]·[2β(β−α)/(α−β)²] = 2
```

即 **`τ = 2/‖v‖²` 是恒等式**（不是近似）。取 LAPACK 的 `β = −sign(α)r` 时进一步有
`‖v‖² = 2r/(r+|α|) ∈ (1, 2]`，故 **`τ ∈ [1, 2)`**：`τ = 1` 当且仅当 `α = 0`，`τ → 2` 当 `|α| ≪ ‖x‖`。

【源码】LAPACK 文档中同一恒等式写作 `tau = 2/(1 + ‖v‖²)`（其 v 不含首位 1，即 `v_LAPACK = v[1:]`）。
**这两种记法必须分清**：我们的 `v` 含首位 1（`‖v‖² = 1 + ‖x/(α−β)‖²`），LAPACK 文档里的"v"不含（其 `‖v‖² = ‖x/(α−β)‖²`）。所有公式只用一个约定，混用会差一个"1"。

【实测】PART 0（numpy，fp64）：

```
  x=( 3.0,  4.0)  beta= -5.0000  v=[1.  0.5]  ||v||^2= 1.25000  tau= 1.60000  2/||v||^2= 1.60000
  x=( 1.0,  2.0,  3.0,  4.0)  beta= -5.4772  v=[1.      0.30877 0.46316 0.61755]  ||v||^2= 1.69123  tau= 1.18257  2/||v||^2= 1.18257
  x=( 5.0, -1.0,  2.0)  beta= -5.4772  v=[ 1.      -0.09545  0.19089]  ||v||^2= 1.04555  tau= 1.91287  2/||v||^2= 1.91287
```

20 万组随机 (α, x) 上：`τ ∈ [1.0000000, 1.99999999]`，`max|τ‖v‖² − 2| = 1.33e-15`。

> **给实现者的红线**：`τ = 1` 只在 `α = 0` 时成立。把 τ 硬写成 1 的后果见 §1.4 的实测（`‖QᵀQ−I‖ = 2.176`，而矩阵仍"变成三对角"——因为 `I−vvᵀ` 虽非正交但仍是相似变换——所以**只看 λ 对不对是查不出这个 bug 的**）。

### 1.3 单步更新：为什么必须有 α 项

要做的是相似变换 `A ← H A H`，`H = I − τ v vᵀ`，`H` 对称且（τ 取对时）正交。展开：

```
H A H = (I − τ v vᵀ) A (I − τ v vᵀ)
      = A − τ (v vᵀA + A v vᵀ) + τ² v (vᵀAv) vᵀ
```

设 `p := A v + α v`，希望把它写成两个秩一之和：

```
A − τ (v pᵀ + p vᵀ) = A − τ (v vᵀA + A v vᵀ) − 2ατ v vᵀ
```

两项比较，`τ²` 那个四阶（其实是"二次"）项必须被 `−2ατ v vᵀ` 抵消：

```
−2ατ = −τ² (vᵀAv)   ⇒   α = −½ τ (vᵀ A v)          …… (★ 唯一的 α)
```

于是

```
p := A v;   p := p − ½ τ (vᵀ A v) v          # 即 p = A v + α v
A := A − τ (v pᵀ + p vᵀ)                      # 对称 rank-2，DSYR2
```

**两处 τ 都在**：一次在 `p` 的 α 修正里（`−½τ`），一次在 rank-2 的系数上（`−τ`）。
只写 `A ← A − (v pᵀ + p vᵀ)`（等价于把外层 τ 当 1）在 `‖v‖²=1.25` 时误差 1.6 倍；只写 `p = Av` 而丢 α 会留下 `τ²(vᵀAv)vvᵀ` 这个 O(τ²‖A‖) 的残渣。

**四种等价写法**（选一种，别混）：

| 写法 | p 的公式 | 更新 | 备注 |
|---|---|---|---|
| ① "τ 一次" | `p := τ·A v`；`α := −½τ(vᵀp)`；`p += α v` | `A -= v pᵀ + p vᵀ` | LAPACK 实际写法（见下） |
| ② "τ 两次" | `p := A v`；`p −= ½τ(vᵀp)v` | `A -= τ(v pᵀ + p vᵀ)` | 我推导所用，可与 ① 逐元素对拍 |
| ③ 归一化 | `v̂ := v/‖v‖`；`p := A v̂`；`p −= (v̂ᵀp)v̂` | `A -= 2(v̂ pᵀ + p v̂ᵀ)` | 单位反射子，`τ≡2`；**没有 τ=1 这一说** |
| ④ WY 列 | `w := τ p`（用 ① 的 p） | `A -= v wᵀ + w vᵀ` | 分块里 W 的列就是这个 w |

### 1.4 DSYTD2 的原文与逐行对照

【源码】`netlib/lapack/double/dsytd2.f` 第 200–243 行（UPLO='L' 分支；master `SRC/dsytd2.f` 第 276–314 行同文）：

```fortran
         DO 20 I = 1, N - 1
*           Generate elementary reflector H(i) = I - tau * v * v**T
*           to annihilate A(i+2:n,i)
            CALL DLARFG( N-I, A( I+1, I ), A( MIN( I+2, N ), I ), 1,
     $                   TAUI )
            E( I ) = A( I+1, I )
            IF( TAUI.NE.ZERO ) THEN
*              Apply H(i) from both sides to A(i+1:n,i+1:n)
               A( I+1, I ) = ONE
*              Compute  x := tau * A * v  storing y in TAU(i:n-1)
               CALL DSYMV( UPLO, N-I, TAUI, A( I+1, I+1 ), LDA,
     $                     A( I+1, I ), 1, ZERO, TAU( I ), 1 )
*              Compute  w := x - 1/2 * tau * (x**T * v) * v
               ALPHA = -HALF*TAUI*DDOT( N-I, TAU( I ), 1, A( I+1, I ),
     $                 1 )
               CALL DAXPY( N-I, ALPHA, A( I+1, I ), 1, TAU( I ), 1 )
*              Apply the transformation as a rank-2 update:
*                 A := A - v * w**T - w * v**T
               CALL DSYR2( UPLO, N-I, -ONE, A( I+1, I ), 1, TAU( I ), 1,
     $                     A( I+1, I+1 ), LDA )
               A( I+1, I ) = E( I )
            END IF
            D( I ) = A( I, I )
            TAU( I ) = TAUI
   20    CONTINUE
         D( N ) = A( N, N )
```

逐行对照（0-based）：

| 行 | LAPACK | 数学 |
|---|---|---|
| `DLARFG(N-I, A(I+1,I), A(I+2,I))` | 用 `A[i+1,i]`(=α) 与 `A[i+2:,i]`(=x) 造反射子 | §1.1 |
| `A(I+1,I)=ONE` | `v[0]=1` 落到 (i+1,i) | V 的单元元在**次对角** |
| `DSYMV(UPLO,N-I,TAUI,...)` | `y := τ·A[i+1:,i+1:]·v` | 写法 ① 的 `p`（已含 τ） |
| `ALPHA=-HALF*TAUI*DDOT(N-I,TAU(I),1,A(I+1,I),1)` | `α = −½τ·(yᵀv)` | (★)，注意 `y` 已含 τ，故这里是 `−½τ·τ(vᵀAv)` |
| `DAXPY(N-I,ALPHA,...)` | `y += α·v` | `p + α v` |
| `DSYR2(...,-ONE,A(I+1,I),1,TAU(I),1,...)` | `A[i+1:,i+1:] −= v yᵀ + y vᵀ` | **系数为 −1**，因为 τ 已进 y |

**这就是"τ 去哪了"的答案**：τ 在 `DSYMV` 的 `TAUI` 参数里，rank-2 的系数才是 `−ONE`。若照抄 `A -= v pᵀ + p vᵀ` 而 `p` 里没有 τ，就等于 `τ:=1`。

### 1.5 用户公式 2 的诊断

原式（我复述）：`v = s·x, s = 1/(x₀−beta), v[0]=1`，然后 `p = A v; A -= p[c]·v + v[c]·p`。

| # | 问题 | 后果 | 实测 |
|---|---|---|---|
| 1 | **`p[c]` / `v[c]` 是标量切片**（`[c]`=第 c 个元素），`p[c]·v` 得到的是向量 `v` 的倍数，不是秩一项 | 秩一结构被破坏；只有当 `c` 恰好是更新子块的起始下标、且循环写成"逐行 c"时才对，但那样每个 c 只更新一行，需要外层再套 | — |
| 2 | **缺 τ**（`A -= v pᵀ + p vᵀ` 无系数） | `τ:=1` | `‖QᵀQ−I‖=2.176`，`‖T−QᵀAQ‖/‖A‖=0.273` |
| 3 | **缺 α 修正**（`p` 只有 `A v`） | 残留 `τ²(vᵀAv)vvᵀ` | `‖T−QᵀAQ‖/‖A‖=1.247`，`offtri=0.121`，但 `‖QᵀQ−I‖=1.9e-15`（**正交性看不出来！**） |
| 4 | 两者都缺 | — | `‖T−QᵀAQ‖/‖A‖=0.933`，`‖QᵀQ−I‖=2.416` |

**判定**：问题 2 和 3 同时存在时，残差 0.933 与你观测到的 0.93 量级一致；而问题 3 单独存在时**正交性质检会通过、λ 也大致对**，这是最阴的一种。正确写法只有一句：

```c
// 0-based, 更新 A[j+1:n, j+1:n]
beta = larfg(alpha, x)              // 得到 v (v[0]=1) 与 tau
p[i] = sum_{k} A[i,k] * v[k]        // 对 i in [j+1, n)   —— 对称 matvec
alpha_c = -0.5 * tau * dot(p, v)
p[i] += alpha_c * v[i]
A[i,k] -= tau * (v[i]*p[k] + p[i]*v[k])     // 只算上/下三角
```

---

## §2 分块：面板 + 秩 2b 尾部更新（DLATRD / DSYTRD / DLARFT）

### 2.1 事实：谁做了什么（这一条决定了后面所有量纲）

【源码】`dsytrd.f` 第 259–282 行（UPLO='L'）：

```fortran
         DO 40 I = 1, N - NX, NB
*           Reduce columns i:i+nb-1 to tridiagonal form and form the
*           matrix W which is needed to update the unreduced part
            CALL DLATRD( UPLO, N-I+1, NB, A( I, I ), LDA, E( I ),
     $                   TAU( I ), WORK, LDWORK )
*           Update the unreduced submatrix A(i+ib:n,i+ib:n), using
*           an update of the form:  A := A - V*W**T - W*V**T
            CALL DSYR2K( UPLO, 'No transpose', N-I-NB+1, NB, -ONE,
     $                   A( I+NB, I ), LDA, WORK( NB+1 ), LDWORK, ONE,
     $                   A( I+NB, I+NB ), LDA )
```

结论（很容易搞错，逐条列清）：

1. **`DSYR2K` 在 `DSYTRD` 里，不在 `DLATRD` 里**。`DLATRD` 只产出 d、e、`V`、`W`；尾部更新由驱动例程发出。
2. **`W` 由 `DLATRD` 的列递推算出，不是 `DLARFT`**。生产路径上 LAPACK **不显式构造 T**。`DLARFT` 出现在 `DORGTR → DORGQL/DORGQR`（生成 Q 时）。所以"分块三对角化 = dlarft + 两次 GEMM"是**文献式的 level-3 改写**（本文 §2.4 给它正确形式并证明），不是 LAPACK 原样。
3. **`DLATRD` 内部仍是 level-2**（`DSYMV` + 4 个 `DGEMV`）。换言之：想靠分块把 `DLATRD` 变成 level-3 是**做不到**的，能变成 level-3 的只有两处：(a) `VᵀAV` 与 `V Wᵀ+W Vᵀ` 这两个 b 宽的 GEMM/GEMM-like，(b) 若采用 §2.4 的闭式 W，则整个尾部更新变成 3 个 GEMM。
4. `DSYR2K` 的 `K = NB`，`C` 是 `(N-I-NB+1)×(N-I-NB+1)`，`A`、`B` 是 `(N-I-NB+1)×NB` —— **只有行 ≥ nb 的 V、W 参与**。这条是 §2.6 的全部根源。

### 2.2 面板的列递推（DLATRD 下半支）——逐字摘录

【源码】`dlatrd.f` 第 216–252 行：

```fortran
         DO 20 I = 1, NB
*           Update A(i:n,i)
            CALL DGEMV( 'No transpose', N-I+1, I-1, -ONE, A( I, 1 ),
     $                  LDA, W( I, 1 ), LDW, ONE, A( I, I ), 1 )
            CALL DGEMV( 'No transpose', N-I+1, I-1, -ONE, W( I, 1 ),
     $                  LDW, A( I, 1 ), LDA, ONE, A( I, I ), 1 )
            IF( I.LT.N ) THEN
*              Generate elementary reflector H(i) to annihilate A(i+2:n,i)
               CALL DLARFG( N-I, A( I+1, I ), A( MIN( I+2, N ), I ), 1,
     $                      TAU( I ) )
               E( I ) = A( I+1, I )
               A( I+1, I ) = ONE
*              Compute W(i+1:n,i)
               CALL DSYMV( 'Lower', N-I, ONE, A( I+1, I+1 ), LDA,
     $                     A( I+1, I ), 1, ZERO, W( I+1, I ), 1 )
               CALL DGEMV( 'Transpose', N-I, I-1, ONE, W( I+1, 1 ), LDW,
     $                     A( I+1, I ), 1, ZERO, W( 1, I ), 1 )
               CALL DGEMV( 'No transpose', N-I, I-1, -ONE, A( I+1, 1 ),
     $                     LDA, W( 1, I ), 1, ONE, W( I+1, I ), 1 )
               CALL DGEMV( 'Transpose', N-I, I-1, ONE, A( I+1, 1 ), LDA,
     $                     A( I+1, I ), 1, ZERO, W( 1, I ), 1 )
               CALL DGEMV( 'No transpose', N-I, I-1, -ONE, W( I+1, 1 ),
     $                     LDW, W( 1, I ), 1, ONE, W( I+1, I ), 1 )
               CALL DSCAL( N-I, TAU( I ), W( I+1, I ), 1 )
               ALPHA = -HALF*TAU( I )*DDOT( N-I, W( I+1, I ), 1,
     $                 A( I+1, I ), 1 )
               CALL DAXPY( N-I, ALPHA, A( I+1, I ), 1, W( I+1, I ), 1 )
            END IF
   20    CONTINUE
```

数学形式（0-based，`M := A[I:,I:]` 是块的起始状态，`m = m` 行）：

```
for i = 0 .. nb-1:
    # (a) 把前 i 个面板步的更新折进第 i 列（只碰一列，O(n·i)）
    M[i:, i] -= M[i:, :i] @ W[i, :i]          #  Σ_k V[:,k] · W[i,k]
    M[i:, i] -= W[i:, :i] @ M[i, :i]          #  Σ_k W[:,k] · V[i,k]
    beta, v, tau = larfg(M[i+1, i], M[i+2:, i])      # v[0]=1，支撑 rows i+1:
    d[i] = M[i, i];  e[i] = beta
    if tau == 0: continue
    M[i+1:, i] = v ;  V[i+1:, i] = v          # 存 v（A(I+1,I)=ONE 的位置就是 V[i+1,i]）
    # (b) W 的第 i 列
    col := M[i+1:, i+1:] @ v                          # DSYMV：块起始尾块的 symv
    if i > 0:
        t1 := W[i+1:, :i]ᵀ @ v                        # DGEMV('T')
        col -= V[i+1:, :i] @ t1                       # DGEMV('N')   Σ_k V[:,k](W[:,k]ᵀv)
        t2 := V[i+1:, :i]ᵀ @ v                        # DGEMV('T')
        col -= W[i+1:, :i] @ t2                       # DGEMV('N')   Σ_k W[:,k](V[:,k]ᵀv)
    col *= tau                                        # DSCAL
    col += (−½·tau·(colᵀv)) · v                       # ALPHA + DAXPY
    W[i+1:, i] = col
```

**四段 DGEMV 的两两配对极易写反**：第一对是 `Wᵀv`（转置打 `W` 上）配 `V`（乘 `V`），第二对是 `Vᵀv` 配 `W`。
写成"两对都用 V"或"两对都用 W"都错，且错的幅度是 O(1)。

**为什么是"块起始"的 `M` 加两个修正项**：正确量是

```
M^{(i)} := M − Σ_{k<i} (V[:,k] W[:,k]ᵀ + W[:,k] V[:,k]ᵀ)      # 前 i 步的累积相似
w_i = τ_i ( M^{(i)} v_i − ½ τ_i (v_iᵀ M^{(i)} v_i) v_i )      # = H A H 的 W 列
```

但（a）只把前 i 步折进第 i **列**，尾块 `M[i+1:,i+1:]` 还停在块起始状态。于是 `(M^{(i)}v_i)` 与 `M v_i` 的差恰好是
`−Σ_k [ V[:,k](W[:,k]ᵀ v_i) + W[:,k](V[:,k]ᵀ v_i) ]`，并且因为 `v_i` 的支撑集是 `rows ≥ i+1`，所有内积都可以只在行 ≥ i+1 上做——这就是那 4 个 `DGEMV` 的来源，也是**修正项必须用块起始 `M`、不能用已更新的尾块**的原因（用了就重复扣一次）。

### 2.3 T 的定义和因子顺序（DLARFT）

【源码】`dlarft.f`（direction='F'，storev='C'）第 155–183 行：

```fortran
            DO 30 I = 1, K
               IF( TAU( I ).EQ.ZERO ) THEN
                  DO 20 J = I - 1, 1, -1
                     T( J, I ) = ZERO
   20             CONTINUE
               ELSE
*                 T(1:i-1,i) := - tau(i) * V(i:k,1:i-1)**T * V(i:k,i)
                  CALL DGEMV( 'Transpose', K-I+1, I-1, -TAU( I ),
     $                        V( I, 1 ), LDV, V( I, I ), 1, ZERO,
     $                        T( 1, I ), 1 )
                  IF( I.GT.1 ) THEN
*                    T(1:i-1,i) := T(1:i-1,1:i-1) * T(1:i-1,i)
                     CALL DTRMV( 'Upper', 'No transpose', 'Non-unit', I-1,
     $                           T, LDT, T( 1, I ), 1 )
                     T( I, I ) = TAU( I )
                  ELSE
                     T( I, I ) = TAU( I )
                  END IF
               END IF
   30       CONTINUE
```

数学形式（**与 V 的具体形状无关，只要求 `Q = H₀H₁…H_{b−1}` 且 `H_j = I − τ_j V[:,j]V[:,j]ᵀ`**）：

```
T[0,0] = τ_0
for i = 1..b-1:
    T[:i, i] = −τ_i · T[:i, :i] @ (V[:, :i]ᵀ V[:, i])
    T[i, i]  = τ_i
⇒  Q = H₀H₁…H_{b−1} = I − V T Vᵀ          （T 上三角）
```

推导（两步归纳，可逐步验证）：

```
P_i := H₀…H_{i−1} = I − V_{:i} T_i V_{:i}ᵀ
P_{i+1} = P_i H_i = P_i − τ_i (P_i v_i) v_iᵀ
        = I − [V_{:i}, v_i]·[[T_i, −τ_i T_i (V_{:i}ᵀv_i)], [0, τ_i]]·[V_{:i}, v_i]ᵀ
```

**因子顺序的权威依据**：【源码】`dorgtr.f` 头注释：

```
*> if UPLO = 'U', Q = H(n-1) . . . H(2) H(1),
*> if UPLO = 'L', Q = H(1) H(2) . . . H(n-1).
```

并且 UPLO='L' 时它调用的是 **`DORGQL(N-1,N-1,N-1, A, ...)`**（QL，从"底部"生成），UPLO='U' 时才调 `DORGQR`。这一条是**因子顺序 + 单位元位置**的联合要求：下三角存储的反射子单位元在**次对角**，所以只能用 QL 变体；改用 QR 变体会得到 `H_{b−1}…H₀ = Qᵀ`。

【实测】PART 7 验证 `I − V T Vᵀ = H₀…H_{b−1}`：

```
  b= 2  ||(I-VTV^T) - H_0..H_(b-1)||=2.579e-16   ||Q^TQ-I||=5.677e-16   V strictly-lower=True unit-subdiag=True
  b= 4  ||(I-VTV^T) - H_0..H_(b-1)||=6.582e-16   ||Q^TQ-I||=1.420e-15   V strictly-lower=True unit-subdiag=True
  b= 8  ||(I-VTV^T) - H_0..H_(b-1)||=9.993e-16   ||Q^TQ-I||=1.603e-15   V strictly-lower=True unit-subdiag=True
  b=16  ||(I-VTV^T) - H_0..H_(b-1)||=2.212e-15   ||Q^TQ-I||=2.997e-15   V strictly-lower=True unit-subdiag=True
```

**V 的形状（实现必须对齐）**：`V` 是 m×b，`V[:i+1, i] = 0`、`V[i+1, i] = 1`、`V[i+2:, i] = v[1:]`。也就是说**严格下三角 + 单位次对角**，对角线上是 0（不是 1）。
⚠️ 我第一次实现时既写 `V[i,i]=1` 又写 `V[i+1:,i]=v`，导致 `V[:,i] = [.., 0, 1, 1, v…]` 有两个 1、`‖V[:,i]‖²` 多 1，`‖QᵀQ−I‖` 直接变成 **32**（实测）。这是最容易犯的存储约定错误。

### 2.4 闭式 W：`W = A V T − ½ V C`（含 Tᵀ(VᵀAV)T 这一项，不可丢）

把 §1.3 的单步更新对 i=0..b−1 累加，`Q = H₀…H_{b−1}`，`A^{(b)} = Qᵀ A Q`。【推导】

```
Qᵀ A Q = (I − V Tᵀ Vᵀ) A (I − V T Vᵀ)
       = A − V Tᵀ Vᵀ A − A V T Vᵀ + V Tᵀ (Vᵀ A V) T Vᵀ
```

要与 `A − V Wᵀ − W Vᵀ` 相等，令 `X := A V`，`S := Vᵀ X = VᵀAV`（b×b 对称），`C := Tᵀ S T`（b×b），则

```
W := X T − ½ V C            ……(WY-1)   "一步式"
A₂₂ ← A₂₂ − V₂ W₂ᵀ − W₂ V₂ᵀ            V₂ := V[nb:, :], W₂ := W[nb:, :]
```

因为 `Wᵀ = Tᵀ Vᵀ A − ½ C Vᵀ`（C、S 对称）⇒ `V Wᵀ + W Vᵀ = V Tᵀ Vᵀ A + A V T Vᵀ − V C Vᵀ`，与上式逐项相同 —— 只需 `C = Tᵀ S T`。

等价的**两步式**（更适合片上 burst 复用，`X` 可以只算一次进 UB）：

```
X := A V            (m×b)      # GEMM
Y := X T            (m×b)      # GEMM，得到 "A V T"
C  = Tᵀ (Vᵀ X) T    (b×b)      # 两次 b×b GEMM
W  = Y − ½ V C      (m×b)      # GEMM
A₂₂ ← A₂₂ − V₂ W₂ᵀ − W₂ V₂ᵀ    # 秩 2b 更新（DSYR2K）
```

也可以绕开 W，直接三步更新（更贵但更容易写对，用于调试对拍）。注意记法 `(XT)₂ := (X T)[nb:, :]`，即 `XT` 只取**行 ≥ nb** 的部分（列是全的 b 列）：

```
Y := X T                       # m×b
A₂₂ ← A₂₂ − V₂ Y₂ᵀ − Y₂ V₂ᵀ + V₂ C V₂ᵀ          # 第三项就是"第四阶项"，不可丢
```

【实测】单块（n=16, b=4）三种写法对 `QᵀAQ` 的 (b:, b:) 块残差（相对 ‖A‖）：

```
3-step  (含 C 项)          : 3.17e-16
closed  W = X T − ½ V C    : 2.73e-16
Y-only  (漏 C 项)          : 8.71e-01     <-- 与你观测到的 0.93 / 1.73 / 1.22 同量级
```

**`C` 项不可丢**：它把 `Tᵀ(VᵀAV)T` 这一整块补上，量级 `O(τ²‖A‖)`。丢掉它（即 `W = A V T`）实测 `‖T−QᵀAQ‖/‖A‖ = 1.272`、`max|Δd| = 5.25`。

#### 量纲自检表（每个式子都要能过这一关）

| 量 | 形状 | 说明 |
|---|---|---|
| `V` | m×b | `V[:i+1,i]=0`，`V[i+1,i]=1` |
| `T` | b×b 上三角 | `T[i,i]=τ_i` |
| `X = A V` | m×b | 块起始的 A（**不是**已更新的 A） |
| `S = VᵀX` | b×b | |
| `C = TᵀST` | b×b | |
| `W = X T − ½VC` | m×b | ✅ `XT` 与 `VC` 都是 m×b |
| `V₂W₂ᵀ` | m₂×m₂ | `V₂,W₂` 是 m₂×b ⇒ 可加 |
| ~~`W = VᵀA₂₂`~~ | **b×m** | ❌ 与 m×m 不能相加 |

### 2.5 用户公式 1 的诊断

原式：`W = VᵀA₂₂; Y = T W; A₂₂ −= V·Wᵀ + W·Vᵀ`。

| # | 问题 | 证据 |
|---|---|---|
| 1 | **量纲死结**：`VᵀA₂₂` 是 b×m₂，`T` 是 b×b ⇒ `Y = T(VᵀA₂₂)` 是 b×m₂；而 `A₂₂ −= V·Yᵀ` 得 m₂×m₂ ✅、`A₂₂ −= Y·Vᵀ` 得 b×b ❌。**两项必须同型（m₂×m₂），而 Y 的两侧一边是 m₂ 一边是 b，不可能同型。** | 直接由矩阵乘法规则得出，无需实验 |
| 2 | 若把它"修"成能量纲自洽的唯一读法 `W := A₂₂V`（m₂×b）、`Y := T W`、`A₂₂ −= V Yᵀ + Y Vᵀ`，则等价于 **`W = A V T`**，即丢掉了 §2.4 的 C 项 | 实测 `‖T−QᵀAQ‖/‖A‖ = 1.272`、`max|Δd|=5.25`、`max|Δe|=5.65` |
| 3 | 若连 `T` 也去掉（`W = A₂₂V`） | 实测 `1.664` / `7.41` / `5.31` |
| 4 | 你观测到的相对残差 0.93 / 1.73 / 1.22 与表中 1.27 / 1.66 同一量级 ⇒ 属于"**W 少了 T 和/或 C**"这一类 | 【实测 PART 5】 |
| 5 | **最贴近你数字的一格**：单块上只漏 `C` 项（即 `Y = XT` 直接用）实测 **0.871**（n=16,b=4，相对 ‖A‖ 的 trailing 块残差）；换成你给的 n=50/64/200/256 会落在 0.9~1.8 之间 | 【实测】§2.4 |

**结论**：不是数值细节，是**公式结构缺项**。正确式只有 (WY-1)。

### 2.6 W 的规范自由度（为什么你不能对拍 W）

【推导】映射 `W ↦ V Wᵀ + W Vᵀ` 不是单射：取 `W = V S`（S 反对称），则

```
V (V S)ᵀ + (V S) Vᵀ = V Sᵀ Vᵀ + V S Vᵀ = V (Sᵀ + S) Vᵀ = 0
```

所以 `W` 与 `W + V·S` 给出**完全相同**的秩 2b 更新。DLATRD 的列递推给出的 W 与 §2.4 的闭式 W 就落在不同的规范里。

【实测 PART 2】（n/b 四组）：

```
  n=  8 b= 4  ||rank2k(rec)-rank2k(closed)||/||A||=2.334e-16   ||W_rec-W_closed||/||W||=9.997e-01   gauge: ||V2S-(dW)||/||dW||=4.1e-16  ||S+S^T||/||S||=1.6e-14
  n= 16 b= 4  ||rank2k(rec)-rank2k(closed)||/||A||=3.368e-16   ||W_rec-W_closed||/||W||=1.070e+00   gauge: ||V2S-(dW)||/||dW||=8.0e-16  ||S+S^T||/||S||=9.6e-16
  n= 16 b= 8  ||rank2k(rec)-rank2k(closed)||/||A||=3.087e-16   ||W_rec-W_closed||/||W||=1.134e+00   gauge: ||V2S-(dW)||/||dW||=1.8e-15  ||S+S^T||/||S||=8.9e-15
  n= 32 b= 8  ||rank2k(rec)-rank2k(closed)||/||A||=2.320e-16   ||W_rec-W_closed||/||W||=9.576e-01   gauge: ||V2S-(dW)||/||dW||=1.1e-15  ||S+S^T||/||S||=1.6e-15
```

读法：`W` 本身差 100%，但 `V₂W₂ᵀ+W₂V₂ᵀ` 差 2e-16，且 `W₂rec − W₂closed = V₂·S`、`S + Sᵀ = 0` 都成立到机器精度。

**三条可直接用作验收的推论**：
1. 单测对拍 **不要比 `W`**，要比 `V₂W₂ᵀ + W₂V₂ᵀ`（或直接比 `d, e`）。
2. `W` 的行 `< i+1`（即第 i 列的单位元以上）**没有任何作用**——DLATRD 里本来就是 0，闭式 W 里是垃圾。若你在同一块 buffer 里混用两种 W，上面那些垃圾行一旦被后面步骤的 `W[i, :i]`（(a) 步的修正）读到就会污染；**只有行 ≥ nb 的 W 会被 DSYR2K 消费**，所以按块重算 W 时不要跨块复用 W 的"上半部分"。
3. `S` 反对称 ⇒ 你甚至可以显式把 `W` 归一化（例如取对称部分），只要保持 `V₂W₂ᵀ+W₂V₂ᵀ` 不变即可。

---

## §3 可运行的 numpy 参考实现、断言、真实输出、错误签名表

脚本 `eigh_ref.py`（**自包含，只依赖 numpy**，可直接 `py -3 eigh_ref.py`）。它是"公式的转写"，不是性能实现；AscendC 端应当逐函数对应。

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eigh_ref.py -- self-contained numpy ground truth for the W571x front end."""
import numpy as np


# ---------------------------------------------------------------- 1. reflector
def larfg(alpha, x):
    """H = I - tau*[1;v][1;v]^T with H*[alpha;x] = [beta;0].
    Returns (beta, v_full, tau); v_full[0] = 1 always; tau == 0 => no reflector."""
    xnorm = float(np.linalg.norm(x))
    if xnorm == 0.0:
        return alpha, np.zeros(1 + x.size), 0.0
    beta = -np.copysign(np.hypot(alpha, xnorm), alpha)     # -SIGN(DLAPY2,alpha)
    v = np.empty(1 + x.size)
    v[0] = 1.0
    v[1:] = x / (alpha - beta)                             # DSCAL(1/(alpha-beta))
    tau = (beta - alpha) / beta
    return beta, v, tau


def dense_sym(n, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    return (M + M.T) / 2


def tridiag_matrix(d, e):
    return np.diag(d) + np.diag(e, 1) + np.diag(e, -1)


# ------------------------------------------------- 2. T from DLARFT (forward)
def dlarft(V, tau):
    """T for  Q = H_0 H_1 ... H_{b-1} = I - V T V^T.  Structure agnostic."""
    b = len(tau)
    T = np.zeros((b, b))
    for i in range(b):
        T[i, i] = tau[i]
        if i:
            z = -(tau[i]) * (V[:, :i].T @ V[:, i])
            T[:i, i] = T[:i, :i] @ z
    return T


# ------------------------------------------------------------ 3. DLATRD panel
def dlatrd_panel(M, nb):
    """V[:,i] = reflector i (V[:i+1,i]=0, V[i+1,i]=1);
    W[:,i] = tau_i*(M^(i)V[:,i] - 0.5*tau_i*(V[:,i]^T M^(i) V[:,i]) V[:,i]),
    M^(i) = M - sum_{k<i}(V[:,k]W[:,k]^T + W[:,k]V[:,k]^T)."""
    M = np.array(M, dtype=float)
    m = M.shape[0]
    nb = int(min(nb, m))
    d, e, tau = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    V = np.zeros((m, nb))
    W = np.zeros((m, nb))
    for i in range(nb):
        if i > 0:                                  # (a) fold the previous steps
            M[i:, i] -= M[i:, :i] @ W[i, :i]
            M[i:, i] -= W[i:, :i] @ M[i, :i]
        beta, v, ti = larfg(M[i + 1, i], M[i + 2:, i].copy())
        d[i], e[i], tau[i] = M[i, i], beta, ti
        if ti == 0.0:
            continue
        M[i + 1:, i] = v                           # A(I+1,I) = ONE
        V[i + 1:, i] = v
        col = M[i + 1:, i + 1:] @ v                # (b) DSYMV, block-start tail
        if i > 0:
            a1 = W[i + 1:, :i].T @ v               # DGEMV('T')  on W
            a2 = V[i + 1:, :i].T @ v               # DGEMV('T')  on V
            col -= V[i + 1:, :i] @ a1              # DGEMV('N')  V
            col -= W[i + 1:, :i] @ a2              # DGEMV('N')  W
        col *= ti                                  # DSCAL
        col += (-0.5 * ti * float(col @ v)) * v    # ALPHA + DAXPY
        W[i + 1:, i] = col
    return dict(d=d, e=e, V=V, W=W, tau=tau)


# ---------------------------------------------- 4. blocked DSYTRD (the driver)
def sym_tridiag_blocked(A, b=32):
    A = np.array(A, dtype=float)
    n = A.shape[0]
    d = np.zeros(n)
    e = np.zeros(max(n - 1, 0))
    Q = np.eye(n)
    I = 0
    while I < n - 1:
        nb = int(min(b, n - I - 1))
        m = n - I
        pan = dlatrd_panel(A[I:, I:], nb)
        V, tau = pan["V"], pan["tau"]
        d[I:I + nb] = pan["d"]
        e[I:I + nb] = pan["e"]

        T = dlarft(V, tau)                       # b x b
        X = A[I:, I:] @ V                        # GEMM   m x b
        S = V.T @ X                              # GEMM   b x b   (V^T A V)
        C = T.T @ S @ T                          # b x b   <-- 4th order term
        W = X @ T - 0.5 * V @ C                  # <-- THE formula
        V2, W2 = V[nb:, :], W[nb:, :]
        A[I + nb:, I + nb:] -= V2 @ W2.T + W2 @ V2.T     # DSYR2K rank 2*nb

        Qblk = np.eye(m) - V @ T @ V.T            # == H_0 H_1 ... H_{nb-1}
        Q[:, I:] = Q[:, I:] @ Qblk               # block back-transform
        I += nb
    d[n - 1] = A[n - 1, n - 1]
    return d, e, Q


# ------------------------------------------------------------------- 5. check
if __name__ == "__main__":
    for n in (15, 16, 50, 64):
        A = dense_sym(n, seed=n)
        na = np.linalg.norm(A)
        for b in (16, 32):
            d, e, Q = sym_tridiag_blocked(A, b)
            T = tridiag_matrix(d, e)
            r1 = np.linalg.norm(T - Q.T @ A @ Q) / na
            r2 = np.linalg.norm(Q.T @ Q - np.eye(n))
            r3 = np.max(np.abs(np.linalg.eigvalsh(T) - np.linalg.eigvalsh(A))) / na
            print(f"n={n:3d} b={b:2d}  ||T-Q^TAQ||/||A||={r1:.3e}"
                  f"  ||Q^TQ-I||={r2:.3e}  max|dl|/||A||={r3:.3e}")
            assert r1 < 1e-13 and r2 < 1e-13 and r3 < 1e-13, (n, b)
    print("ALL ASSERTIONS PASSED")

    print("full pipeline: front end (this file) + a dense eigensolver on T")
    for n in (15, 16, 50, 64, 200, 256):
        A = dense_sym(n, seed=n)
        naf = np.linalg.norm(A, "fro")
        d, e, Q = sym_tridiag_blocked(A, 32)
        w, S = np.linalg.eigh(tridiag_matrix(d, e))
        V = Q @ S
        w_ref = np.linalg.eigvalsh(A)
        dl = np.max(np.abs(w - w_ref))
        tol = 1e-4 + 1e-4 * np.max(np.abs(w_ref))
        orth = np.linalg.norm(V.T @ V - np.eye(n), "fro")
        res = np.linalg.norm(A - (V * w) @ V.T, "fro") / naf
        print(f"n={n:3d}  max|dl|={dl:.3e} (tol {tol:.1e})  ||V^TV-I||_F={orth:.3e}"
              f"  ||A-VLV^T||_F/||A||_F={res:.3e}"
              f"  {'PASS' if dl <= tol and orth <= 1e-4 and res <= 1e-4 else 'FAIL'}")
```

**真实输出**（`py -3 eigh_ref.py`，fp64，本机实测）：

```
n= 15 b=16  ||T-Q^TAQ||/||A||=7.415e-16  ||Q^TQ-I||=2.457e-15  max|dl|/||A||=4.976e-16
n= 15 b=32  ||T-Q^TAQ||/||A||=7.415e-16  ||Q^TQ-I||=2.457e-15  max|dl|/||A||=4.976e-16
n= 16 b=16  ||T-Q^TAQ||/||A||=7.704e-16  ||Q^TQ-I||=2.765e-15  max|dl|/||A||=2.717e-16
n= 16 b=32  ||T-Q^TAQ||/||A||=7.704e-16  ||Q^TQ-I||=2.765e-15  max|dl|/||A||=2.717e-16
n= 50 b=16  ||T-Q^TAQ||/||A||=8.359e-16  ||Q^TQ-I||=5.032e-15  max|dl|/||A||=3.026e-16
n= 50 b=32  ||T-Q^TAQ||/||A||=9.588e-16  ||Q^TQ-I||=5.673e-15  max|dl|/||A||=5.547e-16
n= 64 b=16  ||T-Q^TAQ||/||A||=9.400e-16  ||Q^TQ-I||=5.999e-15  max|dl|/||A||=5.930e-16
n= 64 b=32  ||T-Q^TAQ||/||A||=1.013e-15  ||Q^TQ-I||=6.753e-15  max|dl|/||A||=7.314e-16
ALL ASSERTIONS PASSED

full pipeline: front end (this file) + a dense eigensolver on T
n= 15  max|dl|=5.329e-15 (tol 6.1e-04)  ||V^TV-I||_F=4.641e-15  ||A-VLV^T||_F/||A||_F=1.566e-15  PASS
n= 16  max|dl|=8.882e-15 (tol 6.7e-04)  ||V^TV-I||_F=4.940e-15  ||A-VLV^T||_F/||A||_F=1.368e-15  PASS
n= 50  max|dl|=8.882e-15 (tol 1.1e-03)  ||V^TV-I||_F=1.126e-14  ||A-VLV^T||_F/||A||_F=2.017e-15  PASS
n= 64  max|dl|=1.243e-14 (tol 1.2e-03)  ||V^TV-I||_F=1.214e-14  ||A-VLV^T||_F/||A||_F=1.810e-15  PASS
n=200  max|dl|=4.263e-14 (tol 2.1e-03)  ||V^TV-I||_F=3.015e-14  ||A-VLV^T||_F/||A||_F=2.786e-15  PASS
n=256  max|dl|=1.634e-13 (tol 2.3e-03)  ||V^TV-I||_F=3.502e-14  ||A-VLV^T||_F/||A||_F=2.490e-15  PASS
```

⚠️ 注意最后一块的行：`d[n-1] = A[n-1,n-1]` **必须在循环之后单独取**（最后一个对角元没有反射子）。我第一次漏了这一行，`max|Δd| = 0.468`，而所有"块内自洽"的检查全是 1e-16——**自洽检查抓不到这个错**。

### 3.1 未分块路径的对拍（n=8/15/16/32）

```
PART 1   unblocked DSYTD2   (formula == explicit H A H, per step)
  n=  8  ||T-Q^TAQ||/||A||=3.820e-16  ||Q^TQ-I||=1.536e-15  max|dl|/max|l|=2.986e-16  PASS
  n= 15  ||T-Q^TAQ||/||A||=5.762e-16  ||Q^TQ-I||=2.299e-15  max|dl|/max|l|=9.608e-16  PASS
  n= 16  ||T-Q^TAQ||/||A||=5.991e-16  ||Q^TQ-I||=2.420e-15  max|dl|/max|l|=6.205e-16  PASS
  n= 32  ||T-Q^TAQ||/||A||=8.883e-16  ||Q^TQ-I||=5.102e-15  max|dl|/max|l|=1.428e-15  PASS
```

### 3.2 分块路径的对拍（`d, e` 与未分块一致；QᵀAQ 与重建 T 一致）

```
PART 3   blocked DSYTRD (b=var)  : trailing rank-2k vs explicit Q^T A Q
  n=  8 b= 2  ||T-Q^TAQ||/||A||=4.230e-16  ||Q^TQ-I||=1.198e-15  max|Dd,De|/||A||=1.399e-16  PASS
  n=  8 b= 4  ||T-Q^TAQ||/||A||=5.692e-16  ||Q^TQ-I||=1.031e-15  max|Dd,De|/||A||=2.797e-16  PASS
  n=  8 b= 8  ||T-Q^TAQ||/||A||=4.890e-16  ||Q^TQ-I||=1.021e-15  max|Dd,De|/||A||=4.021e-16  PASS
  n= 15 b= 2  ||T-Q^TAQ||/||A||=5.257e-16  ||Q^TQ-I||=1.910e-15  max|Dd,De|/||A||=4.237e-16  PASS
  n= 15 b= 4  ||T-Q^TAQ||/||A||=4.612e-16  ||Q^TQ-I||=1.927e-15  max|Dd,De|/||A||=3.178e-16  PASS
  n= 15 b= 8  ||T-Q^TAQ||/||A||=6.155e-16  ||Q^TQ-I||=1.995e-15  max|Dd,De|/||A||=3.602e-16  PASS
  n= 16 b= 2  ||T-Q^TAQ||/||A||=4.887e-16  ||Q^TQ-I||=1.918e-15  max|Dd,De|/||A||=4.322e-15  PASS
  n= 16 b= 4  ||T-Q^TAQ||/||A||=4.730e-16  ||Q^TQ-I||=1.696e-15  max|Dd,De|/||A||=3.060e-15  PASS
  n= 16 b= 8  ||T-Q^TAQ||/||A||=6.178e-16  ||Q^TQ-I||=1.629e-15  max|Dd,De|/||A||=4.151e-15  PASS
  n= 32 b= 2  ||T-Q^TAQ||/||A||=8.469e-16  ||Q^TQ-I||=4.463e-15  max|Dd,De|/||A||=1.104e-15  PASS
  n= 32 b= 4  ||T-Q^TAQ||/||A||=8.105e-16  ||Q^TQ-I||=3.969e-15  max|Dd,De|/||A||=2.551e-15  PASS
  n= 32 b= 8  ||T-Q^TAQ||/||A||=7.638e-16  ||Q^TQ-I||=3.538e-15  max|Dd,De|/||A||=2.522e-15  PASS
```

### 3.3 错误签名表（**均可复现的判据**）

未分块（n=16，`Q` 由反射子显式累积）：

```
PART 4   ERROR SIGNATURES (unblocked, n=16): final residuals
  variant                                  ||T-Q^TAQ||/||A||  ||Q^TQ-I|| offtri(Q^TAQ)/||A|| max|dl|/|l|
  correct (tau, alpha, two-sided)                 6.3372e-16  2.5183e-15          1.1710e-16  1.8862e-15
  tau forgotten  (tau:=1)                         2.7315e-01  2.1758e+00          3.4366e-02  2.9729e-01
  alpha forgotten (p = A v)                       1.2472e+00  1.8897e-15          1.2132e-01  5.2249e-01
  both forgotten                                  9.3319e-01  2.4161e+00          5.5985e-02  2.9527e-01
```

分块（n=16，b=4；`Q_H` 用显式 H 连乘，`Q_T` 用 `I−VTVᵀ`；最后一列是"本该为三对角却被破坏"的量）：

```
PART 5   ERROR SIGNATURES (blocked, n=16, b=4): per-block rank-2k error
  variant                                     max|Dd|    max|De|  ||T-Q_H^TAQ_H||  ||T-Q_T^TAQ_T||
  correct  W = AVT - 1/2 V C                1.410e-14  4.885e-15        6.033e-16        5.808e-16
  W = A V T     (4th-order term dropped)    5.246e+00  5.652e+00        1.272e+00        1.272e+00
  W = A V       (T factor dropped)          7.407e+00  5.312e+00        1.664e+00        1.664e+00
  tau := 1 inside T (dlarft)                7.875e-01  5.873e+00        3.511e-01        3.511e-01
  (user) W = V^T A22 ; Y = T W              7.407e+00  5.312e+00        1.664e+00        1.664e+00
```

因子顺序 / 转置（n=16, b=4）：

```
PART 6   FACTOR ORDER / TRANSPOSE SIGNATURES (n=16, b=4, unblocked Q)
  ||T - Qf^T A Qf||/||A||   correct order Q=H0H1... = 6.0332e-16
  ||T - Qf  A Qf^T||/||A||  Q A Q^T instead        = 1.4443e+00
  ||T - Qr^T A Qr||/||A||   H(b-1)...H0 order      = 1.4443e+00
  ||T - Qa^T A Qa||/||A||   accumulated as Qblk*Q  = 1.3669e+00
  ||Qf^T Qf - I||           orthogonality          = 2.3628e-15
```

**怎么用这张表**（三段式定位法，按顺序做）：

| 步骤 | 看什么 | 若是 ⇒ 病因 |
|---|---|---|
| ① | `‖QᵀQ−I‖` 是否 ≫ 1e-13 | 是 ⇒ **τ 错**（τ=1/τ 缺失/‖v‖² 多算了一个 1，见 §2.3 警告）。若 `QᵀQ−I` 正常而 `‖T−QᵀAQ‖` 大 ⇒ **α 项缺失**或 W 缺 T/C |
| ② | `offtri(QᵀAQ)` 是否 ≫ 1e-13 | 是 ⇒ 反射子没起作用（v 的存储位置/单位元位置错，或更新只做了单侧） |
| ③ | `‖d, e − d_ref, e_ref‖` | 前几块对、后面错 ⇒ 尾部 rank-2k 的 **W 公式**错（缺 C 或缺 T）；第一块就错 ⇒ 面板递推错（4 个 DGEMV 配对） |

谱对拍（scipy `eigh`）：

```
PART 9   scipy cross-check of the spectra
  n= 15  max|w_T - w_scipy|/max|w| = 7.315e-16
  n= 16  max|w_T - w_scipy|/max|w| = 9.746e-16
  n= 32  max|w_T - w_scipy|/max|w| = 3.065e-15
```

---

## §4 死区清零（8 lane 对齐）的一致性

### 4.1 语义

反射子 `v` 的支撑集是**全局行 `j+1 … n−1`**（0-based），长度 `k = n−j−1`。若片上把 `v` 放进一个 8 lane 对齐的 buffer，起始位移

```
a0 = (j+1) & ~7            # 向下对齐到 8 的倍数
dead = [a0, j+1)           # 死区：j+1−a0 = (j+1) mod 8 个 lane，0..7 个
```

死区里的内容是**上一次复用的残留**（UB/tiling 未初始化）。它们**不属于 v**。

### 4.2 谁依赖 `‖v‖²`：`β` 与 `τ`

- `‖v‖²` 决定 `τ`：`τ = 2/‖v‖²`（§1.2 恒等式）；
- `‖x‖² = ‖v‖² − 1` 决定 `β = −sign(α)·hypot(α,‖x‖)`；
- α 修正项 `α_c = −½τ(vᵀ p)`，`p = A v`——其权重只来自 v 的真实分量。

所以：**死区 lane 一旦被算进 `‖v‖²`，`τ` 与 `β` 立刻是 O(1) 错**（不是舍入，是结构性错）；反之，若死区被清零，`τ`、`β`、`α_c` 与"不考虑死区"的实现**逐位相同**。

**`j+1` 已经 8 对齐时（`dead = 0`）行为完全一致**——死区为空，清不清零都一样。

### 4.3 实测（n=16，死区填 ‖·‖=3 的高斯垃圾）

```
PART 8   dead-zone (8-lane alignment) experiment
  buffer is aligned at a0=(j+1)&~7 ; lanes [a0, j+1) are dead
  j= 0 a0= 0 dead_lanes=1  tau_true=  1.42299  tau(garbage)=  1.29219 (rel err    9.2%)  tau(zeroed)=  1.42299 (rel err 1.6e-16)
  j= 3 a0= 0 dead_lanes=4  tau_true=  1.04982  tau(garbage)=  0.23711 (rel err   77.4%)  tau(zeroed)=  1.04982 (rel err 0.0e+00)
  j= 6 a0= 0 dead_lanes=7  tau_true=  1.21257  tau(garbage)=  0.04117 (rel err   96.6%)  tau(zeroed)=  1.21257 (rel err 1.8e-16)
  j= 7 a0= 8 dead_lanes=0  tau_true=  1.38047  tau(garbage)=  1.38047 (rel err    0.0%)  tau(zeroed)=  1.38047 (rel err 1.6e-16)
  j=11 a0= 8 dead_lanes=4  tau_true=  1.69988  tau(garbage)=  0.02896 (rel err   98.3%)  tau(zeroed)=  1.69988 (rel err 2.6e-16)
  j=14 a0= 8 dead_lanes=7  no reflector (tau=0), skipped
```

读法：`dead=0`（j=7）时垃圾完全无害；`dead=7` 时 τ 错 96.6%；清零后误差 ≤ 2.6e-16（= 舍入）。

### 4.4 实现约定（三条，缺一就出问题）

1. **清零范围只能是 `[a0, j+1)`**。`j+1` 这个位置是 `v[0]=1`，`j+1` 之后是 `v[1:]`，都**不能**清；`j` 及其之前是**已归约的 d/e 存储区**（`d_j = A[j,j]`、`e_{j-1} = A[j,j-1]`），如果 `v` 直接复用 A 的行缓冲，**清 `[a0, j]` 会毁掉 `d_j`**。安全做法是 `v` 用独立 buffer，或在算 `‖v‖²` 时用长度 `k` 而不是 buffer 全长。
2. **`‖v‖²` 与 `vᵀp` 都只能跑前 `k = n−j−1` 个 lane**（含 `v[0]=1`）。用"整块 8/16/32 对齐长度"求和就必然把死区算进去——即使清过零，也会引入 0 的额外加数（无害但浪费；真正致命的是**不清零**）。
3. **`τ == 0` 的分支要短路**（`‖x‖ = 0`，即 `j = n−2`，或整列已归零）。此时 `H = I`：不能写 `β`、不能 `DSCAL`、不能做 rank-2；`d/e` 只取现值。§3 脚本里 `if ti == 0.0: continue` 就是这个分支。

---

## §5 同步代价与 `b` 的敏感性

### 5.1 计数（精确，不依赖实测）

```
块数             B = ⌈(n−1)/b⌉                     # 最后一列无反射子
每块固定开销      1 × dlarft(b) + 2~3 个 GEMM(VᵀX, X T, V C) + 1 个 rank-2k
全矩阵同步轮数     = B（若"面板→尾部更新"必须插一次全核屏障）
面板 level-2 步数  = n−1（与 b 无关！）
```

n=256：b=16 ⇒ B=16；b=32 ⇒ B=8；b=64 ⇒ B=4。

**关键事实（容易被"分块后就全是 level-3"误导）**：DLATRD 面板的 `DSYMV`+4×`DGEMV` 是 **level-2**，而且**总步数恒为 n−1**，分块只能减少"屏障轮数"和"尾部更新变成 level-3"，**不能减少 level-2 的步数**。【源码 dlatrd.f 216-252】

### 5.2 flop 分解（精确，`n³` 系数）

| 项 | 每块 | 全矩阵合计 | b 依赖 | 层次 |
|---|---|---|---|---|
| 面板 `symv`（`M[i+1:,i+1:] @ v`） | `Σ_{i<nb}(m−i)² ≈ nb·m²` | **`n³/3`** | **无** | level-2（致命） |
| 面板 4 个 `gemv` 修正 | `Σ_{i<nb} 2·i·m ≈ m·nb²` | `n²b/2` | ∝ b | level-2 |
| `dlarft` | `≈ m·nb²/2` | `n²b/2` | ∝ b | level-2 |
| `X = A V`（GEMM） | `2m²b` | `2n³/3` | 无 | level-3 |
| `X T`、`V C`（GEMM） | `2mb²` ×2 | `2n²b` | ∝ b | level-3 |
| 尾部秩 2b（`DSYR2K`） | `2m₂²b` | `2n³/3` | 无 | level-3 |
| **合计** | | **`5n³/3 + O(n²b)`** | | |

两个必须说清的点：

1. **分块买到的只有"层次"，不是"更少 flops"**。`n³/3` 的面板 `symv` 是 level-2，步数恒为 `n−1`，**分块无法消除**；能变成 level-3 的只有尾部 `2n³/3`。
2. **显式形成 `A V` 会多花 `2n³/3`**：LAPACK 的 `DLATRD` 从不形成 `A V`，它把 upkeep 摊进逐列 `symv`，所以官方 `DSYTRD` 计数是 `4n³/3`；而上表的"GEMM + DSYR2K"写法是 `5n³/3`。**多出来的 `2n³/3` 是换 level-3 的门票**——在 Ascend 上 cube 的 flops/cycle 远高于 vector，n ≥ 64 时这笔交易大概率划算，但**必须实测对比**（见 §6 C7）。

所以"分块"买到的是：`2n³/3` 的尾部更新从 level-2 变 level-3，代价是 `O(n²b)` 的额外 level-2（n=256, b=32 时 `n²b = 2.1e6`，占 `n³ = 1.7e7` 的 **12%**；b=64 时 25%）。

**冗余项 `O(n·b²·P)`**：当 P 个核**各自重复算同一面板**（最简单、免广播的方案）时，面板那 `n³/3` 的 level-2 开销要乘 P：
`T_panel = P · n³/3 / f₂`（`f₂` = 单核 level-2 吞吐）。这就是"b 越大、面板重复次数越少、但每次重复的块越宽"的权衡的另一半——注意它和 b 的关系是**通过 B = ⌈n/b⌉ 次重复**体现的：`P` 核 × `B` 块 = `P·B` 次面板计算，每次 `≈ b·n²/… `，合计 `P·n³/3`（与 b 无关）。真正的 b 依赖只有上表的 `n²b/2` 两项。

### 5.3 `b` 的敏感度表（n=256）

| b | B=⌈255/b⌉ | 屏障轮数 | 额外 level-2 `n²b/2` ×2 | 占 `n³` | 适用条件 |
|---|---|---|---|---|---|
| 16 | 16 | 16 | 1.05e6 | 6% | 单次屏障 < 0.2 µs |
| **32** | **8** | **8** | **2.10e6** | **12%** | 单次屏障 ≈ 0.2–1 µs（推荐区） |
| 64 | 4 | 4 | 4.19e6 | 25% | 单次屏障 > 1 µs |

与既有结论一致：`W571_SYNC_ORCH.md` §1.4 给出"**b=32 ⇒ P=8 次屏障**（正好压 ≤8 次/矩阵预算），b=64 ⇒ P=4"，并把"单次屏障代价 L"列为决定 5 倍性能的未知量（MIX 三段式实测 23–33 µs 是**上界参考**，纯 AIV 单段【推断】为其 1/2~1/3）。

### 5.4 最优 `b` 的判据（可解析）

只保留 b 相关项（`f₂` = level-2 吞吐 flop/s，`f₃` = level-3 吞吐，`t_s` = 单次屏障代价）：

```
T(b) ≈ (n/b)·t_s  +  [n²b/2 + n²b/2]/f₂  +  const(与 b 无关的 n³/3, 2n³/3 项)
dT/db = −n t_s/b² + n²/f₂ = 0
⇒   b* = sqrt( t_s · f₂ / n )
```

**含义**：`t_s` 越大 ⇒ `b*` 越大（少屏障）；`n` 越大 ⇒ `b*` 越小（`O(n²b)` 的冗余更贵）。
把 `b=32` 代入反解：`t_s · f₂ / n ≈ 1024`。以单核 `f₂ ≈ 1e11 flop/s`、n=256 计，`b=32` 对应 `t_s ≈ 2.6 µs`——即**若实测 L ≲ 1 µs，应下调到 b=16；若 L ≳ 5 µs，应上调到 b=64**。【推导 + 待实测，见 §6】

---

## §6 待实测 / 未证实清单

### A. 已被权威源码 + 我的数值双重确认（可直接写进实现）

| 结论 | 出处 | 置信 |
|---|---|---|
| `β = −sign(α)·hypot(α,‖x‖)`, `τ=(β−α)/β`, `v[1:] = x/(α−β)` | dlarfg.f | 高 |
| `τ·‖v‖² = 2`（v 含首位 1）、`τ ∈ [1,2)` | 推导 + 20 万随机实测 | 高 |
| 单步：`p=Av`、`α=−½τ(vᵀp)`、`A −= τ(vpᵀ+pvᵀ)` | dsytd2.f 205-243 | 高 |
| 因子顺序 `Q=H₀H₁…`（UPLO='L'，用 ORGQL） | dorgtr.f 头注释 + 调用 | 高 |
| `Q = I − V T Vᵀ`，`T` 用 §2.3 递推 | dlarft.f 155-183 + 实测 PART 7 | 高 |
| 闭式 `W = A V T − ½ V C`, `C = Tᵀ(VᵀAV)T` | 我的推导 + 实测 PART 3（12 组全 1e-16） | 高 |
| `DSYR2K` 在 `DSYTRD`、不在 `DLATRD`；`DLATRD` 是 level-2 | dsytrd.f 259-282、dlatrd.f 216-252 | 高 |
| `W` 有 `W→W+VS`（S 反对称）的规范自由度 | 推导 + 实测 PART 2（1e-15） | 高 |
| 只有行 ≥ nb 的 V、W 参与尾部更新 | dsytrd.f 的 `DSYR2K` 实参 `A(I+NB,I)`、`WORK(NB+1)` | 高 |
| 死区 `[a0,(j+1))` 不清零 ⇒ τ 立刻 O(1) 错 | 实测 PART 8（最多 98.3%） | 高 |

### B. 我的推导，尚未在板上验证（请勿当作既成事实）

| 编号 | 结论 | 风险点 | 建议验证 |
|---|---|---|---|
| B1 | `b* = sqrt(t_s·f₂/n)`；n=256 时 b=32 对应 `t_s ≈ 2.6 µs` | `f₂`、`f₃` 是**估算**；未含 MTE2（数据搬运）与 UB 容量约束；未含 MIX 税 | 扫 b ∈ {16,32,64} × n ∈ {64,256} 实测端到端 |
| B2 | 面板可**全核重复计算**（省广播），代价 `P·n³/3` | 只有当面板 flop < 尾部更新/核时划算；UB 192 KB 放得下 b=32 的 V/W（32×256×4 B×2 = 64 KB） | 测"重复算 vs 广播"两条路径 |
| B3 | 面板的 `n−1` 步 level-2 **不可消除** | 若用"整块 WY + 递归面板"（level-3 面板）理论上可再降，但需要 2 层分块 | 文献核对（Elsner/Kaufman 的 level-3 SYTRD 变体）后再下结论 |
| B4 | `C` 项可用 `V₂CV₂ᵀ` 分两次 b 宽 GEMM 完成 | 需要 `V₂C` 的 m₂×b 中间量（n=256,b=32 时 8 KB） | 板上 UB 压力实测 |
| B5 | 单步 rank-2 更新可只算下三角（`DSYR2` 语义），带宽减半 | 片上若按整块 32×32 tile 走，可能拿不到一半的收益 | 计数器验证 |

### C. 必须在板/在 numpy 上另行确认的开放项

| 编号 | 问题 | 现状 |
|---|---|---|
| C1 | 单次全核 AIV 硬件屏障的真实代价 `L` | **未知**；唯一实测（MIX 三段式 23–33 µs）是**60 核 3 段**的价格，不是 40 AIV 单段的价格（见 `W571_SYNC_ORCH.md` §1.4 / 动作项 A1） |
| C2 | `b` 的最终取值 | 取决于 C1 + B1 |
| C3 | fp32 与 fp64 的 τ 精度：`β = −sign·hypot` 在 fp32 下的溢出/下溢是否需要 `DLAMCH('S')` 那样的缩放（saferange） | LAPACK 有 `SAFMN` 重缩放分支；我们**没有实现也没有测**。n≤256、‖A‖~O(1) 时预计不需要，但极小李代数下会炸 |
| C4 | 死区清零与 tile 复用是否真的需要（取决于 UB 分配策略） | 若每次都用 `v` 的全新 buffer 且严格按长度求和，可以不清；只要复用就必须清 |
| C5 | 用户方案里 `b=32` 的 `T`（b×b=32×32）与 DLATRD 递推的 W 是否在 fp32 下数值等价 | fp64 下等价（§2.6）；**fp32 下 W 的规范自由度会放大条件数**（`‖T‖` 可达 1e1~1e2），需要 fp32 实测 |
| C6 | 本文全部残差都是**相对 ‖A‖**、fp64 | 端到端判据是 fp32；fp32 的 `‖VᵀV−I‖_F` 预期在 `1e-6 ~ 1e-5` 量级（远优于 1e-4），但**未实测** |
| C7 | level-3 改写（GEMM+DSYR2K，`5n³/3`）与 LAPACK 式 level-2（`4n³/3`）谁更快 | **未实测**。Ascend 上 cube vs vector 的 flops/cycle 比决定结论；建议用 §3 的两个公式各写一版，在 n=256 上对拍时间 |

---

## 附：出处清单

| 文件 | 用途 | URL |
|---|---|---|
| `dsytd2.f` | §1.4 未分块单步更新逐字摘录 | <https://www.netlib.org/lapack/double/dsytd2.f> |
| `dlatrd.f` | §2.2 面板列递推逐字摘录 | <https://www.netlib.org/lapack/double/dlatrd.f> |
| `dsytrd.f` | §2.1 驱动例程 + `DSYR2K` 实参 | <https://www.netlib.org/lapack/double/dsytrd.f> |
| `dlarft.f` | §2.3 T 的递推 | <https://cdn.jsdelivr.net/gh/Reference-LAPACK/lapack@master/SRC/dlarft.f> |
| `dlarfg.f` | §1.1 反射子 | <https://cdn.jsdelivr.net/gh/Reference-LAPACK/lapack@master/SRC/dlarfg.f> |
| `dorgtr.f` | §2.3 因子顺序 + ORGQL 调用 | <https://cdn.jsdelivr.net/gh/Reference-LAPACK/lapack@master/SRC/dorgtr.f> |
| `dsyr2k.f` | `C := alpha*A*B**T + alpha*B*A**T + beta*C` | <https://cdn.jsdelivr.net/gh/Reference-LAPACK/lapack@master/BLAS/SRC/dsyr2k.f> |
| 本文配套脚本 | `eigh_ref.py`（§3 全文）、`run_checks.py`（PART 0–9） | `%TEMP%\eighref\` |
| 同项目内相关结论 | 屏障代价、MIX 税、b=32⇒8 次屏障 | `D:\cann2026\ref\research\W571_SYNC_ORCH.md` §1.4 / §3 |
