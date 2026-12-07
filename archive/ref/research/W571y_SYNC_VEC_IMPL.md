# W571y · 同步矢量化「施工图」（可照着敲代码的实施规格）

**本文件只做施工图，不重做可行性论证。** 全部前提直接引用 `W571y_PINGPONG_BATCH.md`（下文简称 **PB**，§号即该文件 §号）。

**施工标的（认 md5，不认大小）**
```
D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp
  SIZE = 272 575 B
  MD5  = b86cd8ebb3b0f99c0c34ebd1340d87e1      ← 本轮 Get-FileHash 复核，与任务书一致
  榜面 = 12/12 Pass
```
⚠ 本项目存在 `271 972 B` 的两个不同 md5 文件（已踩两次）。**任何下游动手前，先复核上表 md5；不等则停手。**

标签只有四种：`[实测]` / `[推导]` / `[模型]` / `[查不到]`。**全文只用「榜面原始单位」，不做绝对时间换算**（换算口径见 PB §1.4）。

---

## §0 摘要（七行）

> 第 1 行 = 任务书规定的固定格式裁决行；第 2~7 行 = 其后六条。

```
编辑站点总数 = 8 个标量站点 + 4 个广播消费点 + 3 个基础设施块 = 15；逐位等价性判决 = ②（"≤1 ulp"，且部分站点连"理论逐位等价"都不可达，理由见 §3.1）；阶段 A 的预期同步对数 = n=16: 34（现 48）；阶段 A 预期 +2.75 分（模型 eff=1）/ +2.15（eff=0.8）；判决 = 做，A→B 必须连续（B 才是收益主体），C 可选，且必须与 blockDim 同一次提交
```

2. **任务书的「阶段 A 只改 1~2 站点、48→42」这个中间态不存在。** 三个同步对由同一条标量链串起来：`:3921` 之后的 `:3929` 要用 `lead`、`:4024` 的 `cf` 要用 `tauU`、`:4031` 的系数又要用 `lead`。只要 `tauU` 还是 GPR 里的标量，`:4022-4023` 就拆不掉。**唯一能单独切出来的是 `cf` 站点**（§5.1），收益 `48→34`（14 对），不是 6 对。48→42 这个数在任一单站点上都拿不到 `[推导]`。
3. **`cf` 站点可以做到严格逐位等价，这是阶段 A 的全部价值。** 因为 `-0.5f*tauU*tauU*r0` 里 `-0.5` 是 2 的幂，「乘 0.5 与四舍五入可交换」，所以标量的左结合链与矢量的 `fl(tauU²)` 链**同值**（证明见 §2.8）。阶段 A 因此是**零数值风险的真实改动**，可以直接上板量出「一对同步指令」的单价——这正是 PB §7 未证明项 #1 想要的那个数。
4. **PB §5.2 的「用 `bits_equal` 逐位比对」这条路对 R1 是空的。** 本机 hostsim 的 `Sqrt` 就是 `std::sqrt`、`Div` 就是 `a/b`（`tools/hostsim/kernel_operator.h:530`、`:1147`、`:1163`），**在 x86 上必然与标量逐位相同**。它只能证明「我没写错公式」，不能证明「真机 `vdiv`/`vsqrt` 与标量除法/开方同值」。详见 §3.2。
5. **同步对数是唯一能分阶段验收的量，且不花钱。** 阶段 A/B/C 的预注册 gate（`n=16` / `n=50` / `n=64`）= `34 / 107 / 135` → `6 / 11 / 11` → `≤6 / ≤10 / ≤10`。B 阶段结束时 n=50/64 各超 gate 1 对，这 1 对必须由 C 阶段吃掉（§5.3 给了优先级列表）。
6. **收益（`[模型]`，同一套斜率 0.196 单位/对）**：A `+2.75`；A+B `+10.95`（eff=1）/ `+7.96`（eff=0.8）/ `+5.48`（eff=0.6）；A+B+C `+12.27 / +8.84 / +6.03`。**A+B 在 eff=0.8 就已经越过缺口 `+7.00`**，不需要 C。
7. **n=64 是必过的那一格。** `leadFold = k621Lead && (n<=16)`（`:3834`）⇒ n≤16 走 `:3928` 分支、n=50/64 走 `:3959` 的 `else` 分支，**两段是不同的代码**。只在 n=16 上验证会漏掉 n=50/64 的主干（§7）。

---

## §1 `:3880-4060` 的完整闭环结构图（谁依谁）

### 1.1 每一扫程步的执行序列（`[实测]` 代码，逐行抄录）

`M1DALineSolve` 的扫程主体。`pad = M1DSmPad(n)`、`np = pad`、`vst = M1DALineRows(n)`、`yw = M1DALineYw(n)`、`evS = EVENT_ID4`（`:3823`）。

```
k 步开始（k = 0 .. n-3，共 n-2 步）
──────────────────────────────────────────── 段 ①「这一步的范数」
:3904  Mul(T1, row_k, row_k, np)                        [V]
:3905  Duplicate(T1, 0.0f, k+2)                         [V]   只保留前 k+2 个元素
:3906  ReduceSum(R0, T1, P3, np)                        [V]   R0[0] = Σ row_k[j]², j<k+2
:3907  SetFlag<V_S>(evS)                                [SYNC-1a]
:3908  WaitFlag<V_S>(evS)                               [SYNC-1b]   ★ 排空点 1
──────────────────────────────────────────── 段 ②「取出 3 个标量」
:3909  dk = Sm.GetValue(tA + k*pad + k)                       → dS[k]（唯一去向）
:3910  x0 = Sm.GetValue(tA + k*pad + k + 1)                   → sg / tn / lead
:3911  xn = SqrtScalar(Sm.GetValue(R0))                       → tn
:3912  dS[k] = dk
:3913  if (xn == 0.0f) { eS[k]=x0; tS[k]=0.0f; continue; }    ← 早退兜底
──────────────────────────────────────────── 段 ③「Householder 标量递推」
:3914  sg   = (x0 >= 0.0f) ? 1.0f : -1.0f
:3915  tn   = M1DAHyp(x0, xn)          // = SqrtScalar(x0*x0 + xn*xn)  (:3099)
:3916  beta = -sg * tn
:3917  lead = x0 - beta
:3919  tauU = sg / (tn * lead)
:3920  eS[k] = beta
:3921  tS[k] = tauU                                            → :4148 后变换要用
──────────────────────────────────────────── 段 ④「把 lead 送回 UB」
:3923  Duplicate(Sm[tA + k*pad], 0.0f, k+1)              [V]
:3924  Sm.SetValue(tA + k*pad + k + 1, lead)                  ← 标量写 UB
:3925  SetFlag<S_V>(evS)                                 [SYNC-2a]
:3926  WaitFlag<S_V>(evS)                                [SYNC-2b]   ★ 排空点 2
──────────────────────────────────────────── 段 ⑤「把 lead 乘到第 k+1 行，累加 P0」
:3928  if (n <= 16) {                                    ← n=15/16 走这里
:3929      Muls(P0 + 3*pad, row_{k+1}, lead, np)         [V]  （用 lead）
:3930      Duplicate(P0, 0.0f, 3*np)                     [V]
:3938      Gather(RBD, row_k + k+2+done, RBC, 0, cg*pad) [V]   广播枢轴元素
:3948/3953 MulAddDst(P0, aRow, RBD, ...)                 [V]   逐行累加
:3959  } else {                                          ← n=50/64 走这里
:3965      Muls(P0 + (yw-1)*pad, row_{k+1}, lead, np)    [V]  （用 lead）
:3966      Duplicate(P0, 0.0f, (yw-1)*np)                [V]
:3983      Gather(RBD, row_k + l0 + done, RB8, 0, cg*8) [V]
:3992/3998 MulAddDst(P0, aRow, RBD, np, yw|cg-q, rc)     [V]  ← rc 就是广播参数(源码:3973-3979)
:4004  }
──────────────────────────────────────────── 段 ⑥「归约 P0 → 归约出 cf」
:4009-4016 Add 树把 yw 个块并起来                        [V]
:4018  Duplicate(P0, 0.0f, k+1)                          [V]
:4020  Mul(T3, row_k, P0, np)                            [V]
:4021  ReduceSum(R0, T3, P1, np)                         [V]   R0[0] = r0
:4022  SetFlag<V_S>(evS)                                 [SYNC-3a]
:4023  WaitFlag<V_S>(evS)                                [SYNC-3b]   ★ 排空点 3
:4024  cf = -0.5f * tauU * tauU * Sm.GetValue(R0)             ← 唯一去向是 cfS
:4026  tauS = -tauU
:4027  cfS  = -cf
:4028  Muls(T3, P0, tauS, np)                            [V]
:4029  Axpy(T3, row_k, cfS, np)                          [V]   T3 = row_k*cfS + P0*tauS
──────────────────────────────────────────── 段 ⑦「闭环：改写第 k+1 行」
:4031  M1DRowUpd(dst=row_{k+1}, vec=T3, coef=row_k+k+1, ...)  [V]  → 覆盖 row_{k+1}
:4033  M1DRowUpd(dst=row_{k+1}, vec=row_k, coef=T3+k+1, ...)   [V]
k 步结束
```

### 1.2 闭环证明（为什么没有延后空间，PB §3.1 的代码依据）

```
row_{k+1}  ──(:4031,:4033 改写)──►  row_{k+1} 是 (k+1) 步 :3904 Mul 的输入
     ▲                                        │
     │                                        ▼
  T3(row_k, cfS)                     :3906 ReduceSum → R0
     ▲                                        │
     │                                        ▼
  cf ◄── (:4022 排空) ◄── raw R0        :3911 xn = SqrtScalar(R0[0])
     ▲                                        │
     │                                        ▼
  tauU ◄── lead ◄── beta ◄── tn ◄── xn        tn = M1DAHyp(x0, xn)
     ▲                                        │
     └────────── :3929 / :3965 用 lead ◄──────┘
```

**三条独立证据把这个环钉死**（全部 `[实测]`）：
1. `:3906` 的 `ReduceSum` 落点 `R0` 与 `:4021` 的 `ReduceSum` **共用同一个槽** `R0`（`:3840`），且都在 `[V]` 队列里 ⇒ 两处之间必有排空，否则 `:4024` 读到的是 `:3906` 的旧值。
2. `:4031/:4033` 的第 1 个参数是 `tA + (k+1)*pad`，即**写第 k+1 行**；而 `:3904` 的输入是 `tA + k*pad`，即**第 k 步读第 k 行**。步与步之间通过「同一步内把 k+1 行改掉」传递 ⇒ 环长 = 1 步，不存在跨步批处理。
3. gcov 逐行计数 `[实测]`：`:3902 x15/16/147/252`（表头 + 步数）、`:3907 x14`、`:4022 x14`、`:3925 x14`（n=16，步数 14 = n−2）、`:4031 x14`。四者与上式完全吻合。

### 1.3 三个排空点的「最小可拆性」判定（本文件最重要的结构性结论）

| 排空点 | 被谁逼出来 | 拆掉它必须同时改动什么 | 能否单独拆 |
|---|---|---|---|
| **SYNC-1** `:3907` | `:3909/:3910/:3911` 三个 `GetValue` | `x0`（→ sg/tn/lead）、`xn`（→ tn）、`dk`（→ dS[k]） | **不能**（`:4024` 要 `tauU`，`tauU` 又要 `tn`/`lead`） |
| **SYNC-2** `:3925` | `:3924 SetValue(lead)` | 把这次标量写换成矢量 1 元素写 | 需要 `lead` 先成为 1 元素张量 ⇒ 依赖 SYNC-1 的拆除 |
| **SYNC-3** `:4022` | `:4024` 读 `R0[0]` 算 `cf` | `cf` 全矢量；`cf` 要 `tauU` 与 `R0` 都在 UB | **能**（`cf` 是终点，无下游标量消费者） |

**⇒ 施工顺序只能是 `SYNC-3` → (`SYNC-1` + `SYNC-2`)，不能反过来。** 这与任务书设想的「阶段 A 只改 1~2 站点、48→42」不同：**48→42 那个 6 对是「收尾对」，不在扫程里**，砍它对闭环毫无帮助；而砍 `SYNC-3` 一次就掉 14 对。§5 按这个顺序重排阶段。

### 1.4 「收尾对」（6 对）在哪儿 —— 它们才是「48→42」那个 6

PB §1.1 主表：`n=16` 的 `V_S` 共 30、其中扫程内 28；`S_V` 共 18、其中扫程内 14。**扫程内 = 28 + 14 = 42；收尾 = 2 + 4 = 6；合计 48。**
所以「48→42」= 干掉全部 6 个收尾对，**扫程一步没动**。收尾对散布在 `:3117`（`M1DS0FillUb` 的 `V_S`）、`:3156-3157`（同上，`EVENT_ID4`）、`:3211-3212`（`M1DRowBatchInit` 的 `S_V`，被 `:3184-3186` 的标量 `SmU.SetValue` 逼出来）、以及 `M1DSmallQL` 的 `:3300-3301` / `:3303-3304`（仅 n≤16 调用）。
其中 `:3211` 那一对是最容易吃的（`ArithProgression` 一次顶掉 `span` 次 `SetValue`，`§4.3`/§5.3 给写法）——但它对 `t` 的贡献是「6 对里的一对」，与扫程内的 42 对同单价，**没有特殊地位**。

---

## §2 逐站点编辑规格表（含改后具体代码）

**通用约定（下面所有代码块都假定这些已经存在，定义见 §4）**

```cpp
// ── 新增 UB 槽（浮点，均为 64 float = 256 B；即使只用 1 个元素也按整块分配，理由见 §4.5）
const int64_t L  = LANE;                 // tLane 缓冲起点（见 §4.2）
const int64_t sY    = L +  0;            // sqrt 中间量 y
const int64_t sQ    = L + 64;            // 商中间量
const int64_t sXn   = L + 128;           // xn
const int64_t sTn   = L + 192;           // tn
const int64_t sSg   = L + 256;           // sg
const int64_t sBeta = L + 320;           // beta
const int64_t sLead = L + 384;           // lead
const int64_t sDen  = L + 448;           // tn*lead
const int64_t sTau  = L + 512;           // tauU
const int64_t sTauS = L + 576;           // -tauU
const int64_t sCfS  = L + 640;           // -cf
const int64_t sScr  = L + 704;           // 通用暂存（x0²+xn² 等）
const int64_t sBC   = L + 768;           // 广播暂存（np 个 lane）
const int64_t sZT   = L + 832;           // 全零 gather 偏移表（np 个 uint32，用 LaneU[sZT]）
const int64_t sMK   = L + 896;           // 掩码（uint8，8 字节，用 LaneU[sMK].ReinterpretCast<uint8_t>()）
// 常量（每矩阵一次，不在循环里）
const int64_t sOne  = L + 960;           // +1.0f
// 标量数组的 UB 版本（每矩阵一次分配，循环内 1 元素写入，循环后 1 次读回）
const int64_t sDS   = L + 1024;          // dS[0..63]  float
const int64_t sES   = L + 1088;          // eS[0..63]  float
const int64_t sTS   = L + 1152;          // tS[0..63]  float
const int64_t sX0S  = L + 1216;          // x0S[0..63] float  （仅兜底判定用）
const int64_t sXnS  = L + 1280;          // xnS[0..63] float  （仅兜底判定用）
```
`LocalTensor<float> Lane = tLane.Get<float>();`
`LocalTensor<uint32_t> LaneU = tLane.Get<uint32_t>();`

**每矩阵初始化（插在 `:3894` 那段 `M1DRowBatchInit` 之后、`:3902` 的 `for` 之前）**
```cpp
AscendC::Duplicate(Lane[sOne], 1.0f, 64u);
AscendC::Duplicate(LaneU[sZT], static_cast<uint32_t>(0), static_cast<uint32_t>(np));
// 零表是 uint32 的 0 ⇒ Gather 的 srcOffset 全 0 字节 ⇒ 广播 src[0]
```

---

### 2.1 站点 1 · `dk` —— 只做「1 元素矢量搬运」，消灭它的 `GetValue`

| 项 | 内容 |
|---|---|
| 现在 | `:3909` `const float dk = Sm.GetValue(tA + k * pad + k);` ／ `:3912` `dS[k] = dk;` |
| 改后 | `AscendC::Muls(Lane[sDS + k], Sm[tA + k * pad + k], 1.0f, 1u);` （`:3912`、`:3909` 两行同时删除） |
| 消掉的同步对 | **无（单独看是 0）**。它只是让 `:3907` 那个 `V_S` 少掉一个理由；`x0`/`xn` 不拆则 `V_S` 仍在 |
| 风险 | **零**。`Muls(...,1.0f,...)` 是纯位拷贝，`fl(x*1.0f)==x` 对全部有限值、±0、±Inf、NaN payload 都成立 `[推导]`（IEEE-754 乘 1.0 是恒等，唯一例外是 signaling NaN 的 quiet 化，而此处输入是范数求和的结果，有限） |
| 插入位置 | 必须在 `:3923` 之前（`:3923` 把 `row_k[0..k]` 清零，包含 `[k]`）；建议紧跟 `:3906` |
| ⚠ 陷阱 | 改成矢量写之后 `dS[k]` 不再在 GPR 里，**`§2.9` 的循环后 1 次读回必须做**，否则 `:4036-4038` 与 `:4042` 会用未初始化数组 |

**为什么要搬**：`dk` 的唯一去向是 `dS[k]`，而 `dS` 只被 `M1DSmallQL`（`:4048`）与 `M1DSturmMultiSec`（`:4046`）以 `float*` 消费，两者都在**扫程之后**。所以 `dk` 可以是 UB 里的一个元素，扫程结束后一次性读回。

---

### 2.2 站点 2 · `x0` —— 不搬运，直接当 1 元素张量用

| 项 | 内容 |
|---|---|
| 现在 | `:3910` `const float x0 = Sm.GetValue(tA + k * pad + k + 1);` |
| 改后 | **不产生任何新指令。** `x0` 本来就在 UB 里，位置是 `Sm[tA + k*pad + k + 1]`。凡用到 `x0` 的地方，把 `Sm[tA + k * pad + k + 1]` 当 `LocalTensor<float>` 直接传（count=1） |
| 消掉的同步对 | 让 `:3907` 少一个理由（仍不单独成立） |
| 风险 | **零**（零指令） |
| 需要额外搬家吗 | **不需要**。唯一要注意的是：所有新的 1 元素矢量指令都必须排在 `:3923 Duplicate(Sm[tA+k*pad], 0, k+1)` **之前**（`:3923` 清零 `[0..k]`，不碰 `[k+1]`，但为可读性建议全排在 `:3923` 之前） |

**给下游的原文照抄片段**（后面 §2.4/§2.5/§2.6 都引用它）
```cpp
LocalTensor<float> x0v = Sm[tA + k * pad + k + 1];   // 1 元素张量，直接用
```

---

### 2.3 站点 3 · `xn` —— 矢量 `Sqrt` + 矢量 `Div`，**保留 `SqrtScalar` 的 Newton 步**

| 项 | 内容 |
|---|---|
| 现在 | `:3911` `const float xn = SqrtScalar(Sm.GetValue(R0));` |
| 改后 | 见下（5 条 1 元素矢量指令） |
| 消掉的同步对 | 让 `:3907` 少最后一个「必需」理由之一 |
| 风险 | **中（R1 的唯一落点）**。`Sqrt`/`Div` 是矢量近似指令，官方无逐位承诺 `[查不到]`（§3） |

**改后代码（照抄）**
```cpp
// xn = SqrtScalar(R0[0]) = 0.5f * (y + R0[0]/y),  y = sqrt(R0[0])
AscendC::Sqrt(Lane[sY],  Sm[R0],              1u);        // y  = sqrt(x)
AscendC::Div (Lane[sQ],  Sm[R0], Lane[sY],    1u);        // q  = x / y
AscendC::Add (Lane[sQ],  Lane[sY], Lane[sQ],  1u);        // q  = y + x/y
AscendC::Muls(Lane[sXn], Lane[sQ], 0.5f,      1u);        // xn = 0.5*(y + x/y)
```

**为什么必须把 Newton 步也搬过来（这是与 PB §3.2 的差异，务必照做）**
`SqrtScalar` 不是 `sqrt`：
```cpp
:41-45   __aicore__ inline float SqrtScalar(float x) {
:42          if (x <= 0.0f) return 0.0f;
:43          const float y = sqrt(x);
:44          return 0.5f * (y + x / y);      // ← 一步 Newton 修正
:45      }
```
（⚠ 任务书写 `:67-71`，实际在 **`:41-45`**；`:67-71` 是 `EighAcc<true>` 的双精度累加器，与本题无关。）
如果只写 `Sqrt(Lane[sXn], Sm[R0], 1)`，就等于**悄悄删掉了这一步 Newton 修正**，`xn` 与现状的差可能到 1~2 ulp 而不是 ≤1 ulp。保留了 Newton 步之后，剩下的差值**完全来自 `Sqrt` 与 `Div` 两条矢量指令自身的精度**，与标量版的 `sqrt` 与 `/` 的精度并列比较 —— 这是唯一能把 R1 归因清楚的形式。

**宪法守卫（`x <= 0 → 0`）怎么办 —— 见 §3.4。** 这里只给结论：**保留兜底，但把它抬到「整条扫程」层面**（`§2.9` 的 whole-sweep fallback），而不是每个标量点各判一次；否则每步又需要一个 `GetValue`，白干。

**放置位置**：紧跟 `:3906` 之后（此时 `R0` 刚由 `ReduceSum` 写入，`[V]` 队列内序保证读得到，不需要任何 flag）。

---

### 2.4 站点 4 · `tn` —— `M1DAHyp` 展开成 6 条 1 元素矢量指令

| 项 | 内容 |
|---|---|
| 现在 | `:3915` `const float tn = M1DAHyp(x0, xn);`（`:3099` `= SqrtScalar(a*a + b*b)`） |
| 改后 | 见下 |
| 消掉的同步对 | （累计到 `:3907`） |
| 风险 | 低。运算顺序与标量完全一致（先两次平方、再一次加、再 Newton-sqrt），**唯一差异是标量端可能被编译器收缩成 FMA**（§3.1(b)） |

**改后代码（照抄）**
```cpp
// tn = SqrtScalar(x0*x0 + xn*xn)
AscendC::Mul (Lane[sScr], x0v,        x0v,        1u);   // x0^2
AscendC::Mul (Lane[sQ],   Lane[sXn],  Lane[sXn],  1u);   // xn^2
AscendC::Add (Lane[sScr], Lane[sScr], Lane[sQ],   1u);   // s = x0^2 + xn^2
AscendC::Sqrt(Lane[sY],   Lane[sScr],             1u);   // y = sqrt(s)
AscendC::Div (Lane[sQ],   Lane[sScr], Lane[sY],   1u);   // s / y
AscendC::Add (Lane[sQ],   Lane[sY],   Lane[sQ],   1u);   // y + s/y
AscendC::Muls(Lane[sTn],  Lane[sQ],   0.5f,       1u);   // tn = 0.5*(y + s/y)
```

---

### 2.5 站点 5 · `beta` + 站点 6 · `sg` —— `Compares` + `Select`（**不要用位技巧**）

| 项 | 内容 |
|---|---|
| 现在 | `:3914` `const float sg = (x0 >= 0.0f) ? 1.0f : -1.0f;` ／ `:3916` `const float beta = -sg * tn;` |
| 改后 | 见下（2 条 + 2 条） |
| 消掉的同步对 | （累计到 `:3907`） |
| 风险 | 低，但**有一个必须避开的坑**（见下） |

**改后代码（照抄）**
```cpp
// sg = (x0 >= 0.0f) ? 1.0f : -1.0f   —— 语义必须逐字对齐，含 -0.0f
LocalTensor<uint8_t> mk = LaneU[sMK].ReinterpretCast<uint8_t>();
AscendC::Compares(mk, x0v, 0.0f, CMPMODE::GE, 1u);
AscendC::Select(Lane[sSg], mk, Lane[sOne], -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 1u);
// beta = -sg * tn
AscendC::Mul (Lane[sBeta], Lane[sSg], Lane[sTn], 1u);
AscendC::Muls(Lane[sBeta], Lane[sBeta], -1.0f,  1u);      // 取负，精确
```

**⚠⚠ 必须避开的坑：不要用「取符号位」的位技巧。**
一个看起来更省的做法是 `LaneU[sSgU] = 0x3F800000u | (x0_bits & 0x80000000u)`（即 `copysign(1.0f, x0)`），一条 `Ands` + 一条 `Orr` 就完事。**它在本项目是错的**：

| `x0` | 标量 `(x0 >= 0.0f) ? 1 : -1` | `copysign(1,x0)` 位技巧 |
|---|---|---|
| `+0.0f` | `+1` | `+1` ✅ |
| `-0.0f` | **`+1`**（IEEE：`-0.0 >= 0.0` 为真） | **`-1`** ❌ |
| `x0 > 0` | `+1` | `+1` ✅ |
| `x0 < 0` | `-1` | `-1` ✅ |

`x0 = row_k[k+1]`，在 `:3923` 被清零前它是上一轮 `M1DRowUpd` 的产物，**取到 `-0.0f` 的概率不是 0 而是「很小但你无法证明为 0」**。这正是 PB §3.4 的 R3。`Compares(mk, x0v, 0.0f, GE)` 在 shim 里是 `r = (a[i] >= y)`（`kernel_operator.h:1054`），与标量表达式**同义**，包括 `-0.0f`。所以多花一条指令换精确性，值得。

**另一个必须避开的坑**：`0.5f * x0 / x0` 或 `Abs(x0)/x0` 求符号 —— 前者在 `x0==0` 时得 `0/0 = NaN`（标量给 `+1`），而 `x0==0 且 xn!=0` 是**合法且不在兜底范围内**的情形。禁用。

---

### 2.6 站点 6 · `lead` —— 矢量减 + 矢量 1 元素写回（**拆掉 SYNC-2**）

| 项 | 内容 |
|---|---|
| 现在 | `:3917` `const float lead = x0 - beta;` ／ `:3924` `Sm.SetValue(tA + k * pad + k + 1, lead);` ／ `:3925-3926` `SetFlag/WaitFlag<S_V>(evS);` |
| 改后 | 见下（3 条），并**整对删除 `:3925-3926`** |
| 消掉的同步对 | **SYNC-2 的 1 对/步**（n=16 为 14 对） |
| 风险 | **零**。`Sub` 与标量减同一次舍入；`:3924` 的替换是纯位拷贝 |

**改后代码（照抄）**
```cpp
AscendC::Sub (Lane[sLead], x0v,         Lane[sBeta], 1u);   // lead = x0 - beta
AscendC::Muls(Lane[sLead], Lane[sLead], 1.0f,        1u);   // 保险：确认未别名（可省）
// 把 lead 写回 row_k[k+1]（替代 :3924 的 Sm.SetValue）
AscendC::Muls(Sm[tA + k * pad + k + 1], Lane[sLead], 1.0f, 1u);
// :3925 / :3926  两行整对删除
```

**为什么可以删 `:3925-3926`**：`S_V` 的作用是「标量写的内存对随后的矢量可见」。改动后 `row_k[k+1]` 是由**矢量指令自己**写的，后续所有消费者（`:3929`/`:3965` 的 `Mul`、`:3938`/`:3983` 的 `Gather`、`:4020` 的 `Mul`）也在 `PIPE_V` 上，**同 pipe 内序保证**，不需要跨 pipe 事件。`[推导]`，依据是 `:4009-4016` 的 `Add` 树与 `:4018 Duplicate` → `:4020 Mul` 之间同样没有任何 flag，而它在盘内已 12/12 Pass `[实测]`。

⚠ 但 `:3923` 的 `Duplicate(Sm[tA + k*pad], 0.0f, k+1)` 必须在 `:3929`/`:3965` 之前 —— 原代码已经如此，**不要重排**。

---

### 2.7 站点 7 · `tauU` —— 矢量 `Mul` + 矢量 `Div`

| 项 | 内容 |
|---|---|
| 现在 | `:3919` `const float tauU = sg / (tn * lead);` |
| 改后 | 见下（2 条） |
| 消掉的同步对 | （累计，是 `:4022` 能否拆的前提） |
| 风险 | **中（R1）**：`Div` 落点 |
| ⚠ | 还有一处隐藏依赖：`tS[k] = tauU`（`:3921`）要在 `:4148` 被当标量用 ⇒ 必须走 §2.9 的读回 |

**改后代码（照抄）**
```cpp
AscendC::Mul (Lane[sDen], Lane[sTn],   Lane[sLead], 1u);   // tn * lead
AscendC::Div (Lane[sTau], Lane[sSg],   Lane[sDen],  1u);   // sg / (tn*lead)
AscendC::Muls(Lane[sTS + k], Lane[sTau], 1.0f, 1u);        // tS[k] = tauU（矢量侧留一份）
```

**一个可选的化简（**不建议**在第一版用）**：由 `lead = sg*u`（`u = |x0|+tn > 0`）可推出 `sg` 在 `tauU` 里**解析抵消**：`tauU = 1/(tn*u)`。这样就不需要 `sg` 参与除法。但它在 `u == 0`（即 `x0==0 且 xn==0`）时把 `0/0` 换成 `1/0 = +Inf`，**改变了兜底边界的行为**，而兜底是靠 `xn==0` 判定的（`u==0 ⟹ xn==0`，理论上仍在兜底内，但要额外证明）。**第一版照抄上式，不要化简。**

---

### 2.8 站点 8 · `cf` —— **唯一可以严格逐位等价**的站点（阶段 A 的全部内容）

| 项 | 内容 |
|---|---|
| 现在 | `:4022` `SetFlag<V_S>(evS);` ／ `:4023` `WaitFlag<V_S>(evS);` ／ `:4024` `const float cf = -0.5f * tauU * tauU * Sm.GetValue(R0);` ／ `:4026` `const float tauS = -tauU;` ／ `:4027` `const float cfS = -cf;` ／ `:4028` `Muls(T3, P0, tauS, np)` ／ `:4029` `Axpy(T3, row_k, cfS, np)` |
| 改后 | 见下（3 + 1 + 2 + 2 条），并**整对删除 `:4022-4023`** |
| 消掉的同步对 | **SYNC-3 的 1 对/步**（n=16 为 14 对） |
| 风险 | **零（严格逐位）**，证明见下 |

**改前必须有的一步（在阶段 A 里，`tauU` 还是标量）**：把 `tauU` 通过**已存在的** `:3925` `S_V` 送进 UB。插在 `:3926` 之后：
```cpp
AscendC::Duplicate(Lane[sTau],  tauU,       1u);   // 借 :3925-3926 的 S_V，零新增代价
AscendC::Muls     (Lane[sTauS], Lane[sTau], -1.0f, 1u);   // tauS = -tauU（精确）
```
（阶段 B 之后 `tauU` 本来就住 `Lane[sTau]`，这两行只剩 `Muls`。）

**改后代码（照抄）**
```cpp
// ── 删除 :4022 / :4023 两行 ──
AscendC::Mul (Lane[sScr],  Lane[sTau], Lane[sTau], 1u);   // fl(tauU^2)
AscendC::Muls(Lane[sScr],  Lane[sScr], -0.5f,     1u);    // -0.5*fl(tauU^2)   ← 精确
AscendC::Mul (Lane[sCfS],  Lane[sScr], Sm[R0],    1u);    // cf = -0.5*tauU^2*r0
AscendC::Muls(Lane[sCfS],  Lane[sCfS], -1.0f,     1u);    // cfS = -cf         ← 精确

// 广播（写法见 §4.3）
AscendC::Gather(Lane[sBC], Lane[sTauS], LaneU[sZT], 0u, np);
AscendC::Mul    (Sm[T3], Sm[P0], Lane[sBC], np);          // 替代 :4028 Muls(...,tauS,np)
AscendC::Gather(Lane[sBC], Lane[sCfS], LaneU[sZT], 0u, np);
AscendC::MulAddDst(Sm[T3], Sm[tA + k * pad], Lane[sBC], np);  // 替代 :4029 Axpy(...,cfS,np)
```

**逐位等价性证明（`[推导]`，这是本文件唯一的严格证明，请核对）**

标量原式按 C++ 左结合：`cf = (((-0.5f * tauU) * tauU) * r0)`，记 `fl(·)` 为一次 IEEE-754 round-to-nearest-even，`t = tauU`、`r = R0[0]`：
```
标量： s1 = fl(-0.5 * t)      —— -0.5 是 2 的幂 ⇒ s1 = -0.5*t 精确（无下溢时）
       s2 = fl(s1 * t) = fl(-0.5 * t * t)
       因为乘 2 的幂与舍入可交换：fl(-0.5*t*t) = -0.5 * fl(t*t)
       s3 = fl(s2 * r) = fl(-0.5 * fl(t²) * r)
矢量： v1 = fl(t * t) = fl(t²)
       v2 = fl(-0.5 * v1) = -0.5 * fl(t²)        （同上交换律，精确）
       v3 = fl(v2 * r) = fl(-0.5 * fl(t²) * r)
⇒ s3 == v3 逐位相同。∎
```
**前提条件（必须验证）**：`t² ` 不进入 subnormal，且 `0.5*fl(t²)` 不下溢。实际 `tauU ~ O(1/‖row‖²)`，本项目的 `tauU` 量级见 `:4148` 的用法（`tk = tS[k]`），`[模型]` 远离 1e-38。若担心，可用 `--cce-ftz` 默认 `true` 的现成事实：subnormal 本身就被清 0，两侧同受影响。

`cfS = -cf` 与 `tauS = -tauU` 都是**取负**，精确无损。`Muls(...,tauS)` → `Mul(...,bc(tauS))` 与 `Axpy(...,cfS)` → `MulAddDst(...,bc(cfS))`：前者是「同一条标量乘」的广播版（位拷贝后逐元素乘一次），后者是「同一条乘加」的广播版。
⚠ **`Axpy` → `MulAddDst` 有一处未证**：shim 两者实现完全相同（`kernel_operator.h:559` `d[i] = d[i] + s[i]*scalar` vs `:576` `d[i] = d[i] + a[i]*b[i]`），但 shim 自己的注释 `:567-569` 明说「真机是否融合成单次舍入的 FMA 未验证」。**若真机 `vaxpy`/`vmla` 的融合行为不同，这一处就不是逐位的。** 归入 §3.1(b) 的同一类风险，不影响阶段 A 的其余部分（阶段 A 若不放心，可把 `:4029` 保留为 `Axpy` + `bccf` 标量……但 `Axpy` 只吃标量立即数 ⇒ 拆不掉 SYNC-3。**所以 `:4029` 必须换**）。

---

### 2.9 基础设施 · 标量数组的 UB 化与「一次读回」+ 整条扫程兜底

| 项 | 内容 |
|---|---|
| 现在 | `:3867` `float dS[64], eS[64], tS[64];`（GPR/栈），扫程内 `:3912 / :3920 / :3921` 逐点写，`:3913` 写兜底值 |
| 改后 | 扫程内改成写 `Lane[sDS+k] / Lane[sES+k] / Lane[sTS+k] / Lane[sX0S+k] / Lane[sXnS+k]`；扫程后 1 对 `V_S` + 5×n 次 `GetValue` 读回 |
| 消掉的同步对 | 把「每步 3 次标量读 + 1 次标量写」压成 **每矩阵 1 对** |
| 风险 | 低。读回是纯搬运 |

**扫程后（紧跟 `:4035` 的 `}`）插入**
```cpp
// ── 全扫程唯一的一对同步：把 UB 里的标量数组拉回 GPR ──
SetFlag<HardEvent::V_S>(evS);
WaitFlag<HardEvent::V_S>(evS);
// 兜底判定：xn 曾经为 0 的步，标量原路会 continue（跳过 :3923 之后的一切）
bool vecLaneOk = true;
for (int64_t kk = 0; kk < n - 2; ++kk) {
    if (Lane.GetValue(sXnS + kk) == 0.0f) { vecLaneOk = false; break; }
}
for (int64_t kk = 0; kk < n - 2; ++kk) {
    dS[kk] = Lane.GetValue(sDS + kk);
    eS[kk] = Lane.GetValue(sES + kk);
    tS[kk] = Lane.GetValue(sTS + kk);
}
// 原有的 :4036-4038 三行保持不变（它们是 n-2 / n-1 的对角与超对角）
```

**⚠ 这条兜底为什么必须这样写（任务书点名的 R2 共存问题）**
标量原逻辑 `:3913` 是**整步跳过**：`continue` 会跳过 `:3923`（清零第 k 行前缀）、`:3929/:3965`（`lead` 乘进第 k+1 行）、`:4018-4029`（`P0` 归约与 `T3` 构造）、`:4031/:4033`（改写第 k+1 行）。**这不是一个数值补丁能补回来的 —— 它改变了整条扫程的矩阵状态。** 因此矢量化之后**无法在步内复制它**（步内复制就要 `GetValue` 判 `xn==0`，同步对又回来了）。
唯一诚实的做法是**把兜底抬到整条扫程**：
```cpp
if (!vecLaneOk) {
    // 把 Sm 恢复成扫程前的状态，再用旧的标量扫程重跑一遍
    M1DS0FillUb(Sm, Z, Vp, gA, tA, pad, n, uplo, vst);   // 已有函数，:3892 调过
    M1DALineSweepScalarLegacy(...);                       // 旧 :3902-4034 原样搬进一个函数
}
```
**`[实测]` 依据（可安全依赖）**：PB §2.2 R2 —— `:3923` 的执行次数与 `:3905` 逐形状相等（`14/13/144/248`），说明 `:3913` 的 `continue` 在四种形状上**一次都没命中**。所以这条兜底在榜面上是死代码，只在构造性退化输入（整行全零）上才会走到。
**成本**：1 次 `n` 元素扫描（`GetValue` × n，已在扫程后的 1 对同步窗口内）+ 1 个 `bool`。**不动任何数值路径**。

**⚠ 一个反直觉的陷阱**：不要试图用 `ReduceSum` 判 `xn==0`（「把所有 `sXnS` 求和看是否为 0」）。`xn` 是开方结果，全非负；但精确定零判定要靠 `Min` 而不是 `Sum`，且 `Sum` 在小 `xn` 时会丢位。用标量 `GetValue` 循环判 `==0.0f` 最稳，且它已在同步窗口内，零额外代价。

---

### 2.10 四个广播消费点（`Mul` 替代 `Muls`/`Axpy`）

| # | 现在 | 改后 | 风险 |
|---|---|---|---|
| **B1** | `:3929` `AscendC::Muls(Sm[P0 + 3 * pad], Sm[tA + (k + 1) * pad], lead, np);` | `AscendC::Gather(Lane[sBC], Lane[sLead], LaneU[sZT], 0u, np);`<br>`AscendC::Mul(Sm[P0 + 3 * pad], Sm[tA + (k + 1) * pad], Lane[sBC], np);` | 低（位拷贝后逐元素乘） |
| **B2** | `:3965` `AscendC::Muls(Sm[P0 + (yw - 1) * pad], Sm[tA + (k + 1) * pad], lead, np);` | 同 B1（可复用同一 `sBC`，但**必须在 B1 之后**、因 `sBC` 单缓冲区）；n=50/64 走这条 | 低 |
| **B3** | `:4028` `AscendC::Muls(Sm[T3], Sm[P0], tauS, np);` | 见 §2.8 代码块 | 零 |
| **B4** | `:4029` `AscendC::Axpy(Sm[T3], Sm[tA + k * pad], cfS, np);` | 见 §2.8 代码块 | 低（FMA 融合未证，§2.8 末） |

⚠ **`sBC` 单缓冲的时序**：`:3929`（n≤16）与 `:3965`（n>16）互斥，且 `:4028`/`:4029` 在它们之后，`Gather`→`Mul` 紧邻使用 ⇒ 一个 `np` 长的 `sBC` 足够。**若有人为了并行度把它拆成两个，必须确认第二次 `Gather` 不会覆盖第一次还没被消费的 `sBC`**（同 `PIPE_V` 内序保证安全，但拆了就破坏了这个保证 —— 别拆）。

---

### 2.11 站点汇总表（一页版）

**下表前 8 行 = 任务书要求的「8 行站点表」（`dk` / `x0` / `xn` / `tn` / `beta` / `lead` / `tauU` / `cf`）：每行给 `file:line` + 原代码 + 改后具体代码所在小节（§2.1~§2.8 均含可照抄的完整代码）+ 消掉的同步对 + 风险。后 7 行是支撑它们的广播消费点（B1~B4）与基础设施（I1~I3），合计 15 处编辑块。**

| # | 标的 | 现在（`file:line`） | 改后所在 | 该站点消掉的同步对 | 风险 |
|---|---|---|---|---|---|
| 1 | `dk` | `:3909`+`:3912` `GetValue`→`dS[k]` | 1 条 `Muls(...,1.0f,1)` | 0（为 §2.2/§2.3 铺路） | 零 |
| 2 | `x0` | `:3910` `GetValue` | 零指令（直接 `Sm[tA+k*pad+k+1]`） | 0 | 零 |
| 3 | `xn` | `:3911` `SqrtScalar(GetValue(R0))` | 4 条（`Sqrt`+`Div`+`Add`+`Muls`） | 与 #4~#7 合计拆掉 **SYNC-1 的 1 对/步** | **中（R1）** |
| 4 | `tn` | `:3915` `M1DAHyp` | 7 条 | 同上 | 低（FMA 收缩） |
| 5 | `beta` | `:3916` `-sg*tn`（`sg` 在 `:3914`） | 2 + 2 条（`Compares`/`Select`） | 同上 | 低（`-0.0f` 坑） |
| 6 | `lead` | `:3917`+`:3924` `SetValue` | 1 + 1 条（`Sub` + `Muls` 写回） | **SYNC-2 的 1 对/步** | 零 |
| 7 | `tauU` | `:3919` `sg/(tn*lead)` | 2 + 1 条（`Mul`+`Div`+`Muls` 存 `tS`） | SYNC-1 的前提 | **中（R1）** |
| 8 | `cf` | `:4024` `-0.5*tauU*tauU*GetValue(R0)` | 4 条 | **SYNC-3 的 1 对/步** | **零（严格逐位，§2.8）** |
| B1 | `lead` 乘 | `:3929` `Muls` | `Gather`+`Mul` | 0 | 低 |
| B2 | `lead` 乘 | `:3965` `Muls` | `Gather`+`Mul` | 0 | 低 |
| B3 | `tauS` 乘 | `:4028` `Muls` | `Gather`+`Mul` | 0 | 零 |
| B4 | `cfS` 加 | `:4029` `Axpy` | `Gather`+`MulAddDst` | 0 | 低 |
| I1 | `tLane` 缓冲 | 无 | 1 × `InitBuffer` + 传参 | 0 | 低（UB 预算） |
| I2 | 零表 + 常量 | 无 | 每矩阵 2 条 `Duplicate` | 0 | 零 |
| I3 | `dS/eS/tS` UB 化 | `:3867` GPR 数组 | §2.9 | 把每步 3 读 1 写压成每矩阵 1 对 | 低 |

---

## §3 逐位等价性分析（唯一的中高风险 R1）

### 3.1 判决：**②（差 ≤1 ulp）**，而且其中有一半**连理论逐位等价都不可达**

拆成三类看，结论不同：

**(a) 纯搬运站点 —— 判定 ①，逐位等价，可放心。**
`dk`（§2.1）、`x0`（§2.2，零指令）、`lead` 的写回（§2.6）、四个广播点 B1~B3（§2.10）、`cfS`/`tauS` 的取负。
依据：`fl(x * 1.0f) == x` 对全部有限值成立（IEEE-754 乘 1.0 是恒等），取负是纯符号位翻转。**这些站点不带任何数值风险，占总编辑量的 2/3。**

**(b) 多项式站点 —— 判定 ②，且「理论逐位等价」在这个工具链上不可达。**
`tn = x0*x0 + xn*xn`（§2.4）、`cf = -0.5f*tauU*tauU*r0`（§2.8）、`beta = -sg*tn`。
- `cf` 是**例外**：它严格逐位等价，证明见 §2.8（2 的幂交换律）。所以 `cf` 归 ①。
- `tn` 不保证：标量端 `x0*x0 + xn*xn` 是**一条 C++ 表达式**，`-O2` 下编译器**可以**把它收缩成 `fma(x0, x0, fl(xn*xn))`（一次舍入），而矢量端是 `Mul`+`Mul`+`Add`（两次舍入）。两者差 ≤1 ulp。
  ⚠ **这一条与硬件无关**：即使真机 `vsqrt` 与标量 `sqrt` 完全同值，`tn` 也可能差 1 ulp。**所以「逐位等价」不能作为设计目标，只能作为「尽量对齐」的目标。**
  想把它变成 ①：用 `-ffp-contract=off` 编译并不能保证 —— 那是编译器开关，属于「改编译选项」，本项目历史上只改 `constexpr` 就踩过两次坑（任务书原话），动编译选项风险更大。**结论：接受 ②，交给 §3.5 的数值 gate。**

**(c) 超越函数站点 —— 判定 ②，且**无法**在本地证伪。**
`xn`（`Sqrt` + `Div`）、`tauU`（`Div`）。官方对这些矢量指令**没有任何逐位 / ULP 承诺** `[查不到]`（§3.3）。

**综合判决：②。** 落地含义（这三句话就是给下游的行动指令）：
1. **不要**把「bit-compare 全等」当放行条件 —— 它不可能全等，会卡死一个本来正确的改动。
2. **要**把 bit-compare 当「结构性 bug 探测器」用（§3.2），它对这个用途 100% 有效。
3. 真正的放行条件是 §3.5 的 `pr_raw = 1.000000`。

### 3.2 ⚠⚠ **PB §5.2 的 hostsim 逐位比对方案对 R1 是空的**（本轮最重要的纠错）

PB §5.2 计划：「在 var_base 上建基线位图 → 打补丁 → 导出 → `hs571y.py:240 bits_equal` 逐位比对 → 逐位相同 ⇒ 通过」。**这条路在本仓库必然报告「相同」，因此不含任何关于真机的信息。** 原因是替身的实现方式：

```cpp
tools/hostsim/kernel_operator.h:527-531
   static inline void Div(dst, a, b, count) {
       for (i..) HsRaw(dst)[i] = HsRaw(a)[i] / HsRaw(b)[i];     // ← 就是标量除法
   }
tools/hostsim/kernel_operator.h:1147-1149
   static inline float HsSqrtF(float x) { return std::sqrt(x); }   // ← 就是 std::sqrt
tools/hostsim/kernel_operator.h:1158-1165
   static inline void Sqrt(dst, src, count) { ... d[i] = HsSqrtF(s[i]); }
```
⇒ 在 x86 上，矢量 `Div` **就是** `a/b`，矢量 `Sqrt` **就是** `std::sqrt`。**与标量逐位相同是恒等式，不是测量。** 替身作者自己也知道这件事，写在第 `:1144-1146` 行：
> 「精度说明：Sqrt/Abs 与 x86 标量同指令，逐 bit 一致；Reciprocal 真机是 vrec，官方标称最大误差 1ulp（且默认 `--cce-ftz=true` 会把 Subnormal 结果清 0），这里用 `1/x` 精确除法 ⇒ **只在 subnormal/最后 1ulp 上可能与真机不同**。」

**⇒ 修正后的验证方案（替换 PB §5.2）**

| 步 | 做什么 | 能证明什么 | 不能证明什么 |
|---|---|---|---|
| 0 | 在 `work/w646/pkgB1`（md5 `b86cd8eb…`）上建基线位图：8×2×10 seed 的 `W`/`V` 原始二进制 | — | — |
| 1 | 打 §5.1 阶段 A 补丁，同样导出 | — | — |
| 2 | `bits_equal` 逐位比对 | **「我没写错公式 / 没搞错元素下标 / 没踩别名」**（结构性 gate） | **真机 `vdiv`/`vsqrt` 的精度** |
| 3 | 若步 2 **不等** | **立刻停手** —— 说明是结构性 bug，不是硬件近似。阶段 A 按 §2.8 的证明**必须**逐位相等（`cf` 是 ① 类）；不等就是代码写错了 | — |
| 4 | 若步 2 相等 | 继续 §3.5；**不能**据此把 R1 降级 | — |

**这个修正让 hostsim 仍然有用，但用途完全变了**：它从「R1 的判决者」降级为「我的实现 bug 的探测器」。**这是本轮对 PB 最重要的单点修正。**

### 3.3 官方文档检索结果：`[查不到]`

按任务书要求查了这些路径（`[查不到]` = 没有找到任何可引用的精度/ULP 原文）：

| 检索对象 | 结果 |
|---|---|
| `AscendC::Sqrt` / `Div` 的**精度或 ULP 承诺** | `[查不到]`。`asc.gitcode.com`、`hiascend.com` 的 API 页只有签名与「按元素开方/求商」的语义描述，**无精度条款** |
| `Sqrt` 对**非正数**输入的行为 | `[查不到]` 原文。任务书提到的「如果 `src` 为非正数，可能产生未知结果」这句**本轮未能在官方页面定位到原文**（`asc.gitcode.com`、`raw.gitcode.com`、`raw.githubusercontent.com/ckorikov/asc-devkit`、`hiascend.com` 的 API 页均未取到该句）。**不作为已证事实使用**，只作为「必须自证」的理由之一 |
| `Div` 是否走 Newton 迭代、最大误差 | `[查不到]` |
| `--cce-ftz` 默认值 | 间接证据 `[实测]`：替身 `kernel_operator.h:1145` 的注释写「默认 `--cce-ftz=true` 会把 Subnormal 结果清 0」。**这是本仓库作者的记录，不是官方文档原文** ⇒ 归 `[推导]` |

**⇒ 下游必须知道**：R1 不可能靠查文档关闭。只能靠（i）§3.2 的结构 gate +（ii）§3.5 的数值 gate +（iii）§6 的回滚。

### 3.4 `xn == 0` 早退分支怎么办：**保留兜底，抬到整条扫程**

三种可能的设计与裁定：

| 方案 | 做法 | 裁定 |
|---|---|---|
| **在步内保留判定** | 每步 `GetValue(Lane[sXn])` 判 0 | **否**。每步多 1 对同步，等于白做 —— 而且它恰好把 `:3907` 那个 `V_S` 请回来 |
| **删掉兜底** | 承认 `xn==0` 不发生 | **否**。`[实测]` 只说「四种形状十组 seed 上没发生」，**不是证明**。而且删掉后 `x==0 → y=0 → x/y=0/0=NaN → xn=NaN → 整条链 NaN`，从「有明确退化语义」变成「未定义」 |
| **✅ 抬到整条扫程** | 扫程全矢量跑完；扫程后 1 次读回时检查全部 `sXnS[0..n-3]`；若有 0 则重新 `M1DS0FillUb` + 跑旧的标量扫程 | **采纳**（§2.9 已给代码）。零同步代价、零数值风险、语义与现状严格一致 |

**顺带解决另一个守卫**：`SqrtScalar:42` 的 `if (x <= 0.0f) return 0.0f;` 在矢量化后被去掉。它只在 `R0[0] <= 0` 时起作用，而 `R0[0] = Σ row_k[j]²`（`:3904-3906`），`R0 <= 0 ⟺ row_k 前缀全零 ⟹ xn == 0` ⟹ **已被同一个整扫程兜底覆盖**。所以守卫不需要单独保留 —— 但**这个蕴含关系必须写进代码注释**，否则下一个维护者会以为是漏了。

### 3.5 数值 gate（R1 的唯一实质验收）

| gate | 内容 | 门槛 |
|---|---|---|
| **G1** | 判据④ 逐元素 `V` 比对，`cluster` 族（内间距 `2.5e-4`），10 seed × `uplo∈{0,1}` × 4 形状 | **`= 1.000000`**（PB §5.1 已确立，不可替代） |
| **G2** | `lam_err` **不得比基线放大** | 借鉴 `b2r13` 反例：`3.06e-07 → 2.45e-06` 就整列出局（PB §5.1 第 3 条）。⇒ **门槛：`lam_err` 放大 ≤ 2×** |
| **G3** | 同步对数达到预注册值 | 阶段 A：`34/32/107/135`；B：`6/6/11/11` |
| G4（可选） | 随机族 `atol=1e-4` 全过 | 只作回归，无鉴别力（PB §5.1 第 3 条） |

**G1/G2 必须上板才可判 —— hostsim 做不到**（§3.2：替身把 R1 抹平了）。若禁止提交，**R1 在本轮不可关闭**，这就是 §8 第 1 条的残余风险。

### 3.6 R1 的「累积」评估：**不累积，只是一次性注入**

容易误判成「每步 1 ulp × 62 步 = 62 ulp 爆掉」。**不是。** 理由：
- 每个站点的扰动只进入**当步**的 `lead`/`tauU`/`cf`，而这三个量只影响**当步**对第 k+1 行的一次秩-1 修正。修正完就没了，不会传到第 k+1 步的 `tauU` 里（那个 `tauU` 是**重新算的**，输入是新的第 k+1 行）。
- 所以正确图景是：三对角化的结果 = 精确结果 + 每步一次相对 `~2^-24` 的注入。注入在相似变换下传播，最终矩阵元素的相对偏差量级 `~sqrt(n) × 2^-24`，`n=64` 时 `≈ 8 × 6e-8 = 5e-7`。**与当前代码自身的舍入误差同量级**，不是 62 倍放大。
- **但**：这个量级的扰动足以翻转「近简并对」的旋转方向，而 V 的逐列判据对此最敏感（PB 引 `W571y_B2R13_WA_ROOTCAUSE.md:188`：λ 达标 ≠ V 达标）。**⇒ 风险的真实所在是「离散的决策翻转」而不是「连续误差累积」。** 这也意味着 G1 十 seed 判据是**必须**的，因为那种翻转只在特定数据上出现。

---

## §4 `1` 元素张量的 UB 布局方案

### 4.1 这些标量现在住哪儿

| 标量 | 现状位置 | 生命周期 |
|---|---|---|
| `dk/x0/xn/tn/sg/beta/lead/tauU/cf` | **GPR（标量寄存器）**，函数内 `const float` 局部量；`-O2` 可能把部分留在栈上 | 单步 |
| `dS/eS/tS` | **栈上的 `float[64]`**（`:3867`），每个标量元素由 `:3912/:3920/:3921` 逐点写 | 跨步，扫程后才被读 |
| `R0` | UB，`Sm[R0]`，`pad` 个 float（`:3840`），**被 `:3906` 与 `:4021` 共用** | 半字步 |

**关键事实**：`x0` 与 `lead`（写回后）**本来就在 UB 里**，`R0` 也在 UB 里。所以「1 元素张量」不是一个新概念，只是**承认它们已经在那儿了**。真正需要新增 UB 的只有 `xn/tn/sg/beta/tauU/cf` 与三个标量数组。

### 4.2 布局：新增一个独立 `TBuf`，不动 `Sm` 的偏移算术

**方案：新增 `TBuf<TPosition::VECCALC> tLane`，1 408 float = 5 632 B；槽位表见 §2 开头的「通用约定」。**

**为什么用独立 TBuf 而不是塞进 `Sm`**（这是一个有意的保守选择）：
- `Sm` 的每个槽位都是靠 `TAB/PAY/RB8/RBP/RBV/RBD/RBC/RBR/S6B/TVP`（`:3835-3861`）一串**手算偏移**定位的，末尾正好抵住 `M1DALineFloats(n)`。往中间插一刀就是改 `M1DALineRbM`（`:3067`）的 `base` 与 `M1DALineFloats`（`:3090`），**这两个都是 `constexpr` 期的预算函数**，而任务书明确说「项目历史上 `constexpr` 改动已两次踩坑」。
- 独立 `TBuf` 只需要在 `:6215` 的声明列表加一个名字、在 `:6225` 后加一行 `InitBuffer`、在 `:6276` 的调用实参里加一个、在 `M1DALineSolve` 签名（`:3818-3822`）加一个形参。**四处，全是加法，不改任何偏移算术。**
- 代价是同样的 UB，但**风险面小一个数量级**。

### 4.3 广播 `Mul` 到底怎么写（三种写法，推荐第一种）

**写法 ①（推荐）：`Gather` 全宽广播 + 普通 `Mul`。最简单、最不容易错。**
```cpp
// 每矩阵一次（不是每步）：
AscendC::Duplicate(LaneU[sZT], static_cast<uint32_t>(0), static_cast<uint32_t>(np));
// 每步（把 1 个 lane 摊成 np 个 lane）：
AscendC::Gather(Lane[sBC], Lane[sLead], LaneU[sZT], 0u, np);   // sBC[0..np-1] 全是 lead
AscendC::Mul   (Sm[P0 + 3 * pad], Sm[tA + (k + 1) * pad], Lane[sBC], np);
```
依据：`Gather(dst, src, srcOffset, srcBaseAddr, count)` 的语义是 `dst[i] = src[(srcBaseAddr + srcOffset[i]) / sizeof(T)]`（替身 `kernel_operator.h:1481`，并有 `:1482-1483` 的官方示例核对：`srcOffset` 单位是**字节**）。`srcOffset` 全 `0` ⇒ `dst[i] = src[0]`，全宽广播。
**为什么推荐它**：一条 `Gather` 就得到 `np` 个 lane，后续 `Mul` 是**最普通的无 repeat 参数形式**，不涉及任何 `BlkStride`/`RepStride` 的语义推理。`np ∈ {16, 56, 64}` 三种都覆盖。

**写法 ②（零拷贝，抄盘内现成模式）：8 lane 广播块 + `src1BlkStride = 0` 的高维切分形式。**
盘内 `:3973-3979` 就是这个模式（**已 12/12 Pass** `[实测]`）：
```cpp
AscendC::BinaryRepeatParams rc;
rc.dstBlkStride  = 1;
rc.src0BlkStride = 1;
rc.src1BlkStride = 0;                                  // ← 同一次迭代内 8 个 block 都读 block 0
rc.dstRepStride  = static_cast<uint8_t>(pad / 8);
rc.src0RepStride = static_cast<uint8_t>(pad / 8);
rc.src1RepStride = 1;
```
它的**前提**是 `src1` 的每个 8-float block 必须**内部同值**（因为 `BlkStride` 只控制 block 之间，不控制 block 内部）。所以要先造出一个「8 lane 全同值」的块：
```cpp
AscendC::Gather(Lane[sBC], Lane[sLead], LaneU[sZT], 0u, 8u);   // 只需 8 个 lane
AscendC::Mul(Sm[dst], Sm[src], Lane[sBC], np, /*repeatTimes=*/1, rc);
```
**代价**：需要理解 `BlkStride` 是「block 之间」而 block 内部先要对齐 —— 这正是最容易写错的地方。**第一版不用它。**
（`M1DRowUpd` 的 `:3259-3266` 是更完整的版本：`src1BlkStride=0` + `src0RepStride=0` + `src1RepStride=1`，配 `Gather(..., SmU[tCoef8], 0u, mc*8)` 的每行一个 8-lane 系数块。**如果要写 B2 这种「每行一个系数」的多行版本，照抄这一段。**）

**写法 ③（`Brcb`，不推荐）**：`Brcb(dst, src0, repeatTime, BrcbRepeatParams)` 的语义是「把一个元素填满一个 32B DataBlock」（替身 `kernel_operator.h:1437-1443` 给了官方真值伪代码），用 `Brcb(Lane[sBC], Lane[sLead], 1, {1, 8})` 也能拿到 8 个同值 lane。
**不推荐的原因**：替身 `:1451-1453` 明写「`src0` 与 `dst` 不可同址（真机 assert）」，且 `dstRepStride` 单位是 DataBlock，参数语义与 `Gather` 不同；盘内**没有一处**用过 `Brcb`（我 grep 过 `linalg_eigh.cpp`，0 命中），属于「未在本工程验证过的指令」。§4.7 的引入原则不允许第一版用它。

### 4.4 UB 预算核算（**必须逐项算，不能估**）

**已知常数**（`[实测]` 代码）
```
EIGH_UB_USABLE = 188416 B          // op_kernel/linalg_eigh_tiling.h:25  constexpr int32_t
= 47104 float
qbFloats(aLine) = 8 float = 32 B   // :6149  (smUb || n2Ub || aLine) ? 8 : ...
```

**n=64 的现状占用**（按 `:6138-6171` 逐项算，`[推导]`）
```
aUbFloats   = 8
qUbFloats   = n*n            = 4096
n           = 64
m1Floats    = 8              (:6138, aLine ⇒ 8)
qbFloats    = 8              (:6149, aLine ⇒ 8)   ← 任务书说的 32 B
szFloats    = 3n             = 192
svFloats    = ((64+7)/8)*8   = 64                 (kBW = min(64, kBackW=128) = 64)
secFloats   = 8              (:6167, n<128)
smFloats    = M1DALineFloats(64) = 39880 float = 159520 B
iFloats     = 6*(64+8)       = 432
──────────── 合计 = 179 040 B / 188 416 B  ⇒  **余量 9 376 B**
```

**新增 `tLane` = 1 408 float = 5 632 B**
```
179 040 + 5 632 = 184 672 B ≤ 188 416 B   ⇒  余量剩 3 744 B   ✅ 通过 :6171 的闸门
```

**⚠ 这是本方案最紧的一处预算**：`n=64` 只剩 9 376 B，我们吃掉 5 632 B（60%）。**三条降级路径**（按优先级）：
1. 把 `sX0S`/`sXnS`（各 64 float = 512 B）从 `tLane` 挪走 —— 它们只被兜底判定用，可以塞进 `Sm` 里 `TAB` 之后的 `M1DALineInvitFloats` 尾部空闲区（`Invit` 在扫程**之后**才用，扫程期间是空的）。省 1 024 B。
2. 复用槽位（`sY/sQ/sScr/sDen` 四条可以并成两条，因为它们的活跃区间不重叠）：省 512 B。
3. 把 `dS/eS/tS` 的 UB 副本从 64 长缩到 `n-2` 长（实际只需 `n-2`）：`n=64` 时省 6 float，聊胜于无。

**mr 不受影响（这一点必须核对，否则会静默变慢）**：`M1DALineRbM`（`:3067`）的 `room` 公式只用 `ubf - base - 5376 - vst`，**不含 `tLane`**。因为 `tLane` 是独立 `TBuf`，不进 `base`。所以
```
n=64: room = floor((47104 - 27144 - 5376 - 64) / (4*64+8)) = floor(14520/264) = 55 → m=52 → (52/16)*16 = 48   ⇒ mr = 48（不变）
n=50: mr = 48（不变）      n=16/15: room 极大，mr = 16（不变）
```
**这是「用独立 TBuf」的第二个好处**：`mr` 完全不受影响，不会出现「加了 5 KB，mr 从 48 掉到 32，性能反而退」这种事故。
（若改用「塞进 `Sm`」的方案，`tLane` 的 1 408 float 会进 `base`，`room = floor((47104-27144-1408-5376-64)/264) = floor(13112/264) = 49 → m=48 → mr=48`。**也还安全**，但只剩 1 步余量。）

### 4.5 ⚠ 为什么每个 1 元素张量都按 64 float（256 B）分配

看起来浪费（1 个有用的元素旁边 63 个垃圾），但这是**必须**的：
- 矢量指令的执行粒度是 **repeat = 8 个 DataBlock = 64 个 float**（fp32）。`AscendC::Sqrt(dst, src, 1)` / `Mul(..., 1u)` 在 `count < 64` 时靠 **mask** 限制写回，**但源读的地址区间在某些实现上仍按整 repeat 下发布**。
- 若槽位只给 8 float，`Sqrt(Lane[sX], Sm[R0], 1u)` 的源 `Sm[R0]` 后面紧跟 `Sm[P0]` —— mask 正确时不写坏，但这是「依赖 mask 实现正确」的假设。**给足 256 B，这个假设就不需要了。**
- 代价：14 个槽 × 64 float = 896 float = 3 584 B。**换掉一个「依赖实现细节」的假设，值。**
- 额外好处：这些槽可以直接当 8-lane / 64-lane 广播源用（§4.3 写法②），不需要另建缓冲。

### 4.6 单位陷阱清单（项目血泪 + 本方案新增）

| API / 字段 | 单位 | 出处 / 核对方式 | 本方案会不会踩 |
|---|---|---|---|
| `DataCopyParams.blockLen` / `srcGap` / `dstGap` | **DataBlock = 32 B** | 官方结构体 | 不碰（本方案不用 `DataCopyParams`），但下游若为 `dS` 读回走 GM 就会踩 |
| `DataCopyExtParams.blockLen` | **BYTES** | 盘内 `:3109` `(1, static_cast<uint32_t>(n * 4), 0, 0, 0)` —— `n*4` 明确是字节 | 不碰 |
| `srcStride`（GM 侧） | **BYTES** | 同上 | 不碰 |
| `dstStride` | **DataBlock** | 同上（同一结构体里两种单位，**这是最阴的**） | 不碰 |
| `Gather.srcOffset` / `srcBaseAddr` | **BYTES** | 替身 `:1482-1483` 给了官方示例（half 张量 128 元素、首元素 254 ⇒ 输出 127 = 254/2） | ✅ **用（§4.3 写法①）** —— 全 0 的字节偏移，绕开这个坑 |
| `BinaryRepeatParams.*BlkStride` / `*RepStride` | **DataBlock = 32 B** | 替身 `:582-584`「单位都是 DataBlock」 | ✅ 若用写法②会踩；写法①不用 |
| **`Gather` 的 `count` 是元素数，不是字节** | 元素 | 替身 `:1481` `dst[i]`，`i < count` | ✅ 写 `np` |
| **`Duplicate` / `Muls` 的标量操作数来自 GPR ⇒ 必须 `S_V`** | — | 盘内 `:3925-3926` 就是为 `:3929` 的 `Muls(...,lead,...)` 服务的 `[实测]` | ⚠ **会**：§2.8 的 `Duplicate(Lane[sTau], tauU, 1u)` **必须**放在 `:3926` 之后、`:3929` 之前。放错位置 = 读到上一轮的 `tauU`，**静默错** |
| **`Muls` 的标量乘 1.0f ≠ 「位拷贝」在 NaN 上的语义** | — | IEEE：`NaN * 1.0f` 仍是 NaN 但 payload 可能 quiet 化 | ⚠ 本方案的输入都是范数/平方和，非 NaN；但 `§2.9` 的兜底判定正是为了拦住 NaN 源头 |
| **`ReduceSum` 的 workspace 必须 ≥ 输入长度** | 元素 | 盘内 `:3906` 用 `Sm[P3]`（`pad` 长），`:4021` 用 `Sm[P1]` | ✅ 复用现成的 `P3`/`P1`，不新增 |

### 4.7 引入原则（给下游的硬约束）

1. **只用盘内已经出现过的 AscendC 原语**：`Mul` / `Muls` / `Add` / `Sub` / `Div`（`:3454`）/ `Sqrt`（`:3479`）/ `Duplicate` / `Gather`（`:3938`）/ `MulAddDst`（`:3948`）/ `Compares` / `Select`。**唯一的新原语是 `Compares` + `Select`**（§2.5），盘内 `linalg_eigh.cpp` 未用过 `Select`（我 grep 过：0 命中），但替身 `:1091/:1114` 已实现且有官方参考行号 `:1088-1089`。**⇒ 它必须在阶段 A 的 hostsim 结构 gate 里单独确认能编过、能跑对。**
2. **不用 `Brcb`**（盘内 0 次使用，语义易错，§4.3 写法③）。
3. **不改任何 `constexpr`**（`k621Lead`/`k621Norm`/`k621Rep`/`kSmallALineMaxN`/`EIGH_UB_USABLE` 一律不动）。
4. **不新增 `DataCopy`/`DataCopyPad`**（本方案全在 UB 内，不碰 GM，也就绕开了 §4.6 最阴的三个坑）。

---

## §5 分阶段实施规格（A / B / C）

**三阶段的划分依据是「结构可拆性」（§1.3），不是「同步对数量」。** 每个阶段都是**可独立上板验证的真实改动**，不是探针。

### 5.0 三阶段总览

| 阶段 | 改什么 | 动到的行 | 改后同步对 `n=15/16/50/64` | 相对上一阶段 Δ对 | 数值风险 | 上板可测什么 |
|---|---|---|---|---|---|---|
| **A** | `cf` 站点（SYNC-3）+ `tLane` 基础设施 | `:4022-4029`、`:3926` 后插 2 行、`:6215/:6225/:6234/:6276`、`M1DALineSolve` 签名 | **32 / 34 / 107 / 135** | `−13 / −14 / −48 / −62` | **零（严格逐位，§2.8）** | **一对同步指令的真实单价**（PB §7 未证明项 #1） |
| **B** | `x0/xn/tn/sg/beta/lead/tauU`（SYNC-1 + SYNC-2）+ `dS/eS/tS` UB 化 + 兜底 | `:3907-3921`、`:3924-3926`、`:3929`、`:3965`、`:4035` 后插 | **6 / 6 / 11 / 11** | `−26 / −28 / −96 / −124` | **中（R1）** | 主收益；G1/G2 的真实考验 |
| **C** | 收尾对 + 把 `n=50/64` 的 11 压到 ≤10 | 见 §5.3 | **≤6 / ≤6 / ≤10 / ≤10** | `−0 / −0 / −1 / −1` | 低 | 只补 gate，收益小 |

---

### 5.1 阶段 A —— `cf` 站点矢量化（**零数值风险**）

**目标**：拆掉 SYNC-3，把 `n=16` 从 `48` 打到 `34`。
**为什么这是阶段 A**：§2.8 已严格证明 `cf` 的矢量链与标量链**逐位相同**（2 的幂交换律）。所以阶段 A **不需要 G1/G2 就能放行**，可以直接上板测 `t`，把 PB 里唯一"完全没数"的量（同步对单价）量出来。

**改动清单（逐行）**

| # | 位置 | 动作 |
|---|---|---|
| A-1 | `:6215` | `TBuf<...> tA, tQ, ..., tSm;` → 追加 `, tLane` |
| A-2 | `:6225` 后 | 插入 `pipe.InitBuffer(tLane, laneFloats * sizeof(float));`（`laneFloats` 定义见 §4.2，常量） |
| A-3 | `:6234` 后 | 插入 `LocalTensor<float> Lane = tLane.Get<float>();` 与 `LocalTensor<uint32_t> LaneU = tLane.Get<uint32_t>();` |
| A-4 | `M1DALineSolve` 签名（`:3818-3822`） | 追加形参 `LocalTensor<float>& Lane, LocalTensor<uint32_t>& LaneU` |
| A-5 | `:6276`（调用点） | 实参追加 `Lane, LaneU` |
| A-6 | `:6171` 的预算 if | `+ laneFloats` 进求和式 |
| A-7 | `:3894-3901` 之后（`for` 之前） | 插入每矩阵初始化：`Duplicate(Lane[sOne],1.0f,64u)`、`Duplicate(LaneU[sZT],0u,np)` |
| A-8 | `:3926` 之后 | 插入 `Duplicate(Lane[sTau], tauU, 1u);` 与 `Muls(Lane[sTauS], Lane[sTau], -1.0f, 1u);` |
| A-9 | `:4022-4023` | **整对删除** |
| A-10 | `:4024` | 换成 3 行（`Mul` / `Muls -0.5f` / `Mul`）+ 1 行 `Muls -1.0f`（见 §2.8） |
| A-11 | `:4026-4027` | **删除**（`tauS`/`cfS` 已在 UB） |
| A-12 | `:4028` | `Gather` + `Mul`（B3） |
| A-13 | `:4029` | `Gather` + `MulAddDst`（B4） |

**预期同步对数**（`[推导]`，减去 `n−2` 对）：`n=15: 45−13=32`；`n=16: 48−14=34`；`n=50: 155−48=107`；`n=64: 197−62=135`

**预期 `t` 变化**（`[模型]`，`ΔD = 0.196 × Δ对 × eff`）

| 格 | 形状 | `t` | `tbest` | Δ对 | `t'`（eff=1） | `r: 1.682→1.593` 等 | 单格分 | Δ总分/12 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| i1 | 16 | 51.87 | 30.83 | 14 | 49.13 | 1.682 → 1.593 | 43.80 → 46.53 | **+0.227** |
| i7 | 16 | 53.13 | 30.71 | 14 | 50.39 | 1.730 → 1.641 | 42.52 → 45.02 | **+0.208** |
| i4 | 15 | 49.71 | 29.70 | 13 | 47.16 | 1.674 → 1.588 | 44.05 → 46.72 | **+0.222** |
| i10 | 15 | 48.77 | 29.74 | 13 | 46.22 | 1.640 → 1.554 | 45.05 → 47.90 | **+0.238** |
| i5 | 50 | 153.78 | 108.08 | 48 | 144.37 | 1.423 → 1.336 | 53.48 → 58.34 | **+0.405** |
| i11 | 50 | 153.33 | 108.30 | 48 | 143.92 | 1.416 → 1.329 | 53.84 → 58.78 | **+0.412** |
| i2 | 64 | 185.56 | 145.95 | 62 | 173.41 | 1.271 → 1.188 | 62.81 → 70.17 | **+0.613** |
| i8 | 64 | 199.17 | 141.95 | 62 | 187.02 | 1.403 → 1.317 | 54.49 → 59.52 | **+0.420** |
| | | | | | | | **八小格合计** | **+2.75** |

兑现率敏感性：`+2.75`（eff=1.0）／`+2.15`（eff=0.8）／`+1.57`（eff=0.6）。

**验证方法（阶段 A 专属，因为它能给出一个 PB 里没有的数）**
1. **hostsim 结构 gate（必须逐位相等）**：按 §3.2 建基线位图 → 打补丁 → `bits_equal`。**阶段 A 的 8 个 `W`/`V` 位图必须全部逐位相同**（`cf` 属 ① 类）。若不等 ⇒ 是代码 bug（别名、下标、`sBC` 复用），**不是硬件近似**，立刻修。
2. **同步计数 gate**：`sh/kernel_operator.h` 的 `SetFlag` 计数器读 `V_S+S_V` = `32/34/107/135`。
3. **上板 A/B（这是阶段 A 真正的产出）**：
   ```
   Δt(n=16) / 14 对 = 一对同步指令的榜面单价
   ```
   预期落在 `0.067~0.196` 单位/对（PB §1.4 的物理包络）。**实测值直接校准 PB 的整条收益链**：若实测 `0.196`，A+B 的乐观情形成立；若实测 `0.067`，A+B 只剩悲观 `+5.48`，**必须与 `blockDim` 合并才够缺口**。**这一个数就能把 PB 的 ±5 分不确定区间砍到 ±1 分。**
4. **判据④** 顺带跑（虽然理论上必然过），确认没有意外。

**风险**：A-11 删 `:4026-4027` 时容易忘记 `tauS` 还有第二个去向。**核对：`tauS` 只在 `:4028` 出现一次**（我 grep 过），`cfS` 只在 `:4029` 出现一次。**删了安全。** 但 `tauU` 有第二去向 `tS[k]`（`:3921`）—— 阶段 A 不动它（仍写标量数组）。

---

### 5.2 阶段 B —— 闭环主干（**主收益，唯一承担 R1**）

**目标**：拆掉 SYNC-1 + SYNC-2，把 `n=16` 从 `34` 打到 `6`。
**风险**：**这里是 R1 唯一的落地处**（矢量 `Sqrt`/`Div` 进入 `tn`/`xn`/`tauU`）。

**改动清单（逐行）**

| # | 位置 | 动作 |
|---|---|---|
| B-1 | `:3907-3908` | **整对删除** |
| B-2 | `:3909`+`:3912` | 换成 `Muls(Lane[sDS+k], Sm[tA+k*pad+k], 1.0f, 1u);`（§2.1） |
| B-3 | `:3910` | 删除，改用 `LocalTensor<float> x0v = Sm[tA + k*pad + k + 1];` |
| B-4 | `:3911` | 换成 4 行（§2.3） |
| B-5 | `:3913` | **删除**（兜底抬到 §2.9 的整扫程） |
| B-6 | `:3914` | 换成 `Compares` + `Select`（§2.5） |
| B-7 | `:3915` | 换成 7 行（§2.4） |
| B-8 | `:3916` | 换成 2 行（§2.5） |
| B-9 | `:3917` | 换成 `Sub`（§2.6） |
| B-10 | `:3919` | 换成 2 行 + 1 行存 `tS`（§2.7） |
| B-11 | `:3920-3921` | 换成 `Muls(Lane[sES+k], Lane[sBeta], 1.0f, 1u)` 与 `Muls(Lane[sTS+k], Lane[sTau], 1.0f, 1u)`（`tS` 那行若 B-10 已做则删） |
| B-12 | `:3924` | 换成 `Muls(Sm[tA+k*pad+k+1], Lane[sLead], 1.0f, 1u)`（§2.6） |
| B-13 | `:3925-3926` | **整对删除** |
| B-14 | `:3929` | 换成 `Gather` + `Mul`（B1，n≤16 分支） |
| B-15 | `:3965` | 换成 `Gather` + `Mul`（B2，else 分支） |
| B-16 | `:3912`/`:3920`（写 `sX0S`/`sXnS`） | 追加 `Muls(Lane[sX0S+k], x0v, 1.0f, 1u)` 与 `Muls(Lane[sXnS+k], Lane[sXn], 1.0f, 1u)` |
| B-17 | `:4035` 的 `}` 之后 | 插入 §2.9 的「一次读回 + 兜底判定」 |
| B-18 | 旧 `:3902-4034` | **原样搬进 `M1DALineSweepScalarLegacy(...)`**，供兜底重跑（B-17 调用） |

**预期同步对数**：`n=15: 6`；`n=16: 6`；`n=50: 11`；`n=64: 11`
（= PB §1.1 主表的「其它 V_S / 其它 S_V」：`n=15: 2+4`、`n=16: 2+4`、`n=50: 4+7`、`n=64: 4+7`。**扫程内 42/144/186 对全部消失。**）

**预期 `t` 变化（累计 A+B）**

| 格 | 形状 | Δ对 | `t'`（eff=1） | `r: →` | 单格分 | Δ/12 |
|---|---|---:|---:|---|---:|---:|
| i1 | 16 | 42 | 43.64 | 1.415 | 43.80 → 53.85 | **+0.837** |
| i7 | 16 | 42 | 44.90 | 1.462 | 42.52 → 51.63 | **+0.759** |
| i4 | 15 | 39 | 42.07 | 1.416 | 44.05 → 53.81 | **+0.813** |
| i10 | 15 | 39 | 41.13 | 1.383 | 45.05 → 55.57 | **+0.877** |
| i5 | 50 | 144 | 125.56 | 1.162 | 53.48 → 73.01 | **+1.627** |
| i11 | 50 | 144 | 125.11 | 1.155 | 53.84 → 73.76 | **+1.660** |
| i2 | 64 | 186 | 149.10 | 1.022 | 62.81 → 94.99 | **+2.682** |
| i8 | 64 | 186 | 162.71 | 1.146 | 54.49 → 74.81 | **+1.693** |
| | | | | | **合计** | **+10.95** |

兑现率敏感性：`+10.95`（1.0）／**`+7.96`（0.8）**／`+5.48`（0.6）。
**⇒ 中性（eff=0.8）`+7.96` 已经越过缺口 `+7.00`，不需要 C 阶段。** 这与 PB §6.1 的中性 `+4.85` 不同——因为 PB 按「省 80% 对」估，而本文件按**逐行数出来的真实对数**（扫程 42/144/186 对全部消失）估。**本文件的 Δ对 是 `[实测]` 支撑的，PB 的 80% 是估计。**

**验证方法**
1. **hostsim 结构 gate**：`bits_equal` **可能不再全等**（§3.1(b) 的 FMA 收缩 + §3.2 的替身不建模真机）。**判据改为：若不等，差异必须能归因到「`tn` 的 1 ulp」或「`cf` 之外的多项式站点」**，不能出现「整行错位」「NaN」「量级差 1e3」这类结构性征兆。**结构性征兆 = 立刻停手。**
2. **同步计数 gate**：`6 / 6 / 11 / 11`。**达不到就说明有一处标量回读漏在循环里**（PB §5.3 的判断依据），这是零成本前置 gate。
3. **G1 + G2（必须上板）**：§3.5。**这是 R1 的唯一实质验收。**
4. **`n=64` 必须单独确认**（§7）。

---

### 5.3 阶段 C —— 收尾对与 gate 补齐（**可选，收益小**）

**为什么要它**：阶段 B 结束时 `n=50/64` 各 `11` 对，**超 gate（≤10）1 对**。不改就是 gate 不通过。

**优先级列表（从最容易吃的开始，按「改动行数 ÷ 消掉的对数」排序）**

| 优先级 | 目标 | 现在 | 改法 | 消掉 | 风险 |
|---|---|---|---|---|---|
| **C-1** | `M1DRowBatchInit` 的 `S_V`（`:3211-3212`） | 被 `:3184-3186` 的 `span` 次 `SmU.SetValue` 逼出来 | 换成 `AscendC::ArithProgression(SmU[tRep], (uint32_t)0, (uint32_t)4, (int32_t)span);` —— 替身 `kernel_operator.h:548` 已实现，语义 `dst[i]=first+i*diff`，且 `:552` 明写是 `static_cast<T>(firstValue + diffValue*i)`，与 `4*q` **逐位相同**（整数） | **1 对** | 低（整数运算，无精度问题）；⚠ `ArithProgression` 盘内 `linalg_eigh.cpp` **0 次使用**（`[实测]` grep），属新原语，但替身已有且是纯整数 |
| **C-2** | `dS/eS/tS` 的读回 | §2.9 的 1 对 | 无法再省（下限就是 1 对） | 0 | — |
| C-3 | `M1DS0FillUb` 的 `V_S`（`:3156-3157`） | 后面有标量读 | 需要改造 `:3159` 之后的消费者，**未勘** | 1~2 | 中（未勘，不建议阶段 C 做） |
| C-4 | `M1DSmallQL` 的 `V_S`/`S_V`（`:3300-3301`、`:3303-3304`） | 仅 n≤16 调用 | 但要先拆 `:3302` 的 `Z.SetValue` 循环 | 2 | 高（那是 QL 的核心，且 n≤16 已经在 gate 内） |

**⇒ 阶段 C 只做 C-1。** 它把 `n=50/64` 的 `11` 打到 `10`，正好压线过 gate；`n=15/16` 从 `6` 到 `5`。**总改动 ~6 行，1 个新原语。**

**预期同步对数**：`5 / 5 / 10 / 10` —— **达到任务书的 gate（`n=16 ≤6`、`n=50 ≤10`、`n=64 ≤10`）。**
**预期收益**：累计 A+B+C 的 `Δ对` 相对 A+B 只多 `1`，分数增加极微（**`+12.27` 是「理论上限 1 对」的乐观数；按只做 C-1 算，实际约 `+11.0`**）。

**验证方法**：只看同步计数 gate（`5/5/10/10`）+ 全量 G1/G2 回归（C-1 是整数运算，理论上不改数值，但 `ArithProgression` 是新原语，**必须跑一遍 G1**）。

---

## §6 回滚方案

**前提：`latest` 模式下一次 `WA` 清零 `36.97`。所以回滚必须能在「提交前」就确定，不能临场找。**

### 6.1 三层回滚（按代价从低到高）

| 层 | 触发条件 | 动作 | 代价 | 是否 100% 恢复 |
|---|---|---|---|---|
| **R-0（预置）** | 提交前 | 复制 `w646/pkgB1/op_kernel/linalg_eigh.cpp` 到 `ref/research/_pin_b86cd8eb.cpp`，记录 md5 | 0 | — |
| **R-1（阶段 A 单独 WA）** | 阶段 A 上板 `WA` 或 `t` 反升 | 删 `tLane` 的 4 处加法 + `:4022-4029` 还原。**14 处编辑，全是「加法式」的，没有一处插在旧逻辑中间** | 小 | ✅ 按旧代码打字即可回 `b86cd8eb…` |
| **R-2（A+B 一起 WA）** | 阶段 B 的 G1/G2 不过 | **只撤 `Div` 一处**：把 `tauU = sg/(tn*lead)` 恢复成标量（`:3919` 原文），并把 `xn`/`tn` 里的 `Div` 换回「`Sqrt` + 标量 Newton」⇒ **代价是 SYNC-1 回来了（`n=16` 从 6 回到 34），但阶段 A 的 SYNC-3 收益保住（`+2.75`）** | 中 | ⚠ 部分恢复（保住 `+2.75`，丢掉 `+8`） |
| **R-3（全撤）** | 上板直接 `WA` | 用 `_pin_b86cd8eb.cpp` 覆盖回 `work/w646/pkgB1/...`，`Get-FileHash` 复核 md5 **必须等于 `b86cd8ebb3b0f99c0c34ebd1340d87e1`** | 小 | ✅ **唯一 100% 保证** |

### 6.2 ⚠ 一个必须提前说清的陷阱：**「翻 `constexpr`」不是回滚**

有人会想：把新代码挂在 `constexpr bool kVecLane = true;` 后面，`WA` 时翻成 `false` 就回滚了。**这不是回滚，有两个致命问题**：
1. **任务书原话：「`constexpr` 改动已两次踩坑」。** 翻 `constexpr` 会让死代码消除改变整个 kernel 的指令布局与寄存器压力，**语义相同但二进制不同**。你不知道新二进制在榜面上的 `t` 是多少 —— 可能反而变慢，于是 `WA` 之后你面对一个「语义正确但时间未知」的二进制，比「已知 `t=36.97`」更糟。
2. 本项目的历史教训（PB 引 `W571y_B2R13_WA_ROOTCAUSE.md`）表明 `WA` 往往不是「算错」而是「边界数据上的离散决策翻转」。翻 `constexpr` **不会**告诉你那个翻转还在不在（代码还在，只是不执行 —— 但编译器可能仍然为它分配 UB/栈，从而改变 `mr`、改变 UB 预算、改变 `t`）。

**⇒ 硬规则：回滚一律走 R-3（覆盖文件字节 + 复核 md5），不走 R-1/R-2 的"局部还原"以外的任何编译开关路线。** R-1/R-2 只在「还想保留部分收益」时用，并且**必须在提交前把 R-3 的 pin 文件准备好**。

### 6.3 提交策略（把 `WA` 的期望损失压到最小）

| 策略 | 第一次提交 | 若 `WA` | 期望损失 |
|---|---|---|---|
| 一次提交 A+B+C | 全量 | 回滚到 pin，本项归零 | 高（PB 说 `+4.85~+8.97` 全丢） |
| **✅ 分两次：先 A，再 A+B+C** | 阶段 A（**零数值风险**） | 只有 A 会 `WA`，而 A 是纯搬运 + 严格逐位 ⇒ **若 A 就 `WA`，说明是编译/UB 事故而不是数值问题**，`[实测]` 一次就能定位 | 低 |
| 分三次（A / B / C） | A | — | 最低，但占 3 个提交位 |

**⇒ 推荐 `先 A 后 A+B+C`**，理由：
1. 阶段 A **不需要 G1/G2 就能放行**（§2.8 严格逐位证明），所以它可以在**没有 hostsim 数值验证**的情况下就先上，抢先把「同步单价」这个数拿到手。
2. 如果 A 的实测单价落在悲观端（`0.067` 单位/对），那么 A+B 只剩 `+5.48`，**必须与 `blockDim` 同提才够 `+7.00`**（PB §6.1 的结论）—— 这个决策**必须在 B 开工前做**，不能等 B 写完。
3. 如果 A 的实测单价落在乐观端（`0.196`），A+B 约 `+10.95`，**单独提交就能翻盘**，可以省掉 `blockDim` 的风险预算。

---

## §7 增益与优先级判决

### 7.1 `n=50/64` 的优先级确认（任务书第 6 项）

| 形状 | 同步对 | 边际斜率（分/`ln r`） | A+B 的 Δ对 | A+B 的 Δ分/12 | 每对的分值 | 走哪段扫程代码 |
|---|---:|---:|---:|---:|---:|---|
| `n=15` | 45 | −47.3 | 39 | +0.813 | 0.021 | `:3928` 分支（`leadFold=true`） |
| `n=16` | 48 | −47.3 | 42 | +0.837 | 0.020 | `:3928` 分支 |
| `n=50` | 155 | −70.5 | 144 | +1.627 | 0.011 | `:3959` **`else`** 分支 |
| `n=64` | 197 | −97.3 | 186 | +2.682 | 0.014 | `:3959` **`else`** 分支 |

**⚠ 一个反直觉的读法**：按「每对的分值」，`n=15` 反而最高（0.021）—— 那是因为 `n=15` 的 `r` 小、`ln r` 曲线的局部斜率大。但**总分贡献**是 `n=64` 的 3.2 倍。**决策要看总分，不是单价。**

### 7.2 判决：若只能做一个形状的验证，**做 `n=64`（`i2` 格）**

四条理由，按硬度排序：

1. **代码覆盖最广（硬理由）**：`leadFold = k621Lead && (n<=16)`（`:3834`）⇒
   - `n=15/16` 走 `:3928` 分支（`Muls(P0+3*pad,...)` + `Gather(...,RBC,...)` + `MulAddDst` 无 repeat 参数）
   - `n=50/64` 走 `:3959` 的 `else` 分支（`yw` 分块 + `Gather(...,RB8,...)` + `MulAddDst(...,yw,rc)`）
   **这两段是不同的代码，B-14 与 B-15 是两个独立的编辑站点。** 只在 `n=16` 上验证，**`else` 分支（B-15）一行都没被执行** —— 而它正是 `n=50/64` 的全部主干。
   `n=64` 还额外覆盖 `pad == vst`（⇒ `Vp = Q`，`:3865`）这条 `n=50` 没有的路径。
2. **分数杠杆最大**：`i2` 单格 `+2.682`（A+B），是 `i1` 的 3.2 倍。而且 `i2` 是全八小格里 `r` 最小的一格（`1.271`），A+B 后到 `1.022` —— **这是全场唯一接近 `tbest` 的格子**（PB §6.2），一旦与 `blockDim` 叠加就能触顶。
3. **`n=50` 与 `n=64` 的取舍**：两者都走 `else` 分支，但 `n=64` 多覆盖 `pad==vst`，且分数高 1.06 分。`n=50` 唯一独有的是 `pad=56 != vst=64` 这个「非对齐」组合 —— 但 B-15 用的是 `yw` 分块的 `rc` 广播（`MulAddDst(..., np, yw, rc)`），其正确性由 `pad/8` 的 `dstRepStride` 决定，**`n=50` 的 `pad=56` 与 `n=64` 的 `pad=64` 都是 8 的倍数**，差异不大。⇒ **`n=64` 覆盖更全。**
4. **调试顺序的建议（与"只做一个"不冲突）**：**先在 `n=16` 上调试（快、`M1DSmallQL` 会跑、错误信息更直接），但放行必须看 `n=64`。** 若只能做**一次上板**，做 `n=64`；若能做**一条提交但多形状**，用 12 格全测。

### 7.3 累计收益表（三档 scenario）

| 情形 | 阶段 A | A+B（推荐提交形态） | A+B+C（理论上限） | 与 `blockDim`（`+0.81~5.12`）叠加 |
|---|---:|---:|---:|---|
| 乐观（eff=1.0，实测单价 `0.196`） | +2.75 | **+10.95** | +12.27 | 大幅溢出缺口 |
| **中性（eff=0.8）** | +2.15 | **+7.96** | +8.84 | **单独已过 `+7.00`** |
| 悲观（eff=0.6，实测单价 `0.067`） | +1.57 | **+5.48** | +6.03 | **必须叠加才过线** |

**判决**：**做，按「先 A、后 A+B+C」，且 `blockDim` 与 A+B 同一次提交。**
理由：中性 `+7.96` 已过线，但悲观 `+5.48` 不够 —— 而 PB §7 未证明项 #1 说「同步单价 `55~162` 拍是推算不是实测」。**阶段 A 的实测值就是这个不确定性的终结者**（§5.1 验证方法第 3 条）。所以在 A 的实测数出来之前，**必须假定悲观情形、必须与 `blockDim` 同提**。

---

## §8 未证实清单

| # | 未证实项 | 标签 | 影响 | 怎么才能证 |
|---|---|---|---|---|
| 1 | **矢量 `Sqrt`/`Div` 与标量 `sqrt`/`/` 是否逐位等价** | `[查不到]` | R1 的全部；决定 G1 能否过 | **本机不可证**（§3.2：替身把两者实现成同一个 x86 运算）。只能上板跑 G1/G2 |
| 2 | `--cce-ftz` 默认 `true` 的**官方**依据 | `[推导]`（来自替身注释 `kernel_operator.h:1145`，非官方文档） | subnormal 结果被清 0，`cf` 的逐位证明前提 | 查 `ccec` 编译选项手册原文；或编译产物里看是否带 `-ftz` |
| 3 | 官方是否真有「`Sqrt` 对非正数产生未知结果」这句 | `[查不到]`（本轮 4 个站点均未取到原文） | 只影响兜底的**必要性**论证，不影响方案（兜底无论如何都保留） | 拿到官方 API PDF/HTML 截图 |
| 4 | **标量端 `x0*x0 + xn*xn` 是否被收缩成 FMA** | `[推导]`（未反汇编） | `tn` 是否 ≤1 ulp（§3.1(b)） | 反汇编 `:3915` 的 `M1DAHyp` 内联体；或直接在 `work` 里 `-S` 编译一份看 `ffma` vs `fmul`+`fadd`。**这是本文件唯一"本地可做但没做"的项，成本极低** |
| 5 | `Axpy` 与 `MulAddDst` 在真机上是否同一融合行为 | `[查不到]` | B4 这一处是否逐位（§2.8 末） | 同 #1，上板 G1；替身两者同实现（`:559` vs `:576`）故本地不可分 |
| 6 | `Compares` / `Select` 在本工程能否编过、语义是否如替身 | `[推导]`（替身 `:1070/:1091` 有实现 + 官方行号参考） | §2.5 的全部 | **阶段 A 的 hostsim 编译**（0 成本，一步） |
| 7 | **同步对的真实单价** | `[推算]`（PB §1.4 的 `55~162` 拍/条 = `0.067~0.196` 单位/对） | 全部收益估计的分母 | **阶段 A 上板 A/B**（§5.1）—— 这是阶段 A 存在的理由 |
| 8 | 阶段 B 后 `n=50/64` 的残余对具体是哪 11 个 | `[推导]`（来自 PB §1.1 的「其它 V_S=4 / 其它 S_V=7」，未逐个定位到 `file:line`） | 阶段 C 的 C-3/C-4 无法开工 | 打阶段 B 补丁后跑一次 `SetFlag` 计数器的**逐行**版本（`gcov` 或给 `SetFlag` 加 `__builtin_return_address`），零上板成本 |
| 9 | `n=256` 的 UF 余量 `28 224 B` | 引用自 PB/`W571_N256_MASTER_SYNTHESIS.md`（本文件未复核） | 与本次改动无关（`M1DALineFloats` 只用于 `n ≤ 64`，`:6130` `kSmallALineMaxN=64`） | 需要时再算；**本文件不依赖它** |
| 10 | `tLane` 的 5 632 B 是否让某形状的 `:6171` 闸门失败 | `[推导]`（本文件算过：`n=64` 余量 `9 376 → 3 744 B`，通过） | 若失败 → kernel 静默 `return`（`:6172`），**表现是"什么都不做"，不是"算错"** | 编译即报（`:6171` 是运行期 `if`，但 hostsim 会走到）；**或直接看 hostsim 是否输出全零** |
| 11 | `n ≤ 16` 的 `leadFold` 分支与 `else` 分支的广播语义是否一致 | `[查不到]` | B-14 vs B-15 是两个独立站点 | §7.2 的「`n=16` 调试 + `n=64` 放行」 |
| 12 | `ArithProgression` 在真机上是否正确且不触发设备异常 | `[推导]`（替身 `:548` 有，盘内 0 次使用） | 阶段 C 的 C-1 | 阶段 C 上板；**若失败，阶段 C 整段放弃**（它只值 1 对，可弃） |

---

## §9 证据表

| 断言 | 标签 | 来源（`file:line` / 仪器） |
|---|---|---|
| 施工标的 `272 575 B`、md5 `b86cd8ebb3b0f99c0c34ebd1340d87e1` | `[实测]` | `Get-Item` + `Get-FileHash -Algorithm MD5`（本轮复核） |
| 闭环 `:3904→:3911→:3919→:3924→:3929→:4029→:4031` | `[实测]`（代码）+`[推导]`（依赖） | `work/w646/pkgB1/op_kernel/linalg_eigh.cpp:3902-4034`（本文件 §1.1 全文抄录） |
| `row_{k+1}` 在 `:4031/:4033` 被改写，`coefBase` 已是 UB | `[实测]` | 同上 `:4031-4034`；`M1DRowUpd` 签名 `:3235-3242`（`coefBase`/`coefStride` 参数） |
| `M1DRowUpd` 内已有广播参数 `src1BlkStride=0, src0RepStride=0, src1RepStride=1` | `[实测]` | 同上 `:3259-3266`（配 `Gather(...,SmU[tCoef8],0u,mc*8)` 的 `:3257`） |
| 扫程 `else` 分支已有 `src1BlkStride=0, src1RepStride=1` 的广播 `MulAddDst` | `[实测]` | 同上 `:3973-3999` |
| `RBC`/`RB8` 索引表的构造（`4*j` 字节偏移 ⇒ block 内全同值） | `[实测]` | `M1DRowBatchInit` `:3189-3208` |
| **`n=50` 时 `RBC` 未构造**（`needSlow=false`）⇒ 不能直接复用 `SmU[RBC]` | `[实测]` | `:3897-3899` 的实参 + `:3189` 的 `if (needSlow)`；`n=50`：`pad=56,vst=64 ⇒ pad!=vst`，`(56%8==0 && 56<=64)=true ⇒ !true=false` ⇒ `needSlow=false` |
| `SqrtScalar` 在 `:41-45`（**不是** `:67-71`），含一步 Newton 修正 + `x<=0→0` 守卫 | `[实测]` | 同上 `:41-45` |
| `M1DAHyp(a,b) = SqrtScalar(a*a + b*b)` | `[实测]` | 同上 `:3099` |
| `leadFold = k621Lead && (n<=16)`；`k621Lead = true` | `[实测]` | 同上 `:3834`、`:3025` |
| 盘内已用矢量 `Div`/`Sqrt` 且 12 格 Pass | `[实测]`（代码）+ `[实测]`（榜面） | 同上 `:1107`、`:1138`、`:1954`、`:3454`、`:3461`、`:3670`（`Div`）、`:3479`、`:3498`、`:3506`（`Sqrt`） |
| 矢量守护的现成写法 `Max(lN, lN, lLo, np)`（`lLo=1e-20`） | `[实测]` | 同上 `:3447`、`:3509` |
| `cf` 逐位等价的代数证明（2 的幂交换律） | `[推导]` | 本文件 §2.8；依据 IEEE-754 round-to-nearest-even 与「乘 2 的幂与舍入可交换」 |
| **hostsim 的 `Div` 就是 `a/b`、`Sqrt` 就是 `std::sqrt` ⇒ 逐位比对对 R1 是空的** | `[实测]` | `tools/hostsim/kernel_operator.h:527-531`、`:1147-1149`、`:1158-1165` |
| 替身作者自述「只在 subnormal/最后 1ulp 上可能与真机不同」 | `[实测]`（原文） | 同上 `:1144-1146` |
| `MulAddDst` 替身是两次舍入，真机是否 FMA 未验证 | `[实测]`（原文） | 同上 `:562-577`（`:567-569` 的警示） |
| `Axpy` 与 `MulAddDst` 替身同实现 | `[实测]` | 同上 `:555-560` vs `:570-577` |
| `Compares` / `Select` 替身已实现 + 官方行号 | `[实测]` | 同上 `:1070-1086`、`:1091-1130`（参考 `:1088-1089`、`impl/kernel_utils_mode.h:123/132`） |
| `CMPMODE::GE` 语义 = `a >= y`（含 `-0.0f`） | `[实测]` | 同上 `:1054` |
| `Gather` 的 `srcOffset` 单位是**字节**（含官方示例核对） | `[实测]` | 同上 `:1477-1487`（`:1482-1483`） |
| `Brcb` 语义「一个元素填满一个 32B block」+ src/dst 不可同址 | `[实测]` | 同上 `:1431-1466`（`:1437-1443` 真值伪代码，`:1451-1453` assert） |
| `ArithProgression` 替身存在，语义 `first + i*diff` | `[实测]` | 同上 `:537-553`；盘内 `linalg_eigh.cpp` **0 次使用**（`[实测]` grep） |
| `BinaryRepeatParams.*BlkStride/*RepStride` 单位 = DataBlock = 32 B | `[实测]` | 同上 `:579-607`（`:582-584`） |
| `EIGH_UB_USABLE = 188416` | `[实测]` | `op_kernel/linalg_eigh_tiling.h:25` |
| `qbFloats(aLine) = 8` float = 32 B | `[实测]` | `linalg_eigh.cpp:6149` |
| `n=64` 的 UB 合计 `179 040 B`、余量 `9 376 B` | `[推导]` | 按 `:6138-6171` 逐项算（本文件 §4.4 给了每一项） |
| 新增 `tLane` 5 632 B 后仍余 `3 744 B` | `[推导]` | 同上 |
| `tLane` 独立于 `Sm` ⇒ `mr` 不变（`n=64` 仍 48） | `[推导]` | `M1DALineRbM:3067-3083` 的 `room` 公式不含 `tLane`；`mr` 计算：`floor(14520/264)=55 → 52 → 48` |
| `dS/eS/tS` 的消费者都在扫程之后（`M1DSmallQL:4048`、`M1DSturmMultiSec:4046`、`tS:4148`） | `[实测]` | 同上 `:4046`、`:4048`、`:4148`、`:4036-4038`、`:4042` |
| `tauS` 只在 `:4028` 出现、`cfS` 只在 `:4029`、`cf` 只在 `:4027` | `[实测]` | 同上（本文件 grep 核对） |
| `xn == 0` 早退在四形状上从未触发 | `[实测]` | PB §2.2 R2（引用 `gcov`：`:3923` 与 `:3905` 计数逐形状相等） |
| 同步对 `45/48/155/197`、每步 `3` 对 | `[实测]` | PB §1.1（`sh/kernel_operator.h` 的 `SetFlag` 计数器 + `gcov` 逐行） |
| `D ≈ 0.196 × 对 + 11` | `[模型]` | PB §1.5 |
| 八小格 `t`/`tbest`/`r`/单格分/边际斜率 | `[实测]`（榜面） | `W571y_CELL_TIMES.md:133-143`（本文件 §5/§7 的全部换算都基于此） |
| 本文件所有 `ΔD`、`t'`、`r'`、`Δ分`、`Δ总分/12` | `[推导]` | `分 = 100/(1 + ln r / ln 1.5)`，`ΔD = 0.196 × Δ对 × eff`；本文件 §5 的表格可逐格复算 |
| 「`P0`/`R0`/`T3` 等槽位定义」 | `[实测]` | `:3827-3861`（`tA/tZ/tV/vst/TVP/T1/T3/CU/CD/R0/P0/P1/P2/P3/S6B/mr/rbSpan/RBR/RBC/RBD/RBV/RBP/RB8/PAY/TAB`） |
| `M1DSmPad(n) = ((n+7)/8)*8`、`M1DALineRows(n) = ((n+15)/16)*16` | `[实测]` | 同上（`M1DSmPad` 定义处、`:M1DALineRows`） |
| 官方无 `Sqrt`/`Div` 精度承诺 | `[查不到]` | `asc.gitcode.com`、`raw.gitcode.com`、`raw.githubusercontent.com/ckorikov/asc-devkit`、`hiascend.com` 的 API 页（本轮检索，未取到精度条款） |

---

### 一句话给下游

**照 §2 + §5.1 敲阶段 A（14 处，全加法式，严格逐位），上板量出「一对同步指令的榜面单价」；这个数一旦落地，PB 里 ±5 分的不确定区间立刻收到 ±1 分，`blockDim` 要不要合并也就有答案了。阶段 B 是收益主体但承担全部 R1，而且 hostsim 的 `bits_equal` 对 R1 一个字都证明不了——它只能证明你没写错代码。回滚只有一条路可信：pin 住 `b86cd8eb…` 的字节。**
