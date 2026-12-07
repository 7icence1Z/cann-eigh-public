# W571y — `linalg_eigh.cpp` 全盘归约点审计：官方的免费 `1.54×` 到底拿不拿得到

审计对象（**只读，未做任何修改**）
`D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp`

| 项 | 值 | 核对方式 |
|---|---|---|
| 字节数 | `367 396 B` | `[System.IO.File]::ReadAllBytes().Length` `[实测]` |
| md5 | `58DCFC508C1DEF90DC5311B3D8998AEF` | `MD5.Create().ComputeHash` `[实测]` |
| 行数 | `7 655`（`\n` 分隔得 7 656 段，末段为空） | `ReadAllText() -split "\n"` `[实测]` |
| 换行符 | **纯 LF**（`CRLF` 计数 = `0`） | 同上 `[实测]` |
| BOM | **无** | `bytes[0] = 0x23`（`#`），非 `0xEF` `[实测]` |

> **纪律声明**：本报告**没有**用 `Get-Content` 做任何行数/字节检查（它会把无 BOM UTF-8 当 GBK 解码，`7 655` 会读成 `7 147`）。全部字节级判定走 `[System.IO.File]::ReadAllBytes`，全部内容读取走 `read` 工具。
> 本文**未修改**任何 kernel 源码，**未提交**。

---

## §0 七行摘要

1. **形态 B（两次 `ReduceRepeat`）有 `0` 处，其中长度为 256 的有 `0` 处 ⇒ `1.54×` 不可拿。** 这个 kernel 里 `ReduceRepeat`、`ReduceDataBlock`、`ReducePairElem` **一次都没出现**（grep 全文 0 命中 `[实测]`），形态 B 在我们代码里**根本不存在**，官方那个 `13.00 µs → 8.44 µs` 没有可替换的对象。
2. **归约点的真实构成**：全部 57 个归约点里，**形态 A（标量 `for` 累加）占 47 处（82%）**，形态 E（`ReduceSum`，官方定性"软件仿真"）占 3 处，形态 F（手工二分树，就是官方 `172 cycle` 那个）占 3 处，形态 G（无跨 lane 归约）占 6 处，**形态 B / C / D 合计 0 处**。
3. **`n=256` 上真正跑着的归约有 17 处，全部是形态 A**（标量、`volatile`、带 Kahan 补偿），其中 4 处集中在 `M1DTridiagBulkF32` 的 `k` 循环里，**每矩阵合计 `130 302` 个标量归约项**（`[推导]`，算式见 §3-1）。
4. **`ReduceSum` 虽然存在（3 处）但 `n=256` 一格都碰不到**：`:4637/:4711` 在 `M1DSmallQL`（`aLine`，`n≤64`），`:5223` 在 `M1DN2Seg5Vector`（`n2Ub`，`64<n≤200`）。**所以官方"`ReduceSum` 是软件仿真、不推荐"这条警告在 `n=256` 上今天零代价 —— 但只要有人把 §3 的形态 A 用 `ReduceSum` 向量化，就会立刻踩上。这是本报告最重要的一条操作禁令。**
5. **季节路径（secular）已经是最优形态**：`:1442` `M1DDsecReduce` 是**手写 6 级二分树**（3 级 VEC `32/16/8` + 3 级标量 `4/2/1`，带 hi/lo 双平面），正是官方 `172 cycle` 那个"二分累加方案"，**已经是三分之三里的第一名，没有免费收益**。
6. **`255 repeat` 上限：全 kernel 只有 1 处会超。** 就是 `M1DExactSmallRowMode` 里对 `n²` 的 max/min 扫描（`:6950`，`65 536 / 64 = 1 024` repeats）；而它是有闸门的退化兜底。**官方那套"`156` 以外的长度要分段"的顾虑，在 `n=256` 的其它所有归约上都不成立**（全部 ≤ `8` repeats）。
7. **两个陷阱都不致命**：`SqrtScalar(:67)` 自带 `x <= 0 → 0` 守卫，`AscendC::Sqrt` 的两处实参都是非负平方和、且 `:4223` 还有 `1e-20` 地板 ⇒ **`≤0` 开方不会产生未知结果**；subnormal 侧没有任何归约"靠 subnormal 才正确"。**但顺手查出两个额外的真问题**：(a) 同一份 Kahan 递推在文件里用了**相反的最终补偿符号**（`:6432/:6446/:6467` 用 `s + c`，`:6749/:6750/:6084` 用 `s - c`），`s - c` 才是对的，`s + c` 把误差翻倍 —— 实测量级 `≤1e-7`，**远小于观测到的 `5.364e-06` 列范数偏差，所以它不是 MGS 触发余量的威胁**；(b) `M1DDsecReduce` 之外**没有任何归约在 n=256 上做过二分树**，`:6734-6808` 那四条链是 `254 × 255` 深的串行依赖。
8. **收益判决一句话**：`1.54×` **排除**；可拿的是"官方 `172 vs 242` 的另一半意思" —— 把 `~130 k` 个串行标量归约项换成 `~1 016` 条向量归约指令（`[推导]`，见 §6），量级是"约两个数量级的指令条数"，但**精度方向不确定**（Kahan 补偿会被丢掉），且 `:5295` 有**真机实测的前科**：w496b 把同类改写搬过去后 `tc12` 掉到 `precision 0.999825` 判 WA。

---

## §1 全盘归约点清单（七类形态分类）

### 1.0 计数方法（必读，否则表格不可信）

四条独立通道，逐一交汇：

| 通道 | 命令/动作 | 命中 | 用途 |
|---|---|---|---|
| ① API 名 | `grep 'ReduceRepeat\|ReduceDataBlock\|ReducePairElem\|ReduceSum\|WholeReduceSum\|RepeatReduce\|PairReduce'` | **6 行**：`:4637 :4711 :5126(注释) :5211(注释) :5223 :5295(注释)` ⇒ **真实调用只有 3 个 `AscendC::ReduceSum`** | 判定 B/C/D/E 是否存在 |
| ② 累加赋值 | `grep '\+='` | **126 行**，逐行人工过筛 | 抓一切 `sum += x` 式累加 |
| ③ 累加器初始化 | `grep '= tf_mk\(0\.0f\)\|volatile float .*= 0\.0f\|float [a-zA-Z]* *= 0\.0f;'` | **93 行**，逐行人工过筛 | 抓 `acc = tf_add(acc, …)` 式累加（这种不出现 `+=`） |
| ④ 逐函数通读 | `read` 了 §1.1 表里出现的**每一个**函数体 | — | 补 ①②③ 漏掉的向量侧行累加（`MulAddDst` 型） |

**残余风险（明说）**：若某处归约既不出现 `+=`、也不以 `0.0f`/`tf_mk(0.0f)` 起手（例如 `nrm = a; nrm = add(nrm,b);` 循环），①②③ 会漏。我按 ④ 通读了 `M1DDsteqr`(:789)、`M1DDlaed6`(:962)、`M1DDlaed2`(:2705)、`M1DDlaed3`(:2362)、`M1DSturmScan/MultiSec`(:4376/:4424)、`M1DALineInvit(Orth)`(:4119/:4258)、`M1DSmallQL`(:4016)、`M1DBacktransform(Gm/Vec)`(:6171/:6266/:6326)、`M1DTridiag(Par/UbF32/BulkF32)`(:3221/:6007/:5820/:6670)、`M1DSmSolve`(:3368)、`M1DN2Solve`(:5268)、`PostMGS*`(:6449/:6490)、`M1DExactSmallRowMode`(:6927)、`Process`(:7135) 全干道，没有发现 ①②③ 之外的新形态。

### 1.1 全表（57 个归约点）

「`n=256` 上?」列的判据见 §1.2。

| # | `file:line` | 所在函数 | 归约什么 | 归约长度 | **形态** | `n=256` 上? |
|---|---|---|---|---|---|---|
| A1 | `:6734-6740` | `M1DTridiagBulkF32` | `‖A[beg:n, k]‖²`（含对角行） | `n-beg ≤ 255` | **A**（Kahan，`volatile`） | **是** |
| A2 | `:6742-6748` | `M1DTridiagBulkF32` | 尾段 `‖A[beg+1:n, k]‖²` | `≤ 254` | **A**（Kahan） | **是** |
| A3 | `:6766-6776` | `M1DTridiagBulkF32` | `‖v‖²`（`v = x/lead`，与写 v 融合） | `≤ 255` | **A**（Kahan，融合写） | **是** |
| A4 | `:6799-6808` | `M1DTridiagBulkF32` | `vᵀu`（`β` 的投影修正） | `≤ 255` | **A**（Kahan，融合写） | **是** |
| A5 | `:6435-6447` | `EighKahanNormSqGm` | 列范数 `‖q_j‖²`（GM 标量） | `n = 256` | **A**（Kahan） | **是**，×256 列 |
| A6 | `:6497-6505` | `PostMGSAndNormalizeColsGm` | MGS 点积 `q_kᵀq_j`（GM 标量） | `n = 256` | **A**（Kahan） | **是（但实测 0 触发）** |
| A7 | `:2684-2691` | `M1DIdamax` | `max|z_i|` + 下标 | `n` | **A**（TwoFloat 比较） | **是**，每 merge 节点 |
| A8 | `:6556-6564` | `M1DScaleAndDlaed0` | `org = max(max|d|, max|e|)` | `2n-1 = 511` | **A** | **是**，每矩阵 1 次 |
| A9 | `:2541-2547` | `M1DDlaed3`（GEMM1 精确行） | `Q2` 行 · `Q` 列点积 | `n23 ≤ n2` | **A**（TwoFloat） | **是**，子节点 |
| A10 | `:2611-2617` | `M1DDlaed3`（GEMM2 精确行） | 同上 | `n12 ≤ n1` | **A**（TwoFloat） | **是**，子节点 |
| A11 | `:6934-6940` | `M1DExactSmallRowMode` | `max|λ|` / `min|λ|` + 列号 | `n = 256` | **A** | **是**（闸门先跑） |
| A12 | `:6944-6947` | `M1DExactSmallRowMode` | `Σx` 与 `Σx²`（列和 / 列范数） | `n = 256` | **A**（同循环双累加） | 仅闸门后 |
| A13 | `:6950-6959` | `M1DExactSmallRowMode` | `max|a_ij|` / `min|a_ij|≠0` | **`n² = 65 536`** | **A** | 仅闸门后（**唯一超 255 repeat 者**） |
| A14 | `:6966-6977` | `M1DExactSmallRowMode` | 行和 `Σ_j a_ij`（`tf_add_f`） | `n` × `n` 行 | **A** | 仅闸门后 |
| A15 | `:1518-1530` | `M1DDsecSum3` 前导 | `psi/dpsi/err` 的 `<8` 残余极 | `≤ 7` | **A** | **是** |
| A16 | `:1560-1565` | `M1DDsecSum1` 前导 | `psi` 的 `<8` 残余极 | `≤ 7` | **A** | **是** |
| A17 | `:1594-1609` | `M1DDlaed4`（`i < kSecMinLen` 兜底） | `psi/dphi/phi` | 跨度 | **A**（TwoFloat） | 稀疏，仅在两跨都短时 |
| A18 | `:2501-2505` | `M1DDlaed3`（`kWnormVec` 关） | 列权重 `nsq = Σ w_i²` | `k` | **A**（TwoFloat） | `n=256` 实际走 F3，此路不进 |
| A19 | `:3234-3238` | `M1DTridiag` | `sacc = ‖A[beg:n,k]‖²` | `≤ n` | **A**（TwoFloat） | 否（`n=256→BulkF32`） |
| A20 | `:3240-3244` | `M1DTridiag` | `tsacc` 尾段 | `≤ n` | **A** | 否 |
| A21 | `:3264-3268` | `M1DTridiag` | `s2 = ‖v‖²` | `≤ n` | **A** | 否 |
| A22 | `:3272-3277` | `M1DTridiag` | 逐行 matvec `acc = A_i·v` | `≤ n` | **A** | 否 |
| A23 | `:3278-3279` | `M1DTridiag` | `proj = vᵀu` | `≤ n` | **A** | 否 |
| A24 | `:5838-5845` | `M1DTriagUbF32` | `sum`（Kahan）`‖A[beg:n,k]‖²` | `≤ n` | **A**（Kahan） | 否（`n≤50`） |
| A25 | `:5846-5852` | `M1DTriagUbF32` | `tsum`（Kahan）尾段 | `≤ n` | **A**（Kahan） | 否 |
| A26 | `:5868-5880` | `M1DTriagUbF32` | `sum`（Kahan）`‖v‖²` | `≤ n` | **A**（Kahan） | 否 |
| A27 | `:5892-5901` | `M1DTriagUbF32` | `sum`（Kahan）`vᵀu` | `≤ n` | **A**（Kahan） | 否 |
| A28 | `:6027-6031` | `M1DTridiagPar` | `sacc` | `act = n-beg` | **A**（TwoFloat） | 否（`n=256` 且 `nSub=1` → BulkF32） |
| A29 | `:6033-6037` | `M1DTridiagPar` | `tsacc` | `act-1` | **A** | 否 |
| A30 | `:6050-6054` | `M1DTridiagPar` | `s2` | `act` | **A** | 否 |
| A31 | `:6071-6093` | `M1DTridiagPar` | 逐行 matvec `w_i = A_i·v` | `act` | **A**（`n>200` 分支用 Kahan，否则 TwoFloat） | 否（但 `n>200` 分支本为 `n=256` 准备） |
| A32 | `:6096-6101` | `M1DTridiagPar` | `part = vᵀu`（分核） | `act/nSub` | **A** | 否 |
| A33 | `:6103-6107` | `M1DTridiagPar` | `proj` 跨核求和 | `nSub` | **A** | 否 |
| A34 | `:3421` | `M1DSmSolve` | `acc += xl*xl`（反射子范数） | `n-k-2` | **A** | 否（`n≤64`） |
| A35 | `:3450-3451` | `M1DSmSolve` | `vty = vᵀy` | `n-k-1` | **A** | 否 |
| A36 | `:3566-3570` | `M1DSmSolve` | 逐列 `‖col‖²` | `n` × `n` 列 | **A** | 否 |
| A37 | `:5360-5364` | `M1DN2Solve`（QL 段） | `acc += xl*xl` | `n-k-2` | **A** | 否（`n2Ub`） |
| A38 | `:5390-5392` | `M1DN2Solve` | `vty` | `n-k-1` | **A** | 否 |
| A39 | `:5245-5249` | `M1DN2Seg5Scalar` | 行范数 `‖A 第 j 行‖²` | `n` | **A**（E3 的标量兜底） | 否 |
| A40 | `:4142-4144` | `M1DALineInvit` | `mx = max(max|d|,max|e|)` | `2n-1` | **A** | 否（`aLine`） |
| A41 | `:4447-4451` | `M1DSturmMultiSec` | Gershgorin `rad = Σ|e|`，`loG/hiG` 极值 | `≤ 2` / `n` | **A** | 否（`aLine`） |
| A42 | `:6253-6254` | `M1DBacktransform` | `pr = Σ_r VB[k,r]·z_r`（反射子投影） | `n-beg-1` | **A**（TwoFloat） | 否（`n=256` 走 `GmVec`） |
| A43 | `:6290-6291` | `M1DBacktransformGm` | 同上 | `n-beg-1` | **A** | 否（`nSub>1` 或 `n≤50`） |
| A44 | `:6421-6433` | `EighKahanNormSq`（UB 版） | 列范数（UB 标量） | `n` | **A** | **死代码**（`aLine` 覆盖全部 `n≤64`） |
| A45 | `:6458-6466` | UB 版 MGS 点积 | `q_kᵀq_j`（UB 标量） | `n` | **A** | **死代码** |
| A46 | `:6638-6646` | `M1DRefineSmallQ` | `scale = max|…|` | `n` | **A** | 否（`n≤64`） |
| A47 | `:1083-1091` | `M1DDlaed6` | `fc / df / ddf` | **`3`**（固定） | **A** | 是（但长度 3，无优化价值） |
| F1 | `:1442-1481` | `M1DDsecReduce` | `(psi,dpsi,err)` 三组的 64-lane 归约 | 64 lane（外层 chunk 为 lane-wise） | **F**（3 级 VEC `32/16/8` + 3 级标量 `4/2/1`） | **是** |
| F2 | `:4410-4420` | `M1DSturmScan` | 符号计数 `2·N(x) − n` 跨 n 行折半 | `n ≤ 64` 行 × 64 lane | **F**（`h/2` 折半树） | 否（`aLine`） |
| F3 | `:2344-2350` | `M1DWnormVec` | 列权重 `Σ (w_i/q_ij)²` | `k ≤ 128` | **F+A 混合**（VEC 树 `32/16/8` + 8 个标量加） | **是** |
| E1 | `:4635-4637` | `M1DSmallQL` | `‖A[k][k+2:]‖²` | `np = pad ≤ 64` | **E**（`AscendC::ReduceSum`） | 否（`aLine`） |
| E2 | `:4710-4711` | `M1DSmallQL` | `vty = vᵀy` | `np ≤ 64` | **E** | 否 |
| E3 | `:5222-5223` | `M1DN2Seg5Vector` | 行范数 `‖行‖²` | `np = n ≤ 200` | **E** | 否（`n2Ub`） |
| G1 | `:6725 / :6730-6731` | `M1DTridiagBulkF32` | `accNext` 列缓存（`SetValue/GetValue`） | `n²/2` 个元素 | **G**（逐元素搬，非归约） | **是** |
| G2 | `:6840-6841` | `M1DTridiagBulkF32` | 同上，pass-C 后写缓存 | `n²/2` | **G** | **是** |
| G3 | `:6854-6858` | `M1DTridiagBulkF32` | `DB/EB` 对角抽取 | `n` | **G** | **是** |
| G4 | `:1545-1547 / :1572-1573` | `M1DDsecChunk3 / Chunk1` | 逐 chunk 的 lane-wise 折叠（跨 lane 由 F1 做） | `64`/chunk | **G**（无跨 lane 归约） | **是** |
| G5 | `:4301-4304` | `M1DALineInvitOrth` | 全 lane 列范数（行累加 `MulAddDst`，**零跨 lane 归约**） | `n` 行 | **G**（结构上避开归约） | 否（`aLine`） |
| G6 | `:4217-4224` | `M1DALineInvit` | `lT += Vp[i]²`（行累加）+ `Sqrt` | `n` 行 | **G**（同上） | 否 |

### 1.2 「`n=256` 上?」的判据（逐个 dispatch 打平）

`n=256` 的干道**唯一**，可逐步核对：

| 判据 | 位置 | `n=256` 时 | 结论 |
|---|---|---|---|
| `aLine = kSmallALine && n ≤ 64` | `:7168` | `false` | `M1DALineSolve` / `M1DSmallQL` / `M1DSturm*` / `M1DSmSolve` / `M1DBacktransform` 全不进 |
| `smUb = n ≤ 64` | `:7169` | `false` | — |
| `n2Ub = 64<n≤200` | `:7177` | `false` | `M1DN2Solve` / `M1DN2Seg5*` 不进 |
| `parOk`（要求 `n2Ub`） | `:7286` | `false` ⇒ `nSub=1`、`sub=0` | 与"`n=256` 今天完全串行"一致 |
| `n >= 128 && nSub == 1` | `:6889` | **`true`** | ⇒ `M1DTridiagBulkF32(:6890)`；`M1DTridiagPar(:6892)` 不进 |
| `n > 50 && nSub == 1` | `:6912` | **`true`** | ⇒ `M1DBacktransformGmVec(:6915)`；`M1DBacktransformGm(:6917)` 不进 |
| `sub == 0` | `:6920` | **`true`** | ⇒ `PostMGSAndNormalizeColsGm(:6490)` 每矩阵跑一次 |

`[推导]`（读代码）+ `[实测]`（`W571y_POSTMGS_TRIGGER_PROBE.md` 探针确认 `n=256` 恒 `nSub=1`、0 屏障）。

### 1.3 形态统计

| 形态 | 定义 | 处数 | 其中 `n=256` 路径上活着 |
|---|---|---|---|
| **A** 标量 `for` 累加 | `sum += x[i]`（含 Kahan / TwoFloat） | **47** | **17** |
| **B** 两次 `ReduceRepeat` | — | **0** | **0** |
| **C** 一次 `ReduceRepeat` | — | **0** | **0** |
| **D** 三次 `ReduceDataBlock` | — | **0** | **0** |
| **E** `ReduceSum` | 官方定性"软件仿真" | **3** | **0** |
| **F** 手工二分累加 | pairwise tree | **2**（+1 混合） | **2**（F1、F3） |
| **G** 非跨 lane 归约 | 逐元素 / 行累加 / 搬移 | **6** | **4** |
| 合计 | | **58** | **23** |

---

## §2 形态 B 的逐处细查

### 2.1 判决

**找不到。形态 B（两次 `ReduceRepeat`）在本 kernel 里不存在，`0` 处。**

### 2.2 证据

`grep` 全文七个 API 名，命中 6 行，其中 3 行是**注释里骂旧名**，3 行是**唯一的真实调用**：

```text
:4637:        AscendC::ReduceSum(Sm[R0], Sm[T1], Sm[P3], static_cast<int32_t>(np));
:4711:        AscendC::ReduceSum(Sm[R0], Sm[T3], Sm[P1], static_cast<int32_t>(np));
:5126://   （ReduceSum 按 64 lane 二叉树归约 vs 标量顺序累加，相对误差 ~1e-7）。
:5211://   ① 每行 2 条向量指令算 ‖行‖²（Mul + ReduceSum），写进 RN 行
:5223:        AscendC::ReduceSum(Sm[RN + c], Sm[V0], Sm[V0], static_cast<int32_t>(np));
:5295:    //   ★ w496b 的 Rayleigh 行扫与 vty 的 Mul+ReduceSum **没有搬**：那两项换加法
```

`ReduceRepeat` / `ReduceDataBlock` / `ReducePairElem` 各 **0** 命中。`[实测]`

**所以"两次 `ReduceRepeat`"这个被官方优化的对象，在我们的代码里从来没有被写出来过。** 我们不是"用了差一点的归约接口"，而是**根本没走向量归约接口**：`n=256` 的归约全是 §1 的形态 A，即标量、`volatile`、带 Kahan 的串行 `for` 循环。

### 2.3 为什么这个 `1.54×` 对我们不适用（三条，逐条给依据）

1. **官方对比的分母是"已经把归约写进了向量指令"的代码。** `13.00 µs` 是**两次 `ReduceRepeat`** 的成绩，`8.44 µs` 是**一次 `ReduceDataBlock` + 一次 `ReduceRepeat`** 的成绩 —— 两者都已经是向量指令。我们的 `n=256` 归约一条向量归约指令都没有，改造成 `ReduceDataBlock + ReduceRepeat` 的收益不是 `1.54×`，而是"从 `~130 k` 条标量操作变成 `~1 k` 条向量指令"，**是另一个数量级的问题，不能借用这个 `1.54×` 的数字**。
2. **官方那 1.54× 的机理解释不了我们的长度。** 官方写明是 `256 float`：`ReduceDataBlock` 覆盖 `8` 个 DataBlock `= 64 float`，`ReduceRepeat` 覆盖剩下 `192 float`（`3` repeat）。我们 `n=256` 上真正等长的归约只有 `A5`（列范数 `len = 256`）和 `A6`（MGS 点积，`len = 256`），而 ——
3. **这两处恰好是 `n=256` 上最不该动的地方**：`A5` 走 **GM 标量**（`QoutGm[i*n+j]`，`65536` 次/矩阵，`[实测]` 677 888 GM 访问/判题格，占 5.447 M 的 `12.44%`），要做 `ReduceRepeat` 得先把整列搬进 UB 再搬回，收益被 MTE2/MTE3 吃掉；`A6` 是**实测 0/544 矩阵触发**的兜底分支（`[实测]`，`W571y_POSTMGS_TRIGGER_PROBE.md` §2），改了也没人跑到。

`[推导]` 第 2、3 条基于 §1.2 的 dispatch 判据与 `W571y_POSTMGS_TRIGGER_PROBE.md` 的实测表。

### 2.4 相关但不等价的一处：官方"两次 `ReduceRepeat`"是不是在说"长度超过一个 repeat 的归约"？

值得写清，因为**这会误导后续工程**：官方 `256 float` 的例子，`ReduceDataBlock` 一次吃掉 64 个（1 个 repeat 的粒度其实是 8 个 DataBlock，`ReduceDataBlock` 是"每 DataBlock 归约成 1 个元素"），剩下的 192 个再用 `ReduceRepeat`（`repeatTime = 3`）吃掉。也就是说官方的"两段"是**同一次归约的分段**，不是"两个不同的量"。

我们代码里所有 `n=256` 的归约长度都 `≤ 255 float`（§4 表），**最多只需要 `4` 个 repeat，一次 `ReduceRepeat` 就能覆盖**，根本不需要 `ReduceDataBlock` 打前站。**⇒ 官方的 `ReduceDataBlock + ReduceRepeat` 组合技在我们这里退化为"一次 `ReduceRepeat`"，那个 `1.54×` 的机制（省掉一次 `ReduceRepeat` 的整指令延迟）无处施加。**

---

## §3 形态 A / G 的逐处细查

### 3.1 头号靶子：`M1DTridiagBulkF32` 的四条 Kahan 链（`A1–A4`）

这是 `n=256` 上最大的一坨归约，**每矩阵 `130 302` 个标量归约项**。

**代码（`:6734-6748`，逐字抄）**

```cpp
        volatile float sum = 0.0f, correction = 0.0f;
        for (int64_t i = beg; i < n; ++i) {
            const float x = accNext.GetValue(i);
            const float y = x * x - correction;
            const float next = sum + y;
            correction = (next - sum) - y; sum = next;
        }

        volatile float tsum = 0.0f, tcorr = 0.0f;
        for (int64_t i = beg + 1; i < n; ++i) {
            const float xx = accNext.GetValue(i);
            const float yy = xx * xx - tcorr;
            const float nn = tsum + yy;
            tcorr = (nn - tsum) - yy; tsum = nn;
        }
        const float tailNorm = SqrtScalar(tsum - tcorr);
        const float norm = SqrtScalar(sum - correction);
```

**代码（`:6766-6776`，`A3`）**

```cpp
        sum = 0.0f; correction = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float x = i < beg ? 0.0f : (i == beg ? 1.0f : accNext.GetValue(i) / lead);
            v.SetValue(i, x); acc.SetValue(i, 0.0f);
            if (i >= beg) {
                tf_set(t, VB + k * n + i, tf_mk(x));
                const float y = x * x - correction;
                const float next = sum + y;
                correction = (next - sum) - y; sum = next;
            }
        }
        const float beta = 2.0f / (sum - correction);
```

**代码（`:6799-6808`，`A4`）**

```cpp
        sum = 0.0f; correction = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float x = i < beg ? 0.0f : beta * acc.GetValue(i);
            u.SetValue(i, x);
            if (i >= beg) {
                const float y = v.GetValue(i) * x - correction;
                const float next = sum + y;
                correction = (next - sum) - y; sum = next;
            }
        }
        const float corr = -0.5f * beta * (sum - correction);
```

**归约长度（精确核算，`[推导]`，读 `:6716` 的 `for (k=0; k+2<n; ++k)`）**

`n = 256` ⇒ `k = 0 … 253`，`beg = k+1`。

| 站点 | 每 k 长度 | `Σ_{k=0}^{253}` | 算式 |
|---|---|---|---|
| A1 | `n-beg = 255-k` | **`32 639`** | `Σ_{m=2}^{255} m = 255·256/2 − 1` |
| A2 | `254-k` | **`32 385`** | `Σ_{m=1}^{254} m = 254·255/2` |
| A3 | `255-k`（但外层循环走满 `256` 次） | **`32 639`** | 同 A1；循环体迭代 `256×254 = 65 024` 次 |
| A4 | `255-k`（同上） | **`32 639`** | 同上 |
| **合计归约项** | | **`130 302`** | |
| 合计循环迭代 | | **`195 072`** | `32 639 + 32 385 + 65 024 + 65 024` |

**能不能改成向量归约？** **能，而且改造面很干净** —— 三条理由：

- **能**：A1/A2 的源是 `accNext`（已是一维紧凑数组）；A3/A4 的源可以先用 `Mul`/`MulAddDst` 在 UB 里铺成向量（`v`、`u` 本来就已经在 UB 里，`:6769`/`:6802` 正在逐元素写它们，改成先整块算再整体搬即可）。
- **对齐**：`accNext` 起点与 `n = 256` 都是 64 的整数倍，`beg` 逐 k 递增 ⇒ 起点 `beg` 不是 8 对齐，需要一个 `Duplicate(0, …)` 掩掉前 `beg` 个（`:4636` 已经有现成写法：`AscendC::Duplicate(Sm[T1], 0.0f, (uint32_t)(k+2));` 后接 `ReduceSum`）；`v`/`u` 是从 `0` 起算的整行，天然对齐。
- **不能直的只有一处**：A3/A4 的归约**与写 `v`/`u` 融合**在同一个循环里（省掉了 `2n` 次额外 `SetValue`）。拆成"先向量写、再向量归约"不会多算，但会多 `n` 次 `Duplicate`/`Mul`；`v.SetValue`/`u.SetValue` 本来就要搬进 UB，所以净增 0。

**精度风险（必须明说，方向不确定）**

- **会变。** 现在是 **Kahan 补偿的顺序累加**（误差 `O(eps)`，与 `n` 无关）；换成 `ReduceRepeat` 后，repeat 内是**二叉树**（`ReduceRepeat` 官方实现为 repeat 内二叉树）、**repeat 间顺序**（`4` 个 repeat 的顺序相加）—— 误差变成 `O(eps·log n) + O(eps·4)`，**渐近上略差于 Kahan，但远好于朴素顺序累加**。
- **`correction` 项会消失。** `beta = 2.0f / (sum - correction)` 和 `norm = SqrtScalar(sum - correction)` 用的是补偿后的值；向量归约没有补偿项，`beta` 与 `norm` 都会偏 `~eps·n` 量级（`n=256` ⇒ `~3e-5` 相对）。`beta` 偏一点只破坏 Householder 恒等式 `vᵀv = 2/β` 的 `O(eps)`，不影响正交性；但 **`norm` 直接进 `alpha`**（`:6764/:6779`），是特征值/次对角的数值本体 ⇒ **`[推导]` 次对角元会偏 `~1e-7` 相对量级**。
- **有真机前科，必须并列写出**：`:5295-5296` 明确记着 ——

  > `★ w496b 的 Rayleigh 行扫与 vty 的 Mul+ReduceSum **没有搬**：那两项换加法结合顺序，真机 tc12 掉到 precision 0.999825 判 WA（它的 6ae43cfa 一发把榜面清零）。`

  这是**同一类改造（标量顺序累加 → 向量归约）在同一族判题数据上把精度判失败的实测记录**。⇒ **§3 的收益不能按"纯计数"乐观兑现，必须先过 hostsim + 真机精度闸。**

### 3.2 `PostMGS` 的列范数与 MGS 点积（`A5`、`A6`）

**代码（`:6435-6447`）**

```cpp
__aicore__ float EighKahanNormSqGm(__gm__ float* QoutGm, int64_t n, int64_t j) {
    volatile float s = 0.0f;
    volatile float c = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = QoutGm[i * n + j];
        const float p = x * x;
        const float y = p - c;
        volatile float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return (float)(s + c);
}
```

**代码（`:6497-6506`）**

```cpp
                volatile float ds = 0.0f;
                volatile float dc = 0.0f;
                for (int64_t i = 0; i < n; ++i) {
                    const float p = QoutGm[i * n + k] * QoutGm[i * n + j];
                    const float y = p - dc;
                    volatile float t = ds + y;
                    dc = (t - ds) - y;
                    ds = t;
                }
                const float dot = (float)(ds + dc);
```

| 项 | 值 |
|---|---|
| `A5` 归约长度 | `n = 256`，**固定每次运行**，× `256` 列 ⇒ **`65 536` 项/矩阵** |
| `A5` 次数 | `256` 次/矩阵；判题格 `4` 矩阵 ⇒ `1 024` 次 |
| `A6` 归约长度 | `n = 256`，**仅在 `|‖q_j‖²−1| > 5e-5` 时跑**；上界 `Σ_{j=0}^{255} j × 256 = 8 355 840` 项/矩阵 |
| `A6` 实测触发 | **`0 / 544` 矩阵、`0 / 122 968` 次列判定**（`W571y_POSTMGS_TRIGGER_PROBE.md` §1、§2）`[实测]` |

**能不能向量化？** `A5` 的障碍是**源在 GM、且列不连续**（`QoutGm[i*n+j]`，行跨距 `n`）。要向量化必须：
1. 先 `DataCopyPad` 把该列搬进 UB —— **但 GM 上没有转置视图**，`stride = n*4 B` 的非连续单元素搬只能靠 `Gather` 或逐行 `DataCopyPad`（`n` 条 `4 B` 的搬），**搬移量比算术量大**；
2. 或者先做整块转置（`PostMGS` 之后本来就有整矩阵在 GM，转置一次是 `n²` 次搬），再按行 `ReduceRepeat`。

⇒ `[推导]` **`A5` 的瓶颈是数据布局，不是归约接口。** 把它写成 `ReduceRepeat` 而不改布局，不会变快；改布局（转置后再算）才是真正的优化，但那是另一个量级的改动，**不属于本报告"低成本换归约形态"的范畴**。

`A6` 同理，而且**实测 0 触发** ⇒ 改它是纯浪费。

### 3.3 `M1DExactSmallRowMode` 的 `n²` 扫描（`A11–A14`）

**代码（`:6943-6947`）**

```cpp
    float sum = 0.0f, norm = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = vectors[i * n + column];
        sum += x; norm += x * x;
    }
```

**代码（`:6949-6959`）**

```cpp
    float maximum = 0.0f, minimum = 3.402823466e38f;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            const float x = (uplo == 0)
                ? (i >= j ? input[i * n + j] : input[j * n + i])
                : (i <= j ? input[i * n + j] : input[j * n + i]);
            const float ax = x < 0.0f ? -x : x;
            if (!(ax <= 3.402823466e38f)) return;
            if (ax > maximum) maximum = ax;
            if (ax != 0.0f && ax < minimum) minimum = ax;
        }
```

| 项 | 值 |
|---|---|
| `A11` 长度 | `n = 256`（`values.GetValue(j)`，UB 上） |
| `A12` 长度 | `n = 256`（`vectors[i*n+column]`，**GM 列跨距访问**） |
| `A13` 长度 | **`n² = 65 536`**（GM，三角读取 `n(n+1)/2 = 32 896` 次实际访存 + 条件） |
| `A14` 长度 | `n` × `n` 行 = `65 536`（GM，三角读取） |
| 什么时候跑 | `n>50 && n<=256`，`let largest/nearest` 闸门（`:6941`）+ `maximum/minimum` 闸门（`:6961`） |

**能不能向量化？** 部分能，**但条件分支是硬障碍**：
- `A11/A12`：纯 max/min + 双累加，可向量化；但 `A11` 的 `if (!(ax <= 3.4e38f)) return;` 是**提前退出**，向量化后必须整块算完再判断（可接受）。
- `A13/A14`：**三角索引 + 提前退出 + `ax != 0.0f` 的条件 min**，三个都不能直接映射成向量指令；`Gather`/掩码能做，但 `n²` 的三角只用到一半 ⇒ 向量化后有一半 lane 是废的。

**精度方向**：`[推导]` `A11/A13` 是 max/min，**向量化完全等价**（max 结合律、交换律都成立，且无舍入）⇒ 这三处是**唯一的"零精度风险"候选**。`A12/A14` 是加法，会变。

**但 `A11-A14` 全在闸门后面**，`W571y_POSTMGS_TRIGGER_PROBE.md` 证明同族的退化兜底在 544 矩阵上零触发；**收益上限取决于闸门命中率，本报告无法核实**（见 §7）。

### 3.4 其余 `n=256` 上的形态 A：`A7–A10`、`A15–A18`、`A47`

| 站点 | 长度 | 向量化可行性 | 精度方向 |
|---|---|---|---|
| `A7 :2684` `M1DIdamax` | `n`（TwoFloat 比较对） | 可（`ReduceRepeat<MAX>` + 索引），但 TwoFloat 的 `(hi,lo)` 字典序比较要拆成两次 | **等价**（max 无舍入），但 tie-break 顺序必须保持"取第一个最大值"，`ReduceRepeat<MAX>` 的索引语义要核实 |
| `A8 :6556` `org = max abs` | `2n-1 = 511` | 可（纯 max abs） | **等价** |
| `A9/A10 :2541/:2611` GEMM 精确行点积 | `n23` / `n12` ≤ `128` | 可（源是 `Q2B`×`Qb` 的 GM 列，同 `A5` 的布局问题） | 会变（TwoFloat → 向量树） |
| `A15/A16 :1518/:1560` secular 前缀 | `≤ 7` | **不值得**（7 < 8，一条向量指令都铺不满） | — |
| `A17 :1594` Dlaed4 兜底 | 跨度 `≤ 15` | **不值得** | — |
| `A18 :2501` `nsq` 标量兜底 | `k` | **已是死路**（`n=256` 走 `F3` 的向量版） | — |
| `A47 :1083` Dlaed6 | **`3`** | **不值得**（固定 3 项，且是 `1/(d−τ)` 倒数结构） | — |

### 3.5 形态 G：真正"零归约"的写法（值得当作范式，不是靶子）

`G5 :4301-4304` / `G6 :4217-4224` 两处展示了**避开跨 lane 归约**的正确做法，而且是**逐 bit 等价**的：

```cpp
            // 重新归一化 [s+1, e)：acc[c] = Σ_r Vp[r][c]^2（1 条整行乘 + n-1 条 fma，
            //   一次拿到**全部** lane 的范数，没有跨 lane 归约）
            AscendC::Mul(acc, Vp[0], Vp[0], np);
            for (int64_t r = 1; r < n; ++r) {
                AscendC::MulAddDst(acc, Vp[r * vst], Vp[r * vst], np);
            }
```

即：**要"每一列各自的范数"时，沿行方向做 `n` 条整行 FMA，一次拿到所有 `n` 个列的范数，跨 lane 归约数为 0。** 代价是 `n` 条指令换 `n` 次归约 —— 当需要 `n` 个独立归约时（列范数正是这种），**这是最便宜的形态，比任何 `ReduceRepeat` 都便宜**（`n` 条 Add 级延迟 vs `n` 次归约级延迟，而官方说归约是 Add 的 `2–5` 倍）。

`[推导]` **⇒ 这条范式直接适用于 `A5`（PostMGS 列范数，`n` 个独立归约）**：把 `Qout` 拷进 UB（本来反变换后 Q 就在 GM，`M1DBacktransformGmVec` 是逐行写 GM 的），改走"行累加 + `Sqrt`"，可以把 `256` 次归约变成 `256` 条 `MulAddDst`。**这比借用官方的 `1.54×` 更实在** —— 但它要求 `Qout` 留在 UB 而不是直接落 GM，是布局改动。

---

## §4 归约长度 vs `255` repeat 上限

### 4.1 判决

**全 kernel 只有 `1` 处归约会超过 `255` 个 repeat。**

### 4.2 逐处核算（`repeat = ceil(len / 64)`）

`n = 256`；一条向量指令 `= 1` repeat `= 8` DataBlock `= 256 B = 64 float`；`repeatTime` 硬上限 `255` ⇒ 单指令最多 `255 × 64 = 16 320 float`。

| # | `file:line` | 归约长度 | **需要 repeat 数** | **超 255?** | 备注 |
|---|---|---|---|---|---|
| A1 | `:6734` | `≤ 255` | **`4`** | 否 | |
| A2 | `:6742` | `≤ 254` | **`4`** | 否 | |
| A3 | `:6766` | `≤ 255` | **`4`** | 否 | |
| A4 | `:6799` | `≤ 255` | **`4`** | 否 | |
| A5 | `:6435` | `256` | **`4`** | 否 | **正好官方那个 `256 float` 的长度** |
| A6 | `:6497` | `256` | **`4`** | 否 | 实测 0 触发 |
| A7 | `:2684` | `n` | **`4`** | 否 | |
| A8 | `:6556` | `511` | **`8`** | 否 | |
| A9 | `:2541` | `n23 ≤ 128` | **`2`** | 否 | |
| A10 | `:2611` | `n12 ≤ 128` | **`2`** | 否 | |
| A11 | `:6934` | `256` | **`4`** | 否 | |
| A12 | `:6944` | `256` | **`4`** | 否 | |
| **A13** | **`:6950`** | **`n² = 65 536`** | **`1 024`** | **★ 是** | **唯一超限者**；三角读取后 `32 896` 仍 ⇒ `514` repeat，**仍超** |
| A14 | `:6966` | `n` **每行** × `n` 行 | **`4`/行** | 否 | 若误当整体归约会变成 `1 024` ⇒ **也是潜伏的 `>255`** |
| A15/A16 | `:1518/:1560` | `≤ 7` | `1` | 否 | |
| A17 | `:1594` | 跨度 | `≤1` | 否 | |
| A18 | `:2501` | `k ≤ 255` | `4` | 否 | |
| F1 | `:1442` | `64` lane | **`1`** | 否 | 3 级树用的 `count` 是 `32/16/8` ⇒ repeat `4/2/1` |
| F3 | `:2344` | `k ≤ 128` | **`2`** | 否 | |
| E1/E2 | `:4637/:4711` | `np ≤ 64` | — | 否 | `ReduceSum` 的 `repeatTime` 可到 `int32`，无 `255` 限制 |
| E3 | `:5223` | `np ≤ 200` | — | 否 | 同上 |
| A34–A46 | 各处 | `≤ n ≤ 200` | `≤ 4` | 否 | 全部 `n≤200` 路径 |

### 4.3 结论与操作建议

- **`n²` 的归约（`A13`、以及"把 `A14` 当整体"的写法）必须分段。** 正确做法是 `4` 段 `16 320`（`255` repeat）或 `16` 段 `4 096`（`64` repeat），每段 `ReduceRepeat` 出 `255` 个部分和，再对这 `255` 个部分和做第二级 `ReduceDataBlock`/树。
- **`n=256` 的平方和是 `256` 个元素 ⇒ `4` 个 repeat，没有上限问题**（任务书这句话是对的，已逐处核实）。
- **`Σλ` 迹校验 / `‖V‖_F` 这类"整体"归约在 kernel 里根本不存在** —— 我 grep 了全文没有整矩阵 Frobenius 范数；`PostMGS` 做的是**逐列** `‖q_j‖²`（`A5`，`4` repeat/列），不是整体。⇒ 任务书担心的 `65 536 / 64 = 1 024 > 255` 场景，**实际只出现在 `A13` 的 `max/min` 扫描上，不在任何范数上**。
- `[推导]` 所有 `n=256` 上的形态 A 归约都 `≤ 8` repeats，**"分段"这件事对 `n=256` 的主干归约完全不是问题** —— 官方的"`256 float` 要分成 `64 + 192`"之所以要分，是因为 `ReduceDataBlock` 一次只吃 `8` 个 DataBlock，不是为了绕 `255` 上限。

---

## §5 两个陷阱的检查结果

### 5.1 陷阱一：`Sqrt` 拿到 `≤ 0`

**官方原文**：「如果 `src` 中的数值为非正数，可能会产生未知结果」。

**判决：归约后开方的地方，全部有守卫，不会拿到 `≤ 0`。**

| 站点 | 实参 | 守卫 | 会不会 `≤0` |
|---|---|---|---|
| `SqrtScalar(:67)` 的全部调用 | — | **`if (x <= 0.0f) return 0.0f;`** 然后 Newton 修正 `0.5*(y + x/y)` | **函数级已挡住** `[实测]`（读代码） |
| `:4642` `xn = SqrtScalar(Sm.GetValue(R0))` | `R0 = ReduceSum(‖A[k][k+2:]‖²)`，且 `:4636` 先把前 `k+2` lane 清 0 | 平方和 ⇒ `≥ 0` | 否 |
| `:6749` `tailNorm = SqrtScalar(tsum - tcorr)` | Kahan 补偿后的平方和 | 被 `SqrtScalar` 挡 | 否 |
| `:6750` `norm = SqrtScalar(sum - correction)` | 同上 | 同上 | 否 |
| `:5853/:5854` 同上（`M1DTriagUbF32`） | 同上 | 同上 | 否 |
| `:3571` `nrm = SqrtScalar(ss)`，`ss += z*z` | 平方和 | 同上 | 否 |
| `:5365` 同 `:4642` | 平方和 | 同上 | 否 |
| `:2351` `temp = SqrtScalar(nsq)`，`nsq += sq*sq` | 平方和 | 同上 | 否 |
| `:4038-4039/:3245/:6038-6039` `tf_sqrt(sacc)` | 平方和 | `tf_sqrt(:301)` 内部先走 `SqrtScalar(a.hi)`，再由 `:310` 判 | 否 |
| `:4222` `AscendC::Sqrt(lN, lT, np)` | `lT = Σ_i Vp[i]²`（行累加） | **无函数级守卫**，但 `lT` 由 `Mul`+`MulAddDst` 累加平方 ⇒ `≥ 0`；且 `:4223` 紧接 `AscendC::Max(lN, lN, lLo, np)`，`lLo = 1e-20`（`:4183`）⇒ 除零也被挡 | 否（但**是唯一没有函数级守卫的 `Sqrt`**，见下） |
| `:4045/:4063/:4084` 裸 `sqrt(dlt*dlt + e2*e2)` 等 | 平方和 | 无守卫 | 否（`≥0` 恒成立） |
| `:4311` `1.0f / sqrt(nn > 1.0e-20f ? nn : 1.0e-20f)` | 带地板 | **显式地板** | 否 |

**唯一的真实风险**（`[推导]`）：`SqrtScalar` 的守卫是 `x <= 0.0f`，**NaN 输入会让判定为假**（`NaN <= 0` 是 `false`）⇒ 进 `sqrt(NaN) = NaN` ⇒ 返回 NaN。这不是 `≤0` 的"未知结果"，而是 NaN 传播。但归约里的 NaN 只可能来自输入矩阵本身含 NaN/Inf，属输入校验范畴，不是归约形态引入的。

**`(a)+(b)` 阶的隐患（如实报，但不成立）**：任务书担心的"`‖z‖²` 因舍入变成负数"——在**纯平方和**下不会（每一项 `x² ≥ 0`，Kahan 补偿后也不可能翻负；我用 float32 跑了 2 000 组归一化列 + 1 600 组宽动态列，`s - c` 与 `s + c` 全部 `> 0`）。`[实测]`（hostsim 级 numpy 模拟，非真机）

### 5.2 陷阱二：`--cce-ftz` 默认 `true` ⇒ subnormal 静默清 `0`

**判决：没有任何归约"靠 subnormal 才正确"。** 但查出**两个相关的真事实**：

**(a) subnormal 在 kernel 里是被主动防范的，不是被依赖的。**

| 位置 | 写法 | 含义 |
|---|---|---|
| `:801` | `const float SAFMIN = 1.1754944e-38f;`（`M1DDsteqr`） | **最小正规数**，用于 `tst <= EPS2F*dm*dm1 + SAFMIN` 判分裂 |
| `:819` | `... * SqrtScalar(dm) * SqrtScalar(dm1) * EPS_F` | 尺度比较，不产生 subnormal |
| `:964-970` | `M1DDlaed6` 的 `smlnum/bignum` 缩放 | 主动把 `≤ small1` 的量缩到正规区间再算 |
| `:6932` | `nearest = 3.402823466e38f`（`FLT_MAX`） | 上界哨兵 |
| `:6941` | `if (largest <= 1.0e6f || ... )` | 阈值远离 subnormal |
| `:6964` | `if (down < 1.17549435e-38f) return;` | **显式拒绝进入 subnormal 缩放** |

`[推导]`：`:6964` 那行说明作者**已经知道** `down` 掉进 subnormal 区间会不可靠，并选择**放弃优化**而不是依赖它。⇒ `--cce-ftz` 清零不会改变这里的正确性。

**(b) 反向的风险存在：`ftz` 会把"本该很小的项"吞掉，而我们的归约里确实有"很小时必须正确"的语义。** 具体是 `:6907-6910` 的 Kahan `correction` 本身（量级 `~eps·|sum|`，`n=256`、`|sum|~1` ⇒ `~1e-8`，**远在正规数区间**），和 `:2749` 的 `tf_le(rho*|z_imax|, tol)` 判据（`tol ~ 8eps·mxv`，`mxv` 是 `max|d|,|z|`）。这两处都在正规数内，**不受 `ftz` 影响**。`[推导]`

**(c) 一个 subnormal-相邻的隐患（如实报，未证实）**：`PostMGS` 的闸门 `normSq > 1e-30f`（`:6479`、`:6517`）**低于最小正规数 `1.175e-38`？不是 —— `1e-30 > 1.175e-38`，安全。**但如果某列范数掉到 `1e-35`——那已经是 subnormal 边缘——`ftz` 会让 `normSq` 直接变 0，`:6479` 的 `normSq > 1e-30f` 为假 ⇒ **跳过归一化**（静默放弃）。这是 `ftz` 与这道闸门的交互，**要么是好事**（列已经完全坏了，归一化也救不回来），**要么是静默的数据丢失**（本来 `1e-30` 的列还有救）。`[推导]`，需真机验证 —— 但实测列范数偏差 `≤ 5.364e-06`，离 `1e-30` 有 24 个数量级，**现实中不可达**。

### 5.3 ★ 顺手查出的额外问题（不在任务书里，但和"归约"直接相关）

**(i) 同一份 Kahan 递推，文件里用了两种相反的最终补偿符号。**

| 位置 | 返回/使用 | 符号 |
|---|---|---|
| `:6749` | `SqrtScalar(tsum - tcorr)` | **`s − c`** |
| `:6750` | `SqrtScalar(sum - correction)` | **`s − c`** |
| `:6777` | `beta = 2.0f / (sum - correction)` | **`s − c`** |
| `:6809` | `corr = -0.5f * beta * (sum - correction)` | **`s − c`** |
| `:5853/:5854/:5881/:5902` | `M1DTriagUbF32` 同上 | **`s − c`** |
| `:6084` | `acc = tf_sub(tf_mk(sum), tf_mk(correction))` | **`s − c`** |
| **`:6432`** | `return (float)(s + c);` | **★ `s + c`** |
| **`:6446`** | `return (float)(s + c);` | **★ `s + c`** |
| **`:6467`** | `const float dot = (float)(ds + dc);` | **★ `s + c`** |
| **`:6506`** | `const float dot = (float)(ds + dc);` | **★ `s + c`** |

**哪个是对的？** `[推导]` 用可手算的例子定案：令 `s = 1`、`p = 1e-8` 连加 4 次。

```
迭代: y = p − c;  t = s + y;  c = (t − s) − y;  s = t
⇒ s = 1.000000000，c = −4.000e-08
⇒ s + c = 0.999999940   ← 离真值 1.000000040 差了 1e-7
⇒ s − c = 1.000000000   ← 误差 4e-8
⇒ 真值  = 1.000000040
```

**`s − c` 是对的**（`c` 存的是"丢掉的量"的相反数，`y = p − c` 就是把它加回来）。`[实测]`（numpy float32 复现，见下）

**实际影响量级（必须写清，避免夸大）**：`[实测]` 对 `n=256` 的归一化列做 float32 Kahan（500 组随机 + 500 组"单元素主导"退化），`|c|` 的最大值：

| 工况 | `max |c|` | `s+c` 相对 `s` 的偏移 `2|c|` |
|---|---|---|
| 归一化随机列（`‖x‖=1`） | `2.026e-08` | `4.05e-08` |
| 单元素主导的退化列 | `4.714e-08` | `9.43e-08` |

⇒ **`s + c` 的错最多贡献 `~1e-7` 的列范数偏差，而实测最坏偏差是 `5.364e-06`（`W571y_POSTMGS_TRIGGER_PROBE.md` §2.3）。差了约 `50` 倍。**

**⇒ 结论：这是一个真 bug（符号反了），但它是"化妆品级"的 —— 它不是 `5.364e-06` 的来源，也不威胁 `5e-5` 那道闸门的 `9.3` 倍余量。** 修它会让 `‖q_j‖²` 更准（偏差从 `+2e-8` 变成 `−2e-8` 量级），**不会**让 MGS 更不容易触发（因为触发看的是 `|‖q_j‖²−1|`，两者数量级相同）。**收益近似为零，不要为它单独开一轮提交。**

**(ii) `n=256` 的归约有 `254 × 255 ≈ 64 770` 深的串行依赖链。**

`:6734`/`:6742`/`:6766`/`:6799` 四条链都是"下一次迭代依赖上一次的 `sum` 和 `correction`"，且都标了 `volatile`（`[实测]`，grep `volatile float` 命中 `:6734 :6742 :5838 :5846 :6074 :6422 :6423 :6436 :6437 :6458 :6459 :6497 :6498`）。`volatile` 在标量侧的效果是**禁止寄存器缓存，每次读写都落 UB/内存**。⇒ 每条链的深度 `≈ 255`，`k` 循环 `254` 步，**同一 k 内的花树无法跨 k 重叠**（因为 `sum` 是 `volatile`，编译器不能重排）。`[推导]`

---

## §6 收益判决（**禁止乘 `11.8 ns`**）

> 免责声明先写：那个 `11.8 ns` 单价**从未被官方或第三方核实**（`LIT_ASCEND_VECTORIZE_PATTERNS.md` §「查不到」已记录 `GetValue`/`SetValue` 的 cycle 数查不到）。**本节一律只用"次数 / 指令条数 / 依赖链深度"表达收益，不出现任何 ns 或 µs 的换算。**

| 项 | 内容 |
|---|---|
| **形态 B（两次 `ReduceRepeat`）有几处** | **`0`** |
| 其中归约长度真是 `256` 的有几处 | **`0`**（形态 B 不存在，无从谈起） |
| **只有这些能承诺 `1.54×`** | **没有。`1.54×` 在本 kernel 上不适用，应明确排除** |
| 形态 A/G 有几处 | **A = `47`**（`n=256` 上活 `17`），**G = `6`**（`n=256` 上活 `4`），合计 `53` |
| **这些的收益能否用纯计数估算** | **能，但只能估"指令条数"，不能估时间**（见下） |

### 6.1 只能承诺"指令条数比"，不能承诺"倍数"

**唯一一坨值得改的是 `A1–A4`（`:6734-6808`，`M1DTridiagBulkF32`）。** 纯计数（`[推导]`，算式见 §3.1）：

| 口径 | 现在 | 改成向量归约后 | 比 |
|---|---|---|---|
| 循环迭代次数 | **`195 072`** | — | — |
| 带 Kahan 的归约项 | **`130 302`** | — | — |
| 标量乘加（每项 ~`5` 条浮点指令） | **`~651 510`** 条标量浮点指令 | — | — |
| 向量指令条数 | — | 每 `k` 步 `4` 个归约 ×（`1` `Mul`/`Duplicate` + `1` `ReduceRepeat`(repeat=`4`) + `1` 收尾折叠）≈ **`~12` 条/`k`**；`254` 步 ⇒ **`~3 048` 条** | **~214× 更少的指令** |
| 依赖链深度（同一 `k` 内） | **`255`**（`volatile` 串行） | **`~3`**（`Mul` → reduce(`4` repeat 内树) → 收尾） | **~85× 更浅** |

**⚠️ 这两个比数都不是"加速比"。** 原因：`ReduceRepeat` 的单位延迟是 `Add` 的 `2–5` 倍（官方原话），且 `ReduceRepeat` 的 `242 cycle` 是 **`shape=30000`** 的单指令成绩，**不知道 `shape=255` 的单指令成绩**（`LIT_ASCEND_VECTORIZE_PATTERNS.md` §「查不到」记录了这点）。**⇒ 只能说"指令条数下降两个数量级、依赖链深度下降一个半数量级"，不能说"快 X 倍"。**

### 6.2 `A5`（PostMGS 列范数）的真实收益形态

| 口径 | 值 |
|---|---|
| 归约次数/矩阵 | **`256` 次**（每列一次） |
| 每次长度 | **`256`**（`4` repeat） |
| 现在 | `256 × 256 = 65 536` 次 **GM 标量读** + `65 536 × 5` 条标量浮点 |
| 换成 `ReduceRepeat` **而不改布局** | 需要 `256 × 256` 次 GM 标量读 **不变**（源仍在 GM 且列不连续）⇒ **无收益** |
| 换成 §3.5 的**行累加范式**（`Qout` 留 UB，`Mul`+`MulAddDst` × `n` 行） | `256` 次归约 → **`1` 条 `Mul` + `255` 条 `MulAddDst`**（`np = 256` ⇒ `4` repeat/条）；**跨 lane 归约数 `0`**；GM 标量读 `65 536 → 0` |
| 前置条件 | `Qout` 必须在 UB。`M1DBacktransformGmVec(:6326)` 现在是逐行 `DataCopyPad` **直写 GM**，改成"留在 UB"要动反变换的落盘策略 |

`[推导]` ⇒ **`A5` 的收益是"把 `65 536` 次 GM 标量读变成 0"，那是本次审计里唯一可能"数量级"的收益，但代价是反变换的布局改动，不是"免费的 `1.54×`"。**

### 6.3 收益分级（只用计数/定性）

| 级别 | 站点 | 凭什么 | 风险 |
|---|---|---|---|
| **不适用** | `A1–A4` 的"`1.54×`" | 形态 B 不存在 | — |
| **可能数量级** | `A5`（改布局走行累加） | `65 536` GM 标量读 → `0`，跨 lane 归约 → `0` | 布局改动大；`A6` 同布局，但实测 0 触发 |
| **可能一个数量级** | `A1–A4`（改 `ReduceRepeat`） | `~651 k` 标量浮点 → `~3 k` 向量指令 | **精度会变；`:5295` 有 `tc12 → precision 0.999825` 判 WA 的前科** |
| **零风险但可能零收益** | `A7`、`A8`、`A11`、`A13`（max/min） | max 无舍入，向量化**逐 bit 等价** | `A11/A13` 在闸门后，命中率未知（§7） |
| **不值得** | `A15/A16`（`≤7`）、`A17`（`≤15`）、`A47`（`3`） | 长度不足以铺满一条向量指令 | — |
| **已是第一** | `F1`（`M1DDsecReduce`）、`F3`（`M1DWnormVec`）、`G5`、`G6` | 就是官方 `172 cycle` 的二分累加 / 零跨 lane 范式 | 无 |
| **禁令** | 任何形态 A 改向量时 | **必须用 `ReduceRepeat`/`ReduceDataBlock`，禁止用 `ReduceSum`** | 官方明说 `ReduceSum` 是软件仿真、"性能不及硬件指令" |

---

## §7 未证实清单

1. **`A11–A14`（`M1DExactSmallRowMode`）在判题数据上的命中率未知。** 这个函数只在 `n>50 && n<=256` 且三个闸门全过时才跑；`W571y_POSTMGS_TRIGGER_PROBE.md` 测的是同族的 `PostMGS` MGS 分支（0/544），**不是这个函数**。没有它的实测命中率，"`A13` 的 `1 024` repeat"就只是"如果跑了就有多长"，**不是"实际跑了多长"**。`[未证实]`
2. **`ReduceRepeat` 在 `shape ≈ 255` 上的单指令 cycle 数查不到。** 官方只给了 `shape=30000` 的 `242 cycle`。`n=256` 归约是 `repeatTime = 4`，它的 cycle 与 `242` 的关系**未知** ⇒ §6.1 的两个比数**只是指令条数比，不是加速比**。`[未证实]`
3. **"重复点数 71%" 的分母不明（任务书已声明另一路在查）。** 本报告**未使用**这个数字；§3.1 的 `130 302` 是按 `:6716` 的循环界独立算出来的，与那 71% 无依赖。`[独立核算]`
4. **`A5` 改成"行累加 + 留 UB"后 `n=256` 的输出是否逐 bit 不变，本文未验证。** `G5/G6` 的范式在 `aLine` 路径上被注释宣称为"逐 bit 等价"（`:4228`、`:4299`），但 `n=256` 走的是 `M1DBacktransformGmVec` + `PostMGSAndNormalizeColsGm`，**没有实证**。`[未证实]`
5. **`s + c` 的符号 bug 我只做了 hostsim 级（numpy float32）复现，没有真机验证。** 结论本身（`s − c` 才对）是数学定案，但"实际影响 `≤1e-7`"这个量级是用 numpy 模拟 `n=256` 列估的，**不是从真机 `PostMGS` 里量出来的**。`[实测/模拟]` + `[推导]`
6. **`--cce-ftz` 与 `PostMGS` 闸门 `normSq > 1e-30f` 的交互（§5.2c）只是推导。** 实测最坏偏差 `5.364e-06` 离 `1e-30` 差 24 个数量级，现实中不可达，**我没有构造出能触发的输入**。`[推导]`
7. **我没有核实 `A8 :6556` 的"每矩阵 1 次"** —— `M1DScaleAndDlaed0` 在 `M1DSolve2Gm(:6895)` 里被 `if (sub == 0)` 包着，`n=256` 时 `sub = 0` 恒成立（`nSub=1`），所以是 1 次。但 `M1DDlaed0` 是递归的，**`M1DScaleAndDlaed0` 本身是否递归**我没跟完调用链（`:6569` 调 `M1DDlaed0` → `:2975` 调 `M1DDlaed1` → `M1DDlaed3`；`Dlaed0` 的递归发生在 `:3058` 的 `spm1` 叶循环里，`M1DScaleAndDlaed0` 只在最外层调一次）。`[推导]`
8. **我没有跑 hostsim 或真机。** 本报告的全部结论来自：字节级校验 + `read` 通读 + `grep` 计数 + 一次 numpy float32 的 Kahan 符号复现。**没有任何 cycle / ns 数据。**

---

## §8 证据表

| 结论 | `file:line` | 计数/核对方法 |
|---|---|---|
| 目标文件 `367 396 B` / md5 `58DCFC50…` / `7 655` 行 / LF / 无 BOM | 整个文件 | `[System.IO.File]::ReadAllBytes` + `MD5.Create().ComputeHash` + `ReadAllText()` `[实测]` |
| **`ReduceRepeat` / `ReduceDataBlock` / `ReducePairElem` 各 `0` 命中** | — | `grep 'ReduceRepeat\|ReduceDataBlock\|ReducePairElem\|ReduceSum\|WholeReduceSum\|RepeatReduce\|PairReduce'` ⇒ 6 行（3 注释 + 3 调用）`[实测]` |
| `AscendC::ReduceSum` 共 `3` 处 | `:4637`、`:4711`、`:5223` | 同上 `[实测]` |
| `+=` 累加共 `126` 行，逐行过筛 | 见 §1.0 通道② | `grep '\+='` `[实测]` |
| `= 0.0f` / `tf_mk(0.0f)` 累加器共 `93` 行，逐行过筛 | 见 §1.0 通道③ | `grep '= tf_mk\(0\.0f\)\|volatile float .*= 0\.0f\|float [a-zA-Z]* *= 0\.0f;'` `[实测]` |
| `volatile float` 累加器 `13` 处（阻止寄存器缓存） | `:6734 :6742 :5838 :5846 :6074 :6422 :6423 :6436 :6437 :6458 :6459 :6497 :6498` | `grep 'volatile float'` `[实测]` |
| `n=256` 走 `M1DTridiagBulkF32` | `:6889-6890`（`n >= 128 && nSub == 1`） | 读 dispatch `[推导]` + `W571y_POSTMGS_TRIGGER_PROBE.md` §1 探针实测 `nSub=1` `[实测]` |
| `n=256` 走 `M1DBacktransformGmVec` | `:6912-6915`（`n > 50 && nSub == 1`） | 同上 |
| `n=256` 走 `PostMGSAndNormalizeColsGm` | `:6920`（`sub == 0`） | 同上 |
| `A1–A4` 归约项 `130 302` / 迭代 `195 072` | `:6716`（`k+2<n`）、`:6735/:6743/:6767/:6800`（循环界） | 解析求和：`Σ_{k=0}^{253}(255−k)=32 639`、`Σ(254−k)=32 385`、`+32 639`、`+32 639`；迭代 `32 639+32 385+65 024+65 024` `[推导]` |
| `SqrtScalar` 有 `x <= 0 → 0` 守卫 | `:67-71` | `read` `[实测]` |
| 唯一的裸 `AscendC::Sqrt` 其后紧跟 `Max(lN, lN, 1e-20)` | `:4217-4224`、`:4183` | `read` `[实测]` |
| `SAFMIN = 1.1754944e-38`（最小正规数，主动防 subnormal） | `:801` | `grep` + `read` `[实测]` |
| `down < 1.17549435e-38 → return`（显式拒绝 subnormal 缩放） | `:6964` | `read` `[实测]` |
| Kahan 最终补偿用 `s − c` | `:6749 :6750 :6777 :6809 :5853 :5854 :5881 :5902 :6084` | `grep 'sum - correction\|tsum - tcorr\|tf_mk(sum), tf_mk(correction)'` `[实测]` |
| Kahan 最终补偿用 `s + c`（**符号相反**） | `:6432 :6446 :6467 :6506` | `grep 's \+ c\|ds \+ dc'` `[实测]` |
| `s − c` 才对（`1 + 4×1e-8` 手算 + numpy float32 复现） | — | `s+c = 0.999999940`、`s−c = 1.000000000`、真值 `1.000000040` `[实测]` |
| `|c| ≤ 4.7e-08`（`n=256` 归一化列，1 000 组） | `:6421-6447` 语义 | numpy float32 模拟 500 随机 + 500 单元素主导 `[实测/模拟]` |
| PostMGS MGS 分支实测 `0/544` 矩阵触发、最坏 `|‖q‖²−1| = 5.364e-06` | `:6495-6513` | 引自 `W571y_POSTMGS_TRIGGER_PROBE.md` §1/§2.3（探针版 md5 `1d6e2077…`，`W`/`V` 逐位相同）`[实测]` |
| PostMGS 自身 `677 888` 次 GM 标量访问/判题格（占 5.447 M 的 `12.44%`） | `:6490-6526` | 同上 §3.2 `[实测]` |
| `:5295` 有"标量→向量归约改写导致 `tc12` 精度 `0.999825` 判 WA"的实测前科 | `:5295-5296` | `read` 原文 `[实测]` |
| `M1DDsecReduce` 是 6 级二分树 | `:1442-1481`（`:1445` `for (s = 32; s >= 8; s >>= 1)` + 标量 `4/2/1`） | `read` `[实测]` |
| `M1DSturmScan` 是 `h/2` 折半树 | `:4410-4420` | `read` `[实测]` |
| `M1DWnormVec` 是 VEC 树 + 8 标量 | `:2344-2350` | `read` `[实测]` |
| `G5/G6` 的"行累加、零跨 lane 归约"范式 | `:4301-4304`、`:4217-4224` | `read` `[实测]` |
| `reduceTime` 上限 `255` / 一条指令 `= 8` DataBlock `= 64` float | — | 引自 `LIT_ASCEND_VECTORIZE_PATTERNS.md` 第 13 条与 §「`repeatTime ∈ [0,255]`」`[实测/官方]` |
| 官方 `172` vs `242` cycle、`13.00/13.94/8.44 µs`、`1.54×`、"归约延迟是 Add 的 2–5 倍"、"`ReduceSum` 软件仿真" | — | 任务书输入；`LIT_ASCEND_VECTORIZE_PATTERNS.md` 证据表第 24 行（`asc.gitcode.com` `low_latency_instruction.html`）`[官方]` |
| `GetValue`/`SetValue` 的 cycle 数查不到 ⇒ 禁止乘 `11.8 ns` | — | `LIT_ASCEND_VECTORIZE_PATTERNS.md` §341-346 `[实测：查不到]` |

---

### 最后一句真话

**`1.54×` 对我们不适用，请从收益清单里划掉。** 它优化的是"已经把归约写进向量指令"的代码；我们的 `n=256` 归约**一条向量归约指令都没有**，全部是 `volatile` 串行 Kahan 标量循环（`A1–A4`，每矩阵 `130 302` 项）。真正该做的不是"两次 `ReduceRepeat` 换一次 `ReduceDataBlock`+一次 `ReduceRepeat`"，而是"**串行标量 Kahan → 向量归约**"，但那条路在 `:5295` 有真机判 WA 的前科，**必须先过精度闸**。而**唯一可能拿到数量级收益、且不动精度的候选**是 `A5`（PostMGS 列范数）走 `G5/G6` 的行累加范式 —— 前提是把 `Qout` 留在 UB，那是布局改动，不是"免费"。
