# w447-laed4batch —— laed4 批式（特征值铺到向量 lane）原型

**状态：本地「验证通过 + 过闸门 + 打包完成」，按要求*未提交*真机。**
**当前 est 收益为负（n=64 +7.88%），批式主循环 0 列收敛 ⇒ 这是 S1 骨架验收，不是可提交候选。**

- 基座 = **`w444-wnorm-only`**（280 117 B / 6 559 行；真机 12/12、954 576 µs 那一发）。
- 本次变体 `w447-laed4batch`：**307 096 B / 7 041 行，diff +494 / −12**。
- kernel md5 = **`fa67a607789c41643b7c4951e0e4593b`**（打包目录同 md5）。
- 开关：`kLaed4Batch`（一行）+ `kLaed4BatchN = 32` / `kLaed4BatchK = 64` /
  `kLaed4BatchIt = 64` / `kLaed4BatchMinK = 8`。**关掉 ⇒ 与 w444 逐字节相同**
  （两条证据：`make_w447.py --no-batch` 产出的就是 w444 原文；
  另一条是运行期把 `M1DLaed4BatchNb()` 强制 `return 0`，
  UB 计划仍是新计划，输出仍逐字节相同 ⇒ 新计划无害）。

## 0. 做了什么（S1 目标形态）

`M1DDlaed3` 里「`for (j = 1; j <= k; ++j) M1DDlaed4(k, j, ...)` 逐列串行」换成
一次处理 `nb` 列：

- **lane 维 = 特征值序号 j**（batch ≤ 32，8 的倍数），**另一维 = 归并规模 k**（约简维）。
- 每个 lane 自带 `(i, base, tau, 上下界, 上次 w, 组织/开关位)`，`d_j - λ`、`psi/dpsi`、
  `phi/dphi`、收敛判据、`DELTAB` 列全部一次算一组 lane；
- lane 收敛即在本批里写 `DB[j]` 与 `DELTAB(:,j)`；**不收敛的 lane 逐个退回标量
  `M1DDlaed4`**（第 3 节解释了为什么现在*全*退）。
- 下游接口未动：`DB` / `Qb`(=DELTAB) / `dv` 的写入口径与标量完全一致，
  `M1DDlaed6`、`laed4_setup`、`wnorm`、GEMM、后处理一行未改。

### UB 账（`tSec` 一块，不与 `gtile` 抢）

tile = `2k` 行增量平面 + `26` 个 lane 宽平面（`iiv,nii,cvh,cvl,zr,etah,etal,r0..r3,s0..s2`
共 14 + 6 个累加器 ×(hi,lo) = 12），一层 `nb` 个 float：

```
 floats = (2k + 26) * nb        lin: [0,k*nb)=dLo, [k*nb,2k*nb)=dHi, 之后 26 个平面
 acc[a] = (2k + 14 + 2a) * (nb/8)           （单位 = 8 float，见第 2 节对齐口径）
```

- n=64 / k=64 / nb=32：**4 928 float = 19 712 B**（`tSec` 实给 4 936 float）；
- 计划：`secWant = max(dv 需求, lbWant) + 8`，`lbWant = (2·min(n,64) + 26)·32`；
- 复算 n=8..299 全表：都塞得下；**最紧是 n=50，还能剩 1 808 B**
  （`EIGH_UB_USABLE = 188 416`）。hostsim 全形状扫描无 `[UB-OOB]`。

## 1. 改动清单（`w447-laed4batch/linalg_eigh.cpp` 行号）

| 行 | 内容 |
|---|---|
| 2170–2186 | 注释 + `kLaed4Batch / kLaed4BatchN / k / MinK / It` 常量 + `kLbIIV..kLbS2` 平面号 |
| 2188–2200 | 平面号 ↔ 偏移：`kLbSlots = 26`，`kLaed4Big = 1e30f`（壳外面元打掩码用） |
| 2262–2282 | `M1DLaed4BatchNb(k, gsec)`：`8 ≤ k ≤ 64`、`nb = 32→24→16→8` 里取第一个放得下的 |
| 2284–2400 | `M1DLbAcc`（TwoFloat 向量化累加）/ `M1DLbBuild`（两条壳的行 → 平面，壳外面元打 1e30） / `M1DLbSums`（低/高壳各一遍，`Div/Mul/Mul/Adds/Mul` + 6 路累加） |
| 2402–2692 | **`M1DDlaed4BatchAll(...)`**：按 `nb` 一档一档往下走，块内 = 逐 lane 建状态 → 中点先算一遍壳与和 → 逐 lane 二次式定 `tau/dltlb/dltub/orgati` → 权重斜坡 → 重铺壳 → `for (it = 1; it <= 64; ++it)` 向量化牛顿/割线（含 `swtch3`/`laed6` 判定、eta 钳位、几何平均、`dvUpdate` 同款增量）→ 写出口 |
| 2773–2776 | 3 行 guard：`// [W447]` / `if (dv.ub == nullptr && (lbNb = M1DLaed4BatchNb(k, gsec)) > 0) { M1DDlaed4BatchAll(...); } else {` / `}` |
| 2777–2802 | 标量逐列原循环，**逐字节未动**（成为 else 分支） |
| 6712–6740 | UB 计划：`lbWant / secWant = max(dv, lb)` 与 `gsec` 的给出条件 |
| 6789 | `gsec = (secFits || lbFits) ? &tSecV : nullptr` |

- 事件/旗标：`SetFlag/WaitFlag` **182 → 190**（+2 `S_V` +2 `V_S`，全 `EVENT_ID7`，
  逐项配对、与既有 id 无冲突）。`EVENT_ID0..6` 计数未变。
- `Process()` 的其余分支、tiling、workspace、`kSmlsiz`/D&C 树、`M1DDsteqr` 全部未动。

## 2. 三条审计（生成器自带断言，全 PASS）

**A1a 对齐**：`work/w436/alignscan.py` 全文 **0 违规**。
**A1b 独立 8-float 扫描**（因为 `k*25` / `r*n` / `dv.hi+j` 这类表达式 alignscan 看不见）：
口径 = 偏移一律以 **8 个 float 为单位**记账（`mb = nb >> 3`），VEC 算子一律写成
`m[8 * <整数标识>]`，逐 lane 访问写成 `m.GetValue(8 * ident + l)`。
`m[8*ident]` 里 `8` 保证基址必为 8 float 倍数；`+ l` 只在标量 `GetValue/SetValue` 上出现，
不参与 VEC 基址。结果：**35 处 VEC 张量参数、30 处 lane 访问，全部 `8 * ident`，0 违规**。
25 不是 8 的倍数，所以任何 25 宽的叶子行都要补成 32 —— 本变体没有任何 25 宽的行。

**A2 旗标**：见上，190/190，`(kind,event)` 直方图逐项可对，set/wait 相邻成对。

**A3 UB**：按 `m1/aub/qub/ii/qb/sz/sv/sp` 模型独立复算 n=8..299，逐点断言
`secBaseB + secWant*4 <= 188 416`，最紧 n=50 剩 1 808 B。

**A4 回滚**：把插入块 + 3 行 guard 删掉、其余原样 ⇒ **与 `w444-wnorm-only` 逐字节相同
（280 117 B）**，生成器每次跑都断言。

## 3. 精度（vs `w444-wnorm-only` 同输入，2 seed 共 62 组对拍）

| case | λ 相对 | λ 绝对 | λ 谱归一 | max\|ΔV\| | orth 基线/本变体 | λ 元素错误 | el1(1e-4) 基线/本变体 |
|---|---:|---:|---:|---:|---:|---:|---:|
| n=256 b1 u0 | 0 | 0 | 0 | 0 | 1.54e-05 / 1.54e-05 | 0 / 0 | 34289 / 34289 |
| n=256 b4 u0,u1 | 0 | 0 | 0 | 0 | 1.56e-05 / 1.56e-05 | 0 / 0 | 132775 / 132775 |
| n=200 b2 u0,u1 | 0 | 0 | 0 | 0 | 1.20e-05 / 1.20e-05 | 0 / 0 | 40979 / 40979 |
| n=128 b1 u0 | 0 | 0 | 0 | 0 | 8.08e-06 / 8.08e-06 | 0 / 0 | 7928 / 7928 |
| n=64 b1 u0,u1 | 0 | 0 | 0 | 0 | 4.21e-06 / 4.21e-06 | 0 / 0 | 1854 / 1854 |
| n=50 b3 u0,u1 | 0 | 0 | 0 | 0 | 3.40e-06 / 3.40e-06 | 0 / 0 | 3750 / 3750 |
| n=15/16/20/25（6 组） | 0 | 0 | 0 | 0 | 相同 | 0 / 0 | 相同 |
| n=26..50 kcS 四档扫描（15 点） | 0 | 0 | 0 | 0 | 相同 | 0 / 0 | 相同 |
| n=51..256 扫描（9 点） | **bit 相同** | — | — | worst 1.86e-07（n=51） | 相同 | 0 / 0 | 相同 |

- **62/62 组对拍 λ 逐位相同**；`inert (n≤25) 逐字节 12/12`；
- **worst max\|ΔV\| = 1.863e-07**（n=51，唯一有 1 ulp 级差异的点；门槛 1e-5，平台 5e-3）；
- `orth` worst **1.56e-05 = 基线**（未变差）；`lam` 元素错误 **0**（工具行 `0/50`）；`el1` **逐例相同**；
- 验后结论：`RESULT: 0 violation(s) -> PASS`。

## 4. est（38 相位插桩，`work/w447/out/cmp_w447.md`）

| case | 全核 est | 折合 ms | 说明 |
|---|---|---|---|
| n=256 b4（tc03/tc09） | 90 138 216 → **90 138 216（±0.00%）** | 274.0 → 274.0 | 本变体不介入（`dv.ub != nullptr`，见 §5） |
| n=200 b2（tc06/tc12） | 38 821 709 → **38 821 709（±0.00%）** | 172.0 → 172.0 | 同上 |
| n=128 b1 | 7 276 182 → **7 276 182（±0.00%）** | 非评分档 | 同上 |
| **n=64 b1（tc02/tc08）** | 3 816 037 → **4 116 708（+7.88%）** | **57.5 → 62.0（+4.5）** | 批式介入，**全列退回标量 ⇒ 纯开销** |
| n=50 b3（tc05/tc11） | 15 675 031 → **15 675 031（±0.00%）** | 31.0 → 31.0 | 该路径未拿到 `gsec` |

- 12-case 投影：**+2×4.5 = +9 ms（+0.8%）**，纯负收益。
- 迭代计数（关键）：n=64 三处归并共 128 列，**本批内收敛 0 列**，127 列在写出口退回
  `M1DDlaed4`（另 1 列是 `i==k` 边界列，规则上就退回）。
  即 `4_e4_laed4EvalILess` 计数与基线**完全相同**，多出来的 319 231 est
  全部是批式自己的 `1_i`/`4_a` 类向量开销 —— 落在 `2_e_merge_dlaed1` 相位里。

## 5. 卡在哪 + 下一步（重要）

S1 的**框架**（lane 状态、向量化 `d_j-λ`、向量化 `psi/dpsi`、逐 lane 判据、
退回标量、写出口、UB/对齐/旗标审计、回滚口径）已经全部就位且**逐位正确**，
但**「lane 在批内收敛」这一步还没跑通**：所有非边界列都在 64 次迭代内被判为不收敛。

定位到的事实（`[S]`/`[LN]` 探针）：
- 边界列 `i==1` 与 `i==k` **必须**退回标量 —— 一度让 `i==1` 在批内解，
  n=127 直接 127 个 λ 全 NaN、V 全 inf（错一个 λ 就把 `wnorm` 的归一化分母打成 0，
  再沿 `Qb` 传染整片 V）。这条已作为硬规则写进 lane 状态机。
- 中间列：`tau` 会停在上下界之一（`dltlb`/`dltub` 塌缩）之后 `w` 继续变小到 1e-14，
  但批内判据没有接受它，于是走到 64 次上限退回标量。
  ⇒ **下一步**：把「区间塌缩」与「接受」的先后顺序对齐标量（标量先过
  `tf_abs2(w).hi <= eps*erretm.hi` / `M1DDsecConverged` 才弃线），
  并在同一 lane 上逐迭代打印 `(|w|², eps·erretm, tau, dltlb, dltub)` 与标量同列对照，
  确认 1 次迭代时两者 `psi/phi/erretm` 是否逐位一致（此前实测 `psi` 已逐位一致）。

另外两条已知边界：
- `dv.ub != nullptr`（n ≥ 128）时批式 tile 与 `DeltaV` 的平面**同一块 UB**（没有第二块预算），
  目前直接不介入；要在 n≥128 用批式，得把 tile 挪进 `gtile` 的死区（n23/n12 GEMM 之后）。
- `M1DDlaed4BatchAll` 的 lane 状态在栈上约 3.2 KB（7×`TwoFloat[32]` + 6×`int64_t[32]` + 3×`bool[32]`），
  上真机前应改到 UB 或收紧到 `nb` 实际值。
- S2（把 `M1DDlaed6` 的 rho/w 修正、`laed4_setup` 的 `dvUpdate`/`DELTAB` 增量也并入批）
  **未做**，按任务要求留到 S1 出数之后。

## 6. 复现命令

```powershell
$env:PYTHONIOENCODING='utf-8'; cd D:\cann2026
py -3 work\w447\make_w447.py                      # 生成 + A1a/A1b/A2/A3/A4 四条审计
py -3 work\w447\verify.py --seeds 12345,7         # 2 seed × 25 形状对拍（含 n=26..50 kcS 扫描）
py -3 work\w447\gen.py w447-laed4batch ws447      # 相位插桩副本
py -3 work\w447\est.py --var w447-laed4batch --sub ws447 --tag w447 --ref-sub ws447
py -3 work\w447\cmp.py                            # 与 counts_w444.json 比 est
py -3 work\w95\presubmit.py "cann-eigh-w27\eigh\variants\w447-laed4batch" --expect=12 --expect-plat=8
py -3 work\w447\pack.py                           # -> work\w447\project
```
