# eigh oracle —— Ascend C `linalg_eigh` kernel 的基准值 + 对拍脚本

给**实现者**用的一页纸。目标：你在 PC 上就能判定自己的 kernel 是否满足**判题的**三项判据，
不必上云、不必逐元素比特征向量、不会因为"符号/顺序/简并"这种自由度把自己判挂。

---

## 0. 三条命令（照抄即可）

在 PowerShell 里：

```powershell
cd D:\cann2026\ref\tools\eigh_oracle

# ① 生成基准值：12 个判题格 × 5 个数据族 = 60 个 fp64 golden（约 4 秒）
py -3 gen_golden.py --out $env:TEMP\oracle --shapes all --family all --emit-input-bin

# ② 证明这个 checker 有效（13 组"故意做错"的数据，全部按预期 PASS/FAIL）
py -3 selftest.py

# ③ 对拍：golden vs 你的 kernel 输出（dump 契约见 §2）
py -3 compare.py --golden $env:TEMP\oracle\tc02_n064_b4_u1_cluster.npz `
                 --kernel   $env:TEMP\judge_out.bin
```

自洽性检查（连 golden 自己都过不了就别用它判 kernel）：

```powershell
py -3 compare.py --golden $env:TEMP\oracle\tc02_n064_b4_u1_cluster.npz --kernel self
```

退出码：`0` = 全 PASS（含薄余量），`1` = 有 FAIL，`2` = 输入/格式错误。可直接挂 CI。

---

## 1. **你不需要给 kernel 加任何 dump 代码**（先看这一节）

`tools\hostsim\run.py` 的 `build_and_run(variant, n, batch, uplo, mode, seed, out, blocks)`
**已经**把 `A` / `W` / `V` 落盘到 `out` 指向的文件（`run.py:138-144` 跑 exe，`host_main.cpp`
负责写盘；`run.py:147-157` 的 `load_out()` 是读端）。`judge.py:100-105` 一直在用这条通道。

所以最短路径是：**让 judge.py 跑一次，再拿它留下的 dump 去对拍**。因为 oracle 的数据与
judge.py **逐位同源**（§4），`judge.py` 生成的矩阵就是 golden 里那一个矩阵：

```powershell
# n=64 / batch=4 / UPLO='U' / cluster 族，单点模式（--n 走 judge.py:123-124 的分支）
py -3 D:\cann2026\tools\hostsim\judge.py D:\cann2026\ref\big2 `
      --n 64 --b 4 --uplo 1 --families cluster
# → 它会写 %TEMP%\judge_out.bin（judge.py:101），这就是 kernel 的 A/W/V dump

py -3 compare.py --golden $env:TEMP\oracle\tc02_n064_b4_u1_cluster.npz `
                 --kernel   $env:TEMP\judge_out.bin
```

> 注意 `judge.py` 的形状表在 `:126-127` 上是**错的**（n=64 的 batch 写成 1、n=200 写成 2），
> 所以要么用上面的 `--n/--b/--uplo` 单点模式显式指定 batch，要么接受 `--lenient`
> （见 §6 第 5 条）。oracle 自己一律用正确表：`(16,1)(64,4)(256,4)(15,1)(50,3)(200,3)`。

想批量跑（每个格子一份 dump，不用改 kernel 源码）的话，用下面这段：

```powershell
$env:EIGH_MATRIX_FILE = "$env:TEMP\oracle\bin\tc03_n256_b4_u0_tight.bin"   # ← gen_golden --emit-input-bin 产出
py -3 -c "import sys,os;from pathlib import Path;sys.path.insert(0,r'D:\cann2026\tools\hostsim');import run;ok,m=run.build_and_run(Path(r'<你的变体目录>'),256,4,0,9,0,Path(os.environ['TEMP'])/'k.bin',blocks=min(4,40));print(ok,m[:400])"
py -3 compare.py --golden $env:TEMP\oracle\tc03_n256_b4_u0_tight.npz --kernel $env:TEMP\k.bin
```

`EIGH_MATRIX_FILE` + `mode=9` 是 `host_main.cpp` 的"从文件读矩阵"开关；`blocks` 必须传
`min(batch,40)` 才与判题一致（`judge.py:102`，见 §6 第 6 条）。

---

## 2. dump 契约

> ⚠️ **两个方向的文件格式不一样，别混**：
> **输入**（`EIGH_MATRIX_FILE` → kernel）是**无头**的 `float32[batch][n][n]`
> （`judge.py:99` 的 `mats.tofile()`；`host_main.cpp:120` 直接 `fread(n*batch*n)`）；
> **输出**（kernel → dump）**有 8 字节头**。`gen_golden.py --emit-input-bin` 产出的是**输入**方向。

### 2.1 输入侧：`EIGH_MATRIX_FILE`（无头）

`float32 A[batch][n][n]`，行主序，**没有头、没有 magic**，文件长度 = `4·n²·batch`。
`gen_golden.py --emit-input-bin` 写的就是这个（`<out>/bin/<cell>.bin`，逐位等于 golden 的 `A_in`）。

### 2.2 输出侧：hostsim 原生 `.bin`（**已存在，无需改 kernel**）

little-endian，裸二进制，无 magic：

| 偏移 | 类型 | 内容 |
|---|---|---|
| 0 | `int32 n`, `int32 batch` | 8 字节头 |
| 8 | `float32 A[batch][n][n]` | 行主序。**这是 kernel 跑完之后的 A 缓冲**，可能已被当作工作区覆盖 |
| +4·n²·batch | `float32 W[batch][n]` | 特征值，**必须升序** |
| +4·n·batch | `float32 V[batch][n][n]` | 行主序，`V[i][j]` = 第 j 个特征向量的第 i 个分量 ⇒ **第 j 列是特征向量 j** |

文件总长 = `8 + 4·(2·n²·batch + n·batch)`。`compare.py` 会自动识别并容忍尾部多余字节。

布局的权威出处（都已在本仓库核对过）：
- 写出端：`ref\big2\op_kernel\linalg_eigh.cpp:7276-7282` —— 第 `r` 行整行连续写 `gV[r*n]`，
  `gV[r*n+c] = gmQ[r*n+c]`（GM 路径；UB 路径 `:7112/:7132` 同构）。GM 侧没有转置。
- 判据端：`judge.py:79-82` —— `W` 与**升序** `eigvalsh` 逐元素比、用 `(V*W)@V.T` 重构
  ⇒ **`W` 必须升序，`V` 的第 j 列必须对应 `W[j]`**。
- 读写端：`host_main.cpp` 写、`run.py:147-157` `load_out()` 读、`judge.py:105-108` 用。
- `uplo=0` 只读下三角：判题侧就是这么喂的（`judge.py:64-67` 把**上三角填 1e6 垃圾**，
  再用 `tril(A_in)+tril(A_in,-1).T` 还原 `A_eff`）；kernel 若读了上三角，残差会到 1e6 量级。

### 2.3 备选：`.npz`（跨平台/自己造数据时用）

```python
np.savez("k.npz",
         W = W,            # (batch,n) 或 (n,)      必需
         V = V,            # (batch,n,n) 或 (n,n)    必需
         d = d, e = e, Q = Q,   # 可选：扩展 dump，见 2.4
         A = A)            # 可选：输入回显，只用于诊断
```

### 2.4 可选扩展：三对角化前端 `(d, e, Q)`

如果 kernel 顺手把**前端**产物（三对角 d、次对角 e、累积正交因子 Q）也 dump 出来，
`compare.py` 的 D1 诊断会从"用 (Λ,V) 近似"升级成**真正的** `‖T−QᵀAQ‖/‖A‖`，
能一眼区分"前端错"和"后端错"。**不改也不影响三项判据的判定。**

---

## 3. golden `.npz` 格式（`gen_golden.py` 产出）

| key | 形状 / 类型 | 含义 |
|---|---|---|
| `A_in` | `(n,n)` float32 | 与 judge 喂给 kernel 的输入**逐位相同**（未选中三角 = 1e6 垃圾） |
| `A_eff` | `(n,n)` float64 | 按 UPLO 镜像后的**完整**对称阵 —— 判据 C3 的分母/被减数用它 |
| `lam` | `(n,)` float64 | 基准特征值（升序，WY 前端 + 稠密三对角后端） |
| `lam_scipy` | `(n,)` float64 | `scipy.linalg.eigh(A_eff)` 的结果（审计用，`--lam-ref scipy` 可切） |
| `V` | `(n,n)` float64 | `V[:,j]` = 第 j 个特征向量 |
| `d,e` | `(n,)`,`(n-1,)` | 三对角产物（**无规范自由度，可直接对拍**） |
| `Q` | `(n,n)` | 前端累积正交因子，`T = Qᵀ A Q` |
| 元数据 | 标量 | `tc/n/batch/uplo/uplo_name/family/seed/garbage/panel_b/gen_version/dtype/input_dtype` |
| 指标 | 标量 | `tridiag_res/frontend_orth/orth/rec/max_dlam_vs_scipy/...` |

**kernel 输入 = `np.repeat(A_in[None], batch, 0).astype(np.float32)`**（judge.py:97 的做法；
batch 内每片是同一个矩阵）。`--emit-input-bin` 会把它写成 §2.1 的**无头输入格式**（`<out>/bin/<cell>.bin`，32MB 级，慎用）。

---

## 4. golden 与 judge.py 是同源的（逐位）

- `oracle_data.make_A()` 是 `judge.py:33-72` 的**逐行照抄**（每段都标了行号）。
- `gen_golden.py` 每次启动都跑一遍自检：直接 import `judge.py` 的 `make_A`，对
  `4 个 n × 5 个族 × 2 个 uplo × 1 个 seed = 40 组` 做 **bit-for-bit** 比较
  （`A_in` 按 `uint32` 位型、`A_eff` 逐元素 `==`）。当前结果：**40/40 逐位相同**。
- 判据常数也一样：`ATOL = RTOL = 1e-4`（`judge.py:29`）。

所以"本地 PASS、云上 FAIL"不会来自数据或判据口径，只可能来自 kernel 本身或 `blocks` 配置。

---

## 5. 输出怎么读

```
batch lam_bad    max|Δλ|    λ/门限       ‖VᵀV−I‖    正交/门限      重构/‖A‖     重构/门限     tridiag   分级
0     0          1.25e-06   0.00359    7.62e-06   0.0762     1.13e-06   0.0113    1.06e-06  PASS_MARGIN_OK
```

- 三项判据（判题原文，与 `judge.py:80-88` 同式）：
  - `λ/门限` = `max_i |Δλ_i| / (1e-4 + 1e-4·|λ_ref,i|)`，**≤1 才算过**
  - `正交/门限` = `‖VᵀV−I‖_F / 1e-4`
  - `重构/门限` = `(‖A_eff − VΛVᵀ‖_F / ‖A_eff‖_F) / 1e-4`
- 分级：**`FAIL`**（任一项 >1）／**`PASS_THIN_MARGIN`**（全过但最紧项余量 <3×）／
  **`PASS_MARGIN_OK`**（余量 ≥3×）。**别把 THIN 当稳过**，理由见 §6 第 8 条。
- 两项内部诊断（不参与判定）：
  - `tridiag_res` = `‖T−QᵀAQ‖_F/‖A‖_F`；有扩展 dump 时用 kernel 自己的 (d,e,Q)，否则退化成
    `‖Λ_ker − V_kerᵀ A V_ker‖_F/‖A‖_F`。
  - `min|列匹配|` = `min_j max_k |v_ker,j·v_ref,k|`；`min|简并子空间|` = 逐简并簇的
    `σ_min(V_refᵀ V_ker)`。**后者才是能判的，前者只做提示。**

`--json -` 输出机器可读结果（stdout 出 JSON、人读表格走 stderr），`--json out.json` 写文件。

---

## 6. 十个最容易误判的坑

1. **拿 dump 里的 `A` 当 `A_eff`。** dump 里的 A 是 kernel 跑完的缓冲，常被当工作区。
   判据必须用 golden 的 `A_eff`（由**输入**按 UPLO 镜像得到）。`compare.py` 已这样做，
   并且会额外打印 `dump 里的 A 与 golden 输入逐元素相同比例` 作为喂料正确性的旁证
   （100% = 你喂的是对的矩阵；0% 且形状对 ⇒ 你可能喂错了，或者 kernel 复用了 A）。
2. **UPLO='L' 只镜像一次。** 半存输入必须 `A_eff = tril + tril(-1)ᵀ`；UPLO='U' 则
   `triu + triu(+1)ᵀ`。忘了镜像，垃圾 1e6 会让残差直接到 **2.19** 量级。
3. **逐元素比特征向量。** 列的**整体符号**是自由的（不同实现对同一列可以取反；`big2` 里
   根本没有做符号归一），简并子空间内还能任意正交旋转。逐元素比会把**正确**的
   kernel 判死。`selftest` 的 06/10 两组就是在守这条。
4. **比 blocked WY 的 `W`。** `W` 有规范自由度 `W → W + V·S`（S 反对称）：两次实现可以差
   100%，而秩 2b 更新 `V₂W₂ᵀ + W₂V₂ᵀ` 差 2e-16。要对拍就比 `V₂W₂ᵀ+W₂V₂ᵀ` 或直接比 `d, e`。
   （出处：`W571x_WY_FORMULA.md` §2.6）
5. **用错形状表。** `judge.py:126-127` 与 `run.py:55-59` 的 batch 是错的：n=64 应为 **4**
   （错表 1，D 差 4×），n=200 应为 **3**（错表 2，D 差 1.5×）。判分分母 `D = batch·n²`，
   推导见 `W571_JUDGE_PROTOCOL.md:209-216`。oracle 一律用正确表。
6. **相信本地性能数字。** `judge.py:102` 是 `blocks = min(batch, 40)`，batch=3 时本地只开
   3 核 ⇒ 本地耗时不可信；但**正确性 PASS 可信**（判据与核数无关，只是数值路径可能微差）。
7. **把 `plat` 当判据。** `run.py:279` 的 `plat = fin && lam_err≤1e-4 && pr_raw≥1−1e-12`
   里那条 `pr_raw` 是**逐元素全等**，比题面严得多。`plat=false` 而三项判据全过是**正常的**。
   `run.py:265-268` 的注释把「题面判据」与「平台代理」明文分开（前者代码在 `:272-278`）；
   `run.py:51` 的 `RTOL=ATOL=5e-3` 只用于逐元素贴进度诊断（`:199-200`/`:207`），**不是判据**。
8. **把 `PASS_THIN_MARGIN` 当稳过。** 实测（big2，60 格）：`scaled`（‖A‖~1e3）与 `laplacian`
   族在 n=50/200/256 上 λ 余量只有 **1.3~1.6×**；n=256 的 `‖VᵀV−I‖` 到 **2.3e-5**（判据的
   0.23×）。重根谱会直接顶到 1e-4 以上 —— 想稳，末尾必须做一次正交化。
9. **NaN 被当"零误差"。** 老代码里 `np.isclose(NaN, x)` 返回 False，某些比较链会把它静默
   吞掉。`compare.py` 对非有限输出**硬失败**（`selftest` 第 12 组守着）。
10. **以为 batch>1 能抓 batch 下标 bug。** judge 的 batch 是**同一份 A 复制 batch 份**
    （`judge.py:97`），所以切片下标写错也看不出来。要专测这个，用
    `gen_golden.py --vary-per-batch`（每片不同矩阵；**非判题同源**，只用于排查）。

---

## 7. 常用参数

```powershell
# 只生成某几个格 / 某几个族
py -3 gen_golden.py --out $env:TEMP\oracle --shapes 64,256 --family cluster,tight
py -3 gen_golden.py --out $env:TEMP\oracle --shapes tc:2,8   --family random

# 换 seed（判题默认 12345）
py -3 gen_golden.py --out $env:TEMP\oracle --seed 777

# 对拍时看细节
py -3 compare.py --golden ... --kernel ... --json -          # JSON 到 stdout
py -3 compare.py --golden ... --kernel ... --lam-ref scipy    # 用 scipy 的特征值当基准
py -3 compare.py --golden ... --kernel ... --deg-gap 1e-4     # 简并簇阈值（默认 1e-5）
py -3 compare.py --golden ... --kernel ... --lenient          # batch 不一致时只比前 min 片
```

---

## 8. 文件

| 文件 | 作用 |
|---|---|
| `gen_golden.py` | 生成 12 格 × 5 族的 fp64 golden；内含与 judge.py 的逐位同源自检 |
| `compare.py` | 对拍 + 三项判据 + 两项诊断 + 分级 + `--json` + 退出码 |
| `selftest.py` | **自证 checker 有效**：13 组已知答案，打印"预期 vs 实际"表 |
| `wy_ref.py` | fp64 三对角化参考实现（照抄 `W571x_WY_FORMULA.md` §3）+ 全谱驱动 |
| `oracle_data.py` | 数据族生成（照抄 `judge.py:33-72`）+ 修正后的 12 格形状表 |

设计取舍、与 `judge.py` 的偏差清单、实测数据见
[`W571x_HOSTSIM_ORACLE.md`](../../research/W571x_HOSTSIM_ORACLE.md)。
