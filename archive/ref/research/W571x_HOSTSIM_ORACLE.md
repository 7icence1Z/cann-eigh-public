# W571x hostsim oracle —— 用「判题同源的 fp64 基准值」验 eigh kernel

> 一句话：不新造判据，只把 `judge.py` 的三项判据**逐位同源重建**成 fp64 基准值，
> 并补上判题链路里"看不出来"的三件事 —— 分级余量、简并子空间的等价性、前端/后端错因分离。

代码在 `D:\cann2026\ref\tools\eigh_oracle\`（`README.md` 是给实现者的操作页）。
本文记录**设计取舍、与 `judge.py` 的关系、实测数据、以及不能替代什么**。

---

## 1. 为什么需要它：判题链路有三个已核实的缺口

| 缺口 | 证据 | 后果 |
|---|---|---|
| **形状表错** | `judge.py:126-127` 的 `(16,1)(64,1)(256,4)(15,1)(50,3)(200,2)`；同表复制在 `run.py:56-58` | 判分分母 `D = batch·n²`（`W571_JUDGE_PROTOCOL.md:209-216` 用 D 反解证实）⇒ n=64 的 D 差 4×、n=200 差 1.5×，用错表算出来的分/耗时比没有意义 |
| **本地核数不等于真机** | `judge.py:102` `blocks = min(batch, 40)`；真机 `blockDim=40` | 本地耗时不可比（batch≤40 时永远只开 batch 个核）；多核路径在本地**从不被触发** |
| **"过了"和"稳过"没有区分** | 判据是二值 | fp32 下 `‖VᵀV−I‖_F` 实测能到 2.3e-5（判据的 0.23×）、λ 能到 0.75 倍门限；二值判定会把"差一点就翻车"报成 PASS |

另外两件**不是 bug、但极易被误读**的事，本 oracle 用显式口径把它钉死（§3.3）：
`lam_err` 与题面不等价吗？等价。`plat=false` 等于没过吗？不等于。

---

## 2. 三个组件，各自证明什么

| 文件 | 它证明的命题 | 怎么证明 |
|---|---|---|
| `gen_golden.py` | "基准值可信" | ①与 `judge.py` 数据 **40/40 逐位相同**；②与 `W571x_WY_FORMULA.md` §3 的 n=256 参考残差**逐位相同**；③scipy 独立复核 `max\|Δλ\|` |
| `compare.py` | "判定口径对" | 三项判据与 `judge.py:80-88` 同式；自由度处用子空间而非逐列；分级给出余量倍数 |
| `selftest.py` | "这个 checker 真的抓得住错、也真的放得过自由度" | 13 组**已知答案**的输入，打印"预期 vs 实际"；任何一组不符就 `exit 1` |

第 3 条是核心：一个只会说 PASS 的 checker 无法自证，必须让它先在**已知该 FAIL 的数据上 FAIL**、
在**已知该 PASS 的自由度上 PASS**。`selftest.py` 的表就是交付本身（§5.0）。

---

## 3. 与 `judge.py` 的关系

### 3.1 同源（逐位）

- `oracle_data.make_A()` 逐行照抄 `judge.py:33-72`，每段都标了来源行号；
  连 `garbage = 1e6` 填未选中的三角都一样。
- `gen_golden.py` 每次启动都 `import judge.py` 的 `make_A` 做 **bit-for-bit** 自检：
  `4 n × 5 族 × 2 uplo = 40 组`，`A_in` 按 `uint32` 位型比较、`A_eff` 逐元素 `==`。
  **当前：40/40 相同**（`--no-source-check` 可跳过，不建议）。
- 判据常数同式：`ATOL = RTOL = 1e-4`（`judge.py:29`）。

所以"本地 PASS / 云上 FAIL"**不可能**来自数据或判据口径，只可能来自 kernel 本身、
`blocks` 配置，或 §6 里那类本地根本测不到的坑。

### 3.2 三处**故意**的偏差（都是把已知错误改对，不是另立标准）

| 项 | `judge.py` / `run.py` | oracle | 依据 |
|---|---|---|---|
| 形状表 | `(16,1)(64,1)(256,4)(15,1)(50,3)(200,2)` | `(16,1)(64,4)(256,4)(15,1)(50,3)(200,3)` | `W571_JUDGE_PROTOCOL.md:209-216` |
| 12 格枚举 | `run.py:55-59` 里 batch 同错 | `oracle_data.CASES` 用正确 batch | 同上 |
| 基准值精度 | 平台侧 fp32 输出 vs `np.linalg.eigvalsh(A_eff)` | fp64 golden（WY 前端 + 稠密三对角后端）+ scipy 审计 | 见 §5.1：golden 的 λ 自误差 6.8e-11 vs 门限 1e-4 ⇒ **6.8e6× 余量** |

**没有**改动的东西：三项判据的公式、容差、`evaluate()` 的向量化语义、
`blocks` 语义、数据族的构造。

### 3.3 两条必须钉死的口径（parent 特别点名）

1. **`lam_err` 与题面判据等价。** `run.py:190` 的定义是
   `lam_err = max_i |Δλ_i|/(1+|λ_ref,i|)`，门限 `1e-4`；题面是
   `|Δλ_i| ≤ 1e-4 + 1e-4|λ_ref,i|` ⇔ `|Δλ_i|/(1+|λ_ref,i|) ≤ 1e-4`。
   **同一件事**。oracle 报的是 `ratio = 逐元素比值取最大 / 1e-4`，`ratio ≤ 1` 才过。
   注意它是**逐元素**的（不是范数），所以 λ 很小的那个元素最容易被抓。

2. **`plat = false` 不等于没过三项判据。**
   `run.py:279`：`plat = fin && lam_err ≤ 1e-4 && pr_raw ≥ 1−1e-12`。
   那条 `pr_raw` 是**逐元素全等**（≥99.9999999999% 元素 `isclose`），比题面严得多，
   只在"和 scipy 的特征向量逐元素贴得有多紧"这个意义上有效。**`plat=false` 而三项判据全过是正常的**，
   不能读成失败。`run.py:265-268` 的注释把这两类判定**明文分开**了：
   「题面判据」= 有限 + λ≤1e-4 + 正交≤1e-4 + 重构≤1e-4（代码在 `:272-278`）；
   「平台代理」= 逐元素**带符号** `pr_raw`（`:279`）。同理 `run.py:51` 的 `RTOL=ATOL=5e-3`
   只用于 `:199-200` / `:207` 的 `pr_raw/pr_sign` 诊断，**不是判据** ——
   这是 `run.py` 的正确设计，不要"修"它。

   > 历史提示：`eigh-hostsim` skill 里"判分口径 = 逐元素 isclose 匹配率 ≥99.99%"的说法来自
   > 2026-10-22 的平台观测，与题面三项判据并不是同一套口径。**以题面三项为准**，
   > `pr_raw/pr_sign` 只当诊断。

---

## 4. 必须比 / 绝不能比

特征分解的输出**不唯一**。下表是"哪个量有自由度、哪个没有"，checker 的每个选择都在此表上有位置：

| 量 | 唯一吗 | 怎么比 | 比错了会怎样 |
|---|---|---|---|
| `λ_i` | 唯一（只差排序） | 元素级，按升序 | 安全 |
| `d, e`（三对角产物） | 唯一 | 元素级 | 安全，且**比 V 敏感得多** |
| `V[:,j]` 单列（间隔大时） | 差一个符号 | `\|v·v_ref\|`，不用点积带符号 | 逐元素比会把正确 kernel 判死（`selftest` 06） |
| `V` 的简并子空间 | 内部可任意正交旋转 | `σ_min(V_ref,Cᵀ V_ker,C)` | 逐列比会把正确 kernel 判死（`selftest` 10：`min列匹配=0.48` 而子空间=1.000） |
| `V` 的列顺序 | 由 λ 升序唯一确定 | 顺序错必然破坏 C3 | `selftest` 07/11 |
| **blocked WY 的 `W`** | **不唯一**：`W → W + V·S`（S 反对称） | **禁止直接比**；要比就比 `V₂W₂ᵀ + W₂V₂ᵀ` 或 `d,e` | 两次实现 W 可差 100% 而更新量差 2e-16（`W571x_WY_FORMULA.md` §2.6） |
| `Q`（前端累积正交因子） | 与 V 同自由度 | 只在子空间意义上比 | 同 V |

`W` 那条是**最容易踩的坑**：`W` 看起来像"输出"，其实是中间量，规范自由度还在。
blocked 版里真正可观测的只有秩 2b 更新 `V₂W₂ᵀ + W₂V₂ᵀ`（对称化后的那个）和三对角 `d, e`。

---

## 5. 实测数据

环境：`py -3`，numpy/scipy，Windows；数据 seed=12345；kernel 变体 = `ref\big2`。

### 5.0 checker 自证（`py -3 selftest.py`，13/13，exit 0）

| # | 用例 | 预期 | 实际 | 它守的是什么 |
|---|---|---|---|---|
| 1 | identity | PASS_MARGIN_OK | ≡ | golden 喂回自己 |
| 2 | identity-bin | PASS_MARGIN_OK | ≡ | hostsim `.bin` 主通道 |
| 3 | λ 整体 +1e-2 | FAIL | ≡ | C1 抓得住 |
| 4 | 少正交化（余量 ~2×） | **PASS_THIN_MARGIN** | ≡ | 分级不失效 |
| 5 | 同手法放大 8× | FAIL | ≡ | C2 抓得住 |
| 6 | 奇数列变号 | **PASS_MARGIN_OK** | ≡ | 符号是自由的，不许判挂 |
| 7 | 交换两列（λ 仍升序） | FAIL | ≡ | C1 抓不到，C3/子空间必须抓 |
| 8 | WY 漏 ½VC | FAIL | ≡ | 前端公式缺项 |
| 8b | 同上 + `(d,e,Q)` 扩展 dump | FAIL | ≡ | D1 走 kernel 路径 |
| 9 | `tau:=1` | FAIL | ≡ | C2 崩（正交 2.5e4×） |
| 10 | 重根子空间内旋转 | **PASS_MARGIN_OK** | ≡ | 单列匹配掉到 0.48 也必须过 |
| 11 | 跨简并簇换列 | FAIL | ≡ | 顺序自由是有边界的 |
| 12 | NaN | FAIL | ≡ | 非有限必须硬失败，不许当零误差 |

关键的语义断言是 6/10（必须 PASS）和 4（必须是 THIN 而不是 OK）。这三条错了，
checker 就会**系统性**地误判 —— 前两条会杀正确实现，第三条会放过危险实现。

### 5.1 golden 与文档参考值一致（`W571x_WY_FORMULA.md` §3）

| 指标（n=256） | 文档 | 本 oracle（60 格范围） | 倍数 |
|---|---|---|---|
| `max\|Δλ\|`（WY vs 稠密后端） | 1.634e-13 | 独立复算 | 1.0× |
| `‖VᵀV−I‖_F` | 3.502e-14 | 3.441e-14 ~ 3.620e-14 | 1.0× |
| `‖A−VΛVᵀ‖_F/‖A‖_F` | 2.490e-15 | 2.401e-15 ~ 2.633e-15 | 1.1× |

全 60 格 `max|Δλ|`(WY vs scipy) = **6.821e-11**（`scaled` 族 ‖A‖~1e3，相对 6.8e-14）
⇒ 离 1e-4 门限有 **≥1.4e6×** 余量。**基准值本身的误差不是风险来源。**

### 5.2 真 kernel 60 格 sweep（`ref\big2`，`blocks=min(batch,40)`）

| 结果 | 格数 |
|---|---|
| `PASS_MARGIN_OK`（≥3× 余量） | **54 / 60** |
| `PASS_THIN_MARGIN`（<3×） | **6 / 60** |
| `FAIL` | 0 |

6 个薄余量格全部是 **λ 项**顶着门限：

| 格 | n | 族 | λ 比值 | 余量 |
|---|---|---|---|---|
| tc05 / tc11 | 50 | scaled | 0.75 | **1.33×** |
| tc06 / tc12 | 200 | laplacian | 0.728 | **1.37×** |
| tc03 / tc09 | 256 | scaled | 0.608 | **1.64×** |

`‖VᵀV−I‖_F` 的最大值出现在 n=256/n=200 的 GM 路径：**2.3e-5 ~ 2.9e-5**（门限的 0.23~0.29×）。
这和"fp32 随机谱 5e-5"的既有观测同量级 —— 也就是说 **正交性判据的真实余量只有 3~4×**，
一旦谱更聚集就会破 1e-4。这正是不许末尾省掉正交化的量化理由。

n=64 的每格耗时 18 s（hostsim 模拟代价），n=200/256 只要 0.1~0.4 s ——
**本地耗时与真机毫无关系**，只看正确性。

### 5.3 简并簇阈值 `deg_gap` 的标定（默认 1e-5）

`cluster`/`tight` 族的名字容易让人以为"这两个族是重根测试"。实测（seed 12345, uplo=0）：

| 族 | n=16 | n=64 | n=256 |
|---|---|---|---|
| random | 3.91e-01 | 3.62e-02 | 1.73e-02 |
| cluster | 1.83e-03 | 6.41e-04 | **1.68e-04** |
| tight | 1.83e-03 | 6.41e-04 | **2.50e-06** |
| laplacian | 3.76e-02 | 1.76e-02 | 8.07e-03 |
| scaled | 3.91e+02 | 3.62e+01 | 1.73e+01 |

（表内是 `A_eff` 相邻特征值间隔的最小值。）

结论有三条：

1. **`cluster`/`tight` 的"最小间隔保证"只是部分保证。** `judge.py:44-50` 只把**奇数位**
   推高到 `d[i] ≥ d[i-1] + ε`，推高之后它与**右邻**的间隔不受保证，所以实测最小间隔会
   小于标称 ε（cluster n=256 实测 1.68e-4 < 2.5e-4）。而且 bump 触发率极低
   （n=256 时 0~4 次 / 128），n≤64 时它基本是空操作 —— 这就是为什么 `cluster` 和 `tight`
   在 n=16/64 上的读数**完全一样**。⇒ **这两个族不能当"重根测试"用**；
   真要测重根必须自己构造（`selftest` 第 10 组就是精确构造的 4 簇 × 8 重）。
2. 真正的简并在 fp32 下"可判定性"的分界是 `gap ≲ 100·eps32·max|λ| ≈ 1e-5·max|λ|`：
   此时特征向量误差 `~eps32·‖A‖/gap ≳ 1e-2`，单列比较失去意义，必须走子空间。
3. 所以 `deg_gap` 默认取 **1e-5**：在此标定下 random/laplacian 几乎不合并（阈值不虚高），
   而 tight 在 n=256 的 2.5e-6 对会被正确合并。

> 踩过的坑：`deg_gap` 最初取 1e-3 且按 `max|λ|` 缩放，在 `laplacian`（‖A‖~1.4e2）上
> 阈值变成 0.14，把 213 对不相干的簇并成一片，`min|简并子空间|` 这个诊断直接失去意义。
> 默认值必须按噪声量级标定，不能按"看起来紧"标定。

### 5.4 `blocks` 对数值的影响

同一批格分别用 `blocks=min(batch,40)`（判题口径）与 `blocks=40`（真机 blockDim）跑：
tc02/tc03/tc05/tc06 三项判据读数**一致到 4 位有效数字**，分级不变。
⇒ `big2` 的数值结果与核数无关（不依赖跨核规约的求和顺序）。
**但这条不能外推**：一旦变体里出现跨核归约（并行三对角化、分块法方程），
`nSub` 不同就会改变求和顺序，本地 `blocks=min(batch,40)` 的读数就不能代表真机。
要贴真机就用 `blocks=40` 再跑一遍。

### 5.5 对历史 dump 的复核（顺带验证 `.bin` 解析器）

`tools\hostsim` 里留着的真实 dump（只读，不改）：

| 文件 | n | batch | 结果 |
|---|---|---|---|
| `o_b.bin` | 16 | 1 | PASS（λ 1e-6、正交 2.7e-6、重构 8.5e-7） |
| `o_b40.bin` | 64 | 1 | PASS（λ 6.1e-6、正交 1.0e-5、重构 1.8e-6） |
| `o387.bin` | 64 | 1 | **FAIL**：`max\|Δλ\| = 3.4e38`（λ 缓冲是垃圾，64/64 元素超差），正交却正常（4.0e-6） |

第三行说明：**正交性和特征值是可以脱钩坏的** —— 只查 C2 会放过 λ 全错的实现。
（判定时用 dump 内嵌的 A 反推 `A_eff` 作基准，仅供解析器自测，不能当正式 golden。）

---

## 6. 已知局限（这个 oracle 测不到的东西）

1. **workspace 申请量类缺陷本地永远绿。** 平台侧 `rtStreamSynchronize ErrCode=507035
   [vector core exception]`：workspace 只按用户大小申请时，kernel 里任何对它的标量写都会炸；
   host 把申请量放大到 `16MB + 用户区`（不做偏移）就正常。`host_main.cpp` 只在变体定义
   `EIGH_WS_SYS_BYTES` 时才保真。**本地 60/60 PASS 仍可能真机挂** —— 这一层 oracle 管不了。
2. **`n % 8 == 0` 的 GM 路径历史缺陷**（2026-10-21 基线：n>50 且 n%8==0 时特征向量全错）。
   `big2` 已不含该缺陷（§5.2 里 64/200/256 全过），但从老基线派生的变体仍可能带着。
3. **batch 内每片是同一个矩阵**（`judge.py:97`）⇒ batch 下标写错也看不出来。
   `gen_golden.py --vary-per-batch` 造每片不同的数据专门抓这个，但**它不是判题同源数据**。
4. **不判性能。** 本地耗时与真机无关（`blocks` 语义 + hostsim 的模拟代价），
   oracle 只出正确性结论。分级里的"余量"是**数值余量**，不是时间余量。
5. **不做 fp32 下游回归。** golden 是 fp64；如果 kernel 的误差主要来自 fp32 存储
   （而不是算法），三项判据已经覆盖。但"换一种 fp32 规约顺序会不会变坏"这种问题，
   oracle 只给单点快照，不给统计。
6. **`garbage` 族不可用。** `judge.py` docstring 里列了 `garbage`，但 `make_A` 对它
   `raise ValueError` —— 那是坏用法，oracle 不提供该族。
7. **输入/输出格式不对称**（差点写错文档的坑）：`EIGH_MATRIX_FILE`（输入）是**无头**
   `float32[batch][n][n]`（`judge.py:99` `mats.tofile`、`host_main.cpp:120` `fread`），
   而 dump（输出）**有** 8 字节 `int32 n, batch` 头。把 dump 当输入喂会静默错位。

---

## 7. 未确认的假设

- 真机 `blockDim` 恒为 40（来自 skill 与历史文档，本文未在真机复核）。
- `judge.py:126-127` 的形状表确实是笔误而非有意（D 反解与 `W571_JUDGE_PROTOCOL.md` 一致，
  但没有平台侧配置文件的直接证据）。
- 平台侧特征值**升序**、`V` 第 j 列对应 `W[j]` —— 这是 `judge.py:79-82` 的比法隐含的，
  但没在平台产物上直接复核过。**符号约定则完全不需要假设**：§4 的 `|v·v_ref|` 与
  简并子空间判据都不依赖符号，`big2` 自己也没做符号归一。
- 平台判定用的是题面三项判据（1e-4），不是 §3.3 里提到的历史逐元素口径。

---

## 8. 复现与**验证状态**

```powershell
cd D:\cann2026\ref\tools\eigh_oracle
py -3 gen_golden.py --out $env:TEMP\oracle --shapes all --family all --emit-input-bin
py -3 selftest.py
py -3 compare.py --golden $env:TEMP\oracle\tc02_n064_b4_u1_cluster.npz --kernel self
```

本会话实际执行过的（全部 exit 0）：

| 命令 | 结果 |
|---|---|
| `gen_golden.py --out %TEMP%\oracle_final --shapes all --family all --emit-input-bin` | 60 个 golden，同源自检 **40/40 逐位相同**，文档复现逐位一致 |
| `gen_golden.py --shapes 64,256 --family cluster,tight` | 8 个（4 格 × 2 族） |
| `gen_golden.py --shapes tc:2,8 --family random` | 2 个 |
| `selftest.py` | **13/13**，exit 0 |
| `compare.py --kernel self` × 60 | **60/60** exit 0 |
| `compare.py --lam-ref scipy` / `--deg-gap` / `--json -` / `--json f.json` / `--lenient` | 均按文档行为，失败路径 exit 1、输入错误 exit 2 |
| 真 kernel × 60 格（`blocks=min(batch,40)`）+ 4 格 `blocks=40` | §5.2 / §5.4 |
| 历史 dump `o_b.bin` / `o_b40.bin` / `o387.bin` | §5.5 |

**没有直接执行**的一条：README §1 里 `py -3 tools\hostsim\judge.py <变体> --n 64 --b 4 --uplo 1 --families cluster`
—— 它会往 `tools\hostsim\.build|.cache` 写编译缓存，本会话被要求**不得改动 `tools\**`**。
其等价调用（同一个 `run.build_and_run(..., 9, 0, out, blocks=min(batch,40))`，同一个
`EIGH_MATRIX_FILE` 输入）已在 `$env:TEMP` 的 hostsim 副本上完整跑通 60 格；
`judge_out.bin` 的落盘位置也经源码确认（`judge.py:28` `TMP = Path(tempfile.gettempdir())`、
`:101` `out = TMP / "judge_out.bin"`）。

要自己批量跑（不改 kernel 源码）：

```powershell
$env:EIGH_MATRIX_FILE = "$env:TEMP\oracle\bin\tc03_n256_b4_u0_tight.bin"   # 无头 float32，见 README §2.1
py -3 -c "import sys,os;from pathlib import Path;sys.path.insert(0,r'D:\cann2026\tools\hostsim');import run;ok,m=run.build_and_run(Path(r'<变体目录>'),256,4,0,9,0,Path(os.environ['TEMP'])/'k.bin',blocks=min(4,40));print(ok,m[:400])"
py -3 compare.py --golden $env:TEMP\oracle\tc03_n256_b4_u0_tight.npz --kernel $env:TEMP\k.bin
```

逐条命令、dump 契约、十个常见误判见 [`README.md`](../tools/eigh_oracle/README.md)。
