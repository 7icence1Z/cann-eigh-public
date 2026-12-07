# W571y · 批量 EVD 参考实现逐行审计 —— 为什么 BatchED 不能当我们的模板

> # 🔴 一条更正（`2026-11-04 11:30Z` 后追加）
>
> 本文 §4.4 / §5 / §6 曾判定「紧凑 WY 反变换、秩二更新、一切改变舍入序的技法对我们**非法**」。
> **该判定依据的前提已被证伪**：官方题面 `desc` 原文明确说特征向量「**不以逐元素比较考核**」，
> 判分门是 **① 特征值逐元素 + ② 正交性 `‖QᵀQ−I‖_F ≤ 1e-4` + ③ 重构 `‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4‖A_eff‖_F`**。
> `precision_ratio` 是诊断量，不是门。详见 **`W571y_OFFICIAL_CRITERION_VERIFIED.md`**。
>
> **⇒ 凡以「非法」为结论的条目，一律改为「合法但收益受限」。本文其余部分（BatchED 的 8 个缺陷、
> 精度契约对照、方向规则、`n₀ = m+3` 诊断公式）不受影响。**

> 状态：`[已读源码 + 已读论文]`，非推断。
> 目的：回答 `W571y_LIT_SMALLN_SOLVER_ENGINEERING.md` §9 遗留的两个未答项（该文件 `:288` 与 `:289`），
> 并给出**判决**：`BatchED` 这条路对我们**关闭**，理由不是「分母不同」，而是**精度契约与矩阵类都不同**。
>
> 本方当前状态：`#4` / `37.57` / `Pass`，距 `#3`（`43.63`）差 `+6.06`。
> 本文的作用是**砍掉一条会被误当成希望的方向**，而不是提出新杠杆。

---

## 0. 取证材料（全部已落盘，可复核）

| 文件 | 大小 | md5 前 8 | 来源 |
|---|---:|---|---|
| `ref\research\_batchED_src\utils_ed.py` | `8 629 B` / `177` 行 | `4E508709` | jsDelivr 镜像 `KingJamesSong/BatchED@main` |
| `ref\research\_batchED_src\utils_ed_plus.py` | `16 553 B` / `306` 行 | `9530B758` | 同上 |
| `ref\research\_batchED_src\BatchEfficient_ED.pdf` | `12 873 150 B` | `AF37BAD4` | 同上（D&C 版补充材料） |
| `ref\research\_batchED_src\BatchEfficient_ED.txt` | `20 471` 字符 / `372` 行 | — | `pdftotext -layout -enc UTF-8` 提取 |
| `ref\research\_batchED_src\README.md` | `2 875 B` | `C3E20A14` | 同上 |

论文本体：arXiv [`2207.04228`](https://arxiv.org/abs/2207.04228)（ECCV'22, Song/Sebe/Wang），全文 HTML 已读。
仓库：<https://github.com/KingJamesSong/BatchED>

> ⚠️ 抓取通道备注（供以后复用）：`raw.githubusercontent.com` 与 `web_fetch` 对本仓持续超时；
> `cdn.jsdelivr.net/gh/...` 对 `.md` 有效但 `.py` 返回 `application/octet-stream` 而抓不下来；
> **最终可用路径 = `pwsh` + `py -3` + `urllib.request` 直接落盘**。zlib / Anna's Archive / vdoc.pub 三家全部超时，未取到。

---

## 1. 判决先行

**`BatchED` 不能作为我们的实现模板，也不能作为我们的性能参照点。** 三条独立理由，任意一条都足够：

| # | 理由 | 证据 |
|---|---|---|
| ① | **它解的是 PSD（协方差）问题，不是一般实对称** | `utils_ed.py:66` 与 `utils_ed_plus.py:93` 对特征值做 `torch.clamp(..., min=1e-10)`——**负特征值被静默夹成 `1e-10`**。我们的 `A` 可以不定（`laplacian` 有零特征值，一般对称阵可为负）。 |
| ② | **它的精度契约是 `1e-3`（QR 版）/ `1e-5`（D&C 版），且是绝对容差** | `utils_ed.py:134,:155` → `1e-3`；`utils_ed_plus.py:158,:180` → `1e-5`；见 §2 的绝对容差缺陷。我们要的是 `1e-4` **相对**。 |
| ③ | **它的加速必要条件在我们这里是空集** | 论文原文逐字（`BatchEfficient_ED.txt:340`）：*"Our proposed BatchedED+ is more advantageous when the batch size is also large."* 我们 `batch ∈ {1,3,4}`。 |

**⇒ 之前那份文档定的红线「不许把它当 `t₀` 证据」是对的，但理由需要升级**：不只是「分母是逐矩阵 launch 循环」，而是**它衡量的是一份更宽松的精度契约、在一个更窄的矩阵类上、靠一个我们没有的并行轴（大 `batch`）兑现的加速**。三者叠加，`38×` 这个数字对我们没有任何信息量。

---

## 2. 逐行审计：8 个具体缺陷

### 2.1 🔴 绝对容差做 deflation（最严重）

```python
# utils_ed.py:134 与 :155（完全相同的两行，第一位移 / 第二位移各一次）
if abs(cov[:,input_dim-1-reduction,input_dim-2-reduction]).max()<1e-3:  #Perform Shrinkage
    reduction = reduction + 1
```

- `1e-3` 是**次对角元的绝对值**，不除以 `‖A‖`、不除以 `|λ|`。
- **我们的判据是 `|Δλ| ≤ 1e-4 + 1e-4|λ|`（相对 + 绝对混合）。**
- 后果分两种，两向都会崩：
  - `‖A‖ ≫ 1`（例如 `‖A‖ ~ 1e5`）：`1e-3` 绝对 ≈ `1e-8` 相对，**fp32 做不到** ⇒ 永不 deflate，`reduction` 卡在 0，`for iteration in range(iterations)` 用完 `n` 次就退出，**最后几个特征值根本没收敛就被当成收敛**。
  - `‖A‖ ≪ 1`（例如 `‖A‖ ~ 1e-3`）：`1e-3` 绝对 ≈ `1.0` 相对，**一进场就全部 deflate**，`reduction` 直接冲满 `n−2`，`break` 出来的是一个几乎未对角化的三对角阵。
- 同一族的缺陷在我们自己的账上已有分类：见 `W571y_SELFIMMOLATE_PREDICATE_SWEEP.md` 的「自噬谓词」。
- `utils_ed_plus.py` 把阈值换成 `1e-5`，**只是把窗口挪小，没有修掉「绝对」这个病根**。

`[源码]` `[推导]`

### 2.2 🔴 `torch.sign(0) == 0` 让位移静默失效

```python
# utils_ed.py:92-96，utils_ed_plus.py:119-121 同款
def wilkinson_shift(matrix):
  sigma = (matrix[:,0,0]-matrix[:,1,1])/2
  temp = (torch.sign(sigma) * matrix[:,0,1]**2) / (abs(sigma)+torch.sqrt(sigma**2+matrix[:,0,1]**2)+eps)
  return matrix[:,0,0]-temp, matrix[:,1,1] - temp
```

- 尾部 `2×2` 块 `[[a,b],[b,d]]` 的特征值是 `a − b²/(σ + sign(σ)√(σ²+b²))`，`σ=(a−d)/2`。这个式子对 `σ ≠ 0` 正确。
- **但 `σ == 0`（即 `a == d`）时 `torch.sign` 返回 `0`**，于是 `temp = 0`，返回的「两个特征值」就是 `(a, d) = (a, a)`——**完全错**。正确值应是 `a ± |b|`。
- 我们的数据里 `a == d` 不是零概率事件（`s2lib.py:62` 的 `d[p:p+s] = c + gap*arange(s)` 构造的簇内块，加上随机正交变换后仍可能命中；更常见的是 fp32 下舍入到相等）。
- 另有 `+eps`（`eps = 1e-10`）加在分母上，**对位移做了系统性偏置**——这是「为了不除零而改答案」，正是我账上 `W571y_DIV_SQRT_BITEXACT.md` 反复警告的形态。

`[源码]` `[推导]`

### 2.3 🔴 位移用 `+eps` 兜底而不是分支

同 2.2。`utils_ed.py:93,:99,:108,:162` 四处 `eps = 1e-10`，`utils_ed_plus.py:10` 一处。
其分布是：`wilkinson_shift` 分母、`house_two_sides` 的 `H`、Givens 归一化分母、Householder 反射子分母。
**⇒ 五处分母全部靠加 `1e-10` 规避除零。** 在 `‖A‖` 量级远小于 1 时，`1e-10` 不再可忽略；在远大于 1 时它又完全不起作用。**这不是数值稳定的做法。**

### 2.4 🔴 迭代次数硬上限 = `n`（整场只有 `2n` 次位移）

```python
# utils_ed.py:65
eig_diag, diag_vector = QR_Givens_Shift(tri_cov, batch_size, input_dim, input_dim)
#                                                                ^^^^^^^^^^ iterations = n
```

外层 `for iteration in range(iterations)` 每轮做 2 次位移、最多 deflate 1 个 ⇒ **整场比赛最多 `2n` 次位移、最多 deflate `n` 个。**
- 基本 QR 每次位移只能压掉一个次对角元的一部分；Wilkinson 位移是二次收敛，`~O(n)` 次总数对**分离良好**的谱勉强够。
- **我们的保证是「最小特征值间隙 ≥ `1e-4·‖A_eff‖₂`」——这是高度聚集的谱。** 聚集谱正是 Wilkinson 位移收敛最慢的区域。
- ⇒ 对聚集谱，这个硬上限会让**被判为已收敛、实际未收敛**的特征值直接进入结果。它以 `1e-3` 的绝对判据兜底，所以它自己不在乎；我们以 `1e-4` 相对判据验收，用它就是直接的 WA 风险。

`[源码]` `[推导]`

### 2.5 ⭐ 故意浪费 `n×` 的 flop 去换 BLAS-3 —— 这个交易我们没有对手方

这是整个实现**最有教学价值**的一处，也是**绝不能照抄**的一处。

```python
# utils_ed.py:168-177
for i in range(2, input_dim):                       # n−2 步，纯串行
    hv[:, i-1:input_dim, i-2] = cov_temp[:, i-2, i-1:input_dim]
    hv[:, i-1, i-2] += (hv[:, i-1, i-2]/(abs(hv[:, i-1, i-2])+eps)) * sqrt(sum(hv[:, i-1:input_dim, i-2]**2, dim=1))
    hm = eye_matrix - 2 * torch.bmm(hv[:,:,i-2:i-1], hv[:,:,i-2:i-1].transpose(1,2)) / (norm(hv[:,:,i-2]+eps,dim=1).view(batch,1,1))**2
    eigen_vectors = eigen_vectors.bmm(hm)            # ← 显式成形 n×n 反射子，再做 n×n×n 全 GEMM
    cov = house_two_sides(cov, hv[:,:,i-2:i-1])      # ← 矩阵更新反而用 rank-2 形式，只要 O(n²)
```

把两侧的代价并排放：

| 阶段 | 每步代价 | 总计 | 与 LAPACK 隐式累积相比 |
|---|---|---|---|
| 矩阵本体 `house_two_sides` | `O(n²)`（`A − q uᵀ − u qᵀ` 的秩二形式） | `O(n³)` | 持平 |
| **特征向量累积 `eigen_vectors.bmm(hm)`** | **`O(n³)`**（显式 `hm` 是 `n×n`，乘 `n×n`） | **`O(n⁴)`** | **`n×` 更多** |

- LAPACK 的 `dsytrd` + `dormtr` 用隐式反射子做累积，累积是 `O(n³)`。
- 这里把累积做到 `O(n⁴)`，**故意多花 `n` 倍 flop**，换来的唯一好处是：每一步都是一次 **batched GEMM**，能被 GPU 张量核吃满。
- 同一交易在 Givens 累积里重复了一次：`Givens_single[:,:,i:] = Givens_single[:,:,i:].bmm(Givens[:,i:,i:])`（`utils_ed.py:130,:151`）——一个旋转本可以只碰 2 列（如 `dlasr` 那样 `O(n)`），这里对一个随 `i` 缩小的方阵做全乘。

**⇒ 结论：这个交易的另一方是一个「空闲的张量核」。我们没有这个对手方。**
我的账上已有独立结论：`n=200` 时**没有**可用的 cube / BLAS-3（见 `W571_N256_MASTER_SYNTHESIS.md` §7 的禁用项「假设 `n=200` 有 cube/BLAS-3」），而且 `LIT_TENSOR_CORE_EIGH.md:12` 实测「`k=16` 的 rank-2k 更新只剩大 `k` 吞吐的 `0.7%~7.9%`」。
**⇒ 照抄 2.5 对我们只会是 `n×` 更慢，不会是更快。**

反过来说：**我们现有的反变换已经是 `O(n³)` 隐式施加，在这一个单项上比 BatchED 更省。** 这是一条「我们不落后」的正面证据，值得记下。

`[源码]` `[推导]`

### 2.6 `.max()` 让最慢的矩阵劫持整批 —— 而我们 `batch=1` 不受此限

```python
if abs(cov[:,input_dim-1-reduction,input_dim-2-reduction]).max()<1e-3:
```

`reduction` 是一个**标量**，批内所有矩阵共用。所以只有当**整批**的最后一个次对角元都低于阈值时才能缩维。
- 这是正确性要求（缩维必须对所有成员同时合法），**但它意味着批内最慢的那个矩阵决定全批进度**。
- 这正是论文必须引入「双 Wilkinson 位移使批内收敛速度一致」的根本原因（`utils_ed.py:115,:138` 两次位移），也是「渐进降维」在实测中收益有限的根本原因。
- ⭐ **反向读法：我们 `batch ∈ {1,3,4}` 且 `nSub = 1`（每核一个矩阵），天然可以逐矩阵最优 deflate，不必为批一致性付代价。** 这是 `batch` 小带来的**唯一一项结构性优势**，之前没记过。

`[源码]` `[推导]`

### 2.7 `clamp(min=1e-10)` —— 它解的是协方差矩阵，不是一般对称阵

```python
eig_diag = torch.diag_embed(torch.clamp(torch.diagonal(eig_diag,dim1=1,dim2=2), min=1e-10))
```
`utils_ed.py:66`、`utils_ed_plus.py:93`（`:87`/`:91` 是同样两行的注释残留）。
**负特征值一律被夹成 `1e-10`。** 这在 CV 的协方差/BN 场景完全合理（PSD 保证），在**我们的赛题里是错的**：
- `laplacian` 家族有零特征值（`clamp` 会把 `~1e-8` 的小正数抬到 `1e-10` 以下再夹回，`|Δλ|` 直接超 `1e-4`）；
- 一般实对称 `A` 可以有负特征值，**夹掉就是错答案**。
- 我们的三条判据里判据③ `‖A − VΛVᵀ‖_F ≤ 1e-4‖A‖_F` 会立刻抓住这一点。

`[源码]`

### 2.8 作者自己承认特征向量路径不稳，并指向 Gu–Eisenstat

`BatchEfficient_ED.txt:319-320` 逐字：

> "This approach might be still sensitive to errors. Gu et al. [1] propose a backward-stable method to compute the eigenvector."

参考文献 `[1]` = M. Gu and S. C. Eisenstat, *A stable and efficient algorithm for the rank-one modification of the symmetric eigenproblem*。
**⇒ 连作者都在说：要拿到可信的特征向量，得换成后向稳定的算法。**
我们的判据里**恰恰**有一条别人没有的：逐元素 `isclose(V, V_ref, 1e-4, 1e-4)` 命中率必须 `1.000000`。**这一条比 BatchED 的目标精度严了一个数量级，且它不靠范数，靠逐元素。**

`[源码]` `[论文原文]`

---

## 3. 精度契约对照表（本文最重要的一张表）

| 维度 | BatchED（QR 版） | BatchED+（D&C 版） | **我们** | 差 |
|---|---|---|---|---|
| 矩阵类 | PSD（`clamp(min=1e-10)`） | PSD 同款 | **一般实对称** | ❌ 不同题 |
| 特征值判据 | `1e-3` **绝对** deflation | `1e-5` **绝对** | **`1e-4 + 1e-4|λ|` 相对+绝对** | ❌ 松 ≥10× |
| 特征向量判据 | 无显式判据（作者指向 Gu–Eisenstat） | 同 | **逐元素 `1e-4`，命中率 100%** | ❌ 严得多 |
| 正交性判据 | 未报告 | 未报告 | `‖VᵀV−I‖_F ≤ 1e-4` | ❌ 无对照 |
| 重构判据 | 未报告 | 未报告 | `‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F` | ❌ 无对照 |
| 加速的前提 | 大 `batch` | 大 `batch`（论文原文） | `batch ∈ {1,3,4}` | ❌ 空集 |
| 硬件 | GPU 张量核 + batched GEMM | 同 | 40 核向量单元，无 cube | ❌ 不同机 |

**读法：这张表里没有一列是对齐的。所以 README 的 `38×`（`512×4×4`：SVD `0.46` / QR `0.012`）与 `1.64×`/`2.68×`（`512×32×32`）不是「同一个量的不同实现」，而是「不同问题的不同答案」。**

---

## 4. 🆕 一个真正新的技术点：右侧块施加的**迭代方向必须与左侧相反**

这一条不是来自 BatchED，来自 Eigen 的 MR [`!2341`](https://gitlab.com/libeigen/eigen/-/merge_requests/2341)（closing [issue #3057](https://gitlab.com/libeigen/eigen/-/issues/3057)），作者 Pavel Guzenfeld 的实战记录：<https://pavelguzenfeld.com/posts/eigen-householder-blocked-right-side/>

Eigen 的 `HouseholderSequence` 原本是**非对称**的：
- **左侧** `H·M`（`applyThisOnTheLeft`）有 BLAS-3 分块路径，块宽 `48`；
- **右侧** `M·H`（`applyThisOnTheRight`）**只有逐反射子的 BLAS-2 路径**。

作者逐字指出右侧施加出现在哪里：

> "This matters because `M * Q` (right-side application) shows up in **eigensolvers**, Schur decompositions, and any code that needs to apply `Q` to a matrix from the right."

**⇒ 这正是我们 `M1DBacktransformGmVec`（`b86cd8eb` / `6 519` 行，定义 `:5435`，调用 `:5933`）的形态**：把 `n−2` 个反射子逐个施加到特征向量矩阵上。

### 4.1 数学上两侧同构
```
紧凑 WY:  P = I − V·T·Vᵀ
左侧:     P·A = A − V·T·(Vᵀ·A)
右侧:     A·P = A − (A·V)·T·Vᵀ
```
**两侧都是 3 次矩阵-矩阵乘，没有数学理由让右侧更慢。**

### 4.2 ⚠️ 陷阱：块的迭代方向要反过来，而且 bug 只在超过块宽时才暴露

> "The left-side blocked path iterates blocks in **reverse** order … For right-multiplication, `M * H_0 * H_1 * … * H_{n-1}`, the first reflector applied to `M` is `H_0`, then `H_1`, etc. So the blocks must iterate **forward** — the opposite direction from the left side."

> "I initially copied the left-side iteration order and spent a while debugging why matrices of size **> 48** (the `BlockSize` threshold) produced garbage while smaller ones were fine."

⭐⭐ **这是一个「小规模全绿、大规模全错」的假通过形态**，和本账上已登记的第七个替身空隙（`Compares(count = 1u)` 在本地替身里是空操作，见 `97897208`）属于同一类认识论陷阱：
**局部验证通过不构成证据，必须专门跨越块宽阈值做一次验证。**

### 4.3 现成的验证配方
作者的验收方式：对随机矩阵**最大到 `320×320`**，比较 `M * hseq == M * hseq_mat`（即分块施加 vs 显式成形反射子乘积）。

**⇒ 若我们将来对 `M1DBacktransformGmVec` 做 WY 分块，验收必须包含 `n` 跨越块宽二侧的两组尺寸，且必须与显式成形 `H_0H_1…H_{n-3}` 逐元素对拍。**

### 4.4 🔴🔴🔴 后续裁定：本节的技术本身正确，但**这一节的「非法」结论已作废**

> # ⚠️ 请先读 `W571y_OFFICIAL_CRITERION_VERIFIED.md`
>
> 官方题面 `desc` 原文明确：特征向量「**不以逐元素比较考核**」，改为校验
> **正交性 `‖QᵀQ−I‖_F ≤ 1e-4`** 与 **重构误差 `‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4‖A_eff‖_F`**。
> **⇒ `pr` / `precision_ratio` 是诊断量，不是判分门。**
>
> **因此下面「紧凑 WY 会因改变舍入序而把 `pr` 打崩 ⇒ 非法」这条推理的前提不存在。**
> **紧凑 WY 反变换对我们🟢合法**；它真正的限制仍是收益窗口：`n ≥ 65` 才有量，
> 而 `n=200` 天花板 `+0.001~+0.010`、`n=256` 上限 `+0.506`。
> **`§5` 与 `§6` 里凡以「非法」为结论的条目，一律按此改为「合法但收益受限」。**
> 本节保留的仍然有效的部分：**方向规则（block 迭代必须 forward）与 `n₀ = m+3` 诊断公式。**

本节写完后，`W571y_LIT_BULK_JACOBI.md` 交回了一组决定性的实测（`ref\tools\jacobi_lit\exp_gate*.py`），
它把「紧凑 WY 反变换」这条建议**判为非法**。**（⚠️ 该判决现已被推翻，见上方横幅。）**

**实测（判题同族 `gap=2.5e-4`、`n=64`、20 个 seed）**：

| 比较对象 | 逐元素 `pr` 最差 / 均值 |
|---|---|
| `evd`（QR）**vs** `evr`（MRRR）——**同一份 LAPACK 的两个 driver** | **`0.98755` / `0.99850`** |
| Jacobi vs `evd` | `0.97730` / `0.99399` |

**⇒ 连 LAPACK 都不能与自己逐元素对齐。** 所以这条判据衡量的不是精度，是**「是否复制了参考的数值路径」**。
我们 `b1` 能拿 `1.000000`，是因为它与参考同路径（Householder + QL），**不是因为它更准**。

**把它换算成「允许的扰动上限」**（该文档实测量出的簇内基旋转角）：

| `gap` | 簇内基旋转角 | 该对逐元素 `pr` |
|---|---|---|
| `2.5e-4` | `0.01°` | `1.000` |
| `1.0e-4` | `0.27°` | **`0.094` / `0.172`** |

- `atol = 1e-4` 只容忍 `sinθ ≤ 1e-4`，即 `θ ≤ 1e-4 rad`；
- 而 `θ ≈ (5~8)·ε / gap`；
- 取最小 `gap = 1e-4`：`ε_max ≈ 1e-4 · 1e-4 / 6.5 ≈ 1.5e-9 ≈ 0.03·u`（`u = 2^-24 = 5.96e-8`）。

**⇒ 在最小间隙那一档，允许的相对扰动是 `0.03 ulp` ⇒ 实际等价于「必须逐位相同」。**

**对本节的直接后果**：
`A·P = A − (A·V)·T·Vᵀ` 与「逐个施加 `H_i`」在**舍入序上不同**，其相对扰动是 `O(n·u)`（`n=64` 时 `≈ 3.8e-6 = 64·u`），
比上面算出的 `0.03·u` 大了 **`~2 100×`**。**⇒ 紧凑 WY 反变换会直接把近简并对的 `pr` 打到 0。**
（即便不谈精度，`n=256` 整格天花板只有 `+0.506`、`n=200` 只有 `+0.001~+0.010`，本来也不值得做。）

**⇒ 本节的正确读法：它是一份「如果将来换了不需要逐元素对齐的评测，才用得上」的技术储备，不是当前施工项。**
**⇒ 并由此得到一条比本节重要得多的推论：我们的合法优化空间只剩「同一条数值路径、更少的指令 / 更快的发射」。**
这也与仿射模型的独立结论（差距 `100%` 在固定/串行项，`A = 111.3` vs `A′ = 58.4`）互相印证——
排行榜前两名（`87.87` / `81.49`）**必然也在同一条路径上**，否则它们同样会被 `pr` 判死。

`[博客·一手实战]` `[源码 MR]` `[实测·本轮]`

---

## 5. 可以迁移的只有三条 —— 且**没有一条能让我们变快**

| # | 做法 | 证据 | 收益 | 是否触碰数值路径 |
|---|---|---|---|---|
| 1 | **deflation 判据一律用相对量**：`|e| ≤ ε·‖A‖` 或 `|e| ≤ ε·(|λ_{k+1}|+|λ_k|)`，**禁止裸绝对阈值** | §2.1 | 防 WA | 否（判据不是算术） |
| 2 | **`sign(0)` 类边界必须显式分支**：`σ == 0` 时用 `a ± |b|`，不许靠 `+eps` | §2.2 / §2.3 | 防 WA | 否 |
| 3 | **「标量驱动改向量驱动」这个方向本身是对的，但载体不是 Jacobi** | `W571y_LIT_BULK_JACOBI.md` §10.6 | 见下 | **必须逐位等价** |

第 3 条值得展开，因为它是本轮唯一带正号的结论。`W571y_LIT_BULK_JACOBI.md` 实测确认「一个 sweep 内零归约零分支」**确实可达**（`t = sign(τ)/(|τ| + √(1+τ²))` 天然吸收 `a_pq = 0`，已跑通，`n=64` / `7` sweep），并给出两个**与算法无关、可直接搬到我们 `pkgB2` 上、且不改数值路径**的资产：

- **无分支 2×2 旋转公式**（用 IEEE `inf`/`NaN` 语义吸收退化情形）——正对着我们 QL 里「标量算 `shift` + 标量判收敛」这两块，也就是 `91.2%` 非向量墙钟里最大的一块。**只要它逐位复现原标量链，就是合法改法。**
- **masked batch operations**（把已收敛矩阵从 batch 里屏蔽，而不是每矩阵标量判收敛再分支）——GPU 实测省 `12%`；我们 `batch ∈ [1,64]` 且各矩阵 sweep 数不同的形状正好对得上。**屏蔽不改变被保留矩阵的算术 ⇒ 合法。**

**⇒ 诚实结论：这份 BatchED 参考实现给不了我们任何速度；它只教了我们三种「别犯错」的写法。**
这与本账的核心归因一致——差距 `100%` 在「固定/串行」项（`A = 111.3` vs `A′ = 58.4`），而 BatchED 的加速来自一个我们没有的并行轴（大 `batch` + 空闲张量核）。
**⇒ 并且 §4.4 进一步收窄了合法空间：既然逐元素判据实质要求「同一条数值路径」，那么排行榜前两名（`87.87` / `81.49`）也只能靠「同路径、更少指令、更快发射」取胜。我们与它们的差距是纯工程量，不是算法代差。**

---

## 6. 本文关掉的方向（负结果清单）

| 方向 | 结论 | 依据 |
|---|---|---|
| 抄 `BatchED` 的 QR 版做 `n ≤ 32` | **关闭** | §2.1/§2.2/§2.7 —— 精度 `1e-3` 绝对、PSD-only、`sign(0)` 缺陷 |
| 抄 `BatchED+` 的 D&C 版做 `n ≤ 64` | **关闭** | 同款 `clamp` + `1e-5` 绝对 + 论文自述需大 `batch` |
| 用 `O(n⁴)` 换 BLAS-3 的「浪费 flop」策略 | **关闭** | §2.5 —— 前提是有空闲张量核，我们 `n=200` 没有 |
| 把 README 的 `38×` 当目标或当 `t₀` 证据 | **关闭（再次确认）** | §1 三条理由 + §3 对照表 |
| 靠「批量」摊薄固定开销 | **关闭** | 论文原文 `BatchEfficient_ED.txt:340` + 我们 `batch ∈ {1,3,4}` |
| Eigen 的右侧 BLAS-3 改造思路本身 | **🔴 关闭（不是「暂缓」）** | §4.4 —— 改变舍入序 `O(n·u)`，比允许量 `0.03·u` 大 `~2 100×`，会直接打崩近简并对的 `pr` |
| **一切改变数值路径的算法替换** | **🔴 关闭（本轮新增的总闸）** | §4.4 —— 逐元素判据实质要求同路径；Jacobi（`W571y_LIT_BULK_JACOBI.md`）与紧凑 WY 分别从两个方向独立撞上这堵墙 |
| 在最小 `gap` 档上「只要误差在 `1e-4` 内就安全」 | **🔴 关闭（错误直觉）** | §4.4 —— `gap = 1e-4` 时可容忍扰动仅 `≈ 0.03·u`，即**等价于逐位相同**；`1e-4` 是**逐元素容差**，不是**算法误差预算** |

---

## 7. 未解决

1. **`BatchED+`（D&C 版）的 `break_times` 与 `DivideStep` 递归终止条件**未逐行读透（`utils_ed_plus.py:74` 起）。对我们无直接用途（D&C 在 `n=200` 已被本账否证），故不做。
2. **论文 Fig. 1 / Fig. 3 / Fig. 4 / Fig. 5 的数值**只在图里，`pdftotext` 取不到。若需精确的「耗时 vs batch」曲线，需读图。**当前不需要**——结论已由 §1 ③ 的原文引句闭环。
3. **zlib / Anna's Archive / vdoc.pub 三家全部超时**，Parlett 的 *The Symmetric Eigenvalue Problem*（SIAM Classics, 1998）**未取到全文**。用户指定的这条通道需要另外解决（见 §0 备注）。
