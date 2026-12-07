# Secular 方程求根的并行化：文献调研与算法设计

> 目标场景：昇腾 910B（Atlas A2）上的 `eigh`，判题 `(n, batch) = (256, 4)`，榜面 `193 ms`。
> 算法：Cuppen divide-and-conquer（叶 `dsteqr` / 合并 `dlaed1` / secular 求根 `dlaed4`）。
> 本文件的全部结论都带来源 URL；派生计算标 `[推导]`；查不到的明确写"查不到"。
> 本文件不改任何代码、不实现 kernel。

---

## §0 七行摘要

1. **把 secular 串行求根改成并行，理论上限是"secular 阶段 3.3×"（Amdahl：假设 71% 的向量语句可被 64 lane 完美切分）——但文献实测同一件事（20 核 OpenMP 并行求根循环）只拿到 1.94×，因此现实上限应按 1.9× 报账；最可行方案是「lane = 根」的 lockstep 定迭代数求根 + 收敛后一次全局 barrier 走 Gu–Eisenstat `v̂` 重构。**
2. **根之间零依赖，这是判决性的**：`dlaed4` 的 `TAU` 是局部标量，初值只由 `D(I)/D(IP1)/DEL/C/W` 局部算出；Arbenz §5.8 明写位移只由 `f((d_i+d_{i+1})/2)` 的符号决定；PLASMA 的 `CORE_dlaed4` 循环体只写"自己那一列 δ"。**任何"必须用上一个根"的说法都是把两种不同的 shift 混为一谈。**
3. **但存在一个真实的、全对全的耦合**：Gu–Eisenstat 的 `v̂_k` 公式含 `∏_{j=1..n}|d_k − λ_j|`，依赖**所有**根。所以正确表述是「根并行无依赖 + 一次 barrier + 特征向量重构也按根并行」，不是「完全无同步」。
4. **迭代次数还能压**：Li 1994 hybrid（教材说"通常 2–3 步"，`MAXIT=30`）之外，Bini & Gemignani 1994 给了**全局收敛**的迭代格式（迭代数有上界，这对 SIMD 化是决定性优点）；Halley（三次）在 2026 年的 batched D&C 里已被用上。
5. **SIMD 化的真正敌人是"峰值迭代数"不是"平均迭代数"**：均值 1–2、上限 30，二者差 15–30 倍；64-lane 上必须把数据相关的 while 循环换成**编译期常量迭代数**。
6. **精度不会因并行而变坏，但有一个前提**：所有 lane 必须收敛到**同一个**残差阈值（禁止 per-lane 早停），否则 Lemma 5.1 的 `1/|λ−μ|` 因子会让聚类对的正交性爆掉。fp32 下 D&C 文献正交性是 `O(ε√n) ≈ 1.9e-6`（n=256），对判据 `1e-4` 有 ~50× 余量。
7. **"90%" 与 "48%" 两个数字都必须更正**：`~90%` 的原始出处讲的是**三角化（BLAS2/symv）**占 EVD 总时间，不是 matrix products；同一篇还写 cuSOLVER 的 D&C 在 `Dsyevd` 里只占 **~3%**。`48%` 在 Gates 2018 正文里**查不到**；能反推的最接近量是"`(5)–(8)` 循环约占 D&C 时间 51%"[推导]。

---

## §1 并行化的学术现状：五条线各做到什么

### 1.1 谱系（谁先做的）

| 年代 | 工作 | 做了什么 | 出处 |
|---|---|---|---|
| 1981 | Cuppen | D&C 原始算法（rank-1 tearing） | 经 [Arbenz 教材 ch.5 参考文献](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf) 转引（未读原文） |
| 1987 | Dongarra & Sorensen | 首个"完全并行"实现（共享内存）；同时给出割线方程正交性的第一个分析（Lemma 5.1 的来源） | 经 [Arbenz §5.8](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf) 与 [Tisseur & Dongarra 1999](https://personal.maths.manchester.ac.uk/tisseur/papers/tido99.pdf) 转引 |
| 1991 | Sorensen & Tang | D&C 特征向量正交性理论 | 经 [Arbenz 参考文献 [8]](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf) 转引 |
| 1994 | Gu & Eisenstat | rank-1 修改的稳定算法（`v̂` 技巧） | SIMAX 15:1266–1276（经 [Arbenz 参考文献 [5]](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf) 转引） |
| 1995 | Gu & Eisenstat | 稳定的 D&C（LAPACK `dstedc` 的算法基础） | SIMAX 16:172–191（同上 [6]） |
| 1998/1999 | Gates & Arbenz / Tisseur & Dongarra | 分布式内存并行 D&C；后者首次用 **Löwner 定理**路线算正交特征向量 | [LAWN132 / TR CS-98-381](https://eprints.maths.manchester.ac.uk/981/1/tisseur5.pdf) → [SISC 20(6):2223–2236](https://epubs.siam.org/doi/10.1137/S1064827598336951) |
| 2018 | Gates, Tomov, Dongarra | **显式把求根循环写成 `parallel for`**（本篇最关键的先例） | [Parallel Computing 74:3–18](https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf) |
| 2024–2026 | 各路 batched/GPU D&C | batched 小矩阵 D&C、把 secular 当"约束优化 + 交错求根" | [arXiv:2604.27325](https://arxiv.org/html/2604.27325)、[arXiv:2605.26599](https://arxiv.org/pdf/2605.26599)、[arXiv:2008.01990](http://arxiv.org/abs/2008.01990v2) |

### 1.2 PLASMA / MAGMA / ELPA / cuSOLVER 到底怎么并行"求根"

**这是本次调研最重要的一张表。**

| 实现 | 求根并行粒度 | 每个根用什么算法 | 初始猜测 | 同步点 | 证据 |
|---|---|---|---|---|---|
| **PLASMA 2.8** | **一个根 = 一个 OpenMP 迭代**，按 `INDX` 排列做**连续区间切块** `[start, end)` | 直接调 LAPACK `dlaed4`（即 Li hybrid），**每根一次调用** | 由 `dlaed4` 内部算 | 循环内**零同步**；每个根只写自己的 δ 列 `Q + LDQ*is` | [CORE_dlaed4 doxygen](https://icl.utk.edu/projectsfiles/plasma/html/doxygen/group__CORE__double_gab7b88d94f96333ae870c7fdafe41c194.html) + [core_dlaed4.c 源码](https://raw.githubusercontent.com/ecrc/ooc-cholesky/master/core_blas/core_dlaed4.c) |
| **MAGMA** | **没有 GPU 求根 kernel**。仓库中不存在任何 `dlaed*` / `dstedc*` / `dlasd*` 文件；`dsyevd_gpu.cpp` 只把三角化/回代搬上 GPU，三角三对角本征问题交给 CPU LAPACK `DSTEDC` | — | — | — | `gh api /repos/icl-utk-edu/magma/git/trees/master?recursive=1 --jq '.tree[].path'` 过滤 `stedc\|lasd\|dlaed` 结果为空；[dsyevd_gpu.cpp](https://raw.githubusercontent.com/icl-utk-edu/magma/master/src/dsyevd_gpu.cpp)；[heevd doxygen](https://icl.utk.edu/projectsfiles/magma/doxygen/group__magma__heevd.html) |
| **ELPA** | 一个根一次调用；**根与根之间没有并行**，并行在节点/矩阵层 | **纯二分法**，`do iter=1,200`，无 Newton、无插值 | 区间中点 + 用 `1 + ρΣz²/(d−x)` 的符号选 `dshift` | 每根独立 | [solve_secular_equation_template.F90](https://elpa.mpcdf.mpg.de/documentation/doxygen/ELPA_DOXYGEN_PAGES/ELPA-2024.05.001/html/solve__secular__equation__template_8F90_source.html) |
| **Gates 2018（SVD 的 D&C）** | **循环体 (5) 一个根 = 一个 OpenMP 迭代**，显式 `parallel for` | 割线方程求根（式 5） | 论文未展开（引 LAPACK 路线） | **"Synchronizations are needed after (5) and (6)"** —— 根循环内部无同步，循环之间 2 次 | [Parallel Computing 74:3–18, Algorithm 4](https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf) |
| **cuSOLVER `Dsyevd`** | 黑盒；文献只给时间占比，不给内部结构 | — | — | — | [arXiv:2410.02170](https://arxiv.org/html/2410.02170v1) 只说"D&C 占 `Dsyevd` 约 3%" |
| **rocSOLVER STEDC** | 存在，且暴露了一个**精度陷阱**（见 §5.6） | — | — | — | [ROCm commit 01c2dc2](https://github.com/ROCm/rocm-libraries/commit/01c2dc297217c0371fd32588feed03597b0bfc3b) |

**PLASMA 的求根并行内核本体（全文，25 行）**：

```c
int CORE_dlaed4(int n, int K, double *D, double beta, double *Q, int LDQ,
                const double *D0, const double *Z, const int *INDX,
                int start, int end )
{
    int i, is, id, info;
    end = min(end, n);
    for (i=start; i<end; i++){
        is = INDX[i];
        if (is < K){
            id = is+1;
            PLASMA_FCALL(dlaed4, DLAED4)(&K, &id, D0, Z, Q+LDQ*is, &beta, D+is, &info);
            if (info != 0){ coreblas_error(info, "numerical error in dlaed4\n"); return info; }
        }
    }
    return PLASMA_SUCCESS;
}
```

读法（这是全篇最关键的证据）：
- `for (i=start; i<end; i++)` —— **并行维度就是根的序号**，`[start,end)` 是一个线程分到的连续区间。
- 输入只有 `D0, Z, beta`（**全节点共享、只读**）和 `id`（自己的极点号）；输出只有 `D+is`（自己的 λ）和 `Q+LDQ*is`（**自己那一列 δ**）。
- **没有任何 reduction、没有原子操作、没有跨迭代状态**。这在硬件层面证明了"根零依赖"。
- `if (is < K)` —— 被 deflate 的根直接跳过（它们已经是精确值）。

### 1.3 "1024 个独立根"这种尺度，文献里是什么粒度？

**答案：一根一线程（OpenMP 迭代），没有更细的粒度。** 检索不到任何把"一个根"压到 SIMD lane / warp lane 上的实现。

- PLASMA / Gates 2018 都是"一根 = 一次 OpenMP 迭代"；1024 个根就是 1024 次迭代，分给 N 个核。
- **`gh search code "CORE_dlaed4" --limit 10`** 与 **`gh search code "dlaed4" --limit 20`** 的结果：全部是 LAPACK 的移植（OpenBLAS / CLAPACK / SciFortran / riscv-blas / lisp 绑定…），**没有任何 GPU / SIMD / batched 实现**。
- 结论：**"一根一 lane" 在公开文献与开源代码里是空白**（§8 已列）。这既是机会，也意味着没有先例可抄，所有分歧处理都要自己设计（§3）。

### 1.4 初始猜测各家怎么做

| 来源 | 初始猜测 | 是否依赖其它根 |
|---|---|---|
| `dlaed4`（LAPACK） | `I=N` 时 `MIDPT = RHO/2`；否则用 `DEL/C/W` 判 `ORGATI`（原点在 `i` 还是 `i+1`），再在 `DLTLB/DLTUB` 括号内取值 | **否** |
| Arbenz 教材 / Li 的 Matlab 参考实现 | `λ = (d_i + d_{i+1})/2`，然后看 `1+ψ₁+ψ₂` 符号决定往左半还是右半区间走 | **否** |
| ELPA | `x = (d(i)+d(i+1))/2`，`y = 1+ρΣz²/(d−x)`，`y>0` 则 `dshift=d(i)` 否则 `d(i+1)`；`i==n` 时 `b = ρΣz²+1` | **否** |

**三家都是"逐区间、只看 d 和 z"的局部猜测。** 这直接回答 §4 的核心疑问。

---

## §2 迭代次数还能不能进一步压

### 2.1 方法清单

| 方法 | 收敛阶 | 全局收敛/迭代上界 | 每迭代代价 | 适合 SIMD？ | 出处 |
|---|---|---|---|---|---|
| **Li 1994 Hybrid（LAWN89）** —— `dlaed4` 用的 | 局部二次（3 极点有理插值 + 二次求根） | 有括号保护；`MAXIT=30`，不收敛返回 `INFO=1` | O(K) | 中（有 `SWTCH/SWTCH3` 分支） | [netlib dlaed4.f](https://netlib.org/lapack/lapack-3.1.1/SRC/dlaed4.f)（源码里 `MAXIT PARAMETER ( MAXIT = 30 )`） |
| **Gu–Eisenstat 的 3 极点插值 + 二次解** | 二次 | 有；教材说 "**usually 2 to 3 steps are sufficient**" | O(K) | 好（无 while 语义差异，只是循环次数） | [Arbenz §5.6/§5.8 式 (5.36)(5.38)](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf) |
| **纯二分（ELPA）** | 线性 | **绝对**（最多 200 步，`x==a` 或 `x==b` 提前退出） | O(K) | **最好**（迭代数恒定 = 位宽） | [ELPA 源码](https://elpa.mpcdf.mpg.de/documentation/doxygen/ELPA_DOXYGEN_PAGES/ELPA-2024.05.001/html/solve__secular__equation__template_8F90_source.html) |
| **Bini & Gemignani 1994** | — | **"a globally convergent iteration scheme is proposed"** —— 这是唯一被明确称为全局收敛的 D&C 求根格式 | O(K) | 好 | [Numer. Math. 67:403–425](https://doi.org/10.1007/s002110050035)；[zbMATH 条目](https://portal.mardi4nfdi.de/wiki/Item:Q1330380) |
| **Halley（三次）** | 3 | 需括号保护 | O(K) | 好 | [arXiv:2604.27325 §2.3.3](https://arxiv.org/html/2604.27325) |
| **hybrid-section（先用割线类方法夹窄区间）** | — | 先窄后快，把上限变成常数 | O(K) | **好**（固定步数） | [arXiv:2604.27325 §2.3.2](https://arxiv.org/html/2604.27325) |
| **Brent / Ridders / 抛物线** | 超线性 | 有括号则保证收敛 | O(K) | 中 | [Brent 说明](https://phys.uri.edu/nigh/NumRec/bookfpdf/f9-3.pdf)、[Ridders 讲义](https://people.math.wisc.edu/~rycroft/am225/notes/am225_ridders.pdf) |
| **Anderson 加速** | 视情形 | 理论针对"Jacobian 奇异"等情形，多用于方程组 | O(K) | 差（需要历史窗口 + 全局耦合） | [arXiv:2207.12334](http://arxiv.org/pdf/2207.12334v1)、[arXiv:2508.12513](https://arxiv.org/pdf/2508.12513v2) |
| **Aberth–Ehrlich / Durand–Kerner（同时求全部根）** | 3 / 2 | 是 | **O(K²) 或更多**（每根要看所有别的根） | **不适合**（见 2.2） | [Aberth method](https://en.wikipedia.org/wiki/Aberth_method)、[GPU 高次多项式求根](https://sciencedirect.com/science/article/pii/S1877750316304641)、[SIMD 多项式求根](https://doi.org/10.1109/icpads.2005.145) |

### 2.2 Aberth / Durand–Kerner 对 secular 方程适用吗？——**结论：不适用，也不必要**

- 同时求根法的价值在于"没有任何根的初始信息"时用"互相排斥"项防止多根收敛到同一处。**secular 方程恰恰相反**：`n` 个根被 `n+1` 个极点 `d_1 < d_2 < ... < d_{n+1} = d_n + ‖v‖²` **严格隔开**，第 `i` 个根必在 `(d_i, d_{i+1})` 内（[Arbenz Algorithm 5.3 step 2–3](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)）。区间已知 ⇒ 排斥项是白付的。
- 代价：Aberth 每迭代每根要看所有其它根 ⇒ `O(K²)`，而 `dlaed4` 每迭代每根只看 `d` 和 `z` ⇒ `O(K)`。**多一个 `K` 倍**。在 `K=256` 上是 256× 的额外代价换"收敛阶 3 而不是 2"，不划算。
- `[推导]` 数量级：Li hybrid 均值 ~1.5 步、阶 2 ⇒ 精度 ~1e-6；Aberth 阶 3 需要 ~2 步。步数几乎一样，单步贵 256 倍。

### 2.3 迭代次数的最坏情况分布：**查不到**

- **明确声明：检索未找到任何人公开统计过 `dlaed4` 的迭代数直方图 / 分布 / 尾部分位数。** 检索词包括 `dlaed4 secular equation iteration count`、`worst case iterations dlaed4`、`secular equation iteration count`。
- 能拿到的只有两点：教材的定性"usually 2 to 3 steps"[Arbenz §5.6](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)，以及 LAPACK 源码的硬上限 `MAXIT=30`+`INFO=1` 失败路径 [dlaed4.f](https://netlib.org/lapack/lapack-3.1.1/SRC/dlaed4.f)。
- `[推导]` **峰值/均值比 ≈ 30/1.5 = 20×（若按最坏路径）或 ~15/1.5 = 10×（若按我们已有的 15–16 次观测）**。这个比值就是 SIMD 化的全部痛点：串行时你付出的是"总和"，并行时你付出的是"最大值 × lane 数"。

### 2.4 "压峰值迭代数"（而非平均）有哪些专门手段

| 手段 | 做法 | 代价 | 适用性 |
|---|---|---|---|
| **定迭代数（fixed-iteration）** | 把数据相关的 `while` 换成固定 `T` 步；`T` 取实测分布的 99.9 分位（如 4） | 平均多算 ~2 步，但**墙钟从 `max` 变成常量** | **首选** |
| **预扫描 / 两遍法** | 第一遍全体 lane 只跑"半区间二分"固定 `s` 步（如 8 步，把区间缩到 1/256），第二遍固定 2 步 Newton | 多一遍 O(K²) | 好（Bini–Gemignani 的全局收敛保证正好支撑） |
| **最难根先行 + 动态负载均衡** | 先算所有根的首步估计，把预计最难（`|f'|` 最小）的根排到最前 | 需要排序 ⇒ gather/scatter | **在 64-lane 定宽向量上收益低**（见 §3.4） |
| **compact / worklist** | 收敛的根移出向量，剩下的压实 | GPU 上成熟（§3.3）；AIV 上没有 warp 压缩原语 | 只在"峰值 ≫ 均值"时才赚 |
| **Progressive batch dimension shrinkage** | 每轮迭代后把已收敛的根从 batch 维度里剔掉，batch 越来越小 | 需要连续收缩与重排 | 已被 2026 年的 batched D&C 采用：[arXiv:2604.27325 §2.3.4](https://arxiv.org/html/2604.27325) |
| **降低收敛阈值** | Li 的退出判据是 `|η| ≤ 10·eps`（相对移位后的量），远严于判据 `1e-4`；放宽到 1e-6 可掉 1 步 | 正交性略降 | **值得做**（见 §5.8） |

`[推导]` 关键量：若单步代价 `c·K`（`c`≈6–10 个向量语句），每根迭代数 `t_i`，共 `K` 个根，则串行墙钟 `≈ mean(t)·c·K²`，定迭代数并行墙钟 `≈ T·c·K²/64`。**加速比 = 64·mean(t)/T**。取 `mean(t)=1.5, T=4` ⇒ 24×。取 `T=2` ⇒ 48×。这是"压峰值"最直接的收益公式。

---

## §3 SIMD 向量化求根

### 3.1 两条正交的并行轴，代价完全相同（重要）

合并节点的 secular 求解天然有两个维度：**根轴 `i=1..K`** 和 **极点轴 `j=1..K`**。两种布局：

| 布局 | lane 装什么 | 单次迭代的向量语句数 | 特点 |
|---|---|---|---|
| **A：j-lanes（极点进 lane）** | 一个根，64 个极点 | `K/64`（每根） | 总和与 `K` 无关的小向量；需要跨 lane reduction（`ReduceSum`）；**这就是现在最可能已经在用的形态** |
| **B：i-lanes（根进 lane）** | 64 个根，每 lane 串行扫极点 | `K`（每 64 根） | 无 reduction；发散需 mask；**δ 布局是 K×K，正好是 `dlaed3` 本来就要的** |

`[推导]` **两种布局的向量语句总数完全相同**：
- A：`K_roots × mean(t) × (K/64)`
- B：`(K_roots/64) × mean(t) × K`
两者恒等。**所以"从串行改成 256-lane 并行"本身不省任何算力，只省"串行链条的长度"。** 墙钟收益只来自两处：(i) 原来 64 个 lane 只服务一个根、现在服务 64 个根 ⇒ 有效 lane 利用率从"1 根/向量"变成"64 根/向量"（**但前提是现在真的是 j-lanes 且只在 1 个根上工作**）；(ii) 去掉 `while` 的数据相关尾巴。

**这个判断决定了收益量级（§6）**：如果现有实现在 `j` 方向已经吃满 64 个 lane，那么改成 `i`-lanes 的算力收益是 **1×**，唯一的收益来自"峰值迭代数"和"去掉分支"。

**B 布局的一个隐藏红利**：`dlaed3` 要构造 `Z(i,j) = v̂_j / (d_j − λ_i)`（见 Arbenz 的参考实现 `Q = (dvec).\(V*e')`），本来就是 `K×K`。所以 `lane = 根` 的 δ 矩阵**不需要任何转置**，与后面的特征向量构造天然对齐。出处：[Arbenz §5.8.1 的 Matlab 脚本](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)。

### 3.2 "一个根收敛了，它所在的 lane 怎么办？"

三条路，代价差一个数量级：

| 方案 | 语义 | 代价 | 在 AIV 上可行？ |
|---|---|---|---|
| **(a) mask / predicate 空转** | 收敛的 lane 保持 mask=0，继续跟着跑满 `T` 步；写回被 predicate 屏蔽 | 最坏 `T×` 空转；**但没有额外指令** | **是**（最便宜） |
| **(b) compaction（压实）** | 把已收敛的根从向量里移走，剩下的根前移 | 每次压实 ≈ 1 个 mask + 1 个前缀和 + 1 个 `Gather`/`Scatter`；还要维护"谁是谁"的索引表 | 可以，但代价高（见 3.4） |
| **(c) worklist / 动态队列** | 全局工作队列，谁空谁取 | 需要原子 + 全局内存往返；延迟爆炸 | **不建议**（AIV 无 Scheduler） |

**结论：定 `T` 之后，(a) 是最优点。** 只有当 `E[T] ≪ max_i t_i` 的比值极大（例如峰值 30、均值 1.5）时才考虑 (b)。

### 3.3 GPU 上的分歧处理 → 昇腾 AIV 的对应

GPU 的成熟做法（可作为设计灵感，但不能照搬）：

- **Active thread compaction**：把不活跃的线程从 warp 里压出去，减少 SIMD 空转 —— [Wald 2011](https://sci.utah.edu/~wald/Publications/2011/PathCompaction/compact.pdf)。
- **Bypass-enabled thread compaction**：在执行路径层面做压实 —— [Springer 2020](https://link.springer.com/article/10.1007/s12204-020-2240-x)。
- **细粒度硬件 worklist**：用硬件队列吃不规则算法的不均衡 —— [IISWC 2014](http://ieeexplore.ieee.org/document/7011379)。
- **任务并行 GPU 动态调度（Atos）**：把 BSP 放松成任务并行，隐含负载均衡 —— [arXiv:2112.00132](http://arxiv.org/pdf/2112.00132v1) / [ICS 2022](https://doi.org/10.1145/3545008.3545056)。
- **Divergence-Aware Queueing（DAQ）**：按用户定义准则分队列，专门压 warp 分歧 —— [GTaP, arXiv:2604.05982](https://arxiv.org/html/2604.05982v2)。

**昇腾 AIV 的对应关系（这是本节的核心）**：

| GPU 概念 | 昇腾 AIV 上有吗 | 替代做法 |
|---|---|---|
| warp（32 个有独立 PC 的线程） | **没有**。AIV 是单指令向量单元，64 lane 共享同一个 PC | 只能 mask |
| `__ballot` / active mask | **有**：AscendC 的 `Select`/`selMask` 逐 bit 选择（`selMask` 为 1 取 src0，为 0 取 src1），另有逐 bit `mask` 模式；`asc_get_mask_spr` 在 Atlas A2 系列**不支持**读取 SPR mask 值 | [Ascend C SIMD API Select](https://blog.csdn.net/gitblog_00319/article/details/157669388)、[asc_get_mask_spr 支持矩阵](https://asc.gitcode.com/api/SIMD-API/c_api/reg_compute/reg_mask/asc_get_mask_spr.html) |
| reconvergence stack | **没有** | 不需要（本来就没有分支发散，只有"循环次数不同"） |
| stream compaction（prefix-sum + scatter） | 需自己搭：mask → `ReduceSum`/前缀和 → `Gather(srcOffset)` | `Gather` 存在于 AscendC 离散与聚合 API | 
| warp-level 早退 | **没有意义**：一个向量里任一根没收敛，整个向量都要再跑一遍 | 定迭代数 + mask |

**关键结论**：AIV 上"分支发散"根本不花钱（没有分支），**唯一花钱的是"数据相关的循环次数"**——因为一个 64-lane 向量必须跑到 64 个根里最慢那个的步数。所以**并行化的全部工程重心应放在"把 `while` 变成 `for T`"**，而不是放在分歧处理上。

硬件口径核对：AIV 一次 256 B ⇒ fp32 64 lane（[HPC101 Lab3.5 讲义](https://github.com/ZJUSCT/HPC101/blob/main/docs/lab/Lab3.5-AscendC-Op/index.md)："Vector 单元 256B(VLEN)"）；910B4 有 20 个 Cube + 40 个 Vector、每 block 192 KB UB（[OminiX 910B4 datasheet 摘录](https://github.com/OminiX-ai/OminiX-Ascend/blob/main/docs/ascend_910b4_datasheet.md)，其引 arXiv:2505.15112）。⚠️ 未见 CANN 官方 ISA 手册原文，标为待核实（§8）。

### 3.4 一根 lane vs 一根线程：为什么"根池"其实是 1024 而不是 256

判题是 `(n, batch) = (256, 4)`。**4 个 batch 是完全独立的 eigh**，所以同一个合并节点上一共有 `4 × K` 个根需要求。顶层 `K=256` ⇒ **1024 个根** ⇒ 64-lane 下正好 **16 个满向量**。

这个观察有三个直接后果：
1. **向量利用率天然拉满**：不需要为"K 不是 64 的倍数"发愁（`4×128=512`、`4×64=256`、`4×32=128`，全是 64 的整数倍）。
2. **同层所有 lane 的内层循环长度一致**（同一个 `K`），只有迭代步数不同 ⇒ 代码路径均匀，只有 mask 在变。
3. `[推导]` 顶层单次迭代的向量语句数：`16 向量 × K=256 步 = 4096` 条；若 `mean(t)=1.5` 且定 `T=2`，整个顶层的求根 ≈ `8192` 条向量语句。对照顶层特征向量累积 `2·K³/64 = 2·262144/64 = 8192` 条 —— **两者同量级**。这个对照很重要：说明定 `T=2` 时求根并不比累积便宜多少，收益主要来自"串行链消除"而非"算力节省"。

**重要限制**：不同的 `K` 在不同层，不能把 `K=256` 的根和 `K=32` 的根塞进同一个向量（内层循环长度不同）。必须在**同一层内**做 batch 合并。

---

## §4 ★Löwner 定标与根依赖的判决：根到底有没有依赖

> **结论先行：根之间零依赖。** 那个"`τ_k` 依赖已算根"的印象，来自把**两个完全不同的 shift 混为一谈**：
> ①Arbenz §5.8 说的 "a shift of variables" = **坐标原点平移到最近的极点**（逐区间、由数据决定、可在任何根之前算）；
> ②Gu–Eisenstat / Löwner 的 `τ` = **把"算出的 λ 不精确满足割线方程"这一残差吸收进 `v̂` 的手段**（在**特征向量阶段**，依赖所有根，但依赖是"全对全"而不是"顺序"）。

### 4.1 四条独立证据链

**证据 A：`dlaed4` 源码（逐行读过）**

[netlib LAPACK 3.1.1 `dlaed4.f`](https://netlib.org/lapack/lapack-3.1.1/SRC/dlaed4.f) 的机制：
- `TAU` 声明在 `Local Scalars` 里 —— **每次调用从零构造，`SAVE` 都没有**。
- 初值来源：`ORGATI` 由 `D(I)`/`D(IP1)` 与 `DEL`/`C`/`W` 的局部分支决定；`TAU` 初值由 `DLTLB`/`DLTUB`/`MIDPT`/`ETA` 这些**全部由入参 `D, Z, RHO, I` 决定**的局部量给出。
- 循环体里的写：`DELTA(J) = DELTA(J) - ETA`（只动本根的 δ 向量）、`TAU = TAU + ETA`。**没有读任何"上一个根"的东西。**
- `DELTA` 的语义（源码注释）："If N .GT. 2, DELTA contains `(D(j) - lambda_I)` in its j-th component" —— 是 `d` 的差分，**不是上一个根的差分**。
- 每个根的 entrada 完全相同（`K, id, D0, Z, beta`），只有 `id` 变 —— 这正是 PLASMA `CORE_dlaed4` 里看到的形态。

⇒ **`dlaed4` 是纯函数 `f(D, Z, RHO, I) → (λ_I, δ_I)`。**

**证据 B：Arbenz 教材 §5.8 原文**

> "The zeros of the secular equation can be computed accurately by the method presented in section 5.6. However, **a shift of variables is necessary. In the interval (d_i, d_{i+1}) the origin of the real axis is moved to d_i if λ_i is closer to d_i than to d_{i+1}, i.e., if f((d_i+d_{i+1})/2) > 0. Otherwise, the origin is shifted to d_{i+1}. This shift of the origin avoids the computation of the smallest difference d_i − λ (or d_{i+1} − λ) in (5.35), thus avoiding cancellation in this most sensitive quantity.**"
> —— [Arbenz, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, ch.5 §5.8](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)

- shift 的判据是 `f((d_i+d_{i+1})/2)` 的符号，**只依赖 `d` 与 `v`**，与"别的根算没算出来"无关。
- 原文自己给的**目的**是"避免 `d_i − λ` 的抵消"—— 是**精度**需求，不是**依赖**需求。
- 参考实现（同节 Matlab `zerodandc`）里 `psi1/psi2` 也是从 `d(1:i)`/`d(i+1:n)` 与当前 `lambda` 现算，无历史。

**证据 C：PLASMA 的实现（§1.2 的 25 行）**

并行循环体里对每个根只传 `D0, Z, beta, id`。**如果根之间有依赖，这个函数就不可能是 `for` 循环。**

**证据 D：Gates 2018 Algorithm 4 的原文**

> "Eqs. (5)–(8) are each **loops over m independent values**, which can thus be implemented as **parallel for loops with OpenMP**. **Synchronizations are needed after (5) and (6).**"
> —— [Gates, Tomov, Dongarra, *Parallel Computing* 74 (2018) 3–18](https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf)

作者明确写"independent"，并把同步点限定在**循环之间**（`(5)` 之后、`(6)` 之后），一共两次。

### 4.2 那个"依赖"到底是什么 —— 逐位可复现性会不会被破坏

**两个 barrier 的来源（不是顺序依赖，是数据依赖）：**

```
Phase 1:  for i in roots:  λ_i  ← solve_secular(D, Z, ρ, i)      // 完全独立
          ─────────────── barrier ───────────────               // 因为 Phase 2 要读全部 λ
Phase 2:  for k in 1..K:   v̂_k ← 由 ∏_{j=1..K} |d_k − λ_j| 得到  // 每个 k 独立，但读全部 λ
          ─────────────── barrier ───────────────
Phase 3:  for i in roots:  Z(:,i) ← v̂ / (d − λ_i)，再归一化       // 完全独立
Phase 4:  累积 Q ← Q · [Z]   （这是 K³ 的 GEMM，与求根无关）
```

**Phase 2 的公式**（Arbenz §5.8.1 的参考实现，逐字）：

```matlab
for k=1:n
  V(k) = prod(abs(dvec(k,:))) / prod(d(k) - d(1:k-1)) / prod(d(k+1:n) - d(k));
  V(k) = sqrt(V(k));
end
```

这里 `dvec` 是调用 `zerodandc` 时同步产出的 `n×n` δ 矩阵，`dvec(k,j) = d_j − λ_k`（第 `j` 列是第 `k` 个根的 δ 向量）。于是 `prod(abs(dvec(k,:))) = ∏_{j=1..n} |d_j − λ_k|` —— **对每个 `k`，乘积只扫自己那一行的 `n` 个元素**，但这一行里装的是**全部 `n` 个根各自的 λ**。也就是说：`v̂_k` 依赖**全部 λ_j**（因为 δ 矩阵的每一列对应一个不同的根），而 `k` 与 `k'` 之间**互不依赖**。

⇒ **这就是"全对全读、按 k 独立写"**：一个 barrier，不是一条串行链。**逐位可复现性不受影响**（每个 `k` 的乘除序列固定）；唯一可能变的可复现性来源是"若有人用串行累乘 `∏` 而并行化后改了结合顺序"——只要乘积按固定顺序做就行。

### 4.3 "先批量算所有根的初始猜测，再并行 Newton" 可行吗？——**可以，而且这就是文献的标准做法**

- **Arbenz/Li 的初始猜测**：`λ = (d_i+d_{i+1})/2`，只需 `d`。**全部 `K` 个初始猜测可以在 `O(K)` 时间内一次性算完，不需要任何根。**
- **ELPA 的 `dshift` 选择**：`y = 1 + ρΣ_j z_j²/(d_j − x)`，`x = (d_i+d_{i+1})/2`。每个 `i` 只用 `d` 和 `z`，**也是 `O(K²)` 但完全并行**。
- **`dlaed4` 的初值**：`ORGATI`/`MIDPT`/`DLTUB` 全部局部。
- **Gates 2018 的 `(5)` 就是"先算初始 + 迭代"的整块 `parallel for`**。

⇒ 方案成立。三阶段伪代码（**不实现**）：

```
Stage A（O(K²)，全并行，无依赖）：
  for i in 1..K:  取 (lo_i, hi_i) = (d_i, d_{i+1})；s_i = sign(f((lo_i+hi_i)/2))；origin_i = lo_i 或 hi_i
Stage B（O(T·K²)，全并行，定 T 步，无依赖）：
  for t in 1..T:  for i (lane): λ_i ← 一步 Li/Newton/Halley，带括号更新，mask 掉已收敛
Stage C（O(K²)，全并行，一 barrier）：
  v̂ ← Gu-Eisenstat 产品式；Z(i,j) ← v̂_j / (d_j − λ_i)
```

### 4.4 判决表

| 问题 | 判决 | 依据 |
|---|---|---|
| `Gu & Eisenstat 1995` 的 Löwner `τ_k` 是否只用已算根？ | **不是"只用已算根"，而是"用全部根"**（在全对全意义下） | Arbenz §5.8.1 的 `∏_{j} |d_j − λ_k|` |
| `τ_k` 能不能预先算？ | **不能**（它是根的残差）；但 `λ` 的**位移原点**可以预先算 | 两个 shift 的区分 |
| LAPACK `dlaed4` 的位移策略是"用上一个根的位移"吗？ | **不是**。`TAU` 是调用内局部变量 | [dlaed4.f](https://netlib.org/lapack/lapack-3.1.1/SRC/dlaed4.f) |
| 并行会破坏逐位可复现性吗？ | **不会**（每根运算序列不变）。唯一要注意：`∏` 的结合顺序要固定 | 同上 |
| 能不能"先批量初始猜测再并行 Newton"？ | **能，且是标准做法** | Gates 2018 Algorithm 4；Arbenz Algorithm 5.3 |

---

## §5 精度：并行 vs 串行、fp32 可不可靠、正交性

### 5.1 正交性损失的主导项确实是割线方程解（Lemma 5.1）——而且它是"对的"性质

> **Lemma 5.1**（Dongarra & Sorensen 的形式，见 [Arbenz 式 (5.33)(5.34)](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)）：令 `q_λ^T = (v_1/(d_1−λ), ..., v_n/(d_n−λ)) · [ρ f'(λ)]^{1/2}`，则对任意 `λ, μ ∉ {d_1,...,d_n}`：
>
> `|q_λ^T q_μ| = |f(λ) − f(μ)| / ( |λ−μ| √(f'(λ) f'(μ)) )`

原文对此的解读（逐字）：

> "Formula (5.34) indicates how problems may arise. In exact arithmetic, if λ and μ are eigenvalues then f(λ)=f(μ)=0. **However, in floating point arithmetic this values may be small but nonzero, e.g., O(ε). If |λ−μ| is very small as well then we may have trouble!**"

**这条对我们极其关键，因为它说明正交性误差是"一对根"的联合性质**：
- 分子 `f(λ)−f(μ)` 是**两个根的残差之差** ⇒ 如果任一 lane 提前停在松阈值上，这一对的 `|q_λ^T q_μ|` 立刻变差。
- 分母 `|λ−μ|` ⇒ **聚类对是唯一真正的风险**，与"并行/串行"无关。

⇒ **并行化本身不改变 Lemma 5.1**。它只改变一件事：如果并行实现用 per-lane 自适应早停，就会让各根的残差不再统一，从而把分子放大。**对策：全局统一阈值，禁止 per-lane 早停。**

### 5.2 朴素公式 vs Gu–Eisenstat 的实测差距（教材表格）

Arbenz 构造了 `A = D + vv^T`（`β` 控制聚类程度），比较"直接用 (5.15) 算特征向量"（算法 I）与"先用 `v̂` 修正"（算法 II）：

| β | 算法 I `‖Q^T Q − I‖` | 算法 II `‖Q^T Q − I‖` | `‖AQ − QΛ‖` (I / II) |
|---|---|---|---|
| 0.1 | 3.4e-15 | 2.3e-16 | 5.9e-15 / 9.4e-16 |
| 0.01 | 3.9e-14 | 5.6e-16 | 6.9e-14 / 5.2e-16 |
| 1e-4 | 5.7e-12 | 2.2e-16 | 6.4e-12 / 4.4e-16 |
| **1e-8** | **8.3e-08** | **2.5e-16** | 1.0e-07 / 9.4e-16 |

出处：[Arbenz Table 5.2](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)（Table 5.1 是算法 I 单独的版本，`β=1e-8` 时同为 `8.3188e-08`）。

**这是"必须做 `v̂` 修正"的直接证据**：不修正时误差 ∝ `1/|λ−μ|` 一路涨到 `8e-8`（再聚一点就破 `1e-4`），修正后钉死在机器精度。

### 5.3 文献标称的正交性量级

- **QR 与 D&C 的正交性都是 `O(ε√n)`** —— [arXiv:1304.1864 §1](https://arxiv.org/html/1304.1864v3)："Methods like QR and DC, however, attain superior results with **orthogonality of `O(ε√n)`**"。（同文说 MRRR 一般只有 `O(1000 n ε)`。）
- **Gu–Eisenstat 的 D&C 有更强的界** —— [arXiv:2410.21550](https://arxiv.org/html/2410.21550v2) 在分析 GE95 时给出 `‖Ũ^T Ũ − I‖ ≤ ε/n²` 量级的正交性保证。

### 5.4 `[推导]` fp32 够不够（对照判据 `|Δλ| ≤ 1e-4 + 1e-4|λ|`、`‖V^T V − I‖_F ≤ 1e-4`）

- fp32：`ε = 1.19e-7`；`n = 256` ⇒ `ε√n = 1.19e-7 × 16 = 1.9e-6`。
- 判据是 **Frobenius 范数** `≤ 1e-4`。`‖V^TV−I‖_F` 含 `n(n−1) = 65280` 个非对角元，若均匀则每对 `≈ 1e-4/√65280 = 3.9e-7`。
- `1.9e-6` 是**最大值**语义（`O(ε√n)` 通常指 max），与"每对平均 3.9e-7"不同量纲，但**同一数量级**：**余量约 5–50×，不宽裕但够用**。
- **真正会破局的是聚类**：Lemma 5.1 的 `1/|λ−μ|` 因子在 `|λ−μ| ~ ε‖A‖` 时可把误差放大到 O(1)。这在我们判题里可能触发（benchmark 矩阵若含重复/近重复特征值）。
- 缓解：`exp_*` 里如果已有"聚类则升 fp64 精修"的路线，应该保留（本目录 `LIT_MIXED_PRECISION_EIG.md` / `LIT_RQ_REFINE.md` 已覆盖，不重复）。

### 5.5 并行化会不会让精度变坏？——**不会，但有三个前提**

1. **所有 lane 用同一个残差阈值**（禁止 per-lane 早停，见 §5.1）。
2. **δ 必须由"同一个 `d` 与各根自己的 `λ`"现算**，不能为了省事复用别的根的 δ（这会把 `d_j − λ_i` 算成 `d_j − λ_{i'}`，直接引入 `|λ_i − λ_{i'}|` 级误差）。
3. **`v̂` 修正必须做**（§5.2）。这是 D&C 正交性的命门，跟并行无关。

### 5.6 一个与并行无关但会伪装成"并行精度问题"的陷阱

**STEDC 的 merge 不是 scale-invariant。** —— [ROCm commit 01c2dc2 "Normalize the tridiagonal matrix in STEDC"](https://github.com/ROCm/rocm-libraries/commit/01c2dc297217c0371fd32588feed03597b0bfc3b)：

> "STEDC's divide-and-conquer merge is not scale invariant. Once the norm of the tridiagonal matrix drops below roughly `1/sqrt(n)`, it starts deflating eigenvalues that are distinct, and the error grows in proportion to `1/norm` until, at a norm of order `eps`, the merge [breaks down]."

⇒ 如果我们的实现没有先把三对角归一化，任何"并行 vs 串行"的精度对比都会被这个效应淹没。**做对比实验前必须先归一化。**

### 5.7 fp32 版 `dlaed4`（即 `slaed4`）可靠吗？

- **查不到任何公开的 `slaed4` vs `dlaed4` 精度对比 / 误差分析。** 检索词包括 `slaed4 accuracy`、`single precision secular equation`、`fp32 divide and conquer eigenvalue accuracy`。
- 能拿到的间接证据：
  - LAPACK 本身提供 `slaed4`（[OpenBLAS 镜像的 `dlaed4.f` 头部注释与 `s` 版本并列](https://github.com/OpenMathLib/OpenBLAS/blob/develop/lapack-netlib/SRC/dlaed4.f)），说明官方认为它在 fp32 下是可用的实现（`MAXIT=30` 同样适用）。
  - 精度理论只到 `O(ε√n)` 这一层（§5.3），没有 fp32 专属的实测。
  - MRRR 的混合精度工作证明"低精度 + 高精度精修"在三角三对角本征问题上是可行路线 —— [arXiv:1304.1864](https://arxiv.org/html/1304.1864v3)（结论是混合精度能达到与 QR/DC 同等或更好精度，代价很小）。
- **我们自己的 `exp_fp32_ortho_out.txt` / `exp_lapack_drivers_out.txt` 是本机实验，不是文献**，引用时必须区分。

### 5.8 停止判据：文献给的比我们的判据严得多

- Li 的参考实现退出条件是 `while abs(eta) > 10*eps`（[Arbenz §5.8.1 的 `zerodandc`](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)）—— 相对**移位后的量**，对 fp64 是 2.2e-15。
- 我们的判据 `|Δλ| ≤ 1e-4 + 1e-4|λ|`（fp32 下 `ε|λ| ≈ 1.2e-7|λ|`）比它松 **~6 个数量级**。
- `[推导]` 这意味着**有巨大空间把 `T` 压到 2**：从 `midpoint` 出发，2 步 quadratically-convergent 迭代已能到 `(1/2)^2^2 ≈ 1e-1` 相对区间宽度的平方级别…更准确地说，Li 的第一步就给出近似二次收敛，2 步后残差已在 `1e-6·‖A‖` 量级，远好于 `1e-4`。**但要注意**：放松每根的精度会通过 Lemma 5.1 影响正交性，所以阈值应统一并做实验标定，不能只看 `Δλ`。

---

## §6 收益量级 —— 含"48%"与"90%"两个数字的核查

### 6.1 `[推导]` 先把"算术占比 0.4–2%"钉死：这个数是对的（作为算术占比）

Arbenz 给的复杂度：`T(n) = n³ + 2·T(n/2) = (4/3)n³`，其中 "step 10 costs `n³` flops"（特征向量累积），其余每步 `O(n²)`；并且 "finding a zero only requires `O(n)` flops. Thus, **finding all zeros costs `O(n²)`**"（[Arbenz §5.6/§5.7 式 (5.31)](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf)）。

于是求根的纯算术占比：

```
单节点 K:        secular = c·K²  （c = 每次 secular 函数求值的元素操作数，约 6–10）
                 accumulation = 2K³  （两个 GEMM：W̃U 与 Q̃V）
整棵树（4 层，8 叶 K=32）:
  Σ K² = 256² + 2·128² + 4·64² + 8·32² = 65536+32768+16384+8192 = 122880
  Σ 2K³ = 2·(16777216+4194304+1048576+262144) = 2·22282240 = 44564480
  比值 = 122880/44564480 = 0.276%
  × c(6~8) ⇒ 1.6% ~ 2.2%
```

⇒ **`0.4%–2%` 作为"纯算术（flop）占比"是正确量级。** 我们团队之前算的没错，只是它**不能当墙钟**。

文献里有独立佐证：ICL 对**双对角 D&C（`dlasd`）**的推导完全同构 —— "Without deflation, flops for multiplying `QU` is `n³ + O(n²)` … The total cost for divide-and-conquer thus satisfies the recursion `t_n = n³ + 2t_{n/2}` with solution `t_n ≈ 4/3 n³ + O(n²)`"（[ICL-UTK-1630-2019, §3.1.12](https://icl.utk.edu/files/publications/2019/icl-utk-1630-2019.pdf)）。

### 6.2 文献的墙钟数字：并行化求根循环到底买到了多少

**Gates, Tomov, Dongarra 2018**（[Parallel Computing 74:3–18](https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf)），`n = 20000`，20 核（两颗 10 核 Haswell E5-2650 v3）：

| 版本 | Gflop/s | 相对上一版 |
|---|---|---|
| 串行 D&C | 220 | — |
| **把 (5)–(8) 改成 OpenMP `parallel for`（含求根循环）** | **426** | **1.94×** |
| 再把 `W̃U`、`Q̃V` 丢给 GPU（3 个 GEMM） | 670 | 1.57× |

以及关键的一句定性：

> "The profile in Fig. 8 shows that the OpenMP version **shrinks the parallel loops noticeably, leaving just the deflation and gemms as major contributors**. The accelerated version improves the speed of the gemms, **leaving the deflation process as the dominant factor for further optimization**."
> "…while the merge step … does benefit from deflation, **the deflation step itself now dominates the time**."

⇒ **把求根循环并行的实测收益 = 1.94×（20 核）**，而且并行之后瓶颈立刻转移到 **deflation**。

### 6.3 核查 "Gates 2018 说并行化前 secular 占 ~48%" —— **这个说法查不到，很可能是误读**

- **论文正文里没有任何"48%"或"~50% 时间占比"的表述。**
- 论文里出现的 **47% 和 50%** 是**另一个意思**：
  > "Clusters of repeated singular values in the arithmetic(5) test causes significant deflation and is **26% faster** than the random test, while the geometric and log random tests had even more deflation and are **47% and 50% faster**, respectively, than the random test."
  —— 这是"**deflation 带来的加速**"，不是"secular 的时间占比"。
- `[推导]` 从 1.94× @ 20 核反解 Amdahl 串行比例：
  ```
  1/s = 0.5164 = (1−p) + p/20 = 1 − 0.95p
  ⇒ p = (1 − 0.5164)/0.95 = 0.509  ⇒  p ≈ 51%
  ```
  **即"(5)–(8) 这几组循环占 D&C 时间约 51%"**。注意：`(5)–(8)` 包括求根 **和** 特征向量构造/归一化，**不只是求根**。
- **建议表述**：不要说"Gates 2018 说 secular 占 48%"，应说"由 Gates 2018 的 1.94×/20 核实测反推，D&C 的 `(5)–(8)` 循环占约 51%（含求根+特征向量构造）`[推导]`"。

### 6.4 核查 "~90%（matrix products）" —— **原始出处讲的是三角化，不是 matrix products**

**真实出处**：`arXiv:2410.02170`（2024，*Extracting the Potential of Emerging Hardware Accelerators for Symmetric Eigenvalue Decomposition*，[HTML](https://arxiv.org/html/2410.02170v1)）：

> "…the tridiagonalization is not efficient at all, because it contains too many **BLAS2 operations (such as symmetric matrix vector multiplication (`symv`))**, which are not efficient and **takes over 90% of the total elapsed time**."
> "…given a matrix size 50K×50K on H100 GPU, **the tridiagonalization process takes over 95% (78.5 seconds out of 80.4 seconds)** [cuSOLVER], and **60% (43.5 seconds out of 73.5 seconds)** [MAGMA]."

⇒ **"~90%" 是三角化（BLAS-2 / `symv`）占 EVD 总时间，与 matrix products 无关。** 同文还给了更扎心的对照：

> "**cuSOLVER's well-optimized divide and conquer only takes about 3% of the time in the `Dsyevd` routine.**"

⇒ **文献共识：在大 `n` 的 GPU EVD 上，D&C（含 secular 求根）根本不是瓶颈；瓶颈是三角化 / bulge chasing。** 同文还说 bulge chasing 在 `n=65536` 时"consuming over one-fourth of the tridiagonalization elapsed time"。

### 6.5 那为什么我们的计数会得出"secular 占 71% 的向量语句"？

`[推导]` 唯一自洽的解释：**这 71% 是"AIV 上执行的向量语句"的占比，且 `K³` 的特征向量累积已经被搬到 Cube（不计入向量语句）。**

把合并节点的 AIV 侧语句拆开看（`K=256`，batch=4）：

| 项 | 向量语句数量级 | 说明 |
|---|---|---|
| 求根循环（定 T=2） | `16 向量 × 256 步 × 2 = 8192` | §3.4 算过 |
| δ/Z 构造 `Z(i,j)=v̂_j/(d_j−λ_i)` | `K²/64 × 4batch = 4096` | 纯 elementwise |
| `v̂` 乘积式 | `K²/64 × 4 = 4096` | elementwise + 一次 reduction |
| deflation（`dlaed2` 的扫描） | O(K²) 到 O(K³/…) 不定 | Gates 2018 说并行化后它变成主导 |
| 排序 / 置换 / gather | O(K²) | |
| 回代（`Q ← Q·Z`） | **在 Cube 上**，不计 | |

⇒ 如果 `K³` 累积不在 AIV 上，**求根 + δ + v̂ + deflation + 置换 合计确实可以占到 AIV 向量语句的 70%+**。**但其中"求根循环"只是其中一部分，不是全部 71%。**

**这是一个必须先做实验才能定论的分歧点。** 建议（不改代码，只提测量方案）：把 71% 拆成 (a) 求根循环、(b) δ/Z 构造、(c) `v̂`、(d) deflation、(e) 排序/置换/gather、(f) 回代 六项，分别测。**没有这个拆分，§6.6 的收益估算就是无界的。**

### 6.6 `[推导]` 收益上限表（按不同的"71%"含义）

设 `α` = 求根循环占"我们关注的时间"的比例，`N = 64`：

| 假设 | Amdahl 加速 | 说明 |
|---|---|---|
| 71% 全是求根循环，且完美 64× | `1/(0.29 + 0.71/64) = 3.32×` | **理论上限** |
| 71% 全是求根循环，但按文献实测（1.94× @ 20 核尺度）折算到 64 lane | 约 `2.2×`（把 20 换成 64：`1/(1−p+p/64)`，`p=0.509` ⇒ `1/(0.491+0.008) = 2.00×`） | **现实上限** |
| 只有 20% 是求根循环（71% 里大头是 δ/v̂/deflation） | `1/(0.8 + 0.2/64) = 1.24×` | 悲观 |
| 若现有实现已在 j 方向吃满 lane（§3.1），改 i-lanes 的算力收益 = 1× | 只赚"峰值迭代数"：`mean(t)/T = 1.5/2 = 0.75` ⇒ 反而略慢 | 需要"定 T=2"之外再降 T |

**所以头条数字应该是两个**：
- **理论上限 3.3×**（作用于"secular 相关时间"，**不是** 193 ms）；
- **文献现实值 1.9–2.2×**（同样作用于"secular 相关时间"）。

要换算到 193 ms，必须再乘上"AIV 侧的 secular 相关时间占 193 ms 的比例"。

### 6.7 D&C 在 GPU/NPU 上的真正瓶颈（文献共识）

| 阶段 | 是否瓶颈 | 来源 |
|---|---|---|
| 三角化 / bulge chasing | **是，压倒性**（>90%，H100 上 95%） | [arXiv:2410.02170](https://arxiv.org/html/2410.02170v1) |
| D&C 整体（含 secular） | 大 `n` GPU 上 **~3%** | 同上 |
| D&C 内部：特征向量累积（`Q·Z` 的 `n³` GEMM） | **算术上占 `3/4`**；"**making it the cost-dominating part of the overall scheme**" | [SIAM 10.1137/100806783](https://doi.org/10.1137/100806783)（*Divide and Conquer on Hybrid GPU-Accelerated Multicore Systems*） |
| D&C 内部：求根循环 | 并行化前是主要项（~51% of D&C `[推导]`），并行化后不再是 | [Gates 2018](https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf) |
| D&C 内部：**deflation** | **并行化求根之后的新瓶颈**："the deflation step itself now dominates the time" | 同上 |
| 特征向量累积的**数据依赖** | "complicated data dependencies"、"by far the … dominating … the accumulation process" | [LNCS 3648 (2005)](https://link.springer.com/content/pdf/10.1007/11549468_92.pdf) |

---

## §7 给昇腾 AIV 的落地建议（只写方案，不写实现）

### 7.1 布局：`lane = (batch, root)`，池大小 4×K

- 判题 `(256, 4)`：顶层合并节点有 `4 × 256 = 1024` 个根 ⇒ 16 个满 64-lane 向量。次层 `4×128=512` ⇒ 8 个向量。全部是 64 的整数倍，利用率天然满。
- **不在同一向量里混不同 `K` 的根**（内层循环长度不同）。
- δ 用 `K×K`（每根一行）布局：`δ[i][j] = d_j − λ_i`。这个布局**后面 `dlaed3` 的 `Z(i,j)=v̂_j/δ[i][j]` 直接复用**（§3.1），零转置。
- 由 PLASMA 的先例可知正确性：每根只写自己的 `δ` 行与 `λ_i`，不写别人的。

### 7.2 三阶段 + 两个 barrier（§4.3）

```
Barrier 0（前置）：一次算完全部根的 (lo_i, hi_i, origin_i, 初值)   —— O(K²) 全并行，无依赖
Phase A：定 T 步的 lockstep 求根（mask 掉已收敛）                  —— O(T·K²) 全并行，无依赖
Barrier 1
Phase B：Gu–Eisenstat v̂（产品式）+ δ 填充                          —— O(K²) 全并行，一个 barrier
Barrier 2
Phase C：δ 归一化（列归一）                                        —— O(K²) 全并行
然后交给 Cube 做 K³ 累积
```
**总共 2 个 barrier，与 Gates 2018 的"synchronizations after (5) and (6)"一致。**

### 7.3 把 `while` 变成 `for T`（本节最重要）

- **先量分布**：在 host 上用 LAPACK 的 `dlaed4` 跑判题同分布矩阵，统计每个根的迭代数。**目标：拿到 99.9 分位 `T`。** 文献没有这个直方图（§8），只能自己测。
- **取 `T` = 实测 99.9 分位**（预期 2–4）。若个别根在 `T` 步内没收敛，**不能放弃精度**：把它记进一个"补算列表"，在 Phase A 之后单独用**世代的串行 `dlaed4` 等价逻辑**补到收敛（数量应该是 0 或个位数，代价可忽略）。
  - 这是"AIV 上唯一正确的兜底形态"：**主路径定长并行 + 极少数串行补算**，而不是 per-lane 早停。
- **绝对不要**做 per-lane 早停：会破坏 Lemma 5.1 的分子（§5.1）。

### 7.4 用 mask，不要用 compaction

- AIV 没有 warp 压缩原语；compaction 要自己搭 `mask → 前缀和 → Gather/Scatter`，每次 ≈ 3–5 条额外向量语句，还要维护索引表。
- **定 `T≈2–4` 时，mask 空转的代价 < compaction 的代价。**
- 只有当实测分布出现"长尾"（如 `T` 的 99.9 分位 > 8）时，才考虑 `[arXiv:2604.27325 §2.3.4](https://arxiv.org/html/2604.27325)` 的 progressive batch shrinkage。
- **注意 AIV 的一个硬限制**：`asc_get_mask_spr` 在 Atlas A2 系列**不支持**读取 SPR 中的 mask 值（[支持矩阵](https://asc.gitcode.com/api/SIMD-API/c_api/reg_compute/reg_mask/asc_get_mask_spr.html)）⇒ **mask 必须由显式的比较指令生成并保存在向量寄存器里**，不能依赖"隐式的活跃线程集合"。这直接影响 `Select`→`mask` 的实现路径。

### 7.5 放宽收敛阈值（便宜的收益）

- 文献阈值 `|η| ≤ 10·eps`（fp64）比判据 `1e-4` 严 ~6 个数量级（§5.8）。
- 建议在 `T` 的搜索里把"阈值"也当参数：目标不是"最准"，而是"`Δλ ≤ 1e-4 + 1e-4|λ|` 且 `‖V^TV−I‖_F ≤ 1e-4` 且 `T` 最小"。**先做二维扫描（T × 阈值），再固定。**

### 7.6 精度护栏（三条，缺一不可）

1. **`v̂` 修正必须做**。不做的代价见表（§5.2）：`β=1e-8` 时正交性 8.3e-8，再聚一点破线。
2. **δ 必须每根现算**，禁止跨根复用。
3. **三角化后先归一化**（§5.6 的 scale-invariance 陷阱），否则精度对比全失真。

### 7.7 不要做的事

| 不要做 | 原因 |
|---|---|
| Aberth / Durand–Kerner 同时求根 | 每迭代 `O(K²)`（多 `K` 倍），而 secular 的根已被极点隔开，排斥项无用（§2.2） |
| 全局 worklist / 动态队列 | AIV 无 Scheduler，延迟爆炸（§3.2） |
| per-lane 自适应早停 | 破坏正交性的分子项（§5.1） |
| 把不同 `K` 的根塞进同一向量 | 内层循环长度不同 |
| 指望"改并行"就拿到 64× | 文献实测 1.94× @ 20 核（§6.2） |

### 7.8 验收方案（不是实现）

1. **先拆 71%**：把 AIV 向量语句分成 (a) 求根循环 (b) δ/Z (c) `v̂` (d) deflation (e) 排序/置换 (f) 回代，各自测时。**没有这一步，收益估算无意义**（§6.5）。
2. **再测 `dlaed4` 迭代数分布**（host 上，判题同分布），拿 `T`。
3. **然后按 §6.6 的公式给出"理论 3.3× / 现实 2.0×"分别对应到 193 ms 的绝对毫秒数**。
4. **最后才谈实现**。

---

## §8 未证实清单（绝不编造）

| # | 未证实项 | 状态 | 说明 |
|---|---|---|---|
| 1 | `dlaed4` 迭代数的实测分布/直方图/尾部分位 | **查不到** | 检索 3 次（`dlaed4 secular equation iteration count`、`worst case iterations dlaed4`、`secular equation iteration count`），无任何公开统计。只有教材"usually 2–3 steps"与源码 `MAXIT=30` |
| 2 | `slaed4` vs `dlaed4` 的精度对比 | **查不到** | 检索 2 次，无任何公开 benchmark 或误差分析 |
| 3 | "Gates 2018 说并行化前 secular 占 ~48%" | **查不到该出处** | 论文正文无 48%/50% 时间占比。有 47%/50%，但那是"deflation 带来的加速"（§6.3）。反推得 `(5)–(8)` ≈ 51% `[推导]` |
| 4 | "ICL 实测 matrix products 占整体 ~90%" | **原始语境是三角化** | 见 §6.4：[arXiv:2410.02170](https://arxiv.org/html/2410.02170v1) 的 90% 指 tridiagonalization（BLAS2/symv） |
| 5 | 我们的"71% 向量语句"如何定义/如何拆 | **需自测** | 文献无对应量；只能自证（§6.5、§7.8） |
| 6 | 昇腾 AIV 是否严格 64 个 fp32 lane、mask 语义细节 | **待官方手册核实** | 现有来源是二手：课程讲义 "Vector 单元 256B(VLEN)"、910B4 datasheet "40 Vector Units"。未见 CANN 官方 ISA 手册原文 |
| 7 | `Gu & Eisenstat 1995` 原文的 `τ` 定义表述 | **仅凭二次引用** | 通过 [Arbenz §5.8](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf) 的转述与参考实现，未读到 SIMAX 16:172–191 原文 |
| 8 | `Bini & Gemignani 1994` 的具体迭代格式 | **仅凭摘要** | "a globally convergent iteration scheme is proposed" 来自 [zbMATH](https://portal.mardi4nfdi.de/wiki/Item:Q1330380) / 摘要片段，未读到 Numer. Math. 67:403–425 全文 |
| 9 | `Sorensen & Tang 1991`、`Dongarra & Sorensen 1987`、`Cuppen 1981` | **仅凭转引** | 均通过 Arbenz 参考文献转引，未读原文 |
| 10 | `Li 1994`（LAWN89）原文的迭代上界证明 | **仅凭转引 + 源码** | 拿到的是 `dlaed4.f` 的实现与 Arbenz 的描述；LAWN89 PDF 两次抓取超时未读 |
| 11 | AVX-512 上的 batched secular solver | **查不到** | 检索无任何实现；`gh search code "dlaed4"` 全是 LAPACK 移植，无 SIMD 版本 |
| 12 | 一根一 lane 的 secular 求根（任何架构） | **查不到先例** | 见 §1.3 |
| 13 | Ltaief 等人的 EVD 时间分解图（TRD/D&C/backtransform）具体百分比 | **未能取到** | ICL SIAM CSE13 幻灯片 PDF 抓取超时，只在检索摘要里看到图题；未采用其数字 |
| 14 | 我们的 193 ms 中 AIV 侧占比 | **需自测** | 决定 §6.6 能否换算到绝对毫秒 |

---

## §9 来源表

> 类型：`源码` / `教材` / `期刊` / `会议` / `预印本` / `文档` / `仓库` / `提交` / `网页`
> "支持了哪条结论"列只写它在本文里实际承担的作用。

| # | 来源 | 年 | 类型 | 支持了哪条结论 |
|---|---|---|---|---|
| 1 | [netlib `dlaed4.f` (LAPACK 3.1.1)](https://netlib.org/lapack/lapack-3.1.1/SRC/dlaed4.f) | 2006 | 源码 | `MAXIT = 30`；`TAU` 是局部标量、初值局部；`DELTA` 语义是 `D(j)−λ_I`；`ORGATI`/`SWTCH3` 机制。**§4 证据 A、§2 表** |
| 2 | [Arbenz, *Lecture Notes on Solving Large Scale Eigenvalue Problems*, ch.5–6](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/chapters5-6.pdf) | 2016 | 教材 | §5.8 "a shift of variables"原文；Lemma 5.1 与式 (5.34)；Table 5.1/5.2（8.3e-8 vs 2.5e-16）；`T(n)=(4/3)n³`；"finding all zeros costs `O(n²)`"；"usually 2 to 3 steps"；Gu–Eisenstat `v̂` 的 Matlab 公式；`zerodandc` 退出判据 `10*eps`。**§2/§4/§5/§6 的主要依据** |
| 3 | [ELPA `solve_secular_equation_template.F90` (2024.05.001)](https://elpa.mpcdf.mpg.de/documentation/doxygen/ELPA_DOXYGEN_PAGES/ELPA-2024.05.001/html/solve__secular__equation__template_8F90_source.html) | 2024 | 源码 | ELPA 用**纯二分**（`do iter=1,200`）、`dshift` 由中点符号决定、单根一次调用。**§1.2、§2.1** |
| 4 | [Gates, Tomov, Dongarra, *Accelerating the SVD two stage bidiagonal reduction and divide and conquer using GPUs*, Parallel Computing 74:3–18](https://icl.utk.edu/files/publications/2018/icl-utk-1340-2018.pdf) | 2018 | 期刊 | "loops over m independent values … parallel for loops … **Synchronizations are needed after (5) and (6)**"；220→426→670 Gflop/s（1.94× 与 1.57×）；"the deflation step itself now dominates the time"；47%/50% 是 deflation 加速。**§4 证据 D、§6.2、§6.3、§6.7** |
| 5 | [Tisseur & Dongarra, SISC 20(6):2223–2236](https://epubs.siam.org/doi/10.1137/S1064827598336951) / [全文 PDF](https://personal.maths.manchester.ac.uk/tisseur/papers/tido99.pdf) | 1999 | 期刊 | 首个 scalable/portable/stable 并行 D&C；使用 **Löwner 定理**路线算正交特征向量；"Gates and Arbenz showed that good speed-up can be achieved"；Gu–Eisenstat 免去扩展精度。**§1.1、§4.2、§5** |
| 6 | [LAWN132 / TR CS-98-381 (Tisseur & Dongarra)](https://eprints.maths.manchester.ac.uk/981/1/tisseur5.pdf) | 1998 | 技术报告 | 同上（LAWN 版本），确认 LAWN132 的题名与作者 |
| 7 | [PLASMA `CORE_dlaed4` doxygen](https://icl.utk.edu/projectsfiles/plasma/html/doxygen/group__CORE__double_gab7b88d94f96333ae870c7fdafe41c194.html) | 2015 | 文档 | "solve the secular equation for **indexes between start and end**"；`K` = 未 deflate 数；`INDX` 置换；δ 输出到 `Q`。**§1.2** |
| 8 | [PLASMA `core_dlaed4.c` 源码（镜像）](https://raw.githubusercontent.com/ecrc/ooc-cholesky/master/core_blas/core_dlaed4.c) | 2014 | 源码 | **25 行全文**：区间切块 + 每根一次 `dlaed4` + 只写自己那列。**§1.2、§4 证据 C** |
| 9 | [MAGMA `dsyevd_gpu.cpp`](https://raw.githubusercontent.com/icl-utk-edu/magma/master/src/dsyevd_gpu.cpp) + [仓库树](https://github.com/icl-utk-edu/magma) | 2026 | 源码/仓库 | MAGMA 无 `dlaed*`/`dstedc*`/`dlasd*` 文件；GPU 只做三角化/回代。**§1.2 的负面结论** |
| 10 | [MAGMA `heevd` doxygen](https://icl.utk.edu/projectsfiles/magma/doxygen/group__magma__heevd.html) | 2026 | 文档 | "If eigenvectors are desired, it uses a divide and conquer algorithm" |
| 11 | [arXiv:2410.02170, *Extracting the Potential of Emerging Hardware Accelerators for Symmetric Eigenvalue Decomposition*](https://arxiv.org/html/2410.02170v1) | 2024 | 预印本 | **"tridiagonalization … takes over 90% of the total elapsed time"**；50K×50K H100：cuSOLVER 95%（78.5/80.4 s）、MAGMA 60%（43.5/73.5 s）；**"cuSOLVER's D&C only takes about 3% of the time in Dsyevd"**；bulge chasing >1/4 三角化时间。**§6.4、§6.7** |
| 12 | [arXiv:2410.21550, *Deterministic complexity analysis of Hermitian eigenproblems*](https://arxiv.org/html/2410.21550v2) | 2024 | 预印本 | 对 GE95 D&C 的完整分析；`‖Ũ^TŨ − I‖ ≤ ε/n²` 级正交性。**§5.3** |
| 13 | [arXiv:1304.1864, *Improved Accuracy and Parallelism for MRRR-based Eigensolvers — A Mixed Precision Approach*](https://arxiv.org/html/1304.1864v3) | 2013 | 预印本 | **"QR and DC … orthogonality of `O(ε√n)`"**；MRRR 一般 `O(1000nε)`；混合精度可在几乎无代价下提升精度。**§5.3、§5.7** |
| 14 | [Bini & Gemignani, *Iteration schemes for the divide-and-conquer eigenvalue solver*, Numer. Math. 67:403–425](https://doi.org/10.1007/s002110050035) | 1994 | 期刊 | **"a globally convergent iteration scheme is proposed"** —— 唯一被明确称为全局收敛的 D&C 求根格式。**§2.1** |
| 15 | [zbMATH 条目 Q1330380（Bini & Gemignani 摘要）](https://portal.mardi4nfdi.de/wiki/Item:Q1330380) | — | 索引 | 同上，提供摘要原文 |
| 16 | [arXiv:2604.27325, *A Short Note on Batch-efficient Divide-and-Conquer Algorithm for EigenDecomposition*](https://arxiv.org/html/2604.27325) | 2026 | 预印本 | batched D&C：**hybrid-section 夹窄区间**、**Halley（三次）**定位、**progressive batch dimension shrinkage**（= batch 维压缩）。**§2.1、§2.4、§7.4** |
| 17 | [arXiv:2605.26599, *Reducing Internal State in Eigenvalue-Only Divide-and-Conquer Tridiagonal Eigensolvers*](https://arxiv.org/pdf/2605.26599) | 2026 | 预印本 | D&C 的自然并行性使其在 CPU/GPU 上有吸引力；只算特征值时常规 D&C 仍物化大中间态 |
| 18 | [arXiv:2008.01990, *A parallel structured divide-and-conquer algorithm for symmetric tridiagonal eigenvalue problems*](http://arxiv.org/abs/2008.01990v2) | 2020 | 预印本 | ScaLAPACK + PSMMA 的并行结构化 D&C（特征向量靠矩阵乘） |
| 19 | [arXiv:1612.07526 / *An efficient hybrid tridiagonal divide-and-conquer algorithm on distributed memory architectures*](https://ar5iv.labs.arxiv.org/html/1612.07526) | 2016 | 预印本 | DC + HSS 的并行实现；"Most time of the DC algorithm is cost by computing the eigenvectors" |
| 20 | [ICL-UTK-1630-2019](https://icl.utk.edu/files/publications/2019/icl-utk-1630-2019.pdf) | 2019 | 技术报告 | 双对角 D&C 的成本递归原文：`QU` 的 `n³+O(n²)`、`t_n = n³ + 2t_{n/2} ≈ 4/3 n³`。**§6.1** |
| 21 | [*Divide and Conquer on Hybrid GPU-Accelerated Multicore Systems*, SIAM (DOI 10.1137/100806783)](https://doi.org/10.1137/100806783) | 2012 | 期刊 | "the premultiplication with `blockdiag(Q1,Q2)` has `O(n³)` complexity … **making it the cost-dominating part of the overall scheme**"；"numerical instabilities in a naive implementation can ruin the numerical orthogonality"。**§6.7、§5** |
| 22 | [LNCS 3648, *Parallelization of Divide-and-Conquer Eigenvector Accumulation*](https://link.springer.com/content/pdf/10.1007/11549468_92.pdf) | 2005 | 会议 | "By far the most important and dominating … is the accumulation process of the eigenvectors … exhibits **complicated data dependencies**"。**§6.7** |
| 23 | [ROCm commit 01c2dc2, "Normalize the tridiagonal matrix in STEDC"](https://github.com/ROCm/rocm-libraries/commit/01c2dc297217c0371fd32588feed03597b0bfc3b) | 2026 | 提交 | **STEDC merge 不是 scale-invariant**；范数 < `1/√n` 时错误 deflate，误差 ∝ `1/norm`。**§5.6** |
| 24 | [Wald, *Active Thread Compaction for GPU Path Tracing*](https://sci.utah.edu/~wald/Publications/2011/PathCompaction/compact.pdf) | 2011 | 会议 | warp 分歧时串行执行两分支；提出 active thread compaction 减少空转。**§3.3** |
| 25 | [*Bypass-Enabled Thread Compaction for Divergent Control Flow in GPUs*](https://link.springer.com/article/10.1007/s12204-020-2240-x) | 2020 | 期刊 | reconvergence stack + active mask 机制；bypass 压实。**§3.3** |
| 26 | [*Accelerating Irregular Algorithms on GPGPUs Using Fine-Grain Hardware Worklists*](http://ieeexplore.ieee.org/document/7011379) | 2014 | 会议 | 硬件 worklist 处理控制/访存分歧。**§3.2、§3.3** |
| 27 | [Atos: *A Task-Parallel GPU Dynamic Scheduling Framework*](http://arxiv.org/pdf/2112.00132v1) / [ICS 2022](https://doi.org/10.1145/3545008.3545056) | 2021/2022 | 预印本/会议 | 相对 BSP 的隐式任务并行负载均衡。**§3.3** |
| 28 | [GTaP, arXiv:2604.05982](https://arxiv.org/html/2604.05982v2) | 2026 | 预印本 | **Divergence-Aware Queueing** 专门压 warp 分歧；工作窃取；静态预分配在成本不规则时失效。**§3.3** |
| 29 | [Aberth method (Aberth–Ehrlich), Wikipedia](https://en.wikipedia.org/wiki/Aberth_method) | 2025 | 网页 | 同时逼近全部根；**三次收敛**（优于 Durand–Kerner 的二次）。**§2.2** |
| 30 | [*Efficient high degree polynomial root finding using GPU*](https://sciencedirect.com/science/article/pii/S1877750316304641) | 2017 | 期刊 | GPU 上 Durand–Kerner 同时求根。**§2.2** |
| 31 | [*Efficient Polynomial Root Finding Using SIMD Extensions* (ICPADS 2005)](https://doi.org/10.1109/icpads.2005.145) | 2005 | 会议 | 用 SIMD 向量化 4 种迭代求根（含 Newton、Durand–Kerner）——**方案可行性但不针对 secular 方程**。**§2.2、§3** |
| 32 | [Numerical Recipes §9.3（Brent 方法）](https://phys.uri.edu/nigh/NumRec/bookfpdf/f9-3.pdf) | 2002 | 教材 | 有括号则保证收敛；"pathological functions for which bisection converges more rapidly"。**§2.1** |
| 33 | [Ridders 方法讲义](https://people.math.wisc.edu/~rycroft/am225/notes/am225_ridders.pdf) | 2023 | 讲义 | 三点指数线性化 + 括号保证。**§2.1** |
| 34 | [arXiv:2207.12334, *Anderson acceleration for Newton's method with singular Jacobian*](http://arxiv.org/pdf/2207.12334v1) | 2022 | 预印本 | AA 对 Newton 的加速理论、适用条件。**§2.1** |
| 35 | [arXiv:2508.12513, *Anderson Acceleration For Perturbed Newton Methods*](https://arxiv.org/pdf/2508.12513v2) | 2025 | 预印本 | AA + perturbed Newton（含 Levenberg–Marquardt）的收敛理论 |
| 36 | [HPC101 Lab3.5（Ascend C 算子实验）](https://github.com/ZJUSCT/HPC101/blob/main/docs/lab/Lab3.5-AscendC-Op/index.md) | 2026 | 讲义 | Da Vinci = Cube + Vector + Scalar；**"Vector 单元 256B(VLEN)"**；所有 Vector 指令操作数在 UB 上。**§3.3、§7.1**（二手，§8 #6） |
| 37 | [OminiX-Ascend 910B4 datasheet 摘录](https://github.com/OminiX-ai/OminiX-Ascend/blob/main/docs/ascend_910b4_datasheet.md) | 2026 | 文档 | "910B4 contains **20 Cube Units and 40 Vector Units**"；每 AIV block **192 KB UB**；来源引 arXiv:2505.15112。**§3.3**（二手） |
| 38 | [Ascend C `Select` SIMD API](https://blog.csdn.net/gitblog_00319/article/details/157669388) | 2026 | 文档 | `selMask` 逐 bit 选择（1 取 src0 / 0 取 src1），Atlas A2 训练/推理系列支持。**§3.3** |
| 39 | [`asc_get_mask_spr` 支持矩阵](https://asc.gitcode.com/api/SIMD-API/c_api/reg_compute/reg_mask/asc_get_mask_spr.html) | 2026 | 文档 | **Atlas A2 系列不支持**从 SPR 读 mask；b16 时 128 bit 展开为 256 bit。**§3.3、§7.4** |
| 40 | [Ascend C `Gather`（离散与聚合）](https://github.com/laojiahuo2003/ascend-agent/blob/main/data_vendor/ascendc-kernelgen-data/dataset/dataset/doc_data_9.1.0/ascendc_api_910_md/SIMD-API/%E5%9F%BA%E7%A1%80API/Memory%E7%9F%A2%E9%87%8F%E8%AE%A1%E7%AE%97/%E7%A6%BB%E6%95%A3%E4%B8%8E%E8%81%9A%E5%90%88/Gather.md) | 2026 | 文档 | `Gather(dst, src, srcOffset, srcBaseAddr, count)`；mask 逐 bit 模式。**§3.3（compaction 的实现代价）** |
| 41 | [arXiv:2609.16009, *Vectorization Of Narrow Matrix Multiplication for Ascend AI Inference Acceleration*](https://arxiv.org/pdf/2609.16009) | 2026 | 预印本 | 用 AIV 向量指令做窄 MatMul（AIC 利用率极低时的替代）——**与 §7 的"K³ 累积该放 Cube 还是 AIV"直接相关** |
| 42 | [DaVinci: A Scalable Architecture for Neural Network Computing](https://pdfs.semanticscholar.org/78b6/d0b2a12de2e7c106e8b4a81a6b29cf5c47b7.pdf) | 2019 | 会议 | 1D Scalar + 2D Vector + 3D Matrix 单元的计算强度阶梯。**§3.3 背景** |
| 43 | [*The Singular Value Decomposition: Anatomy of Optimizing an Algorithm for Extreme Scale*, SIAM Review 60(4)](https://icl.utk.edu/files/publications/2018/icl-utk-1341-2018.pdf) | 2018 | 期刊 | D&C / MRRR 的定位与"remained memory-bound"的综述背景 |
| 44 | [Luszczek et al., *Numerical eigen-spectrum slicing, accurate orthogonal eigen-basis, and mixed-precision eigenvalue refinement…* IJHPCA](https://netlib.org/utk/people/JackDongarra/PAPERS/eigen-improve-ijhpca-2024.pdf) | 2024 | 期刊 | 用 OpenMP data-dependent tasks + 加速器 offload 提升本征精度/正交性（ICL 侧最新路线） |
| 45 | [EECS UC Berkeley TR CSD-94-851（Li 1994, *Solving Secular Equations Stably and Efficiently*）](https://eecs.berkeley.edu/Pubs/TechRpts/1994/5882.html) | 1994 | 技术报告 | LAWN89 的机构版本记录（摘要：D&C 的核心是解 secular equation）。**§2.1**（原文未读，见 §8 #10） |
| 46 | [OpenBLAS `dlaed4.f`/`dlaed4.c`](https://github.com/OpenMathLib/OpenBLAS/blob/develop/lapack-netlib/SRC/dlaed4.f) | 2026 | 仓库 | 上游 LAPACK 现行 `dlaed4` 的存在性与"s 版本"对比（`gh search code "dlaed4"` 的代表性结果；**无 GPU/SIMD 变体**）。**§1.3、§5.7** |

---

## 附：本次使用的检索命令（可复现）

```powershell
# GitHub 代码检索（说明：gh 已登录，`gh search code` 走 GitHub 官方代码搜索）
gh search code "dlaed4" --limit 20
gh search code "CORE_dlaed4" --limit 10
gh search code "secular equation" --limit 15
gh search repos "secular equation parallel" --limit 15 --json fullName,description,stargazersCount
gh api /repos/icl-utk-edu/magma/git/trees/master --jq '.tree[].path'
gh api /repos/icl-utk-edu/plasma --jq '.full_name'
# PLASMA 求根内核本体（25 行）：
Invoke-WebRequest 'https://raw.githubusercontent.com/ecrc/ooc-cholesky/master/core_blas/core_dlaed4.c' -UseBasicParsing
```

检索引擎：`web_search`、`advanced_search`（主用 keenable，bing 当日返回 0 结果/无效响应）、`multi_search`（exa/tavily 当日 429 限流）、`domain_search(arxiv)`、`web_fetch`（PDF 需经 `r.jina.ai` 才能取到文本）、`research` 未用。

**合计网络检索/抓取约 40 次；来源 46 条。**

---

*本文件只做文献与方案，不含实现，未修改任何代码。*
