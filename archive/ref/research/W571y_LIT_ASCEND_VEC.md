# 昇腾 eigh 攻坚 · 对手情报 + 官方 linalg 实现查证

> 调研对象：CANNJudge 赛题「实对称矩阵谱分解算子 eigh」· 昇腾AI行业创新大赛——2026电力行业算子专场
> 环境基线：CANN 9.0.0 · Atlas 910B（dav-2201）· Ascend C
> 撰写时间：2026-11-04 11:30（北京时间）｜预赛截止 **2026-11-06 12:00**（剩余约 2 天）
> 标注体系：`[官方]` 官方仓/官方文档 · `[官方API实测]` 我用官方公开接口直接抓到的数据 · `[选手自述]` 参赛队自述/设计文档 · `[博客]` 第三方博客 · `[推断]` 我的推论 · `[查不到]` 检索无果

---

## 0. 一页结论（先看这个）

### 0.1 ⚠️ 最紧急：我们的 v2 提交当前是 **Wrong Answer，score = 0**

`[官方API实测]` 2026-11-04 03:19 UTC 的一次提交把我们在 v2 题上的成绩打成了 0：

| 题目实例 | 我们最新一条提交 | 状态 | score | 提交时间 |
|---|---|---|---|---|
| v2 `eigh__v2`（`6ae1a7d01dac5d235b315a19`） | `6aeaa42b1dac5d235b728a05` | **Wrong Answer** | **0** | 2026-11-04T03:19:07Z |
| v1 `eigh`（`6ab0ff0ab0477ec41e34ea53`） | — | Pass | 13.03 | 2026-10-28T07:08:36Z |

两题的计榜口径都是 **`ranking_submission_mode: "latest"`（最新一条提交计榜）**，所以 v2 上我们**现在等于 0 分**，之前 37.57 的成绩已被覆盖丢失。

> 数据来源：`https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19/ranking?page=1&size=25`（公开接口，无需登录）
> 复现命令：见 §1.6

**这也是为什么你看到的榜是「87.87 / 81.49 / 43.63 / 我们 37.57」而现在第 4 名是别人的 21.15——我们已经不在 v2 的 Pass 榜上了。**

### 0.2 对手差距到底在哪（一句话）

拿第 1 名（只想放假，87.87）和第 3 名（南工喵喵，43.63）对比逐测试点耗时比值：

- 第 1、2 名：12 个测试点**全部**落在全局最优的 **1.01–1.38 倍**以内，没有任何短板。
- 第 3 名：**均匀地**落在 1.49–1.95 倍（几何均值 1.70）——是一个「整体只慢 1.7 倍、但处处稳」的成熟实现。
- 第 4 名及以后：小规模测试点（c1/c4/c7/c10）能做到 1.8 倍，但**大规模测试点（c3/c9）直接飙到 30 倍**。

⇒ **差距不是「某个奇技淫巧」，而是「大规模 n 的那几个点能不能 scale」。** 我们的 v1 表现为 c2/c3/c5/c6 达 100–300 倍——比第 4 名还差一个数量级，说明我们的耗时**随 n 增长远快于对手**。

### 0.3 官方 CANN 侧最有价值的一条硬事实

`[官方]` 官方 `ops-solver` 仓里 **确实有 `src/cheevj/` 完整源码**（block Jacobi + Householder 三对角化 + Sturm + 逆迭代），并且在官方文档里**明说**：

> 「本接口包含 AI Core 内核和 Host CPU 数值计算分支，**并非所有输入都在 AI Core 完成特征分解**……例如对角矩阵和 2×2 块对角矩阵由 Host 处理；部分小阶、三对角或大幅值输入走 Host Jacobi/Householder 求解」

`[官方]` 代码里对应：**`n ≤ 129` 或 `n > 2048` 直接走 Host CPU**；device kernel 只服务 `n ∈ {512, 1024, 2048}` 三个固定形状（非固定形状 padding 到最近的固定形状）。

⇒ 这印证了我们的赛题为什么要写「**禁止 CPU 回退**」——因为官方自己就是这么绕开的。**n ∈ [1,512] 的批量小矩阵谱分解，在官方口径下是公开的实现空白。** 这是我们唯一的护城河，但同时也说明这条路不好走。

---

## 1. 对手情报（单独成章）

### 1.1 赛题官方口径（原文，逐条可核对）

`[官方]` 题面原文（`GET https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19` 的 `desc` 字段）：

- 计算规则：
  - `A_eff = tril(A) + tril(A,−1)ᵀ`（UPLO='L'）／`A_eff = triu(A) + triu(A,1)ᵀ`（UPLO='U'）
  - `A_eff = Q diag(λ) Qᵀ`，Q 正交，λ 实数，**非降序**
  - 「`A` 的对称性不做检查：未被 UPLO 选中的三角可以是任意值」
- 规格：`A [*, n, n]` float32；`eigenvalues [*, n]` float32；`eigenvectors [*, n, n]` float32，**按列存放**
- 维度约束：**n ∈ [1,512]，batch ∈ [1,64]**；保证特征值互不相同（最小间隔 ≥ 1e-4·‖A_eff‖₂）
- **精度判据（关键）**：
  - 特征值：逐元素 `atol ≤ 1e-4`、`rtol ≤ 1e-4`
  - 特征向量：**存在列整体变号自由度，故不以逐元素比较考核**，改为
    - 正交性 `‖QᵀQ − I‖_F ≤ 1e-4`
    - 重构误差 `‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F`
- **禁止事项**：禁止调用完整对称特征分解实现、**CPU 回退**、只输出部分特征对
- 题目元数据：`score_mode=1`、`use_baseline=false`、`iterations=5`、`difficulty=4`、`cann_version=9.0.0`

> **回答你的问题：官方判据就是「不逐元素比 V，只查正交性 + 重构误差」。** 上面这条是从评测系统原文抓的，不是转述。

`[官方]` 赛事层面：<https://cann-elec.gccorg.com/> —— 线上预赛即日启动至 2026-11-06 12:00，线下决赛 2026-11-15 广州；要求 **CANN 社区版 9.0.0 + 910B**；共 10 道赛题；每题前 3 名进决赛；每题第 1/2/3 名奖金 5000/3000/2000 元。
`[官方]` 赛题入口：<https://cannjudge.cn/public/2026_electronic>（需 AtomGit 第三方登录同步报名信息）。
`[官方]` 赛事讨论区：<https://atomgit.com/cann/elec-ops-inspection/discussions>（**全 JS 渲染，`web_fetch` 只拿到空壳，取不到正文**）。

### 1.2 实时榜单：v2 题（当前有效轮次，2026-10-28 07:40 起）

`[官方API实测]` 采集自 `https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19/ranking?page=N&size=25`，共 50 条提交、23 队 Pass。

**全局逐测试点最优（`tbest`，单位 ms）**：

| 测试点 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | c10 | c11 | c12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tbest (ms) | 30.68 | 145.71 | 1042.51 | 29.12 | 106.85 | 752.51 | 30.50 | 141.17 | 1045.59 | 29.00 | 106.67 | 757.99 |

**前三名逐点耗时（ms）与相对最优的比值**：

| 名次 | 队伍 | score | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | c10 | c11 | c12 | 比值几何均值 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 只想放假 | 87.87 | 31.0 | 170.2 | 1052.5 | 29.1 | 132.5 | 795.9 | 30.5 | 166.2 | 1053.4 | 29.0 | 126.9 | 775.9 | **1.07** |
| 2 | 尼古 | 81.49 | 34.4 | 152.7 | 1440.9 | 32.6 | 106.8 | 792.0 | 35.0 | 148.3 | 1446.4 | 32.8 | 106.7 | 786.8 | **1.12** |
| 3 | 南工喵喵 | 43.63 | 58.1 | 216.5 | 1614.1 | 56.5 | 180.5 | 1259.4 | 58.2 | 219.2 | 1613.5 | 56.6 | 180.8 | 1260.5 | **1.70** |

**关键结构（`[推断]`，依据上表数字）**：

1. **12 个测试点 = 6 个 shape × 2 种 UPLO**。c1≈c7、c2≈c8、c3≈c9、c4≈c10、c5≈c11、c6≈c12 两两耗时几乎相同（如 c3=1042.5 vs c9=1045.6），差异仅在 0.3% 量级。
2. 6 个 shape 的耗时量级约为 **29 / 30 / 107 / 145 / 753 / 1043 ms**，跨越 36 倍 → 与之匹配的应是 n 与 batch 的不同组合（题面 n∈[1,512]、batch∈[1,64]）。
3. **第 1 名 vs 第 2 名是两条不同的权衡曲线**，不是同一条路上快一点：
   - 第 2 名在 **c2/c5/c8/c11（中等规模）更快**：152.7 vs 170.2（快 10%）、106.8 vs 132.5（快 19%）
   - 第 1 名在 **c3/c6/c9/c12（大规模）明显更快**：1052.5 vs 1440.9（快 37%）、795.9 vs 792.0（持平）
   - ⇒ 第 1 名的大规模路径更优（可能是分块 Jacobi / 更好的并行度），第 2 名的小中规模路径更优（可能是更低的分核/同步开销）。
4. **第 3 名是一条「均匀 1.7 倍」的曲线**——这是最有参考价值的「工程完成度参照线」：不用任何非常规手法，只要每个 shape 都做对、都接近最优，就能拿 43.63。
5. c4 = 29.0 ms 是全场最小耗时，且第 1、2 名都贴着它 ⇒ 这个点上存在一个**近似固定的地板**（`[推断]` 可能是最小 shape 下的 launch/DMA 固定开销，或已经撞到带宽/同步下界）。

### 1.3 第 4–13 名的「断崖」结构（最可操作的情报）

`[官方API实测]` 逐测试点比值（相对 tbest）：

| 名次 | 队伍 | score | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | c10 | c11 | c12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | ba1Water | 21.15 | 1.78 | 4.73 | **29.8** | 3.01 | 6.80 | **26.3** | 1.86 | 4.87 | **30.3** | 3.04 | 6.80 | **26.2** |
| 5 | Helton 的队伍 | 15.78 | **42.6** | 10.4 | 3.90 | **34.5** | 14.4 | 3.71 | **34.7** | 10.7 | 3.67 | **35.5** | 14.2 | 4.02 |
| 6 | OpenAI | 14.76 | 24.8 | 9.26 | 4.67 | 39.9 | 16.2 | 4.93 | 39.5 | 11.4 | 5.11 | 41.5 | 17.0 | 4.93 |
| 12 | Three Pig | 11.27 | 25.6 | 15.5 | 29.6 | 33.9 | 15.9 | 28.1 | 32.3 | 15.9 | 29.5 | 42.8 | 19.4 | 28.1 |

**读法**：

- 第 4 名 ba1Water 的**短板在大规模**（c3/c6 ≈ 30 倍），小规模却能做到 1.78 倍 → 典型「小 n 走通、大 n 没 scale」。
- 第 5、6 名正好相反，**短板在小规模**（c1/c4/c7/c10 ≈ 25–42 倍），大规模只有 3.7–5 倍 → 典型「算法 scale 得住，但每个 launch 的固定开销巨大」（`[推断]`：每 shape 一次 kernel launch + 大量标量同步，小规模时固定开销完全主导）。
- **这两种失败模式互斥**，而前三名两种都没有 ⇒ 前三名一定同时解决了「固定开销」和「大规模 scale」两件事。

### 1.4 我们自己的画像

`[官方API实测]` v1 题（`6ab0ff0ab0477ec41e34ea53`），我们「U-Illll 的队伍」rank 18、score 13.03、status Pass：

| 测试点 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | c10 | c11 | c12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 相对 tbest 比值 | 3.56 | **219.0** | **256.1** | 3.28 | **111.3** | **295.8** | 3.56 | **231.1** | **283.1** | 3.24 | **102.7** | **267.9** |

⇒ 我们的小规模点是 3.2–3.6 倍（与第 4 名 1.8 倍同量级但更差），**中大规模点是 100–296 倍**。耗时随 n 的超线性增长极其明显（c2 已经是 219×）。

`[推断]` 这个形状高度符合「每步 Jacobi 旋转都要 `GetValue` 到标量域判断/计算，再 `SetValue` 回向量域」的实现：主循环是 `O(n²)` 次旋转、每次 `O(n)` 次标量往返，总标量操作 `O(n³)`，而且每次都打断向量流水 → 与 n 呈接近立方关系。这正好解释了 c2（较大 n）219×、c3（最大 n）256× 的断崖。

`[查不到]` **没有找到任何本次赛事选手公开的解题思路 / 技术博客 / 复盘**。检索覆盖：exa 全网、Bing、知乎、CSDN、B 站标题、GitHub（`cann`/`ascend`/`eigh`/`syev`/`cannjudge` 组合）、Gitee。
具体检索结果：
- `github.com/cannjudge/` 组织存在，README 明确写「**除组织配置仓 `.github` 外，赛事仓库均为私有，仅用于个人与协作团队的赛事记录**」→ 无法获取对手代码。（`[官方]` <https://github.com/cannjudge/>）
- `KaranocaVe/CANNJudgeWatcher` 是一个**自建榜单监控工具**（Spring Boot + React + PostgreSQL），README 说明它「只读取 CANNJudge 公开接口」，**仓库内不含榜单数据快照**，需要自己部署跑采集。（`[选手自述]` <https://github.com/KaranocaVe/CANNJudgeWatcher>）
- `Suquster/CANN-Operator-Ladder-Contest-2026-06`、`ShwStone/Ascend-S5`、`sunkafei/ascend-operator-challenge2`、`gitee.com/miracleqiji/Ascend_C_S2_base` 均为**其他赛事**（算子天梯赛/挑战赛 S2/S5/S8/S9），题目是 Concat / Greater / IndexAdd / Transpose / SquareSumV1 / Fills / Atanh / Scale / Assign / Unpack / Copysign / BitwiseLeftshift 等，**没有 eigh**，对本题无可迁移的实测数字。（`[选手自述]`）
- `ascend.nan2inf.com` 收录了 S8/S9 与鲲鹏 S2 的最终榜单，同样**不含电力专场/eigh**。（`[博客]` <https://ascend.nan2inf.com/>）
- 官方「算子挑战赛 S6 优秀队伍代码开源分享」帖（`hiascend.com/dev/forum/thread-02143209289671914341`）全 JS 渲染，`web_fetch` 与 `r.jina.ai` 均取不到正文 → `[查不到]`。

**结论：对手情报只能靠公开 API 的「耗时指纹」反推，拿不到别人的代码和复盘。** §1.2/§1.3 的比值表就是全部可得的信息量。

### 1.5 从耗时指纹反推对手技术路线（`[推断]`，标注为推断）

| 观察 | 推断 |
|---|---|
| 前三名 12 点全在 1.0–1.7× | 单一算法族（Jacobi 或 三对角+QR/Sturm），全 shape 统一路径，无特例分支 |
| 第 1 名大规模快 37%，中等规模慢 10–19% | 第 1 名做了**分块（block）化**以获得更好的 AIC/AIV 并行与 DMA 效率，代价是中等规模时块划分的额外开销 |
| 第 2 名小中规模更快 | 第 2 名更可能是**细粒度并行 + 更少阶段**（少 launch、少 `SyncAll`） |
| 第 3 名均匀 1.7× | 同一算法、更朴素的实现（无 panel/块化），工程完成度高但未做极致优化 |
| c4=29ms 地板所有人都贴着 | 最小 shape 上已经撞到**固定开销下界**，继续优化该点收益极小；应把资源投到 c3/c6 |

### 1.6 榜单数据的自助复现方式（公开接口，无需登录）

```bash
# 1) 找到电力专场赛事与题目
curl -s 'https://cannjudge.cn/api/groups/public'                      # → group _id
curl -s 'https://cannjudge.cn/api/contests/group/<group_id>'          # → 各赛事 + problems[]
# 2) 拉某题的榜单（含每队 12 个测试点耗时 + 官方 tbest）
curl -s 'https://cannjudge.cn/api/problems/<problem_id>/ranking?page=1&size=25'
# 3) 拉题面与元数据
curl -s 'https://cannjudge.cn/api/problems/<problem_id>'               # desc / score_mode / iterations ...
```

已知 ID：
- 电力专场赛事 `6aa3bb4f2d3dd2c5aeab7eef`（`name=2026_electronic`，11 题）
- eigh v1 `6ab0ff0ab0477ec41e34ea53` ／ eigh v2 `6ae1a7d01dac5d235b315a19`
- 同赛事其他题的判据可类比：`det`、`lstsq`、`pinv`、`solve`、`SplineConv`、`TreeLineMinDistance` 等

> 建议：把这段做成一次性脚本，**每天定时抓一次前 10 名逐点耗时**——对手的优化动作会直接反映在 tbest 上，这是唯一可用的「对手进度雷达」。

---

## 2. 官方 CANN linalg 实现：`ops-solver` 的 `Cheevj`

### 2.1 存在性与产品支持（直接回答问题「有没有公开的 eigh/syev 实现」）

`[官方]` **有。** `gitcode.com/cann/ops-solver` 的 `master` 分支存在完整算子目录 `src/cheevj/`：

```
src/cheevj/
  cheevj_host.cpp                 ← 公共 API、参数检查、workspace、后端选择（80 KB）
  cheevj_kernel.cpp               ← 通用路径 + 512/1024/2048 固定 shape 的设备入口与调度
  cheevj_fixed_host.inc
  cheevj_launchers.hpp
  cheevj_panel_kernel.cpp         ← panel（分块）
  cheevj_backtransform_kernel.cpp ← 特征向量回代
  cheevj_vector_kernel.cpp
  cheevj_sturm_kernel.cpp         ← Sturm 序列（特征值计数/二分）
  kernel/
    cheevj_block_jacobi.hpp       ← 分块 Jacobi
    cheevj_householder_fixed.hpp  ← Householder 三对角化
    cheevj_householder_n512_impl_part1/2.inc
    cheevj_householder_n1024_impl_part1/2.inc
    cheevj_householder_n2048_impl_part1/2.inc
    cheevj_tridiag_sturm.hpp      ← 三对角 + Sturm
    cheevj_tridiag_inverse.hpp    ← 逆迭代
    cheevj_tridiag_vectors.hpp
    cheevj_her2k.hpp              ← HER2K（秩 2k 更新）
    cheevj_pair_schedule.hpp      ← Jacobi 配对调度
    cheevj_pair_update.hpp
    cheevj_panel_update.hpp
    cheevj_workspace.hpp
    jacobi.hpp / jacobi_local_iteration.inc / jacobi_large_impl_part1/2.inc
    complex_vec.hpp / complex_vec.hpp
```

`[官方]` 官方文档 `docs/zh/cheevj.md` 的产品支持表：

| 产品 | 是否支持 |
|---|---|
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | **√** |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | 开发中 |
| Ascend 950PR/Ascend 950DT | × |
| Atlas 训练系列产品 / Atlas 200I/500 A2 推理产品 / Atlas 推理系列产品 | × |

⇒ **它是 A2 上唯一公开的对称/Hermitian 特征分解实现，且明确不支持 950。** 这与 910B（dav-2201）完全对得上，是最高价值参考。

`[官方]` 官方接口（`docs/zh/cheevj.md`）：

```cpp
aclError aclsolverCheevj(
    aclsolverHandle_t handle,
    aclsolverEigMode_t jobz,        // ACLSOLVER_EIG_MODE_NOVECTOR=0 / VECTOR=1
    aclsolverFillMode_t uplo,       // ACLSOLVER_FILL_MODE_LOWER=0 / UPPER=1
    const int64_t n,
    std::complex<float> *A,         // column-major，V 模式原地输出特征向量
    const int64_t lda,
    float *W,                       // 升序特征值
    int32_t *info);                 // 0 成功；<0 参数非法；>0 数值未完成
```
数据类型仅 COMPLEX64 输入 + FLOAT32 特征值输出。我们的题是实对称，是它的特例（实部矩阵），可直接对齐其算法骨架。

### 2.2 官方 tiling：`SetBlockDim` 怎么定 —— **直接取 AIC 核数，不随 n 变**

`[官方]` `src/cheevj/cheevj_host.cpp`：

```cpp
// L1501
const uint32_t numBlocks = ascendcPlatform->GetCoreNumAic();
return numBlocks == 0 ? 1 : numBlocks;      // GetCheevjBlockCount()

// L1860
const uint32_t numBlocks = GetCheevjBlockCount();
...
cheevj_kernel_do(sync, d_A, d_W, d_info, workSpace, tilingDevice, numBlocks, stream);
```

⇒ **官方做法：`block dim = AI Core（cube）总数`，一个常数，不按 n 缩放、不按 batch 缩放。** 910B 上是 20（AIC）。这是一个非常「粗放」的 tiling 起点——意味着**官方的并行全部发生在算子内部的阶段/panel 划分里，而不是靠调 block dim**。

`[推断]` 对我们的直接启示：**官方 Cheevj 是「单矩阵、block=全核」的形态，完全没有利用 batch 维做并行**。我们的题 batch∈[1,64]，这是一个官方没吃掉的并行维度——如果某个 shape 的 batch 较大，把 batch 切到核上（每核数个矩阵）是官方没有的额外收益空间。反之，batch=1 且 n 较小时，官方这种「20 核全开但数据不够」的形态就是效率灾难（对应 §1.3 第 5/6 名的「固定开销主导」失败模式）。

### 2.3 官方 n 上限与分段策略（回答「n 上限 / 超限怎么处理」）

`[官方]` 官方文档口径 vs 代码实际行为：

| 层面 | 官方说法 / 代码事实 |
|---|---|
| 文档约束 | 「接口**不设置固定矩阵阶数上限**；内存或设备索引资源不足时返回错误」；`n=0` 允许空指针直接成功 |
| 契约测试 | 覆盖 `n=0`、`n=2049`（**无人工上限**）、strided `lda`、U/L 三角隔离、N/V 一致性、V 模式残差与正交性 |
| 代码常量 | `CHEEVJ_FIXED_N512 = 512`、`CHEEVJ_FIXED_N1024 = 1024`、`CHEEVJ_FIXED_N2048 = 2048` |
| 固定形状判定 | `IsFixedShape(n) = (n==512 \|\| n==1024 \|\| n==2048)` |
| **Host 兜底范围** | `if (n > CHEEVJ_FIXED_N2048 \|\| n <= 129)` → **Host CPU 路径** |
| padding 路径 | `if (n >= 130 && !IsFixedShape(n) && paddedN != 0)` → 把 n padding 到最近的固定形状后再走 device kernel |

`[官方]` Host 路由此段注释尤其关键（`cheevj_host.cpp` L1897–1900）：

> 「……`cheevj_kernel.cpp` 整条链路）对任何输入均不可达——**n<=129 或 n>2048 已被 TryPackedSpecialCases**……分发条件（如仅对特定 n 区间 padding），并回归 `cheevj_kernel` 的 tiling/workspace 约定（issue #138）」

⇒ **官方 device kernel 的实际服务区间是 `130 ≤ n ≤ 2048`，且只在 512/1024/2048 三个固定形状上原生运行；其余靠 padding。`n ≤ 129` 一律 Host CPU。**

**这直接命中我们的关键区间：我们的题 `n ∈ [1,512]`，其中 `n ∈ [1,129]` 在官方实现里根本没有 device 路径。** 这就是「公开的实现空白」，也是我们「做对即护城河」判断的硬证据。

### 2.4 官方 workspace 大小公式

`[官方]` `cheevj_host.cpp`：

```cpp
// L64-65
static constexpr int64_t CHEEVJ_WORKSPACE_PLANES_N = 6;   // jobz = NOVECTOR
static constexpr int64_t CHEEVJ_WORKSPACE_PLANES_V = 10;  // jobz = VECTOR

// L1559-1568（BuildGenericWorkspaceConfig）
config->workspacePlanes = computeVectors ? CHEEVJ_WORKSPACE_PLANES_V : CHEEVJ_WORKSPACE_PLANES_N;
...
config->workspaceSize = planeElems * static_cast<size_t>(config->workspacePlanes) * sizeof(float);
```

⇒ **通用路径 workspace 公式：`workspace_bytes = planeElems × planes × 4`，其中 `planes = 10`（要特征向量）/ `6`（只要特征值）。**

`[官方]` 固定形状路径（`AllocateCompleteVectorWorkspace` + `GetFixedWorkspaceSizes(n)`）则更细：

```cpp
// L1213-1232
aclrtMalloc(&matrixWorkspace, sizes.sixPlaneBytes, ACL_MEM_MALLOC_HUGE_FIRST);  // 6 个 plane 的矩阵缓冲
const size_t auxiliaryBytes = 7 * sizes.panelBytes + 5 * sizes.vectorBytes
                            + sizes.panelWorkspaceBytes + ...;
aclrtMalloc(&auxiliaryWorkspace, auxiliaryBytes, ...);
// 追加切片：reflectorReal / reflectorImag（各 matrixBytes）、bounds、eigenvalues、commandWorkspace
```

⇒ 固定形状路径的辅助 workspace ≈ **`7×panelBytes + 5×vectorBytes + panelWorkspaceBytes + ...`**，且矩阵本体用 **6 plane**。

`[推断]` 对我们的意义：官方在 512 阶就要 **6 个 n² plane + 7 份 panel 缓冲**——`6 × 512² × 4 B = 6.29 MB`（复数则翻倍 12.6 MB）。**这远超 UB（188 KB）**，所以官方必然是 **多阶段、GM 常驻、反复 DMA** 的流式实现。这解释了为什么它的性能对 n 的增长如此敏感，也说明「把整个 n×n 留在 UB」在 n≥256 时根本不可能，必须做分块流式。

### 2.5 官方是多 launch 流水线，而不是单 kernel

`[官方]` `test/cheevj/README.md` 原文（编码原为 UTF-8，此处按可读性转述）：

> `src/cheevj/` 保持一个算子的 host/kernel 表面：
> - `cheevj_host.cpp`：公共 API、参数检查、workspace 和后端选择
> - `cheevj_kernel.cpp`：通用路径和 `512/1024/2048` 固定 shape 的全部设备入口与调度
>
> 固定 shape 共用 **prepare、panel、HER2K、finalize 和 eigensolver** 设备入口。Householder、特征向量组装和三对角向量实现分别按算法职责收进一个私有头文件，`512/1024/2048` 是文件内分支。
> **各阶段不能合成一次物理 launch，因为 AIV/AIC 任务类型、block 数和全局同步边界不同。**

⇒ **官方明确承认「不能合成一次 launch」**，原因是阶段间 AIV/AIC 任务类型、block 数、全局同步边界不同。这是一条极有价值的工程判据：**如果你的实现试图把所有阶段塞进一个 kernel，就会被迫用大量 `SyncAll`/`SetFlag` 来模拟阶段边界，而这正是标量/同步开销的来源。**

`[官方]` 性能测试口径：预热 2 次、记录 7 次、取**中位数**；用同一份通过正确性测试的构建产物做性能门禁。

### 2.6 官方**没有** `eigh`/`syev` 的独立算子，也没有实对称特化

`[官方]` 全仓 `src/` 目录清单（`master`）：`ccgels, cgeqrf, cgetrf, cgetri, cgetri_batched, cgetrs, cheevj, cholesky, cmatinv_batched, cpotrf, cpotrf_batched, cpotri, cpotrs, cpotrs_batched, cungqr, cunmqr, sgels, sgeqrf, sgetrf, sgetri, sgetri_batched, sgetrs, smatinv_batched, sorgqr, sormqr, spotrf, utils, xlarft`

⇒ **只有 `cheevj`（复数 Hermitian Jacobi），没有 `eigh`/`syev`/`ssyevd`/`Svd`；没有实对称（`s*`）版本的特征求解器。** 实对称只能当作 `cheevj` 的退化情形复用。
`[官方]` `docs/zh/` 下 34 篇算子文档中有 `cheevj.md`，无 `eigh.md`/`syev.md`/`svd.md`。
`[官方]` `task` 分支只含 `cgetrf, cgetri, cgetri_batched, cmatinv_batched, sgetrf, sgetri, utils`，**没有 cheevj** → 说明 `cheevj` 在 `master` 上已合入主体。

`[官方]` 另外 `ops-math` 仓确实有 `math/svd/`（`Svd` 算子，Atlas A2 √ / A3 √，支持 float/double/complex64/complex128，dims>2 视为 batch，`aclnnSvd` 接口），但 **`math/` 目录下没有 `eigh`/`syev`/`heev` 条目**（目录清单已核对到 `erf/` 前缀）。⇒ 分解类算子官方只开放了 `cholesky` / `qr` / `svd`，**特征分解只有 `ops-solver` 的 `cheevj` 一条公开路径**。

---

## 3. 官方实测：UB 向量原语的对齐陷阱（**高度疑似我们 WA 的根因**）

`[官方]` `ops-solver/docs/zh/ascendc_ub_primitive_alignment_arch35.md` 标题即写「**Ascend 950 / arch35 真机实测**」，实测环境 Ascend950PR + CANN 9.1.0 + arch35。其中两条结论**不报错、不告警、静默写坏数据**：

### 3.1 向量写目标必须 32B 对齐，否则被静默重定位

> 向量指令（`Duplicate`、`GatherMask`、`Mul/Muls/Add/Sub` 系列等）的 `dst` 起始地址若不满足 32B 对齐，实际写入位置会被**向上重对齐到下一个 32B 边界**，即写到调用者没有要求的地址上；程序继续正常执行完毕。

官方给的最小复现：

```cpp
Duplicate(re[8], 0.25f, 4);   // 8*4 = 32B，对齐   → 值精确落在 re[8..12)
Duplicate(re[4], 0.25f, 4);   // 4*4 = 16B，非对齐 → 值落在 re[8..12)，re[4..8) 保持哨兵
```

官方布局规则（**这条直接对应我们的 UPLO/V 矩阵布局**）：

> 所有向量写目标需满足 `(offset_in_elements * sizeof(T)) % 32 == 0`；使用 pitch/列距的 planar 布局时，**每一列（或每个分块）的基址都要独立满足该条件**，否则某些列会恰好落在非对齐地址上。
> 例如 float 的 `n × n` 列主序 planar 缓冲，**列距为 `n` 时要求 `n % 8 == 0`；`n = 4` 这类尺寸应把列距补齐到 8**（padding 列不参与计算）。

### 3.2 `GatherMask` 按 256B 整块写目标

> `GatherMask` 的目标区域是**按 256B（64 个 float）整块写出**的，实际覆盖范围远大于请求的有效元素个数；块内多余 lane 由 0 或源侧相邻内容填充。

官方给的错误用法与后果：

```cpp
// mix = [r0,i0,r1,i1,r2,i2,r3,i3]，只希望挑出 4 个实部写入 re[0..4)
GatherMask(re[0], mix, 1, false, 0, {1, 1, 8, 0}, rsvd);
// 实测 re[0..16) = 1 2 3 4 0 0 0 0 0 0 0 0 0 0 0 0   ← 尾部哨兵被整块覆盖
```

> 把 `GatherMask` 的输出指向「与其它有效数据紧凑共享的偏移视图」（如 `dst[col * H]`）时，每次调用都会踩踏从该基址起一整块的内容，**破坏其它列的数据**。

### 3.3 官方自检清单（可逐条对照我们的 kernel）

- [ ] 每个向量指令的 `dst` 基址 `(offset * sizeof(T)) % 32 == 0`（**含按列/按块循环中的所有迭代**）
- [ ] `GatherMask` 目标区域独占，且允许被 256B 整块覆写
- [ ] 布局尺寸不是 8 的倍数时（如 `n=4`），列距/pitch 补齐到 32B 的倍数
- [ ] 向量化改造后，先用**单原语微基准**（预填哨兵 + 标量读出判读）在真机上验证整条流水线，再合入算子 kernel

### 3.4 为什么这条极可能是我们 v2 WA 的根因（`[推断]`）

我们的题要求 `eigenvectors` **按列存放**、`n ∈ [1,512]` 且**不要求 n 是 8 的倍数**。若 kernel 用列主序 planar 缓冲（列距 = n）逐列写特征向量：

- `n % 8 != 0` 的每个 shape 上，**有若干列的起始地址不满足 32B 对齐** → 向量写被静默上移到下一列 → 列数据错位。
- 错位后：正交性 `‖QᵀQ−I‖_F` 与重构误差都会爆，但**不会崩、不会报错**，且**只会在大 n 或非 8 倍数的 n 上出现**——这正好能解释「之前 37.57 能过、换一版后整体 WA」以及「某些测试点过、某些不过」的现象。
- 注意：官方这份文档测的是 **950/arch35**。`[推断]` 910B（2201）上 32B 对齐要求同样存在（这是向量单元的普遍约束），但**具体行为是否一致必须上板验证**，不能直接照搬结论。

---

## 4. 前序已完成的 Ascend C 官方优化条款（压缩保留，避免重复劳动）

> 上级说明这部分已有其他产出，此处仅保留与 eigh 直接相关、且带官方数字的部分。

### 4.1 标量访存与 `GetValue`/`SetValue`（原始问题的 91%）

`[官方]` 标量读写只在 GM 与 UB 之间发生（不经 L1/L0A/L0B/L0C）；标量 GM 访问走**每核 DataCache，64B cache line**（8 个 fp32/line），`GetValue(0)` 拉整行，`GetValue(1)..(7)` 命中缓存；`SetValue` 置脏需 `DataCacheCleanAndInvalid` 做跨核一致性。`GetValue`/`SetValue` 属 **PIPE_S**；自动同步关闭时需 `SetFlag<HardEvent::S_V>` / `S_MTE3`。
URL: <https://asc.gitcode.com/guide/technical_appendix/concepts_and_terms/memory_access/scalar_read_write.html>

`[查不到]` **官方文档、pto-isa costmodel、msopt 指令表都没有给出 `GetValue`/`SetValue` 的单次周期数**。pto-isa 的 `cce_costmodel_memory.hpp` 里所有访存都按带宽估算，**没有标量 UB ld/st 条目**。这是文档层面的真空。

`[官方][实测]` 唯一带实测数字的标量相关条款：**TPipe 在算子类内创建/初始化会阻断编译器的标量常量折叠与传播**；实测平均耗时 **281 us → 236 us（−17%）**，平均 `scalar_time` 占比 **21% → 17%**。改法：用 `TPipe* pipe` 成员，TPipe 在 kernel 入口创建。
URL: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/overhead_optimization/avoid_tpipe_init_in_object.html>

### 4.2 归约：官方推荐「留在 UB 当 LocalTensor 用」，而不是搬回标量

`[官方]` 归约成本与排序：`ReduceRepeat` 延迟约为 `Add` 的 2–5 倍；`ReduceSum` 是多指令复合体。shape=30000 float 实测：**二分累加 172 cycles vs ReduceRepeat 242 cycles**。官方给的选择次序：**二分累加 > ReduceRepeat 单指令 > ReduceSum 接口**；fp32 先二分累加到 ≤256B，再做一次 `ReduceRepeat`。
URL: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html>

`[官方]` **官方对「把归约结果留在向量域当张量用」的等价推荐**：把结果写进 UB 的 `LocalTensor`（`ReduceRepeat`/`ReduceDataBlock` 的 `dst`），直接作为下一条向量指令的操作数（UB 融合连续 vector 计算），全程不经过 Scalar。官方文档从不用「留在向量域」这个说法，其表述是「**结果留在 UB 当 LocalTensor 用，不经过 Scalar**」。
URL（UB 融合）: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/ub_fusion_vector_compute.html>
URL（低延迟指令）: 同上

### 4.3 UB bank conflict（官方给了可直接引用的实测倍数）

`[官方]` 2201（A2）架构：UB **192 KB**，**16 个 bank group × 3 个 bank**，4 KB/bank = 128 行 × 32 B。`bank_number = bank_group_id + bank_id * 16`；`UB_ADDR[17:0] = {BANK[1:0], BANK_DEPTH[6:0], BG[3:0], BANK_WIDTH[4:0]}`。
URL: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.html>

`[官方][实测]` 官方样例仓 `ub_README.md` 的 Add×1000 实测周期表：

| 场景 | cycles | 相对基线 |
|---|---|---|
| scenario1 无冲突 | 2390 | 1.00× |
| scenario2 读读冲突（同 bank） | 4167 | **1.74×** |
| scenario3 读读冲突（同 bank group） | 4167 | **1.74×** |
| scenario4 基线 | 2389 | 1.00× |
| scenario5 读写冲突 | 3751 | **1.57×** |
| scenario7 `src0BlkStride=0, src0RepStride=1` | 3584 | 1.50× |
| scenario8 `src0RepStride=8` 无冲突 | 2389 | 1.00× |

⇒ **8 个 DataBlock 打到同一 bank group 时，每个 Repeat 需 8 拍（约 8× 降速）。** 对 eigh 的按列/按行访问（stride = n 或 1）极易命中这条，尤其是在 n 不是 16 倍数的形状上。

### 4.4 双缓冲 / 共享临时 buffer / UB 容量

`[官方]` Double Buffer：需**每核 ≥ 2 个数据块**且 UB 能放下两套 + 临时。官方明确警告：「当原始数据较小且 Vector 可以一次性完成所有数据量的计算时，**无法形成跨数据块的流水重叠，额外的缓冲区和同步处理可能使效果适得其反**」。
URL: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html>

`[官方]` 共享临时 buffer：共享后 tile 可翻倍，传输次数 16 → 8。
URL: <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/shared_temp_buffer.html>

`[官方]` **没有找到针对 910B「188416 字节 UB」的官方分配建议**。官方数字是 192 KB（196608 B，2201 架构）；188416 = 196608 − 8192（`[推断]` 预留 8 KB）。A2 可用的查询 API 是 `ReserveLocalMemory` + `GetCoreMemSize`；而 `GetRuntimeUBSize`/`GetUBSizeInBytes` **在 A2 上不支持**（仅 950），其样例代码的「预留 50% UB」写法（`tileLength = GetRuntimeUBSize()/sizeof(half)/2`）不能直接套到 A2。
URL: <https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetRuntimeUBSize.html>

### 4.5 pto-isa costmodel 的两处修正（纠正原始前提）

`[官方]` 原始材料认为「pto-isa 成本模型只覆盖向量指令」，实际 a2a3 costmodel **覆盖了同步与访存**：
- `cce_costmodel_sync.hpp`：`kVectorDrainCycles = 16`（910B1 向量流水排空，仅当 PIPE_V 有在途工作时计）；`set_flag`/`wait_flag`/`dsb` 默认 `EstimateConstCycles()` = **1 cycle**；`pto_costmodel_pipe_barrier` 亦为 16。
- `cce_costmodel_memory.hpp`：全部按带宽估算 `EstimateBandwidthCycles(bytes, PipeKey)`。
- `formula_costmodel/formula_params.csv`：274 行按算子拟合的 `cycles = slope*cols + bias`，**`bias` 就是小尺寸下的固定开销**。

`[官方]` 其中 fp32 小尺寸固定开销（bias，cycles）样例：

| 算子 | cols | slope | **bias（固定开销）** |
|---|---|---|---|
| `TROWSUM` | 128 | 0.0625 | **61.5** |
| `TROWMAX` | 128 | 0.0625 | **48** |
| `TDIVS` | 128 | 0.0794 | **36.5** |
| `TROWEXPAND` | 128 | 0.1176 | 34.5 |
| `TCOLSUM` | 8 | 2.375 | **29** |
| `TCOLMAX` | 8 | 2.125 | 24 |
| `TMUL` | 128 | 0.0325 | 17.5 |
| `TSUB` | 128 | 0.0325 | 16.5 |

⇒ **单个归约类向量算子在小尺寸下的固定开销就有 16–62 cycles**。这为「小规模矩阵的固定开销」提供了官方的定量锚点：一个 n=4 的 Jacobi 旋转若涉及 10 条向量算子，光固定开销就是 160–600 cycles，而有效计算只有几十个元素——**这正是「小矩阵在 NPU 上不划算」的量化原因**，也解释了 §1.2 里 c4=29 ms 的地板。

---

## 5. 可立即采用的 3 条改写模式

### 模式 P1（今天就做，最高优先）：恢复有效提交 + 建立「提交前本地门禁」

**问题**：v2 上我们当前是 WA / score 0，而计榜规则是 `latest`——**再拖一天就可能是 0 分进决赛线**。

**做法**：
1. **立刻回滚到最后一个已知 Pass 的构建**并重新提交 v2（先拿回分数，再谈优化）。
2. 建立提交前门禁，顺序执行、任一失败即阻断提交：
   - CPU 域编译通过：`cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201`
   - 本地 host-sim 与 scipy 对拍（可用会话内已有的 `eigh-hostsim` skill）
   - **12 个测试点形状全部覆盖**（6 shape × {L,U}），检查三项判据：特征值 `atol/rtol ≤ 1e-4`、`‖QᵀQ−I‖_F ≤ 1e-4`、`‖A_eff−QΛQᵀ‖_F ≤ 1e-4·‖A_eff‖_F`
   - 特别扫描 **n ∉ 8ℤ 的形状**（见 P2）
3. 把「最后一次 Pass 的 commit + 提交 ID」记录在案，任何实验分支不得覆盖该产物。

**预期收益**：从 **0 分恢复到 13.03+（v1）/ 37.57 量级（v2 历史最好）**。这是全部方案里唯一「确定正收益」的一条。
**是否需要上板验证**：**否**。回滚与门禁都在本地 CPU 域完成，只需一次平台提交确认。

---

### 模式 P2（最可能的 WA 根因修复）：向量写全对齐 + 列距补齐到 8 的倍数

**依据**：`[官方]` `ops-solver` 真机实测——向量指令 `dst` 非 32B 对齐会被**静默上移重定位**；float 列主序 planar 缓冲列距为 n 时要求 `n % 8 == 0`，否则**部分列落到非对齐地址**；`GatherMask` 按 **256B 整块**写，会踩踏从基址起整块内容。

**做法**：
1. **统一 pitch**：所有 n×n（或 n×k panel）UB 缓冲的列距定义为 `pad8(n) = (n + 7) & ~7`（更保险取 `pad16` 以配合 16 个 bank group），**实际列距与逻辑 n 解耦**；padding 列不参与计算但必须存在且被清零。
2. **审计所有向量指令的 dst 基址**：把 `(offset_in_elements * sizeof(float)) % 32 == 0` 做成 kernel 内的 `static_assert`/断言或编译期模板约束，**覆盖按列循环的每一次迭代**，不是只有第一次。
3. **`GatherMask` 只写独占整块**：禁止把 `GatherMask` 输出指向 `dst[col * H]` 这类与其它数据共享的偏移视图；需要交错/去交错时**对整块做一次**（实部、虚部各一次），产物放紧密排布的独立 planar 缓冲。
4. **哨兵自检**：每个可疑向量写之前用标量 `SetValue` 预填哨兵（如 `-777`），执行后 `GetValue` 逐元素读回判读。用「先写 GM 哨兵再 dump」区分「kernel 崩了」与「写错地址」——官方明确指出非对齐写的现象是「值出现在别处」而**不是** kernel 失败。

**预期收益**：直接消除一类**静默错写**。若我们的 WA 确由此引起，则从「0 分」变为「全点 Pass」；若 WA 另有原因，本项也能消除大 n / 非 8 倍数 n 上的偶发精度爆掉（当前 v1 的 c2/c3 是 219×/256×，其中可能混有「重试/回退」导致的异常耗时）。**注意：这不解决性能，只解决正确性。**
**是否需要上板验证**：**是**。官方这条实测是在 **950/arch35** 上做的，910B（2201）行为是否完全一致必须上板确认，至少要在真机上跑一遍「非对齐写」微基准对照组。

---

### 模式 P3（性能主攻）：照官方「多阶段 + 固定形状特化」重构，但把 **batch 维** 吃下来

**依据（来自官方 Cheevj 的直接可抄点）**：
- `[官方]` `block dim = GetCoreNumAic()`，**不随 n/batch 缩放** → 官方完全没利用 batch 维并行。我们的题 batch∈[1,64]，这是官方没吃掉的维度。
- `[官方]` 「各阶段**不能合成一次物理 launch**，因为 AIV/AIC 任务类型、block 数和全局同步边界不同」→ 承认必须多 launch；试图单 kernel 塞满就必然靠 `SyncAll` 模拟阶段边界，正是标量/同步开销来源。
- `[官方]` device kernel 只原生服务 `n ∈ {512, 1024, 2048}`，其余 padding；`n ≤ 129` 直接 Host → **我们的 n∈[1,512] 是官方留白**。
- `[官方]` `kVectorDrainCycles = 16`、`set/wait_flag = 1 cycle`、单算子小尺寸固定开销 16–62 cycles → 同步与固定开销的定量锚点。

**做法**（按收益/风险排序）：
1. **分核从「一维 = AIC 数」改成「二维 = batch × panel」**：`batch × n` 的乘积决定并行粒度；小 n 大批量时按 batch 切核（每核若干矩阵，把 batch 维向量化成一个 `[nbatch, n]` 的扁平张量做批量旋转），大 n 小批量时按 panel 切核 + 核内多 AIV 协同。**这条是官方没有的**，也是最可能一次性拉开与「均匀 1.7×」第 3 名差距的地方。
2. **阶段显式拆分 + 各阶段独立 block 数与同步边界**（对齐官方 prepare / panel / HER2K / finalize / eigensolver 五段），每段内部把临时结果**留在 UB 当 `LocalTensor` 直接喂下一条向量指令**（UB 融合），把每段的标量往返压到「每段 1 次」而不是「每次旋转 1 次」。
3. **Jacobi 配对调度向量化**：官方有 `cheevj_pair_schedule.hpp` / `cheevj_pair_update.hpp`——把「选配对 → 算旋转角 θ → 更新两行两列」整批化，`θ` 的计算用 `ReduceRepeat`/`ReduceDataBlock` 写到 UB 张量，**绝不用 `GetValue` 取单个 θ 再回写**。这正是 91% 标量开销的直接来源。
4. **固定形状特化**：对最贵的几个 shape（对应 c3/c6，即 c9/c12 同形）分别写死 n 常量的模板实例，让编译器把 n 全部常量折叠（`[官方][实测]` 同类收益参考：TPipe 移出类外即得 −17% 耗时、scalar_time 21%→17%）。

**预期收益**：
- 如果我们目前是「100–300× 于 tbest」的量级（v1 实测），那么**第一位收益来自把 `O(n³)` 次标量往返消掉**——按官方 anchor（`kVectorDrainCycles=16` + 每算子固定开销 16–62 cycles，一轮 Jacobi sweep 若 n=256 就是数千次旋转）推算，**这一项单独就有 5–20 倍量级**的空间（`[推断]`，需实测）。
- 补上 batch 维并行：小 n 大批量的 shape 上，理论加速比上限 ≈ `min(batch, AIV数/所需并行度)`，**保守按 1.5–3× 估**（`[推断]`）。
- 目标锚点：**第 3 名（43.63）是「均匀 1.7×」的工程完成度线**；吃下上面两项后，冲击 1.2× 以内（即 70+ 分档）是合理目标。
**是否需要上板验证**：**是，且必须**。这条的收益完全建立在 910B 实测的标量/同步/带宽行为上，任何本地 CPU 域编译都无法给出周期数。建议顺序：先上板测「一个 Jacobi sweep 的周期数」作为基线，再逐项改、逐项测。

---

## 6. 附：本次检索的空白与教训

| 项 | 状态 |
|---|---|
| 本次赛事选手复盘 / 博客 / 公开代码 | `[查不到]`（`github.com/cannjudge` 仓全私有；无 eigh 相关博客） |
| `hiascend.com` 论坛 S6 优秀队伍分享正文 | `[查不到]`（全 JS 渲染，`web_fetch` 与 `r.jina.ai` 均失败） |
| `atomgit.com/cann/elec-ops-inspection/discussions` 正文 | `[查不到]`（全 JS 渲染，只拿到空壳） |
| 官方 `GetValue`/`SetValue` 单次周期数 | `[查不到]`（官方文档 + pto-isa costmodel + msopt 指令表三处均无） |
| 官方 910B「188416 B UB」的分配建议 | `[查不到]`（官方只给 2201 = 192 KB；`GetRuntimeUBSize` 在 A2 不支持） |
| 官方 `eigh`/`syev`/实对称特征分解独立算子 | `[官方]` 不存在（只有 `ops-solver/cheevj` 复数 Hermitian 版） |
| 官方 `Cheevj` 在 n ∈ [1,129] 的 device 路径 | `[官方]` 不存在（走 Host CPU）→ **这正是我们的赛题护城河** |
| `ops-solver/docs/api_list.md` | HTTP 403，无法读取 |

**检索通道经验**（供后续复用）：
- `advanced_search(engine="exa")` 是唯一能稳定命中 `asc.gitcode.com` / `gitcode.com` 文档页的通道；默认 Bing 与 so360/baidu 对本主题基本无用。
- `gitcode.com/api/v5/repos/<org>/<repo>/contents/<path>?ref=<branch>` **可正常列目录**（`.../git/trees?recursive=1` 会截断到 20 条，不可信）。
- `raw.gitcode.com/cann/<repo>/raw/<branch>/<path>` 取单文件可用；`docs/api_list.md` 例外（403）。
- `cdn.jsdelivr.net/gh/<owner>/<repo>@<branch>/<path>` 与 `data.jsdelivr.com/v1/packages/gh/...?structure=flat`（列全树）对 GitHub 侧很好用。
- **CANNJudge 的 `/api/*` 全部公开可读**（无需登录），榜单给出每队 12 个测试点的精确耗时和官方 `tbest`——这是本报告最有价值的数据源，也是唯一可持续的对手进度雷达。
