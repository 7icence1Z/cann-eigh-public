# W570 搜索笔记：ops-solver 官方数值库 + UB 原语对齐实测（2026-11-02 夜）

> 本轮搜索目标：为 EIGH-B2 设计（常驻 UB 无屏障路径）验证三条关键假设
> ① 8-float/32B 对齐铁律的真机后果；② 官方 CANN 有没有可抄的实数对称 eigh；
> ③ 聚类特征值的正交性怎么保证。
> 结论：**三条都拿到了直接证据**，其中两条改变了设计细节（见 §4 的 E1/E2）。

---

## 1. 发现：`ops-solver` —— CANN 官方数值求解算子库（gitcode.com/cann/ops-solver）

- 定位：`基于昇腾NPU芯片的高级数值求解算子库，提供矩阵分解、矩阵求逆、特征值计算、特征向量计算、线性方程组求解`
- 324 star / 103 fork，仍在活跃合入（最近提交 2 小时前）
- 版本配套：**CANN 9.0.0（20260422000325096）✅ PASS** —— 与我们环境一致
- 对标产物：`aclsolver*` C API，风格仿 cuSolver
- 与本任务的关系：**竞赛题 `eigh` 的官方姊妹实现就在这里**，但它只有
  `cheevj`（单精度**复数 Hermitian** Jacobi），**没有实数对称 `syevd/ssyevd`**。
  → 我们没有一个"官方实数实现"可以逐行对照；B2 路线是原创，必须自证正确性。

### 1.1 算子清单（`docs/api_list.md` 摘录，与特征值/正交变换相关）

| 算子 | 说明 | 硬件 |
|---|---|---|
| `cheevj` | 复数 Hermitian 特征值分解，可选特征向量 | AI Core / **Host CPU 按输入分发** |
| `xlarft` | 由 k 个反射子构造块反射子三角因子 T（`I - V T V^T`），FORWARD/BACKWARD | **仅 Ascend 950** |
| `sorgqr` | 由 Householder 表示生成 Q 的前 n 列 | 950 |
| `sormqr` | 用 Q 乘矩阵 C（左右 × 转置共六种组合），**不展开 Q** | 950 |
| `sgeqrf` / `cgeqrf` | QR | A2/A3 + 950 |

**对我们的意义**：`xlarft`/`sormqr`/`sorgqr` 在 **A2（910B）上不可用**（只在 950 编译），
所以 Phase B（n=256 分块 WY）不能靠调用它们，只能**借鉴其工程范式**：
列主序、块反射子 T、`窄 GEMM 走确定性分 K 保证逐位可复现`。

### 1.2 官方 cheevj 的 host 分发策略（`src/cheevj/cheevj_host.cpp`）——最有价值的一手情报

常量（逐字摘录）：

```
BASE_BLOCK_ELENUM      = 16      COL_ALIGNED_ELENUM = 128
CHEEVJ_BLOCK_SIZE      = 32      CHEEVJ_TILE_M      = 512
CHEEVJ_WORKSPACE_PLANES_N = 6    CHEEVJ_WORKSPACE_PLANES_V = 10
CHEEVJ_MAX_SWEEPS      = 32
CHEEVJ_FIXED_N512/1024/2048, FIXED_PANEL_WIDTH = 32, FIXED_PANEL_PARTICIPANTS = 33
HOST_OMP_PARALLEL_MIN_N = 256    ORTHOGONALITY_PROBE_COUNT = 16
```

分发逻辑（读源码得到）：

1. `n == 0` → 直接返回；`n == 1` 特判。
2. **`n ≤ 129`（`EXACT_EIGH_LIMIT`-ish 小矩阵）→ 纯 Host CPU 路径**（`SolveCompactHostHouseholder`，
   Householder 三对角化 + 隐式 QL）。也就是说**小 n 官方直接放弃 device**，因为 device 启动开销压不住。
3. `n ∈ [130, 2048]` 且不是 512/1024/2048 → **补到下一个固定形状**（`PreparePaddedMatrix`），
   用固定形状 kernel，再 `CorrectPaddedEigenvectors` 裁回前 n 个。
4. `n > 2048` → 也走 host 回退。
5. **`HasTightEigenvalueCluster(w, n)`**：从算出的特征值里检测紧聚类；聚类存在时跑
   `OrthonormalizeEigenvalueClusters`（**显式再正交化**），并做
   `PassesOrthogonalityProbe`（**只抽样 16 对列** 算内积）验证；
   **探针不过 → 整题回退到 host Householder 路径**。
6. `wideScaleThreshold = 1.0e6`：值域跨度超阈值 → host 回退。
7. 补零矩阵的**对角线用哨兵值填充**：填 `1.25 * spectralBound + 1` 这一档的大数，
   而不是 0 —— 这样真实谱是"最小的 n 个"，排序后取前 n 个即可，**不会在 0 附近造出重根**。
8. device 侧 `deviceLda = (n > 32) ? AlignUp(n, 8) : n`，`strideN = AlignUp(n, COL_ALIGNED_ELENUM=128)`，
   `workM = AlignUp(n, BASE_BLOCK_ELENUM=16)`。
9. blockDim 用 `GetCoreNumAic()`（**cube 核**，不是 AIV）。
10. 跨核同步用 `aclrtGetHardwareSyncAddr` 传入的硬件同步地址，而不是 `SyncAll`。

**可抄/必须抄的四点**（已并入 EIGH_B2_DESIGN.md）：
- 聚类检测 + 显式再正交化 + **16 对抽样探针**（极便宜的守卫）；
- 补零用**大哨兵对角线**而不是 0；
- 列距按 8 / 128 元素向上对齐（我们只需 8，因为 f32 + 32B）；
- 小 n 的固定开销是主要矛盾（官方干脆走 host）→ 我们的 n=15/16 两格必须把固定开销压到最低。

### 1.3 官方测试生成器（`test/cheevj/data/gen_data.py`）

- `EXACT_EIGH_LIMIT = 128`；`n ≤ 128` 时用 `np.linalg.eigh` 出 golden，否则用解析谱。
- 矩阵族（**与我们判题的族名高度对应**）：
  `random_hermitian`（谱 `linspace(-n, n)` + U(-0.05,0.05) 抖动）、`diagonal`、`identity`、
  `circulant`、`sparse_2x2`、`repeated`、`clustered`（别名 `near_degenerate`）、`tiny`、`cross_scale`。
- `keep_requested_triangle(matrix, uplo)`：**把另一三角显式清零**后才喂给算子
  —— 和我们对 uplo 的处理一致（说明判题侧也会把非有效三角清零，不能依赖那边有垃圾值）。
- 生成 `cross_scale` 时用 `np.linalg.eigvalsh`（float64）作为 golden —— 说明该族对精度最敏感。

---

## 2. 发现：UB 向量原语的**静默**对齐语义（ops-solver issue #229 → 已合入文档）

来源：`docs/zh/ascendc_ub_primitive_alignment_arch35.md`
（issue [#229](https://gitcode.com/cann/ops-solver/issues/229)，创建 17 天前，**2 小时前由 CANN-robot 关闭并合入文档 PR !104**）

**真机实测环境**：Atlas 950（Ascend950PR，CANN 9.1.0，bisheng，arch35），AIV 56 核。

两条行为，**都不报错、不中止、不告警**：

1. **向量指令 `dst` 不足 32B 对齐 → 被静默"向上重对齐"到下一个 32B 边界再写。**
   实测表（float，UB 预填哨兵 `-999`）：

   | 探针 | 操作 | 读出 `re[0..16)` | 结论 |
   |---|---|---|---|
   | 0 | 仅标量 `SetValue(-999)` | `-999 ×16` | 标量读写可靠（对照组） |
   | 4 | `Duplicate(re[8], 0.25f, 4)`（32B 对齐） | `-999×8 \| 0.25×4 \| -999×4` | 对齐时精确落位 |
   | 5 | `Duplicate(re[4], 0.25f, 4)`（16B 非对齐） | `-999×8 \| 0.25×4 \| -999×4` | **值落在 `re[8]`，不是 `re[4]`** |
   | 6 | 先向 GM 写 `-777` 哨兵再做探针 5 | GM 哨兵被覆盖 | kernel **没有中止** → 是"写错地址"而不是"崩溃" |

2. **`GatherMask` 的目标按 256B（64 个 float）整块写出**，覆盖范围远大于请求元素个数，
   块内多余 lane 用 0 或源侧相邻内容填充。

**对我们（910B/A2）的直接推论**：

- 我们历史上在真机上见到的 **ACL 507035** 崩溃，和 950 上的"静默重定位"是**同一个根因的不同表现**
  （arch 不同 → 一个崩、一个静默错）。**hostsim 永远绿**，所以只能靠静态规则守：
  所有向量写目标的 `(offset_in_elements * 4) % 32 == 0`，planar 布局**每一列的基址都要独立满足**。
- 这条文档同时给了我们设计里 §1.1 门槛的官方背书：
  "float 的 n×n 列主序 planar 缓冲，列距为 n 时要求 `n % 8 == 0`；n=4 这类尺寸应把列距补齐到 8"。
  → **n=50 补到 56、n=15 补到 16** 是官方推荐做法，不是我们的权宜之计。
- **新约束（E2）**：任何作为 `Gather`/`GatherMask` 目标的缓冲，必须按 **64 float（256B）** 补齐，
  否则会踩到邻居。我们的阶段 5 用 `Gather(W1, ..., na)` 取特征向量列，`na = n`（如 200）
  → `W1` 必须扩到 `A64(n) = 256` float。**这一条我原设计漏了，已在设计文档 E2 修正。**
- 另一个反例警示：issue 作者把"非对齐 + GatherMask 踩踏"误判为"向量化更慢"，
  实测 kernel 从 16 ms 恶化到 320 ms。→ **对齐错了不仅结果错，还可能慢 20 倍**。

---

## 3. 发现：MRRR / stegr 的适用性（排除项）

- LAPACK `stegr`/`dstemr`（MRRR）号称 O(n²) 出正交特征向量，但
  [LAPACK Working Note 163](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/6206.html)
  明确：**MRRR 在特征值"工作精度下相等"的极端紧聚类上会失败**（算不出正交向量），
  需要额外补救。官方 cheevj 也因此不做 MRRR，而是走 Jacobi + 聚类再正交化 + host 回退。
- 结论：**不要把 n=256 的 Phase B 押在 MRRR 上**。分块 WY + 位移反迭代（或 Jacobi）更稳。
- 参考：[LAPACK Working Note 162（MRRR 设计与实现）](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2004/5918.html)

---

## 4. 由本轮搜索产生的设计变更（已应用到 EIGH_B2_DESIGN.md）

| 编号 | 变更 | 依据 |
|---|---|---|
| **E1** | 补零（n=50→56、n=15→16）时，**补出来的对角线填大哨兵** `1.25·srad+1`，而不是 0；排序后取最小的 n 个 | 官方 `PreparePaddedMatrix` |
| **E2** | 所有 `Gather`/向量目标缓冲按 **`A64(x)`** 补齐（≥64 float 的整数倍），`W1/W2/W3` 尺寸从 `n` 改为 `A64(n)`；UB 预算表相应 +168 float（n=200 仍余 288 float） | issue #229 §2 |
| **E3** | 增加 **16 对抽样正交性探针**（跑完 λ/V 后，抽 16 对列算 \|vᵢᵀvⱼ\|，阈值 1e-4），代价 ~32 条向量指令；若超阈值则对**检测出的聚类列做一次改进 Gram-Schmidt** | 官方 `PassesOrthogonalityProbe` + `OrthonormalizeEigenvalueClusters` |
| **E4** | 聚类检测：遍历相邻 λ 求最小间隙，若 `λᵢ₊₁-λᵢ < 10·ε·‖A‖` 则把这几列标记为聚类并强制再正交化（不改 λ，只改 V） | 同上 |
| **E5** | 反迭代位移偏置从 `1e-5(1+\|λ\|)` 提高到 **`1e-4(1+\|λ\|)`**（配合 E4，宁可牺牲一点收敛速度换取正交性），迭代轮数 2→2（不变） | Working Note 163 的教训：聚类处"σ 太靠近"会退化成同向量 |

---

## 5. 待续搜索项（下一轮）

1. `cann-ops-competitions` / `cann-competition` 仓库里 **`eigh` 判题族的真实生成参数**
   （`random/cluster/tight/laplacian/scaled`），决定 E4 的聚类阈值该取多少。
2. ops-solver 里 `sorgqr`/`sormqr` 的 **arch35 kernel** 源码：窄 GEMM 的"确定性分 K"具体怎么切，
   直接决定 Phase B（n=256）的 tiling。
3. ~~`Gather` 的写粒度~~ → **已解决**，见 §6.1：官方文档明确 A2 上每次迭代 8 个 DataBlock = 256B。
4. 910B 上 `Mmad`/cube 与 AIV 混用（MIX 任务）的实测开销，判断 Phase B 要不要上 cube。

---

## 6. 发现：Ascend C 官方 API 文档站可直读（`asc.gitcode.com`）——本轮第二高价值来源

**这是一手权威文档，而且能逐页 fetch**（由 `cann/asc-devkit` master 自动编译，
"版本 master 提交 d5b54b82acc5 构建于 2026/11/02 22:26:26"）。所有"本地实测反推语义"的结论
都可以在这里找到官方口径。路径规律：

```
https://asc.gitcode.com/api/SIMD-API/basic_api/<分类>/<子分类>/<接口名>.html
https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/memory_vector_compute.html   ← 向量分类索引
https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html
```
（对应的 md 源在 `gitcode.com/cann/asc-devkit/blob/master/docs/zh/api/SIMD-API/...`）

### 6.1 `Gather`（A2 支持 fp32）——**E2 得到官方确认**

来源：[Gather 文档](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html)

| 事实 | 原文/含义 | 对我们的影响 |
|---|---|---|
| **写粒度 256 B** | "针对 Atlas A2 系列产品，**每次迭代完成 8 个 DataBlock 的数据收集**"（8×32B=256B） | **E2 成立**：Gather 目标缓冲必须 ≥ `A64(count)` float，`W1/W2/W3` 统一按 `A64(n)` 分配 |
| 三处 32B 对齐 | `dst`、`src`、`srcOffset` 起始地址均需 32B 对齐 | 与已知铁律一致 |
| 偏移单位 | `srcOffset` 相对 `srcBaseOffset`，**单位字节**；`srcBaseOffset` 也按字节且须元素位宽对齐 | 算偏移时别把"元素数"当字节 |
| 不得重叠 | `dst` 与 `src` **不能是同一块内存** | 就地取列/重排必须换缓冲 |
| 0 值是 NOP | `count`/`repeatTime` 为 0 时不执行（A2 系列） | 边界分支可以安全落空 |
| 产品支持 | 950PR/DT ✓ A3 ✓ **A2 ✓** 推理 Vector Core ✗ 训练系列 ✗ | 910B 可用 |
| 语义 | `dst[i] = src[(srcBaseOffset + srcOffset[i]) / sizeof(T)]` | 与本地 `Gather(dst,src,off,base,count)` 一致 |

### 6.2 `SyncAll` 三参软件版——**定义了 n=256 设计的同步形态与硬约束**

来源：[SyncAll 文档](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html)

```cpp
template <bool isAIVOnly = true>
__aicore__ inline void SyncAll(const GlobalTensor<int32_t>& gmWorkspace,
                               const LocalTensor<int32_t>&   ubWorkspace,
                               const int32_t usedCores = 0);
```

- **软同步语义**：每个 AIV 向 GM 对应位置写 1 → 每个 AIV 轮询**所有 AIV** 的位置直到全为 1。
- **`gmWorkspace` 与 `ubWorkspace` 均需 ≥ `GetBlockNum()*32` 字节**（不是"几个 flag"！），
  且 GM 区**必须初始化为 0**。→ 忘了清零会造成**假同步 / 偶发算错**（最难查的一类 bug）。
- `usedCores` 不能超过 `GetBlockNum()*GetTaskRatio()`；不传 = 全核。**子集只能按 blockIdx 前缀指定**
  ⇒ **"把 40 核分成 4 组、每组 8 核各自同步"是做不到的**，只能全核参与（或自己写 GM 轮询）。
- **硬同步**在"纯 Vector 算子"下需要 `__mix__(0,1)` 声明（否则硬件不开调度模块），
  且本地实测 23~33 µs/次 ⇒ 32 次就是 0.7~1.0 ms，**在 n=256 的 2 ms 预算里直接判死**。
- 官方还建议 `SetScheduleMode(1)`（batchmode）让核同时被调度到位。

### 6.3 由 §6 直接产生的设计修正（已写入 `EIGH_N256_DESIGN.md`）

| 修正 | 原因 |
|---|---|
| **放弃"4 组 × 10 核并行解 4 个矩阵"，改为"4 个矩阵串行、每个矩阵用满 40 核（每核 7 列）"** | 软件 `SyncAll` 不能按任意子集分组；串行方案还多榨出 8 个核（40 核 × 7 列 = 280 槽 ≥ 256） |
| 屏障从"每矩阵 8 次"变为"**每矩阵 8 次 × 4 = 32 次全核软同步**" | 同上；代价 32~96 µs，仍可接受 |
| 显式要求 host 侧 `aclrtMemset` 清零 `gmWorkspace` | 官方硬约束，漏了会假同步 |
| `SLICE` 每核只有 7 列（补齐 8 槽），UB 预算降到 ~20 000 float | 列数不必是 8 的倍数 —— 对齐约束作用在**每列缓冲基址**（`c*256` float）上 |

---

*来源清单*
- [ops-solver 仓库](https://gitcode.com/cann/ops-solver) / [issue #229](https://gitcode.com/cann/ops-solver/issues/229)
- `docs/zh/ascendc_ub_primitive_alignment_arch35.md`（raw 路径已可读）
- `src/cheevj/cheevj_host.cpp`、`test/cheevj/data/gen_data.py`、`docs/api_list.md`、`docs/zh/{xlarft,sormqr}.md`
- [LAPACK WN163: How the MRRR Algorithm Can Fail on Tight Eigenvalue Clusters](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/6206.html)
- **[Ascend C API 文档站 `asc.gitcode.com`](https://asc.gitcode.com/api/SIMD-API/basic_api/basic_api.html)
  （Gather / SyncAll / 向量分类索引，均为 `cann/asc-devkit` master 自动编译）**
