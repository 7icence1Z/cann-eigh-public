# P0a 调研 · 02 · eigh 技术路线

> 来源：P0a 调研 subagent（2026-10-08 晚）· 主攻题 eigh（实对称谱分解）
> 全站 40 队尝试仅 5 队 Pass——难点=正确性；本文为"正确性优先"路线的技术侦察

---

## 一、题面验收约束清单（源自 prob_6ab0ff0ab0477ec41e34ea53.json，10-08 快照）

**基本规格（原文）**
- "本算子接收（一批）实对称方阵 `A`，输出非降序排列的特征值与正交特征向量矩阵。"
- 输入输出：`A` 形状 `[*, n, n]` float32；`eigenvalues` `[*, n]` float32 非降序；`eigenvectors` `[*, n, n]` float32，"特征向量按列存放"
- 属性：`UPLO` = `'L'`/`'U'`，默认 `'L'`，"使用下三角（'L'）或上三角（'U'）参与计算"

**UPLO 补全规则（原文）**
- "A_eff = tril(A) + tril(A, −1)ᵀ （UPLO = 'L'，由下三角补全）"
- "A_eff = triu(A) + triu(A, 1)ᵀ （UPLO = 'U'，由上三角补全）"
- "`A` 的对称性不做检查：未被 `UPLO` 选中的三角可以是任意值，分解与重构针对的是由选中三角补全得到的 `A_eff`。"（另一三角可含垃圾大数，**不得读取/平均化它**）

**排序与谱结构（原文）**
- "λ₁ ≤ λ₂ ≤ … ≤ λ_n（非降序）"
- "维度约束：n ∈ [1, 512]，batch 维大小 ∈ [1, 64]。输入数据保证 `A_eff` 的特征值互不相同（最小间隔 ≥ 1e-4·‖A_eff‖₂），以免特征向量在重根附近不连续。"（无需处理重根退化；但 1e-4 量级间隔在 float32 下仍需小心）

**精度/判分判据（原文）**
- "特征值逐元素满足 atol ≤ 1e-4、rtol ≤ 1e-4。特征向量存在列整体变号的自由度，故不以逐元素比较考核，改为校验正交性 `‖QᵀQ − I‖_F ≤ 1e-4` 与重构误差 `‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F`。"
- 示例：`A=[[2,1],[1,2]]` → λ=[1,3]，Q 按列；"把上三角换成任意大数，UPLO='L' 下结果不变"

**禁止事项（原文）**
- "**禁止事项**：禁止调用完整的对称特征分解实现、CPU回退、只输出部分特征对。"
- 目标："在保证正确性的前提下，充分发挥系统的计算能力和数据搬运能力，优化算子效率。"

**提交元数据**：cann_version 9.0.0、iterations 5、12 个 testcase、ranking_submission_mode=latest

---

## 二、算法路线对比（Jacobi vs Householder 三对角 + 隐式 QL/QR）

### (a) Jacobi 旋转法
- **数值特性**：每步都是精确正交相似变换，正交性保持有强定理保证；收敛判据简单（非对角范数阈值）。cuSOLVER 的 Jacobi 实现直接暴露精度/收敛控制（`cusolverDnXsyevjSetTolerance/SetMaxSweeps/GetResidual/GetSweeps`）→ 工业界视其为"可自证精度"的求解器。https://docs.nvidia.com/cuda/cusolver/index.html#cu_solver_dn_xsyevj_set_tolerance
- **复杂度**：每 sweep O(n³)，单精度经验 ~6–10 sweeps 收敛；n=512、batch=64 总量约数百 GFLOP 级（对 910B 不大）
- **并行友好度**：极高——(i,j) 旋转对天然可分组并行；适合向量化 + batch 维并行
- **文献/实现**：Brent & Luk (1985) SIAM（cuSOLVER syevj 理论基础，https://doi.org/10.1137/0906007 ）；arXiv:2211.03339（Jacobi 舍入误差分析 + CPU/GPU 实验）；arXiv:1008.1371（GPU one-sided Jacobi HSVD）；MAGMA 2.10.0 新增 `magma_?gesvj_batched`（Jacobi 批量 SVD）
- **注意**：每对 (i,j) 更新需访问第 i/j 行+列（跨整个矩阵），"小 UB、分块驻留"的 NPU 上内存局部性差，是主要工程难点

### (b) Householder 三对角化 + 隐式 QL/QR
- **权威定义**（LAPACK dsteqr.f 原文）："DSTEQR computes all eigenvalues and, optionally, eigenvectors of a symmetric tridiagonal matrix using the implicit QL or QR method." 迭代上限 30·N，输出 D 升序。源码：https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dsteqr.f
- **完整链路**：sytrd（Householder 约化）→ dsteqr（QL/QR）→ ormtr/orgtr（累积 Q）
- **数值特性**：理论更快（~4/3·n³ + O(n²)·迭代），但正交性依赖 deflation/位移细节；**float32 下正交性误差容易逼近 1e-4 门槛**（Q 累积 n 次反射）——与本题"以 ‖QᵀQ−I‖_F 考核"的判分相性较差
- **并行友好度**：三对角化可块化成 BLAS-3；但 QL/QR 迭代本身是细粒度串行（bulge chasing），SIMT/SIMD 上实现和调优成本高——这是 cuSOLVER/MAGMA 采用"批量小矩阵用 Jacobi、大矩阵用三对角族"混合策略的原因
- 附加：cuSOLVER 有 `syevjBatched`（批量小矩阵、默认排序）正对本题 batch≤64 形态

---

## 三、昇腾生态中的矩阵分解类算子（公开可查）

**结论：有大量 BLAS 级公开实现与任务，但未发现 eigh/对称特征分解的公开 Ascend C 实现或样例。**

1. CANN 开源组织（GitCode https://gitcode.com/cann ，84 项目）：ops-nn / ops-math / ops-transformer / ops-cv / ops-sparse / ops-fft / sip / catlass / atvoss。`ops-math` 无矩阵分解算子
2. **asnumpy**（哈工大 AISS × 华为，"昇腾原生 NumPy"）：https://gitcode.com/cann/asnumpy —— linalg 模块只有 det/inv/norm/qr/slogdet；且 `Linalg_Qr` 直接调 `aclnnLinalgQr`（csrc/linalg/decompositions.cpp），**是 CANN 内置算子的薄封装** → 证明存在 `aclnnLinalg*` 类现成算子，但无公开自研 kernel 可抄；也提示"禁止调用完整实现"针对的正是这类 `/aclnn` 接口
3. cann-ops-competitions：含《【CANN社区任务】aclblasCsyr2算子设计文档.md》（对称秩-2 更新）可参考设计模板
4. **aclblas 社区任务清单**：`04_tasks/01_community-task-2026/tasklist` 下大量 aclblas 系列（CtrsmBatched、Csyr2、Sspr2、CgemmBatched、Chemm/Cher2k、Crotg…），任务=团队交付 Ascend C 实现，交付物含 `docs/design.md、op_api/、op_host/、op_kernel/、tests/、examples/` —— **覆盖 BLAS-1/2/3 级对称/三角/带状，未见 potrf/getrf/syev 等分解类**
5. 历年比赛样例（Ascend C 工程范式）：cann-ops-ladder-2026 七月赛等（causal_conv1d_update、confusion_matrix 等，含完整 op_host/op_kernel 提交）
6. cann-samples：以 add/matmul/attention/softmax 为主，**无矩阵分解样例**；环境基线 CANN 9.0.0/9.1.0、`NPU_ARCH=dav-2201`
7. Ascend C 教程与硬件架构：cann-learning-hub（含 NPU 原理/达芬奇架构 notebook）
8. **未证实**：elec-ops-simulation 在 gitcode.com/cann 未见公开（401，可能私有/更名）；CANN 是否内置 `aclnnLinalgEigh` 未获公开确认

---

## 四、综合建议（正确性优先路线）

**首版算法选型：Jacobi 旋转法（two-sided，作用于补全后的 A_eff，维护 V=Q 的旋转累积）**

理由（与 910B 特性结合）：
1. **判分是正交性+重构误差，Jacobi 恰好最稳**：每个旋转是精确正交变换，`‖QᵀQ−I‖_F` 漂移 O(n·eps) 级；三对角化要累积 n 次 Householder 反射，float32 下正交性更易顶到 1e-4 门槛
2. **工程 bug 面最小**：无需隐式位移选择、deflation、bulge chasing、orgtr 回溯——4 周窗口 + 首次写 Ascend C 的最短路径（"做对就跑赢 89%"）
3. **并行映射天然友好**：(a) 核内 Vector 对一行做 SIMD rank-2 更新；(b) 核间按 batch（≤64）+ 矩阵分块并行；Q 累积与 A_eff 更新共用向量指令
4. **内存层次现实约束**：n=512 float32 矩阵 1 MB，超单核 UB（百 KB 级）→ 必须分块驻留或按行块切片；实现优先做"小 n 也正确、大 n 靠分块"两档 tiling
5. **风险与二阶段**：
   - Jacobi 代价=FLOPs 常数更大（6–10 sweeps × O(n³)）；冲性能时可考虑自研"Householder 三对角 + 隐式 QL（dsteqr 同款数学）"或 two-stage，但**不要在第一版做**
   - 收敛保护：非对角范数 + 最大非对角元双阈值控制 sweep 数；特征值排序用向量化 Sort/TopK 或双调排序，同步置换 Q 列
   - **合规红线**：全部数值步骤自研；不得调用任何 CANN 内置 `/aclnn` 分解类接口；不得 CPU 回退；最多借用 matmul 等最基础原语——赛后还有泛化性验收

**关键参考**：cuSOLVER syevj/syevd 章节、LAPACK dsteqr 源码、MAGMA 官网、arXiv:2211.03339、GitCode cann 组织（aclblas 社区任务与天梯赛提交 = Ascend C 工程范式）
