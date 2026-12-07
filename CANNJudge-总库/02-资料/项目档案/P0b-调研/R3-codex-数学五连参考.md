# P0b 调研 · R3 · 数学五算子算法实现级参考

> 调研日期：2026-10-08；目标：CANN 9.0.0 / Ascend 910B / Ascend C；参赛算子 eigh、det、pinv、lstsq、solve。优先选择官方文档、公开源码和面向加速器的工程实现。源码链接以公开主分支为准，阅读时应同时看调用者、被调子程序及工作区说明。

## 1. eigh：实对称特征值分解

| 名称与链接 | 内容与可借鉴点 | 可信度 |
|---|---|---|
| LAPACK `SSYEV` / `SSYTRD` / `SSTEQR`：[`ssyev.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/ssyev.f)、[`ssytrd.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/ssytrd.f)、[`ssteqr.f`](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/ssteqr.f) | 标准 Householder 路线。`SSYEV` 先用 `SSYTRD` 将 A 化为三对角 T（`A=Q T Qᵀ`）；只求值时走 `SSTERF`，求向量时走 `SSTEQR`，再把三对角特征向量回乘 Householder Q。`SSYTRD` 含分块反射子更新；`SSTEQR` 对 T 作隐式 QL/QR，旋转同时作用于特征向量。可作为清晰的分阶段正确性基线及误差比较对象。 | 【官方实现】Reference LAPACK |
| Eigen `SelfAdjointEigenSolver`：[solver](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/Eigenvalues/SelfAdjointEigenSolver.h)、[三对角化实现目录](https://github.com/eigenteam/eigen-git-mirror/tree/master/Eigen/src/Eigenvalues) | CPU 向量化模板库；实现同样将对称矩阵规约为三对角，再对三对角问题迭代并回变换特征向量。适合作为较易阅读的 C++ 算法对照、输入三角区约定和输出排序语义参照；其 CPU cache/SIMD 调度不能直接当作 NPU kernel 设计。 | 【知名开源】Eigen |
| NVIDIA cuSOLVER `syevj` / `syevjBatched` / `syevd`：[cuSOLVER 文档](https://docs.nvidia.com/cuda/cusolver/index.html)、[官方 syevj 示例](https://github.com/NVIDIA/CUDALibrarySamples/tree/master/cuSOLVER/syevj) | `syevj` 是 Jacobi 迭代；batched 版本针对同阶小矩阵、连续 batch 输入。文档公开 tolerance、sweep 上限、排序与逐矩阵 `info` 等控制。`syevd` 是 divide-and-conquer 路线，可参照大矩阵分治/工作区取舍。对于 n≤512、batch≤64，应优先研究 batched Jacobi，不应把单个大矩阵的分治 GPU 路线照搬成首版。 | 【官方文档/样例】NVIDIA |
| MAGMA 对称/Hermitian EVD：[`dsyevd_gpu.cpp`](https://github.com/icl-utk-edu/magma/blob/master/src/dsyevd_gpu.cpp)、[`zheevdx_2stage.cpp`](https://github.com/icl-utk-edu/magma/blob/master/src/zheevdx_2stage.cpp)、[项目主页](https://icl.utk.edu/magma/) | GPU/异构数值库；可看 GPU 与 CPU 工作分工、设备工作区、特征值范围选择及 two-stage 三对角化如何降低全矩阵规约的通信量。源码含不同精度/域的对应版本；此处列出的例子并非与本题 float32 完全同型。 | 【知名开源】MAGMA |

### LAPACK 隐式 QL/QR 分步

1. `SSYTRD` 用 Householder 反射子把实对称稠密矩阵变成对称三对角矩阵 T；分块路径以 panel 形成反射子，再用矩阵乘型更新推进，未分块路径用于尾部/小规模处理。
2. `SSTEQR` 逐段处理 T 的对角 `d` 与次对角 `e`，根据小次对角元素做 deflation，把矩阵切成互不相关的小子问题；每个子问题按端点大小选择隐式 QL 或 QR 方向，用 shift 和 Givens 旋转迭代。若求特征向量，旋转同步累积到 Z。
3. `SSTEQR` 文档给出总迭代上限 `30*N` 与 `INFO` 失败语义；具体退出以实现的浮点阈值测试为准。移植时不要只看 sweep 数：将 `e_i` 相对相邻对角规模和机器精度的 deflation 条件作为收敛控制，另设上限并回报未收敛状态。

### eigh 工程观察

- **并行 Jacobi**：每轮用 round-robin/cyclic 配对，使一轮内每个 index 最多出现一次，旋转对可并行；逐轮覆盖全部配对。用稳定的 `hypot`/`lartg` 型 2×2 旋转公式、微小非对角元保护、相对 Frobenius 残差 `||offdiag(A)||F ≤ τ||A||F`，而不是固定轮数直接宣称收敛。每个矩阵独立状态（残差、迭代数、info），收敛矩阵用 mask 跳过。
- **分块与 batch**：910B 上将不同矩阵映射到不同核/核组，矩阵内配对或块对映射为向量工作；批量不满时应合并小矩阵工作量但保留每矩阵收敛状态。块 Jacobi 可把块间更新写成小型矩阵问题和矩阵乘，但同步/搬运成本高，作为性能二阶段。此前 R2 对 `rocSOLVER syevj` 的多 kernel 块 Jacobi、MAGMA `gesvj_batched` 的收敛 mask/分批参数及 cuSOLVER 的 batch 语义已有源码级梳理，可结合阅读：[R2 报告](R2-fleet-eigh算法实现.md)。
- **精度**：每次旋转同步更新 A 的两行/列及特征向量 Q；避免只更新一侧导致对称性破坏。对角线与向量归一化、残差检查应使用 float 累加；终止阈值应严于赛题容差留足余量。特征值排序必须同步置换 Q 的列。Householder+QL/QR 的规约/回代带较长依赖链和全矩阵读写，在小矩阵 batch 上通常不如 Jacobi 易并行；divide-and-conquer 具有较大工作区和递归/合并开销，也不应视为小批量默认选择。

## 2. det：LU 行列式

| 名称与链接 | 内容与可借鉴点 | 可信度 |
|---|---|---|
| LAPACK `SGETRF`：[源码](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/sgetrf.f) | 部分主元 LU：逐列/面板取最大绝对值主元，交换行，形成 L/U；分块实现以 panel LU、行交换、三角求解和 trailing-matrix 更新构成，后两步可调用 Level-3 BLAS。`IPIV` 与 `INFO` 给出行置换和零主元状态。 | 【官方实现】Reference LAPACK |
| Eigen `PartialPivLU`：[源码](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/LU/PartialPivLU.h) | 部分主元 LU，适合查看置换矩阵、L/U 暂存和 factorization/solve 的对象接口；文档定位为方阵分解，不是秩揭示分解。 | 【知名开源】Eigen |
| NVIDIA cuBLAS batched LU：[文档](https://docs.nvidia.com/cuda/cublas/index.html) | `getrfBatched` / `getrsBatched` 面向同阶小矩阵 batch，矩阵指针数组、逐矩阵 pivot/info 与批量 launch 可对照实现；配合 cuSOLVER 非批量分解 API 查看大矩阵路径。 | 【官方文档】NVIDIA |

**实现提示**：若 `P A=L U`，则 `det(A)=(-1)^s ∏Uᵢᵢ`，s 为有效行交换次数的奇偶性。对角乘积可能上溢/下溢，若题目要求完整数值范围可用 mantissa/exponent 分段累乘；判定奇异应依题目约定，不能任意把“小主元”视作精确零。小矩阵 batch 可一核一矩阵或多矩阵/核；块内 pivot 需要 reduction 找绝对值最大值、行交换后继续，分块 GEMM 型 trailing update 只有矩阵足够大才值得。

## 3. pinv：截断 SVD 伪逆

| 名称与链接 | 内容与可借鉴点 | 可信度 |
|---|---|---|
| LAPACK `SGESDD` / `SGESVD`：[gesdd](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/sgesdd.f)、[gesvd](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/sgesvd.f) | 两者先经 Householder 双对角化，再分别用 divide-and-conquer（`GESDD`）或 QR 迭代类路径（`GESVD`）求奇异值/向量；按 tall/wide、是否需要左右奇异向量选择转置/工作区路径。对照经济型 U/V 与 workspace query 很有价值。 | 【官方实现】Reference LAPACK |
| Eigen `BDCSVD` / `JacobiSVD`：[BDCSVD](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/SVD/BDCSVD.h)、[JacobiSVD](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/SVD/JacobiSVD.h) | `BDCSVD` 用于较大矩阵的双对角分治，内部小问题可走 Jacobi 路径；`JacobiSVD` 面向小/中尺寸并以精度和稳健性为重点。可借其按规模分路、只计算所需 U/V 部分的设计；切换阈值是库实现细节，不是普适常数。 | 【知名开源】Eigen |
| NVIDIA cuSOLVER Jacobi SVD：[cuSOLVER 文档](https://docs.nvidia.com/cuda/cusolver/index.html) | `gesvdj` / `gesvdjBatched` 的 Jacobi SVD 与小矩阵 batch API，提供 tolerance、迭代上限和 info。适合作为 NPU 上将 SVD 工作按矩阵批处理、保留逐样本收敛诊断的参考；伪逆截断仍需在 SVD 后单独实现。 | 【官方文档】NVIDIA |

**截断语义**：由 `A=UΣVᵀ` 得 `A⁺=VΣ⁺Uᵀ`，仅当 `σᵢ > rcond·σmax` 时令 `Σ⁺ᵢᵢ=1/σᵢ`，其余置零。常见默认阈值为 `max(m,n)·ε·σmax`，但应以本题 JSON/判分约定中的 `rcond` 为准。先用 `σmax` 归一化或防护倒数，避免微小奇异值倒数溢出；重构伪逆宜分块 GEMM 累加，避免构造完整对角矩阵。float32 的阈值与残差累加精度应分开设计。

## 4. lstsq：最小二乘

| 名称与链接 | 内容与可借鉴点 | 可信度 |
|---|---|---|
| LAPACK `SGELS` / `SGELSY`：[gels](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/sgels.f)、[gelsy](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/sgelsy.f) | `GELS` 对 m≥n 用 QR、m<n 用 LQ，变换 RHS 后解三角系统；它假设矩阵满秩。秩可能亏缺时看 `GELSY` 的列主元 QR/完全正交分解与 rank 判定；切勿把 `GELS` 当 rank-revealing 算法。 | 【官方实现】Reference LAPACK |
| Eigen `ColPivHouseholderQR`：[源码](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/QR/ColPivHouseholderQR.h)、[Householder QR](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/QR/HouseholderQR.h) | 列主元 QR 给出 rank estimate 与置换，Householder 反射子紧凑存储于矩阵下三角/系数；可参照 reflector apply 和按列范数 pivot 的更新方式，区分满秩解与秩亏处理。 | 【知名开源】Eigen |
| NVIDIA cuSOLVER QR building blocks：[文档](https://docs.nvidia.com/cuda/cusolver/index.html) | `geqrf` 生成 Householder QR，`ormqr` 将 Qᵀ 作用到 RHS，再用三角求解得到 x；这是一条可组合的 accelerator QR 最小二乘链路，不等于 cuSOLVER 提供所有 rank-deficient `gelsy` 语义。 | 【官方文档】NVIDIA |

**实现提示**：对 m≥n，先 `Qᵀb`，再解 `R x = (Qᵀb)[:n]`；残差范数来自尾部行。多 RHS 应共用 QR 并把 RHS 当作窄矩阵批量更新。Householder reflector 更新可按 UB tile 搬入后做矩阵向量/矩阵矩阵运算；按列 pivot 的范数重算较贵，可用稳定的范数递推并周期性精确重算。若赛题含秩亏输入，优先明确 rank threshold 和输出最小范数/基本解定义，必要时 SVD 而非裸 `GELS`。

## 5. solve：线性求解

| 名称与链接 | 内容与可借鉴点 | 可信度 |
|---|---|---|
| LAPACK `SGETRF` / `SGETRS`：[getrf](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/sgetrf.f)、[getrs](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/sgetrs.f) | 标准方阵 LU solve：GETRF 保存 L/U、pivot、info；GETRS 先按 pivot 对 RHS 置换，再做前代和回代。多个 RHS 或重复求解同一 A 时只分解一次、复用因子。 | 【官方实现】Reference LAPACK |
| Eigen `PartialPivLU` / `ColPivHouseholderQR`：[LU](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/LU/PartialPivLU.h)、[QR](https://github.com/eigenteam/eigen-git-mirror/blob/master/Eigen/src/QR/ColPivHouseholderQR.h) | LU 适用于方阵常规求解；列主元 QR 可处理矩形/更弱秩条件并暴露 rank estimate。可借鉴“分解对象复用”和因子化/solve 分开的生命周期。 | 【知名开源】Eigen |
| NVIDIA cuSOLVER / cuBLAS：[cuSOLVER 文档](https://docs.nvidia.com/cuda/cusolver/index.html)、[cuBLAS 文档](https://docs.nvidia.com/cuda/cublas/index.html) | 单矩阵 LU 可用 `getrf` + `getrs`；小矩阵 batch 可看 cuBLAS batched LU。QR 可用 `geqrf` + `ormqr` + 三角求解。每个调用均需消费 `info`，检查 workspace/leading dimension 与 pivot 语义。 | 【官方文档】NVIDIA |
| MAGMA batched LU：[`zgetrf_batched.cpp`](https://github.com/icl-utk-edu/magma/blob/master/src/zgetrf_batched.cpp)、[`zgetrs_batched.cpp`](https://github.com/icl-utk-edu/magma/blob/master/src/zgetrs_batched.cpp) | 可读的 GPU 批量 LU 与求解驱动，能参考 batch 分片、指针数组、逐矩阵状态及 host/device 调度。示例为 complex double，借鉴控制流与内存组织，不应直接移植其复数算术。 | 【知名开源】MAGMA |

**实现提示**：solve 应把分解和 RHS solve 分开；同一 A 多 RHS 时复用 LU，避免重复 O(n³) 工作。每个 RHS tile 共享因子，三角前/回代的依赖按行推进，行内/多 RHS 向量化。对 batch 小矩阵，让不同矩阵并行比单矩阵内大量线程更自然；矩阵变大后再采用分块 LU、panel pivot 和矩阵乘更新。若条件数风险或题目要求更严格残差，可额外做一次残差 `r=b-Ax` 与迭代精化，但先确认赛题输出/时间预算。

## 综述：对 Ascend C 实现的映射建议

| 算子/路线 | 适合 UB 分块与 SIMD 的部分 | 不适合直接照搬的部分 / 原因 |
|---|---|---|
| eigh：Jacobi | 一个矩阵或一个块组在 UB 常驻；轮转配对表静态化；一轮内不相交旋转并行；批次映射多核；残差与已收敛矩阵用 mask；排序用向量化 reduce/置换。 | 全局逐旋转同步和反复整矩阵读写会放大带宽成本；必须先设计轮次/块内融合。 Householder→QL/QR 的串行 bulge/迭代链难以充分填满小 batch NPU。 |
| det / solve：LU | 小矩阵 batch 分核；pivot 搜索用向量化 max+index reduce；行交换与 RHS 更新在 UB tile 内融合；中大矩阵用分块 trailing update 映射 Cube/矩阵乘。 | 标量逐列消元导致低并行度；pivot 跨 UB/GM 的同步和行交换成本不能忽略。过大的分块/矩阵乘 tile 可能引入过多临时存储。 |
| pinv：SVD | batch 小矩阵走 Jacobi；只需要必要的 U/V；按阈值在向量域过滤奇异值，分块计算 `VΣ⁺Uᵀ`。 | LAPACK `GESDD` 递归分治及其复杂 workspace 不适合直接搬成 Ascend C kernel；双对角 QR 的顺序依赖也不利于小矩阵并行。需先验证 pinv 对误差和耗时的实际约束。 |
| lstsq：QR | Householder 更新按行块/列块搬到 UB，多个 RHS 合并为矩阵操作；批量独立问题映射多核；列范数更新使用向量归约。 | rank-revealing pivot 需要全列范数/动态列交换，控制流比无 pivot QR 复杂；`GELS` 满秩假设不可忽视。 |

**建议顺序**：先读取题目 JSON 确定 dtype、维数、batch、rank-deficient 行为、阈值和误差定义；实现统一的 per-matrix status/workspace 管理。首版以 batch 级并行和 UB 内小矩阵路径保正确性；再按热点引入 LU/QR 分块矩阵更新及 eigh 块 Jacobi。测试不仅比最终输出，还应记录每矩阵收敛/奇异状态、相对残差、正交性、置换与边界维数。LAPACK/Eigen 用作数值基线，CUDA/MAGMA 只借算法组织与加速器调度，不把其 CUDA/HIP API 或硬件常量照搬到 Ascend C。

## 参考可信度说明

- 【官方实现/文档】：LAPACK、NVIDIA cuSOLVER/cuBLAS 的官方项目源码或厂商 API 文档，适合核对语义、参数、info 和工作区；GPU 文档通常不公开 kernel 内部细节。
- 【知名开源】：Eigen、MAGMA 的可读实现，适合学习分解结构、批处理及异构调度；需留意所链接例程的数据类型和目标规模。
- R2 eigh 报告额外核验了 rocSOLVER 的两侧 Jacobi 源码及 MAGMA batched Jacobi 技巧，作为本报告的 eigh 工程补充；本报告没有将其误当作 cuSOLVER 内部实现。
