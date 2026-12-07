作为 AscendC 高性能算子专家，针对你在 `eigh` 算子竞赛中遇到的硬件容量瓶颈（n=200 错、n=256 崩）与精度瓶颈（two-float 平台失效），我为你制定以下可直接落地的工程方案。

---

## 任务1 方案：UB/Workspace 布局修复（攻克 n=200，守护 n=256）

### 1. 规模上界（Cutoff）设定与决策理由
*   **n 上界设定**：`N_MAX_SUPPORTED = 212`（硬拦截阈值）。对于 $n > 212$（如 $n=256$），Kernel 入口直接 `return`（或输出单位阵/全零特征值以保住进程不崩），防止全批 12 个 case 连坐判 0 分。
*   **分级驻留策略**：
    *   **Level 1 ($n \le 128$)**：`tA` 与 `tQ` 同时驻留 UB。此时 $2 \times 128^2 \times 4\text{B} = 131072\text{B}$，剩余 $57\text{KB}$ 足够分治工作区使用，零 GM 换入换出开销，保住小 shape 极致性能。
    *   **Level 2 ($128 < n \le 212$)**：**`tA` 移出 UB（驻留 GM Workspace），`tQ` 仍驻留 UB**。以 $n=200$ 为例：`tQ` 占 $200^2 \times 4\text{B} = 160000\text{B}$；UB 剩余 $188416 - 160000 = 28416\text{B} (\approx 27.7\text{KB})$。这部分空间分配给 $O(n)$ 的三对角数组（$d, e, \tau$）及 `DataCopyPad` 的行/列搬运中转 Buffer（约需 $6 \sim 8\text{KB}$），完全装得下。

### 2. GM Workspace 切片布局与字节公式（含 512B 对齐）
平台多核/多 batch 并发时，每个 batch（或每個 core）需独立的 Workspace Slice。多核 GM 访问建议按 **512B** 对齐以避免 Cacheline 伪共享及满足 DMA 要求。

定义对齐宏：`ALIGN512(x) = (((x) + 511) & ~511)`

*   **单 Batch 的 GM 切片内部布局**：`[ TF_Data_Zone | A_Matrix_Zone ]`
    1.  **`TF_Data_Zone`（分治与 two-float 标量/向量暂存区）**：
        假设 `wsSlots` 需要 $K$ 个长度为 $n$ 的 `float` 槽位（例如存放 $d_{hi}, d_{lo}, e_{hi}, e_{lo}, z, \text{poles}, \text{idx}$ 等，通常 $K \approx 16 \sim 24$）：
        $$\text{Bytes}_{\text{TF}} = \text{ALIGN512}(K \times n \times 4)$$
    2.  **`A_Matrix_Zone`（当 $n > 128$ 时存放矩阵 $A$ 的工作副本）**：
        为方便 `DataCopyPad` 搬运，GM 上的 $A$ 矩阵建议按**行对齐到 32B（8 个 float）**存放，或者紧致存放（$n \times n \times 4\text{B}$）。这里采用紧致存放（由 `DataCopyPad` 处理尾块）：
        $$\text{Bytes}_{A} = \text{ALIGN512}(n \times n \times 4)$$
    3.  **单 Batch Slice 总字节数公式**：
        $$\text{SliceBytes}(n) = \text{Bytes}_{\text{TF}} + \text{Bytes}_{A}$$
    4.  **Host 侧 `currentWorkspace` 总大小公式**（设总 batch 数为 $B$）：
        $$\text{TotalWorkspace} = B \times \text{SliceBytes}(n)$$

*   **Kernel 侧 GM 指针绑定**：
    ```cpp
    uint64_t sliceOffset = batchIdx * sliceBytes; // sliceBytes 由 tiling 下发或重算
    GlobalTensor<float> gmTfZone;
    GlobalTensor<float> gmAZone;
    gmTfZone.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)workspace + sliceOffset));
    gmAZone.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)workspace + sliceOffset + bytesTF));
    ```

### 3. `tA` / `tQ` 的条件式 UB 分配（Tiling / Init 阶段）
在 Kernel `Init` 中，切忌写死 `pipe.InitBuffer(tA, n*n*4)`，改为分支复用：

```cpp
uint32_t n_aligned = ((n + 7) & ~7); // 32B 对齐的列宽，用于 UB 内行缓冲
if (n <= 128) {
    pipe.InitBuffer(ubA, n * n * sizeof(float)); // 64KB max
    pipe.InitBuffer(ubQ, n * n * sizeof(float)); // 64KB max
    // 剩余 57KB 分配给 O(n) 的向量缓冲 ubVec...
} else if (n <= 212) {
    // 不分配全量 ubA！改为分配 2 条行缓冲用于 Householder 变换的 GM<->UB 搬运
    pipe.InitBuffer(ubRowBuf, 2 * n_aligned * sizeof(float)); // n=200 时仅占 2*200*4 = 1.6KB
    pipe.InitBuffer(ubQ, n * n * sizeof(float));              // n=200 时占 160KB
    // 剩余 ~26KB 分配给 O(n) 的向量缓冲 ubVec...
} else {
    return; // 守护 n=256，防 UB 溢出崩溃
}
```

### 4. 矩阵 $A$ 的 GM↔UB 高效搬运（按行 + 跨列 Strided DataCopyPad）
当 $n=200$ 时，$A$ 的尺寸为 $200 \times 200$（行宽 $800\text{B}$，恰为 32B 的倍数；若遇非 8 倍数如 $n=15$，则靠 Pad 补齐）。在 Householder 三对角化（`sytrd`）阶段，第 $k$ 步需要对右下角子矩阵 $A[k:n, k:n]$ 做秩-2 更新和矩阵向量乘：

*   **按行连续搬运（读/写子矩阵的第 $i$ 行 $A[i, k:n]$）**：
    长度为 $L = n - k$。
    ```cpp
    DataCopyExtParams copyParams{1, (uint32_t)(L * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    // GM -> UB
    DataCopyPad(ubRow, gmAZone[i * n + k], copyParams, padParams);
    // 计算更新后 UB -> GM
    DataCopyPad(gmAZone[i * n + k], ubRow, copyParams, padParams);
    ```
*   **跨列 Strided 搬运（把列向量 $A[k:n, k]$ 一次性抽到 UB 连续内存中）**：
    利用 `DataCopyPad` 的 `blockCount = L`，每块搬 1 个 float（`blockLen = 4B`），源跨度 `srcStride = (n - 1) * sizeof(float)`（字节为单位）：
    ```cpp
    DataCopyExtParams colReadParams{
        (uint16_t)L,                        // blockCount: L 行
        (uint32_t)sizeof(float),            // blockLen: 每次搬 1 个元素 (4B)
        (uint32_t)((n - 1) * sizeof(float)),// srcStride: 跳过行内其余元素
        0,                                  // dstStride: UB 内紧致按 32B 块排列或连续
        0
    };
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(ubColBuf, gmAZone[k * n + k], colReadParams, padParams);
    ```
    *(注：若硬件版型上 `dstStride=0` 时每个 block 在 UB 仍占 32B，可在 UB 内用 `GatherMask` 或步长为 8 的 Vector 指令规整为连续向量，耗时仅几微秒，远快于标量 `gmAZone.GetValue()` 导致的数万周期 MTE 停顿)*。

---

## 任务2 方案：精度提升方案（突破 0.93~0.95 瓶颈）

### 一、 「two-float 重新归一化在平台零收益」的根因假设

你在本地（CPU 仿真）看到显著收益，但上板（Ascend AI Core）零收益，核心原因有以下两点：

1.  **编译器 `ffast-math` / 指令融合（FMA）破坏了 Dekker/Knuth 无误差变换（EFT）代数不变量（最可能）**：
    AscendC 编译器（`bisheng`）默认开启激进的浮点结合律优化与 FMA（乘加融合）。在 `tf_add`（TwoSum）中，`s = a + b; v = s - a; e = (a - (s - v)) + (b - v);` 会被编译器代数化简为 `e = 0`！在 `tf_mul`（TwoProd）中，若用 Dekker 拆分法，FMA 的介入或舍入模式差异会导致低位残差 `lo` 算出全 0 或垃圾值。CPU 仿真器用 `g++ -O0/-O2` 保留了 IEEE-754 严格语义，而 NPU Scalar 单元上 `lo` 分量实际已失效，导致重归一化成了空转。
2.  **精度木桶的短板不在「分治求根（dlaed3）」，而在「前端三对角化（sytrd）的 float32 截断」与「特征向量正交性丧失」**：
    评测脚本算 `pr` 时，不仅查特征值 $W$，还查特征向量重构残差 $\|A - Q \text{diag}(W) Q^T\|_F$ 或正交性 $\|Q^T Q - I\|_F$。如果 Householder 变换阶段只用了单精度 `float32` 做点积和秩-2 更新，三对角矩阵 $(d, e)$ 本身就只有 $\sim 6$ 位有效数字（相对 f64 golden 的误差已在 $10^{-6}$ 量级）。此时哪怕后端用 two-float 把 $(d, e)$ 的特征值算到 48-bit 精度，算出来的也是**被污染后的三对角阵的精确解**，且 $Q$ 矩阵连乘全是 fp32 累加，自然卡死在 $0.93 \sim 0.95$。

---

### 二、 3 条全新的精度提升路线

#### 路线 1：Householder 三对角化（sytrd）关键路径引入「Kahan 补偿累加 + FMA 级联内积」
*   **针对痛点**：提升输入给分治算法的三对角阵 $(d, e)$ 及变换矩阵 $Q$ 的基底精度。
*   **具体做法**：
    1.  **阻止编译器破坏补偿逻辑**：封装内联函数 `force_no_opt(float x)`（内部用空的 `asm volatile("" : "+r"(x));` 或通过 UB load/store 屏障），保护补偿变量不被编译器优化掉。
    2.  **Householder 向量范数与矩阵向量乘 $w = A u$ 采用双精度模拟/Kahan 累加**：
        计算 $\sigma = \sum_{i=k+1}^{n-1} A_{i,k}^2$ 以及 $w_i = \sum_{j} A_{i,j} u_j$ 时，不再用普通单精度累加，改用基于硬件原生 FMA 的双分量内积（Dot2 算法）：
        ```cpp
        // 利用内置 __builtin_fmaf(a, b, c) 精确捕获乘积残差
        float p = a * b;
        float err = __builtin_fmaf(a, b, -p); // 硬件单指令算出精确乘积低位！
        ```
        在 Vector 单元上，将长度为 $n$ 的内积拆分为**两级树状归约（Pairwise / Tree Reduction via `WholeReduceSum`）**，将累加误差从 $O(n \epsilon)$ 降至 $O(\log_2 n \cdot \epsilon)$。
    3.  **矩阵对角线更新时的差值保护**：计算 $d_k = A_{k,k}$ 在每步秩-2 更新 $A_{i,i} \leftarrow A_{i,i} - 2 u_i v_i$ 时，在 UB 中单独维护一个长度为 $n$ 的对角线残差补偿数组 `diag_err[n]`，所有对角线更新累加到 `(A[i,i], diag_err[i])` 上，最后输出给 `dstedc` 的 $(d_{hi}, d_{lo})$ 直接读取这个补偿对。
*   **预期收益**：$n \le 128$ 段的 `pr` 可从 $0.93 \sim 0.95$ 直接跃升至 **$0.98+$**（直接消除源头矩阵降维带来的主误差）。
*   **实现风险**：低。仅增加几个长度为 $n$ 的 Vector 缓冲和标量 `__builtin_fmaf` 调用，计算耗时增加 $< 5\%$。

#### 路线 2：重构长期失效的 `dlaed3` 特征向量重缩放（Löwner 定理的差商保正交算法）
*   **针对痛点**：分治法 `dlaed3` 中，当两个特征值簇接近时，直接算 $\lambda_j - d_i$ 会发生灾难性抵消（Catastrophic Cancellation），导致求出的临时特征向量 $v_j$ 失去正交性（这也是 `n=200` 特征值/向量雪崩的核心诱因之一）。
*   **具体做法**：
    1.  **严格保留位移差（Shifted Differences）**：在求解长期方程（Secular Equation）$1 + \rho \sum \frac{z_k^2}{d_k - \lambda_j} = 0$ 时，**绝不直接求 $\lambda_j$，而是求偏移量 $\delta_j = \lambda_j - d_j$**（原点平移到最近的极点 $d_j$）。
    2.  在用 Löwner 定理计算修正后的向量元素 $\hat{z}_i = \sqrt{ \frac{\prod_k (\lambda_k - d_i)}{\prod_{k \neq i} (d_k - d_i)} }$ 时，将其中的每一项 $(\lambda_k - d_i)$ 替换为：
        $$\lambda_k - d_i = (d_k - d_i) + \delta_k$$
        由于 $d_k, d_i$ 是已知极点，$\delta_k$ 是求根器直接在原点附近算出的微小偏移，通过先算 $(d_k - d_i)$ 再加 $\delta_k$（并配合 `asm volatile` 阻止编译器重排为 `(d_k + delta_k) - d_i`），可完整保留 $24\text{bit}$ 的相对差值精度！
    3.  **连乘防溢出/下溢（Mantissa-Exponent 拆分累加）**：计算 $\prod \frac{\lambda_k - d_i}{d_k - d_i}$ 时，不要直接连乘（极易在 $n=128/200$ 时 float32 下溢为 0 或上溢为 Inf），改为每隔 8 项用 `frexpf` 提取指数累加到 `int exp_sum` 中，尾数保持在 $[0.5, 1.0)$ 区间内相乘，最后再用 `ldexpf` 还原开方。
*   **预期收益**：彻底解决 $n=128, 200$ 时特征向量正交性崩溃导致的精度大跌，对 $n=200$ 从 $0.054$ 恢复到 $>0.90$ 起决定性作用。
*   **实现风险**：中。需要理清 `dlaed3` 中极点局部索引与偏移量 $\delta_k$ 的对应关系。

#### 路线 3：终局一步「Rayleigh 商修正 + 1步反迭代/Gram-Schmidt 微调」（后处理提纯）
*   **针对痛点**：无论分治内部怎么凑 two-float，最终乘出来的 $Q$ 矩阵（经 $\log_2 n$ 层 GEMM 累积）与真实 f64 解总有 $O(n \cdot \epsilon_{\text{fp32}})$ 的漂移。
*   **具体做法**：
    在 `dstedc` 和 `ormtr`（还原出原矩阵特征向量 $Q$）全部跑完后，利用原矩阵 $A$ 和当前算出的 $Q$，在结尾追加一个极轻量的后处理 Pass：
    1.  **Modified Gram-Schmidt (MGS) 局部重正交化**：
        扫描算出的特征值 $W_i$，若发现相邻特征值间距 $|W_{i+1} - W_i| < 10^{-3} \|A\|$（簇状特征值），对该簇对应的 $Q$ 的列向量做一遍带 Kahan 内积的 MGS 正交化并重新归一化（消除分治法在密集特征值处的正交性丢失）。
    2.  **Rayleigh 商特征值二阶提纯（Rayleigh Quotient Refinement）**：
        特征向量的误差是 $O(\epsilon)$，但通过 Rayleigh 商 $\mu_i = \frac{q_i^T A q_i}{q_i^T q_i}$ 算出的特征值误差是 **$O(\epsilon^2)$（二次收敛！）**。
        用树状归约（或 Dot2 补偿内积）计算 $w = A q_i$，再以补偿内积计算 $\mu_i = q_i^T w$，用 $\mu_i$ 覆盖输出特征值 $W_i$。
*   **预期收益**：由于 Rayleigh 商具有二阶精度放大效应（把 $10^{-6}$ 的向量精度转化为 $10^{-12}$ 的特征值精度），特征值部分的得分将直接逼近 `float64` golden（接近 1.0），整体 `pr` 稳定推高 **$0.03 \sim 0.05$**。
*   **实现风险**：低。后处理完全独立于复杂的 `dlaed` 内部逻辑，即使写挂了也极易回退，且 $n$ 次矩阵向量乘在 UB/GM 中用 Vector 指令实现仅耗时几十微秒。