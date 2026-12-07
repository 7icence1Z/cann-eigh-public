# W571x — n=256 实对称特征分解：UB bank 冲突 ×「行向工作方向」可行性裁定

> 任务：`A = VΛVᵀ`（A 实对称，n=256，行主序），判据 `‖A−VΛVᵀ‖_F ≤ 1e-4‖A‖_F`、`‖VᵀV−I‖_F ≤ 1e-4`、`|Δλ| ≤ 1e-4+1e-4|λ|`。
> 路线：Householder 分块三对角化（blocked WY, b=32）→ 三对角求解 → 反变换 `V = Q·Z`。
> 目标硬件：Atlas A2 / 910B（`__NPU_ARCH__=2201`），CANN 9.0.0，40 AIV，64 fp32 lane/core，UB 可用 47104 float。
> 只做检索 / 数学推导 / 文档，**未修改、未编译、未上板任何 kernel 源码**。

**标注约定**
`【官方】`= asc.gitcode.com 文档或样例原文（附 URL）；`【文献】`= LAPACK/netlib 源码或经典教材；`【数值验证】`= 本机 numpy 复现并给出数字；`【自算】`= 由官方数据推算的算术；`【推断】`= 有依据但未实测；`【未证实】`= 必须实测。

---

## §0 结论摘要

1. **行向推理成立，且是 LAPACK 官方支持的等价布局——n=256 这份 kernel 不需要转置。** A=Aᵀ ⇒ 第 g 步反射子由 `min(行 g, 列 g)` 的后段唯一确定，"从行取"与"从列取"得到**逐位相同**的反射子，三对角 `d,e` 与全部特征值逐位相同【文献+数值验证：`|e_row−e_col|=0.0`、`|Δλ_rowcol|=0.0`、`min_j|v_row[j]·v_col[j]|=1.000`】。
2. **但「换工作方向」并不是 bank 冲突的银弹：官方给出的收益只有 2×（8 拍→4 拍），真正 8× 归零的官方先例是「调 UB 行距」（144→145 DataBlock，8 拍→1 拍）。** 两者是不同手段，别混为一谈【官方】。
3. **题面里的更新式 `W=VᵀA22; Y=TW; A22 −= VWᵀ+WVᵀ` 在数值上是错的**（相对误差 0.74–1.73，是 O(1) 量级错误，不是舍入）。WY 表示必须补二次项：取 `X=A22·V`、`C=Tᵀ(VᵀX)T`、`Ỹ=XT−½VC`，则 `A22 −= VỸᵀ+ỸVᵀ` 恰好 `= QᵀA22Q`（残差 4.7e-16）【数值验证】。
4. n=256 行主序的精确 bank 映射：行距 1024 B = 32 个 DataBlock ≡ 0 (mod 16) ⇒ 列向访问在一个 repeat 内 8 个 DataBlock **全落同一 bank group，8 拍**；行向 256 B 跨 8 个连续 DataBlock ⇒ **1 拍**。差 8×【自算，基于官方表 2 两条实证】。
5. **建议**：采行向重构 + UB 行距补 1 个 DataBlock（256→264 floats，即 33 units）双保险，**不转置**；转置仅作为三级兜底，因为 A2 上**没有 fp32 硬件转置通路**（`Transpose` 是 16×16/B16，Cube `ifTranspose` 仅 b16），代价 2–10 µs/次且要绕路（§5）。
6. **真正的瓶颈不在 bank 冲突，而在三对角化的 254 步串行全局投影**：每步都要一次全行（或全列）向量的跨核归约/交换，这是算法固有属性（LAPACK 的 `DLATRD` 每个反射子就是一次全长 `DSYMV`）。粗算 254×同步开销可能压过 5.5 µs 的算术下限（§2.5）。

---

## §1 UB bank 冲突机理与「工作方向」

### 1.1 官方 bank 组织（arch 2201）

- UB 总 192 KB = **48 个 bank**，每 bank 128 行 × 32 B（= 4 KB）；48 bank 组织为 **16 个 bank group，每组 3 个 bank**（bank15/31/47 同组）【官方，[避免 bank 冲突（2201）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)】。
- **「Vector 计算单元每拍（一个指令周期）能够从每个 bank group 中读取或写入一行数据」**；多个操作同时打在同一个 bank group 上必须排队【同上，原文】。
- 三类冲突：读写冲突（同 bank）、写写冲突（同 bank group）、读读冲突（同 bank group）。
- UB 容量与对齐：`ASC_UB_SIZE = 192*1024 - 256`，32 B 对齐；Vector 数据必须 32 B 对齐（[架构规格 2201](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)）。

**官方两条量化实证（本文后续所有 8 拍/4 拍结论的唯一依据）**【官方，同页 表 2 / 表 4】：

| 场景 | `blk_stride`（单位 DataBlock=32 B） | 官方结论 |
|---|---|---|
| 8 个 DataBlock 等间隔 | 16（= 512 B） | **8 个 DataBlock 均在一个 bank group ⇒ 8 拍** |
| 8 个 DataBlock 等间隔 | 8（= 256 B） | block0 与 block2 同组 ⇒ **4 拍** |
| 连续（stride 1） | 1 | 1 拍（无冲突） |

> 官方页面里「0x10000 在 bank16 上」是**假设**（原文用词"假设"），只能用来体会 group 概念，不能反推地址映射。
> **【推断】由上面两行反推的唯一自洽模型**：`bank_group = (addr / 32 B) mod 16`，即 **bank group 的周期是 16 × 32 B = 512 B**（stride 16 units ⇒ 步长 512 B ⇒ 0 mod 16 ⇒ 同组；stride 8 units ⇒ 步长 256 B ⇒ 差 8 ⇒ 两组 ⇒ 4 拍）。其余映射（如 3510 的 8 group/2 bank/512 行）见[概述页](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.html)。

### 1.2 n=256 fp32 行主序的精确映射

行距 = `n × 4 B = 1024 B = 32 个 DataBlock`。`32 mod 16 = 0` ⇒ **相邻两行的同一列偏移落在同一 bank group**。

| 访问模式 | 一个 repeat 覆盖的地址 | 8 个 DataBlock 的 bank group | 拍数 |
|---|---|---|---|
| **整行**（`A[i, j:j+64]`，256 B 连续） | 8 个**连续** DataBlock，占满 8 个不同 group | `g+0..g+7` | **1 拍** |
| **跨行同列**（8 行 × 8 列的 tile，`blk_stride = 1024/32 = 32`） | 8 个 DataBlock 首址相隔 1024 B | 全同组（`32 mod 16 = 0`） | **8 拍** |
| 列向但行距补 1 unit（1056 B，`blk_stride = 33`） | 8 个首址相隔 1056 B | `33 mod 16 = 1` ⇒ 8 个互不相同 | **1 拍** |

> **一个必须纠正的机理细节**：Vector 指令一个 repeat = 8 个 DataBlock = 8 × 32 B，**DataBlock 内部必须 32 B 连续**。所以"取一列 64 个元素"这种"每 1024 B 取 4 B"的访问**根本无法用一条向量指令表达**；列向操作只能以「8 行 × 8 列的 32 B tile」为单位表达（这就是 `blk_stride` 的真实语义）。因此"列向慢 8×"的正确表述是：
> **列向操作的向量粒度被迫从 `8 个连续 DataBlock（1 拍/64 元素）` 退化为 `8 个跨行 DataBlock（8 拍/64 元素）`，UB 侧有效带宽按 1/8 计。** 不是说 FMA 本身变慢，而是取值/回写这一步变慢。

### 1.3 官方对"改工作方向"到底承诺了什么（本题最关键的一条）

官方把消除 bank 冲突分为**两条路径**【官方，同页 §如何避免 bank 冲突】：

**(A) 优化计算逻辑 —— 改访问方向。** 原文场景：对 shape `(8,16,16)` 做 `(1,0,2)` transpose 得 `(16,8,16)`，
> "通过将计算逻辑由**"跳读，连续写"**修改为**"连续读，跳写"**可避免冲突问题。"

官方示例代码对比【原文逐字】：

```cpp
// 原始：跳读（srcBlkStride=16 → 8 拍），连续写（dstBlkStride=1）
uint64_t mask = 128; UnaryRepeatParams params;
params.dstBlkStride = 1;  params.srcBlkStride = 16;
for (uint32_t i = 0; i < 16; i++)
    AscendC::Adds(dstLocal[i * 128], srcLocal[i * 16], 0, mask, 1, params);

// 优化：连续读（srcBlkStride=1 → 1 拍），跳写（dstBlkStride=8 → 4 拍）
params.dstBlkStride = 8;  params.srcBlkStride = 1;
for (uint32_t i = 0; i < 8; i++)
    AscendC::Adds(dstLocal[i * 16], srcLocal[i * 256], 0, mask, 2, params);
```

**【自算】这条优化到底省了多少**：原实现 16 条指令 × 1 repeat × 8 拍 = 128 拍；优化后 8 条指令 × 2 repeat × max(读 1 拍, 写 4 拍) = 16 repeat × 4 拍 = **64 拍**。也就是说，**"连续读跳写"只把 8 拍降到 4 拍，是 2× 而不是 8×**——因为被交易掉的那一侧（写）仍然是 `blk_stride=8`（256 B，`8 mod 16 = 8` ⇒ 每 group 2 个 ⇒ 4 拍）。官方原文的措辞也很克制：只写"避免了**读读**冲突"。

**(B) 优化地址分配 —— 调 UB 行距。** 原文（ND→NZ 转换，`144×128` half tile）：
> "为 NZ 矩阵**多申请 256 字节（即多申请一行 UB 内存空间）**，`Copy` 时步长**由 144 改为 145** …… 避免 Copy 搬运时 8 个 Datablock 同时写一个 bank group，**单条 Copy 在一拍内完成**。"

**【自算】** `144 mod 16 = 0` ⇒ 8 拍；`145 mod 16 = 1` ⇒ 8 个互异 group ⇒ **1 拍，整整 8×**。这与 §1.2 中 `32 → 33` 的修正是**同一个机制**（本任务 `1024 B/32 B = 32 units`，`32 mod 16 = 0`，与官方 144 完全同构）。
样例：[`bank_conflict_nd2nz`](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz)、[`bank_conflict_ub`](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub)。资源冲突占比可用 msOpProf 采集【官方同页注】。

### 1.4 三种手段在本任务里的真实收益（这是"要不要转置"的正确问法）

| 手段 | 具体做法 | 读写两侧拍数 | 收益 | 代价/风险 |
|---|---|---|---|---|
| ①（官方 A）只把**转置**写成"连续读跳写" | 一侧连续、一侧 stride | 1 拍 + 4 拍 | **2×** | 不解决根因 |
| ②（官方 B）**UB 行距补 1 个 DataBlock** | LD 256→264 float（33 units） | 1 拍 + 1 拍 | **8×** | UB 膨胀 3.1%；`DataCopy` 侧要按 33 units 配 stride；只能修 stride 恰为 33 units 的访问 |
| ③ **改算法工作方向（行向 Householder）** | 反射子从行取、按行分区 | 1 拍 + 1 拍 | **8×** | 不膨胀、不转置；但把归约方向搬到行轴上（§2.3/§2.5） |

**关键结论：② 与 ③ 都拿得到 8×，而且互不冲突；① 只值 2×。**
换句话说，**"行向 vs 转置"其实是个伪二选一**：真正把 8 拍压到 1 拍的最省事手段是"UB 行距补一行"（官方先例，不改算法、不转置），而行向重构的价值在于**顺带把"取值-归约"的轴换成连续轴**（§2.3）——两者叠加时，行向是从"1 拍 + 全局归约"里换掉那一半麻烦，不是从 8 拍里换。

---

## §2 行向对称三对角化：等价性、WY 分块更新的行向重写

### 2.1 反射子由 `min(行, 列)` 决定 ⇒ A=Aᵀ 时行向与列向**完全相同**【文献】

`DSYTRD` 的 `UPLO='L'` 分支（netlib 源码，[dsytrd.f](https://www.netlib.org/lapack/double/dsytrd.f)）：
- 对第 i 步用 `DLARFG(N-I, A(I+1,I), A(MIN(I+2,N),I), 1, TAU(I))` 生成反射子，**作用对象是列 `A(I+1:N, I)`**（下三角存储的列后段）；随后 `CALL DLATRD('L', N-I+1, NB, A(I,I), ...)` 分块归约，块尾 `CALL DSYR2K('L','N', N-I-NB+1, NB, -ONE, A(I+NB,I), LDA, WORK(NB+1), LDWORK, ONE, A(I+NB,I+NB), LDA)`。
- `UPLO='U'` 分支是**整个算法的转置**：从右下角往上（`Q = H(n-1)…H(1)`），反射子由 `A(1:i-1, i)`（上三角存储的列）生成，`E(i)=A(i,i+1)`。

因为 A 对称，**`A(1:g, g)` 与 `A(g, 1:g)` 是同一条数据的两种读法**，`DLARFG` 的输入（主元 + 尾向量）逐位相同，于是：

> **行向做法 ≡ 列向做法，不是"近似的另一种算法"，而是同一串反射子的不同内存访问顺序。** 参考文献层面：这属于 LAPACK 一贯的 `UPLO` 对称性（[dsytrd.f](https://www.netlib.org/lapack/double/dsytrd.f)、[dlatrd.f](https://www.netlib.org/lapack/double/dlatrd.f) 同时实现两种方向），Golub & Van Loan《Matrix Computations》§8.3.1（symmetric reduction to tridiagonal form）亦以 Householder 向量在列/行的等价性讨论。

**数值验证（n=8…256，fp64）**【数值验证】：

| n | `|e_row − e_col|` | `|Δλ_rowcol|` | `min_j |v_row[j]·v_col[j]|` |
|---|---|---|---|
| 8 / 16 / 32 / 64 / 128 | **0.00e+00** | **0.00e+00** | **1.000** |
| 256（seed 0 / 7 / 12345） | **0.00e+00** | **0.00e+00** | **1.000** |

> 逐位相同、连符号都相同（因为反射子逐位相同、算术次序相同）。**用户的推理成立。**
> 唯一需要注意的方向陷阱：如果照搬 `UPLO='U'`，序列是从右下到左上反向的，`d,e` 的顺序会与 `UPLO='L'` 相反——**对拍时必须做符号/顺序归一化**（见 §3 陷阱 4）。本文的验证用的是"顶部开始、按行取"的 `UPLO='L'` 序列，因此连符号都对得上。

### 2.2 分块 WY 的行向重写（且纠正题面公式）

设当前要更新的尾部块 `A22 ∈ ℝ^{m×m}`（对称），块反射子 `V ∈ ℝ^{m×b}`（第 j 列 `v_j`，虚拟 1 落在全局第 `g+1` 行，即 `V[j+1,j]=1`、`V[:j+1,j]=0`），`T` 为上三角，`Q = H_0 H_1 … H_{b-1} = I − V T Vᵀ`（DLARFT 递推：`T[:i,i] = −τ_i · T[:i,:i]·(V[:,:i]ᵀV[:,i])`、`T[i,i]=τ_i`；netlib [dlarft.f](https://www.netlib.org/lapack/double/dlarft.f)）。

**目标**：`A22 ← Qᵀ A22 Q`。展开：

```
Qᵀ A22 Q = (I − V TᵀVᵀ) A22 (I − V T Vᵀ)
         = A22 − V Tᵀ(VᵀA22) − (A22V) T Vᵀ + V Tᵀ(VᵀA22V) T Vᵀ
```

**取矩阵向量先算什么，是行向/列向的分水岭**：令 `X := A22 · V`（m×b），则 `VᵀA22 = Xᵀ`（A22 对称），于是
`V Tᵀ(VᵀA22) = V Tᵀ Xᵀ = (X T Vᵀ)ᵀ`。令 `Y := X T`（m×b）、`C := Tᵀ(VᵀX)T`（b×b，对称），得

```
A22_new = A22 − V Yᵀ − Y Vᵀ + V C Vᵀ
        = A22 − V Ỹᵀ − Ỹ Vᵀ ,        Ỹ := Y − ½ V C        (★)
```

> **(★) 是精确恒等式，不是近似。** 输出写法 `−V Ỹᵀ − ỸVᵀ` 还保证了 `A22_new` 的对称性在浮点下**天然保持**（同一组数写两遍），比先做秩-1 再转置的写法稳。
> 注意 `dlatrd.f` 的注释同样写 `A := A - V*W**T - W*V**T`，但**它的 `W` 不是 `A22VT`**——`W` 里已经吸收了面板内的那些 `DGEMV` 修正项（见源码 `'L'` 分支中的四条 `DGEMV`）。**这是最容易抄错的地方。**

**（★）的等价形式（两趟法，完全不要跨核归约）**：
```
A'  = A22 − V (TᵀVᵀA22)  = A22 − V Z,   Z := TᵀXᵀ  (b×m)
X'  = A' · V
A'' = A' − (X'T) Vᵀ
```
flops 比 (★) 多约 32%（§2.4 表），但**连 b×b 的归约都省掉**。

**关键：为什么选 `X = A22·V` 而不选 `W = VᵀA22`？**
`X[i,:] = A22[i,:] · V` 是**按行独立的点积（无归约）**；`W[:,j] = Σ_i V[i,j]A22[i,:]` 是**对全行的求和（有归约）**。在"按行分区"（每核拥有若干整行）的数据流下，前者是免费的，后者每步都要一次全局归约。这是"行向 + 行分区"成立的技术支点。

### 2.3 逐行分区下的每一步：是否连续、是否需要跨核归约

设定：尾部块 `A22`（m×m，m ≤ 256），40 个 AIV **按行分区**，核 p 拥有行集 `I_p`（约 6–7 行），UB 中存 `A22[I_p, :]`（行主序，行内连续）。共享小矩阵 `Vᵀ, Ỹᵀ ∈ ℝ^{b×m}`（b=32，各 8192 float = 32 KB）**复制**到每核 UB（行距按 §1.4 ② 补到 33 units）。

| # | 量 | 每核的逐行计算 | 行内访问是否 32 B 连续 | 跨核归约 |
|---|---|---|---|---|
| 1 | `X = A22·V` | `X[i,:] = A22[i,:]·V`：b=32 条长度 m 的点积 | ✅ `A22[i,:]` 连续（4 repeat）；`Vᵀ[j,:]` 行连续 | **无** |
| 2 | `G = Vᵀ X`（b×b） | `G_p = Σ_{i∈I_p} V[i,:]ᵀ X[i,:]` | ✅ b=32 float = 128 B | **有**：b²=1024 float 求和 |
| 3 | `C = TᵀGT`（b×b） | 单核或全核冗余算（1024 float，可忽略） | ✅ | 无 |
| 4 | `Y = X T` | `Y[i,:] = X[i,:]·T`（32 向量 × 32×32） | ✅ | 无 |
| 5 | `Ỹ = Y − ½ V C` | `Ỹ[i,:] = Y[i,:] − ½ V[i,:]·C` | ✅ | 无 |
| 6 | `A22 −= V Ỹᵀ + Ỹ Vᵀ` | `A22[i,:] −= Σ_j ( V[i,j]·Ỹᵀ[j,:] + Ỹ[i,j]·Vᵀ[j,:] )`：2b=64 条长度 m 的 axpy | ✅ `Vᵀ[j,:]`、`Ỹᵀ[j,:]` 连续；`A22[i,:]` 连续 | **无** |

**结论（对题面 1.2 的直接回答）**：`W = VᵀA22`、`Y = TW`、`A22 −= VWᵀ + WVᵀ` 三步在行主序 **按行切分**下，
**全部可以写成"行内存量 → 行内连续 axpy / 行内点积"**，唯一要小心的就是 **`W = VᵀA22` 本身带一个行求和**，所以必须换元成 `X = A22·V`（对称性保证两者互为转置，信息等价）；换成 `X` 之后整个块更新里只剩 **一次 b×b（32×32 = 1024 float = 4 KB）的跨核归约**，或改用两趟法后**连这一次也消失**。

### 2.4 flops / 通信预算（n=256, b=32, 8 个块）

- 理论下界 `4n³/3 = 22.4 M MAC`；按 WY 结构逐块计（`m = 256,224,…,32`，`Σm² = 208896`）：
  - 块尾更新 `3b·m²`（X + 秩-2k）⇒ `96 × 208896 = 20.0 M MAC`；
  - 面板相投影 `b·m²` ⇒ `32 × 208896 = 6.7 M MAC`；
  - 合计 ≈ **26.7 M MAC**，与 `4n³/3` 同阶（WY 结构与 LAPACK `DSYTRD` 同量）。
- 40 核、64 lane、1.6 GHz ⇒ 算术下限 `22.4M/(40×64) = 8750 拍 ≈ 5.5 µs`。工程实现取 10× 余量 ⇒ **50–200 µs** 量级。
- 两趟法额外 +32% flops（≈ 8.7M MAC/块 vs 6.6M），换来零通信；只有当 b×b 归约成为瓶颈时才值得换。
- 每次 (★) 的 b×b 归约总流量：`40 核 × 4 KB × 8 块 × 2(收发) ≈ 2.5 MB` ⇒ 带宽上完全无关紧要（<2 µs），**它是延迟问题不是带宽问题**。

### 2.5 必须如实说明的坏消息：面板相是 level-2 且天生串行

LAPACK 自己的 `DLATRD`（[dlatrd.f](https://www.netlib.org/lapack/double/dlatrd.f)）对**每个**反射子都做一次全尾部的 `DSYMV`（`CALL DSYMV(UPLO, N-I, ONE, A(I+1,I+1), LDA, A(I+1,I), 1, ZERO, W(I+1,IW), 1)`），块尾才用 `DSYR2K`。**也就是说：分块只把"尾部秩-2k 更新"变成 BLAS3，面板相里"每个反射子一次全尾投影"这层 level-2 是算法固有的，blocking 省不掉。**

后果：无论行向还是列向，第 g 步反射子（作用在长度 `m_g` 的尾部）都要求一次**跨越全部尾部行/列**的取值：
- **按行分区**：投影 `d_j = a_jᵀ M_far` 是对全部行的求和 ⇒ **每步一次长度为 `m_f` 的跨核归约**；
- **按列分区**：每核持有全部行，`d_j[cols_p]` 局部算完即可 ⇒ **无需归约**，但面板行 `d_j` 的**全长仍需在步间广播/汇集**（反射子要整行才能算）。

**两种分区都必须每步交换一个长度 ≈ m 的向量**，254 步（n−2）。带宽上微不足道（`254 × 256 float ≈ 260 KB`），**但延迟上致命**：若一次全核同步/归约 ~1 µs，则 `254 µs` 直接盖过 5.5 µs 算术下限（见 §7 待实测项 1）。

> **这才是这个 kernel 的第一风险项，而不是 bank 冲突。** 它同时说明：bank 冲突方向的选择（行/列/转置）对总时间的贡献是**乘在某一相上的常数**（最多 8× 落在一个受限于 level-2 的相位上），而串行交换是**加法项**。

### 2.6 反变换 `V = Q·Z` 也是行向友好的

- 不用物化 `Q`：用右乘累积 `Q_acc ← Q_acc (I − V_blk T_blk V_blkᵀ)`，逐行 `Q_acc[i, m:] −= ((Q_acc[i,m:]·V) T) Vᵀ` —— **行内点积 + 行内 axpy，无归约**【数值验证：n=256 时 `‖QᵀA₀Q − tridiag‖/‖A₀‖ = 1.36e-15`，说明这样累积出的 Q 与算法一致】。
- 最后 `V_final = Q_acc · Z` 是一次 `n³` GEMM（Cube，256³ = 16.7 M MAC，可忽略）。
- 符号/顺序一律沿用行向序列，与 §2.1 一致。

---

## §3 陷阱清单（每条都给了数值证据或官方原文）

1. **【最危险，数值验证】朴素秩-2k 是错的，O(1) 量级。**
   题面写法 `W=VᵀA22, Y=TW, A22−=VWᵀ+WVᵀ`（以及等价变体 `Y=Tᵀ(VᵀA22)`）相对残差：

   | 变体 | `‖M − QᵀA22Q‖/‖A22‖`（m=32,b=8 / b=16 / m=16,b=4） |
   |---|---|
   | **A** `Y=(A22V)T`，`A22−=VYᵀ+YVᵀ` | **9.336e-01 / 1.732e+00 / 1.217e+00** ❌ |
   | **C** `Y=Tᵀ(VᵀA22)`，同上 | **9.336e-01 / 1.732e+00 / 1.217e+00** ❌ |
   | **B** `C=Tᵀ(VᵀA22V)T`、`Ỹ=XT−½VC`，`A22−=VỸᵀ+ỸVᵀ` | **4.743e-16 / 6.754e-16 / 5.386e-16** ✅ |
   | **D** 两趟法（左一趟后重算 `A'V`） | 4.562e-16 / 6.229e-16 / 3.105e-16 ✅ |
   | **E** b 次顺序秩-2 更新（参照） | 4.159e-16 / 5.776e-16 / 3.580e-16 ✅ |

   同时验证了 `Q = I − VTVᵀ` 的乘积序：`‖Q − H_0…H_{b−1}‖ = 3.52e-16`（b=8）/ `5.10e-16`（b=16），而反向序 `‖Q − H_{b−1}…H_0‖ = 5.33e-01 ~ 9.57e-01` ⇒ **`.T` 的方向必须一次固定下来，写反了不可用**。
   附带确认：`QᵀA₀Q ≠ QA₀Qᵀ`（两者都对称、谱相同，但矩阵不同，残差 0.67–1.17），所以"更新用 `QᵀAQ`、反变换用 `QZ`"这条也要钉死（我们的算法给出 `A_final = QᵀA₀Q`，`V = QZ`）。
2. **【数值验证】`UPLO='L'` 半存输入不能直接去做行向。** 行向读的是上三角；若 GM 里只有下三角有效、上三角是垃圾，则：

   | 处理 | `‖A−VΛVᵀ‖/‖A‖` | 与真谱的 `|Δλ|_∞` |
   |---|---|---|
   | 保留垃圾上三角 | **2.185e+00 / 2.189e+00** ❌ | **8.047e+00 / 6.996e+00** |
   | 先把下三角镜像上去 | 3.069e-15 / 5.530e-15 ✅ | 3.267e-16 / 4.187e-16 |

   ⇒ **入口必须做一次 triangular mirror（或用 `DataCopy` 的对称搬运把下三角翻到上三角）**，否则当场崩。这一步在列向实现里是免费的（本来只读下三角）。
3. **反射子尾部与 32 B 对齐。** `v_j` 的支撑从全局 `g+1` 开始，`v[0]≡1` 隐式存在 `A[g+1, g]`（行向实现里存在 `A[g, g+1]`），**尾向量长度 = m−j−1，一般不是 8 的倍数**。行内 axpy 的 `mask` 需要按剩余长度精算；又因为 UB 行距本来就要补到 264 floats（§1.4 ②），**"补一行"顺手把这个对齐问题也解决了**：行距取 8 的倍数 + `LD ≡ 1 (mod 16)` units。
4. **符号/顺序约定。** 本文的"按行取、从顶部开始"与 `UPLO='L'` 逐位一致（`min_j|v_row·v_col| = 1.000`、`|Δλ| = 0.0`）；但若谁照搬 `UPLO='U'` 从底部往上，`d,e` 顺序整体反转、特征向量符号也会变。**对拍一律用 `max_j |v·w|`（或固定符号规范化），不要用逐元素差**。
5. **【数值验证】退化/聚簇谱会吃掉 `‖VᵀV−I‖` 预算。** n=256（fp64）实测：

   | 谱型 | `‖A−VΛVᵀ‖/‖A‖` | `‖VᵀV−I‖_F` | `|Δλ|/|λ|` |
   |---|---|---|---|
   | 随机对称 (seed 0/7/12345) | 3.89e-14 / 2.99e-14 / 3.13e-14 | 1.00e-12 / 8.63e-13 / 6.79e-13 | ~1e-15 |
   | Wilkinson 型聚簇 | 6.97e-14 | 1.25e-12 | 1.18e-15 |
   | SPD `BᵀB+100I` | 2.73e-14 | 3.97e-13 | 8.15e-16 |
   | 单位阵 | 0 | 0 | 0 |
   | **秩 1（n−1 重零特征值）** | 7.83e-16 | **1.858e-07** ⚠ | 6.25e-16 |

   把 fp64 的 `1.0e-12` 按 `ε₃₂/ε₆₄ ≈ 5.4e8` 外推到 fp32 ⇒ 随机谱约 **5e-5**，只剩 2× 余量；**秩 1 类重根谱在 fp32 下会明显超过 1e-4**。⇒ 判据里最紧的是 `‖VᵀV−I‖`，**建议末尾加一次 `V ← V·(VᵀV)^{-1/2}` 或两遍 MGS 正交化**（一次 Cube GEMM，`R ≈ I + O(orth)`，对 `‖A−VΛVᵀ‖` 的影响是同阶，安全）。【推断：外推未实测】
6. **【官方】`DataCopy` 参数单位不对称**（本地已摘录 [高维搬运文档](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html)）：`DataCopyParams{blockCount, blockLen, srcStride, dstStride}` 中 `blockLen`/`srcStride`/`dstStride` 单位是 **DataBlock(32 B)**；而 `DataCopyExtParams` 里 `blockLen` 是 **1 B**、`srcStride` 是 **1 B**（可负）、`dstStride` 是 **32 B**。**三者混用是最常见的越界来源**；且 `blockCount`/`blockLen` 任一为 0 时接口**静默 NOP**。做 §1.4 ② 的"补一行"时，务必按 `DataCopyParams` 的 DataBlock 单位把 UB 侧行距配成 33。
7. **【官方】`Gather` 不能用来做整矩阵转置**：UB→UB（`src/dst` 都必须是 `LocalTensor`），`srcOffset` 单位是**字节**，`dst/src` 32 B 对齐且不重叠，A2 上**每个迭代 8 个 DataBlock = 8 个 fp32**。⇒ 256×256 需要 `65536/8 = 8192` 条指令，不可行（详见 §5）。

---

## §4 numpy 数值验证（fp64，行向实现 vs `scipy.linalg.eigh`）

脚本：`%TEMP%\w571x\check.py`（临时目录，非交付物），实现内容：
`house()`（DLARFG 等价）、`lartft()`（DLARFT 递推）、`build_Q()`（右乘累积 `H_0…H_{b−1}`）、`trid_row(A0, refl_rows)`（**行向**三对角化，反射子从行取）、`eig_from_trid()`（三对角求谱 + 反变换 `V = QZ`）。

### 4.1 正确性（判据三件的相对误差）

| n / 输入 | `‖A−VΛVᵀ‖_F/‖A‖_F` | `‖VᵀV−I‖_F` | `|Δλ|_∞,rel` | `‖QᵀA₀Q − tridiag‖/‖A₀‖` |
|---|---|---|---|---|
| 8 | 2.842e-15 | 2.999e-15 | 4.925e-16 | 4.139e-16 |
| 16 | 4.474e-15 | 1.714e-14 | 4.716e-16 | 5.530e-16 |
| 32 | 3.527e-15 | 1.379e-14 | 7.063e-16 | 6.094e-16 |
| 64 | 7.486e-15 | 8.825e-14 | 7.853e-16 | 8.046e-16 |
| 128 | 2.898e-14 | 2.881e-13 | 6.727e-16 | 1.087e-15 |
| **256 (seed 0)** | **3.894e-14** | **1.003e-12** | **9.591e-16** | **1.360e-15** |
| **256 (seed 7)** | **2.988e-14** | **8.627e-13** | **9.398e-16** | **1.354e-15** |
| **256 (seed 12345)** | **3.125e-14** | **6.789e-13** | **1.272e-15** | **1.381e-15** |
| 256 Wilkinson 型聚簇 | 6.973e-14 | 1.247e-12 | 1.178e-15 | — |
| 256 SPD `BᵀB+100I` | 2.731e-14 | 3.972e-13 | 8.146e-16 | — |
| 256 单位阵 | 0 | 0 | 0 | — |
| 256 秩 1 | 7.831e-16 | **1.858e-07** ⚠ | 6.252e-16 | — |

n=256 的三个随机实例 **全部判据通过，余量 8–9 个数量级**（残差 ~3.9e-14 vs 1e-4；正交性 ~1.0e-12 vs 1e-4）；唯一告警是退化谱的 `‖VᵀV−I‖`（§3 陷阱 5）。

### 4.2 行向 vs 列向的等价性

每个用例都跑两遍（`refl_rows=True/False`）：`|e_row−e_col| = 0.00e+00`、`|Δλ_rowcol| = 0.00e+00`、`min_j|v_row[j]·v_col[j]| = 1.000`（n=8…256 全部）。**行向不改变任何数值。**

### 4.3 特殊情况与陷阱验证

- `UPLO='L'` 半存垃圾上三角：残差 2.185 / `|Δλ|` 8.047（崩溃）；镜像后 3.07e-15 / 3.27e-16（§3 陷阱 2）。
- 分块 WY 五种变体：见 §3 陷阱 1 的表（朴素式 O(1) 错，补二次项后 4.7e-16）。
- `Q` 的乘积序：`‖Q − H_0…H_{b−1}‖ = 3.52e-16`，反向 5.33e-01。

> **诚实声明**：以上是 **fp64、numpy、单核** 的数学正确性验证，**没有**在 NPU 上跑过，也**没有**验证 fp32 下的判据余量（§3 陷阱 5 给出了外推估计）。bank 冲突的 8 拍/1 拍是从官方两条实证反推的模型，**未在 n=256 上实测**。

---

## §5 兜底方案：把 256×256 fp32 转置一遍到底要多少

### 5.1 A2 上有没有"免费"的 fp32 转置？——没有

| 通路 | 官方能力 | 对 fp32 是否可用 |
|---|---|---|
| 向量 `Transpose`（`basic_api/kernel_operator_vec_transpose_intf.h`） | 16×16 二维块转置 / NCHW↔NHWC；`TransposeParamsExt` 二维块时 `hSize=wSize` 固定 16；默认 `TRANSPOSE_ND2ND_B16` | 【官方】API 存在且 A2 支持；【推断】**伪代码与枚举都是 16 bit**，fp32 需要拆成两个 16 bit 通道（`v = lo + hi·2^16` 分解 + 两次 16×16 转置 + 重组），**不是一次调用** |
| Cube `LoadData(2D)` 的 `ifTranspose` | "对每个分形矩阵进行转置"；**只有 L1→L0A / L1→L0B 通路能开**；**开启转置时源/目的仅支持 b16** | ❌ **官方明确仅 b16**，fp32 不可直接使用（[LoadData 2D](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadData_2D.html)） |
| `Copy`/`blockCopy` 的 `blk_stride`（官方 bank 冲突样例的手法） | 32 B 粒度跳读跳写 | 只能搬 32 B 块；**32 B = 8 个 fp32，tile 内部那 8×8 的转置无法用 stride 表达**（`blockLen` 最小 32 B）⇒ 只能解决"块间"，块内还要另想办法 |
| `Gather` | UB→UB，`srcOffset` 单位**字节**，A2 每迭代 **8 个 DataBlock = 8 个 fp32** | 技术上可行，`65536/8 = 8192` 条指令 ⇒ **不可行**（[Gather](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html)） |

**⇒ 结论：A2 上没有 fp32 硬件转置；要转置必须"16 bit 化"（拆半字）或用 Cube 的 b16 中转，这本身就是一条独立的小工程。**

### 5.2 量级估算（256×256 fp32 = 65536 元素 = 256 KB）

| 实现 | 指令/处理量 | 估计耗时 | 依据 |
|---|---|---|---|
| 16×16 `Transpose`，fp32 拆 2 半字 ⇒ 2×256 = 512 条 + 重组 | 65536/256 = 256 条/遍 | **~2–4 µs**（@1.6 GHz，8 拍/条估计） | 【自算】 |
| `Copy` 8×8 tile 两趟（官方 `bank_conflict_ub` 思路） | 32×32 = 1024 tile × 2 条 = 2048 条，每条 8 拍 | **~10 µs** | 【自算】`2048×8/1.6e9` |
| `Gather` 逐元素（8 个 fp32/迭代） | 8192 条；理论下限 8192 拍 = 5 µs，按散列读 4–8 拍 ⇒ 20–40 µs，且代码量爆炸 | **≈20–40 µs** | 【自算】 |
| Cube（fp16 中转，`ifTranspose` + `Mmad`） | 2 次 n³ GEMM（16.7 M MAC each），摊到 20 AIC | **~0.5–2 µs**，但占满 Cube 且要 fp16 精度中转 | 【推断】 |

- **转置本身会不会触发 bank conflict？会。** 官方 `bank_conflict_nd2nz` 样例的 144→145 修的就是"ND→NZ 搬运的写侧 8 个 DataBlock 同组"；也就是说**"用搬运做转置"这个动作本身就是 8 拍的温床**，`Transpose` 指令的 src/dst 是 32 B 对齐连续块，读侧正常（1 拍）【推断】。
- 相对量级：全算法算术下限 5.5 µs、工程现实 50–200 µs；**一次性转置 2–10 µs 只占 2–20%**，可以接受；但**如果在算法内部反复转置（每块/per 面板一次），立刻变成主项**。
- 额外代价：GM 需要一块转置副本（+256 KB），且列向布局下 GM 侧行距若也要 512 B 对齐会和 bank group 周期冲突（`512 B = 16 units ≡ 0 mod 16`）——**"512 B 对齐"与"列访问无 bank 冲突"在纯线性行距下互斥**，二者只能靠 UB 侧 padding 分开满足。

---

## §6 对 n=256 / 40 AIV 的最终建议

**裁定：采行向重构，不做转置。** 理由不是"转置太贵"，而是三条独立事实叠加：
1. 行向与列向在数学上**逐位相同**（§2.1，`|Δλ|=0.0`），换方向不付任何数值代价；
2. 转置在 A2 上**没有 fp32 硬件通路**，需要 16 bit 拆分或 Cube 中转，是一条额外的小工程（§5.1）；
3. 行向让"取反射子 / 行内 axpy / 行内点积"全部落在连续轴上，**同时**把 `W=VᵀA22` 这个带归约的量换成了 `X=A22·V`（§2.2–2.3）。

**分层落地（风险从低到高）**

| 层 | 做法 | 收益 | 备注 |
|---|---|---|---|
| **L1（必做）** | UB 行距 `256 → 264 floats`（33 DataBlock，`33 mod 16 = 1`） | 列向访问 8 拍 → **1 拍**，8× | 官方 144→145 同构先例；UB 膨胀 3.1%；`DataCopy` 侧按 DataBlock 单位配 33；顺手解决 §3 陷阱 3 的 32 B 对齐 |
| **L2（推荐）** | 行向 Householder + 按行分区 + `X=A22V`/`Ỹ=XT−½VC` | 读写两侧全 1 拍，无转置 | 唯一通信是 b×b（4 KB）归约 |
| **L2'（备选）** | 两趟法（§2.2 末） | 连 b×b 归约也消失 | flops +32% |
| **L3（兜底）** | 若面板相的串行交换成为主项 ⇒ 改**按列分区**（归约免费），**但必须同时上 L1 的 padding** | 换取"无归约"，代价靠 padding 补回 8 拍 | 这时"行向/列向"就退化成实现便利问题 |
| **L4（不建议）** | 整体转置成列主序 UB 布局 | 无额外收益 | 2–10 µs/次 + fp32 无硬件通路 + GM 副本 |

**额外必做项（与方向无关）**
- 入口 **UPLO 镜像**（否则 §3 陷阱 2 直接崩）；
- 块更新必须带 **二次项 `C`** 或用两趟法（§3 陷阱 1，否则 O(1) 级错误）；
- 末尾视谱型加**一次正交化**（§3 陷阱 5，秩 1/重根谱是 `‖VᵀV−I‖ ≤ 1e-4` 的真实威胁）；
- 固定 `Q` 的乘积序（`Q = H_0…H_{b−1} = I − VTVᵀ`），并固定"更新用 `QᵀAQ`、反变换用 `QZ`"。

**已知的最大未知（应当在做方向决策之前先量它）**：254 步串行投影的每步同步成本（§2.5、§7 项 1）。如果它真的是 µs 级，那么整个 kernel 的时间将由它主导，此时"行/列/转置"的 8× 争论只影响其中的一小块，方向选择可以按实现便利来定（那时 **L1 的 padding 就是全部所需**）。

---

## §7 未证实清单（按风险排序）

| # | 未证实项 | 现状 | 验证方法 |
|---|---|---|---|
| 1 | **254 步串行投影的每步同步/归约延迟**（§2.5） | 完全未测；文中"1 µs ⇒ 254 µs"是【推断】 | 用一个只做 `SyncAll`/`CrossCoreSetFlag+WaitFlag` 的微 kernel 测单次往返（n=40），或直接测 `dsytrd` 面板相时间 |
| 2 | `bank_group = (addr/32B) mod 16`、周期 512 B 的映射 | 【推断】由官方表 2/表 4 两条反推（stride 16→8 拍、stride 8→4 拍），官方页面未给地址公式，且其 bank 编号原文标"假设" | `bank_conflict_ub` 样例上把 `blk_stride` 从 32 扫到 40，看拍数台阶 |
| 3 | 264 floats 行距（33 units）在**真实 n=256 面板**上能否拿到 1 拍 | 【推断】，与官方 144→145 同构但未实测 | 同上样例改 stride=33，对比 32 的耗时 |
| 4 | **fp32 判据余量**：`‖VᵀV−I‖` 外推 ~5e-5（2× 余量）、重根谱会超 | 【推断】按 `ε₃₂/ε₆₄` 等比外推 fp64 数字 | host 上用 numpy float32 跑同一脚本；再用 `eigh-hostsim` 类路径在 PC 上跑真实 kernel 对拍 |
| 5 | `Transpose` 是否支持 fp32（16×16） | 【未证实】文档伪代码为 `float16`、默认枚举 `TRANSPOSE_ND2ND_B16`，但 `hSize*wSize*sizeof(T)=1024 B` 满足 32 B 对齐约束 | 读 `examples/01_simd_cpp_api/03_basic_api/01_memory_vector_compute/transpose` 样例的 `DataType` 表 / 反向查 `TransposeType` 完整枚举（本文件抓到的枚举被截断） |
| 6 | 面板相 + 块更新的实测耗时、与 5.5 µs 算术下限的距离 | 未测 | 先在 host 上把行向分块算法跑通（本文件的 `check.py` 已是 fp64 原型），再算指令数 |
| 7 | `DataCopyParams` 里"UB 侧行距 33 units"的准确字段与取值范围 | 未逐字核到 A2 的 `dstStride` 上限 | 查 `DataCopy_GMAndUB_highdim_split.html` 的表 1（本地笔记 [W571_DATAFLOW.md](W571_DATAFLOW.md) 已摘 blockLen/srcStride/dstStride，但高维表单的 stride 上限未逐字核） |

---

### 附：本文件用到的官方/文献链接

- 架构规格 2201（UB 192 KB / 32 B 对齐 / `ASC_UB_SIZE`）<https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>
- 避免 bank 冲突（2201）——48 bank/16 group/3 bank、8 拍与 4 拍实证、"优化计算逻辑"与"优化地址分配"两条路径、144→145 先例 <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>
- 避免 bank 冲突（概述，2201 vs 3510 规格差异）<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.html>
- bank 冲突样例 <https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub>、<https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz>
- `Transpose`（16×16 / NCHW↔NHWC）<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_layout_conversion/Transpose.html>
- `LoadData`(2D) + `ifTranspose`（仅 L1→L0A/B、仅 b16）<https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadData_2D.html>
- `Gather`（UB→UB、offset 字节、A2 每迭代 8 DataBlock）<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html>
- `DataCopy` 高维搬运参数单位 <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html>
- LAPACK `DSYTRD` / `DLATRD` / `DLARFT` 源码 <https://www.netlib.org/lapack/double/dsytrd.f>、<https://www.netlib.org/lapack/double/dlatrd.f>、<https://www.netlib.org/lapack/double/dlarft.f>
