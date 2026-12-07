# 官方 AscendC `cheevj`（复数 Hermitian 特征分解）代码级解剖
## 附：f32 实对称 n=200 / n=256 单算子包（4 文件）迁移方案

> 证据基线：只读快照 `D:\cann2026\CANNJudge-总库\01-核心资产\官方参考-cheevj\`
> 全部结论均可按 `文件:行号` 复核；未在硬件上运行、未做性能实测的部分，均已明确标注为"静态推算"。
> 阅读方式：`read` / `grep` / `glob`；未执行任何编译或构建。

---

## 0. 结论速览（先看这 12 条）

1. **真正在 910B 上跑出对称特征分解的，不是 Jacobi 路径，而是"Householder 三对角化 + Sturm 二分 + 移位逆迭代 + 反向变换"的 LAPACK 式管线**，且该管线只在 `n ∈ {512,1024,2048}` 三个固定形状上存在（`src/cheevj/cheevj_kernel.cpp:182`、`:425-428`）。函数名/文件名叫 `cheevj_jacobi_*`，但对 `jobz='V'` 走的是三对角链路。
2. **n=200 与 n=256 在官方实现里都走"padding 到 512"的固定管线**：`n ∈ [130,2048]` 且非固定形状 → `RunPaddedFixed(..., paddedN=NextFixedShape(n))`（`src/cheevj/cheevj_host.cpp:1840-1844`），求出 512 阶解后由 host 裁剪+排序（`:1398-1408`）。**这是唯一一套"真机可跑、且被 host 分发实际选中"的 AscendC 对称特征分解**，也就是迁移的第一手模板。
3. 通用大 n 内核（`cheevj_kernel`，block-Jacobi 16/32 分块）**当前分发不可达**，源码里有明确注释承认这一点（`cheevj_host.cpp:1846-1851`）；同理设备端 QL 排序内核 `cheevj_fixed_tridiag_vectors_kernel` 定义了但**从未被 launch**（`cheevj_kernel.cpp:384`，全仓 `grep` 无调用点）。抄它 = 抄死代码。
4. **跨核同步一共只有 3 类机制、32 个调用点**（`src/cheevj` 内 `grep` 全量，逐点清单见 §2.2）：`AscendC::SyncAll<true>(GM barrier)` 软件栅栏 **5** 处、`CrossCoreSetFlag/CrossCoreWaitFlag` 事件 **23** 处（10 次 `set<0x2>` + 12 次 `wait` + 1 次 `set<0x0>`）、`DataCacheCleanAndInvalid` **3** 处、`SetSyncBaseAddr` **1** 处。**没有 GM 自旋锁、没有原子计数器、没有上述之外的硬件栅栏**。阶段之间一律靠 **kernel 边界**（不同 `<<<>>>` 顺序入流）同步（`cheevj_e2e_fixed.hpp:124-125` 注释逐字承认："Kernel completion is the inter-stage barrier."）。
5. `Sturm` 与 `逆迭代` 两个内核**完全不需要跨核同步**：前者按 `GetBlockIdx()*64` 切 64 个特征值窗口，后者按 `block*8` 切列，写的是彼此不重叠的 GM 区间。这是迁移时最省事、也最该原样保留的部分。
6. Sturm 每轮只有 **6 条 64-lane 向量指令**（`cheevj_tridiag_sturm.hpp:116-130`），把一个特征值塞进一个 lane，用 **IEEE bit31 符号位** 做 Sturm 计数（`:229-241`），24 轮固定（`:115`，`CHEEVJ_STURM_FP32_MANTISSA_ROUNDS=24`）。
7. 逆迭代**没有重正交化**（全文无 Gram-Schmidt/MGS），正交性靠"移位 + 重复求解 2 次（n=2048 为 5 次）"（`cheevj_tridiag_inverse.hpp:102-109`）；零主元用 `+1e-20` 偏置"绕过"而不是选主元（`:292`）。
8. 反变换是**纯向量、BLAS-2 形态**：32 个 AIV × 16 列，对每一列逆序套用 n-2 个反射子，每步都是 `Mul/Mul/Add/WholeReduceSum`（`cheevj_jobzv_streamed.hpp:119-155`）。**每位 worker 都要把全部反射子(2n² floats)读一遍** → n=512 时总 GM 流量 ≈ 32 × 2 MB = 64 MB。这就是"别抄它的 back-transform，应该用 GEMM"的定量依据（详见 §5.4）。
9. 三对角化是**分块 Householder（nb=4 / 8 / 16）+ WY 表示 + 4-real-GEMM（`CMatmulCustom` 直接发 `AscendC::Mmad`，不是 Matmul 高阶库）**（`src/utils/kernel/c64/gemm.hpp:42-87`、`:427-439`；`cheevj_her2k.hpp:32-91`）。复数的"4-real"结构在 f32 实对称下**直接塌缩为 1 个实数 GEMM**，这是迁移最大的红利。
10. 精度技巧六个：预平方 e_i（`sturm:190-196`）、符号位计数（`sturm:229-241`）、主元 1e-20 偏置（`sturm:243-250`、`inverse:292`）、相对位移 `(1+|λ|)·1e-5`（`inverse:196-211`）、Gershgorin ± 64ε·scale 余量（`e2e_fixed.hpp:386-409`）、`SafeHypot`/牛顿开方（`tridiag_common.inc:85-111`）。**官方没有用 DD/补偿求和**——全程纯 fp32，也没有符号归一化。
11. 迁移到 n=256 f32：保 4 个阶段（Householder 分块面板、Sturm、逆迭代、Gershgorin 边界），换 1 个（反变换 → WY-GEMM），砍掉整个 `imag` 平面族与复数 Householder。静态推算：反变换从 ~9.3 万条向量指令/AIV 降到 ~256 次 Mmad 发射，是三阶段里最划算的一次替换（§7.3）。
12. 单算子包 4 文件完全可行——官方 `cheevj_kernel.cpp` 一个 TU 里就定义了 **7 个 `__global__` 入口**（`:133`、`:186`、`:224`、`:252`、`:274`、`:357`、`:384`），`cheevj_host.cpp` 用 `#include "cheevj_fixed_host.inc"` 把 host 主体拆出去（`cheevj_host.cpp` 约 1890 行 + `cheevj_fixed_host.inc` 约 410 行）。**"多文件"是官方为了人读，不是编译器的要求**（§7.4）。

---

## 1. 端到端管线

### 1.1 host 分发：n=200/256 究竟走哪条路（迁移前必须钉死的事实）

`aclsolverCheevj`（`cheevj_host.cpp:1856-1891`）→ `CheevjDispatch`（`:1806-1852`）→ 依次尝试：

| 顺序 | 判定 | 行号 | n=200/256 稠密矩阵是否命中 |
|---|---|---|---|
| 1 | `TryStructuredInput`：输入是对角 / 2×2 块对角 | `:1477-1491` | 否（一般稠密） |
| 2 | `TrySmallHostInput`：`n>256` 直接拒绝；即便 `n<=256`，也**只有** `wideDiagonalScale`（对角元 >1e6）或"输入本来就是 Hermitian 三对角"才走纯主机 Jacobi | `:1493-1507` | **否**（关键陷阱：注释容易误读成"n≤256 走主机"，实际不是） |
| 3 | `TryWideScaleInput`：宽动态范围预处理 | `:1834-1838` | 否 |
| 4 | `n>=130 && !IsFixedShape(n) && paddedN!=0` → **`RunPaddedFixed(a, lda, n, paddedN=512, ...)`** | `:1840-1844` | **是**（n=200→512，n=256→512） |
| 5 | `RunPackedOrGeneric` → `TryFixedShape` / `RunGenericDevice` | `:1782-1802` | 到不了 |

`NextFixedShape` 见 `:164`；`IsFixedShape` 只有 512/1024/2048（`cheevj_kernel.cpp:182`）。
第 5 步整体不可达，官方注释逐字如下（`cheevj_host.cpp:1846-1851`）：

```cpp
// 注意：当前分发顺序下 RunPackedOrGeneric 内部的 RunGenericDevice（通用形状设备内核，
// cheevj_kernel.cpp 整条链路）对任何输入均不可达——n<=129 或 n>2048 已被 TryPackedSpecialCases
// 以主机求解处理，512/1024/2048 被 TryFixedShape 处理，[130,2048] 非固定形状在上方 RunPaddedFixed
// 返回。该链路保留作为后续启用 generic 内核的既有实现：启用时需调整上方 RunPaddedFixed 的
// 分发条件（如仅对特定 n 区间 padding），并回归 cheevj_kernel 的 tiling/workspace 约定（issue #138）
```

`RunPaddedFixed` 全流程（`:1388-1411`）：
`PreparePaddedMatrix`（把 n 阶嵌入 512 阶，补零）→ `RunPaddedBackend`（512 阶真机求解）→ `SortPaddedEigenpairs`（host `std::stable_sort`，`:1328-1342`）→ `CropPaddedEigenvectors`（截前 n 行 n 列，`:1344-1359`）→ `CorrectPaddedEigenvectors`（正交性探针 + 特征值簇 MGS 修复，`:1361-1374`）→ `ScatterFullMatrix`；若修复失败则回落 `RunPaddedHostFallback`（双精度主机 Householder，`:1376-1386`）。

**迁移含义**：对 n=200/256，官方最省事的选择是"补零到 256/512 再解"。你完全可以在自己的算子里直接实现 **n=256 的原生实例**（把 `MatrixN` 模板参数从 512 换成 256），n=200 补零到 256，省掉 padding 到 512 的 4.2 倍冗余算力（512³/256³=8 倍于 n=256，相对 n=200 是 16 倍）。

### 1.2 固定形状管线：阶段、内核、核数、数据布局、复杂度

`RunCompleteVector`（`cheevj_host.cpp:1210`）→ `cheevj_fixed_kernel_do`（`cheevj_kernel.cpp:415-463`）。设 n 为形状（512/1024/2048），`P` 为 panel 宽度（512→4，1024→8，2048→16；`cheevj_e2e_fixed.hpp:107`）。

| # | 阶段 | kernel / 启动点 | blocks | 类型 | 主要设备源 | GM 数据布局 | 单次渐进代价 |
|---|---|---|---|---|---|---|---|
| 1 | 打包（清零 + 拷行） | `cheevj_fixed_prepare_kernel`，`cheevj_kernel.cpp:434` | 32 | AIV | `CheevjE2EPreparePacked<N>`（`cheevj_e2e_fixed.hpp:49-149`） | `packedReal/Imag` = 行主序 (n−s)×(n−s) 尾部块；`panelV*`/`wH*` = n×32 面板缓冲；全部按 `row%blocks` 归属 | O(n²) 拷贝 |
| 2 | Householder 分块面板 | `cheevj_fixed_panel_kernel`，`cheevj_panel_kernel.cpp:74` | **33**（1024→17） | AIV | `CheevjHouseholderNb4Persistent`（`cheevj_householder_fixed.hpp:33-58`，实现 `cheevj_householder_n512_impl_part{1,2}.inc`） | 每 worker 一个 16 行 × n 的 slab（`SLAB=16*512`），V/W/Y 三块 n 平面 | O(n³)（每 panel O(n²·P)） |
| 3 | 反射子归档（仅 n=512 且 jobv） | `cheevj_fixed_archive_kernel`，`cheevj_kernel.cpp:443` | **P=4** | AIV | `CheevjE2EN512ArchivePanelReflectors`（`cheevj_jobzv_archive.hpp`） | `reflectorReal/Imag` = (n−2)×n 行主序 | O(n²) |
| 4 | 尾块更新 GEMM 计算 | `cheevj_fixed_build_update_kernel`，`cheevj_kernel.cpp:446` | **16** | CUBE | `CheevjHer2kBuildD<N>`（`cheevj_her2k.hpp:39-91`） | `updateReal/Imag` → 4 个实数积 D 平面 | O(n²·P) GEMM |
| 5 | 尾块更新写回 | `cheevj_fixed_apply_update_kernel`，`cheevj_kernel.cpp:448` | **48** | AIV | `CheevjHer2kEpilogue<N>`（`cheevj_her2k.hpp:93-…`） | 64×64 tile，`(i,j)` 与 `(j,i)` 成对写 | O(n²) |
| 6 | 收尾 / 边界 | `cheevj_fixed_finalize_kernel`，`cheevj_finalize_kernel.cpp:64` | **32** | AIV | `CheevjE2EFinalize<N>`（`cheevj_e2e_fixed.hpp:247-460`） | 把 d、e 写回 `matrixReal/Imag` 三对角位置；Gershgorin 上下界写 `bounds[0..1]` | O(n) |
| 7 | **Sturm 二分** | `cheevj_fixed_sturm_kernel`，`cheevj_sturm_kernel.cpp:54` | **n/64**（512→8，2048→32） | AIV | `CheevjTridiagSturm`（`cheevj_tridiag_sturm.hpp:43-365`） | 读 `diagonal[n]`、`offDiagonal[n-1]`、`bounds[2]`；写 `eigenvalues[n]` + low/high 窗口 | O(n · rounds · n/64) ⇒ **O(n²·24/64)** |
| 8 | **三对角逆迭代** | `cheevj_fixed_tridiag_inverse_kernel`，`cheevj_vector_kernel.cpp:46` | **32**，按波次 `waveStart += 256` | AIV | `CheevjTridiagInverseIteration`（`cheevj_tridiag_inverse.hpp:39-349`） | 输出 `tridiagonalEigenvectorsRowMajor`：**每一行是一个特征向量**（Z 转置存储） | O(n²/32) / 波次 × 2 次迭代 |
| 9 | **反向变换** | `cheevj_fixed_backtransform_kernel`，`cheevj_backtransform_kernel.cpp:71` | **32** | AIV | `CheevjE2EN512JobzVBacktransform`（`cheevj_jobzv_assembly.hpp:66-…`）；1024/2048 → `CheevjStreamedJobzVBacktransform`（`cheevj_jobzv_streamed.hpp:36-181`） | 读 `reflector*` (n×n)、`tau*`；写 `eigenvectorReal/Imag` | **O(n³/32)** ← 向量链路的绝对瓶颈 |
| 10 | 排序 / 裁剪 / 正交修复 | host，`cheevj_host.cpp:1398-1408` | — | CPU | `SortPaddedEigenpairs` / `CropPaddedEigenvectors` / `CorrectPaddedEigenvectors` | — | O(n log n) + O(n³) 最坏 |

启动顺序的完整证据在 `cheevj_kernel.cpp:432-463`（panel 循环 `for (panelStart = 0; panelStart < n; panelStart += panelSize)`，panel 内 finish 后立刻 her2k + epilogue），以及 `:453-461`（finalize → sturm → vectors）。

**关键结构事实**：
- 阶段之间**没有任何设备内跨核同步**，全部靠"上一个 kernel 跑完"（`cheevj_e2e_fixed.hpp:124-125` 注释原文：`// Kernel completion is the inter-stage barrier.  Clearing here (as opposed to host memset) keeps every panel transition stream ordered.`）。
- 每个固定形状 kernel 都声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`（`cheevj_kernel.cpp:193`、`:227`、`cheevj_panel_kernel.cpp:40`、`cheevj_sturm_kernel.cpp:28`、`cheevj_vector_kernel.cpp:29`、`cheevj_backtransform_kernel.cpp`、`cheevj_finalize_kernel.cpp`），唯一例外是 `#4` 的 cube kernel（`__DAV_C220_CUBE__` 分支）。
- 每个"参与者固定"的内核都做入口校验并早退，防止 host 误配 block 数导致 `SyncAll` 死锁：`if (AscendC::GetBlockNum() != CHEEVJ_HH_PERSISTENT_PARTICIPANTS || block < 0 || ...) return;`（`cheevj_householder_fixed.hpp:127`、`:219`、`:345`；`cheevj_tridiag_vectors_fixed_impl.inc:62`；`cheevj_jobzv_streamed.hpp:37`；`cheevj_tridiag_vectors.hpp:177`）。**迁移时必须照抄这个早退**。

### 1.3 GM 工作区布局（固定路径）

两段一次性 `aclrtMalloc`：

- `matrixWorkspace` = **6 个 n² 平面**（`real, imag, packedReal, packedImag, updateReal, updateImag`），见 `cheevj_fixed_host.inc:192-203`，总量 `6*n*n*4B`（`:179`）。n=512 → 6 MB；n=256 → 1.5 MB。
- `auxiliaryWorkspace` = `7*panelBytes + 6*vectorBytes + panelWorkspaceBytes + barrierBytes + boundsBytes`（`:323-324`，向量路径另加 2 个 n² 反射子平面 + command，`:1217-1218`）。其中
  - `panelBytes = n*32*4B`（`CHEEVJ_FIXED_PANEL_WIDTH=32`，`cheevj_host.cpp:69`）
  - `vectorBytes = n*4B`
  - `panelWorkspaceBytes = (4*16*n + 2*n)*4B`（`cheevj_fixed_host.inc:170`，`CHEEVJ_FIXED_PANEL_SIZE=16` 是 2048 形状的上界，`:159-161` 有 `static_assert` 绑定）
  - `barrierBytes = 33*16*4B`（`:165`，`CHEEVJ_FIXED_PANEL_PARTICIPANTS=33`，`cheevj_host.cpp:71`）
- 别名（重要，容易踩）：`cheevj_fixed_kernel_do` 把 `matrix.real` 当"三对角特征向量缓冲"，把 `matrix.imag`/`matrix.packedReal` 当反变换输出（`cheevj_fixed_host.inc:390-397` 的实参顺序）。即**输入矩阵工作区在管线后段被复用**。

---

## 2. 并行度与跨核同步（本报告最重要的一节）

### 2.1 三种机制，逐一给逐字代码

#### (a) `AscendC::SyncAll<true>` —— GM 上的软件栅栏（唯一真正的"全局栅栏"）

全部 5 个调用点：

| 文件:行 | Participants | 用途 |
|---|---|---|
| `cheevj_householder_n512_impl_part1.inc:103` | `CHEEVJ_HH_PERSISTENT_PARTICIPANTS`=33 | n=512 面板 4 步流水 |
| `cheevj_householder_n1024_impl_part1.inc:58` | `CHEEVJ_HH_N1024_STREAMED_PARTICIPANTS`=17 | n=1024 面板 |
| `cheevj_householder_n2048_impl_part1.inc:104` | `CHEEVJ_HH_N2048_STREAMED_PARTICIPANTS` | n=2048 面板 |
| `cheevj_tridiag_vectors_fixed_impl.inc:105` | `Participants`=33 | QL/旋转阶段（死代码） |
| `cheevj_tridiag_vectors_n2048_impl.inc:19` | `CHEEVJ_TRIDIAG2048_PARTICIPANTS`=33 | 同上 |

n=512 面板栅栏，逐字（`src/cheevj/kernel/cheevj_householder_n512_impl_part1.inc:100-105`）：

```cpp
    __aicore__ inline void PanelBarrier(const AscendC::LocalTensor<int32_t> &barrierLocal)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>(barrierGlobal, barrierLocal, CHEEVJ_HH_PERSISTENT_PARTICIPANTS);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
```

注意 `<true>` 模板参数 = "使用 GM 后备的 barrier"（`barrierGlobal` 为 `GlobalTensor<int32_t>`，`barrierLocal` 为 UB 中 `PARTICIPANTS*8` 个 int32，`CHEEVJ_HH_PERSISTENT_BARRIER_INTS = 33*8`，`cheevj_householder_fixed.hpp:44`）。**使用前提**：kernel 的 block 数必须**精确等于** Participants，且 barrier GM 必须先清零（`cheevj_e2e_fixed.hpp:134` 用 `ClearPlane(barrierWorkspaceGlobal, barrierInts, ...)`，`barrierInts = 33*8`/`33*16` 见 `:108`）。

同一函数在 QL 阶段被"调用点补完"（C 语言层面把函数体拆到两个 `.inc` 段）——`cheevj_tridiag_common.inc:113-115` 只写了前半：

```cpp
    __aicore__ inline void CommandBarrier(const AscendC::LocalTensor<int32_t> &barrierLocal)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
```

后半在 `cheevj_tridiag_vectors_fixed_impl.inc:102-107`：

```cpp
#define CHEEVJ_TRIDIAG_COMMON_SECTION 5
#include "cheevj_tridiag_common.inc"
#undef CHEEVJ_TRIDIAG_COMMON_SECTION
        AscendC::SyncAll<true>(barrierGlobal, barrierLocal, Participants);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
```

（这是该工程的 `.inc` 分段惯用法，不是语法错误；迁移时不要模仿，直接写完整函数。）

**控制者/工作者模型**（Householder 与 QL 共用）：`block 0` 是 controller，`block 1..N-1` 是 worker。
- 面板：`if (block == 0) BuildReflector(step);` → `PanelBarrier` → worker 各算自己 16 行的 `A·v` → `PanelBarrier` → `if (block==0) CorrectAndFormW(step);`（`cheevj_householder_common.inc:351-362` + `cheevj_householder_n512_impl_part1.inc:89-93`）。
- QL：`if (block == 0) ControllerProcess(...) else WorkerProcess((block-1)*RowsPerWorker, ...)`（`cheevj_tridiag_vectors_fixed_impl.inc:86-93`）。

#### (b) `CrossCoreSetFlag<0x2, PIPE_MTE3|PIPE_FIX>` / `CrossCoreWaitFlag` —— AIC↔AIV 事件

用于混合 launch（`KERNEL_TASK_TYPE_MIX_AIC_1_2`）中 cube 与 vector 的握手。**AIC 侧只置位、AIV 侧只等待（或反之）**，`0x2` 表示"本次 launch 内的 AIC/AIV 互投"，flagId 用 ping-pong 对做双缓冲。

逐字（`src/cheevj/kernel/cheevj_panel_update.hpp:401-429`）：

```cpp
    __aicore__ inline void PublishPackedPanelToCube()
    {
        CheevjPanelCleanEntireDataCache();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(packReadyFlag);
    }

    __aicore__ inline void WaitPackedPanel()
    {
        AscendC::CrossCoreWaitFlag(packReadyFlag);
    }

    __aicore__ inline void PublishCubeGemmDone()
    {
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(gemmDoneFlag);
    }

    __aicore__ inline void WaitCubeGemmDone()
    {
        AscendC::CrossCoreWaitFlag(gemmDoneFlag);
    }
```

（`packReadyFlag = CHEEVJ_PANEL_PACK_READY_FLAG = 0x0`、`gemmDoneFlag = CHEEVJ_PANEL_GEMM_DONE_FLAG = 0x1`，`cheevj_panel_update.hpp:34-35`。）

**注意 `PIPE_MTE3` vs `PIPE_FIX` 的选择是有意义的**：置位点必须挂在"数据真正可见"的那条流水上——AIV 打包结果经 MTE3（UB→GM）落地后用 `PIPE_MTE3`；CUBE 结果经 FIX（CO1→GM）落地后用 `PIPE_FIX`。写反了就是偶发数据竞争。

AIV 侧完整握手（`cheevj_stage_block_panel_impl_part2.inc:23-29`）：

```cpp
        PackPairRightTransposeRows(pair, localDim, slotIndex, rowBegin, rowEnd, matrixReal, matrixImag);
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x2, PIPE_MTE3>(CHEEVJ_STAGE_PANEL_PACK_READY_FLAG);
        CrossCoreWaitFlag(CHEEVJ_STAGE_PANEL_GEMM_DONE_FLAG);
        ScatterPairRightTransposeRows(pair, localDim, rowBegin, rowEnd, outputReal, outputImag, ...);
```

ping-pong 版（`cheevj_stage_block_panel_public.inc:406-416`）：

```cpp
            CrossCoreSetFlag<0x2, PIPE_FIX>(bufferIndex == 0 ? CHEEVJ_STAGE_PANEL_GEMM_DONE_FLAG
                                                            : CHEEVJ_STAGE_PANEL_GEMM_DONE_FLAG_PONG);
```

#### (c) `CrossCoreSetFlag<0x0, PIPE_MTE3>(0x2)` —— "全 AIV 栅栏"的轻量替代

`src/cheevj/kernel/cheevj_workspace.hpp:71-78`（全仓最高频的同步原语，分块 Jacobi 每条 stage 至少要 2 次）：

```cpp
__aicore__ inline void CheevjWorkspaceSync()
{
#ifdef __DAV_C220_VEC__
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x2);
    CrossCoreWaitFlag(0x2);
#endif
}
```

`0x0` 模式 = **AIV 全核同步**（官方 `CrossCoreSetFlag(ISASI)` 原文："对于 AIV 场景，**同步所有的 AIV 核**"；官方样例 `SCENARIO_NUM=0` 亦写明"纯 Vector 计算场景（16 个 AIV）mode0（**AIV 全核同步**）"）。
⚠️ **本行原写"同一 AIV 物理簇内互相可见的同步"，是错的，已于 2026-11-03 按官方原文更正**（详见 `W571_SYNC_ORCH.md` §3.1）。
`0x2` 才是 AIC↔AIV；这里 flagId 借用 `0x2`。它比三参软 `SyncAll` 轻（**只有 2 条硬件指令**：`ffts_cross_core_sync` + `wait_flag_dev`），但**不保证 GM 全局可见性**（所以数据必须已 cache-clean）。配套的 `DataCacheCleanAndInvalid` 就是补这个洞。

#### (d) `DataCacheCleanAndInvalid` —— 显式 3 处

```cpp
// cheevj_panel_update.hpp:47-54
__aicore__ inline void CheevjPanelCleanEntireDataCache()
{
    Cheevj::GlobalTensorBoot...
    DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE>(cacheGlobal);
}
```
以及细粒度单行版（`cheevj_jacobi_large_impl_part2.inc:203-204`）：
```cpp
        DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(control[0]);
        DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(control[8]);
```

#### (e) `SetSyncBaseAddr` —— 每个 kernel 必写的"同步基址"

`cheevj_kernel.cpp:137`：`SetSyncBaseAddr((unsigned long)sync);`（通用内核；`sync` 是 host 传入的 GM 地址）。固定形状内核不需要——它们用的是 `SyncAll<true>(barrierGlobal, ...)` 的显式 GM buffer。

#### (f) 隐式同步：kernel 边界 + `PipeBarrier`

- 阶段间：不同 `<<<>>>` 顺序入流（§1.2 已述）。
- 核内：`PipeBarrier<PIPE_V>` / `<PIPE_ALL>` 共 **~hundreds 处**（Sturm 单轮就有 8 处，`cheevj_tridiag_sturm.hpp:118-129`）。这是该代码风格的显著特征，也是性能税（§7.3 讨论）。

### 2.2 全部跨核 API 调用点（`src/cheevj` 内 `grep` 全量，共 **32 处**）

| 机制 | 调用点数 | 分布（文件:行） |
|---|---|---|
| `AscendC::SyncAll<true>` | **5** | 见 §2.1(a) 表（householder ×3、tridiag_vectors ×2） |
| `CrossCoreSetFlag<0x2, …>` | **10** | `cheevj_panel_update.hpp:406,420`；`cheevj_stage_block_panel_impl_part2.inc:25,190,231`；`cheevj_stage_block_panel_public.inc:158,203,246,410,414` |
| `CrossCoreWaitFlag(...)` | **12** | `cheevj_panel_update.hpp:413,427`；`part2:26,203,232`；`public:159,181,266,313,344,380` |
| `CrossCoreSetFlag<0x0,…>`（+ 配对的 `CrossCoreWaitFlag`） | **1 处 set / 含在上面 12 里** | `cheevj_workspace.hpp:75-76`（`CheevjWorkspaceSync`） |
| `DataCacheCleanAndInvalid` | **3** | `cheevj_panel_update.hpp:52`；`cheevj_jacobi_large_impl_part2.inc:203-204` |
| `SetSyncBaseAddr` | **1** | `cheevj_kernel.cpp:137` |
| **合计** | **32** | 按文件：`stage_block_panel_public.inc` 11、`stage_block_panel_impl_part2.inc` 6、`panel_update.hpp` 5、3 个 householder 面板各 1、`tridiag_vectors_fixed_impl.inc` 1、`tridiag_vectors_n2048_impl.inc` 1、`workspace.hpp` 2、`jacobi_large_impl_part2.inc` 2、`kernel.cpp` 1 |

> `set` 比 `wait` 少 2 处是因为 `cheevj_stage_block_panel_public.inc:181` 是"等上一轮 ping 的完成"（配对的 set 在 cube 侧的另一段 `.inc` 里），以及 `workspace.hpp:75-76` 的 set 用的是 `0x0` 模板参数（上表单独计 1）。这也说明**flag 必须成对核对，不能只看单侧计数**。

**没有**：GM 自旋锁（`while (flag)` 轮询只出现在 QL 的 worker 命令循环里，而那个循环的第一句就是 `CommandBarrier`，本质还是 `SyncAll`）、原子加计数器、`SyncData`、`InterCoreSync`、`AscendC::GetSubBlockIdx`（只有 `GetSubBlockNum`）。

### 2.3 各阶段的核数 / 分片算术（可直接照抄的表）

| 阶段 | 启动 block 数 | 每核分片公式 | 证据 |
|---|---|---|---|
| prepare | 32 | `for (row = block; row < trailing; row += blocks)`，行归属 `row % blocks`，无栅栏（注释 `:136-137` 明确说明无需跨核同步） | `cheevj_e2e_fixed.hpp:141-147` |
| finalize | 32 | `for (row = block; row < MatrixN; row += blocks) RebuildRow(row);`，block 0 额外算 Gershgorin | `cheevj_e2e_fixed.hpp:296-303` |
| panel (512) | **33** | block 0 = controller；block k∈[1,32] 负责 `(k-1)*16 .. +15` 行（`ROWS=16, ROW_WORKERS=32`） | `cheevj_householder_fixed.hpp:36-43` |
| panel (1024) | **17** | block k∈[1,16]，每块 `ROWS=16`，4 波（`WAVES=4`） | `cheevj_householder_fixed.hpp:151-167` |
| her2k GEMM | **16** | `tileCol = task/activeRowTiles; tileRow = task%…; task += blocks`，tile=128×128 | `cheevj_her2k.hpp:65-79` |
| her2k epilogue | **48** | 上三角 tile 序 `(tileCol+distance, tileCol)`，`ordinal % GetBlockNum() == GetBlockIdx()` | `cheevj_her2k.hpp:129-141` |
| finalize | 32 | 见上 | `cheevj_finalize_kernel.cpp:29` |
| **Sturm** | **`n/64`** | `firstEigenIndex = GetBlockIdx()*CHEEVJ_STURM_LANES`，`validLanes = min(n-firstEigenIndex, 64)` | `cheevj_sturm_kernel.cpp:53`；`cheevj_tridiag_sturm.hpp:94-100` |
| **逆迭代** | **32** | `firstColumn = waveStart + block*8`，`validColumns = clamp(n-firstColumn, ≤8)`；host 侧 `for (waveStart = 0; waveStart < n; waveStart += 256)` | `cheevj_vector_kernel.cpp:44-48`；`cheevj_tridiag_inverse.hpp:88-97` |
| **反变换** | **32** | `columnBegin = block*16`（512）；streamed 版 `(wave*Workers + block)*ColumnsPerWave` | `cheevj_jobzv_assembly.hpp:70-…`；`cheevj_jobzv_streamed.hpp:51` |
| Jacobi staged（不可达） | `GetBlockNum()*GetSubBlockNum()` | `pairIndex = waveStart + GetBlockIdx()`；`panelSlotIndex = GetBlockIdx()/GetSubBlockNum()`，`panelLane = GetBlockIdx()%GetSubBlockNum()` | `cheevj_stage_block_jacobi16.hpp:213-228`、`:268-272` |

混合 launch 下 AIV 侧的 worker 数/编号约定（两个函数是配套契约，`cheevj_workspace.hpp:55-69`）：

```cpp
__aicore__ inline int CheevjWorkspaceWorkerCount()
{
#ifdef CHEEVJ_ENABLE_MIXED_AIV_WORKER_COUNT
    // A mixed 1:2 launch uses one block count per AIC and two AIV sub-blocks.
    return GetBlockNum() * GetSubBlockNum();
#else
    return GetBlockNum();
#endif
}

__aicore__ inline int CheevjWorkspaceWorkerIndex()
{
    // On the AIV side of a mixed launch GetBlockIdx() is already flattened.
    return GetBlockIdx();
}
```

即：`KERNEL_TYPE_MIX_AIC_1_2` 下 block 数按 AIC 计，AIV 实际有 2×，且 AIV 侧 `GetBlockIdx()` **已经是展平后的 0..2N−1**。迁移用 `KERNEL_TYPE_AIV_ONLY` 时可忽略这一层。

### 2.4 迁移时必须复刻的 6 条同步纪律

1. `SyncAll<true>` 的 Participants 必须与 block 数**精确相等**，且所有参与者都必须执行到同一次 `SyncAll`（不能有分支跳过）。
2. barrier GM 必须在 kernel 内先清零（官方选择在 prepare kernel 里清，而不是 host memset，理由是 stream 顺序，`cheevj_e2e_fixed.hpp:124-134`）。
3. barrier 的 GM 长度 = `Participants*8` 个 int32（512 形状）或 `*16`（1024/2048），见 `cheevj_householder_fixed.hpp:44`、`:167`；host 侧按 `33*16` 上界分配（`cheevj_fixed_host.inc:165`）。
4. 每个固定参与者内核入口都要 `if (GetBlockNum() != PARTICIPANTS) return;`。
5. `CrossCoreSetFlag` 的第二个模板参数要匹配数据落地流水（AIV 写 GM → `PIPE_MTE3`；CUBE 写 GM → `PIPE_FIX`）。
6. 跨核可见的 GM 数据，要么走 `SyncAll<true>`（GM barrier 自带 flush 语义），要么显式 `DataCacheCleanAndInvalid`（`ENTIRE_DATA_CACHE` 或 `SINGLE_CACHE_LINE + CACHELINE_OUT`）。

---

## 3. Sturm 二分（阶段 7）

### 3.1 常量

`src/cheevj/kernel/cheevj_tridiag_sturm.hpp:31-38`：

| 常量 | 值 | 作用 |
|---|---|---|
| `CHEEVJ_STURM_MAX_N` | 2048 | UB 缓冲上限（`diagonalBuf`/`offDiagonalBuf` 各 2048 float） |
| `CHEEVJ_STURM_LANES` | **64** | 一个 AIV 同时处理的特征值数 = 一条向量指令的 lane 数 |
| `CHEEVJ_STURM_COEFFICIENT_BATCH` | **8** | 一次 `Brcb` 把 8 个 d/e 摊成 8 个 32B 块 |
| `CHEEVJ_STURM_FP32_MANTISSA_ROUNDS` | **24** | 二分上限轮数（fp32 尾数 23+隐含位） |
| `CHEEVJ_STURM_ZERO_PIVOT_BIAS` | **1.0e-20f** | 零主元偏置（`Subtract` 后 0 变 −1e-20，下一次除法不会 inf） |

调用点把轮数硬编码为 32（`cheevj_sturm_kernel.cpp:44`）：`sturm.Init(..., n, lower, upper, 32)`，实际生效 `Min(32, 24) = 24`（`:115`）。

### 3.2 特征值 ↔ lane 的分配

```cpp
// cheevj_tridiag_sturm.hpp:94-100
        const int firstEigenIndex = static_cast<int>(AscendC::GetBlockIdx()) * CHEEVJ_STURM_LANES;
        if (matrixOrder <= 0 || matrixOrder > CHEEVJ_STURM_MAX_N || firstEigenIndex >= matrixOrder ||
            iterationCount <= 0)
        {
            return;
        }
        const int validLanes = Min(matrixOrder - firstEigenIndex, CHEEVJ_STURM_LANES);
```
lane `t`（`t = 0..63`）负责**第 firstEigenIndex+t 小的特征值**（`target = firstEigenIndex + t`，由 `CreateVecIndex` + `Cast` 生成，`cheevj_tridiag_sturm.hpp:206-209`）。初始区间 = 全谱 Gershgorin 区间 `[lower, upper]`（`Duplicate`，`:210-211`）。
**这条"eigen-index = lane"的约定直接给出升序特征值，因此设备端不需要排序**（这是固定路径不做设备排序的原因）。

### 3.3 二分主循环：每轮 6 条向量指令

```cpp
// cheevj_tridiag_sturm.hpp:112-136
        // More than 24 full-range bisections cannot refine an FP32 endpoint:
        // the midpoint has exhausted its mantissa.  Avoid re-running the O(n)
        // Sturm recurrence after the endpoints have become bit-identical.
        const int effectiveIterations = Min(iterationCount, CHEEVJ_STURM_FP32_MANTISSA_ROUNDS);
        for (int round = 0; round < effectiveIterations; ++round)
        {
            AscendC::Add(lambda, low, high, CHEEVJ_STURM_LANES);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(lambda, lambda, 0.5f, CHEEVJ_STURM_LANES);
            AscendC::PipeBarrier<PIPE_V>();

            CountLessThan(lambda, count);
            // count(lambda) <= k means lambda is still below eigenvalue k.
            AscendC::Compare(mask, count, target, AscendC::CMPMODE::LE, CHEEVJ_STURM_LANES);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(low, mask, lambda, low, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, CHEEVJ_STURM_LANES);
            AscendC::Select(high, mask, high, lambda, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, CHEEVJ_STURM_LANES);
            AscendC::PipeBarrier<PIPE_V>();
        }
```
即：`λ = (lo+hi)/2`（2 条）→ `CountLessThan`（Sturm 计数，O(n)）→ `mask = (count <= target)`（1 条）→ `lo/hi` 两路 `Select`（2 条）。**收敛判据不是残差，而是固定 24 轮**（理由写在注释里：fp32 端点已退化到同一 bit 模式）。结束后取中点写回（`:132-136`）。

### 3.4 Sturm 计数：每行 6 条向量指令 + 符号位计数

```cpp
// cheevj_tridiag_sturm.hpp:325-350
    __aicore__ inline void CountLessThan(const AscendC::LocalTensor<float> &lambda,
                                         const AscendC::LocalTensor<float> &count)
    {
        auto countInt = countIntBuf.Get<int32_t>();
        AscendC::Duplicate(countInt, static_cast<int32_t>(0), CHEEVJ_STURM_LANES);
        AscendC::PipeBarrier<PIPE_V>();

        // All hot instructions process exactly one FP32 vector.  Setting the
        // Normal mask once avoids the Counter-mode setup/restore emitted by
        // every calCount overload, which dominated the measured scalar pipe.
        AscendC::SetMaskNorm();
        AscendC::SetVectorMask<float>(CHEEVJ_STURM_LANES);
        if (matrixOrder == 512)
        {
            CountLessThanFixed512(lambda, countInt);
        }
        else
        {
            CountLessThanGeneric(lambda, countInt);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast<float, int32_t, false>(count, countInt, AscendC::RoundMode::CAST_NONE, AscendC::MASK_PLACEHOLDER,
                                             1, {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ResetMask();
    }
```

递推核（`pivot` 是三对角 LDL 的 Sturm 序列主元，`q_i = e_i²/pivot_i`）：

```cpp
// cheevj_tridiag_sturm.hpp:252-280
    __aicore__ inline void ProcessFirstRow(...)
    {
        auto pivot = pivotBuf.Get<float>();
        auto diagonalBroadcast = diagonalBroadcastBuf.Get<float>();
        AscendC::Sub<float, false>(pivot, diagonalBroadcast, lambda, AscendC::MASK_PLACEHOLDER, 1, {1, 0, 1, 8, 0, 8});
        AscendC::PipeBarrier<PIPE_V>();
        FinishPivot(pivot, count);
    }

    __aicore__ inline void ProcessRegularRow(..., int coefficientSlot)
    {
        ...
        AscendC::Div<float, false>(quotient, edgeBroadcast[coefficientOffset], pivot, AscendC::MASK_PLACEHOLDER, 1,
                                   {1, 0, 1, 8, 0, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<float, false>(pivot, diagonalBroadcast[coefficientOffset], lambda, AscendC::MASK_PLACEHOLDER, 1,
                                   {1, 0, 1, 8, 0, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<float, false>(pivot, pivot, quotient, AscendC::MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        FinishPivot(pivot, count);
    }
```

`{1,0,1,8,0,8}` 里的 `srcBlkStride=0` 是"把 `edgeBroadcast[k*8]` 这一个 32B 块广播到全部 64 lane"的技巧（`Brcb` 已经把 8 个系数摊成 8 个连续块，`cheevj_tridiag_sturm.hpp:215-227`）：

```cpp
        // One Brcb turns eight adjacent coefficients into eight aligned
        // 32-byte blocks.  A level-0 binary instruction can broadcast any
        // one of those blocks over all 64 lanes with srcBlkStride=0.
        AscendC::Brcb(diagonalBroadcast, diagonal[rowBase], 1, {1, 8});
        AscendC::Brcb(edgeBroadcast, offDiagonalSquared[rowBase], 1, {1, 8});
```

主元符号计数（3 条指令完成 +1/0，取代老式 `Compare+Select+Muls+Adds`）：

```cpp
// cheevj_tridiag_sturm.hpp:229-250
    __aicore__ inline void AccumulatePivotSign(const AscendC::LocalTensor<float> &pivot,
                                               const AscendC::LocalTensor<int32_t> &count)
    {
        auto pivotBits = pivot.ReinterpretCast<uint32_t>();
        auto signBits = signBuf.Get<uint32_t>();
        auto sign = signBits.ReinterpretCast<int32_t>();
        // IEEE-754 puts the sign in bit 31.  Extracting it directly replaces
        // Duplicate + Compare + Select + Muls + Adds in the old count path.
        AscendC::ShiftRight<uint32_t, false>(signBits, pivotBits, static_cast<uint32_t>(31), AscendC::MASK_PLACEHOLDER,
                                             1, {1, 1, 8, 8}, false);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<int32_t, false>(count, count, sign, AscendC::MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
    }

    __aicore__ inline void FinishPivot(...)
    {
        AscendC::Adds<float, false>(pivot, pivot, -CHEEVJ_STURM_ZERO_PIVOT_BIAS, AscendC::MASK_PLACEHOLDER, 1,
                                    {1, 1, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AccumulatePivotSign(pivot, count);
    }
```

### 3.5 (d, e) 的存放与预处理

`LoadTridiagonal`（`cheevj_tridiag_sturm.hpp:169-197`）：`d` 直接搬入 `diagonalBuf[n]`；`e` **左补 1 个零元素**（`DataCopyPadExtParams<float>{true, 1, rightPadding, 0.0f}`），使 `offDiagonal[row]` 恰好是 `e_{row-1}`；随后**整数组预平方**：

```cpp
            // The recurrence uses e_i^2.  Squaring the complete array once
            // replaces one Mul in every row of every bisection round.
            AscendC::Mul(offDiagonal, offDiagonal, offDiagonal, alignedOrder);
```
右边距按 `COEFFICIENT_BATCH=8` 对齐（`:173-175`），保证 `Brcb` 读到的是有效块。

### 3.6 输出

`StoreResult(firstEigenIndex, validLanes, lambda, low, high)`（`cheevj_tridiag_sturm.hpp:352-365`）写 `eigenvalues[firstEigenIndex..]`（升序，天然有序），并把 `low/high` 窗口写回独立 GM 工作区——**纯诊断/可续算接口，主链路不再使用**（`cheevj_sturm_kernel.cpp:50-56` 的签名里 `lowWorkspace/highWorkspace` 由 host 分配，`cheevj_host.cpp:1217-1218`）。

### 3.7 代价

- 每轮：`n/8` 次 `BroadcastCoefficientBatch`（2 `Brcb`）× 8 行 × 6 条 = **`n/8 × 50 ≈ 6.25n`** 条向量指令；× 24 轮 ⇒ **≈ 150n 条/AIV**（n=256：3.8 万；n=512：7.7 万）。
- 关键：**该代价与"一个 AIV 管多少特征值"无关**（64 个特征值完全 SIMD 并行），因此 n=256 只需要 `ceil(256/64)=4` 个 block，其余 AIV 空闲。
- 附带成本：`PipeBarrier<PIPE_V>` 共 `24 × n × 3 ≈ 72n` 次（n=256：1.8 万次），**比算术指令还多**。迁移时的第一条优化：把 8 行一批改成"算完一批再打栅栏"（`PipeBarrier` 从每行 3 次降到每批 1 次，理论省 ~2/3 的同步税）。

---

## 4. 三对角逆迭代（阶段 8）

### 4.1 常量

`src/cheevj/kernel/cheevj_tridiag_inverse.hpp:31-37`：

| 常量 | 值 | 作用 |
|---|---|---|
| `CHEEVJ_TRIDIAG_INVERSE_MAX_N` | 2048 | UB 上限 |
| `CHEEVJ_TRIDIAG_INVERSE_COLUMNS` | **8** | 一个 worker 一次解 8 列（占 8 个 lane ⇒ 只用 1/8 向量宽度） |
| `CHEEVJ_TRIDIAG_INVERSE_WORKERS` | **32** | 启动 block 数 |
| `CHEEVJ_TRIDIAG_INVERSE_WAVE_COLUMNS` | **256** | = 8×32，host 每波 256 列（`cheevj_vector_kernel.cpp:44`） |
| `CHEEVJ_TRIDIAG_INVERSE_COEFFICIENT_BATCH` | 8 | `Brcb` 批宽 |
| `CHEEVJ_TRIDIAG_INVERSE_SHIFT_SCALE` | **1.0e-5f** | 相对位移系数 |
| `CHEEVJ_TRIDIAG_INVERSE_PIVOT_BIAS` | **1.0e-20f** | 主元偏置 |

### 4.2 主流程（含迭代次数、位移、初值）

```cpp
// cheevj_tridiag_inverse.hpp:78-112
    __aicore__ inline void Process()
    {
        const int block = static_cast<int>(AscendC::GetBlockIdx());
        if (matrixOrder <= 0 || matrixOrder > CHEEVJ_TRIDIAG_INVERSE_MAX_N || block < 0 ||
            block >= CHEEVJ_TRIDIAG_INVERSE_WORKERS)
        {
            return;
        }

        const int firstColumn = firstWaveColumn + block * CHEEVJ_TRIDIAG_INVERSE_COLUMNS;
        int validColumns = matrixOrder - firstColumn;
        if (validColumns > CHEEVJ_TRIDIAG_INVERSE_COLUMNS)
        {
            validColumns = CHEEVJ_TRIDIAG_INVERSE_COLUMNS;
        }
        if (validColumns <= 0)
        {
            return;
        }

        LoadCoefficients();
        PrepareShifts(firstColumn, validColumns);
        PrepareStartVectors(firstColumn, validColumns);
        // Two refinements close the 512/1024 orthogonality gap.  The 2048
        // backend needs additional refinement for low-projection dense inputs.
        const int iterations = matrixOrder == 2048 ? 5 : 2;
        for (int iteration = 0; iteration < iterations; ++iteration)
        {
            SolveShiftedBatch(validColumns);
            NormalizeBatch(validColumns);
        }
        StoreColumns(firstColumn, validColumns);
    }
```

位移：`σ_k = λ_k + (1+|λ_k|)·s`，`s = 1e-5`（n≥1024 时 `1e-6`）：

```cpp
// cheevj_tridiag_inverse.hpp:138-141, 196-211
    __aicore__ inline float ShiftScale() const
    {
        return matrixOrder >= 1024 ? 1.0e-6f : CHEEVJ_TRIDIAG_INVERSE_SHIFT_SCALE;
    }
    ...
    __aicore__ inline void PrepareShifts(int firstColumn, int validColumns)
    {
        AscendC::Adds(shift, eigenvalues[firstColumn], 0.0f, validColumns);
        AscendC::Abs(temp, shift, validColumns);
        AscendC::Adds(temp, temp, 1.0f, validColumns);
        AscendC::Muls(temp, temp, ShiftScale(), validColumns);
        AscendC::Add(shift, shift, temp, validColumns);
    }
```

初值：n≠2048 时全 1 向量 + 在 `seedRow=(firstColumn+localColumn)%n` 再置 1（避免"与某特征向量正交投影为 0"）；n=2048 时用确定性哈希 `row*2654435761U ^ col*2246822519U` 生成 ±1 稠密初值（`:143-178`，注释 `:150-151`）。

### 4.3 Thomas 求解的向量化（一次 8 列）

```cpp
// cheevj_tridiag_inverse.hpp:256-304
    __aicore__ inline void SolveShiftedBatch(int validColumns)
    {
        for (int rowBase = 0; rowBase < matrixOrder; rowBase += CHEEVJ_TRIDIAG_INVERSE_COEFFICIENT_BATCH)
        {
            BroadcastBatch(rowBase);
            const int rows = ...;
            for (int slot = 0; slot < rows; ++slot)
            {
                const int row = rowBase + slot;
                const int rowOffset = row * CHEEVJ_TRIDIAG_INVERSE_COLUMNS;
                AscendC::Sub(denominator, diagonalBroadcast[slot * 8], shift, validColumns);
                if (row > 0)
                {
                    const int previousOffset = (row - 1) * CHEEVJ_TRIDIAG_INVERSE_COLUMNS;
                    auto previousEdge =
                        slot == 0 ? edgePrevious[56] : edgeCurrent[(slot - 1) * CHEEVJ_TRIDIAG_INVERSE_COLUMNS];
                    AscendC::Mul(temp, previousEdge, cPrime[previousOffset], validColumns);
                    AscendC::Sub(denominator, denominator, temp, validColumns);
                    AscendC::Mul(temp, previousEdge, work[previousOffset], validColumns);
                    AscendC::Sub(work[rowOffset], work[rowOffset], temp, validColumns);
                }
                AscendC::Adds(denominator, denominator, CHEEVJ_TRIDIAG_INVERSE_PIVOT_BIAS, validColumns);
                AscendC::Div(work[rowOffset], work[rowOffset], denominator, validColumns);
                if (row + 1 < matrixOrder)
                {
                    AscendC::Div(cPrime[rowOffset], edgeCurrent[slot * 8], denominator, validColumns);
                }
            }
        }

        BackSubstituteBatch(cPrime, work, temp, validColumns);   // 逆序回代，2 条指令/行
    }
```

要点：
- `work` 布局 `[row][8 列]`，通道维在内（stride 8），因此**一条 64-lane 指令只用到 8 个 lane**（利用率 12.5%）。这是该阶段最主要的效率损失；迁移到 f32 n=256 时可直接把 `COLUMNS` 提到 32 或 64（8 列 → 64 列，同一条指令满载），潜在 8× 提升。
- **无选主元**：`Adds(denominator, +1e-20)` 把"主元恰为 0"变成"极小负主元"，随后 `Div` 得到巨大中间值——不是数值上稳健的做法，而是"在 fp32 下刚好不炸"的工程折中。
- **无重正交化**（全文件无 MGS/QR）。正交性靠 2 次（或 5 次）独立移位求解 + 归一化。对 n=256 f32、特征值间隔正常的情形足够；**特征值重根/近重根时会退化**（这是官方也必须靠 host `CorrectPaddedEigenvectors` 兜底的原因，`cheevj_host.cpp:1361-1374`）。
- `NormalizeBatch`（`:306-328`）：逐行累加平方（`Mul`+`Add` 各 n 次）→ `Sqrt` → 逐行 `Div`，共 `2n+1` 条指令。

### 4.4 输出布局（转置存储，极易搞错）

```cpp
// cheevj_tridiag_inverse.hpp:330-348
    __aicore__ inline void StoreColumns(int firstColumn, int validColumns)
    {
        AscendC::CreateVecIndex(signedIndex, 0, static_cast<uint32_t>(matrixOrder));
        AscendC::ShiftLeft(index, index, static_cast<uint32_t>(5), matrixOrder);   // ×32B = 8 floats = 一行的跨距
        for (int localColumn = 0; localColumn < validColumns; ++localColumn)
        {
            AscendC::Gather(column, work[localColumn], index, 0, matrixOrder);      // 8 列补丁 → 一列连续
            AscendC::DataCopyPad(eigenvectorsGlobal[(firstColumn + localColumn) * matrixOrder], column, copy);
        }
    }
```
`Gather` 的偏移表单位是**字节**（`ShiftLeft(index, index, 5)` = ×32 B = 8 个 fp32 = 一行 8 列补丁的跨距），所以 `(firstColumn+k)` 号特征向量被写成 GM 的**第 k 行**——即"Z 转置存储"，后续反变换按行取列（`cheevj_jobzv_streamed.hpp:90-97` 的 `LoadRowMajorColumns` 正是逐行搬）。
> 这一处曾经被误判为 bug（`ShiftLeft` 上 5 位看起来像 ×32 倍），实际是字节偏移，与 `cheevj_tridiag_vectors_fixed_impl.inc:15` 的 `GatherShift = RowsPerWorker == 16 ? 6 : 7` 互相印证。

### 4.5 代价

- 每 worker 每波：2 次迭代 × n 行 × ~10 条指令 ≈ `20n` 条（n=256：5120 条），加归一化 `2n+1`、输出 `2+n/8`（Gather/DataCopyPad 各 n 次）。
- 波次数 `n/256`：n=256 → **1 波**（32×8=256 列刚好一次覆盖），n=200 → 1 波（200 列）。

---

## 5. 反向变换（阶段 9）与"为什么别抄"

### 5.1 实现形态

不是 GEMM，不是 Matmul 库，而是**逐列、逐反射子的 BLAS-2 施密特式作用**：

```cpp
// cheevj_jobzv_streamed.hpp:119-155
    __aicore__ inline void ApplyReflectors(const AscendC::LocalTensor<float> &localReal,
                                           const AscendC::LocalTensor<float> &localImag,
                                           const AscendC::LocalTensor<float> &tauReal,
                                           const AscendC::LocalTensor<float> &tauImag)
    {
        for (int step = MatrixN - 2; step >= 0; --step)          // 逆序
        {
            const float tauR = tauReal.GetValue(step);
            const float tauI = tauImag.GetValue(step);
            if (tauR == 0.0f && tauI == 0.0f) { continue; }      // 单位反射子跳过
            LoadReflector(step);                                  // 搬 n 个 float ×2
            for (int localColumn = 0; localColumn < ColumnsPerWave; ++localColumn)
            {
                ApplyReflector(tauR, tauI, localReal[localColumn * MatrixN], localImag[localColumn * MatrixN]);
            }
        }
    }

    __aicore__ inline void ApplyReflector(float tauR, float tauI,
                                          const AscendC::LocalTensor<float> &vectorReal,
                                          const AscendC::LocalTensor<float> &vectorImag)
    {
        AscendC::Mul(scratch0, reflectorReal, vectorReal, MatrixN);
        AscendC::Mul(scratch1, reflectorImag, vectorImag, MatrixN);
        AscendC::Add(scratch0, scratch0, scratch1, MatrixN);
        const float dotReal = Reduce(scratch0);                  // 两次 WholeReduceSum
        AscendC::Mul(scratch1, reflectorReal, vectorImag, MatrixN);
        AscendC::Mul(scratch2, reflectorImag, vectorReal, MatrixN);
        ...                                                      // dotImag + 秩1 更新
    }
```
`Reduce`（`:106-117`）用两级 `WholeReduceSum<float, true>` 把 n 个 lane 收成一个标量。

工作分配（n=512 版，`cheevj_jobzv_assembly.hpp:36-55`、`:66-…`）：`WORKERS=32`、`COLUMNS_PER_WORKER=16`、`GATHER_TILE=256`、`REDUCTION_LANES=64`；入口校验 `GetBlockNum() != CHEEVJ_E2E_N512_JOBZV_WORKERS → return`（`:70`）。
1024/2048 版（`CheevjStreamedJobzVBacktransform`，`:297-301`）改成"波"：`columnBegin = (wave*Workers + block)*ColumnsPerWave`（`cheevj_jobzv_streamed.hpp:51`）。

反射子来源：三对角化期间由 `cheevj_fixed_archive_kernel`（blocks=4，`cheevj_kernel.cpp:443`）把 `panelV` 归档为 `reflectorReal/Imag` 两个 (n−2)×n 平面（`cheevj_jobzv_archive.hpp`）。

### 5.2 数据布局

| 缓冲 | 大小 | 位置 |
|---|---|---|
| `reflectorReal/Imag` | 各 (n−2)×n float | GM（auxiliary workspace，`cheevj_host.cpp:1254-1255`） |
| `tauReal/tauImag` | 各 n float | GM |
| 工作列块 `localReal/Imag` | `ColumnsPerWave × n` float 各 | UB |
| `stridedBuf` | `GatherTile*8` float | UB |
| `gatherIndexBuf` | `GatherTile` uint32 | UB |

### 5.3 代价（静态推算）

n=512、16 列/worker、511 个反射子：
- 每个 (列, step)：`Mul/Mul/Add` 三次点积 + 2 次 reduce + 2 `Mul` + 2 `Add` 更新 ≈ **17 条 512-lane 级操作 = 17×8 = 136 条 64-lane 指令**（128 条为 ALU，8 条为 reduce 辅助）。
- 每 worker：511 × 16 × ~48（按复算减半后）≈ **3.9×10⁵ 条向量指令**；n=256 版（254 step × 8 列）≈ **9.3×10⁴ 条**。
- **GM 流量（真正的杀手）**：每个 worker 都要完整读一遍 `reflectorReal+Imag` = `2n²·4B`。n=512 → 2 MB/worker × 32 = **64 MB**；n=256 → 0.5 MB × 32 = **16 MB**。也就是说这份反射子被广播了 32 次。

### 5.4 为什么审稿人会说"别抄它的 back-transform，应该用 GEMM"

四条独立理由，全部可量化或可引用：

1. **字节/算术比失衡**：反射子存储 `2n²`，而每次作用只做 `O(n)` 算术——典型的 `O(n)` 算术配 `O(n²)` 数据搬运（内存带宽受限），在 AIV 上无法靠并行掩盖。
2. **重复广播**：32 个 block 各自读同一份 2n² 反射子（§5.3），既浪费 HBM 带宽也浪费 L2。
3. **几何上本来就该是矩阵乘**：反向变换的数学形式是 `V = (H_1 H_2 … H_{n-2}) Z`，而 Householder 序列有**紧凑 WY 表示** `Q = I − V T Vᵀ`。三对角化阶段**已经算出了** `V`（`panelVReal`）和 `W`（`panelWReal`=`A·V·T`）——只要再存下 `T`（b×b 小方阵，panel 内就是 4×4/8×8/16×16），反变换就是 **2 个 n×n×n 实数 GEMM**：`G = Vᵀ Z`（n³）→ `Z ← Z − Tᵀ G`（n³）→ `V ← V Z`（n³）。
4. **官方自己已经证明 GEMM 通路可用**：同一套 `CMatmulCustom`（`src/utils/kernel/c64/gemm.hpp:42-87`，直接 `AscendC::Mmad`，双缓冲 A1/A2/B1/B2 + CO1 累加）就在 `buildDsyr2k` 里跑（`cheevj_her2k.hpp:56-79`）。换句话说：**cube 路径存在、已验证，只是 back-transform 没用它**。

量化对比（n=256，静态推算，假设 64 fp32 lane/指令、16 个 cube 核）：

| 方案 | 主要成本 | 估算 |
|---|---|---|
| 抄官方（向量反射子） | 9.3×10⁴ 条向量指令/AIV + 16 MB GM 流量 | 100%（基线） |
| WY-GEMM | 3 个 256³ 实数 GEMM ≈ 50 MFLOP ⇒ `50e6/(16×16×16×16 核)` ≈ **1.2×10³ 次 Mmad 发射** | **≈ 1/80 的指令量** |

结论：**反变换用 GEMM/WY 表示；把反射子的逐列施密特搬运只保留作为 n 很小时（n<64）的 debug 参照实现**。

---

## 6. Jacobi 分块方案（阶段 2 的"另一条路"，当前不可达）

官方有**两套**分块 Jacobi：
- (A) `CheevjBlockJacobi`：块大小 32、本地维度 64、行 tile 256、外扫 8 次（`cheevj_block_jacobi.hpp:38-48`）。
- (B) `CheevjStageBlockJacobi16`：块大小 8/16/32 自适应、本地维度 64、行 tile 128、本地扫 8 次、外扫 32 次（`cheevj_stage_block_jacobi16.hpp:45-64`）。

### 6.1 常量与块大小选择

```cpp
// cheevj_stage_block_jacobi16.hpp:116-125
    __aicore__ inline void Reset(int matrixN, bool needVectors = false)
    {
        const int selectedBlockSize =
            matrixN >= CHEEVJ_STAGE_BLOCK_JACOBI16_BLOCK32_MIN_N          // 1281
                ? 4 * CHEEVJ_STAGE_BLOCK_JACOBI16_BLOCK_SIZE              // 32
                : (matrixN >= CHEEVJ_STAGE_BLOCK_JACOBI16_BLOCK16_MIN_N   // 641
                       || needVectors
                       ? 2 * CHEEVJ_STAGE_BLOCK_JACOBI16_BLOCK_SIZE       // 16
                       : CHEEVJ_STAGE_BLOCK_JACOBI16_BLOCK_SIZE);         // 8
        CheevjRoundRobinPairSchedule::Reset(matrixN, selectedBlockSize);
    }
```
n=200/256 且 jobz='V' ⇒ 落在 `needVectors=true` 分支 ⇒ **块大小 16**，即 256/16 = 16 个块、每 stage 8 对、15 个 stage（见 §6.2）。

### 6.2 轮转 pair 调度（真正的"分块 Jacobi"骨架）

```cpp
// cheevj_pair_schedule.hpp:43-54
    __aicore__ inline void Reset(int matrixN, int matrixBlockSize)
    {
        n = matrixN;
        blockSize = matrixBlockSize > 0 ? matrixBlockSize : 1;
        blockCount = AlignUp(n, blockSize) / blockSize;
        ringBlockCount = (blockCount % 2 == 0) ? blockCount : blockCount + 1;
    }
    __aicore__ inline int StageCount() const { return ringBlockCount > 1 ? ringBlockCount - 1 : 0; }
    __aicore__ inline int PairCountPerStage() const { return ringBlockCount / 2; }
```
配对规则是经典的"环形轮转"（`PairForStage`，`:56-84`）：`leftSlot = pairIndex`、`rightSlot = ringBlockCount-1-pairIndex`，两侧都过 `RotateSlot(slot, stage)`（`:92-101`），从而在 `StageCount()` 个 stage 内**恰好覆盖一次所有块对**（每 stage 每块只出现在一对里 ⇒ 天然无写冲突）。
每对的本地问题：`ExtractPrincipalBlock`（把两块的对角块 + 交叉块拷进 64×64 的 UB 方块，零填充，`cheevj_stage_block_local_jacobi.inc:48`）→ `RunLocalJacobi`（经典逐对复旋转，实测公式在 `cheevj_jacobi_common.inc:151-162`：`tau=(aqq−app)/(2|apq|)`、`t=sign(τ)/(|τ|+√(1+τ²))`、`c=1/√(1+t²)`、`s=apq·t·c/|apq|`，随后 `ApplyLocalMatrixRotation` + `RotateLocalColumns` 同时转 A 与 U）→ `StoreUnitaryForPair`（把 2b×2b 的 U 存进 scratch 平面，`cheevj_stage_block_local_jacobi.inc:11`、容量公式 `cheevj_stage_block_storage.inc:36-71`）。

### 6.3 面板更新与 GEMM

`ApplyStageRightUpdates` / `ApplyStageLeftUpdates`（`cheevj_stage_block_jacobi16.hpp:264-315`）：
- 右侧：先由"panel 服务"（`panelSlotIndex = GetBlockIdx()/GetSubBlockNum()`、`panelLane = GetBlockIdx()%GetSubBlockNum()`，即**每 2 个 AIV 配 1 个 cube**）把 U 打包送 cube 做 GEMM，AIV 侧 `CrossCoreSetFlag/WaitFlag` 等结果（`cheevj_stage_block_panel_impl_part2.inc:25-26`）；
- 无 cube 时退回纯向量分块更新：右乘 `ApplyRightUnitaryToMatrixColumnsDistributed`（`cheevj_stage_block_right_update.inc:34`）、左乘 `ApplyLeftUnitaryRowsDistributed`（`cheevj_stage_block_left_update.inc:22`）、主块回写 `ScatterPrincipalBlock`（`cheevj_stage_block_left_update.inc:188`）。
- 每 stage 的同步次数：`CheevjWorkspaceSync()` 至少 3 次（`:238`、`:245`、`:296`、`:314`）⇒ 15 stage × 32 外扫 × 3 ≈ **1440 次全 AIV 同步**。
- 收敛控制：`CheevjProcessOuterSweeps`（`cheevj_pair_schedule.hpp:119-130`）按"本地是否收敛"短路（`if (maxOffDiagonal <= tolerance) { return true; }`，`cheevj_jacobi_common.inc:12-16`），外扫上限 32（`cheevj_stage_block_jacobi16.hpp:48`），本地扫上限 8（`:52`），相对容差 1e-7（`:64` 的 `REL_TOL`）；单对跳过条件是 `|apq| ≤ tolerance || |apq| ≤ MIN_PIVOT(1e-20)`（`cheevj_jacobi_common.inc:146`）。
- 触发阈值：`MIN_N=33`（`IsSupportedJobzNPath` 要求 `n>=33 && scratchPlanes>=3 && 有 unitary 存储容量 && (无向量模式 || 有 V 平面)`，`:174-179`）。

### 6.4 不可达证据（务必写进设计评审）

- 唯一调用链 `RunStageBlockJacobi16`（`jacobi_large_impl_part1.inc:314-359`）← `RunPreparedLargeWorkspace` ← `ProcessLargeInput` ← `CheevjDeviceKernel::Process`（`jacobi.hpp:131-135`）← `RunGenericDevice` ← `RunPackedOrGeneric` ← `CheevjDispatch` 最后一行（`cheevj_host.cpp:1851`）；而前三条短路（`:1812`、`:1821`、`:1834`、`:1841`）已覆盖全部 n。官方注释（`:1846-1851`）自认。
- 结论：**Jacobi 路径的代码质量/常量可以作为参考，但"跑通过"的说法没有分发证据**；作为迁移模板风险高（尤其它的 3 平面 `CrossCoreSetFlag` 握手 + 多达 1440 次全局同步）。

---

## 7. f32 实对称 n=200 / n=256 的迁移方案

### 7.1 形状与 padding 决策（三选一，推荐 B）

| 方案 | 做法 | 代价 | 结论 |
|---|---|---|---|
| A | 抄官方：n=200/256 都补零到 **512**，用 512 实例 | 512³ 工作量（相对 n=256 是 8×，相对 n=200 是 16×） | 最省事，最慢 |
| **B（推荐）** | 直接做 **n=256 原生实例**；n=200 补零到 256 | 256³，相对 200 是 2.1× | 只需一套模板，两条转 |
| C | n=200 也做原生（`MatrixN=200` 或运行期 n） | 多一套 panel barrier/UB 尺寸；`Brcb` 批宽 8 对 200 整除友好（200=25×8） | 收益小、分支多 |

> 官方代码本身就是"模板 `MatrixN` + 运行期 `activeN`"的形态（`cheevj_e2e_fixed.hpp:107` 的 `panelSize` 由 `MatrixN` 决定，`activeN` 用于尾部裁剪），所以方案 B 只需把 `kN512 → kN256`、把 5 处 `IsFixedShape`/`n==kN512` 判断改掉，不必重写算法。

### 7.2 各阶段"保留 / 替换 / 删除"表

| 阶段 | 官方实现 | f32 n=256 决策 | 迁移要点 |
|---|---|---|---|
| 1 打包 | `CheevjE2EPreparePacked` | **保留（简化）** | 只留 `packedReal`（无 imag）；`row%blocks` 分片、kernel 边界做同步的做法照抄 |
| 2 Householder 面板 | `CheevjHouseholderNb4Persistent`（nb=4，33 participants，SyncAll） | **保留骨架，换 nb=16** | 实数 Householder 只需 `v`、`tau` 各一个平面；建议 nb=16（256 = 16 panel × 16 step，panel launch 从 64 降到 16）；`PanelBarrier` 逐字保留（§2.1a）；W 的 `T^{-1}` 校正（`ApplyPreviousWCorrections`）在实数下只剩"一次点积 + 一次 axpy" |
| 3 反射子归档 | `ArchivePanelReflectors` | **保留但合并** | 直接把 `panelV` 当日志写入 `V_all`(n×n)，反变换 GEMM 需要它 |
| 4/5 尾块更新 | `CMatmulCustom` 4-real-GEMM + 48-block epilogue | **替换为 1 个实数 GEMM**（`C = C − V·Wᵀ − W·Vᵀ`，实对称 ⇒ 2 次 `Mmad` 累加） | 复用 `src/utils/kernel/c64/gemm.hpp` 的 cube 骨架但删掉 imag 三个队列；epilogue 从 48 block 降到 `n/64=4` 个 tile 任务 |
| 6 收尾/边界 | `CheevjE2EFinalize` | **保留（几乎逐字）** | Gershgorin + `64·ε·scale` 余量（§8）直接搬；去掉 imag 三对角回写 |
| 7 Sturm | `CheevjTridiagSturm` | **逐字保留** | 只需改 `MatrixN=256`、`4` 个 block；顺手把"每行 3 个 `PipeBarrier`"改成"每批 1 个"（§3.7） |
| 8 逆迭代 | `CheevjTridiagInverseIteration` | **保留 + 提宽** | `COLUMNS 8→32/64`（8 列只占 1/8 lane，纯浪费）；迭代次数 2；n=256 只需 **1 波**（32×8=256） |
| 9 反变换 | 向量反射子施密特（32 block） | **替换为 WY-GEMM** | 用 `V_all` + panel 的 `T` 做 3 个 256³ 实数 GEMM；这一步替换掉 §5.3 的 9.3 万条向量指令 |
| 10 排序/符号 | host `std::stable_sort`；**无符号归一化** | **保留 + 去掉裁剪** | Sturm 已升序 ⇒ 设备端排序可省；n=256 原生无 padding ⇒ 无裁剪。符号约定与 LAPACK 一致（不归一化），若下游需要可加"首个非零分量取正"（一行 vector 代码，逐列） |

### 7.3 指令数估算（n=256，假设 64 个 fp32 lane 一条向量指令）

> 静态推算，用于比较各阶段量级与替换收益；未在硬件上标定。

| 阶段 | 每个 AIV 的向量指令量 | 说明 |
|---|---|---|
| 1 打包 | ~`2n/64·(n/32)` ≈ **120** | 只搬 n² 个 float，32 个 block 均分 |
| 2 Householder（nb=16，16 次 panel launch） | `Σ_step [ (3m/64) + (8m/64) + (≤3·(m/64+2)) + (16m/64) ]`，m≈256，254 step ⇒ ≈ **1.6×10⁴ /AIV** | 主要项：`y=A·v`（每 worker 8 行）+ 秩2 更新（16 行）；用 GEMM 版则退化为小 Mmad |
| 其中 `PanelBarrier` | **512 次 `SyncAll`**（254 step × 2） | nb=16 不减少 step 总数，只减少 launch 数；若改成 nb=32 可把 step 内的 barrier 从 2 次/step 降到 2 次/32 step（需 W 存储 4·32·n） |
| 4/5 her2k + epilogue | GEMM：`2·(2/3)n³`=22 MFLOP ⇒ 约 **1.3×10³ 次 Mmad** | 替换 4-real 后是 1 个 GEMM |
| 7 **Sturm** | `24 rounds × n × 6.25` ≈ **3.8×10⁴ /AIV**（4 个 block） | 与 lane 数无关；`PipeBarrier` 另约 1.8×10⁴ 次 |
| 8 逆迭代 | `2 iter × (n × 8 + 2n) + n/8` ≈ **5×10³ /AIV**（32 个 block） | 把 8 列提到 64 列后指令数不变、有效算力 ×8（本来闲置的 lane 被填满） |
| 9 **反变换（官方法）** | `254 step × 8 列 × 48` ≈ **9.3×10⁴ /AIV** | **绝对瓶颈**，且 16 MB GM 流量 |
| 9 反变换（WY-GEMM） | 3 × 256³ ⇒ **~1.2×10³ 次 Mmad** | 指令量降到 1/80 |
| 10 host 排序 | CPU 侧 `256·log256` 比较 | 可省 |

**结论**：迁移后瓶颈从"反变换(9.3 万)"转移到"Householder(1.6 万)+Sturm(3.8 万)"，总向量指令量下降约 **3.2×**，同时 n=200 的冗余从 16× 降到 2.1×（相对官方 padding-to-512）。

### 7.4 4 文件包的具体切分

官方是多文件（`src/cheevj/` 9 个 `.cpp` + `kernel/` 50 个 `.hpp/.inc`），**但一个 TU 可以承载全部 kernel**——证据：`cheevj_kernel.cpp` 单个文件里定义了 7 个 `__global__` 入口（`:133`、`:186`、`:224`、`:252`、`:274`、`:357`、`:384`）。所以 4 文件包完全够：

| 新文件 | 内容（对应官方文件） | 约占行数 |
|---|---|---|
| `cheevj_f32_tiling.h` | tiling 字段（n、jobz、uplo、maxSweeps）+ 全部常量（sturm/inverse/panel/her2k 四组常量原样搬） | ~120 |
| `cheevj_f32_kernel.cpp` | 6 个 `__global__` 入口 + 3 个 launcher：`prepare` / `panel` / `finalize` / `sturm` / `inverse` / `backtransform-gemm` | ~450 |
| `cheevj_f32_device.hpp` | 设备类：`Prepare` / `HouseholderPanel`（含 `PanelBarrier`）/ `Finalize`（Gershgorin）/ `Sturm`（逐字）/ `InverseIteration`（提宽）/ `WyBacktransform`（新写，走 `Mmad`） | ~1100 |
| `cheevj_f32_host.cpp` | 参数校验 + 工作区布局（照 `cheevj_fixed_host.inc:141-243`）+ launch 序列（照 `cheevj_kernel.cpp:415-463`）+ n=200→256 补零与结果裁剪 | ~450 |

搬运映射（官方 → 新文件）：
- `cheevj_tridiag_sturm.hpp` → `cheevj_f32_device.hpp`（**几乎全量保留**，仅改 `MAX_N`）
- `cheevj_tridiag_inverse.hpp` → 同上（改 `COLUMNS`）
- `cheevj_householder_fixed.hpp` + `cheevj_householder_common.inc`（19 段） + `cheevj_householder_n512_impl_part{1,2}.inc` → 同上，**删掉全部 `Imag` 平面与 `ApplyPreviousWCorrections` 的虚部**
- `cheevj_her2k.hpp` → 拆成"GEMM 调用"进 `cheevj_f32_kernel.cpp`，cube 骨架抄 `src/utils/kernel/c64/gemm.hpp:158-175`（`Process`/`PrepareStandardProcess`/`ProcessStandardTiles`），`Mmad` 调用在 `:427-439`
- `cheevj_e2e_fixed.hpp`（Prepare/Finalize）→ `cheevj_f32_device.hpp`
- `cheevj_launchers.hpp` + `cheevj_fixed_host.inc` + `cheevj_host.cpp` → `cheevj_f32_host.cpp`
- `cheevj_jobzv_*.hpp/.inc`、`cheevj_tridiag_common.inc`、`cheevj_tridiag_vectors*.hpp`、`cheevj_block_jacobi*`、`cheevj_pair_*`、`cheevj_stage_block_*`、`cheevj_output.hpp`、`cheevj_workspace.hpp`（大 n 版）、`cheevj_diagonal.hpp`、`complex_vec.hpp`、`cheevj_ascendc_symbols.hpp` → **不进包**（死代码/复数专用/大 n 专用）

### 7.5 风险清单（按概率排序）

1. **`SyncAll<true>` 的 participants 与 block 数不一致** ⇒ 挂死而非报错。必须照抄入口校验（§2.4 第 4 条）。
2. **barrier GM 未清零** ⇒ 第一次 `SyncAll` 直接跳过，产生的偶发数据错乱极难复现。照抄"prepare kernel 里清 barrier"（`cheevj_e2e_fixed.hpp:134`）。
3. **`Brcb` 批宽 8 与 n 的对齐**：n=200 时 `alignedOrder=(200+7)&~7=200`（正好 25 批），n=256 是 32 批——两者都对 8 整除，安全；但若改 `COEFFICIENT_BATCH`，Sturm 的 `Brcb`/`srcBlkStride=0` 偏移计算必须同步改（`cheevj_tridiag_sturm.hpp:269`、`:274`、`:283`）。
4. **逆迭代 8 列批的 `{1,1,1,8,8,8}` 重复参数**：改成 32/64 列时这些 `blkStride` 要一起改，否则静默读错行。
5. **反变换换 GEMM 后要重新验证正交性**：官方靠"逐反射子精确作用"天然正交；WY 形式要求 `T` 与 `V` 严格配套，panel 尾部（`tau=0` 的单位反射子）必须跳过，否则 `T` 奇异。
6. **n=200 补零到 256 后，补出来的 0 特征值会混进结果**：官方 `SortPaddedEigenpairs` + `CropPaddedEigenvectors` 的做法（`cheevj_host.cpp:1398-1401`）是"排序后取前 n 个"，但补零块的 0 特征值会插入谱中——必须像官方一样**取前 n 个最小**并裁掉对应特征向量（n=200 时 56 个 0 会被排在最前）。⚠️ 这是迁移中最容易出错的一步，官方也是靠 host 排序兜底。
7. **特征值重根**：官方逆迭代无重正交（§4.3），重根场景必须补 host 端 MGS（照 `OrthonormalizeEigenvalueClusters`，`cheevj_fixed_host.inc:63-…`）。

### 7.6 验收建议（不依赖真机的两件事）

- Sturm 阶段可离线对拍：把 `d,e` 与 24 轮二分结果喂给 numpy 的 `bisect` 复现（`test/cheevj/` 下已有 python 生成/校验脚本，`test/cheevj/gen/*`、`verify/*`——本次未逐行审阅，仅据目录结构与 `cheevj_test.cpp` 判定其存在）。
- 逆迭代单列可用纯 C++ 复写同一公式（位移 + Thomas + 2 次归一化）做逐位对比，因为它的浮点运算顺序被 `[row][8]` 布局完全固定。

---

## 8. 浮点精度技巧（全部有据可查）

| # | 技巧 | 代码位置 | 作用 |
|---|---|---|---|
| 1 | **预平方 e_i** | `cheevj_tridiag_sturm.hpp:190-196` | 每轮每行省 1 次 `Mul`（n=512：24×511 ≈ 1.2 万条指令） |
| 2 | **IEEE 符号位计数** | `:229-241` | `ShiftRight(…,31)` + `Add<int32>` 两个指令替代 `Compare+Select+Muls+Adds` 五条 |
| 3 | **主元 1e-20 偏置** | `:243-250`、`cheevj_tridiag_inverse.hpp:292` | 零主元 → 有限负主元，避免 `Div` 出 `inf/NaN`；对正常主元是"舍入后 no-op"（注释 `:35-37` 明说） |
| 4 | **相对位移** `σ=(1+\|λ\|)·1e-5`（n≥1024 用 1e-6） | `cheevj_tridiag_inverse.hpp:138-141`、`:196-211` | 保证 `T−σI` 非奇异且条件数可控，同时不破坏 2 次收敛 |
| 5 | **Gershgorin + 64ε·scale 余量** | `cheevj_e2e_fixed.hpp:386-409` | 端点上界外扩，保证二分把最大/最小特征值包住（否则 lane 0 或最后 lane 永远不收敛） |
| 6 | **`SafeHypot`（比值法）+ `SqrtOneToTwo`（6 次牛顿）** | `cheevj_tridiag_common.inc:85-111` | 复数模长/反射子范数不溢出；QL 路径专用（固定 'V' 路径其实不走） |
| 7 | **对角线缩放（∞-范数）** | `cheevj_tridiag_vectors_fixed_impl.inc:122-145` | 先除 max\|d\|,\|e\| 再迭代，最后乘回；防 fp32 下溢/上溢 |
| 8 | **`SqrtApprox`（12/24 次牛顿）** | `jacobi.hpp:77-89`、`cheevj_block_jacobi.hpp:66-78` | 避免 `Sqrt` 的特殊值处理，代价是固定迭代（Jacobi 路径用） |
| 9 | **`SetMaskNorm + SetVectorMask` 一次设置** | `cheevj_tridiag_sturm.hpp:332-336` | 绕开 `calCount` overload 每次的 Counter 模式建立/恢复（注释明说这是实测热点） |
| 10 | **未使用**：双倍精度(DD)、补偿求和(Kahan)、Blocked 累加 | 全仓 `grep` 无 `two_sum`/`Kahan`/`dsadd` | 官方全程纯 fp32，误差控制靠"分段 + 定点迭代次数 + host 兜底" |

**没有符号归一化**：`ApplyReflector` 只做酉变换，`NormalizeBatch` 只做单位化，host 也不翻符号 ⇒ 特征向量符号任意（与 LAPACK 一致）。

---

## 9. 附录 A：完整文件清单（`src/cheevj/` 共 59 个文件 + 共享 cube 工具 1 个）

> 行数由 `@(Get-Content <file>).Count` 实测。**深度**列：`实读` = 本报告引用其行号并逐字核对；`抽样` = 只读了部分区段；`仅命名` = 仅按命名与调用点判断，未逐行阅读（报告结论不依赖它）。

### A.1 顶层（kernel 入口与 host）

| 文件 | 行数 | 深度 | 一句话 |
|---|---|---|---|
| `cheevj_host.cpp` | 1881 | 实读 | aclnn 级分发：参数校验 → 结构化/小规模/宽动态短路 → **n∈[130,2048] 补零到固定形状走设备管线** → host 排序/裁剪/正交修复/双精度回落 |
| `cheevj_fixed_host.inc` | 408 | 实读 | 固定形状 host 主体（被 `cheevj_host.cpp` `#include`）：工作区尺寸契约、矩阵/面板切片、launch 序列、正交性探针与特征值簇 MGS |
| `cheevj_kernel.cpp` | 461 | 实读 | **7 个 `__global__` 入口**（`:133/:186/:224/:252/:274/:357/:384`）+ 固定管线 launch 序列（`:415-463`）+ 通用内核 AIC 分流（`:89-129`） |
| `cheevj_launchers.hpp` | 51 | 实读 | 7 个 `*_do` launcher 的声明（`:21-49`） |
| `cheevj_panel_kernel.cpp` | 76 | 实读 | 面板 kernel 薄壳：512/1024/2048 三路类分派（`:43-63`），blocks = 33/17/33 |
| `cheevj_sturm_kernel.cpp` | 55 | 实读 | Sturm kernel 薄壳：载入 2 个边界浮点，`rounds=32` 硬编码（`:44`），blocks = `n/64`（`:53`） |
| `cheevj_vector_kernel.cpp` | 50 | 实读 | 逆迭代 kernel 薄壳 + 波次循环（`waveStart += 256`）+ 末尾直接调反变换（`:44-49`） |
| `cheevj_backtransform_kernel.cpp` | 73 | 实读 | 反变换 kernel 薄壳（32 blocks，`:29`、`:71`） |
| `cheevj_finalize_kernel.cpp` | 65 | 实读 | finalize kernel 薄壳（32 blocks，`:29`、`:64`） |

### A.2 `kernel/`：活跃链路（迁移时真正要读的）

| 文件 | 行数 | 深度 | 一句话 |
|---|---|---|---|
| `cheevj_tridiag_sturm.hpp` | 364 | 实读 | **Sturm 二分**（§3）：64 lane、24 轮、符号位计数、1e-20 主元偏置 |
| `cheevj_tridiag_inverse.hpp` | 352 | 实读 | **移位逆迭代**（§4）：8 列批 Thomas、2/5 次迭代、1e-5 相对位移、`Gather` 转置输出 |
| `cheevj_householder_fixed.hpp` | 375 | 实读 | 三档面板类的常量与入口校验（512 persistent / 1024 / 2048 streamed，`Participants = 33/17/33`） |
| `cheevj_householder_common.inc` | 405 | 抽样 | 19 段式 Householder 面板实现：反射子构造、WY 校正、GEMV 分段累加、连续/稀疏装载 |
| `cheevj_householder_n512_impl_part1.inc` | 235 | 实读 | **`PanelBarrier`（`SyncAll<true>` 的逐字源头，`:100-105`）**、行 slab 计算、`ScatterPanelColumn` |
| `cheevj_householder_n512_impl_part2.inc` | 163 | 抽样 | 512 面板后半：`CorrectAndFormW` / `ComputeAndStoreRowGemv` 的具体段 |
| `cheevj_householder_n1024_impl_part1.inc` | 245 | 抽样 | 1024 流式面板前半（`SyncAll` 在 `:58`，17 参与者） |
| `cheevj_householder_n1024_impl_part2.inc` | 284 | 仅命名 | 1024 流式面板后半 |
| `cheevj_householder_n2048_impl_part1.inc` | 229 | 抽样 | 2048 流式面板前半（`SyncAll` 在 `:104`，4 波行 slab） |
| `cheevj_householder_n2048_impl_part2.inc` | 172 | 仅命名 | 2048 流式面板后半 |
| `cheevj_householder_init.inc` | 27 | 仅命名 | 面板初始化段（UB 缓冲与全局绑定） |
| `cheevj_her2k.hpp` | 276 | 实读 | 4-real-GEMM 尾块更新（`CheevjHer2kBuildD`，128×128 tile，`:39-91`）+ 48-block epilogue（`:93+`） |
| `cheevj_e2e_fixed.hpp` | 459 | 实读 | `PreparePacked`（打包/清零/barrier 归零）与 `Finalize`（**Gershgorin + 64ε 余量**、三对角回写、info 输出） |
| `cheevj_panel_update.hpp` | 433 | 实读 | AIC↔AIV 面板 GEMM 握手（`PublishPackedPanelToCube`/`WaitCubeGemmDone` 逐字）+ `CMatmulCustom` 调用 + `ENTIRE_DATA_CACHE` 清理 |
| `cheevj_panel_common.inc` | 108 | 仅命名 | 面板 GEMM 的段式公共片（打包/累加宏区） |
| `cheevj_jobzv_assembly.hpp` | 304 | 实读 | n=512 反变换装配（32 worker × 16 列）+ UB 字节预算 `static_assert ≤ 192KB` |
| `cheevj_jobzv_streamed.hpp` | 181 | 实读 | 1024/2048 流式反变换：**`ApplyReflectors`/`ApplyReflector` 逐字**（§5） |
| `cheevj_jobzv_common.inc` | 91 | 实读 | 反变换的 GM 全局张量绑定、`InitCommonBuffers`、`LoadInfo`、`CopyIn/CopyOut` |
| `cheevj_jobzv_init.inc` | 23 | 仅命名 | 反变换初始化段 |
| `cheevj_jobzv_buffers.inc` | 19 | 仅命名 | 反变换 UB 缓冲声明段 |
| `cheevj_jobzv_archive.hpp` | 132 | 抽样 | 把面板 `V` 归档为 `reflectorReal/Imag`（(n−2)×n 行主序），供反变换消费 |
| `cheevj_workspace.hpp` | 436 | 实读 | **`CheevjWorkspaceSync`（`CrossCoreSetFlag<0x0>`，`:71-78`）**、worker 计数契约（`:55-69`）、大 n 平面工作区布局、`StageDenseTileForStridedRow` |
| `cheevj_ascendc_symbols.hpp` | 45 | 实读 | AscendC 符号白名单（一份 `using` 列表）——迁移建包时可直接复用 |

### A.3 `kernel/`：分块 Jacobi 链路（**当前分发不可达**）

| 文件 | 行数 | 深度 | 一句话 |
|---|---|---|---|
| `cheevj_stage_block_jacobi16.hpp` | 342 | 实读 | 块大小 8/16/32 自适应的分块 Jacobi 主干（`Reset`/`ProcessOneSweep`/`ProcessStageWave`/`ApplyStage*Updates`） |
| `cheevj_stage_block_local_jacobi.inc` | 187 | 抽样 | 对级本地 Jacobi：`ExtractPrincipalBlock`（`:48`）、`StoreUnitaryForPair`（`:11`） |
| `cheevj_stage_block_left_update.inc` | 200 | 抽样 | 左乘 U 的分布式/分 tile 更新（`:22`、`:55`）+ `ScatterPrincipalBlock`（`:188`） |
| `cheevj_stage_block_right_update.inc` | 214 | 抽样 | 右乘 U 的分布式更新（`:34`） |
| `cheevj_stage_block_storage.inc` | 283 | 实读 | unitary/panel 槽位地址算术与容量判定（`UnitaryStorageDim`、`PanelBufferElems`、`ComputePanelServiceSlotCount`） |
| `cheevj_stage_block_panel_public.inc` | 417 | 实读 | AIV 侧 panel 服务入口与全部 `CrossCoreSetFlag` 位点（`:158/:181/:203/:246/:266/:313/:344/:380/:410/:414`） |
| `cheevj_stage_block_panel_impl_part1.inc` | 330 | 仅命名 | panel 打包实现前半 |
| `cheevj_stage_block_panel_impl_part2.inc` | 236 | 实读 | 打包/散播 + ping-pong 握手（`:23-29` 逐字） |
| `cheevj_pair_schedule.hpp` | 135 | 实读 | **环形轮转 pair 调度**（`StageCount`/`PairCountPerStage`/`PairForStage`/`RotateSlot`/`MakeRange`） |
| `cheevj_pair_update.hpp` | 297 | 仅命名 | pair 级矩阵更新辅助（按命名与调用点判定） |
| `cheevj_jacobi_common.inc` | 163 | 实读 | 8 段式公共片：收敛短路（section 1，`:12-16`）、本地装载/回写（2/3/5）、复旋转公式（7/8，`:151-162`） |
| `cheevj_block_jacobi.hpp` | 187 | 实读 | block-32 变体常量（`BLOCK_SIZE=32`、`ROW_TILE=256`、`LOCAL_SWEEPS=32`、`REL_TOL=1e-6`） |
| `cheevj_block_jacobi_impl.inc` | 400 | 抽样 | block-32 实现（`ExtractPrincipalBlock` 在 `:67`、`ScatterPrincipalBlock` 在 `:389`） |
| `cheevj_block_jacobi_buffers.inc` | 18 | 仅命名 | block-32 的 UB 声明段 |
| `jacobi.hpp` | 169 | 实读 | 通用分发外壳 + `CHEEVJ_DEVICE_MAX_N=32` + 全套 Jacobi 常量 + `SqrtApprox`（24 次牛顿） |
| `jacobi_local_helpers.inc` | 367 | 仅命名 | 32 阶本地 Jacobi 的辅助函数 |
| `jacobi_local_iteration.inc` | 185 | 仅命名 | 32 阶本地 Jacobi 的迭代主体 |
| `jacobi_large_impl_part1.inc` | 393 | 实读 | 大 n 入口：`ProcessLocalInput`/`RunPreparedLargeWorkspace`/`RunLargeNaiveSweep`/`RunLargeBlockJacobi`/`RunStageBlockJacobi16` |
| `jacobi_large_impl_part2.inc` | 351 | 实读 | 大 n 后半（含单行 `DataCacheCleanAndInvalid`，`:203-204`） |
| `cheevj_output.hpp` | 483 | 实读 | 大 n 输出与排序（`SORT_UNIT=32`、`LOCAL_SORT_MAX_N=2048`），planar writer |
| `cheevj_diagonal.hpp` | 216 | 抽样 | 对角/近对角快速路径 |

### A.4 `kernel/`：设备端 QL 路径（**定义了但从未 launch**）

| 文件 | 行数 | 深度 | 一句话 |
|---|---|---|---|
| `cheevj_tridiag_vectors.hpp` | 219 | 实读 | QL/旋转三档常量（`ROW_WORKERS=32`、`PARTICIPANTS=33`、`MAX_ITERATIONS=256`、`EPSILON=1.1920928955078125e-7f`） |
| `cheevj_tridiag_vectors_fixed_impl.inc` | 357 | 实读 | QL controller/worker 循环 + **`CommandBarrier` 调用点补完（`:102-107`）** + `ScaleTridiagonal`（`:122-145`） |
| `cheevj_tridiag_vectors_n2048_impl.inc` | 316 | 抽样 | 2048 的 QL 变体（`SyncAll` 在 `:19`） |
| `cheevj_tridiag_vectors_reset.hpp` | 74 | 仅命名 | QL 状态复位 kernel（`cheevj_kernel.cpp:357`）所用的类 |
| `cheevj_tridiag_common.inc` | 200 | 实读 | 命令发布/确认（`PublishCommand`、`CommandBarrier`）、`SafeHypot`、`SqrtOneToTwo`、QL 旋转、选择排序 |
| `complex_vec.hpp` | 182 | 仅命名 | 复数向量小工具（`ComplexAbs`/`GetLocalComplex` 等） |

### A.5 共享 cube 工具（不在 `src/cheevj/` 下，但迁移必须引用）

| 文件 | 行数 | 深度 | 一句话 |
|---|---|---|---|
| `src/utils/kernel/c64/gemm.hpp` | 470 | 实读 | **`CMatmulCustom<T>`：手写 cube 流水（A1/A2/B1/B2 队列 + CO1 累加 + `stepK=2`）直接发 `AscendC::Mmad`**；含 segmented 变体（`gemm_segmented.inc`）。另有同构的 `c32/gemm.hpp`（345 行） |

### A.6 非源码资产（未逐行审阅）

`docs/zh/cheevj.md`、`include/cann_ops_solver.h`、`test/cheevj/*`（生成/校验脚本 + `cheevj_test.cpp`）、`build.sh`、`CMakeLists.txt`、`src/CMakeLists.txt` —— 仅据目录与文件名判定存在，本报告不引用其内容。

## 附录 B：本次未覆盖 / 需下一步确认

1. 未在 910B/A2 上运行或标定：所有"指令数/流量/加速比"均为静态推算，已标注"64 个 fp32 lane 一条指令"的假设；真实值需上机 counter 校验。
2. `docs/zh/cheevj.md` 与 `test/cheevj/` 未逐行阅读，不引用其结论。
3. `cheevj_householder_common.inc` 的 section 1-7 / 12 / 14 / 15 / 17 只做了抽样阅读（反射子数学与 WY 校正已确认；`ScatterPanelColumn` 的 `Gather` 稀疏掩码 `{0x0101010101010101ULL, 0}` 细节未逐字核对）。
4. n=1024 / n=2048 的面板 part2 与 `cheevj_householder_n2048_impl_part{1,2}.inc` 的 4 波行 slab 循环未逐行确认（不影响 n=256 方案）。
5. 官方 4-real-GEMM 的 `stepK=2` 双缓冲细节（`gemm.hpp:78`、`:427-439`）只确认了存在与调用形态，未核对 K 维分块边界与 segmented 事件（`InitSegmentedEvents`，`:88-95`）的配对关系。
6. `cheevj_output.hpp` / `cheevj_diagonal.hpp` 属不可达路径，只做了功能层面的抽样确认。

