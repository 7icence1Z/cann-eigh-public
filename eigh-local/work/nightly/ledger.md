# eigh 夜间迭代 · 方向台账（自动追加 · P1 必读）

> 用途：让 planner 看到**已经试过什么、结果如何**，杜绝重复投入。
> 规则：`❌已否证` / 已执行且失败的方向进入**族级硬去重门**（`family` 字段）—— 同族则本轮直接打回重规划。
> 注意：**成功过的族不封死**（如 `mgs-normalize-only` = R12 提分成功那次）。

## 历史回填（R11–R20，2026-10-15）
### R11
- 时间: (回填)
- 方向族: two-float-fma
- 方向: two-float 基础算子 FMA 化（精度）
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（判别实验：属越界/错位类，非精度类）；同时把损坏收敛到 M1DDlaed1 的 k<n deflation 分支
### R12
- 时间: (回填)
- 方向族: mgs-normalize-only
- 方向: 新增 PostMGSAndNormalizeCols：紧凑步长 n 的列归一化 + 条件重归一化
- 判定: improved
- 已执行: 是
- 证据: ★★平台提分成功（均分 58.47%→65.66%，提交 6ad09126 @16:39）：n=25→1.0000、n=50→0.99973。**此族有效，可作回归保护**
### R13
- 时间: (回填)
- 方向族: mgs-full-orthogonalization
- 方向: 把 PostMGSAndNormalizeCols 升级为 AxpyCol/DotCol/ReduceSum + HardEvent 流水正交化
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（审核数学驳回：跨不同特征值投影破坏 AV=VΛ）：执行体拒绝执行——任务书要求改A、审核约束禁止改A，自相矛盾 ⇒ 零产出
### R14
- 时间: (回填)
- 方向族: mgs-full-orthogonalization
- 方向: 在 PostMGSAndNormalizeCols 内 GetPhyAddr/qPtr 纯标量精度补强
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（同族 R13）：执行体拒绝执行（任务书与审核约束冲突）
### R15
- 时间: (回填)
- 方向族: mgs-full-orthogonalization
- 方向: 无条件全列 MGS + maxAbs 符号对齐（KahanDot/MGS2）
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（审核：跨不同特征值投影会破坏 AV=VΛ）：执行体拒绝执行
### R16
- 时间: (回填)
- 方向族: planner-no-direction
- 方向: (planner 未产出方向)
- 判定: planner-fail
- 已执行: 否
- 证据: dsv41 连续 3 次返回非 JSON ⇒ 本轮无方向（非方向性失败）
### R17
- 时间: (回填)
- 方向族: mgs-full-orthogonalization-dgks
- 方向: DGKS 判据驱动的条件重正交化替换后处理逻辑
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（本族经审核数学驳回 + 自测回归失败）：执行体自行尝试后回退（n=128b16s42 有 4 batch 失败，pr_V 最低 0.984741）
### R18
- 时间: (回填)
- 方向族: mgs-full-orthogonalization
- 方向: 单遍残差探测 + 条件触发两遍 MGS（Kahan Twice-is-Enough）+ 两次显式归一化
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（同族 R13/R15，属全列正交化线）：改了代码但提交解析失败（假失败）；平台 6ad0a3d8 @17:58 实际成功，逐点与 R12 相同 ⇒ 中性
### R19
- 时间: (回填)
- 方向族: ldq-alignment
- 方向: aligned_n=((n+7)&~7) 对齐步长 + DataCopyParams/blockLen + 全列 MGS
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（审核：tQ 仅分配 n*n，按 ldq 寻址必 UB 越界）：执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 中不存在 ⇒ 未实施
### R19b
- 时间: (回填 · 被关机中断的那次，非评分轮)
- 方向族: mgs-full-orthogonalization
- 方向: Kahan 点积修补 + 全列正交化
- 判定: no-change
- 已执行: 是
- 证据: ❌否证（同族 R18/R15/R14/R13）：无有效产出（用户关机中断 daemon）

### R20
- 时间: 2026-10-15T22:51:33
- 方向族: dlartg-exact-givens
- 方向: 严格锁定 n<=128 精度提升，禁止修改任何 n>128 规模守卫上界、workspace 切片布局及 A/Q 的 UB 驻留模型。在 submit/code/op_kernel/linalg_eigh.cpp 中定位分治合并阶段的旋转生成函数（Dlartg / M1DDlartg）及 M1DDlaed1 / M1DDlaed2deflate 内的内联 Givens 旋转计算点（输入变量 f, g，输出变量 c, s, r；在 dlaed2 消去过程中对应 z[j1], z[j] 及更新后的 tau/d/z）：1) 全面排查并替换“先除 max(|f|,|g|) 再算 hypot”的缩放写法，严格对齐 LAPACK 3.10+ LA_LARTG 标准实现：當 g==0 时 c=1.0, s=0.0, r=f；当 f==0 时 c=0.0, s=copysign(1.0,g), r=fab  fp=0f1be9c0
- 判定: rejected
- 已执行: 否
- 证据: ❌否证（Gemini 数学驳回）：方案在 `Dlartg` 中去掉缩放直接算平方和会导致 FP32 溢出/下溢、`f==0` 分支符号定义与 LAPACK 标准相反会直接制造反号列，且在本地已全绿、真机浮点差异已排除的前提下锁定 `n<=128` 改浮点重结合无法解决平台失配及 `n>128` 守卫直接 return 得 0 分的核心问题。

### R21
- 时间: 2026-10-15T22:56:03
- 方向族: 
- 方向: (无方向)  fp=eeaf96f6
- 判定: exception
- 已执行: 否
- 证据: TypeError: expected string or bytes-like object, got 'int'

### R22
- 时间: 2026-10-15T23:08:25
- 方向族: dlaed1-deflation-sign-source
- 方向: 在 `M1DDlaed1` 的 `k != 0`（发生 deflation）分支及其子过程 `M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 内部，逐值对拍定位整列符号翻转的生成点并原位修复。严禁触碰 `Process()` 内的 `wsSlots`/`iFloats`/`else if (n <= 128)` 分发逻辑、workspace 切片布局及 `tA`/`tQ` 的 UB 驻留模型；禁止 `mgs-full-orthogonalization`、`two-float-fma`、`ldq-alignment` 及修改 `dlartg` 家族；保留 R12 `mgs-normalize-only`（紧凑步长 `n` 的列归一化）作为回归保护但不做任何扩张。具体可执行路径（精确到函数/变量/公式级）：以基准 A（n=100, b=1, u=0, seed=1234  fp=60f862de
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R23
- 时间: 2026-10-15T23:52:23
- 方向族: dstedc-secular-gu-eisenstat-precision
- 方向: 草案严重违规（试图改 host/kernel workspace 以扩展 n>128），本方案强制纠偏回 n<=128 精度/数值根因修复。完全冻结 Process() 内的 wsSlots / iFloats 分配、else if (n <= 128) 分支结构及 A/Q 的 UB 驻留模型。针对 n=64/128 在 dstedc 多层分治合并（merge）中的特征向量正交性坍塌与重根/簇根精度损失，在 submit/code/op_kernel/linalg_eigh.cpp 内实施三项函数/变量级数值修复：1) 在 M1DLaed2（deflation 收缩）中，将 givens 旋转与合并判据 tol = 8.0f * eps * max(|d_i|, |z_i|) 的微元比较强化：对 |z_i| <= tol 的近似零耦合及 |d[jp] - d[j]| <= tol 的紧密簇  fp=86365436
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R24
- 时间: 2026-10-15T23:58:54
- 方向族: dstedc-secular-gu-eisenstat-precision
- 方向: 【纠偏：草案的 large-n-gm-aq-offload 完全违背本轮硬约束（触碰了 n>128 规模、修改了 workspace 布局与 A/Q UB 驻留模型），已整体废弃并纠偏回 50<n<=128 的精度/数值根因修复】在不改变 op_host workspace 布局、不改变 Process() 中 wsSlots / iFloats / else if (n <= 128) 分支与 tA/tQ UB 驻留模型的前提下，精准修复 50<n<=128 (dstedc 分治路径) 中 n=64/128 在多层分治 merge 时的正交性坍塌与特征向量残差放大问题（将 pr 从 0.9336/0.9453 推向 1.0）。具体到函数与变量级的三处闭环修改：① laed4_secular_solve（久期方程求根与 shifted 差值输出）：根源在于求得特征值 λ_k 后，若直接用   fp=5e789075
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R25
- 时间: 2026-10-16T00:05:04
- 方向族: 
- 方向: (无方向)  fp=eeaf96f6
- 判定: planner-fail
- 已执行: 否
- 证据: (无)

### R26
- 时间: 2026-10-16T00:11:24
- 方向族: 
- 方向: (无方向)  fp=eeaf96f6
- 判定: planner-fail
- 已执行: 否
- 证据: (无)

### R27
- 时间: 2026-10-16T00:18:51
- 方向族: slaed4-delta-secular-precision-fix
- 方向: 【纠偏：草案严重违反硬性约束，企图修改 n>128 路径、workspace 布局与 UB 驻留模型，且引用了虚构的 L2586 守卫。本方案彻底废除草案，严格锁定 n=64/128 的数值精度根因修复，冻结 Process() 中的 wsSlots / iFloats / else if (n <= 128) 及 A/Q UB 驻留模型】核心修复分三步：① 修复 `Slaed4` 与 `Slaed3` 中的特征值差商灾难性抵消（Catastrophic Cancellation）：在 `Slaed4` 求解第 `i` 个特征值更新量时，禁止先算出 `dlam = d[i] + tau` 再在 `Slaed3` 中算 `d[j] - dlam`；改为显式维护全数组位移向量 `delta[j] = (d[j] - d[i]) - tau`（对 `j == i` 严格赋 `delta[i] =  fp=f9f7e25f
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R28
- 时间: 2026-10-16T00:24:44
- 方向族: slaed4-loewner-kahan-precision
- 方向: 【方向纠偏】原草案 `gm-dstedc-beyond-128` 严重违反本轮硬性锁定（严禁触碰 n>128、严禁修改 `Process()` 内的 `wsSlots`/`iFloats`/`else if (n <= 128)` 及 `op_host` workspace 切片布局与 A/Q UB 驻留模型），予以整体废止。本轮严格锁定 50<n≤128 的 GM `dstedc` 数值根因修复，将 n=64/128 的 pr≈0.9336/0.9453 推向 1.0，同时守住 n=25(1.0)/n=50(0.9997) 及 R12 的 `mgs-normalize-only` 基线。
【根因定位】n=64/128 经历 2~3 层 D&C 递归合并（`Slaed1Gm`/`Slaed2Gm`/`Slaed3Gm`），特征向量在 Löwner 权重累积 `w_i = prod_{j}(  fp=85634f4d
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R29
- 时间: 2026-10-16T00:30:41
- 方向族: laed4-gu-eisenstat-eta-recompute
- 方向: 【纠偏】原草案严重违背硬性方向锁定（触碰了禁止的 n>128 规模扩展、workspace 切片布局与 A/Q 的 UB 驻留模型），本方案将其彻底驳回并拉回 n<=128 精度/数值根因修复。根因定位：n=64/128 走 dstedc 分治路径（Process() 中的 else if (n <= 128) 分支），在合并阶段特征向量出现约 5%~6.6% 的精度跌落（pr≈0.9336/0.9453），根源在于久期方程求根后直接使用近似特征值差 d_j - lambda_i 计算特征向量更新：当特征值簇集或间距极小时，FP32 下 d_j - lambda_i 发生灾难性相消（catastrophic cancellation），导致中间向量 z_j 与特征向量比率 z_j / delta_{j,i} 严重失真并破坏正交性。修复方案（纯标量寄存器级修改，不触碰任何 workspace  fp=29c33028
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R30
- 时间: 2026-10-16T00:35:56
- 方向族: dlaed3-lode-secular-reconstruct
- 方向: 草案严重违规（试图修改 n>128 workspace 布局与 A/Q UB 驻留模型），本轮予以彻底推翻并纠偏回『n<=128 精度/数值根因修复』。针对 n=64/128 分治树深度达到 2~3 层时出现的 pr≈0.9336/0.9453 精度折损（近简并特征值在 FP32 下求根与重构时的灾难性抵消），仅在 op_kernel/linalg_eigh.cpp 内部做三处纯标量/UB 局部数值补强（零改动 op_host，零改动 Process() 的 wsSlots / iFloats / else if (n <= 128) 分支及 A/Q UB 驻留）：① `dlaed4_scalar`（特征方程求根）：在计算长期方程函数值 `psi`（1..ii 项）与 `phi`（ii+1..k 项）时，将累加器 `psi`/`phi`/`dpsi`/`dphi` 升级为 Kahan 补偿  fp=dc0f35f8
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R31
- 时间: 2026-10-16T07:44:11
- 方向族: large-n-gm-workspace-path
- 方向: 实现「真正的 n>128 GM workspace 路径」并守住 n<=128 全部回归点——把 `Process()` 中仅对 `50<n<=128` 生效的 GM dstedc 分支扩展至 `50<n<=256`，同时剥离 `n>128` 时的 `n²` 级 UB `tA`/`tQ` 分配，使 n=200/256 真正进入 dstedc 分治链。具体到函数/变量级改动（以 `n<=50`、`50<n<=128`、`128<n<=256` 三段严格隔离）：① **Host 侧** `submit/code/op_host/linalg_eigh.cpp` `TilingFunc`（L59-63）：将 `bool needGmWs = (n > 50 && n <= 128);` 改为 `bool needGmWs = (n > 50 && n <= 256);`。定量与上界保护：计算 `  fp=69dbd433
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R32
- 时间: 2026-10-16T07:48:12
- 方向族: dlaed2-ctot-accumulation
- 方向: 双管齐下解决 n=64/128 符号缺陷与 n>128 占位 0 分问题：
1. 【精度修复 (n≤128 & 通用分治)】在 `op_kernel/linalg_eigh.cpp` 的 `M1DDlaed2` 函数中，逐行对拍 `work/dstedc/dstedc_lapack.py::dlaed2`：核查 `coltyp`（4 类列：0:non-zero in upper, 1:non-zero in lower, 2:dense, 3:deflated）的归类与 `ctot[0..3]` 计数及 `psm[0..3]` 前缀和偏移计算；重点排查合并阶段 `M1DDlaed3` 中计算特征向量 `w[i]` / `s[i]` 时，因 `ctot` 计数偏差导致的列索引错位，或 `dlacpy`/`gemm` 写回 `Q` 时的符号翻转，以及编译器 `-ffast-math` 对 `z  fp=0819bf62
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R33
- 时间: 2026-10-16T07:54:16
- 方向族: n-gt-128-gm-aq-offload
- 方向: 双线推进：(1) 实现 n>128 真正 GM workspace 与 A/Q 全卸载路径，解除 n=200/256 的 4 个 0 分占位；(2) 修复 n=64/128 的 0.9336/0.9453 符号翻转与尾差，冲击 12/12 PASS。
【Host 侧】submit/code/op_host/linalg_eigh.cpp `TilingFunc`：
- 定义 `constexpr int64_t kMaxGmN = 256;`；将 `needGmWs = (n > 50 && n <= kMaxGmN)`。
- 定量计算 `perCore`：当 `n <= 128` 时维持原大小 `2 * (6*n*n + 12*n + 128) * sizeof(float)`；当 `128 < n <= kMaxGmN` 时，因 UB 192KB 放不下 `tA`/`tQ`（n=256  fp=afb486ad
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R34
- 时间: 2026-10-16T08:00:42
- 方向族: n-gt-128-gm-tiled-stage
- 方向: 双线并进但物理隔离：主线实现真正可跑的 n>128 (n≤kGmMaxN=256) GM 分块路径（消灭 idx 2/5/8/11 四个 0 分点），支线排查并修复 n=64/128 的列符号翻转/尾数精度（冲刺 0.9336/0.9453 → 1.0），且确保 n≤128 基础路径与 n>128 扩展路径在内存与分支上严格解耦。

【一、工程扩展：n>128 (128 < n <= kGmMaxN=256) 真正的 GM 分治路径】
1. **统一常量与 Host/Kernel 内存账本（防越界与 UB 溢出）**：
   - 在 `op_host/linalg_eigh.cpp` 与 `op_kernel/linalg_eigh.cpp` 顶部同步定义 `constexpr int32_t kGmMaxN = 256; constexpr int32_t kTileFloats = 4  fp=b6528c06
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R35
- 时间: 2026-10-16T08:15:31
- 方向族: aiv-subblock-batch-stride
- 方向: 双线并进，同时解决 n=64/128 跨核写竞争与 n>128 占位路径（4个0分点）问题：
1. 【修复 AIV SubBlock 跨核竞争与 GM Workspace 越界（保8冲1.0）】：在 `KernelLinalgEigh<DT_A>::Process`（约 L2568）中，910B 纯 Vector 算子在真机上 `GetBlockIdx()` 范围为 `0..47`（48个AIV），而 `GetBlockNum()` 常返回 AI Core 数 24。直接用 `batchStride = GetBlockNum()` 会导致 `blkIdx = 24..47` 与 `0..23` 重复计算同一批 batch 并无锁并发写回同一 GM 的 V/W，且 `wsGm[blkIdx * perCoreWs]` 若 host 仅按 24 核分配会触发 `blkIdx>=24` 踩内存  fp=0ae7bbc8
- 判定: no-gain
- 已执行: 是
- 证据: 平台均分=1.0000; 平台真值=0.6566

### R36
- 时间: 2026-10-16T08:21:45
- 方向族: n256-gm-scalar-isolated
- 方向: 【双线推进：打通 n>128 真实 GM workspace 路径 + 修复 n=64/128 符号/数值尾差】
1. Host 端 workspace 扩展 (`submit/code/op_host/linalg_eigh.cpp` TilingFunc)：
   - 将 `bool needGmWs = (n > 50 && n <= 128);` 改为 `bool needGmWs = (n > 50 && n <= 256);`。
   - 按实际 `n` 动态定量计算单核容量（消除硬编码 128）：设 `int64_t nn = ((n * n + 15) / 16) * 16; int64_t iFloats = ((6 * (n + 8) + 15) / 16) * 16;`，单核字节数 `size_t perCoreBytes = (size_t)(12 * nn + 2  fp=2bffeeaa
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R37
- 时间: 2026-10-16T08:33:57
- 方向族: dlamrg-stable-tiebreak-wire
- 方向: 双轨并进（纠偏草案「不碰 n>128」的过时约束，同时完成 n≤128 稳定排序接入与 n>128 GM workspace 路径扩展）：
1. 【n≤128 精度修复：Dlamrg 稳定 Tie-Break 接入】将已实现的稳定 `Dlamrg` helper（签名带 `d_hi`/`d_lo` 或双字比较、支持 `dtrd1/dtrd2 = ±1`、严格 1-based 索引）正式接入 `M1DDlaed1`（约 L2077 的 `INDXQ` 归并）与 `M1DDlaed2`（内部对 `D` 和 `INDXC` 的归并排序调用点）。比较谓词必须为：`bool le = (d_hi[a] < d_hi[b]) || (d_hi[a] == d_hi[b] && d_lo[a] < d_lo[b]) || (d_hi[a] == d_hi[b] && d_lo[a] == d_lo[b]  fp=a7e0018f
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）

### R38
- 时间: 2026-10-16T08:41:54
- 方向族: dlarfg-householder-sign
- 方向: 双线并进冲击12/12：(1)【n>128真GM路径工程扩展（消灭4个0分点）】① Host端 `op_host/linalg_eigh.cpp` Tiling中：将 `needGmWs = (n > 50 && n <= 128)` 放开为 `needGmWs = (n > 50 && n <= 256)`，按 `(n, batch)` 重新定量 `wsPerBatch = ((2*n*n + 16*(n+8) + 63) & ~63) * sizeof(float)` 并加GM上界保护（单batch控制在600KB内，总workspace不超过256MB上界）；② Kernel端 `op_kernel/linalg_eigh.cpp` 的 `Process()` 中：修正真实决策点（非虚构守卫），将 `iFloats = (n <= 128) ? (6*(n+8)) : 8` 扩展为   fp=4d9fc0f4
- 判定: no-change
- 已执行: 是
- 证据: 执行体未产出有效修改（改了又回退 / 拒绝执行）
