# 夜间迭代任务书 · 第 34 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
- R33 fp=-------- [no-change] 双线推进：(1) 实现 n>128 真正 GM workspace 与 A/Q 全卸载路径，解除 n=200/256 的 4 个 0 分占位；(2) 修复 n=64/128 的 0.9336/0.9453 符号翻转与尾差，冲击 12/12 PASS。 | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R32 fp=-------- [no-change] 双管齐下解决 n=64/128 符号缺陷与 n>128 占位 0 分问题： | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R31 fp=69dbd433 [no-change] 实现「真正的 n>128 GM workspace 路径」并守住 n<=128 全部回归点——把 `Process()` 中仅对 `50<n<=128` 生效的 GM dstedc 分支扩展至 `50<n<=256`，同时剥离 `n>128` 时的 `n²` 级 UB `tA`/`tQ` 分配，使  | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R30 fp=dc0f35f8 [no-change] 草案严重违规（试图修改 n>128 workspace 布局与 A/Q UB 驻留模型），本轮予以彻底推翻并纠偏回『n<=128 精度/数值根因修复』。针对 n=64/128 分治树深度达到 2~3 层时出现的 pr≈0.9336/0.9453 精度折损（近简并特征值在 FP32 下求根与重构时的灾 | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R29 fp=29c33028 [no-change] 【纠偏】原草案严重违背硬性方向锁定（触碰了禁止的 n>128 规模扩展、workspace 切片布局与 A/Q 的 UB 驻留模型），本方案将其彻底驳回并拉回 n<=128 精度/数值根因修复。根因定位：n=64/128 走 dstedc 分治路径（Process() 中的 else if (n < | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R28 fp=-------- [no-change] 【方向纠偏】原草案 `gm-dstedc-beyond-128` 严重违反本轮硬性锁定（严禁触碰 n>128、严禁修改 `Process()` 内的 `wsSlots`/`iFloats`/`else if (n <= 128)` 及 `op_host` workspace 切片布局与 A/Q UB | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R27 fp=f9f7e25f [no-change] 【纠偏：草案严重违反硬性约束，企图修改 n>128 路径、workspace 布局与 UB 驻留模型，且引用了虚构的 L2586 守卫。本方案彻底废除草案，严格锁定 n=64/128 的数值精度根因修复，冻结 Process() 中的 wsSlots / iFloats / else if (n < | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R26 fp=eeaf96f6 [planner-fail] (无方向)  fp=eeaf96f6 | (无)
- R25 fp=eeaf96f6 [planner-fail] (无方向)  fp=eeaf96f6 | (无)
- R24 fp=5e789075 [no-change] 【纠偏：草案的 large-n-gm-aq-offload 完全违背本轮硬约束（触碰了 n>128 规模、修改了 workspace 布局与 A/Q UB 驻留模型），已整体废弃并纠偏回 50<n<=128 的精度/数值根因修复】在不改变 op_host workspace 布局、不改变 Proce | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R23 fp=86365436 [no-change] 草案严重违规（试图改 host/kernel workspace 以扩展 n>128），本方案强制纠偏回 n<=128 精度/数值根因修复。完全冻结 Process() 内的 wsSlots / iFloats 分配、else if (n <= 128) 分支结构及 A/Q 的 UB 驻留模型。针对 | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R22 fp=60f862de [no-change] 在 `M1DDlaed1` 的 `k != 0`（发生 deflation）分支及其子过程 `M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 内部，逐值对拍定位整列符号翻转的生成点并原位修复。严禁触碰 `Process()` 内的 `wsSlots`/`iFloats`/`el | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R21 fp=eeaf96f6 [exception] (无方向)  fp=eeaf96f6 | TypeError: expected string or bytes-like object, got 'int'
- R20 fp=0f1be9c0 [❌已否证] 严格锁定 n<=128 精度提升，禁止修改任何 n>128 规模守卫上界、workspace 切片布局及 A/Q 的 UB 驻留模型。在 submit/code/op_kernel/linalg_eigh.cpp 中定位分治合并阶段的旋转生成函数（Dlartg / M1DDlartg）及 M1DDl | ❌否证（Gemini 数学驳回）：方案在 `Dlartg` 中去掉缩放直接算平方和会导致 FP32 溢出/下溢、`f==0` 分支符号定义与 LAPACK 标准相反会直接制造反号列，且在本地已全绿、真机浮点差异已排除的前提下锁定 `n<=1

## ★★ 已知方向族（❌ 标记的**禁止再提**）
- `n-gt-128-gm-aq-offload` [已尝试] 轮次: R33
- `dlaed2-ctot-accumulation` [已尝试] 轮次: R32
- `large-n-gm-workspace-path` [已尝试] 轮次: R31
- `dlaed3-lode-secular-reconstruct` [已尝试] 轮次: R30
- `laed4-gu-eisenstat-eta-recompute` [已尝试] 轮次: R29
- `slaed4-loewner-kahan-precision` [已尝试] 轮次: R28
- `slaed4-delta-secular-precision-fix` [已尝试] 轮次: R27
- `dstedc-secular-gu-eisenstat-precision` [已尝试] 轮次: R23,R24
- `dlaed1-deflation-sign-source` [已尝试] 轮次: R22
- `dlartg-exact-givens` [❌已否证·禁止再提] 轮次: R20
- `mgs-full-orthogonalization` [❌已否证·禁止再提] 轮次: R13,R14,R15,R18,R19b
- `ldq-alignment` [❌已否证·禁止再提] 轮次: R19
- `mgs-full-orthogonalization-dgks` [❌已否证·禁止再提] 轮次: R17
- `planner-no-direction` [已尝试] 轮次: R16
- `mgs-normalize-only` [已尝试] 轮次: R12
- `two-float-fma` [❌已否证·禁止再提] 轮次: R11

## ★ 本轮唯一硬验收目标（任务书补充十 · 主控指定）
基准 A：`n=100 batch=1 uplo=0 seed=12345`
```bash
cd /home/wzh/go/cannjudge/eigh
rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 100 1 0 12345
PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt
```
判据（三条全中才算过）：`pr_V=1.000000` · `反号列=0/100` · `mism=0/10000`
（当前实测：`pr_V=0.990100 mism=99/10000 反号列=1[99]`；第 99 列是**完美特征向量、只是整体符号反**。）

## 若本轮改 n>128（用户目标 12/12，允许且需要）
kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`、host `needGmWs=(n>50 && n<=128)`
⇒ 现状 n>128 走**占位路径、dstedc 分治段没跑**。**本机实测**（2026-10-15）：
```
n=128  pr_V=1.000000 mism=0/16384      λ_relmax=3.3e-07   PASS
n=200  pr_V=0.054225 mism=37831/40000  λ_relmax=1.000     FAIL（特征值差 100%）
n=256  pr_V=0.062851 mism=61417/65536  λ_relmax=1.000     FAIL
```
本地验收命令（⚠️ 必须用独立 OUT，勿踩 daemon 的 state/simbuild）：
```bash
cd /home/wzh/go/cannjudge/eigh
rm -rf /tmp/v && OUT=/tmp/v bash work/dstedc/sim/run.sh <n> <batch> 0 101 /tmp/v/out.txt
PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/v/out.txt
```
判据：`pr_V >= 0.99` 且 `λ_relmax < 1e-3`（`λ_relmax=1.0` 表示特征值完全没算对）。
**三条隔离要求**（否则打坏现有 8 个点）：改 workspace 定量 / 改 iFloats 与分段 / 改分支，
且**提交前必须本地回归 n=16/25/50/64/128 全绿**。

## 本轮方向（planner 已定）
- 方向: 双线并进但物理隔离：主线实现真正可跑的 n>128 (n≤kGmMaxN=256) GM 分块路径（消灭 idx 2/5/8/11 四个 0 分点），支线排查并修复 n=64/128 的列符号翻转/尾数精度（冲刺 0.9336/0.9453 → 1.0），且确保 n≤128 基础路径与 n>128 扩展路径在内存与分支上严格解耦。

【一、工程扩展：n>128 (128 < n <= kGmMaxN=256) 真正的 GM 分治路径】
1. **统一常量与 Host/Kernel 内存账本（防越界与 UB 溢出）**：
   - 在 `op_host/linalg_eigh.cpp` 与 `op_kernel/linalg_eigh.cpp` 顶部同步定义 `constexpr int32_t kGmMaxN = 256; constexpr int32_t kTileFloats = 4096;`（16KB）。
   - **Host 侧 (`TilingFunc`)**：修正 `needGmWs = (n > 50 && n <= kGmMaxN);`。重算单核 GM workspace：`size_t perCore = static_cast<size_t>(2) * (6 * n * n + 12 * n + 128 + 2 * kTileFloats) * sizeof(float);`，总大小 `totalWs = perCore * num_cores_aiv`，并加显式上界断言 `totalWs <= 64 * 1024 * 1024`（64MB 保护，绝不放开到 n=512）。
   - **Kernel 侧 (`Process()` 账本与 InitBuffer)**：
     * 修正 `iFloats = (n <= 50) ? 8 : ((n <= kGmMaxN) ? (6 * (n + 8)) : 8);`（对齐 32B，即向上取整到 8 floats 倍数）。
     * 修正 `wsSlots` 分配与 `tA` / `tQ` 的 UB 尺寸：当 `n <= 128` 时维持 `n * n * sizeof(float)` 逐字节不变；当 `128 < n <= kGmMaxN` 时，`tA` 与 `tQ` 仅分配 `kTileFloats * sizeof(float)` (16KB)，从而将 n=256 时的 2×256KB=512KB 巨型常驻直接砍到 32KB，确保总 UB 占用 `ubBytes <= 176KB`（留足 16KB 编译器/硬件余量）。对于 `n > kGmMaxN`，保留兜底退回分支。

2. **新增 `M1DBacktransformGm`（消除 Q 矩阵 256KB UB 常驻）**：
   - 在 `M1DBacktransform(LocalTensor<float>& out, ...)` 旁并列新增 `M1DBacktransformGm(const TfCtx& tf, GlobalTensor<float>& gmZ, LocalTensor<float>& ubTileA, LocalTensor<float>& ubTileB, int32_t n)`，**原函数一行不改**。
   - 逻辑：Householder 逆变换 $V = Q_{hh} \cdot Z_{dstedc}$。对 $k = n-2 \dots 0$，将 reflectors 向量 $v_k$ 读入 `ubTileA`，将 `gmZ` 的列分批（每批 `batchCols = kTileFloats / stride_n`，确保单列或多列适应 16KB）搬入 `ubTileB`，在 UB 内计算 $\tau_k v_k^T Z_{sub}$ 及 rank-1 更新，再写回 `gmZ`。每个 reflector 步之间必须严格插入 `PipeBarrier<PIPE_ALL>()` 或 `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>( EVENT_ID0 )` 成对同步，严禁读写踩踏。

3. **新增 `else if (n <= kGmMaxN)` 执行分支（隔离原 `else if (n <= 128)`）**：
   - **阶段 1（A 入 GM）**：分块将 `Agm[batch_offset]` 经 `tA`（16KB tile）搬运并转为 FP32 落盘到 GM `ws` 的 `AB` 段（按 `n` 行逐批搬运，若 `n` 非 8 倍数如 n=200，200×4=800B 天然 32B 对齐，直接 `DataCopy`；若存在非 8 倍数尾块，使用 `DataCopyPad` 配合 `DataCopyExtParams`）。
   - **阶段 2（三对角化与分治）**：调用现有的 `TridiagGm(tf, ...)` 与 `DstedcGm(tf, ...)`（确保传入的 `wsSlots` 偏移：AB=`0`, ZB=`n*n`, QB=`2*n*n`, W=`3*n*n` 等与 `n` 动态绑定，修复内部硬编码 128 步长）。
   - **阶段 3（回溯与 Normalize 保护）**：调用 `M1DBacktransformGm(...)` 得到最终特征向量矩阵于 GM `ZB` 段；随后分列经 `tA` 读回 UB，执行 `mgs-normalize-only`（R12 成功族：仅做单列 $\|v_j\|_2$ 归一化，修复分治累积尺度漂移，绝不开启全列正交），并加**确定性列符号锚定**。
   - **阶段 4（落盘 Vout/Wout）**：特征值由 UB 直接写出（若 n 非 8 倍数用 `DataCopyPad` 防踩踏相邻 batch），特征向量从 GM `ZB` 分块经 `tQ` 写出到 `Vout`。

【二、数值补强：n=64/128 (0.9336/0.9453 → 1.0) 符号/精度修复】
1. **根因定位與修复**：n=64/128 得分 ~0.94 且存在 `mism=99/10000 (反号列=1/100)`，核心是特征向量列符号的临界翻转（在主机/参考实现用最大绝对值元素定号时，若某列有两个绝对值极接近的分量 $|v_p| \approx |v_q|$，FP32 微小舍入会导致 argmax 跳变从而整列反号）或 Givens 旋转在小角度下的下溢。
2. **实施细节（仅在 `mgs-normalize-only` 尾部及 Secular 方程处微调，可通过宏或 n 条件开关控制以保 bit-identical 回归）**：
   - 在 `Dlasd4 / Secular` 求根与 z 向量构造中，对差值计算 $(\lambda_i - d_j)$ 强制使用 `__builtin_fmaf` 或加 `volatile float` 局部变量防止编译器结合律重排导致的精度丢失。
   - 在 `mgs-normalize-only` 单列归一化写回前，检查当前列的最大绝对值元素与次大绝对值元素是否处于临界竞争区（$||v_p| - |v_q|| < 10^{-5} |v_p|$），并对齐 LAPACK `dstedc` 原始符号演进路径（确保 Givens 旋转 $c, s$ 在 `r < 0` 时的符号约定与标准 `dlartg` 一致，不改算法族，仅修符号分支条件 `< 0.0f` vs `<= 0.0f`）。
   - **铁律**：若修改符号约定导致 n=16/25/50 出现任何偏离，则该符号微调仅对 `n >= 64` 生效，确保 n=16/25/50 100% 逐位不变。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp（Process L2556-2760 / InitBuffer L2616-2624 / UB 预算 L2583-2588 / 新增 M1DBacktransformGm / else if (n<=kGmMaxN) 分支 / n>=64 符号与归一化微调）+ submit/code/op_host/linalg_eigh.cpp（perCore L59 / needGmWs L61，同步常量 kGmMaxN=256 与 kTileFloats=4096）
- 预期: 1) n=200/256 走通 `else if (n <= kGmMaxN)` 分支，不再触发空跑返回，idx 2/5/8/11 从 0 分跃升至 ≥0.95~1.0；
2) n=64/128 通过修复 Secular 差值重排与 Givens 临界符号，消除那 1~2 列的随机反号，得分从 0.9336/0.9453 提升至 1.0；
3) 12/12 用例全通，总均分冲刺 99%+ ~ 100%。若 n>128 本地仿真出现 λ_relmax ≥ 0.1，则立即剥离 n>128 改动或判定大 n 数值链未就绪，绝不盲目消耗提交配额。
- 验收标准: 全部 uplo=0，本地先编译后仿真，以下四条判据必须**全部通过**才允许提交：
① **编译与域检查**：`bash submit/check_build.sh` EXIT=0 且 `work/nightly/tools/check_domain.sh` PASS。
② **小尺度零回归（Bit-Identical 铁律）**：对 n=16, 25, 50 (b=1, u=0, seed=12345) 执行 `rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh <n> 1 0 12345`，改前与改后的 `sim_out.txt` 的 md5 必须**完全一致**（n=25 保持 1.0，n=50 保持 ≥0.9997）。
③ **中尺度精度提升与不劣化（n=64/100/128）**：
   - 若未改动 `n<=128` 内部数值，则 `n=100 b=1 u=0 s=12345` 与 `n=128 b=1 u=0 s=17` 的 md5 必须与改前完全一致（`n=100` 至少满足 `pr_V>=0.990100, pr_w=1.0`；`n=128 s=17` 满足 `pr_V=1.000000, mism=0`）。
   - 对 `n=64` 与 `n=128` 扫描 seed ∈ {1, 7, 17, 42, 12345}，要求 `pr_w = 1.0` 且平均 `pr_V` 较改前提升（冲刺全 `pr_V >= 0.999`，反号列 = 0）。
④ **大尺度新增路径硬门禁（n=200/256）**：
   - 对 `n=200 b=1 u=0` 扫描 8 个种子 seed ∈ {1, 7, 17, 23, 42, 101, 12345, 9001}，以及 `n=256 b=1 u=0` 扫描 4 个种子 seed ∈ {1, 7, 17, 12345}（并加跑一组 `b=2` 验证多 batch GM 偏移与 `DataCopyPad` 无踩踏）：
   - 要求 **100% 种子满足** `λ_relmax <= 1e-3`、`pr_w >= 0.999`、`pr_V >= 0.95`（目标 `>= 0.99`）。
   - 熔断机制：任一种子若出现 `pr_V < 0.5` 或 `λ_relmax >= 0.1` 或 Simulator 报 UB/GM 越界异常，立即回退至 `work/nightly/rounds/round-N-pre/`，中止提交并输出完整诊断表格。
- 风险: 中高。
(a) **GM/UB 同步踩踏风险**：`M1DBacktransformGm` 在循环内高频交替执行 `DataCopy(UB<-GM)`、Vector 计算、`DataCopy(GM<-UB)`，若缺少 `SetFlag/WaitFlag<MTE3_MTE2>` 或 `PipeBarrier<PIPE_ALL>()`，会导致流水线读写竞态（数据错乱）。必须在每次 tile 写回 GM 后、下一轮读 GM 前加严密同步。
(b) **32B 对齐与尾块踩踏**：n=200 时特征值向量长 200 floats (800B，对齐 32B)，但若测试其它非 8 倍数 n 或多 batch 拼接，GM 写回必须用 `DataCopyPad` 避免覆盖相邻内存。
(c) **TridiagGm / DstedcGm 内部隐式步长假设**：需仔细核查这两个现有函数内部是否有写死的 `128` 尺寸数组（如局部栈数组 `float buf[128]`），若有必须全部扩充至 `kGmMaxN (256)`，否则 n=200/256 会发生静默栈溢出。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
剥离全部 n>128 (kGmMaxN=256) GM 分块扩展代码，保持 host@L59-63 及 kernel@L2609-2625/L2721 的内存账本与分支结构不变; 聚焦唯一硬目标基准 A (n=100,b=1,u=0,s=12345)，在 M1DDlartg@L394 / M1DDlaed1@L2048 / M1DDlaed2@L1805 / M1DBacktransform@L2370 链路定位第 99 列符号翻转的确切生成点并修复; 严禁在 PostMGSAndNormalizeCols@L2452 引入后置 argmax 强制定号或 __builtin_fmaf 盲改，确保 n=16/25/50 bit-identical
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **硬缺陷：GM workspace 账本自相矛盾**。按方案 `perCore≈3.1MB`（n=256），×48 AIV≈148MB，远超自设 64MB 断言；n=256 会直接触发保护，idx 2/5/8/11 仍打不通。
- **主线依赖未验证**：直接调用现有 `TridiagGm/DstedcGm` 支持 n>128，但方案只把“内部硬编码 128/栈数组”列为风险，未作为前置门禁；且 `tA/tQ` 改 16KB tile 后，若这些函数仍按 n² UB 使用会失效。
- **支线风险高**：n=64/128 符号修复涉及 FMA/vo
- claude-haiku-5-5: UNKNOWN 
- glm-5.3-flash: PASS **缺陷：**

1. **Workspace 账本自相矛盾（数字铁伤）**：按其公式，n=256 时 perCore = 2×(6·n²+12n+128+8192)×4B ≈ 3.2MB，×48 核 ≈ 148MB；n=200 ≈ 92MB——**双双撞死自家 64MB 断言**，host 阶段即中止，tc2/5/8/11 依旧 0 分（即便按 24 核，n=256 ≈ 74MB 仍超）。而 tc 实际 b=1/2，无理由按核全量复制，账本应按并发 batch 计；开工前必须修正。
2. **iFloats 改动未隔离**：新式 `(n<=kGmMax
- gpt-6-luna: REJECT - **明确的容量矛盾**：按方案公式，n=256 时 `perCore≈3.09 MiB`；即使按 24 核也约 74 MiB，超过其 64 MiB 上界，48 核则约 148 MiB。因此大尺度硬门禁无法按该账本通过。
- `n=64/128` 的根因仅是假设；改 Givens 符号约定可能改变特征向量，方案却没有可验证的定号规则，存在回归风险。

实现 GM 分块路径值得做，但此方案需先修正 workspace 预算并收敛数值改动；**不建议照案执行**。

VERDICT=REJECT

## 红线说明（消除歧义）
- **允许**：写本迭代自己的目录（`work/nightly/rounds/round-N-pre/` 快照、`briefs/`、`logs/`、`state/`）。
- **禁止**：改 `versions/`、`docs/`、`CHANGELOG.md`（工程资产），以及**为了让本地跑绿而修改测试脚本/资产**。

## 你要做的事（严格按序，每步先验证再下一步）
1. 先读 `/home/wzh/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp` 和 `submit/code/op_host/linalg_eigh.cpp`，
   理解当前分段逻辑（n≤25 dsteqr / 25<n≤50 dstedc-UB / 50<n≤128 dstedc-GM /
   **n>128 目前是占位路径，本轮可能要把它实现出来**）。
2. 按上面的方向改代码。**只做这一个方向**，不要顺带重构。
3. 改完先跑本地语法验收: `bash /home/wzh/go/cannjudge/eigh/submit/check_build.sh`（必须 exit 0）。
4. 再跑本地仿真验证: `/home/wzh/go/cannjudge/pyvenv/bin/python /home/wzh/go/cannjudge/eigh/work/nightly/verify.py gate`
   （必须全绿）。若涉及大 n，额外跑一次对应形状（见 verify.py sim 用法）。
5. 若本地验收不过，回退你的改动（`git checkout` 或手动还原）并报告失败原因。

## 红线
- **不要**修改 `submit/code` 以外的任何文件（不要动 versions/ docs/ CHANGELOG.md）。
- **不要**提交到平台（提交由主控脚本做）。
- 每次改动前先备份到 `work/nightly/rounds/round-34-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。