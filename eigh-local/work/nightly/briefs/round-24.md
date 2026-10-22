# 夜间迭代任务书 · 第 24 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
- R23 fp=86365436 [no-change] 草案严重违规（试图改 host/kernel workspace 以扩展 n>128），本方案强制纠偏回 n<=128 精度/数值根因修复。完全冻结 Process() 内的 wsSlots / iFloats 分配、else if (n <= 128) 分支结构及 A/Q 的 UB 驻留模型。针对 | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R22 fp=60f862de [no-change] 在 `M1DDlaed1` 的 `k != 0`（发生 deflation）分支及其子过程 `M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 内部，逐值对拍定位整列符号翻转的生成点并原位修复。严禁触碰 `Process()` 内的 `wsSlots`/`iFloats`/`el | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R21 fp=eeaf96f6 [exception] (无方向)  fp=eeaf96f6 | TypeError: expected string or bytes-like object, got 'int'
- R20 fp=0f1be9c0 [❌已否证] 严格锁定 n<=128 精度提升，禁止修改任何 n>128 规模守卫上界、workspace 切片布局及 A/Q 的 UB 驻留模型。在 submit/code/op_kernel/linalg_eigh.cpp 中定位分治合并阶段的旋转生成函数（Dlartg / M1DDlartg）及 M1DDl | ❌否证（Gemini 数学驳回）：方案在 `Dlartg` 中去掉缩放直接算平方和会导致 FP32 溢出/下溢、`f==0` 分支符号定义与 LAPACK 标准相反会直接制造反号列，且在本地已全绿、真机浮点差异已排除的前提下锁定 `n<=1
- R19 fp=-------- [❌已否证] Kahan 点积修补 + 全列正交化 | ❌否证（同族 R18/R15/R14/R13）：无有效产出（用户关机中断 daemon）
- R19 fp=-------- [❌已否证] aligned_n=((n+7)&~7) 对齐步长 + DataCopyParams/blockLen + 全列 MGS | ❌否证（审核：tQ 仅分配 n*n，按 ldq 寻址必 UB 越界）：执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 中不存在 ⇒ 未实施
- R18 fp=-------- [❌已否证] 单遍残差探测 + 条件触发两遍 MGS（Kahan Twice-is-Enough）+ 两次显式归一化 | ❌否证（同族 R13/R15，属全列正交化线）：改了代码但提交解析失败（假失败）；平台 6ad0a3d8 @17:58 实际成功，逐点与 R12 相同 ⇒ 中性
- R17 fp=-------- [❌已否证] DGKS 判据驱动的条件重正交化替换后处理逻辑 | ❌否证（本族经审核数学驳回 + 自测回归失败）：执行体自行尝试后回退（n=128b16s42 有 4 batch 失败，pr_V 最低 0.984741）
- R16 fp=-------- [planner-fail] (planner 未产出方向) | dsv41 连续 3 次返回非 JSON ⇒ 本轮无方向（非方向性失败）
- R15 fp=-------- [❌已否证] 无条件全列 MGS + maxAbs 符号对齐（KahanDot/MGS2） | ❌否证（审核：跨不同特征值投影会破坏 AV=VΛ）：执行体拒绝执行
- R14 fp=-------- [❌已否证] 在 PostMGSAndNormalizeCols 内 GetPhyAddr/qPtr 纯标量精度补强 | ❌否证（同族 R13）：执行体拒绝执行（任务书与审核约束冲突）
- R13 fp=-------- [❌已否证] 把 PostMGSAndNormalizeCols 升级为 AxpyCol/DotCol/ReduceSum + HardEvent 流水正交化 | ❌否证（审核数学驳回：跨不同特征值投影破坏 AV=VΛ）：执行体拒绝执行——任务书要求改A、审核约束禁止改A，自相矛盾 ⇒ 零产出
- R12 fp=-------- [improved] 新增 PostMGSAndNormalizeCols：紧凑步长 n 的列归一化 + 条件重归一化 | ★★平台提分成功（均分 58.47%→65.66%，提交 6ad09126 @16:39）：n=25→1.0000、n=50→0.99973。**此族有效，可作回归保护**
- R11 fp=-------- [❌已否证] two-float 基础算子 FMA 化（精度） | ❌否证（判别实验：属越界/错位类，非精度类）；同时把损坏收敛到 M1DDlaed1 的 k<n deflation 分支

## ★★ 已知方向族（❌ 标记的**禁止再提**）
- `dstedc-secular-gu-eisenstat-precision` [已尝试] 轮次: R23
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
- 方向: 【纠偏：草案的 large-n-gm-aq-offload 完全违背本轮硬约束（触碰了 n>128 规模、修改了 workspace 布局与 A/Q UB 驻留模型），已整体废弃并纠偏回 50<n<=128 的精度/数值根因修复】在不改变 op_host workspace 布局、不改变 Process() 中 wsSlots / iFloats / else if (n <= 128) 分支与 tA/tQ UB 驻留模型的前提下，精准修复 50<n<=128 (dstedc 分治路径) 中 n=64/128 在多层分治 merge 时的正交性坍塌与特征向量残差放大问题（将 pr 从 0.9336/0.9453 推向 1.0）。具体到函数与变量级的三处闭环修改：① laed4_secular_solve（久期方程求根与 shifted 差值输出）：根源在于求得特征值 λ_k 后，若直接用 d_i - λ_k 计算分母，当 z_i 极小或特征值簇集时会发生灾难性相消（Catastrophic Cancellation）。必须在迭代内部直接维护并输出精确的平移差值数组 delta[i] = (d[i] - d[origin]) - tau（其中 origin 为极点索引 k 或 k+1，tau 为相对于极点的偏移量），严禁在外部用 d[i] - lambda[k] 反推；同时在计算 ψ(τ) 与 ψ'(τ) 累加时，将平方项 z[i]*z[i]/delta[i] 置于 FP32 标量高精度路径，避免 Vector 降精度指令。② laed3_merge_vectors（Gu-Eisenstat 权重更新与特征向量合成）：用乘积公式更新修正向量 w_i（即 zhat_i）时，替换直接连乘为对数域累加 + 符号跟踪，或采用逐项比值交错相乘：`prod *= ((delta_k[j] / (d[i] - d[j])) * ...)`，即把分子 `delta_k[j]`（来自第 k 个根的精确 delta）与分母 `d[i] - d[j]` 按索引 j 一一配对相除后再累乘，彻底消除 K>60 时连乘的上溢/下溢（FP32 指数范围限制）；计算出原始特征向量 u_k[i] = zhat[i] / delta_k[i] 后，立即在紧凑步长 K 上执行单列 Euclid 范数归一化（沿用 R12 成功的 `mgs-normalize-only` 机制：先求 max_abs 缩放防下溢，再算 sum_sq，乘以 `1.0f / sqrtf(sum_sq)`，严禁扩张为全列 MGS）。③ laed2_deflation（Givens 旋转归约条件与容差对齐）：将 deflation 判定阈值统一对齐 LAPACK 标准 `tol = 8.0f * EPS * max(|d[i]|, |d[j]|, |rho * z_norm|)`（其中 `EPS = 1.1920929e-7f`），修复原逻辑中因 rho 未归一化导致的过早或漏判 deflation；在 Givens 旋转作用到 Q 矩阵两列时，确保使用紧凑步长 n（ldq = n）并在 MTE2/Vector 混用处严格配对 `SetFlag/WaitFlag<HardEvent::V_S>`。关键实现陷阱防范：(a) CANN 编译器默认开启类似 `-ffast-math` 的重结合优化，在 `laed4` 计算 `(d[i] - d_origin) - tau` 时，必须将该函数挂载 `__attribute__((optimize("no-fast-math")))` 或用 `volatile float tmp = d[i] - d_origin; float delta_i = tmp - tau;` 阻止编译器将其合并重写回 `d[i] - (d_origin + tau)`；(b) 所有新增临时标量/小数组复用既有 `ws` 的 `iFloats` / `fFloats` 槽位，零新增 `pipe.InitBuffer` 以防 184KB UB 溢出。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp（仅修改 kernel 内 dstedc 相关的 laed2 / laed4 / laed3 数值计算子函数，严禁触碰 op_host/linalg_eigh.cpp 及 Process() 的 wsSlots / iFloats / else if (n <= 128) 分支结构）
- 预期: 消除 50<n<=128 分治树深度达到 2~3 层（n=64/128）时久期方程根邻近引发的 delta 相消误差与 Gu-Eisenstat 乘积上溢/下溢，使合成前的中间向量 Z 保持数值正交（||Z^T Z - I||_F 从 ~1e-2 降至 <1e-5）。预期 n=64 和 n=128 的 pr_V 从 0.9336 / 0.9453 提升至 ≥0.999，反号列与错位列清零；同时因未改动 n<=50 分支及任何内存/workspace 布局，n=15/16/25/50 保持逐位级零回归。
- 验收标准: 全部本地可执行、uplo=0：(1) 核心目标验证：依次执行 `bash work/dstedc/sim/run.sh 64 1 0 12345`、`bash work/dstedc/sim/run.sh 64 16 0 12345`、`bash work/dstedc/sim/run.sh 128 1 0 12345`、`bash work/dstedc/sim/run.sh 128 16 0 12345` 并运行 `python3 work/dstedc/sim/check_sim.py`，判据：n=64 与 n=128 的 pr_V 均由 ~0.93/0.94 提升至 ≥0.9990，λ_relmax < 5e-5，正交残差 ||V^T V - I||_max < 1e-4；(2) 基准 A 验证：`bash work/dstedc/sim/run.sh 100 1 0 12345 && python3 work/dstedc/sim/check_sim.py`，判据：pr_V ≥ 0.9950（高于基线 0.990100）、反号列 = 0；(3) 铁律回归保护：依次执行 n=16/25/50（batch=1 与 batch=16）的 `run.sh` + `check_sim.py`，判据：n=25 pr_V == 1.000000、n=50 pr_V ≥ 0.99973（与基线逐位一致，0 退化）；(4) 工程与域检查：`bash submit/check_build.sh` EXIT=0 且 `bash work/nightly/tools/check_domain.sh` PASS；(5) 使用 `SKIP_BUILD=0` 跑通 `verify.py`。
- 风险: 低-中。(a) 严守本轮禁令：零触碰 op_host、零触碰 workspace 切片与 A/Q 的 UB 驻留模型，完全规避了 GM 越界导致整批 case 归零的系统性崩盘风险；(b) 编译器优化陷阱：若 `volatile` 或 `no-fast-math` 未生效，`delta_i = (d[i] - d_origin) - tau` 会被指令重排优化掉导致修改无效（本地跑 n=64/128 的 check_sim.py 可立即检出）；(c) 标量循环耗时：n=128 的 Gu-Eisenstat 交错乘除在 AIV Scalar 单元执行约 O(n^2) 次浮点除法，耗时在毫秒级以内，远低于平台 timeout 阈值，且绝不触碰已否证的 `mgs-full-orthogonalization`、`two-float-fma` 与 `ldq-alignment`。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
必须在 `M1DDlartg` / `M1DDlaed1` → `M1DDlaed2` / `dlaed3` → `M1DBacktransform` 真实函数链中精准定位并修复 `n=100` 第 99 列的符号反转根因; 若修改 Gu-Eisenstat 权重更新，分子必须使用第 `j` 个根对第 `i` 个极点的差值 `delta_j[i] = d[i] - lambda[j]`（即 `prod *= delta_j[i] / (d[i] - d[j])`），严禁错写为 `delta_k[j]`; 任何临时槽位复用必须基于 `else if (n <= 128)` (L2721) 下的 `TfCtx tGm` 与 `wsSlots` 显式核算偏移，且禁用 Bisheng 不支持的 `__attribute__((optimize("no-fast-math")))`
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **致命实现缺口**：新增 `delta[i]`/`delta_k[j]` 数组要求“零新增 InitBuffer、复用 iFloats/fFloats”，但未给槽位容量、偏移、生命周期。n=128 多层 merge 下极易覆盖既有 workspace，造成 UB 越界或 A/Q 数据污染，本地仿真未必暴露。
- **编译器假设未验证**：`__attribute__((optimize("no-fast-math")))` 在 CANN/Bisheng 工具链未必支持；仅靠 `volatile` 会阻碍向量化，且不能确保重结合一定被禁用。
- **
- claude-haiku-5-5: REJECT **缺陷：**

1. **根因未经诊断。** 方案直接断言"d_i - λ_k 相消"和"FP32 上溢/下溢"是 pr 偏低的原因，但没有给出任何分层正交性或 delta 误差的实测数据。三处同时改动，一旦结果变化也无法归因。
2. **Gu-Eisenstat 公式有误。** 给出的 `prod *= delta_k[j] / (d[i] - d[j])` 把 delta 与分母按错误的索引配对。正确形式是 ẑ_i² = ∏_j(λ_j − d_i) / ∏_{j≠i}(d_j − d_i)，并且需要保留 z 的符号。照此实现会直接产生错误特征向量
- glm-5.3-flash: PASS **缺陷（要点）：**
1. UB 余量仅断言、未实测：①需新增 delta[n] 常驻数组，若既有 float 槽不足会静默溢出 UB；首跑前应先 dump ws 占用核实。
2. “n=15/16/25/50 逐位零回归”是断言而非验证：改动了 laed2/3/4，须先代码级确认这些子函数仅被 50<n≤128 分支引用。
3. `__attribute__((optimize("no-fast-math")))` 是 GCC 语法，ccec 支持性未证实，可能无效或编译失败；只应依赖 volatile 写序防重结合。
4. ② 伪代码含省略号、de
- gpt-6-luna: REJECT - **Gu-Eisenstat 乘积的索引不对。** 方案写的 `delta_k[j] / (d[i]-d[j])` 不是标准权重公式所需的分子 `d[i]-λ_j`（即对应根的 `delta_j[i]`）。照此实现会算错 `zhat`；单列归一化不能修复方向错误，也无法保证正交。
- 方案未说明每个根的 `delta` 如何保存、复用既有 workspace 是否有足够容量和无冲突；“零新增缓冲”不能替代容量与生命周期核验。
- 因核心权重公式有误，预期正交性和精度提升缺乏依据，且验收跑绿也不能证明平台真机通过。

VERDICT=REJECT

## 红线说明（消除歧义）
- **允许**：写本迭代自己的目录（`work/nightly/rounds/round-N-pre/` 快照、`briefs/`、`logs/`、`state/`）。
- **禁止**：改 `versions/`、`docs/`、`CHANGELOG.md`（工程资产），以及**为了让本地跑绿而修改测试脚本/资产**。

## 你要做的事（严格按序，每步先验证再下一步）
1. 先读 `/home/wzh/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp` 和 `submit/code/op_host/linalg_eigh.cpp`，
   理解当前分段逻辑（n≤25 dsteqr / 25<n≤50 dstedc-UB / 50<n≤128 dstedc-GM / n>128 return）。
2. 按上面的方向改代码。**只做这一个方向**，不要顺带重构。
3. 改完先跑本地语法验收: `bash /home/wzh/go/cannjudge/eigh/submit/check_build.sh`（必须 exit 0）。
4. 再跑本地仿真验证: `/home/wzh/go/cannjudge/pyvenv/bin/python /home/wzh/go/cannjudge/eigh/work/nightly/verify.py gate`
   （必须全绿）。若涉及大 n，额外跑一次对应形状（见 verify.py sim 用法）。
5. 若本地验收不过，回退你的改动（`git checkout` 或手动还原）并报告失败原因。

## 红线
- **不要**修改 `submit/code` 以外的任何文件（不要动 versions/ docs/ CHANGELOG.md）。
- **不要**提交到平台（提交由主控脚本做）。
- 每次改动前先备份到 `work/nightly/rounds/round-24-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。