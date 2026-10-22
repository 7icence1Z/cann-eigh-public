# 夜间迭代任务书 · 第 29 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
- R28 fp=-------- [no-change] 【方向纠偏】原草案 `gm-dstedc-beyond-128` 严重违反本轮硬性锁定（严禁触碰 n>128、严禁修改 `Process()` 内的 `wsSlots`/`iFloats`/`else if (n <= 128)` 及 `op_host` workspace 切片布局与 A/Q UB | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R27 fp=f9f7e25f [no-change] 【纠偏：草案严重违反硬性约束，企图修改 n>128 路径、workspace 布局与 UB 驻留模型，且引用了虚构的 L2586 守卫。本方案彻底废除草案，严格锁定 n=64/128 的数值精度根因修复，冻结 Process() 中的 wsSlots / iFloats / else if (n < | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R26 fp=eeaf96f6 [planner-fail] (无方向)  fp=eeaf96f6 | (无)
- R25 fp=eeaf96f6 [planner-fail] (无方向)  fp=eeaf96f6 | (无)
- R24 fp=5e789075 [no-change] 【纠偏：草案的 large-n-gm-aq-offload 完全违背本轮硬约束（触碰了 n>128 规模、修改了 workspace 布局与 A/Q UB 驻留模型），已整体废弃并纠偏回 50<n<=128 的精度/数值根因修复】在不改变 op_host workspace 布局、不改变 Proce | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R23 fp=86365436 [no-change] 草案严重违规（试图改 host/kernel workspace 以扩展 n>128），本方案强制纠偏回 n<=128 精度/数值根因修复。完全冻结 Process() 内的 wsSlots / iFloats 分配、else if (n <= 128) 分支结构及 A/Q 的 UB 驻留模型。针对 | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R22 fp=60f862de [no-change] 在 `M1DDlaed1` 的 `k != 0`（发生 deflation）分支及其子过程 `M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 内部，逐值对拍定位整列符号翻转的生成点并原位修复。严禁触碰 `Process()` 内的 `wsSlots`/`iFloats`/`el | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R21 fp=eeaf96f6 [exception] (无方向)  fp=eeaf96f6 | TypeError: expected string or bytes-like object, got 'int'
- R20 fp=0f1be9c0 [❌已否证] 严格锁定 n<=128 精度提升，禁止修改任何 n>128 规模守卫上界、workspace 切片布局及 A/Q 的 UB 驻留模型。在 submit/code/op_kernel/linalg_eigh.cpp 中定位分治合并阶段的旋转生成函数（Dlartg / M1DDlartg）及 M1DDl | ❌否证（Gemini 数学驳回）：方案在 `Dlartg` 中去掉缩放直接算平方和会导致 FP32 溢出/下溢、`f==0` 分支符号定义与 LAPACK 标准相反会直接制造反号列，且在本地已全绿、真机浮点差异已排除的前提下锁定 `n<=1
- R19 fp=-------- [❌已否证] Kahan 点积修补 + 全列正交化 | ❌否证（同族 R18/R15/R14/R13）：无有效产出（用户关机中断 daemon）
- R19 fp=-------- [❌已否证] aligned_n=((n+7)&~7) 对齐步长 + DataCopyParams/blockLen + 全列 MGS | ❌否证（审核：tQ 仅分配 n*n，按 ldq 寻址必 UB 越界）：执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 中不存在 ⇒ 未实施
- R18 fp=-------- [❌已否证] 单遍残差探测 + 条件触发两遍 MGS（Kahan Twice-is-Enough）+ 两次显式归一化 | ❌否证（同族 R13/R15，属全列正交化线）：改了代码但提交解析失败（假失败）；平台 6ad0a3d8 @17:58 实际成功，逐点与 R12 相同 ⇒ 中性
- R17 fp=-------- [❌已否证] DGKS 判据驱动的条件重正交化替换后处理逻辑 | ❌否证（本族经审核数学驳回 + 自测回归失败）：执行体自行尝试后回退（n=128b16s42 有 4 batch 失败，pr_V 最低 0.984741）
- R16 fp=-------- [planner-fail] (planner 未产出方向) | dsv41 连续 3 次返回非 JSON ⇒ 本轮无方向（非方向性失败）

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 【纠偏】原草案严重违背硬性方向锁定（触碰了禁止的 n>128 规模扩展、workspace 切片布局与 A/Q 的 UB 驻留模型），本方案将其彻底驳回并拉回 n<=128 精度/数值根因修复。根因定位：n=64/128 走 dstedc 分治路径（Process() 中的 else if (n <= 128) 分支），在合并阶段特征向量出现约 5%~6.6% 的精度跌落（pr≈0.9336/0.9453），根源在于久期方程求根后直接使用近似特征值差 d_j - lambda_i 计算特征向量更新：当特征值簇集或间距极小时，FP32 下 d_j - lambda_i 发生灾难性相消（catastrophic cancellation），导致中间向量 z_j 与特征向量比率 z_j / delta_{j,i} 严重失真并破坏正交性。修复方案（纯标量寄存器级修改，不触碰任何 workspace 与 UB 布局）：1) 在 submit/code/op_kernel/linalg_eigh.cpp 的久期方程求根与合并函数（SecularSolve / Laed4 / DstedcMerge）中，将求根迭代从维护绝对根 lambda 改为严格维护相对于原点极点 d_k（或 d_{k+1}）的偏移量 tau，以及对全部极点的移位数组 delta[j] = (d[j] - d_origin) - tau；在牛顿/有理插值迭代步 delta_tau 中，同步以增量方式更新所有极点距离 delta[j] -= delta_tau，严禁在收敛后用 d[j] - lambda 反算。2) 引入 Gu-Eisenstat 乘积公式重算增广向量 v_j（即有效 z_j）：收敛得到所有 k 个根的精确距离矩阵 delta_mat[j][i] = d_j - lambda_i 后，按公式 v_j = sign(z_j) * sqrt( |rho| * prod_{i=0}^{k-1} |delta_mat[j][i]| / (prod_{i=0, i!=j}^{k-1} |d_j - d_i|) ) 重新计算合并秩-1 向量。为防止 n=64/128 时连乘发生 FP32 上下溢（overflow/underflow），必须在标量循环中采用对数域累加：float log_num = 0.0f, log_den = 0.0f; 累加 logf(fabsf(delta_mat[j][i])) 与 logf(fabsf(d[j] - d[i]))，最后通过 expf(0.5f * (logf(fabsf(rho)) + log_num - log_den)) 还原 v_j。3) 用重算后的 v_j / delta_mat[j][i] 构造中间特征向量矩阵并完成每列的紧凑步长 n 归一化（严格保留 R12 成功的 mgs-normalize-only 逻辑，不做全列 MGS）。4) 严禁修改 submit/code/op_host/linalg_eigh.cpp，严禁修改 Process() 中的 wsSlots、iFloats 及 else if (n <= 128) 分支结构。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp
- 预期: n=64 的 pr_V 从 ~0.9336 提升至 ≥0.999，n=128 的 pr_V 从 ~0.9453 提升至 ≥0.999；n=25 保持 1.0000，n=50 保持 ≥0.9997；pr_w 全部保持 1.0000。
- 验收标准: 1) 编译与规范检查：bash submit/check_build.sh 要求 EXIT=0；bash work/nightly/tools/check_domain.sh 要求 PASS；git diff submit/code/op_host/ 要求输出为空（确保未触碰 Host tiling/workspace）。2) 本地仿真精度与回归验证：执行 for n in 16 25 50 64 128; do OUT=/tmp/eigh_reg_$n bash work/dstedc/sim/run.sh $n 1 0 12345; PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/eigh_reg_$n/sim_out.txt; done；判据：n=16/25 的 pr_w=1.000000、pr_V=1.000000；n=50 的 pr_w=1.000000、pr_V≥0.999700；n=64 和 n=128 的 pr_w=1.000000、pr_V≥0.999000（显著超越 0.9336/0.9453 基线），且所有测试点反号列=0、λ_relmax≤1e-5。
- 风险: 1) 编译器浮点代数优化陷阱：bisheng 编译器在默认开启 -ffast-math / -funsafe-math-optimizations 时，可能将 (d[j] - d_origin) - tau 自动结合优化回 d[j] - (d_origin + tau) 从而使防止相消的移位失效；必须在关键差值变量（如 d_shift = d[j] - d_origin）上使用 volatile float 修饰或内联汇编屏障阻断结合律优化。2) 极近距离除零/Log 奇异陷阱：当 |d_j - d_i| 或 |delta_mat[j][i]| 接近 FLT_MIN 时，logf 会产生 -INF；需加下界保护 fmaxf(fabsf(val), 1e-37f)。3) 寄存器与栈空间限制：delta_mat[j][i] 若在栈上全量分配 k*k 个 float（k<=128 时为 64KB）会撑爆 AIV 标量栈，必须复用 TfCtx 中已有的临时段或采用两遍扫描法（第一遍求全部根 lambda_i 及对应原点偏移 tau_i、origin_i，第二遍在计算第 j 行时即时用 (d[j] - d[origin_i]) - tau_i 恢复精确 delta_{j,i}），实现 O(k) 标量空间占用，零新增 UB/GM 开销。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
必须锁定唯一验收目标 `n=100 batch=1 uplo=0 seed=12345`（确保 `pr_V=1.000000`、`反号列=0/100`）并纳入回归命令; 定位并修复符号翻转生成点（重点排查 `M1DDlartg`@L396-L407 中当 `f.hi == 0.0f && f.lo != 0.0f` 时丢失 `f.lo` 符号的 TwoFloat 边界缺陷，以及 `M1DDlaed1`→`dlaed3`→`M1DBacktransform` 链路中的符号确定逻辑）; 严禁在 TwoFloat 扩展精度框架（`M1DDlaed*`）中盲目降级塞入 FP32 `logf`/`expf` 重算或使用 `(d[j]-d[origin_i])-tau_i` 二次减法反算
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: UNKNOWN 
- claude-haiku-5-5: REJECT **缺陷：**

1. **根因未经验证。** 方案断言 pr_V 跌落来自 `d_j - λ_i` 的灾难性相消，但没有给出任何中间量诊断（如簇间距、δ 的相对误差、正交性残差）。已知现状提到平台 bf16 中间精度，它同样可能导致 0.93 左右的精度，方案没有排除这一解释。
2. **平台与本地的差距未被纳入判据。** 验收只看本地仿真的 pr_V≥0.999。但平台真机比本地严苛 2~4 倍，本地达标不能推出平台通过。
3. **共享路径风险。** 改动落在 `DstedcMerge` 和 `SecularSolve`，这些函数同时服务 n=25
- glm-5.3-flash: PASS **具体缺陷：**

1. **两遍扫描“恢复”公式不消除相消**：risk 3 给出的恢复式 `(d[j] - d[origin_i]) - tau_i` 本身仍是两步 FP32 减法链，与第 1 点承诺的“严禁反算 delta”自相矛盾——第二个减法照样可能相消，v_j/delta 的除法依然失真，精度提升的核心论据不成立。
2. **-ffast-math 假设未经核实**：方案断言编译器默认开启该优化，但未给出当前构建 flags 的验证步骤；若实际未开启，volatile/汇编屏障属 speculative churn，可能引入 stack s
- gpt-6-luna: REJECT - **优先级错位**：方案只修 n=64/128，却锁死 `wsSlots/iFloats` 和分支；这无法解决 n=256/200 当前跳过导致的 0 分，且 n=200 的特征值错误也不是修向量能解决的。
- **公式适用条件未交代**：Gu–Eisenstat 重算依赖同一未 deflate 的秩一问题、极点与根正确映射。方案未说明分治合并中的 deflation、排序及 rho 符号如何处理，直接套公式可能算错增广向量；`1e-37` 下限还会改变极小间距对应的结果。
- **验收不足**：本地全绿不代表平台真机通过，方案没有覆盖已知的 bf1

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
- 每次改动前先备份到 `work/nightly/rounds/round-29-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。