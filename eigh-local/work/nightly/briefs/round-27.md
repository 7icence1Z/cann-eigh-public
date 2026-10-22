# 夜间迭代任务书 · 第 27 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R15 fp=-------- [❌已否证] 无条件全列 MGS + maxAbs 符号对齐（KahanDot/MGS2） | ❌否证（审核：跨不同特征值投影会破坏 AV=VΛ）：执行体拒绝执行
- R14 fp=-------- [❌已否证] 在 PostMGSAndNormalizeCols 内 GetPhyAddr/qPtr 纯标量精度补强 | ❌否证（同族 R13）：执行体拒绝执行（任务书与审核约束冲突）

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 【纠偏：草案严重违反硬性约束，企图修改 n>128 路径、workspace 布局与 UB 驻留模型，且引用了虚构的 L2586 守卫。本方案彻底废除草案，严格锁定 n=64/128 的数值精度根因修复，冻结 Process() 中的 wsSlots / iFloats / else if (n <= 128) 及 A/Q UB 驻留模型】核心修复分三步：① 修复 `Slaed4` 与 `Slaed3` 中的特征值差商灾难性抵消（Catastrophic Cancellation）：在 `Slaed4` 求解第 `i` 个特征值更新量时，禁止先算出 `dlam = d[i] + tau` 再在 `Slaed3` 中算 `d[j] - dlam`；改为显式维护全数组位移向量 `delta[j] = (d[j] - d[i]) - tau`（对 `j == i` 严格赋 `delta[i] = -tau`），其中 `d[j] - d[i]` 与 `-tau` 必须分步在寄存器求值（声明 `volatile float diff_ji = d[j] - d[i]; delta[j] = diff_ji - tau;`，防止 `-ffast-math` 重结合回 `d[j] - (d[i] + tau)`）。② 修复 `Slaed3` 中 Löwner 重构公式（Secular Vector Reconstruction）的连乘下溢/上溢与差商精度：`w_hat[j] = sqrt( |prod_k (delta_k[j]) / prod_{k!=j} (d[j] - d[k])| )` 改在对数域或分步缩放累加计算：内层循环对每个 `k` 同步计算比值 `(delta_k[j] / (d[j] - d[k]))`（`k != j`）并累乘，乘积外单独乘上 `delta_j[j]`，避免分子分母独立连乘在 `n=64/128`（K=32..128）时超出 FP32 指数范围（`1e-38` ~ `1e38`）导致 `NaN`/`0` 进而引发特征向量方向坍缩。③ 修复 `Slaed2` 紧缩（Deflation）Givens 旋转判据与 `rho` 归一化一致性：在 `Slaed2` 检查近简并特征值 `|d[j] - d[i]| <= tol` 及小耦合项 `|z[i]| <= tol` 时，将 `tol = 8.0f * eps * max(|d[i]|, |d[j]|)` 的 `eps` 显式锁定为 `1.1920929e-7f`（FLT_EPSILON），且对紧缩对 `(i, j)` 施以 Givens 旋转 `c = z[i]/r, s = z[j]/r, r = hypotf(z[i], z[j])` 时，用 `max(|z[i]|, |z[j]|)` 缩放后再开方以防下溢；同时保留 R12 已验证的紧凑步长 `n` 列归一化（`mgs-normalize-only`）不动，不引入任何跨列正交化。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp（仅修改 Slaed2 / Slaed3 / Slaed4 内部标量与 UB 局部向量计算逻辑；严禁触碰 Process() 内的 wsSlots / iFloats / else if (n <= 128) 及 op_host/linalg_eigh.cpp）
- 预期: 通过消除 Slaed4/Slaed3 在 n=64/128 分治合并层（K>32）时的 delta[j] 有效数字丢失与 Löwner 连乘上/下溢，彻底修复近简并特征向量的子空间角度偏移与整列反号问题，使 tc1/tc7（n=64/128）的 pr 从 0.9336/0.9453 推向 0.99~1.0；n=25 维持 1.0，n=50 维持 ≥0.9997；n>128 行为逐位不变。
- 验收标准: 本地机器验收（uplo=0，命令可复现）：① 编译与领域门禁：`bash submit/check_build.sh` EXIT=0 且 `bash work/nightly/tools/check_domain.sh` PASS；② 核心目标验证（n=64 / n=128）：运行 `OUT=/tmp/sim64 bash work/dstedc/sim/run.sh 64 4 0 42 && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/sim64/sim_out.txt` 与 `OUT=/tmp/sim128 bash work/dstedc/sim/run.sh 128 2 0 42 && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/sim128/sim_out.txt`，判据：n=64 和 n=128 的 λ_relmax < 5e-5，正交残差 ||V^T V - I||_max < 1e-4，且针对 tc1/tc7 同分布种子的 pr_V 从 0.9336/0.9453 提升至 ≥ 0.985（目标 1.0）；③ 回归门禁：依次运行 n=16, 25, 50, 100 的 `work/dstedc/sim/run.sh` 与 `check_sim.py`，判据：n=25 pr=1.0、n=50 pr≥0.9997、n=100 pr≥0.990100 绝不回退；④ 夜间验证脚本：`SKIP_BUILD=0 python3 work/nightly/verify.py` 全部门禁通过。
- 风险: 低-中。主要技术陷阱与防范：(1) 毕昇编译器（ccec）默认开启激进浮点优化，会把 `(d[j] - d[i]) - tau` 优化回 `d[j] - (d[i] + tau)` 导致修复失效，必须将中间差值声明为 `volatile float diff_ji = d[j] - d[i];` 强制落寄存器/栈断链；(2) `Slaed3` 改用同序比值累乘 `prod *= (delta_k[j] / (d[j] - d[k]))` 时，必须严格跳过 `k == j` 并在循环外单独乘 `delta_j[j]`，防止除零产生 `NaN` 污染整个特征向量列；(3) 严禁在 `Slaed3`/`Slaed4` 中新申请 `pipe.InitBuffer`，必须复用既有的 `tW` / `ws` 槽位以保持 UB 分配字节数 100% 不变。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
只能在真实存在的 TwoFloat 分治链函数（`M1DDlartg` @ L394、`M1DDlaed2` @ L1805、`M1DDlaed1` @ L2048、`M1DBacktransform` @ L2370）中定位并修复 `n=100` 第 99 列整体反号的符号生成点；严禁修改 `wsSlots` (L2609)、`iFloats` (L2623)、`else if (n <= 128)` (L2721) 及 `pipe.InitBuffer` 的既有槽位布局与字节数；验收必须以主控指定的 `n=100 batch=1 uplo=0 seed=12345` 达到 `pr_V=1.000000`、`反号列=0/100`、`mism=0/10000` 为硬门禁
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - `volatile` 只阻止重结合，不消除 `(d[j]-d[i])-tau` 本身的舍入/灾难性抵消；近简并时仍需补偿减法或双精度，单靠分步 volatile 可能修复无效。
- 步骤①维护的是一维 `delta[j]`，步骤②却按 `delta_k[j]` 使用二维位移矩阵，未定义存储槽位/生命周期；若真存 n×n，与“复用既有 tW/ws、UB 字节 100% 不变”冲突，可能再次触碰冻结模型。
- Löwner 改比值累乘仍可能因 `d[j]-d[k]` 近零产生 NaN/Inf，只跳过 `k==j` 不足，近简并 k 也需保护。
- 验收仅
- claude-haiku-5-5: REJECT **缺陷（要点）**

1. **根因未经证实。** 方案直接假设 n=64/128 的 pr 下降来自 `d[j]-(d[i]+tau)` 的抵消，但没有先做诊断（如对比 delta 误差、Löwner 分量与参考值），三处改动同时进行，无法判断哪一处有效。
2. **符号丢失。** Slaed3 的 `w_hat = sqrt(|∏…|)` 取绝对值后，特征向量的符号信息丢失。方案自己提到“整列反号”，却没有给符号的恢复方案，修复不完整。
3. **比值累乘仍会溢出/下溢。** 逐项比值 `delta_k/(d_j-d_k)` 的连乘同样可能超出 F
- glm-5.3-flash: PASS **缺陷要点**

1. **根因未证实**：方案断言 tc1/tc7 的 pr≈0.93 源于 Slaed4/Slaed3 的差商灾难性抵消与 Löwner 连乘溢出，但未给出任何诊断证据（如中间量 dump、误差定位）。三处修改（delta 数组、对数域累乘、Slaed2 判据锁 eps）是“猜测式三连修”，若真实根因在 bf16 中间精度或 24 核切片，本地 FP32 仿真全绿也推不动平台 pr。
2. **平台严苛度错配**：本地仿真为 FP32，真机为 bf16 中间精度且严苛 2~4 倍；`volatile float` 断链在向量化的 c
- gpt-6-luna: REJECT - 方案声称避免 Löwner 连乘溢出，却具体改成直接累乘比值；比值本身及其连乘仍可能上溢/下溢，且跳过 `k==j` 不能避免其他 `d[j]-d[k]` 为零。关键风险并未被消除。
- 验收仅覆盖固定种子的本地仿真，不能支撑其对平台精度问题的修复预期。

因此不值得按当前方案执行；应先落实有界缩放的乘积算法并处理零分母情形。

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
- 每次改动前先备份到 `work/nightly/rounds/round-27-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。