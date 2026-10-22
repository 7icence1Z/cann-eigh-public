# 夜间迭代任务书 · 第 23 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- 方向: 草案严重违规（试图改 host/kernel workspace 以扩展 n>128），本方案强制纠偏回 n<=128 精度/数值根因修复。完全冻结 Process() 内的 wsSlots / iFloats 分配、else if (n <= 128) 分支结构及 A/Q 的 UB 驻留模型。针对 n=64/128 在 dstedc 多层分治合并（merge）中的特征向量正交性坍塌与重根/簇根精度损失，在 submit/code/op_kernel/linalg_eigh.cpp 内实施三项函数/变量级数值修复：1) 在 M1DLaed2（deflation 收缩）中，将 givens 旋转与合并判据 tol = 8.0f * eps * max(|d_i|, |z_i|) 的微元比较强化：对 |z_i| <= tol 的近似零耦合及 |d[jp] - d[j]| <= tol 的紧密簇根，计算 c = d_j / r, s = d_jp / r 时必须用 r = sqrtf(d_j*d_j + d_jp*d_jp) 的防溢出形式（先按 m = fmaxf(fabsf(d_j), fabsf(d_jp)) 缩放），并严格将旋转同步作用到 Q2 对应列；2) 在 M1DLaed4（长期方程求根）与 M1DLaed3（Gu-Eisenstat 向量重构）中，修复 d_i - lambda_k 的相消误差：在 M1DLaed4 迭代求得第 k 个根后，必须直接将紧邻极点的差值 delta_j = d_j - lambda_k（特别是 j=k 与 j=k+1 两个极点直接用迭代累加步长 tau 精确维护，禁止事后用 d[j] - w[k] 硬减）写回 workspace 的 delta 段；在 M1DLaed3 计算修正向量 v_i = sqrt(w_i) * prod_{j!=i}((d_j - lambda_i)/(d_i - d_j)) 时，将连乘积拆分为分子/分母交错比值 prod *= ((d_j - lambda_i) / (d_i - d_j))，防止 n=128 时 128 项连乘发生 FP32 上溢/下溢（0/0 -> NaN）；3) 保持 R12 成功的紧凑步长 n 单列归一化（mgs-normalize-only）：在 M1DLaed3 生成 Q 列及 M1DBacktransform（Householder 逆变换）结束后，按紧凑步长 n 对每列 q_j 做 inv_norm = 1.0f / sqrtf(sum_i q_{i,j}^2 + 1e-30f) 缩放，绝不引入列间点积投影（严禁 mgs-full-orthogonalization）。实现陷阱防范：所有 d_j - lambda_k 的局部修正量禁止依赖 FMA 技巧（防止被 -ffast-math 优化失效），而是直接依赖 M1DLaed4 内部以 pole 为原点的局部平移坐标 origin + tau；保持所有 LocalTensor 大小与 Pipe 同步事件配对不变。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp
- 预期: 消除 n=64/128 在 dstedc 3~4 层 merge 时的 (d_j - lambda_k) 相消误差与 Gu-Eisenstat 连乘上溢/下溢，彻底修复紧簇特征值对应的特征向量正交性损失与列翻转，将 tc1/tc7 (n=128) 的 pr 从 0.9336/0.9453 提升至 0.999~1.0，同时确保 n=25 (1.0) 与 n=50 (0.9997) 零回退。
- 验收标准: 1) 编译与门禁检查：`bash submit/check_build.sh` 返回 EXIT=0，且 `bash work/nightly/tools/check_domain.sh` 输出 PASS（确认 op_host 未被触碰、wsSlots/iFloats/else if (n <= 128) 未被修改）。2) 本地精度与回归验证：执行本地测试脚本涵盖 n=16, 25, 50, 64, 128（uplo=0/1），检查无任何 NaN/Inf 及 UB 越界报错；判据：n=25 的 pr_w=1.0, pr_V=1.0；n=50 的 pr_V >= 0.9997；n=64 和 n=128 的最大正交性残差 ||V^T V - I||_max < 1e-5、重构残差 ||A V - V diag(W)||_max / ||A|| < 1e-5，且 pr_w=1.0, pr_V >= 0.999（反号列数相比 R12 基线显著下降或清零）。
- 风险: 1) 编译器 -O2/-ffast-math 可能会重排 (d_j - origin) - tau 为 (d_j - (origin + tau)) 导致极点差值再次失效，必须将 d_j - origin 存入临时数组或用显式分步变量阻断重结合；2) M1DLaed3 交错乘除若遇到 d_i == d_j（未完全 deflate 的极近根）会产生除零，分母必须加 copysignf(fmaxf(fabsf(diff), 1e-30f), diff) 保护；3) 严禁在 M1DLaed3/M1DLaed4 中新增大块 LocalTensor 导致超出 192KB UB 上限，必须复用现有的 wsSlots 切片。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
必须在 M1DDlartg(L394)/M1DDlaed1(L2048)->M1DDlaed2(L1805)->M1DBacktransform(L2370) 的 TwoFloat 生成链中定位基准 A (n=100, uplo=0, seed=12345) 第 99 列的符号反转点并定点修复; M1DDlaed2 旋转消元必须作用在耦合向量 z 上（严禁用对角元 d_j/r, d_jp/r 计算 c, s），且全程保持 TwoFloat 运算禁止退化为 float; 验收严格绑定基准 A (n=100, batch=1, uplo=0, seed=12345 达 pr_V=1.000000, mism=0/10000)，剔除无效的 uplo=1 测试且不改动 L2609 wsSlots 与 L2721 分支
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT **缺陷**

1. 目标—手段自相矛盾（致命）：方案声称修复 dstedc merge 的"特征向量正交性坍塌"，却明确禁止任何列间投影/MGS，唯一手段是单列归一化。归一化只改列长、不改列间夹角，正交残差不会因此下降——pr 0.9336→0.999 的因果链不成立。
2. 内部矛盾：要求把 delta_j "写回 workspace 的 delta 段"，同时"完全冻结 wsSlots/iFloats"。若现有切片无富余空间，该修复无处落地甚至越界；风险段仅以"复用现有切片"搪塞，无容量证据。
3. 验收含无效信号：要求覆盖 uplo=1，而任务书
- claude-haiku-5-5: REJECT **缺陷：**

1. **Givens 旋转公式有数学错误。** 方案用 `c = d_j/r, s = d_jp/r` 做 deflation 旋转，但 LAPACK DLAED2 的 deflation 旋转系数应由 z 分量决定（`c = z_j/τ, s = z_jp/τ`）。用 d 代替 z 会改变被消去的分量，无法消除近似耦合，反而可能破坏正交性。"先按 m 缩放"也没有给出具体代码形式。

2. **验收口径违规。** 约束明确"只用 uplo=0"，但验收条款同时要求 uplo=0/1 两组测试。

3. **判据可能不可达。** FP
- glm-5.3-flash: PASS **缺陷：**

1. **结构臆测风险**：M1DLaed2/3/4、“delta 段”、Gu-Eisenstat 重构等函数/变量级细节均未在任务书中核实，若 R 系列源码中 merge 数值路径并非如此命名/组织，整套修复落点全部落空，一次提交即浪费。
2. **预期收益缺乏支撑**：tc1/tc7 pr≈0.93 的根因未被诊断定位到“合并相消误差”——正交性坍塌更可能来自真机 bf16 中间精度与 24 核切片切分（本地 FP32 无法复现），方案三项修复全部针对 FP32 相消，本地绿≠平台增益，0.93→1.0 的断言过于乐观。
3. **
- gpt-6-luna: REJECT - 交错计算乘积并不能保证避免溢出/下溢：连乘结果仍可能超出 FP32 范围，单个分子/分母之比也可能先溢出；方案据此承诺修复 n=128 精度，依据不足。
- 仅做列归一化不会改善列间正交性，不能支撑“彻底修复”正交性坍塌的预期。
- 验收包含 `uplo=1`，与任务指定只用 `uplo=0` 冲突，且会引入已知假阳性。
- 不建议按当前方案执行；应先改用有缩放累积的稳定乘积，并修正验收口径。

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
- 每次改动前先备份到 `work/nightly/rounds/round-23-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。