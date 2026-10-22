# 夜间迭代任务书 · 第 38 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
- R37 fp=-------- [no-change] 双轨并进（纠偏草案「不碰 n>128」的过时约束，同时完成 n≤128 稳定排序接入与 n>128 GM workspace 路径扩展）： | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R36 fp=-------- [no-change] 【双线推进：打通 n>128 真实 GM workspace 路径 + 修复 n=64/128 符号/数值尾差】 | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R35 fp=-------- [no-gain] 双线并进，同时解决 n=64/128 跨核写竞争与 n>128 占位路径（4个0分点）问题： | 平台均分=1.0000; 平台真值=0.6566
- R34 fp=-------- [no-change] 双线并进但物理隔离：主线实现真正可跑的 n>128 (n≤kGmMaxN=256) GM 分块路径（消灭 idx 2/5/8/11 四个 0 分点），支线排查并修复 n=64/128 的列符号翻转/尾数精度（冲刺 0.9336/0.9453 → 1.0），且确保 n≤128 基础路径与 n>128  | 执行体未产出有效修改（改了又回退 / 拒绝执行）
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

## ★★ 已知方向族（❌ 标记的**禁止再提**）
- `dlamrg-stable-tiebreak-wire` [已尝试] 轮次: R37
- `n256-gm-scalar-isolated` [已尝试] 轮次: R36
- `aiv-subblock-batch-stride` [已尝试] 轮次: R35
- `n-gt-128-gm-tiled-stage` [已尝试] 轮次: R34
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

### ★★★ 已由执行体（R31）核实的关键硬墙 —— 不要每轮重新发现
`Process()` 在**读取 A / 组装 `A_eff` / 初始化与写回 Q** 时，**无条件申请并使用 `n²` 大小的
UB 缓冲 `tA`、`tQ`**；而 `n>128` 的占位分支也依赖这些缓冲做 Jacobi 迭代。
真机 UB 约 **192KB** ⇒ `n=256` 时 `tA + tQ = 2 × 256² × 4B = 512KB`，**根本放不下**。
（⚠️ 本地 CPU 仿真的 UB 是**模拟的、不设硬限** ⇒ 本地能跑 n=256 却 `λ_relmax=1.000`。
 这就是「本地全绿 ≠ 平台通过」的具体来源。）

⇒ **正解不是把 `needGmWs` 上界改大**，而是**让 A/Q 不再常驻 UB**。三条路线（挑一条，写明取舍）：

| 路线 | 做法 | UB 压力 | 单轮可完成性 |
|---|---|---|---|
| **a) 分块 tile** | 按行块/列块处理，UB 只放 `kB × n` 条带，`tA`/`tQ` 复用同一块 | 中 | 较可能（可分批） |
| **b) GM 直算** | A/Q 全程驻 GM，UB 只做小窗 | 最小 | 难（改动面大） |
| **c) 最小第一步** | 只把 host 的 workspace 定量改成按 `(n,batch)` 计算 **+ 上界保护 + 早退日志**，让 n>128 形状至少能申请到 workspace，为后续分块铺路 | — | **最容易落地** |

⚠️ 若你判断 a/b 都超出单轮可安全完成的范围 ⇒ **本轮就落地路线 c**（它是真实、可验证、
可回滚的推进，不是敷衍），并把「下一步 = 实现哪个分块」写清楚。**不要以「无法安全落地」收尾。**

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
- 方向: 双线并进冲击12/12：(1)【n>128真GM路径工程扩展（消灭4个0分点）】① Host端 `op_host/linalg_eigh.cpp` Tiling中：将 `needGmWs = (n > 50 && n <= 128)` 放开为 `needGmWs = (n > 50 && n <= 256)`，按 `(n, batch)` 重新定量 `wsPerBatch = ((2*n*n + 16*(n+8) + 63) & ~63) * sizeof(float)` 并加GM上界保护（单batch控制在600KB内，总workspace不超过256MB上界）；② Kernel端 `op_kernel/linalg_eigh.cpp` 的 `Process()` 中：修正真实决策点（非虚构守卫），将 `iFloats = (n <= 128) ? (6*(n+8)) : 8` 扩展为 `iFloats = (n <= 256) ? (6*(n+8)) : 8`，重新计算 `wsSlots` 及GM基址偏移（`qGm`/`zGm`/`workGm`/`iworkGm` 32B对齐），并将分治主分支 `else if (n <= 128)` 扩展为 `else if (n <= 256)`，使 n=200/256 真正执行 `M1DTridiag` -> `M1DStedc`(GM分治) -> `M1DBacktransform` 全流程而非占位路径。注意UB缓冲分块：当 `n=256` 时单矩阵 `256*256*4B=256KB` 超出AI Core UB容量（192KB），在 `M1DTridiag`、`M1DBacktransform` 及 `M1DStedc` 的Givens旋转/GEMM合并中，必须按列/行块（如 `tileCols=32`）通过 `DataCopy` / `DataCopyPad` 分段流式读写GM，严禁一次性全量载入UB，且 `SetFlag/WaitFlag(HardEvent::MTE2_V / V_MTE3 / MTE3_MTE2)` 必须在循环内外严格配对。(2)【dlarfg符号约定对齐（攻克n=64/128的0.9336/0.9453）】审计 `M1DTridiag`（约L2272）中Householder反射生成的 `alpha`、`xnorm`、`beta`、`tau` 计算：严格对齐LAPACK 3.10+ `dlarfg` 语义 `beta = -copysignf(dlapy2(alpha, xnorm), alpha)`，避免使用 `alpha >= 0 ? -norm : norm` 导致 `-0.0f` 符号翻转或被 `-ffast-math` 优化；令 `tau = (beta - alpha) / beta`，缩放因子 `scale = 1.0f / (alpha - beta)`（用 `volatile float` 防止编译器重排破坏IEEE754舍入）。同步核对 `M1DBacktransform`（约L2370）应用 `I - tau * v * v^T` 时的内积符号与 `mgs-normalize-only`（R12成功族）单列归一化保护，不在后处理做启发式翻转。
- 目标文件: submit/code/op_host/linalg_eigh.cpp（Tiling workspace计算与needGmWs条件）；submit/code/op_kernel/linalg_eigh.cpp（Process()中wsSlots/iFloats/else if (n<=128)决策点、M1DTridiag约L2272、M1DStedc、M1DBacktransform约L2370）。
- 预期: (1) n=200与n=256脱离占位路径进入真GM分治路径，λ_relmax从1.000降至<1e-5，pr_V从0.0542/0.0629跃升至1.000000，平台4个0分点全绿；(2) 修复dlarfg的beta/tau符号后，基准A第99列反号消失（pr_V=1.0、反号列=0、mism=0），平台tc1/tc7从0.9336/0.9453提升至1.0；(3) n=16/25/50已得分路径（1.0/1.0/0.9997）零回退。
- 验收标准: 本地执行：(1) 基准A与dlarfg对拍：`cd /home/wzh/go/cannjudge/eigh && rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 100 1 0 12345 && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt`，判据：pr_V=1.000000、反号列=0/100、mism=0/10000；(2) n>128真GM路径验证：依次运行 `run.sh 200 1 0 12345` 与 `run.sh 256 1 0 12345` 并执行 `check_sim.py`，判据：λ_relmax < 1e-5、pr_V=1.000000、mism=0；(3) 存量全尺寸隔离回归：依次运行 n=16/25/50/64/128（含 `128 1 0 17` 和 `50 3 0 12345`），判据：n=16/25/64/128 的 pr_V=1.000000 且反号列=0，n=50 pr_V>=0.9997 不下降；(4) 构建与门禁：`bash submit/check_build.sh` EXIT=0，`bash work/nightly/tools/check_domain.sh` PASS，`verify.py` gate（SKIP_BUILD=0）全通过。
- 风险: (1) n=200/256 扩展时若某处临时Buffer按 `n*n` 在UB静态分配会导致UB溢出（>192KB）或静默踩内存，必须严格检查Kernel内所有LocalTensor大小并走GM分块流式搬运；非32B对齐的n（如n=200，200*4B=800B对齐，但子问题分割后尺寸不对齐）需用 `DataCopyPad` 或向上对齐64B stride处理；(2) dlarfg符号改动若影响 `n<=50` UB路径，可通过仅在 `n>50` 的 `M1DTridiag` 生效或先与 `dstedc_lapack.py` 逐位确认后再统一来隔离风险，保留 `mgs-normalize-only` 不扩张。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
严禁修改Host端`perCore`(L61)和Kernel端`wsSlots`(L2609)的`6*n*n+12*n+128`公式，TwoFloat(8B)下`TfCtx`需6个n²槽，缩减为`2*n*n`必致`VB`(L2731)及后续段GM越界; Kernel端L2617-2618的`tA`/`tQ`在`n=200/256`时静态分配`2*n*n*4B`(最高512KB)直接撑爆188KB UB，扩展`n<=256`必须先将`tA`/`tQ`改为UB分块或直接读写GM; 本轮必须聚焦唯一硬验收目标（基准A `n=100` 第99列反号），在`M1DDlartg`(L394)/`M1DDlaed2`(L1805)/`M1DDlaed1`(L2048)/`M1DTridiag`(L2272)中与参考实现逐点对拍定位符号翻转点，不得与`n>128`重构捆绑提交
审核给出上述反对理由。**你有权推进**，但必须在报告里**说明你如何规避该风险**。
⚠️ **优先做小步、可回滚的改动**（哪怕只改一处、只动一个分支、只加一段日志）——`no-change`（一行不改）是本循环**最差**的结果：它既不产生信息也不推进。
⚠️ 若确实无法安全改动代码，本轮**必须产出一份可复用的诊断证据**（不是只写「无法定位」）：例如把某函数的输入/输出逐值 dump 成文件、把失配定位到**具体行号**、给出一个最小反例输入、或写出一份「下一步需要什么证据」的可执行清单。**证据也要落盘**并在报告里给出路径。⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: PASS 缺陷：
1. n>128 GM 路径仅放开阈值和“分块流式”原则，未给出分治递归分割、子问题尺寸及 workspace 偏移的具体调整；n=256 时子问题仍可能 >128，现有递归假设易致 UB 越界或逻辑错误。
2. `iFloats` 简单改为 `6*(n+8)` 缺乏对 n=256 整数工作数组需求的验证，可能不足。
3. dlarfg 符号修复仅凭基准 A 第99列反号推断，未提供 n=64/128 精度损失与符号的直接证据，可能无效。

方向必要且验收明确，值得夜间试跑，但需优先验证 n=200/256 的 workspace 与 UB 分块
- claude-haiku-5-5: REJECT **缺陷（要点）**

1. **两条主线捆绑，无法归因。** 把 n>128 规模扩展和 dlarfg 符号修复合在一个方案里。若 12 点只过 9 点，无法判断哪条改动造成回退或未生效。
2. **dlarfg 根因未经证实。** 方案断言 `alpha>=0 ? -norm : norm` 与 `-copysignf` 的差异（-0.0、ffast-math）导致 n=64/128 的 0.9336/0.9453，但没有给出对拍证据。两者在非零 alpha 下数值等价，这一解释缺乏依据。`volatile float` 也不是正确的精度手段，还会拖
- glm-5.3-flash: PASS **缺陷：**

1. **期望(2)证据链断裂**：tc1/tc7 平台 0.9336/0.9453 的失败机制未证实为符号问题——本地 n=64/128 本就 pr_V=1.0，平台差距更可能来自 bf16 中间精度（与基准A n=100 的反号不是同一复现路径）。方案把符号修复直接绑定 tc1/tc7→1.0 缺乏平台失败的对齐复现，属假设性收益。
2. **dlarfg 修复不完整**：只搬 `beta/tau` 主式，未实现 LAPACK 的 xnorm 过小重缩放分支；`volatile float` 防 fast-math 是脆弱手段，应先
- gpt-6-luna: REJECT - 具体缺陷：`volatile` 不能阻止 `-ffast-math` 假设有符号零/忽略次正规数；方案还漏掉 LAPACK `dlarfg` 的 safe-min 缩放，极小输入可能下溢，不能据此保证符号修复。
- n>128 真 GM 路径值得做，但应先单独扩展并验证；dlarfg 补齐安全缩放及编译选项验证后再合并。当前方案不宜整体照此执行。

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
- 每次改动前先备份到 `work/nightly/rounds/round-38-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。