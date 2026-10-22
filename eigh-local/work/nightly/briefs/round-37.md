# 夜间迭代任务书 · 第 37 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R23 fp=86365436 [no-change] 草案严重违规（试图改 host/kernel workspace 以扩展 n>128），本方案强制纠偏回 n<=128 精度/数值根因修复。完全冻结 Process() 内的 wsSlots / iFloats 分配、else if (n <= 128) 分支结构及 A/Q 的 UB 驻留模型。针对 | 执行体未产出有效修改（改了又回退 / 拒绝执行）

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 双轨并进（纠偏草案「不碰 n>128」的过时约束，同时完成 n≤128 稳定排序接入与 n>128 GM workspace 路径扩展）：
1. 【n≤128 精度修复：Dlamrg 稳定 Tie-Break 接入】将已实现的稳定 `Dlamrg` helper（签名带 `d_hi`/`d_lo` 或双字比较、支持 `dtrd1/dtrd2 = ±1`、严格 1-based 索引）正式接入 `M1DDlaed1`（约 L2077 的 `INDXQ` 归并）与 `M1DDlaed2`（内部对 `D` 和 `INDXC` 的归并排序调用点）。比较谓词必须为：`bool le = (d_hi[a] < d_hi[b]) || (d_hi[a] == d_hi[b] && d_lo[a] < d_lo[b]) || (d_hi[a] == d_hi[b] && d_lo[a] == d_lo[b] && idx_a < idx_b)`（当无 `d_lo` 时退化为 `(d[a] < d[b]) || (d[a] == d[b] && idx_a < idx_b)`，确保左半段 `i` 严格优先于右半段 `j`），消除近简并特征值因排序不稳定导致的 `INDXQ`/`INDXC` 置换翻转及整列符号反号。
2. 【n>128 0分点清零：扩展 GM Workspace 与 Process 分支】
   a) Host 侧 (`submit/code/op_host/linalg_eigh.cpp` 的 `TilingFunc`)：将 `needGmWs = (n > 50 && n <= 128)` 放宽为 `needGmWs = (n > 50 && n <= 256)`（或 `n > 50` 并带安全上界）。按 `(n, batch)` 重新定量 `wsBytes`：确保每个 core/batch 的 GM workspace 容纳完整 `Q` 缓冲（`3 * n * n` floats）+ 整型工作区 `iFloats = 6 * (n + 8)`（8字节/32字节对齐上取整）+ 浮点工作区 `wFloats`（覆盖 `D, E, Z, DLAMDA, W, S` 等至少 `8 * n + 256` floats），并加上界断言防止超出昇腾单算子 workspace 上限。
   b) Kernel 侧 (`submit/code/op_kernel/linalg_eigh.cpp` 的 `Process()`)：更新真实决策点——将 `iFloats = (n <= 128) ? (6 * (n + 8)) : 8` 改为 `iFloats = (n <= 256) ? (6 * (n + 8)) : 8`；同步扩展 `wsSlots` 的步长计算（以 `n_pad = (n + 7) & ~7` 计算单矩阵跨度）；将 `Process()` 分支中的 `else if (n <= 128)` 扩展为 `else if (n <= 256)`，使 `n=200, 256` 真正进入基于 GM workspace 的 `M1DDstedc` 分治路径而非占位路径。
3. 【关键工程陷阱防护】① UB 容量红线：`n=256` 时 `n*n*4 = 256KB` 远超 UB 容量，必须确认 `n > 128` 路径中 `M1DDlaed2`/`M1DDlaed3`/`M1DGemm` 的大矩阵 `Q`/`Q2` 切片严格走 GM 驻留 + UB 分块流式搬运（复用 `n=100/128` 已跑通的 GM tile 机制，严禁在 UB 静态/动态分配 `n*n` 数组，确保 `iFloats` 在 UB 中仅占 `6*264*4 = 6336B`）；② 非 8 倍数对齐（针对 `n=200`）：`200 * 4 = 800B` 天然满足 32B 对齐，但分治子问题维度 `n1, n2`（如 `100, 50, 25`）在 GM<->UB `DataCopy` / `DataCopyPad` 时必须按 8 floats (32B) 向上对齐 stride 或使用 `DataCopyPad`，且 `PipeBarrier<PIPE_ALL>()` / `SetFlag/WaitFlag` 严格成对，防止尾块踩内存。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp（Dlamrg 定义及 M1DDlaed1 @ L2077、M1DDlaed2 调用点；Process() 内 wsSlots / iFloats / else if (n <= 128) 分支）、submit/code/op_host/linalg_eigh.cpp（TilingFunc 内 needGmWs 条件与 workspace 大小计算）
- 预期: 1) Dlamrg 稳定 tie-break 消除近简并簇内排列歧义，n=64/100/128 的反号列归零，tc1/tc7 升至 1.0；2) n=200/256 脱离占位路径进入真实 DSTEDC GM 分治路径，λ_relmax 从 1.000 降至 <1e-5，pr_V 从 0.05/0.06 跃升至 1.0，平台 4 个 0 分点全部打通；3) n≤128 既有 PASS 点零退化，冲击 12/12 全 PASS。
- 验收标准: 本地必须按序全绿通过以下门禁（任一失败即定位或回退）：
1) 编译与领域门禁：`bash submit/check_build.sh` (EXIT=0) && `bash work/nightly/tools/check_domain.sh` (PASS)；
2) 基准 A（n=100 排序稳定性硬验收）：`rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 100 1 0 12345 && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt` 判据：`pr_V=1.000000`、反号列=0/100、`mism=0/10000`；
3) 基准 B（n=128 精度验收）：`OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 128 1 0 17 && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt` 判据：`pr_V=1.000000`（或反号列=0 且 mism 较基线显著下降）；
4) n>128 扩展路径硬验收（n=200 & n=256）：分别执行 `OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 200 1 0 17` 与 `run.sh 256 1 0 17` 并跑 `check_sim.py`，判据：`λ_relmax < 1e-4` 且 `pr_V >= 0.999`（彻底摆脱 0.05/0.06 占位态）；
5) 小规模全回归保护：依次跑 `run.sh` 覆盖 `n=16, 25, 50(b=3), 64`，判据：`n=16/25/64` 的 `pr_V=1.000000`，`n=50` 的 `pr_V >= 0.9997`（不低于 R12 计分版）。
- 风险: 1) 稳定 Dlamrg 改变近简并特征值排列顺序后，可能与 Dlaed3 权重向量 `W` 的符号约定产生耦合；若基准 A/B 或 n=50/64 出现新反号，需检查 `INDXQ` 1-based 下标映射是否与 `Dlamrg` 输出严格对齐。
2) `n=200/256` 开启后，若 `M1DDstedc` 内部仍有按 `128` 硬编码的局部缓冲（如栈数组 `float tmp[128]` 或 UB tile 尺寸假定 `n<=128`），会导致栈溢出或越界写；修改 `else if (n <= 256)` 前必须全文件检索 `128` 字面量，将所有与维度 `n` 绑定的局部索引/临时缓冲上限同步提升至 `256`（或 `264`）。若本地 `n=200/256` 仿真通过但 `n<=128` 回归受损，必须先保 `n<=128` 全绿再排查 workspace 步长隔离。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
严禁修改n>128相关分支（L2617-2618的tA/tQ在UB无条件分配n*n*4B，n=256时仅此两项即占512KB直接撑爆UB，且与本轮唯一目标无关）; 聚焦M1DDlaed1(L2048)/M1DDlaed2(L1805)/M1DBacktransform(L2370)/Dlartg(L394)排查n=100第99列符号翻转根因; 若接入Dlamrg稳定排序，相等时必须严格按左运行段优先（<=）归并，不得用未证明单调性的归并索引idx_a < idx_b代替
审核给出上述反对理由。**你有权推进**，但必须在报告里**说明你如何规避该风险**。
⚠️ **优先做小步、可回滚的改动**（哪怕只改一处、只动一个分支、只加一段日志）——`no-change`（一行不改）是本循环**最差**的结果：它既不产生信息也不推进。
⚠️ 若确实无法安全改动代码，本轮**必须产出一份可复用的诊断证据**（不是只写「无法定位」）：例如把某函数的输入/输出逐值 dump 成文件、把失配定位到**具体行号**、给出一个最小反例输入、或写出一份「下一步需要什么证据」的可执行清单。**证据也要落盘**并在报告里给出路径。⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: UNKNOWN 缺陷：
1. n>128 扩展只改阈值/分支和粗算 wsBytes，未给出 Host/Kernel 完全一致的精确公式（batch>1、n_pad、32B 对齐、iFloats 字节化），易 GM/UB 越界。
2. 未列出 `M1DDstedc` 内潜在 128 硬编码/栈数组/UB tile 上限的具体替换点；仅“必须检索”不够，n=200/256 可能踩内存。
3. 稳定 Dlamrg 与 n>128 扩展耦合，回归
- claude-haiku-5-5: REJECT **缺陷（按严重度）**

1. **三项改动打包成一次迭代，无法归因。** 稳定 tie-break、host workspace 放宽、kernel 分支扩展到 256 同时落地。若 n≤128 回归，无法判断是 Dlamrg 还是 workspace 步长造成，违背"先保 n≤128 全绿"的原则。
2. **前置条件未验证就写进方案。** 风险 2 要求先全文检索 `128` 字面量，但这应是执行前门禁，不该是风险项。方案还假定 `d_lo`/二字比较 helper "已实现"，却未核实其存在与签名。
3. **验收 B 为弱条件。** "pr_
- glm-5.3-flash: PASS **缺陷**

1. **双轨并进与 50 次提交上限冲突**：串行叠加 Dlamrg 精度修复 + n>128 路径扩展，且 acceptance 要求先 2/3 后 4/5 全绿，一旦 track 1 引入 INDXQ 排序变化导致回归，需反复二分耦合变量（方案自身在 risk 也承认两者可能耦合），一次迭代内完成不现实。
2. **门禁依据全是本地仿真**：现状明确本地全绿≠平台通过（真机 bf16 中间精度 + 24 核切片严苛 2—4×），方案未设任何平台真机/的 tiling 数值核对作为独立门禁，n=200/256 的 `pr_V>=0.9
- gpt-6-luna: REJECT - 稳定归并谓词有具体漏洞：用 `idx_a < idx_b` 代替“相等时优先左运行段”，只有索引值恰好按运行段递增时才等价。`INDXQ/INDXC` 是归并索引，方案未证明这一前提；相等值仍可能被错排，达不到稳定性目标。
- GM 扩展只给出缓冲区估算，未明确 `wsSlots` 的实际槽数与 host 分配如何对应；仅改阈值可能造成 workspace 越界或槽间重叠。n≤128 排序修复与 n>128 路径扩展同时实施，也会增加定位回归的难度。

**不建议按现方案直接执行**；先明确归并段优先规则与 workspace 布局，再分阶段验证。 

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
- 每次改动前先备份到 `work/nightly/rounds/round-37-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。