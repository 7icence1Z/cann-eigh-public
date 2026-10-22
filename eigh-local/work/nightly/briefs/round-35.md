# 夜间迭代任务书 · 第 35 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R22 fp=60f862de [no-change] 在 `M1DDlaed1` 的 `k != 0`（发生 deflation）分支及其子过程 `M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 内部，逐值对拍定位整列符号翻转的生成点并原位修复。严禁触碰 `Process()` 内的 `wsSlots`/`iFloats`/`el | 执行体未产出有效修改（改了又回退 / 拒绝执行）
- R21 fp=eeaf96f6 [exception] (无方向)  fp=eeaf96f6 | TypeError: expected string or bytes-like object, got 'int'

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 双线并进，同时解决 n=64/128 跨核写竞争与 n>128 占位路径（4个0分点）问题：
1. 【修复 AIV SubBlock 跨核竞争与 GM Workspace 越界（保8冲1.0）】：在 `KernelLinalgEigh<DT_A>::Process`（约 L2568）中，910B 纯 Vector 算子在真机上 `GetBlockIdx()` 范围为 `0..47`（48个AIV），而 `GetBlockNum()` 常返回 AI Core 数 24。直接用 `batchStride = GetBlockNum()` 会导致 `blkIdx = 24..47` 与 `0..23` 重复计算同一批 batch 并无锁并发写回同一 GM 的 V/W，且 `wsGm[blkIdx * perCoreWs]` 若 host 仅按 24 核分配会触发 `blkIdx>=24` 踩内存。修改方法：在 Kernel 中令 `int32_t blkIdx = GetBlockIdx(); int32_t blkNum = GetBlockNum(); int32_t subNum = GetSubBlockNum(); int32_t totalBlocks = (blkIdx >= blkNum && subNum > 1) ? (blkNum * subNum) : blkNum;`（并在 Host 侧预留 `maxCores = coreNum * 2` 的 workspace 槽位以确保 `blkIdx < 48` 绝对安全），令 `batchStart = blkIdx; batchStride = totalBlocks;`。加轻量条件防护确保 `if (blkIdx >= totalBlocks) return;`。
2. 【打通 n>128 真正的 GM Workspace 路径（消灭4个0分点）】：纠偏原草案“不触碰 n>128”的错误保守策略，将 `n<=128` 实测已 PASS 的 `dstedc` GM 分治路径扩展至 `n<=256`（覆盖 n=200/256）：
  (a) Host 侧（`linalg_eigh.cpp` Tiling 函数）：将 `needGmWs = (n > 50 && n <= 128)` 扩展为 `needGmWs = (n > 50 && n <= 256)`（或 `n > 50`）。重算单核 Workspace 大小：`nAligned = ((n + 7) / 8) * 8`，单核 `perCoreWsFloats = wsSlots * nAligned * nAligned + 6 * (n + 8)`（满足 Q 矩阵双缓冲、Z 矩阵暂存及 dstedc 整型/浮点辅助数组），总大小 `totalWsBytes = max(48, batch) * perCoreWsFloats * sizeof(float)`，并设置安全上界保护（如 `<= 256MB`，n=256 时 48 核约需 `48 * (4*256*256 + 1600) * 4B ≈ 50.6MB`，远在安全线内）。
  (b) Kernel 侧（`Process()` 约 L2570-2650）：① 将 `iFloats = (n <= 128) ? (6 * (n + 8)) : 8;` 改为 `iFloats = (n <= 256) ? (6 * (n + 8)) : 8;`（確保 UB 内的整型工作区 `iwork/indxq/ coltyp` 充足，n=256 时 `6*264*4B = 6336B` 仅占 UB 极小部分）；② 将 `else if (n <= 128)` 分支条件改为 `else if (n <= 256)`，使 n=200/256 真正进入 `dstedc` + Householder 逆变换的 GM 协同路径，彻底摆脱跳过分治的占位逻辑；③ 检查该分支内 UB 切片大小，当 `n=256` 时，确保单次搬入 UB 的分块（tile）与 `TQue`/`TBuf` 分配总和严格 `<= 192KB`（避免 n²=65536 floats = 256KB 整块塞入 UB 导致越界，沿用已有的按列/分块流式 GM<->UB 搬运机制）。
  (c) 关键实现陷阱规避：GM<->UB 搬运当 `n=200`（非 8 floats / 32B 对齐）时，严格使用 `nAligned = ((n + 7) / 8) * 8`（即 200 恰好是 8 的倍数 = 800B，32B 自然对齐！256 也是 32B 对齐，64/128 同理；对 n=25/50 维持原有的 `DataCopyPad` 逻辑不变）；GM Workspace 读写前后必须配对 `PipeBarrier<PIPE_ALL>()` 或 `SetFlag/WaitFlag` 防止多轮分治合并时读写乱序；保留 R12 成功的 `mgs-normalize-only` 后处理，不引入全列 MGS。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp（KernelLinalgEigh<DT_A>::Process 内的 blkIdx/totalBlocks 计算、iFloats 分配、else if (n <= 256) 分支）与 submit/code/op_host/linalg_eigh.cpp（Tiling 函数的 needGmWs 判定与 workspace 大小按 48 子核及 n<=256 重定量）
- 预期: 1) n=200/256 不再走占位分支，λ_relmax 从 1.000 降至 <1e-4，pr_V 从 0.05/0.06 跃升至 >0.99+，平台 4 个 0 分点全部激活拿分；2) 真机 48 个 AIV 子核的 batch 步长与 GM workspace 偏移彻底隔离，消除 n=64/128 在多 batch 下的跨核并发写踩踏，tc2/tc8 收敛至 1.0；3) n=16/25/50/64/128 本地回归精度与 R12/R19 基线逐位一致。
- 验收标准: 本地执行以下命令且全部达标：
1) 编译与领域检查：`bash submit/check_build.sh` (EXIT=0) && `bash work/nightly/tools/check_domain.sh` (PASS)；
2) n<=128 零回退回归（保护已有8个点）：依次跑 `n=16, 25, 50(b=3), 64, 128` (uplo=0/1)，`check_sim.py` 输出 n=16/25/64/128 的 `pr_V == 1.000000, mism == 0`，n=50 `pr_V >= 0.9997`；基准 `n=100 b=1 u=0 s12345` 的 `pr_V >= 0.990100`；
3) n>128 破零验证（攻克4个0分点）：本地跑 `n=200 b=1 u=0` 与 `n=256 b=1 u=0`（及 u=1），验证 `λ_relmax < 1e-3`（彻底告别 1.000 的占位输出），`pr_V >= 0.99`；
4) 多核 batch 分片压力测试：跑 `n=64 b=32` 与 `n=128 b=32`，验证无 workspace 越界且 `pr_V == 1.0`。
- 风险: 1) UB 容量风险：n=256 时 `iFloats = 6*(256+8) = 1584 floats (6.3KB)`，必须确认 `else if (n <= 256)` 分支内没有按 `n*n` 在 UB 上静态开 Buffer（n<=128 分支本来就是借道 GM workspace 存 Q/Z 矩阵，仅在 UB 开行/列工作区，需核实 UB 行缓冲维度已由 `128` 放宽至 `256` 即 `maxN = 256`）；2) 子核数计算兼容性：仿真器与真机的 `GetBlockNum()`/`GetSubBlockNum()` 返回值可能不同，用 `(blkIdx >= blkNum && subNum > 1) ? (blkNum * subNum) : Max(blkNum, blkNum * subNum)` 并在 Host 侧统一按 `coreNum * 2`（至少 48 核）分配 Workspace，可兼顾仿真与真机且零越界风险。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
聚焦修复符号生成链（`M1DDlartg` L394 / `M1DDlaed1` L2048 / `M1DDlaed2` L1805 / `M1DBacktransform` L2370）以消除 `n=100` 第99列反号; 严禁修改 L2617-2618 `pipe.InitBuffer(tA/tQ, n * n * sizeof(float))` 所依赖的 `n<=128` 边界（`n=256` 时 `tA+tQ` 达 512KB 必致 UB 溢出崩溃）; 严禁使用依赖 `blkIdx` 的非一致分片步长 `totalBlocks`（会使 `0..23` 与 `24..47` 核的 `batchStride` 分别为 24 和 48 从而加剧跨核写冲突）
审核给出上述反对理由。**你有权推进**，但必须在报告里**说明你如何规避该风险**。
⚠️ **优先做小步、可回滚的改动**（哪怕只改一处、只动一个分支、只加一段日志）——`no-change`（一行不改）是本循环**最差**的结果：它既不产生信息也不推进。
⚠️ 若确实无法安全改动代码，本轮**必须产出一份可复用的诊断证据**（不是只写「无法定位」）：例如把某函数的输入/输出逐值 dump 成文件、把失配定位到**具体行号**、给出一个最小反例输入、或写出一份「下一步需要什么证据」的可执行清单。**证据也要落盘**并在报告里给出路径。⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT 1. **跨核竞争修复逻辑自相矛盾**：`totalBlocks = (blkIdx >= blkNum && subNum > 1) ? (blkNum * subNum) : blkNum` 使 `blkIdx<blkNum` 的核 stride=24，`blkIdx≥blkNum` 的核 stride=48，两类核 batch 序列必然重叠（如 batch 24），仍会无锁并发写同一 GM。正确应统一 `totalBlocks = blkNum * subNum`，`batchStride = totalBlocks`，`batchStart = 
- claude-haiku-5-5: REJECT **缺陷：**

1. **分片公式自相矛盾。** `totalBlocks` 依赖每个核自己的 `blkIdx`：`blkIdx>=blkNum` 的核算出 48，其余核算出 24。各核的 `batchStride` 不一致，batch 会重复或漏算，比原问题更糟。`if (blkIdx >= totalBlocks) return;` 也几乎不会触发，因为 `totalBlocks >= blkIdx` 恒成立。
2. **分片与 Host 分配口径不一致。** 风险段给出 `Max(blkNum, blkNum*subNum)`，正文给出条件三元式
- glm-5.3-flash: REJECT **缺陷：**

1. **target_tc 与任务书冲突**：现状明确 tc2/5/8/11 是 n=200/256 的 0 分点；方案把 tc2/tc8 当成 n=64/128 的 0.9336/0.9453 精度点来“保8冲1.0”，点位归因错乱，验收预期失真。
2. **漏改关键守卫**：真实决策点包含 `Process()` 内 `wsSlots`（n>50 才申请 workspace），方案只改了 host 侧 `needGmWs`、`iFloats`、`else if (n<=256)`，未显式覆盖 kernel 侧 `wsSlots` 
- gpt-6-luna: REJECT - **跨核分片逻辑有致命错误**：`totalBlocks` 对 `blkIdx<blkNum` 取 24、对其余取 48，导致两组 AIV 的步长不同；batch 24–47 可能被重复处理，竞争写回仍未消除。应统一使用实际总 AIV 数作为所有 block 的步长。
- **n>128 扩展缺少容量依据**：仅把守卫改到 256、按公式扩 workspace，不足以证明 `dstedc` 辅助区布局及所有 UB 缓冲适配 200/256；需核对实际切片与搬运尺寸。
- 验收还纳入 `uplo=1`，与任务要求只以 `uplo=0` 验收不符。

*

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
- 每次改动前先备份到 `work/nightly/rounds/round-35-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。