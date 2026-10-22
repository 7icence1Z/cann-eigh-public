# 夜间迭代任务书 · 第 31 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R19 fp=-------- [❌已否证] Kahan 点积修补 + 全列正交化 | ❌否证（同族 R18/R15/R14/R13）：无有效产出（用户关机中断 daemon）
- R19 fp=-------- [❌已否证] aligned_n=((n+7)&~7) 对齐步长 + DataCopyParams/blockLen + 全列 MGS | ❌否证（审核：tQ 仅分配 n*n，按 ldq 寻址必 UB 越界）：执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 中不存在 ⇒ 未实施
- R18 fp=-------- [❌已否证] 单遍残差探测 + 条件触发两遍 MGS（Kahan Twice-is-Enough）+ 两次显式归一化 | ❌否证（同族 R13/R15，属全列正交化线）：改了代码但提交解析失败（假失败）；平台 6ad0a3d8 @17:58 实际成功，逐点与 R12 相同 ⇒ 中性

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 实现「真正的 n>128 GM workspace 路径」并守住 n<=128 全部回归点——把 `Process()` 中仅对 `50<n<=128` 生效的 GM dstedc 分支扩展至 `50<n<=256`，同时剥离 `n>128` 时的 `n²` 级 UB `tA`/`tQ` 分配，使 n=200/256 真正进入 dstedc 分治链。具体到函数/变量级改动（以 `n<=50`、`50<n<=128`、`128<n<=256` 三段严格隔离）：① **Host 侧** `submit/code/op_host/linalg_eigh.cpp` `TilingFunc`（L59-63）：将 `bool needGmWs = (n > 50 && n <= 128);` 改为 `bool needGmWs = (n > 50 && n <= 256);`。定量与上界保护：计算 `uint64_t perCore = 2ULL * (6ULL * n * n + 12ULL * n + 128ULL) * sizeof(float);`，总大小 `totalWs = static_cast<uint64_t>(usedCores) * perCore`（其中 `usedCores = std::min<uint64_t>(batch, maxCores)`，避免 batch<48 时虚占 152MB GM；若框架固定按 `maxCores` 计则加 `if (n > 256) needGmWs = false;` 保护，严防 n=512 触发 606MB OOM）。② **Kernel 侧内存預算与 InitBuffer** `submit/code/op_kernel/linalg_eigh.cpp` `Process()`（L2583-2635）：(a) 修正整数工作区大小：`uint32_t iFloats = (n <= 256) ? (6 * (n + 8)) : 8;`（原为 `n<=128`，消除 n=200/256 在 `dstedc` 树构建中对 `tI` 的 `SetValue` 越界）；(b) 修正 UB 守卫与 `tA`/`tQ` 尺寸：定义 `uint32_t aqFloats = (n <= 128) ? ((n * n + 7) & ~7U) : 64;`，L2586 守卫改为 `if (n <= 128 && (2 * aqFloats * 4 + ((n + 7) & ~7U) * 4 + m1Floats * 4 + iFloats * 4) > EIGH_UB_USABLE) return;`。**关键隔离**：`n<=128`（含 n=64/128）保留原汁原味的 `tA`/`tQ` UB 分配与搬运路径，确保 n=64/128 的 `0.9336/0.9453` 及本地 `1.0` 零回退；仅当 `n>128`（n=200/256，单块 n²=256KB > 192KB UB 上限）时，`tA`/`tQ` 缩减为 `64 floats (256B)` 作为单列/分块中转 buffer，`tM1` 保持 `m1Floats=8`。③ **Kernel 侧执行分支与 GM 搬运**（L2721）：将 `else if (n <= 128)` 改为 `else if (n <= 256)`，复用 `wsSlots = 6*n*n + 12*n + 128` 的 `TfCtx{tGm}` 布局（`AB/ZB/VB/DB/EB/TB2/TMP/QL` 偏移公式完全不变）。在 `50 < n <= 256` 分支内部对输入 A 加载与输出 V 写回做 `n<=128` vs `n>128` 分流：当 `n<=128` 时维持原 `tA`/`tQ` 全矩阵 UB 中转代码逐字不动；当 `n>128` 时，借用 `tW`（或 `tI` 之前的空闲 UB 行缓冲，对齐到 `nAligned = (n + 7) & ~7U`）逐列从 `aGm` 读入（处理 `uplo` 下三角镜像清零）并写入 `tGm[AB + col*n]`，在 `dstedc + Ormtr` 完成后（此时 `tGm[ZB]` 或 `tGm[AB]` 已存妥最终特征向量并完成 `mgs-normalize-only` 单列归一化），再逐列从 GM 经 UB 行缓冲通过 `DataCopyPad`（`n=200` 非 8 倍数，必须用 `DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0}` 配合 `SetFlag/WaitFlag<HardEvent::MTE2_MTE3>` 严格配对）写回输出 `vGm`。禁止触碰 `n<=50` 分支任何一行代码，禁止引入已否证的 `mgs-full-orthogonalization` 等族。
- 目标文件: submit/code/op_host/linalg_eigh.cpp（L59-63 TilingFunc 中 needGmWs 判定与 workspace 定量）；submit/code/op_kernel/linalg_eigh.cpp（L2583-2635 Process() 内 aqFloats/iFloats/UB 预算守卫/InitBuffer，L2721 else if (n<=256) 分支及 n>128 逐列 GM<->UB<->GM 搬运与 MTE2_MTE3 同步）
- 预期: 消除 n=200/256 落入占位路径导致的 λ_relmax=1.0（100% 误差）和 0 分现象，使 4 个大尺寸点真正跑完 GM dstedc 分治 + Householder 逆变换 + R12 列归一化链：n=200/256 本地 `λ_relmax < 1e-4`、`pr_V > 0.90`（冲击 1.0），平台总分从 8/12 推进至 10~12/12；同时因 `n<=128` 的 UB 分配和执行流 100% 保持原状，n=15/16/25(1.0)、n=50(0.9997)、n=64(0.9336/sim 1.0)、n=128(0.9453/sim 1.0) 绝对零退化。
- 验收标准: 本地机器可执行的 5 步门禁（全部使用 uplo=0）：1) 编译门：`bash submit/check_build.sh`，判据 EXIT=0 且无越界/未初始化 warning；2) 规范门：`bash work/nightly/tools/check_domain.sh`，判据输出 PASS；3) 存量回归门（必须逐点不降）：依次执行 `for cfg in "16 2 0 7" "25 1 0 11" "50 3 0 12345" "64 1 0 17" "128 1 0 17"; do bash work/dstedc/sim/run.sh $cfg && python3 work/dstedc/sim/check_sim.py; done`，判据：n=16/25/64/128 的 `pr_V == 1.000000` 且 `mism == 0`，n=50 的 `pr_V >= 0.9997`；4) n>128 新路径验收门：执行 `bash work/dstedc/sim/run.sh 200 1 0 17 && python3 work/dstedc/sim/check_sim.py` 与 `bash work/dstedc/sim/run.sh 256 1 0 17 && python3 work/dstedc/sim/check_sim.py`，判据：日志无 `[InitBuffer] curPoolAddr ... > 196608`、无 `SetValue: index ... > len` 异常，且 `λ_relmax < 1e-3`（脱离 1.0 占位态）、`pr_V >= 0.90`；5) 夜间总门禁：`SKIP_BUILD=0 python3 work/nightly/verify.py gate` 全绿，且确认打包脚本将 `op_host/linalg_eigh.cpp` 与 `op_kernel/linalg_eigh.cpp` 一并打入提交 payload。
- 风险: 中高。① **UB 溢出与改坏 n=128 风险**：若直接在 `n>50` 统一切换 `tA`/`tQ` 搬运逻辑，极易破坏 n=64/128 已验证的流水同步；解决方案是 `aqFloats` 与搬运代码以 `n<=128` 和 `n>128` 严格二分，n<=128 保持原代码不动。② **非对齐 DMA 踩踏风险**：n=200 时单列 800B（25 个 32B block，恰好 32B 对齐），但若未来测试其他非 8 倍数 n（如 n=199），GM 逐列读写必须使用 `DataCopyPad` 并在 UB 侧按 `nAligned = (n+7)&~7U` 步进，防止跨列污染。③ **GM<->UB 逐列拷贝流水竞态**：n>128 逐列循环复用同一个 UB 行 buffer 时，每轮迭代必须严格闭环 `SetFlag<MTE2_MTE3> -> WaitFlag<MTE2_MTE3> -> DataCopy(UB->GM) -> SetFlag<MTE3_MTE2> -> WaitFlag<MTE3_MTE2>`（或 `PipeBarrier<PIPE_ALL>()`），否则下一列的 `DataCopy(GM->UB)` 会覆盖上一列尚未写完的 UB 数据。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
方案必须严格针对本轮唯一硬验收目标（n=100 第99列符号翻转根因修复：排查 M1DDlartg/M1DDlaed1/M1DDlaed3/M1DBacktransform）；禁止脱离 n=100 符号修复目标去扩写 n>128 架构；若未来处理 n>128，必须按 row-major 逐行搬运或显式 scatter/gather，禁止将连续块 DataCopyPad 误作列搬运
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: UNKNOWN 
- claude-haiku-5-5: REJECT ## 缺陷（要点）

1. **根因未诊断就动手。** 方案假设 n>128 失败原因是 `iFloats` 越界和 UB 预算，但没有给出 n=200/256 下 `[InitBuffer]` 或 `SetValue` 异常的实测日志。λ_relmax=1.0 也可能来自占位 return 之外的其他逻辑，改动可能打在错误位置。

2. **UB 预算没有算。** 文中说 n=200 的单块 n²=160KB，却又说需要缩减 tA/tQ，前后不一致。n>128 分支里 `tW`/`tI` 的“空闲行缓冲”位置和大小都没有给出，188KB 上限是否够用无
- glm-5.3-flash: PASS ## 批评要点

1. **Host/Kernel workspace 定量不一致（实质缺陷）**：Kernel 复用的布局是 `wsSlots = 6*n*n + 12*n + 128`（float 槽位），而 Host 新增的 `perCore = 2*(6n²+12n+128)*sizeof(float)` 多乘了 2 且与 `iFloats = 6*(n+8)` 的整数区修正未对账。若按 `usedCores`（batch<48 时）申请而框架实际按 `maxCores` 计，或槽位公式与 `TfCtx` 偏移不匹配，n=200/256 会出现 
- gpt-6-luna: REJECT - **关键缺陷：逐列搬运与普通 row-major 张量布局不匹配。** `DataCopyExtParams{1, n*sizeof(float), 0, 0, 0}` 是连续拷贝；矩阵的一列在 row-major `aGm`/`vGm` 中是跨行步进的。照方案搬会把行块当列读写，输入矩阵或特征向量布局错误，不能据此期待精度达标。
- 方案未明确如何对列做跨行 gather/scatter 或转置；`tA/tQ` 缩减后，这不是小的同步修补，而是 n>128 路径的核心数据布局尚未闭合。
- **结论：当前方案不值得直接执行**；先明确并验证正确的 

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
- 每次改动前先备份到 `work/nightly/rounds/round-31-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。