# 夜间迭代任务书 · 第 32 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R19 fp=-------- [❌已否证] Kahan 点积修补 + 全列正交化 | ❌否证（同族 R18/R15/R14/R13）：无有效产出（用户关机中断 daemon）
- R19 fp=-------- [❌已否证] aligned_n=((n+7)&~7) 对齐步长 + DataCopyParams/blockLen + 全列 MGS | ❌否证（审核：tQ 仅分配 n*n，按 ldq 寻址必 UB 越界）：执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 中不存在 ⇒ 未实施

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 双管齐下解决 n=64/128 符号缺陷与 n>128 占位 0 分问题：
1. 【精度修复 (n≤128 & 通用分治)】在 `op_kernel/linalg_eigh.cpp` 的 `M1DDlaed2` 函数中，逐行对拍 `work/dstedc/dstedc_lapack.py::dlaed2`：核查 `coltyp`（4 类列：0:non-zero in upper, 1:non-zero in lower, 2:dense, 3:deflated）的归类与 `ctot[0..3]` 计数及 `psm[0..3]` 前缀和偏移计算；重点排查合并阶段 `M1DDlaed3` 中计算特征向量 `w[i]` / `s[i]` 时，因 `ctot` 计数偏差导致的列索引错位，或 `dlacpy`/`gemm` 写回 `Q` 时的符号翻转，以及编译器 `-ffast-math` 对 `z` 向量内积符号的影响（必要时用 `volatile float` 保序）。保留 `mgs-normalize-only` 尾部归一化不变。
2. 【工程扩展 (激活 n>128 真分治路径)】
(a) Host 侧 (`op_host/linalg_eigh.cpp` 的 `TilingFunc`)：将 `needGmWs = (n > 50 && n <= 128)` 放宽为 `needGmWs = (n > 50 && n <= 256)`（或 `n > 50`），按实际 `(n, batch)` 动态计算每核/每 batch 所需的 GM workspace 字节数：`wsPerBatch = (3 * n * n + 6 * (n + 8)) * sizeof(float)`（覆盖 `Q_work`/`W_work`/临时缓冲与 `iwork`），乘上并发度并对齐 32B，加上 `std::min` 上界保护防止超系统上限。
(b) Kernel 侧 (`op_kernel/linalg_eigh.cpp` 的 `Process()`)：将 `iFloats = (n <= 128) ? (6 * (n + 8)) : 8` 改为 `iFloats = (n > 50) ? (6 * (n + 8)) : 8`；将 `else if (n <= 128)` 分支条件扩展为 `else if (n <= 256)`（或直接作为 `n > 50` 的通用 GM 分治分支），调整 `wsSlots` 偏移计算使其基于动态 `n` 而非硬编码 128。
(c) 关键陷阱防护：n=200/256 时 `n` 非 8/16 倍数（如 200），UB 与 GM 间搬运 `Q` 矩阵列向量时，stride 和长度必须满足 32B（8 floats）对齐，非对齐尾部使用 `DataCopyPad` 或向上对齐 `ldq = ((n + 7) / 8) * 8`；n=256 时单行/单列 1KB，需核查 UB buffer 分配总和不超过 192KB，在 `M1DDlaed3` 矩阵乘分块时按 UB 余量动态限制 tile 行数，并确保所有 `SetFlag`/`WaitFlag` 在分块循环内严格配对。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp, submit/code/op_host/linalg_eigh.cpp
- 预期: 1. 基准 A 的 pr_V 从 0.990100 提升至 1.000000，反号列 0/100，mism 0/10000；
2. 本地仿真与实测 n=200、n=256 走通完整 dstedc GM 分治路径，λ_relmax < 1e-4，pr_V 达标（摆脱 0.05/0.06 及 λ 100% 误差）；
3. 既有 n=16/25/50/64/128 回归全绿，冲击平台 12/12 全 PASS。
- 验收标准: 1. 基准 A 与符号验证：`rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 100 1 0 12345 && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt` 输出 `pr_V=1.000000`、反号列 `0/100`、`mism=0/10000`；
2. n>128 扩展验证：依次对 `n=200` 和 `n=256` 执行上述 sim 脚本（或本地算子单测），确认 `λ_relmax < 1e-4` 且 `pr_V >= 0.99`；
3. 回归保护：对 `n in 16 25 50 64 128` 跑本地回归测试全部 PASS 且精度无退化；
4. 构建检查：`bash submit/check_build.sh` 输出 EXIT=0。
- 风险: 1. n=256 时单矩阵元素达 65536 floats (256KB)，若一次性拷入 UB 会爆 UB 内存，必须确保 `M1DDlaed2`/`M1DDlaed3`/`Ormtr` 均通过 GM workspace 分块流式读写；
2. n=200 时 200*4B=800B（虽然是 32B 的 25 倍对齐，但折半 n1=100 时 100*4B=400B 不对齐 32B），子问题搬运易触发 AscendC 地址非对齐异常，必须对内部工作维度 `ldq` 做 8-float 向上取整对齐；
3. 若 `M1DDlaed2` 的 `ctot` 逻辑本就正确，需立即转查 `M1DDlaed3` 中求根后更新向量 `z` 时的 `dsqrt`/`copysign` 符号赋予逻辑。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
严禁修改n>128相关代码(L59-63 needGmWs/L2609 wsSlots/L2623 iFloats/L2721分支)，因为L2617-2618的tA/tQ在n=256时分配512KB必爆192KB的UB上限; 严禁引入已否证的`ldq = ((n + 7) / 8) * 8`对齐逻辑(tQ仅分配n*n必越界); 聚焦本轮唯一硬验收目标n=100符号修复，仅在`Dlartg`(L394)/`M1DDlaed2`(L1805)/`M1DDlaed1`(L2048)/`M1DBacktransform`(L2370)中定位并修复第99列符号翻转根因。
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - n>128 扩展仅改 `needGmWs/iFloats/else if` 条件，未给出 `M1DDlaed2/M1DDlaed3/Ormtr` 在 n=200/256 下的 GM↔UB 分块、tile、flag 配对具体实现；可能仍占位或 UB 溢出。
- 验收只本地 sim，未覆盖平台 24 核/bf16/多 batch；`std::min` 截断 workspace 会静默回退 0 分。
- (c) 与 risk2 重提已否证族 `ldq-alignment`，违反约束。
- 精度修复同时猜 `ctot`、符号、`-ffast-math/vol
- claude-haiku-5-5: UNKNOWN 
- glm-5.3-flash: PASS **缺陷（要点式）：**

1. **踩已否证族**：方案 (c) 及风险 2 主张「`ldq = ((n+7)/8)*8` 8-float 向上对齐」——这正是已被否证的 `ldq-alignment` 族思路。约束要求换路（如 `DataCopyPad`），方案虽然两者都列了，但核心偏移公式仍押在对齐而无替代主路径，执行时可能 książ空转一轮。
2. **决策含糊**：`(或 n > 50)`、`(n <= 256 或直接通用分支)` 多处「或」并列，未给唯一实现选择与判定依据；`wsPerBatch` 公式来源（是否含分治递归中间缓冲）未推导，
- gpt-6-luna: REJECT - **具体缺陷：**方案要求为 `n=200` 子问题引入 `ldq` 向上对齐；这是已否证并明确禁止再提的 `ldq-alignment` 族，不应作为本轮方案。
- `std::min` 截断 workspace 需求可能导致分配不足；超上限应报错或调整并发，不能静默截断。
- 验收允许仅靠本地仿真判定 n>128；仿真全绿不代表真机通过，需纳入平台验证。

**结论：**不值得按原方案直接执行；应移除上述做法，并补足 workspace 上限处理与真机验收后再推进 GM 路径。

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
- 每次改动前先备份到 `work/nightly/rounds/round-32-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。