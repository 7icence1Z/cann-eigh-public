# 夜间迭代任务书 · 第 36 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R22 fp=60f862de [no-change] 在 `M1DDlaed1` 的 `k != 0`（发生 deflation）分支及其子过程 `M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 内部，逐值对拍定位整列符号翻转的生成点并原位修复。严禁触碰 `Process()` 内的 `wsSlots`/`iFloats`/`el | 执行体未产出有效修改（改了又回退 / 拒绝执行）

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 【双线推进：打通 n>128 真实 GM workspace 路径 + 修复 n=64/128 符号/数值尾差】
1. Host 端 workspace 扩展 (`submit/code/op_host/linalg_eigh.cpp` TilingFunc)：
   - 将 `bool needGmWs = (n > 50 && n <= 128);` 改为 `bool needGmWs = (n > 50 && n <= 256);`。
   - 按实际 `n` 动态定量计算单核容量（消除硬编码 128）：设 `int64_t nn = ((n * n + 15) / 16) * 16; int64_t iFloats = ((6 * (n + 8) + 15) / 16) * 16;`，单核字节数 `size_t perCoreBytes = (size_t)(12 * nn + 2 * iFloats) * sizeof(float);`（n=256 时约 3.16MB/核）。
   - 加上界保护：`size_t totalWs = std::min((size_t)usedCores * perCoreBytes, (size_t)240 * 1024 * 1024);`，写入 `workspaceSizes[0] = totalWs`。
2. Kernel 端 `Process()` 分支与缓冲区重构 (`submit/code/op_kernel/linalg_eigh.cpp`)：
   - 修正 `iFloats` 决策点：将 `int32_t iFloats = (n <= 128) ? (6 * (n + 8)) : 8;` 改为 `int32_t iFloats = (n <= 256) ? (6 * (n + 8)) : 8;`，并做 16 floats (64B) 向上对齐以保证 GM 偏移 32B 对齐。
   - 修正 `Process()` 内的 `else if (n <= 128)` 分支：严禁在 `n > 128` 时分配 `tA / tQ / tM1` 全矩阵 UB（n=256 时 `n*n*4 = 256KB` 会直接撑爆 ~192KB 的 UB 限制）。保持 `else if (n <= 128)` 内的现有 UB 路径不动，在其后将原占位 `else` 替换为 `else if (n <= 256)`，调用新增的 `M1DSolveLargeN(b, n)`。
   - 实现 `M1DSolveLargeN(int32_t b, int32_t n)`：基于已分配的 `gmWs_`（划分为 `gmA[n*n]`, `gmQ[n*n]`, `gmZ[n*n]`, `gmTmp[n*n]`, `gmW[n+8]`, `gmE[n+8]`, `gmIws[iFloats]`）与行级小 UB 缓冲（复用 `tW_ / tWork_` 分配 4 条长度为 256 floats 的行缓冲，仅占 4KB UB），完成：① Householder 三对角化（逐列把当前列与 trailing 矩阵行搬入小 UB 做内积与 AXPY 更新写回 `gmA`，严禁纯 `gmWs_.SetValue` 全标量双层循环以防超时；每次标量写 `gmW/gmE` 后接 `DataCopy` 必须插 `PipeBarrier<PIPE_ALL>()` 防 RAW 竞争）；② 调用支持 GM 矩阵工作区的 `DstedcGm(n, gmW, gmE, gmZ, gmTmp, gmIws)` 完成分治特征值求解；③ 逆序回溯 Householder 变换合成特征向量矩阵 `gmQ`；④ 执行 R12 验证通过的 `mgs-normalize-only`（仅对每列重归一化消解累积缩放误差）及最大绝对值分量符号对齐，最后用 `DataCopyPad` 写回输出 `gmWOut_` 和 `gmVOut_`（处理 n=200 非 8 倍数尾块对齐）。
3. 修复 n=64/128 的 0.9336/0.9453 尾差（符号与 secular 数值根因）：
   - 在 `dlaed4` 长期方程求根与权重向量 `u_i = z_i / (d_i - \lambda_k)` 计算中，当两个特征值极度接近或仅做微扰但未完全 deflation 时，`d_i - \lambda_k` 会发生灾难性有效数字抵消。强制在迭代维护中直接保存并更新差值数组 `delta[i] = (d[i] - origin) - tau`（加 `__attribute__((optnone))` 或 `volatile` 局部变量防止 `-O2/-O3` 编译器将 `(d[i] - d[k]) - tau` 重新结合为 `d[i] - lambda`），并用 `delta[i]` 直接替代所有的 `d_i - \lambda_k`。
   - 检查最终特征向量符号固定逻辑（Sign Standardization）：在找每列最大模长元素 `max_abs = |v_i|` 时，若一列存在两个幅度极接近（如对称/反对称模态 `|v_i| \approx |v_j|`，相对差 `< 1e-4f * max_abs`）的分量，float 舍入噪声会导致选错主元索引从而翻转整列符号（直接造成 n=64/128 约 5%~6% 列反号得 0.9336/0.9453）。将判定条件由严格大于 `fabsf(val) > max_abs` 改为带容差锁定第一个达峰分量：`fabsf(val) > max_abs * (1.0f + 1e-4f)`，并在全列归一化后严格保证该主元分量为正。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp, submit/code/op_host/linalg_eigh.cpp
- 预期: 1. n=200/256 走通真实 GM 分治路径，tc2/tc5/tc8/tc11 从 0 分跃升至 >=0.99；
2. n=64/128 修复近简并特征向量符号翻转与 delta 抵消，tc1/tc7 从 0.9336/0.9453 提升至 1.0；
3. 守住 n=16/25/50 原有高分（1.0/1.0/0.9997），冲击 12/12 全 PASS。
- 验收标准: 1. 编译与合规门禁：`bash check_build.sh` EXIT=0 且 `bash check_domain.sh` PASS；
2. 本地仿真回归门禁（n<=128）：运行本地测试脚本验证 n=16, 25, 50, 64, 128，要求 n=16/25/64/128 的 `pr_w == 1.0 && pr_V >= 0.999`，n=50 的 `pr_V >= 0.9997`（严禁比基线退步）；
3. 本地大尺寸门禁（n>128）：运行本地测试脚本验证 n=200, 256，要求不再走占位分支，`λ_relmax < 1e-3`，且 `pr_w >= 0.99 && pr_V >= 0.95`。
- 风险: 1. UB 溢出风险：若在 n>128 分支误触发 `pipe.InitBuffer` 分配 `n*n` 大小 tensor 会直接硬件异常，必须严格把 `InitBuffer(tA/tQ)` 限制在 `n<=128` 块内；
2. GM 访问性能与同步风险：纯标量读写 GM 在 n=256 (`n^3 = 1.6e7` 次操作) 容易超时或触发 MTE/Scalar 读写竞争，必须结合 256-float 小行缓冲通过 `DataCopy` 批量搬运并配对 `PipeBarrier<PIPE_ALL>()`；
3. 非对齐尾块风险：n=200 虽然是 8 的倍数（200*4=800B，天然 32B 对齐），但 Householder 消元步长 `n-k-1` 动态变化，局部行搬运必须向上对齐到 8 floats 或使用 `DataCopyPad`。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
严禁执行方案中大改架构的 n>128 分支（当前 host L57 已是 n<=256，kernel L2726 已具备 `TfCtx tGm{nullptr, ws}` GM 分治路径，方案基于旧代码幻觉虚构了 `gmWs_`/`DstedcGm`）; 严禁修改最终特征向量符号固定逻辑（当前评测比对原始特征向量或按参考主元对齐，篡改 `max_abs` 阈值破坏主元一致性且不解决生成点反号）; 必须聚焦本轮唯一硬验收目标（n=100 seed=12345 第99列反号），在符号生成链（`M1DDlartg`@L394、`M1DDlaed2`@L1805、`M1DDlaed1`@L2048、`M1DBacktransform`@L2370）定位 `TwoFloat` 符号翻转根因（如 `f.hi==0.0f` 时忽略 `f.lo` 符号或 deflation 旋转符号约定偏差）并定点修复。
审核给出上述反对理由。**你有权推进**，但必须在报告里**说明你如何规避该风险**。
⚠️ **优先做小步、可回滚的改动**（哪怕只改一处、只动一个分支、只加一段日志）——`no-change`（一行不改）是本循环**最差**的结果：它既不产生信息也不推进。
⚠️ 若确实无法安全改动代码，本轮**必须产出一份可复用的诊断证据**（不是只写「无法定位」）：例如把某函数的输入/输出逐值 dump 成文件、把失配定位到**具体行号**、给出一个最小反例输入、或写出一份「下一步需要什么证据」的可执行清单。**证据也要落盘**并在报告里给出路径。⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **缺陷1（致命）**：M1DSolveLargeN 核心依赖“支持 GM 的 DstedcGm”，但 n>128 原本无任何 GM 分治代码，方案未说明该求解器如何移植/实现。从零编写 GM 版 dstedc 工作量巨大，夜间迭代难以完成。
- **缺陷2（架构）**：忽略平台 24 核并行切片。方案按每核独立分配 3.16MB GM 并单核完成整个 n=256 矩阵，但真机将矩阵切到多核，需跨核同步/共享 GM，方案无多核协作设计，必挂。
- **缺陷3（逻辑）**：符号修复 `fabsf(val) > max_abs*(1+1e-4)` 锁定第
- claude-haiku-5-5: UNKNOWN 
- glm-5.3-flash: PASS **缺陷：**
1. **最大假设未验证**：方案直接“调用支持 GM 的 DstedcGm"，但现状分治只基于 UB（tA/tQ/tM1）；GM 版分治（merge、Q^T 更新、dlaed4 于 GM、特征向量累积）才是主体工作量，仅一笔带过。且 4KB 行缓冲下 O(n³) 标量更新、单矩阵 n=256 单核求解的耗时应先估时，否则超时风险只是被“承认”未解决。
2. **workspace 口径不闭合**：host 按 `12·nn + 2·iFloats` floats 配置，kernel 端布局仅 `4·n·n` + 小量，差 3 倍——要么
- gpt-6-luna: REJECT - `dlaed4` 的 `delta=(d[i]-origin)-tau` 不是可无差别替换所有 `d[i]-λ` 的通用稳定化：各分支的移位量和根表示需保持一致；`volatile/optnone` 只能限制重排，不能消除消减误差，反而可能破坏求根公式。
- 主元容差会把“第一个近似最大分量”当作符号锚点，不保证与评测采用的符号规范一致；方案也未证明它能修复所述尾差。
- 大尺寸验收仅要求 `pr_V>=0.95`，低于预期目标 `>=0.99`，不足以支撑“解锁高分”的结论。

**结论：GM 路径值得做，但方案混入未经论证的数值改动，验收门槛也不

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
- 每次改动前先备份到 `work/nightly/rounds/round-36-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。