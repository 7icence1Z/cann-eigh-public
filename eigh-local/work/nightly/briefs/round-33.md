# 夜间迭代任务书 · 第 33 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R20 fp=0f1be9c0 [❌已否证] 严格锁定 n<=128 精度提升，禁止修改任何 n>128 规模守卫上界、workspace 切片布局及 A/Q 的 UB 驻留模型。在 submit/code/op_kernel/linalg_eigh.cpp 中定位分治合并阶段的旋转生成函数（Dlartg / M1DDlartg）及 M1DDl | ❌否证（Gemini 数学驳回）：方案在 `Dlartg` 中去掉缩放直接算平方和会导致 FP32 溢出/下溢、`f==0` 分支符号定义与 LAPACK 标准相反会直接制造反号列，且在本地已全绿、真机浮点差异已排除的前提下锁定 `n<=1
- R19 fp=-------- [❌已否证] Kahan 点积修补 + 全列正交化 | ❌否证（同族 R18/R15/R14/R13）：无有效产出（用户关机中断 daemon）

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 双线推进：(1) 实现 n>128 真正 GM workspace 与 A/Q 全卸载路径，解除 n=200/256 的 4 个 0 分占位；(2) 修复 n=64/128 的 0.9336/0.9453 符号翻转与尾差，冲击 12/12 PASS。
【Host 侧】submit/code/op_host/linalg_eigh.cpp `TilingFunc`：
- 定义 `constexpr int64_t kMaxGmN = 256;`；将 `needGmWs = (n > 50 && n <= kMaxGmN)`。
- 定量计算 `perCore`：当 `n <= 128` 时维持原大小 `2 * (6*n*n + 12*n + 128) * sizeof(float)`；当 `128 < n <= kMaxGmN` 时，因 UB 192KB 放不下 `tA`/`tQ`（n=256 单矩阵 256KB），需在 GM 额外分配 two-float `AB` (2*n² floats) 和 `Qout` (2*n² floats)，故 `wsFloats = 2 * (8*n*n + 12*n + 128)`，按 512B 对齐：`perCore = ((wsFloats * sizeof(float) + 511) & ~511LL)`。总大小 `totalWs = min<int64_t>(usedCoreNum, batch) * perCore`（n=256 时每核 ~4.21MB，48 核 ~202MB，严禁超出 kMaxGmN 无界申请）。
【Kernel 侧】submit/code/op_kernel/linalg_eigh.cpp `Process()`：
- 修正分段变量：将 `iFloats = (n <= 128) ? (6*(n+8)) : 8` 改为 `iFloats = (n <= kMaxGmN) ? (6*(n+8)) : 8`（8B/32B 对齐向上取整至 8 的倍数）；`wsSlots` 对 `n > 128` 按 `8*n*n + 12*n + 128` 重新切分，切出 `gmAB_hi/lo`, `gmQout_hi/lo` 及 dstedc 所需的 `gmQ/gmQ2/gmW`。
- UB 内存隔离：在 `Init()` / `Process()` 中，仅当 `n <= 128` 时 `pipe.InitBuffer(tA, ...)` 和 `pipe.InitBuffer(tQ, ...)`；当 `128 < n <= kMaxGmN` 时，只分配行级流式 UB buffer（如 `tRow1, tRow2` 各 `2 * 256 * sizeof(float)` = 2KB，确保 `curPoolAddr` 远低于 192KB 上限）。
- 分支扩展：严格保持 `if (n <= 50)` 与 `else if (n <= 128)` 现有代码路径与指令序列，新增 `else if (n <= kMaxGmN)` 分支：用 `DataCopyPad`（配合 `n * sizeof(float)` 字节长度，避免 n=200 非 32B 对齐踩踏）将 `Agm` 按行读入 UB 转为 two-float (hi=A, lo=0) 写入 `gmAB`；调用支持 GM 矩阵读写的 `M1DTridiag`、`M1DDlaed0`、`M1DBacktransform`；保留 R12 成功的 `mgs-normalize-only` 对 `gmQout` 逐列归一化。
【n=64/128 精度与符号纠偏（0.9336/0.9453 -> 1.0）】
- 根因：特征向量最大绝对值分量出现在两个幅值几乎相等的分量上（tie-breaking 临界），或 `M1DDlaed4` 长期迭代中 `delta`/`dpsi`/`dphi` 擦除导致特征向量分量微扰触发符号翻转。
- 在写回 `Vgm` 前的符号固定（Sign-fixing / Canonicalization）阶段：找每列最大绝对值位置 `max_idx` 时，使用 two-float 幅值 `abs_val = |v_hi| + |v_lo|`，并引入相对容差防抖：仅当 `abs_val > max_abs * (1.0f + 1e-6f)` 时才更新 `max_idx`（消除近似相等分量因 ~1e-7 舍入噪声引起的索引跳变）；在 `M1DDlaed0` 合并与 `M1DBacktransform` 乘法累加中，用 `volatile float` 包装 two-float `TwoSum`/`TwoProd` 的误差项 `err`，防止 `bisheng -O2` 常量折叠或结合律优化吞掉低位字。
- 目标文件: submit/code/op_host/linalg_eigh.cpp (TilingFunc: needGmWs/perCore/kMaxGmN); submit/code/op_kernel/linalg_eigh.cpp (Init/Process: wsSlots/iFloats/else if (n<=kMaxGmN) 分支/M1DTridiag/M1DDlaed0/M1DBacktransform 及列符号 canonicalization)
- 预期: 解除 n=200/256 占位路径使 dstedc 分治段完整执行，4 个 0 分点跃升至 0.99~1.0；n=64/128 消除临界符号翻转，从 0.9336/0.9453 提升至 1.0；n=16/25/50 保持 1.0/0.9997 不退化，总分冲击 12/12 PASS。
- 验收标准: 1. 编译与红线检查：`bash submit/check_build.sh` (EXIT=0) && `bash work/nightly/tools/check_domain.sh` (PASS)；
2. n>128 零分点突破验证：
   `SKIP_BUILD=0 bash work/dstedc/sim/run.sh 200 1 0 12345 && python3 work/dstedc/sim/check_sim.py` (无 InitBuffer/curPoolAddr 越界，λ_relmax < 1e-5, pr_w >= 0.99, pr_V >= 0.99)；
   `SKIP_BUILD=1 bash work/dstedc/sim/run.sh 256 1 0 12345 && python3 work/dstedc/sim/check_sim.py` (λ_relmax < 1e-5, pr_w >= 0.99, pr_V >= 0.99)；
3. n<=128 精度提分与全量回归（必须全部满足，严禁回退）：
   依次对 n in 16 25 50 64 128 执行 `SKIP_BUILD=1 bash work/dstedc/sim/run.sh $n 1 0 12345 && python3 work/dstedc/sim/check_sim.py`，判据：n=16/25/128 pr_V==1.000000 (mism=0)，n=50 pr_V>=0.99973，n=64 pr_V>=0.999+（优于基线 0.9336）。
- 风险: 1. UB 越界风险：n>128 分支若误走 `InitBuffer(tA/tQ, n*n*4)` 必报 `curPoolAddr <= UB_MAX_BYTE_SIZE` 断言失败，必须用 `if (n <= 128)` 严格隔离 `tA/tQ` 分配；2. 非对齐与同步陷阱：n=200 行字节数为 800B（非 32B 整数倍），GM<->UB 搬运必须用 `DataCopyPad` 且严格配对 `SetFlag/WaitFlag`（MTE2->V->MTE3），防止流水踩踏；3. 回归污染风险：对符号 canonicalization 的修改若破坏 n=25/50/128 既有对齐特征向量，可将其条件限定在 `n >= 64` 或独立开关内，确保基线零退化。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
严禁修改n>128的workspace与UB分支（op_host/linalg_eigh.cpp L59-64与op_kernel/linalg_eigh.cpp L2609-2625, L2721保持原样），本轮仅聚焦修复基准A(n=100)第99列反号; 严禁引入`|v_hi|+|v_lo|`的错误幅值公式及`1e-6f`硬编码argmax容差，且严禁在TwoSum/TwoProd中加`volatile`; 必须在符号生成链（如M1DDlartg@L394、M1DDlaed2@L1805、M1DDlaed1@L2048或M1DBacktransform@L2370）定位n=100第99列与fp64参考符号分叉的确切位置并定点修复
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **n>128 分支核心计算改造缺失**：仅称“调用支持 GM 矩阵读写的 M1DTridiag/M1DDlaed0/M1DBacktransform”，未给 GM 分块、UB 流式加载、同步、精度保持实现；2KB 行缓冲远不足支撑这些函数临时需求，极易 UB 越界或性能崩溃。
- **事实错误**：n=200 行字节数 800B = 32B×25，恰为 32B 对齐；方案误判非对齐并据此设计 DataCopyPad/iFloats，引入不必要复杂性与风险。
- **符号修复无依据**：容差 1e-6 可能改变 max_idx 选择，与参考符号约定不
- claude-haiku-5-5: REJECT **缺陷：**

1. **事实前提有误**：风险 2 称 n=200 行长 800B 非 32B 整数倍，但 800 = 25×32，实际是对齐的。方案的对齐论证因此不成立。
2. **核心假设未验证**：方案假定现有 `M1DTridiag`、`M1DDlaed0`、`M1DBacktransform` 可直接以 GM 矩阵工作，但这些函数原本依赖 UB 中的 n×n 缓冲。若没有改写，分支只是换了接口，并未打通规模路径。
3. **与禁止族重叠**：`volatile` 包装的 TwoSum/TwoProd 本质是 two-float 运算，与已否
- glm-5.3-flash: PASS **具体缺陷：**

1. **Workspace 总量超容量、未给上限护栏。** host 每 core `wsFloats = 2*(8n²+12n+128)`，n=256 时 ~4.21MB/核属实，但 `totalWs = min(usedCoreNum, batch) * perCore` 在 48 核约 ~202MB——任务书未说明 GM workspace 上限是多少，方案仅一句“严禁超出 kMaxGmN 无界申请”却没定义实际物理上限或 `usedCoreNum` 是否受 burst/核数限制。若平台 GM 上限低于此（如 <128MB）
- gpt-6-luna: REJECT - **具体缺陷：**符号修正把 two-float 幅值算成 `|hi|+|lo|`，这不等于 `|hi+lo|`；低位与高位异号时会错误选择最大分量。再加 `1e-6` 容差，可能保留实际较小分量的索引，反而改变符号约定。
- n=64/128 的根因仍是猜测；`volatile` 也不能保证修复数值误差。
- n>128 GM 路径方向值得做，但当前同时改 workspace、搬运和分治算子，切分及真机行为尚未验证。建议先单独实现并验收 GM 路径，再处理符号修正；**不建议按当前方案整体执行**。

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
- 每次改动前先备份到 `work/nightly/rounds/round-33-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。