# C 结论（Conclusions）· eigh 攻坚「已证实 / 已否证」台账

> 四型记忆之 **C 型**。本机真相源。**结论可失效但不可物理删除**：
> - `[VALID]`    = 当前仍成立
> - `[INVALIDATED]` = 已被推翻（保留原始证据链 + 追加「推翻说明」行，供人回看推理路径，避免二踩死路）
> 每条格式：`C-<id> | [标记] | <结论> | <证据链> | <失效时: 推翻说明>`

---

## A. 架构 / 算法方向（已证实）

- C-001 | [VALID] | **golden = `dsyevd`（分治 D&C），不是 `dsyev`（dsteqr）**；`n≤SMLSIZ(25)` 内部退化为 dsteqr，`n>25` 走 dstedc。 | 证据：`CHANGELOG` §2026-10-12 三条独立证据（① 阈值 n=25 三者一致/n=30 起分歧；② n=50/64 反号率对 bits=53/50/48 完全相同 ⇒ 差异在算法不在精度；③ 事后符号规范化 4 条规则全败）。
- C-002 | [VALID] | **必须真正实现 D&C（dstedc 链），事后符号规范化无解**。 | 证据：C-001 证据③；`Ref: 验证-正交性漂移与缓解.md`。
- C-003 | [VALID] | **MGS 重正交必需**（Q 列正交性坍塌是失配主因）。 | 证据：n=512 不做 MGS → `orth=1.387e-04` FAIL；做 → `8.87e-06` PASS（16× 改善）。坐标 `docs/验证-正交性漂移与缓解.md`；交接文档 §3.3。
- C-004 | [VALID] | **Rayleigh 商 λ 精化必需**，且必须在 MGS **之后**（否则 λ 与输出 Q 错配）。 | 证据：n=192 λ 绝对误差 `3.05e-4` FAIL → 精化后 `3.05e-5` PASS（float32 `n·eps` 地板）。交接文档 §3.3 发现 2 / §6b。
- C-005 | [VALID] | **R12「紧凑步长 n 的列归一化 + 条件重归一化」(family=`mgs-normalize-only`) 是提分有效族，作回归保护**。 | 证据：均分 `58.47% → 65.66%`（提交 `6ad09126` @16:39）；n=25→1.0000、n=50→0.99973。`ledger.md` R12。
- C-006 | [VALID] | **`tA`/`tQ` 全矩阵 n² 常驻 UB 是 n>128 的根因之一**（n=200 → 320 KB、n=256 → 512 KB，均超 UB 188416 B）。 | 证据：UB 判据 `8n²+4n+32 > 188416`；设计草案 §2.1 引 `op_kernel/linalg_eigh.cpp:2586`。
- C-007 | [VALID] | **A2「每核私有整矩阵切片」workspace 结构在 n=256 不可行**（40 核 × 3.17 MB ≈ 127 MB）。 | 证据：设计草案 §2.1（`ws + blkIdx*wsSlots*2`）；cheevj 官方范式给出标准解（单一共享 workspace）。
- C-008 | [VALID] | **cheevj 官方范式（planar 布局 6 个 n² 平面 + 单一共享 workspace + tile 轮转 + 显式核间 flag + 按阶段独立 launch）是「同一问题的标准解」**，可迁移工程骨架（算法链保持自研 dsyevd 复刻）。 | 证据：`docs/cheevj-官方实现分析与迁移清单-20261016.md` §0/§2/§3；源码 `work/cheevj-ref-20261016/`（kernel/ 50 文件）。⚠ 合规：仅取架构/内存/并行策略，勿搬 kernel 代码。

## B. 已否证方向（❌，含族级硬去重门）

- C-101 | [INVALIDATED] | **「按 n 条件化 MGS」（n 小可跳过 MGS）** —— 错。 | 证据：用 W5 随机矩阵数据（n=256→5.5e-5 PASS）推出「n 小可跳」，在自家用例 n=100 上 FAIL（`orth=1.49e-4`）。教训：orth 漂移强依赖用例条件数，跨用例套阈值是错的。交接文档 §3.3 发现 3。
- C-102 | [INVALIDATED] | **`two-float-fma`（two-float 基础算子 FMA 化做精度）** 属族级硬去重门。 | 证据：判别实验判为越界/错位类非精度类 ⇒ ❌（同时把损坏收敛到 `M1DDlaed1` 的 `k<n` deflation 分支）。`ledger.md` R11。
- C-103 | [INVALIDATED] | **`mgs-full-orthogonalization` 全列 MGS 系列**（R13/R14/R15/R17/R18/R19b）多轮均无有效产出。 | 证据：审核数学驳回「跨不同特征值投影破坏 `AV=VΛ`」；R18 单遍残差+条件两遍（Kahan Twice-is-Enough）提交解析失败（假失败），平台 `6ad0a3d8` 逐点与 R12 相同 ⇒ **中性**。`ledger.md` R13–R19b。
- C-104 | [INVALIDATED] | **`ldq-alignment`（`aligned_n=((n+7)&~7)` 对齐步长寻址）** —— 审核驳回。 | 证据：`tQ` 仅分配 `n*n`，按 ldq 寻址必 UB 越界；执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 不存在 ⇒ 未实施。`ledger.md` R19。
- C-105 | [INVALIDATED] | **`dlartg-exact-givens`（去掉缩放直接算平方和 + `f==0` 符号定义）** —— Gemini 数学驳回。 | 证据：会致 FP32 溢出/下溢，`f==0` 分支符号与 LAPACK 相反会制造反号列；且在本地全绿、真机浮点差异已排除前提下，锁 n≤128 改浮点重结合**解决不了平台失配及 n>128 守卫 return 得 0 分的核心问题**。`ledger.md` R20。
- C-106 | [INVALIDATED] | **`dlaed1-deflation-sign-source`（R22，逐值对拍定位整列符号翻转）无有效产出**。 | 证据：「改了又回退 / 拒绝执行」。`ledger.md` R22。
- C-107 | [INVALIDATED] | **`dstedc-secular-gu-eisenstat-precision` / `slaed4-*` / `laed4-*` 等 n≤128 精度补强系列（R23/R24/R27/R28/R29/R30）** 均无有效产出。 | 证据：均为「执行体未产出有效修改（改了又回退 / 拒绝执行）」，且多次因「草案试图改 n>128 / workspace 布局 / UB 驻留模型」被整体纠偏废弃。`ledger.md` R23–R30。
- C-108 | [INVALIDATED] | **`aiv-subblock-batch-stride`（R35，真机 48 AIV 与 24 核 batch 步长重叠假设）** —— 无增益。 | 证据：平台均分 `1.0000`（异常满分）/ 平台真值 `0.6566`，判定 `no-gain`。`ledger.md` R35；`state/loop.json` round35 `verdict=no-gain, avg=1.0`。
- C-109 | [INVALIDATED] | **`large-n-gm-workspace-path` / `n-gt-128-*` / `n256-gm-scalar-isolated`（R31/R33/R34/R36/R38 等「放开 n≤128 守卫到 n≤256」系列）** 多次被驳回。 | 证据：审核致命错误——① `totalBlocks` 三元式使不同核 `batchStride` 不一致（24 vs 48）引发跨核写冲突；② 未改造 L2617-2618 的 `tA/tQ` 全矩阵 UB 分配（n=256 需 512KB 远超 192KB UB）直接放开 n≤256 必致硬件异常。`round-35.json adjudication`。**注**：方向本身（n>128 走真正 GM 共享 workspace）正确（见 C-008），但**这些具体方案**被否证。
- C-110 | [INVALIDATED] | **`dlarfg-householder-sign`（R38）无有效产出**。 | 证据：「执行体未产出有效修改」。`ledger.md` R38。

## C. 未解 / 待定（不是结论，登记以免遗忘）

- C-201 | [VALID] | **n=64（tc1/tc7）失配「来自 GM 后端本身」是 P0 强假设，尚未证实或否证**。 | 依据：n=50 与 n=64 走同一 `M1DSolve2` 算法，唯一差别是 `TfCtx{&tM,nullptr}`(UB) vs `TfCtx{nullptr,ws}`(GM)。设计草案 §3.1。证伪实验见 §3.2（对照/定点排查/精度探针），**零平台额度**。
- C-202 | [VALID] | **n>128 真实 GM 路径尚未打通**（tc2/5/8/11 = 4 个 0 分点，占 33% 分值）。 | 设计草案 §2；`state/loop.json` round35+ 均 `no-change`；daemon `stop=true, stall=8`。
- C-203 | [VALID] | **λ 判据口径（AND vs allclose）未权威确认**（旁证偏 allclose 读法 B）。 | 交接文档 §5.1；旁证 `ref/run_check.py` 头注释写 allclose 语义（证据等级=旁证非权威）。

## D. 失效登记（追加推翻说明的示例区）

> 规则：条目标记改 `[INVALIDATED]` 时**不删除原文**，在此追加一行「推翻说明」，含推翻时间、推翻者、新证据。
> 若某条日后被新证据重新支持 → 追加 `[REVALIDATED]` 行，仍保留中间历史。

- （暂无 D 区条目；C-101..C-110 的否证证据直接内联在条目内。）

### [C-22] [VALID] M1 对照实验：UB 与 GM 后端逐位 bit-exact 等价（证伪「GM 介质引入额外精度损失」）
- **类别**: 已否证假设 / 根因排除
- **证据**: 2026-10-16 子代理 T1 对照实验（`work/m1-gm-hypothesis-20261016/REPORT.md`）：`n=50, batch=3, uplo=0, seed=101` 分别走 UB 分支与强制走 GM 分支（阈值改 40），输出 `out_n50_ub.txt` 与 `out_n50_gm.txt` 逐行逐位 0 差异（`max|w_ub-w_gm|=0.0, max|V_ub-V_gm|=0.0`）。

### [C-23] [VALID] 基准 A（n=100 第 99 列反号）与大 n 反号真因 = M1DDlaed4EvalILess 漏传回导数 dw
- **类别**: 已证实根因（已修复）
- **证据**: `op_kernel/linalg_eigh.cpp:973-1008` 的 `M1DDlaed4EvalILess` 将更新后的导数 `dw` 作为局部变量丢弃（且 `M1DDlaed4` 将 `dw` 声明为 `const`），导致第 2..300 次牛顿/二次插值迭代一直使用第 1 次迭代前的初值导数，在 `I=7` 处 `info=1` 未收敛（特征值误差 `2.48e-7`），污染 `M1DDlaed3` 的 `W[i]` 并翻转尾部分量符号。修复 `dw` 传回 + `ORGNRM` 缩放 + `ae` 保留 `.lo` 后，基准 A `n=100 seed=12345` 直接 `pr_V=1.000000`（0/100 反号），`n=200 b=2` 全 `1.000000`，`n=256 b=4` 对 `lapack.dsyevd` 4/4 batch 全 `1.000000`（`λ_relmax <= 6.07e-8`）。
