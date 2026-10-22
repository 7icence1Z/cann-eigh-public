# 夜间迭代任务书 · 第 22 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9997, 0, 1.0, 0.9453, 0, 1.0, 1.0, 0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
- R21 fp=eeaf96f6 [exception] (无方向)  fp=eeaf96f6 | TypeError: expected string or bytes-like object, got 'int'
- R20 fp=0f1be9c0 [❌已否证] 严格锁定 n<=128 精度提升，禁止修改任何 n>128 规模守卫上界、workspace 切片布局及 A/Q 的 UB 驻留模型。在 submit/code/op_kernel/linalg_eigh.cpp 中定位分治合并阶段的旋转生成函数（Dlartg / M1DDlartg）及 M1DDl | 未进入 P4（review-reject）：gemini REJECT: 方案在 `Dlartg` 中去掉缩放直接算平方和会导致 FP32 溢出/下溢、`f==0` 分支符号定义与 LAPACK 标准相反会直接制造反号列，且在本地已全绿、真
- R19 fp=-------- [no-change] Kahan 点积修补 + 全列正交化 | 无有效产出（用户关机中断 daemon；与 R19 同族，故编号 R19b 避免与后续真实 R20 冲突）
- R19 fp=-------- [no-change] aligned_n=((n+7)&~7) 对齐步长 + DataCopyParams/blockLen + 全列 MGS | 执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 中不存在 ⇒ 未实施；审核：tQ 仅分配 n*n，按 ldq 寻址会 UB 越界
- R18 fp=-------- [no-change] 单遍残差探测 + 条件触发两遍 MGS（Kahan Twice-is-Enough）+ 两次显式归一化 | 改了代码但提交解析失败（假失败）；平台 6ad0a3d8 @17:58 实际成功，逐点与 R12 相同 ⇒ 中性
- R17 fp=-------- [no-change] DGKS 判据驱动的条件重正交化替换后处理逻辑 | 执行体自行尝试后回退：额外 n=128b16s42 仿真 4 batch 失败（pr_V 最低 0.984741）
- R16 fp=-------- [planner-fail] (planner 未产出方向) | dsv41 连续 3 次返回非 JSON ⇒ 本轮无方向（非方向性失败）
- R15 fp=-------- [no-change] 无条件全列 MGS + maxAbs 符号对齐（KahanDot/MGS2） | 执行体拒绝执行（同上）；审核：跨不同特征值投影会破坏 AV=VΛ
- R14 fp=-------- [no-change] 在 PostMGSAndNormalizeCols 内 GetPhyAddr/qPtr 纯标量精度补强 | 执行体拒绝执行（同上自相矛盾）
- R13 fp=-------- [no-change] 把 PostMGSAndNormalizeCols 升级为 AxpyCol/DotCol/ReduceSum + HardEvent 流水正交化 | 执行体拒绝执行：任务书要求改A、审核约束禁止改A，自相矛盾 ⇒ 零产出
- R12 fp=-------- [improved] 新增 PostMGSAndNormalizeCols：紧凑步长 n 的列归一化 + 条件重归一化 | ★★平台提分成功（均分 58.47%→65.66%，提交 6ad09126 @16:39）：n=25→1.0000、n=50→0.99973。**此族有效，可作回归保护**
- R11 fp=-------- [❌已否证] two-float 基础算子 FMA 化（精度） | ★已否证：判别实验结论=属越界/错位类，不是精度类；损坏收敛到 M1DDlaed1 的 k<n deflation 分支

## ★★ 已知方向族（❌ 标记的**禁止再提**）
- `dlartg-exact-givens` [已尝试] 轮次: R20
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

## 本轮方向（planner 已定）
- 方向: 在 `M1DDlaed1` 的 `k != 0`（发生 deflation）分支及其子过程 `M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 内部，逐值对拍定位整列符号翻转的生成点并原位修复。严禁触碰 `Process()` 内的 `wsSlots`/`iFloats`/`else if (n <= 128)` 分发逻辑、workspace 切片布局及 `tA`/`tQ` 的 UB 驻留模型；禁止 `mgs-full-orthogonalization`、`two-float-fma`、`ldq-alignment` 及修改 `dlartg` 家族；保留 R12 `mgs-normalize-only`（紧凑步长 `n` 的列归一化）作为回归保护但不做任何扩张。具体可执行路径（精确到函数/变量/公式级）：以基准 A（n=100, b=1, u=0, seed=12345，第 99 列即 0-based `col=98` 整体反号）为唯一复现器，与只读蓝本 `work/dstedc/dstedc_lapack.py::dlaed2/dlaed3/dlaed4` 做同矩阵同 `cutpnt` 逐值对照：(1) **核对 `M1DDlaed2` 的列类型归档与 `Q2` 打包游标**：检查 `ctot[0..3]` 计数及 `psm[0..3]` 起始偏移（对应 4 类列：type 1 上半非零、type 2 下半非零、type 3 上下皆非零即 secular 活跃列、type 4 已 deflate 列），核对 `indx`/`indxc`/`indxp`/`coltyp` 重排时 1-based 转 0-based 游标是否发生 off-by-one 导致 `Q2` 拷贝错位一格；检查 Givens 旋转消去相近特征值时 `c`/`s` 作用在 `Q` 两列上的线性组合符号顺序（`c*q1 + s*q2` vs `-s*q1 + c*q2`）及 `z` 向量缩并项是否与蓝本完全一致；(2) **核对 `M1DDlaed3` 的 Löwner 重构符号源与 `iq2` 游标**：重点排查由 `M1DDlaed4` 输出的差值数组 `delta(i, j) = d(i) - lambda(j)` 在构造新 `z` 向量时的求积公式 `w[i] = sgn_prod * sqrt(-... )`，在 AscendC/C++ 中必须严格按蓝本 `std::copysign(std::sqrt(std::abs(temp)), prod_sign)` 跟踪连乘中每一个 `delta` 因子的符号，修复可能漏传的负号或 `d(i) - d(j)` 被写反为 `d(j) - d(i)` 的问题；同时核对构造未归一化特征向量列 `q_col[i] = w[i] / delta(i, j)` 并除以 `std::sqrt(sum_sq)` 后的符号，以及随后的双段 GEMM（上半块乘 type-1/3，下半块乘 type-2/3）中 `iq2` 游标的步进量（`n1 * ctot[0]`、`n2 * ctot[1]` 等紧凑步长）与 `k` 列（0-based `0..k-1`）向最终 `Q` 矩阵回写时的 `indxq` 逆置换索引；(3) **原位修复与编译器防优化**：定位到基准 A 第 99 列与蓝本首次出现符号相反的具体赋值行后，将其改为与 `dstedc_lapack.py` 逐位等价的代数形式；修改时注意防范 `bisheng` 在 `-O2`/`-ffast-math` 下将 `a - b` 结合律重排或将符号位代数化简（必要时对关键差值 `d_i - d_j` 使用中间标量截断或 `std::copysign`），若混合使用 Vector `Muls`/`Adds` 与标量读写 UB，必须保证 `PipeBarrier<PIPE_ALL>()` 或 `SetFlag`/`WaitFlag` 成对闭合，且绝对不新增任何 `TBuf`（UB 增量严格为 0）。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp（重点：M1DDlaed1@L2048-2083 的 k!=0 分支、M1DDlaed2@L1805-1900 的 ctot/psm/Q2 打包、M1DDlaed3 的 w[i] 符号/iq2 游标/GEMM 拼接及 M1DDlaed4 的 delta 差值符号；只读对拍蓝本 work/dstedc/dstedc_lapack.py）
- 预期: (1) 基准 A（n=100 b=1 u=0 s=12345）：pr_V 从 0.990100 提升至 1.000000，反号列从 1/100 降为 0/100，mism 从 99/10000 降为 0/10000，pr_w 保持 1.0、λ_relmax 保持 O(1e-7)；(2) 基准 B（n=128 b=1 u=0 s=17）：pr_V 从 0.985046 向 1.0 收敛（反号列减少且 pr_V 不得下降）；(3) 平台 n=64/n=128 段（tc2/tc8）失配列数显著下降，pr 从 0.9336/0.9453 向 1.0 收敛；n=25=1.0、n=50=0.99973 零退化；(4) UB 增量 = 0，workspace 布局与 `Process()` 分支完全不变。
- 验收标准: 本地可执行命令与硬判据（uplo=0）：(a) 基准 A 硬验收：`cd /home/wzh/go/cannjudge/eigh && rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 100 1 0 12345 && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt` ⇒ 必须同时满足 `pr_V=1.000000`、`反号列=0/100`、`mism=0/10000`；(b) 次验收与防退化回归：依次执行 `for cfg in "128 1 0 17" "50 3 0 42" "25 1 0 42" "16 1 0 42" "15 1 0 42"; do rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh $cfg && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt; done` ⇒ n=128 的 `pr_V >= 0.985046` 且反号列不增，n=50 `pr_V >= 0.99973`，n=25/16/15 `pr_V == 1.000000`；(c) 编译与门禁检查：`bash submit/check_build.sh` EXIT=0 && `bash work/nightly/tools/check_domain.sh` PASS && `SKIP_BUILD=0 python3 work/nightly/verify.py gate` 通过；注：调试阶段在 kernel 内添加的任何 `printf`/dump 必须在跑门禁前彻底清理干净，任一门禁失败立即从 `work/nightly/rounds/round-21-pre/` 完整回退。
- 风险: 中低。改动严格闭合在 `M1DDlaed1`/`M1DDlaed2`/`M1DDlaed3`/`M1DDlaed4` 标量/紧凑缓冲数值逻辑内，UB 增量=0，完全不触碰 `Process()` 内的 `wsSlots`/`iFloats`/`else if (n <= 128)` 及 workspace 切片。主要潜在陷阱与防控：(1) 若定位点位于 `M1DDlaed4` 的 `delta` 符号传递，严禁改动 secular 方程求根的迭代终止条件或引入 `two-float-fma`，只修 `w[i]`/`z[i]` 的符号合成公式；(2) 修改 `M1DDlaed2`/`M1DDlaed3` 的 `ctot`/`psm`/`iq2` 游标时会影响所有触发分治的规模（n>16），必须通过 n=25/50 的仿真回归确认既有 1.0/0.99973 精度无损；(3) 仿真对拍加装的临时打印若未删净会导致 NPU 真实编译或运行时挂死，合入前必須 `git diff` 核验仅包含纯算术/索引修复行。

## 审核意见（Gemini 4 · 裁决 PASS）
改动必须严格收敛于 `M1DDlaed1`（L2048）调用的子过程 `M1DDlaed2`（L1805 起）、`M1DDlaed3`、`M1DDlaed4` 内部，严禁触碰 `M1DDlartg`（L394）、`PostMGSAndNormalizeCols`（L2452）及 `Process()` 内的 `wsSlots`/`iFloats`/`else if (n <= 128)` 分支与 UB 布局；以基准 A（n=100, b=1, u=0, seed=12345）与 `dstedc_lapack.py` 逐值对拍定位 col=98（第99列）首次反号的精确赋值行，仅允许做单点符号/索引原位修复（如 `M1DDlaed2` 的 Givens 旋转 `c`/`s` 符号、`M1DDlaed3` 的 `w[i]` 连乘 `tf_copysign` 或 `ctotT`/`indxcT` 1-based 游标），禁止无证据盲改多处；跑门禁前必须彻底清除 kernel 内所有临时调试 dump/printf（`git diff` 核验仅含算术/索引修复行且 UB 增量为 0），并通过基准 A（`pr_V=1.000000`、`反号列=0/100`、`mism=0/10000`）与 n=128/50/25/16/15 回归测试
⚠️ 以上为**实现建议**（审核已放行，非红线）。若其中某条与上面的方向冲突，
以"能达成基准 A 判据"为准；**但不得修改测试脚本/资产来凑绿**。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **目标错位**：方案禁触 `Process()` 的 `wsSlots/iFloats/else if(n<=128)`，但已知真实决策点正在此处；且 tc2/5/8/11 是 n=256/200 被跳过/0 分，方案却称 tc2/tc8 为 n=64/128，修复 n≤128 对当前 0 分项无收益。
- **复现器过拟合**：仅凭 n=100 seed12345 第 99 列反号，不能证明根因是 M1DDlaed2/3/4 的确定性符号源；平台 bf16 中间精度 + 24 核并行下符号路径不同，本地 uplo=0 全绿不保证。
- **验收偏
- claude-haiku-5-5: REJECT **缺陷与评估**

- **目标可能是伪问题。** 特征向量符号本身不唯一，单列整体反号不影响 `A·v=λ·v`，且 pr_w 已是 1.0。`pr_V` 对符号敏感，应先确认 `check_sim.py` 是否做了符号归一化。若没有，应先修指标，而不是为对齐 LAPACK 符号改 kernel。
- **不是可执行的修复方案。** 方案列出三类怀疑点（ctot/psm 偏移、copysign 连乘符号、iq2 游标），但没有定位到具体赋值行。它把"逐值对拍"当成修复本身，缺少停止条件和失败分支。
- **收益外推不可靠。** 验收只看本地 n=10
- glm-5.3-flash: REJECT **缺陷：**

1. **目标错位**：现状已明确真问题在 `Process()` 的 `wsSlots`/`iFloats`/`n<=128` 决策点（n>50 才有收益），而方案把这四处全部列为“严禁触碰”，主战场一点不碰，只修 dlaed1–4 内部符号逻辑。
2. **预期指标凭空引用**：tc2/tc8 被方案说成 n=64/128 段 pr≈0.9336/0.9453，但任务书明确 tc2/8 是 n=256/200、当前 0 分被跳过；n=200 即使跑通也零收益。方案的"平台面收敛"预期与真实平台形状不符，无依据。
3. **有效性缺环
- gpt-6-luna: REJECT - **验收映射有误**：任务书明确 tc2/5/8/11 对应 n=256/200 且当前被跳过；方案却把 tc2/tc8 的改善归到 n=64/n=128，平台收益目标不成立。
- **修复公式尚未落到可验证定义**：`prod_sign` 和乘积因子未明确，直接套 `copysign(sqrt(abs(temp)), …)` 可能改错符号；目前也没有证据证明反号由这些路径产生。
- **不值得按此方案直接执行**：先做只读逐值定位；确认具体错误行及符号公式后，再提交最小修复并验收。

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
- 每次改动前先备份到 `work/nightly/rounds/round-22-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。