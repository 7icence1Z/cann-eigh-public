# 夜间迭代任务书 · 第 30 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.93359375, 0.0, 1.0, 0.9997333333333334, 0.0, 1.0, 0.9453125, 0.0, 1.0, 1.0, 0.0]，均分 65.66%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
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
- R17 fp=-------- [❌已否证] DGKS 判据驱动的条件重正交化替换后处理逻辑 | ❌否证（本族经审核数学驳回 + 自测回归失败）：执行体自行尝试后回退（n=128b16s42 有 4 batch 失败，pr_V 最低 0.984741）

## ★★ 已知方向族（❌ 标记的**禁止再提**）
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
- 方向: 草案严重违规（试图修改 n>128 workspace 布局与 A/Q UB 驻留模型），本轮予以彻底推翻并纠偏回『n<=128 精度/数值根因修复』。针对 n=64/128 分治树深度达到 2~3 层时出现的 pr≈0.9336/0.9453 精度折损（近简并特征值在 FP32 下求根与重构时的灾难性抵消），仅在 op_kernel/linalg_eigh.cpp 内部做三处纯标量/UB 局部数值补强（零改动 op_host，零改动 Process() 的 wsSlots / iFloats / else if (n <= 128) 分支及 A/Q UB 驻留）：① `dlaed4_scalar`（特征方程求根）：在计算长期方程函数值 `psi`（1..ii 项）与 `phi`（ii+1..k 项）时，将累加器 `psi`/`phi`/`dpsi`/`dphi` 升级为 Kahan 补偿求和（设局部 `float psi_c = 0.0f, phi_c = 0.0f;`，用 `volatile float t = term - c; float y = sum + t; c = (y - sum) - t; sum = y;` 防止 `-ffast-math` 或编译器重排抹除补偿），并对局部坐标 `delta_j = (d[j] - d[i]) - tau` 严格保持两段式括号减法，消除近简并极点处的有效数字丢失；② `dlaed3_merge`（Löwner 乘子重构 `w_i` 与特征向量生成）：原直接连乘 `(d_k - d_j)` 在 k>30 时易发生 FP32 上下溢与相对误差累积，改为对数域/符号分离累加或逐项归一化比值乘积 `prod *= ((dlams[k] - d[j]) / (d[i] - d[j]))`，并在每次内积求得未归一化特征向量列 `Q(:, j)` 后，计算 `snorm = 1.0f / sqrtf(dot_kahan)` 时同样启用 Kahan 累加；③ `dlaed2_deflate`（Givens 旋转消去与紧凑排序）：收紧近简并消去容差 `tol = 8.0f * EPS_F32 * fmaxf(fabsf(d[i]), fabsf(d[j]))`，将旋转因子计算改为无溢出的稳健形式 `r = hypotf(z[i], z[j]); c = z[j] / r; s = z[i] / r;`；同时完整保留 R12 已验证成功的 `mgs-normalize-only`（回代后对 Q 矩阵按紧凑步长 n 做单列二范数归一化），严禁引入列间正交化（mgs-full-orthogonalization）。
- 目标文件: submit/code/op_kernel/linalg_eigh.cpp (dlaed2_deflate, dlaed4_scalar, dlaed3_merge 内部标量数值计算；不触碰 op_host/linalg_eigh.cpp 及 Process() 的 wsSlots / iFloats / else if (n <= 128) 结构)
- 预期: n=64 和 n=128 的特征向量正交性与重构残差越过评测阈值，pr_V 从 0.9336 / 0.9453 提升至 0.995~1.000；n=16/25/50 的 pr_V 与 pr_w 保持 >= 基线（n=25=1.0, n=50>=0.9997）。
- 验收标准: 本地机器可执行命令（uplo=0）:
```
cd /home/wzh/go/cannjudge/eigh
# 精度攻坚与回归验证 (覆盖全部 n<=128 计分点)
for n in 16 25 50 64 100 128; do
  rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh $n 2 0 12345
  PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt
done
# 编译与红线门禁检查
bash submit/check_build.sh            # EXIT=0
bash work/nightly/tools/check_domain.sh   # PASS
```
判据：(a) n=16/25/50 的 pr_V、pr_w 不低于当前基线（n=25 保持 1.0，n=50 >= 0.9997）；(b) n=64 与 n=128 的 pr_V 显著高于 0.9336 / 0.9453（目标 >= 0.995，冲击 1.0）；(c) git diff 确认 op_host/linalg_eigh.cpp 零改动、Process() 中 wsSlots/iFloats/else if (n <= 128) 零改动；(d) check_build.sh EXIT=0 且 check_domain.sh PASS。
- 风险: 1) 毕昇编译器（bisheng）在默认优化级别下可能对 Kahan 求和执行结合律消除（代数化简使 `c` 恒为 0），实现时必须对补偿项差值变量施加 `volatile float` 修饰或使用 `__attribute__((optnone))` 封装 Kahan 内联函数；2) `dlaed3_merge` 交替乘积顺序调整可能改变极小特征向量的符号（虽不影响特征向量有效性，但需通过 `check_sim.py` 的反号列数统计确认残差不退化）；3) `dlaed2_deflate` 的 `tol` 若收得过紧，可能导致极近特征值未能 deflate 而在 `dlaed3` 分母 `(d[i] - d[j])` 中产生除零/NaN，因此必须对 `(d[i] - d[j])` 保留 `copysignf(fmaxf(fabsf(diff), 1e-30f), diff)` 的安全下界保护。

## ⚠️ 审核强烈反对（Gemini REJECT · advisory，非红线）
必须在真实存在的函数（`M1DDlartg`@L394、`M1DDlaed2`@L1805、`M1DDlaed1`@L2048、`M1DBacktransform`@L2370）中定位并修复 `n=100` 第 99 列特征向量整体反号的符号生成点; 严禁引用不存在的 `dlaed4_scalar`/`dlaed3_merge`/`dlaed2_deflate` 符号或将已有的 `TwoFloat` 双字运算降级为 `float` Kahan 求和; 严禁修改 `wsSlots`@L2609、`iFloats`@L2623、`else if (n <= 128)`@L2721 及 `op_host/linalg_eigh.cpp`
审核给出上述反对理由。**你有权推进**，但必须在报告里**明确给出反证或可行的规避说明**；若无法反证，请停手并回报「需要更强定位手段」及其理由。
⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 根因错配：0.93/0.94 若是近简并下特征向量列间失正交/特征值敏感，Kahan 只降累加误差，改变不了 FP32 条件数；禁用列间正交化后仅单列归一化，无法支撑 pr_V≥0.995。
- `dlaed3_merge` 改比值乘积 `prod *= ((dlams[k]-d[j])/(d[i]-d[j]))` 未处理 `d[i]≈d[j]` 除零/放大；收紧 deflate tol 反而让更多近简并进入该分母，风险里只保护 deflate diff，不够。
- `hypotf` 旋转未处理 `r=0`；Kahan 内积 `dot_kahan` 
- claude-haiku-5-5: REJECT **主要缺陷**

1. **根因未经证实。** 方案直接假设 pr_V 折损来自 dlaed4 的 FP32 累加误差，但没有给出误差分解或逐步中间量对比。近简并特征向量的正交性丢失通常源于 Löwner 重构与 deflation 的条件数问题，Kahan 求和未必是主因。
2. **Kahan 补偿在目标平台上很可能失效。** 方案只给 `t` 加 volatile，但 `c = (y - sum) - t` 仍可能被重结合；更关键的是真机存在 bf16 中间精度，每次存储都会抹掉 FP32 级补偿项。这与风险条目 1 的自我承认相矛盾。
3. *
- glm-5.3-flash: PASS **缺陷**
1. 判据漏 n=100：验收循环覆盖 n=100（计分点），但判定 中既无基线也无阈值，该点通过与否无依据。
2. 风险清单未覆盖任务书明示的“本地全绿≠平台通过（bf16 中间精度+24 核切片）”：expected 的 0.995~1.000 仅由本地仿真断言，缺平台回退/重验预案；且 Kahan 只压累积舍入、不消除大项间对消，pr_V 从 0.9336 跨至 0.995 属未论证的量级假设。
3. 对草案定性“严重违规”不准：n>128 是被跳过的 0 分形状，属零收益而非违规（不影响本轮纠偏方向）。

**判断**
方向正确：收
- gpt-6-luna: REJECT - **公式有误风险**：`dlaed3_merge` 把直接乘积改成含 `(d[i]-d[j])` 分母的比值乘积，方案未证明与原 Löwner 乘子等价；近重根时还可能放大误差或除零。
- Kahan 只明确设置 `psi_c/phi_c`，未给 `dpsi/dphi` 补偿项；`volatile` 也不能保证编译器不重排整个求和。
- `tol=8*EPS*...` 相比常见更小容差可能扩大消去范围，与“收紧”表述矛盾，可能误消去近重根。预期收益缺少验证依据，风险不值得直接落地。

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
- 每次改动前先备份到 `work/nightly/rounds/round-30-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。