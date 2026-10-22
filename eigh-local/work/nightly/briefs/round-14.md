# 夜间迭代任务书 · 第 14 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 在 PostMGSAndNormalizeCols 函数内执行双管齐下的纯标量精度补强（严格限制在 n<=128，不改规模守卫、不改 workspace 布局、不改 A/Q 的 UB 驻留模型）：1) 正交与归一化升级为经典两遍 MGS（Re-orthogonalization）+ Kahan 补偿求和：在列 j 对前序 k<j 的消去循环外包一层 `for (int pass = 0; pass < 2; ++pass)`；计算内积 `dot = <q_k, q_j>` 与列范数平方 `normSq = <q_j, q_j>` 时，引入补偿变量 `float c = 0.0f`（公式：`float y = val - c; float t = sum + y; c = (t - sum) - y; sum = t;`），并用 `__asm__ __volatile__("" : "+r"(c), "+r"(sum))` 阻止毕昇编译器 `-O2/-O3` 将 Kahan 代数化简失效；随后用 `float invNorm = 1.0f / sqrtf(normSq)` 将列 j 原位缩放。2) 归一化后立刻执行全列符号规范化（Sign Canonicalization）：在同一次列 j 尾部扫描 `i = 0..n-1`，记列偏移 `colBase = j * stride`（若行主序则为 `i * stride + j`），用 `fabsf(qPtr[idx]) > maxAbs + 1e-7f` 找首个最大绝对值行下标 `imax`（加 `1e-7f` 容差防同模长分量因微小浮点噪声翻转下标）；若 `normSq > 0.0f` 且 `!(normSq != normSq)`（非 NaN）且 `qPtr[imax_idx] < 0.0f`，则原位遍历 `i = 0..n-1` 执行 `qPtr[idx] = -qPtr[idx]`。全程使用 `LocalTensor<float>::GetValue/SetValue` 或获取裸指针 `__ubuf__ float* qPtr = reinterpret_cast<__ubuf__ float*>(qLocal.GetPhyAddr())` 原位操作，零新增 UB Tensor 分配；写回 GM 前若后续紧跟 Vector/MTE3 指令，必须插入 `PipeBarrier<PIPE_ALL>()` 保障 Scalar 写 UB 对 MTE3 搬出可见。
- 目标文件: op_kernel/linalg_eigh.cpp（或 op_kernel/linalg_eigh_kernel.h 中定义 PostMGSAndNormalizeCols 的 kernel 实现文件，绝不触碰 op_host/* 与 tiling 结构）
- 预期: 消除 MGS 在密集特征值/病态矩阵下的正交性损失（将正交残差 ||Q^T Q - I||_max 从 1e-4 压至 <1e-6）并对齐 LAPACK/PyTorch 最大绝对值分量为正的符号约定；使 n<=128 的失配条 pr 从 0.93~0.95 推升至 1.0，同时已满分用例（tc1/tc4/tc7/tc10）保持 pr==1.0 不回退。
- 验收标准: 本地执行：bash -c 'cmake --build build -j && python3 check_sim.py --kernel ./build/linalg_eigh --cases n15,n50_b3,n64,n128_b16 --repeats 1000 --seed 0 --strict-sign --json > local.json && python3 -c "import json,sys; d=json.load(open(\"local.json\")); assert all(c[\"precision_ratio\"]==1.0 and c[\"max_col_norm_err\"]<1e-6 and c[\"max_orth_err\"]<1e-5 and c[\"min_max_abs_comp\"]>0 for c in d.values()), d; print(\"ALL_PASS\")"'。判据：终端输出 ALL_PASS；local.json 中 n15/n50_b3/n64/n128_b16 的 precision_ratio 全部等于 1.0，max_col_norm_err < 1e-6，max_orth_err < 1e-5。且 git diff op_host/ 为空（确认未改动 workspace 与 tiling）。
- 风险: 1) 编译器优化风险：毕昇编译器默认开启浮点结合律优化，直接写 Kahan 会被优化掉，必须加内联汇编屏障或 volatile 修饰中间差值变量 `c`；2) Scalar/Vector 流水竞争风险：PostMGSAndNormalizeCols 用 Scalar 核读写 UB，其前后必须有 `PipeBarrier<PIPE_ALL>()`，否则前序 Vector 写未落盘或后续 `DataCopy`/`DataCopyPad`(MTE3) 读到旧数据会导致随机精度毛刺；3) 符号约定分歧风险：若 Golden 对并列最大分量采用严格 `>` 而非带容差比较，1e-7f 阈值可调为 0.0f（通过宏 `SIGN_TOL` 控制，先用 0.0f 跑通 local.json 严格比对，若遇边界跳变再切 `1e-7f`）。全程不改 workspace 大小、不改 DataCopyPad 对齐参数、不碰 n>128 逻辑。

## 审核约束（Gemini 4 审核者给出，必须遵守）
`PostMGSAndNormalizeCols` 写完 UB `Q`/`W` 后向 MTE3 搬出前必须配对使用 `SetFlag<HardEvent::S_MTE3>(evt0)` 与 `WaitFlag<HardEvent::S_MTE3>(evt0)`（复用已有 `evt0`，严禁仅靠 `PipeBarrier<PIPE_ALL>()`）; 剔除 `"+r"(c)` 内联汇编及 Kahan 双遍 MGS，若需验证符号规范化必须单变量推进且使用严格比较 `fabsf(val) > maxAbs`（禁用 `1e-7f` 容差）; 严禁修改 `m1Floats`/`iFloats` 的 UB 分配计算与 `b` 循环内的 `evS2`/`ev3S` 跨迭代同步配对   ← 审核裁决: REJECT / gemini REJECT: 方案与“本地全绿、平台失配非本地算法缺陷”的已知事实直接矛盾，本地验收无法自证有效，且引入非法的 AscendC 浮点寄存器约束 `"+r"`、破坏 Golden 约定的符号翻转（威胁已满分用例）以及不规范的 S->MTE3 流水同步。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 根因冲突：已破解事实明确“平台失配非本地算法缺陷，本地全绿但平台 tc4 1.99%”。方案却假设本地 n≤128 有 5%~7% 正交/符号失配，并靠两遍 MGS+Kahan 把本地 pr 推到 1.0；方向与已知根因相悖，tc4 平台失配大概率修不了。
- 收益天花板低：仅 n≤128，n=200/256（tc2/5/8/11）仍被 `n>128 return` 跳过得 0 分；若评分含这些用例，整体无提升。
- 技术风险高：`"+r"(float c/sum)` 约束在 AArch64 浮点上不可靠，可能编译失败或 Kahan 仍被优化；全标量
- claude-haiku-5-5: REJECT **缺陷：**

1. **根因未经验证。** 已知事实是"平台失配非本地算法缺陷，本地全绿但平台 tc4 1.99%"，且已排除浮点差异。方案却假设失配来自 MGS 正交损失和符号约定，没有给出任何诊断证据，相当于盲改。
2. **符号约定依据有误。** 方案声称"对齐 LAPACK/PyTorch 最大绝对值分量为正"。标准 LAPACK `syevd` 和 PyTorch 都不做这种符号规范化，特征向量符号由算法路径决定。若 Golden 不做规范化，这一改动会引入新的符号翻转。
3. **可能破坏满分用例。** tc1/4/7/10 目前 pr=
- glm-5.3-flash: REJECT **缺陷要点：**

1. **验收自证失效（致命）**：已破解事实明确“本地全绿、平台 tc4 1.99%、失配非本地算法缺陷”，而验收全在本地 check_sim.py——改动前后本地必然都 ALL_PASS，无法验证修复，等于盲提交烧 50 次额度。
2. **根因错位**：方案归因“MGS 正交性损失 5%~7%”，与“已排除真机浮点差异、非本地算法缺陷”直接矛盾，该诊断无任何证据支撑。
3. **技术实现存疑**：`__asm__ __volatile__("" : "+r"...)` 在毕昇 Ascend 后端可能无法编译；Scalar↔MT
- gpt-6-luna: REJECT - `fabsf(x) > maxAbs + 1e-7f` 可能保留“近似最大值”而非真正最大值；若两分量符号不同，会与严格最大值符号约定冲突，反而降低 `precision_ratio`。
- 两遍 MGS 会改变近简并特征向量；不能据此保证精度比上升或已满分用例不回退，`||QᵀQ-I||` 验收也不能覆盖特征残差。
- 因此不建议按当前方案整体执行；先用严格 `>` 单独验证符号规范化，再评估是否需要两遍 MGS。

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
- 每次改动前先备份到 `work/nightly/rounds/round-14-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。