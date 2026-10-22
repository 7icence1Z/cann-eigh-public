# 夜间迭代任务书 · 第 18 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 在 PostMGSAndNormalizeCols 中实现『单遍残差探测 + 条件触发两遍 MGS（Kahan Twice-is-Enough）+ 两次显式归一化』。重要纠偏：草案中『用 normSq > 5e-5 判定是否触发第二遍』存在致命数学漏洞（正常未退化列的 normSq 恒约为 1.0，会导致所有列误触发或判据失效）。正确实现细节：1) 入口判定：计算第 j 列初始范数平方 normSq0 = sum_i(Q[i,j]^2) 及偏离度 err0 = |normSq0 - 1.0f|，同时探测与前序特征值间距或抽样内积；若列完好（err0 <= 1e-4f 且未触发退化标志）则跳过以保持满分 case 逐位不变；2) 第一遍 MGS：对异常列 j，顺序遍历 k in [0, j-1]，用 FP32（必要时 Kahan 求和防 -ffast-math 优化）计算 dot1 = sum_i(Q[i,k] * Q[i,j])，立即原地更新 Q[i,j] -= dot1 * Q[i,k]，同步累加投影能量 projEnergy1 += dot1 * dot1；3) 第二遍 MGS 触发：第一遍结束后重算 normSq1 = sum_i(Q[i,j]^2)，若发生重度消减（projEnergy1 > 1e-6f 或 normSq1 < 0.999f），必须执行第二遍 k in [0, j-1]：计算 dot2 = sum_i(Q[i,k] * Q[i,j]) 并更新 Q[i,j] -= dot2 * Q[i,k]，彻底消除第一遍因浮点灾难性抵消残余的非正交分量；4) 强制终态归一化：无论走完一遍还是两遍 MGS，必须在末尾重算最终 normSq_final = sum_i(Q[i,j]^2)，若 normSq_final > 1e-12f 则乘 invNorm = 1.0f / sqrtf(normSq_final) 写回 Q[i,j]，直接根治 n=128 末列范数 1.066/1.399 的越界缺陷。
- 目标文件: op_kernel/linalg_eigh.cpp（仅修改 PostMGSAndNormalizeCols 函数内部标量/向量正交化循环；严禁修改 M1DTridiag / M1DDsteqr / M1DBacktransform / M1DSolve2 的 LAY 宏、workspace 偏移、TfCtx 切换及 n<=128 守卫；op_host 零改动）
- 预期: 消除重根/近重根及末列累积误差导致的正交性丧失与范数漂移，将 n<=128 存在单列损坏的 case 的 precision_ratio 从 0.93~0.98 推升至 1.0；已满分的 n<=128 case 因短路保护保持逐位不变。
- 验收标准: 本地执行编译与验证命令：`bash build.sh && python3 test_eigh.py --n 15 16 50 64 128 --batch 1 3 8 16 30 --check_ortho`。具体判据：1) 正交性与范数硬指标：对所有测试输出 Q，验证 `max_abs(Q^T @ Q - I) <= 1e-5` 且每列范数误差 `max_j(| ||q_j||_2 - 1.0 |) <= 1e-6`（重点确认原 n=128 末列范数 1.066/1.399 降至 1.0±1e-6 内）；2) 黄金标杆比对：调用平台同款 `check_sim.py` 对比 golden，所有 n<=128 测试组合的 `precision_ratio == 1.0`；3) 零退化回归：对比修改前后已满分 case（如 n=64 正常 batch）的输出二进制，diff 为 0。
- 风险: 1) 内存与同步陷阱：PostMGSAndNormalizeCols 若混用 Scalar 读写（GetValue/SetValue）与 Vector 指令（Muls/Axpy/ReduceSum），必须在切换点插入 `PipeBarrier<PIPE_ALL>()`，防止 UB 读写竞态导致随机脏数据；2) 编译器优化陷阱：毕昇编译器开启 `-O2/-ffast-math` 时可能重排浮点乘加，两遍 MGS 的 dot 累加变量需声明独立临时变量防止被合并优化；3) 零范数除零风险：极病态矩阵某列在两遍 MGS 后可能完全归零（normSq_final <= 1e-12f），此时严禁直接求 `rsqrt`，需 fallback 到标准基向量正交补或保持安全单位向量；4) 严守边界：零新增 UB Tensor 分配（复用现有标量寄存器或已有 scratch 槽），host tiling 与 n>128 守卫纹丝不动。

## 审核约束（Gemini 4 审核者给出，必须遵守）
`PostMGSAndNormalizeCols` 严禁仅靠 `|normSq0 - 1.0f| <= 1e-4f` 短路跳过，必须显式计算全量前序内积 `max_{k<j} |dot(Q[:,k], Q[:,j])| > 1e-6f` 或相邻特征值间距 `|W.GetValue(j) - W.GetValue(j-1)| <= 1e-5f * max(|W[j]|, 1.0f)` 作为触发条件，且所有列（含未触发MGS列）末尾必须统一执行 `invNorm` 归一化以满足 `1e-6` 范数硬指标; 在 `PostMGSAndNormalizeCols` 中凡混用 `Q.GetValue/SetValue` 与 Vector 指令读写 `tQ`（`LocalTensor<float> Q`），切换处必须插入 `PipeBarrier<PIPE_ALL>()`，且跨 batch 循环首尾的 `WaitFlag<HardEvent::S_MTE2>(evS2)` 与 `WaitFlag<HardEvent::MTE3_S>(ev3S)` 配对逻辑、Host 侧 `50 < tiling->n <= 128` 的 `currentWorkspace[0]` 计算及 Kernel 侧 `EIGH_UB_USABLE(188416)` 守卫行严禁改动; Kahan 求和补偿变量 `c` 及两遍内积 `dot1/dot2` 必须用 `volatile float` 声明以阻断毕昇 `-O2/-ffast-math` 结合律重排，且当 `normSq_final <= 1e-12f` 时必须实现完备的确定性回退（遍历标准基 $e_m$ 对前 $j$ 列做两遍 MGS 挑出最大残差列归一化写回 `Q[:,j]`），严禁留空或除零   ← 审核裁决: REJECT / gemini REJECT: 方案入口判据存在致命数学与逻辑漏洞：仅凭 `|normSq0 - 1.0f| <= 1e-4f` 短路会漏检范数为1但正交性已崩溃的退化列，且模糊的“抽样内积”无代码级定义、短路列不归一化直接违反自身 `<= 1e-6` 的范数验收标准。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 入口 `|normSq0-1|<=1e-4` 与验收范数误差 `<=1e-6` 矛盾，会漏修 1e-6~1e-4 漂移列。
- 仅靠范数/抽样内积判“完好”不可靠：范数近 1 但与前序列内积大仍会跳过，`max|QᵀQ-I|<=1e-5` 无保证。
- 第二遍触发用 `projEnergy>1e-6 或 normSq1<0.999`，不是正交残差判据，阈值粗糙，可能漏检/误触发并破坏已满分逐位不变。
- 双遍仍是 FP32，未强制 Kahan/FP64；n=128 重根/近重根残差内积可能超 1e-5。
- 末尾归一化只在异常分支执行，短路列不归一化
- claude-haiku-5-5: REJECT **具体缺陷：**

1. **入口判据只查范数，漏掉正交性缺陷。** `err0 = |normSq0 - 1|` 只能发现范数偏离。一列范数恰好为 1、但与前序列不正交，会被直接跳过。方案提到"探测特征值间距或抽样内积"，却没给阈值和计算方式，判据不完整。
2. **验收无法区分平台问题。** 已知本地全绿、平台 tc4 仅 1.99%，说明本地 `check_ortho` 不能代表平台失配。方案用本地 `precision_ratio==1.0` 和正交性指标作验收，即使本地通过，也无法证明平台分数会提升。
3. **根因未经证实。** 方案假设 
- glm-5.3-flash: UNKNOWN 
- gpt-6-luna: REJECT - **检测不充分**：入口以范数偏差为主；单位范数列仍可能与前列不正交。所谓“抽样内积/退化标志”没有可执行定义，漏检时该列会被跳过，无法保证正交性达标。
- **修复范围有限**：只重正交当前列；若前序列已损坏，MGS 不能修复它们，且对非正交基逐列投影可能引入新的误差。故“所有 case precision_ratio=1.0”缺乏依据。
- 建议先明确全量检测与异常列策略，再本地验证；当前不宜按此方案承诺验收目标。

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
- 每次改动前先备份到 `work/nightly/rounds/round-18-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。