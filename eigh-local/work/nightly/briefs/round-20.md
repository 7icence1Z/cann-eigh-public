# 夜间迭代任务书 · 第 20 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 严格锁定 n≤128 精度提升，禁止修改 n>128 规模守卫、Host Tiling 结构、Workspace 切片及 UB 驻留模型。具体修改至函数与变量级：1. 重构 `PostMGSAndNormalizeCols(LocalTensor<float>& Q, int32_t n)`（或标量指针接口 `float* q_ptr`，若为 UB LocalTensor 需先 `PipeBarrier<PIPE_ALL>()` 确保 Vector 写入完成，再用 `(volatile float*)Q.GetPhyAddr()` 原地操作）：对每列 `j` (0..n-1)，注意内存布局（若 Q 为行主序 `[n, n]`，元素 `(i, j)` 偏移为 `i*n + j`；列主序为 `j*n + i`，必须与现有 `PostMGSAndNormalizeCols` 索引宏严格一致）：(a) 优先执行前序正交性检查与两次消去（DGKS 策略）：遍历 `k` 从 0 到 `j-1`，用防优化的 Kahan 求和计算 `dot = <q_k, q_j>`。定义 `volatile float c_dot = 0.0f; float sum_dot = 0.0f;` 循环 `i`: `float y = q(i,k)*q(i,j) - c_dot; volatile float t = sum_dot + y; c_dot = (t - sum_dot) - y; sum_dot = t;`。若 `fabsf(sum_dot) > 1e-5f`，标记 `col_dirty = true`，立刻执行第一次消去：`q(i,j) -= sum_dot * q(i,k)`；并在同一个 `k` 上紧跟第二次 Kahan 内积 `dot2` 与修正 `q(i,j) -= dot2 * q(i,k)`（彻底消除重度污损列的舍入残差）。(b) 范数计算与条件重归一化：用相同 `volatile` Kahan 结构计算列 `j` 的范数平方 `norm_sq`。若 `col_dirty` 为真，或 `fabsf(norm_sq - 1.0f) > 1e-6f`（保留原范数触发分支），则计算 `inv_norm = 1.0f / sqrtf(norm_sq)` 并对列 `j` 缩放；同时补充符号对齐（如寻找列 `j` 绝对值最大行 `max_i`，若 `q(max_i, j) < 0` 且原逻辑有符号约定则翻转，否则仅缩放以保逐位一致）。若 `!col_dirty && fabsf(norm_sq - 1.0f) <= 1e-6f`，严禁写回 `q(i,j)`，保证已满分 case 逐位不变。2. 出口全覆盖：在 `M1DSolve`（n≤25）和 `M1DSolve2`（25<n≤64）的特征向量生成完毕、准备搬出到 GM（`DataCopy` / `DataCopyPad`）之前，显式补充调用 `PostMGSAndNormalizeCols(Q_ub, n)`，调用后加 `PipeBarrier<PIPE_ALL>()` 再触发 `PIPE_MTE3` 搬出，确保与 65≤n≤128 路径完全对齐。
- 目标文件: op_kernel/linalg_eigh.cpp（或实际包含 PostMGSAndNormalizeCols、M1DSolve、M1DSolve2 实现的 kernel 头文件/源文件）
- 预期: 将 tc1/tc4/tc7/tc10 的 pr 从 0.9336/0.9801/0.9453/0.9804 全部提升至 1.0，同时根治 n=128 batch16 末列范数异常（1.066/1.399）及退化子空间正交性丢失问题；n≤128 的 8 条用例全部 1.0 满分，n>128 四条维持现状。
- 验收标准: 本地执行：`python3 check_sim.py --n 16,15,64,50,128 --batch 1,1,1,3,16 --seeds all`，判据：① 所有测试的 n≤128 case 输出 `precision_ratio == 1.0`；② 检查日志或 dump 数据确认所有 batch 下 `max_j | ||q_j||_2 - 1 | < 1e-6` 且 `max_{k!=j} |q_k^T q_j| < 1e-5`；③ 对比改动前后原有满分 case 的输出二进制（`md5sum` 或 `np.array_equal`），确认干净列未触发写操作、结果逐位一致。
- 风险: 1. 编译器 `-O2/-O3` 默认开启 `-ffast-math`（或等效重结合优化），会直接把 Kahan 求和中的 `(t - sum) - y` 优化为 0，导致补偿彻底失效——必须对中间和 `t` 与补偿量 `c` 添加 `volatile` 修饰；2. Scalar 读写 UB 与 Vector/MTE3 流水线存在 RAW/WAR 竞争——必须在进入 `PostMGSAndNormalizeCols` 前及退出后（`DataCopy` 搬出前）插入 `PipeBarrier<PIPE_ALL>()`；3. `M1DSolve` / `M1DSolve2` 中 Q 的存储步长（stride 对齐至 8 floats / 32B 或紧凑 `n`）可能与 n>64 路径不同——传入 `PostMGSAndNormalizeCols` 时必须核对行距 `ldq` 参数，避免越界或错位读写。

## 审核约束（Gemini 4 审核者给出，必须遵守）
1. 严禁修改已满分且无失配的 `M1DSolve`（n≤25）与 `M1DSolve2`（n≤50）路径，锁定排查范围在 n>50 的 GM `ws` 交互与 `WaitFlag<HardEvent::MTE3_S>(ev3S)` 同步逻辑；2. 若修改 `PostMGSAndNormalizeCols`，必须将内积计算与消去拆分为两个独立的 `i` (0..n-1) 循环，严禁在单次 `i` 循环中边累加 `sum_dot` 边修改 `q(i,j)`；3. 严禁引入未定义的特征向量列符号翻转逻辑，且必须明确 `tQ` 紧凑布局行距为 `n`（由 `pipe.InitBuffer(tQ, n * n * sizeof(float))` 决定）。   ← 审核裁决: REJECT / gemini REJECT: 方案伪代码存在单循环内边求内积边消去的致命逻辑错误，且在本地仿真已全绿、真机末列范数异常（~1.399，系越界/同步/GM踩踏而非舍入误差）的背景下，靠 Kahan 求和修补算法并仅用本地仿真验收，既无法复现也无法解决真机失配问题。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: UNKNOWN 
- claude-haiku-5-5: REJECT **缺陷（要点）**

- **伪later 逻辑自相矛盾**：伪代码在 `i` 循环内累加 `sum_dot`，却在同一循环里用“尚未完成”的 `sum_dot` 修改 `q(i,j)`。正确做法需两遍扫描（先求完整内积，再消去），否则结果错误。
- **验收与问题不对应**：已确认平台失配（本地全绿、平台 tc4 为 1.99%），而验收只跑本地 `check_sim.py`，无法证明平台 pr 提升。
- **“逐位不变”与新分支冲突**：对所有前序列加入 `|dot|>1e-5` 的正交化分支，干净列也可能触发，直接违反验收 ③。阈值是绝对值，没
- glm-5.3-flash: REJECT **缺陷要点**

1. **前提与已破解事实直接冲突**：事实明确“本地全绿、平台失配非本地算法缺陷、真机浮点差异已排除”。tc1/4/7/10 的 pr<1.0 属平台侧问题；方案只做 kernel 精度修补（Kahan/DGKS），验收却仅靠本地 `check_sim.py`——本地本就满分，判据①恒真，无法验证也无法兑现“pr→1.0”的承诺。
2. **验收判据自相矛盾**：③要求原满分 case 输出逐位一致，但新正交性分支会对 |dot|∈(1e-8, 1e-5) 的列触发消去写回；若此类列存在于原满分 case，md5 必变，③与“脏列必
- gpt-6-luna: REJECT - **关键接口不自洽**：建议调用 `PostMGSAndNormalizeCols(Q, n)`，但又承认 Q 的行距可能是对齐步长；没有把 `ldq` 纳入接口及索引定义。若实际行距不等于 n，可能读错甚至越界，不能直接照此实施。
- **Kahan 保证不成立**：给变量加 `volatile` 不保证编译器在 fast-math 下保留补偿运算；且 Kahan 只能补偿累加误差，不能消除浮点乘积误差。需先检查生成代码或用可信精度方案验证。
- 因此方案方向可试，但当前实现细节与验收承诺不足以支撑直接执行；先明确布局/步长并验证编译结果，再做小范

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
- 每次改动前先备份到 `work/nightly/rounds/round-20-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。