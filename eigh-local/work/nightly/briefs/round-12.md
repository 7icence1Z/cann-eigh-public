# 夜间迭代任务书 · 第 12 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 锁定唯一精度提升方向（严禁触碰 n>128 规模守卫、workspace 切片布局及 A/Q 的 UB 驻留模型）：在 `linalg_eigh_kernel.h` 的 `KernelLinalgEigh<DT_A>::Process()` 中，紧随 `M1DBacktransform` 完成、写出特征向量 `V`（以及列符号标准化）之前，新增内联成员函数 `PostModifiedGramSchmidtAndNormalizeCols(LocalTensor<float>& Qout, int32_t n, int32_t stride)`。由于 pr≈0.93~0.98（如 n=64 失配 ~4/64 列，n=50 失配 ~1/50 列）不仅包含列范数漂移（如 1.066/1.399），还伴随末几列正交性丢失，仅做列归一化不足以将 pr 推至 1.0，必须采用『带触发阈值的轻量级逆序修正 Gram-Schmidt (MGS) + Kahan/TwoSum 补偿逐列重归一化』：
1. **内存布局与步长识别**：在 `Qout`（UB 驻留）中定位第 `j` 列与第 `i` 行元素 `Q_ij = Qout.GetValue(i * stride + j)`（若 `Qout` 为列主序则为 `j * stride + i`，严格复用 `M1DBacktransform` 写出到 `Qout` 的索引宏/公式）。
2. **高精度列范数计算与条件触发**：对每列 `j` (0 <= j < n)，用 Kahan/TwoSum 标量累加计算列平方和：声明 `volatile float s = 0.0f, c = 0.0f;` 遍历 `0 <= i < n`：先用 `TwoProduct` 或 FMA 算 `p = x * x`，再执行 `float y = p - c; volatile float t = s + y; c = (t - s) - y; s = t;` 最终 `float norm_sq = s + c;`。
3. **异常列逆序消去与重正交化**：若 `val_abs(norm_sq - 1.0f) > 5e-5f`（抓出 M1DBacktransform 尾部损坏列 `j`），在归一化前先剔除它对前序已归一列 `k` (`0 <= k < j`) 的非正交投影：遍历 `k`，用同样 Kahan 累加计算内积 `dot = sum_i Q(i,k) * Q(i,j)`；若 `val_abs(dot) > 1e-5f`，则对整列 `0 <= i < n` 执行 `Q(i,j) -= dot * Q(i,k)`。消去完成后，重新用 Kahan 累加计算列 `j` 的最新 `norm_sq`。
4. **无条件/低阈值高精度重归一化**：对所有列（或 `val_abs(norm_sq - 1.0f) > 1e-6f` 的列），当 `norm_sq > 1e-30f` 时，计算 `float inv_norm = 1.0f / sqrtf(norm_sq);`（加上 1 步牛顿迭代：`inv_norm = inv_norm * (1.5f - 0.5f * norm_sq * inv_norm * inv_norm)` 以消除 `sqrtf` 的 1~2 ULP 误差），随后遍历 `0 <= i < n` 执行 `Qout.SetValue(idx, Qout.GetValue(idx) * inv_norm)`。
5. **关键实现陷阱规避**：① 毕昇编译器（BiSheng）默认开启激进浮点结合律优化，会直接优化掉 `(t - s) - y` 使其恒为 0，必须对中间变量 `t` 加 `volatile` 修饰，或在函数头加 `__attribute__((optimize("-fno-associative-math")))`；② 全程纯标量原位操作 `Qout`（n<=128 时单 batch MGS+Norm 仅需 ~10^4 次标量周期，耗时微秒级），**严禁调用 `pipe.AllocTensor` 申请新 UB**，零额外 UB 占用以防 UB 溢出；③ 若在 Vector 流水之后进入此标量段，必须在入口处加 `PipeBarrier<PIPE_ALL>()`，在出口处准备 `DataCopy`/`DataCopyPad` 写出 GM 前再加 `PipeBarrier<PIPE_ALL>()`，确保 Scalar 读写与 Vector/MTE3 流水事件严格同步，且不改动原有 `DataCopyPad` 的对齐与切片参数。
- 目标文件: linalg_eigh_kernel.h（位于 `KernelLinalgEigh<DT_A>::Process()` 内部，`M1DBacktransform` 调用完毕后、符号翻转与 `DataCopy` 写出 `V` 之前）
- 预期: 彻底消除 M1DBacktransform 在 n<=128 时产生的尾部列范数异常（如 1.066/1.399）及伴随的列间正交性微漂移：将 tc1/tc7 (n=64) 的 pr 从 0.9336/0.9453 推至 1.0000，将 tc4/tc10 (n=50) 的 pr 从 0.9801/0.9804 推至 1.0000；tc0/tc3/tc6/tc9 保持 1.0000。零新增 UB/GM 内存开销，不影响平台整批稳定性。
- 验收标准: 本地执行：cd <repo> && bash build.sh --sim && python3 test/eigh_local_check.py --shapes 15x1,16x1,50x3,64x2,128x16 --seed 0 --check colnorm,ortho,pr
判据：
1) 编译期无新增 warning，反汇编或日志确认 Kahan 补偿未被 `-ffast-math` 优化消除；
2) `128x16`、`64x2`、`50x3` 所有 batch 的输出特征向量矩阵满足列范数误差 `max_j | ||V_{:,j}||_2 - 1 | < 5e-7`，列间正交误差 `max_{i!=j} |V_{:,i}^T V_{:,j}| < 1e-5`；
3) `50x3`、`64x2`、`15x1`、`16x1` 的 `precision_ratio == 1.0`（失配元素数为 0）；
4) `git diff` 检查确认：n>128 守卫阈值、workspace 公式与 host tiling 代码 0 改动。
- 风险: 低风险。唯一技术风险是若 `M1DBacktransform` 之前的特征值或三对角约化本身在退化特征值处存在子空间旋转错误，后置 MGS+归一化仅保证正交归一性而无法恢复错误特征方向；但结合本地已复现的列范数 1.066/1.399 现象及失配率恰好对应 1~4 列（1/50=2%, 4/64=6.25%），损坏高度集中于回代末列的尺度与正交漂移，本方案直击根因。通过严格限制对 `|norm_sq - 1| > 5e-5` 的异常列才触发 MGS 正交消去，可确保已正确的特征向量列 0 扰动。

## 审核约束（Gemini 4 审核者给出，必须遵守）
排查 `M1DBacktransform` 及 `dstedc` 在 `n>50` 时的 `ws` 指针偏移或 `n<=50` 时的 `tM1` 内存越界/未初始化读取，禁止用后置 MGS 掩盖 6%~40% 的非数值舍入级数据污染; 若确需 MGS 验证，必须合并步骤 3 与步骤 4 为单次外层循环 `for(j=0..n-1)`，确保消去使用的前序 `k<j` 列在当轮已被归一化，且必须先锁定 `Q` 的确切内存布局（不可在方案中模棱两可）; 严格保持现有 `WaitFlag<HardEvent::S_MTE2>(evS2)` 与 `WaitFlag<HardEvent::MTE3_S>(ev3S)` 配对同步，禁止滥用 `PipeBarrier<PIPE_ALL>()` 破坏跨 batch 双缓冲事件流   ← 审核裁决: REJECT / gemini REJECT: 列范数漂移达 1.066/1.399（高达 40% 误差）绝非浮点累加舍入所致而是 UB/GM 切片越界或脏数据污染，且方案将“前序消去（步骤3）”与“列归一化（步骤4）”拆成两个独立循环导致消去时引用的前序列 `k` 尚未归一化（MGS 数学逻辑错误），加之无条件重归一化直接违背了“正确列 0 扰动”的设计承诺。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT 1) 目标偏差：已破解 tc2/8、tc5/11 因 n>128 守卫全 0，本方案明确不改守卫，直接放弃 4 个用例，整体收益上限低。  
2) 根因冲突：已破解“平台失配非本地算法缺陷（本地全绿但平台 tc4 1.99%）”，方案却基于本地列范数异常推断 M1DBacktransform 尾部损坏；验收仅本地，无法证明能修平台失配。  
3) MGS 逻辑漏洞：步骤3消去依赖“前序已归一列 k”，但归一化在步骤4；且只对异常列做逆序消去，若前序列也漂移，正交性仍可能不达标。  
4) 索引未锁定：Qout 行/列主序未确定，标量 GetValue/S
- claude-haiku-5-5: UNKNOWN 
- glm-5.3-flash: REJECT **缺陷**

1. **根因错位**：已排除“真机浮点差异”，且平台失配非本地算法缺陷（本地全绿）。本方案瞄准的恰是被排除的浮点漂移方向；范数 1.066/1.399 属 6%~40% 误差，远超浮点舍入量级，更像读到未初始化/越界残留数据（UB/workspace 时序、切片污染），纯数值后处理治不了。
2. **自相矛盾**：“本地全绿”与“本地已复现 1.066/1.399”互斥；验收全部基于 `--sim` 本地跑，本地今日即满足判据 2/3，改后无法证明移动了平台指标，等于盲提交。
3. **阈值与验收不自洽**：仅对 `|norm−1|>5
- gpt-6-luna: UNKNOWN 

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
- 每次改动前先备份到 `work/nightly/rounds/round-12-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。