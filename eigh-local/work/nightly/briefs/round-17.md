# 夜间迭代任务书 · 第 17 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 严禁触碰 n>128 守卫、workspace 切片及 UB 驻留模型。聚焦 `PostMGSAndNormalizeCols(LocalTensor<float>& Q_ub, int32_t n, int32_t stride)` 函数，升级为带 DGKS 准则的双向迭代 MGS + Kahan 补偿求内积/范数，彻底修复 n≤128 后段列正交性坍塌与整列损坏：
1) **Kahan 内积与范数辅助内联函数**：实现 `__aicore__ inline float KahanDot(const LocalTensor<float>& Q, int32_t col_a, int32_t col_b, int32_t n, int32_t stride)`，内部定义 `float sum = 0.0f, c = 0.0f;` 循环 `r = 0..n-1`：取 `val = Q.GetValue(r * stride + col_a) * Q.GetValue(r * stride + col_b)`，用 `volatile float y = val - c; volatile float t = sum + y; c = (t - sum) - y; sum = t;`（必须加 `volatile` 阻止 `bisheng -O2/-ffast-math` 优化掉补偿项）。
2) **两轮双向 MGS 消去（仅针对异常列）**：遍历列 `j = 0..n-1`，先用 `KahanDot(Q_ub, j, j, n, stride)` 算初始范数平方 `norm_sq0`；若发现异常（`|norm_sq0 - 1.0f| > 5e-5f` 或存在前序列 `k < j` 使得 `|KahanDot(Q_ub, k, j, n, stride)| > 1e-5f`），触发两轮修正：
   - **Pass 1（正向 k = 0 .. j-1）**：计算投影系数 `proj = KahanDot(Q_ub, k, j, n, stride)`，执行 `Q[r, j] = Q[r, j] - proj * Q[r, k]`；
   - **Pass 2（反向 k = j-1 .. 0，二次重正交化 DGKS）**：再次对 `k = j-1` 递减到 `0` 计算残余投影 `proj2 = KahanDot(Q_ub, k, j, n, stride)` 并从 `Q[r, j]` 中减去 `proj2 * Q[r, k]`，消除前序累积舍入误差。
3) **安全归一化与病态列兜底**：消去后重算 `norm_sq = KahanDot(Q_ub, j, j, n, stride)`。若 `norm_sq > 1e-12f`，计算 `inv_norm = 1.0f / sqrtf(norm_sq)` 并缩放 `Q[r, j] *= inv_norm`；再用 Kahan 复核一次，若 `|norm_sq_final - 1.0f| > 1e-6f` 再做一次微调缩放 `Q[r, j] *= (1.5f - 0.5f * norm_sq_final)`（牛顿迭代一步防 `sqrtf` 尾数偏差）。
4) **Vector/Scalar 同步屏障**：若 `PostMGSAndNormalizeCols` 前后有 Vector 指令（如 `Muls`/`Axpy`）与 Scalar `GetValue`/`SetValue` 混用，必须在入口和出口插入 `PipeBarrier<PIPE_ALL>()`，防止 UB 读写竞态导致末列读到旧值（1.066/1.399 损坏的另一诱因）。
- 目标文件: linalg_eigh_kernel.cpp
- 预期: 消除 n≤128 路径中因多重/密集特征值或前序列误差累积导致的后列正交性丢失与范数异常（如 1.066/1.399），将列正交误差与归一误差压至 1e-6 量级；预期 tc4、tc7 提升至 1.0，tc1、tc10 提升至 0.99+~1.0，且已满分用例零退化。
- 验收标准: 本地执行以下命令并全部达标：
1) 异常列定向复现验证：`python3 check_sim.py --n 128 --batch 16 --seed 42 --dump-q --rtol 1e-3 --atol 1e-4`，判据：`max_j |norm(Q[:,j]) - 1| < 5e-6`、`max_{i!=j} |Q[:,i]^T Q[:,j]| < 1e-5`、`precision_ratio == 1.0`；
2) 目标用例对齐验证：`python3 check_sim.py --n 50 --batch 3 --seed 0` 与 `python3 check_sim.py --n 64 --batch 16 --seed 0`，判据：`precision_ratio == 1.0` 且正交残差 `< 1e-5`；
3) 满分用例无损回归：`python3 check_sim.py --n 15 --batch 1 --seed 0` 与 `python3 check_sim.py --n 16 --batch 4 --seed 0`，判据：`precision_ratio == 1.0`，且对比修改前后干净列的 Qout 逐位一致（或 max_diff < 1e-7）。
4) 代码静态检查：`git diff` 确认未修改 `n > 128` 守卫分支、未修改 host tiling 结构体、未新增 UB `TBuf` 分配（维持现有 `8*(3*n*n + 4*n + 8)` workspace 切片不变）。
- 风险: 1) 编译器优化陷阱：`bisheng` 编译器默认可能开启浮点重排，若 Kahan 求和变量未加 `volatile` 修饰，补偿项 `c = (t - sum) - y` 会被直接优化为 0，导致精度改进失效；
2) Scalar/Vector 流水踩踏：`GetValue/SetValue` 走 Scalar 单元，若与前后 Vector 算子无 `PipeBarrier<PIPE_ALL>()` 隔离，在真实昇腾硬件（平台评测）上会出现偶发脏数据，本地 CPU/孪生仿真可能掩盖此问题；
3) 简并特征子空间符号翻转：对近乎共线的退化列做双向 MGS 可能放大微小的正交分量并改变方向，需通过阈值 `|norm_sq0 - 1.0f| > 5e-5f || max_dot > 1e-5f` 严格限制仅在失准列触发，保护已达标列不被扰动。

## 审核约束（Gemini 4 审核者给出，必须遵守）
排查真机与CPU仿真的多核并发差异（重点核查kernel段 `#if defined(ASCENDC_CPU_DEBUG)` 隔离的 `blkIdx >= blkNum` 保护是否需在真机对 `n > 50` 生效，以及host段 `num_cores_aiv` 与kernel段 `blkIdx * wsSlots * 2` 的GM切片映射是否越界或踩踏）; 在 `PostMGSAndNormalizeCols` 涉及的Vector指令与Scalar `GetValue/SetValue` 交界处必须精确插入 `PipeBarrier<PIPE_V>()` 及 `SetFlag/WaitFlag<HardEvent::V_S>`（或 `S_V`），严禁仅靠粗粒度的出入口 `PIPE_ALL` 或 O(n³) 的 `volatile` Kahan标量循环掩盖流水竞态; 若修改 `PostMGSAndNormalizeCols`，对 `norm_sq <= 1e-12f` 的病态退化列必须补齐正交基重建兜底（如寻找最小分量轴做正交化），且内部遍历 `Q_ub` 时行跨度必须统一使用 `n`（当前 `tQ` 按 `n * n` 紧凑分配且 `(void)stride;` 已弃用外部 `stride`）   ← 审核裁决: REJECT / gemini REJECT: 方案与已知事实严重冲突（本地仿真全绿而平台真机tc4仅1.99%，范数1.066/1.399属40%量级的真机GM切片踩踏或V/S流水竞态而非fp32舍入误差），且全标量O(n³) `GetValue/SetValue` Kahan点积性能极差、`norm_sq <= 1e-12f` 跳过归一化会残留零向量缺陷，纯靠本地 `check_sim.py` 验收无法解决平台真机失配。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **验收与根因错位**：已给事实“平台失配非本地算法缺陷，本地全绿但平台 tc4 1.99%”，方案验收却全是本地 `check_sim`，无法证明平台修复；改 scalar MGS 很可能不触及平台 tiling/同步/编译差异。
- **性能/实现风险大**：`KahanDot` + `GetValue/SetValue` 全 scalar，异常检测最坏 O(n³)，`volatile` 又阻碍优化；多 batch 下可能拖垮，且未说明如何与现有 Vector MGS 融合。
- **同步建议过粗**：仅入口/出口 `PIPE_ALL` 不能覆盖
- claude-haiku-5-5: REJECT **缺陷**

1. **验收与问题不对齐。** 已破解事实写明本地全绿，平台 tc4 仍为 1.99%，且平台失配并非本地算法缺陷。方案的全部验收都是本地 `check_sim.py`，即使全部通过，也无法证明平台分数会改善。它只能验证本地已经通过的内容。

2. **根因假设与事实冲突。** 方案假设问题来自 MGS 误差累积导致的正交性丢失，但事实已排除本地算法缺陷，这一假设缺乏依据。

3. **性能风险未评估。** `KahanDot` 逐元素调用 `GetValue`（Scalar 单元）。每个列 j 要对所有 k 做点积与 axpy，两轮 
- glm-5.3-flash: REJECT **缺陷清单**

- **主攻方向与破解事实冲突**：事实明示“本地全绿但平台 tc4 仅 1.99%，属平台失配、非本地算法缺陷”。方案却把全部筹码押在本地后处理数值精度上，“tc4 提升至 1.0”的预期缺乏因果支撑——本地改好，平台分大概率不动。
- **未先定位根因**：范数 1.066/1.399（偏差 40%）绝非 fp32 累积舍入所致，更像竞态/索引/踩内存类 bug。方案未安排修改前后 Q 的 dump 对比即上 DGKS+Kahan；若真是脏读，Kahan 在脏数据上算得再准也白费。
- **战略性放弃最高收益**：tc2/5/8/
- gpt-6-luna: REJECT - `norm_sq <= 1e-12f` 时方案直接跳过归一化，也没有重建/替换列；病态列仍会输出零向量或非单位向量，违背目标。
- `volatile` 不保证编译器在 `-ffast-math` 下保留 Kahan 补偿所需的运算顺序，精度改进未经保证。

因此不宜按现方案执行；先补病态列兜底并验证实际编译结果。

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
- 每次改动前先备份到 `work/nightly/rounds/round-17-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。