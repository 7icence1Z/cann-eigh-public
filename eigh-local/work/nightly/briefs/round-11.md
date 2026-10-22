# 夜间迭代任务书 · 第 11 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 在 `M1DBacktransform` 末尾（写入 GM 前，即 `Qout` 尚在 UB 的阶段）增加**带正交化兜底的条件列修正**：对 `n<=128` 的每个特征向量列 `j` (0 <= j < n)，用标量循环以 `double`（或受 `__attribute__((optimize("no-fast-math")))` 保护的 `float` Kahan 求和，若芯片不支持原生 fp64 标量则用 Kahan fp32）计算列范数平方 `s_j = Σ_{i=0}^{n-1} Q_ub[i*ldq + j]^2`（若存储为列主序则为 `Q_ub[j*ldq + i]`，严格匹配现有 `M1DBacktransform` 索引语义）。设置触发阈值：若 `|s_j - 1.0f| > 5e-5f`，判定该列发生数值退化（如 n=128 末列范数 1.066/1.399），执行两步修复：1) **局部修正 Gram-Schmidt**：仅对该异常列 `j`，遍历 `k < j`，计算点积 `dot = Σ_i Q_ub(i,k)*Q_ub(i,j)`，若 `|dot| > 1e-5f` 则更新 `Q_ub(i,j) -= dot * Q_ub(i,k)`；2) **重算范数并归一化**：重新计算 `s_j = Σ_i Q_ub(i,j)^2`，若 `s_j > 1e-30f`，令 `inv_norm = 1.0f / sqrtf(s_j)`，整列更新 `Q_ub(i,j) *= inv_norm`。**关键实现陷阱防御**：1) 读写 `Q_ub` 前必须插入 `PipeBarrier<PIPE_ALL>()`，防止前序 Vector 指令（如 `Muls`/`Axpy`）未写回 UB 即被 Scalar 单元读取导致 RAW 冒险；标量修改完成后、执行 `DataCopy`/`DataCopyPad` 搬出到 GM 前，再次插入 `PipeBarrier<PIPE_ALL>()`；2) 严禁对 `|s_j - 1.0f| <= 5e-5f` 的正常列做任何写操作，确保已满分 case 比特级不变；3) 零额外 UB 分配（全用 Scalar 寄存器局部变量 `float s_j, dot, inv_norm`），完全不触碰 `n>128` 规模守卫、不改 workspace 切片布局与大小（维持 `align_up(8*(6*n*n+12*n+104),128)`）、不改 A/Q 的 UB 驻留模型。
- 目标文件: op_kernel/linalg_eigh.cpp（或包含 `KernelLinalgEigh::M1DBacktransform` 与 `KernelLinalgEigh::Process` 的核心 kernel 头文件/源文件），具体位于 `M1DBacktransform` 函数内回代循环结束之后、结果从 `Q_ub` 搬出至 `Q_gm` 之前。
- 预期: 彻底消除 n=128 末列范数 1.066/1.399 异常及伴随的微弱正交性丢失；将 n=15/50/64/128 等因单列或末列未归一化/失正交导致的 pr=0.9336、0.9801、0.9453、0.9804 全部推向 1.0。对正常列（|s_j-1|<=5e-5）零触碰，已有 1.0 用例零回退；n>128 保持原样 return。
- 验收标准: 执行本地编译与全量小规模回归命令：`bash build.sh && python3 test_linalg_eigh.py --n_list 15,16,50,64,96,128 --batch_list 1,16,30 && python3 test_linalg_eigh.py --n_list 200 --batch_list 1`。通过判据：1) n=128 (batch=1,16) 所有特征向量列范数满足 `max_j | ||Q(:,j)||_2 - 1 | < 1e-6`，1.066/1.399 现象彻底消失；2) 正交性误差 `max_{i!=j} |(Q^T Q)_{ij}| < 1e-5` 且重建误差达标，pr 均达到 1.0；3) n=15,16,50(batch=30),64,96 全部 pr=1.0（其中 n=50 batch=30 保持 0/75000 错误）；4) n=200 安全走守卫 return，无 AICore Trap 或 GM 越界报错。
- 风险: 1) Vector 与 Scalar 混用若漏加 `PipeBarrier<PIPE_ALL>()` 会读到旧 UB 数据导致修成乱码；2) 编译器 `-ffast-math` 可能将 `1.0f / sqrtf(s_j)` 优化为低精度 `rsqrt` 近似（约 1e-3 误差），必须用 `(float)(1.0 / sqrt((double)s_j))` 或牛顿迭代一步 `inv = inv * (1.5f - 0.5f * s_j * inv * inv)` 保证 IEEE754 单精度尾数精度；3) 若异常列特征值存在极近重根且前序三对角 QR 向量本身已线性相关，单次 GS 后 `s_j` 可能趋近 0，需由 `s_j > 1e-30f` 守卫防止 NaN。

## 审核约束（Gemini 4 审核者给出，必须遵守）
触发阈值必须收紧至 `|s_j - 1.0f| > 1e-6f` 且点积修正阈值收紧至 `|dot| > 1e-6f` 以自洽于验收标准; 标量读写 `LocalTensor<float> Q` 前后必须显式调用 `PipeBarrier<PIPE_ALL>()` 或 `SetFlag/WaitFlag<HardEvent::V_S, S_MTE3>` 严格隔离 Vector/Scalar/MTE3 流水线; 严禁修改 host 侧 `perCore = 2 * (6 * nn + 12 * n + 128) * sizeof(float)` 及 kernel 侧 `wsSlots`（方案描述中的 `+104` 与现有代码 `+128` 冲突，必须保持 `+128` 不变）   ← 审核裁决: REJECT / gemini REJECT: 方案存在致命逻辑矛盾：触发修复阈值为 `|s_j-1|>5e-5` 无法满足自身 `<1e-6` 的验收判据，且列范数 1.066/1.399 说明特征向量计算已发生算法/内存错位（方向被毁），事后强行 Gram-Schmidt 只会造出满足正交但破坏特征方程 $Aq=\lambda q$ 的假向量，无法通过重建误差测试。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **致命矛盾**：触发阈值 `|s_j-1|>5e-5`，但验收要求 `max|‖Q(:,j)‖-1|<1e-6`。平方偏差 5e-5 约对应范数偏差 2.5e-5，大量“正常列”会被保留，验收必挂。
- **正交性不保证**：仅修范数异常列且只对 `k<j` 做 GS；若异常列非末列，`k>j` 后列会与新列失去正交。范数正常但非正交的列完全漏修。
- **未解决主要失分**：`n>128` 仍直接 return，已知 `n200/n256` 全 0 分项无改善，总分收益有限。
- 标量 O(n³) 逐列读写 UB 也有性能/冒险风险。

当前方案
- claude-haiku-5-5: REJECT **缺陷：**

1. **验收与前提矛盾。** 已破解事实写明本地全绿、平台失配（tc4 1.99%），而方案的 1.066/1.399 列范数是平台症状。本地无法复现该现象，验收项 1、2 无法区分修复前后，只能靠消耗提交次数验证。
2. **阈值不自洽。** 触发阈值为 `5e-5`，验收要求 `<1e-6`。`1e-6 ~ 5e-5` 区间的列既不触发修复，又不满足验收，按设计就会失败。
3. **掩盖根因。** 列范数 1.4 说明向量本身数值错误，GS 正交化加重归一化只能让范数回到 1，无法修正特征方向错误，重建误差大概率仍然超标。这是症状
- glm-5.3-flash: PASS **缺陷**

- **阈值自相矛盾**：触发用 |s_j−1|>5e-5，验收却要求全列范数 <1e-6，落点在 (1e-6, 5e-5) 的列不修必挂判据 1；GS 中 |dot|>1e-5 才修正、正交验收恰为 1e-5，属卡线设计，小相关泄漏直接漏网。
- **病因假设未证实**：范数 1.066/1.399 只证明“未归一”，不排除末列方向已污染（漏旋转/索引错位），此时 GS 只改模长，“四条 pr 全部推向 1.0”是过度承诺；且近重根时残差 s_j~1e-14 能通过 1e-30 守卫，归一化后得到纯噪声列，正交判据反而被击穿。
- **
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
- 每次改动前先备份到 `work/nightly/rounds/round-11-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。