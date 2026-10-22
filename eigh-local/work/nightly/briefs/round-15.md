# 夜间迭代任务书 · 第 15 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 纠偏与补强：n=15 的 pr=0.9336/0.9453（失配率 5.5%~6.6%）并非仅整列反号（单列反号在 n=15 下至少导致 1/15=6.67% 的全量元素显著失配，且草案仅对重正交列做符号对齐会导致列间约定割裂）。根本原因是 PostMGSAndNormalizeCols 的跳过阈值过宽，处于重根/簇状特征值边缘的列未触发重正交，叠加 dsteqr 迭代的旋转累积误差与符号翻转。具体修改（严格限制在核函数 PostMGSAndNormalizeCols 内，绝不触碰 n>128 规模守卫、workspace 切片与 UB 驻留模型）：1) 无条件执行两次 Classical Gram-Schmidt + Kahan 补偿（MGS2）：移除原有的正交度跳过阈值（如 max_dot < 1e-4f 的 continue 分支），对 j ∈ [0, n-1] 的所有列强制执行两遍投影减去：`for (int pass = 0; pass < 2; ++pass) { for (int k = 0; k < j; ++k) { dot = KahanDot(Q[:,k], Q[:,j]); Q[:,j] -= dot * Q[:,k]; } }`，内积与列更新的标量累加器 `sum, c` 必须声明为 `volatile float`（或插入编译器屏障 `__asm__ volatile("" : "+r"(c))`），严防毕昇编译器 `-O2/-O3` 下默认的 `-ffast-math` 优化掉 Kahan 补偿项；2) 精确重归一化：使用 Kahan 求和计算 `norm_sq`，乘以 `1.0f / sqrtf(norm_sq)` 归一化；3) 全列统一符号规范化（匹配 LAPACK/PyTorch CPU 约定）：在所有列（0 到 n-1）完成归一化后，对每列 j 顺序扫描 `i ∈ [0, n-1]`，寻找首个严格大于最大绝对值候选的元素 `if (fabsf(val) > max_abs + 1e-7f) { max_abs = fabsf(val); max_val = val; }`（加 1e-7f 容差防平台间浮点微扰导致近似相等元素的 argmax 跳变），若 `max_val < 0.0f`，则将该列所有元素原位乘以 `-1.0f`（禁止直接取 `-val` 以免 `0.0f` 变为 `-0.0f` 触发某些严苛二进制比对问题，可用 `val = (val == 0.0f) ? 0.0f : -val;`）。全程纯标量原位操作 `Q` 的 UB 缓冲区（利用 `SetFlag/WaitFlag<HardEvent::V_S>` 或 `PIPE_ALL` 确保读写同步），不新增任何 LocalTensor、不改 UB 分配与 DataCopyPad 逻辑。
- 目标文件: op_kernel/linalg_eigh.cpp（或包含 PostMGSAndNormalizeCols / Steqr 尾处理的 kernel 实现头文件/源文件）
- 预期: 通过无条件二遍 Kahan-MGS 彻底消除 n≤128 下 dsteqr 的正交性退化，并通过全列带容差 maxabs 符号锁定消除整列反号，使 n=15 两条用例及 n=64 的 pr 提升至 1.0，n=16/n=50 保持 1.0，完全不触碰 n>128 逻辑。
- 验收标准: 本地执行：`bash build.sh && python3 test_linalg_eigh.py --shapes 15,16,50,64`（若使用 check_sim.py 则运行 `python3 check_sim.py --n 15 16 50 64 --raw_compare`）；注意：本地测试脚本必须**关闭**测试端自带的符号对齐（直接用算子输出的 V 与 `torch.linalg.eigh` / `scipy.linalg.eigh` 的原生输出做 `np.isclose(V_out, V_golden, rtol=1e-3, atol=1e-3)` 逐元素比对），且额外校验正交残差 `np.max(np.abs(V_out.T @ V_out - np.eye(n))) < 1e-5` 及重构残差 `np.max(np.abs(A - V_out @ np.diag(W_out) @ V_out.T)) < 1e-4`。判据：n=15（含簇状/重根/随机对称测试集）、n=16、n=50 的原生 element-wise precision_ratio == 1.0，n=64 precision_ratio >= 0.99。
- 风险: 1) 毕昇编译器默认开启类似 fast-math 的浮点重排，若 Kahan 求和变量未加 `volatile` 修饰，补偿逻辑会被完全优化为空操作；2) 若对 `0.0f` 直接取负产生 `-0.0f`，在极端二进制比对下可能异常，需对零值做保护；3) 若平台 golden 的符号约定并非 LAPACK 标准（首最大绝对值元素为正），则全列符号规范化可能引起已通过的 n=16/50 反号，需通过单变量提交验证，一旦 n=16/50 的 pr 从 1.0 跌落，立即仅回滚符号翻转段、保留无条件二遍 Kahan-MGS。

## 审核约束（Gemini 4 审核者给出，必须遵守）
禁止在未分离簇状特征子空间的情况下对全体特征向量做无条件MGS正交投影（这会强制混合不同特征值对应的特征向量，破坏 $AV=V\Lambda$ 重构精度）;禁止引入全局硬编码的最大绝对值符号翻转逻辑（LAPACK/PyTorch Eigh并无此契约，必定破坏已全绿的 n=16/50 用例）;必须先排查 n>128 时 UB 守护直接 `return` 导致的全0输出，以及平台与本地测试集（如重根子空间旋转）的真实差异。   ← 审核裁决: REJECT / gemini REJECT: 方案对全体特征向量无条件执行MGS会跨不同特征值投影从而严重破坏特征方程 $AV=V\Lambda$，且臆造的“最大绝对值元素为正”符号约定与PyTorch/LAPACK底层实现不符，执行后会导致已通过的用例精度崩盘。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 方向与事实冲突：已破解“平台失配非本地算法缺陷，本地全绿但平台 tc4 1.99%”，方案却只做本地核函数调参并用本地逐元素验收，无法证明能修平台失配。
- 未覆盖主要丢分：tc2/8、tc5/11 因 n>128 被 return 全 0，方案明确不碰守卫，整体收益有限。
- 重根/簇状下符号锁定不足：特征向量子空间可任意旋转，按 maxabs 只翻 ±1 不能匹配 golden 逐元素；关闭符号对齐后 n=15 pr=1.0 很可能不可达。
- 实现细节有雷：max_abs 初始化/容差、零范数列未处理；volatile Kahan 可能严重抑制
- claude-haiku-5-5: UNKNOWN 
- glm-5.3-flash: UNKNOWN 
- gpt-6-luna: REJECT - **符号约定无保证**：最大绝对值元素为正并非 PyTorch/SciPy 的稳定约定；原生逐元素比较仍可能失配，且可能破坏 n=16/50 已通过结果。
- **无条件 MGS 有风险**：投影会改变不同特征值对应的特征向量，可能增加重构误差；不能据此保证 precision_ratio 提升。
- `volatile` 不保证阻止 fast-math 重排，Kahan 补偿仍可能失效。

不值得按方案整体执行；应先做隔离验证，不能承诺目标分数。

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
- 每次改动前先备份到 `work/nightly/rounds/round-15-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。