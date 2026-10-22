# 夜间迭代任务书 · 第 8 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 修改 op_kernel/linalg_eigh.cpp 中 KernelLinalgEigh<DT_A>::Process() 的规模保护：删除硬编码 `if (n > 128) return;`，替换为 `if (n > nMaxGm) return;`，其中 nMaxGm=256（或由 host tiling 按 GM 预算传入）。同时修正 UB 容量检查：仅当 n<=50 时执行原 UB 公式，n>50 时跳过 2n² UB 检查，直接进入 GM 后端。同步修改 op_host/linalg_eigh_tiling.cpp 的 GetWorkspaceSize/Tiling：每核切片字节数 = 48*n*n + 96*n + 832（TwoFloat 槽数 6n²+12n+104 × 8B），总 workspace = batch * 每核切片 + 256B 对齐；设置 nMaxGm 使总 workspace 不超过平台 GM 上限。
- 目标文件: op_kernel/linalg_eigh.cpp: KernelLinalgEigh<DT_A>::Process()；op_host/linalg_eigh_tiling.cpp: GetWorkspaceSize/Tiling
- 预期: n=256/200 不再被 return 跳过，进入 GM 路径；tc2/8/tc5/11 从 0 分恢复到可运行并预期 pr=1.0；n<=128 路径不变，tc1/7 (n=64) 保持 pr=1.0。
- 验收标准: 本地运行 `python3 tools/local_eigh_regress.py --cases 200x2,256x4,64x1,128x16`（或等价 CPU 仿真脚本）。判据：1) 日志中 n=200/256 无 'return' 且无 UB/GM 越界；2) 与 numpy 参考的 precision_ratio 均为 1.0；3) n=64/128 输出与修改前逐位一致（bitwise diff=0）。注意：本地通过不等于平台通过，平台需真机验证。
- 风险: GM workspace 容量公式与 host tiling 不同步会导致越界/OOM；n=64/128 可能因 UB 检查条件变化而改变；nMaxGm=256 若平台 GM 上限更小会失败；CPU 仿真 AIC 排除逻辑可能需同步调整。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT 缺陷：
1. workspace 公式未乘 48 AIV 核/分片。n=256 每切片≈3.17MB，batch4 若每核独立为 48×4×3.17≈608MB，与约束中 n=512 的 48×12.6MB OOM 同类，tc2/8 很可能仍 OOM/越界。
2. `n>50` 直接跳过 UB 检查并转 GM，但未证明 GM 后端不需 UB 中转；n=64/128 原路径可能变化，与“bitwise diff=0”验收冲突。
3. `nMaxGm=256` 只按 n 限制，未按 `batch*n²` 动态预算，大 batch 仍会超 GM。
4. 本地 
- claude-haiku-5-5: REJECT **缺陷**
- **workspace 公式语义有歧义**：写的是 `batch * 每核切片`，但每核切片应按核数（48）而非 batch 分配。按 n=256、batch=4 计算，48 核时约 606MB，n=512 同样会 OOM。方案只写"nMaxGm=256 或由 host 传入"，没有给出 GM 预算的具体计算。
- **GM 后端对 n>128 的可行性未说明**：2n² 在 n=256 时约 1MB，远超 188KB UB。方案只删除了 return，没有描述 n>128 时的分块、同步或 Jacobi/Householder 流程，
- glm-5.3-flash: UNKNOWN 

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
- 每次改动前先备份到 `work/nightly/rounds/round-8-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。