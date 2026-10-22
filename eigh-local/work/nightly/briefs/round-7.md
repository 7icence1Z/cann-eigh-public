# 夜间迭代任务书 · 第 7 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 唯一改动方向：在 KernelLinalgEigh<DT_A>::Process() 中把 n>128 的显式/UB 守护改成大 n GM 分档：n<=128 完全走旧 UB 路径；128<n<=256 且 batch*perMatrixGmBytes(n)<=workspaceCapacity 时，启用现有 TfCtx.gm 后端，并让 A/Q 输出也走 GM 私有切片，UB 只保留 O(n) 临时；n>256 或超预算立即 return。新上界保护：if (n>256 || tilingData.largeN==0) return。workspace 量化：perMatrixGmBytes(n)=align_up(56*n*n+100*n+2224,512) 字节（48n*n+96n+832 为 TfCtx 段，8n*n+4n+1392 为 A/Q/w/标量），perCoreSliceBytes(n,batch)=ceil(batch/blkNum)*perMatrixGmBytes(n)，totalWorkspace=blkNum*perCoreSliceBytes=batch*perMatrixGmBytes(n)。host 同步：在 linalg_eigh_tiling.cpp 的 CalcTiling/GetWorkspaceSize 按此设置 workspaceSize 与 LinalgEighTilingData.workspacePerCore，并给 n>128 置 largeN=1；若超容量则 largeN=0 让 kernel return。51..128 回归：n<=128 分支不初始化 GM、不改 M1DBacktransform 调用点，保留旧 Qout UB 与旧数值顺序。
- 目标文件: kernel/linalg_eigh.cpp: KernelLinalgEigh<DT_A>::Process() 的 UB 守护、TfCtx 初始化、M1DBacktransform 调用点；host linalg_eigh_tiling.cpp: CalcTiling/GetWorkspaceSize 与 LinalgEighTilingData 增加 workspacePerCore/largeN 字段
- 预期: tc2/tc8/tc5/tc11 从 pr=0 变为 pr=1.0；tc0/3/6/9 不变；tc1/tc7 n=64 走 n<=128 旧路径保持现有 0.9336/0.9453 不退化。均分预计提升约 26 到 33 个百分点，具体看平台权重。
- 验收标准: 本地可执行：cmake --build build --target linalg_eigh_test -j && ./build/linalg_eigh_test --cases tc0,tc1,tc2,tc3,tc4,tc5,tc6,tc7,tc8,tc9,tc10,tc11 --json。判据：1) tc2/tc8/tc5/tc11 的 precision_ratio==1.0 且 max_residual<1e-5；2) tc1/tc7 与旧 baseline 逐位相同 max_abs_diff==0，或 precision_ratio 不低于当前值；3) tc0/tc3/tc6/tc9 precision_ratio==1.0；4) 日志无 EIGHPROBE return、无 workspace 越界，workspace_used<=workspace_allocated。本地通过不等于平台通过，平台仍需 cannjudge 12/12 确认。
- 风险: host tiling 未同步 workspace 公式会 GM 越界/OOM；n=200/256 的 A/Q 若仍留 UB 会越界；大 n GM 性能下降；AIC/AIV 仿真双写需保留 GetSubBlockNum 判据；数值上可能暴露新的整列损坏，需下一轮修。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **致命缺陷：workspace 公式错误。** `totalWorkspace = blkNum*ceil(batch/blkNum)*perMatrix`，当 batch=4、blkNum=48 时等于 `48*perMatrix`，不是方案写的 `batch*perMatrix`。n=256 时 perMatrix≈3.70MB，实际约需 177.5MB，而方案按 14.8MB 判超预算，容量守护失效，会导致 GM 越界/OOM。
- host workspaceSize 与 kernel `largeN` 判断会基于错误总量，tc2/8 可能
- claude-haiku-5-5: REJECT **缺陷**

1. **workspace 公式自相矛盾（致命）**：方案写 `totalWorkspace = blkNum × ceil(batch/blkNum) × perMatrix = batch × perMatrix`，这只在 batch 能被 48 整除时成立。tc2/tc8 为 batch=4、n=256，按每核切片实际分配为 48 × 3.67MB ≈ 176MB，而容量判据用的是 4 × 3.67MB ≈ 14.7MB。判据通过、实际分配超出容量，正是方案自己列为风险的越界/OOM。
2. **UB 可行性未验证**：n=256
- glm-5.3-flash: PASS **缺陷：**

1) **51..128 路径自相矛盾**：现状 50<n≤128 已申请 GM workspace（tc1/tc7 n=64 在内），方案却令 n≤128“不初始化 GM、Qout 走旧 UB”，这会改变现有代码路径，与“tc1/tc7 逐位相同”判据直接冲突；该区间 host workspace 去留也未交代。
2) **workspace 总量公式错误**：blkNum×ceil(batch/blkNum)×perMatrix ≠ batch×perMatrix（batch=4、48 核时相差 12 倍，约 169MB vs 14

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
- 每次改动前先备份到 `work/nightly/rounds/round-7-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。