# 夜间迭代任务书 · 第 6 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 唯一方向：把 Process 中 n>128 的 UB 守护 return 改为 GM 大 n 路径的预算上界，并同步 host workspace/tiling，让 n=200/256 进入现有 A2 GM 后端；不改 Jacobi/旋转/deflation 数值逻辑。具体：在 KernelLinalgEigh<DT_A>::Process 的容量保护段，将当前 `(2*n*n*4+n*4+m1Floats*4)>EIGH_UB_USABLE` 全局 return 拆成：n<=50 仍用 UB 公式；50<n<=256 用 GM 公式；n>256 直接 return。GM 单矩阵段字节 S(n)=align64(4*(12n^2+24n+208))=align64(48n^2+96n+832)。每核切片 perCore(n,batch)=max(1,ceil(batch/blkNum))*S(n)，总 workspace=blkNum*perCore(n,batch)+64B 冗余。host tiling 用同一公式写 workspaceSize 并传入 kernel；kernel 用 tilingData.workspaceSize 校验，并用 blkIdx*perCore 偏移访问私有切片。51..128 保持原 GM 分支、原数值顺序和原布局不变，只新增 n>128 的放行与上界。
- 目标文件: linalg_eigh.cpp（含 KernelLinalgEigh<DT_A>::Process 与 linalg_eigh kernel 入口的主实现文件；若工程文件名不同，指该文件）
- 预期: tc2/tc8/tc5/tc11 从被 n>128 保护跳过变为可计算，预计达到 pr=1.0；其余 tc 不变。平台均分预计提升约 4/12=33.3 个百分点（若其余不变，按平台加权为准），剩余 n=64/n=50 的 0.9336/0.9453/0.9801/0.9804 留后续轮次。
- 验收标准: 本地可机器验收：1) 用现有本地 harness 跑 `python3 tools/run_eigh_local.py --n 200 --batch 2 --seed 0 --repeat 10 --assert-pr 1.0` 和 `python3 tools/run_eigh_local.py --n 256 --batch 4 --seed 0 --repeat 10 --assert-pr 1.0`；判据：10/10 repeat 的 precision_ratio==1.0，且 max ||A V - V diag(w)||_F/||A||_F < 1e-5、max ||V^T V-I||_F < 1e-5，无 NaN/Inf。2) 回归：`python3 tools/run_eigh_local.py --n 64 --batch 1 --seed 0 --repeat 10 --baseline old_gm_n64.json --assert-bitwise`；判据：n=64 输出与旧 GM 路径逐位一致；若真机浮点不可逐位，则 pr 与残差不低于 baseline。3) 预算：`python3 tools/check_workspace.py --n 256 --batch 4 --blk 48` 输出 total<=平台上限（本方案取 192MB），且 `--n 512` 必须被 n>256 return 拒绝而不是分配 606MB。注意：本地通过不等于平台通过；平台还需真机 AIV/AIC 调度、GM 对齐、workspace 实际容量和随机种子验证。
- 风险: 主要风险：GM 每核切片偏移/对齐与 host tiling 不一致会跨核写坏；n=200/256 的 GM 访问延迟和 UB 中转可能暴露未预料同步/越界；若 blkNum 与 batch 实际映射不是 ceil(batch/blkNum)，perCore 公式需按真实调度修正；上界 256 可能漏掉隐藏更大 n，但先保证已知 tc 且不 OOM；本地 n=256 通过不代表平台通过。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 致命缺陷：n>256 拒绝在 kernel Process 太晚；若 host tiling 仍按同一公式写 workspaceSize，n=512 会先申请约 606MB 才 return，OOM 约束没真正防住。应在 host/tiling 入口先拒。
- perCore=ceil(batch/blkNum) 是未验证假设。batch=2/4 << 48 时会按 48 核各一份整矩阵切片申请；若现有 A2 GM 后端实际是核间协作分块，`blkIdx*perCore` 偏移会错，跨核写坏。方案风险项也承认此点。
- 仅改容量守护就放行 n>128
- claude-haiku-5-5: REJECT **缺陷（要点）**

1. **验收与已知失效模式脱节。** 事实显示"本地全绿但平台 tc4 仅 1.99%"，而方案的验收全部是本地 harness（`--assert-pr 1.0`、残差 <1e-5）。本地通过无法证明平台 pr=1.0，"预计 +33.3 分"没有依据。
2. **GM 公式未经核实。** `S(n)=align64(4*(12n²+24n+208))` 是凭空给出的，没有对照现有 50<n≤128 GM 分支的实际分配。公式偏小会跨核写坏，而这正是方案自己列为主要风险的问题。
3. **workspace 按 blkNum 
- glm-5.3-flash: PASS **缺陷：**

1. **192MB 平台上限是拍脑袋假设**：约束中只说“当前仅 50<n≤128 申请”，并未给出平台 GM workspace 真实容量。n=256 总量≈48×3.17MB≈152MB，若实际上限低于此（如 128MB），方案直接失效甚至崩溃。应先从平台/现有申请逻辑确认真实上限再定 256 这条线。

2. **perCore 调度公式未经核实就写死**：`ceil(batch/blkNum)` 假设每核按连续整块分矩阵。若 A2 后端对大 n 在矩阵内做多核切分（大 n 常见做法），私有的 blkIdx*perCore 偏移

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
- 每次改动前先备份到 `work/nightly/rounds/round-6-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。