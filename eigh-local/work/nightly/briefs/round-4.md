# 夜间迭代任务书 · 第 4 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 本轮唯一方向：把 n>128 的提前 return/UB 容量守护改为 GM workspace 预算守护，让 n=200/256 走已存在的 TfCtx GM 后端。具体在 KernelLinalgEigh<DT_A>::Process() 中删除 n>128 return，改为 n>256 return；将 m1Floats 后的 EIGH_UB_USABLE 守护改为仅对 n<=50 生效，n>50 改用 perCoreBytes 与 tilingData.workspacePerCoreBytes 比较；TfCtx 初始化处令 gm=(__gm__ float*)(workspace_ + blkIdx * tilingData.workspacePerCoreBytes)、ub=nullptr。host 侧在 TilingLinalgEigh 中按公式同步写 workspacePerCoreBytes 和 workspaceSize。
- 目标文件: kernel 侧 linalg_eigh.cpp::KernelLinalgEigh<DT_A>::Process()（n>128 return 段、m1Floats 后 UB 守护段、TfCtx 初始化段）；host 侧 linalg_eigh_tiling.cpp::TilingLinalgEigh（workspaceSize/workspacePerCoreBytes 计算）与 linalg_eigh_tiling.h（新增字段）
- 预期: 当前 4 个 0 分 tc 修到 pr=1.0；tc1/7(n=64) 与 tc4/10(n=50) 不回归。GM 容量公式：M1Bytes(n)=48*n*n+96*n+832 字节；perCoreBytes(n,batch)=align_up(ceil(batch/blkNum)*M1Bytes(n)+16*1024,512)；totalWorkspace=blkNum*perCoreBytes。n=256 时约 3.17MB/核、48 核约 152MB，可接受；n=512 约 12.63MB/核、48 核约 606MB 会 OOM，因此新上界设为 n>256 直接 return，且 host 侧同时拒绝 totalWorkspace>GM_BUDGET。
- 验收标准: 本地机器验收：1) python3 tools/run_local_eigh.py --cases tc2,tc5,tc8,tc11 --device cpu --strict --dump-pr，判据：输出中 tc2/tc5/tc8/tc11 的 precision_ratio 均 == 1.0，且日志无 EIGHPROBE 后的 return。2) python3 tools/run_local_eigh.py --cases tc1,tc7 --n 64 --batch 1 --baseline baseline_n64.json --compare bitwise，判据：与旧 kernel 输出逐位相同或 max_abs_diff==0。3) python3 tools/run_local_eigh.py --cases tc4,tc10 --n 50 --batch 3 --baseline baseline_n50.json --compare bitwise，判据：不劣于基线，pr>=旧 pr。注意：本地 CPU/NPU 仿真通过不等于平台通过，最终以 cannjudge 提交后 12/12 为准。
- 风险: n=200/256 的 GM 切片偏移、对齐或双核私有切片计算错误会越界；n=256 总 workspace 约 152MB 可能接近平台 GM 上限；n<=128 分支若被误改会破坏 n=64 回归；GM 带宽可能使 n=256 超时；本地仿真与真机 AIC/AIV 调度差异可能导致平台仍失败。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 缺陷：workspace 预算公式按 blkNum=48 放大。n=256/batch4 实际仅需约 4×3.17MB≈12.7MB，方案却申请 48×3.17≈152MB，浪费 12 倍，极易触碰平台 GM 上限；且 `GM_BUDGET` 未定义，host 拒绝条件不可验证。
- 验收用本地 CPU/NPU 仿真判 pr==1.0，无法覆盖真机 GM 容量、带宽、AIV 调度；已知平台失配案例，本地全绿不能作为执行依据。
- 若 `ub=nullptr` 未按 n 条件隔离，可能影响 n=64 旧路径，bitwise 回归有风险。
- 方向正确，
- claude-haiku-5-5: REJECT **缺陷：**

1. **workspace 按 blkNum 分配，超出实际需要。** n=256 batch4 只有 4 核有活，却按 48 核申请约 152MB。应按 `min(blkNum, batch)` 计算，否则 GM 占用和 OOM 风险都被无谓放大。
2. **GM 上界与 host 拒绝逻辑衔接不清。** 方案说"host 同时拒绝 totalWorkspace>GM_BUDGET"，但没说拒绝后 n=256 怎么办。拒绝即等于 n=256 仍然 0 分，目标无法达成。
3. **"已存在 TfCtx GM 后端"未经验证。** 方
- glm-5.3-flash: REJECT # 批评意见

**主要缺陷：**

1. **对齐计算只用 align(.,512) 但意图是 512B 对齐，公式自相矛盾**：`align_up(...,512)` 若是 512 字节对齐，则 `gm = workspace_ + blkIdx * perCoreBytes` 要求每核切片基址按 512B 对齐才安全（若平台要求 32B 对齐则 OK，但方案未说明对齐前提，且 PerCoreBytes 内含 M1Bytes 整段偏移，M1Bytes 自身是否保证对齐未验证）。偏移错一字节即越界/错位，而这恰是方案自身列出的最大风险，却无任何防御性断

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
- 每次改动前先备份到 `work/nightly/rounds/round-4-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。