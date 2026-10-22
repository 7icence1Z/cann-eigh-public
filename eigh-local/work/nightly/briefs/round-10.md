# 夜间迭代任务书 · 第 10 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 唯一改动：在 KernelLinalgEigh<DT_A>::Process() 的尺寸保护段，将显式 n>128 return 改为 n>512 return（上界按 workspace 预算可调），并拆分 UB 容量检查：n<=50 走原 UB 检查；50<n<=128 保持原 GM 路径与检查不变；n>128 跳过 2n² UB 检查，只检查固定小 UB 需求后走 GM 路径。同步在 host tiling 中计算并分配 workspace：每核切片字节数 per_core = align_up(48*n*n + 96*n + 832, 512)，总 workspace = min(batch, blockDim) * per_core；将总大小写入 tilingData.workspaceSize 并由运行时分配。
- 目标文件: linalg_eigh.cpp（KernelLinalgEigh<DT_A>::Process()）与 linalg_eigh_tiling.cpp（host tiling workspace 计算）
- 预期: 这 4 个 tc 从 pr=0 变为 pr=1.0；均分从 73.32% 提升至 100%（假设其余 tc 不变）。
- 验收标准: 本地命令：`python3 tools/run_eigh_local.py --n 256 --batch 4 --check-pr` 和 `python3 tools/run_eigh_local.py --n 200 --batch 2 --check-pr`。判据：退出码 0，所有 case precision_ratio == 1.0，无 OOM/越界日志。回归：`python3 tools/run_eigh_local.py --n 64 --batch 1 --check-pr` 与 `--n 128 --batch 16 --check-pr` 仍须 pr=1.0。本地通过不等于平台通过，必须真机复测 tc2/8/5/11。
- 风险: n>512 仍受保护；129..512 区间可能因 GM workspace 不足、TfCtx 初始化或对齐问题失败；需确保 51..128 原路径完全不变，避免回归。

## 审核约束（Gemini 4 审核者给出，必须遵守）
1. 在 kernel `Process()` 中，当 `n > 128` 时必须移除或降维 `pipe.InitBuffer(tA, n*n*4)` 与 `pipe.InitBuffer(tQ, n*n*4)` 的全矩阵 UB 分配，改为将 A/Q 驻留 GM workspace；2. 同步将 `iFloats = (n <= 128) ? (6 * (n + 8)) : 8` 的上界扩展至 `n <= 512`（或移入 GM），防止 `n > 128` 时 dstedc 整型工作区越界；3. 在 host tiling 计算 `currentWorkspace[0]` 时，必须用 `num_cores_aiv`（而非 `blockDim`）控制并发核数并增加总字节数硬上限校验（如 <= 256MB），超限则将 `needGmWs` 置 false 并在 kernel 侧同步守护 return。   ← 审核裁决: REJECT / gemini REJECT: 方案存在致命的 UB 硬件越界缺陷：kernel 侧 `pipe.InitBuffer(tA/tQ, n*n*sizeof(float))` 仍在无条件申请 `2n²*4` 字节的 UB（n=256 时达 512KB，远超 188KB 物理上限），仅跳过 `2n²` 的前置 if 检查会导致 `InitBuffer` 直接崩溃或硬件越界，且 `iFloats` 在 `n>128` 时被硬编码截断为 8 会导致分治算法内存踩踏。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **OOM 风险未闭环**：改 `n>512` 保护，但 n=512、batch≥48 时总 workspace≈48×12.63MB≈606MB，按约束必 OOM；129..512 大 batch 也会踩雷。缺少按总 GM 预算反算 `n_max/batch` 或失败回退。
- **跳过 UB 检查≠支持大 n**：只移除 `2n²` 检查并走 GM 路径，未证明后续 kernel 不存在按 n 的 UB 偏移/缓存；可能越界或结果错误。
- **验收覆盖不足**：只测 n=256/b4、n=200/b2 和 n=64/128，未覆盖 n=129/
- claude-haiku-5-5: REJECT **缺陷**

1. **workspace 公式无依据**：`48*n*n` 的系数没有从算法实际缓冲区推导出来。若内核实际用量不同，要么 OOM，要么越界。方案也没说明内核如何按核索引切片，`min(batch, blockDim)` 与内核的核/批映射是否一致也未核实。
2. **上界 512 与自身预算冲突**：n=512 时 per_core≈12.6MB，48 核合计约 606MB，方案自己承认会 OOM，却仍把 512 写成上界，只用"可调"带过。
3. **UB 检查拆分缺依据**：跳过 2n² 检查、只查"固定小 UB 需求"，但 n=
- glm-5.3-flash: PASS **具体缺陷**

1. **workspace 无总额封顶**：公式 `min(batch,48)×per_core` 在 n→512、batch≥48 时达 606MB，必然 OOM。方案只说“上限可调”，未落地裁剪逻辑——应在 host tiling 加总预算上限，超限时回退旧 n>128 保护，而非放行后 OOM。
2. **min(batch,48) 隐含“每矩阵单核”假设**：若 129..512 区间实际由多核切片协作单矩阵，则分配不足导致 GM 越界。需先核实该区间内核的真实核占用模型，再定公式。
3. **“固定小 UB 需求”未量化*
- gpt-6-luna: UNKNOWN 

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
- 每次改动前先备份到 `work/nightly/rounds/round-10-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。