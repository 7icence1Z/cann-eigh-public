# 夜间迭代任务书 · 第 5 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 唯一方向：启用 n=129..256 的 GM workspace 路径，替换 n>128 return 为按 GM 预算的上界保护。具体改 KernelLinalgEigh<DT_A>::Process()：将 `if (n > 128) return;` 改为 `if (n > 256) return;`；将现有 UB 预算检查改为仅 n<=50 执行；n>50 改查 GM 预算 `batch * SliceBytes(n) > WS_BUDGET` 才 return。每核切片字节数 f(n,batch)=align_up((12*n*n+24*n+208 + 2*n*n + n + 348)*4, 512)+4096（保守含 TfCtx 数值段、tA/tQ、tw/tI、对齐余量；核数=batch，每核一个矩阵），总 workspace=batch*f(n,batch)+64KB。WS_BUDGET 建议 64MiB。host/linalg_eigh_tiling.cpp 的 workspace size 计算同步改为同一 f/总公式，并把 gmSliceFloats 写入 tiling。保留 n<=128 原路径：n<=50 仍 UB，51..128 仍走原 GM 分支与相同段布局。
- 目标文件: kernel/linalg_eigh.cpp（Process 大 n 保护与 UB guard）+ host/linalg_eigh_tiling.cpp（workspace size/tiling 字段）
- 预期: tc2/8/tc5/11 不再被 n>128 保护跳过，进入 GM 路径；若 GM 后端数值正确，四个 0 分 pr 升到 1.0，其余 51..128 用例保持原分不变。
- 验收标准: 本地命令：`python3 tests/run_eigh_local.py --cases n200_b2 n256_b4 n64_b1 n128_b16 --check pr --tol 1e-5 --baseline golden_n64.json`（或工程内等价 runner）。判据：n=200/b2、n=256/b4 的 precision_ratio==1.0，且 ||V^T V-I||_F<1e-5、||A V - V diag(w)||_F<1e-5；n=64/b1、n=128/b16 的 pr 不低于改动前，n=64 输出与 baseline bitwise 一致。边界判据：n=257 或 batch*SliceBytes(n)>WS_BUDGET 时 kernel 必须 return，host 拒绝分配。注意本地通过不等于平台通过，平台还需真机 GM 对齐/workspace 实际容量验证。
- 风险: GM 后端在 n>128 首次启用，可能有 slice 偏移/对齐或 TfCtx gm 越界；host workspace 公式不同步会直接越界；WS_BUDGET 过大时 n=512/batch48 仍可能 OOM。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 仅改 `n>128` 保护与预算检查，未证明原 GM 分支能安全处理 n>128；若其切片布局、循环上界、tiling 解析仍按 n≤128 硬编码，n=200/256 会越界或读错。
- “核数=batch”与 48 核 AIV 调度矛盾：batch=4 时只启 4 核，其余核若按原 block_idx 访问可能越界或空转，且 tiling 核数字段未同步。
- UB guard 改为仅 n≤50 执行，51..128 跳过；若这些路径仍占 UB 临时缓冲，可能 UB 越界。
- 验收未覆盖 129..199、201..255 边界，无法证明 GM
- claude-haiku-5-5: REJECT **缺陷**

1. **workspace 公式未经代码核实。** `12n²+24n+208` 与 `2n²+n+348` 是方案凭印象给出的"保守"常数，没有从 TfCtx 与 tA/tQ/tw/tI 的实际分配推导。公式偏小会直接越界，偏大则浪费 GM。方案没有要求逐项对账。

2. **容差可能不可达。** n=256 时 fp32 的正交性误差量级约为 n·eps ≈ 256×6e-8 ≈ 1.5e-5，超过判据 1e-5。即使 GM 路径数值完全正确，`||V^TV−I||<1e-5` 也可能判失败，导致误判为实现缺陷。

3. **bat
- glm-5.3-flash: PASS **缺陷：**

1. **核心假设未验证**：方案押注“若 GM 后端数值正确”——但 GM 路径从未在 n>128 跑过，slice 偏移/tw·tI 段大小可能随 n 缩放不一致（公式 12n² 是 51..128 路径的经验值，n=256 时 TfCtx/password 段是否线性增长未证明）。若段公式错，workspace 越界，四个用例照样 0 分甚至挂死。
2. **验收判据自相矛盾**：本地 `--baseline golden_n64.json` 只能验证算法正确性，无法验证平台 GM 对齐与真机 workspace 容量——而“已破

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
- 每次改动前先备份到 `work/nightly/rounds/round-5-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。