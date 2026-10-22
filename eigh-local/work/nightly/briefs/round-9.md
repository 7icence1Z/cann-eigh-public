# 夜间迭代任务书 · 第 9 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 唯一改动：在 KernelLinalgEigh<DT_A>::Process() 中把 n>128 的提前 return 扩展为 n<=256 的 GM 路径。具体：新增 GM-A/Q 分支，使 n>128 且 n<=256 时 A、Q 以及原 TfCtx 数值段全部驻 workspace 私有切片，不再申请 2*n*n 的 UB；保留 n<=128 原分支逐位不变。守卫改为 if (n>256 || batch*sliceBytes(n)>EIGH_GM_BUDGET) return;。每核切片量化：sliceBytes(n)=alignUp(4*(14*n*n+25*n+272),512)；perCoreBytes(n,batch)=sliceBytes(n)*ceil(batch/blkNum)；总 workspace=batch*sliceBytes(n)（当 blkNum>=batch）。host tiling 同步：在 LinalgEighTilingData 计算中按同一公式写 workspaceSize=batch*sliceBytes(n)+1MB，设置 blockDim=min(batch,48)，若超 EIGH_GM_BUDGET 则 tiling 失败或置无效 n 让 kernel return。
- 目标文件: kernel 实现文件（含 KernelLinalgEigh<DT_A>::Process 的 n>128 保护段、n>50 GM 分支和 UB 守护，如 linalg_eigh_kernel.cpp）；同步 tiling 文件（LinalgEighTilingData 计算，如 linalg_eigh_tiling.cpp/h）
- 预期: 解除这 4 个 n>128 被 return 的 testcase，使 tc2/tc8(n=256,b=4) 和 tc5/tc11(n=200,b=2) 进入 GM 路径；预期 pr 从 0 提升到 1.0。其余 8 个 tc 不改动，尤其 tc1/tc7(n=64) 保持原 GM/UB 路径。tc4/tc10 的 n=50 平台失配不在本轮方向内。
- 验收标准: 本地可执行：编译后用现有本地 runner 跑 python3 tools/run_eigh_local.py --case n200_b2 --case n256_b4 --case n64_b1 --case n128_b16 --case n512_guard --device sim --baseline baseline/ --check-bitwise（脚本名按工程实际等价替换）。判据：1) n200_b2 与 n256_b4 的 precision_ratio==1.0，日志无越界/OOM/非法地址，EIGHPROBE 显示未提前 return；2) n64_b1 与 n128_b16 的 pr 和修改前 baseline 逐位一致，差异=0；3) n512_guard 在 GM 分配前 return 或 tiling 报 workspace 超限，不得 OOM；4) 用 grep EIGHPROBE 确认 n200/n256 进入 GM 分支。本地通过不等于平台通过：真机 AIC/AIV 调度、workspace 实际上限和同步仍可能不同，必须回平台复测 tc2/tc5/tc8/tc11。
- 风险: 风险：n>128 的 GM-A/Q 与 TfCtx 段偏移/TwoFloat 索引可能按 n 放大后越界；平台 workspace 上限未知，n=256,b=4 总预算约 4*3.7MB=14.8MB，若按 48 核私有切片则约 177MB，可能超限；AIC/AIV 双执行或 subblock 竞争可能复现末列损坏；n=200/256 仍可能触发算法末列损坏；本地仿真不能替代真机验收。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 具体缺陷：host tiling 同步未限定 `n>128`，若全局按新公式写 `workspaceSize` 和 `blockDim`，会改变 n≤128（尤其 n64/n128）的 workspace/调度，违反“逐位不变”验收。
- `EIGH_GM_BUDGET` 未定义；kernel guard 与 host tiling 对 n>256 处理不同步，n512_guard 可能先分配 GM 再 return。
- 仅解除 return，未处理已知平台末列损坏/失配；预期 pr=1.0 与风险自承“n=200/256 仍可能末列损坏”矛盾。

- claude-haiku-5-5: REJECT **缺陷（要点）**

1. **预算数值自相矛盾。** 按公式 `blkNum>=batch` 时总 workspace = batch×sliceBytes，n=256、b=4 约 14.8MB。但风险项写"按 48 核私有切片约 177MB"，这与公式不一致。两种口径下的 workspace 上限和守卫判定都会不同，必须先统一。
2. **`EIGH_GM_BUDGET` 没有定义数值。** 守卫和 tiling 失败条件都依赖它，而平台 workspace 上限"未知"。守卫等于没有实际约束，n=256 是否放行取决于一个未给出的常量。
3. *
- glm-5.3-flash: PASS **具体缺陷：**

1. **perCoreBytes 与 blockDim 自相矛盾**：tiling 设 blockDim=min(batch,48)=4（batch=4 时仅 4 核在跑，48 核资源利用率 ~8%），而 risk 段却按“48 核私有切片”估算 177MB，两套口径不一致，workspace 预算无法可信评估；高性能要求下 batch=4 只用 4 核也明显浪费。
2. **EIGH_GM_BUDGET 数值未定义**：守卫和 tiling 失败分支都依赖它，但方案没给出取值来源（平台 workspace 上限“未知”却直接拿来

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
- 每次改动前先备份到 `work/nightly/rounds/round-9-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。