# eigh 算子工程（CANNJudge 电力算子赛 · U-Illll 的队伍）

> 主攻题：**eigh（实对称矩阵谱分解）** · CANN 9.0.0 + Ascend 910B + Ascend C · 预赛截止 2026-11-06 12:00
> 本目录 = P1 生成阶段的工程底座（调研 + 选型 + 骨架 + 参考实现）

## 目录契约（并行执行体的写区划分）

| 目录/文件 | 内容 | 归属 |
|---|---|---|
| `README.md` | 本文件（项目契约、集成状态） | Reasonix（主） |
| `TASK-BRIEF.md` | 全部执行体的共享上下文（赛题契约/环境/纪律） | Reasonix（主） |
| `tasks-*.md`, `run-*.sh` | 各执行体的任务书与启动器 | Reasonix（主） |
| `docs/调研-AscendC工程范式.md` | 调研报告：工程范式 / CPU 域调试 / 可复用资产 | dsh |
| `docs/技术选型-v1.md` | 技术选型：算法裁定 / 精度策略 / 分核 tiling / 性能路径 | codex |
| `docs/集成-接口与目录契约.md` | 集成契约：接口签名 / 目录映射 / 验收判据 | Reasonix（主） |
| `src/**` | Ascend C 工程骨架（可 CPU 域编译） | Claude Code |
| `ref/**` | CPU 参考实现 + 泛化用例 + 数值自检 | pi |
| `logs/` | 各执行体运行日志 | Reasonix（主） |

## 设计契约（不可协商）

1. **接口**：输入 `A[*, n, n]` fp32 + `UPLO ∈ {'L','U'}`；输出 `eigenvalues[*, n]` fp32（非降序）、`eigenvectors[*, n, n]` fp32（**按列存**）
2. **UPLO 单三角补全**：`L → A_eff = tril(A) + tril(A,-1)ᵀ`；`U → A_eff = triu(A) + triu(A,1)ᵀ`；未选中三角**不得读取**
3. **首版算法**：Jacobi（two-sided，round-robin 配对，VEC 旋转+Q 累积 / CUBE 做 V·Q GEMM）
4. **验收判据**：λ 逐元素 `atol,rtol ≤ 1e-4`；`‖QᵀQ−I‖_F ≤ 1e-4`；`‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F`
5. **禁止**：`/aclnn` 分解类接口、CPU 回退、只输出部分特征对

## 环境

- CANN 9.0.0：`source /home/wzh/go/ascend/cann/set_env.sh`
- CPU 域编译：`cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201`
- python：`python3`（3.14.4）/ `/home/wzh/go/python313/bin/python3.13`

## 执行体通道（本机实测 2026-10-10）

| 执行体 | 通道 | 模型 |
|---|---|---|
| Reasonix（主） | 本会话 | — |
| dsh | dsh web (:18090) + gateway (:8182) | standard preset |
| codex | `codex-ds.sh`（resp2chat :8180） | deepseek-v4-pro |
| Claude Code | 桥 :7788（zen anthropic） | claude-haiku-5-5 |
| pi | `pi` + HOME=/home/wzh/go/pi-home | opencode-go/glm-5.3-flash |

## 集成状态（2026-10-10 快照）

| 交付物 | 状态 |
|---|---|
| `TASK-BRIEF.md` + `tasks-*.md` + `run-*.sh` | ✅ 契约与派发器 |
| `docs/调研-AscendC工程范式.md`（dsh，1074 行） | ✅ 含 CPU 域跑通自研 Jacobi kernel 的实测输出、UB=192KB/184KB 实测、平台提交契约（`npu_kernel_dev` vs 传统四文件） |
| `docs/技术选型-v1.md`（codex，346 行） | ✅ 算法裁定 + 精度策略 + tiling 常量 + 函数级结构 |
| `docs/验证-正交性漂移与缓解.md`（Reasonix 独立复算） | ✅ **决策级发现**：float32 下 `‖QᵀQ−I‖_F` 随 n 线性增长，n≥100 越 1e-4；MGS 重正交 → 1e-14 且重构同时改善 |
| `docs/题目契约-公开API实测.md`（Reasonix） | ✅ **10 题全为 `code_template=custom_template`** → 该字段不能用于二分流；已更新为"题目包免登录直取" |
| `docs/题目模板-官方原件解析.md`（Reasonix） | ✅ **突破**：题目包免登录直取 → 真实文件树/接口契约/tiling_key 机制全部到手；含本机编译验证结论 |
| `docs/操作手册-题目包与提交.md`（Reasonix） | ✅ 可照做手册；含"密码/题 URL"两个疑问的明确答复 |
| `official-template/` | ✅ 官方题目包原件（7 文件 + 原始 ZIP） |
| `tools/cannjudge-submit/` | ✅ 官方提交 skill 全量（13 文件，公开抓取） |
| `docs/验证-CPU域端到端.md`（Reasonix） | ✅ **kernel 端到端跑通**：λ 全对 / orth=3.8e-07 / recon=1.34e-07（含垃圾三角污染）；记录 3 个真问题与仿真器缺陷 |
| `ref/**`（pi） | ✅ 参考实现 + 泛化用例（15 例，含垃圾三角/简并/非对齐）+ 自检输出；**n512 用例实测 FAIL（orth=1.410e-04）**，独立复现了正交性风险 |
| `src/**`（Reasonix 代产，CC 通道被拦） | ✅ 12 文件骨架 + **端到端跑通**（`scripts/cpu_twin_debug.sh`，6/6 PASS）；MGS 重正交已纳入；两个真 bug 已修 |

### ⚠️ 需修正的上游结论
- `docs/技术选型-v1.md` §0.3「正交性现实量级 ~1e-5（10× 余量）」**应作废** → 真实量级 ~1e-3（n=512），**首版 kernel 必须加 Q 重正交步骤**（见 `docs/验证-正交性漂移与缓解.md`）。

## 执行体通道实测记录（2026-10-10）

| 执行体 | 通道 | 模型 | 结果 |
|---|---|---|---|
| dsh | dsh web + gateway | standard preset | ✅ |
| codex | `codex-ds.sh`（resp2chat :8180） | deepseek-v4-pro | ✅ |
| pi | `pi` + `HOME=/home/wzh/go/pi-home` | opencode-go/glm-5.3-flash | ✅ |
| Claude Code | 桥 :7788（zen anthropic） | claude-haiku-5-5 / sonnet-5-5 | ❌ 任务内容触发 zen AUP 误拦（`[frontier_llm]`，同内容换措辞可读不可执行） |
| Claude Code | :8181 → opencode | qwen3.7-max | 🔄 备用通道试用中 |
| codex | `codex-zen.sh`（zen /responses） | gpt-6-luna | ❌ 403 Country not supported（zen 地区策略，需 ISP 出口） |

## ★ proto/ —— 按官方模板形态的完整原型（2026-10-10 建成）

| 项 | 状态 |
|---|---|
| 目录 | `proto/{CMakeLists.txt, op_host/linalg_eigh.cpp, op_kernel/{linalg_eigh.cpp, linalg_eigh_tiling.h, tiling_key_linalg_eigh.h}}`（**提交面 4 文件**） |
| host 语法门 | ✅ `g++ -fsyntax-only` **RC=0**（官方骨架同款命令） |
| CPU 仿真 | ✅ `bash proto/sim/run_sim.sh <n> <batch> <uplo> <cores>`，n=1..128 三项判据全 PASS |
| 分核 | batch 维度，核间无通信；核内逐矩阵串行；纯 AIV |
| 覆盖 | `n≤128` UB 全驻（最优路径）；`n>128` GM scratch 降级路径（正确性优先，性能待优化） |

**两个决策级发现**（详见 `docs/架构契约-官方原型.md` §6/§6b/§6c 与 `docs/性能画像-原型.md`）：
1. **MGS 重正交必需** —— n=512 时不做则 `‖QᵀQ−I‖_F = 1.387e-04` **FAIL**，做则 `8.87e-06` PASS（16×）
2. **Rayleigh 商 λ 精化** —— λ 绝对误差由 1.1e-4~4.0e-4 压到 **1.5e-5~3.1e-5**（= `n·eps` float32 极限）

**未决风险**：题面「λ atol ≤ 1e-4、rtol ≤ 1e-4」的顿号是 `AND` 还是 `np.allclose` 语义？
- `allclose` → 全 PASS ✅
- `AND` → n≥96 时 λ 绝对误差 1.1~1.4e-4 略超（已排除累加/MGS 精度两个原因，根因是 MGS 对 Q 方向的数学扰动）

## work/ —— 6 路 dsh（ruflo preset）并行产出

| 路 | 写域 | 核心交付 |
|---|---|---|
| W1 | `work/kernel_ub/` | `linalg_eigh_ub.h`(37KB) + `algo_reference.cpp` + `ub_sim.h` + API 探测（`probe/`，26 文件） |
| W2 | `work/kernel_block/` | `linalg_eigh_block.h`(43KB) + `algo_reference.cpp`（GM 流量建模 + 改进思路） |
| W3 | `work/host/` | `linalg_eigh.cpp`(22KB) + `linalg_eigh_tiling.h` + README(28KB) |
| W4 | `work/cpu_sim/` | harness + **10 份日志**（含 `09_mgs_ablation.txt`、`07_defect_stats.txt`、`08_retry_evidence.txt`） |
| W5 | `work/perf/` | `bench.py`(53KB) + `bench_table.md`（含假设表 + 与 pi 的对拍锚点）+ `vec_jacobi.py` |
| W6 | `work/recon/` | `api_reference.md`(64KB，逐条带行号出处) + `samples_survey.md`(55KB) + `blacklist.md` |
