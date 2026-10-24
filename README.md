# cann-eigh · 团队工作流与算子工程

> private 团队仓库。三块内容：**夜间 10agent 标准模式三（含探索树 + 主控层）**、**Gemini-4 真机工作流**、**eigh/lstsq 工程与判分情报**。

## 目录

```
workflows/
  verimode3/             # 夜间自动化 10agent 标准模式三（最新版）
    README.md            # 设计/纪律/运维
    INDEX-10AGENT.md     # 波次索引与历史结果
    orchestrator/        # graph.py（wave 状态机）、dispatch_m3.sh（实例派发）
    tools/               # launch_wave / absorb_wave(L0) / master_wave(L1) / build_variant / res_gate ...
    prompts/master-wave.md
    registry/verification-points.yaml
    config/verimode3.env # 参数（无密钥）
    gate/channels.yaml   # 通道池（key 一律 env: 引用，明文在本地 gate/.env，未入库）
  explore-tree/          # 探索树 P0（节点/事实/矩阵/缺口）
    DESIGN-explore-graph-20261019.md
    tools/explore_view.py
    acs/{SNAPSHOT,facts,ledger,index,master-W19}.jsonl|json
    lstsq/*.md           # 23 张探索卡
  gemini4-real-machine/  # Gemini-4 参与的拆分/批评 + 真机提交闭环
    工作流钩子.md
    10agent-并行工作流-INDEX.md
docs/
  W207-当前状态与结论总览-20261024.md   # ★ 唯一权威现状文件，先看这个
  W20x / W19x / W16x / W11x ...          # 判分情报与实验报告（按波次）
  题目原文-eigh-实对称特征分解.md        # 判分判据的原始出处
eigh/                    # eigh 算子工程：variants/（全部变体）/ best-submit-*/ / attempts/ / CHANGELOG.md
lstsq/                   # lstsq 算子工程：best-submit-1of12 / work/ / trial-ledger.jsonl
cannlab-真机/            # CANNLab 上机实况、两组并行与接替方案、交接
op_host/ op_kernel/      # 仓库根的提交面工程（与平台 payload 同构）+ CMakeLists.txt
关机快照-20261019.md     # W15 收工时的完整状态（额度/账号/坑位）
```

## 当前状态（2026-10-24 —— **8/12**）

> 平台按 **latest** 计榜（每次提交覆盖线上成绩）。以下是**实测 latest**，不是历史最好。
> **完整结论见 `docs/W207-当前状态与结论总览-20261024.md`。** 与本节冲突的旧文档均已标注更正。

- **eigh：线上 8/12**，提交面 `eigh/variants/w206-bw32v2/`（平台实测）。
  通过 tc1/4/5/6/7/10/11/12；失分 tc2 6.64%、tc8 5.47%、tc3/tc9 各 100%（3.9 μs 主动早退）。
  全程合计 ≈2400 ms，8 个 Pass 用例合计 2254 ms。

  | 测试点 | 结果 | 错误占比 | 用时 | 形状 |
  |---|---|---|---|---|
  | 1 / 7 | Pass | 0.00% | 2.57 / 2.64 ms | n=16 b=1 |
  | 2 | WA | 6.64% | 74.1 ms | n=64 b=4 |
  | 3 | WA | 100% | 3.97 μs | n=256 b=4（早退） |
  | 4 / 10 | Pass | 0.00% | 2.12 / 2.26 ms | n=15 b=1 |
  | 5 / 11 | Pass | 0.00% | 75.6 / 70.8 ms | n=50 b=3 |
  | 6 / 12 | Pass | 0.00% | 1060 / 1038 ms | n=200 b=3 |
  | 8 | WA | 5.47% | 72.4 ms | n=64 b=4 |
  | 9 | WA | 100% | 3.90 μs | n=256 b=2（早退） |

- **三条硬规则（违反任一条立刻掉到 5/12）**：
  1. **`n > 200` 必须无条件早退。** 真算需 ~5.7 s，单 case 上限约 2~2.5 s
     （`aclrtSynchronizeStreamWithTimeout`）⇒ 必超时，并把 tc10–12 连坐成 Skipped。
  2. **`kBackW = 128` 不能改小。** 它兼任 `svFloats` 的下限
     （`svNeed=(n>200)?128:kBW`，GEMM 的 `ac` 需要 `kcS=min(k,128)` 槽）；
     改成 32 ⇒ `tSv` 只剩 32 槽 ⇒ `[UB-OOB] SetValue off=40`。
     要调块宽只能改传给 `M1DBacktransformGmVec` 的 `W` 参数。
  3. **提交前必须过 `presubmit.py`**（devcheck + 官方 12-case + 守卫三件）。

- **剩余失分的归因（本轮已定位到「层」）**：
  - **tc2/tc8（n=64）**：失败形态已在本地**精确复现** ——
    `rowscale`（`A = D·S·D`，`d ∈ 10⁻²..10²`，即题面的「加权拉普拉斯」）在 n=64 b=4 上
    给出 **17/256 整列错 = 6.64%**，与平台 tc2 一位不差。信号是
    **λ 几乎全对、重建完好（3.85e-07）、正交性 4.81e-04 超标 4.8 倍**。
    三组实验（改标量回溯 / 相邻列触发 MGS / 完整两遍 MGS）证明：
    **后处理能把正交修到门槛内（9.64e-05），但那 16 列仍是错的** ⇒ 子空间本身算错 ⇒
    根因是**宽动态范围下 D&C 特征向量在近零 λ 端的方向精度不足**
    （f32 的 ε·κ ≈ 6e-4 ≫ 1e-4）。**真正修法是把 D&C/特征向量层两-float 化，属重写级改动。**
  - **tc3/tc9（n=256）**：时间预算内不可解，见硬规则 1。
    另注：tc3 真算时错误恒为 0.10%，且与精度无关（两-float 把 V 精度提升 200 倍后平台仍报 0.10%）。

- **回退点**：`eigh/variants/w189-scale/`（同为平台实测 8/12）。
  历史提交面：`best-submit-7of12`（w77-safe-v2）、`best-submit-6of12`（w73-btvec-ok）。
- **负结果变体**（保留用于定位链）：`w208-orth`、`w209-orth2`、`x-scalarbt`。

## 快速开始

```bash
# 1) 先看当前状态与结论
sed -n 1,80p docs/W207-当前状态与结论总览-20261024.md
# 2) 看夜间自动化怎么跑
sed -n 1,120p workflows/verimode3/README.md
# 3) 看探索树与主控层
sed -n 1,80p workflows/explore-tree/DESIGN-explore-graph-20261019.md
# 4) 看 Gemini-4 工作流
sed -n 1,80p workflows/gemini4-real-machine/工作流钩子.md
```

## 本地验证（PC-only，无真机额度时）

真机额度耗尽后，全部排查在 hostsim 上完成：
`tools/hostsim/run.py:build_and_run(variant, n, batch, uplo, mode, seed, out, blocks=40)`。
判据必须用平台口径：λ `atol=rtol=1e-4`、正交 `‖QᵀQ−I‖_F ≤ 1e-4`、
重建 `≤ 1e-4‖A‖_F`，**V 按列符号宽容比较**（平台会归一化列符号）。

三条来自踩坑的经验：
- `blocks` 设 1 和 40 输出**逐位相同**（hostsim 的跨核并行路径不生效）⇒
  「真机多核才会犯的错」本地测不出来。
- 本地 UB/GM 默认零填充、真机是垃圾内存；排查时可置 `EIGH_UB_POISON=nan|big`
  给 UB 与 workspace 投毒，用于检测「读未初始化内存」。
- 测精度不要只用随机矩阵：**良态矩阵一律 0 错**。必须覆盖
  `A = D·S·D`（宽动态范围/加权拉普拉斯）、成对退化谱、未选中三角注入 1e30。

## 纪律（来自实测）

1. 实例（10agent）**只写本地**（sink=jsonl）；`sink=platform` 才允许真机提交。
2. 提交串行：`submit/worker.py` 是唯一写者（flock + 间隔 + 幂等）。
3. 敏感零明文：key 只放 `gate/.env`（600，**不入库**）；`channels.yaml` 只用 `env:` 引用。
4. 每轮必须留：台账（trial-ledger）+ 探索树事实链（facts）+ 结果报告。
5. **平台按 latest 计榜**：任何未验证的改动一旦提交，就会覆盖线上 8/12。

## 内容边界

- **不含**：API key、cookie、账号口令、代理配置、平台凭据、运行期 state/logs/instances。
- **含**：编排代码、探索树数据（公开 submission id）、判分情报（公开 ranking 反推）、实验结论。

## 协作

- 分支：`main` 为稳定；改动走 `feat/<topic>` + PR。
- 提交前自查：`grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' . --exclude=README.md` 必须为空
  （不加 `--exclude` 会命中本行说明自身，属正常）。
- 提交面体检（仓库外工具）：`python ..\tools\static_check.py --dir <版本目录>`
  （查 UB 预算 / 保护 return / 平台高危词 / 四件 md5；有阻断项就别提交）。
