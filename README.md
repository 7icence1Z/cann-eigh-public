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
docs/                    # 判分情报与实验报告（W20/W21/十题目标/外部账号经验）
eigh/                    # eigh 算子工程：best-submit-7of12 / best-submit-6of12(回退) / attempts/ / variants/ / CHANGELOG.md
lstsq/                   # lstsq 算子工程：best-submit-1of12 / work/ / trial-ledger.jsonl
cannlab-真机/            # CANNLab 上机实况、两组并行与接替方案、交接
op_host/ op_kernel/      # 仓库根的提交面工程（与平台 payload 同构）+ CMakeLists.txt
关机快照-20261019.md     # W15 收工时的完整状态（额度/账号/坑位）
```

## 当前状态（2026-10-22 16:20 更正）

> 平台按 **latest** 计榜（每次提交覆盖线上成绩）。以下为**实测 latest**，不是历史最好。

- **eigh**：线上 **7/12 Pass**，提交面 `eigh/best-submit-7of12` = `w77-safe-v2`（已实测）。
  **总用时 3750 -> 2383 ms**（tc6 1714->1043、tc12 1704->1017）；按评分公式
  `score ~= -32.55*log10(t_ms) + 171.70` ⇒ **55.5 -> 61.9 分**。总用时已被三对角化（占 58%、two-float 标量、不可向量化/不可跨核）锁死。
  - 上一档 6/12（均分 65.66%，safe128 基态）保留为回退点；差在 n=200 是否真算。
  pr 分布 `1 / .9336 / 0 / 1 / 1 / 1 / 1 / .9453 / 0 / 1 / 1 / .9799`（均分 82.16%）。
  - **per-case 墙实测 < 1958 ms**：1714 ms 能跑，`candidate-w76`（tc3 预测 1958 ms）实测 Runtime Error => 1/12。
    已重交 `best-submit-7of12` 回退。**任何 case 目标用时必须 <= 1.7 s。**
  **更正**：73.32% 是 2026-10-14 的 A2 版（`eigh/versions/vA2-submitted-20261014`），不是当前。
- **lstsq**：线上 **8×total−1 + c2 差 28 元素**，pr 均分 **0.9919**（latest `6ad71ec9…`，V603/Axpy，555,533 µs）；
  平台 score 需 12/12 Pass 才非 0，故当前 0 分。
- **eigh 0 分 case 的现状（2026-10-22 更新）**：只剩 **tc3/tc9（n=256）**，且不是超墙、是
  **守卫主动返回**（`n>200` => 4 us 返回 => 100% 错）。真机 per-case 墙实测落在
  **(1714, 1958] ms**（W25 VP-615 的「整批时间墙」推断已被 per-case 口径取代）。
- **eigh 最新动作**：`docs/W51-跨核并行提速与tc2根因-20261022.md`（回溯向量化、平台 7/12、
  本地->真机标定 7.77x、n=256 破墙复盘）；分支 `feat/eigh-w73-vec-backtransform`。
- **eigh 剩余失分归因（已用实验定论）**：
  - tc3/tc9（n=256）：三对角化占 58%（O(n^3/3) 的 two-float 标量 matvec），无法向量化 => 进不了 1.7 s 墙。
  - tc2/tc8/tc12：本地 4 类数据族（随机/聚集/病态/**严格二重退化**）× uplo 0-1 × blocks 1-40 全部
    pr=1.0000 零翻列，**无法复现平台的翻列**；且 λrel 5e-8 只是 f32 输出的量化底、非算法误差。
    详见 `docs/W51-...-20261022.md` §4decies。

## 快速开始

```bash
# 1) 看夜间自动化怎么跑
sed -n 1,120p workflows/verimode3/README.md
# 2) 看探索树与主控层
sed -n 1,80p workflows/explore-tree/DESIGN-explore-graph-20261019.md
# 3) 看 Gemini-4 工作流
sed -n 1,80p workflows/gemini4-real-machine/工作流钩子.md
```

## 纪律（来自实测）

1. 实例（10agent）**只写本地**（sink=jsonl）；`sink=platform` 才允许真机提交。
2. 提交串行：`submit/worker.py` 是唯一写者（flock + 间隔 + 幂等）。
3. 敏感零明文：key 只放 `gate/.env`（600，**不入库**）；`channels.yaml` 只用 `env:` 引用。
4. 每轮必须留：台账（trial-ledger）+ 探索树事实链（facts）+ 结果报告。

## 内容边界

- **不含**：API key、cookie、账号口令、代理配置、平台凭据、运行期 state/logs/instances。
- **含**：编排代码、探索树数据（公开 submission id）、判分情报（公开 ranking 反推）、实验结论。

## 协作

- 分支：`main` 为稳定；改动走 `feat/<topic>` + PR。
- 提交前自查：`grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' . --exclude=README.md` 必须为空
  （不加 `--exclude` 会命中本行说明自身，属正常）。
- 提交面体检（仓库外工具）：`python ..\tools\static_check.py --dir <版本目录>`
  （查 UB 预算 / 保护 return / 平台高危词 / 四件 md5；有阻断项就别提交）。
