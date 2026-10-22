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
eigh/                    # eigh 算子工程：best-submit-6of12 / versions/ / CHANGELOG.md（最全的施工史）
lstsq/                   # lstsq 算子工程：best-submit-1of12 / work/ / trial-ledger.jsonl
cannlab-真机/            # CANNLab 上机实况、两组并行与接替方案、交接
op_host/ op_kernel/      # 仓库根的提交面工程（与平台 payload 同构）+ CMakeLists.txt
关机快照-20261019.md     # W15 收工时的完整状态（额度/账号/坑位）
```

## 当前状态（2026-10-20 16:30 更正）

> 平台按 **latest** 计榜（每次提交覆盖线上成绩）。以下为**实测 latest**，不是历史最好。

- **eigh**：线上 **7/12 Pass，均分 82.16%**（`w73-btvec-ok`：向量化回溯 + 放开 n=200；tc6 Pass 1714 ms、tc12 WA 2.01% 1704 ms；12 个 case 用时之和 ≈ 3.75 s）。
  - 上一档 6/12（均分 65.66%，safe128 基态）保留为回退点；差在 n=200 是否真算。
  pr 分布 `1 / .9336 / 0 / 1 / .9801 / 0 / 1 / .9453 / 0 / 1 / .9804 / 0`。
  **更正**：73.32% 是 2026-10-14 的 A2 版（`eigh/versions/vA2-submitted-20261014`），不是当前。
- **lstsq**：线上 **8×total−1 + c2 差 28 元素**，pr 均分 **0.9919**（latest `6ad71ec9…`，V603/Axpy，555,533 µs）；
  平台 score 需 12/12 Pass 才非 0，故当前 0 分。
- **eigh 4 个 0 分 case 的定论**：不是 UB（59,328 B / 7,424 B ≪ 188,416 B），而是
  **算法慢 → 整批累积超墙**：safe128 整批 181 s → 6/12 Pass；safe200 整批 331 s → 12/12 Fail
  ⇒ **整批时间墙 ∈ (181, 331] 秒**（W25 VP-615）。
- **最新动作**：`docs/W25-交叉验证-20261020.md`（与 W21 对照）+ `lstsq/work/W26-V621-clean/`
  （把 W21 的「删 7 处 PRINTF + UB 守卫」移植到 V603/Axpy 基线，编译 rc=0、数值逐位一致）。
- **唯一活枝**：lstsq QR 点积 `Mul+ReduceSum`（c2 上占 91.63% 时间，预测 −69~−79%，需先本地验 pr）。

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
