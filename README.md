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
```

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
- 提交前自查：`grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' .` 必须为空。
