# VP-25 实测记录
- 运行 `ruflo swarm init --v3-mode` 和 `ruflo swarm status`：状态查询可用，未创建任务或活跃 agent。
- 运行 `ruflo hive-mind init -t hierarchical-mesh`、`ruflo hive-mind spawn -n 5`：记录 5 个 worker，均 idle。
- 提交 60 秒超时测试任务；提交后与 60 秒后 status 均显示 queued/pending、completed=0、workers idle。
- `which claude` / `claude --version` 显示 CLI 已安装（2.1.273）；dry-run 仅生成 prompt 文件，不执行 agent。
- 进程快照未见本次运行的新 agent 执行进程；因真实 `--claude` 会走模型通道，本次未尝试绕过 gate/lease 运行。
- 复现：在 Ruflo runtime 项目目录依次执行 `ruflo swarm init --v3-mode`、`ruflo swarm status`、`ruflo hive-mind init -t hierarchical-mesh`、`ruflo hive-mind spawn -n 5`、`ruflo hive-mind task -d "VP-25 execution probe" --timeout 60`，等待 60 秒后查询 `ruflo hive-mind status --detailed`。
- 判定：在本次观察条件下没有可观测的真实执行进程与完成任务，ruflo 表现为拓扑/台账层；结果为 FAIL，原始输出见 `evidence/`。
