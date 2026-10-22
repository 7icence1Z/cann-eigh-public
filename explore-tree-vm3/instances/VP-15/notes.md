## VP-15 配额公平验证
- 方法：执行 `tools/vp/vp15_quota_fairness.py`，6 个实例各入队 3 条，quota=10。
- fair 命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp15_quota_fairness.py --mode fair --out /tmp/vm3-VP-15/fairness-fair.json`。
- fair 结果：10 条消费、8 条待处理；每实例至少 1 条；总体平均等待 0.9s，实例最大平均等待 1.0s；全部判据 true。
- fifo 命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp15_quota_fairness.py --mode fifo --out /tmp/vm3-VP-15/fairness-fifo.json`。
- fifo 结果：inst2 完成 0 条，脚本判定 FAIL，复现先到先得饥饿。
- 原始结果见 `instances/VP-15/evidence/fairness-fair.json` 与 `instances/VP-15/evidence/fairness-fifo.json`。
- 坑：fifo 预期以退出码 1 表示判据失败；这是对照结果，不代表公平模式失败。
