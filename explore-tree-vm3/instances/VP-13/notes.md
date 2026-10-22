# VP-13 验证记录
- 按任务书运行 `tools/vp/vp13_queue_single_worker.py`，队列库、锁文件及 reports 均隔离在 `/tmp/vm3-VP-13/`。
- 复现命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp13_queue_single_worker.py --out /tmp/vm3-VP-13/queue-race.json`
- A 阶段持锁 3s：worker 返回 1，并输出“已有 worker 持锁，退出”，未等待重试。
- B 阶段 2 个 worker 并发消费 100 条；100 条全部 JUDGING，sink 共 100 行。
- 重复提交 sha 计数为 0（`dup_submitted={}`），队列 `payload_sha` 唯一；五项 judge 均为 true。
- 坑：仅检查退出码不足以验证 flock 路径；同时核对指定提示文本与非零返回值。
- 原始输出：`instances/VP-13/evidence/run.log`、`instances/VP-13/evidence/queue-race.json`。
