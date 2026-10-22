# VP-16 提交幂等验证

- 命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp16_idempotency.py --out /tmp/vm3-VP-16/idempotency.json`
- 结果：`verdict=PASS`；脚本退出码 `0`；全部九项 judge 为 true。
- 故障注入：`VM3_KILL_AFTER_WRITE=1` 后 worker `rc=137`，队列留在 `SUBMITTING`，dedup sink 已写 1 行。
- 恢复重放后相同 SHA `b9dc86f2c17229f43eec8fe973f0d98316cf96925895004b96241fdccace7ef5` 的 sink 行数仍为 1，队列状态为 `JUDGING`。
- 再次 enqueue 返回原 `id=1`，队列仍 1 行；`replay_did_not_duplicate`、`enqueue_idempotent`、`same_sha_rows_one` 均为 true。
- 原始完整输出：`instances/VP-16/evidence/idempotency.json`；临时工作目录为 `/tmp/vm3-VP-16/`。
- 范围说明：结果基于规定的 `dedup` 测试 sink 模拟平台按 payload SHA 幂等；未调用真实平台提交接口，不能外推为真实平台实测。
