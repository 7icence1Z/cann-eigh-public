# VP-18 验证记录
- 执行：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp18_retry_delivery.py --out /tmp/vm3-VP-18/retry.json`。
- 故障通过隔离的 fault sink 注入：429、timeout、network unreachable 各一次；三案均重试后送达，`JUDGING` 且 `attempts=2`，送达率 `3/3=100%`。
- 持续 429 用例退避为 `0.5, 1, 2, 4` 秒，严格递增；最终 `FAILED`，`attempts=5`。
- 机器判据 `delivery_100pct`、`delivery_ge_95pct`、`each_retried_once`、`backoff_increasing`、`backoff_reaches_failed` 均为 true；结论 PASS。
- 原始结果及命令/输出摘录见 `evidence/retry.json`、`evidence/run.log`；复现命令同第一行。
- 未调用平台提交接口；STOP 文件 glob 检查未找到匹配项。