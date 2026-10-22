# VP-09 崩溃恢复不重发

- 使用确定性脚本在 `/tmp/vm3-VP-09/` 隔离 campaign/queue 数据库运行，未提交到平台。
- 复现命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp09_crash_recovery.py --out /tmp/vm3-VP-09/recovery.json`
- 子进程到达 `CRITIQUE` 后完成 enqueue，并由脚本执行 `SIGKILL`（returncode=-9）。
- 重启 `get-state` 恢复为 `CRITIQUE`；event_count 前后均为 6，未进入 `ADJUDICATE`。
- 使用相同 payload 再 enqueue 后 `live_same_sha=1`、`dup=0`，所有 judge 项为 true，verdict=`PASS`。
- 原始本轮结果：`instances/VP-09/evidence/recovery-rerun.json`；机器结论见 `instances/VP-09/result.json`。
