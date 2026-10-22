# VP-05 测试记录
- 同一压测只在 ext4 可用的 `/tmp/vm3-VP-05-ext4` 执行；6 进程、每进程 150 次 SQLite `BEGIN IMMEDIATE` 写事务，超时 20 秒。
- SQLite 总计 900 次写入，900 行提交成功，`database is locked`=0，其他 SQLite 错误=0。
- 每进程执行 60 次 1MiB 文件写入并 `fsync`；共 360 个样本，nearest-rank p95=5.132844ms（门槛 <200ms）。
- 复现命令：`python3 /tmp/vm3-VP-05-ext4/stress.py /tmp/vm3-VP-05-ext4/data /home/wzh/go/verimode3/instances/VP-05/evidence/ext4-stress.json 2>&1 | tee /home/wzh/go/verimode3/instances/VP-05/evidence/ext4-stress.log`
- `/mnt/c` 的 `findmnt` 显示 9p `ro`，`test -w /mnt/c` 返回不可写；遵守写入边界，未尝试创建测试目录，因此 9p 指标缺失。
- 结论为 `INCONCLUSIVE`：ext4 指标满足，但判定要求 ext4 与 9p 均完成同一压测；无法据此判定 9p 是否失败或是否应全工程禁用 `/mnt/c`。
