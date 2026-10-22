# 目标卡 · VP-05

- 假设：6 进程在 ext4 上并发读写 SQLite/大文件无锁冲突
- 判据：

```
ext4（/home）与 9p（/mnt/c）各跑同一压测：
  SQLite "database is locked" 次数 == 0
  1MB 文件写 p95 < 200ms
ext4 必须 PASS；9p 若 FAIL → 全工程禁止落 /mnt/c

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：30 分钟
