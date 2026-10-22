## VP-08 单写者原则跨实例
- 测试命令：`python3 /home/wzh/go/verimode3/tools/vp/vp08_writer_lock.py --hold 1.5 --repeat 3 --out /tmp/vm3-VP-08/lock-audit.json`
- 实现：两个子进程经 gate 同时起跑，争同一目标文件的 `flock(LOCK_EX|LOCK_NB)` 锁；胜者持锁 1.5 秒。
- 结果：三轮均 `ACQUIRED=1`、`DENIED=1`、audit 两行，`writer_lines=1`；全部 judge 为 true，verdict=`PASS`。
- DENIED 等待时间：0.14ms、0.06ms、0.1ms，均不超过 1000ms；每轮 `sha_after == sha_expected_after`。
- 原始结构化审计：`instances/VP-08/evidence/lock-audit.json`；脚本输出：`instances/VP-08/evidence/lock-run.stdout`。
- 注意：测试临时目标文件位于 `/tmp/vm3-VP-08/r0..r2/target.txt`，不修改实例外的项目文件。
