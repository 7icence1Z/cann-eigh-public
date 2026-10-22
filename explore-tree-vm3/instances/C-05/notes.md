# C-05 notes

- 测法：以 `work/v13-mixguard/code` 为基线，只在 `Process()` 的 `blk >= mUsed` 早退之后、batch 循环之前插入 5 个 volatile 变量的 +0u 往返（+3 行），PRINTF 全留（grep 计数 7）。
- 合规：`cd /home/wzh/go/cannjudge/lstsq && pyvenv/bin/python tools/compliance_check.py /tmp/vm3-C-05-lane/variant/code` → exit 0，红线 0 违规。
- 两档：`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-05-lane/variant c05` → b4/b3 均 `=> PASS`，数值与基线逐位一致（语义等价成立）。
- 坑：注释里写 "PRINTF" 会把 `grep -c "PRINTF"` 从 7 抬到 8，虽仍过门槛但污染证据，已把注释改为 "P0 打印"。
- 坑：`cp -r $SRC/code $V/code` 前必须先 `mkdir -p $V`，否则 cp 报 "No such file or directory"。
- 坑：`python -c` 在本沙箱被拦（不可审计内联解释器），JSON 校验改用独立脚本文件。
- 局限：CPU 仿真不建模真机指令布局/UB 异常，本实例只能证明"叠加态无回归"；PRINTF 必要性的因果判定需真机 A/B/C 对照。
- 复现：见上方三条命令；日志在 `evidence/c05-b4.log`、`evidence/c05-b3.log`、`evidence/compliance.log`、`evidence/nudge.diff`。
