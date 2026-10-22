# C-04 · batch 循环改成 while 计数形态

- 测法：`cp -r $SRC/work/v13-mixguard/code $V/code`，只改 `Process()` 里 batch 循环（for → `bCur` while），
  `if (blk >= mUsed) return;` 原样保留；diff 仅 1 个 hunk（+8/-4，含 2 行注释）。
- 守住的不变量：`grep -c PRINTF` = 7（≥7，未删任何 PRINTF）；数值算法段（tsum_add/alpha/beta/回代/residuals）零改动。
- 合规：`compliance_check.py $V/code` rc=0，输出「提交红线（规则1+规则2）0 违规」。
- 两档：`bash /tmp/vm3-lane/build_and_check.sh $V c04` → b4/b3 均 `=> PASS`，数值与基线逐位一致
  （sol_worst_rel 2.119e-06 / 2.086e-05，res_worst_rel 2.408e-07 / 1.718e-07）。
- 坑 1：`build_and_check.sh` 用全局 `flock /tmp/vm3-build.lock`，9 实例并行时会排队（本次未超时）。
- 坑 2：本波两档都是 `mUsed == batch`（b4: 4/4，b3: 3/3）⇒ while 体每核只执行 1 次，
  本地 PASS 只证明单迭代等价，**未覆盖 `bCur += mUsed` 的多轮迭代路径**，已在 CHANGELOG 的 falsifies 中写明。
- 复现：`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-04-lane/variant c04`；日志 `/tmp/vm3-lane/c04-b{4,3}.log`。
