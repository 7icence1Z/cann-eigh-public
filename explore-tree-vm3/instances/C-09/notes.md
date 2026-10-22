# C-09 notes · 彻底去掉 batch 循环（每核固定 1 batch）

- 怎么测的：`cp -r $SRC/work/v13-mixguard/code $V/code` → 只改 `code/op_kernel/linalg_lstsq.cpp` 的 `Process()`，把 `for (b=blk; b<mBatch; b+=mUsed)` 换成 `if (blk < mBatch) { P1; SolveOne(blk,...); P9; }`（+6/-3），再跑合规 + 共享 lane 的两档仿真。
- 关键前提：host `op_host/linalg_lstsq.cpp:45-48` 的 `used = min(batch, cores)` 且 `SetBlockDim(used)`，所以 kernel 的 `mUsed == blockDim == min(batch,cores)`；`batch <= blockDim` 时与循环版等价，`batch > blockDim`（batch 16 / cores 4 之类）会漏 batch —— 已写进 CHANGELOG 的★前提段。
- 两档结果：`[c09/b4] ... => PASS`（sol_worst_rel=2.119e-06，bad_sol=0）、`[c09/b3] ... => PASS`（sol_worst_rel=2.086e-05，bad_sol=0）。合规 `0 违规`、EXIT=0；`grep -c PRINTF` = 7（未删任何打点）。
- 坑1：`build_and_check.sh` 用 `/tmp/vm3-build.lock` 全局串行，9 实例并跑时本 lane 排队了 ~3 分钟属正常，别改成绕过 flock。
- 坑2：`P0 ... blkNum=` 是唯一能验证“blockDim==min(batch,cores)”的现场信号；本变体下 b4 出现 4 次 `blkNum=4`、b3 出现 3 次 `blkNum=3`，与 `P1 solve b=` 逐 b 计数（各 1 次）一致，才能证明“每核只进一次 SolveOne”。
- 坑3：本地两档本来就是良态（每核 1 batch），循环版也只迭代一次 ⇒ 本地 PASS **不能**证明真机问题被修好，只能证明结构等价 + 数值不变；这一点必须写进 falsifies，否则容易过度解读。
- 复现：`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-09-lane/variant c09`；合规：`cd /home/wzh/go/cannjudge/lstsq && pyvenv/bin/python tools/compliance_check.py /tmp/vm3-C-09-lane/variant/code`。
