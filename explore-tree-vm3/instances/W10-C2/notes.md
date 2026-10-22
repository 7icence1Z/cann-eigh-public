# W10-C2 每 batch 末尾 PipeBarrier — 执行记录

## 怎么测的
- 变体目录：`/home/wzh/go/cannjudge/lstsq/work/W10-C2-barrier-batch`（任务书写的 `work/C2-barrier-batch` 不存在，实际目录带 `W10-` 前缀，按实际目录执行）。
- 差异：`diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp`，只有 1 个 hunk、+1 行 `AscendC::PipeBarrier<PIPE_ALL>();`（`linalg_lstsq.cpp:291`，P5 sol 写之后、residuals 之前），无删除。
- 合规：`/home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` → rc=0，规则 1/2/3 全 0。
- 编译/对拍：`bash /tmp/vm3-lane/build_and_check.sh $V w10c2`（共享 flock 串行）→ b4 rc=0 PASS（sol_worst_rel=2.119e-06），b3 rc=0 PASS（sol_worst_rel=2.086e-05）；两份日志均含 `[3/3] 运行`，无 `error:`/`undefined reference`。
- 禁项：`grep -c "SyncAll" $V/code/op_kernel/linalg_lstsq.cpp` = 0；无第二 TPipe、无条件 InitBuffer。

## 坑 / 注意
- `/tmp/vm3-lane/W10C2-*.log` 是 16:54 的旧失败版本：`AscendC::PIPE_ALL` 不在 AscendC 命名空间，报 `'PIPE_ALL' is not a member of 'AscendC'`；16:56 变体已改为 `PipeBarrier<PIPE_ALL>()`，本次用 tag `w10c2` 重跑（日志 `w10c2-b3/b4.log`）。
- barrier 实际在 `SolveOne` 内部 P5 之后，而非 `for (b...)` 循环末尾：每 batch 仍执行一次，但 residuals 段之后到下一 batch 之间没有屏障；与 C3（sol 写前）位置不同、不重复。
- 本地 CPU 仿真顺序执行，对拍数值与其它变体一致，不能据此证实/证伪“跨 batch 流水线竞争是根因”；本次 PASS 只表示变体合规且对拍通过。

## 复现命令
```
V=/home/wzh/go/cannjudge/lstsq/work/W10-C2-barrier-batch
cd /home/wzh/go/cannjudge/lstsq
diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp
/home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code
bash /tmp/vm3-lane/build_and_check.sh $V w10c2
grep -c SyncAll $V/code/op_kernel/linalg_lstsq.cpp
```
