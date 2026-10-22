# W10-C3 · solution 写出前 PipeBarrier

- 变体实际路径：`/home/wzh/go/cannjudge/lstsq/work/W10-C3-barrier-solwrite`（任务书里的 `work/C3-barrier-solwrite` 不存在，缺 `W10-` 前缀）。
- 改动审查：与 `submit/code/op_kernel/linalg_lstsq.cpp` 相比只有 1 行新增 `AscendC::PipeBarrier<PIPE_ALL>();`（第 284 行，S_MTE3 Set/WaitFlag 之后、solution `DataCopyPad` 之前），符合 VP 规定；`grep -c SyncAll` = 0，无第二 TPipe/条件 InitBuffer。
- 合规：`tools/compliance_check.py <V>/code` → rc=0，规则 1/2/3 全 0 违规。
- 编译+运行：`bash /tmp/vm3-lane/build_and_check.sh <V> w10c3v`，b3/b4 两份日志均含 `[3/3] 运行`，`error:`/`undefined reference` 计数 0，两档 `[summary] PASS`。
- 关键坑：`PIPE_ALL` 是 tikicpulib 的全局枚举，写成 `AscendC::PipeBarrier<AscendC::PIPE_ALL>()` 会编译报 `'PIPE_ALL' is not a member of 'AscendC'`（16:54 旧日志即此错，变体 16:56 已修正为不带 `AscendC::` 的 `PIPE_ALL`）。
- 无区分度证据：基线 `submit` 也跑同一套 `build_and_check.sh`（tag `w10c3base`），b3/b4 同样 PASS，且 `sol_worst_rel`/`res_worst_rel` 与变体逐位相同（2.086e-05/1.718e-07、2.119e-06/2.408e-07）。cpu_sim 单核顺序执行，SetFlag/WaitFlag 竞态不体现 ⇒ 本地无法证明“scalar→MTE3 同步缺失是根因”，故 verdict 记 INCONCLUSIVE 而非猜测性 PASS。
- 复现：`V=/home/wzh/go/cannjudge/lstsq/work/W10-C3-barrier-solwrite; cd /home/wzh/go/cannjudge/lstsq; diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp; /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code; bash /tmp/vm3-lane/build_and_check.sh $V w10c3v`
