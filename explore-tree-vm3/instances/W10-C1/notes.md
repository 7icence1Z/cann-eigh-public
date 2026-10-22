# W10-C1 · 转置写回后 PipeBarrier

- 变体：`work/W10-C1-barrier-transpose`，相对 `submit` 仅新增 2 行：P2 转置 A 写回 GM 后（L148）、P3 转置 B 写回 GM 后（L174）各一条 `AscendC::PipeBarrier<PIPE_ALL>();`。
- 差异：`diff -u submit/code/op_kernel/linalg_lstsq.cpp <V>/code/op_kernel/linalg_lstsq.cpp` 只含上述两处新增（证据 `evidence/diff.patch`）。
- 合规：`pyvenv/bin/python tools/compliance_check.py <V>/code` exit 0，规则 1/2/3 违规 0。
- 编译/运行：`bash /tmp/vm3-lane/build_and_check.sh <V> w10c1` rc=0；b3/b4 两份日志均含 `[3/3] 运行`，无 `error:`/`undefined reference`；对拍 b3 `sol_worst_rel=2.086e-05`、b4 `2.119e-06`，均 PASS。
- 禁项：`grep -c SyncAll` = 0；无第二 TPipe、无条件 InitBuffer。
- 坑：`PIPE_ALL` 是 CANN 9.0.0 `stub_fun.h:500` 的全局 `pipe_t` 枚举，**不能**写 `AscendC::PIPE_ALL`（初版即因此编译报错），须写 `AscendC::PipeBarrier<PIPE_ALL>()`。
- 区分度提示：对 `submit` 原版跑同一脚本（tag `w10c1-base`），b3/b4 对拍数值与变体逐位相同，说明本地 CPU 仿真不建模该 GM 可见性时序；本 VP 的 PASS 仅代表变体合规可编译不回归，根因假设需平台评测区分。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W10-C1-barrier-transpose/code/op_kernel/linalg_lstsq.cpp && pyvenv/bin/python tools/compliance_check.py work/W10-C1-barrier-transpose/code && bash /tmp/vm3-lane/build_and_check.sh /home/wzh/go/cannjudge/lstsq/work/W10-C1-barrier-transpose w10c1`
