# W10-C5 屏蔽 residuals 写回

- 测法：复用 `work/W10-C5-no-resid`（注意实际目录名带 `W10-` 前缀；任务书入口里的 `work/C5-no-resid` 不存在），只把 `if (mA > mN)` 改成 `if (false)`，屏蔽第 5 段 residuals 写回。
- 差异：`diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp` 仅 1 处 hunk（+2 行），无其它改动。
- 合规：`python3 tools/compliance_check.py $V/code` rc=0（规则1/2/3 全 0）。
- 编译+本地对拍：`bash /tmp/vm3-lane/build_and_check.sh $V w10c5`，两份日志均有 `[3/3] 运行`，无 `error:`/`undefined reference`（rc=1 仅因对拍 FAIL，不是编译失败）。
- 结果：C5 b4 `sol_worst_rel=2.119e-06 bad_sol=0`；b3 `2.086e-05 bad_sol=0`。baseline（submit）逐位相同：b4 `2.119e-06`、b3 `2.086e-05`。residuals 被屏蔽后 b4 `bad_res=16 / res_worst_rel=1.0`、b3 `bad_res=12`，说明屏蔽确实生效。
- 结论：本地 CPU 仿真范围内，屏蔽 residuals 对 solution **零影响** ⇒「residuals 越界污染 solution」假设被证伪（FALSIFIED）。残留 caveat：sim 不模拟真机 GM 越界副作用，真机侧仍需 D4（residuals 非对齐写）单独验证。
- 坑：`grep -c SyncAll` 无匹配时退出码 1，但输出为 `0`（判据只看计数）。`build_and_check.sh` 返回 rc=1 是对拍 verdict，不代表编译失败。
- 复现：`V=/home/wzh/go/cannjudge/lstsq/work/W10-C5-no-resid; cd /home/wzh/go/cannjudge/lstsq; diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp; python3 tools/compliance_check.py $V/code; bash /tmp/vm3-lane/build_and_check.sh $V w10c5`
