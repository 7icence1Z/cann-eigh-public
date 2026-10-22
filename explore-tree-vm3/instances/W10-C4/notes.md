# W10-C4 notes（b 经 volatile 中转）

- 入口：任务书 `$V=work/C4-volatile-b` 不存在，实际变体为 `/home/wzh/go/cannjudge/lstsq/work/W10-C4-volatile-b`，全程用后者。
- 改法：`op_kernel/linalg_lstsq.cpp` L119 增 `volatile uint32_t bv = b; (void)bv;`，L121-123 三处 base 偏移改用 `bv`；diff 仅 1 个 hunk `@@ -116,9 +116,11 @@`（+5/-3），算法零改动。
- 验证 1：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W10-C4-volatile-b/code/op_kernel/linalg_lstsq.cpp`，只见本 VP 改动。
- 验证 2：`/home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py work/W10-C4-volatile-b/code` => rc=0，规则1/2/3 均 0 违规。
- 验证 3：`bash /tmp/vm3-lane/build_and_check.sh work/W10-C4-volatile-b w10c4` => 两档均含 `[3/3] 运行`，`error:`/`undefined reference` 各 0 次；b4 PASS（sol_worst_rel=2.119e-06, bad_sol=0, bad_res=0, wall_ms=224.2），b3 PASS（2.086e-05, 0, 0, wall_ms=430.2）。
- 验证 4：`grep -c SyncAll .../linalg_lstsq.cpp` => 0，无第二 TPipe / 条件 InitBuffer。
- 坑：`build_and_check.sh` 共用 `/tmp/vm3-build.lock`（flock 最长等 30min），多实例并行时只是排队，不是卡死；日志 tag 大小写敏感（已有 `W10C4` 与本实例 `w10c4` 是两套目录）。
- 限制：本地 CPU 仿真两档数值与其它 W10 变体/W8A10 基线完全一致，无法体现编译器对 `b` 的优化差异；「编译器对 b 的优化是根因」需真机对拍判定。
- 复现：按上面 4 条命令顺序执行即可，产物在 `instances/W10-C4/evidence/`。
