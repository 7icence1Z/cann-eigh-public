# W8-A10 · PRINTF 数量/位置扰动

- 变体：`work/W8-A10-print-stable`（任务书里的 `work/W8-a10` 不存在，实际目录名以 goal-card 的 `"variant": "W8-A10-print-stable"` 为准）。
- 改动：仅 `code/op_kernel/linalg_lstsq.cpp`，保留 P0，删 SolveOne 内 P2/P3/P4/P5 与循环内 P1、P9done，循环后新增一条 P9；PRINTF 7→2 条。
- 差异：`diff -u submit/... work/W8-A10-print-stable/...` 共 46 行、5 个 hunk，全部对应规定改动；`diff -rq submit/code $V/code` 仅该文件 differ。
- 合规：`pyvenv/bin/python tools/compliance_check.py $V/code` rc=0，规则 1/2/3 违规 0。
- 编译/运行：`bash /tmp/vm3-lane/build_and_check.sh $V w8a10` rc=0，b3/b4 日志第 3 行均为 `[3/3] 运行`，`error:`/`undefined reference` 命中 0。
- 结论：探针变体本地两配置均 PASS，指标与基线（c01，7 条打印）逐位相同（b3 2.086e-05/1.718e-07，b4 2.119e-06/2.408e-07），本地仿真未见结果随打印数量漂移。
- 复现：`bash /tmp/vm3-lane/build_and_check.sh /home/wzh/go/cannjudge/lstsq/work/W8-A10-print-stable w8a10`；日志见 `evidence/`。
