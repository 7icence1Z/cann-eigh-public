# W10-C9 验证笔记（solution 写出改 DataCopy）

- 实际 variant：`/home/wzh/go/cannjudge/lstsq/work/W10-C9-datacopy`（任务书写的 `work/C9-datacopy` 不存在，属命名漂移；未创建新目录、未改 work/）。
- 改动：`linalg_lstsq.cpp:282-289` 把单次 solution 写出的 `DataCopyPad` 改为条件分支——`(mN*mK)&7==0` 时用 `DataCopy(..., mN*mK)`，否则保留 `DataCopyPad`。diff 仅 1 个 hunk。
- 判据 1/2/4：diff 单 hunk；`compliance_check.py` rc=0；`grep -c SyncAll` = 0。
- 判据 3：`bash /tmp/vm3-lane/build_and_check.sh <V> w10c9` 走共享 flock，b4/b3 均 rc=0，日志含 `[3/3] 运行`，无 `error:`/`undefined reference`，本地对拍双 PASS。
- 坑/局限：两套本地配置 `mN*mK`=64/32 都是 8 的倍数，实际只覆盖新增的 `DataCopy` 分支；非对齐时 `DataCopyPad` 兜底分支本地未命中，真机 32B 对齐需另测。`solBase=b*mN*mK`，故 8 倍数条件下 GM 偏移也天然 8 元素对齐。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W10-C9-datacopy/code/op_kernel/linalg_lstsq.cpp`；`pyvenv/bin/python tools/compliance_check.py work/W10-C9-datacopy/code`；`bash /tmp/vm3-lane/build_and_check.sh work/W10-C9-datacopy w10c9`。
