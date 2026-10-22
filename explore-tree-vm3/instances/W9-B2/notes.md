# W9-B2 单核 + UB 汇总 + 从 offset 0 一次写出

- 测法：对 `work/W9-B2-onewrite/code` 做 host/kernel 两份 diff 审查 → 合规门禁 → `build_and_check.sh`（b4=16x8x4x4、b3=32x16x4x3）。
- 结果：diff 仅 6+1 hunks（sol 写入 workspace 分段、4096-float UB 汇总、`mSolGm[0]` 一次写、host usedCores=1 与 workspace+solSeg）；合规 rc=0；两配置均 `[3/3] 运行`、无 `error:`/`undefined reference`、`[summary] PASS`；PRINTF=7。
- 坑 1：`build_and_check.sh` 只替换 kernel，**host 不参与 CPU sim 编译**；sim 的 `usedCores=min(batch,cores)`（`cpu_sim_main.cpp:204`），日志 `blkNum=3/4` 说明实际跑的是多核，本次构建未覆盖"单核"路径；正确结果来自"末核汇总全部 batch"。
- 坑 2：sim 的 `wsBytes` 仍按原布局（`cpu_sim_main.cpp:238`，仅 +1024 垫），未加 solSeg；实测未越界但余量仅 256B(b3)/512B(b4)，batch 增大即会越界。
- 坑 3：`solTotal>4096` 时汇总写出被静默跳过（本两尺寸 512/1536 不受影响）。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W9-B2-onewrite/code/op_kernel/linalg_lstsq.cpp`（host 同理）；`python3 tools/compliance_check.py work/W9-B2-onewrite/code`；`bash /tmp/vm3-lane/build_and_check.sh /home/wzh/go/cannjudge/lstsq/work/W9-B2-onewrite w9b2`。
