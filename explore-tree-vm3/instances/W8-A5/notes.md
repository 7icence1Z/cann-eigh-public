# W8-A5 · GetBlockNum 作为权威块数（variant: W8-A5-blk-authority）

- 怎么测：以 `submit/code/op_kernel/linalg_lstsq.cpp` 为基线 `diff -u` 到 `work/W8-A5-blk-authority/code/...`：仅 1 hunk（`blk >= mUsed`→`blk >= mBatch`；步长改 `GetBlockNum()` 且 `bnRaw==0 → step=1`）。
- 合规：`pyvenv/bin/python tools/compliance_check.py $V/code` → rc=0，4 文件规则1/2/3 全 0。
- 编译运行：`bash /tmp/vm3-lane/build_and_check.sh $V w8a5` → b4/b3 均 rc=0，两日志第 3 行 `[3/3] 运行`，`error:` 与 `undefined reference` 各 0 次。
- 对拍（不作判据）：b4 PASS（sol 2.119e-06 / res 2.408e-07），b3 PASS（sol 2.086e-05 / res 1.718e-07）；`grep -c PRINTF` = 7。
- 坑1：任务书入口 `work/W8-a5` 不存在，实际是 `work/W8-A5-blk-authority`（大小写+后缀不同）；未建副本，直接在真实 variant 目录跑。
- 坑2：CPU 仿真中 `GetBlockNum()` 恒等于 usedCores（b4=4、b3=3），真机 MIX 的 AIC/AIV 块数差异无法复现 → 因果只在机制层成立。
- 坑3：基线注释仍主张 usedCores 是唯一权威块数，与新实现相反；改注释会产生额外 hunk 判 FAIL，故保持原样。
- 复现：`V=/home/wzh/go/cannjudge/lstsq/work/W8-A5-blk-authority; cd /home/wzh/go/cannjudge/lstsq; diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp; pyvenv/bin/python tools/compliance_check.py $V/code; bash /tmp/vm3-lane/build_and_check.sh $V w8a5`
