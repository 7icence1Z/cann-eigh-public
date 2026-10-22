# W8-A8 · 每核只处理一个 batch

- 变体目录：`/home/wzh/go/cannjudge/lstsq/work/W8-A8-one-batch`（任务书里的 `work/W8-a8` 不存在，实际目录名带 `-one-batch` 后缀）。
- 改动：`op_kernel/linalg_lstsq.cpp:90` 的 `blk >= mUsed` 改为 `blk >= mBatch`，并把 `for (b=blk; b<mBatch; b+=mUsed)` 换成 `const uint32_t b = blk;` + 单次 `SolveOne`；diff 仅 1 个 hunk、22 行。
- 合规：`pyvenv/bin/python tools/compliance_check.py` rc=0，规则 1/2/3 违规均 0；PRINTF 计数 7。
- 编译/仿真：`bash /tmp/vm3-lane/build_and_check.sh <V> w8a8` 两配置均 rc=0，`w8a8-b3.log`/`-b4.log` 都出现 `[3/3] 运行`，无 `error:` / `undefined reference`，本地对拍双 PASS。
- 坑/结论边界：本地两档配置都是 `batch == cores`（4/4、3/3），基线本来每核就只跑一个 batch，`for` 循环体只执行一次 ⇒ 本地 PASS 不能区分"去掉循环"是否改变行为；本 VP 的真机判别需在 `batch > cores` 的用例上做。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W8-A8-one-batch/code/op_kernel/linalg_lstsq.cpp && bash /tmp/vm3-lane/build_and_check.sh work/W8-A8-one-batch w8a8`。
