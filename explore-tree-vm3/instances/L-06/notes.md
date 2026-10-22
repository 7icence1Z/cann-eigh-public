# L-06 笔记（mResGm 长度与 batch 索引）

- 静态读码：`linalg_lstsq.cpp:41` 长度 `k*batch`；`:78` b∈[0,batch-1]；`:321` 写索引 `b*k+c`，c∈[0,k-1] ⇒ 上界 `k*batch-1`，恰为末元素，**不越界**。
- 实测：把原仓 `submit/local` 复制到 `/tmp/vm3-L-06-clean`（kernel sha256=`9670b2b8…` 与原仓一致），harness 加不改语义的观测补丁（bound 打印/per-batch 打印/尾部 64 float 哨兵）。
- 命令：`LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-06-clean/build bash /tmp/vm3-L-06-clean/lstsq/local/cpu_sim/build_and_run_lstsq.sh --m=64 --n=32 --k=4 --batch=3`
- 结果：12/12 residuals ok=1，`res_worst_rel=1.564e-07`，`overwritten=0`，`[summary] PASS`；`--cores=3` 复核同样全对。
- 正对照：故意改成 `b*k+c+k` 后 `overwritten=4 first=12`、`bad_res=12`、FAIL ⇒ 检测手段有效，故 `overwritten=0` 是有效否证。
- 坑：`/tmp/vm3-L-06/lstsq` 旧副本的 kernel 被前人打了 `+mK` 偏移（灵敏度实验），不能直接当被测对象；必须从原仓重新 `cp -r`。另：shell 的 `for` 循环被 host 判为动态命令拦截，改用单命令。
- 结论：假设不成立，无需修法；该假设不是真机 507035 的根因。
