# VP-602（W33 · C1 关闭 mA∈[64,256) 向量门控）notes

- 怎么测：把 W32-V712 的 `code/` 整树 `cp -r` 到 `/tmp/vm3-VP-602-code`，只把 `op_kernel/linalg_lstsq.cpp:308` 的 `if (mA >= 64u && mA < 256u)` 改成 `if (false)`（else 标量分支原样保留，可回滚），用 `LSTSQ_KERNEL_SRC` 让 harness 编译变体源码，基线/变体同一 harness 同参数跑。
- shape 取值（任务书未明写，按门控 mA 推断并实测校正）：shape1 `--m=64 --n=64 --k=8`（落向量区间，是 wall_ms 判据对象）、shape2 `--m=256 --n=64 --k=8`（落标量区间，作对照）；另加 `--m=128`（向量区）与 `--m=32 --n=32`（m<64 标量）锁作用域。
- 结果：变体 4 shape 全 PASS、bad_sol=0；shape1 wall_ms 12979.2→7577.8ms = **-41.6%**（判据要求 +30~80%，方向相反）⇒ 判据2 FAIL，判据1/3 满足，verdict=FAIL（已落 `result.json`）。**该 FAIL 属本地 wall_ms 代理失效，不等于「关闭门控不可行」**；变体已登记 `submit_variant=W33-V602-closevecgate` 供真机判崩因，但因 verdict=FAIL 不会被 `10agent-mode3-hook.sh submit` 选中（hook.sh:243-246 要求 verdict∈{PASS,INCONCLUSIVE} 且 artifacts 含 submit 字样）。
- 坑1：`tikicpulib` 是功能仿真，不提供性能计数；本实测里向量化分支反而慢 1.71x，与 VP-603『本地 wall_ms 不能当性能判据』一致 —— 判据2 的 wall_ms 代理在本地不成立，不能据此推真机性能。
- 坑2：`--m=32 --n=64` 会被 harness 拒绝（`[error] 要求 m>=n`），m<64 的点要用 `--m=32 --n=32`。
- 坑3：`instances/VP-602/evidence/` 里 2026-10-20 的旧文件（analyze_dump.py / diff_*_vs_V228.patch / sim_all.log 等）属 W24「lastslot two-float」旧结果，与本次无关；本次产物为 `diff_close_vecgate.patch`、`summary.md`、`{base,var}_*.log`。
- 复现：`BASE=/home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp; VAR=/home/wzh/go/verimode3/instances/VP-602/evidence/variant_linalg_lstsq.cpp; VM3_VP=VP-602 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-602-build-var LSTSQ_KERNEL_SRC=$VAR bash /home/wzh/go/cannjudge/lstsq/local/cpu_sim/build_and_run_lstsq.sh --m=64 --n=64 --k=8 --batch=1 --cores=1`（原 `/tmp/vm3-VP-602-code` 已被清理；用存证的 `variant_linalg_lstsq.cpp`（md5 89cf7fc2d32404e758215ace0b3ec548）重建，`diff -rq` 复验全树仅 `op_kernel/linalg_lstsq.cpp` 不同）。
- 未做：真机验证（本实例禁止提交）。若主控要在真机测崩因，对 W32-V712 施加 `evidence/diff_close_vecgate.patch` 登记新 variant，由 `submit/worker.py` 串行跑 c1/c3..c10 的 pr。
