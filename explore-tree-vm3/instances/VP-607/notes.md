# VP-607 notes（W33 · X2c：Mul 保留、ReduceSum 改标量累加）

- 改法（单一变量）：基线 `lstsq/work/W32-V712-nonzero-clear` 的 `code/op_kernel/linalg_lstsq.cpp`，只把 L325 的
  `AscendC::ReduceSum<float>(ubRed, ubMul, ubWork, (int32_t)len)` 换成 `float acc=0; for(i<len) acc += ubMul.GetValue(i); ubRed.SetValue(0, acc);`
  `Mul`(L316)、`PIPE_V` 屏障、尾部 `[mA,len)` 清零、`PIPE_ALL`、`w=tau*ubRed.GetValue(0)` 全不动 → diff 1 hunk / 1 文件。
- 本地仿真（tikicpulib，非真机）：两 shape 均 PASS，`bad_sol=0 bad_res=0`。
  变体 m64n16k1 `sol_worst_rel=7.406e-07`（基线 6.147e-07）；变体 m64n64k8 `sol_worst_rel=1.401e-04`（基线 2.978e-04，变体更准）。
- 代码形态：变体内 `grep -c 'ReduceSum<float>' = 0`（基线 1，另一处 L109 仅注释）；`Mul(ubMul,ubV,ubC,len)` 仍在；`compliance_check.py` 0 违规。
- 坑1：harness 用 `LSTSQ_KERNEL_SRC` + `LSTSQ_CPU_SIM_OUT` 隔离；日志名别用 `tr -d '- '`（`- ` 会被当选项报错，导致两 shape 日志互相覆盖）。
- 坑2：`ubRed` 只被 L332 读 `GetValue(0)`，故必须保留 `SetValue(0, acc)`（删了会读到脏值）；等价性依赖 L318-324 已把 `[mA,len)` 清零。
- 坑3：本地是功能仿真，真机「树形归约对 len/对齐敏感」无法复现；且标量 `GetValue` 逐元素读 UB（最多 256 次）本身是新性能风险，需真机确认。
- 复现：
  `cd cannjudge/lstsq/local/cpu_sim && LSTSQ_KERNEL_SRC=/home/wzh/go/cannjudge/lstsq/work/W33-V607-x2c-scalarreduce/code/op_kernel/linalg_lstsq.cpp LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-607-variant-build bash build_and_run_lstsq.sh --m=64 --n=64 --k=8`
- 产物：变体镜像 `lstsq/work/W33-V607-x2c-scalarreduce/code`（与 /tmp 副本 md5 一致 2c5a472b…），evidence/ 内留 diff.patch、variant cpp、4 份 run 日志。
