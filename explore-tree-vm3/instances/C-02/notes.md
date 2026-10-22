# C-02 notes — SolveOne noinline
**怎么测**：`setup.sh` 从 `work/v13-mixguard/code` 建变体（`diff -r` 逐字节同）→ 只改 `op_kernel/linalg_lstsq.cpp:101` 为 `__aicore__ __attribute__((noinline)) void SolveOne(`（judge 首选方案，未退化删 inline：本地 rc=0、无 ignored-attribute 告警）→ compliance → `build_and_check.sh $V c02`（b4/b3 双 PASS）→ 补 `iter8_compare.sh`（batch=8/cores=4）。
**坑1**：本地是 `g++ -O0` CPU 仿真（`local/cpu_sim/build_and_run_lstsq.sh:65-69`），**不是 ccec**；`noinline` 在真机 tikcpp 是否被接受本地判不了，平台报错则退为 `__aicore__ void SolveOne(...)`（删 inline）。
**坑2**：官方两档 `batch==cores`（4/4、3/3），每核只跑 1 次 SolveOne，假设的“第二次迭代”结构性不出现 → 才补 iter8 档。
**坑3**：iter8 下 noinline 与 inline 数值**逐位相同**（`sol_worst_rel=9.267e-06`）⇒ CPU 仿真对假设零区分力；本地 PASS 只证“改动安全”，假设成立与否只能靠真机 pr。
**坑4**：编译串行闸门 `/tmp/vm3-build.lock`；额外实验显式持同一 flock，未绕过并发预算、未裸调模型通道、未做任何平台提交。
**复现（三行）**：
`bash /tmp/vm3-C-02-lane/setup.sh`
`cd /home/wzh/go/cannjudge/lstsq && pyvenv/bin/python tools/compliance_check.py /tmp/vm3-C-02-lane/variant/code`
`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-02-lane/variant c02`
