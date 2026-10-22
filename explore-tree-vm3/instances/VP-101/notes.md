# VP-101 复核笔记（W13-V40-b01：b0+b1 两次进入 SolveOne）

- 怎么测：先 `diff -ru submit/code work/W13-V40-b01/code` 人工核对单变量（1 hunk，仅 Process() 的 block/batch 分发）；再跑变体 wrapper `_tmp_build_W13-V40-b01.sh --build-only`（rc=0）；然后用 `--m=32 --n=16 --k=4 --batch=4 --cores=4` 跑 CPU 仿真观察 bad_sol/bad_res；最后跑 `--batch=2` 全写对照并做 UB/GM 索引上界静态核算。
- 关键结果：batch=4 时 bad_sol=128 == (4-2)*16*4（未写 b=2,3），bad_res=8 == (4-2)*4；日志只在 b=0/1 打印 P2-P5，blk=1..3 打印 P0 后返回；4 次 attempt 数值一致且不崩。batch=2 时 PASS（bad_sol=0，worst_rel 3.5e-06），说明两次连续进入 SolveOne 本身不坏。
- 坑 1：主脚本 `build_and_run_lstsq.sh` 的 KERNEL_SRC 硬编码 submit/code，必须用变体 wrapper；wrapper 与主脚本只差 KERNEL_SRC/KERNEL_DIR 两行（已存 diff 依据）。输出目录用 `LSTSQ_CPU_SIM_OUT`/`VM3_VP` 隔离，避免与其它实例并发互相覆盖。
- 坑 2：harness 会把 `usedCores` 夹到 `min(batch, cores)`，所以 `--batch=2 --cores=4` 实际 cores=2；这仍满足「全写 ⇒ PASS」对照。
- 坑 3：batch=4 那次进程退出码 1 是 harness 判 FAIL（bad_sol!=0）的正常返回，不是崩溃；日志末尾有 `[summary] FAIL（4 次重试后仍不达标）`。
- 复现：
  - `cd /home/wzh/go/cannjudge/lstsq/local/cpu_sim`
  - `VM3_VP=VP-101 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-101-build bash _tmp_build_W13-V40-b01.sh --build-only`
  - `VM3_VP=VP-101 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-101-build bash _tmp_build_W13-V40-b01.sh --m=32 --n=16 --k=4 --batch=4 --cores=4`
  - `python3 /home/wzh/go/verimode3/instances/VP-101/evidence/j4_index_bounds.py`
- 未提交、未改 work/ 与 submit/；只写 instances/VP-101/ 与 /tmp/vm3-VP-101-*。
