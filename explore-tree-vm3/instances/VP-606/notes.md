# VP-606 notes（W33 · X2b 向量分支补 PipeBarrier）

1. 基线 = `lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp`（md5 204015026ef6…，只读不动；注意它与 `lstsq/submit/code` 不同版本，后者是 10-18 旧版，勿混）。
2. 插入点：门控 `if (mA >= 64u && mA < 256u)`（L308）内三处 —— Mul 前(L317)、ReduceSum 后(L330，该点 W27 已有一条 PIPE_ALL 在 L328，按任务书“三点各一条”再补一条，幂等)、if 块末紧接 Axpy 前(L333)。
3. 变异由 `variant/apply_x2b.py` 生成（锚点 assert 唯一 + 幂等）→ `variant/code/`；diff 仅 3 行 `+AscendC::PipeBarrier<PIPE_ALL>();` + 3 行注释，全部在门控块内 → `evidence/x2b-kernel.diff`。
4. 坑 1：判据“diff 只在 64..256 分支内”，但基线里 Axpy 在 if 块**外**（对所有 mA 有效）；为让 diff 严格落块内，第三条栅栏放在块末 `w = tau * ubRed.GetValue(0);` 之后而非 if 之后。功能等价，代价是与②语义重叠。
5. 坑 2：本地 harness 用 `LSTSQ_KERNEL_SRC` 指定变体源码、`LSTSQ_CPU_SIM_OUT` 隔离产物，不改 `submit/code`；不设隔离会被并发 lane 互相覆盖。复现：`cd /tmp/vm3-VP-606-x2b && LSTSQ_KERNEL_SRC=$PWD/code/op_kernel/linalg_lstsq.cpp LSTSQ_CPU_SIM_OUT=$PWD/build-variant VM3_VP=VP-606 bash /home/wzh/go/cannjudge/lstsq/local/cpu_sim/build_and_run_lstsq.sh --m=200 --n=50 --k=4`。
6. 两 shape（均满足门控 64<=mA<256）：`--m=64 --n=16 --k=4` 与 `--m=200 --n=50 --k=4`，变体 PASS（sol_worst_rel 2.492e-06 / 1.115e-04），基线同 shape 逐位相同；门控外 `--m=300 --n=64 --k=4` 亦逐位相同(3.010e-05) ⇒ 无外溢。
7. 诚实边界：tikicpulib 是功能仿真，不建模 AIC/AIV 乱序 ⇒ PASS 只证“补栅栏不改数值”，真机能否修 w 错未证；且 c2(0.9902→0.7513) 走 mA>=256 标量路径（树形归约误差），本变体对 c2 无望。
8. 变体未落 `lstsq/work/`（纪律只允许写 instances 与 /tmp），`submit_variant` 留空；如要入队：`cp -a instances/VP-606/variant/code /home/wzh/go/cannjudge/lstsq/work/W33-VP606-x2b-pipebarrier/code` 再用 `gate --variant W33-VP606-x2b-pipebarrier`。
