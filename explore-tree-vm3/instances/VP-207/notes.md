# VP-207 毒值观测探针（量级分桶 → time 侧信道）

- 底：`work/W16-V70-normV/code`；变体：`work/W17-V79-probe-sideband/code`（仅 `op_kernel/linalg_lstsq.cpp` 改 1 处）。
- 探针放在 `SolveOne` 末尾（residuals 段之后），仅 `b + 1u == mBatch` 执行：读 `ubX.GetValue(mN-1)`→4 桶→`iters∈{0,10000,20000,40000}`，循环体是真实 `DataCopyPad(mWs[atBase], ubCol, cpProbe)`（写已用完的 AT 区）。
- 复现：
  1) `bash tools/build_variant.sh <variant>/code VP-207 --build-only`（rc=0）
  2) `bash tools/build_variant.sh <variant>/code VP-207 --m=32 --n=16 --k=4 --batch=4 --cores=4`（sim_b4.log，PROBE 行在 probe_iters.log）
  3) 逐位对比：`/tmp/vm3-VP-207-dump.sh`（官方 harness 源码 + `SOL <i> <hex>` 打印，仅落 /tmp）分别跑 V70/V79 的 kernel.o，`diff` 两份 SOL 行为空。
- 坑 1：官方 `cpu_sim_main.cpp` 不打印 sol 数组，只有 `sol_worst_rel`；逐位证据必须靠 /tmp 侧补丁 harness（不改项目树）。
- 坑 2：CPU 仿真里 40000 次 DataCopyPad ≈ 28.6 s（wall_ms=28639.1），真机才是 ns 级；该耗时不能当侧信道标定值。
- 坑 3：`ubX` 在 residuals 段未被写，所以 `ubX.GetValue(n-1)` 就是回代后的最后解元素；探针读它不影响数值。
- 实测 b3：`vv=-76.69812774658203`（bits 0xc2996571）→ 桶 `>1.0` → `iters=40000`。
- J5 预期（3.64 ns/步）：0/10000/20000/40000 → 0 / 36.4 / 72.8 / 145.6 µs，相邻档差 36.4 µs（20k→40k 差 72.8 µs）。
- 真机未跑：任务书第四节禁止本实例调用提交接口，故 J5 只给映射表与时间差预期（无真机 time 样本）。
