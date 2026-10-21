# VP-603 · L3 Axpy 向量化移植到 V228

- 做法：`cp -r W20-V228-colscale-lastslot/code → lstsq/work/W24-V603-vecaxpy/code`，再用 `evidence/01-port_script.py` 做 3 处替换：① `evS/evV = EVENT_ID3/ID4`；② QR 每列开头 `ubV[0,mA)` 清零（V240 原样）；③ 3a/3b 的 `ubC[i]-=ubV[i]*w` 标量循环 → `SetFlag S_V + Axpy(ubC,ubV,-w,mA) + SetFlag V_MTE3`。diff 变化行 30（门槛 ≤40），op_host/CMakeLists 与 V228 逐字节相同。
- 编译：`bash tools/build_variant.sh <code> VP-603 --build-only` → rc=0；执行入口完整命令编译通过，运行阶段 FAIL，但与 V228 基线的 result 行**逐字相同**（`sol_worst_rel=1.000e+00 margin=9815.568 bad_sol=1`，res `margin=245.872 bad_res=1`）。去掉 `lastslot 置 nk-1=0` 的对照探针在 m32n16b2 下 PASS（bad_sol=0/bad_res=0）⇒ bad_sol=1 是 V228 设计特性（置 0 与 fp64 golden 不符），非移植引入。
- bit 对比：`cpu_sim_main.cpp` 不落盘，用 `evidence/05a/05b` 注入 `VP_DUMP` 的 main（/tmp 副本，不动项目树）dump solution+residuals；V228 vs V603 `cmp` 完全一致：batch=1 1040B md5 `1db025a3…`、batch=2 2080B md5 `11771b41…`、m32n16b2 544B md5 `4c0d01fa…`，float 元素差异 0。
- 32B 对齐：本地 `CheckTensorAlignment` 真的生效（`ASCENDC_CPU_DEBUG=1` ⇒ `ASCENDC_DEBUG_ASSERT=ASCENDC_ASSERT` ⇒ `raise(SIGABRT)`，且按 UB 内偏移判 32B）。负向对照 `Axpy(ubC[1], …)` 立即 SIGABRT：`must align with 32 bytes, current start address is 4708`（4708%32=4）；正变体 offset=0、mA×4=512B 通过 ⇒ 不触发对齐断言。
- 坑1：本地 `wall_ms` 里 V603 ≈2× 基线（8.7s vs 4.1s），是 CPU 仿真 V 单元 + 每列 mA 清零的开销，**不可当性能判据**；time≥20% 只能真机测，本实例不提交。
- 坑2：tikicpulib 的 `vaxpy` 是仿真实现，逐位相同 ≠ 真机向量 FP 路径与标量路径逐位一致（同向结论见 KB `shared:tikicpulib-no-perf-or-numerics-gate`）。
- 复现：`evidence/05b-builddump.sh <code> <tag>` → `/tmp/vm3-VP-603-dump-<tag>/app_cpu`，`VP_DUMP=… ./app_cpu --m=128 --n=64 --k=4 --batch=1 --cores=1 --retries=1`；对比记录 `evidence/07-bitcompare.txt`，对齐日志 `10/11`，基线/去 lastslot 对照 `09/12`。
