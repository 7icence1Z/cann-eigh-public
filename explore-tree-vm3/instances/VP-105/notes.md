# VP-105 · W13-V150-divguard（回代除零保护）复核笔记

- 做法：只读复核。`diff -ru submit/code work/W13-V150-divguard/code` 确认单文件单 hunk（op_kernel/linalg_lstsq.cpp:270-273，除数换成带下溢保护的 `rjj`）。
- 编译：`LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-105-build bash local/cpu_sim/_tmp_build_W13-V150-divguard.sh --build-only` → rc=0（该 tmp harness 与主 harness 只差 KERNEL_SRC/KERNEL_DIR 两行）。
- 行为：`--m=32 --n=16 --k=4 --batch=4 --cores=4` → rc=0，bad_sol=0/bad_res=0，PASS；4 个 batch 均打印 `P5 sol ok`，共 256 元素全写（sGM 运行前清零，未写会计入 bad_sol）。
- UB：`/tmp/vm3-VP-105-audit/bounds.py` 用 4 个形状核对 7 个 UB buffer 的容量与最大索引，全部 OK；改动只用到 jj∈[0,n-1]；37x13x7 压力形状实跑 PASS、npuchk 无越界。
- 坑 1：harness 里 `if (err > lim)` 对 NaN 为 false → 本地仿真对 NaN 盲判。`--cond=1e40` 下基线输出 NaN 却 PASS，变体因保护把部分 NaN 变有限垃圾而 FAIL(bad_sol=16)，且仍残留 NaN。
- 坑 2：保护条件同时吞掉 NaN 与极小负值（负 rjj 被换成 +1e-30，符号翻转），不是严格的 |rjj|→1e-30 保号语义。
- 坑 3：`export VAR=...; bash ...` 形式被 host 拦截，改用 `VAR=... bash ...` 前缀。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-105-run bash local/cpu_sim/_tmp_build_W13-V150-divguard.sh --m=32 --n=16 --k=4 --batch=4 --cores=4`
