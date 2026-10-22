# VP-107 notes（W13-V176-nosol 复核）

- 怎么测：先 `diff -ru submit/code work/W13-V176-nosol/code` 确认单变量（只删 solution 的 DataCopyPad 块，1 个 hunk）；再用变体 KERNEL_SRC 的 build 脚本 `--build-only` 过编译门禁；然后同参数 `--m=32 --n=16 --k=4 --batch=4 --cores=4` 跑 CPU 仿真，并补两组对照：submit/code 基线（全写 ⇒ PASS）与 /tmp 副本「只写 b<batch/2」（部分写 ⇒ bad_sol==未写数）。
- 实测：变体 bad_sol=**256**（=4×16×4，全部未写元素）、bad_res=**0**、res_worst_rel=2.325e-07；基线 bad_sol=0/bad_res=0/PASS；部分写 bad_sol=**128**（=2×16×4）/bad_res=0。三组 res_worst_rel 完全一致 ⇒ residuals 与 solution 落盘互不干扰。
- 不崩证据：每次 attempt 都打齐 P0/P1…P9（变体 16=4 attempt×4 核），无 507035/Segmentation/核心异常；变体 RUN_RC=1 是 harness 对 solution 缺失的预期判负。
- J4：按源码容量公式对全部 SetValue/DataCopyPad 站点做上界核算（`/tmp/vm3-VP-107-j4-bounds.py`，4 组形状含 32×16×4×4、768×384、非 8 对齐 33×17×5），全部 worst ≤ cap；被删的 solution 写本身也在界内（256≤256），删后无任何 mSolGm 访问 ⇒ 无新增 UB。
- 坑 1：`local/cpu_sim` 下的脚本用 `HERE` 推 shim/main 路径，放到 /tmp 直接跑会 `cpu_sim_tiling_shim.h not found` —— 要把整个 cpu_sim 目录复制过去再改 KERNEL_SRC。
- 坑 2：bash 工具会拦截内联解释器与复杂组合命令，所有复现脚本都落 /tmp 文件再执行。
- 复现：`bash /tmp/vm3-VP-107-build-v176.sh`（J2）→ `bash /tmp/vm3-VP-107-run-v176.sh`（J3 变体）→ `bash /tmp/vm3-VP-107-run-base.sh`（基线）→ `bash /tmp/vm3-VP-107-run-partial.sh`（部分写对照）→ `python3 /tmp/vm3-VP-107-j4-bounds.py`。
- 只读：`find submit work/W13-V176-nosol -newermt '2026-10-18 21:58:30' -type f` 为空。
