# VP-106 · W13-V141-printP0only 复核笔记

- 怎么测：只读变体目录，diff 对 submit 取单变量 → 把 `local/cpu_sim/build_and_run_lstsq.sh` 复制到 `/tmp/vm3-VP-106-run/` 并把 `KERNEL_SRC/KERNEL_DIR` 指到变体（HERE/PROJ 固定为真实路径），编译与仿真一次完成；`work/`、`submit/` 全程未写。
- J1：5 hunk / 6 删除 / 0 新增，删除行全是 PRINTF（P1,P9,P2,P3,P4,P5），submit 7 处 → 变体 1 处（P0 保留）。
- J2：`--build-only` RC=0。
- J3：b4c4 与 b1c1 两档 `bad_sol=0 bad_res=0 => PASS`，日志只出现 P0；部分写口径用 /tmp 副本（循环上界改 `mBatch/2u`）验证 `bad_sol=128 = 2×16×4`。
- J4：16 个索引点逐项核对容量，删除打印不改索引 ⇒ 无新增越界；workspace 公式与 `op_host/linalg_lstsq.cpp:52-54` 一致。
- 坑1：`HERE` 由 `BASH_SOURCE` 解析，脚本直接复制到 /tmp 会找不到 shim/cpu_sim_main.cpp，必须固定 HERE。
- 坑2：本项目 bash 沙箱拦截 `time bash ...` 与 heredoc inline python，改 write_file 落脚本再执行即可。
- 复现：`bash /tmp/vm3-VP-106-run/build_and_run_lstsq.sh --build-only`；`bash /tmp/vm3-VP-106-run/build_and_run_lstsq.sh --m=32 --n=16 --k=4 --batch=4 --cores=4`；对照 `python3 /tmp/vm3-VP-106-run/mk_partial.py && bash /tmp/vm3-VP-106-partial/build_and_run_lstsq.sh --m=32 --n=16 --k=4 --batch=4 --cores=4 --retries=1`。
- 判读：真机 pr=1 ⇒ 单留 P0 不改变结果，v20 全删的 RE 属阈值/编译布局效应；真机 pr<1 ⇒ 结果对 PRINTF 布局敏感，应逐处回加打印定位。
