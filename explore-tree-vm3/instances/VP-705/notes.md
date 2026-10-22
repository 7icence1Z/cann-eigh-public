# VP-705 · c2 剩余 12 个元素级定位（0 额度）

- 怎么测：harness 无 `--dump`，故把 `local/cpu_sim/` 整目录复制到 `/tmp/vm3-VP-705/cpu_sim`（只改 /tmp 副本），在 `cpu_sim_main.cpp` 的 bad_sol 统计里收集 `(sol_idx,row,col,got,want,rel,over=err/lim)`，循环末按 col 分组并写 json/hist（阈值仍 ATOL=RTOL=1e-4；patch 见 `evidence/cpu_sim_main-element-dump.patch`）。
- 跑法（每档 cond 一次 launch≈123s，峰值内存 1-2GB，batch=1 安全）：
  `cd /tmp/vm3-VP-705/cpu_sim && LSTSQ_KERNEL_SRC=/home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-705/out6 LSTSQ_ELEM_DUMP=$PWD/../../verimode3/instances/VP-705/evidence/c2-mismatch.json LSTSQ_HIST_DUMP=.../c2-hist.txt bash build_and_run_lstsq.sh --m=320 --n=256 --k=12 --batch=1 --cores=1 --seed=7 --retries=1 --cond=1e6`
- 坑 1：harness 默认数据 `cond=1e2` 在 m=320 n=256 上 bad_sol=0（margin 0.337），cond=1e3 仍 0（0.826）⇒ 平台 c2 的 12 个失配在本地默认数据下**复现不出**，必须抬 cond 才有失配样本；实测 cond=1e4 出 2 个（col2/col3）、cond=1e6 出 4 个（col0/2/3/9），全部 `same_column=false` ⇒ 假设否证。
- 坑 2：`build_variant.sh` 内 `HERE` 固定指向项目树 cpu_sim，自定义 main.cpp 只能靠 /tmp 副本 + `LSTSQ_KERNEL_SRC` 覆盖，不能改项目树。
- 坑 3：`--retries` 默认 4，FAIL 时会重复 4 次 launch（每次 123s），定位时 `--retries=1`。
- 变体：`work/W34-VP-705-c2-localize/code` = V712 基线 + 只改 `op_kernel/linalg_lstsq.cpp` 一处（3b 的 QᵀB 内积 `tsum_add(w,wC,V*C)` → `tsum_mul(w,wC,V,C)`，与 3a 对齐），`diff -ruN` 1 文件 1 hunk。
- 复现判据：`bash /home/wzh/go/verimode3/tools/build_variant.sh .../W34-VP-705-c2-localize/code VP-705 --m=64 --n=16 --k=1 --batch=1 --cores=1`（PASS）、`... --m=64 --n=64 --k=8 ...`（PASS）、`python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py .../code`（规则1+2=0）、`... --build-only`（REAL_RC=0）。
