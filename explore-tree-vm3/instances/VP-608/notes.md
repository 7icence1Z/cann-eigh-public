# VP-608（W33 · B3 列均衡 ubS 双字 + invS 位掩码守卫）notes

- 怎么测：`python3 evidence/01-make_variant.py <out>` 把 W32-V712 整树复制到 `<out>/code` 并打 6 处替换（helper `tprod/tinv2/f32_nonfinite`、tS 双字分配、段0 hi/lo、段1b 双字缩放+守卫、段4 双字反缩放+守卫）；变体落 `cannjudge/lstsq/work/W33-VP608-colff2word-invguard/code`，测试树另落 `/tmp/vm3-VP-608/code`（两树 `diff -rq` 一致）。
- 两 shape（任务书未指定，沿用 W33 同波口径）：`--m=64 --n=16 --k=1 --batch=1 --cores=1 --seed=7` 与 `--m=64 --n=64 --k=8 ...`；基线/变体各跑一遍。
- 结果：变体两 shape PASS、bad_sol=bad_res=0；64x64x8 `sol_worst_rel` 1.212e-04→6.451e-05（1.88x），64x16x1 逐位不变。
- 判据2 证据分两层：host 单测（`03-extract-and-test.py` 从变体源码原样抽取三个函数）证明双字倒数 relErr 3.5e-15（f32 4.5e-8）；kernel 注入自测（`04-guard-inject.py`，仅 /tmp 副本）把 `ubS[0]` 强置 NaN，段1b/段4 的 PRINTF 显示 `inv=1.0 invLo=0` 且整例仍 PASS。
- 判据3：`05-diff-scope.py` 解析 patch hunk 新行区间并与段标记比对，6 hunk 全归两段、段1/2/3/5 零改动（脚本可直接重跑）。
- 坑1：`ubS` 双字用**同一 LocalTensor 两段索引**（`ubS[mN+c]` 为 lo）而不是新增 TBuf——`SolveOne` 里反复 `InitBuffer` 会撞 UB（基线注释已记 507035），改签名又会把 diff 溢出两段。
- 坑2：消费者 `x*inv + x*invLo` 在 f32 输出端几乎看不出差别（48 样本只有 1 个更优），别拿单次乘积当双字收益证据；真正收益在段1b 改变 QR 输入后的整链。
- 坑3：`f32_nonfinite` 的位掩码式必须用 union 取 bits；注释里别写字面 `x!=x`（合规机检会误伤，VP-601 已踩）。
- 复现：`python3 evidence/01-make_variant.py /tmp/vm3-VP-608 && LSTSQ_KERNEL_SRC=/tmp/vm3-VP-608/code/op_kernel/linalg_lstsq.cpp LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-608-sim bash /home/wzh/go/cannjudge/lstsq/local/cpu_sim/build_and_run_lstsq.sh --m=64 --n=64 --k=8 --batch=1 --cores=1 --seed=7`
- 历史提示：`evidence/` 里 2026-10-20 的 `count_dma.py / j1-* / j2-* / j5-* / build-*.log` 属 W24 eigh「n 放大」旧验证点，与本次 B3 无关。
- 未提交：本实例不调用任何提交接口；`submit_variant=W33-VP608-colff2word-invguard` 交 `submit/worker.py` 串行真机判 c1/c3..c10 的 pr。
