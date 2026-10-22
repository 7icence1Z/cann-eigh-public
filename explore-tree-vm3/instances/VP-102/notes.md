# VP-102 复核笔记（W13-V43-unroll4）

- 做法：`diff -ru submit/code work/W13-V43-unroll4/code` 取唯一 hunk；再把 `build_and_run_lstsq.sh` 复制到 `/tmp/vm3-VP-102-bin/`，只改 `HERE`/`KERNEL_SRC`/`KERNEL_DIR` 指向变体（原脚本 `KERNEL_SRC` 硬编码 submit），不写 local/、work/、submit/。
- 编译：`LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-102-out bash /tmp/vm3-VP-102-bin/build_variant.sh --build-only` → rc=0。
- 行为：`--m=32 --n=16 --k=4 --batch=4 --cores=4` → bad_sol=0 PASS（两跑 1331.6 / 1647.1 ms）；`--batch=6` 也 PASS（展开 0-3 + 尾部循环）。
- 预期行为自证：/tmp 副本删掉尾部 `for (b=4..)` 跑 batch=6 ⇒ `bad_sol=128 = (6-4)*16*4`，确认 harness 的 bad_sol 就是"未写元素数"。
- J4：脚本 `j4_bounds.py` 按 m=32,n=16,k=4,batch=4,mp=32 核 14 项上界，全 OK（含 mWs 4607<=5120、mAinGm 2047<=2048、mBinGm 511<=512）。
- 关键坑：diff 只有 1 个 hunk，但 hunk 里除四段展开还新增 `if (blk != 0u) return;`，把原来的 `blk` 步进多核并行改成 blk0 单核做全部 batch ⇒ 不是单变量。
- 影响：submit 基线 431.8ms vs 变体 1331.6/1647.1ms（3.1~3.8x），pr 变化可直接由并行度 4→1 解释，**不能**归因于编译器代码生成 ⇒ 假设不成立，判 FAIL（J2/J3/J4 均通过）。
- 复现：见 `/tmp/vm3-VP-102-bin/{build_variant.sh,patch.py,j4_bounds.py}`；原始日志在 `instances/VP-102/evidence/`。
