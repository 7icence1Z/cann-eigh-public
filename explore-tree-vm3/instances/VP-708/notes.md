# VP-708 · B5 BT(QᵀB) 区写前清零

- 基线 `work/W32-V712-nonzero-clear/code` → 变体 `work/W34-VP-708-bt-clear/code`，只改 `op_kernel/linalg_lstsq.cpp`，单 hunk 新增 10 行（`evidence/diff.patch`）。
- 插入点：`SolveOne` 内第 2 节「转置 B -> BT」注释**之前**（基线 L246）。坑：任务书写的「PRINTF("P3 TB ok") 之前」= L270，位于第 2 节转置**写完之后**，插那里会把刚写好的 BT 抹掉。
- 代码：`Duplicate(ubCol,0.0f,mMp)` + `for cc<mK: DataCopyPad(mWs[btBase+cc*mMp], ubCol, cpColSc)`，复用 1b 节已定义的 `cpColSc(1,colBytes,0,0,0)`；`evW/evD` 事件对与 1b 节同款。任务书里的 `mPa` 在代码中不存在，按列 stride `mMp`（含尾部 padding）整段覆盖。
- 判据结果：两 shape `[summary] PASS`（n=16k=1 / n=64k=8，bad_sol=0 bad_res=0）；compliance r1+r2=0；`--build-only` REAL_RC=0。
- zero-diff：`/tmp/vm3-VP-708-zero` 下复制一份 cpu_sim_main（加 `--zero/--dump`，不动项目树），两 shape 下 baseline 与 variant 的 solution/residuals/整个 workspace **逐位一致**（md5 相同、解全 0）。非零输入 batch=2 也逐位一致——因为 harness 每轮 `memset(wsGM,0)`，BT 残留本地不可复现，故 nk-1 收益只能由真机判定。
- 复现：`bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-708-bt-clear/code VP-708 --m=64 --n=64 --k=8 --batch=1 --cores=1`；zero-diff 见 `evidence/zero-diff.log`。
