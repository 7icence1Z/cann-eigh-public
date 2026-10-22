# VP-108 notes（W13-V180-nores 复核）

- 怎么测：只读比对 `submit/code` 与 `work/W13-V180-nores/code`；用变体 KERNEL_SRC 的
  `local/cpu_sim/_tmp_build_W13-V180-nores.sh`（与主脚本仅 KERNEL_SRC/KERNEL_DIR 两行差异）
  先 `--build-only`，再跑 32x16x4/batch4/cores4，另加 m==n、单核两组对照。
- J1：唯一差异文件 `op_kernel/linalg_lstsq.cpp`，只新增 3 行（`#if 0` L293、注释、`#endif` L332），
  0 删除；全文件再无其它条件编译指令 ⇒ 单变量成立。
- J2：build-only RC=0（产物 `/tmp/vm3-VP-108-build`，未污染项目树）。
- J3：主测 bad_sol=0（solution 全写全对，worst_rel=2.086e-05, margin=0.050）、
  bad_res=16 == batch*k = 未写元素数（residuals 被整体跳过，GM 保持 memset 0）；
  m==n 对照 PASS（bad_sol=0/bad_res=0）；单核 batch=1 对照 bad_sol=0、bad_res=4。
  因此「solution 侧不变」在本地成立，真机 pr 仍需按 J5 条件判读。
- 坑：该 harness 对 rGM 先 memset 0，故“未写”表现为 got=0 vs want>0（不是 NaN 哨兵）；
  `--cores` 只影响分核，batch=1 时与 cores 无关。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-108-build \
  bash local/cpu_sim/_tmp_build_W13-V180-nores.sh --m=32 --n=16 --k=4 --batch=4 --cores=4`
- 纪律：未改 work/ 与 submit/（mtime 未变），未调用任何提交接口。
