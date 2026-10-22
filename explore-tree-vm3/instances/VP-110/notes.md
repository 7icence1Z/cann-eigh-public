# VP-110 复核笔记（W13-V172-noinline）

- 怎么测：先 `diff -ru submit/code work/W13-V172-noinline/code` 确认单变量；再用变体脚本 `_tmp_build_W13-V172-noinline.sh --build-only` 过编译门禁；然后用同一脚本跑 `--m=32 --n=16 --k=4 --batch=4 --cores=4` 全写仿真。
- 部分写：原 harness 的 `td.usedCores` 恒等于启动核数，无法直接制造"某 batch 未写"。把 `cpu_sim_main.cpp` 复制到 `/tmp/vm3-VP-110-harness/` 加 `--launchcores`（只改 ICPU_RUN_KF 的块数）与 `--sentinel`（sGM 预填 -777，跑后统计残留），不触碰 work/ submit/。
- 结果：`--launchcores=1` → sGM_remaining=192、bad_sol=192；`--launchcores=2` → 128/128；`--launchcores=4` → remaining=0、bad_sol=0 PASS。计数律与"未写元素数"精确一致。
- J4：按源码公式枚举 6×5×5×4 组 (m,n,k,batch) 共 10120 项索引上界，0 违规；变体未动任何访存索引。
- 坑1：/tmp 探针直接跑会缺 `libruntime_common.so` / `libascend_hal.so`，必须 `source /home/wzh/go/ascend/cann/set_env.sh` 后再执行（run_partial.sh 已内置）。
- 坑2：`--build-only` 只编 kernel，跑 app 仍需走完整脚本或自备 LD_LIBRARY_PATH。
- 复现：`bash /home/wzh/go/cannjudge/lstsq/local/cpu_sim/_tmp_build_W13-V172-noinline.sh --m=32 --n=16 --k=4 --batch=4 --cores=4`；部分写：`bash /tmp/vm3-VP-110-harness/run_partial.sh --m=32 --n=16 --k=4 --batch=4 --cores=4 --launchcores=1 --sentinel=-777 --retries=1`。
- 未做平台提交（纪律：提交只由 submit/worker.py 串行执行）。
