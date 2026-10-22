# W9-B5 · 每 batch 重建局部 GlobalTensor 基址

- 变体：`/home/wzh/go/cannjudge/lstsq/work/W9-B5-rebind-gt`（`W9-B5-rebind-gt`）。
- 改动（相对 `submit/code`，kernel 仅 3 hunk / host 0 改动）：`Init` 里存 `mSolAddr=(uint64_t)solution`；写 solution 时不再用 `mSolGm[solBase]`，而是新建 `AscendC::GlobalTensor<float> gSolB`，`SetGlobalBuffer((__gm__ float*)(mSolAddr + solBase*sizeof(float)), mN*mK)` 后写 `gSolB[0]`。
- 测法：`diff -u` 审查两份文件 → `compliance_check.py` → `build_and_check.sh $V w9b5`；脚本内含 b4(16x8x4 batch=4 cores=4) 与 b3(32x16x4 batch=3 cores=3) 两配置。
- 结果：compliance rc=0（规则 1+2 零违规）；build rc=0，两日志均含 `[3/3] 运行`、无 `error:`/`undefined reference`；b4 `bad_sol=0 bad_res=0 => PASS`，b3 `bad_sol=0 bad_res=0 => PASS`，各 batch 均打印 `P5 sol ok`（含多核并发块）。
- PRINTF：kernel 内 7 处（P0/P1/P2/P3/P4/P5/P9），满足 >=1。
- 坑：`build_and_check.sh` 全局串行锁 `/tmp/vm3-build.lock`，W9 三实例并发时会在 `flock` 处排队（本次正常获得）；日志被写到 `/tmp/vm3-lane/w9b5-{b3,b4}.log`，已复制进 `evidence/`。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && bash /tmp/vm3-lane/build_and_check.sh work/W9-B5-rebind-gt w9b5`。
