# C-03 · TPipe/TBuf 作用域限定到每 batch

- 怎么测：`cp -r work/v13-mixguard/code /tmp/vm3-C-03-lane/variant/code`；把 `Process()` 里 TPipe + 7×TBuf + 7×InitBuffer + 7×LocalTensor 整体搬进 `for(b...)` 内的 `{}` 作用域；只改 op_kernel/linalg_lstsq.cpp（SolveOne 一字未动）。
- 合规：`cd /home/wzh/go/cannjudge/lstsq && pyvenv/bin/python tools/compliance_check.py /tmp/vm3-C-03-lane/variant/code` → rc=0，红线 0 违规；`grep -c PRINTF` = 7。
- 本地两档：`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-03-lane/variant c03` → `[c03/b4] PASS`（sol 2.119e-06 / res 2.408e-07）、`[c03/b3] PASS`（sol 2.086e-05 / res 1.718e-07）。日志 /tmp/vm3-lane/c03-{b4,b3}.log。
- 坑1：build_and_check.sh 的 b4/b3 都是 batch==cores ⇒ 每核只跑 1 个 batch，跨 batch 路径根本没被走到。补跑 `--batch=4 --cores=2`（每核 2 轮）才真正执行"每轮重建"，结果 PASS 且与基线数值逐位一致。
- 坑2：本地 tikicpulib 功能仿真对 TPipe/TBuf 生命周期不敏感——基线（每核构造一次）在 cores=2 下同样 PASS、数值相同（evidence/base-b4-c2.log）。故本地 PASS 只能排除"作用域化改动破坏语义/编译"，不能证实/证伪真机 507035 假设，需真机 batch>usedCores 信号。
- 复现：见上两条命令；diff 见 instances/C-03/evidence/diff.patch（79 行，+33/-30）。
