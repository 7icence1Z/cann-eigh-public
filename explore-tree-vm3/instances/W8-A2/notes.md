# W8-A2 notes（variant: W8-A2-sol-align）
- 测试对象：`/home/wzh/go/cannjudge/lstsq/work/W8-A2-sol-align`；任务书给的 `work/W8-a2` 不存在，按判据 5 的 variant 名定位到实际目录。
- 对齐改动核验：kernel 新增 `mSolSeg=alignUp(n*k,8)`、`mOffSol`；SolveOne 的 solution 写 `mWs[mOffSol+b*mSolSeg]`；Process 重构为 `blk<mUsed` 才计算，`SyncAll<true>()` 后 `blk==0` 把各 batch 汇总到 UB 并从 `mSolGm[0]` 按 CH=8192 float 分块写出；host workspace 追加 `solSeg*batch` 段。
- diff：kernel 84 行/5 hunk（+39/-7），host 13 行/1 hunk；无规定外的功能性改动，`(void)solBase` 是同 hunk 内弃用变量清理。
- 合规：`python3 tools/compliance_check.py work/W8-A2-sol-align/code` → exit 0，规则 1/2/3 全 0。
- 编译/运行：`bash /tmp/vm3-lane/build_and_check.sh <abs V> w8a2` → b4、b3 均 `[3/3] 运行`、rc=0、无 `error:`/`undefined reference`；本地对拍 b4 sol_worst_rel=2.119e-06、b3 sol_worst_rel=2.086e-05，均 PASS（仅记录，不作判据）。
- PRINTF：`grep -c PRINTF .../op_kernel/linalg_lstsq.cpp` = 7。
- 复现命令：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W8-A2-sol-align/code/op_kernel/linalg_lstsq.cpp; python3 tools/compliance_check.py work/W8-A2-sol-align/code; bash /tmp/vm3-lane/build_and_check.sh $PWD/work/W8-A2-sol-align w8a2`
- 坑：build 脚本的 tag 用 `w8a2` 才生成判据要求的 `/tmp/vm3-lane/w8a2-b{4,3}.log`（大写 tag 不会覆盖）。
- 边界：未调用平台提交接口，未改动其它实例目录；原始日志已复制到 `evidence/`。
