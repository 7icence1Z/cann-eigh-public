# W8-A9 镜像探针（只写 b==1）

- 变体：`/home/wzh/go/cannjudge/lstsq/work/W8-A9-mirror-b1`（任务书写的 `work/W8-a9` 不存在，用同名变体目录；result.json 记录该偏差）。
- 改法：仅两处 —— solution 写入块外层 `if (b == 1u)`（L281）、residuals 条件 `if (mA > mN && b == 1u)`（L293）；diff 20 行 / 2 hunk，无额外改动。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp`；`/home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code`；`bash /tmp/vm3-lane/build_and_check.sh $V w8a9`；`grep -c PRINTF $V/code/op_kernel/linalg_lstsq.cpp`。
- 结果：compliance rc=0；两份日志均有 `[3/3] 运行` 且无 `error:`/`undefined reference`；PRINTF=7。
- 对拍（仅记录）：b4 `bad_sol=96 bad_res=12`、b3 `bad_sol=128 bad_res=8`，4 次 attempt 稳定；14:54 与 15:01 两次独立构建数值一致。
- 同构判读：bad_sol 恰等于“总量 − 一个 batch 的 n*k”（96=128−32、128=192−64），bad_res 恰等于“总量 − k”（12=16−4、8=12−4）；`[sol dbg] got[0..3]=0 0 0 0` 说明 batch0 未写，而唯一写入 `b==1` 经 `solBase=b*n*k` 落在自身切片 —— b=1 写路径正确且与其它 batch 同构，0 分根因不在 batch 索引/切片。
- 坑：`work/W8-a9` 字面目录缺失，按 variant 名映射到 `W8-A9-mirror-b1`；else 直接 INCONCLUSIVE。
