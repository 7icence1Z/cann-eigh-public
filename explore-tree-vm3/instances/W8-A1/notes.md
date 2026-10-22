# W8-A1 镜像探针（只写最后一个 batch）

- 变体目录：`/home/wzh/go/cannjudge/lstsq/work/W8-A1-mirror-last`（任务书里的 `work/W8-a1` 不存在，按 variant 名定位）。
- 测法：对 submit 基线做 `diff -u`（得到 2 个 hunk / 20 行，正好是 solution 外层 `if (b == mBatch - 1u)` 与 residuals `if (mA > mN && b == mBatch - 1u)`），再跑 compliance、`build_and_check.sh $V w8a1`、PRINTF 计数。
- 编译/仿真：b4 与 b3 两份日志都出现 `[3/3] 运行`，`error:`/`undefined reference` 计数均为 0；本地对拍 FAIL 属探针预期（只写最后 batch）。
- 判别证据：solution 缓冲区按 `b*n*k` 独立寻址。b4（batch=4, n*k=32）bad_sol=96=3*32，b3（batch=3, n*k=64）bad_sol=128=2*64；residuals 同理 bad_res=12=3*4 与 8=2*4。恰好只有最后一个 batch 区间正确，说明写入落在 `b*n*k` 偏移处而**未塌到同一地址**（若塌陷，最后 batch 的写会落在 base 0，实际正确数不会是最后一段）。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W8-A1-mirror-last/code/op_kernel/linalg_lstsq.cpp | wc -l`；`bash /tmp/vm3-lane/build_and_check.sh work/W8-A1-mirror-last w8a1`。
- 未提交平台（遵守单写者纪律）。
