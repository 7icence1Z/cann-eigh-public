# W8-A4 真机打印 tiling 全字段

- 变体：`work/W8-A4-echo-tiling`（在 P0 PRINTF 之后新增一条 P0b，打印 used/mp/offEnd/nk/total；不改逻辑）。
- 测法：`diff -u submit/... $V/...` 确认只有 1 个 hunk（+3 行）；`compliance_check.py $V/code` 退出 0；`build_and_check.sh $V w8a4` 跑 b4(16,8,4,batch=4,cores=4) 与 b3(32,16,4,batch=3,cores=3)。
- 对比口径：host 写入值取 `cpu_sim_main.cpp:203-204` 的 `td`（并落成日志 `[cfg]` 行），kernel 读取值取每核 `P0`/`P0b` 的 AscendC::PRINTF。
- 结果：b4 全部 4 核 `m=16 n=8 k=4 batch=4 used=4 blkNum=4`；b3 全部 3 核 `m=32 n=16 k=4 batch=3 used=3 blkNum=3`，与 host 写入值逐字段相等。
- 派生字段自洽：mp=alignUp8(m)（16/32）；offEnd=2*(n+k)*mp*batch（1536/3840）；nk=n*k（32/64）；total=n*k*batch（128/192）。
- 编译/运行：两份日志均含 `[3/3] 运行`，无 `error:`/`undefined reference`；仿真对拍 b4/b3 均 PASS（仅记录，不作判据）。
- 坑：比较脚本第一版把 blk（核号）误当 used 断言，导致假 MISMATCH；修正为 blk 集合==0..used-1 后通过。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W8-A4-echo-tiling/code/op_kernel/linalg_lstsq.cpp | tee /tmp/w8a4-diff.txt; python3 tools/compliance_check.py work/W8-A4-echo-tiling/code; bash /tmp/vm3-lane/build_and_check.sh /home/wzh/go/cannjudge/lstsq/work/W8-A4-echo-tiling w8a4`
