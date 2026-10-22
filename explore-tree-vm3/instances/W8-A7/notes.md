# W8-A7 UB 分配审计

- 变更：仅在工作副本 `work/W8-A7-ub-audit/code/op_kernel/linalg_lstsq.cpp` 的 `tSol` InitBuffer 之后新增审计块（打印 tRow/tT/tCol/tC/tV/tX/tSol 7 个 buffer 的申请字节与总和），未改任何分配参数。
- 编译/运行：`bash /tmp/vm3-lane/build_and_check.sh <V> w8a7`，b4/b3 均出现 `[3/3] 运行`，无 `error:`/`undefined reference`，本地对拍 b4 PASS、b3 PASS。
- 实测 UB：b4(m16n8k4) 逐项 288/288/96/96/96/96/160 → sum=1120B；b3(m32n16k4) 544/544/160/160/160/160/288 → sum=2016B；上限 196608B，over=0。
- 核对：逐项相加与打印总和一致（1120、2016），无重复计数/漏计；每块均含 +32B 余量，与 InitBuffer 参数逐一对齐。
- 结论：UB 占用仅 0.57%（b4）/1.03%（b3），**远未逼近上限**，账目自洽 ⇒ 假设「UB 总量逼近上限或记账错误可解释删 PRINTF 即 RE」被否定。
- 复现：`cd /home/wzh/go/cannjudge/lstsq && diff -u submit/code/op_kernel/linalg_lstsq.cpp work/W8-A7-ub-audit/code/op_kernel/linalg_lstsq.cpp`；`python3 tools/compliance_check.py work/W8-A7-ub-audit/code`；`bash /tmp/vm3-lane/build_and_check.sh /home/wzh/go/cannjudge/lstsq/work/W8-A7-ub-audit w8a7`。
