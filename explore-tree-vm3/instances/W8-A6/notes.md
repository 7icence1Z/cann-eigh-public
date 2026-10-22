# W8-A6 打印 32B 对齐余数 — notes

1. 测法：变体 `work/W8-A6-in-align/code` 由 submit 基线复制，仅在 P0 PRINTF（kernel 第 84-86 行）之后插入一条 `P0c mn8=%d mk8=%d nk8=%d mn=%d mk=%d`（第 87 行），取 `(m*n)%8`/`(m*k)%8`/`(n*k)%8`，不改任何逻辑。
2. 差异审查：`diff -u` 输出共 10 行、1 个 hunk、+1/-0 行；整树 `diff -ru submit/code $V/code` 同样只有这一处（evidence/diff-tree.txt 11 行）。
3. 合规：`pyvenv/bin/python tools/compliance_check.py work/W8-A6-in-align/code` 退出码 0，规则1/2/3 违规均为 0。
4. 编译：`bash /tmp/vm3-lane/build_and_check.sh $V w8a6`，b4/b3 两份日志第 3 行均为 `[3/3] 运行`，全文无 `error:`/`undefined reference`；本地对拍 b4/b3 均 PASS（只记录，不作判据）。
5. PRINTF 计数：`grep -c PRINTF` = 8（>=1）。
6. 观察：本机两档形状 mn8=mk8=nk8=0（b4: m*n=128、m*k=64；b3: m*n=512、m*k=128），float 元素乘积为 8 的倍数 ⇒ 恰好 32B 对齐，本地形状天然无法暴露非对齐，假设只能靠真机 P0c 打印判定，故 `hypothesis_status=pending-device`。
7. 复现：`V=/home/wzh/go/cannjudge/lstsq/work/W8-A6-in-align && diff -u /home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp | wc -l` → 10；再跑 `compliance_check.py $V/code`、`build_and_check.sh $V w8a6`、`grep -c PRINTF $V/code/op_kernel/linalg_lstsq.cpp` → 8。
8. 坑：build 脚本用 `/tmp/vm3-build.lock` 全局串行，8 实例并发时需排队；日志文件名跟随 tag（本实例必须用小写 `w8a6`）。
