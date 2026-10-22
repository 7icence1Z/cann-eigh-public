# 目标卡 · W9-B2

- 假设：所有 batch 写同一地址；一次写可绕开 batch 偏移
- 判据：

```
1) 差异审查：`diff -u /home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp` 与 host 同名文件；只能出现本 VP 规定改动，额外 hunk ⇒ FAIL。
2) 合规：`python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py $V/code` 退出码 0。
3) 编译：`bash /tmp/vm3-lane/build_and_check.sh $V w9b2`；两份日志都含 `[3/3] 运行` 且无 `error:`/`undefined reference`；本地对拍只记录不作判据。
4) PRINTF 条数 >= 1。
5) 落盘：`instances/W9-B2/result.json`（含 `"variant": "W9-B2-onewrite"`、verdict、evidence>=3）+ notes.md + evidence/。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：8 分钟
