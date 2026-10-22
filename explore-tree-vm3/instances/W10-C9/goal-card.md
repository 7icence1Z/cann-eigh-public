# 目标卡 · W10-C9

- 假设：DataCopyPad 的 pad 行为是根因
- 判据：

```
1) 差异审查：`diff -u /home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp` 只能出现本 VP 规定改动。
2) 合规：`python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py $V/code` 退出码 0。
3) 编译：`bash /tmp/vm3-lane/build_and_check.sh $V w10c9`；两份日志含 `[3/3] 运行` 且无 `error:`/`undefined reference`；本地对拍仅记录。
4) 禁项：`grep -c "SyncAll" $V/code/op_kernel/linalg_lstsq.cpp` 必须为 0（本轮禁 SyncAll/第二 TPipe/条件 InitBuffer）。
5) 落盘 instances/W10-C9/result.json（含 variant）+ notes.md + evidence/。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：8 分钟
