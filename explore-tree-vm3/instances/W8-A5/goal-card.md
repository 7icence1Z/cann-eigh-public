# 目标卡 · W8-A5

- 假设：失败与 tiling 的 usedCores 读错有关
- 判据：

```
0) 规定改动：`if (blk >= mUsed)` 改为 `if (blk >= mBatch)`，循环步长改用 `GetBlockNum()`（含 0 保护）；只此两处
1) 差异审查：`diff -u /home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp`
   只能出现本 VP 规定的那几处改动；出现任何额外 hunk ⇒ FAIL。把 diff 行数写进 evidence。
2) 合规：`python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py $V/code` 退出码必须为 0。
3) 编译通过：`bash /tmp/vm3-lane/build_and_check.sh $V w8a5`
   要求 /tmp/vm3-lane/w8a5-b4.log 与 -b3.log 都出现 `[3/3] 运行`，且不含 `error:` / `undefined reference`。
   本地对拍 PASS/FAIL 只作为 evidence 记录，**不作判据**（探针变体本来就会 FAIL）。
4) PRINTF 条数：`grep -c PRINTF $V/code/op_kernel/linalg_lstsq.cpp` >= 1。
5) 落盘：`instances/W8-A5/result.json` 含 `"variant": "W8-A5-blk-authority"`、verdict、evidence>=3 条；
   `instances/W8-A5/notes.md` 3~10 行；原始日志放 `instances/W8-A5/evidence/`。
任一不满足 ⇒ FAIL，并在 evidence 指出首个失败点。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：10 分钟
