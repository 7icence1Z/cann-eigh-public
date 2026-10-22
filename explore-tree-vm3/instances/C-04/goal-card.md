# 目标卡 · C-04

- 假设：for 循环的代码生成（步长 mUsed 为运行时值）可能触发编译器缺陷；改 while + 显式计数器可改变代码形态
- 判据：

```
1) 改动要求：把 `for (uint32_t b = blk; b < mBatch; b += mUsed) { ... }` 改为 `uint32_t bCur = blk; while (bCur < mBatch) { PRINTF(P1); SolveOne(bCur, ...); PRINTF(P9); bCur += mUsed; }`；`if (blk >= mUsed) return;` 保留
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error，实测教训）；且不得改数值算法（不得动 tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c04`，输出中 `[c04/b4] ... => PASS` 与 `[c04/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies（若平台 pr 不变能排除什么）
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
