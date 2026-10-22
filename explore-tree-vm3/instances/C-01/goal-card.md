# 目标卡 · C-01

- 假设：把 batch 循环展开成最多 4 个显式调用点（每个 batch 由独立调用点进入），可绕开编译器对“同一循环体被第二次进入”的错误代码生成
- 判据：

```
1) 改动要求：把 Process() 里 `for (uint32_t b = blk; b < mBatch; b += mUsed) { 原循环体 }` 改成：用宏 `LSTSQ_STEP(B)` 封装“if ((B) < mBatch) { PRINTF(P1); SolveOne((B), ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol); PRINTF(P9); }”，随后写 4 行 `LSTSQ_STEP(blk); LSTSQ_STEP(blk + mUsed); LSTSQ_STEP(blk + 2u*mUsed); LSTSQ_STEP(blk + 3u*mUsed);`，再保留一个从 `blk + 4u*mUsed` 起的兜底 for 循环（同样包 PRINTF）
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error，实测教训）；且不得改数值算法（不得动 tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c01`，输出中 `[c01/b4] ... => PASS` 与 `[c01/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies（若平台 pr 不变能排除什么）
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
