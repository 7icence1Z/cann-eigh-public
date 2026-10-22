# 目标卡 · C-09

- 假设：问题出在“循环第二次进入 SolveOne”；若每个核只处理 1 个 batch（无循环），则可避免第二次进入
- 判据：

```
1) 改动要求：把 batch 循环整体替换为单次调用：`const uint32_t blk = (uint32_t)AscendC::GetBlockIdx(); if (blk >= mUsed) { return; } if (blk < mBatch) { AscendC::PRINTF("P1 solve b=%d\n", (int32_t)blk); SolveOne(blk, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol); AscendC::PRINTF("P9 done b=%d\n", (int32_t)blk); }`；CHANGELOG 必须注明前提：host 的 SetBlockDim=min(batch,cores)，平台 batch<=cores 时等价，若 batch>blockDim 会漏 batch
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error）；不得改数值算法（tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c09`，输出中 `[c09/b4] ... => PASS` 与 `[c09/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
