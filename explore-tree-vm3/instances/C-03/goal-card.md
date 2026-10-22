# 目标卡 · C-03

- 假设：TPipe/TBuf 跨 batch 复用时，第二次 InitBuffer 语义（或 UB 状态）导致生成代码失效；每 batch 在独立作用域内构造并析构可规避
- 判据：

```
1) 改动要求：把 Process() 里的 `TPipe pipe; TBuf tRow,tT,tCol,tC,tV,tX,tSol; InitBuffer(...); LocalTensor 取用` 整体移入 batch 循环体内的 `{ ... }` 作用域（每轮构造、出作用域析构）。若 UB 总量或编译报错，改为循环外声明 TPipe、循环内每轮 `pipe.Reset()`（若支持）或先 `pipe.Destroy()` 再重建；CHANGELOG 写明实际方案与依据
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error，实测教训）；且不得改数值算法（不得动 tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c03`，输出中 `[c03/b4] ... => PASS` 与 `[c03/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies（若平台 pr 不变能排除什么）
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
