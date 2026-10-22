# 目标卡 · C-02

- 假设：SolveOne 被内联进 batch 循环导致的寄存器/栈分配在第二次迭代时失效；禁止内联可改变生成代码并可能规避
- 判据：

```
1) 改动要求：把 `__aicore__ inline void SolveOne(...)` 改为 `__aicore__ __attribute__((noinline)) void SolveOne(...)`；若 ccec 编译报错，则退为删除 `inline` 关键字（`__aicore__ void SolveOne(...)`），并在 CHANGELOG 记录实际方案与编译报错原文
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error，实测教训）；且不得改数值算法（不得动 tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c02`，输出中 `[c02/b4] ... => PASS` 与 `[c02/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies（若平台 pr 不变能排除什么）
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
