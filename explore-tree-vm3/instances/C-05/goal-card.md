# 目标卡 · C-05

- 假设：PRINTF 是“能跑起来”的必要条件（删除即 RE），说明其副作用是改变代码布局；用语义等价的 volatile 往返可复现同样的布局扰动
- 判据：

```
1) 改动要求：在 Process() 的 InitBuffer 之后、batch 循环之前插入语义等价的 volatile 往返：`volatile uint32_t nudge0 = mA, nudge1 = mN, nudge2 = mK, nudge3 = mBatch, nudge4 = mUsed; mA = nudge0 + 0u; mN = nudge1 + 0u; mK = nudge2 + 0u; mBatch = nudge3 + 0u; mUsed = nudge4 + 0u;`（PRINTF 全部保留，本实验是叠加不是替换）
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error，实测教训）；且不得改数值算法（不得动 tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c05`，输出中 `[c05/b4] ... => PASS` 与 `[c05/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies（若平台 pr 不变能排除什么）
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
