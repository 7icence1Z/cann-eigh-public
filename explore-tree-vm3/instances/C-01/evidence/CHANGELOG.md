# C-01 · batch 循环显式展开（4 个调用点）

## 改动摘要
- 文件：`code/op_kernel/linalg_lstsq.cpp`（相对基线 `work/v13-mixguard/code`）
- diff：**+18 / -1（19 行改动）**，命令 `diff -u <baseline>/op_kernel/linalg_lstsq.cpp <variant>/op_kernel/linalg_lstsq.cpp`
- 新增宏 `LSTSQ_STEP(B)`：`do { const uint32_t stepB = (B); if (stepB < mBatch) { PRINTF("P1 ..."); SolveOne(stepB, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol); PRINTF("P9 ..."); } } while (0)`
- `Process()` 中把 `for (uint32_t b = blk; b < mBatch; b += mUsed) { P1; SolveOne; P9; }` 换成：
  `LSTSQ_STEP(blk); LSTSQ_STEP(blk + mUsed); LSTSQ_STEP(blk + 2u*mUsed); LSTSQ_STEP(blk + 3u*mUsed);`
  其后保留兜底循环 `for (uint32_t b = blk + 4u*mUsed; b < mBatch; b += mUsed)`，循环体内仍带 P1/P9 PRINTF。
- 数值算法零改动：`tsum_add` / alpha / beta / 回代 / residuals 公式全部原样（diff 只有上述两处）。
- `grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` = **9**（基线 7；要求 ≥ 7）。
- 合规：`compliance_check.py $V/code` 退出码 0，「提交红线（规则1+规则2）0 违规」。

## 本地两档结果（`bash /tmp/vm3-lane/build_and_check.sh $V c01`）
- `[c01/b4] rc=0 [result] attempt=1 wall_ms=194.9 sol_worst_rel=2.119e-06 margin=0.019 bad_sol=0 res_worst_rel=2.408e-07 margin=0.001 bad_res=0 => PASS`
- `[c01/b3] rc=0 [result] attempt=1 wall_ms=400.6 sol_worst_rel=2.086e-05 margin=0.050 bad_sol=0 res_worst_rel=1.718e-07 margin=0.001 bad_res=0 => PASS`
- batch 覆盖核对（日志 grep）：b4 档 `P1 solve` × 4（b=0,1,2,3 各一次）、`P9 done` × 4；b3 档 `P1 solve` × 3（b=0,1,2）、`P9 done` × 3。无重复、无遗漏。

## 真机预期信号
- 每 batch 恰好一次 `P1 solve b=` 与一次 `P9 done b=`，b 覆盖 `[0, batch)`。
- 假设成立时：平台 pr 达标（数值与基线同档），且 batch>1 的 MIX 场景不再出现"只算完首个 batch / 二次进入算错"。

## falsifies / 能排除什么
- 本地两档都是"每核恰好 1 个 batch"（b4: mUsed=4=batch；b3: mUsed=3=batch），
  因此第 2~4 个显式调用点与 `blk + 4u*mUsed` 起的兜底循环在本良态下根本未执行 ⇒
  本地 PASS 只证明"单 batch/核 的结果不变"，不证明多 batch/核 分支正确。
- 若真机 pr 与基线完全不变：可排除"仅把循环体拆成 4 个独立调用点"这一种结构变换（作为该假设的否定证据），
  但不能据此排除兜底循环（batch ≥ 4·mUsed）路径的问题。
