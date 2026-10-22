# 目标卡 · VP-107

- 假设：该变体按设计只改一处，且能在真机上回答「solution 侧 pr 归零、residuals 侧保持 ⇒ 两路写互不干扰（隔离实验）」
- 判据：

```
J1 diff 单变量：`diff -ru submit/code work/W13-V176-nosol/code` 只命中预期 hunk（人工核对 1 次）
J2 编译门禁：`bash local/cpu_sim/build_and_run_lstsq.sh --build-only`（用变体 KERNEL_SRC）rc==0
J3 行为自检：本地 CPU 仿真 `--m=32 --n=16 --k=4 --batch=4 --cores=4` 不崩；且
   预期行为成立（写部分 batch ⇒ bad_sol == 未写元素数；全写 ⇒ PASS）
J4 无新增 UB 越界风险：所有 SetValue/DataCopyPad 的索引上界 <= 对应 buffer 容量
J5 判读明确：在 result.json 写明「若真机 pr=… 则说明…」
J1-J5 全满足 → PASS；J2 或 J4 失败 → FAIL

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：6 分钟
