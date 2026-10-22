# 目标卡 · C-07

- 假设：单函数体过大（约 230 行）导致编译器寄存器/栈分配在循环第二次进入时失效；拆分为 3 个函数可改变寄存器分配
- 判据：

```
1) 改动要求：把 SolveOne 按 5 个段拆成 3 个 __aicore__ 成员函数——`PhaseTranspose(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol)`（原 1) A 转置 + 2) B 转置）、`PhaseQr(b, ...)`（原 3) Householder QR）、`PhaseBackSub(b, ...)`（原 4) 回代 + 5) residuals）；SolveOne 只负责依次调用三者；各段基准地址（atBase/at0Base/btBase/bt0Base/bInBase/solBase）在各自函数内用同一公式重算，不依赖跨函数局部变量；事件 ID 与 PRINTF 原样保留
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error）；不得改数值算法（tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c07`，输出中 `[c07/b4] ... => PASS` 与 `[c07/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
