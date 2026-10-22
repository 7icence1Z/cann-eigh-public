# 目标卡 · C-10

- 假设：编译器对“同一函数体被第二次进入”生成错误代码；提供两份逐字节相同的函数体、按 batch 奇偶分派，可让每个 batch 走独立的编译产物
- 判据：

```
1) 改动要求：把 SolveOne 整份复制改名为 SolveOneAlt（函数体逐字节相同，仅函数名与内部 PRINTF 前缀改成 Q1/Q9），Process 循环里按 `(b & 1u) == 0u` 分派到 SolveOne / SolveOneAlt（两条分支各自保留 P1/P9 或 Q1/Q9 打印）；若代码体积导致编译超时，可退为“只复制 QR 段”的版本并在 CHANGELOG 说明
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error）；不得改数值算法（tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c10`，输出中 `[c10/b4] ... => PASS` 与 `[c10/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
