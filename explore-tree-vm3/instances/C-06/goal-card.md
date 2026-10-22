# 目标卡 · C-06

- 假设：7 次独立 InitBuffer 的分配形态（含每段 +32B 尾巴）在第二次进入时导致 UB 地址/别名的错误复用；合并为单块 + 手工切片可改变分配形态
- 判据：

```
1) 改动要求：把 7 个 `TBuf`（tRow/tT/tCol/tC/tV/tX/tSol）合并为 1 个 `TBuf<VECCALC> tAll`，`InitBuffer(tAll, totalBytes)`，用 `tAll.Get<float>()` 取基址并按 8 float（32B）对齐手工切出 7 个 LocalTensor 视图（每段起点为 8 的倍数，偏移写在注释）；totalBytes 不小于原 7 段之和。若 LocalTensor 切片写法编译不过，可退为“只合并 tRow/tT/tCol 三段”的最小版本，仍需两档 PASS 并在 CHANGELOG 记录报错
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error）；不得改数值算法（tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c06`，输出中 `[c06/b4] ... => PASS` 与 `[c06/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
