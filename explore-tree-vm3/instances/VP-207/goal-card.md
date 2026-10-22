# 目标卡 · VP-207

- 假设：b3 最后解元素的量级可被编码进可控耗时（4 个量级桶 → 4 档循环次数），从而在不改数值的前提下从真机 time 读出毒值量级。
- 判据：

```
J1 单变量：diff 只命中 linalg_lstsq.cpp，新增代码只在 SolveOne 末尾（residuals 之后）对 b==batch-1 执行；
   数值路径（QR/回代/solution/residuals）零改动。
J2 编译 rc==0。
J3 数值等价：CPU 仿真 --m=32 --n=16 --k=4 --batch=4 --cores=4 的 sol 与 V70 逐位相同（diff 为空），
   证明探针只改时间不改数值。
J4 分桶可编译不被优化：循环体必须包含真实 DataCopyPad 写 workspace（atBase 区）或用 v 的数据依赖分支，
   静态检查确认 4 个 iters 档（0/10000/20000/40000）都出现在二进制/汇编侧（至少用 grep 日志证明运行时打印了 iters 值）。
J5 真机判读：result.json 写明 time→桶 映射表与「4 个桶分别代表什么量级区间」，并给出时间差预期（按 3.64ns/步）。
J1-J5 全满足 → PASS。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
