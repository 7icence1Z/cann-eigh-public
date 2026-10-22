# 目标卡 · VP-401

- 假设：平台的 per-case time 在 5 次 iterations 取 best 后仍存在可测抖动；同源重复提交的 per-case CV 应 < 2%，否则单发结论不可靠。
- 判据：

```
J1 底 work/W21-V240-vecaxpy；生成 V401a/V401b/V401c 三份仅注释不同的 kernel（md5 不同，语义逐位一致）。
J2 本地 CPU 仿真 --m=32 --n=16 --k=4 --batch=4 --cores=4 三份 sol 逐位相同（diff 为空）。
J3 三份依次入队（--no-supersede），00:00 后由 worker 串行提交。
J4 收齐 3 份回执，计算每个 case 的 time 的 CV；CV 中位数 < 2% → PASS；> 5% → FAIL（后续实验必须用多次中位数）。
J5 同时记录 best_time 是否在三发之间变化（应与 V240 的 8.29/27.2/... 一致）。
J1-J5 全满足 → PASS。节点登记 node_id=p01-repeat。
[探索树协议] 结束写 explore/lstsq/p01-repeat.md；result.json 带 exploration 字段；不 append ledger。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：35 分钟
