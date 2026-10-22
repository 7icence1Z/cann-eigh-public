# 目标卡 · VP-616

- 假设：n>128 时 TransposeGm 的 4n² 次 GM 标量访问是 backtransform 的主要搬运开销；改行块 DataCopyPad（32B 对齐、连续行）后 time 下降 ≥8%，数值 bit 级不变。
- 判据：

```
J1 定位 TransposeGm 实现与调用点，统计 n=200/256 的标量访问次数与 4n² 关系。
J2 产出变体（≤80 行 diff），32B 对齐约束逐点核对（列出偏移与对齐）。
J3 语法编译 rc=0；本地 n=64/128 dump 与基底 bit 级一致（diff=0）。
J4 给预期 time 表 + falsifies（若 <8% 或若对齐不足则判负）。
J5 产 submit-candidate 或 INCONCLUSIVE（写明缺哪一步）。
node_id=w25-e11-transpose-tile。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：55 分钟
