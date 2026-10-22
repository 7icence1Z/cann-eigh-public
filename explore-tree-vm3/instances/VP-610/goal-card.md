# 目标卡 · VP-610

- 假设：residuals 的 r*r 累加与 solution 的非有限值共同触发平台判 0
- 判据：

```
本地两 shape PASS；residuals 计算全 tsum_mul；输出前对 ubSol/ubRes 位掩码清扫；
diff 覆盖 residuals 段与输出段

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：40 分钟
