# W37 scalar256 clean

基于 `w29-scalar-bt`，保留文档中已有的两项针对性改动：

- n>50 全部走标量 GM 回溯，避开 `M1DBacktransformVec` 在 n%8==0 时的非正交结果；
- n<=256 放行，并释放已停用的向量回溯 UB 缓冲区。

本变体只删除遗留 `EIGHPROBE`，作为后续真机单候选。历史结果以 `docs/` 中的记录为准，本轮不重复执行测试。
