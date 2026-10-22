# 目标卡 · L-12

- 假设：usedCores 与 SetBlockDim/GetBlockNum 不一致，多核时重复写同一 batch
- 判据：

```
1) 追踪 usedCores 的全部使用点（tiling 字段是否被 kernel 读）
2) 对比 cores=GetBlockNum() 与 host SetBlockDim(used)
3) batch=3 仿真 + 代码证明无重复写

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
