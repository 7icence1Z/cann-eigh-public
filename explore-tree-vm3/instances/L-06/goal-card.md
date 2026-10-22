# 目标卡 · L-06

- 假设：SetGlobalBuffer 长度 k*batch 与写入 b*k+c 在 batch>1 时越界
- 判据：

```
1) 索引上界 (batch-1)*k+(k-1) 与长度 k*batch 比较
2) batch=3 仿真（--m=64 --n=32 --k=4 --batch=3）检查 residuals 三组
3) 给出结论与修法（若需要）

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
