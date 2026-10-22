# 目标卡 · L-01

- 假设：residuals 逐元素 DataCopyPad 到 mResGm[b*k+c] 在 c>0 时地址未 32B 对齐，触发 507035
- 判据：

```
1) 列出 kernel 内全部 mResGm 索引表达式与字节偏移表（c=0..k-1，b=0/1）
2) 判定每个偏移 % 32 == 0，存在非对齐项 → CONFIRMED
3) 给出修法：先在 UB 连续组装 k 个残差，再一次 DataCopyPad 到 mResGm[b*k]（b*k%8==0 时对齐）
4) 修法在 /tmp 副本上跑 --m=32 --n=16 --k=4 仿真仍 PASS

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
