# 目标卡 · L-10

- 假设：host 用 dim(dn-2)/dim(dn-1) 推 m/n 在 3D 输入时把 batch 维算错
- 判据：

```
1) 对 shape (m,n)、(b,m,n)、(m,n,1) 三种输入推演 m/n/batch
2) 与题面 A 形状语义比对，给出错误组合
3) 给修法（按 dim 数与 storage shape 的 batch 乘积）

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
