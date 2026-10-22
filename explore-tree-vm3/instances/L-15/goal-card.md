# 目标卡 · L-15

- 假设：12 档 + WORST 的 margin ≤ 0.5，真机不会因精度 FAIL
- 判据：

```
1) 跑 12 档 + WORST(768,384,4,cond1e3)
2) 记录 solution/residuals 最大 margin
3) >0.5 则判 FAIL 并给最差元素定位

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：30 分钟
