# 目标卡 · VP-502

- 假设：nk-1 的误差主要由最后 pivot R[n-1][n-1] 的 f32 表示误差放大，而非 C 或除法；若把 R 对角单独用 f64 算，nk-1 误差应下降 1~2 个数量级。
- 判据：

```
J1 用 float32 逐步复刻 kernel 的 Householder QR（含 tsum_add 的 TwoSum 补偿）+ 回代，在 6 组 shape × 3 seed 上跑。
J2 做 4 个对照：a) 基线；b) 仅 R 对角用 f64 计算再存 f32；c) 仅 C 用 f64；d) 仅回代除法用 f64。
J3 记录 nk-1 的相对误差与「与 f64 参照的匹配数」四个变体的差异。
J4 判定主贡献项（>50% 误差来源）并给出对应最小改动方向（不要直接实现 kernel）。
J1-J4 → PASS。node_id=g02-lastslot-decomp。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：40 分钟
