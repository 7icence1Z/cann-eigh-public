# 目标卡 · VP-503

- 假设：去掉 tsum_add 补偿、按 LAPACK 的 sdot 顺序累加 / saxpy 逐列，能使 nk-1 更接近 golden（W21 的 ff 变差、plain 更好支持此假设）。
- 判据：

```
J1 在 /tmp 里实现两个 f32 版本：K0=当前 kernel 顺序（补偿求和）；K1=LAPACK 朴素顺序（普通 f32 累加、saxpy 顺序、dlarfg 的 beta 公式）。
J2 与 VP-501 的候选 golden 对照，统计 6 组 shape 的 nk-1 相对误差与匹配数。
J3 产出最小移植补丁草案（<=3 处 diff，标注 kernel 行号），不直接改 submit/。
J4 判定：K1 是否使 nk-1 误差下降；若上升则写死因。
J1-J4 → PASS。node_id=g03-lapack-order。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：50 分钟
