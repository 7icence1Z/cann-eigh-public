# 目标卡 · VP-402

- 假设：平台配置 iterations=5（/api/problems/<pid> 实测），回执 time = 5 次中的最小值；在 kernel 内构造数值等价但耗时不同的两条路径，回执应接近快路径。
- 判据：

```
J1 底 V240；在 QR 主循环加一个"每 block 交替"的等价空转（block 偶数额外执行 1000 次空循环，不改变数值）。
J2 本地仿真两形状 sol 与 V240 逐位相同。
J3 真机 1 发：若回执 per-case time ≈ 慢路径/快路径的中点以下（即取 best）→ PASS；若 ≈ 平均值 → FAIL（iterations 非取 best）。
J4 记录 c0（小 case）与大 case 的 time 差异比例，验证 5 次采样的有效性。
J1-J4 → PASS。node_id=p02-iter。
[探索树协议] 同上。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：35 分钟
