```yaml
node_id: n07-c-pollution
parent: n-k3-c-last
domain: explore
假设: C[n-1][k-1] 的误差不是均匀累积，而是在某个 j（某个 Householder 步）被一次放大；定位该步可把修复从「全局补偿」缩小到「单步保护」。
已试动作:
  - VP-307（verimode3 标准模式三实例，判据 J1-J5）→ PASS
结果: 成功
证据指针:
  - verimode3/instances/VP-307/result.json
  - verimode3/instances/VP-307/evidence/
候选子女方向:
  - 见 result.json 的 notes / 各证据文件
exit_ref: verimode3/instances/VP-307
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回 —— 曲线线性 R²=0.96、单步注入仅占 2.5-6.7%，j* 不可识别；下一步：先与 VP-303 冲突对齐。
```
