```yaml
node_id: n03-c-compensate
parent: n-k3-c-last
domain: explore
假设: C 的误差来自 Householder 对 RHS 的投影累加；把 3a/3b 的 w 计算与列更新改成 two-float 补偿，可在 f32 内降低 C 的误差并改善 c11。
已试动作:
  - VP-303（verimode3 标准模式三实例，判据 J1-J5）→ FAIL
结果: 死路
证据指针:
  - verimode3/instances/VP-303/result.json
  - verimode3/instances/VP-303/evidence/
候选子女方向:
  - 见 result.json 的 notes / 各证据文件
exit_ref: verimode3/instances/VP-303
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回 —— 两档变差 n64 1.005x/n128 1.277x，C 端仅 ±10% 涨落；下一步：停止此分支。
```
