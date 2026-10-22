```yaml
node_id: n01-c-bits
parent: n-k3-c-last
domain: explore
假设: b3 的毒值就是 QR 后 C 的最后一个分量 C[n-1][k-1]；读出它的位模式即可直接验证 K3，且打印本身不改变数值。
已试动作:
  - VP-301（verimode3 标准模式三实例，判据 J1-J5）→ PASS
结果: 成功
证据指针:
  - verimode3/instances/VP-301/result.json
  - verimode3/instances/VP-301/evidence/
候选子女方向:
  - 见 result.json 的 notes / 各证据文件
exit_ref: verimode3/instances/VP-301
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 存疑 —— 位模式与打印零副作用成立，但 J5「K3 确认」不可判定（VP-310 坑 2）；下一步：仅作探针复用。
```
