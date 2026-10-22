```yaml
node_id: n08-tolerance
parent: n-k3-c-last
domain: explore
假设: 平台 pr 是「匹配元素数/总数」，容差为 1e-4+1e-4*|x|；用 12 case 的 pr 历史值可反推每个 case 的形状与容差边界，从而判断 K3 是否会必然判 0。
已试动作:
  - VP-308（verimode3 标准模式三实例，判据 J1-J5）→ PASS
结果: 成功
证据指针:
  - verimode3/instances/VP-308/result.json
  - verimode3/instances/VP-308/evidence/
候选子女方向:
  - 见 result.json 的 notes / 各证据文件
exit_ref: verimode3/instances/VP-308
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— P-01/V42/V47 三重锁定 pr=m/total、残差<1e-6；下一步：并入判读基线供 n02a。
```
