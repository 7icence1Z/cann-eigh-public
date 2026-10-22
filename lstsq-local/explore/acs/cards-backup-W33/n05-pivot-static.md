```yaml
node_id: n05-pivot-static
parent: n-qr-err
domain: explore
假设: W17 的 pivoting 在 harness 上退化为恒等（nswap=0）是因为 MakeMatrix 列范数单调；在列范数非单调的病态矩阵上，pivoting 会改变 C 的最后一列并降低其误差。
已试动作:
  - VP-305（verimode3 标准模式三实例，判据 J1-J5）→ PASS
结果: 死路
证据指针:
  - verimode3/instances/VP-305/result.json
  - verimode3/instances/VP-305/evidence/
候选子女方向:
  - 见 result.json 的 notes / 各证据文件
exit_ref: verimode3/instances/VP-305
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回 —— C 末列误差恶化 2.7-15.8x，V73 perm 在 nswap>0 非法；下一步：停止此分支，0 发。
```
