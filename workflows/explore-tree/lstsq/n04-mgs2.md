```yaml
node_id: n04-mgs2
parent: n-qr-err
domain: explore
假设: Householder 的 RHS 投影在 f32 下损失精度；改用 MGS2（两遍修正 Gram-Schmidt）重建 Q/R 与 C，可把 C 的误差降一个量级（V78 的 H²=I 失败不适用于 MGS2）。
已试动作:
  - VP-304（verimode3 标准模式三实例，判据 J1-J5）→ FAIL
结果: 死路
证据指针:
  - verimode3/instances/VP-304/result.json
  - verimode3/instances/VP-304/evidence/
候选子女方向:
  - 见 result.json 的 notes / 各证据文件
exit_ref: verimode3/instances/VP-304
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回 —— 4.08x/2.02x 变差/2.22x，n64 变差即 FAIL；下一步：仅 n≥128 保留候选，暂不发。
```
