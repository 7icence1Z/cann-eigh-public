```yaml
node_id: n06-colscale-probe
parent: n-k3-c-last
domain: explore
假设: V76 列均衡（本地 n64 改善 3.12x）与 K3 探针可组合：列均衡降低 C 的误差，同时探针读出 C 的量级，一发同时回答「列均衡是否有效」与「毒值是否随之变化」。
已试动作:
  - VP-306（verimode3 标准模式三实例，判据 J1-J5）→ PASS
结果: 成功
证据指针:
  - verimode3/instances/VP-306/result.json
  - verimode3/instances/VP-306/evidence/
候选子女方向:
  - 见 result.json 的 notes / 各证据文件
exit_ref: verimode3/instances/VP-306
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— 列均衡后 C 仅 ±2~16 ulp、C 端 ~1.44x 改善，毒值与列尺度弱相关；下一步：并入列均衡主线。
```
