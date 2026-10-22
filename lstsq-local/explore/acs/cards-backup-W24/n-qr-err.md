# 探索卡 · n-qr-err

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n-qr-err
parent: root
domain: explore
假设: c11 的误差集中在 QR 段而非回代段
已试动作:
  - W17-VP206 f32 逐位复刻（与 CPU 仿真 0/256 mismatch）
  - 分段误差归因 → QR:回代 = 1095:1
结果: 成功
证据指针:
  - exit_ref:W17-VP206
  - ledger:6
候选子女方向:
  - n-k3-c-last（当时假设毒点在 C 最后一列）
exit_ref: W17-VP206
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— f-010 已载 QR:回代=1095:1，f32 复刻 0/256 失配；下一步：并入 n-lastslot-c-error。
```
