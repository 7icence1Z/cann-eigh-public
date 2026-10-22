# 探索卡 · w27-o1-platform-c0-change

## ① 结构化事实段（≤500 字）

```yaml
node_id: w27-o1-platform-c0-change
parent: root
domain: explore
verdict: PASS
结论: 平台 c0 的 pr 在 15:56–16:00 之间由 1.0 变为 0.984375（同一份 V603 代码三次提交一致）⇒ golden 或输入被平台改动，lstsq 现 0/12 Pass；历史 pr 跨该时点不可直接比较，此前「V630 导致 c0 掉 Pass」是误判。
证据指针:
  - verimode3/instances/VP-657/result.json
  - verimode3/reports/W27-A2-EXPERIMENTS-20261020.md
  - verimode3/reports/W26-CLEAN-INCIDENT-20261020.md
exit_ref: VP-657
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 
```
