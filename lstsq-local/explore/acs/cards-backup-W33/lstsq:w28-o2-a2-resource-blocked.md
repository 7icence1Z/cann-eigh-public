# 探索卡 · w28-o2-a2-resource-blocked

## ① 结构化事实段（≤500 字）

```yaml
node_id: lstsq:w28-o2-a2-resource-blocked
parent: root
domain: explore
verdict: OPS
结论: A2「异常」= resources 返回 UNKNOWN(9)/devenv.0003；22:37/22:38/23:00 三次 start 均 400「当前资源不足」，22:39/22:46 两次 200 PENDING 后从未 OPENING；同时段 CPU 正常 SHUTDOWN→OPENING→PROCESSING ⇒ 根因=A2 资源池无空闲 910B3，非实例损坏/非平台/非额度（A2 99/100、CPU 656/720）。start 的 200 只代表入队。
证据指针:
  - verimode3/instances/VP-662/result.json
  - /tmp/w28-status-series.jsonl
  - /tmp/w28-a2-retry.log
exit_ref: VP-662
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— 运维定论：不删实例、等资源；以 CPU 实例承接编译门禁。
```
