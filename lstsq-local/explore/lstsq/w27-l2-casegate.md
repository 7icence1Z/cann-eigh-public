# 探索卡 · w27-l2-casegate

## ① 结构化事实段（≤500 字）

```yaml
node_id: w27-l2-casegate
parent: lstsq:w27-l1-dotvec-full
domain: explore
verdict: PASS
结论: 分 case 门控（64<=mA<256 向量化，mA>=256 标量）：time 555,140→403,970µs（-27.3%，c1/c7 -59.8%、c5/c11 -79.3%），pr 0.991901→0.991727，唯一副作用 c11 多 5 个元素失配（1/2400→6/2400）；c11 本非 Pass ⇒ 不影响 Pass 状态。**采纳为 latest**。
证据指针:
  - verimode3/instances/VP-652/result.json
  - verimode3/reports/W27-A2-EXPERIMENTS-20261020.md
  - verimode3/reports/W26-CLEAN-INCIDENT-20261020.md
exit_ref: VP-652
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 
```
