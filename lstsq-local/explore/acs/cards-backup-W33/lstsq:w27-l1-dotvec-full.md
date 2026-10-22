# 探索卡 · w27-l1-dotvec-full

## ① 结构化事实段（≤500 字）

```yaml
node_id: w27-l1-dotvec-full
parent: lstsq:w25-l6-bottleneck
domain: explore
verdict: PASS
结论: QR 点积整段向量化（mA>=64 用 Mul+ReduceSum）：真机 time 555,540→97,078µs（-82.5%，c2 -85.8%、c5 -79.4%、c1 -59.8%），但 c2 pr 0.9902→0.7513（整段树形归约误差 O(256)）；c0/c1/c4/c5 pr 逐位不变。判：点积是 c2 时间主因，但整段向量化只适合 n<256。
证据指针:
  - verimode3/instances/VP-651/result.json
  - verimode3/reports/W27-A2-EXPERIMENTS-20261020.md
  - verimode3/reports/W26-CLEAN-INCIDENT-20261020.md
exit_ref: VP-651
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 
```
