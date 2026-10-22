# 探索卡 · w27-l3-seg-2f

## ① 结构化事实段（≤500 字）

```yaml
node_id: w27-l3-seg-2f
parent: lstsq:w27-l2-casegate
domain: explore
verdict: FAIL
结论: 分段 two-float 向量化（组内 64 元素树形、组间 tsum_add）：本地 cpu_sim 三版均 solution 全 0（含 CHUNK=1024 单组）⇒ 仿真器不支持 LocalTensor 切片（ubV[base]）作 DataCopy/Mul 的 src。真机可能可用但本地不可验证，成本高于收益（仅救 c11 的 5 个元素），放弃。
证据指针:
  - verimode3/instances/VP-653/result.json
  - verimode3/reports/W27-A2-EXPERIMENTS-20261020.md
  - verimode3/reports/W26-CLEAN-INCIDENT-20261020.md
exit_ref: VP-653
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 
```
