# 探索卡 · w26-l1-noprintf

## ① 结构化事实段（≤500 字）

```yaml
node_id: w26-l1-noprintf
parent: root
domain: explore
verdict: FAIL
结论: 提交面清洗（删 7 处 PRINTF）真机 Runtime Error（sid 6ad72716），加 UB 守卫版同样 RE（sid 6ad7254b）⇒ 根因是删 PRINTF，不是 UB 守卫；本地 g++ 编译与数值全绿，说明**本地仿真测不出该类真机故障**。
证据指针:
  - verimode3/instances/VP-655/result.json
  - verimode3/reports/W27-A2-EXPERIMENTS-20261020.md
  - verimode3/reports/W26-CLEAN-INCIDENT-20261020.md
exit_ref: VP-655
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 
```
