# 探索卡 · w27-l4-barrier

## ① 结构化事实段（≤500 字）

```yaml
node_id: w27-l4-barrier
parent: lstsq:w26-l1-noprintf
domain: explore
verdict: FAIL
结论: 删 7 处 PRINTF + 6 处 PipeBarrier<PIPE_ALL>：真机仍 Runtime Error（sid 6ad72f10，c0 RE，其余 Skipped）⇒ 两次判别（纯删 RE、删+屏障 RE）证明 PRINTF 不是简单屏障，删 print 路线彻底关闭；提交版必须保留 PRINTF。
证据指针:
  - verimode3/instances/VP-654/result.json
  - verimode3/reports/W27-A2-EXPERIMENTS-20261020.md
  - verimode3/reports/W26-CLEAN-INCIDENT-20261020.md
exit_ref: VP-654
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 
```
