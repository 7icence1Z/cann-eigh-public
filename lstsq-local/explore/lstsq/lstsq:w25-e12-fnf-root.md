# 探索卡 · lstsq:w25-e12-fnf-root

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w25-e12-fnf-root
parent: root
domain: explore
verdict: INCONCLUSIVE
结论: eigh 12/12 Fail：UB 越界不成立（N200OPT 59,328 B、safe200 7,424 B < 188,416 B）。N200OPT n>128 有确证 GM 越界：ZBT=QB+n*n 系 float 单位却按槽单位再×2（TransposeGm/M1DBacktransformGm），n=200 越界 1.93 MB/核；canary 实测 dirty 318,870 B，改 ZBT=P+n*n 后 dirty=0 且 pr_V=1.0。N200GM 无该分支也 12/12 Fail（412 s），整批 190→453 s 随工作量升 ⇒ 时间墙仍必要，缺真机 per-case 时间。
证据指针:
  - instances/VP-617/evidence/J1-sids-and-msg.md
  - instances/VP-617/evidence/J2-crash-candidates.md
  - instances/VP-617/evidence/J3-summary.md
  - instances/VP-617/evidence/J4-J5-death-cause-card.md
exit_ref: VP-617
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— ZBT 单位错为确证 GM 越界（1.93MB/核，一行可修）；时间墙仍是 12/12 Fail 的充分解释
```
