# 探索卡 · w27-e1-eigh-ledger-fix

## ① 结构化事实段（≤500 字）

```yaml
node_id: w27-e1-eigh-ledger-fix
parent: eigh:w25-e8-n256-guard
domain: explore
verdict: FAIL
结论: eigh n≤200 放行链路的 4 处账本修复（wsSlots 13n²+24n+208、ZBT=P+n*n、host perCore 同步、host needGmWs 128→200）：真机仍 12/12 Fail（sid 6ad73379，Running 约 9min 后全 Fail）⇒ **12/12 Fail 不是账本 bug，是时间墙**，与 W25 结论一致；v640 变体保留作反例。
证据指针:
  - verimode3/instances/VP-656/result.json
  - verimode3/reports/W27-A2-EXPERIMENTS-20261020.md
  - verimode3/reports/W26-CLEAN-INCIDENT-20261020.md
exit_ref: VP-656
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 
```
