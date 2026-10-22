# 探索卡 · w28-l1-seg2f-align-fix

## ① 结构化事实段（≤500 字）

```yaml
node_id: lstsq:w28-l1-seg2f-align-fix
parent: lstsq:w27-l3-seg-2f
domain: explore
verdict: PASS
结论: V633 全 0 根因=分段起点 base=j 非 64 倍数（地址未 32B 对齐）；V701（start=j&~63 + [start,j) 清零）后本地 cpu_sim m=64/n=64/k=2 与 m=256/n=256/k=4 均 bad_sol=1 且失败点=nk-1（设计性置 0）⇒ 数值全对。CPU 实例真编译（CANN 9.0.0 aarch64）baseline/V701 均 rc=0，产出 ascend910b kernel 二进制。retest_of: lstsq:w27-l3-seg-2f。
证据指针:
  - verimode3/instances/VP-661/result.json
  - /tmp/sim-v701-64b.log
  - /tmp/sim-v701-256.log
  - /tmp/w28p/logs/build.summary
exit_ref: VP-661
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— 死路复活：原判"仿真器不支持切片"实为对齐 bug；分段 two-float 仍是唯一能同时保 -79% time 与消 c11 失配的路线，真机数值/计时待 A2。
```
