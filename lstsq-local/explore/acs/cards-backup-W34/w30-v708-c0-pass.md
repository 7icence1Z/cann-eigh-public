# 探索卡 · w30-v708-c0-pass

## ① 结构化事实段（≤500 字）

```yaml
node_id: w30-v708-c0-pass
parent: lstsq:w30-v707-tau-latest
domain: explore
verdict: PARTIAL
结论: V708 = tau 形式 + 不置末槽0。真机 c0=1.0（Pass）、c2 0.994141、c11 0.999167，其余 9 case 逐位不变 ⇒ 证明"末槽置0"是 c2 改善(+2)与 c11 的部分来源，但非 c0 的障碍。V708 与 V707 构成"置0/不置0"二选一：置0 优 c2，不置0 优 c0。
证据指针:
  - probe/_probe_6ad82e99193e507d8e3ccc0d.json
  - work/W29-V708-tau-nozero/code
exit_ref: VP-666
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— c0 可通过"不置0"拿到 Pass，但与 c2 冲突；除非分 case 门控（c0 与其他 case 的 mask 不同）。
```
