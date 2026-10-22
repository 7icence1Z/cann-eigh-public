# 探索卡 · eigh:w25-e8-n256-guard

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: eigh:w25-e8-n256-guard
parent: eigh:vp-608-nlargen-gm
domain: explore
verdict: INCONCLUSIVE
结论: n=256 双守卫复核：ubFloats=271424B 属旧式虚报（Q 已在 GM 仍按 n² 计），W24 基实际 InitBuffer 核算 n=256/R=32 仅 173824B≤188416；真正闸门是 kernel n>200 return、n<=200 分支与 host needGmWs n<=200。变体 W25-V613-n256tile 放开 n≤256+R=48，编译 rc=0。GM 布局实需 14n²+24n+208 槽（ZBT 把 float 偏移当槽用），旧 8n²+16n+256 短 62%。本地 n≥64 仿真 SIGSEGV，数值未验，判 INCONCLUSIVE。
证据指针:
  - instances/VP-613/evidence/j1-guards.txt
  - instances/VP-613/evidence/j1-ub-budget.txt
  - instances/VP-613/evidence/j2-kernel.diff
  - instances/VP-613/evidence/j2-host.diff
exit_ref: VP-613
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 存疑（info_gain=high）—— wsSlots 8n²+16n+256 对 n>50 短 62%（需 13n²+24n+208）是新高价值线索；需 ZBT+wsSlots 合并变体再判
```
