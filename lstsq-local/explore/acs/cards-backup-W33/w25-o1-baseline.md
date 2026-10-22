# 探索卡 · lstsq:w25-o1-baseline

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w25-o1-baseline
parent: root
domain: explore
verdict: PASS
结论: 01:53基态≠submit/code：其kernel md5 936c99bc(mtime 09:42)含[N200OPT]且无n>128守卫，属12/12 Fail谱系；基态=variants/safe128（有n>128 return守卫）。已重建W25-V620-baseline：4/4 md5同safe128、kernel sha256命中W24 rowdma基底，编译rc=0、合规0。回滚须--variant W25-V620-baseline（baseline名指向submit/code→N200OPT 12/12 Fail）；判据pr回基态、整批≤390s（目标371s）。
证据指针:
  - instances/VP-620/submit-candidate.json
  - instances/VP-620/evidence/j1_attribution.txt
  - instances/VP-620/evidence/j2_rebuild.txt
  - instances/VP-620/evidence/kernel_diff_summary.txt
exit_ref: VP-620
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— submit/code 曾为 N200OPT 谱系；回滚必须用 W25-V620-baseline
```
