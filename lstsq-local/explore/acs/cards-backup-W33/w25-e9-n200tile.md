# 探索卡 · lstsq:w25-e9-n200tile

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w25-e9-n200tile
parent: eigh:vp-608-nlargen-gm
domain: explore
verdict: PASS
结论: eigh n=200 分块变体 W25-V614-n200tile 打包为 gate 候选：底 vN200opt(936c99bc)+R=80 行块搬，diff 5 hunk、数值核心零改动；tridiag DMA 59,697→1,068，batch 总 60,147→1,482(40.6×)，UB 179,328B；编译 rc=0、compliance 0 违规；b=1 seed=5 pr_V=1.0(0/40000)、seed=1 0.995075 同基线⇒块搬不改数值。整批预期 405-420s 超 181-412s 墙，真机 12/12 Fail⇒关闭 tridiag DMA 线。
证据指针:
  - instances/VP-614/evidence/j1-landing.md
  - instances/VP-614/evidence/j2-build.md
  - instances/VP-614/evidence/build-kernel.log
  - instances/VP-614/evidence/build-host.log
exit_ref: VP-614
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 候选 W25-V614-n200tile 就绪但先验整批 405-420s 超墙，不提交；n=200 分块线关闭
```
