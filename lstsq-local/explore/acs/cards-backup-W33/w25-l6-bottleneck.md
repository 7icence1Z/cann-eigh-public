# 探索卡 · lstsq:w25-l6-bottleneck

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w25-l6-bottleneck
parent: lstsq:w24-l3-vecaxpy
domain: explore
verdict: PASS
结论: Axpy 后 lstsq 剩余时间 = 一条 3.665 ns/step 的标量依赖链（与 W17 真机标定 3.64 差 0.7%），DMA<2%。c2 上 QR 点积 L269-271 占 91.63%（44.7e6 步/163.9ms）、S3 清零+范数 2.15%、S3b 点积 L292-294 1.62%；Axpy 已把 L277/L300 rank-1 更新压到 66µs(0.04%)，未覆盖的只剩点积。下一候选：点积改 Mul+ReduceSum 并 n>=64 门控，预测 c2 178.9→38-56ms(-69~-79%)、c5 -64~-74%、c1 -52~-60%，c0(唯一Pass,n=16) 保持标量；falsifies：c2 降幅<10% 或 c0 pr 掉出 1.0。小 case 另有 91-108µs 固定开销。
证据指针:
  - instances/VP-618/evidence/01-fit_model.txt
  - instances/VP-618/evidence/02-counters.txt
  - instances/VP-618/evidence/03-profile_fit.txt
  - instances/VP-618/evidence/04-fit3.txt
exit_ref: VP-618
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— lstsq 下一候选=QR 点积向量化（c2 占 91.63%）；有数值风险，需本地先验 pr
```
