# 探索卡 · lstsq:w25-l7-r32

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w25-l7-r32
parent: lstsq:w24-l4-rtile-scan
domain: explore
verdict: INCONCLUSIVE
结论: R=32 与 V228 仅差两行 R 常量(8u→32u)，编译 rc=0、UB 19968B、两 shape solution/residuals 逐位相同(diff=0)。R=32 真机 time 缺(实例不提交)⇒J4 未闭。只读实测 R=16 sum=990951µs vs pr 指纹相同的 V228 基线 991098µs，Δ=-0.015% ⇒ 否证「R=16 慢 +29%」(+78.4% 系对 V603-Axpy)；DMA 2224→1112 无收益 ⇒ 转置 DMA 非 lstsq 瓶颈。supersedes: wave:W24:lstsq:w24-l4-rtile-scan
证据指针:
  - instances/VP-619/result.json
  - instances/VP-619/notes.md
  - instances/VP-619/evidence/J1-diff-vs-V228.txt
  - instances/VP-619/evidence/J2-build-rc.txt
exit_ref: VP-619
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=mid）—— 转置 DMA 非瓶颈定稿（R=16/R=32 与 V228 Δ<0.03%）；R 线关闭
```
