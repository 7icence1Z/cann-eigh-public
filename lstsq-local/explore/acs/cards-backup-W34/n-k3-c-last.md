# 探索卡 · n-k3-c-last

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n-k3-c-last
parent: n-qr-err
domain: explore
假设: 毒值就是 QR 后 C 的最后一个分量 C[n-1][k-1]，其量级决定整 case 是否判 0
已试动作:
  - W17-VP209 毒值机制收敛 → K3 = C[n-1][k-1]（局部自洽）
  - W19-VP301 读出 C 的位模式（正常量级）
  - W19-VP302 把 C 置 0 → 只减 4 个匹配元素（不是整 case 判 0）
  - W19-VP309 跨 case 相关分析 → |C/R| 与 pr 无单调关系（ρ=0.258，p=1.0）
结果: 死路
证据指针:
  - exit_ref:W17-VP209
  - ledger:92
  - ledger:106
  - card:explore/lstsq/n-k3-refuted.md
候选子女方向:
  - n-lastslot-trigger（已升格为独立节点）
exit_ref: W19-VP302/VP309
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回 —— VP-302 纯置 0 仅减 4 匹配，VP-309 单槽上界≤ 0.015625 跨不过 1.0；下一步：停止此分支，转整向量腐化。
```
