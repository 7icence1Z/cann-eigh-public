# 探索卡 · root（探索地图）

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: root
parent: null
domain: explore
假设: lstsq 的真机失分可分解为「数值精度」「写回机制」「平台判定规则」「观测通道」四个正交面
已试动作:
  - 分支 n-writepath: 写回路径（W15 全系列）→ 死路
  - 分支 n-qr-err → n-k3-c-last → n-k3-refuted / n-lastslot-trigger（当前主战场）
  - 分支 n-backsub / n-iterrefine / n-reorth-h2: 数值改进三方向 → 全部死路
  - 分支 n-observability: time + residuals 侧信道（W17-VP207/208）→ 成立
  - 分支 n10-budget: 共享额度下的 3 发序列
结果: 不确定
证据指针:
  - ledger:1
  - card:explore/lstsq/n-qr-err.md
  - card:explore/lstsq/n-lastslot-trigger.md
候选子女方向:
  - n-lastslot-numeric（当前唯一活跃）
exit_ref: —
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— 四分面框架仍成立，W19 十节点均落在其内；下一步：沿 n-lastslot-numeric 单点推进。
```
