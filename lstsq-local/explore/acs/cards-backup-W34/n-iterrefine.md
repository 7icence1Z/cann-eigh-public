# 探索卡 · n-iterrefine（死路三件套）

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n-iterrefine
parent: root
domain: explore
假设: 见结论
已试动作:
  - W17-VP202
结果: 死路
证据指针:
  - exit_ref:W17-VP202
  - ledger:4
候选子女方向: []
exit_ref: W17-VP202
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— VP-202 一次迭代精化使 n64 恶化 4.41x（ledger:4）；下一步：停止此分支。
```
