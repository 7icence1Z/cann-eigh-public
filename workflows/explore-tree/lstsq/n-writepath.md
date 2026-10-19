# 探索卡 · n-writepath（死路三件套）

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n-writepath
parent: root
domain: explore
假设: 见结论
已试动作:
  - W15-V49..V60
结果: 死路
证据指针:
  - exit_ref:W15-V49..V60
  - ledger:2
候选子女方向: []
exit_ref: W15-V49..V60
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— W15-V49..V60 已逐发闭合写回非根因（ledger:2）；下一步：停止此分支。
```
