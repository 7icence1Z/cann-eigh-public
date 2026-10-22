# 探索卡 · n-lastslot-div-rounding（死路三件套）

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n-lastslot-div-rounding
parent: n-lastslot-numeric
domain: explore
假设: 最后槽的偏差是 C/R 的除法舍入（1 ulp 级），two-float 校正即可拉回容差
已试动作:
  - W20-V216 对 jj=n-1 的除法做 q0 + (a - q0*d)/d 一次校正 → pr 与 V70 逐位相同
结果: 死路
证据指针:
  - ledger:107
  - submit:6ad5e480193e507d8e154fc8
  - ledger:106
候选子女方向: []
exit_ref: W20-V216
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回 —— V216 two-float 除法 pr 与 V70 逐位相同（ledger:107）；下一步：停止此分支。
```
