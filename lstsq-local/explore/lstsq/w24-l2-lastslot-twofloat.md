# 探索卡 · lstsq:w24-l2-lastslot-twofloat

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w24-l2-lastslot-twofloat
parent: root
domain: explore
verdict: PASS（判据闭合）/ status: dead_end（假设否证）
结论: 只对 solution[nk-1] 走 two-float（dfDiv+dfMul），8 shape（至 384×192，含 batch=2）nk-1 与纯 f32 逐位相同 Δ=0；非 nk-1 元素 bit diff=0。
量级: tol=2.7e-3…5.3e-2，可改变量为容差的 0 倍；基线 |B2−golden|=2.1e-6…4.9e-4（err/lim ≤0.015）。
等价性: A ≡「V228 去置 0」⇒ 真机复现原值→整 case 0（V512p ×1.0001 已致 9/12 case 0），负收益。
误差归属: C 继承 96%/对角 2.15%/除法 0%（VP-502），单点补偿不可见。
证据指针:
  - verimode3/instances/VP-602/result.json
  - fact:auto-W24-VP-602
  - instances/VP-602/evidence/verdict_table.md
  - instances/VP-602/evidence/dump_analysis.md
exit_ref: VP-602
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回 —— 单点 two-float 属已排除方向（refutes_kb: lstsq:no-viable-pass-route），8/8 Δ=0 仅复证；下一步：停止此分支。
```
