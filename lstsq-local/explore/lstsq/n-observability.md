# 探索卡 · n-observability

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n-observability
parent: root
domain: explore
假设: 真机上可用 time 侧信道 + residuals 数值通道读出内部量，无需 PRINTF
已试动作:
  - W17-VP207 探针：sol 与 V70 逐位相同、4 档 iters 汇编可验
  - W17-VP208 time 标定：Δ≥36.4µs 保守下界；基线极差 8.07µs
  - W18-V214 指数→time 桶：c0 +1916 / c6 +2001 / c3 +2865（µs）
结果: 成功
证据指针:
  - exit_ref:W17-VP207/208
  - ledger:8
  - ledger:105
候选子女方向:
  - n-lastslot-threshold（用桶探针定阈值区间）
exit_ref: W17-VP207/208
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— time 侧信道已标定 Δ≥36.4µs（f-006），W19 无新增；下一步：仅作判读工具，不单独发。
```
