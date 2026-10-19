# 探索卡 · n-lastslot-c-error

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n-lastslot-c-error
parent: n-lastslot-numeric
domain: explore
假设: 最后槽的偏差来自 C[n-1][*] 在 QR 投影中的结构性错误（数据相关，非舍入）
已试动作:
  - 已排除：two-float 投影（VP-303 变差）、MGS2（VP-304 n64 变差）、pivoting（VP-305 恶化）、
    除法校正（V216 零收益）、clamp 阈值（V67/V71 无效）
  - 待做：本地跑 c1 形状（192x96x4 b4）找出超容差元素的**下标模式**（零额度）
结果: 不确定
证据指针:
  - ledger:107
  - card:explore/lstsq/n03-c-compensate.md
  - card:explore/lstsq/n04-mgs2.md
  - card:explore/lstsq/n05-pivot-static.md
候选子女方向:
  - n-c-error-index: 本地元素级定位（哪个 i/c 超容差）
  - n-c-error-vtv: 检查 vtv 极小步的 v_hat 模长偏差与 C 误差的相关
exit_ref: 待 W20 本地
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 存疑 —— NO_RESULT：仅本地定位计划；n03/n04/n05 已排除五条数值路径；下一步：零额度元素级定位。
```
