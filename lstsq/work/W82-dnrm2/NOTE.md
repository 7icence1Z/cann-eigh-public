# W82-dnrm2

- 基线：`W29-V708-tau-nozero`（kernel md5 `58c6abb8…`），A/B 均为真机实测
- 改动：xnorm 改 LAPACK dnrm2 分层缩放（scale/ssq 递推）
- 真机：sid `6ad9d75a…`：c0 1.0 / 171.8 µs、c2 **0.75（崩）**、c11 0.999583（差 1）
- 判读：证伪：c2 对 v 归一化极敏感，dnrm2 把它打回 0.75「平台台阶」；但 c11 从差 2 → 差 1。

> 归档自 2026-10-22 晚的 lstsq × eigh 复用实验；完整台账见
> `docs/lstsq-W80-W86-eigh-reuse-20261022.md`。
