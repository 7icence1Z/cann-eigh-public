# W80-plain-dot-A

- 基线：`W29-V708-tau-nozero`（kernel md5 `58c6abb8…`），A/B 均为真机实测
- 改动：A 侧点积 tsum_add → 普通顺序累加（复用 V625-plain-dot 意图）
- 真机：sid `6ad9d5df…`：c0 1.0 / 177.4 µs、c2 0.996745 / 114.1 s、c11 0.999167、其余 9 个 0
- 判读：正收益：c2 0.994141 → 0.996745（+0.26%），时间 178.7 → 114.1 s（−36%）。

> 归档自 2026-10-22 晚的 lstsq × eigh 复用实验；完整台账见
> `docs/lstsq-W80-W86-eigh-reuse-20261022.md`。
