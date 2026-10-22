# W84-residuals-plain

- 基线：`W29-V708-tau-nozero`（kernel md5 `58c6abb8…`），A/B 均为真机实测
- 改动：residuals 平方和改普通顺序累加
- 真机：sid `6ad9da60…`：与 w81 完全一致（c2 0.997070、c11 0.999167）
- 判读：零变化 ⇒ **pr 只看 solution，residuals 不参与判分**。

> 归档自 2026-10-22 晚的 lstsq × eigh 复用实验；完整台账见
> `docs/lstsq-W80-W86-eigh-reuse-20261022.md`。
