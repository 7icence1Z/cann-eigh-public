# W81-plain-dot-AB

- 基线：`W29-V708-tau-nozero`（kernel md5 `58c6abb8…`），A/B 均为真机实测
- 改动：A 侧 + B 侧点积都改普通顺序
- 真机：sid `6ad9d69c…`：c0 1.0 / 175.6 µs、c2 0.997070 / 113.1 s、c11 0.999167
- 判读：继续 +0.03%，趋于饱和；后续 w82–w85 均以此为基础。

> 归档自 2026-10-22 晚的 lstsq × eigh 复用实验；完整台账见
> `docs/lstsq-W80-W86-eigh-reuse-20261022.md`。
