# W86-tf-full

- 基线：`W29-V708-tau-nozero`（kernel md5 `58c6abb8…`），A/B 均为真机实测
- 改动：two-float（TfD hi/lo）覆盖 xnorm/β/tau/denom/v/内积/回代/反缩放（存储仍 f32）
- 真机：sid `6ad9e026…`（修正版）：c0 1.0 / 270 µs、c2 **0.7523**、c11 **0（触发 nk-1 门禁）**、其余 9 个 0
- 判读：**证伪**：W36 的「f64 全过」是 Python 全程 f64；真机 A/B 是 f32 存储，TF 只提运算、中间量仍截断 f32 ⇒ 轨迹偏离 golden，两头不靠；时间还 ×4.8（c2 76.7 → 370.8 s）。

> 归档自 2026-10-22 晚的 lstsq × eigh 复用实验；完整台账见
> `docs/lstsq-W80-W86-eigh-reuse-20261022.md`。
