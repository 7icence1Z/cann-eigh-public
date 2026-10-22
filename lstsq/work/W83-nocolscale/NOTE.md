# W83-nocolscale

- 基线：`W29-V708-tau-nozero`（kernel md5 `58c6abb8…`），A/B 均为真机实测
- 改动：关闭列均衡（LAPACK sgels 无此步，s_j ≡ 1）
- 真机：sid `6ad9d8df…`：c0 1.0 / 177.7 µs、c2 **0.75（崩）**、c11 0.999167
- 判读：证伪：colscale 虽非 LAPACK 步骤，但当前链路依赖它，不能关。

> 归档自 2026-10-22 晚的 lstsq × eigh 复用实验；完整台账见
> `docs/lstsq-W80-W86-eigh-reuse-20261022.md`。
