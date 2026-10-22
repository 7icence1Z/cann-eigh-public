# w79-btpar

- 基线：`eigh/best-submit-7of12`（= `w77-safe-v2`，kernel md5 `9cebfa89…`）
- 改动：M1DBacktransformGmVec 按列分片（sub/nSub），n>50 一律走向量化回溯
- 真机：sid `6ad9d1a8…`：tc6 1040.8 → 1038.7 ms（噪声内）、12 case pr 逐位不变
- 判读：**零收益** ⇒ 真机 n=200 的 ~1.0 s 不在回溯，而在 dstedc（同 n=200 的 tc2/5/8/11 只要 70–81 ms，差 14×）。

> 归档自 2026-10-22 晚；完整台账见 `docs/W78-W79-eigh-真实提交台账-20261022.md`。
