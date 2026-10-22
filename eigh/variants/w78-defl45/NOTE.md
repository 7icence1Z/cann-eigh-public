# w78-defl45

- 基线：`eigh/best-submit-7of12`（= `w77-safe-v2`，kernel md5 `9cebfa89…`）
- 改动：M1DDlaed2 的 eps 2^-52 → 2^-45（单行，即 w52-par-defl45 的同一行）
- 真机：sid `6ad9cf82…`：tc2/tc8 的 pr **逐位不变**（0.9336/0.9453）；tc6 1.0 → 0.6099（1041 → 1501 ms）、tc12 0.9799 → 0.7058
- 判读：**证伪**：tol = 8·eps·max(|z|,|D|) ≈ 4.5e-12，而判据 rho·|z| 为 O(1)，要触发需 eps ~1e-8（远超 two-float ~2^-46）⇒ eps 路线不可行且有害。

> 归档自 2026-10-22 晚；完整台账见 `docs/W78-W79-eigh-真实提交台账-20261022.md`。
