# W25-V620-baseline · 判读表（回滚包）

对照物：当前 latest = `6ad71550193e507d8eaf13e3`（W24-V610-rowdma，pr 均分 0.656576，整批 **411 s**）。
目标：提交 `W25-V620-baseline` 后回到 **01:53 基态**（pr 均分 0.656576，整批 **≈371 s**，即 −9.7%~−10.7%）。

| 判据 | 机器可判定条件 | 预期 |
|---|---|---|
| R1 pr 逐位 | 12 case pr = `[1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]`（4 位小数口径） | 逐位相同 |
| R2 均分 | 平台 avg = `0.656576`（4/12 满分） | 不变 |
| R3 整批墙钟 | 整批 ≤ **390 s**（相对 411 s ≥5% 改善；目标 371 s） | ≈371 s |
| R4 n>128 守护 | tc2/tc8（n=256,b=4）、tc5/tc11（n=200,b=2）单 case time ≈ **95 µs** 且 pr=0 | 守护 return 生效 |
| R5 不回退到 Fail 区 | 不得出现 12/12 Fail（任一 case 全 0 且整批 ≥ 331 s 的 safe200/N200OPT 特征） | 不出现 |

## 判定规则

- **confirms（回滚成功）**：R1 ∧ R2 ∧ R3 ∧ R4。
- **falsifies（回滚包无效）**：R5 触发（说明提交的仍是 n>128 放开的 N200OPT 谱系）；
  或 R1 任一 case 与基态不同（说明提交了错误版本）。
- **阻塞项**：若 `submit/code` 未先被本 variant 覆盖而 worker 用 `--variant baseline` 提交，
  提交的是 `[N200OPT]`（kernel md5 `936c99bc…`）⇒ 必然触发 R5。**worker 侧必须校验 variant 名**。

## 数据来源

- latest pr/时间：`verimode3/reports/W25-TRIAL-MANIFEST-20261020.md:11`（2026-10-20 15:40 CDP 实测）
- 基态指纹：同上「与 01:53 基态 pr 逐位相同，但整批 411s vs 371s」
- n>128 守护：`variants/safe128/op_kernel/linalg_eigh.cpp:2707`
  `if (n > 128 || ((aUbFloats + qUbFloats + n + m1Floats) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE)`
