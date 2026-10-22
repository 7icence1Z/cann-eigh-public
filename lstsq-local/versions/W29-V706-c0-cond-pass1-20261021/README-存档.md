# W29-V706-c0-cond · 存档（1/12 Pass 能力证明）

- sid: 6ad82996193e507d8e3a11cf
- 结果: c0 pr=1.0（Pass）、c6 pr=0、其余 10 case 与 V634 逐位相同；avg pr 0.910998 / total 403,853 µs
- 判据: cond = max|R_ii|/min|R_ii| < 100 时写原值，否则置 0（仅 n=16 生效）
- 结论: 能命中 c0 但误伤 c6（两者 cond 都 <100）⇒ 不存在 kernel 内可算判据
- 状态: **不占 latest**（latest 已回滚 6ad82a58… = V634）
- 用途: 后续若拿到 golden A/B，可作为「c0 已知可匹配」的对照件
