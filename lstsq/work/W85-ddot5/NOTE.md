# W85-ddot5

- 基线：`W29-V708-tau-nozero`（kernel md5 `58c6abb8…`），A/B 均为真机实测
- 改动：点积改 BLAS ddot 的 5 路展开（Fortran 左结合）
- 真机：sid `6ad9db1e…`：c0 1.0 / **168.1 µs**、c2 0.997070 / **76.5 s**、c11 0.999167 / 17.7 s
- 判读：**pr 不变、时间 −32%**（c2 113.1 → 76.5 s）⇒ 同分最快，**当前 latest 基线**。

> 归档自 2026-10-22 晚的 lstsq × eigh 复用实验；完整台账见
> `docs/lstsq-W80-W86-eigh-reuse-20261022.md`。
