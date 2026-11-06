# w480-cube-num —— Cube 数值探针（f32 vs HF32 精度），真机 12/12

**底座** `w476-good`

`见 work\w480\CUBE_GLUE.md`

## 说明

单次 64^3 f32 matmul 与向量参考对比，确认 cube 的数值是否够 1e-4 判据。

## 备注

**f32 差在 1e-4 内可用；HF32 是 6.9e-4 不可用。** 分数 25.68。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `4d50b7356f4a7c5b2b0b9a151689ab35` (344,585 B)
- `op_host_linalg_eigh.cpp` md5 `1cdbbf8fbb305e580b603122e6aa243a` (8,839 B)
- `linalg_eigh_tiling.h` md5 `c523836e56a674e8cddbfd851834dc0f` (1,906 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w476-good` → 本变体：**+245 / −1 行**（`linalg_eigh.cpp`）

### 真机提交（明细见 `RESULT.md`）

| 提交 | 时间 | status | score |
|---|---|---|---|
| `6ae33f47` | 2026-10-29T12:42:47.324Z | **Pass** | 25.68 |

<!-- /VREC:AUTO -->
