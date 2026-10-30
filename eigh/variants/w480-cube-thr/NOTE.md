# w480-cube-thr —— Cube 吞吐探针（MIX+AIC_1_2+SetBlockDim(20)），真机 12/12

**底座** `w476-good`

`见 work\w480\CUBE_GLUE.md 与 SUBMISSIONS.md`

## 说明

在 AIC block 0 上跑真实 f32 matmul 并计时，用来标定矩阵单元吞吐。

## 备注

**实测 5.23 GFLOP / 2.46 ms = 2.1 TFLOP/s = 1063 G MAC/s，约单个 AIV 向量核的 900 倍**；同时 12/12 Pass 证明 MIX 在判题机上完全可用 —— 「绝不用 MIX」是过时规则。分数 25.47。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `93caf06ff798eb75d733d75324e32956` (344,584 B)
- `op_host_linalg_eigh.cpp` md5 `eba27d1a318533694ae3fe757d52d99d` (8,839 B)
- `linalg_eigh_tiling.h` md5 `c523836e56a674e8cddbfd851834dc0f` (1,906 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w476-good` → 本变体：**+245 / −1 行**（`linalg_eigh.cpp`）

### 真机提交（明细见 `RESULT.md`）

| 提交 | 时间 | status | score |
|---|---|---|---|
| `6ae33e2d` | 2026-10-29T12:38:05.677Z | **Pass** | 25.47 |
| `6ae3e0d7` | 2026-10-30T00:12:07.293Z | **Pass** | 25.60 |

<!-- /VREC:AUTO -->
