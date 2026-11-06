# w486-s4 —— 修好 n=50 的段4 转置版，32.87 分

**底座** `w486-s3`

`kernel fc1e4ce4d5f08c7010c80f1a69a7c64b (344 916 B)；host/tiling 三件与 s2 逐字节相同`

## 说明

两处一起改才修好 n=50：(1) 段4 的 dst 行距用 vst（消除同一指令内 dst 重复）；(2) 段5/6 的 stride 从 pad 同步成 vst。只改 (1) 不改 (2) 会让 n=50 从 RE 变成更难查的数值错误。

## 备注

顺带把「同一指令内 dst 两两不同」加进 hostsim shim 的断言，这类非法指令形状现在本地可见。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `fc1e4ce4d5f08c7010c80f1a69a7c64b` (344,916 B)
- `op_host_linalg_eigh.cpp` md5 `625414e5fc3b868d1c9e2562a37e08d8` (4,393 B)
- `linalg_eigh_tiling.h` md5 `5889a5f8231b7f5810d830554ba2cb27` (1,673 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w486-s3` → 本变体：**+44 / −43 行**（`linalg_eigh.cpp`）

### 真机提交（明细见 `RESULT.md`）

| 提交 | 时间 | status | score |
|---|---|---|---|
| `6ae40836` | 2026-10-30T03:00:06.985Z | **Pass** | 32.87 |

<!-- /VREC:AUTO -->
