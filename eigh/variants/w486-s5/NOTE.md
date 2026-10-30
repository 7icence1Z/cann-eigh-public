# w486-s5 —— 段6 列符号扫描批行（4 行拼 64 lane），33.15 分

**底座** `w486-s4`

`kernel 005e459de9cf344358d49c0a64eb5b9b (350 889 B)`

## 说明

段6 原是一条 AC/MX 串行扫描（每行依赖上一行），不能直接批。改成两遍：先 Abs+Max 求全局列最大（max 与次序无关），再用掩码+前缀 max 链选唯一一项。±1 逐 bit 不变的论证靠「严格 > 才覆盖 = 全局最大里下标最小者」。

## 备注

只兑现 +0.28：段6 只占 n=15 的 157/2014 条。批行这条路到此为止（段2 乘数 1.0，段1 只有 1.33x）。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `005e459de9cf344358d49c0a64eb5b9b` (350,889 B)
- `op_host_linalg_eigh.cpp` md5 `625414e5fc3b868d1c9e2562a37e08d8` (4,393 B)
- `linalg_eigh_tiling.h` md5 `5889a5f8231b7f5810d830554ba2cb27` (1,673 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w486-s4` → 本变体：**+121 / −36 行**（`linalg_eigh.cpp`）

### 真机提交（明细见 `RESULT.md`）

| 提交 | 时间 | status | score |
|---|---|---|---|
| `6ae40cf9` | 2026-10-30T03:20:25.458Z | **Pass** | 33.15 |

<!-- /VREC:AUTO -->
