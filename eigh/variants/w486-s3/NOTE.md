# w486-s3 —— s2 + 段4 向量化转置（真机 n=50 RE）

**底座** `w486-s2`

`kernel 26dd7f80ccc9b4b70b59b371a5073a82 (344 193 B)；host 与 s2 相同`

## 说明

把 w490-t1 的段4 改动（用 TransDataTo5HD 替掉 8192 次跨步标量）合进 s2 主干。真机 n=15/16/64 大幅变快，但 **n=50 Runtime Error**。

## 备注

根因见 w486-s4：t1 的段5/6 用 pad 作 stride，而段4 其实按 vst=64 写，n=50 时 pad=56 != vst=64。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `26dd7f80ccc9b4b70b59b371a5073a82` (344,193 B)
- `op_host_linalg_eigh.cpp` md5 `625414e5fc3b868d1c9e2562a37e08d8` (4,393 B)
- `linalg_eigh_tiling.h` md5 `5889a5f8231b7f5810d830554ba2cb27` (1,673 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w486-s2` → 本变体：**+79 / −17 行**（`linalg_eigh.cpp`）

### 真机提交（明细见 `RESULT.md`）

| 提交 | 时间 | status | score |
|---|---|---|---|
| `6ae40219` | 2026-10-30T02:34:01.503Z | **Runtime Error** | 未计分（非 12/12） |

<!-- /VREC:AUTO -->
