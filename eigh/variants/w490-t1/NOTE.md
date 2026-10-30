# w490-t1 —— 段4 用 TransDataTo5HD 替 8192 次跨步标量（真机 n=50 RE）

**底座** `w483-nows`

`kernel C663B08CD4E31FD2519C213EC9F9CA61 (341 989 B)，+81/-19 行，7 个 hunk`

## 说明

它是在 w483-nows 上直接改的，不是从 s2 改的，所以它的段5/6 从一开始就写 vst，导致「t1 -> t1b」的 diff 里看不到段5/6 的 stride 行 —— 这正是 w486 把 t1 合进 s3 时漏项的原因。

## 备注

真机 n=15 74.09 / n=16 65.44 / n=64 805.05 / n=50 Runtime Error。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `c663b08cd4e31fd2519c213ec9f9ca61` (341,989 B)
- `op_host_linalg_eigh.cpp` md5 `625414e5fc3b868d1c9e2562a37e08d8` (4,393 B)
- `linalg_eigh_tiling.h` md5 `5889a5f8231b7f5810d830554ba2cb27` (1,673 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w483-nows` → 本变体：**+79 / −17 行**（`linalg_eigh.cpp`）

### 真机提交（明细见 `RESULT.md`）

| 提交 | 时间 | status | score |
|---|---|---|---|
| `6ae3ff9b` | 2026-10-30T02:23:23.188Z | **Runtime Error** | 未计分（非 12/12） |

<!-- /VREC:AUTO -->
