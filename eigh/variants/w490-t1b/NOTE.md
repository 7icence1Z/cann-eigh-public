# w490-t1b —— t1 的 n=50 修正版

**底座** `w490-t1`

`由 work\w490 生成；kernel md5 见该目录`

## 说明

把段4 的源缓冲按 64 x pad 分配，避免 n=50 时行回指/尾块回落。与 w486-s4 的修法不同（s4 是统一 vst），两者都通过了本地八格。

## 备注

s4 选择了 s4 的修法，本包未上机。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `69dc6d5f9bb5b41b7d78607dd08b36ad` (342,712 B)
- `op_host_linalg_eigh.cpp` md5 `625414e5fc3b868d1c9e2562a37e08d8` (4,393 B)
- `linalg_eigh_tiling.h` md5 `5889a5f8231b7f5810d830554ba2cb27` (1,673 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w490-t1` → 本变体：**+44 / −43 行**（`linalg_eigh.cpp`）

### 真机提交

**未提交过**（`RESULT.md` 不存在）。

<!-- /VREC:AUTO -->
