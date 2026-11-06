# w486-s2 —— 当前最好成绩 29.99 的包（s 系列主干）

**底座** `w483-nows`

`kernel c7225c71a774356ba355fafe9a6c04c2 (338 897 B) + host 625414e5fc3b868d1c9e2562a37e08d8`

## 说明

s 系列的主干版本，也是 s3/s4/s5 的共同底座。它本身是 w483-nows 的镜像填充减半版（3n(n+1)/2 -> n(n-1)），并带上 needGmWs = n>64 这个关键修复（没有它 n=64 会吃 ~1.4 ms 的 workspace 清零税）。

## 备注

w486 族全部沿用它的 host / tiling.h / tiling_key，只有 kernel 变。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `c7225c71a774356ba355fafe9a6c04c2` (338,897 B)
- `op_host_linalg_eigh.cpp` md5 `625414e5fc3b868d1c9e2562a37e08d8` (4,393 B)
- `linalg_eigh_tiling.h` md5 `5889a5f8231b7f5810d830554ba2cb27` (1,673 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w483-nows` → 本变体：**+46 / −16 行**（`linalg_eigh.cpp`）

### 真机提交

**未提交过**（`RESULT.md` 不存在）。

<!-- /VREC:AUTO -->
