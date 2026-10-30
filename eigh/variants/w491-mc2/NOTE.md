# w491-mc2 —— 多核屏障探针：证明工具链没有 SyncAll

**底座** `w486-s2`

`kernel a694c601fbc357ec8769cb5a9eb6fe14；host 与 s2 相同`

## 说明

把空壳 EighParSync() 换成 AscendC::SyncAll()，并在 n=64/uplo=1 单格上连打 64 次，用来从耗时增量直接读出单次屏障代价。

## 备注

**真机结果 = Compile Error，12 个 case 全部编译失败** => 判题工具链里根本没有 SyncAll。这一枪把跨核 A 路永久关闭，也解释了为什么要靠 GM 自旋屏障（历史上 WA 100%）。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `a694c601fbc357ec8769cb5a9eb6fe14` (340,913 B)
- `op_host_linalg_eigh.cpp` md5 `625414e5fc3b868d1c9e2562a37e08d8` (4,393 B)
- `linalg_eigh_tiling.h` md5 `5889a5f8231b7f5810d830554ba2cb27` (1,673 B)
- `tiling_key_linalg_eigh.h` md5 `c6c571dd0ab2d307eeca93a2df4fa32b` (320 B)

- 底座 `w486-s2` → 本变体：**+25 / −2 行**（`linalg_eigh.cpp`）

### 真机提交（明细见 `RESULT.md`）

| 提交 | 时间 | status | score |
|---|---|---|---|
| `6ae40436` | 2026-10-30T02:43:02.994Z | **Compile Error** | 未计分（非 12/12） |

<!-- /VREC:AUTO -->
