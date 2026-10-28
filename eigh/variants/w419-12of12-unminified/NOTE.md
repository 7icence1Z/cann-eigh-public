# w419-12of12-unminified — 12/12 等价版，工程形态 + **未压缩源码**

**目的**：对照实验。`w417`（同形态但源码做过空白压缩）在真机报 `Compile Error`，
而 `best-submit-11of12`（同形态、**未压缩**、kernel 294 748 B）能正常运行。
且体积显然不是上限问题（11/12 比我们大 12 万字节也能跑）。
因此本包只改一件事：**源码不压缩**，其余与 `w417` 完全相同。

## 判读
- 若本包能编译并运行 → 是我那套空白压缩（删标点旁空格）弄坏了某处，**放弃压缩**即可（体积无限制）；
- 若本包也 Compile Error → 与压缩无关，是我们源码里某处新编译器不接受，需按报错定位。

## 文件
| 文件 | 字节 | SHA256 |
|---|---:|---|
| `CMakeLists.txt` | 360 | `650F11FAB6711603BCFEB1AF60463DB47F060DBCB67DE2CDDD8398E5C0EBB3DF` |
| `op_host/CMakeLists.txt` | 563 | `02333C3A83A459059BB0A96DF1D3627E2F78F457D2A22D08E56E29439B22DDCF` |
| `op_host/linalg_eigh.cpp` | 4105 | `6C1264AF522847AEF20F197B6D1657519DEAD1D3888916EBBE2C2D849D511EBB` |
| `op_kernel/CMakeLists.txt` | 307 | `D05A8A3F067AF24667C096C672C869B35F1CC854A201449455F86817929A2B07` |
| `op_kernel/linalg_eigh.cpp` | 229379 | `6C5B63A2B25203ABBFA567EDD1E5116B48E4ADF389C86A428F591D14DB0F6EDD` |
| `op_kernel/linalg_eigh_tiling.h` | 1093 | `06C508A0B789EA10C173BFA14F722D850C4AAA9EDD54DFED1F85B4BDF8868475` |
| `op_kernel/tiling_key_linalg_eigh.h` | 297 | `FC6D1489DE21FD86A0B8F3AE7BEE37CCEBE89310D5588248099CBD7D76E75473` |

## 粘贴对照（不要改路径）
| 平台位置 | 本地文件 |
|---|---|
| `op_kernel/linalg_eigh.cpp` | `project/op_kernel/linalg_eigh.cpp` |
| `op_kernel/linalg_eigh_tiling.h` | `project/op_kernel/linalg_eigh_tiling.h` |
| `op_kernel/tiling_key_linalg_eigh.h` | `project/op_kernel/tiling_key_linalg_eigh.h` |
| `op_host/linalg_eigh.cpp` | `project/op_host/linalg_eigh.cpp` |

源码与 `work/w386/pkg`（旧机器 **12/12**）**逐字节相同**，未做任何修改。
