# w417-12of12-project — 12/12 等价版，工程目录形态（推荐提交）

**用途**：与 `w413-minified` 源码**逐字节相同**，只是换成平台工程目录形态（`CMakeLists.txt` + `op_host/` + `op_kernel/`），
每个文件路径唯一，手工粘贴不会放错槽。

**为什么推荐**：真机实测——扁平 4 文件包（w386 229 KB / w408 230 KB / w413 166 KB）在**新机器**上全部
`Compile Error`；而工程目录形态的 `best-submit-11of12` 能正常运行并产出 Wrong Answer。
所以新机器的提交路径只认工程目录形态。

## 目录
```
CMakeLists.txt                 360 B   取自 best-submit-11of12（平台原样）
op_host/CMakeLists.txt         563 B   同上
op_kernel/CMakeLists.txt       307 B   同上
op_kernel/linalg_eigh.cpp   166213 B   = w413-minified 的 kernel
op_kernel/linalg_eigh_tiling.h  986 B
op_kernel/tiling_key_linalg_eigh.h 265 B
op_host/linalg_eigh.cpp       3105 B   = w413-minified 的 op_host_linalg_eigh.cpp
```

## 粘贴对照（不要改路径）
| 平台位置 | 本地文件 |
|---|---|
| `op_kernel/linalg_eigh.cpp` | `project/op_kernel/linalg_eigh.cpp` |
| `op_kernel/linalg_eigh_tiling.h` | `project/op_kernel/linalg_eigh_tiling.h` |
| `op_kernel/tiling_key_linalg_eigh.h` | `project/op_kernel/tiling_key_linalg_eigh.h` |
| `op_host/linalg_eigh.cpp` | `project/op_host/linalg_eigh.cpp` |

CMakeLists 三个文件**保持平台原样**，不要动。

## 与旧机器结果的关系
源码 = `work/w386/pkg`（旧机器 **12/12，全部 0.00%**）的 token 等价压缩版，**未改任何数值逻辑**。

## 真机历史（新机器）
- `best-submit-11of12`（同形态，294 748 B）→ 能运行，tc1 **Wrong Answer 68.75%**（11/16 列），其余 Skipped；
- 扁平包 → 一律 `Compile Error`。

因此本包要验证的核心问题：**新机器是否仍认可我们 12/12 的数值**（若 tc1 也 WA 68.75%，说明参考约定变了，与包装无关）。
