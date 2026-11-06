# w413-minified — w386 的 token 等价压缩版（166 213 B）

**用途**：解决平台网页编辑器/手工粘贴的体积问题。逻辑与 `work/w386/pkg`（真机 12/12）**完全等价**。

## 文件
| 文件 | 字节 | SHA256 |
|---|---:|---|
| `linalg_eigh.cpp` | 166213 | `536C15D0CA163FCAC817735E6711B8CD1472C9BC6E79BCFDC2F16111537D50B0` |
| `linalg_eigh_tiling.h` | 986 | `3CB245F085A055188BECFFFB032615324EC7533E3C9E0D8C6DB65A2D5CBFD24E` |
| `op_host_linalg_eigh.cpp` | 3105 | `7DACFF83D3C4E0FE55AA0F79E0B1C887212F282CBE74E2C672DD1B452E6B6068` |
| `tiling_key_linalg_eigh.h` | 265 | `1007F384CBFFF6B5E0C2F4B92A1E5F5421AEF54D795DEEAD693DCB33BC6E47B4` |

## 等价性证据（全部为零）
- 27/27 配置逐位：`max|dV| = max|dW| = 0`，`#Vdiff = #Wdiff = 0`；
- 17 组配置 + n=64 b=1 + n=200 b=3：18/18 输出**二进制完全相同**（逐配置 sha256 相等）；
- `git diff -w --ignore-blank-lines` 与原版**为空**；去掉全部空白后逐字节相同；
- pp-token 流 75 756/75 756 一致，字面量 3/3，纯 CRLF、无 BOM；
- `presubmit.py --expect=12 --expect-plat=8`：devcheck/suite/guard PASS，12/12 题面 + 8/12 代理。

## 提交形态
**扁平 4 文件**：`linalg_eigh.cpp` 粘到 `op_kernel/linalg_eigh.cpp`；
`op_host_linalg_eigh.cpp` **必须**粘到 `op_host/linalg_eigh.cpp`（同名不同目录，放错即 Compile Error）。
工程目录形态请用 `../w417-12of12-project/`。
