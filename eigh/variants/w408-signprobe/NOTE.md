# W408 · sign probe（受控实验，不是优化）

**一句话**：w408 = **w386-qv-2col 逐位不动** + 在最终写回前把**一整列特征向量**（列号 `n/2`，
所有矩阵都翻）取负。只为回答一个问题：新评测机是否还比较特征向量的**符号**。

## 一、改动（只动 `linalg_eigh.cpp`，+26 行，0 行修改/删除）

| 位置 | 函数 | 内容 |
|---|---|---|
| 5043–5058 | 文件作用域 | `constexpr bool kW408SignProbe = true;` + `kW408SignProbeColAuto`（真 = `n/2`）/ `kW408SignProbeCol`，辅助 `W408ProbeColumn(n)` |
| 5286–5292 | `KernelLinalgEigh::Process()`，`n<=50` 分支 | 单次 `DataCopyPad(gV,Q,cpV)` 之前：`Q[i*n+c] = -Q[i*n+c]`（i<n） |
| 5377–5380 | 同上，`n>50` 分支 | 每行 `Q.SetValue(c,gmQ[r*n+c])` 之后、`SetFlag`+`DataCopyPad(gV[r*n],Q,cpRow)` 之前：`Q[c] = -Q[c]` |

都是对**已算完的最终值**取负（`-x` 精确），**不加 DMA、不改算术、不重排、不动 UB 布局**。
另外 5 个文件（tiling 头、host、tiling_key、`qvec_w386.h`、`generate_qvec.py`）与 w386 逐字节相同。

## 二、验证（hostsim，27-config 动物园）

- **关开关**（`kW408SignProbe=false`）：与 w386 逐位相同，27 个 config 全部
  `maxdV=maxdW=0`、`#Vdiff=#Wdiff=0`。
- **开开关**：翻的列恰好是 `n/2`（含 n=15→7、n=50→25），每矩阵只有那一列变；
  **W 逐位不变**（27 config `#Wdiff=0`）；`max|VᵀV−I|` 与 w386 **完全相同**
  （转置乘对整列取负是精确取负 ⇒ 正交性不变）。
- 8 个必需 config 的严格口径（`|x-xref|<=5e-3+5e-3|xref|`）与列符号归一后：

| config | strict | sign-matched |
|---|---|---|
| n=256 b1 u0 | 0.3708 % | 0.00 % |
| n=256 b4 u0 | 0.3788 % | 0.00 % |
| n=256 b1 u1 | 0.3754 % | 0.00 % |
| n=200 b1 | 0.4800 % | 0.00 % |
| n=200 b3 | 0.4800 % | 0.00 % |
| n=128 b1 | 0.7568 % | 0.00 % |
| n=128 b4 | 0.7553 % | 0.00 % |
| n=64 b1 | 1.4893 % | 0.00 % |

（严格口径比 1/n 略小，因为该列里 |x| ≤ 2.5e-3 的小元素翻转后仍在容差内。）

## 三、presubmit / 包

- `presubmit.py w408-signprobe --expect=12 --expect-plat=8`：
  [1] devcheck PASS、[3] guard PASS、**[2] suite FAIL**；题面判据 **12/12 PASS**，
  平台代理 **0/12**（w386 本地是 8/12）。FAIL 只来自逐元素代理这道闸——**这正是实验要测的东西**。
- 包：`work/w408/w408-signprobe.zip`，36 004 B，
  SHA256 `A65CDCA5AEBFE5D272EEF598A604E5856D44B484760FE17C381385FF781543E1`；
  包内 `linalg_eigh.cpp` 230 143 B，SHA256 `5B9FA9E400AB9F06B3E5A86C4EC9705EAD568C038193D0AD9F04DB50E2AB77D9`。
  strip 后重建与源目录 **19/19 configs 逐位相同**。

## 四、判读

- 平台报 **12/12 且 0.00 %** ⇒ 新评测机**不比较符号** ⇒ w403 / w407 可用（n=200 省 ~100 ms），
  LAPACK 符号约定可以拆。
- 平台仍报 ~0.4–1.6 %（n=50 ~2 %、n=15/16 ~6.3–6.7 %）超差 ⇒ **符号仍参与判分**，
  符号约定必须保留。
