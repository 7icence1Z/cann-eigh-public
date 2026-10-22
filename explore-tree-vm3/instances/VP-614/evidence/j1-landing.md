# J1 — 4 文件落 variants/W25-V614-n200tile/

## 源（VP-608 实现）
`/home/wzh/go/cannjudge/eigh/work/W24-V608-nlargen/`

## 目标（本实例打包变体）
`/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V614-n200tile/`

## 落文件命令
```bash
V=/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V614-n200tile
S=/home/wzh/go/cannjudge/eigh/work/W24-V608-nlargen
mkdir -p "$V/op_kernel" "$V/op_host"
cp -p "$S/op_kernel/linalg_eigh.cpp"          "$V/op_kernel/linalg_eigh.cpp"
cp -p "$S/op_kernel/linalg_eigh_tiling.h"     "$V/op_kernel/linalg_eigh_tiling.h"
cp -p "$S/op_kernel/tiling_key_linalg_eigh.h" "$V/op_kernel/tiling_key_linalg_eigh.h"
cp -p "$S/op_host/linalg_eigh.cpp"            "$V/op_host/linalg_eigh.cpp"
```

## md5 比对（源 = 目标，逐文件一致）

| 文件 | 字节 | md5（源 = 目标） |
|---|---|---|
| op_kernel/linalg_eigh.cpp | 168,803 | `44f062bdd6be852662dae8296663432c` |
| op_kernel/linalg_eigh_tiling.h | 428 | `ed1cec1671d6c0a717884a3cc7a71059` |
| op_kernel/tiling_key_linalg_eigh.h | 320 | `c6c571dd0ab2d307eeca93a2df4fa32b` |
| op_host/linalg_eigh.cpp | 4,442 | `3ff5efbe5464a7ee699775c6f6a66d36` |

## 布局与既有变体一致
`variants/safe200/` 等均为 `op_kernel/{linalg_eigh.cpp,linalg_eigh_tiling.h,tiling_key_linalg_eigh.h}` + `op_host/linalg_eigh.cpp`，本变体同构 ⇒ 可被
`variants/switch-variant.sh W25-V614-n200tile` 直接切入 `submit/code`。

## 说明：与 VP-608 evidence 的字节数差异
VP-608 `j5-submittable-dir.md` 记 kernel 为 154,991 B，当前源文件为 168,803 B。
已核：当前文件的全部改动标记均为 `[W24-VP608]`（blkRows 相关，见下），无可归属其它波次的改动；
且 host md5 `3ff5efbe...` 与 vN200opt-20261020 的 `linalg_eigh_host.cpp` **逐字节相同**。
⇒ 字节数记录差异属 VP-608 evidence 的笔误，不影响实现同一性；本实例的判据以**当前 md5 与 diff 为准**。

## R=80 自证（n=200 的 blkRows 推导，代码内联）
kernel L2879-2890：
```
reservedB = iFloats*4 + n*4 + m1Floats*4 + 16*4 + aRows*n*4 + smallFloats*4
          = 1248*4 + 200*4 + 8*4 + 64 + 32*200*4 + 4960*4
          = 4992 + 800 + 32 + 64 + 25600 + 19840 = 51,328 B
availB    = EIGH_UB_USABLE(188,416) - 51,328 = 137,088 B
blkRows   = floor(137088 / (200*2*4=1600)) = 85 -> floor8 = 80      ⇐ R=80
ubFloats  = aRows*n + tBktFloats + smallFloats + n + m1Floats + 16 + iFloats
          = 6400 + 32,000 + 4,960 + 200 + 8 + 16 + 1248 = 44,832 floats = 179,328 B (95.2% of 188,416)
```
