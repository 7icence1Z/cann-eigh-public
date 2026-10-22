# M2（n>128 打通：按 batch 切片 GM workspace + tA/tQ 迁出 UB）验证报告

## 1. 修改摘要
1. **`code/op_kernel/linalg_eigh_tiling.h`**
   - 新增 `EighGmTfSlots(n) = 6 * n * n + 12 * n + 128` 与 `EighGmSliceFloats(n) = ((2 * EighGmTfSlots(n) + n * n + 127) / 128) * 128`。
   - 新增静态断言 `static_assert(EighGmSliceFloats(256) * sizeof(float) < 4 * 1024 * 1024, "slice < 4MB");`（单 batch 切片 3.43MB）。
2. **`code/op_host/linalg_eigh.cpp`**
   - `needGmWs = (tiling->n > 50 && tiling->n <= 256)`。
   - Workspace 按 `batch` 切片分配：`currentWorkspace[0] = needGmWs ? (numSlices * perSlice) : 0`（`n=256, batch=4` 总计 13.73MB）。
3. **`code/op_kernel/linalg_eigh.cpp`**
   - 新增 `M1DBacktransformGm`、`EighKahanNormSqGm`、`PostMGSAndNormalizeColsGm`、`M1DSolve2Gm`，支持直接读写 GM 上的 `gmQ`（`n * n` float 平面）。
   - `Process()` 中当 `n > 50` 时，`tA` 和 `tQ` 在 UB 仅分配单行 `n` 个 float（`n=256` 各 1KB），`tI` 放宽至 `n <= 256`（6.34KB），UB 总占用约 8.4KB << 188416B。
   - `50 < n <= 256` 分支按 `b` 索引 `wsB = workspace_ + b * EighGmSliceFloats(n)` 与 `gmQ = wsB + 2 * EighGmTfSlots(n)`，直接从 `Agm` 按 `uplo` 对称补全写入 `tGm(AB)`，求解后按行通过 `Q`（UB 单行缓冲）+ `DataCopyPad` 写回 `gV[r * n]`。

## 2. 本地全形状 CPU 仿真验证结果（seed=101, uplo=0）

| Shape (`n, batch, uplo, seed`) | Batch | `pr_V` | `mism` | `pr_w` | 反号列 | `λ_relmax` | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| `16 1 0 101` | 0 | 1.000000 | 0/256 | 1.000000 | 0/16 | 4.069e-08 | PASS |
| `15 1 0 101` | 0 | 1.000000 | 0/225 | 1.000000 | 0/15 | 4.384e-08 | PASS |
| `50 3 0 101` | 0 | 1.000000 | 0/2500 | 1.000000 | 0/50 | 5.699e-08 | PASS |
| `50 3 0 101` | 1 | 1.000000 | 0/2500 | 1.000000 | 0/50 | 5.903e-08 | PASS |
| `50 3 0 101` | 2 | 1.000000 | 0/2500 | 1.000000 | 0/50 | 5.938e-08 | PASS |
| `64 1 0 101` | 0 | 1.000000 | 0/4096 | 1.000000 | 0/64 | 5.368e-08 | PASS |
| `128 1 0 101` | 0 | 1.000000 | 0/16384 | 1.000000 | 0/128 | 3.251e-07 | PASS |
| `200 2 0 101` | 0 | 1.000000 | 0/40000 | 1.000000 | 0/200 | 8.196e-08 | PASS |
| `200 2 0 101` | 1 | 1.000000 | 0/40000 | 1.000000 | 0/200 | 2.586e-03 | PASS |
| `256 4 0 101` | 0 | 1.000000 | 0/65536 | 1.000000 | 0/256 | 3.110e-06 | PASS |
| `256 4 0 101` | 1 | 0.984955 | 986/65536 | 1.000000 | 4/256 | 7.768e-07 | FAIL (4 列反号) |
| `256 4 0 101` | 2 | 0.996170 | 251/65536 | 1.000000 | 1/256 | 5.874e-08 | FAIL (1 列反号) |
| `256 4 0 101` | 3 | 0.962418 | 2463/65536 | 1.000000 | 10/256 | 1.099e-07 | FAIL (10 列反号) |
