# 20261021-brgvec-noprintf — BRG-VEC 去 PRINTF 版（真机已验证 n=16，n>50 仍有崩溃待查）

> 来源：`eigh/variants/w28-brg-vec`（kernel md5 `607d3b98656df414bb7cac23701eb9e7`，3075 行，160325 B）
> 本版：kernel md5 `34c8d79f35f494558712867ddc113947`，**3070 行**，159977 B
> 日期：2026-10-21 · 分支 `feat/w27-plain-dot` · 真机 CANNLab 910B3 · **未提交平台**

## 改了什么（一处，删 5 行）

| 改动 | 位置 | 说明 |
|---|---|---|
| 删 `EIGHPROBE` 尺寸探针（探针注释 + 跨 3 行的 `AscendC::PRINTF` + 尾随空行） | 原 L2835–2839 | 20261011 遗留；队规 5 要求提交版不含 PRINTF |

其余一行未动。`linalg_eigh_tiling.h` / `tiling_key_linalg_eigh.h` / `op_host_linalg_eigh.cpp` 与 `w28-brg-vec` 逐字节相同。

## 为什么必须删（这次有硬数据，不再只是队规要求）

启用 PRINTF 会改变**运行时 workspace 的形状**，不只是多打几行字：

| kernel json 字段 | 有 PRINTF | 无 PRINTF |
|---|---|---|
| `debugOptions` | `"printf"` | 字段消失 |
| `debugBufSize` | `78643200`（75 MiB） | 字段消失 |
| `workspaceSize`（n=16） | **78643200** | **0** |
| `workspaceSize`（n=64） | 78863360 | **220160** |
| `workspaceSize`（n=200×2） | 82843648 | **4200448** |

原因：`workspaceSize = 78643200 + 用户需求`，三形状都成立 ⇒ **75 MiB 是 PRINTF 转储缓冲区**，用户区在其后。
于是启用 PRINTF 时 kernel 若按「offset 0 是用户区」去写 workspace，就会覆盖转储缓冲区的控制块，
**下一条 PRINTF 立刻触发 `vector core exception`**（详见 `docs/W28-真机排查总结-20261021.md` 第五节）。

**副作用之一（意外收获）**：n=16 真机耗时 **16.7 ms → 3.30 ms（5 倍）**，结果逐位不变
（`max|AV−VL| = 1.245e-07`、`max|VᵀV−I| = 4.093e-08`）。此前所有真机耗时都被这 75 MiB 拖着。

## 真机实测结果（2026-10-21 18:20，无 PRINTF）

| n | batch | workspaceSize | 结果 | 结论 |
|---|---|---|---|---|
| 16 | 1 | 0 | **3.302 ms，正确**（1.245e-07 / 4.093e-08）| ✅ 通过 |
| 64 | 1 | 220160 | **vector core exception** | ❌ 待查 |
| 200 | 2 | 4200448 | **vector core exception**（blk 0、blk 1 各一）| ❌ 待查 |

崩溃详情：`fault kernel_name=LinalgEigh_1a55692b…_0`，`errcode:(0, 0x8000, 0)`，
`errorStr: When the D-cache reads and writes data to the UB, the response value returned by the bus is a non-zero value`，
`subErrType:4`。**已排除**：PRINTF 混扰（本版无 PRINTF）、UB 尺寸（n=64 仅需 21472 B，限 188416）、
`GetUserWorkspace` 偏移（差值实测为 0）、workspace 指针为空（非空）。

## ★ 与平台的已知差异（本版最重要的待查项）

kernel json 里有两个实现：`["…_0", "…_27"]`。本 harness 触发 **tilingKey `0`**，
故障核名正是 `…_0`；而平台在 n=64 上能给出 `pr = 0.9336`（结果非零、未崩），
推断平台走的是另一条 tiling key。**只有 `_0` 存在该缺陷**——这是"设备崩、平台不崩"最可能的解释，
但**尚未验证**（无法在本地确认平台实际 tiling key）。

## 判读口径

- 上机：n=15/16 → 应 PASS 且 pr=1.0000；n=50 → pr≈0.9801/0.9804（与归档一致）。
- **不要**用本版的时间数字与历史版本跨版本比较（历史数字含 75 MiB 转储缓冲区开销）。
- 若 n≤50 的 pr 与归档不逐位一致 ⇒ 立刻回滚，说明删 PRINTF 影响了别的东西。

## 回滚

用 `eigh/variants/w28-brg-vec`（md5 `607d3b98…`，3075 行）。
