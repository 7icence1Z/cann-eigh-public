# best-submit-7of12 —— 平台实测 7/12（2026-10-22）

来源变体：`eigh/variants/w73-btvec-ok`。**这是当前线上最优**（tc6 Pass 0.00% / 1714 ms）。

| tc | 结果 | 错误占比 | 用时 |
|---|---|---|---|
| 1,4,5,7,10,11 | Pass | 0.00% | 2.45 / 2.02 / 75.1 / 2.51 / 2.14 / 70.6 ms |
| 6 | Pass | 0.00% | 1714 ms |
| 2,8 | WA | 6.64% / 5.47% | 88.0 / 85.4 ms |
| 12 | WA | 2.01% | 1704 ms |
| 3,9 | WA | 100.00% | 3.98 us（守卫 n>200 快速返回） |

均分 = (100-错误占比) 的均值 = **82.16%**。上一档 `best-submit-6of12` 保留为回退点（6/12, 65.66%）。

## 提交面 = 这 4 个文件
- `op_kernel/linalg_eigh.cpp` / `op_kernel/linalg_eigh_tiling.h` / `op_kernel/tiling_key_linalg_eigh.h`
- `op_host/linalg_eigh.cpp`

## !! 关键红线（2026-10-22 实测）
per-case 墙 **< 1958 ms**：1714 ms 能跑（Pass），1958 ms（预测值）实测 **Runtime Error**。
所以任何 case 的目标用时必须 **<= 1.7 s**，不要拿 3000 ms 的同步超时当上限。
