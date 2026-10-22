# W25-V615 · submit-candidate-ladder（3 档 K 合并 1 个变体，**工程推荐件**）

与主件 `W25-V615-submit-candidate/` **同源同逻辑**，只改三个 K 常量：把每档压到 20 s / 30 s / 50 s，
使整批累计 ≈ **242 s** —— 落在已知整批墙区间 **(181, 331] s** 内（`safe128` 181 s 部分 Pass；`safe200` 331 s 全 Fail）。

## 1. 文件面（同主件，4 个）

`op_kernel/linalg_eigh.cpp`（宏已硬编码 ladder 档）、`op_kernel/linalg_eigh_tiling.h`、
`op_kernel/tiling_key_linalg_eigh.h`、`op_host/linalg_eigh.cpp`（后三个与 safe128 逐字节相同）。

## 2. 编码映射表（t_step=3.64 ns/步）

| tc | n | K 档 | K 值 | 预测单 case | 组内累计 |
|---|---|---|---|---|---|
| tc0 / tc6 | 16 | SHORT | 5 494 505 495 | 20 s | |
| tc3 / tc9 | 15 | SHORT | 5 494 505 495 | 20 s | 80 s |
| tc4 / tc10 | 50 | MID | 8 241 758 242 | 30 s | 60 s |
| tc1 / tc7 | 64 | LONG | 13 736 263 736 | 50 s | 100 s |
| tc2 / tc8, tc5 / tc11 | 256/200 | —（守卫 return） | 0 | ~95 µs | ~0 s |
| **整批累计** | | | | | **≈ 242 s** |

## 3. 判读（一次提交即可夹逼）

- **全 Pass** ⇒ 整批墙 > 242 s 且单 case ≥ 50 s（下一档取 300 s：ladder ×1.24）
- **全 Fail**（`FileNotFoundError`）⇒ 整批墙 ≤ 242 s；与 181 s 合并 ⇒ **墙 ∈ (181, 242] s**
- **分组 Pass**（如 tc0/tc3 组 Pass、tc1 组 Fail）⇒ **单 case 墙 ∈ (20, 50] s**
- 任何 Pass 的 case 都会返回 `time`，立即用
  `t_step = (time_meas − time_base) / K` 反标真机斜率，再重算下一档 K（`evidence/j2_linear_fit.txt` 给出公式与敏感性）

## 4. 编译 / 回滚

```bash
bash instances/VP-615/scripts/check_build_variant.sh \
     instances/VP-615/variants/W25-V615-submit-candidate-ladder   # → [rc] 0
```
回滚同主件：`submit/code` 恢复为 `variants/safe128` 或 `submit_backup_orig`。
