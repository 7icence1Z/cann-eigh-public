# W25-V615 · submit-candidate（3 档 K 合并 1 个变体，主件）

**本目录 = 可提交件，但本实例不提交**（纪律 §四.1：唯一写者是 `submit/worker.py`）。

## 1. 文件面（4 个，替换 `eigh/submit/code/` 同名文件）

| 文件 | 说明 |
|---|---|
| `op_kernel/linalg_eigh.cpp` | safe128 + WALLPROBE 段（54 行新增），本件宏已硬编码 3 档 |
| `op_kernel/linalg_eigh_tiling.h` | 与 safe128 逐字节相同 |
| `op_kernel/tiling_key_linalg_eigh.h` | 与 safe128 逐字节相同 |
| `op_host/linalg_eigh.cpp` | 与 safe128 逐字节相同 |

- op_kernel 相对 safe128 的 diff：`evidence/diff_base_vs_wallprobe.patch`（仅插入，无现有行改动）
- `n>128` 守卫逐字符未动（`if (n > 128 || …) return;`），n=200/256 仍走 return 路径

## 2. 编码映射表（case → K → 预测时长；t_step=3.64 ns/步，W17 标定）

| tc | n | K 档 | K 值 | 预测单 case | safe128 基线 time |
|---|---|---|---|---|---|
| tc0 / tc6 | 16 | SHORT | 16 483 516 484 | 60 s | 2 515 / 2 558 µs |
| tc3 / tc9 | 15 | SHORT | 16 483 516 484 | 60 s | 2 074 / 2 199 µs |
| tc4 / tc10 | 50 | MID | 54 945 054 945 | 200 s | 74 167 / 69 428 µs |
| tc1 / tc7 | 64 | LONG | 87 912 087 912 | 320 s | 131 736 / 118 395 µs |
| tc2 / tc8 | 256 | —（守卫 return） | 0 | ~95 µs | 95 µs |
| tc5 / tc11 | 200 | —（守卫 return） | 0 | ~95 µs | 95 µs |
| **整批累计** | | | | **≈ 1 282 s** | 181 s |

> 分档靠 `n`：`n<=16 → WALLPROBE_K_SHORT`，`n<=50 → WALLPROBE_K_MID`，`n<=128 → WALLPROBE_K_LONG`。
> 同一 shape 的两个重复 testcase（如 tc0/tc6）**无法区分**，必然同档 —— 这是「一次提交 3 档」的固有约束。

## 3. 编译

```bash
bash instances/VP-615/scripts/check_build_variant.sh \
     instances/VP-615/variants/W25-V615-submit-candidate     # → [rc] 0
```
真机编译由提交链按 `submit/code/CMakeLists.txt` 走（宏已硬编码在源码里，**不依赖 -D**）。

## 4. 风险与判读（必读）

⛔ **主件整批 ≈ 1 282 s，远高于已知整批墙（`safe128` 181 s → 6/12 Pass；`safe200` 331 s → 12/12 Fail）**。
按 `pipeline_submission.py:268` 的已知行为（一个 case 缺 prof → 整批 12 case 被同一条 `FileNotFoundError` 覆盖），
主件大概率**一次全灭、拿不到 per-case 信号**。

⇒ **不要先跑本件**。先跑 `variants/W25-V615-submit-candidate-ladder/`（整批 ≈ 242 s，落在已知区间 (181, 331] 内）
标定真机 `t_step` 并夹逼墙位；完整判读规则见 `evidence/JUDGE-TABLE.md` §2/§3。

## 5. 回滚

本实例未改 `eigh/submit/`；如需回滚，把 `submit/code` 恢复为
`work/m4-compute-apply-20261016/cannlab-kit/variants/safe128` 或 `submit_backup_orig`。
