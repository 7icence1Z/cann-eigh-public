# best-submit-28.40 —— 平台 **28.40 分 / rank 3**，12/12 PASS（2026-11-02）

> ⛔ **已被 [`../best-submit-34.34/`](../best-submit-34.34/NOTE.md) 取代（2026-11-03，榜面 34.34，SID `6ae9416d1dac5d235bb962fd`）。本目录仅作回退点保留。**

> **这是仓内当前唯一的提交包**，取代 `../best-submit-12of12-v2/`（W502，10-30 那代，榜面 26.68）。
> 判题机 `eigh__v2`，problem `6ae1a7d01dac5d235b315a19`。
> 仓外同源出货包 = `work\w549\qls1c\pkg`；仓内源码变体 = [`../variants/w549-qls1c/`](../variants/w549-qls1c/NOTE.md)。
>
> ⚠️ 本目录受 `.gitattributes` 的 `-text -whitespace` 保护（保持 LF 原始字节），改文件时勿转 CRLF。

## 身份（不许按目录名猜，也不许按 mtime 猜）

| 项 | 值 |
|---|---|
| 提交 SID | `6ae7af8b1dac5d235be6c6d5`（数字 ID 1063332） |
| 提交时间 | 2026-11-01T21:30:51Z |
| 状态 | **Pass 12/12**（`result[].testcase_status` 全 Pass，`precision_ratio` 全 1） |
| 榜面分 | **28.40 / rank 3**（来源：`work\w540\ourrow.py` 读 `/ranking` 的 `score` 字段） |
| kernel | **345 034 B**，md5 **`5659eba08d0d7d2eb4720f0353bf57de`** |
| 父版 | `work\w549\clus3\pkg`（SID `6ae7ab88…`，28.12） |
| 血缘 | `本包 = clus3 + S1 追赶瘦身`（`AGENTS.md` §0e⑧）；`clus3 = w541-b + kInvitMaxClus 2→3 + 簇内 MGS`（§0e⑥） |

⚠️ `get_submission` 返回的 `score` 字段是 `None`（该接口不给分），所以 28.40 只能来自 `/ranking`；
`theory_score` 也是 0。**任何自己乘出来的分数一律作废**（`AGENTS.md` §0e①）。

## 逐点（真机 µs，SID `6ae7af8b`，2026-11-02 11:4x 实读）

| tc | n | time (µs) | tbest | ratio | status |
|---|---|---|---|---|---|
| 01 | 15 | 50.81 | 33.07 | 0.6509 | Pass |
| 02 | 64 | 482.56 | 149.89 | 0.3106 | Pass |
| 03 | 256 | 189 846.75 | 1 096.06 | 0.0058 | Pass |
| 04 | 16 | 47.89 | 31.18 | 0.6511 | Pass |
| 05 | 50 | 309.26 | 108.99 | 0.3524 | Pass |
| 06 | 200 | 15 012.94 | 788.67 | 0.0525 | Pass |
| 07 | 15 | 52.27 | 33.16 | 0.6344 | Pass |
| 08 | 64 | 490.16 | 146.13 | 0.2981 | Pass |
| 09 | 256 | 185 435.38 | 1 102.94 | 0.0059 | Pass |
| 10 | 16 | 47.28 | 31.07 | 0.6571 | Pass |
| 11 | 50 | 311.57 | 109.44 | 0.3513 | Pass |
| 12 | 200 | 14 241.23 | 805.39 | 0.0566 | Pass |

**Σ = 4.0267**（小 8 格 **3.9059**，大 4 格 **0.1208**）。

⚠️ 这些数字是**那一刻**的 `tbest`；`tbest` 是跑步机（§1 实测过十几分钟掉 13 %），跨小时不可比。
`AGENTS.md` §0f.1 的 Σ 表是同一天早些时候的读数（小 8 格 3.9400 / 大 4 格 0.1209），差别来自 `tbest` 漂移，不是包变了。

## 为什么它能到 28.40（相对 `best-submit-12of12-v2` 的 26.68）

两处机制，都不改判题算术：

1. **`kInvitMaxClus` 2 → 3 + 簇内一次 MGS**（= `clus3`，+0.17 分）。
   判题 tc08 那颗 n=64 矩阵的最大 λ 簇恰好是 3 重，`kmax=2` 会把它踢进「QL 带 Z 重跑一遍」的慢路；
   放到 3 并补一次簇内 MGS 后 **tc08 780.83 → 502.88 µs（−36 %）**，n=64 两格拉平，12 格再无慢路。
   444 格簇谱扫描最差 `orth` 4.211e-06（门限 1e-4，23.7× 余量），且新快路全面优于原慢路。
2. **S1：QL 追赶瘦身**（+0.28 分）。3 hunk / 5 增 5 删，全在 `M1DSmallQL`，净源码 −19 B，
   `bitcmp` 16/16 逐位相同、语句数未变。真机 n=64 −2.7 % / n=50 −2.2 % / n=15 −1.1 % / n=16 −0.4 %。

## 编译

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

判题只上传 4 个文件（`AGENTS.md` §3.2）：`op_kernel/linalg_eigh.cpp`、`op_kernel/linalg_eigh_tiling.h`、
`op_kernel/tiling_key_linalg_eigh.h`、`op_host/linalg_eigh.cpp`。本目录另外附了三个 `CMakeLists.txt` 只为可直接编译。

## 回退链

`本包 (28.40)` → `../best-submit-12of12-v2/`（26.68，W502）→ `../best-submit-12of12/`（W353，v1）。

## 口径提醒

- **判题遇第一个非 Pass 立刻停**，后续全 `Skipped` 且无时间（`AGENTS.md` §0c.6）。
- **`ranking_submission_mode = latest`**：榜面永远是最后一笔提交，一次 CE/WA/RE/TLE 就把这一行换成 0 分。
- **180× / 173× 都在大 n**：n=200/256 的 ratio 只有 0.0525/0.0058，六个小格已 0.30~0.66。
  下一分只能来自 n=200/256 换算法，见 `AGENTS.md` §0f.9 的 Go/No-Go 表。
