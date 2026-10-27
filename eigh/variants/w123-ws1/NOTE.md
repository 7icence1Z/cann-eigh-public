# w123-ws1 —— n>200 改单切片串行：把 workspace 申请量压回真机可用区间

## 1. 平台实测给出的两个硬边界

| 用例 | shape | workspace 申请量 | 平台结果 |
|---|---|---|---|
| tc6 / tc12 | n=200 b=2 | **20.01 MiB** | **Pass 1071 ms**（真机可跑） |
| tc3 | n=256 b=4 | **29.11 MiB** | 跑满 599 ms，输出 **100% 错** |
| tc9 | n=256 b=4 | 29.11 MiB | **Runtime Error** |

申请量 = `16 MiB(PAD) + numSlices × perSlice`，`perSlice(256) = 3.275 MiB`。

- 20.01 MiB 能跑、29.11 MiB 不能 ⇒ 真机 workspace 实际可用量卡在 **(20, 29] MiB**。
- tc3 用时 599 ms ≈ 4 × 140 ms，正好是我们 n=256 单矩阵的 4 倍 ⇒ **确认 tc3 真是 batch=4**，
  也就是说超量的根源就是「4 个切片」。

## 2. 改动（两处，都在 n>200 门控内）

kernel：
```cpp
const bool    ws1         = (n > 200);
const int64_t batchStart  = ws1 ? ((blkIdx == 0) ? 0 : batch) : batchStart0;
const int64_t batchStride = ws1 ? 1 : batchStride0;
```
只让 0 号核按 `0,1,2,3` **顺序**算完 batch 个矩阵（其它核空转、不碰 workspace），全部只用
**slice 0**。

host：
```cpp
const size_t numSlices = (tiling->n > 200) ? 1u : batch;
```
⇒ n=256 b=4 申请量 **29.11 MiB → 19.28 MiB**，正好是 W45 在真机验证过 n=256 的那个配置
（`docs/W45-真机跑通与根因-20261022.md`：16MB PAD + 单用户区，n=256 真机算对）。

**耗时不变**：原来是 4 个核各算 1 个矩阵（并行 560 ms），现在是 1 个核算 4 个（串行 4×140 ms）；
真机上本来只有 4 个核有活、其余 36 个空转。

## 3. 验收（本地）

| 项 | 结果 |
|---|---|
| 与 w120 逐位对比（n=256 b=4，两种 uplo，blocks=1 与 blocks=40） | **W、V 全部 `True`**（单切片串行不改变任何数值） |
| 判分三判据 sweep | 全 PASS（含 n=256 两 uplo） |
| n≤200 与 w100 逐位对比 | 200/64/50/16/15 全部 lam_diff=0、V_diff=0（n≤200 一行未动） |
| workspace 投毒 nan/big/rand | 6/6 一致 |
| 工具链符号门禁 | `[OK]` |
| UB 足迹 | n=256 90,592 B；n=64 19,744 B |
| 多块仿真（blocks=40/48，新加的 UB 投毒也开着） | 结果全对，无 NaN |

## 4. 判读表

| 平台结果 | 结论 |
|---|---|
| tc3/tc9 **Pass**（≈0.6 s） | workspace 上限是真凶 ⇒ **10/12**，剩 tc2/tc8 |
| tc3 仍有耗时但 WA / tc9 仍 RE | 不是申请量问题 ⇒ 下一个嫌疑是 `+16MiB` 基址偏移本身（W45 曾记录「+16MB 处不可写」），改为 kernel 不偏移、host 只申请 16MiB+单切片 |
| tc3 变 RE | 单核串行触发了别的限制（如 40 核不同步）⇒ 退回 w120 的并行映射 |

> 附带：本变体顺带把 n>200 的 UB 占用从 156,128 B 降到 90,592 B（上一发 w120 已做），
> 那是 tc3 从「秒崩 RE」变成「跑满 599 ms」的直接原因。
