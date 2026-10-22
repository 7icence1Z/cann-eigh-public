# W26 提交面清洗事故记录 · 2026-10-20

## 事故

| 项 | 值 |
|---|---|
| 变体 | `W26-V621-clean`（V603/Axpy + 删 7 处 PRINTF + UB 守卫） |
| sid | `6ad7254b193e507d8eb8f034` |
| 平台结果 | **Runtime Error**（c0 RE，其余 11 case Skipped，total_time=0） |
| 本地 | `build_variant.sh --build-only` rc=0；`m=16 n=16 k=1 b=4` 与 V603 数值逐位一致 |
| 立即处置 | 回滚 latest → `W24-V603-vecaxpy`，sid `6ad72644193e507d8eb97d12`，**pr 0.991901 / 555,194µs**（已确认恢复） |

## 两个候选根因

1. **UB 守卫放在 `TPipe` 构造之前**（`if (needAll > 188416u) return;`）—— 该形态来自队友 `W21-V245-sanitize`（其 NOTE 明写「未上机」）。
   AscendC 的 `Process()` 入口提前 return 是否合法，本地 CPU 仿真无法判定（仿真不是真机执行体）。
2. **删除 PRINTF 改变了同步/屏障**：`AscendC::PRINTF` 在部分版本会插入 `PipeBarrier`/同步点；
   删掉后 `SetFlag/WaitFlag` 的时序窗口变化，可能在真机上触发 `VECTOR_CORE_EXCEPTION`/RE。
   历史反例：V228/V603 的 c0 也有 `if (blk >= mUsed) return;`，说明 return 本身在真机可用（但它在 `TPipe` 之后）。

## 判别实验（已发）

`W26-V623-noprintf` = **只删 7 处 PRINTF、不加守卫**（本地编译 rc=0、c0 数值与 V603 一致）。

| 结果 | 推论 | 下一步 |
|---|---|---|
| Pass / WA(pr 0.9919) | PRINTF 删除无害 ⇒ **守卫是元凶** | 守位移到 `InitBuffer` 之后，或放弃守卫（W21 的 UB 守卫在真机上不可用） |
| Runtime Error | 删 PRINTF 本身有害（屏障/初始化） | **放弃删 PRINTF**；W21 的「提交面清洗」在真机不可行，需改为插入显式 `PipeBarrier` 再验证 |

## 纪律

- 任何来自「未上机」变体的改动（W21 两份都是），移植后必须先做**单变量判别**（本事故就是一次反例）。
- `latest` 计榜：负结果必须先回滚再分析，不能挂着 RE 状态过夜。

## 判别结果（17:05 定稿）

| 变体 | 改动 | sid | 结果 |
|---|---|---|---|
| `W26-V621-clean` | 删 7 处 PRINTF + UB 守卫 | `6ad7254b…` | **Runtime Error**（c0 RE） |
| `W26-V623-noprintf` | **只**删 7 处 PRINTF | `6ad72716…` | **Runtime Error**（同上） |
| `W24-V603-vecaxpy`（回滚 1） | 原样 | `6ad72644…` | WA pr 0.991901 / 555,194 µs |
| `W24-V603-vecaxpy`（回滚 2） | 原样 | `6ad72824…` | WA pr 0.991901 / 555,540 µs |

**结论**：根因是「删 PRINTF」，**UB 守卫无罪**。机制未定（平台不回传 log）。

硬约束（写入队规）：
1. 提交版**保留 PRINTF**（线上最好版本就是带 7 处 print 的 V603）。
2. 清洗必须**逐处二分**（先删 P0 单发），不得一次删 7 处。
3. 队友的 `W21-V245-sanitize` 不要直接上机（已在本机判别为同类风险）。
4. latest 计榜：负结果立即回滚。

额度：今日 10/50（本轮净增 4 发：2 判别 + 2 回滚）。
