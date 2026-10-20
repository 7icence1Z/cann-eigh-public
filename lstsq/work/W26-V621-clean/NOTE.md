# W26-V621-clean — lstsq 提交面清洗版（V603/Axpy 基线）

> 来源：`work/W24-V603-vecaxpy`（kernel 420 行，含 Axpy 向量化；线上 latest `6ad71ec9…`）
> 本版：kernel 419 行，`PRINTF` **0 处**；`pr` 与来源逐位一致（本地 `m=128 n=64 k=4 b=1` 实测）
> 日期：2026-10-20 · 分支 `feat/w25-crosscheck`
> **真机结果：Runtime Error（sid `6ad7254b…`，c0 RE）—— 本变体不可用，仅作判别证据保留。**
> 判别：只删 PRINTF 的 `W26-V623-noprintf` 同样 RE ⇒ 根因是「删 PRINTF」，不是 UB 守卫。
> 详见 `docs/W25-交叉验证-20261020.md` §5。

## 改了什么（两处，零语义变更）

| # | 改动 | 说明 |
|---|---|---|
| 1 | 删 7 处 `AscendC::PRINTF`（P0/P1/P9/P2/P3/P4/P5） | 沿用本仓库 W21 的队规 5：提交版不得含调试打印 |
| 2 | 加 UB 容量守卫（`needAll > 188416 → return`） | 守卫与 `InitBuffer` 共用 `needRow/needT/needCol/needSol/needS`，杜绝两套数 |

> 与 `W21-V245-sanitize` 的关系：同一套卫生改动，但**移植到 V603（Axpy）基线**——
> W21 版基于 `best-submit-1of12`（351 行，无 colscale/lastslot/Axpy），不能直接当线上版用。

## 预期与判读

1. `pr` 逐位不变（0.9919，8×total−1 + c2 28 元素）。若变 ⇒ 本次改错，立即回滚。
2. UB 占用不变（512×256×4×3 实测 28896 B / 15%；守卫在正常形状不触发）。
3. **time 只可能变快**：c0（唯一 Pass，≈196 µs）受 7 行 print 的影响比例最大，是本次的主要观测点；
   c2/c8（≈320 s 档）可忽略。

## 回滚

直接用 `work/W24-V603-vecaxpy`（= 线上 `6ad71ec9…` 的源）。

## 没做的事

- 不动 `solution[n*k-1]` / b3 写路径（W15/V49 根因线）。
- 不动 tile、不动 DMA 策略（按规范 1 冻结到 12/12 Pass 之后）。
