# W21-V245-sanitize — lstsq 提交面清洗版（未提交、未上机）

> 来源：`lstsq/best-submit-1of12`（kernel md5 `26eafbb04b04ce1da6d6ed77b50bbab5`，352 行）
> 本版：kernel md5 `1c46e7be2bc445064895741627d328d9`，361 行
> 日期：2026-10-20 · 分支 `feat/w21-ubsafe-clean` · **未 commit、未提交平台**

## 改了什么（两处，都是零语义变更的卫生项）

| # | 改动 | 位置 | 说明 |
|---|---|---|---|
| 1 | 删 7 处 `AscendC::PRINTF`（P0/P1/P9/P2/P3/P4/P5） | 原 L84-86 / 94 / 96 / 148 / 173 / 257 / 290 | 队规 5 要求提交版不含 PRINTF；真机上 print 会污染测时 |
| 2 | 加 UB 容量守卫 + 单一尺寸来源 | `Process()` 开头 | 原版**没有任何 UB 守卫**，扩形状/改 tile 时越界是静默的 |

守卫形态（与 eigh 同构：守卫在 `TPipe` 构造之前）：

```cpp
const uint32_t needRow = rowAlloc * sizeof(float) + 32u;
const uint32_t needT   = tAlloc   * sizeof(float) + 32u;
const uint32_t needCol = mMp      * sizeof(float) + 32u;
const uint32_t needSol = (mN * mK + 7u) / 8u * 32u + 32u;
const uint64_t needAll = needRow + needT + needCol*4u + needSol;
if (needAll > (uint64_t)LSTSQ_UB_USABLE) return;   // LSTSQ_UB_USABLE = 188416
...
pipe.InitBuffer(tRow, needRow);   // 守卫与分配同一组变量，不可能两套数
```

## 预期效果（可判读）

1. **pr 逐位不变**：两处改动都不碰算法、不碰 b3 写路径、不碰 DMA。若 pr 变了 ⇒ 说明我改错了，立即回滚。
2. **UB 占用不变**：512×256×4×3 仍是 28896 B / 15%（守卫在正常形状永不触发，已用 m=4096,n=2048 验证会正确拦截）。
3. **time 只可能变快**：少的 7 处 print 就是净收益；大 case（c2/c8，320 s 档）上 print 次数 = batch × 7，可忽略但方向确定。

## 判读口径

- 上机真编译 **0 error** 是第一个验收点（本地只有 `g++ -fsyntax-only`，且本机没装 CANN 头）。
- 若上机后 c0 从 1.0 掉下来 ⇒ 一定不是本次改动造成的（本次不动数值路径），去查 tiling/形状。
- 若 `VECTOR_CORE_EXCEPTION 507035` 仍在 ⇒ 与本守卫无关（本守卫只挡"总字节超 UB"，不挡对齐问题）。

## 回滚

直接用 `lstsq/best-submit-1of12`（md5 见上），无需其它操作。

## 没做的事（别以为是遗漏）

- 不动 `solution[n*k-1]`（b3 写 `solution[3nk]`）这条根因线 —— 那是 W15/V49 的活，属算法/写路径变量，必须单变量发。
- 不动 tile 大小、不动 DataCopyPad 策略 —— 属性能议题，按规范 1 冻结到 12/12 Pass 之后。
