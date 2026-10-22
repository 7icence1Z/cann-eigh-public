# W27-V631-barrier — 「删 PRINTF 后 RE」的死因判别（试验 J）

> 基线 `W26-V623-noprintf`（V603 删光 7 处 PRINTF，真机 **Runtime Error**）
> 目的：验证「PRINTF 在真机上充当流水线屏障」这一假说。

## 改动

在 6 个原 PRINTF 位置插入 `AscendC::PipeBarrier<PIPE_ALL>()`（P0/P1/P9/P2/P3/P4/P5 归并为 6 处）。

## 判据

| 结果 | 结论 |
|---|---|
| 不再 RE（WA/pr 0.9919） | PRINTF 的**屏障语义**是关键 ⇒ 后续可用「无 print + 显式 barrier」换取干净提交面 |
| 仍 RE | PRINTF 还承担别的语义（初始化/符号可见性），**放弃删 print 路线** |

## A2 补充手段

`msSanitizer`（内存/同步检查）跑同一 shape，抓具体越界点或未初始化读。

## 回滚

`work/W24-V603-vecaxpy`。
