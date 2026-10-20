# W26-V623-noprintf — 判别实验：只删 PRINTF

> 来源：`work/W24-V603-vecaxpy`（含 Axpy）→ 删 7 处 `AscendC::PRINTF`，**不加任何守卫**。
> 目的：二分 `W26-V621-clean` 的 Runtime Error 是「UB 守卫」还是「删 PRINTF」造成。

## 结果（2026-10-20）

- sid `6ad72716193e507d8eb9fe05` → **Runtime Error**（c0 RE，其余 Skipped）
- ⇒ **根因是「删 PRINTF」**，与 UB 守卫无关。
- 回滚：`W24-V603-vecaxpy`（`6ad72644…`，pr 0.991901 / 555,194 µs）

## 为什么保留这个目录

它是一份**负结果证据**：证明「提交面清洗 = 删 PRINTF」在本工程的真机上不可行。
任何后续清洗实验请按「逐处二分」推进（先只删 P0），不要一次删 7 处。

## 机制（未定）

平台不回传 log，无法直接定位。两个候选：
1. `SetFlag/WaitFlag` 时序暗依赖 PRINTF 插入的同步/屏障；
2. 删 print 后编译器优化改变某个 UB 写循环的可见性。

若要继续，建议改为「保留 PRINTF + 显式 `PipeBarrier`」路线，并单发验证。
