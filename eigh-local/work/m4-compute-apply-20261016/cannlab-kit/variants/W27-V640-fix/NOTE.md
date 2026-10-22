# W27-V640-fix — eigh n≤200 放行链路上的两处真 Bug（试验 B）

> 基线：`/tmp/vm3-submit-code-N200OPT-backup-20261020`（N200OPT 谱系，12/12 Fail 的那版）
> 目的：修掉放行 n=200 时的**账本 bug**，再看真机 n=200 是否仍超墙。

## 改动（4 处，全部是「账本」而非算法）

| # | 文件 | 原值 | 新值 | 依据 |
|---|---|---|---|---|
| 1 | `op_kernel/linalg_eigh.cpp` | `wsSlots = 8n²+16n+256` | `13n²+24n+208` | W25 VP-613：旧式对 n>50 短 62% |
| 2 | `op_kernel/linalg_eigh.cpp` | `ZBT = QB + n*n` | `P + n*n` | W25 VP-617：`QB` 是 float 偏移，消费者按槽×2 ⇒ 越界 1.93 MB/核 |
| 3 | `op_host/linalg_eigh.cpp` | `perCore = 2*(6n²+12n+128)` | `2*(13n²+24n+208)` | 与 kernel 同源 |
| 4 | `op_host/linalg_eigh.cpp` | `needGmWs = n>50 && n<=128` | `n>50 && n<=200` | **W25 漏项**：host 上限仍 128，n=200 时根本不申请 workspace |

## 判据

- 真编译 rc=0（A2）
- n=200 数值误差 ≤1e-4（vs numpy eigh），且不再 12/12 Fail
- 真机单 case 耗时：>60 s 即判「仍超墙」（整批预算 <100 s）

## 预期

按 W25 的墙 ∈(181,331]s，即使修好账本，n=200 单 case 仍需 ~200 s ⇒ **大概率仍超墙**。
本试验的价值在于把「12/12 Fail 的原因是账本还是算法」彻底钉死。

## 回滚

`eigh/submit/code`（safe128，md5 `ac1924d7…`）。
