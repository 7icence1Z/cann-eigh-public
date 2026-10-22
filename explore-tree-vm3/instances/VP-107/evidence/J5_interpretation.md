# J3 / J5 证据汇总与真机判读（VP-107 · W13-V176-nosol）

## 三组同参数实测（m=32 n=16 k=4 batch=4 cores=4，aiv，seed 固定）

| 运行 | kernel | solution 写 | bad_sol | bad_res | res_worst_rel | 结果 | 日志 |
|---|---|---|---|---|---|---|---|
| A 变体 | work/W13-V176-nosol（删掉 DataCopyPad 块） | 无 | **256** | **0** | 2.325e-07 | FAIL（预期） | J3_run_v176.log |
| B 基线 | submit/code | 每 batch 全写 | 0 | 0 | 2.325e-07 | PASS | J3_run_baseline_submit.log |
| C 受控部分写 | /tmp/vm3-VP-107-partial（仅 b<batch/2 写） | batch 0,1 | **128** | **0** | 2.325e-07 | FAIL（预期） | J3_run_partial2of4.log |

- 未写元素数：A = 4 batch × 16×4 = **256**，与 bad_sol=256 **精确相等**；C = 2×16×4 = **128**，与 bad_sol=128 **精确相等**。
- 三组 res_worst_rel 完全相同（2.325e-07，margin=0.002）：solution 是否落盘对 residuals 数值**零影响** ⇒ 两路写互不干扰。
- A/C 的 RUN_RC=1、`[summary] FAIL` 是 harness 对 solution 缺失的必然判负，不是崩溃：4 次 attempt 全部正常完成（PRINTF P0→P9 全出，wall≈420ms），无 507035 / npuchk 异常。

## 真机 pr 判读（J5）

平台 `trial-ledger.jsonl` 的 `pr` 是**逐 case 元素通过率**（0~1，见 v12-rowfix 的 `pr:0.7516`、`pr:1`）。据此：

- **若真机这批 case 的 pr 全部为 0**：说明平台按"整例/整张量"判负（solution 缺失即该例全错），此时只能靠 baseline 同 case 的 pr≈1 与本次 0 对比来确认"solution 侧归零"；residuals 侧是否保持无法从 pr 单独看出，需查 case 明细的 score/元素统计。
- **若 pr 落在 ≈(m−n)/m 附近**（m=32,n=16 或 768,384 时均为 **0.5**）：这是最强证据 —— solution 的 n*k 个元素全错、residuals 的 (m−n)*k 个元素全对，**隔离实验成立**，且与本地 bad_sol=256 / bad_res=0 完全对应。
- **若 pr 与 baseline 持平（≈1）**：说明平台未校验 solution（或输出 GM 预置值刚好合法），该变体**不能**作为隔离实验，隔离假设被推翻，需复核平台判分口径。
- **若 pr 明显低于 (m−n)/m，或 baseline 本已低的 residuals 项再下降**：说明真机上两路写存在耦合（与本地零影响结论矛盾）⇒ 优先怀疑真机 UB / 事件同步（删块时同时删掉了 evW/evD 的 Set/Wait 对，本地仿真不复现竞态，需真机复核）。

结论：本地三组数据已把"solution 写与 residuals 数值互相独立"钉死；真机只需要看 pr 落点即可二分判定，判读规则如上。
