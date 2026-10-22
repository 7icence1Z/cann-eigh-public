# VP-14 本地速率闸门验证

- 按任务书运行本地 jsonl sink，不调用平台提交脚本或接口。
- 命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp14_rate_gate.py --count 10 --interval 70 --out /tmp/vm3-VP-14/rate-audit.json`
- 输出：submitted=10；9 个相邻间隔均 70.0s；min_gap_s=70.0；elapsed_s=630.0；本地 judge PASS。
- 本地账本提交计数与 10 条相等；jsonl sink 无平台 429 观测能力，结果仅记本地判定。
- `platform_check=false`：平台 used 增量无法在本实例的授权范围内核对，整体结果为 INCONCLUSIVE。
- 原始命令输出：`evidence/rate-gate-rerun.log`；结构化复核副本：`evidence/rate-audit-rerun.json`。
- 复现时会重置 `/tmp/vm3-VP-14` 隔离目录，并耗时约 11 分钟；不要切换到 platform sink。

## 2026-10-17 21:50 判据修订与收口
- registry VP-14 判据拆为「本地阶段（可判）+ 平台阶段（PLATFORM_PENDING）」。
- 本地阶段：10 条 9 个间隔全 70.0s、账本=10、无本地 429 ⇒ PASS。
- 实例原 INCONCLUSIVE 留档 evidence/result-instance.json（旧判据下的正确判断）。
