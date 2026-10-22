# VP-07：engine 多 campaign 隔离

- 执行入口：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp07_campaign_isolation.py --out /tmp/vm3-VP-07/journal-check.json`。
- 脚本覆盖 6 个独立 db 与同一 db 内 6 campaign 并行，各执行 `GOAL→P0A→P0B→GENERATE→DECOMPOSE→CRITIQUE`。
- 独立库判定：每库 6 条本 campaign 记录，跨库记录 0；`seq_bad/state_mismatch/replay_bad/chain_bad` 均为 0，status 均为 `CRITIQUE`。
- 共享库判定：6 个 campaign 迁移链、状态、序号与回放均一致；`cross_records=180` 为共享库预期的其它 campaign 记录，不是独立库泄漏。
- 原始 JSON：`instances/VP-07/evidence/journal-check.json`；命令输出：`instances/VP-07/evidence/vp07-campaign-isolation-run.txt`。
- 复核 JSON：`python3 -m json.tool instances/VP-07/result.json` 与 `python3 -m json.tool instances/VP-07/evidence/journal-check.json`。
