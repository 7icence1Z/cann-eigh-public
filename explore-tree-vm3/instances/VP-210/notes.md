# VP-210 notes

- 怎么测：只读 `trial-ledger.jsonl` + `tools/result_fp.py` 的 `fp_of` 复算 103 行指纹；对 `submit/enqueue.py` 做三次 dry-run（命中 pr / 家族剪枝 / 未命中对照），全程不传 `--payload`，队列 154→154 无新增。
- 变体审计：`grep '\bdouble\b'` + `diff -rq submit/code work/W17-*` + solution 写回路径 grep，覆盖审计时刻已存在的 6 个变体（V73/74/76/77/78/79）。
- 结论：VP-207 预测 pr 必然等于 W16-V70 的 `7a042418c8154fbf`（命中历史）⇒ 零信息假设成立；VP-204 次高风险（0.55）。全台账同源率 82/103。
- 坑 1：`result_fp.py check` 会自动 `import_ledger` 写 `state/fp.db.json`；已先备份、跑完恢复（md5 1c68a01c… 与实验前一致）。
- 坑 2：W17 变体目录由 VP-201/203/205/207 实例并行写入，V73 的 cpp md5 在 3 分钟内从 83202942→892d1a→11073263；回滚点以 `submit/code` 与 W16-V70 为准。
- 坑 3：`enqueue.py` 的 `--predicted-pr` / `--mechanism-family` 都是可选参数，不传即绕过闸门；队列中已存在 VP-207 的 INCONCLUSIVE 占位 PENDING（id=154），本实例未改动。
- 复现：`python3 /tmp/vm3-VP-210-audit/audit.py`；`bash /tmp/vm3-VP-210-audit/dryrun_gate.sh`；`bash /tmp/vm3-VP-210-audit/compliance.sh`。
