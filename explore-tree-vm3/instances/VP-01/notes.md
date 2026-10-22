- 测试通道为 `gemini`（`gemini-7790`，`thinking=false`），通过 `gate/lease.py` 模块的 `chat()` / SQLite acquire/release；各档并发2、4各20次，`max_tokens=64`。
- 复现：`python3 -m py_compile /home/wzh/go/verimode3/instances/VP-01/evidence/run_vp01.py && python3 /home/wzh/go/verimode3/instances/VP-01/evidence/run_vp01.py | tee /home/wzh/go/verimode3/instances/VP-01/evidence/run.log`。
- 并发2：成功13/20（65%），p95 67.1313s，429请求0/20；有1次 HTTP code 0，空正文被计为失败。
- 并发4：成功13/20（65%），p95 35.0963s，429请求0/20；HTTP尝试中有2次503后重试，空正文被计为失败。
- 两档均未达成功率≥95%与p95<30s门槛，故 `FAIL`；零429不改变其它硬判据失败。
- 原始数据见 `evidence/concurrency-2.json`、`evidence/concurrency-4.json`；终端摘要见 `evidence/run.log`。
- 测试脚本只在运行时按档设 `max_inflight` 与 `_group_cap`，共享 `channels.yaml` 未更改。

## 2026-10-17 20:47 第三轮（重试加固后复测）
- 改动：`gate/lease.py` 新增空正文专项预算（`empty_retries`/`empty_backoff`，未配置时等价原行为）；`gate/channels.yaml` 仅 gemini 配 `empty_retries: 8`、`timeout_sec: 120`。
- 命令：`python3 tools/vp/vp01_single_channel.py --channel gemini --levels 2,4 --per-level 20 --out /tmp/vm3-VP-01/probe.json`
- cap=2：100%（20/20）、429=0、p95_dur=22.463s、p95_wait=166.523s
- cap=4：100%（20/20）、429=0、p95_dur=42.489s（>30s）、p95_wait=267.357s
- 判决：FAIL（唯一失败项=cap4 延迟）；根因=4 并发长尾；准入上限=2，实际保持 cap=1。
- 重试逻辑证明：`python3 tools/lease_empty_retry_test.py` ⇒ SELFTEST PASS。

## 2026-10-17 21:07 第四轮（第二窗口）
- cap2：100%、429=0、p95_dur=53.047s
- cap4：100%、429=0、p95_dur=31.949s
- 结论：p95 在 22–53s 抖动，与 cap 无单调关系；两轮均 FAIL，cap 保持 1。
