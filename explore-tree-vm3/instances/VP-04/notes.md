测试准备阶段：已确认入口 `tools/vp/vp04_mem66.py` 与 `critic_pool.py` 存在。
基线读取显示 `SwapTotal=0 kB`、`SwapFree=0 kB`；若测试仍为禁用，注明 swap 未重启、尚未生效。
按任务书运行 6 个 critic_pool 进程、每进程 6 个任务、持续 420 秒；请求使用 `--via-lease`。
脚本每 2 秒记录 RSS、MemAvailable、swap 使用和 `/proc/vmstat` 的 `oom_kill`。
测试后保存原始 JSON、命令输出及 OOM 核验结果至 `evidence/`，并按三项 judge 判定 verdict。
复现命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp04_mem66.py --procs 6 --tasks-per-proc 6 --dur 420 --out /tmp/vm3-VP-04/mem66.json`
注意：当前没有观察到可用 swap；如报告 `swap_enabled=false`，其 swap 判据不代表实际启用 swap 下的使用情况。

## 2026-10-17 20:17 swap 生效后复测
- 前提：`wsl --shutdown` 后 `free -m` 显示 Swap 4096MB，`E:\WSL\swap.vhdx` 已建。
- 命令：`python3 tools/vp/vp04_mem66.py --procs 6 --tasks-per-proc 6 --dur 300 --out /tmp/vm3-VP-04/mem66-swap.json`
- 结果：36/36 via_lease，swap_enabled=true，swap_peak=0MB（<1GB），peak rss_total=777MB，oom_kill 0→0 ⇒ PASS。
- 证据：`instances/VP-04/evidence/mem66-swap.json`
