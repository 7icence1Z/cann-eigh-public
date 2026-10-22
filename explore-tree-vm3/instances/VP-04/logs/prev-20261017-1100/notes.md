# VP-04 测量记录
- 只对当前 WSL 主机做了 60 秒资源采样；没有人为启动额外任务或调用模型端点。
- 复现命令：`bash /home/wzh/go/verimode3/instances/VP-04/evidence/monitor.sh`。
- 记录文件：`evidence/resource-monitor.txt`；包含逐秒 reasonix RSS、MemAvailable、swap、oom_kill 与 dmesg 检索结果。
- 观察到 reasonix RSS 合计峰值 280676 kB（进程数 4–5），MemAvailable 最低 8344184 kB，swap 使用 343380 kB，oom_kill=0。
- 这些数值不是 6+6 目标负载的峰值，不能据此 PASS。
- 坑：仓库 README 记载 critic_pool 未接 gate/lease；脚本当前直连上游，按任务纪律未运行，避免绕过租约。
- 待办：critic_pool 接入 gate/lease 后，安排 6 个 run 与 6 个 critic_pool 并存压测，并全程采样 RSS/OOM/swap。
