我在设计一个"多实例 AI agent 并行"的框架，跑在一台内存很紧的笔记本上。请给我**可落地的工程方案**（可联网检索最新实践；请优先给具体参数/命令，不要泛泛而谈）。

## 硬件与环境现状（实测）
- WSL2，Intel Ultra 9 275HX，24 逻辑核
- 内存：9.9 GB 总量，可用 8.2 GB；swap 3 GB（已用 0.3 GB）
- GPU：RTX 5060 Laptop，8 GB 显存（nvidia-smi 报 8151 MiB，空闲 6448 MiB，利用率 1%），但 **WSL 内 GPU 被 OS 屏蔽**（nvidia-smi 在 WSL 里报 "GPU access blocked by the operating system"），所以显存实际不参与推理
- 磁盘：ext4 644 GB 可用；/mnt/c（9p）仅剩 9.7 GB，且 /mnt/c 根为只读挂载

## 架构现状
- 5~6 个"编排实例"并行，每个实例 = 一个 headless CLI agent 进程（Go 单二进制，会起 node 子进程），内部再并发 6 个"批评者"HTTP 请求
- 逻辑并发 40~60 个 agent；真实在途 LLM 请求已限制为 20（令牌式租约，SQLite 记账）
- LLM 全部是远端 HTTP API（DeepSeek 官方 5 个 key + 本机回环桥），本地不做推理
- 每个实例一个独立 SQLite（WAL）状态库；每 70s 只允许一次"提交"（单进程串行写）
- 观测到的压力：单实例 RSS 50~90 MB，但随上下文增长；6 实例 + 6 个 Python 子进程 + 20 在途 HTTP 请求时，可用内存从 8.2 GB 掉到 4~5 GB

## 请回答（按收益排序）
1. 在 **9.9 GB RAM 的 WSL2** 上跑 6 个长驻 agent 进程 + 20 在途请求，最有效的 5 条 RAM 优化手段是什么？给具体配置值（如 .wslconfig 参数、python/node 堆上限、进程回收阈值）。
2. 有没有成熟开源架构能替代"自研多进程编排 + SQLite 状态"，且在**单机 10 GB 内存**下更稳？请比较 Ray / Temporal / Celery / LangGraph / AutoGen / CrewAI 的适用性与迁移成本，明确指出哪些是"杀鸡用牛刀"。
3. 长驻 agent 进程的内存增长如何控制？请给"上下文裁剪 / 进程回收 / 无状态化 / 每轮重建"的具体策略与触发阈值。
4. WSL2 特有的内存与 swap 调优（.wslconfig 的 memory / swap / autoMemoryReclaim / sparseVhd 等），在 10 GB 机器上怎么设最合理？
5. 如果要在同一台机器上把"逻辑并发 60 / 在途 20"再往上抬，瓶颈会先出现在哪里（内存、文件描述符、连接池、SQLite 写锁、还是上游限流）？怎么提前测出来？

请给结构化答案，带数字与命令。
