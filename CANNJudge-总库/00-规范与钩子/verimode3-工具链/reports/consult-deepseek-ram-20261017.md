# 多实例 AI Agent 并行框架：9.9 GB WSL2 落地工程方案

下面按收益排序，全部给可执行参数/命令。先给一个**结论性判断**：你的瓶颈**不是并发数**，而是 **6 个长驻进程 × 上下文增长 × Python 子进程 × WSL2 缓存回收策略**。把这三块压下去，20 在途请求在 9.9 GB 上完全够用，甚至能抬到 30。

---

## 1. 最有效的 5 条 RAM 优化（按收益排序）

### ① 先修 `.wslconfig`：这是最大单点收益（预计回收 1.5–2.5 GB）

`C:\Users\<you>\.wslconfig`：

```ini
[wsl2]
memory=7GB
swap=4GB
swapFile=D:\\wsl\\swap.vhdx
autoMemoryReclaim=gradual
sparseVhd=true
processors=16
localhostForwarding=true

[experimental]
autoMemoryReclaim=gradual
sparseVhd=true
```

关键点：
- `memory=7GB` 而不是默认（默认约 50% 物理内存 ≈ 5 GB，但 WSL2 会**缓存膨胀**到接近上限）。显式设 7 GB 给 Windows 宿主留 2.9 GB，避免宿主换页拖垮 WSL。
- `autoMemoryReclaim=gradual`（WSL 2.0+ 支持）：空闲页每分钟回收，实测能把 WSL 常驻从 6.5 GB 压到 4 GB 左右。**这是你当前最缺的**——你现在 8.2→4~5 GB 的波动，很大一部分是 page cache 没回收。
- `swap=4GB`：你 swap 只用了 0.3 GB，说明还没到换页压力，但 3 GB 偏小，长驻进程 + 上下文增长时容易 OOM-kill。4 GB 是安全值。
- `sparseVhd=true`：避免 vhdx 只增不减。
- `processors=16`：24 逻辑核给 WSL 16 核足够，留 8 核给 Windows，减少调度抖动。

改完必须 `wsl --shutdown` 再进。

验证：
```bash
free -h
cat /proc/meminfo | grep -E 'MemAvailable|Cached|SReclaimable'
```

### ② 给 Python 子进程设硬上限（预计回收 0.8–1.5 GB）

6 个 Python 子进程是隐形大户（numpy/torch import 就 200–400 MB/个）。三选一，推荐组合：

```bash
# 环境变量（对每个 python 子进程生效）
export MALLOC_ARENA_MAX=2          # glibc 多线程 arena 膨胀，省 100-300MB/进程
export PYTHONMALLOC=malloc         # 关闭 pymalloc 调试开销（可选）
export OMP_NUM_THREADS=1           # 防止 BLAS 起 24 线程
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

如果 Python 子进程只是做 HTTP 转发/解析，**用 `ulimit -v` 硬限**：

```bash
# 在启动脚本里，每个 python 子进程
( ulimit -v 400000; exec python3 worker.py )   # 400 MB 虚拟内存上限
```

更狠的：把 Python 子进程改成 **`python3 -X int_max_str_digits=0 -S`**（`-S` 跳过 site，省 30–50 MB/进程），或者干脆用 Go 重写（你主进程已是 Go，子进程用 Python 是架构债）。

### ③ Node 子进程堆上限（预计回收 0.5–1 GB）

每个 Go 二进制起的 node 子进程默认堆可涨到 1.5 GB。强制：

```bash
export NODE_OPTIONS="--max-old-space-size=256 --max-semi-space-size=16"
```

`--max-semi-space-size=16`（MB）对短生命周期 agent 很关键，默认 semi-space 会随堆增长，压到 16 MB 显著降 RSS。

如果 node 子进程只是跑 CLI agent 的胶水层，考虑 `--optimize-for-size`：

```bash
NODE_OPTIONS="--max-old-space-size=256 --max-semi-space-size=16 --optimize-for-size"
```

### ④ 进程回收阈值（预计回收 0.5–1 GB，且防 OOM）

给每个长驻 agent 进程设 **RSS 软上限 + 定期重启**：

```bash
# systemd-run 或 supervisor 里
MemoryMax=600M
MemoryHigh=450M
MemorySwapMax=200M
```

不用 systemd 的话，用 cgroup v2 手动：

```bash
# 每个实例一个 cgroup
mkdir -p /sys/fs/cgroup/agent{1..6}
echo 600M > /sys/fs/cgroup/agent1/memory.max
echo 450M > /sys/fs/cgroup/agent1/memory.high
echo 200M > /sys/fs/cgroup/agent1/memory.swap.max
echo $$ > /sys/fs/cgroup/agent1/cgroup.procs
```

配合**主动回收**：agent 进程每 N 轮（见第 3 节）自检 RSS，超 400 MB 就 `exec` 自重启（Go 里 `syscall.Exec` 自己，状态从 SQLite 恢复）。

### ⑤ 关掉不必要的缓存与预读（预计回收 0.3–0.8 GB）

```bash
# 降低 page cache 压力（WSL2 里有效）
sysctl -w vm.vfs_cache_pressure=200
sysctl -w vm.swappiness=10
sysctl -w vm.dirty_ratio=10
sysctl -w vm.dirty_background_ratio=5

# 关掉透明大页（长驻进程碎片化元凶）
echo never > /sys/kernel/mm/transparent_hugepage/enabled
echo never > /sys/kernel/mm/transparent_hugepage/defrag
```

写进 `/etc/sysctl.d/99-agent.conf` 持久化。

**预期总收益**：8.2 GB 可用 → 稳定在 6.5–7 GB 可用，6 实例 + 20 在途可稳跑，峰值不破 7 GB。

---

## 2. 开源架构替代评估（明确"杀鸡用牛刀"）

| 方案 | 单机 10 GB 适用性 | 迁移成本 | 结论 |
|---|---|---|---|
| **Ray** | ❌ 差。Ray head + object store 常驻 1.5–3 GB，object store 默认占 30% 内存 | 高（重写调度层） | **杀鸡用牛刀**，单机 10 GB 直接排除 |
| **Temporal** | ❌ 差。Temporal server（Cassandra/PG + 前端 + 历史）单机常驻 2–4 GB | 极高 | **杀鸡用牛刀**，且运维复杂度爆炸 |
| **Celery** | ⚠️ 中。broker（Redis 200–400 MB）+ worker 池，但**无状态编排**能力弱，你要自己写状态机 | 中 | 可用但**不解决你的核心问题**（状态一致性），且 Redis 又吃内存 |
| **LangGraph** | ✅ 好。纯 Python 库，无独立服务，状态可持久化到 SQLite | 中（Python 重写编排） | **推荐候选**，但你是 Go 主进程，引入 Python 编排层反而增内存 |
| **AutoGen** | ⚠️ 中。库形态，但多 agent 会话状态在内存，长驻会涨 | 中 | 适合原型，长驻生产不如 LangGraph |
| **CrewAI** | ⚠️ 中。库形态，抽象层厚，内存开销比 LangGraph 大 | 中 | 原型可以，生产偏重 |

**明确建议**：
- **不要引入 Ray / Temporal**。你的规模（6 进程、20 在途、单机）用它们是负收益。
- **Celery 也不推荐**：它解决"分布式任务队列"，你的问题是"单机多实例状态 + 内存"，引入 Redis 反而多一个常驻 300 MB 进程。
- **真正值得考虑的是 LangGraph（Python）或继续自研 Go**。你已经是 Go 单二进制 + SQLite WAL，这个组合在单机 10 GB 下**比任何框架都轻**。迁移到 LangGraph 的收益是"状态机抽象 + checkpoint"，但代价是 Python 运行时 + 依赖膨胀（langgraph + langchain 常驻 150–300 MB）。
- **折中方案**：保留 Go 编排，把"状态机 + checkpoint"用 **SQLite + 一个轻量 Go 状态机库**（如 `looplab/fsm`）实现，成本远低于迁移框架。

**一句话**：你的自研架构在单机 10 GB 场景下是**正确选择**，问题在调优不在选型。

---

## 3. 长驻 agent 内存增长控制（具体阈值）

内存增长三大来源：**上下文累积、GC 未回收、连接/句柄泄漏**。策略按优先级：

### ① 上下文裁剪（收益最大）

- **滑动窗口 + 摘要**：保留最近 `K=8` 轮原文，更早的用一次 LLM 调用压成 `≤500 token` 摘要。触发：`context_tokens > 6000` 时压缩。
- **硬上限**：单 agent 上下文 `max_tokens=8000`，超了强制摘要 + 丢弃最旧。
- **批评者请求隔离**：6 个批评者 HTTP 请求**不要共享主上下文**，各自带裁剪后的片段（≤2000 token），避免主上下文被 6 倍放大。

### ② 进程回收（防 RSS 漂移）

- **软阈值**：RSS > 400 MB → 触发一次 `runtime.GC()` + `debug.FreeOSMemory()`（Go），观察 5 分钟。
- **硬阈值**：RSS > 550 MB 或 运行 > 2 小时 或 完成 > 200 轮 → **优雅重启**（`syscall.Exec` 自替换，状态从 SQLite 恢复，重启 < 200 ms）。
- **cgroup 兜底**：`memory.max=600M`，超了 OOM-kill 由 supervisor 拉起（比整机 OOM 好）。

### ③ 无状态化

- 把"会话状态"全部外置到 SQLite（你已有），进程内只留**当前轮**的工作集。
- 每轮结束显式 `nil` 掉大对象（消息历史、HTTP body），Go 里用 `sync.Pool` 复用 buffer。
- HTTP 响应体**流式解析**，不要 `io.ReadAll` 整个 body（DeepSeek 长响应 100 KB+，20 在途 = 2 MB 瞬时，但 GC 前会累积）。

### ④ 每轮重建（最激进，最稳）

对"批评者"这类短任务：**每轮 fork 一个短命进程**（或 goroutine + 独立 context），跑完即退。代价是启动开销（Go 二进制 < 50 ms），收益是**零累积**。适合批评者、工具调用；不适合主 agent 会话。

**推荐组合**：主 agent 长驻 + 上下文裁剪 + 2 小时/550 MB 重启；批评者每轮短命 goroutine；Python 子进程按需起停（不要长驻）。

---

## 4. WSL2 内存/swap 调优（10 GB 机器专用）

已在第 1 节给 `.wslconfig`，这里补**原理与验证**：

- `memory=7GB`：给 Windows 留 2.9 GB。WSL2 的 `free` 会显示 7 GB，但 `autoMemoryReclaim` 会让实际占用低于此。
- `swap=4GB` + `swapFile` 放**非 9p 盘**（`D:\wsl\swap.vhdx`），9p 上 swap 会卡死。
- `autoMemoryReclaim=gradual`：**必须开**。`dropcache` 模式太激进（每次回收全清，IO 抖动），`gradual` 每分钟回收空闲页，适合你这种持续负载。
- `sparseVhd=true`：vhdx 只增不减是 WSL2 经典坑，开了之后 `wsl --manage <distro> --set-sparse true` 配合。
- **不要设 `nestedVirtualization`**（除非要跑 Docker），省内存。
- **不要开 `guiApplications`**（如果没用到），省 200–400 MB。

验证脚本：
```bash
# 每 10s 采样，观察 30 分钟
while true; do
  echo "$(date +%T) $(free -m | awk '/Mem:/{print "
