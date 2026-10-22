# 两份外部方案的裁决（DeepSeek 检索 × Kimi 云端沙箱演练）

> 输入：`Desktop/deepseek.txt`（8329 字符，2026 新工具检索）、`Desktop/kimi.txt`（4347 字符，12 工具 / 3 轮联网核实 / 3 组沙箱演练）
> 输出：本文件 = 采纳清单 + 否决清单（附本机实测反证）+ 落地坐标
> 日期：2026-10-17 18:40

---

## 一、本机实测（裁决依据，先于任何建议）

| 事实 | 实测值 | 与两份方案的差异 |
|---|---|---|
| Windows 物理内存 | **31.36 GB**（空闲 12.26 GB） | DeepSeek 误以为本机只有 9.9 GB |
| WSL 内存配置 | `.wslconfig` 已设 **`memory=10GB`** + `autoMemoryReclaim=gradual` | DeepSeek 建议改 8GB ⇒ **会减 2GB** |
| WSL 实际 | 9941 MB total / 8185 MB available / swap 335 MB | 与 prompt 描述一致 |
| `ulimit -n` | **10240**（hard 1048576） | DeepSeek 假设"可能被锁在 1024" ⇒ 不成立 |
| `fs.file-max` | 1014986 | 60 并发 × 6 = 360 FD，远未触顶 |
| `reasonix` | Go ELF 动态链接二进制 | 支持 `GOMEMLIMIT`（Go 1.19+） |
| `Relay` 进程（发行版内） | **0 个** | 印证 Kimi：relay 只在 root PID namespace，发行版 ps 看不到 |
| WSL 内核 | 6.18.33.2-microsoft-standard-WSL2 | `autoMemoryReclaim` 支持良好 |
| reasonix compact-ratio | **80%** | 与 Kimi 引用的 Loop 实践（>80% 触发 compaction）一致 |

---

## 二、采纳（已落地代码）

| # | 建议 | 来源 | 落地位置 |
|---|---|---|---|
| 1 | `GOMEMLIMIT=40MiB` + `GOGC=40` | DeepSeek | `orchestrator/dispatch_m3.sh`（`export GOMEMLIMIT/GOGC`） |
| 2 | Node `--max-old-space-size=64 --max-semi-space-size=16 --optimize-for-size` | DeepSeek × Kimi 演练收敛（Kimi：256MB 是浪费；64MB + 裁剪才稳） | 同上 |
| 3 | `MALLOC_ARENA_MAX=2` + `PYTHONMALLOC=malloc` | DeepSeek | 同上 |
| 4 | 监控 avail / swap 速率 / 单进程 RSS | DeepSeek（阈值 1GB / 500KB·s⁻¹ / 550MB） | `tools/ram_guard.py`（新增，已跑通） |
| 5 | 上下文裁剪保持 80% compaction | Kimi（Loop 公司 2026-03 实践） | reasonix 现有 `compact_ratio=80%`，**不改** |
| 6 | 编排不换框架：Go 单二进制 + SQLite 最轻 | DeepSeek & Kimi 一致 | `orchestrator/graph.py` 保持不变 |
| 7 | 若未来要 DAG：`cschleiden/go-workflows`（**不是** flux-workflow） | Kimi 纠错 | 记录备查 |

**已验证的沙箱数据（Kimi，可直接引用）**

| 演练 | 结果 |
|---|---|
| Node 默认堆 | 累积到 1530MB 数据 / RSS 1580MB 才 V8 fatal OOM |
| Node 64MB 上限（无裁剪） | 60MB 数据 / RSS 102MB 就 OOM ⇒ **上限必须配裁剪** |
| Node 64MB + 滑动窗口 | 处理 2GB 数据全程稳定 ~81MB，退出码 0 |
| 上下文常数 32000/24000/6/300 | 400 轮模拟：prompt 峰值 24267 < 32000 ✅ |
| SQLite 轻事务（6 独立 DB） | 0 次 busy，零锁竞争 |
| SQLite 重事务 80KB（6 独立 DB） | 0 次 busy，p99 = 27.7ms |
| SQLite 重事务 8 线程同 DB | 总耗时 3.4×、p99 3.0×（82.6ms）⇒ 跨实例隔离是对的 |
| `wal_checkpoint(TRUNCATE)` | 0.39ms，WAL 归零 |

---

## 三、否决（附本机反证）

| # | 建议 | 否决理由 |
|---|---|---|
| 1 | `.wslconfig: memory=8GB` | 本机 host **31.36GB**、当前已设 `memory=10GB`，且注释记录了历史决策（Windows 侧 FreeToken serve 需 21GB）⇒ 改 8GB 是净损失 |
| 2 | "`ulimit -n` 可能被锁在 1024，60 并发会 EMFILE" | 实测 **10240**，hard 1048576；360 个 FD 毫无压力 |
| 3 | `ps -e \| grep Relay` 监控 relay 泄漏 | Kimi 用 issue #41558/#41901/#41680 一手证据否定；本机实测发行版内 `Relay` 计数 = 0 ⇒ 该命令会给出**假阴性**。正确姿势：`wsl --debug-shell` |
| 4 | `processors=12`（24 核给 12） | 无实测收益证据；当前负载 I/O 密集，Go runtime 空闲 P 开销极小。改成 12 反而可能降低并行吞吐 ⇒ 不动 |
| 5 | 引入 `memlimiter` 库 | 其 README 自己降级："纯 Go 服务通常不需要，先用 GOMEMLIMIT" ⇒ 不引入依赖 |
| 6 | `flux-workflow` | 查无此项目（Kimi 核实） |
| 7 | Temporal / Ray / Celery / LangGraph 替换编排 | 两份方案一致否决；本机也有反证：现有 Go+SQLite 已跑通 6 实例 + 20 在途，引入任何一个净增 1.5~4GB |

---

## 四、待你批准（需重启 WSL，会断当前会话）

`.wslconfig` 追加三行（**保留 `memory=10GB` 不动**）：

```ini
[wsl2]
networkingMode=mirrored
memory=10GB
autoMemoryReclaim=gradual
swap=4GB
swapfile=E:\\WSL\\swap.vhdx
sparseVhd=true
```

- `swap=4GB`：当前未显式设置（默认 25% 物理内存 ≈ 2.5GB）；4GB 更能吸收 6 实例峰值
- `swapfile` 固定到 E 盘：避免 `%Temp%` 孤儿 vhdx，且不在 9p（`/mnt/c`）上
- `sparseVhd=true`：Kimi 指出两份初版都漏了，防 vhdx 只增不减

生效方式：`wsl --shutdown` 后重开（**会终止本会话**，建议你手动执行）。

---

## 五、一句话

**两份方案的主干一致且正确（不换框架、压堆、裁剪、监控），但 DeepSeek 的 3 个本机数值判断错了（host 内存 / ulimit / relay 可见性），Kimi 的沙箱把 4 个常数钉死（Node 64MB + 24k/32k 裁剪 + SQLite 事务粒度）。**
可执行部分已全部落地到 `dispatch_m3.sh` 与 `tools/ram_guard.py`；只剩 `.wslconfig` 三行需要你在重启前确认。
