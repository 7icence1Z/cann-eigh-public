# verimode3 — 多实例「标准模式三」并行验证框架

> 目标：**N 个标准模式三实例并行验证不同假设，结果串行提交**。
> 单实例 = 一个 headless `reasonix run` 会话（完整 P0-P6）；外层负责分波、隔离、资源闸门、串行提交。

---

## 一、为什么这样切（三条实测依据）

| 事实 | 来源 | 结论 |
|---|---|---|
| 每通道只能承受 1 并发；稳定集 5~6 通道 | `mode3/docs/loop-engineering-20261017.md` §6.1 | 必须有**中央租约**，否则 6 实例 × 6 批评者 = 36 并发直接打爆上游 |
| ruflo `hive-mind spawn -n 5` 只写记录、0 进程；`hive-mind task` 永远 pending；`spawn --claude` 因 Claude Code CLI 未安装只落 prompt 文件 | 2026-10-17 实测（VP-25） | ruflo **不能当执行内核**；只能做拓扑/台账/记忆层 |
| WSL 内存 9.7GB（available 7GB）、GPU 被 OS 屏蔽、`/mnt/c` 仅剩 9.7GB 且为 9p | `tools/res_gate.py` | 产物一律落 `/home`（ext4）；并发受 RAM 约束，不受显存约束（本地不跑大模型） |

**⇒ 执行内核用 `reasonix run`；编排用 LangGraph 语义（本文件 graph.py，无 langgraph 也能跑）；ruflo 留作 W5 的拓扑/台账候选。**

---

## 二、目录

```
verimode3/
├── registry/verification-points.yaml   # 30 个验证点（5 波 × 6）
├── gate/
│   ├── channels.yaml                   # 通道池 + group_caps（VP-01/02 结论回写处）
│   └── lease.py                        # 跨进程中央租约（SQLite WAL + TTL）
├── submit/
│   ├── worker.py                       # 串行提交器（唯一写者；flock + 70s + 幂等 + 配额）
│   └── enqueue.py                      # 入队唯一入口
├── orchestrator/
│   ├── graph.py                        # 波次编排：PLAN→ASSIGN→POLL→COLLECT
│   └── dispatch_m3.sh                  # 一个实例 = 一个 reasonix run
├── tools/res_gate.py                   # 资源闸门（RAM/磁盘/实例数/STOP）
├── instances/<VP-id>/                  # 每实例独立：goal-card / task-brief / campaign.db / result.json
├── state/                              # orchestrator.db · queue.db · lease.db · pids/
└── reports/                            # 串行提交产物（submissions.jsonl）
```

---

## 三、四条命令

```bash
cd /home/wzh/go/verimode3

# 1) 只生成任务书（不调 LLM，P0 验收）
python3 orchestrator/graph.py --dry-run --wave W1

# 2) 实跑一波（6 实例并行）
python3 orchestrator/graph.py --wave W1 --parallel 6

# 3) 串行提交器（唯一写平台/结果库；常驻）
python3 submit/worker.py --loop

# 4) 观测
python3 orchestrator/graph.py --status
python3 submit/worker.py --status
python3 gate/lease.py stats
python3 tools/res_gate.py --json
```

停止：`touch STOP`。语义（2026-10-17 明确）：**编排器不再派发新实例**；worker 下一轮退出；已在跑的 reasonix 实例无法被外杀，只能在“每完成一条判据”时检查 STOP 并自行收尾（brief 已写入该硬规则；不保证秒级生效）。

---

## 四、并发预算（当前实测值，不是愿望）

| 层 | 现值 | 上限来源 |
|---|---|---|
| 实例进程 | 6 | RAM（每实例约 0.6~1GB） |
| 每实例逻辑 agent | 9（1 主控 + 1 拆分 + 6 批评者 + 1 裁决） | — |
| **逻辑 agent 合计** | **54** | ✅ 满足"40-60" |
| 实际在途 LLM | **4**（4 个同源组 × cap 1） | `channels.yaml: group_caps` |
| 串行提交 | 1 | 70s 间隔 + 50/日 |

**要把"在途 4"抬到 40-60，只有三条路**（按代价排序）：
1. **VP-01 实测**组内可并发 → 改 `group_caps`（零成本，先做）
2. 扩独立账号/独立 provider（`ds-official-flash` 官方直连已配，需 `DEEPSEEK_API_KEY`）
3. 加本地/局域网第二出口（受 RAM 与显存限制，GPU 当前不可用）

> 回写协议：VP-01/VP-02 的 PASS 结论 → 直接改 `gate/channels.yaml` 的 `group_caps`；
> 不要在代码里写死并发数（唯一真源是 yaml）。

---

## 五、串行提交协议（唯一写者）

```
实例 → instances/<VP>/result.json
     → submit/enqueue.py（sha256 幂等，24h 窗口）
     → submit/worker.py  ← 全系统唯一能写 sink 的进程
         flock 独占 → FIFO 取最老 PENDING → 70s 闸门 → 配额检查
         → sink(jsonl | platform) → 回填 sid → JUDGING
         → 失败：429/超时/PENDING 退避重排；4xx → FAILED 交回实例
```

红线：
- 实例**不得**直连平台/不得自己调 `submit_gate_lstsq.sh`
- worker **不得**并发（`fcntl.flock` 非阻塞，第二个 worker 直接退出）
- 所有 sink 必须幂等（同 sha256 只出一次）

---

## 六、VP-25 结论（ruflo 实测，2026-10-17）

| 命令 | 结果 |
|---|---|
| `swarm init --v3-mode --max-agents 15` | ✅ 状态机建立（swarm-id/topology/指标） |
| `swarm status` | ✅ 可读（agent/task/consensus 计数） |
| `hive-mind init` / `spawn -n 5` | ⚠️ 只写 5 条 worker 记录，**ps 无新进程** |
| `hive-mind task -d "..."` | ❌ 永远 `pending`，10s 后仍 idle，无执行 |
| `spawn --claude` | ❌ `Claude Code CLI not found in PATH`，只把 prompt 落到 `.hive-mind/sessions/` |
| `autopilot status` | ✅ 可启用，但 Tasks: 0/0（依赖外部任务源） |

**裁决**：ruflo = 拓扑/台账/记忆层，不做执行内核；执行继续用 `reasonix run`。

---

## 七、P0 + W1 首跑实测记录（2026-10-17）

| 现象 | 根因 | 修法（已落地） |
|---|---|---|
| 前 3 个实例只输出一次工具调用就 `FINISHED`，其中一份产出 `<｜｜DSML｜｜>` 伪工具调用 | reasonix 默认模型在长任务书下漂移 | `dispatch_m3.sh` 强制 `--model gpt-6-luna`；任务书加"硬门槛 + 禁止伪工具调用" |
| 编排器把"有 exit 无 result"当成结论入队 | `instance_done` 只看 `.exit` | 改为三返回值（done/verdict/has_result），无 result 必重试 2 次，**不 enqueue** |
| `dispatch_m3.sh` 报 `No such file` | 脚本 `cd` 进实例目录后仍用相对路径 | 入口一律转绝对路径 |
| 4/6 个点判 `INCONCLUSIVE` | 判据只写了"要满足什么"，没写"从哪跑" | registry 增加 `how` 字段（命令/端点/路径），brief 内渲染；W1 六点已全补 |
| VP-05 的 9p 侧测不了 | `/mnt/c` 根是 `ro`（findmnt 实测），只有 `/mnt/c/Users/汪子恒` 是 `rw` | `how` 里指定 rw 路径；全局产物落 `/home` |
| VP-02 无法判定"同源账号数" | 模型目录 ≠ 账号归属，API 无法审计 | 只产出"同源组候选"；真实并发必须做"临时提 cap → 2 并发 → 立即回滚"的受控实验 |

**W1 已得的关键数据**：
- ext4 上 6 进程 × 900 次 SQLite 写：`database is locked = 0`，1MB 写 p95 = **5.1ms**（判据 200ms）→ ext4 侧 PASS
- gemini 通道 2/4 并发 × 20 请求：**429 = 0**，但成功率仅 **65%**、p95 34~67s
  ⇒ 该通道的瓶颈不是限流，是**空正文/长尾**；按现行判据应判 FAIL（成功率 <95%）
- `:7789` 37 个模型、`:8080` 13 个模型；配置中 4 个同源组、cap 均 1

**ruflo 追加事实**：`claude` CLI 实际存在（`/home/wzh/go/bin/claude` 2.1.273），
先前"未安装"是 PATH 差异；但 `hive-mind spawn --claude` 仍需显式非 dry-run 才会真起进程，
且 worker 任务依然只落 `pending`（无执行体消费队列）。

**元结论**：框架跑得通；当前瓶颈不是 40-60 并发能不能起，而是**"判据 → 可执行入口"的转译质量**。
没有 `how` 的验证点，实例只能给出 INCONCLUSIVE —— 这本身是 W1 最值钱的产出。

**外部方案交叉验证**：`reports/consult-verdict-20261017.md`
（DeepSeek 检索 × Kimi 云端沙箱演练 → 采纳 7 项 / 否决 7 项，附本机 3 处实测反证：
host 实为 31.36GB 而非 9.9GB、`ulimit -n` 实为 10240、Relay 在发行版内不可见）。
落地：`GOMEMLIMIT=40MiB`、`GOGC=40`、Node 堆 64MB、`tools/ram_guard.py`。


## 八、已知限制（P0 阶段，未修）

1. ~~`critic_pool.py` 尚未接入 `gate/lease.py`~~ **已修（2026-10-17 19:00）**：
   `critic_pool.py run|plan --via-lease --lease-root /home/wzh/go/verimode3`；
   通道/模型/并发全部取自 `gate/channels.yaml`，并发不再本地 `Semaphore` 串行化而是走中央租约。
   自测：2 任务 → 2/2 JSON 合规，`summary.via_lease=true`，`gate/lease.py stats` 可见同 tag 记录。
2. `graph.py` 的 LangGraph 是可选依赖；当前实现是等价 while 循环 + SQLite 状态（语义相同，未用 checkpoint 表）。
3. `sink_platform` 仍调用 lstsq 的 `submit_gate`（占位）；通用平台 sink 需按题目参数化。
4. ~~9p（`/mnt/c`）未做并发压测取舍 —— VP-05 会给出 ext4 vs 9p 的机器判据~~ **已完成（2026-10-17 11:38）**：
   实测 ext4 `file_p95=11.79ms`，9p `file_p95=16.92ms`，双侧 `locked=0`、`sqlite_ok=900/900`；
   证据 `instances/VP-05/evidence/fs.json` 与 `instances/VP-05/evidence/fs-9p-host.json`。
   保留结论：工程产物仍应落 `/home`（reasonix 实例沙箱会把 `/mnt/c/Users/汪子恒` 变 ro）。
5. `stop` 只置文件；实例内部未逐节点检查（依赖 `reasonix` 会话自然结束）。
6. VP-03 失败根因与租约修复（TTL 300 / 残留回收 / 心跳 / release 重试）见 `reports/lease-20261017-fix.md`；
   **已修复并验证**：`tools/lease_selftest.py` PASS，隔离重跑 VP-03 = PASS（wait p95 60.18s）。


---

## 十一、持久化与自检（2026-10-17 固化）

| 项 | 路径 / 命令 |
|---|---|
| 配置决策（生产默认 + 实测结论） | `config/verimode3.env` |
| 一键自检（开机后先跑） | `bash tools/healthcheck.sh` |
| 证据归档（把 /tmp 产物固化进仓库） | `python3 tools/archive_evidence.py`（校验：`--date 20261017 --check`） |
| 关机快照 | `reports/SHUTDOWN-SNAPSHOT-20261017-2210.md` |
| 仓库快照 | `git log --oneline`（首次 `d48105b`） |
| 测试隔离三件套 | `VM3_QUEUE_DB` / `VM3_LOCK_FILE` / `VM3_REPORTS_DIR`（少一样就会污染生产） |

**纪律**：任何跑 `/tmp` 产物的验证，结束前必须 `python3 tools/archive_evidence.py`；
`gate/.env` 永不入库（已在 `.gitignore`）。
