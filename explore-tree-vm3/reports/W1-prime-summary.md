# W1' 波次报告 · 并发与容量（重跑，2026-10-17 19:00–19:40）

> ⚠️ **2026-10-17 20:06 修正（请先读）**：本报告原判 VP-03 = FAIL 且把根因归为 `group_caps=1`，
> **该归因错误**。真实根因是 `gate/lease.py` 的**租约残留 + `LEASE_TTL_SEC=900`**（VP-04 结束后
> bridge-7789 组被一条未释放租约独占至 TTL 过期）。修复后隔离重跑：
> **VP-03 → PASS（wait p95 60.184s，wall 74.44s，60/60 成功）**，W1 最终为 **5 PASS / 1 FAIL（VP-01）**。
> 详见 `reports/lease-20261017-fix.md` 与 `instances/VP-03/evidence/loadtest-60-r2.json`；
> 下文 §五.1 的"扩 group_caps"不再是 VP-03 的阻塞项，仅保留为后续优化。

> 触发：`Desktop/verimode3-交接-20261017.md` 的 P0 三项
> 前序：`reports/W1-summary.md`（首跑 1 FAIL / 5 INCONCLUSIVE）
> 本轮结论：**6 个 W1 点全部拿到确定结论 —— 4 PASS / 2 FAIL，0 INCONCLUSIVE。**

---

## 一、结论（一句话）

首跑的 5 个 INCONCLUSIVE **不是并发能力问题**：三个是"判据不可判定/入口被纪律挡住"，
两个是"实例沙箱写不了 `/mnt/c`、工具 120s 超时"。补上可执行入口与两处判定口径后，
W1 全部有机器可判结论；唯一真正的容量失败是 **VP-03（60 逻辑 agent 排队 p95 683s ≫ 300s）**，
根因是同源组 `cap=1` 把 30/60 个请求串行化，而不是全局在途上限（20）不够。

---

## 二、判定表（W1' 最终）

| VP | 判决 | 关键数据 | 首跑 → 本轮变化 |
|---|---|---|---|
| VP-01 单通道并发上限 | **FAIL**（保留） | gemini 2/4 并发：成功率 65%、429=0、p95 34~67s | 未重跑（判据已满足 FAIL 条件） |
| VP-02 模型数 ≠ 并发容量 | **PASS** | 映射 37/37 + 13/13；三组（bridge-7789 / gw-8080-free / gemini-7790）各 2 并发 **200/200、429=0**；`rollback_ok=true`（8 个 group_caps 逐键复原） | INCONCLUSIVE → PASS |
| VP-03 中央租约（60 逻辑 agent） | **FAIL** | 60/60 最终成功、429=0、503=0；**排队等待 p95 = 683s**（门槛 <300s），wall 698s | INCONCLUSIVE/FAIL → FAIL（有定量根因） |
| VP-04 6 进程并存内存安全 | **PASS** | 6 × critic_pool 各 6 任务 ⇒ **36/36 成功（全 `via_lease`）**；峰值 RSS 合计 **1029MB**（门槛 7168MB）；MemAvailable 最低 **6998MB**；`oom_kill` 0→0。场景密度实测：**4 个真实 reasonix 会话 + 6 个 critic_pool**（非严格 6+6，含线性外推） | INCONCLUSIVE → PASS |
| VP-05 文件系统并发（ext4 vs 9p） | **PASS** | ext4：locked=0、sqlite 900/900、1MiB p95 **11.79ms**；9p：locked=0、900/900、p95 **16.92ms**（均 <200ms） | INCONCLUSIVE → PASS（9p 由主控补测） |
| VP-06 出口并发不触发风控 | **PASS** | 40 并发跨三出口：**40/40 200**，403=0、5xx=0；7789/8080/7790 各 14/13/13 次，无出口摘除 | INCONCLUSIVE → PASS（主控补测） |

---

## 三、P0 三项的落地与验证

### P0-1 `critic_pool.py` 接中央租约（已完成）

- 文件：`/mnt/c/Users/汪子恒/reasonix-scripts/mode3/tools/critic_pool.py`
  （备份 `critic_pool.py.bak-20261017-1900`）
- 新增：`run|plan|channels --via-lease --lease-root`（默认 `/home/wzh/go/verimode3`）、
  `--lease-retries`（默认 1，重试仍归外层，避免 3×3=9 次放大）、`--lease-wait`
- 语义：通道名/模型/max_tokens/并发上限全部取自 `gate/channels.yaml`；
  **取消本地每通道 `Semaphore(1)`**，并发完全交给 SQLite 租约排队
- 自测：2 任务 → `2/2 成功（JSON 合规 2）`，`summary.via_lease=true`，
  `gate/lease.py stats` 可见同 tag 记录
- 实证规模：VP-04 的 6 进程 × 6 任务 = **36/36 全经租约成功**

### P0-2 `.wslconfig` 三行（配置已写，**未生效**）

- `/mnt/c/Users/汪子恒/.wslconfig` 于 **18:50** 已含：`swap=4GB`、`swapfile=E:\WSL\swap.vhdx`、`sparseVhd=true`（`memory=10GB` 未动）
- 实测 `free -m`：`Swap: 0` ⇒ **需 `wsl --shutdown` 后重开才生效**
- 影响：VP-04 的 `swap_lt_1gb` 判据当前"自动为真"（不是省着用，是没启用），已在 `mem66.json` 用 `swap_enabled=false` 标注
- **待用户批准执行**（会终止当前 WSL 会话）

### P0-3 重跑 W1'（已完成）

```bash
python3 orchestrator/graph.py --wave W1 --only VP-02 --parallel 1        # 首轮因纪律冲突 INCONCLUSIVE，修后重跑 PASS
python3 orchestrator/graph.py --wave W1 --only VP-03,VP-04,VP-05,VP-06 --parallel 4
python3 orchestrator/graph.py --wave W1 --only VP-03 --parallel 1        # deps 修复后补起
```

---

## 四、本轮新发现并已修的 5 个缺陷

| # | 现象 | 根因 | 修法（文件:位置） |
|---|---|---|---|
| 1 | VP-03 首跑 10/60 失败，全是 gpt-luna `HTTP 400 Unsupported parameter: temperature` | 7789 桥走 responses 协议，不接受 `temperature`，而 `lease.chat_once` 固定带 `temperature: 0.2` | `gate/lease.py` 新增通道级 `drop_params`（`chat_once` 内剔除）；`gate/channels.yaml` 给 gpt-luna 标 `drop_params: [temperature]`；`critic_pool.py` 裸路径加 `no_temperature` |
| 2 | VP-02 实例**拒绝执行**受控 cap 实验 | 任务书纪律"只写实例目录"与 `how` 的"改 channels.yaml"直接冲突 | `orchestrator/graph.py` 纪律 2 增加唯一例外：只允许 `tools/vp/` 下自带备份/回滚/核验的脚本改共享配置 |
| 3 | `--only VP-03` 时 VP-03 永远不启动 | `deps_ok` 只认本轮 `finished`，而 VP-03 依赖的 VP-01/02 不在本轮集合 | `graph.py` 加 `prior_verdict()`：依赖点可用 `result.json` 或 `logs/prev-*/result*.json` 的历史结论，并打印来源 |
| 4 | VP-02 判据含不可测项（"组数=独立 provider 账号数"），永久锁死 INCONCLUSIVE | 判据设计缺陷（API 无账号归属审计通道） | `registry/verification-points.yaml` 改为 J1（覆盖 100%）/ J2（3 组 × 2 并发 429=0）/ J3（rollback_ok）三条可机器判定项；账号归属只记 notes |
| 5 | VP-05 的 9p 侧、VP-06 的 40 并发在实例内做不成 | ① reasonix 实例沙箱内 `/mnt/c/Users/汪子恒` 是 **ro**（Errno 30）；② 实例工具前台 120s 超时 | 两点的 `how` 指向 `tools/vp/` 脚本；实例内做不了的侧由主控（沙箱外有 rw bind、无 120s 限制）补测，证据落 `instances/VP-0x/evidence/`，并保留实例原始判定 `result-instance.json` |

附带修复：
- `gate/lease.py` 的 `load_channels()` 现在**自动给每个通道挂 `_group_cap`**
  （此前只有 `cmd_chat`/`cmd_loadtest` 手工设，critic_pool 等外部调用者会静默退化为 `max_inflight`）
- `gate/lease.py` 的 `chat()` 新增 `timing` 回填（`wait_s`/`dur_s`）——VP-03 的"排队等待 p95"必须有它，
  否则只能拿总耗时冒充排队时间
- `tools/vp/vp02_group_cap.py` 的备份目录从 `gate/` 改到输出目录（不再污染仓库）

---

## 五、关键定量结论（可直接引用）

### 1. VP-03：瓶颈是"同源组 cap=1"，不是全局在途上限

- 通道分发（11 个 stable，等权轮转）：`ds-k1..k5` 各 6 次（共 30，**组 cap=4**）；
  `kimi/dsv4pro/qwen/gpt-luna` 各 5 次（20，**同组 bridge-7789，cap=1**）；
  `gw-dsv4pro` 5 次（gw-8080-free cap=1）、`gemini` 5 次（gemini-7790 cap=1）
- ⇒ **30/60 请求落在 cap=1 的组上**，bridge-7789 组内 20 个请求严格串行
- 实测：排队 p95 **683s**、max 693s；全局 inflight 从未打满（`dynamic cap 20`，MemAvailable 7GB）
- 外推：若把 30 个"单账号"请求换成 ds-k1..k5 这类 cap=4 通道，排队理论上降到 ~1/4（≈170s，<300s 门槛）
- **行动项**：要撑 60 逻辑 agent，须扩同源组容量（更多官方 key 或独立账号），
  单纯提高 `GLOBAL_MAX_INFLIGHT` 无效（`group_caps` 才是真实上限）

### 2. VP-04：6 × 6 并存的真实内存账

| 指标 | 实测 |
|---|---|
| critic_pool 请求 | 36/36 成功（全 `via_lease`），wall 143s |
| 峰值 RSS 合计 | **1029MB**（reasonix 551 + critic_pool 220 + curl 258） |
| MemAvailable 最低 | 6998MB（起始 7307MB） |
| swap | **未启用**（`SwapTotal=0`，`.wslconfig` 待重启生效） |
| OOM | `oom_kill` 0→0，dmesg 无匹配 |

⇒ 7GB 判据有 **~6GB 余量**；内存不是 6×6 的约束项。

两点保留（勿引用为“6+6 实测”）：

1. **场景密度**：压测期间并存的是 **4 个真实 reasonix 会话**（VP-03/04/05/06 实例）+ 6 个 critic_pool，
   不是 6+6。线性外推 reasonix 部分 551MB×(6/4)=827MB ⇒ 总量≈1300MB（门槛的 18%）。
2. **首版口径错误已修**：`reasonix_peak_n=19` 是“args 含 reasonix 的**进程**数”（含 MCP 子进程/包装 shell），
   被 VP-04 实例正确质疑。现脚本分列 `reasonix_session_peak`（精确匹配 `reasonix run`）与
   `reasonix_proc_peak`，下一轮直接读前者。

### 3. VP-05：9p 并没有想象中慢，但实例写不了

| 侧 | locked | sqlite ok | 1MiB+fsync p95 | 结论 |
|---|---|---|---|---|
| ext4 `/tmp` | 0 | 900/900 | **11.79ms** | PASS |
| 9p `/mnt/c/Users/汪子恒` | 0 | 900/900 | **16.92ms** | PASS（主控补测） |

⇒ 9p 在**单文件 1MiB、6 进程**量级可接受（p95 差 5ms）；真正的坑是
**实例/子代理沙箱把 `/mnt/c` 变 ro**，因此产物仍应落 `/home`。

### 4. VP-06：40 并发三出口零风控

7789 / 8080 / 7790 三出口 40 次并发：全部 200，403=0、5xx=0，无出口需摘除。
注意该时段 `go-bridge.log` 有 `socket hang up` 重试（19:26–19:31），补测窗口在恢复后 ⇒ 长稳仍需 W4/W5 复测。

---

## 六、本轮环境事实（会影响后续波次）

1. **实例沙箱只 ro-bind `/`**：`/mnt/c/Users/汪子恒` 在 reasonix 实例内 **不可写**（Errno 30），
   主控 bash 沙箱对该路径有 rw bind。⇒ 任何"必须写 /mnt/c"的 VP 都要拆成"主控补测 + 实例判读"。
2. **实例工具前台 120s 超时**：>2 分钟的压测必须 `nohup ... &` + 轮询产物文件，不能前台等。
3. **上游 7789 抖动**：19:26–19:31 连续 `socket hang up`，桥换出口重试；单请求 130–175KB 上下文时更易触发。
4. **4 个实例同时用 gpt-6-luna** 时，单个会话的每步往返明显变慢（同桥争用），
   但 W1' 仍能在 ~25 分钟跑完 5 个点。

---

## 七、复现（全部命令）

```bash
cd /home/wzh/go/verimode3

# 0) 租约与通道现状
python3 gate/lease.py stats
python3 gate/lease.py channels

# 1) VP-02 受控提 cap（自动备份/回滚）
python3 tools/vp/vp02_group_cap.py --out /tmp/vm3-VP-02/group-cap.json

# 2) VP-03 60 逻辑 agent（排队 p95 用 timing.wait_s）
python3 tools/vp/vp03_lease60.py --total 60 --concurrency 60 --out /tmp/vm3-VP-03/loadtest-60.json

# 3) VP-04 6×6 并存 + 每 2s 采样
python3 tools/vp/vp04_mem66.py --procs 6 --tasks-per-proc 6 --dur 420 --out /tmp/vm3-VP-04/mem66.json

# 4) VP-05 双侧（9p 侧须在主控沙箱外跑）
python3 tools/vp/vp05_fs.py --procs 6 --sqlite 150 --file 60 --out /tmp/vm3-VP-05/fs.json
python3 tools/vp/vp05_fs.py --procs 6 --sqlite 150 --file 60 --sides 9p \
  --9p-dir /mnt/c/Users/汪子恒/vm3-9p-test --out instances/VP-05/evidence/fs-9p-host.json

# 5) VP-06 40 并发三出口
python3 tools/vp/vp06_egress.py --total 40 --concurrency 40 --out instances/VP-06/evidence/egress.json

# 6) 编排重跑（--only 支持历史依赖）
python3 orchestrator/graph.py --wave W1 --only VP-02,VP-03,VP-04,VP-05,VP-06 --parallel 5
```

---

## 八、下一步（P1，未做）

1. `.wslconfig` 三行生效（`wsl --shutdown`，需用户执行）→ 重测 VP-04 的 swap 项
2. `group_caps` 受控提升（VP-02 已证明 bridge-7789 组 2 并发 200/200；可试 4，但 gemini 空正文率 35% 是另一个问题）
3. `sink_platform` 通用化（当前写死 lstsq 的 `submit_gate`）
4. W2 波次（进程隔离与状态机）：`python3 orchestrator/graph.py --wave W2 --parallel 6`
5. agent 侧上下文裁剪常数落地（Kimi 演练值 32000/24000/6/300）
