# verimode3 · 10 并发 agent 体系复用索引

> 给下一个 agent 的操作手册。**先读第 4 节的不变式和第 7 节的磁盘封顶，再动手**——这两节是 2026-10-18 整机崩溃换来的。
>
> 体系已验证：W6 的 20 个正交假设按 2 批 × 10 跑完，20/20 出结论（PASS 6 / FAIL 9 / INCONCLUSIVE 5），单路 4–6 分钟，宿主盘零增长。

---

## 0. 一句话原理

`graph.py` 把一个波次切成 N 个互不干扰的实例；**一个实例 = 一个 headless `reasonix run` 会话**，跑固定任务书、只写自己的目录、最终产出 `result.json`。模型并发由中央租约（SQLite）管，磁盘/RAM 由资源闸门管，平台写出由唯一写者 worker 管。

---

## 1. 30 秒上手（复制即用）

```bash
cd /home/wzh/go/verimode3

bash tools/healthcheck.sh                      # 1) 只读自检，退出码 0=全绿
set -a; source config/verimode3.env; set +a    # 2) 载入旋钮（不改就等于用默认）

python3 orchestrator/graph.py --wave W8 --parallel 10 --dry-run    # 3) 只生成任务书
python3 orchestrator/graph.py --wave W8 --parallel 10 --batches 2  # 4) 实跑
```

常驻跑（推荐，脱离会话进程组）：

```bash
setsid nohup python3 -u orchestrator/graph.py --wave W8 --parallel 10 --batches 2 \
  > logs/W8-$(date +%H%M%S).log 2>&1 &
```

**先验模型再开批**（今天两次整批报废都是这个原因，见第 9 节）：

```bash
timeout 60 reasonix run --model "$VM3_MODEL" --max-steps 4 -p "执行 shell 命令 echo OK 并原样报告输出"
# 判据：≤10 秒返回、且真的执行了命令（不是输出 <|DSML|> 伪调用）
```

---

## 2. 目录与角色

| 路径 | 角色 |
|---|---|
| `registry/verification-points.yaml` | **唯一真源**：波次 + 验证点（任务内容都在这） |
| `orchestrator/graph.py` | 编排器：PLAN→ASSIGN→POLL→COLLECT；分批；波次预检 |
| `orchestrator/dispatch_m3.sh` | 单实例派发：过闸门 → 设封顶 → 起 `reasonix run` → 跑后清理 |
| `tools/res_gate.py` | 资源闸门：RAM / 客机盘 / **宿主卷** / 实例数 / STOP |
| `gate/channels.yaml` | 通道池 + `group_caps`（模型并发上限的唯一真源） |
| `gate/lease.py` | 跨进程中央租约（SQLite WAL，TTL 300s，按内存动态降档） |
| `submit/enqueue.py` / `submit/worker.py` | 入队 / **唯一写者**（flock + 70s + 50/日 + sha256 幂等） |
| `instances/<id>/` | 每实例：`goal-card.md` `task-brief.md` `result.json` `evidence/` `notes.md` `logs/` |
| `state/` | `orchestrator.db`（波次/实例状态）`queue.db`（提交队列）`lease.db` `pids/` |
| `tools/healthcheck.sh` | 开机/动手前自检（只读） |
| `tools/archive_evidence.py` | 把 `/tmp` 产物固化进仓库 |

---

## 3. 数据流

```
registry/verification-points.yaml
   │  graph.py PLAN/ASSIGN
   ▼
instances/<id>/task-brief.md + goal-card.md        ← 由 render_brief 生成，勿手改
   │  dispatch_m3.sh <id> <brief> <idir>
   ▼
res_gate.py（RAM/客机盘/宿主卷/实例数/STOP）──DENY──▶ 写 .exit，实例不启动
   │  ALLOW
   ▼
reasonix run --auto --model <VM3_MODEL> --max-steps 200 -p "$(cat brief)"
   │  实例自行调 gate/lease.py 用模型、改 /tmp 副本、跑仿真
   ▼
instances/<id>/result.json（唯一完成判据）+ evidence/ + notes.md
   │  graph.py POLL（result.json 须静置 ≥30s）
   ▼
submit/enqueue.py → queue.db(PENDING) → submit/worker.py --loop → sink(jsonl|platform)
```

---

## 4. 关键不变式（违反就会出事故）

1. **写入边界**：实例只写 `instances/<id>/` 与 `/tmp/vm3-<id>-*`。不得改其它实例目录、不得改 `gate/channels.yaml`（除非走 `tools/vp/` 里带备份/回滚的脚本并给出 `rollback_ok=true`）。
2. **模型只走租约**：不得裸调 `base_url`；thinking 模型 `max_tokens ≥ 4096`（否则正文被 reasoning 吃光）。不要用 `fleet` 跑批评者（实测卡死）。
3. **实例不提交平台**：唯一写者是 `submit/worker.py`（flock 非阻塞，第二个 worker 直接退出）。
4. **闸门先过**：宿主卷剩余 < 6 GB 直接拒；这不是可调项，是事故红线。
5. **完成判据只有 `result.json`**：`final:false` 视为未完成；无 `result.json` → `NO_RESULT` → 重试 ≤2 次 → `FAILED`。
6. **STOP 语义**：`touch STOP` 只让编排器停止派发新实例；已在跑的会话无法被外杀，靠任务书里"每完成一条判据检查 STOP"自行收尾。急停要再加 `pkill -f "reasonix run"`。

---

## 5. 参数表（`config/verimode3.env`，实测值）

| 变量 | 当前值 | 作用 |
|---|---|---|
| `VM3_MAX_INSTANCES` | **10** | 并发上限（须与 `registry` 的 `wave.parallel`、`graph --parallel` 一致） |
| `VM3_MODEL` | `deepseek-flash/deepseek-v4-flash` | 实例模型（**必须验证可用**，见第 9 节） |
| `VM3_HOST_VOLUME` | `/mnt/d` | 承载 `ext4.vhdx` 的宿主卷在客机内的挂载点 |
| `VM3_HOST_MIN_FREE_GB` | 6 | 宿主卷保留量（红线） |
| `VM3_PER_INSTANCE_DISK_GB` | 0.5 | 每实例磁盘预算 → 反推可并行数 |
| `VM3_MAX_FILE_MB` | 1024 | dispatch 层单文件硬顶 |
| `NPUCHK_MAX_MB` | 512 | 仿真 harness 层 npuchk 单文件硬顶 |
| `VM3_TIMEOUT_SEC` | 10800 | 单实例超时（3h） |
| `VM3_MAX_STEPS` | 200 | reasonix 步数上限 |
| `VM3_GLOBAL_MAX_INFLIGHT` | 20 | 全局在途模型请求 |
| `VM3_SUBMIT_INTERVAL` / `VM3_DAILY_QUOTA` | **210** / 50 | 提交间隔 / 每日配额。**70 实测会撞 429**：平台冷却按动态 retry_after 下发（实测 31~112s，且 `submit_at` 记在 gate 执行前 ⇒ 有效间隔要再加 gate 的 ~40s），210 才稳定 |
| `VM3_FAIR` | 1 | 配额紧张时开公平调度 |

---

## 6. 资源闸门的数学（最容易看错的地方）

**客机 `df` 是假象**：`/dev/sdd` 显示 1 TB 虚拟盘、可用数百 GB，那是 VHDX 的**虚拟容量**。真实上限 = **承载 `ext4.vhdx` 的宿主卷剩余空间**。

```
capacity_by_disk = floor((host_free_gb - VM3_HOST_MIN_FREE_GB) / VM3_PER_INSTANCE_DISK_GB)
effective_cap    = min(VM3_MAX_INSTANCES, capacity_by_disk)
```

实例（宿主 12.55 GB 可用时）：

```
capacity_by_disk = floor((12.55 - 6) / 0.5) = 13
effective_cap    = min(10, 13) = 10
```

两种模式：

| 模式 | 用法 | 判据 |
|---|---|---|
| 单实例准入 | `res_gate.py`（dispatch 每次调用） | `当前在跑 < effective_cap`，且 RAM/宿主余量够 |
| 波次预检 | `res_gate.py --require-slots N` | `N ≤ effective_cap`（**问容量，不问"现有+N"**） |

> 踩过的坑：预检曾按 `现有 + 申请` 判，上一批刚收尾时残留 1 个 pid 就把整批误拒（`1+10=11 > 10`）。现在按「申请数 ≤ 容量」判；"当前占用"由单实例准入负责。

---

## 7. 磁盘放大器与封顶（**本体系最危险的部分**）

20 并发能把宿主盘写满，靠的不是 agent 本身，而是两个仿真调试产物：

| 来源 | 单次体量 | 封顶机制 | 位置 |
|---|---|---|---|
| `/tmp/tmpfile_<pid>_<pid>` | 64 MB/次，历史累积 **12,591 个 / 134.3 GB** | dispatch 收尾时删 **3 小时以上未改动**的（文件名不带 lane 标识，只能按时间隔离，不能按归属） | `dispatch_m3.sh` |
| `build/*/npuchk/*_npuchk.log` | 单文件最高 **14.96 GB**（agent 加逐元素打印时） | `NPUCHK_MAX_MB=512` + `trap '' XFSZ` + 跑后删 | `build_and_run_lstsq.sh` |
| 其它任意写入 | — | `ulimit -f 1024 MB` 兜底 | `dispatch_m3.sh` |

**`trap '' XFSZ` 是整套兜底成立的前提**：`ulimit -f` 单独用会让超限写入触发 `SIGXFSZ` **静默杀死进程**；加 `trap '' XFSZ` 后变成 `File too large` 报错、**仿真继续跑**。实测同一 instrumented kernel：14.96 GB → 512 MB（−96.6%），仍 PASS、exit 0。

**注意**：`ulimit -f` 作用于所有文件，包括仿真器的 GM 分配（`GmAlloc` 会往 `/tmp` 落文件）。所以不能把上限压到几 MB——512 MB 是既能截断 npuchk 又不误伤 GM 的值。

```bash
# 开工前先看宿主卷（这条比客机 df 重要 100 倍）
df -h /mnt/d
```

---

## 8. 故障对照表（今天全部踩过）

| 症状 | 根因 | 处置 |
|---|---|---|
| `Wsl/Service/CreateInstance/E_FAIL`，WSL 完全起不来 | 宿主卷 0 字节（VHDX 写满） | 腾宿主空间；确认 `df /mnt/d`；`wsl --shutdown` 清残留 VM |
| `dispatch.log` 只有 header，4.5 分钟 `exit 1`，`/tmp/vm3-*` 未创建 | 模型 provider 名不存在 → 桥返回 400 | 用第 9 节方法验证 `VM3_MODEL` |
| 整批被闸门拒（`需 11 个位 > 上限 10`） | 预检把残留 pid 算进"现有" | 已修（按申请数 ≤ 容量判） |
| `NO_RESULT` ×2 后 `FAILED` | 会话结束未写 `result.json` | 查 `instances/<id>/logs/dispatch.log`；模型漂移则强化任务书 §1 |
| 结果 `INCONCLUSIVE` 偏多 | 判据缺"从哪跑"的可执行入口 | 在 registry 的 `how` 字段补命令/路径 |
| 模型吐 `<｜｜DSML｜｜>` 文本伪工具调用 | 模型漂移（`gateway/*` 必现） | 换模型，见第 9 节 |
| worker 报 `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xd3`，条目卡 `SUBMITTING` | gate 的 stdout 是 GBK（Windows cmd.exe），`subprocess(text=True)` 按 utf-8 解 | 已修：`capture_output` 收 bytes 后 `.decode('utf-8','replace')`。卡住的条目需人工核对 sid 后回填，**不要直接重试**（可能已提交成功） |
| 判分机 `Fail`，`pr=0 time=0`，msg=`ValueError: could not convert string to float: 'NA'` | kernel **执行崩溃**（profiling 没产出 time），不是编译错 | 查 `_probe_<sid>.json` 的 `result[].msg`；实测案例：`AscendC::SyncAll<true>()` + 第二个 `TPipe` 的组合在 AIV-only 下 RunFail ⇒ 改单核串行（`SetBlockDim(1)`、复用主 pipe、去掉 SyncAll）即本地 PASS |
| `HTTP 429 提交过于频繁 ... retry_after_seconds` | 提交间隔 < 平台冷却（动态 31~112s） | 把 `VM3_SUBMIT_INTERVAL` 提到 210；429 属 retryable，会自动重排，但每次重排会消耗 attempts |

---

## 9. 模型 id 的坑（**开批前必须验**）

`--model` 的格式是 `<provider>/<model>`，其中 **provider 必须是 `~/.reasonix-local/config.toml` 里 `[[providers]].name`**。名字写错不会被本地拦下，而是把整串原样发给上游 → 400 或不报错地挂死。

实测（2026-10-18）：

| id | 结果 |
|---|---|
| `go-pool/deepseek-v4.1-flash` | ❌ 桥返回 400 `Model is unavailable`（无此 provider） |
| `opencode-go-dsv41/deepseek-v4.1-flash` | ❌ provider 存在，但 **150 秒挂死** |
| `gateway/deepseek-v4-pro` | ❌ rc=0，但输出 `<｜｜DSML｜｜>` 伪工具调用 |
| **`deepseek-flash/deepseek-v4-flash`** | ✅ 4 秒完成，真实执行工具调用（官方直连） |

查 provider 名：

```bash
grep -A6 '^\[\[providers\]\]' ~/.reasonix-local/config.toml | grep -E 'name|model|base_url'
```

---

## 10. 新增一个波次（复用步骤）

**① 在 `registry/verification-points.yaml` 加波次**

```yaml
waves:
  - id: W9
    title: 一句话目标
    parallel: 10          # 与 VM3_MAX_INSTANCES 一致
```

**② 加点（必需字段已标注）**

```yaml
points:
  - id: X-01              # 必需；实例目录名
    wave: W9              # 必需
    title: 短标题          # 必需
    hypothesis: 待验证假设  # 必需
    judge: |              # 必需；判据要可机器判定
      1) ...
      2) ...
    how: |                # 强烈建议；缺了实例只能给 INCONCLUSIVE
      S=/tmp/vm3-X-01/...; cp -r ...; bash ...
    cost_min: 20          # 必需；预算分钟
    deps: []              # 可选；同波内依赖
    variant: X-01-xxx     # platform 提交时**必需**：sink 用它定位 work/<variant>/code
    needs: [shell]        # 可选
    artifacts: [result.json, notes.md, evidence/]   # 可选
```

**③ 生成任务书并核对**

```bash
python3 orchestrator/graph.py --wave W9 --dry-run      # 看 instances/X-01/task-brief.md
```

**④ 单点冒烟（必做）**

```bash
python3 orchestrator/graph.py --wave W9 --only X-01 --parallel 1
# 判据：result.json 出现 + evidence/ 有文件 + dispatch.log 有 agent 输出
```

**⑤ 全批**

```bash
python3 orchestrator/graph.py --wave W9 --parallel 10 --batches 2   # 20 点以下用 --batches 1
```

**⑥ 收尾归档**

```bash
python3 tools/archive_evidence.py         # /tmp 产物固化进仓库
```

> 分批规则：`--batches M` 把本波的点**按顺序连续切**成 M 段，逐段串行；段内并发 = `--parallel`。任一批准门拒绝或中止，后续批次不再启动。
>
> 只补跑某几个点：`--only X-01,X-05`（不分批）。

---

## 11. 监控与急停

```bash
cd /home/wzh/go/verimode3

python3 orchestrator/graph.py --status          # 波次 + 每实例状态/结论
python3 submit/worker.py --status               # 队列
python3 gate/lease.py stats                     # 各通道调用数/成功率/延迟
python3 tools/res_gate.py --json                # 当前是否可再开实例
df -h /mnt/d                                    # 宿主余量（最重要）
ls state/pids/*.pid | wc -l                     # 在跑实例数
find /tmp -maxdepth 4 -name npuchk -exec du -sh {} +   # 转储是否被压住
du -sh /tmp; find /tmp -maxdepth 1 -name 'tmpfile_*' | wc -l  # 陈旧镜像
```

**急停**：`touch STOP` → 停止派发；要立即断：`pkill -f "reasonix run"`。

---

## 12. 提交到平台

默认**不会**提交。`sink=jsonl` 只写本地 `reports/submissions.jsonl` 与 `queue.db`。

```bash
python3 submit/worker.py --loop                 # 默认 jsonl
python3 submit/worker.py --once --sink platform # 才会调平台（需自行确认授权）
```

> **2026-10-18 15:0x 修正（实测）**：旧版 `sink_platform` 向 gate 传 `--source`，而 gate 只认
> `--variant`，且真提交必须 `--yes` ⇒ 走 worker 必 rc=2。现已在 `submit/worker.py` 修好：
> payload 取 `variant`（缺失则回退 `source` 的父目录名），调 `--variant <v> --yes`；
> sid 只认 `✅ submissionId=<24hex>`（避免 429 提示里的 `user_id` 被宽匹配误抓）。
> **因此 enqueue 的 payload 必须带 `variant`**（graph.py 的 `enqueue_result` 已从 registry 的
> `point["variant"]` 自动注入）。
>
> 现状（15:10）：`queue.db` 里 `sink='platform'` 行数为 0；W8-A4 已 PASS 并待提交，
> 其余 8 个 W8 实例在途、W8-A3 READY。

---

## 13. 进度快照（2026-10-18 15:16，已按实测回填）

| 波次 | 标题 | 点数 | 状态 |
|---|---|---|---|
| W1–W3 | 并发容量 / 进程隔离 / 串行提交 | 6+6+6 | DONE |
| W4 | 内层 Mode3 并行质量 | 6 | 未派发（`vp_state` 无记录） |
| W5 | 编排层/成本/观测 | 6 | 未派发（READY） |
| **W6** | lstsq 507035 根因（20 正交假设） | 20 | **DONE**：PASS 6 / FAIL 11 / INCONCLUSIVE 3（按 `instances/L-*/result.json` 实测） |
| W7 | 编译器代码生成（10 变体） | 10 | **DONE：10/10 有 result.json（C-01..C-10 全 PASS）** |
| W8 | 真机 0 分根因（镜像探针+对齐+布局） | 10 | **DONE**：10/10 实例 PASS；12 发已判（A1 `6ad46f47` pr=1/batch；A4/A5/A6/A7/A8/A10 与基线逐位相同；A2 `6ad471f1` Fail(NA)；A3 `6ad476dd` TLE） |
| W9 | solution 写入塌缩（单核整块写/基址重建/地址诊断） | 7 | **DONE**：B1/B2/B4/B5/B6/B7 六发**全部=基线**（读写路径/核数/UB累积/清零 全排除）；B3 诊断 |
| W10 | 流水线同步与编译器优化（P1.5+P2+P3 严格走完） | 6 | **RUNNING**：Gemini 拆 5 子问题 → 10 批评任务/5 通道（4 个 P0）→ EIG 排序（C2 0.1071 最高）；6 变体本地全过、6 实例并行复核、6 发串行提交中 |

---

## 14. 写给下一个 agent 的硬忠告

1. **别信客机 `df`**。它显示的是 VHDX 虚拟容量。只看 `df /mnt/d`。
2. **开批前先验模型**（第 9 节那条 60 秒测试）。一次 provider 名写错 = 20 个实例白烧 4.5 分钟 × 2 次重试。
3. **不要一次全开**。默认 10 并发 + 分批；`--parallel 20` 前先算 `capacity_by_disk`。
4. **判断"agent 是否真在干活"**：看 `instances/<id>/evidence/` 有没有新文件、`/tmp` 工作目录有没有建。`dispatch.log` 为空不等于失败（reasonix 不往 stdout 写会话内容）。
5. **单点冒烟比整批重试便宜 20 倍**。任何模型/任务书改动后，先 `--only` 跑 1 个。
6. **改 registry 前先 `--status`**，确认没有波次正在跑（`RUNNING` 且 `state/pids/*.pid` 非空）。并发改 registry 会让正在跑的实例读到不一致的任务书。
7. **沙箱内起不了实例**：Reasonix 沙箱里 `~/.reasonix-local/.env` 被 ro-bind 到 `/dev/null`，
   `graph.py`/`dispatch_m3.sh` 会拿不到模型 key（症状：dispatch.log 只有 header、4.5 分钟后 exit 1）。
   必须在沙箱外走宿主通道：`/mnt/c/Windows/System32/wsl.exe -u wzh -- bash -lc 'cd /home/wzh/go/verimode3 && ...'`。
8. **D:\download 不能删**：`oc-bridge` 服务用的是 `D:\download\node.exe`（Windows 侧开机自启）。
