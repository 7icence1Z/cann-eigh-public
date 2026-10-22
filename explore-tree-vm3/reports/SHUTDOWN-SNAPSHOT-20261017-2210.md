# 关机快照（2026-10-17 22:10）· verimode3

> 目的：用户即将关机。本文件记录**已持久化的坐标、当时的运行状态、开机后的恢复步骤**。
> 上一份交接：`reports/HANDOFF-20261017-2155.md`

---

## 一、一句话状态

**W1 5 PASS/1 FAIL（VP-01）｜W2 6/6 PASS｜W3 6/6 PASS（VP-14 本地阶段）**；
队列 **24 JUDGING / 0 PENDING**，配额 **24/50**；worker 已停、租约空、无残留进程；
全部验证产物已归档并校验（227 文件），仓库已 git 快照 `d48105b`。

---

## 二、持久化清单（关机后仍存在）

| 对象 | 路径 | 说明 |
|---|---|---|
| 框架仓库 | `/home/wzh/go/verimode3/` | WSL ext4；**已 git init + 首次提交 `d48105b`**（583 文件，`.git` 3.9M） |
| 密钥（不入库） | `gate/.env` | 600 权限，含 5 个 deepseek key；在 ext4 上，删仓库才会丢 |
| 证据归档 | `reports/evidence/20261017/` | 227 个 /tmp 产物 + `MANIFEST.json`（sha256 可校验） |
| 配置固化 | `config/verimode3.env` | 生产默认 + 调度决策 + 测试隔离变量说明 |
| 自检脚本 | `tools/healthcheck.sh` | 开机一键检查（只读） |
| 归档脚本 | `tools/archive_evidence.py` | 把 /tmp 证据固化进仓库（可复用） |
| 引擎改动 | `/mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py` | Windows 侧；含 CAS 守卫；备份 `.bak-20261017-2100` |
| swap 配置 | `C:\Users\汪子恒\.wslconfig` + `E:\WSL\swap.vhdx` | 已生效（`Swap: 4096`） |
| 桌面入口 | `Desktop/verimode3-关机快照-20261017-2210.md` | 精简版 |

---

## 三、关机时的运行状态（快照）

```
graph.py --status : W1/W2/W3 全 DONE（19 点 DONE）
queue             : {'JUDGING': 24}
quota             : 24/50 (day 2026-10-17)
lease             : inflight {}；ttl 300s
worker / reasonix : 0 / 0 进程
swap              : 4096MB（mem 9941MB）
sink              : reports/submissions.jsonl 24 行（= 24 JUDGING，无重复）
```

---

## 四、开机后恢复步骤（3 条命令）

```bash
# 1) 自检（约 3 秒，全绿则一切正常）
cd /home/wzh/go/verimode3 && bash tools/healthcheck.sh

# 2) 看状态
python3 orchestrator/graph.py --status | head -25
python3 submit/worker.py --status | head -3
python3 gate/lease.py stats | tail -2

# 3) 校验证据归档（防止 /tmp 清理造成证据链断裂）
python3 tools/archive_evidence.py --date 20261017 --check
```

若 healthcheck 报 WARN：
- `swap=0` ⇒ 需要 `wsl --shutdown` 让 `.wslconfig` 生效
- `STOP 存在` ⇒ 确认后 `rm STOP`
- `存在残留租约` ⇒ TTL 300s 后自动回收，或 `python3 gate/lease.py stats` 看明细
- `engine 未见 CAS 守卫` ⇒ 引擎被回滚了，用 `.bak-20261017-2100` 对照

---

## 五、易失项（已处理）

| 易失项 | 处理 |
|---|---|
| `/tmp/vm3-VP-*`（约 1.05MB，227 文件） | 已复制到 `reports/evidence/20261017/`，MANIFEST 校验通过 |
| `/tmp/mem66*.json`、`/tmp/lease_selftest*.db` 等 | 其中关键项在 evidence 归档内；临时 db 不归档（可重跑） |
| `/tmp/worker-run.log` | 结论已写入 `reports/worker-run-20261017-2205.json` |
| 运行中队列状态 | 已随 `state/queue.db` 入库（git commit 内） |

> 注意：`state/*.db` 已提交，但 git 不会自动跟踪后续变化。恢复后如继续跑，记得再次 `git add -A && git commit`。

---

## 六、配置固化（当前决策值）

`config/verimode3.env` 记录的、本轮实测出来的决策：

| 变量 | 值 | 依据 |
|---|---|---|
| `VM3_SUBMIT_INTERVAL` | 70 | VP-14 实测 10 条间隔精确 70.0s |
| `VM3_DAILY_QUOTA` | 50 | 平台日额度 |
| `VM3_FAIR` | **1** | VP-15：fifo 在 quota=10/18 条时饿死 2 个实例；fair 全部 ≥1 条 |
| `VM3_GLOBAL_MAX_INFLIGHT` | 20 | VP-03/04 结论 |
| `VM3_LEASE_TTL` | 300 | VP-03 假 FAIL 的根因修复 |
| `VM3_PLATFORM_GATE` | 未设置 | 默认 lstsq；**未授权不得用 `--sink platform`** |

---

## 七、本轮全部变更（git 内可查）

```
d48105b snapshot(2026-10-17 22:05): W1 5P/1F + W2 6/6 + W3 6/6
583 files changed, 47255 insertions(+)
```

新增/改动要点：
- W2 工具链 `tools/vp/vp07..vp12_*.py`
- W3 工具链 `tools/vp/_w3_common.py` + `vp13..vp18_*.py`
- `submit/worker.py` 七处（隔离 env / fault+dedup sink / attempts 回写 / 瞬时错误重试 / `VM3_FAIR`）
- `gate/lease.py` 空正文独立预算 + timing 输出
- `gate/channels.yaml` 仅 gemini 的 `empty_retries/timeout_sec` + note
- `registry` VP-07..18 补 `how`；VP-14 判据拆段
- `tools/cas_guard_test.py`、`tools/lease_empty_retry_test.py`、`tools/archive_evidence.py`、`tools/healthcheck.sh`
- `config/verimode3.env`

**仓库外改动**（不在 git 内）：engine 的 CAS 守卫（Windows 侧，备份 `.bak-20261017-2100`）。

---

## 八、未闭环（下次继续）

1. **平台阶段未验证**：sink=platform 的真实链路（submit_gate 幂等/配额回填）。需授权。
2. **W4/W5 未开跑**：内层 Mode3 并行质量、编排成本/观测。
3. **VP-14 首轮 NO_RESULT**：长任务实例不落盘的机制修复（建议 `cost_min>=40` 加“派发后 5 分钟强制首落盘”）。
4. **`VM3_FAIR=1` 的副作用**：按实例轮转是否会让高 priority 饿死，未测。
5. **gemini 窗口抖动**：p95 22–53s 无序；cap=1 是保守选择。

---

## 九、回滚点

| 对象 | 回滚 |
|---|---|
| `gate/lease.py` | `cp gate/lease.py.bak-20261017-2036 gate/lease.py` |
| `gate/channels.yaml` | `cp gate/channels.yaml.bak-20261017-2036 gate/channels.yaml` |
| `registry` | `cp registry/verification-points.yaml.bak-20261017-2120 registry/verification-points.yaml` |
| `engine` | `cp /mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py.bak-20261017-2100 …/mode3_engine.py` |
| 整个仓库 | `git reset --hard d48105b`（或 `git checkout d48105b -- <path>`） |
