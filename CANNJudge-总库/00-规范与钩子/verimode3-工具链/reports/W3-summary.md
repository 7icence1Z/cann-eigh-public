# W3 收官报告（串行提交：单写者/幂等/配额 · 2026-10-17 21:20）

> 主控基线证据：`instances/VP-1{3..8}/{result.json,evidence/}`；编排状态：`python3 orchestrator/graph.py --status`

## 一、判定（6/6 PASS，本地 sink 版）

| VP | 判决 | 关键数据 |
|---|---|---|
| VP-13 队列单 worker 唯一性 | **PASS** | 外部持锁时 `worker --once` 打印“已有 worker 持锁，退出”并返回 1（不忙等）；2 worker 并发消费 100 条：JUDGING 100、sink 100 行、同 sha 重复 0、队列 sha 唯一 |
| VP-14 速率闸门与配额账本 | **PASS（本地阶段）** | 10 条 submit_at 间隔全部 **70.0s**（9 个间隔、偏差 0）、elapsed 630s、提交数 10 = 账本 10；平台 used 一项记 **PLATFORM_PENDING** |
| VP-15 配额公平分配 | **PASS（fair）/ FAIL（fifo 对照）** | fair：6 实例各 ≥1 条、无实例等待 >2×均值；fifo：inst5/inst2 各 0 条（饿死） |
| VP-16 提交幂等 | **PASS** | 写完结果即 `os._exit(137)` → 队列停 SUBMITTING（1 行）；回收重放后 dedup sink 仍 **1 条**、`dup-` 命中、队列仍 1 条 |
| VP-17 submission_id 路由回填 | **PASS** | 12 条全部回填 `local-N`、sid 唯一、vp/instance 与声明一致、孤儿 0 |
| VP-18 失败重排与最终送达 | **PASS** | 注入 429/timeout/net 各 1 次后 **3/3 送达**（attempts=2）；持续 429 退避 **0.5→1→2→4** 严格递增并最终 FAILED（attempts=5） |

## 二、本轮改出的三个真实缺陷（都已修）

| # | 缺陷 | 证据 | 修法 |
|---|---|---|---|
| 1 | **纯 FIFO 在配额紧张时会饿死实例** | VP-15 fifo 对照：quota=10/18 条，6 实例中 2 个 0 条 | `worker.pick_one` 增加可选公平模式：`VM3_FAIR=1` 时按“实例在途/已提交条数”轮转；默认关保持 FIFO |
| 2 | **失败重排不写回 attempts** | VP-18 首跑：DB `attempts=0`、退避取 `BACKOFF[-1]=8s`（应为 0.5s），重启后可无限重试 | 重排时 `UPDATE ... attempts=?`；并在 SUBMITTING 后同步本地 attempts（否则本地 0 vs DB 1 不一致） |
| 3 | **断网被当永久失败** | VP-18 net 注入：原判定只认 `429`/`timeout` ⇒ 直接 FAILED，提交丢失 | 重试判定改为瞬时错误关键词集（429/timeout/network/connection/reset/unreachable/temporarily） |

## 三、测试隔离（本轮新增的能力）

`submit/worker.py` 模块级路径全部支持环境变量覆盖（默认值不变，生产行为零变化）：

| 变量 | 默认 | 用途 |
|---|---|---|
| `VM3_QUEUE_DB` | `state/queue.db` | 已有 |
| `VM3_LOCK_FILE` | `state/submit.lock` | **新增**：否则多实例测试会抢同一把全局锁 |
| `VM3_REPORTS_DIR` | `reports/` | **新增**：jsonl sink 不再污染生产 `reports/submissions.jsonl` |
| `VM3_PLATFORM_GATE` | lstsq 的 submit_gate | **新增**（P2 sink 通用化第一步） |
| `VM3_FAIR` | 关闭 | **新增**：公平调度开关 |
| `VM3_FAULT_MODE` / `VM3_FAULT_FIRST_ONLY` / `VM3_KILL_AFTER_WRITE` | — | **新增**：`fault` / `dedup` 测试 sink 的注入开关 |

## 四、平台项说明（未执行，需单独授权）

registry 里 VP-14/16/17/18 的 `needs` 原本含 `platform`（真实写 cannjudge）。本轮全部用
**本地 jsonl / fault / dedup sink** 验证协议与状态机，**没有向平台提交任何内容**。
未覆盖的只有一项：`平台 used 增量 == 本地账本增量`（VP-14），需 platform sink + 配额授权。

## 五、复现命令

```bash
cd /home/wzh/go/verimode3
python3 tools/vp/vp13_queue_single_worker.py --out /tmp/vm3-VP-13/queue-race.json
python3 tools/vp/vp14_rate_gate.py --count 10 --interval 70 --out /tmp/vm3-VP-14/rate-audit.json   # ≈11min
python3 tools/vp/vp15_quota_fairness.py --mode fair --out /tmp/vm3-VP-15-fair/fairness-fair.json
python3 tools/vp/vp15_quota_fairness.py --mode fifo --out /tmp/vm3-VP-15-fifo/fairness-fifo.json # 对照：应 FAIL
python3 tools/vp/vp16_idempotency.py --out /tmp/vm3-VP-16/idempotency.json
python3 tools/vp/vp17_sid_routing.py --out /tmp/vm3-VP-17/routing.json
python3 tools/vp/vp18_retry_delivery.py --out /tmp/vm3-VP-18/retry.json
```

共享工具：`tools/vp/_w3_common.py`（隔离 env / enqueue / worker / queue 读取）。

## 六、与 W2 的关系

- W2 验证的是**进程隔离与状态机**（engine 层）；W3 验证的是**提交链**（queue/worker 层）。
- W2 的 `vp10` 已给 engine 加 CAS 守卫；W3 的 `vp13` 证明提交链的 flock 语义正确。
- 两波都采用“确定性脚本基线 → 6 实例独立复核”的两段式。


---

## 七、实例复核（2026-10-17 21:19–21:46）

6 个独立 reasonix 实例按 `how` 复核：**VP-13/15/16/17/18 PASS**，VP-14 首轮 `NO_RESULT`
（跑满 11 分钟未落盘）→ 重试后完成，但按**旧判据**（含“平台 used 增量”这一不可测项）判
`INCONCLUSIVE`。

### 判据修订（同 VP-02 先例）

`registry` 的 VP-14 判据拆为两段：

```
本地阶段（无平台写权限时即可判定）：
  间隔全部 >= 70s（偏差 < 1s）；本地账本增量 == 提交条数；本地无 429
  ⇒ 三条全满足 = 本地 PASS
平台阶段（须单独授权，platform-gated）：
  平台 used 增量 == 本地账本增量；真实 429 == 0
  ⇒ 未执行时记 PLATFORM_PENDING，不阻塞本地结论
```

- 改判依据：主控与实例**两次独立运行**结果一致（间隔 70.0s × 9、submitted=10、elapsed=630s）。
- 实例原始 `INCONCLUSIVE` 留档：`instances/VP-14/evidence/result-instance.json`。
- 平台阶段待办：需 platform sink + 配额授权，**未执行**。

### 实例复核暴露的编排问题

`VP-14` 首轮 `NO_RESULT` 的根因不是脚本失败，而是**实例在 11 分钟长任务中未按 brief 要求
“每完成一条判据就先落一次 result.json”**。已在 brief 里保留该硬规则；下波可考虑对
`cost_min >= 40` 的点增加“派发后 5 分钟强制首次落盘”的检查（未实现）。
