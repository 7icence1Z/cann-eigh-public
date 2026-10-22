# W2 收官报告（进程隔离与状态机 · 2026-10-17 20:45）

> 入口：`python3 orchestrator/graph.py --status`；证据：`instances/VP-0x/{result.json,evidence/}`

## 一、判定（6/6 PASS）

| VP | 判决 | 关键数据 |
|---|---|---|
| VP-07 engine 多 campaign 隔离 | **PASS** | 6 独立库 + 同库 6 campaign：cross_records=0、seq_bad=0、chain_bad=0、replay_bad=0；state 全部 CRITIQUE |
| VP-08 单写者原则跨实例 | **PASS** | 3 轮均 ACQUIRED=1/DENIED=1；被拒 wait_ms=0.06–0.09ms（≤1s）；目标文件仅 1 行 writer=；sha256 与单次追加一致 |
| VP-09 崩溃恢复不重发 | **PASS** | kill -9 前 state=CRITIQUE（6 events）→ 重启 get-state 仍 CRITIQUE（6 events）；同 payload 再 enqueue 命中幂等：同 sha 有效行=1、dup=0 |
| VP-10 共享库并发迁移安全 | **PASS** | A 50 并发 init 50/50；B 50/50；C 3 轮 50 并发（VERIFY→{RETRO,REVISE}）均 1 成 49 非法拒绝；seq_gaps=0、silent_lost=0、无冲突双成功 |
| VP-11 临时文件命名隔离 | **PASS** | 300 文件 / 300 个不同 uuid；mismatch=0、dup_uuid=0、dup_index=0；清理后残留=0 |
| VP-12 超时 kill 不误杀兄弟 | **PASS** | 6/6 RUNNING；killpg(S0) 后兄弟 5/5 存活、目标组全死、zombies=[]；每组 pgid 独立 |

## 二、本轮新增工具（确定性、无 LLM 依赖）

| 文件 | 作用 | 关键判据 |
|---|---|---|
| `tools/vp/vp07_campaign_isolation.py` | 6 库 + 同库 6 campaign 跑 GOAL→CRITIQUE，CLI journal 回放 + 直读 events 双通道判定 | isolated.cross_records=0；shared.chain_bad=0 |
| `tools/vp/vp08_writer_lock.py` | domain 文件 + `flock(LOCK_EX|LOCK_NB)`，gate 文件同步起跑 | DENIED.wait_ms≤1000；无双写 |
| `tools/vp/vp09_crash_recovery.py` | 跑到 CRITIQUE → enqueue → kill -9 → get-state → 幂等重入队 | recovered=CRITIQUE；dup=0 |
| `tools/vp/vp10_shared_db_race.py` | 50 并发 init / 迁移 + 3 轮 50 并发互斥目标竞争 | seq 无空洞、无静默丢、无冲突双成功 |
| `tools/vp/vp11_tmp_isolation.py` | 6 进程 × 50 文件（内容带 uuid） | 串名/覆盖/残留 = 0 |
| `tools/vp/vp12_killpg.py` | 6 个独立 session（各带 2 孙进程）+ killpg 目标组 | 兄弟 5/5 存活、无僵尸 |

registry 已同步补 `how`（VP-07..VP-12），brief 渲染验证通过。

## 三、两个必须记住的工程发现

1. **engine 的 transition 缺 CAS 守卫**：`读 state → 校验 → UPDATE → log_event` 非原子。
   证据：VP-10 第 2 轮出现 `VERIFY→RETRO` **两次成功**（同目标，终态一致，故不判 FAIL）。
   ⇒ 高竞争下仍需单写者；若要共享 db，应改 `UPDATE campaigns SET state=? WHERE id=? AND state=?` 并检查 rowcount。
2. **WSL subreaper 进程模型**：`Popen().pid` 是 **session id**，真实进程被 `/init`（pid 461）收养，
   `ppid` 不是本进程。⇒ 存活/进程组判定必须用 `/proc/<pid>/{stat,cmdline}`，并用 ready 文件回传真实 pid。
   本次 VP-12 首版即因此误判，已修正。

## 四、提交队列

W2 六点各入队 1 条（id 13–18），状态 PENDING；worker 未启动，配额 12/50（已提交口径；W2 的 6 条仍 PENDING，提交后才会增）。

## 五、复现命令

```bash
cd /home/wzh/go/verimode3
python3 tools/vp/vp07_campaign_isolation.py --out /tmp/vm3-VP-07/journal-check.json
python3 tools/vp/vp08_writer_lock.py --hold 1.5 --repeat 3 --out /tmp/vm3-VP-08/lock-audit.json
python3 tools/vp/vp09_crash_recovery.py --out /tmp/vm3-VP-09/recovery.json
python3 tools/vp/vp10_shared_db_race.py --out /tmp/vm3-VP-10/transition-race.json
python3 tools/vp/vp11_tmp_isolation.py --instances 6 --files 50 --out /tmp/vm3-VP-11/tmp-audit.json
python3 tools/vp/vp12_killpg.py --alive-sec 60 --out /tmp/vm3-VP-12/kill-audit.json
```
