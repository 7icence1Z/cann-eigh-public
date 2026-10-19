#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""graph.py — verimode3 外层编排（波次并行 + 结果串行提交）

## 结构（LangGraph 可用则用之，否则退化为等价循环；状态一律落 SQLite）
  PLAN_WAVE → ASSIGN(每 VP 生成 goal-card + task-brief + 启动 dispatch)
            → POLL(收集 result.json/.exit) → COLLECT(逐条 enqueue)
            → NEXT_WAVE | DONE

## 纪律
- 同波并行：由 --parallel 控制（默认 6），每实例一个独立目录 + campaign.db
- 跨波串行：上一波全部有结论（PASS/FAIL/INCONCLUSIVE）才进下一波
- 提交串行：本脚本**不提交**，只 enqueue；真正写平台的是 submit/worker.py（唯一写者）
- dry-run：只生成任务书与目标卡，不启动任何会话（P0 验收用）

## 用法
  graph.py --dry-run --wave W1              # 生成 6 份任务书，不启动
  graph.py --wave W1 --parallel 6           # 实跑一波
  graph.py --status
  graph.py --sync-results [--dry-run]       # 用 result.json 回写 vp_state（不派发）
  graph.py --all                            # 从当前波跑到 W5
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "registry" / "verification-points.yaml"
INSTANCES = ROOT / "instances"
STATE = ROOT / "state"
ORCH_DB = STATE / "orchestrator.db"
DISPATCH = ROOT / "orchestrator" / "dispatch_m3.sh"
BRIEF_TMPL = ROOT / "orchestrator" / "brief-template.md"

SCHEMA = """
CREATE TABLE IF NOT EXISTS waves (
  wave TEXT PRIMARY KEY, status TEXT, started_at TEXT, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS vp_state (
  vp TEXT PRIMARY KEY, wave TEXT, status TEXT,
  dispatch_at TEXT, finish_at TEXT, verdict TEXT, note TEXT,
  attempts INTEGER DEFAULT 0
);
"""

RESULT_SCHEMA = {
    "vp": "VP-xx",
    "verdict": "PASS | FAIL | INCONCLUSIVE",
    "evidence": ["可复现的命令/数值/计数，每条一行"],
    "artifacts": ["instances/VP-xx/xxx.json"],
    "cost_tokens_est": 0,
    "notes": "",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def db() -> sqlite3.Connection:
    STATE.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(ORCH_DB, timeout=30, isolation_level=None)
    c.execute("PRAGMA journal_mode=WAL")
    c.executescript(SCHEMA)
    try:  # 旧库迁移（幂等）
        c.execute("ALTER TABLE vp_state ADD COLUMN attempts INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    return c


def load_registry() -> dict:
    if yaml is None:
        raise SystemExit("需要 pyyaml")
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


# ── 任务书 ────────────────────────────────────────────────────────────────
def render_brief(point: dict, wave: dict, total_parallel: int) -> str:
    deps = ", ".join(point.get("deps") or []) or "（无）"
    return f"""# verimode3 实例任务书 · {point['id']}

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：{point['id']}
- **波次**：{point['wave']}（{wave['title']}）
- **标题**：{point['title']}
- **待验证假设**：{point['hypothesis']}
- **前置依赖**：{deps}

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `{INSTANCES}/{point['id']}/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
{point['judge']}
```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
{point.get('how') or '（未指定）优先用 gate/lease.py 与本机回环桥；不要访问任何外部域名。'}
```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `{INSTANCES}/{point['id']}/` 与 `/tmp/vm3-{point['id']}-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 {point['cost_min']} 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db {INSTANCES}/{point['id']}/campaign.db --campaign {point['id']}`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `{ROOT}/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `{INSTANCES}/{point['id']}/result.json`（严格按下面 schema）
2. `{INSTANCES}/{point['id']}/evidence/`（原始输出：日志、json、截图文本）
3. `{INSTANCES}/{point['id']}/notes.md`（3~10 行：怎么测的、坑、复现命令）

## 六、result.json schema

```json
{json.dumps(RESULT_SCHEMA, ensure_ascii=False, indent=2)}
```

## 七、并发预算（本波）

本波共 {total_parallel} 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
"""


def write_instance(point: dict, wave: dict, parallel: int) -> Path:
    idir = INSTANCES / point["id"]
    (idir / "evidence").mkdir(parents=True, exist_ok=True)
    (idir / "logs").mkdir(parents=True, exist_ok=True)
    (idir / "goal-card.md").write_text(
        f"# 目标卡 · {point['id']}\n\n"
        f"- 假设：{point['hypothesis']}\n- 判据：\n\n```\n{point['judge']}\n```\n"
        f"- 范围边界：仅本验证点；不改其它实例；不提交平台\n"
        f"- 预算：{point['cost_min']} 分钟\n", encoding="utf-8")
    brief = render_brief(point, wave, parallel)
    bp = idir / "task-brief.md"
    bp.write_text(brief, encoding="utf-8")
    return bp


# ── 派发 / 轮询 ───────────────────────────────────────────────────────────
def start_instance(point: dict, brief: Path) -> int:
    idir = INSTANCES / point["id"]
    for stale in (".exit", "result.json"):  # 重试前清旧判决，否则轮询立刻误判完成
        try:
            (idir / stale).unlink()
        except OSError:
            pass
    log = open(idir / "logs" / "orchestrator.log", "a", encoding="utf-8")
    p = subprocess.Popen(["bash", str(DISPATCH), point["id"], str(brief), str(idir)],
                         stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, env=os.environ.copy())
    return p.pid


def instance_done(point: dict) -> tuple[bool, str, bool]:
    """(done, verdict, has_result)

    result.json 还必须"静置 30s"才算最终态 —— 实测有实例先写中间态
    （notes 写"测试进行中"）就把编排器带进 DONE，判据污染的代价比多等 30s 大。
    """
    idir = INSTANCES / point["id"]
    rj = idir / "result.json"
    if rj.exists():
        try:
            if time.time() - rj.stat().st_mtime < 30:
                return False, "", False
            d = json.loads(rj.read_text(encoding="utf-8"))
            if d.get("final") is False:
                return False, "", False
            return True, d.get("verdict", "INCONCLUSIVE"), True
        except Exception:
            return True, "INVALID_JSON", False
    if (idir / ".exit").exists():
        return True, "NO_RESULT", False
    return False, "", False


def enqueue_result(point: dict) -> None:
    rj = INSTANCES / point["id"] / "result.json"
    payload = rj.read_text(encoding="utf-8") if rj.exists() else json.dumps(
        {"vp": point["id"], "verdict": "NO_RESULT", "evidence": [], "artifacts": []})
    try:
        _obj = json.loads(payload)
    except Exception:
        _obj = {"vp": point["id"], "verdict": "INVALID_JSON", "evidence": [], "artifacts": []}
    if point.get("variant"):
        _obj.setdefault("variant", point["variant"])
    payload = json.dumps(_obj, ensure_ascii=False)
    subprocess.run([sys.executable, str(ROOT / "submit" / "enqueue.py"),
                    "--vp", point["id"], "--instance", point["id"],
                    "--payload", payload, "--sink", os.environ.get("VM3_SINK", "jsonl")], check=False)


# ── 主流程 ────────────────────────────────────────────────────────────────
def run_wave(reg: dict, wave_id: str, parallel: int, dry: bool, only: str = "") -> int:
    wave = next((w for w in reg["waves"] if w["id"] == wave_id), None)
    if not wave:
        print(f"未知波次 {wave_id}")
        return 2
    points = [p for p in reg["points"] if p["wave"] == wave_id]
    if only:
        keep = {x.strip().upper() for x in only.split(",") if x.strip()}
        unknown = keep - {p["id"].upper() for p in reg["points"]}
        if unknown:
            print(f"--only 里有不存在的 VP: {sorted(unknown)}")
            return 2
        points = [p for p in points if p["id"].upper() in keep]
        if not points:
            print(f"--only {only} 与波次 {wave_id} 无交集")
            return 2
    points = points[:parallel]

    # ── 波次启动前资源预检（2026-10-18）────────────────────────────────
    # 必须在派生任何会话之前拒绝：否则 10 个实例会各自撞闸门、各自写 .exit，
    # 编排器只能看到一串 NO_RESULT，真实原因被淹没。
    if not dry:
        gate = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "res_gate.py"),
             "--require-slots", str(len(points)),
             "--max-instances", str(max(parallel, len(points))),
             "--json"],
            capture_output=True, text=True)
        if gate.returncode != 0:
            detail = (gate.stdout or "").strip() or (gate.stderr or "").strip()
            print(f"[{now()}] 资源闸门拒绝启动本波（{len(points)} 个实例）：{detail}")
            return 5
        print(f"[{now()}] 资源闸门放行：{gate.stdout.strip()}")
    c = db()
    print(f"[{now()}] wave {wave_id} · {len(points)} 实例 · dry={dry}")
    briefs = {}
    for p in points:
        briefs[p["id"]] = write_instance(p, wave, len(points))
        c.execute("INSERT OR REPLACE INTO vp_state(vp, wave, status, dispatch_at) VALUES (?,?,?,?)",
                  (p["id"], wave_id, "READY", None))
    if dry:
        for p in points:
            print(f"  [dry] {p['id']:8} {p['title']}  -> {briefs[p['id']]}")
        return 0

    c.execute("INSERT OR REPLACE INTO waves(wave, status, started_at) VALUES (?,?,?)",
              (wave_id, "RUNNING", now()))
    pmap = {p["id"]: p for p in points}
    finished: set = set()
    started: set = set()

    def prior_verdict(vp: str) -> str:
        """历史结论（用于 --only 重跑：依赖点不在本轮集合里时不该把整波卡死）。"""
        idir = INSTANCES / vp
        cands = [idir / "result.json", *sorted(idir.glob("logs/prev-*/result*.json"))]
        for cand in cands:
            try:
                d = json.loads(cand.read_text(encoding="utf-8"))
                v = str(d.get("verdict") or "")
                if v:
                    return v
            except Exception:  # noqa: BLE001
                continue
        return ""

    def deps_ok(p: dict) -> bool:
        for d in (p.get("deps") or []):
            if d in finished:
                continue
            v = prior_verdict(d)
            if v:
                print(f"  deps {p['id']}: {d} 用历史结论 {v}（本轮未重跑）")
                continue
            return False
        return True

    def start_ready() -> list:
        """只启动 deps 已有结论的实例（同波内的依赖也必须遵守）。"""
        new = []
        for p in points:
            vp = p["id"]
            if vp in started or not deps_ok(p):
                continue
            pid = start_instance(p, briefs[vp])
            started.add(vp)
            c.execute("UPDATE vp_state SET status='RUNNING', dispatch_at=? WHERE vp=?", (now(), vp))
            print(f"  dispatch {vp:8} pid={pid}" +
                  (f"  (deps {p['deps']} 已有结论)" if p.get("deps") else ""))
            time.sleep(2)  # 避免同时冷启动抢内存
            new.append(vp)
        return new

    # 轮询（NO_RESULT 必须重试，不能当结论：实测默认模型会漂移成伪工具调用后提前退出）
    MAX_ATTEMPTS = 2
    pending: set = set(start_ready())
    while pending or len(started) < len(points):
        if (ROOT / "STOP").exists():
            print("[STOP] 检测到 STOP，等待实例自行退出")
        for vp in list(pending):
            p = pmap[vp]
            done, verdict, has_result = instance_done(p)
            if not done:
                continue
            if has_result:
                pending.discard(vp)
                finished.add(vp)
                c.execute("UPDATE vp_state SET status='DONE', finish_at=?, verdict=? WHERE vp=?",
                          (now(), verdict, vp))
                print(f"  [{now()}] {vp} -> {verdict}")
                enqueue_result(p)
                continue
            row = c.execute("SELECT attempts FROM vp_state WHERE vp=?", (vp,)).fetchone()
            n = int(row[0]) if row and row[0] is not None else 0
            if n < MAX_ATTEMPTS:
                c.execute("UPDATE vp_state SET attempts=?, status='RETRY', verdict='NO_RESULT', "
                          "dispatch_at=? WHERE vp=?", (n + 1, now(), vp))
                print(f"  [{now()}] {vp} NO_RESULT（无 result.json）-> 重试 {n+1}/{MAX_ATTEMPTS}")
                start_instance(p, briefs[vp])
            else:
                pending.discard(vp)
                finished.add(vp)
                c.execute("UPDATE vp_state SET status='FAILED', finish_at=?, verdict='NO_RESULT' "
                          "WHERE vp=?", (now(), vp))
                print(f"  [{now()}] {vp} -> NO_RESULT（重试耗尽，enqueue 留痕）")
                enqueue_result(p)
        for vp in start_ready():
            pending.add(vp)
        if pending:
            time.sleep(15)

    c.execute("UPDATE waves SET status='DONE', finished_at=? WHERE wave=?", (now(), wave_id))
    return 0


def print_summary(c: sqlite3.Connection) -> None:
    """--status 与 --sync-results 共用的只读摘要（waves + vp_state + queue 计数）。"""
    print("waves:", c.execute("SELECT wave, status FROM waves").fetchall())
    for r in c.execute("SELECT vp, wave, status, verdict FROM vp_state ORDER BY vp"):
        print("  ", r)
    qdb = ROOT / "state" / "queue.db"
    if qdb.exists():
        q = sqlite3.connect(qdb)
        print("queue:", q.execute("SELECT status, COUNT(*) FROM submissions GROUP BY status").fetchall())


def cmd_status(_a) -> int:
    print_summary(db())
    return 0


VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE")


def cmd_sync_results(a) -> int:
    """把 instances/VP-*/result.json 的结论回写 vp_state（只改 vp_state 已有的行）。

    不调度实例、不 enqueue、不改 waves；--dry-run 时只读库、只打印。
    """
    dry = a.dry
    if dry:  # 只读连接：不触发 db() 里的 WAL 切换与建表
        c = sqlite3.connect(f"file:{ORCH_DB}?mode=ro", uri=True, timeout=30, isolation_level=None)
    else:
        c = db()
    rows = {r[0]: (r[1], r[2], r[3], r[4]) for r in c.execute(
        "SELECT vp, wave, status, dispatch_at, verdict FROM vp_state")}
    print(f"[{now()}] sync-results · dry={dry} · vp_state {len(rows)} 行")
    for rj in sorted(INSTANCES.glob("VP-*/result.json")):
        vp = rj.parent.name
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"  WARN {vp}: result.json 解析失败（{e}），跳过")
            continue
        if not isinstance(d, dict):
            print(f"  WARN {vp}: result.json 不是 JSON 对象，跳过")
            continue
        jvp = str(d.get("vp") or vp)
        if jvp != vp:
            print(f"  WARN {vp}: result.json 的 vp={jvp} 与目录不一致，跳过")
            continue
        verdict = d.get("verdict")
        if verdict not in VERDICTS:
            print(f"  WARN {vp}: verdict={verdict!r} 非法或缺失（只接受 {'/'.join(VERDICTS)}），跳过")
            continue
        if vp not in rows:
            print(f"  skip {vp}: 不在 vp_state（未派发）")
            continue
        _wave, old_status, dispatch_at, old_verdict = rows[vp]
        # 未派发过的点不因历史/残留 result.json 被回填（VP-25 教训：W5 未跑，旧的
        # result.json 存在 ⇒ 曾被误写成 DONE(FAIL)）。只同步真正派发过的点。
        if old_status == "READY" and not dispatch_at:
            print(f"  skip {vp}: 未派发（dispatch_at 为空），不回填旧 result.json")
            continue
        if old_status == "DONE" and old_verdict == verdict:
            print(f"  {vp}: 无变化（DONE/{verdict}）")
            continue
        finish_at = datetime.fromtimestamp(rj.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        print(f"  {vp}: {old_status} -> DONE({verdict})")
        if not dry:
            c.execute("UPDATE vp_state SET status='DONE', verdict=?, finish_at=?, "
                      "note='synced from result.json' WHERE vp=?", (verdict, finish_at, vp))
    print("── 摘要" + ("（dry-run：库未改动）" if dry else "") + " ──")
    print_summary(c)
    return 0


def run_wave_batched(reg: dict, wave_id: str, parallel: int, dry: bool,
                    only: str = "", batches: int = 1) -> int:
    """分批执行：把本波的点按顺序切成 batches 段，逐段串行跑（段内并发 parallel）。

    2026-10-18：20 并发曾把宿主盘写满导致整机事故，改为 2 批 × 10。
    分批在"波"之内做，不动 registry 的点定义，也不改提交路径。
    """
    wave = next((w for w in reg["waves"] if w["id"] == wave_id), None)
    if not wave:
        print(f"未知波次 {wave_id}")
        return 2
    points = [p for p in reg["points"] if p["wave"] == wave_id]
    if only:
        keep = {x.strip().upper() for x in only.split(",") if x.strip()}
        points = [p for p in points if p["id"].upper() in keep]
    if batches <= 1 or len(points) <= 1:
        return run_wave(reg, wave_id, parallel, dry, only=only)

    n = len(points)
    size = (n + batches - 1) // batches
    groups = [points[i:i + size] for i in range(0, n, size)]
    print(f"[{now()}] 波次 {wave_id} 共 {n} 点 → 分 {len(groups)} 批，批内并发 {parallel}")
    for i, g in enumerate(groups, 1):
        ids = ",".join(p["id"] for p in g)
        print(f"[{now()}] ===== 第 {i}/{len(groups)} 批：{len(g)} 个实例 =====")
        rc = run_wave(reg, wave_id, parallel, dry, only=ids)
        if rc != 0:
            print(f"[{now()}] 第 {i} 批中止（rc={rc}），后续批次不再启动")
            return rc
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="verimode3 编排器（波次并行 + 串行提交）")
    ap.add_argument("--wave", default="W1")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--batches", type=int, default=1,
                    help="把本波的点切成 N 段串行执行（段内并发 --parallel）。W6 的 20 点建议 --batches 2")
    ap.add_argument("--only", default="",
                    help="逗号分隔的 VP 列表（只跑这些，例如 VP-02,VP-03,VP-04,VP-05,VP-06）")
    ap.add_argument("--dry-run", action="store_true", dest="dry")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--sync-results", action="store_true", dest="sync_results",
                    help="把 instances/VP-*/result.json 的 verdict 回写 vp_state（可与 --dry-run 组合）")
    a = ap.parse_args()
    if a.status:
        return cmd_status(a)
    if a.sync_results:
        return cmd_sync_results(a)
    reg = load_registry()
    waves = [w["id"] for w in reg["waves"]] if a.all else [a.wave]
    for w in waves:
        rc = run_wave_batched(reg, w, a.parallel, a.dry, only=a.only, batches=a.batches)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
