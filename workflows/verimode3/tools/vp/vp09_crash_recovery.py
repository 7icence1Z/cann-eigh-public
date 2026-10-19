#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp09_crash_recovery.py — VP-09 崩溃恢复不重发

判据（registry VP-09）：
  在 ADJUDICATE 节点前 kill -9 → 重启：
    get-state 恢复到最近节点
    已 enqueue 的提交 sha256 重复数 == 0

实现：
  子进程 A：engine init → GOAL→P0A→P0B→GENERATE→DECOMPOSE→CRITIQUE
           → enqueue（隔离队列库）→ 打印 READY → 长睡（模拟运行到一半）
  主进程：确认 A 停在 CRITIQUE 且队列 1 条 → kill -9 A
           → 新进程 get-state（应恢复 CRITIQUE）
           → 同 payload 再 enqueue（sha256 幂等 → 复用同一 id）
           → 检查队列中该 sha 的有效行数 == 1、engine 事件数未变

用法：
  python3 tools/vp/vp09_crash_recovery.py --out /tmp/vm3-VP-09/recovery.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/tmp/vm3-VP-09")
ENGINE = Path("/mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py")
ROOT = Path(__file__).resolve().parents[2]
ENQUEUE = ROOT / "submit/enqueue.py"
CHAIN = ["P0A", "P0B", "GENERATE", "DECOMPOSE", "CRITIQUE"]
PAYLOAD = json.dumps({"vp": "VP-09", "verdict": "PASS",
                      "evidence": ["crash-recovery probe"]}, ensure_ascii=False)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def env_for_queue(queue_db: Path) -> dict:
    e = os.environ.copy()
    e["VM3_QUEUE_DB"] = str(queue_db)
    e["VM3_SUBMIT_INTERVAL"] = "0"
    return e


def engine(*args: str, timeout: int = 60) -> tuple[int, str, str]:
    p = subprocess.run([sys.executable, str(ENGINE), *args],
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def enqueue(queue_db: Path, instance: str) -> tuple[int, str, str]:
    p = subprocess.run([sys.executable, str(ENQUEUE), "--vp", "VP-09",
                        "--instance", instance, "--payload", PAYLOAD],
                       capture_output=True, text=True, timeout=60,
                       env=env_for_queue(queue_db))
    return p.returncode, p.stdout, p.stderr


def child(db: Path, queue_db: Path) -> int:
    """子进程：跑到 CRITIQUE、入队，然后等待被 kill -9。"""
    rc, out, err = engine("init", "--campaign", "VP09", "--db", str(db))
    if rc != 0:
        print(f"INIT_FAIL {err[:200]}", flush=True)
        return 3
    for to in CHAIN:
        rc, out, err = engine("transition", "--campaign", "VP09", "--to", to, "--db", str(db))
        if rc != 0:
            print(f"TRANSITION_FAIL {to} {out[:120]} {err[:120]}", flush=True)
            return 4
    rc, out, err = enqueue(queue_db, "child-A")
    print(f"ENQUEUE_RC={rc} ENQUEUE_OUT={out.strip()[:80]}", flush=True)
    print("READY", flush=True)
    time.sleep(600)   # 模拟 ADJUDICATE 之前的长时间工作，等主进程 kill -9
    return 0


def state_of(db: Path) -> dict:
    rc, out, err = engine("get-state", "--campaign", "VP09", "--db", str(db))
    if rc != 0:
        return {"error": err.strip()[:200]}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"error": "bad json", "raw": out[:200]}


def queue_rows(queue_db: Path) -> list:
    conn = sqlite3.connect(str(queue_db), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT id, vp, instance, payload_sha, status, created_at FROM submissions"
            " ORDER BY id").fetchall()]
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "recovery.json"))
    a = ap.parse_args()

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    db = WORK / "campaign.db"
    queue_db = WORK / "queue.db"

    p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                          "--role-child", str(db), str(queue_db)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines, ready = [], False
    t0 = time.time()
    while time.time() - t0 < 90:
        ln = p.stdout.readline()
        if not ln:
            break
        lines.append(ln.rstrip())
        if ln.strip() == "READY":
            ready = True
            break
    if not ready:
        p.kill()
        print("子进程未 READY，输出：" + " | ".join(lines[-5:]))
        return 2

    before = state_of(db)
    rows_before = queue_rows(queue_db)
    pid = p.pid
    os.kill(pid, signal.SIGKILL)
    p.wait(timeout=15)
    killed_rc = p.returncode

    time.sleep(0.2)
    after = state_of(db)
    rows_after = queue_rows(queue_db)
    rc2, out2, err2 = enqueue(queue_db, "restart-B")
    rows_requeue = queue_rows(queue_db)

    sha = hashlib.sha256(PAYLOAD.encode("utf-8")).hexdigest()
    live = [r for r in rows_requeue if r["payload_sha"] == sha
            and r["status"] in ("PENDING", "SUBMITTING", "JUDGING", "DONE")]
    dup = len(live) - 1 if len(live) >= 1 else -1

    state_chain = [e.get("to_state") for e in (after.get("last_events") or [])]
    judge = {
        "child_reached_critique_before_kill": (before.get("campaign") or {}).get("state") == "CRITIQUE",
        "killed_by_sigkill": killed_rc == -9,
        "recovered_state_is_critique": (after.get("campaign") or {}).get("state") == "CRITIQUE",
        "event_count_stable": after.get("event_count") == before.get("event_count"),
        "not_advanced_to_adjudicate": "ADJUDICATE" not in state_chain,
        "enqueue_first_ok": len(rows_before) == 1,
        "enqueue_idempotent": rc2 == 0 and dup == 0,
        "dup_sha_count_zero": dup == 0,
    }
    out = {
        "vp": "VP-09",
        "ts": now(),
        "chain": CHAIN,
        "child_stdout": lines,
        "killed": {"pid": pid, "returncode": killed_rc},
        "state_before": {"state": (before.get("campaign") or {}).get("state"),
                         "event_count": before.get("event_count")},
        "state_after": {"state": (after.get("campaign") or {}).get("state"),
                        "event_count": after.get("event_count"),
                        "last_events": after.get("last_events")},
        "queue": {"before": rows_before, "after_requeue": rows_requeue,
                  "sha": sha, "live_same_sha": len(live), "dup": dup,
                  "requeue_stdout": out2.strip()[:120], "requeue_rc": rc2},
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    pth = Path(a.out)
    pth.parent.mkdir(parents=True, exist_ok=True)
    pth.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "judge": judge,
                      "state_before": out["state_before"], "state_after": out["state_after"],
                      "live_same_sha": len(live), "dup": dup}, ensure_ascii=False))
    print(f"written: {pth}")
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--role-child":
        sys.exit(child(Path(sys.argv[2]), Path(sys.argv[3])))
    sys.exit(main())
