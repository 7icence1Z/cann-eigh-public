#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_w3_common.py — W3（串行提交）验证脚本的隔离环境与常用动作。

设计原则：
  - **绝不碰生产队列**：队列库/锁/结果目录全部通过 `VM3_QUEUE_DB`、`VM3_LOCK_FILE`、
    `VM3_REPORTS_DIR` 指向 `/tmp/vm3-VP-xx/`；
  - 默认 `VM3_SUBMIT_INTERVAL=0` 让用例快速跑完，需要测闸门的用例（VP-14）显式传 70；
  - 所有动作走真实 `submit/enqueue.py` 与 `submit/worker.py` 子进程，不 mock 业务逻辑。
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENQUEUE = ROOT / "submit/enqueue.py"
WORKER = ROOT / "submit/worker.py"


def now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def iso_env(work: Path, interval: int = 0, quota: int = 1000,
            extra: dict | None = None) -> dict:
    e = os.environ.copy()
    e["VM3_QUEUE_DB"] = str(work / "queue.db")
    e["VM3_LOCK_FILE"] = str(work / "submit.lock")
    e["VM3_REPORTS_DIR"] = str(work / "reports")
    e["VM3_SUBMIT_INTERVAL"] = str(interval)
    e["VM3_DAILY_QUOTA"] = str(quota)
    if extra:
        e.update({k: str(v) for k, v in extra.items()})
    return e


def reset(work: Path) -> None:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "reports").mkdir(parents=True, exist_ok=True)


def enqueue(work: Path, vp: str, instance: str, payload: dict,
            sink: str = "jsonl", priority: int = 5,
            env_extra: dict | None = None) -> dict:
    p = subprocess.run(
        [sys.executable, str(ENQUEUE), "--vp", vp, "--instance", instance,
         "--payload", json.dumps(payload, ensure_ascii=False),
         "--sink", sink, "--priority", str(priority)],
        capture_output=True, text=True, timeout=120,
        env=iso_env(work, extra=env_extra))
    return {"rc": p.returncode, "out": p.stdout.strip()[:200], "err": p.stderr.strip()[:200]}


def run_worker(work: Path, once: bool = True, sink: str | None = None,
               timeout: int = 300, interval: int = 0, quota: int = 1000,
               env_extra: dict | None = None) -> dict:
    args = [sys.executable, str(WORKER)]
    args.append("--once" if once else "--loop")
    if sink:
        args += ["--sink", sink]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                           env=iso_env(work, interval=interval, quota=quota, extra=env_extra))
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = -99
        out = (e.stdout or b"").decode("utf-8", "ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = "timeout"
    return {"rc": rc, "out": out[-1500:], "err": err[-800:]}


def start_worker(work: Path, sink: str | None = None, interval: int = 0,
                 quota: int = 1000, env_extra: dict | None = None) -> subprocess.Popen:
    args = [sys.executable, str(WORKER), "--loop"]
    if sink:
        args += ["--sink", sink]
    return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=iso_env(work, interval=interval, quota=quota,
                                                   extra=env_extra))


def queue_rows(work: Path) -> list:
    db = work / "queue.db"
    if not db.exists():
        return []
    conn = sqlite3.connect(str(db), timeout=20)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT id, vp, instance, sink, payload_sha, status, attempts, priority,"
            " created_at, submit_at, sid, error FROM submissions ORDER BY id").fetchall()]
    finally:
        conn.close()


def sql(work: Path, stmt: str, params: tuple = ()) -> int:
    conn = sqlite3.connect(str(work / "queue.db"), timeout=20)
    try:
        cur = conn.execute(stmt, params)
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def sink_lines(work: Path, name: str = "submissions.jsonl") -> list:
    p = work / "reports" / name
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def dump(result: dict, out: str | Path) -> Path:
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return p


def publish(result: dict, out: str | Path, keys: tuple) -> None:
    p = dump(result, out)
    print(json.dumps({**{k: result[k] for k in keys if k in result},
                      "judge": result["judge"], "verdict": result["verdict"]},
                     ensure_ascii=False))
    print(f"written: {p}")
