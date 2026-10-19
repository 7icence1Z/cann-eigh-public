#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp13_queue_single_worker.py — VP-13 队列单 worker 唯一性

判据（registry VP-13）：
  2 个 worker 抢 100 条队列：
    同一 payload 被取出 >1 次的次数 == 0
    flock 获取失败时 worker 退出而非忙等

分两步：
  A（flock 语义，精确）：外部进程持锁 3s，此时跑 `worker.py --once` ⇒
    必须打印“已有 worker 持锁，退出”并返回非 0，而不是等待/忙等。
  B（不重复出队）：2 个 worker 并发消费 100 条（隔离队列，interval=0）⇒
    sink 中同 sha 出现次数 ≤1、队列 100 条全部 JUDGING、sha 唯一。

用法：
  python3 tools/vp/vp13_queue_single_worker.py --out /tmp/vm3-VP-13/queue-race.json
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _w3_common as C  # noqa: E402

WORK = Path("/tmp/vm3-VP-13")
N = 100


def hold_lock(work: Path, sec: float) -> subprocess.Popen:
    code = (
        "import fcntl,time,sys\n"
        f"f=open({str(work / 'submit.lock')!r},'w')\n"
        "fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
        f"time.sleep({sec})\n"
    )
    return subprocess.Popen([sys.executable, "-c", code])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "queue-race.json"))
    ap.add_argument("--n", type=int, default=N)
    a = ap.parse_args()

    C.reset(WORK)

    # ── A：flock 语义 ─────────────────────────────────────────────
    holder = hold_lock(WORK, 3.0)
    time.sleep(0.3)
    blocked = C.run_worker(WORK, once=True, sink="jsonl", timeout=30)
    holder.wait(timeout=15)
    flock_exit = ("已有 worker 持锁，退出" in blocked["out"]
                  or "已有 worker 持锁，退出" in blocked["err"])
    flock_nonzero = blocked["rc"] != 0

    # ── B：并发消费 100 条 ───────────────────────────────────────
    for i in range(a.n):
        C.enqueue(WORK, f"VP13-{i:03d}", f"i{i:03d}",
                  {"vp": f"VP13-{i:03d}", "seq": i}, sink="jsonl")
    before = C.queue_rows(WORK)

    w1 = C.start_worker(WORK, sink="jsonl", interval=0, quota=10000)
    w2 = C.start_worker(WORK, sink="jsonl", interval=0, quota=10000)
    t0 = time.time()
    rows = []
    while time.time() - t0 < 40:
        rows = C.queue_rows(WORK)
        if sum(1 for r in rows if r["status"] == "JUDGING") >= a.n:
            break
        time.sleep(0.2)
    for w in (w1, w2):
        w.terminate()
    outs = [w1.communicate(timeout=10)[0] or "", w2.communicate(timeout=10)[0] or ""]

    rows = C.queue_rows(WORK)
    lines = C.sink_lines(WORK)
    # sink_jsonl 的 row 里没有 payload_sha（只有 payload 原文），这里按原文重算 sha
    sha_counts = {}
    for ln in lines:
        s = hashlib.sha256(str(ln.get("payload", "")).encode("utf-8")).hexdigest()
        sha_counts[s] = sha_counts.get(s, 0) + 1
    dup_submitted = {s: n for s, n in sha_counts.items() if n > 1}
    judging = sum(1 for r in rows if r["status"] == "JUDGING")
    queue_sha_dup = len({r["payload_sha"] for r in rows}) != len(rows)

    judge = {
        "flock_blocks_second_worker": flock_exit,
        "blocked_worker_exit_nonzero": flock_nonzero,
        "all_consumed": judging == a.n,
        "no_duplicate_submit": len(dup_submitted) == 0,
        "queue_sha_unique": not queue_sha_dup,
    }
    result = {
        "vp": "VP-13",
        "ts": C.now(),
        "n": a.n,
        "phase_A_flock": {"holder_pid": holder.pid, "blocked": blocked,
                          "log_has_lock_msg": flock_exit},
        "phase_B": {"enqueued": len(before), "judging": judging,
                    "sink_lines": len(lines), "dup_submitted": dup_submitted,
                    "worker_logs": outs},
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    C.publish(result, a.out, ("n", "phase_A_flock", "phase_B"))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
