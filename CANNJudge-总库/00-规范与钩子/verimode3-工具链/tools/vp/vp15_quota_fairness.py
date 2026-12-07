#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp15_quota_fairness.py — VP-15 配额公平分配

判据（registry VP-15）：
  6 实例 × 每条 3 个提交请求，配额 10：
    无实例等待超过 2x 平均等待
    每个实例至少完成 1 条

实现：隔离队列（interval=0、quota=10），18 条并发入队（6 实例 × 3），
worker 跑到配额耗尽，比较每实例的 (submit_at - created_at) 均值。
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _w3_common as C  # noqa: E402

WORK = Path("/tmp/vm3-VP-15")
INSTANCES = [f"inst{i}" for i in range(6)]
PER = 3
QUOTA = 10


def parse_ts(s: str) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "fairness.json"))
    ap.add_argument("--mode", choices=["fair", "fifo"], default="fair",
                    help="fair=VM3_FAIR=1 轮转调度；fifo=默认先到先得（对照）")
    a = ap.parse_args()

    C.reset(WORK)

    def push(i: int) -> dict:
        inst = INSTANCES[i % len(INSTANCES)]
        return C.enqueue(WORK, f"VP15-{i:02d}", inst,
                         {"vp": f"VP15-{i:02d}", "inst": inst}, sink="jsonl")

    with ThreadPoolExecutor(max_workers=18) as ex:
        pushes = list(ex.map(push, range(len(INSTANCES) * PER)))

    w = C.start_worker(WORK, sink="jsonl", interval=0, quota=QUOTA,
                       env_extra={"VM3_FAIR": 1 if a.mode == "fair" else 0})
    t0 = time.time()
    stopped = "quota_or_done"
    while time.time() - t0 < 90:
        rows = C.queue_rows(WORK)
        done = sum(1 for r in rows if r["status"] == "JUDGING")
        if done >= QUOTA:
            break
        if not any(r["status"] == "PENDING" for r in rows):
            stopped = "no_pending"
            break
        time.sleep(0.2)
    w.terminate()
    log = w.communicate(timeout=10)[0] or ""

    rows = C.queue_rows(WORK)
    per_inst = {}
    for r in rows:
        per_inst.setdefault(r["instance"], []).append(r)

    waits = []
    per_inst_wait = {}
    for inst, items in per_inst.items():
        ws = []
        for r in items:
            if r["status"] != "JUDGING":
                continue
            c0, s0 = parse_ts(r["created_at"]), parse_ts(r["submit_at"])
            if c0 and s0:
                ws.append(max(0.0, s0 - c0))
        per_inst_wait[inst] = {"submitted": len(ws),
                               "avg_wait_s": round(statistics.fmean(ws), 3) if ws else None}
        waits.extend(ws)

    avg_all = statistics.fmean(waits) if waits else 0.0
    judge = {
        "each_instance_at_least_one": all(v["submitted"] >= 1 for v in per_inst_wait.values()),
        "no_wait_over_2x_avg": all((v["avg_wait_s"] or 0) <= 2 * avg_all + 1e-9
                                   for v in per_inst_wait.values()),
        "quota_respected": sum(1 for r in rows if r["status"] == "JUDGING") <= QUOTA,
    }
    result = {
        "vp": "VP-15",
        "ts": C.now(),
        "instances": INSTANCES,
        "per_instance": PER,
        "mode": a.mode,
        "quota": QUOTA,
        "enqueue": {"rcs": {p["rc"] for p in pushes}, "n": len(pushes)},
        "stopped": stopped,
        "worker_log_tail": log[-800:],
        "queue": {k: sum(1 for r in rows if r["status"] == k)
                  for k in {r["status"] for r in rows}},
        "per_instance_wait": per_inst_wait,
        "avg_wait_s": round(avg_all, 3),
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    C.publish(result, a.out, ("mode", "quota", "queue", "per_instance_wait", "avg_wait_s"))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
