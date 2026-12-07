#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp17_sid_routing.py — VP-17 submission_id 路由回填

判据（registry VP-17）：
  6 实例各提交 2 条：
    sid → (vp, instance) 回填率 100%
    孤儿 sid == 0

实现：隔离队列 + jsonl sink（sid = local-<id>），worker 串行消费 12 条，
逐条核对 `sid` 非空、唯一、且该行的 vp/instance 与入队声明一致。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _w3_common as C  # noqa: E402

WORK = Path("/tmp/vm3-VP-17")
INSTANCES = [f"inst{i}" for i in range(6)]
PER = 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "routing.json"))
    a = ap.parse_args()

    C.reset(WORK)
    declared = {}
    for i in range(len(INSTANCES) * PER):
        inst = INSTANCES[i % len(INSTANCES)]
        vp = f"VP17-{i:02d}"
        declared[vp] = inst
        C.enqueue(WORK, vp, inst, {"vp": vp, "inst": inst}, sink="jsonl")

    w = C.start_worker(WORK, sink="jsonl", interval=0, quota=1000)
    t0 = time.time()
    while time.time() - t0 < 60:
        rows = C.queue_rows(WORK)
        if sum(1 for r in rows if r["status"] == "JUDGING") >= len(declared):
            break
        time.sleep(0.2)
    w.terminate()
    log = w.communicate(timeout=10)[0] or ""

    rows = C.queue_rows(WORK)
    jud = [r for r in rows if r["status"] == "JUDGING"]
    sids = [r["sid"] for r in jud if r["sid"]]
    routed_ok = [r for r in jud if r["sid"] and declared.get(r["vp"]) == r["instance"]]
    orphan = [r for r in jud if r["sid"] and not r["vp"]]

    judge = {
        "all_submitted": len(jud) == len(declared),
        "fill_rate_100pct": len(sids) == len(jud) and len(jud) > 0,
        "sid_unique": len(set(sids)) == len(sids),
        "routing_consistent": len(routed_ok) == len(jud),
        "no_orphan_sid": len(orphan) == 0,
    }
    result = {
        "vp": "VP-17",
        "ts": C.now(),
        "declared": declared,
        "queue": {k: sum(1 for r in rows if r["status"] == k)
                  for k in {r["status"] for r in rows}},
        "submitted": jud,
        "sids": sids,
        "orphan": orphan,
        "worker_log_tail": log[-600:],
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    C.publish(result, a.out, ("queue", "sids", "orphan"))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
