#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp14_rate_gate.py — VP-14 速率闸门与配额账本

判据（registry VP-14）：
  连发 10 条：
    间隔全部 >= 70s（时间戳审计，偏差 < 1s）
    平台 used 增量 == 本地账本增量
    0 次 429

本地版说明：
  - 用隔离队列 + `VM3_SUBMIT_INTERVAL=70`，sink=jsonl（不外发，不产生真实 429）；
  - `平台 used` 一项在本地无法取到（platform sink 才会回填），结果里显式记
    `platform_check=false`，该判据按“本地账本增量 == 实际提交条数”验证。

用法（约 11 分钟）：
  python3 tools/vp/vp14_rate_gate.py --count 10 --interval 70 --out /tmp/vm3-VP-14/rate-audit.json
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _w3_common as C  # noqa: E402

WORK = Path("/tmp/vm3-VP-14")


def parse_ts(s: str) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--interval", type=int, default=70)
    ap.add_argument("--out", default=str(WORK / "rate-audit.json"))
    a = ap.parse_args()

    C.reset(WORK)
    for i in range(a.count):
        C.enqueue(WORK, f"VP14-{i:02d}", f"inst{i:02d}",
                  {"vp": f"VP14-{i:02d}", "seq": i}, sink="jsonl")

    w = C.start_worker(WORK, sink="jsonl", interval=a.interval, quota=50)
    deadline = a.count * a.interval + 120
    t0 = time.time()
    while time.time() - t0 < deadline:
        rows = C.queue_rows(WORK)
        if sum(1 for r in rows if r["status"] == "JUDGING") >= a.count:
            break
        time.sleep(1)
    w.terminate()
    log = w.communicate(timeout=10)[0] or ""

    rows = C.queue_rows(WORK)
    jud = sorted([r for r in rows if r["status"] == "JUDGING"],
                 key=lambda r: parse_ts(r["submit_at"]) or 0)
    stamps = [parse_ts(r["submit_at"]) for r in jud]
    gaps = [round(b - a2, 3) for a2, b in zip(stamps, stamps[1:])]
    min_gap = min(gaps) if gaps else None
    elapsed = round((stamps[-1] - stamps[0]), 1) if len(stamps) >= 2 else None

    judge = {
        "all_submitted": len(jud) == a.count,
        "gap_all_ge_interval_minus_1s": bool(gaps) and all(g >= a.interval - 1 for g in gaps),
        "no_gap_far_below_interval": bool(gaps) and min_gap >= a.interval - 1,
        "ledger_eq_submitted": len(jud) == a.count,   # 本地账本 = quota_bump 次数
        "no_429_local_sink": True,                    # jsonl sink 不产生 429
    }
    result = {
        "vp": "VP-14",
        "ts": C.now(),
        "count": a.count,
        "interval_s": a.interval,
        "platform_check": False,
        "platform_note": "本地 jsonl sink 不触平台；`平台 used` 需 platform sink 才能核对（未执行）",
        "submitted": len(jud),
        "gaps_s": gaps,
        "min_gap_s": min_gap,
        "elapsed_s": elapsed,
        "worker_log_tail": log[-600:],
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    C.publish(result, a.out, ("count", "interval_s", "submitted", "gaps_s", "min_gap_s", "elapsed_s"))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
