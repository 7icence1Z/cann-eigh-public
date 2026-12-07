#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp18_retry_delivery.py — VP-18 失败重排与最终送达

判据（registry VP-18）：
  注入 429、超时、断网各 1 次：
    最终送达率 >= 95%
    退避间隔递增（0.5x→1x→2x，无雪崩）

实现：
  A 三个独立 case（429/timeout/net），各 1 条，用 fault sink 的 `FIRST_ONLY=1`
    （首次注入故障、第二次成功）⇒ 检查最终 JUDGING、attempts=2、sink 1 行。
  B 持续 429 case：连续 `--once` 重排，解析日志里的“退避 Xs”序列，检查严格递增，
    且最终到 FAILED（attempts 上限）。

用法：
  python3 tools/vp/vp18_retry_delivery.py --out /tmp/vm3-VP-18/retry.json
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _w3_common as C  # noqa: E402

WORK = Path("/tmp/vm3-VP-18")
MODES = ("429", "timeout", "net")


def run_case(mode: str) -> dict:
    work = WORK / f"case-{mode}"
    C.reset(work)
    C.enqueue(work, f"VP18-{mode}", f"inst-{mode}",
              {"vp": f"VP18-{mode}", "mode": mode}, sink="fault")
    runs, rcs = [], []
    for _ in range(3):          # 第一次注入失败→重排，第二次应成功
        run = C.run_worker(work, once=True, sink="fault", timeout=60,
                           env_extra={"VM3_FAULT_MODE": mode, "VM3_FAULT_FIRST_ONLY": 1})
        runs.append(run["out"][-300:])
        rcs.append(run["rc"])
        rows = C.queue_rows(work)
        if rows and rows[0]["status"] == "JUDGING":
            break
    rows = C.queue_rows(work)
    row = rows[0] if rows else {}
    lines = C.sink_lines(work)
    return {
        "mode": mode,
        "run_rc": rcs[-1] if rcs else None,
        "run_log": " | ".join(runs),
        "status": row.get("status"),
        "attempts": row.get("attempts"),
        "sid": row.get("sid"),
        "sink_lines": len(lines),
        "delivered": row.get("status") == "JUDGING" and bool(row.get("sid")),
    }


def backoff_case() -> dict:
    work = WORK / "case-backoff"
    C.reset(work)
    C.enqueue(work, "VP18-backoff", "inst-backoff",
              {"vp": "VP18-backoff"}, sink="fault")
    seq, logs = [], []
    for _ in range(6):
        run = C.run_worker(work, once=True, sink="fault", timeout=60,
                           env_extra={"VM3_FAULT_MODE": "429"})
        logs.append(run["out"][-300:])
        m = re.findall(r"退避 ([0-9.]+)s", run["out"])
        seq.extend(float(x) for x in m)
        rows = C.queue_rows(work)
        if rows and rows[0]["status"] in ("FAILED", "JUDGING"):
            break
    rows = C.queue_rows(work)
    return {
        "backoff_seq": seq,
        "strictly_increasing": all(b > a for a, b in zip(seq, seq[1:])) if len(seq) >= 2 else False,
        "final_status": rows[0]["status"] if rows else None,
        "final_attempts": rows[0]["attempts"] if rows else None,
        "logs": logs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "retry.json"))
    a = ap.parse_args()

    cases = [run_case(m) for m in MODES]
    bo = backoff_case()
    delivered = sum(1 for c in cases if c["delivered"])

    judge = {
        "delivery_100pct": delivered == len(cases),
        "delivery_ge_95pct": delivered / len(cases) >= 0.95,
        "each_retried_once": all(c["attempts"] == 2 for c in cases),
        "each_case_sid_recorded": all(bool(c["sid"]) for c in cases),
        "backoff_increasing": bo["strictly_increasing"],
        "backoff_reaches_failed": bo["final_status"] == "FAILED",
    }
    result = {
        "vp": "VP-18",
        "ts": C.now(),
        "cases": cases,
        "delivered": delivered,
        "total": len(cases),
        "backoff": bo,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    C.publish(result, a.out, ("cases", "delivered", "total", "backoff"))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
