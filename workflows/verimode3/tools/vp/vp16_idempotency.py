#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp16_idempotency.py — VP-16 提交幂等（超时重放不双发）

判据（registry VP-16）：
  构造超时（提交后杀 worker）→ 重启重放：
    同 payload sha256 在 24h 内平台侧只出现 1 次

实现（用 `dedup` 测试 sink 模拟“平台侧按 sha 幂等”）：
  1) enqueue 1 条；worker 用 `VM3_KILL_AFTER_WRITE=1` 跑到“写完结果、未回填状态”即 os._exit(137)
     ⇒ 队列停在 SUBMITTING（复现“提交成功但 worker 被杀”）
  2) 模拟僵尸回收：SUBMITTING → PENDING
  3) 重启 worker 重放 ⇒ sink 检测到同 sha，不新增（平台侧仍 1 条）
  4) 同 payload 再 enqueue ⇒ 命中 enqueue 幂等，队列仍 1 条

用法：
  python3 tools/vp/vp16_idempotency.py --out /tmp/vm3-VP-16/idempotency.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _w3_common as C  # noqa: E402

WORK = Path("/tmp/vm3-VP-16")
PAYLOAD = {"vp": "VP-16", "verdict": "PASS", "body": "idempotency-probe"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "idempotency.json"))
    a = ap.parse_args()

    C.reset(WORK)
    sha = hashlib.sha256(json.dumps(PAYLOAD, ensure_ascii=False).encode("utf-8")).hexdigest()

    first = C.enqueue(WORK, "VP-16", "inst-A", PAYLOAD, sink="dedup")
    killed = C.run_worker(WORK, once=True, sink="dedup", timeout=60,
                          env_extra={"VM3_KILL_AFTER_WRITE": 1})
    rows_after_kill = C.queue_rows(WORK)
    dedup_after_kill = C.sink_lines(WORK, "dedup.jsonl")

    # 模拟僵尸回收（真实实现是 15min 后 SUBMITTING→PENDING）
    recovered = C.sql(WORK, "UPDATE submissions SET status='PENDING', submit_at=NULL "
                            "WHERE status='SUBMITTING'")
    replay = C.run_worker(WORK, once=True, sink="dedup", timeout=60)
    rows_after_replay = C.queue_rows(WORK)
    dedup_after_replay = C.sink_lines(WORK, "dedup.jsonl")

    again = C.enqueue(WORK, "VP-16", "inst-A", PAYLOAD, sink="dedup")
    rows_after_requeue = C.queue_rows(WORK)

    same_sha_rows = [r for r in rows_after_requeue if r["payload_sha"] == sha]
    dup_detected = ("dup-" in replay["out"]) or (len(dedup_after_replay) == len(dedup_after_kill))
    judge = {
        "killed_after_write": killed["rc"] == 137,
        "first_submit_written_once": len(dedup_after_kill) == 1,
        "state_stuck_submitting_before_recovery": any(
            r["status"] == "SUBMITTING" for r in rows_after_kill),
        "recovery_reset_one_row": recovered == 1,
        "replay_did_not_duplicate": len(dedup_after_replay) == 1,
        "replay_logged_dup": dup_detected,
        "enqueue_idempotent": again["rc"] == 0 and len(rows_after_requeue) == 1,
        "final_state_judging": any(r["status"] == "JUDGING" for r in rows_after_replay),
        "same_sha_rows_one": len(same_sha_rows) == 1,
    }
    result = {
        "vp": "VP-16",
        "ts": C.now(),
        "sha": sha,
        "enqueue_first": first,
        "kill_run": killed,
        "rows_after_kill": rows_after_kill,
        "dedup_rows_after_kill": dedup_after_kill,
        "replay_run": replay,
        "rows_after_replay": rows_after_replay,
        "dedup_rows_after_replay": dedup_after_replay,
        "enqueue_again": again,
        "rows_after_requeue": rows_after_requeue,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    C.publish(result, a.out, ("sha", "kill_run", "rows_after_kill",
                              "dedup_rows_after_kill", "rows_after_replay",
                              "dedup_rows_after_replay"))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
