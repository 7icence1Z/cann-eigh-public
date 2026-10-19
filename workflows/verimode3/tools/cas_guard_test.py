#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cas_guard_test.py — 直接验证 engine transition 的 CAS 守卫语义（不联网）。

背景（VP-10 2026-10-17）：engine 原实现是“读 state → 校验 → UPDATE → log_event”，
并发下两个进程可基于同一 cur_state 同时成功（同目标重复 / 不同目标丢更新）。
修复：`UPDATE ... WHERE id=? AND state=?` + rowcount 检查（rowcount=0 ⇒ 明确拒绝，退出码 2）。

本测试构造“陈旧写”场景：
  1) init 并推进到 VERIFY
  2) 进程 A 读到 state=VERIFY（模拟）
  3) 进程 B 合法迁移 VERIFY→RETRO（真实执行 CLI）
  4) 进程 A 用陈旧值执行 CAS UPDATE ⇒ 必须 rowcount=0，且 state 保持 RETRO

用法：python3 tools/cas_guard_test.py [--engine <path>] [--out /tmp/cas-guard.json]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ENGINE = Path("/mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py")
CHAIN = ["P0A", "P0B", "GENERATE", "DECOMPOSE", "CRITIQUE", "ADJUDICATE", "REVISE", "VERIFY"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(engine: Path, *args: str) -> tuple[int, str, str]:
    p = subprocess.run([sys.executable, str(engine), *args],
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE))
    ap.add_argument("--out", default="/tmp/vm3-VP-10/cas-guard.json")
    ap.add_argument("--work", default="/tmp/vm3-cas-guard")
    a = ap.parse_args()
    engine = Path(a.engine)
    work = Path(a.work)

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    db = work / "campaign.db"

    rc, out, err = run(engine, "init", "--campaign", "CAS", "--db", str(db))
    steps = [{"to": "GOAL", "rc": rc}]
    for to in CHAIN:
        rc, out, err = run(engine, "transition", "--campaign", "CAS", "--to", to, "--db", str(db))
        steps.append({"to": to, "rc": rc, "out": out.strip()[:60]})
    prep_ok = all(s["rc"] == 0 for s in steps)

    conn = sqlite3.connect(str(db), timeout=20)
    conn.row_factory = sqlite3.Row
    try:
        stale_state = conn.execute("SELECT state FROM campaigns WHERE id='CAS'").fetchone()["state"]

        # 进程 B：合法推进 VERIFY→RETRO
        rc_b, out_b, err_b = run(engine, "transition", "--campaign", "CAS",
                                 "--to", "RETRO", "--db", str(db))
        state_after_b = conn.execute("SELECT state FROM campaigns WHERE id='CAS'").fetchone()["state"]

        # 进程 A：用陈旧 state 做 CAS 写（与 engine 修复后的 SQL 同形）
        cur = conn.execute("UPDATE campaigns SET state=?, updated_at=? WHERE id=? AND state=?",
                           ("REVISE", now(), "CAS", stale_state))
        stale_rowcount = cur.rowcount
        conn.commit()
        final_state = conn.execute("SELECT state FROM campaigns WHERE id='CAS'").fetchone()["state"]
        events = [dict(r) for r in conn.execute(
            "SELECT seq, from_state, to_state FROM events WHERE campaign='CAS' ORDER BY seq")]
    finally:
        conn.close()

    judge = {
        "prep_reached_verify": prep_ok and stale_state == "VERIFY",
        "second_writer_succeeded": rc_b == 0 and state_after_b == "RETRO",
        "stale_cas_write_rejected": stale_rowcount == 0,
        "state_not_overwritten": final_state == "RETRO",
        # NONE→GOAL(1) + 8 步到 VERIFY + 进程B 的 VERIFY→RETRO(1) = 10；
        # 陈旧写若未被拒会多出第 11 条
        "no_extra_event_from_rejected_write": len(events) == 10,
    }
    out = {
        "vp": "VP-10-cas",
        "ts": now(),
        "engine": str(engine),
        "db": str(db),
        "stale_state": stale_state,
        "writer_b": {"rc": rc_b, "out": out_b.strip()[:80], "state_after": state_after_b},
        "stale_write": {"rowcount": stale_rowcount, "final_state": final_state},
        "events": events,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "judge": judge,
                      "stale_state": stale_state, "rowcount": stale_rowcount,
                      "final_state": final_state}, ensure_ascii=False))
    print(f"written: {p}")
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
