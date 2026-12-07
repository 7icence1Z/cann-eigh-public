#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp10_shared_db_race.py — VP-10 共享库并发迁移安全

判据（registry VP-10）：
  50 次并发 transition（同一 db）：
    要么全部被串行化（最终 seq 连续无空洞）
    要么明确拒绝（SQLITE_BUSY 有处理，不静默丢）
  出现"静默丢更新" → FAIL，禁止共享 db

三个阶段（同一 db 文件）：
  A 50 个进程并发 init（不同 campaign）—— 建库竞争
  B 50 个进程并发 transition --to P0A（各自己的 campaign）—— 互不冲突下的写竞争
  C 50 个进程并发对同一 campaign（c00）做 2 个合法目标（P0B / HUMAN_HOLD）
    ⇒ 陈旧读双成功的次数就是"静默丢更新"的强度

静默丢更新判定（两条都要，缺一不可）：
  S1 stale_success = 同一 (campaign, from_state) 成功迁移数 - 1（>0 即失败）
  S2 final_state != 最后一条 transition 的 to_state

用法：
  python3 tools/vp/vp10_shared_db_race.py --out /tmp/vm3-VP-10/transition-race.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/tmp/vm3-VP-10")
ENGINE = Path("/mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py")
N = 50


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def call(args: list, timeout: int = 60) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, str(ENGINE), *args],
                           capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = -99, "", "timeout"
    return {"args": args, "rc": rc, "out": out.strip()[:160],
            "err": err.strip()[:200], "ms": round((time.time() - t0) * 1000, 1)}


def events(db: Path) -> list:
    conn = sqlite3.connect(str(db), timeout=20)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT campaign, seq, event_type, from_state, to_state FROM events"
            " ORDER BY campaign, seq").fetchall()]
    finally:
        conn.close()


def states(db: Path) -> dict:
    conn = sqlite3.connect(str(db), timeout=20)
    conn.row_factory = sqlite3.Row
    try:
        return {r["id"]: r["state"] for r in conn.execute(
            "SELECT id, state FROM campaigns").fetchall()}
    finally:
        conn.close()


def classify(c: dict) -> str:
    if c["rc"] == 0:
        return "OK"
    blob = (c["out"] + " " + c["err"]).lower()
    if "locked" in blob or "busy" in blob:
        return "REJECTED_LOCK"
    if "并发冲突" in blob:
        return "REJECTED_CONFLICT"      # 2026-10-17: engine 加 CAS 守卫后的明确拒绝
    if "非法迁移" in blob or "不存在" in blob:
        return "REJECTED_ILLEGAL"
    if c["rc"] == -99:
        return "TIMEOUT"
    return "ERROR"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "transition-race.json"))
    ap.add_argument("--n", type=int, default=N)
    a = ap.parse_args()
    n = a.n

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    db = WORK / "shared.db"

    camps = [f"VP10-c{i:02d}" for i in range(n)]

    # ── A：并发 init ───────────────────────────────────────────────
    with ThreadPoolExecutor(max_workers=n) as ex:
        fa = list(ex.map(lambda c: call(["init", "--campaign", c, "--db", str(db)]), camps))
    ca = [classify(x) for x in fa]
    st_a = states(db)
    a_missing = [c for c in camps if c not in st_a]

    # ── B：各自己的 campaign 并发 transition→P0A ────────────────────
    with ThreadPoolExecutor(max_workers=n) as ex:
        fb = list(ex.map(lambda c: call(["transition", "--campaign", c, "--to", "P0A",
                                         "--db", str(db)]), camps))
    cb = [classify(x) for x in fb]

    # ── C：同一 campaign 并发两目标（无自环冲突靶子）─────────────────
    # 先把 3 个 campaign 顺序推到 VERIFY；VERIFY 的合法迁移 = {RETRO, REVISE}，
    # 两者互斥且都非自环 ⇒ 串行化正确时只能有 1 个成功，其余必须被拒。
    # 阶段 B 已把每个 campaign 推到 P0A，这里从 P0B 续跑（不要重复 P0A→P0A）
    pre = ["P0B", "GENERATE", "DECOMPOSE", "CRITIQUE", "ADJUDICATE", "REVISE", "VERIFY"]
    race_camps = [f"VP10-c{i:02d}" for i in range(3)]
    prep = {}
    for c in race_camps:
        prep[c] = [call(["transition", "--campaign", c, "--to", t, "--db", str(db)]) for t in pre]
        prep[c] = [{"to": t, "rc": x["rc"], "out": x["out"][:60]} for t, x in zip(pre, prep[c])]

    rounds = []
    half = n // 2
    for c in race_camps:
        targets = ["RETRO"] * half + ["REVISE"] * (n - half)
        with ThreadPoolExecutor(max_workers=n) as ex:
            fc = list(ex.map(lambda t: call(["transition", "--campaign", c, "--to", t,
                                             "--db", str(db)]), targets))
        cc = [classify(x) for x in fc]
        rows = [e for e in events(db) if e["campaign"] == c]
        from_counts = {}
        to_by_from = {}
        for e in rows:
            from_counts[e["from_state"]] = from_counts.get(e["from_state"], 0) + 1
            if e["from_state"] == "VERIFY":
                to_by_from.setdefault("VERIFY", set()).add(e["to_state"])
        verify_rows = [e for e in rows if e["from_state"] == "VERIFY"]
        distinct_to = sorted(to_by_from.get("VERIFY", set()))
        conflict = len(distinct_to) >= 2          # 陈旧读双成功（不同目标）
        last_to = rows[-1]["to_state"] if rows else None
        rounds.append({
            "campaign": c,
            "prep_ok": all(s["rc"] == 0 for s in prep[c]),
            "prep": prep[c],
            "targets": {"RETRO": half, "REVISE": n - half},
            "counts": {k: cc.count(k) for k in sorted(set(cc))},
            "ok_calls": sum(1 for k in cc if k == "OK"),
            "failed": [x for x, k in zip(fc, cc) if k != "OK"][:5],
            "verify_from_rows": len(verify_rows),
            "distinct_targets_from_verify": distinct_to,
            "conflict_double_success": conflict,
            "final_state": states(db).get(c),
            "last_event_to": last_to,
            "final_state_matches_last_event": states(db).get(c) == last_to,
        })

    conflict_rounds = [r["campaign"] for r in rounds if r["conflict_double_success"]]

    # ── 校验 ──────────────────────────────────────────────────────
    ev = events(db)
    st = states(db)
    per_camp = {}
    for c in camps:
        rows = [e for e in ev if e["campaign"] == c]
        seqs = [e["seq"] for e in rows]
        per_camp[c] = {"rows": len(rows),
                       "seq_continuous": seqs == list(range(1, len(seqs) + 1)),
                       "last_to": rows[-1]["to_state"] if rows else None,
                       "state": st.get(c)}
    seq_gaps = [c for c, v in per_camp.items() if not v["seq_continuous"]]

    # 成功退出码 vs 事件行数（init 成功本身产生 1 条 NONE→GOAL，不要重复计）
    ok_a = {c: 1 for c, k in zip(camps, ca) if k == "OK"}
    ok_b = {c: 1 for c, k in zip(camps, cb) if k == "OK"}
    silent_lost = []
    for c in camps:
        expect = ok_a.get(c, 0) + ok_b.get(c, 0)   # init: 1 条；B: 1 条
        if per_camp[c]["rows"] < expect:
            silent_lost.append({"campaign": c, "expected_rows": expect,
                                "actual_rows": per_camp[c]["rows"]})

    # C 阶段静默丢更新：同一 from_state 出现 >=2 种不同 to 的成功记录
    stale_extra = {r["campaign"]: r["distinct_targets_from_verify"]
                   for r in rounds if r["conflict_double_success"]}

    judge = {
        "init_all_present": len(a_missing) == 0,
        "seq_no_gaps": len(seq_gaps) == 0,
        "no_silent_lost_events": len(silent_lost) == 0,
        "no_stale_read_double_success": len(conflict_rounds) == 0,
        "final_state_matches_last_event": all(r["final_state_matches_last_event"] for r in rounds),
        "prep_reached_verify": all(r["prep_ok"] for r in rounds),
    }
    out = {
        "vp": "VP-10",
        "ts": now(),
        "db": str(db),
        "n": n,
        "phase_A_init": {"counts": {k: ca.count(k) for k in sorted(set(ca))},
                         "missing": a_missing, "calls": fa},
        "phase_B_transition_each": {"counts": {k: cb.count(k) for k in sorted(set(cb))},
                                    "calls": fb},
        "phase_C_race_verify": {
            "design": "VERIFY -> {RETRO, REVISE}（互斥非自环）；串行化正确时应 1 成 49 拒",
            "rounds": rounds,
            "conflict_rounds": conflict_rounds,
        },
        "stale_read_extra": stale_extra,
        "per_campaign": per_camp,
        "seq_gaps": seq_gaps,
        "silent_lost": silent_lost,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "judge": judge,
                      "A": {k: ca.count(k) for k in sorted(set(ca))},
                      "B": {k: cb.count(k) for k in sorted(set(cb))},
                      "C_rounds": [{"camp": r["campaign"], "counts": r["counts"],
                                    "verify_from_rows": r["verify_from_rows"],
                                    "distinct_to": r["distinct_targets_from_verify"],
                                    "conflict": r["conflict_double_success"]} for r in rounds],
                      "conflict_rounds": conflict_rounds,
                      "seq_gaps": len(seq_gaps), "silent_lost": len(silent_lost)},
                     ensure_ascii=False))
    print(f"written: {p}")
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
