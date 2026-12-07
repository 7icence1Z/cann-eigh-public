#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp07_campaign_isolation.py — VP-07 engine 多 campaign 隔离

判据（registry VP-07）：
  6 库各跑 init→transition→status：
    每库 journal 只含本 campaign 记录（跨库记录数 == 0）
    status 的 state 与各库自身迁移序列一致
  加强项（同一 db 内 6 campaign 并行）：跨 campaign 记录数同样 == 0。

用法：
  python3 tools/vp/vp07_campaign_isolation.py --out /tmp/vm3-VP-07/journal-check.json

说明：
  - engine 只读使用 `/mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py`；
    所有 db 与日志落 `/tmp/vm3-VP-07/`。
  - 迁移链取 GOAL→P0A→P0B→GENERATE→DECOMPOSE→CRITIQUE（不含 ADJUDICATE 之后，
    避免 REVISE→VERIFY 内环 ≤3 的限制干扰隔离判定）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/tmp/vm3-VP-07")
ENGINE = Path("/mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py")
CHAIN = ["P0A", "P0B", "GENERATE", "DECOMPOSE", "CRITIQUE"]
N = 6


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(args: list, timeout: int = 60) -> tuple[int, str, str]:
    p = subprocess.run([sys.executable, str(ENGINE), *args],
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def journal(db: Path, campaign: str) -> list:
    """CLI journal（按 campaign 过滤，供回放可用性验证）。"""
    rc, out, err = run(["journal", "--campaign", campaign, "--db", str(db)])
    rows = []
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    if rc != 0:
        raise RuntimeError(f"journal 失败 db={db} campaign={campaign}: {err[:200]}")
    return rows


def events_raw(db: Path) -> list:
    """直接读 events 表（含 campaign 列）——CLI journal 会按 campaign 过滤，
    无法验证“库里是否混入别的 campaign”，故隔离判定必须走原始行。"""
    import sqlite3
    conn = sqlite3.connect(str(db), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT campaign, seq, event_type, from_state, to_state FROM events "
            "ORDER BY campaign, seq").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def chain_one(db: Path, campaign: str) -> dict:
    """init + 顺序迁移 CHAIN，返回每步退出码。"""
    WORK.mkdir(parents=True, exist_ok=True)
    rc, out, err = run(["init", "--campaign", campaign, "--db", str(db)])
    steps = [{"to": "GOAL", "rc": rc, "out": out.strip()[:80], "err": err.strip()[:120]}]
    for to in CHAIN:
        rc, out, err = run(["transition", "--campaign", campaign, "--to", to, "--db", str(db)])
        steps.append({"to": to, "rc": rc, "out": out.strip()[:80], "err": err.strip()[:120]})
    return {"campaign": campaign, "db": str(db), "steps": steps}


def status_state(db: Path, campaign: str) -> str:
    rc, out, err = run(["status", "--campaign", campaign, "--db", str(db)])
    if rc != 0:
        return f"<ERR:{err.strip()[:80]}>"
    try:
        return json.loads(out).get("state", "<missing>")
    except json.JSONDecodeError:
        return "<BAD_JSON>"


def check_db(db: Path, own: str, all_campaigns: list) -> dict:
    replay = journal(db, own)
    raw = events_raw(db)
    seen = {r.get("campaign") for r in raw}
    cross = [r for r in raw if r.get("campaign") != own]
    other_in_db = sorted(x for x in seen if x is not None and x != own)
    mine = [r for r in raw if r.get("campaign") == own]
    seqs = [r.get("seq") for r in mine]
    seq_ok = seqs == list(range(1, len(seqs) + 1))
    transitions = [(r.get("from_state"), r.get("to_state")) for r in mine]
    expected = [("NONE", "GOAL")] + [(a, b) for a, b in zip(["GOAL"] + CHAIN[:-1], CHAIN)]
    chain_ok = transitions == expected
    last_to = mine[-1].get("to_state") if mine else None
    st = status_state(db, own)
    return {
        "db": str(db),
        "raw_rows": len(raw),
        "own_rows": len(mine),
        "replay_rows": len(replay),
        "campaigns_in_events": sorted(x for x in seen if x is not None),
        "cross_records": len(cross),
        "other_campaigns_present": other_in_db,
        "seq_continuous": seq_ok,
        "transitions": transitions,
        "chain_sequence_ok": chain_ok,
        "last_to_state": last_to,
        "state": st,
        "state_matches_chain": st == CHAIN[-1],
        "chain_tail_matches": last_to == CHAIN[-1],
        "replay_matches_own": len(replay) == len(mine),
    }


def phase_isolated_dbs() -> dict:
    base = WORK / "isolated"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    jobs = [(base / f"c{i}" / "campaign.db", f"VP07-c{i}") for i in range(N)]
    for db, _ in jobs:
        db.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=N) as ex:
        results = list(ex.map(lambda j: chain_one(j[0], j[1]), jobs))
    checks = [check_db(db, camp, [c for _, c in jobs]) for db, camp in jobs]
    return {
        "kind": "isolated_dbs",
        "runs": results,
        "checks": checks,
        "all_steps_ok": all(s["rc"] == 0 for r in results for s in r["steps"]),
        "cross_records": sum(c["cross_records"] for c in checks),
        "state_mismatch": sum(0 if c["state_matches_chain"] else 1 for c in checks),
        "seq_bad": sum(0 if c["seq_continuous"] else 1 for c in checks),
        "replay_bad": sum(0 if c["replay_matches_own"] else 1 for c in checks),
        "chain_bad": sum(0 if c["chain_sequence_ok"] else 1 for c in checks),
    }


def phase_shared_db() -> dict:
    base = WORK / "shared"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    db = base / "shared.db"
    jobs = [(db, f"VP07-s{i}") for i in range(N)]
    with ThreadPoolExecutor(max_workers=N) as ex:
        results = list(ex.map(lambda j: chain_one(j[0], j[1]), jobs))
    checks = [check_db(db, camp, [c for _, c in jobs]) for _, camp in jobs]
    return {
        "kind": "shared_db",
        "runs": results,
        "checks": checks,
        "all_steps_ok": all(s["rc"] == 0 for r in results for s in r["steps"]),
        "cross_records": sum(c["cross_records"] for c in checks),
        "state_mismatch": sum(0 if c["state_matches_chain"] else 1 for c in checks),
        "seq_bad": sum(0 if c["seq_continuous"] else 1 for c in checks),
        "replay_bad": sum(0 if c["replay_matches_own"] else 1 for c in checks),
        "chain_bad": sum(0 if c["chain_sequence_ok"] else 1 for c in checks),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "journal-check.json"))
    ap.add_argument("--keep", action="store_true", help="保留 /tmp/vm3-VP-07 产物")
    a = ap.parse_args()

    if not ENGINE.exists():
        print(f"engine 不存在: {ENGINE}", file=sys.stderr)
        return 2

    iso = phase_isolated_dbs()
    shared = phase_shared_db()

    judge = {
        "isolated_cross_records_zero": iso["cross_records"] == 0,
        "isolated_state_matches_chain": iso["state_mismatch"] == 0,
        "isolated_seq_continuous": iso["seq_bad"] == 0,
        "isolated_replay_matches": iso["replay_bad"] == 0,
        "isolated_chain_sequences_ok": iso["chain_bad"] == 0,
        # 共享 db 场景下别的 campaign 共存是预期，cross_records 只作信息，不作判据；
        # 真正的隔离判据是“每个 campaign 自己的迁移链完整且不被串写”。
        "shared_chain_sequences_ok": shared["chain_bad"] == 0,
        "shared_state_matches_chain": shared["state_mismatch"] == 0,
        "shared_seq_continuous": shared["seq_bad"] == 0,
        "shared_replay_matches": shared["replay_bad"] == 0,
        "all_steps_ok": iso["all_steps_ok"] and shared["all_steps_ok"],
    }
    out = {
        "vp": "VP-07",
        "ts": now(),
        "engine": str(ENGINE),
        "chain": CHAIN,
        "n": N,
        "isolated": iso,
        "shared": shared,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "judge": judge,
                      "isolated": {k: iso[k] for k in ("cross_records", "state_mismatch", "seq_bad", "replay_bad", "chain_bad")},
                      "shared": {k: shared[k] for k in ("cross_records", "state_mismatch", "seq_bad", "replay_bad", "chain_bad")}},
                     ensure_ascii=False))
    print(f"written: {p}")
    if not a.keep:
        pass  # db 产物保留在 /tmp 供复核，不自动删（可复现优先）
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
