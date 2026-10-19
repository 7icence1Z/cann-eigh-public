#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lease 可靠性自测（scratch）：并发 release + 崩溃 pid 回收 + 残留统计。

用法：python3 /tmp/lease_selftest.py --db /tmp/lease_selftest.db --rounds 3
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, os, sqlite3, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gate"))
import lease  # noqa: E402


def _ch(threads: int, cap: int | None = None) -> dict:
    cfg = lease.load_channels()
    c = dict([x for x in cfg["channels"] if x["name"] == "kimi"][0])
    n = threads * 4 if cap is None else cap
    c["_group_cap"] = n                 # 默认放大：专测 release 可靠性
    c["max_inflight"] = n
    return c


def _child(db: str, threads: int, hold: float, tag: str) -> None:
    lease.LEASE_DB = Path(db)
    ch = _ch(threads)

    def one(i: int) -> None:
        lid = lease.acquire(ch, tag=f"{tag}-{i}", wait_sec=60)
        time.sleep(hold)
        lease.release(lid)

    ths = [threading.Thread(target=one, args=(i,)) for i in range(threads)]
    for t in ths: t.start()
    for t in ths: t.join()


def _crash_child(db: str) -> None:
    lease.LEASE_DB = Path(db)
    ch = _ch(1, cap=1)   # 组 cap=1：残留会直接卡住后续请求（真实故障形态）
    lid = lease.acquire(ch, tag="crash", wait_sec=10)
    print(f"CRASH_ACQUIRED {lid}", flush=True)
    os._exit(0)          # 故意不 release


def inflight(db: str) -> list:
    c = sqlite3.connect(db)
    try:
        return list(c.execute("SELECT id,channel,grp,pid,tag,? - ts FROM inflight",
                              (time.time(),)))
    finally:
        c.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/tmp/lease_selftest.db")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--crash-wait", type=int, default=3, help="崩溃后新 acquire 的等待上限")
    a = ap.parse_args()
    db = Path(a.db)
    if db.exists(): db.unlink()
    lease.LEASE_DB = db
    lease.db().close()                     # 建 schema
    out = {"db": str(db), "rounds": []}

    for r in range(a.rounds):
        ps = [mp.Process(target=_child, args=(str(db), a.threads, 0.02, f"r{r}"))
              for _ in range(a.procs)]
        [p.start() for p in ps]; [p.join() for p in ps]
        left = inflight(str(db))
        out["rounds"].append({"round": r, "inflight_left": len(left),
                              "left_sample": left[:3]})

    # 崩溃回收：子进程 acquire 后 _exit（不 release），新 acquire 应立即成功（修复后）
    p = mp.Process(target=_crash_child, args=(str(db),))
    p.start(); p.join()
    left = inflight(str(db))
    t0 = time.time()
    recovered = None
    try:
        ch = _ch(1, cap=1)  # 同组 cap=1，验证 pid 回收
        lid = lease.acquire(ch, tag="after-crash", wait_sec=a.crash_wait)
        recovered = round(time.time() - t0, 3)
        lease.release(lid)
    except TimeoutError:
        recovered = None
    out["crash"] = {"left_before": len(left), "left_sample": left[:3],
                    "recovered_s": recovered,
                    "timeout_wait": a.crash_wait,
                    "ok": recovered is not None and recovered < a.crash_wait}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    ok = all(x["inflight_left"] == 0 for x in out["rounds"]) and out["crash"]["ok"]
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
