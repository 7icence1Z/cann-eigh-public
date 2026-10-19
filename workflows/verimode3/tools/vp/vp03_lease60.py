#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp03_lease60.py — VP-03 中央租约有效性（60 个逻辑 agent）

判据（registry VP-03）：
  60 个 agent 并发请求（按 channels.yaml 分发）：
    429/503 次数 == 0
    队列等待 p95 < 300s
    全部请求最终成功（含重试）
  任一不满足 → FAIL

实现要点：
  - 每个 agent 一个线程，全部经 gate.lease.chat（跨线程共享 SQLite 租约）
  - 用 timing 回填"排队取租约"的秒数 ⇒ 这才是判据里的"队列等待"，不是总耗时
  - channels.yaml 无 weight 字段 ⇒ 等权轮转，结论里如实标注（不冒充加权分发）

用法：
  python3 tools/vp/vp03_lease60.py --total 60 --concurrency 60 --out /tmp/vm3-VP-03/loadtest-60.json
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gate"))
import lease  # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pct(vals: list, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = max(0, min(len(s) - 1, int(len(s) * q + 0.9999) - 1))
    return round(s[i], 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=60)
    ap.add_argument("--channels", default="", help="逗号分隔；空=全部 stability=stable")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--wait", type=int, default=900)
    ap.add_argument("--out", default="/tmp/vm3-VP-03/loadtest.json")
    a = ap.parse_args()

    cfg = lease.load_channels()
    names = [x.strip() for x in a.channels.split(",") if x.strip()]
    if names:
        pool = [c for c in cfg["channels"] if c["name"] in names]
    else:
        pool = [c for c in cfg["channels"] if c.get("stability") == "stable"]
    if not pool:
        print("[vp03] 通道池为空", file=sys.stderr)
        return 2

    recs: list = []
    lock = threading.Lock()
    sem = threading.Semaphore(a.concurrency)
    t_start = time.time()

    def one(i: int) -> None:
        ch = pool[i % len(pool)]
        timing: dict = {}
        t0 = time.time()
        ok, txt, code = lease.chat(ch, f"只回一个数字：{i}+1", max_tokens=a.max_tokens,
                                   tag=f"vp03-{i}", wait_sec=a.wait, timing=timing)
        rec = {"i": i, "channel": ch["name"], "ok": bool(ok), "code": code,
               "wait_s": timing.get("wait_s"), "dur_s": round(time.time() - t0, 3),
               "err": "" if ok else str(txt)[:120]}
        with lock:
            recs.append(rec)

    def bounded(i: int) -> None:
        with sem:
            one(i)

    ths = [threading.Thread(target=bounded, args=(i,)) for i in range(a.total)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = round(time.time() - t_start, 2)

    waits = [r["wait_s"] for r in recs if isinstance(r.get("wait_s"), (int, float))]
    durs = [r["dur_s"] for r in recs]
    ok_n = sum(1 for r in recs if r["ok"])
    e429 = sum(1 for r in recs if r["code"] == 429)
    e503 = sum(1 for r in recs if r["code"] == 503)
    by_chan: dict = {}
    for r in recs:
        c = by_chan.setdefault(r["channel"], {"n": 0, "ok": 0, "codes": {}})
        c["n"] += 1
        c["ok"] += 1 if r["ok"] else 0
        c["codes"][str(r["code"])] = c["codes"].get(str(r["code"]), 0) + 1

    out = {
        "ts": now(), "total": a.total, "concurrency": a.concurrency,
        "channels": [c["name"] for c in pool],
        "dispatch": "等权轮转（channels.yaml 无 weight 字段，未做加权分发）",
        "ok": ok_n, "fail": len(recs) - ok_n, "e429": e429, "e503": e503,
        "wait_p95_s": pct(waits, 0.95), "wait_max_s": max(waits) if waits else 0,
        "dur_p95_s": pct(durs, 0.95), "dur_max_s": max(durs) if durs else 0,
        "wall_s": wall, "by_channel": by_chan,
        "failures": [r for r in recs if not r["ok"]][:10],
        "judge": {
            "e429_e503_zero": e429 == 0 and e503 == 0,
            "wait_p95_lt_300": pct(waits, 0.95) < 300,
            "all_ok": ok_n == len(recs),
        },
        "requests": sorted(recs, key=lambda r: r["i"]),
    }
    out["verdict"] = ("PASS" if all(out["judge"].values()) else "FAIL")
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "ok", "fail", "e429", "e503",
                                          "wait_p95_s", "dur_p95_s", "wall_s",
                                          "judge", "verdict")}, ensure_ascii=False))
    print(f"written: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
