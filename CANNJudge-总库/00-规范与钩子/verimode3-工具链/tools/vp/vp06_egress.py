#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp06_egress.py — VP-06 出口并发不触发风控（40 并发，跨 3 个本机出口）

判据（registry VP-06）：
  40 次并发短请求（跨 3 个出口）：
    403/地区错误 == 0
    5xx 率 < 2%
  任一出口错误率 > 5% → 该出口从池中摘除

出口 = 三个 base_url（7789 / 8080 / 7790）；出口切换由桥自身决定，
本脚本只统计 HTTP 码分布。不访问任何外部域名。

用法：
  python3 tools/vp/vp06_egress.py --total 40 --concurrency 40 --out /tmp/vm3-VP-06/egress.json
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

EGRESS = {
    "7789": ["kimi", "dsv4pro", "qwen", "gpt-luna"],
    "8080": ["gw-dsv4pro", "glm", "gw-kimi"],
    "7790": ["gemini"],
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=40)
    ap.add_argument("--wait", type=int, default=900)
    ap.add_argument("--out", default="/tmp/vm3-VP-06/egress.json")
    a = ap.parse_args()

    cfg = lease.load_channels()
    by_name = {c["name"]: c for c in cfg["channels"]}
    # 只打存在的通道；出口 → 通道列表
    plan = []
    for egress, names in EGRESS.items():
        have = [n for n in names if n in by_name]
        if have:
            plan.append((egress, have))
    if not plan:
        print("[vp06] 没有任何可用出口通道", file=sys.stderr)
        return 2

    flat = [(e, ch) for e, chans in plan for ch in chans]
    eg_keys = [e for e, _ in plan]
    recs: list = []
    lock = threading.Lock()
    sem = threading.Semaphore(a.concurrency)
    t0 = time.time()

    def pick(i: int) -> tuple:
        """先按出口轮转（保证三个出口都被压到），再在出口内轮转通道。"""
        e = eg_keys[i % len(eg_keys)]
        chans = dict(plan)[e]
        return e, chans[(i // len(eg_keys)) % len(chans)]

    def one(i: int) -> None:
        egress, chname = pick(i)
        timing: dict = {}
        ok, txt, code = lease.chat(by_name[chname], f"只回一个数字：{i}+1",
                                   max_tokens=32, tag=f"vp06-{i}",
                                   wait_sec=a.wait, timing=timing)
        rec = {"i": i, "egress": egress, "channel": chname, "ok": bool(ok),
               "code": code, "wait_s": timing.get("wait_s"),
               "err": "" if ok else str(txt)[:120]}
        with lock:
            recs.append(rec)

    def bounded(i: int) -> None:
        with sem:
            one(i)

    ths = [threading.Thread(target=bounded, args=(i,)) for i in range(a.total)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = round(time.time() - t0, 2)

    per: dict = {}
    for r in recs:
        d = per.setdefault(r["egress"], {"n": 0, "codes": {}, "ok": 0})
        d["n"] += 1
        d["ok"] += 1 if r["ok"] else 0
        d["codes"][str(r["code"])] = d["codes"].get(str(r["code"]), 0) + 1
    for e, d in per.items():
        n = max(1, d["n"])
        d["err_rate"] = round((d["n"] - d["ok"]) / n, 4)
        d["5xx"] = sum(v for k, v in d["codes"].items() if k.startswith("5"))
        d["403"] = d["codes"].get("403", 0)
        d["5xx_rate"] = round(d["5xx"] / n, 4)
        d["drop"] = d["err_rate"] > 0.05

    total_5xx = sum(1 for r in recs if str(r["code"]).startswith("5"))
    total_403 = sum(1 for r in recs if str(r["code"]) == "403")
    n = max(1, len(recs))
    judge = {
        "no_403": total_403 == 0,
        "5xx_rate_lt_2pct": (total_5xx / n) < 0.02,
        "all_egress_ok": all(not d["drop"] for d in per.values()),
    }
    out = {"ts": now(), "total": a.total, "concurrency": a.concurrency,
           "wall_s": wall, "ok": sum(1 for r in recs if r["ok"]),
           "fail": sum(1 for r in recs if not r["ok"]),
           "total_403": total_403, "total_5xx": total_5xx,
           "by_egress": per, "judge": judge,
           "drop_list": [e for e, d in per.items() if d["drop"]],
           "verdict": "PASS" if all(judge.values()) else "FAIL",
           "requests": sorted(recs, key=lambda r: r["i"])}
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "ok", "fail", "total_403",
                                          "total_5xx", "by_egress", "judge",
                                          "drop_list", "verdict")}, ensure_ascii=False))
    print(f"written: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
