#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp01_single_channel.py — VP-01 单通道并发上限（受控提 cap 实验）

判据（registry VP-01）：
  每档发 20 次短请求（max_tokens=64）：
    成功率 >= 95% 且 p95 延迟 < 30s  → PASS
  任一档 429 率 > 5%                → FAIL（该通道 max_inflight 锁死为 1）

做法：
  对目标通道所属 same_source_group 临时把 group_caps 改成 2 / 4，
  用**独立进程**并发发 per_level 个请求（真租约），统计成功率/429/p95，
  无论成败 finally 回滚并用逐键比对核验 rollback_ok。

延迟口径：
  p95 用 `timing.dur_s`（单请求自身耗时，不含排队）；`timing.wait_s` 单独记录——
  VP-03 教训：把排队时间算进延迟会把"cap 串行"误判成"上游慢"。

用法：
  python3 tools/vp/vp01_single_channel.py --channel gemini --levels 2,4 --per-level 20 \
    --out /tmp/vm3-VP-01/probe.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YAML = ROOT / "gate" / "channels.yaml"
LEASE = ROOT / "gate" / "lease.py"
sys.path.insert(0, str(ROOT / "gate"))
import lease  # noqa: E402

PROMPT = "只回一个数字：1+1=?"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pct(vals: list, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = max(0, min(len(s) - 1, int(len(s) * q + 0.9999) - 1))
    return round(s[i], 3)


def read_cap() -> dict:
    cfg = lease.load_channels()
    return {g: int(v) for g, v in cfg["groups"].items()}


def write_cap(group: str, cap: int) -> None:
    text = YAML.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    in_caps, hit = False, False
    for i, ln in enumerate(lines):
        if ln.strip().startswith("group_caps:"):
            in_caps = True
            continue
        if in_caps:
            if ln.startswith(" ") or ln.startswith("\t"):
                key = ln.strip().split(":", 1)[0]
                if key == group:
                    indent = ln[: len(ln) - len(ln.lstrip())]
                    lines[i] = f"{indent}{group}: {cap}\n"
                    hit = True
                    break
            elif ln.strip():
                break
    if not hit:
        raise SystemExit(f"[vp01] group_caps 里没有 {group}，拒绝瞎改")
    YAML.write_text("".join(lines), encoding="utf-8")


def one_call(channel: str, max_tokens: int, wait: int) -> dict:
    cmd = [sys.executable, str(LEASE), "chat", "--channel", channel,
           "--prompt", PROMPT, "--max-tokens", str(max_tokens), "--json",
           "--wait", str(wait), "--tag", "vp01"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=wait + 60)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = -99, "", "timeout"
    rec = {"rc": rc, "wall_s": round(time.time() - t0, 2)}
    try:
        j = json.loads(out.strip().splitlines()[-1])
        t = j.get("timing") or {}
        rec.update({"ok": bool(j.get("ok")), "code": j.get("code"),
                    "text": str(j.get("text"))[:80],
                    "dur_s": t.get("dur_s"), "wait_s": t.get("wait_s"),
                    "retries_empty": t.get("retries_empty"),
                    "retries_plain": t.get("retries_plain")})
    except Exception:  # noqa: BLE001
        rec.update({"ok": False, "code": None, "stderr": (err or "")[-160:]})
    return rec


def run_level(channel: str, level: int, per_level: int, max_tokens: int, wait: int) -> dict:
    with ThreadPoolExecutor(max_workers=per_level) as ex:
        recs = list(ex.map(lambda _: one_call(channel, max_tokens, wait), range(per_level)))
    ok_n = sum(1 for r in recs if r.get("ok"))
    e429 = sum(1 for r in recs if r.get("code") == 429)
    empty = sum(1 for r in recs if r.get("code") == 200 and "empty content" in str(r.get("text")))
    durs = [r["dur_s"] for r in recs if isinstance(r.get("dur_s"), (int, float))]
    waits = [r["wait_s"] for r in recs if isinstance(r.get("wait_s"), (int, float))]
    return {
        "concurrency_cap": level,
        "requests": len(recs),
        "ok": ok_n,
        "success_rate": round(ok_n / max(1, len(recs)), 4),
        "e429": e429,
        "e429_rate": round(e429 / max(1, len(recs)), 4),
        "empty_content": empty,
        "p95_dur_s": pct(durs, 0.95),
        "max_dur_s": round(max(durs), 3) if durs else None,
        "p95_wait_s": pct(waits, 0.95),
        "retries_empty_total": sum(int(r.get("retries_empty") or 0) for r in recs),
        "records": recs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="gemini")
    ap.add_argument("--levels", default="2,4")
    ap.add_argument("--per-level", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--wait", type=int, default=600)
    ap.add_argument("--out", default="/tmp/vm3-VP-01/probe.json")
    a = ap.parse_args()

    cfg = lease.load_channels()
    chan = next((c for c in cfg["channels"] if c["name"] == a.channel), None)
    if chan is None:
        print(f"[vp01] 没有通道 {a.channel}", file=sys.stderr)
        return 2
    group = chan.get("same_source_group") or chan["name"]
    caps_before = read_cap()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backup = out_path.parent / f"channels.yaml.bak-vp01-{int(time.time())}"
    shutil.copy2(YAML, backup)

    levels = [int(x) for x in a.levels.split(",") if x.strip()]
    result = {
        "vp": "VP-01",
        "ts": now(),
        "channel": a.channel,
        "group": group,
        "yaml": str(YAML),
        "backup": str(backup),
        "caps_before": caps_before,
        "per_level": a.per_level,
        "max_tokens": a.max_tokens,
        "empty_retries_cfg": chan.get("empty_retries"),
        "levels": [],
        "rollback_ok": False,
    }
    try:
        for lv in levels:
            write_cap(group, lv)
            cap_now = read_cap().get(group)
            lvl = run_level(a.channel, lv, a.per_level, a.max_tokens, a.wait)
            lvl["cap_effective"] = cap_now
            result["levels"].append(lvl)
            print(json.dumps({k: lvl[k] for k in ("concurrency_cap", "cap_effective", "ok",
                                                  "success_rate", "e429", "empty_content",
                                                  "p95_dur_s", "p95_wait_s")},
                             ensure_ascii=False), flush=True)
    finally:
        shutil.copy2(backup, YAML)
        caps_after = read_cap()
        result["caps_after"] = caps_after
        result["rollback_ok"] = (caps_after == caps_before)
        print(f"[vp01] rollback_ok={result['rollback_ok']} caps_after={caps_after}", flush=True)

    judge = {
        "success_rate_ge_95pct": all(l["success_rate"] >= 0.95 for l in result["levels"]),
        "p95_dur_lt_30s": all((l["p95_dur_s"] or 0) < 30 for l in result["levels"]),
        "e429_rate_le_5pct": all(l["e429_rate"] <= 0.05 for l in result["levels"]),
        "rollback_ok": result["rollback_ok"],
    }
    result["judge"] = judge
    result["verdict"] = "PASS" if all(judge.values()) else "FAIL"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"], "judge": judge}, ensure_ascii=False))
    print(f"written: {out_path}")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
