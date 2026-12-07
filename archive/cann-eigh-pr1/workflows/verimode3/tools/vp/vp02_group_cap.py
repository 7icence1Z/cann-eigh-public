#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp02_group_cap.py — VP-02 受控提 cap 实验（备份 → 改 → 测 → 立即回滚 → 核验）

判据（registry VP-02）：
  同组并发必须为 1；抽样 3 组各发 2 并发验证不 429。

做法：
  对每个候选组：把 group_caps[g] 临时改成 2，起 2 个**独立进程**（跨进程才是真租约测试），
  各打组内一个通道，记录 HTTP 码/耗时/429；无论成败 finally 回滚并核验组 cap 复原。

用法：
  python3 tools/vp/vp02_group_cap.py --out /tmp/vm3-VP-02/group-cap.json
  python3 tools/vp/vp02_group_cap.py --groups bridge-7789,gw-8080-free --concurrency 2
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YAML = ROOT / "gate" / "channels.yaml"
LEASE = ROOT / "gate" / "lease.py"

sys.path.insert(0, str(ROOT / "gate"))
import lease  # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def group_members(cfg: dict) -> dict:
    out: dict = {}
    for c in cfg["channels"]:
        g = c.get("same_source_group") or c["name"]
        out.setdefault(g, []).append(c["name"])
    return out


def read_cap() -> dict:
    cfg = lease.load_channels()
    return {g: int(v) for g, v in cfg["groups"].items()}


def write_cap(group: str, cap: int) -> str:
    """把 yaml 里 group_caps[group] 改成 cap，返回原始文本（用于回滚）。"""
    text = YAML.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    in_caps = False
    hit = False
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
        raise SystemExit(f"[vp02] group_caps 里没有 {group}，拒绝瞎改")
    YAML.write_text("".join(lines), encoding="utf-8")
    return text


def one_call(channel: str, prompt: str, max_tokens: int = 32, timeout: int = 120) -> dict:
    """独立进程调 lease.py chat --json，返回解析后的记录。"""
    cmd = [sys.executable, str(LEASE), "chat", "--channel", channel,
           "--prompt", prompt, "--max-tokens", str(max_tokens), "--json",
           "--wait", str(timeout)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30)
    dur = round(time.time() - t0, 2)
    rec = {"channel": channel, "dur_s": dur, "rc": p.returncode}
    try:
        j = json.loads((p.stdout or "").strip().splitlines()[-1])
        rec.update({"ok": bool(j.get("ok")), "code": j.get("code"),
                    "text": str(j.get("text"))[:120]})
    except Exception:  # noqa: BLE001
        rec.update({"ok": False, "code": None,
                    "stderr": (p.stderr or "")[-200:]})
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="", help="逗号分隔组名；空=自动取组内成员>=2 的前 3 组")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--out", default="/tmp/vm3-VP-02/group-cap.json")
    ap.add_argument("--keep", action="store_true", help="不回滚（仅调试用，默认强制回滚）")
    a = ap.parse_args()

    cfg = lease.load_channels()
    members = group_members(cfg)
    caps_before = read_cap()
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    if not groups:
        # 判据要"抽样 3 组"：优先组内多通道的组，再补单通道组（单通道组用同一通道并发）
        cand = [(g, ms) for g, ms in members.items() if caps_before.get(g, 1) <= 1]
        cand.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        groups = [g for g, _ in cand[:3]]
    if not groups:
        print("[vp02] 没有可实验的组（需 cap<=1）", file=sys.stderr)
        return 2

    # 备份落输出目录（不污染 gate/，否则重跑会堆一堆 channels.yaml.bak-vp02-*）
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    backup = Path(a.out).parent / f"channels.yaml.bak-vp02-{int(time.time())}"
    shutil.copy2(YAML, backup)
    result = {"ts": now(), "yaml": str(YAML), "backup": str(backup),
              "caps_before": caps_before, "groups": groups,
              "concurrency": a.concurrency, "experiments": []}
    try:
        for g in groups:
            ms = members.get(g, [])
            if not ms:
                result["experiments"].append({"group": g, "skipped": "组内无通道"})
                continue
            orig = write_cap(g, a.concurrency)
            cap_now = read_cap().get(g)
            # 同组共享上游账号 ⇒ 真并发上限由组 cap 决定：
            #   组内多通道 → 各取一个；单通道组 → 同一通道重复（测 cap 本身）
            picks = [ms[i % len(ms)] for i in range(max(2, a.concurrency))]
            procs = [subprocess.Popen(
                [sys.executable, str(LEASE), "chat", "--channel", ch,
                 "--prompt", "1+1=?只回数字", "--max-tokens", "32", "--json",
                 "--wait", "120"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for ch in picks]
            recs = []
            for ch, p in zip(picks, procs):
                t0 = time.time()
                out, err = p.communicate(timeout=180)
                rec = {"channel": ch, "dur_s": round(time.time() - t0, 2),
                       "rc": p.returncode}
                try:
                    j = json.loads((out or "").strip().splitlines()[-1])
                    rec.update({"ok": bool(j.get("ok")), "code": j.get("code"),
                                "text": str(j.get("text"))[:120]})
                except Exception:  # noqa: BLE001
                    rec.update({"ok": False, "code": None, "stderr": (err or "")[-200:]})
                recs.append(rec)
            YAML.write_text(orig, encoding="utf-8")   # 立即回滚（每轮都回，避免中途崩留脏）
            caps_after = read_cap()
            result["experiments"].append({
                "group": g, "cap_applied": cap_now, "channels": picks,
                "requests": recs,
                "e429": sum(1 for r in recs if r.get("code") == 429),
                "ok": sum(1 for r in recs if r.get("ok")),
                "caps_after": {k: caps_after.get(k) for k in caps_after},
                "rolled_back": caps_after.get(g) == caps_before.get(g),
            })
    finally:
        if not a.keep:
            shutil.copy2(backup, YAML)
        caps_final = read_cap()
        result["caps_final"] = caps_final
        result["rollback_ok"] = all(caps_final.get(g) == caps_before.get(g) for g in groups)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("groups", "caps_before", "caps_final",
                                             "rollback_ok")}, ensure_ascii=False))
    for e in result["experiments"]:
        if "requests" in e:
            print(f"  {e['group']}: cap={e['cap_applied']} ok={e['ok']}/{len(e['requests'])} "
                  f"429={e['e429']} rollback={e['rolled_back']} "
                  f"codes={[r.get('code') for r in e['requests']]}")
    print(f"written: {out}")
    return 0 if result.get("rollback_ok") else 1


if __name__ == "__main__":
    sys.exit(main())
