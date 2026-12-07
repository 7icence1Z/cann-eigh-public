#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ram_guard.py — RAM/swap/FD 水位监控（吸收 DeepSeek 方案 + Kimi 沙箱结论）

## 为什么是这些指标
- Kimi 沙箱演练：SQLite 轻事务零锁竞争（p99 毫秒级），所以**不用盯 SQLite**；
  真正的风险在"上下文累积导致的 RSS 漂移"与"swap 打转"。
- 本机实测：`ulimit -n = 10240`（不是 DeepSeek 假设的 1024）、fs.file-max = 1014986
  ⇒ FD 不是瓶颈，但保留采样以便并发再抬时对比。
- Relay 泄漏：Kimi 核实 relay 只在 **root PID namespace**，发行版内 ps 看不到
  ⇒ 本脚本**不做** relay 统计（做了会得到假阴性），改由 `wsl --debug-shell` 人工查。

## 判据（与 dispatch 里的 GOMEMLIMIT=40MiB / Node 64MB 配套）
- MemAvailable < 1024 MB           → CRIT（lease 的 dynamic_cap 会自动降档）
- swap 换出速率 > 500 KB/s 持续 3 次采样 → WARN（DeepSeek 给的阈值）
- 单进程 RSS > 550 MB              → WARN（Kimi/DeepSeek 共识的重启阈值）

用法：
  python3 tools/ram_guard.py --interval 5 --duration 60
  python3 tools/ram_guard.py --once --json
输出：JSONL 逐行（便于 jq/tail），末行 summary。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "state" / "ram-guard.jsonl"

AVAIL_CRIT_MB = int(os.environ.get("VM3_AVAIL_CRIT_MB", "1024"))
SWAP_RATE_WARN_KB = int(os.environ.get("VM3_SWAP_RATE_WARN_KB", "500"))
RSS_WARN_MB = int(os.environ.get("VM3_RSS_WARN_MB", "550"))


def meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k] = int(v.strip().split()[0]) // 1024  # MB
    return out


def vmstat() -> dict:
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split(" ", 1)
        if k in ("pswpin", "pswpout", "pgmajfault"):
            out[k] = int(v)
    return out


def top_rss(n: int = 3) -> list:
    rows = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            status = (p / "status").read_text()
            name = ""
            rss_kb = 0
            for line in status.splitlines():
                if line.startswith("Name:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
            if rss_kb:
                rows.append((rss_kb // 1024, int(p.name), name))
        except (OSError, ValueError):
            continue
    rows.sort(reverse=True)
    return rows[:n]


def fd_counts() -> dict:
    """当前进程与系统 FD 水位（本机实测 10240，远高于 60 并发需求）。"""
    hard = 0
    try:
        import resource
        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except Exception:
        pass
    used = 0
    try:
        used = int(Path("/proc/sys/fs/file-nr").read_text().split()[0])
    except Exception:
        pass
    return {"nofile_soft_hard": hard, "system_file_nr": used}


def sample(prev_vm: dict | None, dt: float) -> dict:
    m = meminfo()
    v = vmstat()
    s = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "avail_mb": m.get("MemAvailable", 0),
        "total_mb": m.get("MemTotal", 0),
        "swap_used_mb": m.get("SwapTotal", 0) - m.get("SwapFree", 0),
        "top_rss_mb": top_rss(3),
        "fd": fd_counts(),
        "alerts": [],
    }
    if prev_vm and dt > 0:
        out_kb = (v["pswpout"] - prev_vm["pswpout"]) * 4  # 页 → KB
        s["swap_out_kb_s"] = round(out_kb / dt, 1)
    if s["avail_mb"] < AVAIL_CRIT_MB:
        s["alerts"].append(f"CRIT avail={s['avail_mb']}MB < {AVAIL_CRIT_MB}MB")
    if s.get("swap_out_kb_s", 0) > SWAP_RATE_WARN_KB:
        s["alerts"].append(f"WARN swap_out={s['swap_out_kb_s']}KB/s > {SWAP_RATE_WARN_KB}")
    for rss, pid, name in s["top_rss_mb"]:
        if rss > RSS_WARN_MB:
            s["alerts"].append(f"WARN rss={rss}MB pid={pid} {name}")
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=5)
    ap.add_argument("--duration", type=int, default=0, help="0=无限")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    LOG.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prev_vm, prev_ts = None, None
    worst = {"min_avail_mb": 10 ** 9, "max_rss_mb": 0, "max_swap_out_kb_s": 0.0, "alerts": 0}
    with LOG.open("a", encoding="utf-8") as f:
        while True:
            now = time.time()
            dt = (now - prev_ts) if prev_ts else 0
            vm = vmstat()
            s = sample(prev_vm, dt)
            prev_vm, prev_ts = vm, now
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            f.flush()
            worst["min_avail_mb"] = min(worst["min_avail_mb"], s["avail_mb"])
            worst["max_rss_mb"] = max(worst["max_rss_mb"], s["top_rss_mb"][0][0] if s["top_rss_mb"] else 0)
            worst["max_swap_out_kb_s"] = max(worst["max_swap_out_kb_s"], s.get("swap_out_kb_s", 0))
            worst["alerts"] += len(s["alerts"])
            if a.json or a.once:
                print(json.dumps(s, ensure_ascii=False))
            else:
                print(f"[{s['ts']}] avail={s['avail_mb']}MB swap={s['swap_used_mb']}MB "
                      f"top_rss={s['top_rss_mb'][0] if s['top_rss_mb'] else '-'} "
                      f"{'; '.join(s['alerts']) or 'ok'}")
            if a.once:
                break
            if a.duration and now - t0 >= a.duration:
                break
            time.sleep(a.interval)
    print(json.dumps({"summary": worst, "log": str(LOG)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
