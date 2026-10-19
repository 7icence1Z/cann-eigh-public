#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp04_mem66.py — VP-04 目标场景：6 个 critic_pool 进程并存 + 全量资源采样

判据（registry VP-04）：
  峰值 RSS < 7GB；无 OOM kill（dmesg 无 oom）；swap 使用 < 1GB

目标场景（W1-summary 的待补项）：
  外部：本波 5~6 个 reasonix 实例（由 orchestrator 派发，脚本侧只观测数量）
  内部：本脚本起 6 个独立 critic_pool run 进程，每个 6 任务（共 36 请求），
        全部 --via-lease ⇒ 36 个并发请求受中央租约（全局 20 在途）约束。

用法：
  python3 tools/vp/vp04_mem66.py --out /tmp/vm3-VP-04/mem66.json --dur 180
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRITIC = Path("/mnt/c/Users/汪子恒/reasonix-scripts/mode3/tools/critic_pool.py")
WORK = Path("/tmp/vm3-VP-04")
CHANNELS = ["ds-k1", "ds-k2", "ds-k3", "ds-k4", "ds-k5", "kimi"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def meminfo() -> dict:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.strip().split()[0]) // 1024  # MB
    return d


def oom_kill() -> int:
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    except Exception:
        pass
    return -1


class Prog:
    """按 args 子串统计进程数与 RSS。

    sessions=True 时只统计"reasonix run"会话本体（args 以 `reasonix run` 开头），
    不再把 MCP 子进程/包装 shell 算成会话（首版把 19 个进程当会话数，被 VP-04 实例
    正确质疑为口径错误）。
    """

    def __init__(self, restr: str, sessions: bool = False):
        self.re = restr
        self.sessions = sessions

    def total(self) -> tuple:
        """返回 (进程数, RSS 合计 MB)。"""
        p = subprocess.run(["ps", "-eo", "rss=,args="], capture_output=True, text=True)
        n, rss = 0, 0
        for ln in (p.stdout or "").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) < 2:
                continue
            args = parts[1].strip()
            hit = args.startswith(self.re) if self.sessions else (self.re in args)
            if hit:
                n += 1
                try:
                    rss += int(parts[0])
                except ValueError:
                    pass
        return n, rss // 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--tasks-per-proc", type=int, default=6)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--dur", type=int, default=180)
    ap.add_argument("--out", default=str(WORK / "mem66.json"))
    a = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    subtasks = {"subtasks": [
        {"id": f"S{i+1}", "title": f"并发批评者压测子问题 {i+1}",
         "question": f"用一句话回答：{i+1} 的平方是多少？并给 1 条 P3 finding。",
         "target": f"S{i+1}", "acceptance": "JSON 合法", "priority": 1,
         "suggested_roles": ["correctness"]}
        for i in range(a.tasks_per_proc)]}
    (WORK / "subtasks.json").write_text(json.dumps(subtasks, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    (WORK / "goal.md").write_text("只输出一个 JSON 对象，不要解释。\n", encoding="utf-8")

    base = meminfo()
    oom0 = oom_kill()
    samples = []
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            m = meminfo()
            rn, rr = Prog("reasonix run", sessions=True).total()
            rpn, rpr = Prog("reasonix").total()
            cn, cr = Prog("critic_pool").total()
            qn, qr = Prog("curl ").total()
            samples.append({
                "ts": time.time(),
                "mem_avail_mb": m.get("MemAvailable", 0),
                "swap_used_mb": m.get("SwapTotal", 0) - m.get("SwapFree", 0),
                "reasonix_sessions": rn, "reasonix_session_rss_mb": rr,
                "reasonix_proc_n": rpn, "reasonix_rss_mb": rpr,
                "critic_n": cn, "critic_rss_mb": cr,
                "curl_n": qn, "curl_rss_mb": qr,
                "rss_total_mb": rpr + cr + qr,
                "oom_kill": oom_kill(),
            })
            stop.wait(a.interval)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    # 6 份独立 plan（互不相同的目录/通道），再 6 个 run 进程并发启动
    procs = []
    t0 = time.time()
    for i in range(a.procs):
        od = WORK / f"c{i}"
        ch = CHANNELS[i % len(CHANNELS)]
        subprocess.run([sys.executable, str(CRITIC), "plan",
                        "--subtasks", str(WORK / "subtasks.json"),
                        "--goal", str(WORK / "goal.md"),
                        "--outdir", str(od), "--channels", ch,
                        "--roles-per-subtask", "1", "--max-tasks", str(a.tasks_per_proc),
                        "--round-no", str(i + 1), "--via-lease"],
                       capture_output=True, text=True)
        log = open(od / "run.log", "w", encoding="utf-8")
        p = subprocess.Popen([sys.executable, str(CRITIC), "run",
                              "--jobs", str(od / "jobs.json"),
                              "--parallel", str(a.tasks_per_proc),
                              "--via-lease", "--ledger", str(od / "ledger.jsonl"),
                              "--summary-out", str(od / "summary.json"),
                              "--timeout", "180", "--retries", "2",
                              "--stagger-max", "0.3"],
                             stdout=log, stderr=subprocess.STDOUT)
        procs.append((i, ch, p, log))
        print(f"[vp04] started critic_pool#{i} channel={ch} pid={p.pid}")

    # 等 6 个进程结束（受 --dur 硬上限保护）
    deadline = t0 + a.dur
    for i, ch, p, log in procs:
        try:
            p.wait(timeout=max(5, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
            print(f"[vp04] #{i} 超 {a.dur}s 被 kill")
        finally:
            log.close()
    wall = round(time.time() - t0, 2)
    stop.set()
    th.join(timeout=5)

    peak = max(samples, key=lambda s: s["rss_total_mb"]) if samples else {}
    low = min(samples, key=lambda s: s["mem_avail_mb"]) if samples else {}
    swap_peak = max((s["swap_used_mb"] for s in samples), default=0)
    oom1 = oom_kill()
    summaries = {}
    for i, ch, p, _ in procs:
        sp = WORK / f"c{i}" / "summary.json"
        try:
            summaries[f"c{i}-{ch}"] = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            summaries[f"c{i}-{ch}"] = {"error": "no summary.json", "rc": p.returncode}
    ok_n = sum(v.get("ok", 0) for v in summaries.values() if isinstance(v, dict))
    tot_n = sum(v.get("total", 0) for v in summaries.values() if isinstance(v, dict))

    judge = {
        "peak_rss_lt_7gb": (peak.get("rss_total_mb", 0) < 7 * 1024),
        "no_oom_kill": (oom1 == oom0),
        "swap_lt_1gb": (swap_peak < 1024),
    }
    swap_total = base.get("SwapTotal", 0)
    out = {
        "ts": now(), "wall_s": wall,
        "procs": a.procs, "tasks_per_proc": a.tasks_per_proc,
        "critic_requests": f"{ok_n}/{tot_n}",
        "swap_total_mb": swap_total,
        # .wslconfig 里 swap=4GB 需 wsl --shutdown 才生效；未生效时 swap 恒 0，
        # swap_lt_1gb 会"自动为真"，结论里必须注明这是未启用而非省着用。
        "swap_enabled": swap_total > 0,
        "baseline": {"mem_avail_mb": base.get("MemAvailable"),
                     "swap_used_mb": swap_total - base.get("SwapFree", 0)},
        "peak": peak,
        "mem_avail_min_mb": low.get("mem_avail_mb"),
        "swap_peak_mb": swap_peak,
        "oom_kill_before": oom0, "oom_kill_after": oom1,
        "reasonix_session_peak": max((s["reasonix_sessions"] for s in samples), default=0),
        "reasonix_proc_peak": max((s["reasonix_proc_n"] for s in samples), default=0),
        "critic_peak_n": max((s["critic_n"] for s in samples), default=0),
        "summaries": summaries,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
        "samples": samples,
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("wall_s", "critic_requests", "mem_avail_min_mb",
                                          "swap_peak_mb", "reasonix_session_peak",
                                          "critic_peak_n", "oom_kill_before",
                                          "oom_kill_after", "judge", "verdict",
                                          "peak")}, ensure_ascii=False))
    print(f"written: {p}  samples={len(samples)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
