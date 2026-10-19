#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp12_killpg.py — VP-12 超时 kill 不误杀兄弟

判据（registry VP-12）：
  6 实例运行中，对实例 A 执行超时 kill：
    兄弟 5 实例存活率 100%（60s 后仍 RUNNING）
    无僵尸进程残留

实现：
  6 个实例进程各自 `start_new_session=True`（独立进程组），每个再 fork 2 个孙进程。
  主进程等 60s → 检查 6 个都在 RUNNING → 对 A 的进程组 `killpg(SIGKILL)`
  → 再等 5s → 检查兄弟 5/5 存活、A 组全死、无僵尸。

用法：
  python3 tools/vp/vp12_killpg.py --out /tmp/vm3-VP-12/kill-audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/tmp/vm3-VP-12")
N = 6
ALIVE_SEC = 60


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def instance(role: str, work: Path) -> int:
    """实例进程：fork 2 个孙进程，然后自己长睡。

    硬化：自己 mkdir（不依赖主进程时序）；异常写 err-<role>.txt，
    因为真实进程被 /init 收养，stderr 管道拿不到。
    """
    try:
        work.mkdir(parents=True, exist_ok=True)
        kids = []
        for i in range(2):
            pid = os.fork()
            if pid == 0:  # 孙
                time.sleep(300)
                os._exit(0)
            kids.append(pid)
        (work / f"ready-{role}").write_text(f"{os.getpid()} kids={kids}\n", encoding="utf-8")
        time.sleep(300)
        for k in kids:
            try:
                os.kill(k, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return 0
    except BaseException as e:  # noqa: BLE001
        try:
            work.mkdir(parents=True, exist_ok=True)
            (work / f"err-{role}.txt").write_text(
                f"{type(e).__name__}: {e}\n", encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        raise


def proc_fields(pid: int) -> list:
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return []
    return st[st.rfind(")") + 2:].split()


def proc_state(pid: int) -> str:
    f = proc_fields(pid)
    return f[0] if f else "GONE"


def pgid_of(pid: int) -> int:
    f = proc_fields(pid)
    return int(f[2]) if len(f) > 2 else -1


def alive(pid: int) -> bool:
    return proc_state(pid) not in ("GONE", "Z")


def zombies(tag: str) -> list:
    zs = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
            if tag not in cmd:
                continue
            f = proc_fields(int(d.name))
            if f and f[0] == "Z":
                zs.append(int(d.name))
        except (OSError, IndexError):
            continue
    return zs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "kill-audit.json"))
    ap.add_argument("--alive-sec", type=int, default=ALIVE_SEC)
    a = ap.parse_args()

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    roles = [f"S{i}" for i in range(N)]
    procs = {}
    for r in roles:
        procs[r] = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--role-instance", r,
             "--work", str(WORK)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
    t0 = time.time()
    while not all((WORK / f"ready-{r}").exists() for r in roles):
        if time.time() - t0 > 20:
            break
        time.sleep(0.02)
    # 真实 pid 从 ready 文件取（WSL 下 Popen().pid 是会话 id，真实进程被 /init 收养）
    missing = [r for r in roles if not (WORK / f"ready-{r}").exists()]
    if missing:
        errs = {r: (WORK / f"err-{r}.txt").read_text(encoding="utf-8").strip()
                if (WORK / f"err-{r}.txt").exists() else "<no err file>" for r in missing}
        print(json.dumps({"verdict": "INCONCLUSIVE", "reason": "instances did not report ready",
                          "missing": missing, "errors": errs}, ensure_ascii=False))
        for r in roles:
            try:
                os.killpg(procs[r].pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        return 2
    real = {}
    for r in roles:
        txt = (WORK / f"ready-{r}").read_text().strip()
        real[r] = int(txt.split()[0])
    groups = {r: pgid_of(real[r]) for r in roles}
    time.sleep(a.alive_sec)

    before = {r: {"pid": real[r], "popen_pid": procs[r].pid, "pgid": groups[r],
                  "state": proc_state(real[r])} for r in roles}
    target = "S0"
    pgid = groups[target]
    os.killpg(pgid, signal.SIGKILL)
    time.sleep(5)

    after = {r: {"pid": real[r], "state": proc_state(real[r]),
                 "alive": alive(real[r])} for r in roles}
    siblings = [r for r in roles if r != target]
    sib_alive = sum(1 for r in siblings if after[r]["alive"])
    zs = zombies("vp12_killpg.py --role-instance")
    target_group_alive = any(alive(p) for p in real.values() if pgid_of(p) == pgid)

    judge = {
        "six_running_before_kill": all(before[r]["state"] in ("S", "R", "D") for r in roles),
        "each_group_isolated": len({groups[r] for r in roles}) == N and all(
            groups[r] == procs[r].pid for r in roles),
        "siblings_5_of_5_alive": sib_alive == len(siblings),
        "sibling_survival_100pct": sib_alive / len(siblings) == 1.0,
        "target_group_dead": not target_group_alive,
        "no_zombies": len(zs) == 0,
    }
    out = {
        "vp": "VP-12",
        "ts": now(),
        "alive_sec": a.alive_sec,
        "roles": roles,
        "pid_mapping_note": "WSL 下 Popen().pid = session id；真实进程 ppid=/init，存活判定用 ready 文件里的真实 pid + /proc pgrp",
        "killed_group": {"campaign": target, "pgid": pgid, "signal": "SIGKILL"},
        "before_kill": before,
        "after_kill": after,
        "siblings_alive": sib_alive,
        "siblings_total": len(siblings),
        "target_group_alive_after": target_group_alive,
        "zombies": zs,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "judge": judge,
                      "siblings_alive": f"{sib_alive}/{len(siblings)}",
                      "before": {r: before[r]["state"] for r in roles},
                      "after": {r: after[r]["state"] for r in roles},
                      "zombies": zs}, ensure_ascii=False))
    print(f"written: {p}")

    for r in roles:
        try:
            os.killpg(groups[r], signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    # argv = [script, "--role-instance", <role>, "--work", <path>]
    if (len(sys.argv) >= 5 and sys.argv[1] == "--role-instance"
            and sys.argv[3] == "--work"):
        sys.exit(instance(sys.argv[2], Path(sys.argv[4])))
    sys.exit(main())
