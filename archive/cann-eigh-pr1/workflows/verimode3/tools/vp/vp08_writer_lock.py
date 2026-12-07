#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp08_writer_lock.py — VP-08 单写者原则跨实例

判据（registry VP-08）：
  两个实例同时申请同一 domain 的写锁：
    第二个在 <= 1s 内被拒绝并写 audit 记录
    无文件被双写（sha256 前后一致）

实现：
  domain = 目标文件；锁 = `<domain>.lock` 上的 `flock(LOCK_EX|LOCK_NB)`。
  两个子进程用 gate 文件同时起跑，争同一把锁：
    胜者追加一行并持锁 --hold 秒；败者记录 DENIED + 等待毫秒数。
  判定走 audit.jsonl + 目标文件 sha256（成功者恰好追加一次）。

用法：
  python3 tools/vp/vp08_writer_lock.py --out /tmp/vm3-VP-08/lock-audit.json
  python3 tools/vp/vp08_writer_lock.py --hold 1.5 --repeat 3 --out ...
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/tmp/vm3-VP-08")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def worker(role: str, work: Path, hold: float) -> int:
    """子进程：等 go 文件 → 抢锁 → 记 audit。"""
    domain = work / "target.txt"
    lockf = work / "target.txt.lock"
    audit = work / "audit.jsonl"
    (work / f"ready-{role}").write_text("1", encoding="utf-8")
    gate = work / "go"
    t_wait = time.time()
    while not gate.exists():
        if time.time() - t_wait > 15:
            print(f"[{role}] gate 超时", file=sys.stderr)
            return 3
        time.sleep(0.005)

    t0 = time.time()
    fh = open(lockf, "a+")
    rec = {"role": role, "pid": os.getpid(), "ts": now()}
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rec.update({"result": "ACQUIRED", "wait_ms": round((time.time() - t0) * 1000, 2)})
        with open(domain, "a", encoding="utf-8") as df:
            df.write(f"writer={os.getpid()} role={role} ts={now()}\n")
            df.flush()
            os.fsync(df.fileno())
        rec["after_sha"] = sha_bytes(domain.read_bytes())
        with audit.open("a", encoding="utf-8") as af:
            af.write(json.dumps(rec, ensure_ascii=False) + "\n")
        time.sleep(hold)
    except BlockingIOError:
        rec.update({"result": "DENIED", "wait_ms": round((time.time() - t0) * 1000, 2)})
        with audit.open("a", encoding="utf-8") as af:
            af.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:  # noqa: BLE001
            pass
        fh.close()
    return 0


def one_round(i: int, hold: float) -> dict:
    work = WORK / f"r{i}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    domain = work / "target.txt"
    init = b"init\n"
    domain.write_bytes(init)
    sha_before = sha_bytes(init)

    procs = []
    for role in ("A", "B"):
        procs.append(subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--role", role,
             "--work", str(work), "--hold", str(hold)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    # 两个子进程都 ready 后同时放行
    t0 = time.time()
    while not all((work / f"ready-{r}").exists() for r in ("A", "B")):
        if time.time() - t0 > 15:
            break
        time.sleep(0.005)
    (work / "go").write_text("1", encoding="utf-8")

    outs = []
    for p in procs:
        try:
            o, e = p.communicate(timeout=40)
        except subprocess.TimeoutExpired:
            p.kill()
            o, e = p.communicate()
        outs.append({"rc": p.returncode, "out": o.strip()[:200], "err": e.strip()[:200]})

    records = []
    for ln in (work / "audit.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            records.append(json.loads(ln))
    acquired = [r for r in records if r["result"] == "ACQUIRED"]
    denied = [r for r in records if r["result"] == "DENIED"]
    lines = [ln for ln in domain.read_text(encoding="utf-8").splitlines() if ln.strip()]
    writer_lines = [ln for ln in lines if ln.startswith("writer=")]
    sha_after = sha_bytes(domain.read_bytes())
    expected_after = sha_bytes(
        init + (writer_lines[0] + "\n").encode("utf-8")) if writer_lines else sha_before

    return {
        "round": i,
        "procs": outs,
        "records": records,
        "acquired": len(acquired),
        "denied": len(denied),
        "denied_wait_ms": [r["wait_ms"] for r in denied],
        "denied_le_1s": all(r["wait_ms"] <= 1000 for r in denied) if denied else False,
        "audit_rows": len(records),
        "target_lines": len(lines),
        "writer_lines": len(writer_lines),
        "sha_before": sha_before,
        "sha_after": sha_after,
        "sha_expected_after": expected_after,
        "single_write": len(writer_lines) == 1 and sha_after == expected_after,
        "no_double_write": len(acquired) == 1 and len(denied) == 1,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "lock-audit.json"))
    ap.add_argument("--hold", type=float, default=1.5)
    ap.add_argument("--repeat", type=int, default=3, help="重复轮数（降低偶然性）")
    ap.add_argument("--role", default="")
    ap.add_argument("--work", default="")
    a = ap.parse_args()

    if a.role:  # 子进程模式
        return worker(a.role, Path(a.work), a.hold)

    rounds = [one_round(i, a.hold) for i in range(a.repeat)]
    judge = {
        "each_round_one_acquired_one_denied": all(r["no_double_write"] for r in rounds),
        "denied_within_1s": all(r["denied_le_1s"] for r in rounds),
        "audit_rows_two_per_round": all(r["audit_rows"] == 2 for r in rounds),
        "no_double_write": all(r["single_write"] for r in rounds),
        "target_untouched_by_denied": all(r["target_lines"] == 2 for r in rounds),
    }
    out = {
        "vp": "VP-08",
        "ts": now(),
        "domain_model": "flock(LOCK_EX|LOCK_NB) on <target>.lock",
        "hold_s": a.hold,
        "repeat": a.repeat,
        "rounds": rounds,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "judge": judge,
                      "denied_wait_ms": [r["denied_wait_ms"] for r in rounds],
                      "writer_lines": [r["writer_lines"] for r in rounds]},
                     ensure_ascii=False))
    print(f"written: {p}")
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
