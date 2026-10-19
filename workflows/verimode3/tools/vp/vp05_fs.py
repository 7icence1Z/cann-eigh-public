#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp05_fs.py — VP-05 文件系统并发安全（ext4 vs 9p 同一压测）

判据（registry VP-05）：
  ext4（/home）与 9p（/mnt/c）各跑同一压测：
    SQLite "database is locked" 次数 == 0
    1MB 文件写 p95 < 200ms
  ext4 必须 PASS；9p 若 FAIL → 全工程禁止落 /mnt/c

注意：/mnt/c 根是 ro，只有 /mnt/c/Users/汪子恒 是 rw（上一轮 INCONCLUSIVE 的根因）。

用法：
  python3 tools/vp/vp05_fs.py --out /tmp/vm3-VP-05/fs.json
  python3 tools/vp/vp05_fs.py --worker /tmp/x --sqlite 150 --file 60 --out /tmp/x.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT4_DIR = Path("/tmp/vm3-VP-05-ext4")
P9_DIR = Path("/mnt/c/Users/汪子恒/vm3-9p-test")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pct(vals: list, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = max(0, min(len(s) - 1, int(len(s) * q + 0.9999) - 1))
    return round(s[i], 6)


def worker(d: Path, n_sqlite: int, n_file: int, out: Path) -> int:
    d.mkdir(parents=True, exist_ok=True)
    db = d / f"stress-{os.getpid()}.db"
    res = {"pid": os.getpid(), "dir": str(d), "locked": 0, "sqlite_other": 0,
           "sqlite_ok": 0, "file_ok": 0, "file_err": 0,
           "sqlite_ms": [], "file_ms": [], "errors": []}
    conn = None
    try:
        conn = sqlite3.connect(db, timeout=20, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=20000")
        conn.execute("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, v TEXT)")
        for i in range(n_sqlite):
            t0 = time.time()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("INSERT INTO t(v) VALUES (?)", ("x" * 200,))
                conn.execute("COMMIT")
                res["sqlite_ok"] += 1
                res["sqlite_ms"].append((time.time() - t0) * 1000)
            except sqlite3.OperationalError as e:
                try:
                    conn.execute("ROLLBACK")
                except Exception:  # noqa: BLE001
                    pass
                msg = str(e)
                if "locked" in msg or "busy" in msg:
                    res["locked"] += 1
                else:
                    res["sqlite_other"] += 1
                    if len(res["errors"]) < 5:
                        res["errors"].append(f"sqlite:{msg[:120]}")
            except Exception as e:  # noqa: BLE001
                res["sqlite_other"] += 1
                if len(res["errors"]) < 5:
                    res["errors"].append(f"sqlite_other:{type(e).__name__}:{str(e)[:120]}")
    except Exception as e:  # noqa: BLE001
        res["sqlite_other"] += 1
        res["errors"].append(f"open:{type(e).__name__}:{str(e)[:160]}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    payload = b"Z" * (1024 * 1024)
    for i in range(n_file):
        f = d / f"blob-{os.getpid()}-{i}.bin"
        t0 = time.time()
        try:
            with open(f, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            res["file_ms"].append((time.time() - t0) * 1000)
            res["file_ok"] += 1
        except Exception as e:  # noqa: BLE001
            res["file_err"] += 1
            if len(res["errors"]) < 8:
                res["errors"].append(f"file:{type(e).__name__}:{str(e)[:120]}")
        finally:
            try:
                f.unlink()
            except OSError:
                pass
    for f in d.glob("*.db*"):
        try:
            f.unlink()
        except OSError:
            pass
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return 0


def run_side(name: str, d: Path, nproc: int, n_sqlite: int, n_file: int,
             outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    procs = []
    for i in range(nproc):
        o = outdir / f"{name}-w{i}.json"
        p = subprocess.Popen([sys.executable, str(Path(__file__)), "--worker", str(d),
                              "--sqlite", str(n_sqlite), "--file", str(n_file),
                              "--out-worker", str(o)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        procs.append((i, o, p))
    t0 = time.time()
    rcs = {}
    for i, o, p in procs:
        try:
            _, err = p.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            p.kill()
            err = "timeout"
        rcs[i] = (p.returncode, (err or "")[-200:])
    wall = round(time.time() - t0, 2)

    agg = {"side": name, "dir": str(d), "procs": nproc, "wall_s": wall,
           "locked": 0, "sqlite_other": 0, "sqlite_ok": 0, "file_ok": 0, "file_err": 0,
           "sqlite_ms": [], "file_ms": [], "errors": [], "worker_rc": {}}
    for i, o, p in procs:
        agg["worker_rc"][f"w{i}"] = rcs[i][0]
        try:
            r = json.loads(o.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            agg["errors"].append(f"w{i}: no output ({rcs[i][1][:120]})")
            continue
        for k in ("locked", "sqlite_other", "sqlite_ok", "file_ok", "file_err"):
            agg[k] += int(r.get(k, 0))
        agg["sqlite_ms"] += r.get("sqlite_ms") or []
        agg["file_ms"] += r.get("file_ms") or []
        agg["errors"] += (r.get("errors") or [])[:3]
    agg["sqlite_p95_ms"] = pct(agg["sqlite_ms"], 0.95)
    agg["file_p95_ms"] = pct(agg["file_ms"], 0.95)
    agg["file_max_ms"] = round(max(agg["file_ms"]), 3) if agg["file_ms"] else 0
    agg["sqlite_samples"] = len(agg["sqlite_ms"])
    agg["file_samples"] = len(agg["file_ms"])
    del agg["sqlite_ms"], agg["file_ms"]
    agg["pass"] = (agg["locked"] == 0 and agg["file_p95_ms"] < 200 and agg["file_samples"] > 0)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--sqlite", type=int, default=150)
    ap.add_argument("--file", type=int, default=60)
    ap.add_argument("--out", default="/tmp/vm3-VP-05/fs.json")
    ap.add_argument("--ext4-dir", default=str(EXT4_DIR))
    ap.add_argument("--9p-dir", dest="p9_dir", default=str(P9_DIR))
    ap.add_argument("--sides", default="ext4,9p")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--out-worker", dest="out_worker", default=None)
    a = ap.parse_args()

    if a.worker:
        return worker(Path(a.worker), a.sqlite, a.file, Path(a.out_worker or "/tmp/w.json"))

    out = Path(a.out)
    sides = [s.strip() for s in a.sides.split(",") if s.strip()]
    result = {"ts": now(), "procs": a.procs, "sqlite_per_proc": a.sqlite,
              "file_per_proc": a.file, "sides": {}}
    for s in sides:
        d = Path(a.ext4_dir if s == "ext4" else a.p9_dir)
        # 9p 侧写权限预检：/mnt/c 根是 ro，rw 只在用户目录
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            writable = True
        except Exception as e:  # noqa: BLE001
            writable = False
            result["sides"][s] = {"side": s, "dir": str(d), "writable": False,
                                  "error": f"{type(e).__name__}: {str(e)[:160]}",
                                  "pass": False}
            continue
        r = run_side(s, d, a.procs, a.sqlite, a.file, out.parent / f"vp05-{s}")
        r["writable"] = writable
        result["sides"][s] = r
        shutil.rmtree(d, ignore_errors=True)

    e, n = result["sides"].get("ext4", {}), result["sides"].get("9p", {})
    judge = {
        "ext4_pass": bool(e.get("pass")),
        "9p_measured": bool(n.get("pass") is not None and n.get("writable")),
        "9p_pass": bool(n.get("pass")),
    }
    result["judge"] = judge
    # registry 判据：ext4 必须 PASS；9p 若 FAIL → 全工程禁止落 /mnt/c
    if not judge["ext4_pass"]:
        result["verdict"] = "FAIL"
    elif judge["9p_measured"] and not judge["9p_pass"]:
        result["verdict"] = "PASS"      # 判据本身允许 9p FAIL，只是要求据此禁用 /mnt/c
        result["conclusion"] = "ext4 PASS / 9p FAIL ⇒ 全工程禁止落 /mnt/c"
    elif judge["9p_measured"] and judge["9p_pass"]:
        result["verdict"] = "PASS"
        result["conclusion"] = "ext4 与 9p 双侧均满足"
    else:
        result["verdict"] = "INCONCLUSIVE"

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for s, r in result["sides"].items():
        if r.get("error"):
            print(f"  {s}: 不可写 {r['error'][:100]}")
        else:
            print(f"  {s}: locked={r['locked']} sqlite_other={r['sqlite_other']} "
                  f"ok={r['sqlite_ok']} file_p95={r['file_p95_ms']}ms "
                  f"file_err={r['file_err']} pass={r['pass']}")
    print(json.dumps({"judge": judge, "verdict": result["verdict"],
                      "conclusion": result.get("conclusion", "")}, ensure_ascii=False))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
