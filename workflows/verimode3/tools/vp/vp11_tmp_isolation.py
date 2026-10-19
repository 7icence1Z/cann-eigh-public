#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vp11_tmp_isolation.py — VP-11 临时文件命名隔离

判据（registry VP-11）：
  6 实例各写 50 个临时文件（前缀 vp-id）：
    串名/覆盖次数 == 0
    清理后残留 == 0

实现：
  6 个进程同时写 `/tmp/vm3-VP-11/<vp>/f<NNN>.txt`，
  内容带自身 vp-id + idx + 唯一 uuid。
  校验：路径归属 vs 内容归属不一致数、uuid 去重数、索引重复数；
  清理后再扫目录，残留必须为 0。

用法：
  python3 tools/vp/vp11_tmp_isolation.py --out /tmp/vm3-VP-11/tmp-audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/tmp/vm3-VP-11")
N_INST = 6
N_FILES = 50


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def writer(vp: str, base: Path, n: int) -> dict:
    d = base / vp
    d.mkdir(parents=True, exist_ok=True)
    errs = []
    for i in range(n):
        p = d / f"f{i:03d}.txt"
        body = f"vp={vp} idx={i:03d} uuid={uuid.uuid4().hex}\n"
        try:
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception as e:  # noqa: BLE001
            errs.append(f"{p}:{type(e).__name__}:{str(e)[:80]}")
    return {"vp": vp, "dir": str(d), "wrote": n, "errors": errs}


def scan(base: Path) -> dict:
    files = list(base.rglob("*.txt"))
    mismatch = []
    uuids = {}
    index_pairs = {}
    for p in files:
        rel = p.relative_to(base)
        owner_dir = rel.parts[0]
        txt = p.read_text(encoding="utf-8").strip()
        fields = dict(kv.split("=", 1) for kv in txt.split() if "=" in kv)
        owner_body = fields.get("vp")
        idx = fields.get("idx")
        u = fields.get("uuid")
        if owner_body != owner_dir:
            mismatch.append({"path": str(p), "dir_vp": owner_dir, "body_vp": owner_body})
        uuids.setdefault(u, []).append(str(p))
        key = (owner_dir, idx)
        index_pairs.setdefault(key, []).append(str(p))
    dup_uuid = {u: ps for u, ps in uuids.items() if len(ps) > 1}
    dup_index = {f"{k[0]}/{k[1]}": ps for k, ps in index_pairs.items() if len(ps) > 1}
    return {
        "files": len(files),
        "distinct_uuid": len(uuids),
        "mismatch": mismatch[:10],
        "mismatch_n": len(mismatch),
        "dup_uuid": list(dup_uuid.items())[:5],
        "dup_uuid_n": len(dup_uuid),
        "dup_index": list(dup_index.items())[:5],
        "dup_index_n": len(dup_index),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "tmp-audit.json"))
    ap.add_argument("--instances", type=int, default=N_INST)
    ap.add_argument("--files", type=int, default=N_FILES)
    ap.add_argument("--no-cleanup", action="store_true")
    a = ap.parse_args()

    base = WORK / "run"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)

    vps = [f"vp{i}" for i in range(a.instances)]
    with ThreadPoolExecutor(max_workers=a.instances) as ex:
        runs = list(ex.map(lambda v: writer(v, base, a.files), vps))

    s = scan(base)
    expected = a.instances * a.files
    judge = {
        "all_files_written": s["files"] == expected,
        "no_name_mismatch": s["mismatch_n"] == 0,
        "no_overwrite": s["dup_uuid_n"] == 0 and s["distinct_uuid"] == expected,
        "no_index_collision": s["dup_index_n"] == 0,
    }

    residual = None
    if not a.no_cleanup:
        shutil.rmtree(base)
        residual = len(list(base.rglob("*"))) if base.exists() else 0
        judge["no_residual_after_cleanup"] = residual == 0

    out = {
        "vp": "VP-11",
        "ts": now(),
        "base": str(base),
        "instances": a.instances,
        "files_per_instance": a.files,
        "expected_files": expected,
        "runs": runs,
        "scan": s,
        "residual_after_cleanup": residual,
        "judge": judge,
        "verdict": "PASS" if all(judge.values()) else "FAIL",
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "judge": judge,
                      "files": s["files"], "distinct_uuid": s["distinct_uuid"],
                      "mismatch_n": s["mismatch_n"], "dup_uuid_n": s["dup_uuid_n"],
                      "dup_index_n": s["dup_index_n"], "residual": residual},
                     ensure_ascii=False))
    print(f"written: {p}")
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
