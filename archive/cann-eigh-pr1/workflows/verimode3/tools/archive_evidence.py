#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""archive_evidence.py — 把 /tmp 里的验证产物固化进仓库（关机/清理前必跑）。

为什么需要：所有 `tools/vp/vpNN` 的原始产物默认落 `/tmp/vm3-VP-*`。
WSL 关机、系统重启或 /tmp 清理都会让证据链断开（`instances/*/evidence/` 只是精选副本）。

用法：
  python3 tools/archive_evidence.py                     # 归档到 reports/evidence/<YYYYMMDD>/
  python3 tools/archive_evidence.py --date 20261017 --keep /tmp/vm3-VP-01 ...
  python3 tools/archive_evidence.py --check              # 只校验已有归档（不复制）

产物：
  reports/evidence/<date>/<source-name>/...              原始文件
  reports/evidence/<date>/MANIFEST.json                  每文件 sha256/大小/mtime + 统计
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = [
    "/tmp/vm3-VP-01", "/tmp/vm3-VP-04", "/tmp/vm3-VP-07", "/tmp/vm3-VP-08",
    "/tmp/vm3-VP-09", "/tmp/vm3-VP-10", "/tmp/vm3-VP-11", "/tmp/vm3-VP-12",
    "/tmp/vm3-VP-13", "/tmp/vm3-VP-14", "/tmp/vm3-VP-15", "/tmp/vm3-VP-15-fair",
    "/tmp/vm3-VP-15-fifo", "/tmp/vm3-VP-16", "/tmp/vm3-VP-17", "/tmp/vm3-VP-18",
    "/tmp/vm3-cas-guard", "/tmp/vp18-t", "/tmp/vm3-qtest",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(sources: list[str]) -> list[tuple[Path, Path]]:
    """返回 (源文件, 相对目标路径) 列表。"""
    pairs = []
    for s in sources:
        src = Path(s)
        if not src.exists():
            continue
        if src.is_file():
            pairs.append((src, Path(src.name)))
            continue
        for f in src.rglob("*"):
            if f.is_file():
                pairs.append((f, Path(src.name) / f.relative_to(src)))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--out-root", default=str(ROOT / "reports/evidence"))
    ap.add_argument("--check", action="store_true", help="只校验已有 MANIFEST，不复制")
    a = ap.parse_args()

    dest_root = Path(a.out_root) / a.date
    manifest_path = dest_root / "MANIFEST.json"

    if a.check:
        if not manifest_path.exists():
            print(f"[archive] 缺 MANIFEST: {manifest_path}", file=sys.stderr)
            return 2
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        bad = []
        for rel, meta in m["files"].items():
            p = dest_root / rel
            if not p.exists() or sha256(p) != meta["sha256"]:
                bad.append(rel)
        print(json.dumps({"checked": len(m["files"]), "bad": bad[:10], "bad_n": len(bad),
                          "ok": not bad}, ensure_ascii=False))
        return 0 if not bad else 1

    pairs = collect(a.sources)
    if not pairs:
        print("[archive] 没有可归档的源（/tmp 可能已被清理）", file=sys.stderr)
        return 2

    files = {}
    total = 0
    for src, rel in pairs:
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        size = dst.stat().st_size
        total += size
        files[str(rel)] = {
            "sha256": sha256(dst),
            "size": size,
            "mtime": datetime.fromtimestamp(dst.stat().st_mtime, timezone.utc)
                            .isoformat(timespec="seconds"),
            "source": str(src),
        }

    manifest = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "date": a.date,
        "sources": [s for s in a.sources if Path(s).exists()],
        "file_count": len(files),
        "total_bytes": total,
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"archived": len(files), "total_mb": round(total / 1048576, 2),
                      "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
