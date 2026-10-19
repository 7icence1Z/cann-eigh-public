#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""result_fp.py — 结果指纹库（pr 向量 → sha256），检测「新提交是否等于历史某次」

为什么需要它：2026-10-18 的 16 发里 16 发 pr 与基线逐位相同（零信息），
但候选的 mechanism 各不相同 ⇒ 只靠 diff/mechanism 标签的「先验闸门」挡不住。
真正能把这类浪费挡住的是**结果指纹**：新结果一旦命中历史指纹，
就把该 mechanism_family 的兄弟候选标记为 ZERO_INFO。

用法：
  result_fp.py check  --variant W10-C1 --pr "1,0,0.7516,0,..."        # 查是否见过
  result_fp.py check  --result-json instances/W10-C1/result.json      # 同上（从 result.json 读）
  result_fp.py record --variant W10-C1 --pr "..." --family sync       # 登记
  result_fp.py list                                                  # 看全部指纹
  result_fp.py prune  --family sync                                   # 该家族是否已被判零信息？

坐标：db = verimode3/state/fp.db.json；历史源 = lstsq/trial-ledger.jsonl（自动导入）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path('/home/wzh/go/verimode3')
LEDGER = pathlib.Path('/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl')
DB = ROOT / 'state' / 'fp.db.json'


def _norm(prs) -> str:
    out = []
    for x in prs:
        try:
            out.append(f"{float(x):.6f}")
        except Exception:
            out.append('nan')
    return ",".join(out)


def fp_of(prs) -> str:
    return hashlib.sha256(_norm(prs).encode()).hexdigest()[:16]


def load_db() -> dict:
    if DB.exists():
        try:
            return json.loads(DB.read_text(encoding='utf-8'))
        except Exception:
            pass
    return {"fingerprints": {}, "families": {}}


def save_db(db: dict) -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    DB.write_text(json.dumps(db, ensure_ascii=False, indent=1), encoding='utf-8')


def import_ledger(db: dict) -> int:
    """把 trial-ledger 里已有的 pr 向量导进指纹库（幂等）。"""
    n = 0
    if not LEDGER.exists():
        return 0
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except Exception:
            continue
        prs = [c.get('pr') for c in row.get('cases', []) if isinstance(c, dict)]
        if len(prs) != 12:
            continue
        f = fp_of(prs)
        ent = db['fingerprints'].setdefault(f, {"pr": _norm(prs), "variants": []})
        v = row.get('variant') or row.get('submission_id') or '?'
        if v not in ent['variants']:
            ent['variants'].append(v)
            n += 1
    return n


def cmd_check(a) -> int:
    db = load_db(); import_ledger(db); save_db(db)
    prs = json.loads(a.pr) if a.pr.strip().startswith('[') else [float(x) for x in a.pr.split(',')]
    f = fp_of(prs)
    hit = db['fingerprints'].get(f)
    out = {"fp": f, "n": len(prs), "seen": bool(hit), "variants": (hit or {}).get('variants', [])}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if hit else 1


def cmd_record(a) -> int:
    db = load_db(); import_ledger(db)
    prs = json.loads(a.pr) if a.pr.strip().startswith('[') else [float(x) for x in a.pr.split(',')]
    f = fp_of(prs)
    ent = db['fingerprints'].setdefault(f, {"pr": _norm(prs), "variants": []})
    if a.variant not in ent['variants']:
        ent['variants'].append(a.variant)
    if a.family:
        db['families'].setdefault(a.family, {"zero_info": [], "signal": []})
        bucket = 'zero_info' if ent['variants'][:-1] else 'signal'
        if a.variant not in db['families'][a.family][bucket]:
            db['families'][a.family][bucket].append(a.variant)
    save_db(db)
    print(json.dumps({"fp": f, "recorded": a.variant, "family": a.family,
                      "same_as": ent['variants'][:-1]}, ensure_ascii=False))
    return 0


def cmd_list(_a) -> int:
    db = load_db(); import_ledger(db); save_db(db)
    for f, ent in sorted(db['fingerprints'].items(), key=lambda kv: -len(kv[1]['variants'])):
        print(f"{f}  x{len(ent['variants'])}  {','.join(ent['variants'][:8])}  pr={ent['pr'][:40]}")
    return 0


def cmd_prune(a) -> int:
    db = load_db()
    fam = db['families'].get(a.family)
    if not fam:
        print(json.dumps({"family": a.family, "known": False}, ensure_ascii=False)); return 0
    print(json.dumps({"family": a.family, "known": True,
                      "zero_info": fam.get('zero_info', []),
                      "signal": fam.get('signal', []),
                      "prune": bool(fam.get('zero_info')) and not fam.get('signal')}, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check'); c.add_argument('--variant'); c.add_argument('--pr'); c.add_argument('--result-json')
    r = sub.add_parser('record'); r.add_argument('--variant', required=True); r.add_argument('--pr', required=True); r.add_argument('--family')
    sub.add_parser('list')
    p = sub.add_parser('prune'); p.add_argument('--family', required=True)
    a = ap.parse_args()
    if a.cmd == 'check':
        if a.result_json:
            d = json.loads(pathlib.Path(a.result_json).read_text(encoding='utf-8'))
            a.pr = ",".join(str(x) for x in d.get('pr', []))
        return cmd_check(a)
    if a.cmd == 'record':
        return cmd_record(a)
    if a.cmd == 'list':
        return cmd_list(a)
    return cmd_prune(a)


if __name__ == '__main__':
    sys.exit(main())
