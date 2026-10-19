#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""poll_backfill.py — 把 queue.db 里 JUDGING 的提交轮询回填（queue + 台账 + 指纹库）

背景：worker.py 只负责“提交”，不轮询判分 ⇒ 台账与队列脱节、pr 需手工收集。
本脚本补上这一环，且天然幂等（台账里已有的 sid 跳过）。

用法：
  poll_backfill.py                 # 回填全部 JUDGING
  poll_backfill.py --dry-run       # 只打印将回填的内容
  poll_backfill.py --sid <sid>...  # 只回填指定 sid

依赖：Windows Chrome 的 CDP :9340（与 submit_gate 同一套登录态）。
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/home/wzh/go/verimode3')
QUEUE = ROOT / 'state' / 'queue.db'
LEDGER = Path('/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl')
BOT = r'C:\Users\汪子恒\cannjudge-bot'
CMD = '/mnt/c/Windows/System32/cmd.exe'
FP = ROOT / 'tools' / 'result_fp.py'


def judging_rows(only=None):
    c = sqlite3.connect(QUEUE)
    q = ("SELECT id,vp,instance,sid,sink,payload FROM submissions "
         "WHERE status='JUDGING' AND sid IS NOT NULL")
    rows = [r for r in c.execute(q) if r[3] and len(r[3]) == 24 and all(ch in '0123456789abcdef' for ch in r[3])]
    c.close()
    if only:
        rows = [r for r in rows if r[3] in set(only)]
    return rows


def done_sids() -> set:
    out = set()
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding='utf-8').splitlines():
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get('submission_id'):
                out.add(d['submission_id'])
    return out


def fetch(sids):
    """一次 CDP 拉多个 sid 的详情，返回 {sid: {'status':..., 'cases':[(st,pr,t)]}}"""
    if not sids:
        return {}
    cmd = f'cd /d {BOT} && set CDP_PORT=9340 && node _cdp_msg.js ' + ' '.join(sids)
    p = subprocess.run([CMD, '/c', cmd], capture_output=True, timeout=600)
    txt = ((p.stdout or b'') + (p.stderr or b'')).decode('utf-8', errors='replace')
    out = {}
    for blk in re.split(r'^### ', txt, flags=re.M)[1:]:
        sid = blk.split()[0]
        st = re.search(r'status=(\S+)', blk)
        cases = re.findall(r'\[\s*(\d+)\]\s+st=(.+?)\s+pr=([0-9.]+)\s+t=([0-9.]+)', blk)
        out[sid] = {
            'status': st.group(1) if st else 'UNKNOWN',
            'cases': [(s.strip(), float(pr), float(t)) for _, s, pr, t in cases],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', dest='dry')
    ap.add_argument('--sid', nargs='*')
    a = ap.parse_args()

    rows = judging_rows(a.sid)
    if not rows:
        print('[backfill] 无 JUDGING 行'); return 0
    seen = done_sids()
    todo = [r for r in rows if r[3] not in seen]
    if not todo:
        print('[backfill] 全部已回填'); return 0

    print(f'[backfill] 拉取 {len(todo)} 条：' + ', '.join(r[1] for r in todo))
    data = fetch([r[3] for r in todo])
    c = sqlite3.connect(QUEUE)
    n_ok = n_skip = 0
    for rid, vp, inst, sid, sink, payload in todo:
        d = data.get(sid)
        if not d or not d['cases']:
            print(f'  - {vp} {sid}: 无数据（仍在判分？）'); n_skip += 1; continue
        prs = [x[1] for x in d['cases']]
        stat = d['status']
        if a.dry:
            print(f'  [dry] {vp} {sid} {stat} pr={prs}'); continue
        c.execute("UPDATE submissions SET status='DONE' WHERE id=?", (rid,))
        row = {
            "ts": datetime.now(timezone.utc).isoformat(timespec='seconds'),
            "campaign": "lstsq", "round": 0, "variant": vp, "submission_id": sid,
            "status": stat,
            "verdict": {"pass": sum(1 for p in prs if abs(p - 1) < 1e-9), "total": len(prs)},
            "cases": [{"pr": p, "time": t, "st": s} for s, p, t in d['cases']],
            "attribution": {"class": "auto_backfill", "confidence": 1.0, "evidence": ["poll_backfill.py"]},
            "decision": {}, "outcome": "auto",
        }
        with LEDGER.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        # 指纹登记（家族留空，由人工/流程补）
        try:
            _fam = (json.loads(payload) or {}).get('mechanism_family', '') if payload else ''
        except Exception:
            _fam = ''
        cmd = [sys.executable, str(FP), 'record', '--variant', vp,
               '--pr', ','.join(str(x) for x in prs)]
        if _fam:
            cmd += ['--family', _fam]
        subprocess.run(cmd, check=False, capture_output=True)
        n_ok += 1
    if a.dry:
        c.close(); print(f'[backfill] dry-run：将回填 {n_ok} 条'); return 0
    c.execute('COMMIT'); c.close()
    print(f'[backfill] 回填 {n_ok} 条，跳过 {n_skip} 条')
    return 0


if __name__ == '__main__':
    sys.exit(main())
