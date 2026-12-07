#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""watch_results.py — 周期性拉取 queue 中 JUDGING 的判分结果，落 /tmp/w13/results.jsonl"""
import json
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

QUEUE = '/home/wzh/go/verimode3/state/queue.db'
OUT = Path('/tmp/w13/results.jsonl')
BOT = r'C:\Users\汪子恒\cannjudge-bot'
CMD = '/mnt/c/Windows/System32/cmd.exe'
SEEN = set()
if OUT.exists():
    for ln in OUT.read_text(encoding='utf-8').splitlines():
        try:
            SEEN.add(json.loads(ln)['sid'])
        except Exception:
            pass

while True:
    c = sqlite3.connect(QUEUE)
    rows = [r for r in c.execute(
        "SELECT vp,sid FROM submissions WHERE sid IS NOT NULL AND status IN ('JUDGING','DONE') "
        "ORDER BY id") if r[1] and r[1] not in SEEN]
    c.close()
    if rows:
        sids = [r[1] for r in rows]
        vpmap = {r[1]: r[0] for r in rows}
        cmdstr = f'cd /d {BOT} && set CDP_PORT=9340 && node _cdp_msg.js ' + ' '.join(sids)
        try:
            p = subprocess.run([CMD, '/c', cmdstr], capture_output=True, timeout=600)
            txt = ((p.stdout or b'') + (p.stderr or b'')).decode('utf-8', errors='replace')
        except Exception as e:
            txt = f'FAIL {e}'
        for blk in re.split(r'^### ', txt, flags=re.M)[1:]:
            sid = blk.split()[0]
            st = re.search(r'status=(\S+)', blk)
            status = st.group(1) if st else 'UNKNOWN'
            if status in ('Running', 'Pending', 'Queueing', 'Judging'):
                continue
            cases = re.findall(r'\[\s*\d+\]\s+st=(.+?)\s+pr=([0-9.]+)\s+t=([0-9.]+)', blk)
            rec = {'ts': time.strftime('%F %T'), 'vp': vpmap.get(sid, '?'), 'sid': sid,
                   'status': status,
                   'pr': [float(x[1]) for x in cases],
                   't': [float(x[2]) for x in cases]}
            with OUT.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            SEEN.add(sid)
            print(f"[{rec['ts']}] {rec['vp']} {status} pr={rec['pr']}", flush=True)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] no new results", flush=True)
    time.sleep(150)
