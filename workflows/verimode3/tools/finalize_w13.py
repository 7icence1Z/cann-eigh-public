#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""finalize_w13.py — 00:00 复跑结束后（01:10）自动收尾：
1) 把 queue 里所有 W13-* 的判分拉全（CDP）
2) 回填台账（poll_backfill.py）
3) 生成 /home/wzh/go/verimode3/reports/W13-RESULTS.md
4) 把结果追加到 Desktop 报告的末尾

判读规则（与报告第六节一致）：
  * pr 与基线逐位相同 → zero_info
  * pr 改善 → improved（列出变化位）
  * 全 1 → PASS
"""
import json
import re
import sqlite3
import subprocess
import time
from pathlib import Path

ROOT = Path('/home/wzh/go/verimode3')
QUEUE = ROOT / 'state' / 'queue.db'
LEDGER = Path('/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl')
OUT_MD = ROOT / 'reports' / 'W13-RESULTS.md'
DESKTOP = Path('/mnt/c/Users/汪子恒/Desktop/lstsq-W13-夜战-20261018.md')
BOT = r'C:\Users\汪子恒\cannjudge-bot'
CMD = '/mnt/c/Windows/System32/cmd.exe'
BASELINE = [1.0, 0.0, 0.7516276041666666, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99875]


def fetch(sids):
    if not sids:
        return {}
    cmd = f'cd /d {BOT} && set CDP_PORT=9340 && node _cdp_msg.js ' + ' '.join(sids)
    p = subprocess.run([CMD, '/c', cmd], capture_output=True, timeout=900)
    txt = ((p.stdout or b'') + (p.stderr or b'')).decode('utf-8', errors='replace')
    out = {}
    for blk in re.split(r'^### ', txt, flags=re.M)[1:]:
        sid = blk.split()[0]
        st = re.search(r'status=(\S+)', blk)
        cases = re.findall(r'\[\s*\d+\]\s+st=(.+?)\s+pr=([0-9.]+)\s+t=([0-9.]+)', blk)
        out[sid] = {'status': st.group(1) if st else 'UNKNOWN',
                    'pr': [float(c[1]) for c in cases],
                    't': [float(c[2]) for c in cases]}
    return out


def classify(pr):
    if not pr:
        return 'no_result'
    if all(abs(x - 1.0) < 1e-12 for x in pr):
        return 'PASS'
    same = len(pr) == len(BASELINE) and all(abs(a - b) < 1e-12 for a, b in zip(pr, BASELINE))
    if same:
        return 'zero_info'
    diffs = [i for i, (a, b) in enumerate(zip(pr, BASELINE)) if abs(a - b) > 1e-12] if len(pr) == 12 else []
    return f'changed@{diffs}' if diffs else 'changed'


def main():
    c = sqlite3.connect(QUEUE)
    rows = [r for r in c.execute(
        "SELECT id,vp,instance,sid,status FROM submissions WHERE vp LIKE 'W13-%' ORDER BY id")]
    c.close()
    pending = fetch([r[3] for r in rows if r[3] and r[4] in ('JUDGING',)])
    # 也重拉一次已判的（防止状态没更新）
    all_sids = [r[3] for r in rows if r[3]]
    fresh = fetch(all_sids) if all_sids else {}
    fresh.update(pending)

    lines = ['# W13 结果汇总（自动生成）', '', f'- 生成时间：{time.strftime("%F %T")}',
             f'- 变体数：{len(rows)}', '', '| id | VP | status | pr 摘要 | 判定 |', '|---|---|---|---|---|']
    for sid, vp, inst, fsid, st in rows:
        d = fresh.get(fsid) or {}
        pr = d.get('pr') or []
        cls = classify(pr)
        short = ','.join(f'{x:.4g}' for x in pr[:12]) if pr else '—'
        lines.append(f'| {sid} | {vp} | {d.get("status", st)} | {short} | **{cls}** |')
    lines += ['', f'基线：{",".join(f"{x:.4g}" for x in BASELINE)}', '']
    OUT_MD.write_text('\n'.join(lines), encoding='utf-8')

    if DESKTOP.exists():
        with DESKTOP.open('a', encoding='utf-8') as f:
            f.write('\n\n---\n\n## 九、00:00 后自动执行的结果（脚本生成）\n\n')
            f.write('\n'.join(lines))
    print('\n'.join(lines))

    # 回填台账
    try:
        subprocess.run(['python3', str(ROOT / 'tools' / 'poll_backfill.py')], timeout=900)
    except Exception as e:
        print('poll_backfill failed:', e)


if __name__ == '__main__':
    main()
