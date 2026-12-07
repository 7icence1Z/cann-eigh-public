# -*- coding: utf-8 -*-
import json, os, io, math, glob, urllib.request

PID = '6ab0ff0ab0477ec41e34ea53'
BASE = 'https://cannjudge.cn/api/problems/%s/ranking?page=%d&size=25'

def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode('utf-8'))

rows_by_sub = {}
tbest = {}
page = 1
while True:
    try:
        j = fetch(BASE % (PID, page))
    except Exception as e:
        print('page %d failed: %s' % (page, e)); break
    rs = j.get('rows') or []
    for r in rs:
        rows_by_sub[r['submission_id']] = r
    for tc in (j.get('testcases') or []):
        tbest[tc['id']] = tc
    print('page %d: %d rows, total=%s pages=%s' % (page, len(rs), j.get('total'), j.get('pages')))
    if not rs or page >= (j.get('pages') or 1):
        break
    page += 1

tc_ids = [tc['id'] for tc in sorted(tbest.values(), key=lambda x: x['ID'])]
short = {t: 'c%d' % (i + 1) for i, t in enumerate(tc_ids)}
print('\ntbest (global best per testcase):')
for i, t in enumerate(tc_ids):
    print('  c%-2d tbest=%-10s' % (i + 1, tbest[t]['tbest']))

valid = [r for r in rows_by_sub.values() if r.get('status') == 'Pass']
valid.sort(key=lambda r: -(r.get('score') or 0))
print('\nPASS teams: %d   |   attempts parsed: %d' % (len(valid), len(rows_by_sub)))
print('%-3s %-30s %7s  ' % ('rk', 'team', 'score') + ''.join('%-8s' % short[t] for t in tc_ids) + 'GEO')
for r in valid:
    tm = {x['testcase_id']: x['time'] for x in (r.get('result') or [])}
    rs = []; out = []
    for t in tc_ids:
        if t in tm and tbest[t]['tbest']:
            v = tm[t] / tbest[t]['tbest']; rs.append(v); out.append('%-8.2f' % v)
        else:
            out.append('%-8s' % '-')
    g = math.exp(sum(math.log(x) for x in rs) / len(rs)) if rs else float('nan')
    print('%-3d %-30s %7.2f  ' % (r['rank'], r['team']['team_name'][:30], r['score']) + ''.join(out) + ('%.2f' % g))
