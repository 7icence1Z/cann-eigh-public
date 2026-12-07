# -*- coding: utf-8 -*-
import json, urllib.request, math

def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode('utf-8'))

for pid, label in [('6ae1a7d01dac5d235b315a19', 'CLONE'), ('6ab0ff0ab0477ec41e34ea53', 'ORIG')]:
    p = fetch('https://cannjudge.cn/api/problems/%s' % pid)
    print('=== %s %s ===' % (label, pid))
    for k in ('title', 'name', 'score_mode', 'use_baseline', 'iterations', 'difficulty',
              'ranking_submission_mode', 'cann_version', 'version_label', 'start_time', 'end_time'):
        print('   %-24s %s' % (k, p.get(k)))
    print('   desc len =', len(p.get('desc') or ''))
    print('   testcases in problem:', len(p.get('testcases') or []))
    tcs = p.get('testcases') or []
    if tcs:
        print('   tc[0] keys:', list(tcs[0].keys()))
        print('   tc[0] sample:', json.dumps(tcs[0], ensure_ascii=False)[:400])
    print()

# clone ranking
rows = {}
tb = {}
page = 1
while True:
    try:
        j = fetch('https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19/ranking?page=%d&size=25' % page)
    except Exception as e:
        print('clone page %d fail %s' % (page, e)); break
    rs = j.get('rows') or []
    for r in rs: rows[r['submission_id']] = r
    for tc in (j.get('testcases') or []): tb[tc['id']] = tc
    if not rs or page >= (j.get('pages') or 1): break
    page += 1
print('CLONE parsed rows=%d  tbest=%d  total=%s' % (len(rows), len(tb), j.get('total')))
ok = [r for r in rows.values() if r.get('status') == 'Pass']
ok.sort(key=lambda r: -(r.get('score') or 0))
for r in ok[:12]:
    print('  %-3d %-30s %7.2f  tm=%s' % (r['rank'], r['team']['team_name'][:30], r['score'],
          [round(x['time'], 1) for x in (r.get('result') or [])]))
if tb:
    tcid = [t['id'] for t in sorted(tb.values(), key=lambda x: x['ID'])]
    print('  CLONE tbest:', [tb[t]['tbest'] for t in tcid])
