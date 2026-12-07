# -*- coding: utf-8 -*-
import json, urllib.request, math

def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode('utf-8'))

p = fetch('https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19')
print('########## OFFICIAL PROBLEM DESC (clone v2) ##########')
print(p.get('desc'))
print('########## END DESC ##########')

rows = {}
tb = {}
page = 1
while True:
    j = fetch('https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19/ranking?page=%d&size=25' % page)
    rs = j.get('rows') or []
    for r in rs: rows[r['submission_id']] = r
    for tc in (j.get('testcases') or []): tb[tc['id']] = tc
    if not rs or page >= (j.get('pages') or 1): break
    page += 1

tcid = [t['id'] for t in sorted(tb.values(), key=lambda x: x['ID'])]
print('\nCLONE tbest:', [tb[t]['tbest'] for t in tcid])

ok = [r for r in rows.values() if r.get('status') == 'Pass']
ok.sort(key=lambda r: -(r.get('score') or 0))
print('\n%-3s %-22s %6s ' % ('rk', 'team', 'score') + ''.join('%-6s' % ('c%d' % (i+1)) for i in range(12)) + ' GEO  sum(s)')
for r in ok:
    tm = {x['testcase_id']: x['time'] for x in (r.get('result') or [])}
    rs = []; out = []
    for t in tcid:
        if t in tm and tb[t]['tbest']:
            v = tm[t] / tb[t]['tbest']; rs.append(v); out.append('%-6.2f' % v)
        else: out.append('%-6s' % '-')
    g = math.exp(sum(math.log(x) for x in rs) / len(rs)) if rs else float('nan')
    tot = sum(tm.get(t, 0) for t in tcid) / 1000.0
    print('%-3d %-22s %6.2f ' % (r['rank'], r['team']['team_name'][:22], r['score']) + ''.join(out) + ' %5.2f %7.2f' % (g, tot))

print('\n--- status distribution of all 102-ish submissions ---')
from collections import Counter
print(Counter(r.get('status') for r in rows.values()))
